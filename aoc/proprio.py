"""Minimal V3 proprioception input adapter. Run with CPU PyTorch for smoke tests.
No Qwen, MM policy, robot, learned weights, or future-state training is required.
Timestamps in ms are on a shared clock. 'ready' includes upstream processing.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

F_DIM = 76


@dataclass
class Reading:
    episode: int
    capture: int
    ready: int
    x: torch.Tensor  # already ordered in canonical slots, with units converted
    valid: torch.Tensor
    estimated: (
        torch.Tensor
    )  # e.g. backward derivative rather than measured angular rate


def sample_window(readings, episode, t, deadline, length=10, dt=20):
    """Pick latest received sample within each (edge-dt, edge]. Never interpolate.
    t is the source timestamp of the decision. deadline is the input freeze time.
    A sample received after the freeze must not retroactively enter the prompt.
    """
    if length < 1 or dt <= 0 or deadline < t:
        raise ValueError("invalid time window")
    x = torch.zeros(length, F_DIM)
    valid = torch.zeros_like(x, dtype=torch.bool)
    estimated = torch.zeros_like(valid)
    lag = torch.zeros(length, 1)
    slots = {}
    for r in readings:
        if r.episode != episode or r.capture > t or r.ready > deadline:
            continue
        if r.ready < r.capture:
            raise ValueError("clock mismatch")
        i = length - 1 - (t - r.capture) // dt
        if i < 0:
            continue
        if i not in slots or (r.capture, r.ready) > (slots[i].capture, slots[i].ready):
            slots[i] = r
    for i, r in slots.items():
        if any(v.shape != (F_DIM,) for v in [r.x, r.valid, r.estimated]):
            raise ValueError("76 canonical state channels only")
        valid[i] = r.valid.bool() & torch.isfinite(r.x)
        estimated[i] = r.estimated.bool() & valid[i]
        x[i] = torch.where(valid[i], r.x, 0.0)
        if valid[i].any():
            lag[i] = (t - r.capture) / 1000.0
    return x, valid, estimated, lag


class Prior(nn.Module):
    """Encode independently for each snapshot to prevent any future mixing."""

    def __init__(self, mean, std, width=128, d_model=2048, slots=4):
        super().__init__()
        assert slots >= 2 and mean.shape == std.shape == (F_DIM,)
        assert (
            torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()
        )
        self.register_buffer("mu", mean.clone())
        self.register_buffer("sd", std.clone().clamp_min(0.0001))
        self.proj = nn.Linear(3 * F_DIM + 1, width)
        self.causal = nn.Conv1d(width, width, kernel_size=3)
        self.pool = nn.MultiheadAttention(width, 4, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, slots - 1, width) * 0.02)
        self.null = nn.Parameter(torch.randn(1, slots, width) * 0.02)
        self.out = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, d_model, bias=False)
        )

    def forward(self, x, valid, estimated, lag):
        assert x.shape == valid.shape == estimated.shape and x.shape[-1] == F_DIM
        mask = valid & torch.isfinite(x)
        present = mask.any(dim=-1)
        b, n = present.shape
        clean = torch.where(mask, x, self.mu)
        features = torch.cat(
            [
                ((clean - self.mu) / self.sd).clamp(-8, 8),
                mask.to(x.dtype),
                (estimated & mask).to(x.dtype),
                torch.where(present.unsqueeze(-1), lag, 0.0),
            ],
            dim=-1,
        )
        a = F.silu(self.proj(features)) * present.unsqueeze(-1)
        h = a + self.causal(F.pad(a.transpose(1, 2), (2, 0))).transpose(1, 2)
        last = (present * torch.arange(1, n + 1, device=x.device)).max(dim=1).values - 1
        empty = last < 0
        ok = present.clone()
        ok[empty, 0] = True  # avoid all-masked softmax, replace below
        pooled, _ = self.pool(
            self.query.expand(b, -1, -1), h, h, key_padding_mask=~ok, need_weights=False
        )
        cur = a[torch.arange(b, device=x.device), last.clamp_min(0)].unsqueeze(1)
        tokens = torch.cat((pooled, cur), 1)
        return self.out(torch.where(empty[:, None, None], self.null, tokens))
