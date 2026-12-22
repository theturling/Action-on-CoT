"""Hand observations and forecasts for the G1 v3 grouped model."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

HAND_NAMES = ("none", "Brainco", "Inspire", "Dex1")
# The gripper aperture is not a thumb measurement.
CHANNELS = np.array(
    [[False] * 7, [True] * 6 + [False], [True] * 6 + [False], [False] * 6 + [True]]
)
ARCHITECTURE = "g1-v3-hand7"


def camera(frame, width):
    """Preserve the full field of view. Qwen's spatial merge needs 32-aligned sides."""
    if frame.shape[1] > width:
        # The native v3 frame is 320 x 240. Never upscale smaller replay views.
        h = round(frame.shape[0] * width / frame.shape[1])
        frame = (
            F.interpolate(
                frame.permute(2, 0, 1)[None].float(),
                (h, width),
                mode="bilinear",
                antialias=True,
                align_corners=False,
            )[0]
            .permute(1, 2, 0)
            .round()
        )
    h, w = frame.shape[:2]
    ph, pw = -h % 32, -w % 32
    if ph or pw:
        frame = F.pad(
            frame, (0, 0, pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=128
        )
    return frame.contiguous()


def hand_ids(examples):
    ids = np.stack([x["hand_id"] for x in examples])
    if (
        ids.shape != (len(examples), 2)
        or ids.dtype.kind not in "iu"
        or (ids < 0).any()
        or (ids >= len(HAND_NAMES)).any()
    ):
        raise ValueError("expected two valid hand type IDs")
    return ids.astype(np.int64)


def masked(examples, ids, data_key, mask_key):
    data = np.stack([x[data_key] for x in examples]).astype(np.float32, copy=False)
    valid = np.stack([x[mask_key] for x in examples])
    shape = (len(examples), len(examples[0]["prior"][0]), 10, 2, 7)
    if data.shape != shape or valid.shape != shape or valid.dtype != bool:
        raise ValueError(f"invalid {data_key} or {mask_key} layout")
    if (valid & ~CHANNELS[ids][:, None, None]).any() or not np.isfinite(
        data[valid]
    ).all():
        raise ValueError(f"invalid channel or nonfinite {data_key}")
    return np.where(valid, data, 0.0), valid


@dataclass
class HandContext:
    slots: torch.Tensor
    features: torch.Tensor
    current: torch.Tensor
    active: torch.Tensor


class Hands(nn.Module):
    """Weight sharing across sides, independent temporal encoding at each decision."""

    def __init__(self, d, width=96):
        super().__init__()
        self.type_id = nn.Embedding(len(HAND_NAMES), 16)
        self.side = nn.Embedding(2, 16)
        self.history = nn.Sequential(
            nn.Linear(10 * (7 + 7 + 1) + 32, width),
            nn.SiLU(),
            nn.LayerNorm(width),
        )
        # Add two residual slots per hand to the existing four v2 body slots.
        self.to_slots = nn.Linear(width, 2 * d, bias=False)
        nn.init.zeros_(self.to_slots.weight)
        self.read = nn.Sequential(nn.Linear(d + width, 192), nn.SiLU())
        self.feedback = nn.Linear(192, 10 * 7)
        self.command = nn.Linear(192, 10 * 7)
        for layer in (self.feedback, self.command):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode(self, examples, lag):
        # Only observed fields enter this function, including for a one-frame probe.
        ids = hand_ids(examples)
        data, valid = masked(examples, ids, "hand_prior", "hand_valid")
        b, t = data.shape[:2]
        x = torch.as_tensor(data, device=lag.device)
        ok = torch.as_tensor(valid, device=lag.device)
        age = lag.reshape(b, t, 10, 1, 1)
        features = torch.cat(
            (x, ok.float(), torch.where(ok.any(-1, keepdim=True), age, 0.0)), -1
        )
        history = features.transpose(2, 3).flatten(-2)
        hand = self.type_id(torch.as_tensor(ids, device=lag.device))[:, None].expand(
            -1, t, -1, -1
        )
        side = self.side.weight.expand(b, t, -1, -1)
        h = self.history(torch.cat((history, hand, side), -1))
        active = torch.as_tensor(CHANNELS[ids], device=lag.device)[:, None]
        h = h * active.any(-1, keepdim=True)
        slots = self.to_slots(h).reshape(b * t, 4, -1)
        return HandContext(slots, h, x[:, :, -1], active)

    def forward(self, states, context):
        h = states.unsqueeze(2).expand(-1, -1, 2, -1)
        h = self.read(torch.cat((h, context.features), -1))

        def forecast(head):
            delta = head(h).unflatten(-1, (10, 7)).transpose(2, 3)
            return (delta + context.current.unsqueeze(2)) * context.active.unsqueeze(2)

        return forecast(self.feedback), forecast(self.command)


TARGETS = (("hand_target", "hand_target_valid"), ("hand_cmd_target", "hand_cmd_valid"))


def hand_losses(predictions, examples):
    """Globally average over valid scalars, including ranks with zero hand evidence."""
    ids = hand_ids(examples)
    numerators, counts = [], []
    for pred, (data_key, mask_key) in zip(predictions, TARGETS, strict=True):
        data, valid = masked(examples, ids, data_key, mask_key)
        target = torch.as_tensor(data, device=pred.device)
        mask = torch.as_tensor(valid, device=pred.device)
        element = F.smooth_l1_loss(pred, target, reduction="none", beta=0.1)
        numerators.append(torch.where(mask, element, 0.0).sum())
        counts.append(mask.sum())
    total = torch.stack(counts)
    world = 1
    if dist.is_initialized():
        dist.all_reduce(total)
        world = dist.get_world_size()
    # avg_grads() later divides by world. Retain a zero gradient, never None,
    # when a head has no valid target anywhere in this update.
    losses = torch.stack(numerators) * world / total.clamp_min(1)
    return losses, total


def check_hand_pair(a, b):
    ids = hand_ids([a, b])
    data, valid = masked([a, b], ids, "hand_prior", "hand_valid")
    if not all(np.array_equal(v[0], v[1]) for v in (ids, data[:, 0], valid[:, 0])):
        raise ValueError("instruction pair must share the first hand observation")
    # A counterfactual wait may only reuse feedback measured at t0.
    first, seen = data[1, 0, -1], valid[1, 0, -1]
    target, ok = masked([b], ids[1:], *TARGETS[0])
    for x, m in ((data[1, 1:], valid[1, 1:]), (target, ok)):
        if (m & (~seen | ~np.isclose(x, first, atol=1e-6))).any():
            raise ValueError("wait cannot use later hand feedback")
    if np.any(b["hand_cmd_valid"]):
        raise ValueError("wait cannot supervise unobserved hand commands")
    if b["rgb"] is not None and np.any(b["rgb"][1:] != b["rgb"][0]):
        raise ValueError("wait must freeze the image after decision zero")


def hand_metrics(predictions, examples, export):
    """Return additive statistics per hand, excluding masked channels and placeholders."""
    ids = hand_ids(examples)
    history, seen = masked(examples, ids, "hand_prior", "hand_valid")
    rows = [{"hand_id": kind.tolist()} for kind in ids]
    for name, pred, (data_key, mask_key) in zip(
        ("hand", "hand_cmd"), predictions, TARGETS, strict=True
    ):
        data, valid = masked(examples, ids, data_key, mask_key)
        pred = pred.detach().cpu().numpy()
        err = np.abs(pred - data)
        hold_err = np.abs(history[:, :, -1:] - data)
        comparable = seen[:, :, -1:] & valid
        for i, row in enumerate(rows):
            row[name] = []
            for side, kind in enumerate(ids[i]):
                use = valid[i, :, :, side]
                if not use.any():
                    continue
                same = comparable[i, :, :, side]
                e = err[i, :, :, side]
                # 400 ms aperture direction. Exclude thumb coordinates and
                # require the same valid digits in the live state and target.
                cols = slice(6, 7) if kind == 3 else slice(2, 6)
                ok = same[:, 6, cols]
                count = ok.sum(-1)

                base = history[i, :, -1, side, cols]
                delta = np.stack([v[i, :, 6, side, cols] - base for v in (data, pred)])
                goal, predicted = np.where(ok, delta, 0).sum(-1) / count.clip(min=1)
                active = (count >= (1 if kind == 3 else 3)) & (np.abs(goal) >= 0.08)
                aligned = np.sign(goal) * predicted >= 0.04
                row[name].append(
                    {
                        "type": HAND_NAMES[kind],
                        "active": int(active.sum()),
                        "aligned": int((aligned & active).sum()),
                        "n": int(use.sum()),
                        "abs": float(e[use].sum()),
                        "squared": float(np.square(e[use]).sum()),
                        "paired_n": int(same.sum()),
                        "paired_abs": float(e[same].sum()),
                        "hold_abs": float(hold_err[i, :, :, side][same].sum()),
                    }
                )
            if export:
                row["pred_" + name] = pred[i].tolist()
                row[data_key] = data[i].tolist()
                row[mask_key] = valid[i].tolist()
    return rows


def summarize_hands(rows, name):
    def aggregate(kind):
        items = [
            [s for s in row[name] if kind is None or s["type"] == kind] for row in rows
        ]

        def total(key):
            return sum(s[key] for item in items for s in item)

        n, paired = total("n"), total("paired_n")
        return {
            "valid_windows": sum(bool(item) for item in items),
            "valid_values": n,
            "mae": total("abs") / n if n else None,
            "rmse": float(np.sqrt(total("squared") / n)) if n else None,
            "active_at_400ms": total("active"),
            "direction_recall_400ms": total("aligned") / total("active")
            if total("active")
            else None,
            "paired_values": paired,
            "paired_mae": total("paired_abs") / paired if paired else None,
            "hold_mae": total("hold_abs") / paired if paired else None,
        }

    return {**aggregate(None), "by_type": {k: aggregate(k) for k in HAND_NAMES[1:]}}
