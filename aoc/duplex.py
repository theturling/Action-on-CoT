"""Sparse interleaved words and continuous 64D actions, without overlapping label leakage."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .proprio import Prior
from .qwen import patchify


def describe(history):
    """Template only from causal 29-joint proprioception, never an object/intent label."""
    x, valid, _, _ = history
    j = np.flatnonzero(valid[:, 0])
    if len(j) < 2:
        raise ValueError("two valid samples needed for arm label")
    q = x[j[-1], 15:29] - x[j[0], 15:29]
    l, r = np.sqrt((q.reshape(2, 7) ** 2).mean(1))
    if max(l, r) < 0.035:
        return "Little arm movement."
    if l > 1.5 * r:
        return "Left arm moving more."
    if r > 1.5 * l:
        return "Right arm moving more."
    return "Similar arm movement."


def tokens(tok, text):
    return tok.encode(text, add_special_tokens=False)


def pack(tok, example, device, text_at, *, vision_width=None, continuation=None):
    # Goals are provided once. No action vector, future pose, or frame number
    # is ever read here. A marker represents an already emitted action.
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": example["task"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokens(tok, prompt)
    image = tok.convert_tokens_to_ids("<|image_pad|>")
    start = tok.convert_tokens_to_ids("<|vision_start|>")
    end = tok.convert_tokens_to_ids("<|vision_end|>")
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    sensor, query, action, speech, labels, pixels, grid = [], [], [], [], [], [], []
    slot = 248044
    n = len(example["prior"][0])
    if text_at is not None and not 0 <= text_at < n:
        raise ValueError("speech outside sequence")
    if continuation is not None and text_at is not None:
        raise ValueError("cannot decode and teacher force together")
    for i in range(n):
        if example["rgb"] is not None:
            frame = torch.as_tensor(example["rgb"][i], device=device)
            if vision_width is not None:
                from .v3_model import camera

                frame = camera(frame, vision_width)
            pix, g = patchify(frame)
            pixels.append(pix)
            grid.append(g)
            ids += [start] + [image] * (g[1] * g[2] // 4) + [end]
        sensor.extend(range(len(ids), len(ids) + 4))
        ids.extend([slot] * 4)
        query.append(len(ids) - 1)
        action.append(len(ids))
        ids.append(slot)
        if i == text_at:
            # V3 stage labels describe the observation at i. They follow that
            # action, so the same decision cannot read its own phrase.
            phrase = (
                example["phase"][i]
                if vision_width is not None
                else describe(tuple(x[i] for x in example["prior"]))
            )
            if not isinstance(phrase, str) or not phrase.strip():
                raise ValueError("missing stage description")
            words = tokens(tok, phrase) + [stop]
            speech.extend(range(len(ids) - 1, len(ids) - 1 + len(words)))
            labels.extend(words)
            ids.extend(words)
    if continuation is not None:
        ids.extend(continuation)
        speech.append(len(ids) - 1)
    prior = tuple(torch.as_tensor(x, device=device) for x in example["prior"])
    return {
        "ids": torch.tensor([ids], device=device),
        "sensor": sensor,
        "query": query,
        "action": action,
        "speech": speech,
        "labels": torch.tensor(labels, device=device, dtype=torch.long),
        "pixels": torch.cat(pixels) if pixels else None,
        "grid": torch.tensor(grid, device=device) if grid else None,
        "prior": prior,
    }


class Duplex(nn.Module):
    def __init__(self, base, stats, device):
        super().__init__()
        self.base = base
        self.action_mode = "warm"
        self.action_codec = None
        d = base.config.text_config.hidden_size
        self.prior = Prior(
            torch.as_tensor(stats["mean"]),
            torch.as_tensor(stats["std"]),
            width=96,
            d_model=d,
        ).to(device)
        self.action_marker = nn.Parameter(torch.randn(d, device=device) * 0.02)
        self.head = nn.Sequential(nn.Linear(d, 512), nn.SiLU(), nn.Linear(512, 64)).to(
            device
        )
        self.gate = nn.Linear(d, 1).to(device)
        # Match the scale of the pretrained lookup table, no train-time target features.
        with torch.no_grad():
            scale = (
                base.get_input_embeddings().weight[:2048].float().square().mean().sqrt()
            )
        self.register_buffer("scale", scale.detach().clamp_min(1e-5))

    def forward(self, p):
        if hasattr(self, "hands"):
            raise ValueError("use aoc.grouped.joint_forward for v3 hand observations")
        slots = self.prior(*p["prior"]).flatten(0, 1)
        slots = F.rms_norm(slots, (slots.shape[-1],)) * self.scale
        embed = self.base.get_input_embeddings()

        def inject(_module, _input, out):
            x = out.clone()
            x[0, p["sensor"]] = slots.to(x)
            x[0, p["action"]] = self.action_marker.to(x)
            return x

        h = embed.register_forward_hook(inject)
        try:
            feat = self.base.model(
                input_ids=p["ids"],
                pixel_values=p["pixels"].to(embed.weight.dtype)
                if p["pixels"] is not None
                else None,
                image_grid_thw=p["grid"],
                mm_token_type_ids=p["ids"].eq(self.base.config.image_token_id).long(),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[0]
        finally:
            h.remove()
        states = feat[p["query"] + p["speech"]].float()
        states = F.rms_norm(states, (states.shape[-1],))
        if self.action_mode in ("residual", "residual_xy"):
            from .grouped import action_output

            if self.action_codec is None:
                raise ValueError("residual inference needs the matching codec")
            payload = action_output(
                self.head,
                states[: len(p["query"])],
                p["prior"][0][:, -1, :29],
                self.action_codec,
                self.action_mode,
            )
        elif self.action_mode in ("warm", "zero"):
            payload = self.head(states[: len(p["query"])])
        else:
            raise ValueError("unrecognized action mode")
        gate = self.gate(states).flatten()
        logits = self.base.lm_head(feat[p["speech"]]).float() if p["speech"] else None
        return payload, gate, logits


def objective(out, p, z, codec, language_weight=0.05, pose_weight=0.5, early=False):
    pred, gate, logits = out
    # Whitened PCA alone downweights leading motion directions. Also supervise
    # decoded joints and local root in their original units, scaled by train std.
    latent = F.smooth_l1_loss(pred, z)
    d = ((pred - z) * codec["sd"] * codec["spread"]) @ codec["basis"].T
    pose = F.smooth_l1_loss(d, torch.zeros_like(d))
    if early:
        # First four knots are <=200 ms. Mean weight across all ten stays 1.
        terms = F.smooth_l1_loss(d, torch.zeros_like(d), reduction="none").reshape(
            -1, 10, 35
        )
        pose = (terms * d.new_tensor([1.75] * 4 + [0.5] * 6)[None, :, None]).mean()
    labels = torch.zeros_like(gate)
    labels[: len(pred)] = 1
    switch = F.binary_cross_entropy_with_logits(gate, labels)
    lm = (
        F.cross_entropy(logits, p["labels"])
        if logits is not None
        else latent.new_zeros(())
    )
    total = latent + pose_weight * pose + 0.05 * switch + language_weight * lm
    return total, {
        "latent": latent,
        "normalized_pose": pose,
        "event_loss": switch,
        "language": lm,
        "joint_rmse": ((d.reshape(-1, 10, 35)[:, :, 6:] * codec["scale"][6:]) ** 2)
        .mean()
        .sqrt(),
    }
