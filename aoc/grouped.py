"""Causal right-padded batches with one sensor layout. Sensor and action embeddings are replaced separately per row."""

import torch
from torch.nn import functional as F

from .duplex import pack


def features(net, tok, examples, device, text_at=None):
    ps = [pack(tok, x, device, text_at) for x in examples]
    p = ps[0]
    if not all(
        len(q["query"]) == len(p["query"])
        and (x["rgb"] is None) == (examples[0]["rgb"] is None)
        for q, x in zip(ps, examples)
    ):
        raise ValueError("one common token layout required")
    ids = torch.nn.utils.rnn.pad_sequence(
        [q["ids"][0] for q in ps], batch_first=True, padding_value=0
    )
    prior = tuple(torch.cat(v) for v in zip(*(q["prior"] for q in ps)))
    slot = net.prior(*prior)
    d = slot.shape[-1]
    slots = F.rms_norm(slot.reshape(len(ps), -1, d), (d,)) * net.scale
    rows = torch.arange(len(ps), device=device)[:, None]
    positions = {
        key: torch.tensor([q[key] for q in ps], device=device)
        for key in ["sensor", "action", "query"]
    }
    embed = net.base.get_input_embeddings()

    def inject(_module, _input, out):
        x = out.clone()
        x[rows, positions["sensor"]] = slots.to(x)
        x[rows, positions["action"]] = net.action_marker.to(x)
        return x

    h = embed.register_forward_hook(inject)
    try:
        feat = net.base.model(
            input_ids=ids,
            pixel_values=torch.cat([q["pixels"] for q in ps]).to(embed.weight.dtype)
            if p["pixels"] is not None
            else None,
            image_grid_thw=torch.cat([q["grid"] for q in ps])
            if p["grid"] is not None
            else None,
            mm_token_type_ids=ids.eq(net.base.config.image_token_id).long(),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
    finally:
        h.remove()
    states = F.rms_norm(feat[rows, positions["query"]].float(), (d,))
    if text_at is None:
        return states, None, None
    words = torch.cat([feat[i, q["speech"]] for i, q in enumerate(ps)])
    labels = torch.cat([q["labels"] for q in ps])
    return states, words, labels


def decode(z, c):
    h = (z * c["sd"] + c["mu"]) * c["spread"]
    return (h @ c["basis"].T + c["center"]).reshape(*z.shape[:-1], 10, 35) * c["scale"]


def reference_z(q, c):
    """Encode a causal stationary plan in the existing absolute-joint PCA basis."""
    a = F.pad(q, (6, 0)).unsqueeze(-2).expand(*q.shape[:-1], 10, 35)
    h = ((a / c["scale"]).flatten(-2) - c["center"]) @ c["basis"]
    return (h / c["spread"] - c["mu"]) / c["sd"]


def loss_terms(z, target, c):
    latent = F.smooth_l1_loss(z, target)
    d = ((z - target) * c["sd"] * c["spread"]) @ c["basis"].T
    pose = F.smooth_l1_loss(d, torch.zeros_like(d))
    return latent, pose


def label_batch(st, m, rows, device):
    import numpy as np

    labs = [m.labels(st, *r) for r in rows]
    return {
        k: torch.as_tensor(np.stack([x[k] for x in labs]), device=device)
        for k in labs[0]
    }


@torch.no_grad()
def metrics(pred, labs, c):
    result = {}
    y = decode(pred, c)
    err = (y[..., 6:] - labs["raw"]).square().mean((1, 2, 3)).sqrt()
    q = labs["current"]
    target = labs["xy"]
    future = y[..., 6, :2]
    delta = (future - target).norm(dim=-1)
    speed = target.norm(dim=-1)
    s = future.norm(dim=-1)
    for name, mask in [
        ("all", torch.ones_like(labs["fast"])),
        ("fast", labs["fast"]),
        ("slow", ~labs["fast"]),
    ]:
        if mask.any():
            result[name] = {
                k: float(v[mask].mean())
                for k, v in {
                    "joint": err,
                    "xy_error": delta,
                    "move": s,
                    "true_move": speed,
                    "hold": (labs["raw"] - q.unsqueeze(-2))
                    .square()
                    .mean((1, 2, 3))
                    .sqrt(),
                    "pca_floor": (decode(labs["z"], c)[..., 6:] - labs["raw"])
                    .square()
                    .mean((1, 2, 3))
                    .sqrt(),
                    "code_mae": (pred - labs["z"]).abs().mean((-2, -1)),
                }.items()
            }
            result[name]["n"] = int(mask.sum())
    result["output_sd"] = float(
        y[..., 6, 6:].flatten(0, 1).var(dim=0, unbiased=False).mean().sqrt()
    )
    result["true_sd"] = float(
        labs["raw"][..., 6, :].flatten(0, 1).var(dim=0, unbiased=False).mean().sqrt()
    )
    return result


def action_output(head, h, current, c, mode):
    """The final emitted latent is always an absolute-joint PCA code."""
    z = head(h)
    if mode in ("residual", "residual_xy"):
        z = z + reference_z(current, c)
    elif mode not in ("warm", "zero"):
        raise ValueError("unknown action parametrization")
    return z


def action_loss(z, target, c, mode):
    latent, pose = loss_terms(z, target, c)
    xy = F.smooth_l1_loss(
        (decode(z, c)[..., 6, :2] - decode(target, c)[..., 6, :2]) / 0.10,
        torch.zeros_like(z[..., :2]),
    )
    loss = latent + 0.5 * pose
    if mode == "residual_xy":
        loss = loss + 0.2 * xy
    return loss, {"latent": latent, "pose": pose, "xy": xy}


def joint_forward(net, tok, examples, device, codec, mode, text_at):
    """Only the observed history, never any action label, enters this function."""
    import numpy as np

    h, words, labels = features(net, tok, examples, device, text_at)
    q = torch.as_tensor(
        np.stack([x["prior"][0][:, -1, :29] for x in examples]), device=device
    )
    z = action_output(net.head, h, q, codec, mode)
    gate = net.gate(h).squeeze(-1)
    if words is None:
        return z, gate, None, None
    text_gate = net.gate(F.rms_norm(words.float(), (h.shape[-1],)))
    event = (F.softplus(-gate).sum() + F.softplus(text_gate).sum()) / (
        gate.numel() + text_gate.numel()
    )
    lm = F.cross_entropy(net.base.lm_head(words).float(), labels)
    return z, gate, event, lm
