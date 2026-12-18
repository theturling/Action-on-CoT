"""Supervised recovery targets for frozen absolute-joint action codecs."""

import numpy as np
import torch

from .codec import encode
from .latent import KEY

METHODS = ("clean", "replay", "bridge")
HALF_BATCH = 16
STEPS = 600
LR = 0.0003
OFFSET_LIMIT = 0.35
RETURN_S = 0.4


def validate_cache(rows, priors, train_rows, sha, expected):
    if (
        not len(rows)
        or not np.issubdtype(rows.dtype, np.integer)
        or rows.ndim != 1
        or not np.all(np.diff(rows) > 0)
        or not np.isin(rows, train_rows).all()
        or priors.shape != (len(rows), 10, 76)
        or not np.isfinite(priors).all()
        or np.any(priors[..., 64:] != 0)
        or sha != expected
    ):
        raise ValueError("wrong split, source policy or simulated prior")


def recovery_targets(knots, demo, live):
    """Add a smoothly vanishing joint offset to the demo, keeping root labels fixed."""
    if (
        knots.shape != (len(live), 10, 35)
        or live.shape != demo.shape
        or live.shape != (len(live), 29)
    ):
        raise ValueError("expected 10 G1 knots and aligned joint states")
    t = np.minimum((KEY + 1) / (50 * RETURN_S), 1)
    decay = (0.5 + 0.5 * np.cos(np.pi * t)).astype(knots.dtype)
    offset = np.clip(live - demo, -OFFSET_LIMIT, OFFSET_LIMIT)
    out = knots.copy()
    out[:, :, 6:] += decay[None, :, None] * offset[:, None, :]
    return out


@torch.no_grad()
def pack(knots, codec):
    """Use only the previously fitted normalization, encoder and latent scale."""
    c = codec.c
    if codec.kind == "pca_ref":
        h = encode(knots, c)
    elif codec.kind == "ae_ref":
        x = torch.from_numpy((knots - c["mean"]) / c["scale"])
        h = torch.cat([codec.ae.encode(b) for b in x.split(512)]).numpy()
    else:
        raise ValueError("expected frozen 10-knot reference codec")
    z = (h - c["mu"]) / c["sd"]
    if z.shape != (len(knots), 64) or not np.isfinite(z).all():
        raise ValueError("invalid latent")
    return z


def schedule(seed, n_train, n_cached):
    """Use the same image/label rows in all three runs, even after an early stop."""
    rng = np.random.default_rng(seed + 1000)
    return (
        rng.integers(n_train, size=(STEPS, HALF_BATCH)),
        rng.integers(n_cached, size=(STEPS, HALF_BATCH)),
    )
