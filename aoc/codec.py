"""Train-only linear codec with a parallel product-quantized alternative."""

import argparse
import json
from pathlib import Path

import numpy as np

from .windows import DOF, H


def fit(target, rank):
    # Per-channel scaling ignores near-constant channels without exploding their noise.
    scale = np.maximum(target.std((0, 1), dtype="d"), 0.01)
    flat = (target / scale).reshape(len(target), -1)
    center = flat.mean(0)
    flat -= center
    vals, vec = np.linalg.eigh(flat.T @ flat / len(flat))
    basis = vec[:, ::-1][:, :rank].copy()
    # Fix arbitrary eigenvector signs across LAPACK implementations.
    basis *= np.sign(basis[abs(basis).argmax(0), np.arange(rank)])
    spread = np.sqrt(vals[::-1][:rank].clip(1e-6))
    return {
        k: v.astype("f")
        for k, v in {
            "center": center,
            "scale": scale,
            "basis": basis,
            "spread": spread,
        }.items()
    }


def encode(target, c):
    return (
        ((target / c["scale"]).reshape(len(target), -1) - c["center"])
        @ c["basis"]
        / c["spread"]
    )


def decode(z, c):
    d = z.shape[-1]
    return ((z * c["spread"][:d]) @ c["basis"][:, :d].T + c["center"]).reshape(
        -1, H, DOF
    ) * c["scale"]


def nearest(x, table):
    return (np.sum(table**2, axis=1) - 2 * x @ table.T).argmin(1)


def kmeans(x, k, rng, iters=12):
    table = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        ids = nearest(x, table)
        counts = np.bincount(ids, minlength=k)
        means = np.zeros_like(table)
        np.add.at(means, ids, x)
        ok = counts > 0
        table[ok] = means[ok] / counts[ok, None]
    return table


def quantize(z, tables):
    parts = np.split(z, len(tables), axis=1)
    return np.stack([nearest(x, t) for x, t in zip(parts, tables)], axis=1)


def dequantize(ids, tables):
    return tables[np.arange(len(tables)), ids].reshape(len(ids), -1)


def metrics(pred, y):
    err = abs(pred - y)
    return {
        "root_cm": float(np.linalg.norm(err[:, :, :3], axis=-1).mean() * 100),
        "body_mae_rad": float(err[:, :, 6:35].mean()),
        "end_body_mae_rad": float(err[:, -1, 6:35].mean()),
        "yaw_mae_rad": float(err[:, :, 5].mean()),
        "hand_mae": float(err[:, :, 35:].mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/g1"))
    p.add_argument("--codes", type=int, default=128)
    args = p.parse_args()
    src = np.load(args.data / "windows.npz")
    y = src["target"]
    train, val = src["split"] == 0, src["split"] == 1
    c = fit(y[train], 128)
    z = encode(y, c)
    rng = np.random.default_rng(42)
    tables = np.stack(
        [kmeans(x, args.codes, rng) for x in np.split(z[train, :64], 16, axis=1)]
    )
    pq = quantize(z[:, :64], tables)
    np.savez(args.data / "codec.npz", **c, tables=tables)
    np.savez_compressed(
        args.data / "codes.npz", continuous=z[:, :64], ids=pq.astype("int32")
    )
    summary = {
        "validation_windows": int(val.sum()),
        "zero_motion_and_measured_hands": None,
    }
    base = np.zeros_like(y[val])
    base[:, :, 35:] = src["prior"][val, -1:, 64:]
    summary["zero_motion_and_measured_hands"] = metrics(base, y[val])
    for d in [16, 32, 64, 128]:
        summary["pca_" + str(d)] = metrics(decode(z[val, :d], c), y[val])
    summary[f"pq_16x{args.codes}"] = metrics(
        decode(dequantize(pq[val], tables), c), y[val]
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
