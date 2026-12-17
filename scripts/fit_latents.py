"""Create frozen train-only action codecs and targets aligned to original episode IDs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from aoc.codec import decode, encode, fit
from aoc.latent import KEY, future, hold, interpolate
from aoc.temporal import TemporalAE, fit_ae

KINDS = (
    "pca",
    "ae_ref",
    "native",
    "ae_mm",
    "pca_ref",
    "pca_mm",
    "knots",
    "native_dense",
    "ae_full",
)


def load_cases(path):
    a = dict(np.load(path / "poses.npz"))
    rows, y = future(a)
    a = {k: v[rows] for k, v in a.items()}
    a.update(rows=rows, ref=y)
    for name in ("keys", "dense"):
        with np.load(path / (name + ".npz")) as z:
            if not all(np.array_equal(z[k], a[k]) for k in ("rows", "ep", "frame")):
                raise ValueError("misaligned MM file")
            a[name] = z["z"]
    return a


def standard(x, train):
    mu = x[train].mean(0, dtype="d").astype("f")
    sd = x[train].std(0, dtype="d").clip(0.0001).astype("f")
    return (x - mu) / sd, mu, sd


def save(path, kind, y, train, device, steps):
    stats = {}
    t = time.monotonic()
    if kind == "pca":
        # Original 20x47 codec and its original whitening, including Inspire.
        c = y["original"]
        z = encode(y["target"], c)[:, :64]
        stats.update({k: v for k, v in c.items() if k != "tables"})
    else:
        x = (
            y["ref"][:, KEY]
            if kind in ("knots", "ae_ref", "pca_ref")
            else y["dense" if kind == "native_dense" else "keys"]
        )
        if kind.startswith("ae_"):
            fit_x, fit_mask = x, train
            if kind == "ae_full":
                # Match the original 20x47 PCA, including last windows of each episode.
                with np.load(path / "poses.npz") as poses:
                    fit_x = poses["target"]
                    fit_mask = poses["split"] == 0
                x = y["target"]
            mean = fit_x[fit_mask].mean((0, 1), dtype="d").astype("f")
            scale = fit_x[fit_mask].std((0, 1), dtype="d").clip(0.01).astype("f")
            v = (x - mean) / scale
            model, info = fit_ae((fit_x - mean) / scale, fit_mask, device, steps)
            print(kind, info, flush=True)
            torch.save(model.state_dict(), path / (kind + ".pt"))
            with torch.inference_mode():
                h = torch.cat(
                    [model.encode(batch) for batch in torch.from_numpy(v).split(512)]
                ).numpy()
            stats.update(mean=mean, scale=scale, info=json.dumps(info))
        elif kind.startswith("pca_"):
            codec = fit(x[train], 64)
            stats.update(codec)
            h = encode(x, codec)
        else:
            h = x.reshape(len(x), -1)
        z, mu, sd = standard(h, train)
        stats.update(mu=mu, sd=sd, shape=x.shape[1:])
    if not np.isfinite(z).all():
        raise ValueError("invalid codes")
    np.savez(path / (kind + "_codes.npz"), z=z, rows=y["rows"], **stats)
    print(kind, z.shape, "s", round(time.monotonic() - t, 2), flush=True)


class Codec:
    def __init__(self, path, kind):
        self.kind = kind
        self.mm = kind.startswith("native") or kind.endswith("_mm")
        self.c = c = dict(np.load(path / (kind + "_codes.npz")))
        self.z = c.pop("z")
        self.rows = c.pop("rows")
        if kind.startswith("ae_"):
            self.ae = TemporalAE(*map(int, c["shape"])).eval()
            self.ae.load_state_dict(
                torch.load(path / (kind + ".pt"), weights_only=True, map_location="cpu")
            )

    @torch.inference_mode()
    def unpack(self, z):
        c = self.c
        if self.kind == "pca":
            return hold(decode(z, c))
        h = z * c["sd"] + c["mu"]
        if self.kind.startswith("ae_"):
            x = self.ae.decode(torch.from_numpy(h)).numpy() * c["scale"] + c["mean"]
        elif self.kind.startswith("pca_"):
            x = ((h * c["spread"]) @ c["basis"].T + c["center"]).reshape(
                -1, *c["shape"]
            ) * c["scale"]
        else:
            x = h.reshape(-1, *c["shape"])
        if self.kind == "ae_full":
            return hold(x)
        return x.clip(-1, 1) if self.mm else interpolate(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, default=Path("runs/latent"))
    p.add_argument("--data", type=Path, default=Path("data/mix"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    args = p.parse_args()
    torch.set_num_threads(2)
    a = load_cases(args.path)
    a["original"] = dict(np.load(args.data / "codec.npz"))
    for kind in args.kinds:
        save(args.path, kind, a, a["split"] == 0, args.device, args.steps)


if __name__ == "__main__":
    main()
