"""Fit absolute-joint reference codecs on the existing training trajectories."""

import argparse
from pathlib import Path

import numpy as np
import torch

from aoc.anchors import absolute_joints
from aoc.latent import future
from scripts.fit_latents import save


def pose_windows(path):
    with np.load(path / "poses.npz") as f:
        a = dict(f)
    rows, ref = future(a)
    return dict(
        rows=rows,
        ref=ref,
        **{k: a[k][rows] for k in ("ep", "frame", "split", "anchor")},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("runs/latent"))
    p.add_argument("--out", type=Path, default=Path("runs/anchor/absolute"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument(
        "--fit-relative",
        action="store_true",
        help="Also fit the baseline in a new base directory",
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    a = pose_windows(args.base)
    if args.fit_relative:
        for kind in ("pca_ref", "ae_ref"):
            save(args.base, kind, a, a["split"] == 0, args.device, args.steps)
    a["ref"] = absolute_joints(a["ref"], a["anchor"])
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        a["ref"].shape, a["ref"].dtype, np.bincount(a["split"].astype(int)), flush=True
    )
    for kind in ("pca_ref", "ae_ref"):
        save(args.out, kind, a, a["split"] == 0, args.device, args.steps)


if __name__ == "__main__":
    main()
