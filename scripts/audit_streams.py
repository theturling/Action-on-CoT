"""Reconstruct clocks and labels before SFT, check held-out separation and coverage."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aoc.duplex import describe
from aoc.streams import histories, manifest, sha256, unproject
from aoc.windows import SPLITS, split


def run(root):
    rows = manifest(root)
    counts = defaultdict(Counter)
    clips = set()
    sources = defaultdict(set)
    max_lag = 0.0
    c = dict(np.load(root / "codec.npz"))
    digests = {}
    pose_error = []
    zmax = 0
    for r in rows:
        ep = r["episode"]
        part = r["split"]
        if ep in clips or part != SPLITS[split(ep)] or not r["rgb"]:
            raise ValueError("invalid episode, split or video")
        clips.add(ep)
        x = dict(np.load(root / f"{ep}.npz"))
        key = sha256(root / f"{ep}.npz")
        if key in digests:
            raise ValueError("duplicate episode file")
        digests[key] = ep
        sources[r["source"]].add(r["task"])
        n = r["events"]
        video = np.load(root / f"{ep}.rgb.npy", mmap_mode="r")
        if video.shape != (n, 96, 128, 3) or video.dtype != np.uint8:
            raise ValueError("unexpected video format")
        np.testing.assert_array_equal(x["frame"], np.arange(6, r["frames"] - 18, 3))
        if x["z"].shape != (n, 64) or not np.isfinite(x["z"]).all():
            raise ValueError("bad latent")
        zmax = max(zmax, float(np.abs(x["z"]).max()))
        p = histories(x["body"], x["frame"])
        max_lag = max(max_lag, float(p[3].max()))
        np.testing.assert_array_equal(p[0][:, -1, :29], x["body"][x["frame"], :29])
        # Compare against the raw measurement at 400 ms, which falls exactly on
        # source frame t+12. No re-interpolation or policy output is involved.
        from aoc.latent import EXEC, KEY

        y = unproject(x["z"], c)[:, KEY.tolist().index(EXEC - 1), 6:]
        q = x["body"][x["frame"] + 12, :29]
        if part == "train":
            counts["train_arm_labels"].update(map(describe, zip(*p, strict=True)))
            pose_error.extend(np.abs(y - q).mean(1).tolist())
        counts[part].update(
            episodes=1,
            events_10hz=n,
            aligned_5hz=(n + 1) // 2,
            overlapping_4_event_segments=n - 6,
            frames=r["frames"],
        )
    out = {
        "index_sha256": sha256(root / "index.jsonl"),
        "episodes": len(clips),
        "distinct_tasks": {s: len(v) for s, v in sources.items()},
        "counts": dict(counts),
        "max_lag_s": max_lag,
        "max_abs_z": zmax,
        "train_400ms_codec_joint_mae": float(np.mean(pose_error)),
        "train_400ms_codec_per_event_mae_p50_p95": np.percentile(
            pose_error, [50, 95]
        ).tolist(),
    }
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
