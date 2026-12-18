"""Probe the pinned MM goal and encoder with known references. No control steps."""

import argparse
import json
from pathlib import Path

import numpy as np

from aoc.latent import KEY, absolute, interpolate
from scripts.fit_anchors import pose_windows
from scripts.select_anchor import TEST


def main():
    from deploy.sim2sim import obs

    from scripts.mm_latent import Body

    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    args = p.parse_args()
    body = Body()
    a = pose_windows(args.base)
    idx = np.isin(a["ep"], TEST)
    if not idx.any() or not np.all(a["split"][idx] == 2):
        raise ValueError("wrong test episodes")
    origin = a["anchor"][idx]
    ref = absolute(interpolate(a["ref"][idx][:, KEY]), origin)
    states = body.fk(ref, origin)
    # The post-latency window is ticks 6..15. Fix the same torso orientation in all cases.
    frames, torso = states[:, 6:16], states[:, 5, 128:132]

    def encode(dx):
        translated = frames.copy()
        translated[:, :, 58:100:3] += dx[None, :, None]
        g = np.stack([obs.goal_motion(f, q) for f, q in zip(translated, torso)])
        return g, body.encode(g)

    goal, z = encode(np.zeros(10))

    def compare(dx):
        g1, z1 = encode(dx)
        diff = abs(z1 - z).max(axis=1)
        return {
            "max_abs_goal_delta": float(abs(g1 - goal).max()),
            "max_abs_z_delta": float(diff.max()),
            "changed_z_over_1e-6": int(np.count_nonzero(diff > 1e-6)),
        }

    report = {
        "source": "uncompressed ten knots, no rollout",
        "n": int(idx.sum()),
        "ticks": [6, 15],
        "constant_x_plus_1m": compare(np.ones(10)),
        "linear_x_0_to_0.1m": compare(np.linspace(0, 0.1, 10)),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
