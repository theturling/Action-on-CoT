"""Freeze a single nonzero feedback gain for both codecs using validation only."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from aoc.anchors import GAINS

SEEDS = (42, 43, 44)
KINDS = ("pca_ref", "ae_ref")
VAL = (8, 18, 1000008)
TEST = (9, 19, 1000009)


def select(records):
    grid = list(itertools.product(KINDS, SEEDS, VAL))
    grouped = {}
    for g in (0.0, *GAINS):
        batch = [r for r in records if r["gain"] == g]
        keys = [(r["kind"], r["seed"], r["ep"]) for r in batch]
        if sorted(keys) != sorted(grid) or not all(
            r["mode"] == "previous"
            and r["split"] == "val"
            and r["delay_ms"] == 100
            and not r["oracle"]
            for r in batch
        ):
            raise ValueError("need exactly the matched validation grid")
        grouped[g] = {
            "completed": sum(r["completed"] for r in batch),
            "n": len(batch),
            "coverage": float(np.mean([r["ticks"] / r["planned"] for r in batch])),
            "joint_rad": float(np.mean([r["joint_rad"] for r in batch])),
        }
    if len(records) != len(grid) * (1 + len(GAINS)):
        raise ValueError("unexpected validation data")

    def key(g):
        r = grouped[g]
        return r["completed"], r["coverage"], -r["joint_rad"]

    return {
        "gain": max(GAINS, key=key),
        "candidates": GAINS,
        "control": 0.0,
        "order": ["max complete", "max coverage", "min time-averaged joint error"],
        "scores": grouped,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    selection = select(
        [
            r
            for f in sorted((args.out / "raw").glob("val_*.json"))
            for r in json.loads(f.read_text())
        ]
    )
    (args.out / "selection.json").write_text(
        json.dumps(selection, indent=2, allow_nan=False) + "\n"
    )
    print(selection["gain"])


if __name__ == "__main__":
    main()
