"""Measure exact reuse of whole seconds, excluding partial tails and global base pose."""

import argparse
import hashlib
import itertools
import json
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aoc.v2 import part


def audit(root):
    sets = defaultdict(set)
    counts = Counter()
    by_group = Counter()
    keys = defaultdict(set)
    with (root / "index.jsonl").open() as fp:
        for line in fp:
            row = json.loads(line)
            split = row["split"]
            hz = row["fps"]
            blob = part(root, row["pose"])
            q = np.frombuffer(zlib.decompress(blob[144:]), "<i2").reshape(36, -1)[7:].T
            base = np.frombuffer(blob, "<i4", count=36)[7:]
            if len(q) + 1 != row["frames"]:
                raise ValueError("broken trajectory")
            joints = np.concatenate(
                [base[None], base + np.cumsum(q, axis=0, dtype="<i4")]
            )
            n = len(q) // hz
            segment = joints[: n * hz].astype("<i2").reshape(n, -1)
            for block in segment:
                h = hashlib.sha256(block).digest()
                keys[row["group"]].add(h)
                sets[split].add(h)
            counts[split] += n
            by_group[row["group"]] += n
    return {
        "unit": "complete nonoverlapping seconds of 29 joints, 1e-4 rad grid, per-span clock",
        "splits": {
            k: {
                "blocks": n,
                "distinct": len(sets[k]),
                "distinct_hours": len(sets[k]) / 3600,
            }
            for k, n in counts.items()
        },
        "cross_split_blocks": {
            a + "/" + b: len(sets[a] & sets[b])
            for a, b in itertools.combinations(sorted(sets), 2)
        },
        "source_blocks": {
            k: {"total": v, "distinct": len(keys[k])} for k, v in by_group.items()
        },
        "cross_version_blocks": {
            a + "/" + b: len(keys[a] & keys[b])
            for a, b in [("legacy", "wbt"), ("v2", "v3")]
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.root.resolve()), indent=2))
