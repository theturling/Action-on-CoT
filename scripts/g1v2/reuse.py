"""Do not start training windows inside a repeated second of synthetic motion.

Keep all spans intact for reconstruction. Apply only to simulation. In recordings,
even the same body motion can have different camera observations.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aoc.v2 import decompress, part


def blocks(q, hz):
    n = (len(q) - 1) // hz
    grid = np.rint(q[: n * hz, 7:] * 10000).astype("<i2").reshape(n, -1)
    return [hashlib.sha256(row).digest() for row in grid]


def mask(root):
    seen = set()
    repeats = {}
    with (root / "index.jsonl").open() as fp:
        for line in fp:
            r = json.loads(line)
            if not r["simulated"]:
                continue
            if r["split"] != "train":
                raise ValueError("unexpected simulated split")
            q = decompress(part(root, r["pose"]))
            dup = []
            for i, h in enumerate(blocks(q, r["fps"])):
                if h in seen:
                    dup.append(i)
                seen.add(h)
            if dup:
                repeats[r["hash"]] = dup
    return repeats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = mask(a.data.resolve())
    print(
        "segments with reuse",
        len(result),
        "repeated seconds",
        sum(map(len, result.values())),
    )
    a.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")
