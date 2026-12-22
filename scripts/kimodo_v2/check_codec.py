"""Confirm that the deployable codec preserves paired targets, and history never reveals the branch."""

import argparse
import hashlib
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from aoc.latent import KEY
from aoc.streams import project, unproject
from aoc.v2 import compress, decompress, observation


def check(data, codec_path):
    with np.load(codec_path, allow_pickle=False) as f:
        codec = dict(f)
    index = (data / "index.jsonl").read_bytes()
    rows = [json.loads(line) for line in index.splitlines()]
    if not rows:
        raise ValueError("no trials")
    zids = np.flatnonzero(KEY == 19)
    if len(zids) != 1:
        raise ValueError("missing 400 ms knot")
    errors = []
    samples = []
    for pair, items in groupby(rows, key=lambda r: r["pair_id"]):
        first = {}
        targets = {}
        for row in items:
            path = (data / row["path"]).resolve()
            if (
                not path.is_relative_to(data.resolve())
                or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
            ):
                raise ValueError("invalid trial file")
            with np.load(path, allow_pickle=False) as f:
                sim = f["q"]
            restored = decompress(compress(sim))
            errors.append(np.max(np.abs(restored - sim)))
            t = np.array([row["decision_frame"]])
            if t[0] != 40 or row["fps"] != 50:
                raise ValueError("unexpected paired clock")
            history, raw = observation(restored, 50, t)
            mode = row["branch"]
            if mode in first:
                raise ValueError("duplicate branch")
            first[mode] = history
            z = project(raw, codec)
            pred = unproject(z, codec)
            np.testing.assert_equal(z.shape, (1, 64))
            if not np.isfinite(z).all():
                raise ValueError("invalid code")
            targets[mode] = np.array([raw[0, zids[0], 0], pred[0, zids[0], 0]]) * 100
        for x, y in zip(first["go"], first["stand"], strict=True):
            np.testing.assert_array_equal(x, y, err_msg=f"prior leaks in {pair}")
        samples.append([targets["go"], targets["stand"]])
    raw = np.array(samples)
    gaps = raw[:, 0] - raw[:, 1]
    return {
        "index_sha256": hashlib.sha256(index).hexdigest(),
        "codec_sha256": hashlib.sha256(codec_path.read_bytes()).hexdigest(),
        "pairs": len(raw),
        "prior_equal_all": True,
        "max_pack_abs": float(max(errors)),
        "go_minus_stand_400ms_local_x_cm": {
            key: {
                "mean": float(d.mean()),
                "min": float(d.min()),
                "positive": int((d > 0).sum()),
            }
            for key, d in zip(["raw", "decoded"], gaps.T, strict=True)
        },
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("codec", type=Path)
    args = ap.parse_args()
    print(json.dumps(check(args.data, args.codec), indent=2, allow_nan=False))
