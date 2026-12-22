"""Independently reread every packed pose, derive every 10 Hz PCA label and verify RGB."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from aoc.streams import records, unproject
from aoc.v2 import decompress, images, part


def inspect(job):
    root, rs = job
    c = dict(np.load(root / "codec.npz", allow_pickle=False))
    counts = defaultdict(Counter)
    for r in rs:
        q = decompress(part(root, r["pose"]))
        hz, n = r["fps"], r["frames"]
        fp = hashlib.sha256(
            np.rint(q[:, 7:] * 10000).astype("<i2").tobytes()
        ).hexdigest()
        if q.shape != (n, 36) or fp != r["hash"]:
            raise ValueError(r["episode"])
        sample, raw = records(q, c, hz)
        z = sample["z"]
        reconstructed = unproject(z, c)
        if not np.isfinite(reconstructed).all() or z.shape != (len(raw), 64):
            raise ValueError(r["episode"])
        valid = len(raw) - 6
        if valid < 1:
            raise ValueError("incomplete sequence")
        ids = sample["frame"][:valid]
        tot = Counter(
            poses=n,
            labels=len(raw),
            segments=1,
            sequence_starts=(valid + 1) // 2 if r.get("rgb") else valid,
            joint_sum=float(
                np.sqrt(
                    np.square(reconstructed[:, :, 6:] - raw[:, :, 6:]).mean((1, 2))
                ).sum(dtype="d")
            ),
            xy_sum=float(
                np.linalg.norm(reconstructed[:, 6, :2] - raw[:, 6, :2], axis=1).sum(
                    dtype="d"
                )
            ),
            hold_joint_sum=float(
                np.sqrt(
                    np.square(q[sample["frame"], None, 7:] - raw[:, :, 6:]).mean((1, 2))
                ).sum(dtype="d")
            ),
            hold_xy_sum=float(np.linalg.norm(raw[:, 6, :2], axis=1).sum(dtype="d")),
        )
        for event in ("start", "go", "reach", "stop", "idle"):
            for t in r.get(event, []):
                if t < ids[0] or t > ids[-1] or t % (hz // 5):
                    raise ValueError("invalid event")
                i = (t - ids[0]) // (hz // 10)
                if event == "go" and (
                    raw[i, 6, 0] <= 0.1 or abs(raw[i, 6, 1]) >= 0.045
                ):
                    raise ValueError("wrong GO label")
        if r.get("rgb"):
            # Prepacked JPEGs start at the original episode. The local
            # expander starts at a retained segment, including trimmed starts.
            extra = r["rgb"][0].startswith("rgb-extra/")
            start = r["offset_frame"]
            if (
                hz != 30
                or start < 0
                or start + n > r["original_frames"]
                or (start and not extra)
            ):
                raise ValueError("inconsistent camera")
            m = ((n if extra else r["original_frames"]) - 1) // 6
            buf = part(root, r["rgb"])
            off = np.frombuffer(buf, "<u4", count=m + 1)
            if (
                off[-1] != len(buf)
                or off[0] != 4 * (m + 1)
                or (off[1:] <= off[:-1]).any()
            ):
                raise ValueError("invalid camera offsets")
            used = (n - 1) // 6
            # PIL actually decodes each retained JPEG. Do not count trimmed tails.
            for i in range(0, used, 500):
                images(root, r["rgb"], np.arange(i, min(i + 500, used)))
            tot["camera_frames"] = used
        for group in (r["group"], r["split"], "total"):
            counts[group].update(tot)
    return counts


def audit(root, workers):
    root = root.resolve()
    groups = defaultdict(Counter)

    def chunks():
        rows = []
        with (root / "index.jsonl").open() as fp:
            for l in fp:
                rows.append(json.loads(l))
                if len(rows) == 160:
                    yield root, rows
                    rows = []
        if rows:
            yield root, rows

    with ProcessPoolExecutor(workers) as pool:
        for i, b in enumerate(pool.map(inspect, chunks())):
            for k, v in b.items():
                groups[k].update(v)
            if i % 50 == 0:
                print("segments verified", groups["total"]["segments"], flush=True)
    for v in groups.values():
        for k in ["joint", "xy", "hold_joint", "hold_xy"]:
            v[k + "_mean"] = v.pop(k + "_sum") / v["labels"]
    print(dict(groups["total"]))
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, default=Path("qa.json"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.write_text(json.dumps(audit(a.data, a.workers), indent=2) + "\n")
