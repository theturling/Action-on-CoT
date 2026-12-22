"""Recompute G1 v3 supervision from the released body and raw hand shards.

No network, camera decoder, model or GPU required. This checks agreement of the
published tracks, not the semantic correctness of the weak labels.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from aoc.streams import sha256
from aoc.v2 import decompress, part
from aoc.v3 import FORMAT, decode_latent, slots
from aoc.v3_phases import PhaseBook, lexicon
from scripts.g1v3.hands import decode_hand, hand_type, matches_pose
from scripts.g1v3.phases_build import body_codes, hand_codes, ticks, unpack


def inspect(root, row, book):
    hz = row["fps"]
    n = row["frames"]
    q = decompress(part(root, row["pose"]))
    if not (len(q) == n and np.isfinite(q).all() and matches_pose(row, q[:, 7:])):
        raise ValueError("pose mismatch")
    events, _ = book._span(row)
    phase = unpack(events, ticks(row))
    if not np.array_equal(phase[:, :2], body_codes(q, hz)):
        raise ValueError("base or arm label mismatch")
    stats = Counter(spans=1, frames=n, ticks=len(phase), changes=len(events))
    if row["simulated"]:
        if (
            hz != 50
            or phase[:, 2].any()
            or any(row.get(k) for k in ("hand", "hand_z", "rgb", "views"))
        ):
            raise ValueError("unexpected sensor modality or clock")
        stats["sim"] = 1
        return stats
    kind = row["hand_type"]
    if hz != 30 or kind != hand_type(row["source"]) or row["rgb"][2] != (n - 1) // 6:
        raise ValueError("hand type or camera clock mismatch")
    raw = decode_hand(part(root, row["hand"]), kind)
    x, mask = decode_latent(part(root, row["hand_z"]), n)
    for j, key in enumerate(("state", "cmd")):
        if not (
            np.array_equal(x[j], slots(raw[key], kind))
            and np.array_equal(mask[j], slots(raw[key + "_valid"], kind))
        ):
            raise ValueError("hand slot mismatch")
        stats[key + "_active"] = int(mask[j].sum())
    if not np.array_equal(phase[:, 2], hand_codes(raw, kind)):
        raise ValueError("hand stage mismatch")
    stats.update(
        {
            kind: 1,
            "real": 1,
            "real_frames": n,
            "real_ticks": len(phase),
            "rgb_5hz": row["rgb"][2],
        }
    )
    return stats


def check_rows(job):
    root, rows = job
    book = PhaseBook(root / "phases")
    stats = Counter()
    for row in rows:
        try:
            stats.update(inspect(root, row, book))
        except Exception as exc:
            raise ValueError(
                f"bad span: {row['episode']} at {row['offset_frame']}: {exc}"
            ) from exc
    return stats


def audit(root, workers):
    root = root.resolve()
    spec = json.loads((root / "v3.json").read_text())
    if spec["format"] != FORMAT or not 1 <= workers <= 32:
        raise ValueError("expected G1 v3 and 1 to 32 workers")
    for name, digest in spec["sha256"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256(p) != digest:
            raise ValueError(f"wrong release checksum: {name}")
    with (root / "index.jsonl").open() as f:
        rows = list(map(json.loads, f))
    book = PhaseBook(root / "phases")
    if len(rows) != len(book.spans) or len({r["hash"] for r in rows}) != len(rows):
        raise ValueError("duplicated span or missing phase metadata")
    if book.words != json.loads(json.dumps(lexicon())):
        raise ValueError("phase vocabulary differs from build")
    stats = Counter()
    if workers == 1:
        stats.update(check_rows((root, rows)))
    else:
        with ProcessPoolExecutor(workers) as pool:
            jobs = [(root, rows[i::workers]) for i in range(workers)]
            for item in pool.map(check_rows, jobs):
                stats.update(item)
    if stats["changes"] != len(book.labels_array):
        raise ValueError("phase event count mismatch")
    return dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(audit(args.data, args.workers), indent=2))
