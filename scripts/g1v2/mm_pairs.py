"""Package matched MorphMimic trials as a test-only G1 probe, outside the training index.

python -m scripts.g1v2.mm_pairs runs/kimodo_v2/release runs/v2/hub/mm_pairs.npz
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from aoc.streams import sha256
from aoc.v2 import MM_SOURCE, PROMPTS, observation, read_physical_pairs
from scripts.kimodo_v2.pack import read_pair


def build(root, output):
    index = root / "index.jsonl"
    summary = json.loads((root / "summary.json").read_text())
    groups = json.loads((root / "audit.json").read_text())["groups"]
    records = [json.loads(line) for line in index.read_text().splitlines()]
    rows = {(r["seed"], r["branch"]): r for r in records}
    accepted = [g for g in groups if g["accepted"]]
    digest = sha256(index)
    if (
        digest != summary["index_sha256"]
        or len(accepted) != summary["accepted_pairs"]
        or len(rows) != len(records)
        or len(rows) != 2 * len(accepted)
        or not accepted
    ):
        raise ValueError("inconsistent Kimodo release")
    ids, poses = [], []
    branches = ["go", "stand"]
    prompts = PROMPTS["test"][0]
    for group in accepted:
        seed = group["seed"]
        pair = read_pair(root, seed, rows, group)
        for mode, task in zip(branches, prompts, strict=True):
            row = rows[seed, mode]
            if row["task"] != task or row["source"] != MM_SOURCE:
                raise ValueError("unexpected probe task or source")
        q = [pair[mode] for mode in branches]
        # The probe scores the raw simulated endpoints in the local frame.
        x = [observation(v, 50, np.array([40]))[1][0, 6, 0] for v in q]
        if x[0] <= 0.03 or abs(x[1]) >= 0.01:
            raise ValueError(f"invalid local motion at the decision for {seed}")
        ids.append(rows[seed, "go"]["pair_id"])
        poses.append(q)
    # Serialize only actual qpos, labels and provenance. No reference or weights.
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        q=np.asarray(poses),
        pair_id=ids,
        branches=branches,
        tasks=prompts,
        fps=50,
        decision_frame=40,
        source=MM_SOURCE,
        split="test",
        index_sha256=digest,
    )
    buf.seek(0)
    read_physical_pairs(buf)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(buf.getbuffer())
    print(
        json.dumps(
            {"pairs": len(ids), "sha256": sha256(output), "index_sha256": digest}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.release, args.output)
