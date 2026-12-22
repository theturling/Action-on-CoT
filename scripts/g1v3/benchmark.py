"""Export aligned first-decision references for the v3 probe without reading pixels."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aoc.streams import sha256
from aoc.v3 import HAND_NAMES, Corpus
from scripts.g1v2.probe import plan
from scripts.train_v2 import check_pair


class References(Corpus):
    def example(self, r, *args, **kwargs):
        # Only the target builder skips the camera. Never pass this corpus
        # to training or evaluation. The job list still uses real camera clocks.
        return super().example({**r, "rgb": None}, *args, **kwargs)


def build(data, out):
    out.mkdir(exist_ok=True, parents=True)
    summary = {"index_sha256": sha256(data / "index.jsonl"), "splits": {}}
    tensors = defaultdict(list)
    for split in ("val", "test"):
        corpus = References(data, split)
        jobs, coverage = plan(corpus, 0)
        classes = defaultdict(Counter)
        for job, (group, row, t, idle, kind) in enumerate(jobs):
            if kind == "pair":
                samples = (
                    corpus.physical_pair(t) if group == "mm_pair" else corpus.pair_at(t)
                )
                check_pair(samples)
            else:
                samples = [corpus.example(row, t, kind)]
            classes[group][HAND_NAMES[int(samples[0]["hand_id"][0])]] += 1
            for x in samples:
                record = {
                    "split": split,
                    "job": job,
                    "group": group,
                    "episode": x["ep"],
                    "frame": x["frame"][0],
                    "kind": x["kind"],
                    "task": x["task"],
                    "phase": x["phase"][0],
                    "hand_id": x["hand_id"],
                    "q": x["prior"][0][0, -1, :29],
                    "hand_observed": x["hand_prior"][0, -1],
                    "hand_seen": x["hand_valid"][0, -1],
                }
                for key in (
                    "raw",
                    "z",
                    "hand_target",
                    "hand_target_valid",
                    "hand_cmd_target",
                    "hand_cmd_valid",
                ):
                    record[key] = x[key][0]
                for key, value in record.items():
                    tensors[key].append(value)
        summary["splits"][split] = {
            "jobs": len(jobs),
            "coverage": coverage,
            "hands_by_group": classes,
        }
    file = out / "benchmark-v3.npz"
    np.savez_compressed(file, **tensors)
    with np.load(file, allow_pickle=False) as z:
        for k, rows in tensors.items():
            if not np.array_equal(z[k], np.asarray(rows)):
                raise ValueError(f"export failed: {k}")
        summary.update(rows=len(z["job"]), sha256=sha256(file))
    (out / "benchmark-v3.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(build(a.data, a.out)["rows"])
