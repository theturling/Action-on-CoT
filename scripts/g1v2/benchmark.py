"""Export first-decision targets for independent checks of pair scores and PCA error."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aoc.streams import sha256, unproject
from aoc.v2 import Corpus
from scripts.g1v2.probe import pair_score, plan
from scripts.train_v2 import check_pair


def build(root, out):
    scores = {}
    payload = defaultdict(list)
    for split in ("val", "test"):
        data = Corpus(root, split)
        jobs, coverage = plan(data, 0)
        counts = defaultdict(list)
        for group, r, j, _, kind in jobs:
            if kind != "pair":
                continue
            simulated = group == "mm_pair"
            batch = data.physical_pair(j) if simulated else data.pair_at(j)
            check_pair(batch)
            raw = np.stack([x["raw"][0] for x in batch])
            z = np.stack([x["z"][0] for x in batch])
            q = batch[0]["prior"][0][0, -1, :29]
            for k, v in {
                "split": split,
                "group": group,
                "episode": r["episode"],
                "frame": batch[0]["frame"][0],
                "instructions": [x["task"] for x in batch],
                "q": q,
                "raw": raw,
                "z": z,
            }.items():
                payload[k].append(v)
            held = np.broadcast_to(np.r_[np.zeros(6), q], raw.shape)
            for name, pred in [
                ("hold", held),
                ("reconstructed", unproject(z, data.codec)),
            ]:
                metrics = pair_score(pred, raw, np.ones(2), q, physical=simulated)
                counts[group + "/" + name].append(metrics)
        scores[split] = {
            "eligible": coverage,
            "baselines_open_gate": {
                k: {
                    "n": len(v),
                    **{
                        m: float(np.mean([x[m] for x in v]))
                        for m in [
                            "both_pass",
                            "go_pass",
                            "wait_pass",
                            "gap_m",
                            "target_gap_m",
                            "gap_mae_m",
                        ]
                    },
                }
                for k, v in counts.items()
            },
        }
    np.savez_compressed(out / "benchmark.npz", **payload)
    scores["sha256"] = sha256(out / "benchmark.npz")
    (out / "benchmark.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.data, a.out)
