"""Pair the small-model optimization probes by seed, key and validation segment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(root, name):
    return [
        json.loads(x) for x in (root / name / "metrics.jsonl").read_text().splitlines()
    ]


def timeline(records):
    return [
        (r["step"], r["source"], r["ep"], r["frame"])
        for r in records
        if r["event"] == "train"
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/streams/ablation.json"))
    args = p.parse_args()
    summary = {}
    seeds = [42, 43, 44]
    for seed in seeds:
        ordering = timeline(read(args.root, f"latent_{seed}"))
        val = None
        for mode in ("latent", "pose", "duplex", "long", "extra"):
            rec = read(args.root, f"{mode}_{seed}")
            steps = timeline(rec)
            if mode not in ("long", "extra") and steps != ordering:
                raise ValueError("reordered training")
            first, last = {"long": (241, 1600), "extra": (1601, 3200)}.get(
                mode, (1, 240)
            )
            if [v[0] for v in steps] != list(range(first, last + 1)):
                raise ValueError("missing training steps")
            for d in rec:
                if d["event"] != "validation":
                    continue
                keys = [(r["ep"], r["frame"]) for r in d["per_sequence"]]
                if len(keys) != 48 or val is not None and keys != val:
                    raise ValueError("unmatched validation")
                val = keys
                name = mode if mode in ("latent", "pose") else "duplex"
                target = summary.setdefault(name + "_" + str(d["step"]), {})
                target[str(seed)] = d["mean"]
        summary.setdefault("order_sha256", {})[str(seed)] = hashlib.sha256(
            json.dumps(ordering).encode()
        ).hexdigest()
    means = {
        k: {
            m: float(np.mean([r[m] for r in v.values()]))
            for m in ("joint_rmse", "hold_rmse", "latent", "action_gate_rate")
        }
        for k, v in summary.items()
        if k != "order_sha256"
    }
    args.out.write_text(
        json.dumps(
            {"per_task_val": 24, "means": means, "values": summary},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for k, v in means.items():
        print(k, round(v["joint_rmse"], 6))


if __name__ == "__main__":
    main()
