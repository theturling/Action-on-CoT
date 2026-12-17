"""Aggregate matched ablations by seed, keeping test and validation separate."""

import json
from pathlib import Path

import numpy as np

R = Path("results")


def stats(rows):
    return {
        k: {
            "mean": float(np.mean([r[k] for r in rows])),
            "sd": float(np.std([r[k] for r in rows])),
        }
        for k in rows[0]
    }


def main():
    report = {"validation": {}, "test": {}, "simulation": {}}
    for k in ["full", "latest", "no_prior", "no_rgb", "no_language", "pq"]:
        paths = [R / "ablation" / f"{k}.json"] + [
            R / "repeats" / f"{k}_{i}.json" for i in [43, 44]
        ]
        rows = [json.loads(p.read_text()) for p in paths]
        if [r["seed"] for r in rows] != [42, 43, 44] or len(
            {
                (r["steps"], r["batch"], r["device"], r["train"], r["validation"])
                for r in rows
            }
        ) != 1:
            raise ValueError("unmatched conditions")
        report["validation"][k] = stats([r["metrics"] for r in rows])
    test = json.loads((R / "test.json").read_text())
    for k in ["continuous", "pq"]:
        report["test"][k] = stats(
            [r["metrics"] for r in test["models"] if r["kind"] == k]
        )
    report["test"]["copy"] = test["copy"]
    sim = json.loads((R / "mm_policy.json").read_text())
    for k in ["recorded", "pca", "hold", "predicted"]:
        rows = [r for r in sim["results"] if r["mode"] == k]
        report["simulation"][k] = {
            name: float(np.mean([r[name] for r in rows]))
            for name in ("mean_xy_m", "mean_joint_rmse_rad")
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
