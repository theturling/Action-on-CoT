"""Recompute the action-head overfit and amplitude ablation summaries."""

import json
from pathlib import Path

import numpy as np


def summarise(root):
    first, second = [
        json.loads((root / (k + ".json")).read_text())
        for k in ["sampling", "sampling-middle"]
    ]
    for key in ["train", "val"]:
        if first[key] != second[key]:
            raise ValueError("unpaired populations")
    warm = json.loads((root / "head16.json").read_text())
    if warm["keys"] != first["train"][:8] + first["train"][160:168]:
        raise ValueError("different overfit keys")
    full = list(map(json.loads, (root / "overfit.jsonl").read_text().splitlines()))
    assert [row["step"] for row in full] == list(range(20))
    result = {
        "full_by_pass": [],
        "n_train_episodes": len({x[0] for x in first["train"]}),
        "n_val_episodes": len({x[0] for x in first["val"]}),
        "comparison": {},
    }
    for j in range(5):
        chunk = full[j * 4 : j * 4 + 4]
        result["full_by_pass"].append(
            {
                k: float(np.mean([r["metrics"]["all"][k] for r in chunk]))
                for k in ["joint", "xy_error", "move", "true_move"]
            }
        )
    for policy in ["natural", "quarter", "third", "balanced"]:
        table = result["comparison"][policy] = {}
        for mode in ["warm", "zero", "residual", "residual_xy"]:
            selected = [
                r
                for r in first["rows"] + second["rows"]
                if r["mode"] == mode and r["policy"] == policy
            ]
            assert [r["seed"] for r in selected] == [42, 43, 44]
            rows = [r["metrics"]["320"] for r in selected]
            values = {"fast_fraction": [x["fast_rate"] for x in selected]}
            for name in ["output_sd", "true_sd"]:
                values[name] = [x[name] for x in rows]
            for scope in ["all", "fast", "slow"]:
                for key in (
                    "joint",
                    "move",
                    "true_move",
                    "xy_error",
                    "pca_floor",
                    "hold",
                ):
                    values[scope + "_" + key] = [x[scope][key] for x in rows]
            table[mode] = {
                k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
                for k, v in values.items()
            }
    return result


if __name__ == "__main__":
    root = Path("results/p0")
    (root / "summary.json").write_text(
        json.dumps(summarise(root), indent=2, allow_nan=False) + "\n"
    )
