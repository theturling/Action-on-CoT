"""Compare matched step-900 interventions and check against the live simulations."""

import csv
import json

import numpy as np

from scripts.startup.cases import A, episodes, observations
from scripts.startup.score import OUT, interval


def main():
    modes = (
        "base",
        "anchor_fixed_residual",
        "anchor_replanned",
        "replanned_keep_base_xy",
        "base_use_replanned_xy",
    )
    ids = sorted(episodes("test"))
    raw = json.loads((OUT / "mediation.json").read_text())
    keyed = {(r["mode"], r["episode"]): r for r in raw}
    assert len(keyed) == len(raw) == len(ids) * len(modes)
    with (OUT / "timing.csv").open() as f:
        live = {
            (r["mode"], int(r["ep"])): r
            for r in csv.DictReader(f)
            if r["phase"] == "initial" and r["step"] == "900"
        }
    for e in ids:
        # Teacher offsets used for fixed replay must be identical to the live ones.
        q = observations(e, np.arange(20) * 2)["prior"][0][:, -1, :29]
        np.testing.assert_array_equal(q, A[f"p{e}"][:20, 6:])
        for mode, counterpart in [
            ("base", "paired"),
            ("anchor_replanned", "teacher_anchor"),
        ]:
            row, source = keyed[mode, e], live[counterpart, e]
            assert row["max_abs_reproduction"] <= 1e-6
            for field in ("along_cm", "joint_rad"):
                np.testing.assert_allclose(row[field], float(source[field]), atol=1e-5)
            assert row["ok"] == (source["passed"] == "True")
    scores = {}
    metrics = ("along_cm", "forward_cm", "joint_rad")
    for mode in modes:
        rows = [keyed[mode, e] for e in ids]
        errors = [
            r["max_abs_reproduction"]
            for r in rows
            if r["max_abs_reproduction"] is not None
        ]
        scores[mode] = {
            "n": len(rows),
            "passed": sum(r["ok"] for r in rows),
            "completed": sum(r["complete"] for r in rows),
            "max_abs_reproduction": max(errors, default=None),
            **{k: interval([r[k] for r in rows]) for k in metrics},
        }
    deltas = {}
    for a, b in [(1, 0), (2, 1), (2, 0), (3, 2), (4, 0)]:
        x, y = modes[a], modes[b]
        deltas[x + "-" + y] = {
            k: interval([keyed[x, e][k] - keyed[y, e][k] for e in ids]) for k in metrics
        }
    (OUT / "mediation_summary.json").write_text(
        json.dumps(
            {
                "format": "mean, 2.5th and 97.5th percentiles of 10000 episode bootstraps",
                "scores": scores,
                "paired": deltas,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
