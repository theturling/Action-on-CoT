"""Pair cached residuals and stationary-plan offsets, verify against full forwards."""

import json

import numpy as np

from aoc.streams import project, unproject
from scripts.startup.cases import CODEC, D, episodes
from scripts.startup.diagnose import by_episode, comparison
from scripts.startup.score import OUT, interval


def run(step, kind):
    with np.load(D / f"cache-{step}-test/features.npz") as f:
        index = {key: i for i, key in enumerate(f["key"])}
        ids = sorted(episodes("test"))
        indices = {
            s: [index[f"{e}:{kind}:{s}"] for e in ids] for s in ("orig", "stall")
        }
        q, z = f["q"], f["z"]
    offset = {}
    for s, ii in indices.items():
        pose = np.pad(q[ii], ((0, 0), (0, 0), (6, 0)))
        offset[s] = project(
            np.repeat(pose[..., None, :], 10, axis=2).reshape(-1, 10, 35), CODEC
        ).reshape(len(ids), 4, 64)
    views = {
        "orig": ("orig", "orig"),
        "stall": ("stall", "stall"),
        "stall_q": ("orig", "stall"),
        "stall_prior": ("stall", "orig"),
    }
    values = {}
    check = []
    for op, (sensor, anchor) in views.items():
        mixed = z[indices[sensor]] + (offset[anchor] - offset[sensor])
        if step == 5000:
            measured = z[[index[f"{e}:{kind}:{op}"] for e in ids]]
            check.append(float(abs(mixed - measured).max()))
            np.testing.assert_allclose(mixed, measured, atol=2e-4, rtol=2e-5)
        values[op] = by_episode(kind, unproject(mixed, CODEC), ids)
    summary = {
        s: {k: interval(x) for k, x in vals.items()} for s, vals in values.items()
    }
    for name, op in [
        ("restore_input_only", "stall_q"),
        ("restore_anchor_only", "stall_prior"),
    ]:
        summary[name] = {
            k: comparison(x - values["stall"][k]) for k, x in values[op].items()
        }
    if check:
        summary["max_z_discrepancy"] = max(check)
    return summary


if __name__ == "__main__":
    results = {
        step: {k: run(step, k) for k in ("start", "after", "idle")}
        for step in (900, 5000)
    }
    (OUT / "cross.json").write_text(json.dumps(results, indent=1, allow_nan=False))
    for key, cases in results.items():
        row = cases["start"]
        print(
            key,
            [row[k]["along"][0] for k in ("stall", "stall_prior", "stall_q", "orig")],
            row["restore_input_only"]["along"],
            row["restore_anchor_only"]["along"],
        )
