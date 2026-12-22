"""Replay the first three decisions after reset, holding live residual anchors constant."""

import json

import numpy as np

from aoc.streams import unproject
from scripts.startup.cases import CODEC, PLAN, A, D, episodes, observations


def test_trigger(q):
    root = D / "live-5000-5"
    episodes_here = [
        e for e in episodes("test") if (root / f"{e}-initial-base.json").exists()
    ]
    if not episodes_here:
        return
    results = []
    for src in ("wbt", "box"):
        ids = [e for e in episodes_here if PLAN[e]["source"] == src]
        if not ids:
            continue
        for k in (1, 2, 3):
            requests = []
            info = []
            for e in ids:
                with np.load(root / f"{e}-initial-base.npz") as f:
                    sensor = f["sensor"][: k + 1]
                    anchor = sensor[-1, -1, :29].copy()
                    original = float(unproject(f["z"], CODEC)[k, 6, 0] * 100)
                with np.load(D / "sim" / f"{e}-initial-hold.npz") as f:
                    still = f["sensor"][: k + 1]
                stamp = np.arange(k + 1) * 2
                for op in (
                    "rerun",
                    "freeze",
                    "idle_view",
                    "hold_history",
                    "zero_speed",
                    "pose_only",
                    "fixed_initial",
                    "both_fixed",
                ):
                    body = sensor.copy()
                    if op == "hold_history":
                        body = still.copy()
                    if op == "zero_speed":
                        body[:, :, 29:58] = 0
                    if op == "pose_only":
                        body[:] = sensor[-1, -1]
                        body[:, :, 29:58] = 0
                    if op in ("fixed_initial", "both_fixed"):
                        body[:] = sensor[0, -1]
                        body[:, :, 29:58] = 0
                    sample = observations(e, stamp, body)
                    x, v, _, _ = sample["prior"]
                    x[~v] = 0
                    if op in ("freeze", "both_fixed"):
                        sample["rgb"][:] = sample["rgb"][0].copy()
                    if op == "idle_view":
                        j = PLAN[e]["events"]["idle"]
                        sample["rgb"] = observations(e, 2 * (j - k) + stamp)["rgb"]
                    requests.append((sample, anchor, "base"))
                    info.append(
                        {
                            "ep": e,
                            "task": src,
                            "time_ms": k * 200,
                            "op": op,
                            "original_cm": original,
                            "label_cm": float(A[f"r{e}"][k, 19, 0] * 100),
                        }
                    )
            for j in range(0, len(requests), 40):
                segment = requests[j : j + 40]
                for row, (z, gate) in zip(
                    info[j : j + 40], q.decide(segment), strict=True
                ):
                    y = unproject(z[None], CODEC)[0, 6]
                    results.append(
                        {
                            **row,
                            "forward_cm": float(y[0] * 100),
                            "lateral_cm": float(y[1] * 100),
                            "gate": gate,
                        }
                    )
    print("trigger", len(results), "observations", flush=True)
    (D / "trigger.json").write_text(json.dumps(results, allow_nan=False, indent=1))
