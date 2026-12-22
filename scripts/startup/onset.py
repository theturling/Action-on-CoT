"""Compare the first actions, actual body state, and matched demonstration after reset."""

import json

import numpy as np

from aoc.streams import unproject
from scripts.startup.cases import CODEC, PLAN, A, D, episodes, observations
from scripts.startup.score import OUT, export, interval, rms


def series(e, step, mode):
    folder = D / (f"live-{step}-5" if step else "sim")
    with np.load(folder / f"{e}-initial-{mode}.npz") as f:
        cmd = unproject(f["z"], CODEC)[:, 6, 0] if step else np.zeros(20)
        live = f["sensor"][:4, -1]
        x = np.concatenate((np.zeros((1, 2)), f["pos"][:30, :2] - f["initial"][:2]))
        goal = f["demo"][-1, :2] - f["initial"][:2]
        unit = goal / np.linalg.norm(goal)
        along = 100 * (x[::10] @ unit)
        recorded = observations(e, 2 * np.arange(4))["prior"][0][:, -1]
        assert np.allclose(recorded[:, :29], A[f"p{e}"][:4, 6:])
        dev = rms(live[:, :12] - recorded[:, :12])
        for i in range(4):
            yield {
                "ep": e,
                "source": PLAN[e]["source"],
                "step": step,
                "mode": mode,
                "time_ms": i * 200,
                "forward_cm": float(cmd[i] * 100),
                "ref_forward_cm": float(A[f"r{e}"][i, 19, 0] * 100),
                "along_cm": float(along[i]),
                "leg_offset_rad": float(dev[i]),
                "leg_speed_rad_s": float(rms(live[i, 29:41])),
                "ref_leg_speed_rad_s": float(rms(recorded[i, 29:41])),
            }


def main():
    rows = []
    summary = {}
    for step, mode in [
        (0, "hold"),
        (900, "base"),
        (5000, "base"),
        (5000, "go"),
        (5000, "stop"),
        (5000, "freeze"),
        (5000, "fixed_initial"),
    ]:
        group = [v for e in episodes("test") for v in series(e, step, mode)]
        rows.extend(group)
        for ms in range(0, 800, 200):
            g = [r for r in group if r["time_ms"] == ms]
            assert len(g) == 16
            summary[f"{step}_{mode}_{ms}"] = {
                k: interval([r[k] for r in g]) for k in list(g[0])[5:]
            }
    export("onset.csv", rows)
    (OUT / "onset.json").write_text(json.dumps(summary, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
