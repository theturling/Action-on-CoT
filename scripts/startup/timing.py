"""Audit execution, command sensitivity, and onset timing on paired MuJoCo traces."""

import json
from pathlib import Path

import numpy as np

from aoc.streams import unproject
from scripts.startup.cases import CODEC, PLAN, A, D, episodes
from scripts.startup.score import OUT, export, interval, norm


def first(sequence, threshold):
    ids = np.flatnonzero(sequence >= threshold)
    return float((ids[0] + 1) * 0.02) if len(ids) else None


def evaluate(e, step, mode, phase="initial"):
    folder = D / ("sim" if not step else f"live-{step}-5")
    path = folder / f"{e}-{phase}-{mode}"
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as f:
        x = f["pos"][:, :2] - f["initial"][:2]
        gt = f["demo"][:, :2] - f["initial"][:2]
        t = f["trace"]
        u = gt[-1] / max(norm(gt[-1]), 1e-8)
        along = 100 * x @ u
        ref = 100 * gt @ u
        error = norm(x - gt[: len(x)]) * 100
        assert len(t) == len(x) == meta["ticks"]
        assert abs(meta["along"] - along[-1]) < 1e-3
        np.testing.assert_allclose(
            t[:, 0],
            np.mean((f["pos"][:, 7:] - f["demo"][: len(x), 6:]) ** 2, axis=1) ** 0.5,
            atol=1e-5,
        )
        # MM tracks body index 7. Our direct displacement uses the free joint.
        np.testing.assert_allclose(t[-1, 1], meta["end_xy_m"], atol=1e-5)
        np.testing.assert_allclose(t[:, 1].mean(), meta["xy_m"], atol=1e-5)
        start = first(along, 10)
        label = first(ref, 10)
        row = {
            "ep": e,
            "task": PLAN[e]["source"],
            "step": step,
            "phase": phase,
            "mode": mode,
            "completed": meta["completed"],
            "passed": meta["success"],
            "along_cm": float(along[-1]),
            "goal_cm": float(ref[-1]),
            "onset_s": start,
            "demo_onset_s": label,
            "dt_s": start - label if label is not None and start is not None else None,
            "abs_dt_s": abs(start - label)
            if label is not None and start is not None
            else None,
            "max_cm": float(norm(x).max() * 100),
            "track_cm": float(error.mean()),
            "end_error_cm": float(error[-1]),
            "tracker_delta_cm": float(t[-1, 1] * 100 - error[-1]),
            "joint_rad": meta["joint_rad"],
            "s": meta["ticks"] * 0.02,
            "skip": meta["skipped"],
        }
        if step:
            refs = unproject(f["z"], CODEC)[:, 6, 0] * 100
            row["gate_min"] = float(f["gate"].min())
            row["proposal0_cm"] = float(refs[0])
            row["proposal400_cm"] = float(refs[2])
            row["proposal600_cm"] = float(refs[3])
        else:
            refs = np.empty(0)
    return row, {
        "pos": np.round(along, 2).tolist(),
        "ref": np.round(ref.astype(float), 2).tolist(),
        "cmd": np.round(refs.astype(float), 3).tolist(),
    }


def aggregate(rows):
    out = {}
    for src in ("all", "wbt", "box"):
        r = [i for i in rows if src == "all" or i["task"] == src]
        dt = [i["dt_s"] for i in r if i["dt_s"] is not None]
        out[src] = {
            "n": len(r),
            "complete": sum(i["completed"] for i in r),
            "earlier": sum(t < -1e-6 for t in dt),
            "reached10": len(dt),
            "earlier_400ms": sum(t < -0.4001 for t in dt),
            "later_400ms": sum(t > 0.4001 for t in dt),
            "mae_s": float(np.mean(np.abs(dt))) if dt else None,
            "mae_ci": interval(np.abs(dt)) if dt else None,
            "dt_s": interval(dt) if dt else None,
            "over20": sum(i["along_cm"] > i["goal_cm"] + 20 for i in r),
            "close20": sum(i["completed"] and i["end_error_cm"] <= 20 for i in r),
            "false10": sum(i["max_cm"] >= 10 for i in r),
            "success": sum(i["passed"] for i in r),
            "skips": sum(i["skip"] for i in r),
            "min_gate": min(i.get("gate_min", 1.0) for i in r),
        }
        for key in (
            "along_cm",
            "goal_cm",
            "track_cm",
            "end_error_cm",
            "joint_rad",
            "proposal0_cm",
            "proposal400_cm",
            "proposal600_cm",
            "max_cm",
        ):
            if key in r[0]:
                out[src][key] = interval([i[key] for i in r])
    return out


def main():
    cfg = (
        [(0, "hold"), (0, "oracle"), (900, "base")]
        + [
            (900, m)
            for m in ["paired", "teacher_prior", "teacher_anchor", "teacher_both"]
        ]
        + [
            (5000, m)
            for m in [
                "base",
                "teacher_anchor",
                "teacher_prior",
                "teacher_both",
                "oracle_xy",
                "oracle_legs",
                "clean",
                "recover",
                "go",
                "stop",
                "recover_go",
                "recover_stop",
                "freeze",
                "idle_frame",
                "zero_speed",
                "fixed_initial",
            ]
        ]
    )
    output = {}
    traces = {}
    trials = []
    by = {}
    for step, m, phase in (
        [(s, m, "initial") for s, m in cfg]
        + [(0, "hold", "idle")]
        + [(5000, m, "idle") for m in ["base", "clean", "recover"]]
    ):
        rows = []
        key = f"{step}_{m}" if phase == "initial" else f"idle_{m}"
        for e in episodes("test"):
            row, t = evaluate(e, step, m, phase)
            rows.append(row)
            trials.append(row)
            if phase == "initial":
                entry = traces.setdefault(
                    e,
                    {
                        "ref": t["ref"],
                        "task": PLAN[e]["source"],
                        "label": np.round(
                            A[f"r{e}"][:20, 19, 0].astype(float) * 100, 3
                        ).tolist(),
                    },
                )
                np.testing.assert_allclose(entry["ref"], t["ref"], atol=0.011)
                entry[key] = {
                    "pos": t["pos"],
                    "cmd": t["cmd"],
                    "onset": row["onset_s"],
                    "demo": row["demo_onset_s"],
                    "end": row["end_error_cm"],
                    "done": row["completed"],
                }
        output[key] = aggregate(rows)
        by[key] = rows
    paired = {}
    for first_label, second_label in [
        ("900_paired", "900_base"),
        ("900_teacher_prior", "900_paired"),
        ("900_teacher_anchor", "900_paired"),
        ("900_teacher_both", "900_paired"),
        ("900_teacher_prior", "900_teacher_anchor"),
        ("5000_go", "5000_stop"),
        ("5000_freeze", "5000_base"),
        ("5000_idle_frame", "5000_freeze"),
        ("5000_zero_speed", "5000_base"),
        ("5000_fixed_initial", "5000_base"),
        ("5000_recover_go", "5000_recover_stop"),
        ("5000_recover", "5000_clean"),
        ("5000_recover", "5000_base"),
        ("5000_base", "900_base"),
        ("5000_teacher_prior", "5000_base"),
        ("5000_teacher_anchor", "5000_base"),
        ("5000_teacher_prior", "5000_teacher_anchor"),
        ("idle_recover", "idle_clean"),
    ]:
        diff = {}
        for stat in (
            "along_cm",
            "end_error_cm",
            "track_cm",
            "joint_rad",
            "max_cm",
            "passed",
            "dt_s",
            "abs_dt_s",
        ):
            x = [
                a[stat] - b[stat]
                for a, b in zip(by[first_label], by[second_label], strict=True)
                if a[stat] is not None and b[stat] is not None
            ]
            if x:
                diff[stat] = {
                    "interval": interval(x),
                    "positive": int(sum(i > 0 for i in x)),
                    "n": len(x),
                }
        paired[first_label + "-" + second_label] = diff
    export("timing.csv", trials)
    (OUT / "timing.json").write_text(
        json.dumps({"scores": output, "paired": paired}, allow_nan=False, indent=1)
    )
    raw = json.dumps(traces, allow_nan=False, separators=(",", ":"))
    (D / "traces.json").write_text(raw)
    (D / "inspect.html").write_text(
        Path(__file__).with_name("view.html").read_text().replace("__TRACE__", raw)
    )


if __name__ == "__main__":
    main()
