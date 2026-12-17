"""Aggregate paired G1 trials. Never rank failed runs by their shorter error traces."""

import argparse
import json
from pathlib import Path

import numpy as np

REFERENCE = ("pca", "ae_full", "pca_ref", "ae_ref", "knots")
METRICS = (
    "joint_rad",
    "xy_m",
    "end_xy_m",
    "heading_deg",
    "wrist_m",
    "foot_m",
    "target_step_rad",
)


def average(records, keys):
    return {
        k: float(np.mean([r[k] for r in records]))
        for k in keys
        if records and k in records[0]
    }


def identify(r):
    return r.get("seed"), r["ep"], r["start"]


def stats(records):
    complete = [r for r in records if r["completed"]]
    if any(
        not 0 <= r["ticks"] <= r["planned"]
        or (r["completed"] and r["ticks"] != r["planned"])
        for r in records
    ):
        raise ValueError("inconsistent duration")
    expired = sum(bool(r.get("expired")) for r in records)
    return {
        "n": len(records),
        "complete": len(complete),
        "expired": expired,
        "tracker_fail": len(records) - len(complete) - expired,
        "median_observed_s": float(np.median([r["ticks"] * 0.02 for r in records])),
        "mean_fraction": float(np.mean([r["ticks"] / r["planned"] for r in records])),
        "complete_only": average(complete, METRICS),
    }


def summarize(root):
    def read(pattern):
        return [
            r
            for path in sorted(root.glob(pattern))
            for r in json.loads(path.read_text())
        ]

    off = read("offline*.json")
    paired = read("paired*.json")
    if len({(r["kind"], r["seed"]) for r in off}) != len(off):
        raise ValueError("duplicate offline measurement")
    kinds = sorted({r["kind"] for r in off if r["seed"] is not None})
    summary = {"kinds": kinds, "oracle": {}, "predicted": {}}
    for group, is_prediction in (("oracle", False), ("predicted", True)):
        for kind in sorted({r["kind"] for r in paired}):

            def selected(rows, kind=kind, pred=is_prediction):
                return [
                    r
                    for r in rows
                    if r["kind"] == kind and (r["seed"] is not None) == pred
                ]

            p = selected(paired)
            o = selected(off)
            if not p:
                continue
            if len(p) != (3 if is_prediction else 1) or any(
                r["ticks"] != 4500 for r in p
            ):
                raise ValueError("incomplete paired diagnostic")
            if kind != "raw" and (
                len(p) != len(o)
                or any(r["n"] != (658 if is_prediction else 3557) for r in o)
            ):
                raise ValueError("incomplete offline evaluation")
            summary[group][kind] = {
                "paired": average(
                    p, ("cmd_rad", "cmd_rad_p95", "cmd_arm_rad", "cmd_leg_rad", "z_mae")
                ),
                "offline": average(
                    o,
                    (
                        "joint_rad_mae",
                        "joint_rad_p95_window",
                        "end_joint_rad",
                        "qd_rad_s",
                        "root_m",
                        "yaw_rad",
                        "native_dense_mae",
                        "native_high_motion_mae",
                        "native_10_mae",
                    ),
                ),
            }
    summary["benchmark"] = {r["kind"]: r["ms_p50_p95"] for r in read("benchmark*.json")}
    trials = 0
    ticks = 0
    sections = (
        "sim",
        "policy",
        "full",
        "feedback",
        "closed",
        "body_full",
        "static0",
        "static50",
        "hold",
    )
    for section in sections:
        rows = read(section + "/*.json")
        trials += len(rows)
        ticks += sum(r["ticks"] for r in rows)
        groups = {}
        for r in rows:
            label = r["kind"]
            if section == "full" and r["seed"] is None:
                label += "_oracle"
            condition = (
                f"{r['delay_ms']}ms_{r['yaw_deg']}deg"
                if section in ("sim", "policy")
                else r.get("variant", "default")
            )
            groups.setdefault(condition, {}).setdefault(label, []).append(r)
        section_data = {}
        for condition, methods in groups.items():
            for name, rr in methods.items():
                if len({identify(r) for r in rr}) != len(rr):
                    raise ValueError(f"duplicate {section}/{condition}/{name}")
                section_data.setdefault(condition, {})[name] = stats(rr)
        summary[section] = section_data
        if section == "closed":

            def matched(data, names, variants):
                shared = set.intersection(
                    *[
                        {identify(r) for r in data[v][n] if r["completed"]}
                        for n in names
                        for v in variants
                    ]
                )
                return {
                    "n": len(shared),
                    "per_kind": {
                        n: {
                            v: average(
                                [r for r in data[v][n] if identify(r) in shared],
                                METRICS,
                            )
                            for v in variants
                        }
                        for n in names
                    },
                }

            summary["common_sim"] = matched(groups, REFERENCE, ["sim"])
            summary["common_factorial"] = matched(
                groups, REFERENCE, ["logged", "prior", "anchor", "sim"]
            )
    summary.update(trials=trials, ticks=ticks)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/latent"))
    root = p.parse_args().root
    summary = summarize(root)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(summary["trials"], summary["ticks"])
