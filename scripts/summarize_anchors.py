"""Export metric-only CSVs, or regenerate the paired analysis from those CSVs."""

import argparse
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.select_anchor import KINDS, SEEDS, TEST, select

METRICS = (
    "joint_rad",
    "xy_m",
    "heading_deg",
    "wrist_m",
    "foot_m",
    "local_body_m",
    "ref_demo_rad",
    "body_ref_rad",
)
PRIMARY = ("current", "absolute", "previous")


def condition(r, gain):
    if r["split"] == "val":
        return "val"
    if r["oracle"]:
        return "raw" if r["kind"] == "raw" else "codes"
    if r["mode"] == "previous_q" or r["mode"] == "absolute_yaw" or r["gain"] == 0:
        return "control"
    if r["mode"] == "previous" and r["gain"] != gain:
        raise ValueError("unselected gain in test")
    return {0: "fast", 100: "main", 180: "late"}[r["delay_ms"]]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    def parse(k, v):
        if k in ("split", "kind", "mode", "stop", "condition"):
            return v
        if v in ("True", "False"):
            return v == "True"
        if not v:
            return None
        return int(v) if v.isdigit() else float(v)

    with path.open() as f:
        return [{k: parse(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def matched_ticks(records):
    """Intersect *within* each seed/episode tuple before averaging, never across them."""
    groups = defaultdict(dict)
    for r in records:
        if r["condition"] == "main":
            g = groups[(r["seed"], r["ep"])]
            key = (r["kind"], r["mode"])
            if key in g:
                raise ValueError("duplicate replay")
            g[key] = r["ticks"]
    if any(set(g) != set(itertools.product(KINDS, PRIMARY)) for g in groups.values()):
        raise ValueError("incomplete 2 x 3 cohort")
    return {k: min(g.values()) for k, g in groups.items()}


def drift_trace(heading_rad, xy):
    """Continuous heading since aligned reset, and start of first sustained 0.5 m XY breach."""
    angle = np.rad2deg(np.unwrap(np.r_[0.0, heading_rad]))[1:]
    above = (xy > 0.5).astype(int)
    if len(above) < 50:
        return angle, None
    hits = np.flatnonzero(
        np.convolve(above, np.ones(50, dtype=int), mode="valid") == 50
    )
    return angle, float((hits[0] + 1) / 50) if hits.size else None


def export(raw, traces, out, gain):
    rows = []
    for f in sorted(raw.glob("*.json")):
        for r in json.loads(f.read_text()):
            rows.append(dict(condition=condition(r, gain), file=f.stem, **r))
    limits = matched_ticks(rows)
    series = []
    for r in rows:
        main = r["condition"] == "main"
        pair = (r["seed"], r["ep"])
        with np.load(traces / (r.pop("file") + ".npz")) as z:
            names = list(z["columns"])
            trace = z[str(r["ep"])]
        if not (
            len(trace) == r["ticks"]
            and np.isfinite(trace).all()
            and tuple(names[:8]) == METRICS
        ):
            raise ValueError("trace metadata mismatch")
        if r["completed"] and len(trace) != r["planned"]:
            raise ValueError("completed with missing ticks")
        for key, v in zip(METRICS, trace.mean(0)):
            if key in r and abs(r[key] - v) > 1e-10:
                raise ValueError("length or scorer mismatch")
            r.setdefault(key, float(v))
        r["coverage"] = r["ticks"] / r["planned"]
        r["switch_rad"] = float(
            trace[
                trace[:, names.index("switch")] > 0, names.index("ref_step_rad")
            ].mean()
        )
        angle, r["xy_half_m_1s_start_s"] = drift_trace(
            trace[:, names.index("signed_heading_rad")], trace[:, 1]
        )
        r["end_signed_unwrapped_deg"] = float(angle[-1])
        r["max_abs_unwrapped_deg"] = float(np.abs(angle).max())
        r["max_yaw_step_deg"] = float(np.abs(np.diff(np.r_[0.0, angle])).max())
        r["matched_ticks"] = limit = limits[pair] if main else None
        for i, key in enumerate(METRICS):
            r["matched_" + key] = float(trace[:limit, i].mean()) if main else None
            r["change_" + key] = (
                float(trace[limit - 50 : limit, i].mean() - trace[:50, i].mean())
                if main
                else None
            )
            r["first10_" + key] = (
                float(trace[:500, i].mean()) if len(trace) >= 500 else None
            )
        if main:
            for j in range(50, len(trace) + 1, 50):
                series.append(
                    dict(
                        kind=r["kind"],
                        mode=r["mode"],
                        seed=r["seed"],
                        ep=r["ep"],
                        second=j // 50,
                        paired=j <= limit,
                        signed_unwrapped_deg=float(angle[j - 50 : j].mean()),
                        **dict(zip(METRICS, trace[j - 50 : j].mean(0))),
                    )
                )
    write_csv(out / "episodes.csv", rows)
    write_csv(out / "seconds.csv", series)


def average(rows, keys, prefix=""):
    return {key: float(np.mean([r[prefix + key] for r in rows])) for key in keys}


def stats(rows):
    ended = [r for r in rows if r["completed"]]
    first10 = [r for r in rows if r["ticks"] >= 500]
    keys = METRICS + ("end_xy_m", "switch_rad", "target_step_rad")
    out = {
        "n": len(rows),
        "complete": len(ended),
        "stop": dict(Counter(r["stop"] for r in rows)),
        "coverage": average(rows, ["coverage"])["coverage"],
        "elapsed_mean_s": float(np.mean([r["ticks"] / 50 for r in rows])),
        "observed": average(rows, keys),
        "completed_only": average(ended, keys) if ended else None,
        "first10_n": len(first10),
        "first10": average(first10, METRICS, "first10_") if first10 else None,
    }
    if rows[0]["condition"] == "main":
        times = [
            r["xy_half_m_1s_start_s"]
            for r in rows
            if r["xy_half_m_1s_start_s"] is not None
        ]
        out["xy_half_m_1s"] = {
            "n": len(times),
            "median_start_s": float(np.median(times)) if times else None,
        }
        out["unwrapped_over_360"] = sum(r["max_abs_unwrapped_deg"] > 360 for r in rows)
        out["max_abs_unwrapped_deg"] = max(r["max_abs_unwrapped_deg"] for r in rows)
        out["matched"] = average(rows, METRICS, "matched_")
        out["matched_last_minus_first_second"] = average(rows, METRICS, "change_")
        out["available"] = {
            str(s): sum(r["ticks"] >= 50 * s for r in rows) for s in (10, 20, 30, 40)
        }
    return out


def index(r):
    name = r["kind"] + "_" + r["mode"]
    if r["condition"] in ("val", "raw", "control") and r["gain"] is not None:
        name += "_" + str(r["gain"])
    return name


def summary(rows, gain):
    limits = matched_ticks(rows)
    pairs = set(itertools.product(SEEDS, TEST))
    if set(limits) != pairs:
        raise ValueError("missing test replays")
    selection = select([r for r in rows if r["condition"] == "val"])
    if selection["gain"] != gain:
        raise ValueError("gain mismatch")
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if condition(r, gain) != r["condition"]:
            raise ValueError("misclassified result")
        groups[r["condition"]][index(r)].append(r)
    for tag in ("main", "fast", "late", "codes", "control", "raw"):
        oracle = tag in ("codes", "raw")
        if tag == "raw":
            expected = {
                "raw_" + m
                for m in (
                    "absolute",
                    "absolute_yaw_0.0",
                    "current",
                    "previous_0.0",
                    "previous_" + str(gain),
                )
            }
        elif tag == "control":
            expected = {
                kind + "_" + m
                for kind in KINDS
                for m in (
                    "absolute_yaw_0.0",
                    "absolute_yaw_" + str(gain),
                    "previous_0.0",
                    "previous_q_" + str(gain),
                )
            }
        else:
            expected = {k + "_" + m for k, m in itertools.product(KINDS, PRIMARY)}
        if expected != set(groups[tag]):
            raise ValueError("missing or extra method in " + tag)
        for batch in groups[tag].values():
            keys = {(r["seed"], r["ep"]) for r in batch}
            if len(batch) != len(keys) or keys != (
                {(None, e) for e in TEST} if oracle else pairs
            ):
                raise ValueError("inconsistent episode or seed set")
            if any(
                r["delay_ms"] != {"fast": 0, "late": 180}.get(tag, 100)
                or r["oracle"] != oracle
                for r in batch
            ):
                raise ValueError("incorrect timing or teacher setting")
    main = groups["main"]
    wins = {}
    for k in KINDS:

        def compare(mode, kind=k):
            return {(r["seed"], r["ep"]): r for r in main[kind + "_" + mode]}

        a = compare("absolute")
        for mode in ("current", "previous"):
            b = compare(mode)
            wins[k + "_abs_vs_" + mode] = {
                m: sum(a[i]["matched_" + m] < b[i]["matched_" + m] for i in pairs)
                for m in METRICS
            }
    return dict(
        runs=len(rows),
        ticks=sum(r["ticks"] for r in rows),
        gain=gain,
        matched_seconds={f"{k[0]}_{k[1]}": v / 50 for k, v in sorted(limits.items())},
        lower_error_pairs=wins,
        **{
            k: {name: stats(v) for name, v in sorted(g.items())}
            for k, g in sorted(groups.items())
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/anchor"))
    p.add_argument("--raw", type=Path)
    p.add_argument("--traces", type=Path)
    args = p.parse_args()
    gain = json.loads((args.out / "selection.json").read_text())["gain"]
    if bool(args.raw) != bool(args.traces):
        p.error("supply both --raw and --traces for a fresh export")
    if args.raw:
        export(args.raw, args.traces, args.out, gain)
    rows = read_csv(args.out / "episodes.csv")
    report = summary(rows, gain)
    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["runs"], report["ticks"])
    for name, r in report["main"].items():
        print(name, r["complete"], [round(v, 4) for v in r["matched"].values()])


if __name__ == "__main__":
    main()
