"""Rebuild the selection and score tables using only archived CSVs and metadata."""

import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean, median

from scripts.recovery_eval import HORIZON, RELEASE, VERSIONS
from scripts.recovery_scores import CANDIDATES
from scripts.select_anchor import KINDS, SEEDS, TEST, VAL


def read(file):
    def parse(k, x):
        if x == "":
            return None
        if k in ("kind", "version", "stop", "prefix", "group"):
            return x
        return float(x)

    with file.open() as f:
        return [{k: parse(k, x) for k, x in r.items()} for r in csv.DictReader(f)]


def metrics(rows, full):
    valid = [r for r in rows if full or r["common_ticks"] == HORIZON]
    if not valid:
        raise ValueError("empty comparison")
    keys = ("joint", "arms", "xy", "wrist")
    if full:
        keys += ("heading", "joint_growth", "switch", "body_ref", "ref_demo", "end_xy")
    else:
        keys += (
            "initial_joint",
            "initial_gap",
            "first_joint",
            "last_joint",
            "gap",
            "last_gap",
            "proposal_gap",
            "proposal_error",
            "switch",
            "peak_arm_speed",
        )
    out = {
        "n": len(rows),
        "complete": sum(r["stop"] == "end" for r in rows),
        "n_scored": len(valid),
        "ticks": int(sum(r["ticks"] for r in rows)),
        "coverage": mean(r["ticks"] / r["planned"] for r in rows),
        **{key: mean(r[key] for r in valid) for key in keys},
    }
    if full:
        out["over360"] = sum(r["max_unwrapped"] > 360 for r in rows)
    else:
        out["pre_handover_failures"] = sum(r["ticks"] <= RELEASE for r in rows)
        for key in ("gap_return_s", "demo_return_s"):
            times = [r[key] for r in valid if r[key] is not None]
            out[key] = {
                "count": len(times),
                "median_if_returned": median(times) if times else None,
            }
    return out


def paired(rows, a, b, fields):
    def pick(v):
        return {
            (r["seed"], r["ep"], r.get("start"), r.get("sign")): r
            for r in rows
            if r["version"] == v and r["common_ticks"] > 0
        }

    x, y = pick(a), pick(b)
    if not x or x.keys() != y.keys():
        raise ValueError("inconsistent pairs")
    return {
        f: {
            "lower": sum(x[k][f] < y[k][f] for k in x),
            "n": len(x),
            "delta": mean(x[k][f] - y[k][f] for k in x),
        }
        for f in fields
    }


def split_stats(path, split):
    episodes = VAL if split == "val" else TEST
    versions = CANDIDATES if split == "val" else VERSIONS
    longs = read(path / f"{split}_long.csv")
    shorts = read(path / f"{split}_challenges.csv")
    grid = set(itertools.product(KINDS, SEEDS, episodes))
    for full, rows in [(True, longs), (False, shorts)]:
        ids = {}
        for r in rows:
            k = (r["kind"], r["seed"], r["ep"])
            if (
                k not in grid
                or r["version"] not in versions
                or (r["stop"] == "end" and r["ticks"] != r["planned"])
            ):
                raise ValueError("invalid split or duration")
            key = (*k, r.get("start"), r.get("sign"))
            records = ids.setdefault(key, {})
            if r["version"] in records:
                raise ValueError("duplicate replay")
            records[r["version"]] = r
        for k in grid:
            part = [key for key in ids if key[:3] == k]
            if full:
                if len(part) != 1:
                    raise ValueError("wrong long run count")
            else:
                starts = {key[-2] for key in part}
                if len(starts) != 3 or {key[-2:] for key in part} != set(
                    itertools.product(starts, (-1, 0, 1))
                ):
                    raise ValueError("need opposite signs and nominal for each start")
        for key, records in ids.items():
            batch = list(records.values())
            if (
                set(records) != set(versions)
                or len({r.get("prefix") for r in batch}) != 1
            ):
                raise ValueError("unmatched handover or missing method")
            if full:
                common = min(r["ticks"] for r in batch)
            else:
                other = ids[(*key[:-1], 0)]
                duration = min(r["ticks"] for r in [*batch, *other.values()])
                common = HORIZON if duration >= RELEASE + HORIZON else 0
            if any(r["common_ticks"] != common for r in batch):
                raise ValueError("unmatched horizon")
    out = {
        "runs": len(longs) + len(shorts),
        "ticks": int(sum(r["ticks"] for r in longs + shorts)),
    }
    for k in KINDS:
        lf = [r for r in longs if r["kind"] == k]
        sf = [r for r in shorts if r["kind"] == k]
        blocks = {
            "full": lf,
            "disturbed": [r for r in sf if r["sign"]],
            "nominal": [r for r in sf if not r["sign"]],
        }
        out[k] = {}
        for v in versions:
            item = {
                name: metrics([r for r in block if r["version"] == v], name == "full")
                for name, block in blocks.items()
            }
            if split == "test" and v in CANDIDATES:
                item["vs_clean"] = {
                    "full": paired(
                        lf, v, "clean", ("joint", "xy", "heading", "wrist", "switch")
                    ),
                    "disturbed": paired(
                        blocks["disturbed"],
                        v,
                        "clean",
                        ("joint", "arms", "gap", "last_gap", "peak_arm_speed"),
                    ),
                }
            out[k][v] = item
    return out


def choose(val):
    """Use validation only. Maximize completions then minimize post-error joint RMSE."""

    def key(k, v):
        a = val[k][v]
        return (
            -a["full"]["complete"],
            -a["disturbed"]["complete"],
            a["disturbed"]["joint"],
            a["full"]["joint"],
        )

    return {k: min(CANDIDATES, key=lambda v, k=k: key(k, v)) for k in KINDS}


def save(path, val_only=False):
    v = split_stats(path, "val")
    selected = choose(v)
    print("validation", selected)
    report = {"selected": selected, "val": v}
    if not val_only:
        test = split_stats(path, "test")
        report["test"] = test
        for k in KINDS:
            for mode in VERSIONS:
                m = test[k][mode]
                print(
                    k,
                    mode,
                    m["full"]["complete"],
                    *[
                        round(m[b][key], 4)
                        for b, key in [
                            ("full", "joint"),
                            ("full", "xy"),
                            ("disturbed", "joint"),
                            ("disturbed", "gap"),
                            ("nominal", "joint"),
                        ]
                    ],
                )
    file = path / ("validation.json" if val_only else "summary.json")
    file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/recovery"))
    p.add_argument("--val-only", action="store_true")
    args = p.parse_args()
    save(args.out, args.val_only)
