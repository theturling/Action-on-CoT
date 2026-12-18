"""Compute per-rollout scores and paired time courses from MM traces."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.recovery_eval import COLUMNS, HORIZON, RELEASE, VERSIONS
from scripts.select_anchor import KINDS, SEEDS, TEST, VAL
from scripts.summarize_anchors import drift_trace, write_csv

CANDIDATES = ("replay", "bridge")


def joint_rms(delta):
    return np.sqrt(np.mean(np.square(delta), axis=-1))


def sustained(x, threshold, steps=10):
    if len(x) < steps:
        return None
    hits = np.flatnonzero(
        np.convolve((x <= threshold).astype(int), np.ones(steps, int), "valid") == steps
    )
    return float(hits[0] + 1) / 50 if len(hits) else None


def trace(base, r):
    prefix = "full" if r["start"] is None else f"{r['start']}_{r['sign']}"
    with np.load(base / f"{r['ep']}_{prefix}.npz") as a:
        if tuple(a["columns"]) != COLUMNS:
            raise ValueError("incorrect scorer")
        x = {key: a[key] for key in a.files if key != "columns"}
    n = r["ticks"]
    q = x["qpos"][:, 7:]
    err = q - x["target"][:n]
    if (
        len(q) != n
        or not np.isfinite(x["metrics"]).all()
        or len(x["target"]) != r["planned"]
    ):
        raise ValueError("bad rollout")
    np.testing.assert_allclose(joint_rms(err), x["metrics"][:, 0], atol=1e-10)
    if x.get("proposal") is not None:
        count = min(n - RELEASE, 10)
        np.testing.assert_allclose(
            x["proposal"][:count], x["ref"][RELEASE : RELEASE + count], atol=1e-7
        )
    return x


def full_scores(x, limit):
    v = x["metrics"]
    angle, start = drift_trace(v[:, -1], v[:, 1])
    m = v[:limit]
    swap = m[m[:, 11] > 0, 10]
    return {
        "common_ticks": limit,
        "joint": float(m[:, 0].mean()),
        "arms": float(
            joint_rms(x["qpos"][:limit, 22:] - x["target"][:limit, 15:]).mean()
        ),
        "xy": float(m[:, 1].mean()),
        "wrist": float(m[:, 3].mean()),
        "heading": float(m[:, 2].mean()),
        "joint_growth": float(m[-50:, 0].mean() - m[:50, 0].mean()),
        "switch": float(swap.mean()),
        "body_ref": float(m[:, 7].mean()),
        "ref_demo": float(m[:, 6].mean()),
        "max_unwrapped": float(np.abs(angle).max()),
        "end_xy": float(v[-1, 1]),
        "xy_half_start_s": start,
    }


def challenge(x, nominal, horizon):
    # Compare to both the demo and this same policy in the no-error branch.
    sl = slice(RELEASE, RELEASE + horizon)
    q = x["qpos"][:, 7:]
    clean = nominal["qpos"][:, 7:]
    j = x["metrics"][sl, 0]
    arms = joint_rms(q[sl, 15:] - x["target"][sl, 15:])
    gap = joint_rms(q[sl, 15:] - clean[sl, 15:])
    s = RELEASE - 1
    after = x["metrics"][sl]
    step = joint_rms(np.diff(q[s : RELEASE + horizon, 15:], axis=0)) * 50
    ps = x["proposal"][:, 15:]
    summary = {
        "common_ticks": horizon,
        "joint": float(j.mean()),
        "arms": float(arms.mean()),
        "xy": float(after[:, 1].mean()),
        "wrist": float(after[:, 3].mean()),
        "initial_joint": float(x["metrics"][s, 0]),
        "initial_gap": float(joint_rms(q[s, 15:] - clean[s, 15:])),
        "gap": float(gap.mean()),
        "last_gap": float(gap[-10:].mean()),
        "last_joint": float(j[-10:].mean()),
        "first_joint": float(j[:10].mean()),
        "proposal_gap": float(joint_rms(ps - nominal["proposal"][:, 15:]).mean()),
        "proposal_error": float(
            joint_rms(ps - x["target"][RELEASE : RELEASE + 10, 15:]).mean()
        ),
        "switch": float(after[0, 10]),
        "peak_arm_speed": float(step.max()),
        "gap_return_s": sustained(gap, 0.1),
        "demo_return_s": sustained(j, 0.15),
    }
    return summary, np.stack([j, arms, gap, step], axis=1)


def export(path, split, out, versions=None, kinds=KINDS, seeds=SEEDS):
    versions = versions or (CANDIDATES if split == "val" else VERSIONS)
    episodes = VAL if split == "val" else TEST
    shorts, longs = [], []
    curves = defaultdict(list)
    for k, s in itertools.product(kinds, seeds):
        paths = {v: path / split / f"{v}_{k}_{s}" for v in versions}
        by_key = defaultdict(dict)
        for v, base in paths.items():
            scores = json.loads((base / "scores.json").read_text())
            for r in scores:
                key = r["ep"], r["start"], r["sign"]
                if v in by_key[key] or r["ep"] not in episodes:
                    raise ValueError("duplicate or incorrect split")
                by_key[key][v] = r
        if len(by_key) != 30 or any(
            set(rows) != set(versions) for rows in by_key.values()
        ):
            raise ValueError("incomplete evaluation grid")
        for ep in episodes:
            full = by_key[(ep, None, None)]
            limit = min(r["ticks"] for r in full.values())
            for v, r in full.items():
                x = trace(paths[v], r)
                longs.append(
                    dict(
                        kind=k,
                        seed=s,
                        ep=ep,
                        version=v,
                        stop=r["stop"],
                        ticks=r["ticks"],
                        planned=r["planned"],
                        **full_scores(x, limit),
                    )
                )
                for i in range(50, limit + 1, 50):
                    curves[(k, v, "full", i)].append(
                        x["metrics"][i - 50 : i, [0, 1, 2, 3]].mean(axis=0)
                    )
            starts = sorted({t for e, t, sign in by_key if e == ep and t is not None})
            if len(starts) != 3:
                raise ValueError("wrong challenge count")
            for start in starts:
                lookup = {}
                for sign in (0, -1, 1):
                    records = by_key[(ep, start, sign)]
                    if len({r["prefix"] for r in records.values()}) != 1:
                        raise ValueError("pre-handover states are not identical")
                    for v, r in records.items():
                        lookup[(sign, v)] = trace(paths[v], r)
                for (sign, v), x in lookup.items():
                    r = by_key[(ep, start, sign)][v]
                    # Require 2 s from every candidate and its paired nominal.
                    # Keep failed prefixes in the counts, with blank error fields.
                    n = min(
                        len(lookup[(key, version)]["metrics"]) - RELEASE
                        for key in (0, sign)
                        for version in versions
                    )
                    a = {"common_ticks": 0}
                    if n >= HORIZON:
                        a, y = challenge(x, lookup[(0, v)], HORIZON)
                        for i in range(5, HORIZON + 1, 5):
                            curves[(k, v, "error" if sign else "nominal", i)].append(
                                y[i - 5 : i].mean(axis=0)
                            )
                    shorts.append(
                        dict(
                            kind=k,
                            seed=s,
                            ep=ep,
                            version=v,
                            start=start,
                            sign=sign,
                            prefix=r["prefix"],
                            stop=r["stop"],
                            ticks=r["ticks"],
                            planned=r["planned"],
                            **a,
                        )
                    )
    keys = dict.fromkeys(max(shorts, key=len))
    shorts = [{**keys, **r} for r in shorts]
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / f"{split}_long.csv", longs)
    write_csv(out / f"{split}_challenges.csv", shorts)
    data = []
    for (k, v, tag, i), samples in sorted(curves.items()):
        y = np.mean(samples, axis=0)
        full = tag == "full"
        data.append(
            {
                "kind": k,
                "version": v,
                "group": tag,
                "time_s": i / 50,
                "n": len(samples),
                "joint": y[0],
                "xy": y[1] if full else None,
                "heading": y[2] if full else None,
                "wrist": y[3] if full else None,
                "arms": None if full else y[1],
                "gap": None if full else y[2],
                "speed": None if full else y[3],
            }
        )
    write_csv(out / f"{split}_curves.csv", data)
    print(split, len(longs), len(shorts), len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, default=Path("runs/recovery"))
    p.add_argument("--out", type=Path, default=Path("results/recovery"))
    p.add_argument("--split", choices=("val", "test"), required=True)
    args = p.parse_args()
    export(args.path, args.split, args.out)
