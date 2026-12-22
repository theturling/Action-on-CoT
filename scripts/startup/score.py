"""Score raw states (not PCA reconstructions) and bootstrap paired trials by episode."""

import csv
import json
from pathlib import Path

import numpy as np

from aoc.latent import KEY
from aoc.streams import unproject
from scripts.startup.cases import CODEC, META, PLAN, A, D, episodes, ix, observations

OUT = Path("results/startup")
G = dict(np.load("runs/status/test-ground.npz"))
assert KEY[6] == 19


def avg(x):
    return float(np.mean(x))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    return np.sqrt(np.mean(x**2, axis=-1))


def interval(values):
    x = np.asarray(values, dtype=float)
    b = np.random.default_rng(934).integers(len(x), size=(10000, len(x)))
    return [avg(x), *np.percentile(x[b].mean(1), [2.5, 97.5]).tolist()]


def export(name, rec):
    keys = list(dict.fromkeys(k for row in rec for k in row))
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rec)


def decode_table(path, field):
    with np.load(path) as f:
        y = unproject(f[field], CODEC)
        assert np.isfinite(y).all()
        out = {}
        for s, row in zip(f["key"], y):
            e, k, op = s.split(":")
            out.setdefault(k, {}).setdefault(op, {})[int(e)] = row
        return out


def truth(ids, k):
    if k == "natural":
        np.testing.assert_array_equal(ids, G["ep"])
        return G["raw"], G["present"]
    j = [ix(e, k) // 2 for e in ids]
    return np.stack([A[f"r{e}"][t][:, KEY] for e, t in zip(ids, j)]), np.stack(
        [observations(e, t * 2)["prior"][0][:, -1, :29] for e, t in zip(ids, j)]
    )


def contrast(x, y, t):
    # Contrast x vs baseline y with identical targets. Collapse decisions within each episode first.
    x0, y0, t0 = [u[..., 6, :2] * 100 for u in (x, y, t)]
    xq, yq, tq = [u[..., 6:] for u in (x, y, t)]

    def rm(z):
        return rms(z.reshape(len(z), -1))

    return {
        "change_xy_cm": interval(norm(x0 - y0).mean(1)),
        "change_forward_cm": interval((x0 - y0)[..., 0].mean(1)),
        "change_joint_rad": interval(rm(xq - yq)),
        "d_err_xy_cm": interval((norm(x0 - t0) - norm(y0 - t0)).mean(1)),
        "d_err_joint_rad": interval(rm(xq - tq) - rm(yq - tq)),
        "change_speed_cm": interval((norm(x0) - norm(y0)).mean(1)),
    }


def summarize(path, field, name, details, full):
    data = decode_table(path, field)
    out = {}
    for k, rows in data.items():
        ids = sorted(rows["orig"])
        sel = slice(None) if k == "natural" else slice(-1, None)
        t, q = truth(ids, k)
        t = t[:, sel]
        q = q[:, sel]
        gt = t[:, :, 6, :2] * 100
        u = gt / np.maximum(norm(gt)[..., None], 1e-8)
        gtarm = t[:, :, 6, 21:] - q[:, :, 15:]
        a_dir = gtarm / np.maximum(rms(gtarm)[..., None], 1e-8)
        pred = {
            mode: np.stack([values[i] for i in ids])[:, sel]
            for mode, values in rows.items()
        }
        scores = {}
        effects = {}
        for op, x in pred.items():
            if not full and op not in (
                "orig",
                "stall",
                "stall_view",
                "stall_go",
                "stall_stop",
                "swap_goal",
                "swap_view",
                "go",
                "stop",
                "recover_go",
                "recover_stop",
                "freeze",
                "idle_frame",
                "zero_speed",
                "fixed_initial",
            ):
                continue
            xy = x[:, :, 6, :2] * 100
            arm = x[:, :, 6, 21:] - q[:, :, 15:]
            vals = {
                "target_cm": norm(gt).mean(1),
                "move_cm": norm(xy).mean(1),
                "forward_cm": xy[..., 0].mean(1),
                "along_cm": (xy * u).sum(-1).mean(1),
                "err_cm": norm(xy - gt).mean(1),
                "joint_rad": rms((x[..., 6:] - t[..., 6:]).reshape(len(ids), -1)),
                "leg_rad": rms((x[..., 6:18] - t[..., 6:18]).reshape(len(ids), -1)),
                "target_arm_rad": rms(gtarm).mean(1),
                "arm_rad": rms(arm).mean(1),
                "arm_along_rad": (arm * a_dir).mean((-2, -1)),
                "arm_err_rad": rms(arm - gtarm).mean(1),
            }
            a = {n: avg(v) for n, v in vals.items()}
            a.update(
                episodes=len(ids),
                along_5=int(sum(vals["along_cm"] >= 5)),
                along_10=int(sum(vals["along_cm"] >= 10)),
                move_5=int(sum(vals["move_cm"] >= 5)),
                arm_along_04=int(sum(vals["arm_along_rad"] >= 0.04)),
            )
            scores[op] = a
            for i, e in enumerate(ids):
                details.append(
                    {
                        "run": name,
                        "case": k,
                        "op": op,
                        "episode": e,
                        "task": META[e]["source"],
                        **{h: round(float(v[i]), 7) for h, v in vals.items()},
                    }
                )
        for op, ref in [
            ("swap_goal", "orig"),
            ("swap_view", "orig"),
            ("swap_body", "orig"),
            ("freeze", "orig"),
            ("no_velocity", "orig"),
            ("past_still", "orig"),
            ("go", "stop"),
            ("stall_go", "stall_stop"),
            ("stall_goal", "stall"),
            ("stall_view", "stall"),
            ("stall_q", "stall"),
            ("stall_prior", "stall"),
            ("stall_v", "orig"),
            ("stall_g", "orig"),
            ("stall_qhist", "orig"),
            ("repeat", "orig"),
        ]:
            if op in pred and (
                full or op in ("stall_view", "stall_go", "swap_view", "go")
            ):
                effects[op + "__vs__" + ref] = contrast(pred[op], pred[ref], t)
        out[k] = {"scores": scores, "interventions": effects}
    return out


def rollouts():
    ids = sorted(episodes("test"))
    trials = []
    out = {}
    tables = {}
    for step, delay, phase, modes in [
        (0, 5, "initial", ["hold", "oracle"]),
        (0, 5, "idle", ["hold"]),
        (
            900,
            5,
            "initial",
            ["base", "paired", "teacher_prior", "teacher_anchor", "teacher_both"],
        ),
        (
            5000,
            5,
            "initial",
            [
                "base",
                "clean",
                "recover",
                "teacher_prior",
                "teacher_anchor",
                "teacher_both",
                "oracle_xy",
                "oracle_legs",
                "go",
                "stop",
                "recover_go",
                "recover_stop",
                "freeze",
                "idle_frame",
                "zero_speed",
                "fixed_initial",
            ],
        ),
        (5000, 5, "idle", ["base", "clean", "recover"]),
        (5000, 0, "initial", ["base"]),
    ]:
        folder = D / ("sim" if step == 0 else f"live-{step}-{delay}")
        for mode in modes:
            paths = [folder / f"{e}-{phase}-{mode}.json" for e in ids]
            if not all(p.exists() for p in paths):
                continue
            rows = []
            for e, p in zip(ids, paths):
                r = json.loads(p.read_text())
                assert (
                    r["delay"] == delay
                    and r["ep"] == e
                    and r["phase"] == phase
                    and r["mode"] == mode
                )
                with np.load(p.with_suffix(".npz")) as f:
                    ini = f["initial"][:2]
                    demo = f["demo"][:, :2] - ini
                    x = f["pos"][:, :2] - ini
                    assert len(x) == r["ticks"]
                    u = demo[-1] / max(np.linalg.norm(demo[-1]), 1e-8)
                    if not len(x):
                        raise ValueError(p)
                    r.update(
                        abs_lateral_cm=100 * abs(x[-1, 0] * u[1] - x[-1, 1] * u[0]),
                        demo_max_cm=100 * norm(demo).max(),
                        max_along_cm=100 * (x @ u).max(),
                        min_gate=np.min(f["gate"], initial=1.0)
                        if len(f["gate"])
                        else 1.0,
                    )
                    if phase == "initial":
                        k = PLAN[e]["events"]["start"]
                        a = f["z"]
                        r.update(
                            along2_cm=100 * x[min(99, len(x) - 1)] @ u,
                            first_20_s=float(
                                (np.flatnonzero(x @ u >= 0.2)[0] + 1) * 0.02
                            )
                            if (x @ u >= 0.2).any()
                            else None,
                        )
                        if len(a) > k:
                            r["own_start_plan_cm"] = float(
                                100 * norm(unproject(a[k : k + 1], CODEC)[0, 6, :2])
                            )
                rows.append(r)
                trials.append({"run": step, "source": PLAN[e]["source"], **r})
            label = f"{step}-{phase}-{mode}-{delay}"
            tables[label] = rows
            keys = [
                "cm",
                "along",
                "max_cm",
                "goal",
                "joint_rad",
                "end_xy_m",
                "abs_lateral_cm",
                "foot_m",
                "demo_max_cm",
                "max_along_cm",
                "along2_cm",
                "own_start_plan_cm",
            ]
            rec = {
                n: avg([r[n] for r in rows]) for n in keys if all(n in r for r in rows)
            }
            rec.update(
                n=len(rows),
                complete=sum(r["completed"] for r in rows),
                median_along=float(np.median([r["along"] for r in rows])),
                ci_along=interval([r["along"] for r in rows]),
                min_gate=float(min(r["min_gate"] for r in rows)),
            )
            if phase == "initial":
                rec["thresholds"] = {
                    n: sum(r["completed"] and r["along"] >= n for r in rows)
                    for n in (10, 20, 40)
                }
                rec["direction_and_track"] = sum(
                    bool(
                        r["success"]
                        and r["abs_lateral_cm"] < 20
                        and r["joint_rad"] < 0.20
                    )
                    for r in rows
                )
                for s in ("wbt", "box"):
                    part = [r for r in rows if PLAN[r["ep"]]["source"] == s]
                    rec[s] = {
                        "n": len(part),
                        "pass": sum(r["success"] for r in part),
                        "mean": avg([r["along"] for r in part]),
                    }
            else:
                rec["false"] = {
                    n: sum(r["max_cm"] >= n for r in rows) for n in (10, 20, 40)
                }
            out[label] = rec
    diffs = {}
    for a, series in tables.items():
        if not a.startswith("5000"):
            continue
        b = "5000-" + a.split("-")[1] + "-base-5"
        if a == b:
            b = "900-initial-base-5" if "initial" in a else "0-idle-hold-5"
        if b not in tables:
            continue
        diffs[a + "__vs__" + b] = {
            field: interval([r[field] - s[field] for r, s in zip(series, tables[b])])
            for field in ["along", "max_cm", "joint_rad", "end_xy_m"]
        }
    for first, second in [
        ("recover", "clean"),
        ("freeze", "idle_frame"),
        ("go", "stop"),
        ("recover_go", "recover_stop"),
        ("teacher_prior", "teacher_anchor"),
        ("oracle_xy", "oracle_legs"),
    ]:
        a, b = (f"5000-initial-{op}-5" for op in [first, second])
        if a in tables and b in tables:
            diffs[a + "__vs__" + b] = {
                field: interval(
                    [r[field] - s[field] for r, s in zip(tables[a], tables[b])]
                )
                for field in [
                    "along",
                    "max_cm",
                    "joint_rad",
                    "end_xy_m",
                    "abs_lateral_cm",
                    "success",
                ]
            }
    export("rollouts.csv", trials)
    return {"summaries": out, "paired": diffs}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    details = []
    results = {"simulation": rollouts(), "offline": {}}
    for step in (5000, 900):
        p = D / f"cache-{step}-test" / "features.npz"
        if p.exists():
            results["offline"][str(step)] = summarize(p, "z", str(step), details, True)
    for seed in (42, 43, 44):
        p = D / f"fit{seed}" / "offline.npz"
        if not p.exists():
            continue
        for key in ("clean", "recover"):
            name = f"{key}-{seed}"
            results["offline"][name] = summarize(p, key, name, details, False)
    if details:
        export("offline.csv", details)
    for name in ["probe", "factor", "swap", "exposure"]:
        results[name] = json.loads((D / (name + ".json")).read_text())
    train = list(map(json.loads, (D / "train.jsonl").read_text().splitlines()))
    results["validation"] = [
        {k: r[k] for k in ("step", "joint", "xy")}
        for r in train
        if r.get("event") == "validation"
    ]
    sp = json.loads((D / "scaleprobe.json").read_text())
    results["scaling"] = {}
    for n in [32, 128, 320]:
        for mode in ("zero", "residual"):
            pool = [s for s in sp["rows"] if s["mode"] == mode and s["n"] == n]
            assert len(pool) == 3
            results["scaling"][f"{mode}-{n}"] = {
                step: {
                    k: avg([s["result"][step][part][key] for s in pool])
                    for k, part, key in [
                        ("joint", "all", "joint"),
                        ("xy", "all", "xy_error"),
                        ("fast_xy", "fast", "xy_error"),
                    ]
                }
                for step in ["40", "160", "640"]
            }
    (OUT / "summary.json").write_text(
        json.dumps(results, indent=1, allow_nan=False) + "\n"
    )
    for k, v in results["simulation"]["summaries"].items():
        print(
            k,
            round(v["along"], 2),
            round(v["joint_rad"], 3),
            v.get("thresholds", v.get("false")),
        )


if __name__ == "__main__":
    main()
