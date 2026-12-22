"""Paired trajectory-level checks. All deltas are intervention minus baseline."""

import json

import numpy as np

from aoc.streams import project
from scripts.startup.cases import CODEC, PLAN, A, D, ix
from scripts.startup.eval_cases import variant
from scripts.startup.score import OUT, G, decode_table, interval, norm, rms, truth


def by_episode(k, pred, ids):
    t, q = truth(ids, k)
    select = slice(None) if k == "natural" else slice(-1, None)
    pred = pred[:, select]
    t = t[:, select]
    q = q[:, select]
    u = t[..., 6, :2] * 100
    x = pred[..., 6, :2] * 100
    along = (x * u).sum(-1) / np.maximum(norm(u), 1e-8)
    a = t[..., 6, 21:] - q[..., 15:]
    arm = pred[..., 6, 21:] - q[..., 15:]
    return {
        "along": along.mean(1),
        "forward": x[..., 0].mean(1),
        "move": norm(x).mean(1),
        "error": norm(x - u).mean(1),
        "joint": rms((pred[..., 6:] - t[..., 6:]).reshape(len(ids), -1)),
        "arm": ((arm * a).mean(-1) / np.maximum(rms(a), 1e-8)).mean(1),
    }


def comparison(diff):
    return {"paired": interval(diff), "positive": int(np.sum(diff > 0)), "n": len(diff)}


def main():
    data = {
        str(i): decode_table(D / f"cache-{i}-test/features.npz", "z")
        for i in [900, 5000]
    }
    for h in ["clean", "recover"]:
        tables = [decode_table(D / f"fit{i}/offline.npz", h) for i in (42, 43, 44)]
        for i, table in enumerate(tables):
            data[h + str(i)] = table
    out = {}
    for k in data["5000"]:
        ids = sorted(data["5000"][k]["orig"])
        if k == "before":
            ids = [
                i
                for i in ids
                if PLAN[i]["events"]["before"] != PLAN[i]["events"]["start"]
            ]
        raw = {}
        meas = {}
        for tag, v in data.items():
            for mode, d in v[k].items():
                arr = np.stack([d[e] for e in ids])
                raw[tag, mode] = arr
                meas[tag, mode] = by_episode(k, arr, ids)
        for tag in ("clean", "recover"):
            for mode in data["5000"][k]:
                ms = [meas[tag + str(i), mode] for i in range(3)]
                meas[tag, mode] = {
                    f: np.mean([row[f] for row in ms], axis=0) for f in ms[0]
                }
        now = {}
        for (step, op), measures in meas.items():
            if step not in ("clean", "recover", "5000", "900"):
                continue
            if op in (
                "orig",
                "stall",
                "stall_view",
                "stall_q",
                "stall_prior",
                "stall_v",
                "stall_g",
                "stall_qhist",
                "no_velocity",
                "past_still",
                "swap_view",
                "swap_goal",
                "go",
                "stop",
                "stall_go",
                "stall_stop",
            ):
                now[step + "_" + op] = {
                    metric: interval(value) for metric, value in measures.items()
                }
        for test, ref in [("5000", "900"), ("clean", "5000"), ("recover", "clean")]:
            for op in ("orig", "stall"):
                if (test, op) not in meas:
                    continue
                now[f"{test}-{ref}_{op}"] = {
                    name: comparison(x - meas[ref, op][name])
                    for name, x in meas[test, op].items()
                }
        for tag in ("5000", "recover", "clean"):
            for left, right in [
                ("go", "stop"),
                ("stall_go", "stall_stop"),
                ("stall_view", "stall"),
                ("swap_view", "orig"),
                ("swap_goal", "orig"),
                ("stall_q", "stall"),
                ("stall_prior", "stall"),
                ("stall_v", "orig"),
                ("stall_qhist", "orig"),
                ("stall_g", "orig"),
            ]:
                if (tag, left) not in meas:
                    continue
                now[f"{tag}_{left}-{right}"] = {
                    name: comparison(x - meas[tag, right][name])
                    for name, x in meas[tag, left].items()
                }
        if k in ("start", "after", "idle"):
            stats = []
            for e in ids:
                s, d = variant(e, k, "orig")
                b, p = variant(e, k, "stall")
                q = s["prior"][0][-1, -1]
                sim = b["prior"][0][-1, -1]
                assert np.array_equal(s["rgb"], b["rgb"]) and s["task"] == b["task"]
                for f in (1, 2, 3):
                    np.testing.assert_array_equal(s["prior"][f], b["prior"][f])
                j = ix(e, k) // 2
                poses = A[f"p{e}"][j]
                t = A[f"r{e}"][j[-1], 19]
                stats.append(
                    [
                        norm(t[:2]) * 100,
                        norm(poses[-1, :2] - poses[0, :2]) * 100,
                        rms(q[29:41]),
                        rms(sim[29:41]),
                        rms((p - d)[-1, :12]),
                        norm(q[61:64] - sim[61:64]),
                    ]
                )
            now["context"] = dict(
                zip(
                    [
                        "future_xy_cm",
                        "past_xy_cm",
                        "leg_dq",
                        "sim_leg_dq",
                        "leg_delta_q",
                        "gravity_delta",
                    ],
                    np.mean(stats, 0).tolist(),
                )
            )
            # Independent paths are additive before execution. Verify this numerically.
            closure = (
                raw["5000", "orig"]
                + raw["5000", "stall"]
                - raw["5000", "stall_q"]
                - raw["5000", "stall_prior"]
            )
            now["max_interaction_xy_cm"] = float(
                np.abs(closure[:, -1, 6, :2]).max() * 100
            )
            now["max_interaction_joint_rad"] = float(
                np.abs(closure[:, -1, :, 6:]).max()
            )
        out[k] = now
    with np.load(D / "cache-5000-test/features.npz") as f:
        table = {key: i for i, key in enumerate(f["key"])}
        base = np.array([table[f"{e}:natural:orig"] for e in G["ep"]])
        zz = f["target"][base]
        np.testing.assert_allclose(zz, G["z"], atol=2e-4, rtol=2e-5)
        np.testing.assert_allclose(
            zz,
            project(G["raw"].reshape(-1, 10, 35), CODEC).reshape(zz.shape),
            atol=2e-4,
            rtol=2e-5,
        )
        out["match"] = {
            "natural_max_z": float(abs(zz - G["z"]).max()),
            "min_gate": float(f["gate"].min()),
        }
    (OUT / "paired.json").write_text(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
