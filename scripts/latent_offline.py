"""Shared test population and identical decoder inputs for counterfactual comparisons."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from deploy.sim2sim import obs

from aoc.latent import absolute, clock, segments
from aoc.model import Tiny
from aoc.train import get_batch, load
from scripts.fit_latents import KINDS, Codec, load_cases
from scripts.latent_rollouts import rollout, views
from scripts.mm_latent import Body


def metrics(b, a, idx, x, native):
    """Evaluate on the first 20 timestamps. Offline anchor for z error is the recorded torso."""
    ref = a["ref"][idx]
    dense = a["dense"][idx]
    ideal = a["keys"][idx]
    out = {}

    def err(prefix, d):
        u = np.abs(d).mean((1, 2))
        out[prefix + "_mae"] = float(u.mean())
        out[prefix + "_p95_window"] = float(np.percentile(u, 95))

    if native:
        z = x
    else:
        d = x[:, :20] - ref[:, :20]
        err("joint_rad", d[:, :, 6:])
        err("arm_rad", d[:, :, 21:])
        err("leg_rad", d[:, :, 6:18])
        out["end_joint_rad"] = float(abs(d[:, -1, 6:]).mean())
        out["root_m"] = float(np.linalg.norm(d[:, :, :3], axis=-1).mean())
        out["yaw_rad"] = float(np.abs(d[:, :, 5]).mean())
        out["preview_joint_rad"] = float(np.abs(x[:, 20:, 6:] - ref[:, 20:, 6:]).mean())
        out["qd_rad_s"] = float(
            abs(np.diff(d[:, :, 6:], axis=1, prepend=0.0) * 50).mean()
        )
        zz = []
        for i in range(0, len(idx), 96):
            p = a["anchor"][idx[i : i + 96]]
            rows = absolute(x[i : i + 96], p)
            st = b.fk(rows, p)
            # Only for counterfactual evaluation. No future logged state is used by the policy.
            gold = b.fk(absolute(ref[i : i + 96], p), p)
            g = b.goals(st, anchor_rot=gold[:, :20, 128:132])
            zz.append(b.encode(g.reshape(-1, 670)).reshape(-1, 20, 32))
        z = np.concatenate(zz)
    err("native_dense", z - dense)
    err("native_10", z - ideal)
    out["native_high_motion_mae"] = float(
        abs(z - dense)[abs(ref[:, :20, 6:]).mean((1, 2)) > 0.04].mean()
    )
    out["n"] = len(idx)
    out["episodes"] = len(np.unique(a["ep"][idx]))
    return out


def offline(args, b, a):
    rows = []
    for kind in args.kinds:
        for seed in [None, 42, 43, 44] if kind in KINDS else [None]:
            idx, x, native = views(a, args.path, kind, seed)
            out = metrics(b, a, idx, x, native)
            row = {"kind": kind, "seed": seed, **out}
            print(
                kind,
                seed,
                out.get("joint_rad_mae"),
                out["native_dense_mae"],
                flush=True,
            )
            rows.append(row)
    return rows


def trace(args, b, a):
    """Physical history from online dense oracle, shared by all candidate commands."""
    d = np.load(args.path.parent.parent / "data/mix/sft.npz")
    episodes = np.unique(d["ep"][d["split"] == 2])
    out = []
    for e in episodes:
        ix = np.flatnonzero(a["ep"] == e)
        for i, j in segments(len(ix), 50):
            indices = ix[i:j]
            p = a["anchor"][indices]
            st = b.fk(absolute(a["ref"][indices], p), p)
            gt = np.concatenate([st[0, :1], st[:, 1:11].reshape(-1, 240)])
            result, h = rollout(b, p[0], gt, st[:, 1:], False, 5, 0, True)
            if not result["completed"]:
                raise ValueError("oracle track failed")
            for t, (history, torso, _) in enumerate(h):
                k, offset = clock(t, 5)
                out.append((indices[k], offset, history, torso))
    i, j, h, q = map(np.stack, zip(*out))
    np.savez(args.path / "history.npz", idx=i, age=j, h=h, q=q, rows=a["rows"][i])
    return {"ticks": len(i), "trajectories": len(episodes), "slices": len(out) // 500}


def paired(args, b, a):
    cache = dict(np.load(args.path / "history.npz"))
    ticks = cache["idx"]
    age = cache["age"]
    if not np.array_equal(a["rows"][ticks], cache["rows"]):
        raise ValueError("invalid trace")

    def labels(idx, x, native):
        take = np.searchsorted(idx, ticks)
        if not np.array_equal(idx[take], ticks):
            raise ValueError("unmatched trace")
        if native:
            return x[take, age]
        used, index = np.unique(take, return_inverse=True)
        anchor = a["anchor"][idx[used]]
        ref = b.fk(absolute(x[used], anchor), anchor)[:, 1:]
        goals = np.stack(
            [
                obs.goal_motion(ref[k, j : j + 10], q)
                for k, j, q in zip(index, age, cache["q"])
            ]
        )
        return b.encode(goals)

    base = labels(*views(a, args.path, "raw", None))
    h = cache["h"]
    y = b.decode(base, h)
    rows = []
    for kind in args.kinds:
        for seed in [None, 42, 43, 44] if kind in KINDS else [None]:
            z = labels(*views(a, args.path, kind, seed))
            pred = b.decode(z, h)
            err = abs(pred - y) * b.r.action_scale
            rows.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "ticks": len(ticks),
                    "cmd_rad": float(err.mean()),
                    "cmd_leg_rad": float(err[:, :12].mean()),
                    "cmd_arm_rad": float(err[:, 15:].mean()),
                    "cmd_rad_p95": float(np.percentile(err.mean(1), 95)),
                    "z_mae": float(abs(z - base).mean()),
                }
            )
            print(kind, seed, rows[-1]["cmd_rad"], flush=True)
    return rows


def benchmark(args, b, a):
    data = args.path.parent.parent / "data/mix"
    fields, _, split, _ = load(data)
    i = np.where(split == 2)[0][0]
    index = np.searchsorted(a["rows"], np.load(data / "sft.npz")["rows"][i])
    inputs, prior = get_batch(fields, [i], "cpu", "full")
    anchor = a["anchor"][index : index + 1]
    history = np.load(args.path / "history.npz")
    h = history["h"][:1]
    q = history["q"][0]
    report = []
    for kind in args.kinds:
        c = Codec(args.path, kind)
        model = Tiny(fields["mean"], fields["std"], payload=c.z.shape[1])
        ck = torch.load(
            args.path / f"{kind}_42.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(ck["net"])
        model.eval()
        durations = []
        with torch.inference_mode():
            for j in range(125):
                t = time.perf_counter_ns()
                _, z, _ = model(inputs["task"], inputs["rgb"], prior)
                t1 = time.perf_counter_ns()
                x = c.unpack(z.numpy())
                if not c.mm:
                    st = b.fk(absolute(x, anchor), anchor)[0, 1:]
                t2 = time.perf_counter_ns()
                if c.mm:
                    raw = x[:, 0]
                else:
                    raw = b.encode(obs.goal_motion(st[:10], q)[None])
                b.decode(raw, h)
                end = time.perf_counter_ns()
                if j >= 25:
                    durations.append(
                        [
                            (t1 - t) / 1e6,
                            (t2 - t1) / 1e6,
                            (end - t2) / 1e6,
                            (end - t) / 1e6,
                        ]
                    )
        report.append(
            {
                "kind": kind,
                "n": len(durations),
                "ms_p50_p95": dict(
                    zip(
                        ("tiny", "unpack_and_fk", "mm_from_prepared_history", "sum"),
                        np.percentile(durations, [50, 95], axis=0).T.tolist(),
                    )
                ),
            }
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kinds", nargs="+", default=KINDS)
    p.add_argument(
        "--mode", choices=["offline", "trace", "paired", "benchmark"], required=True
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    b = Body()
    a = load_cases(args.path)
    t = time.monotonic()
    results = {
        "offline": offline,
        "trace": trace,
        "paired": paired,
        "benchmark": benchmark,
    }[args.mode](args, b, a)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(args.mode, time.monotonic() - t)
