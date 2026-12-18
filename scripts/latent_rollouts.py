"""G1 MuJoCo action comparison. Logged inputs and anchors. No hardware interfaces."""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from deploy.sim2sim import obs
from deploy.sim2sim.sim_node import Tracker
from scipy.spatial.transform import Rotation

from aoc.latent import EXEC, KEY, absolute, active_plan, hold, interpolate, segments
from scripts.fit_latents import KINDS, Codec, load_cases
from scripts.mm_latent import Body


def rollout(
    b,
    initial,
    gt,
    payload,
    native,
    delay,
    yaw,
    save=False,
    pitch=0.0,
    refresh=1,
    sense=None,
    observe=None,
):
    sim, r = b.sim, b.r
    rotation = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler(
        "xyz", initial[3:6]
    )
    if pitch:
        rotation = rotation * Rotation.from_euler("y", pitch, degrees=True)
    init = np.r_[initial[:3], rotation.as_quat()[[3, 0, 1, 2]], initial[6:]]
    sim.reset(init, np.zeros(35))
    tracker = Tracker(sim, gt)
    tracker.record(0)
    hist = obs.History(10)
    prev = np.zeros(29)
    wrist, foot, targets, trace = [], [], [], []
    skipped = set()
    expired = False
    for t in range(len(gt) - 1):
        if sense is not None and sense(t, sim, payload) is False:
            skipped.add(t // 10)
        active = active_plan(t, delay, skipped)
        if active is None:
            expired = True
            break
        k, j = active
        quat, gyro, q, dq = sim.measure()
        quat /= np.linalg.norm(quat)
        h = hist.push(obs.proprio_frame(r, q, dq, quat, gyro, prev))
        torso = r.anchor_quat(quat, q)
        if native:
            z = payload[k, j][None]
        else:
            if refresh != 1:
                # Hold the last observed torso rotation error, not the absolute orientation.
                predicted = payload[k, j, 128:132]
                if t % refresh == 0:
                    residual = obs.quat_mul(torso, obs.quat_inv(predicted))
                torso = obs.quat_mul(residual, predicted)
            goal = obs.goal_motion(payload[k, j : j + 10], torso)
            z = b.encode(goal[None])
        if save:
            trace.append((h.copy(), torso.copy(), z[0].copy()))
        prev = b.decode(z, h[None])[0].astype(np.float64)
        cmd = r.targets(prev)
        targets.append(cmd)
        for _ in range(r.decimation):
            sim.set_targets(cmd)
            sim.step()
        mujoco.mj_forward(sim.model, sim.data)
        pos = sim.bodies_pose()[0] - gt[t + 1, 58:100].reshape(14, 3)
        wrist.append(np.linalg.norm(pos[[10, 13]], axis=1).mean())
        foot.append(np.linalg.norm(pos[[3, 6]], axis=1).mean())
        ok = tracker.record(t + 1)
        if observe is not None:
            observe(t, k, j, sim, tracker.rows[-1], wrist[-1], foot[-1])
        if not ok:
            break
    rows = tracker.rows[1:]
    if not rows:
        return {
            "completed": False,
            "ticks": 0,
            "planned": len(gt) - 1,
            "expired": True,
            "skipped": len(skipped),
        }, trace
    drift = np.array([np.hypot(m["drift_along"], m["drift_across"]) for m in rows])
    result = {
        "completed": tracker.failed_at is None and not expired,
        "ticks": len(rows),
        "planned": len(gt) - 1,
        "xy_m": float(drift.mean()),
        "end_xy_m": float(drift[-1]),
        "joint_rad": float(np.mean([m["joint_err"] for m in rows])),
        "heading_deg": float(
            np.rad2deg(np.mean([abs(m["heading_err"]) for m in rows]))
        ),
        "wrist_m": float(np.mean(wrist)),
        "foot_m": float(np.mean(foot)),
        "target_step_rad": float(np.abs(np.diff(targets, axis=0)).mean())
        if len(targets) > 1
        else 0.0,
    }
    if sense is not None:
        result.update(expired=expired, skipped=len(skipped))
    return result, trace


def views(a, path, kind, seed):
    if seed is None:
        idx = np.flatnonzero(a["split"] == 2)
    else:
        p = dict(np.load(path / f"{kind}_{seed}.npz"))
        ids = np.searchsorted(a["rows"], p["rows"])
        if not np.array_equal(a["rows"][ids], p["rows"]):
            raise ValueError("invalid prediction file")
        choose = a["split"][ids] == 2
        idx = ids[choose]
        if not p["gate"][choose].all():
            raise ValueError(
                "missing event; cannot silently replay an unissued command"
            )
    ref = a["ref"][idx]
    if kind == "raw":
        return idx, ref, False
    if kind == "raw_hold":
        return idx, hold(ref[:, :EXEC]), False
    if kind == "knots_hold":
        return idx, hold(interpolate(ref[:, KEY])[:, :EXEC]), False
    if kind == "static":
        return idx, np.zeros_like(ref), False
    c = Codec(path, kind)
    if not np.array_equal(c.rows, a["rows"]):
        raise ValueError("misaligned codes")
    z = c.z[idx] if seed is None else p["z"][choose]
    return (
        idx,
        np.concatenate([c.unpack(z[i : i + 256]) for i in range(0, len(z), 256)]),
        c.mm,
    )


def run(args, b, a, kind, seed):
    idx, blocks, native = views(a, args.path, kind, seed)
    rec = []
    ids = a["ep"][idx]
    for e in np.unique(ids):
        local = np.flatnonzero(ids == e)
        if args.video_only and e not in args.video_only:
            continue
        if not np.all(np.diff(a["frame"][idx[local]]) == 6):
            raise ValueError("non-contiguous proposals")
        for start, stop in segments(len(local), args.blocks):
            ix = local[start:stop]
            anchor = a["anchor"][idx[ix]]
            truth = b.fk(absolute(a["ref"][idx[ix], :10], anchor), anchor)
            gt = np.concatenate([truth[0, :1], truth[:, 1:].reshape(-1, 240)])
            payload = (
                blocks[ix]
                if native
                else b.fk(absolute(blocks[ix], anchor), anchor)[:, 1:]
            )
            for delay, yaw in args.conditions:
                result, _ = rollout(b, anchor[0], gt, payload, native, delay, yaw)
                rec.append(
                    {
                        "kind": kind,
                        "seed": seed,
                        "ep": int(e),
                        "start": int(start),
                        "delay_ms": 20 * delay,
                        "yaw_deg": yaw,
                        **result,
                    }
                )
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kinds", nargs="+", default=KINDS)
    p.add_argument("--seeds", type=int, nargs="+", default=[-1])
    p.add_argument("--blocks", type=int, default=50)
    p.add_argument("--conditions", nargs="+", default=["0,0", "5,0", "5,10"])
    p.add_argument("--video-only", action="store_true")
    args = p.parse_args()
    args.conditions = [tuple(map(int, s.split(","))) for s in args.conditions]
    torch.set_num_threads(1)
    b = Body()
    a = load_cases(args.path)
    if args.video_only:
        d = np.load(args.path.parent.parent / "data/mix/sft.npz")
        args.video_only = set(d["ep"][d["split"] == 2])
    args.out.mkdir(exist_ok=True, parents=True)
    for kind in args.kinds:
        for seed in args.seeds:
            t = time.monotonic()
            rec = run(args, b, a, kind, None if seed == -1 else seed)
            name = kind + ("_oracle" if seed == -1 else f"_{seed}")
            (args.out / (name + ".json")).write_text(
                json.dumps(rec, allow_nan=False) + "\n"
            )
            print(
                name,
                len(rec),
                sum(r["completed"] for r in rec),
                round(time.monotonic() - t, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
