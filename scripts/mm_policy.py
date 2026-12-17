"""G1 sim2sim diagnostic. Observations are logged, control state is simulated.
The test set supplies trajectories for scoring only. No objects, hands or hardware.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from deploy.sim2sim import obs
from deploy.sim2sim.sim_node import SimRobot, Tracker
from scipy.spatial.transform import Rotation

from aoc.codec import decode, encode
from aoc.evaluate import predict, restore, to_reference
from aoc.stream import Plan, Queue
from aoc.train import load
from scripts.mm_replay import ASSETS, ROOT, fk, ort_sessions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--predictions", type=Path, help="Aligned micro-model export")
    p.add_argument("--blocks", type=int, default=50)
    args = p.parse_args()
    torch.set_num_threads(1)
    f, y, split, src = load(args.data)
    cache = np.load(args.predictions) if args.predictions else None
    net = restore(args.checkpoint, f) if cache is None else None
    coeff = dict(np.load(args.data / "codec.npz"))
    x = np.load(args.data / "sft.npz")
    anchor = x["anchor"]
    ep = x["ep"]
    if cache is not None:
        test = np.where(split == 2)[0]
        if (
            not np.array_equal(cache["rows"], test)
            or not np.array_equal(cache["ep"], ep[test])
            or not np.array_equal(cache["frame"], x["frame"][test])
            or cache["delta"].shape != (len(test), 20, 47)
        ):
            raise ValueError("incompatible episode or frame indices")
    cfg = json.loads((ROOT / "g1_amber.json").read_text())
    robot = obs.Robot.from_dict(cfg["robot"])
    assert (
        cfg["goal_anchor"] == "reference"
        and cfg["goal_version"] == 2
        and obs.GOAL_K == 10
    )
    feed = {k: np.asarray(v, np.float32) for k, v in cfg["inputs"].items()}
    sim = SimRobot(ASSETS / "g1_amber.xml", robot)
    assert sim.model.nq == 36 and np.array_equal(sim.qadr, np.arange(7, 36))
    enc, dec = ort_sessions(ROOT / "policy.onnx")
    results = []
    for e in np.unique(ep[split == 2]):
        rows = np.where(ep == e)[0][: args.blocks]
        if not np.all(np.diff(x["frame"][rows]) == 6):
            raise ValueError("gap in decisions")
        if cache is None:
            gate, pred = predict(net, f, rows, coeff)
        else:
            index = np.searchsorted(test, rows)
            gate, pred = cache["gate"][index], cache["delta"][index]
        true = y[rows]
        pca = decode(encode(true, coeff)[:, :64], coeff)

        def convert(trajectory, rows=rows):
            return np.stack(
                [
                    fk(sim, to_reference(delta, anchor[i])[:, :35], anchor[i])
                    for i, delta in zip(rows, trajectory)
                ]
            )

        oracle = convert(true)
        first = anchor[rows[0]]
        init = np.r_[
            first[:3],
            Rotation.from_euler("xyz", first[3:6]).as_quat()[[3, 0, 1, 2]],
            first[6:],
        ]
        gt = np.concatenate(
            [
                fk(sim, np.tile(first, (20, 1)), first)[:1],
                oracle[:, :10].reshape(-1, 240),
            ]
        )
        options = [
            ("recorded", oracle),
            ("pca", convert(pca)),
            ("hold", convert(np.zeros_like(true))),
            ("predicted", convert(pred)),
        ]
        for mode, ref in options if cache is None else options[-1:]:
            sim.reset(init.copy(), np.zeros(35))
            tracker = Tracker(sim, gt)
            tracker.record(0)
            hist = obs.History(10)
            prev = np.zeros(29)
            queue = Queue(stride=10, channels=240)
            aborted = False
            for t in range(len(rows) * 10):
                k = t // 10
                if (
                    t % 10 == 0
                    and (mode != "predicted" or gate[k])
                    and not queue.offer(Plan(0, t, k, ref[k]))
                ):
                    raise ValueError("invalid proposal")
                win = queue.pop()
                if win is None:
                    aborted = True
                    break
                quat, gyro, j, dj = sim.measure()
                quat /= np.linalg.norm(quat)
                h = hist.push(obs.proprio_frame(robot, j, dj, quat, gyro, prev))
                goal = obs.goal_motion(win, robot.anchor_quat(quat, j))
                z = enc.run(
                    None,
                    {
                        "goal_mean": feed["goal_mean"],
                        "goal_var": feed["goal_var"],
                        "goal_motion": goal[None],
                    },
                )[0]
                prev = dec.run(
                    None,
                    {
                        "tanh": z,
                        "obs_history": h[None],
                        "obs_mean": feed["obs_mean"],
                        "obs_var": feed["obs_var"],
                        "morph": feed["morph"],
                    },
                )[0][0].astype(np.float64)
                for _ in range(robot.decimation):
                    sim.set_targets(robot.targets(prev))
                    sim.step()
                mujoco.mj_forward(sim.model, sim.data)
                if not tracker.record(t + 1):
                    break
            results.append(
                {
                    "source": str(src[rows[0]]),
                    "ep": int(e),
                    "mode": mode,
                    "ticks": len(tracker.rows) - 1,
                    "aborted": aborted,
                    "completed": not aborted and tracker.failed_at is None,
                    "mean_joint_rmse_rad": float(
                        np.mean([r["joint_err"] for r in tracker.rows])
                    ),
                    "mean_xy_m": float(
                        np.mean(
                            [
                                np.hypot(r["drift_along"], r["drift_across"])
                                for r in tracker.rows
                            ]
                        )
                    ),
                }
            )
    print(
        json.dumps(
            {
                "blocks": args.blocks,
                "decision_hz": 5,
                "delay_ms": 0,
                "checkpoint": (args.checkpoint or args.predictions).name,
                "results": results,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
