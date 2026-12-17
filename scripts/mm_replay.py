"""G1 MuJoCo only. Compare known reference blocks before/after an offline WBT codec.
Run from the upstream MorphMimic checkout with both projects on PYTHONPATH.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
from deploy.sim2sim import obs
from deploy.sim2sim.sim_node import SimRobot, Tracker
from scipy.spatial.transform import Rotation

from aoc.codec import decode, dequantize, encode, quantize
from aoc.stream import Plan, Queue
from aoc.windows import orientation

ROOT = Path("outputs/morphmimic_policy")
ASSETS = Path("outputs/smoke/assets")
CLIP = ASSETS / "clips/g1_amber/walking_random_direction_R_001__A432.npz"


def ort_sessions(model):
    if (
        hashlib.sha256(model.read_bytes()).hexdigest()
        != "cf95194793e4732447f66432fc2381d82dd7c3d82c94da15ad074f2cfe295512"
    ):
        raise ValueError("different policy")
    ex = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(onnx.load(model)))

    def part(inputs, output):
        net = ex.extract_model(inputs, [output])
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        return ort.InferenceSession(
            net.SerializeToString(), opt, providers=["CPUExecutionProvider"]
        )

    return part(["goal_motion", "goal_mean", "goal_var"], "tanh"), part(
        ["tanh", "obs_history", "obs_mean", "obs_var", "morph"], "action_motion"
    )


def reference(body, origin, kind, c):
    anchor = body[origin]
    future = body[np.minimum(origin + np.arange(1, 21), len(body) - 1)]

    def rotate(a, yaw):
        x, y = a[:, 0].copy(), a[:, 1].copy()
        a[:, 0] = x * np.cos(yaw) - y * np.sin(yaw)
        a[:, 1] = x * np.sin(yaw) + y * np.cos(yaw)
        return a

    # Fixed hands are a nuisance channel, never sent to MM.
    hand = np.tile([1.0, 1.0, 1.0, 1.0, 1.0, 0.05] * 2, (20, 1))
    target = np.column_stack([rotate(future - anchor, -anchor[5]), hand])[None].astype(
        "f"
    )
    if kind == "raw":
        return future
    z = encode(target, c)[:, :64]
    if kind == "pq":
        z = dequantize(quantize(z, c["tables"]), c["tables"])
    return rotate(decode(z, c)[0, :, :35].copy(), anchor[5]) + anchor


def fk(sim, rows, anchor):
    """Produce only the fields consumed by goal_motion, using a separate FK state."""
    states = np.zeros((20, 240))
    d = mujoco.MjData(sim.model)
    quat = Rotation.from_euler("xyz", rows[:, 3:6]).as_quat()[:, [3, 0, 1, 2]]
    states[:, :29] = rows[:, 6:]
    states[:, 29:58] = np.diff(rows[:, 6:], axis=0, prepend=anchor[None, 6:]) / 0.02
    for i, row in enumerate(rows):
        d.qpos[:3] = row[:3]
        d.qpos[3:7] = quat[i]
        d.qpos[sim.qadr] = row[6:]
        mujoco.mj_kinematics(sim.model, d)
        states[i, 58:100] = d.xpos[sim.bodies].reshape(-1)
        states[i, 100:156] = d.xquat[sim.bodies].reshape(-1)
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codec", type=Path, required=True)
    ap.add_argument("--ticks", type=int, default=1262)
    args = ap.parse_args()
    c = dict(np.load(args.codec))
    cfg = json.loads((ROOT / "g1_amber.json").read_text())
    robot = obs.Robot.from_dict(cfg["robot"])
    if (
        cfg["goal_anchor"] != "reference"
        or cfg["goal_version"] != 2
        or not np.isclose(robot.control_dt, 0.02)
        or obs.GOAL_K != 10
    ):
        raise ValueError("different MM contract")
    feed = {k: np.asarray(v, np.float32) for k, v in cfg["inputs"].items()}
    sim = SimRobot(ASSETS / "g1_amber.xml", robot)
    a = np.load(CLIP, allow_pickle=False)
    states = a["states"].astype(np.float64)
    q = a["ghost_qpos"].astype(np.float64)
    assert np.allclose(q[:, sim.qadr], states[:, :29])
    body = np.column_stack((q[:, :3], orientation(q[:, 3:7])[0], q[:, sim.qadr]))
    enc, dec = ort_sessions(ROOT / "policy.onnx")
    results = []
    n = min(args.ticks, len(body) - 1)
    for kind in ("official", "raw", "continuous", "pq"):
        for stride, delay in [(5, 5), (10, 5)]:
            sim.reset(a["init_qpos"].copy(), a["init_qvel"].copy())
            tracker = Tracker(sim, states)
            tracker.record(0)
            prev = np.zeros(29)
            hist = obs.History(10)
            queue = Queue(stride=stride, channels=240)
            errors = []
            for t in range(n):
                if t == 0 or (t > delay and (t - delay) % stride == 0):
                    start = max(0, t - delay)
                    ix = np.minimum(start + np.arange(1, 21), len(states) - 1)
                    if kind == "official":
                        ref = states[ix]
                    else:
                        ref = fk(sim, reference(body, start, kind, c), body[start])
                    errors.append(abs(ref[:, :29] - states[ix, :29]).mean())
                    assert queue.offer(Plan(0, start, t, ref))
                win = queue.pop()
                quat, gyro, j, dj = sim.measure()
                quat /= np.linalg.norm(quat)
                x = hist.push(obs.proprio_frame(robot, j, dj, quat, gyro, prev))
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
                        "obs_history": x[None],
                        "obs_mean": feed["obs_mean"],
                        "obs_var": feed["obs_var"],
                        "morph": feed["morph"],
                    },
                )[0][0].astype(np.float64)
                cmd = robot.targets(prev)
                for _ in range(robot.decimation):
                    sim.set_targets(cmd)
                    sim.step()
                mujoco.mj_forward(sim.model, sim.data)
                if not tracker.record(t + 1):
                    break
            drift = np.mean(
                [np.hypot(r["drift_along"], r["drift_across"]) for r in tracker.rows]
            )
            results.append(
                {
                    "kind": kind,
                    "stride_ms": stride * 20,
                    "delay_ms": delay * 20,
                    "ticks": t + 1,
                    "completed": tracker.failed_at is None,
                    "padded": queue.padded,
                    "mean_xy_m": float(drift),
                    "joint_codec_mae_rad": float(np.mean(errors)),
                }
            )
    print(
        json.dumps(
            {
                "clip": CLIP.name,
                "clip_sha256": hashlib.sha256(CLIP.read_bytes()).hexdigest(),
                "mujoco": mujoco.__version__,
                "ort": ort.__version__,
                "results": results,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
