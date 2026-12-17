"""Offline only. Run inside the pinned MorphMimic checkout, with this repo on PYTHONPATH."""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime
from deploy.sim2sim import obs
from deploy.sim2sim.sim_node import SimRobot
from scipy.spatial.transform import Rotation

from aoc.latent import EXEC, KEY, H, absolute, future, interpolate
from scripts.mm_replay import ASSETS, ROOT, ort_sessions


class Body:
    def __init__(self):
        cfg = json.loads((ROOT / "g1_amber.json").read_text())
        self.r = r = obs.Robot.from_dict(cfg["robot"])
        self.sim = SimRobot(ASSETS / "g1_amber.xml", r)
        if not (
            cfg["goal_anchor"] == "reference"
            and cfg["goal_version"] == 2
            and obs.GOAL_K == 10
            and np.isclose(r.control_dt, 0.02)
            and np.array_equal(self.sim.qadr, np.arange(7, 36))
            and np.array_equal(r.perm, np.arange(29))
            and np.all(r.sign == 1)
            and np.all(r.offset == 0)
            and obs.ANCHOR_IDX == 7
        ):
            raise ValueError("need pinned g1_amber, v2 goal, identity joint order")
        self.data = mujoco.MjData(self.sim.model)
        self.enc, self.dec = ort_sessions(ROOT / "policy.onnx")
        self.feed = {k: np.asarray(v, np.float32) for k, v in cfg["inputs"].items()}
        self.ef = {k: self.feed[k] for k in ("goal_mean", "goal_var")}
        self.df = {k: self.feed[k] for k in ("obs_mean", "obs_var", "morph")}

    def encode(self, goals):
        return self.enc.run(None, {**self.ef, "goal_motion": goals.astype("f")})[0]

    def decode(self, z, h):
        return self.dec.run(
            None, {**self.df, "tanh": z.astype("f"), "obs_history": h.astype("f")}
        )[0]

    def fk(self, rows, anchor):
        """Include t=0 for the first velocity and torso orientation. No simulated state changes."""
        poses = np.concatenate([anchor[:, None], rows], axis=1).astype(float)
        flat = poses.reshape(-1, 35)
        quat = Rotation.from_euler("xyz", flat[:, 3:6]).as_quat()[:, [3, 0, 1, 2]]
        qpos = np.column_stack((flat[:, :3], quat, flat[:, 6:]))
        states = np.zeros((*poses.shape[:2], 240))
        states[:, :, :29] = poses[:, :, 6:]
        states[:, 1:, 29:58] = np.diff(poses[:, :, 6:], axis=1) * 50
        sim, d = self.sim, self.data
        bodies = sim.bodies
        for q, row in zip(qpos, states.reshape(-1, 240)):
            d.qpos[:] = q
            mujoco.mj_kinematics(sim.model, d)
            row[58:100] = d.xpos[bodies].reshape(-1)
            row[100:156] = d.xquat[bodies].reshape(-1)
        return states

    def goals(self, states, anchor_rot=None):
        """Offline labels only. The simulated torque loop never reads future logged orientations."""
        n = len(states)
        ix = np.arange(EXEC)[:, None] + np.arange(1, 11)
        xyz = states[:, :, 58:100].reshape(n, H + 1, 14, 3)
        rot = states[:, :, 100:156].reshape(n, H + 1, 14, 4)
        origin = xyz[:, 1 : EXEC + 1, None, 0].copy()
        origin[..., 2] = 0.0
        path = obs.quat_apply_inverse(
            obs.yaw_quat(rot[:, 1 : EXEC + 1, None, 0]), xyz[:, ix, 7] - origin
        )
        if anchor_rot is None:
            anchor_rot = rot[:, :EXEC, 7]
        rel = obs.quat_mul(obs.quat_inv(anchor_rot[:, :, None]), rot[:, ix, 7])
        return (
            np.concatenate([states[:, ix, :58], path, obs.rot6d(rel)], axis=-1)
            .reshape(n, EXEC, 670)
            .astype("f")
        )

    def batch_z(self, rows, anchor, check=False):
        states = self.fk(rows, anchor)
        goals = self.goals(states)
        if check:
            oracle = np.stack(
                [
                    obs.goal_motion(states[0, t + 1 : t + 11], states[0, t, 128:132])
                    for t in range(EXEC)
                ]
            )
            np.testing.assert_allclose(goals[0], oracle, rtol=0, atol=1e-6)
        return self.encode(goals.reshape(-1, 670)).reshape(-1, EXEC, 32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--mode", choices=["keys", "dense"], required=True)
    args = p.parse_args()
    a = dict(np.load(args.path / "poses.npz"))
    rows, y = future(a)
    b = Body()
    t = time.monotonic()
    out = []
    for i in range(0, len(rows), 128):
        x = y[i : i + 128]
        anchor = a["anchor"][rows[i : i + 128]]
        if args.mode == "keys":
            x = interpolate(x[:, KEY])
        out.append(b.batch_z(absolute(x, anchor), anchor, check=(i == 0)))
        if i % 4096 == 0:
            print(i, round(time.monotonic() - t, 2), flush=True)
    z = np.concatenate(out)
    if not np.all(np.isfinite(z)) or abs(z).max() > 1:
        raise ValueError("invalid native labels")
    np.savez(
        args.path / (args.mode + ".npz"),
        rows=rows,
        ep=a["ep"][rows],
        frame=a["frame"][rows],
        z=z,
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "n": len(z),
                "seconds": time.monotonic() - t,
                "shape": list(z.shape),
                "mujoco": mujoco.__version__,
                "ort": onnxruntime.__version__,
                "train_std": float(z[a["split"][rows] == 0].std()),
                "goal_check": True,
            }
        )
    )


if __name__ == "__main__":
    main()
