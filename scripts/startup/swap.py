import json
import os
from pathlib import Path

import numpy as np

from aoc.anchors import absolute_joints
from aoc.latent import absolute, interpolate
from aoc.streams import unproject
from scripts.anchor_rollouts import simulate
from scripts.fit_anchors import pose_windows
from scripts.mm_latent import Body
from scripts.startup.factor import anchor, co

root = Path(os.environ["PROJ"])
D = root / "runs/cause"
a = pose_windows(root / "runs/latent")
b = Body()
scores = []
for ep in (9, 1000009):
    r = dict(np.load(D / f"pair-{ep}.npz"))
    ii = np.flatnonzero((a["ep"] == ep) & np.isin(a["frame"], r["frames"]))
    p = a["anchor"][ii]
    target = absolute(a["ref"][ii, :10], p)
    fk = b.fk(target, p)
    truth = np.concatenate([fk[0, :1], fk[:, 1:].reshape(-1, 240)])
    oracle = absolute_joints(a["ref"][ii], p)
    np.testing.assert_allclose(p[:, 6:], r["qd"], atol=1e-6)
    for mode in [
        "repro",
        "SS",
        "DS",
        "SD",
        "DD",
        "DL",
        "SL",
        "DL_xy0",
        "SL_xyD",
        "SL_legD",
        "oracle",
        "hold",
    ]:
        pos = []
        refs = []

        def policy(k, history, mode=mode, r=r, oracle=oracle):
            live = history[-1][:29].astype("f")[None]
            if mode == "oracle":
                return oracle[k]
            if mode == "hold":
                return np.repeat(np.r_[np.zeros(6), live[0]][None], 29, axis=0)
            if mode == "repro":
                return r["pred"][k]
            # One residual series fixed from step 900, the base pose can be switched independently.
            z0 = (
                r["ad"][k]
                if mode[1] == "D"
                else r["az"][k]
                if mode[1] == "S"
                else anchor(live)[0]
            )

            def pred(i):
                return interpolate(unproject((r[i][k] + z0)[None], co))[0]

            out = pred("rd" if mode[0] == "D" else "rs")
            if mode == "DL_xy0":
                out[:, :2] = 0
            if mode == "SL_xyD":
                out[:, :2] = pred("rd")[:, :2]
            if mode == "SL_legD":
                out[:, 6:18] = pred("rd")[:, 6:18]
            return out

        def capture(t, sim, ref, pos=pos, refs=refs):
            pos.append(sim.data.qpos.copy())
            refs.append(ref.copy())

        m, v = simulate(b, p, truth, policy, "absolute", None, 5, capture)
        pos = np.array(pos)
        err = (
            float(np.max(np.abs(pos - r["pos"])))
            if mode == "repro" and len(pos) == 200
            else None
        )
        disp = pos[-1, :2] - p[0, :2]
        goal = r["demo"][-1, :2] - p[0, :2]
        unit = goal / max(np.linalg.norm(goal), 1e-9)
        row = dict(
            ep=ep,
            mode=mode,
            cm=float(np.linalg.norm(disp) * 100),
            along=float(100 * disp @ unit),
            goal=float(100 * np.linalg.norm(goal)),
            repro=err,
            **m,
        )
        scores.append(row)
        print(
            ep,
            mode,
            m["ticks"],
            round(row["cm"], 2),
            round(row["along"], 2),
            round(m["joint_rad"], 3),
            err,
            flush=True,
        )
        np.savez_compressed(D / f"swap-{ep}-{mode}.npz", pos=pos, refs=refs, trace=v)
(D / "swap.json").write_text(
    json.dumps(scores, indent=2, allow_nan=False, default=float)
)
