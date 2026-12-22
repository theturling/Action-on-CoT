"""Step 900, CPU only. Replay the same Qwen residual sequence with a different joint offset."""

import json
from pathlib import Path

import numpy as np

from aoc.latent import interpolate
from aoc.streams import project, unproject
from scripts.anchor_rollouts import simulate
from scripts.mm_latent import Body
from scripts.startup.cases import CODEC, PLAN, A, D, episodes


def stationary(q):
    x = np.pad(q, ((0, 0), (6, 0)))
    return project(np.repeat(x[:, None, :], 10, axis=1), CODEC)


def test(e, b):
    root = D / "live-900-5"
    with np.load(root / f"{e}-initial-paired.npz") as f:
        pos0, demo, z, qs = f["pos"], f["demo"], f["z"], f["sensor"][:, -1, :29]
        assert len(z) == 20 and f["gate"].min() > 0.5
    with np.load(root / f"{e}-initial-teacher_anchor.npz") as f:
        new, pos_anchor = f["z"], f["pos"]
        assert len(new) == 20 and f["gate"].min() > 0.5
    poses = A[f"p{e}"][:20]
    fk = b.fk(demo.reshape(20, 10, 35), poses)
    truth = np.concatenate([fk[0, :1], fk[:, 1:].reshape(-1, 240)])
    # Matched teacher q(t) only, holding the full sequence of policy residuals fixed.
    fixed = z + (stationary(poses[:, 6:].astype("f")) - stationary(qs))

    def decode(z):
        return np.stack([interpolate(unproject(zi[None], CODEC))[0] for zi in z])

    original, swapped, updated = map(decode, [z, fixed, new])
    keep_xy = updated.copy()
    keep_xy[:, :, :2] = original[:, :, :2]
    change_xy = original.copy()
    change_xy[:, :, :2] = updated[:, :, :2]
    delta = demo[-1, :2] - poses[0, :2]
    unit = delta / np.linalg.norm(delta)
    results = []
    for name, seq in [
        ("base", original),
        ("anchor_fixed_residual", swapped),
        ("anchor_replanned", updated),
        ("replanned_keep_base_xy", keep_xy),
        ("base_use_replanned_xy", change_xy),
    ]:
        positions = []

        def capture(t, sim, row, positions=positions):
            positions.append(sim.data.qpos.copy())

        def replay(k, hist, seq=seq):
            return seq[k]

        m, _ = simulate(b, poses, truth, replay, "absolute", None, 5, capture)
        pos = np.stack(positions)
        diff = None
        if name in ("base", "anchor_replanned"):
            ref = pos0 if name == "base" else pos_anchor
            diff = float(abs(pos - ref).max())
            np.testing.assert_allclose(pos, ref, atol=1e-6, rtol=1e-6)
        along = 100 * (pos[-1, :2] - poses[0, :2]) @ unit
        row = {
            "episode": e,
            "source": PLAN[e]["source"],
            "mode": name,
            "along_cm": float(along),
            "ok": bool(m["completed"] and along >= 20),
            "complete": bool(m["completed"]),
            "ticks": m["ticks"],
            "joint_rad": m["joint_rad"],
            "forward_cm": float(100 * seq[:, 19, 0].mean()),
            "max_abs_reproduction": diff,
        }
        results.append(row)
    return results


def main():
    b = Body()
    out = []
    for e in episodes("test"):
        out.extend(test(e, b))
        print(e, [round(x["along_cm"], 1) for x in out[-5:]], flush=True)
    Path(D / "mediation.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=float)
    )


if __name__ == "__main__":
    main()
