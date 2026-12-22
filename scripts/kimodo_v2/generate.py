"""CPU Kimodo path-conditioned G1 counterfactuals with matched MorphMimic histories.

Uses the frozen, pinned Kimodo release in empty-prompt mode. The label is an
instruction assigned to a trajectory after validating its SIMULATED behavior.
No text embedding model or RGB is used to create these pairs.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch
from kimodo import load_model
from kimodo.constraints import FullBodyConstraintSet, Root2DConstraintSet
from kimodo.exports.mujoco import MujocoQposConverter
from scipy.spatial.transform import Rotation, Slerp

from scripts.latent_rollouts import rollout
from scripts.mm_latent import Body
from scripts.mm_replay import ROOT
from scripts.startup.feet import swing

KIMODO_ID = "nvidia/Kimodo-G1-RP-v1"
KIMODO_SHA = "3020ad8c419c244e0429d360163730c63c4ed011"
MODEL_SHA256 = "e18c1de73e2ce17a107b06d85155fbbc5debe68eb35455aa5b033e6ddbe056a5"
CODE_SHA = "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"
TASKS = {"go": "Please walk forward now.", "stand": "Please stand still now."}
FPS = 50
HORIZON = 200
QUERY = 40
SHARED = 50
NATIVE = 121


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def empty_text(text):
    # This matches the official empty-string branch in Kimodo._generate.
    if any(text):
        raise ValueError(
            "Kinematic constraints only. Non-empty prompts require LLM2Vec."
        )
    return torch.zeros(len(text), 1, 4096), [0] * len(text)


def foot_ids(model):
    return np.array(
        [
            [model.geom(f"robot/{side}_foot{i}_collision").id for i in range(1, 8)]
            for side in ["left", "right"]
        ]
    )


def clearance(model, data, ids):
    radius, half = model.geom_size[ids, 0], model.geom_size[ids, 1]
    return (
        data.geom_xpos[ids, 2] - radius - half * np.abs(data.geom_xmat[ids, 8])
    ).min(1)


def start_pose(default, body, seed):
    m, d = body.sim.model, body.data
    pose = np.array([0.0, 0.0, 0.76, 1.0, 0.0, 0.0, 0.0, *default])
    rng = np.random.default_rng(seed)
    # Vary squat angle, torso and arms without changing the initial support plane.
    delta = rng.uniform(-0.1, 0.12)
    for i in [7, 13]:
        pose[i : i + 6] += np.array([-0.5, 0.0, 0.0, 1.0, -0.5, 0.0]) * delta
    pose[19:22] += rng.uniform(-0.065, 0.065, 3)
    for i in [22, 29]:
        pose[i : i + 7] += rng.uniform(-1, 1, 7) * np.array(
            [0.2, 0.14, 0.12, 0.22, 0.18, 0.07, 0.15]
        )
    d.qpos[:] = pose
    mujoco.mj_fwdPosition(m, d)
    pose[2] += 0.001 - clearance(m, d, foot_ids(m)).min()
    return pose.astype(np.float32), float(rng.uniform(0.45, 0.68))


def constraints(conv, initial, speed):
    q0 = torch.tensor(initial)[None].repeat(NATIVE, 1)
    prior = conv.qpos_to_motion_dict(q0, 30)
    np.testing.assert_allclose(
        conv.dict_to_qpos(prior).reshape(NATIVE, 36), q0.numpy(), atol=2e-3, rtol=0.0
    )

    def anchor(ix):
        return FullBodyConstraintSet(
            conv.skeleton, ix, prior["posed_joints"][ix], prior["global_rot_mats"][ix]
        )

    times = torch.arange(35, NATIVE, 5)
    path = torch.stack([torch.zeros_like(times).float(), (times - 30) * speed / 30], -1)
    return [
        [
            anchor(torch.arange(0, 31, 5)),
            Root2DConstraintSet(conv.skeleton, times, path),
        ],
        [anchor(torch.arange(0, NATIVE, 3))],
    ]


def resample(generated, initial, model):
    if generated.shape != (NATIVE, 36) or not np.isfinite(generated).all():
        raise ValueError("invalid Kimodo output")
    # Stitch a common reference through 1s, then taper the boundary over 300 ms.
    g = generated.copy().astype(float)
    g[:, 3:7] *= np.where(g[:, 3:4] < 0, -1, 1)
    w = np.clip((np.arange(NATIVE) - 30) / 9, 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    g = (1 - w[:, None]) * initial + w[:, None] * g
    src = np.arange(NATIVE) / 30
    tgt = np.arange(HORIZON + 1) / FPS
    q = np.stack([np.interp(tgt, src, c) for c in g.T], axis=-1)
    rot = Rotation.from_quat(g[:, [4, 5, 6, 3]])
    q[:, 3:7] = Slerp(src, rot)(tgt).as_quat()[:, [3, 0, 1, 2]]
    q[: SHARED + 1] = initial
    lo, hi = model.jnt_range[1:].T
    joints = np.clip(q[:, 7:], lo, hi)
    correction = float(np.max(np.abs(q[:, 7:] - joints)))
    q[:, 7:] = joints
    return q, correction


def simulate(body, reference):
    angles = Rotation.from_quat(reference[:, [4, 5, 6, 3]]).as_euler("xyz")
    states = np.column_stack(
        [reference[:, :3], np.unwrap(angles, axis=0), reference[:, 7:]]
    )
    truth = body.fk(states[None, 1:], states[:1])[0]
    # Feed the official policy ten future reference frames. Tail repeat is preview only.
    indices = np.arange(0, HORIZON, 10)[:, None] + np.arange(1, 30)
    chunks = truth[indices.clip(max=HORIZON)]
    actual = [reference[0].copy()]
    heights, feet = [], []
    m = body.sim.model
    ids = foot_ids(m)
    sites = [m.site(f"robot/{side}_foot").id for side in ["left", "right"]]

    def observe(t, k, j, sim, row, wrist, foot):
        actual.append(sim.data.qpos.copy())
        heights.append(clearance(m, sim.data, ids))
        feet.append(sim.data.site_xpos[sites, 0].copy())

    scores, _ = rollout(body, states[0], truth, chunks, False, 5, 0, observe=observe)
    q = np.stack(actual)
    xy = q[QUERY:, :2] - q[QUERY, :2] if len(q) > QUERY else np.zeros((1, 2))
    swing_count = [
        len(swing(h[QUERY:], x[QUERY:], 0.01))
        for h, x in zip(np.array(heights).T, np.array(feet).T)
    ]
    return q, {
        "completed": bool(scores["completed"]),
        "ticks": int(scores["ticks"]),
        "joint_rad": scores["joint_rad"],
        "forward_m": float(xy[-1, 0]),
        "first_400ms_m": float(xy[min(20, len(xy) - 1), 0]),
        "lateral_m": float(xy[-1, 1]),
        "peak_xy_m": float(np.linalg.norm(xy, axis=1).max()),
        "swing_count": swing_count,
        "min_z_m": float(q[:, 2].min()),
        "min_up": float((1 - 2 * np.square(q[:, 4:6]).sum(1)).min()),
        "max_abs_dq": float(np.abs(np.diff(q[:, 7:], axis=0)).max() * FPS),
    }


def passed(kind, m):
    if not (
        m["completed"]
        and m["ticks"] == HORIZON
        and m["min_z_m"] > 0.55
        and m["min_up"] > 0.75
        and m["max_abs_dq"] < 18
        and m["joint_rad"] < 0.18
        and m["max_limit_correction_rad"] < 0.2
    ):
        return False
    if kind == "stand":
        return (
            m["peak_xy_m"] < 0.08
            and sum(m["swing_count"]) == 0
            and abs(m["first_400ms_m"]) < 0.01
        )
    return (
        m["first_400ms_m"] > 0.03
        and m["forward_m"] > 0.5
        and abs(m["lateral_m"]) < 0.35
        and min(m["swing_count"]) >= 1
    )


def emit(folder, seed, steps, records):
    key = f"kg1_{seed}"
    if not all(item[2]["passed"] for item in records.values()):
        return []
    q0 = records["go"][0][: QUERY + 1]
    if not np.array_equal(q0, records["stand"][0][: QUERY + 1]):
        raise ValueError("physical histories differ before the decision")
    rows = []
    for kind, (actual, ref, scores) in records.items():
        dst = folder / f"{key}_{kind}.npz"
        np.savez_compressed(
            dst, q=actual.astype(np.float32), reference_q=ref.astype(np.float32)
        )
        rows.append(
            {
                "path": dst.name,
                "sha256": digest(dst),
                "pair_id": key,
                "seed": seed,
                "branch": kind,
                "task": TASKS[kind],
                "fps": FPS,
                "frames": len(actual),
                "decision_frame": QUERY,
                "source": "kimodo_g1_morphmimic_sim",
                "conditioning": "full_body_and_path_empty_prompt"
                if kind == "go"
                else "full_body_empty_prompt",
                "diffusion_steps": steps,
                "metrics": scores,
            }
        )
    return rows


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--first", type=int, default=27000)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--batch-pairs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    a.folder.mkdir(exist_ok=False, parents=True)
    path = (
        Path(os.environ["CHECKPOINT_DIR"])
        / KIMODO_ID.split("/")[1]
        / "model.safetensors"
    )
    if digest(path) != MODEL_SHA256:
        raise ValueError("Unexpected Kimodo checkpoint")
    model = load_model("g1", device="cpu", text_encoder=empty_text)
    conv = MujocoQposConverter(model.skeleton)
    body = Body()
    cfg = json.loads((ROOT / "g1_amber.json").read_text())["robot"]
    expected = cfg["native_joint_names"]
    kin = [
        j.get("name")
        for j in ET.parse(conv.xml_path).find("worldbody").findall(".//joint")
    ]
    mm = [body.sim.model.joint(i).name.removeprefix("robot/") for i in range(1, 30)]
    if kin != expected or mm != expected or model.fps != 30:
        raise ValueError("unexpected joint order or frame rate")
    groups, rows = [], []
    for start in range(a.first, a.first + a.pairs, a.batch_pairs):
        seeds = list(range(start, min(a.first + a.pairs, start + a.batch_pairs)))
        initial = [start_pose(cfg["default_joint_pos"], body, s) for s in seeds]
        cond = [c for pose, speed in initial for c in constraints(conv, pose, speed)]
        torch.manual_seed(start)
        out = model(
            [""] * len(cond),
            NATIVE,
            a.steps,
            constraint_lst=cond,
            cfg_weight=2.0,
            cfg_type="regular",
            progress_bar=lambda x: x,
        )
        pred = conv.dict_to_qpos(out)
        for i, (seed, (pose, speed)) in enumerate(zip(seeds, initial)):
            records = {}
            stats = {}
            for k, kind in enumerate(TASKS):
                ref, correction = resample(pred[i * 2 + k], pose, body.sim.model)
                actual, m = simulate(body, ref)
                m["max_limit_correction_rad"] = correction
                m["passed"] = passed(kind, m)
                stats[kind] = m
                records[kind] = (actual, ref, m)
            extra = emit(a.folder, seed, a.steps, records)
            rows.extend(extra)
            groups.append(
                {
                    "seed": seed,
                    "diffusion_batch_seed": start,
                    "path_m_s": speed,
                    "accepted": bool(extra),
                    "scores": stats,
                }
            )
            print(seed, bool(extra), stats, flush=True)
        (a.folder / "index.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
        )
        meta = {
            "model": KIMODO_ID,
            "revision": KIMODO_SHA,
            "code": CODE_SHA,
            "model_sha256": MODEL_SHA256,
            "first": a.first,
            "batch_pairs": a.batch_pairs,
            "steps": a.steps,
            "torch": torch.__version__,
            "mujoco": mujoco.__version__,
            "joint_names": mm,
            "attempts": len(groups),
            "accepted": len(rows) // 2,
            "groups": groups,
        }
        (a.folder / "audit.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
