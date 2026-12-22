"""Inspect actual materialized state layout and repeats in one Kimodo G1 Long-Horizon v3 data file."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def tracker_order(path, audit_json):
    """Check the published tracker contract. The source parquet has no joint names."""
    import yaml

    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != "cf60ac865a06d00cffb6d1b20d805af45089966dd2c5dee8b9643bfbc1a70e0d":
        raise ValueError("unexpected tracker config")
    config = yaml.safe_load(raw)
    names = json.loads(audit_json.read_text())["runs"][0]["joint_names"]
    if len(names) != 29 or config["joint_names"] != names:
        raise ValueError("tracker joints differ from the G1 Amber canonical order")
    inputs = {r["name"]: r for r in config["policy_inputs"]}
    for key in ["current_dof_pos", "current_dof_vel"]:
        if inputs[key]["element_names"] != [names]:
            raise ValueError("tracker input names differ")
    outputs = {r["name"]: r for r in config["policy_outputs"]}
    if outputs["joint_pos_targets"]["joint_names"] != names:
        raise ValueError("tracker output names differ")
    return {
        "repo": "cagataydev/protomotions-gtp-unitree-g1",
        "revision": "eb5e2b3da112f2f078ba98c1dd6e3da335d416e5",
        "file": "unified_pipeline.yaml",
        "sha256": sha,
        "tracker_matches_g1_amber": True,
    }


def audit(path):
    t = pq.read_table(path)
    state = np.stack(t["observation.state"].to_numpy())
    ep = t["episode_index"].to_numpy()
    frame = t["frame_index"].to_numpy()
    time = t["timestamp"].to_numpy()
    if state.shape != (len(ep), 65) or not np.isfinite(state).all():
        raise ValueError("expected 65 finite state channels")
    xyz = state[:, :3]
    quat = state[:, 3:7]
    q = state[:, 7:36]
    v = state[:, 36:]
    i = np.flatnonzero(np.diff(ep) == 0)
    dq = np.diff(q, axis=0)[i] * 50
    corr = np.corrcoef(dq.T, ((v[i] + v[i + 1]) / 2).T)[:29, 29:]
    dt = np.diff(time)[i]
    err = np.abs(np.linalg.norm(quat, axis=1) - 1)
    if (
        err.max() > 1e-4
        or np.abs(dt - 0.02).max() > 1e-5
        or not np.all(np.diff(frame)[i] == 1)
    ):
        raise ValueError("unexpected timing or quaternion normalization")
    if not np.array_equal(corr.argmax(axis=1), np.arange(29)):
        raise ValueError("joint position/velocity order mismatched")
    valid = (
        (xyz[:, 2] > 0.45)
        & (1 - 2 * np.sum(quat[:, 1:3] ** 2, axis=-1) > 0.5)
        & (abs(v).max(-1) < 18)
    )
    blocks = []
    for e in np.unique(ep):
        pos = q[ep == e]
        for j in range(0, len(pos) - 49, 50):
            blocks.append(hashlib.sha256(pos[j : j + 50].tobytes()).hexdigest())
    return {
        "dataset": "cagataydev/kimodo-g1-longhorizon-v3",
        "revision": "75b0453ee260a0d5e46808da63a12705c586a508",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frames": len(state),
        "episodes": len(np.unique(ep)),
        "fps": 50,
        "max_dt_error_s": float(abs(dt - 0.02).max()),
        "quat_unit_mean_abs_error": float(err.mean()),
        "vel_alignment_corr_min": float(corr.diagonal().min()),
        "vel_alignment_corr_max": float(corr.diagonal().max()),
        "vel_argmax_per_position": corr.argmax(axis=1).tolist(),
        "min_z_m": float(xyz[:, 2].min()),
        "max_abs_velocity_rad_s": float(abs(v).max()),
        "diagnostic_valid_fraction": float(valid.mean()),
        "episodes_with_outliers": len(np.unique(ep[~valid])),
        "unique_full_state": len(np.unique(state, axis=0)),
        "unique_initial_full_state": len(np.unique(state[frame == 0], axis=0)),
        "unique_one_second_joint_blocks": len(set(blocks)),
        "one_second_joint_blocks": len(blocks),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--tracker", type=Path)
    parser.add_argument(
        "--audit", type=Path, default=Path("results/kimodo_v2/audit.json")
    )
    args = parser.parse_args()
    result = audit(args.path)
    if args.tracker:
        result["tracker"] = tracker_order(args.tracker, args.audit)
    print(json.dumps(result, indent=2, allow_nan=False))
