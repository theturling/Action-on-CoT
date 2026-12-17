"""Offline WBT supervision. No motor commands are synthesized from joint states."""

import argparse
import json
from pathlib import Path

import numpy as np

CAM = "videos/observation.images.head_stereo_left/"
F = 30
H = 20
DOF = 47
SPLITS = ("train", "val", "test")


def split(ep):
    return min(2, max(0, ep % 10 - 7))


def orientation(wxyz):
    norms = np.linalg.norm(wxyz, axis=1, keepdims=True)
    if np.max(abs(norms - 1)) > 0.02:
        raise ValueError("bad WBT quaternion")
    w, x, y, z = (wxyz / norms).T
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    gravity = np.stack(
        [np.sin(pitch), -np.cos(pitch) * np.sin(roll), -np.cos(pitch) * np.cos(roll)],
        -1,
    )
    return np.unwrap(np.stack([roll, pitch, yaw], -1), axis=0), gravity


def windows(q, hand, cmd):
    """30 Hz -> 5 Hz decisions. P uses only received rows. Targets are 20 future 50 Hz samples."""
    if q.shape != (len(q), 36) or hand.shape != cmd.shape or hand.shape != (len(q), 12):
        raise ValueError("expected G1 29 DoF and Inspire hands")
    if not all(np.isfinite(x).all() for x in (q, hand, cmd)):
        raise ValueError("nonfinite source")
    rpy, gravity = orientation(q[:, 3:7])
    body = np.concatenate((q[:, :3], rpy, q[:, 7:]), axis=1)
    dq = np.diff(q[:, 7:], axis=0, prepend=q[:1, 7:]) * F
    # slots: q, causal dq, masked gyro, estimated gravity, measured hand state
    p = np.column_stack((q[:, 7:], dq, np.zeros_like(gravity), gravity, hand))
    t = np.arange(6, len(q) - 12, 6)
    hist = np.zeros((len(t), 10, p.shape[1]), np.float32)
    lag = np.zeros((len(t), 10, 1), np.float32)
    for back in range(6):
        slot = 9 - (back * 50 // F)
        hist[:, slot] = p[t - back]
        lag[:, slot, 0] = back / F
    # Integer ratios prevent floating point rounding from pulling in an extra row.
    steps = np.arange(1, H + 1) * F
    idx = t[:, None] + steps // 50
    frac = (steps % 50)[None, :, None] / 50
    future = body[idx] * (1 - frac) + body[idx + (frac[:, :, 0] > 0)] * frac
    delta = future - body[t, None]
    yaw = rpy[t, 2:3]
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = delta[:, :, 0].copy(), delta[:, :, 1].copy()
    delta[:, :, 0], delta[:, :, 1] = x * c + y * s, -x * s + y * c
    # Hands are discrete-time commands. Hold the last issued command at each target time.
    target = np.concatenate((delta, cmd[idx]), axis=-1)
    return {
        "frame": t,
        "prior": hist,
        "lag": lag,
        "anchor": body[t],
        "target": target.astype("f"),
    }


def prior_masks(lag):
    # t itself has age 0. Missing bins are identified from the sensor cadence.
    valid = np.broadcast_to(lag > 0, (*lag.shape[:-1], 76)).copy()
    valid[:, -1] = True
    valid[..., 58:61] = False
    estimated = np.zeros_like(valid)
    estimated[..., 29:58] = True
    estimated[..., 61:64] = True
    return valid, estimated & valid


def read_source(root):
    import pyarrow.parquet as pq

    info = json.loads((root / "meta/info.json").read_text())
    if info["fps"] != F:
        raise ValueError("expected WBT at 30 Hz")
    keys = [
        "episode_index",
        "length",
        "tasks",
        "dataset_from_index",
        "dataset_to_index",
        "data/file_index",
        CAM + "file_index",
        CAM + "from_timestamp",
        CAM + "to_timestamp",
    ]
    episodes = pq.read_table(
        root / "meta/episodes/chunk-000/file-000.parquet", columns=keys
    ).to_pylist()
    fields = [
        "observation.state.robot_q_current",
        "observation.state.hand_state",
        "action.hand",
    ]
    table = pq.read_table(
        root / "data/chunk-000/file-000.parquet",
        columns=fields + ["timestamp", "episode_index", "index", "frame_index"],
    )
    matrices = [
        table[k].combine_chunks().values.to_numpy().reshape(len(table), -1)
        for k in fields
    ]
    ep, idx, frame, ts = [
        table[k].to_numpy()
        for k in ["episode_index", "index", "frame_index", "timestamp"]
    ]
    out = []
    for e in episodes:
        if e["data/file_index"] != 0:
            continue
        i = e["episode_index"]
        f, l = e["dataset_from_index"], e["dataset_to_index"]
        if (
            l - f != e["length"]
            or l > len(table)
            or not np.all(ep[f:l] == i)
            or not np.array_equal(idx[f:l], np.arange(f, l))
            or not np.array_equal(frame[f:l], np.arange(l - f))
            or np.max(abs(ts[f:l] - frame[f:l] / F)) > 1e-4
        ):
            raise ValueError(f"broken episode {i}")
        a = windows(*(x[f:l] for x in matrices))
        start = round(e[CAM + "from_timestamp"] * F)
        if abs(e[CAM + "to_timestamp"] * F - start - (l - f)) > 0.01:
            raise ValueError("bad camera duration")
        n = len(a["frame"])
        a.update(
            ep=np.full(n, i),
            split=np.full(n, split(i)),
            shard=np.full(n, e[CAM + "file_index"]),
            video_frame=start + a["frame"],
            task=np.array([" ".join(e["tasks"])] * n),
        )
        out.append(a)
    return {k: np.concatenate([a[k] for a in out]) for k in out[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, nargs="+", default=[Path("data/wbt")])
    p.add_argument("--out", type=Path, default=Path("data/g1"))
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    batches = []
    if len({r.resolve() for r in args.root}) != len(args.root):
        raise ValueError("duplicate source")
    for i, r in enumerate(args.root):
        d = read_source(r)
        d["source"] = np.full(len(d["ep"]), r.name)
        d["ep"] = d["ep"] + i * 1_000_000
        batches.append(d)
    a = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    train = a["split"] == 0
    mask, _ = prior_masks(a["lag"][train])
    x = a["prior"][train]
    n = mask.sum((0, 1)).clip(1)
    mean = (x * mask).sum((0, 1), dtype="d") / n
    std = np.sqrt((((x - mean) * mask) ** 2).sum((0, 1)) / n).clip(0.001)
    np.savez(out / "prior_stats.npz", mean=mean.astype("f"), std=std.astype("f"))
    np.savez_compressed(out / "windows.npz", **a)
    report = {
        s: {
            "episodes": len(np.unique(a["ep"][a["split"] == i])),
            "windows": int((a["split"] == i).sum()),
        }
        for i, s in enumerate(SPLITS)
    }
    report.update(
        tasks=len(np.unique(a["task"])),
        history_shape=list(x.shape[1:]),
        target_shape=list(a["target"].shape[1:]),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
