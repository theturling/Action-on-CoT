"""Verify and convert individual pinned Parquet shards into independent, clean spans."""

import argparse
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from aoc.streams import knots
from aoc.v2 import compress, decompress

from .acquire import matches


def spans(q, fps, sim):
    # Split at nonfinite, invalid or fallen frames, teleports and fast jumps.
    n = np.linalg.norm(q[:, 3:7], axis=1)
    up = 1 - 2 * np.square(q[:, 4:6]).sum(1)
    keep = (
        np.isfinite(q).all(1)
        & (abs(n - 1) < 0.02)
        & (q[:, 2] > (0.42 if sim else 0.25))
        & (q[:, 2] < 1.25)
        & (up > (0.5 if sim else 0.12))
        & (abs(q[:, 7:]).max(1) < 3.4)
    )
    d = np.diff(q, axis=0) * fps
    breaks = (
        (np.linalg.norm(d[:, :3], axis=1) > 5)
        | (abs(d[:, 7:]).max(1) > 24)
        | (np.abs((q[:-1, 3:7] * q[1:, 3:7]).sum(1)) < 0.95)
    )
    cuts = np.r_[0, np.flatnonzero(breaks | (keep[:-1] != keep[1:])) + 1, len(q)]
    for lo, hi in itertools.pairwise(cuts):
        if keep[lo] and hi - lo >= 2 * fps:
            yield int(lo), int(hi)


def events(q, fps):
    hi = len(q) - 3 * (fps // 5) - (29 * fps + 49) // 50
    t = np.arange(2 * fps // 5, hi, fps // 5)
    x, _ = knots(q, fps, t)
    xy = x[:, 6, :2]
    dist = np.linalg.norm(xy, axis=1)
    prev = q[t - 2 * fps // 5]
    past = np.linalg.norm(q[t, :2] - prev[:, :2], axis=1)

    def arm(v):
        return np.sqrt(np.square(v).mean(1))

    move = (past < 0.04) & (dist > 0.1)
    masks = {
        "start": move,
        "go": move & (xy[:, 0] > 0.1) & (np.abs(xy[:, 1]) < 0.045),
        "reach": (dist < 0.03)
        & (past < 0.04)
        & (arm(q[t, 22:] - prev[:, 22:]) < 0.04)
        & (arm(x[:, 6, 21:] - q[t, 22:]) > 0.08),
        "stop": (past > 0.1) & (dist < 0.03),
        "idle": (past < 0.02) & (dist < 0.02) & (arm(x[:, 6, 6:] - q[t, 7:]) < 0.04),
    }
    return {
        k: t[m][:: max(1, (m.sum() + 15) // 16)].tolist()
        for k, m in masks.items()
        if m.any()
    }


# Both official LFS objects match their pinned hashes but have no PAR1 footer.
BAD = {
    ("v2", "data/chunk-000/file-054.parquet"),
    ("v3", "data/chunk-000/file-121.parquet"),
}


def convert(job):
    import pyarrow.parquet as pq

    root, out, k, s, name = job
    dest = out / k / Path(name).parent.name / Path(name).stem
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = dest.with_suffix(".json")
    if result.exists():
        return
    p = root / k

    def read(f, cols=None):
        if not matches(p / f, *s["files"][f]):
            raise ValueError("wrong hash " + str(p / f))
        return pq.read_table(p / f, columns=cols, use_threads=False)

    tasks = {
        r["task_index"]: r.get("task", r.get("__index_level_0__"))
        for r in read("meta/tasks.parquet").to_pylist()
    }
    group = s["group"]
    fps = s["fps"]
    sim = group in ("v2", "v3")
    fields = ["episode_index", "frame_index", "timestamp", "task_index", "index"]
    body = (
        ["observation.state"]
        if sim
        else [
            "observation.state." + f
            for f in (
                ["robot_q_current"]
                if group == "wbt"
                else ["state_base_pose", "lower_body", "left_arm", "right_arm"]
            )
        ]
    )
    table = read(name, fields + body)
    ep, frame, ts, idx, glob = [table[c].to_numpy() for c in fields]
    q = np.concatenate(
        [
            table[c].combine_chunks().values.to_numpy().reshape(len(ep), -1)
            for c in body
        ],
        axis=1,
    )[:, :36].astype("f")
    if group == "legacy":
        q[:, 3:7] = q[:, [6, 3, 4, 5]]
    if q.shape != (len(ep), 36):
        raise ValueError("bad q")
    edges = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1, len(ep)]
    rows = []
    issues = []
    originals = []
    with dest.with_suffix(".bin").open("wb") as writer:
        for a, b in itertools.pairwise(edges):
            i = int(ep[a])
            length = int(b - a)
            originals.append([i, length])
            if not (
                np.array_equal(frame[a:b], np.arange(length))
                and np.max(abs(ts[a:b] - np.arange(length) / fps)) < 0.0002
                and np.array_equal(glob[a:b] - glob[a], np.arange(length))
                and (idx[a:b] == idx[a]).all()
                and idx[a] in tasks
            ):
                issues.append(i)
                continue
            task = tasks[idx[a]]
            for lo, hi in spans(q[a:b], fps, sim):
                v = q[a + lo : a + hi]
                blob = compress(v)
                x = decompress(blob)
                if abs(v - x).max() > 0.00006:
                    raise ValueError("compression error")
                # Ignore global translation and quaternion sign in this exact segment fingerprint.
                fp = hashlib.sha256(
                    np.rint(x[:, 7:] * 10000).astype("<i2").tobytes()
                ).hexdigest()
                row = dict(
                    episode=f"{k}/{i}",
                    source=k,
                    original=i,
                    offset_frame=lo,
                    frames=hi - lo,
                    original_frames=length,
                    fps=fps,
                    task=task,
                    simulated=sim,
                    group=group,
                    hash=fp,
                    offset=writer.tell(),
                    size=len(blob),
                    **events(x, fps),
                )
                rows.append(row)
                writer.write(blob)
    tmp = result.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {"rows": rows, "episodes": originals, "invalid_clocks": issues},
            separators=(",", ":"),
        )
    )
    tmp.replace(result)
    print(
        k,
        name,
        len(rows),
        len(issues),
        round(sum(r["frames"] for r in rows) / len(q), 4),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lock", type=Path, default=Path("picked.json"))
    p.add_argument("--root", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=Path("stage"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--available", action="store_true")
    a = p.parse_args()
    jobs = [
        (a.root, a.out, k, s, f)
        for k, s in json.loads(a.lock.read_text()).items()
        for f in s["files"]
        if f.startswith("data/")
        and (s["group"], f) not in BAD
        and (
            not a.available
            or (
                (a.root / k / f).exists()
                and (a.root / k / "meta/tasks.parquet").exists()
            )
        )
    ]
    with ProcessPoolExecutor(a.workers) as executor:
        list(executor.map(convert, jobs))


if __name__ == "__main__":
    main()
