"""Compile available complete WBT shards into 10 Hz supervision, never cross episodes."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from aoc.streams import records, sha256, unproject
from aoc.video import sample
from aoc.windows import CAM, SPLITS, F, split
from scripts.fetch_g1 import SOURCES


def read_shard(path, episodes):
    fields = [
        "episode_index",
        "frame_index",
        "index",
        "timestamp",
        "observation.state.robot_q_current",
    ]
    table = pq.read_table(path, columns=fields)
    ep, frame, idx, time = [table[k].to_numpy() for k in fields[:4]]
    q = table[fields[-1]].combine_chunks().values.to_numpy().reshape(len(ep), 36)
    for e in episodes:
        start = e["dataset_from_index"] - int(idx[0])
        end = e["dataset_to_index"] - int(idx[0])
        n = e["length"]
        if not (
            0 <= start < end <= len(idx)
            and n == end - start
            and np.all(ep[start:end] == e["episode_index"])
            and np.array_equal(idx[start:end], np.arange(start, end) + idx[0])
            and np.array_equal(frame[start:end], np.arange(n))
            and np.max(abs(time[start:end] - np.arange(n) / F)) < 1e-4
        ):
            raise ValueError(f"clock or episode mismatch {path} {start} {end}")
        yield e, q[start:end]


def prepare(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    c = dict(np.load(args.codec))
    codec = {k: v for k, v in c.items() if k not in ("rows", "z")}
    np.savez(root / "codec.npz", **codec)
    old = np.load(args.pairs)
    old_ep, old_frame, old_rows, old_split = [
        old[k] for k in ("ep", "frame", "rows", "split")
    ]
    np.savez(root / "stats.npz", mean=old["mean"], std=old["std"])
    caches = [
        dict(np.load(args.recovery / f"pca_ref_{seed}.npz"))
        for seed in (() if args.no_replay else (42, 43, 44))
    ]
    ids = caches[0]["rows"] if caches else np.empty(0, dtype=int)
    if not (
        np.all(old_split[ids] == 0)
        and np.all(np.diff(ids) > 0)
        and all(np.array_equal(a["rows"], ids) for a in caches)
    ):
        raise ValueError("non-training sim cache or missing keys")
    keep = np.isin(old_rows, c.get("rows", []))
    ci = np.searchsorted(c.get("rows", []), old_rows[keep])
    oe = old_ep[keep]
    of = old_frame[keep]
    out = []
    stats = Counter()
    max_err = 0.0
    provenance = {}
    for s, (source, (ds, rev)) in enumerate(SOURCES.items()):
        folder = args.data / source
        info = json.loads((folder / "meta/info.json").read_text())
        if info["fps"] != F:
            raise ValueError("WBT not at 30Hz")
        keys = [
            "episode_index",
            "tasks",
            "length",
            "dataset_from_index",
            "dataset_to_index",
            "data/file_index",
            "data/chunk_index",
        ] + [
            CAM + k
            for k in ["file_index", "chunk_index", "from_timestamp", "to_timestamp"]
        ]
        path = folder / "meta/episodes/chunk-000/file-000.parquet"
        eps = pq.read_table(path, columns=keys).to_pylist()
        if len(eps) != info["total_episodes"]:
            raise ValueError("missing episode metadata")
        index = {
            i["path"]: i
            for i in json.loads((args.index / source / "index.json").read_text())
            if i["type"] == "file"
        }

        def check(p, folder=folder, index=index):
            key = str(p.relative_to(folder))
            if not p.exists():
                return False
            meta = index[key]
            if p.stat().st_size != meta["size"] or (
                "lfs" in meta and sha256(p) != meta["lfs"]["oid"]
            ):
                raise ValueError(f"bad source {key}")
            if (
                "lfs" not in meta
                and hashlib.sha1(
                    f"blob {meta['size']}\0".encode() + p.read_bytes()
                ).hexdigest()
                != meta["oid"]
            ):
                raise ValueError(f"bad git blob {key}")
            return True

        check(path)
        check(folder / "meta/info.json")
        provenance[source] = {"dataset": ds, "revision": rev, "available": len(eps)}
        videos = {}
        for sh in sorted({e["data/file_index"] for e in eps}):
            path = folder / f"data/chunk-000/file-{sh:03}.parquet"
            group = [e for e in eps if e["data/file_index"] == sh]
            if not check(path):
                continue
            for e, q in read_shard(path, group):
                ep = s * 1000000 + e["episode_index"]
                if e["data/chunk_index"] or e[CAM + "chunk_index"]:
                    raise ValueError("unexpected shard schema")
                v = e[CAM + "file_index"]
                video = folder / CAM / f"chunk-000/file-{v:03}.mp4"
                if args.video_limit and v >= args.video_limit:
                    continue
                if not video.exists() and args.paired_only:
                    continue
                a, x = records(q, codec)
                i = round(e[CAM + "from_timestamp"] * F)
                if abs(e[CAM + "to_timestamp"] * F - i - len(q)) > 0.01:
                    raise ValueError("bad video bounds")
                part = SPLITS[split(ep)]
                if np.any(oe == ep):
                    idx = (of[oe == ep] - 6) // 3
                    np.testing.assert_array_equal(of[oe == ep], a["frame"][idx])
                    err = float(abs(c["z"][ci[oe == ep]] - a["z"][idx]).max())
                    max_err = max(err, max_err)
                    if err > 1e-3:
                        raise ValueError(f"codec drift {ep} {err}")
                    stats["matched_labels"] += len(idx)
                cached = old_ep[ids] == ep
                if np.any(cached):
                    if part != "train":
                        raise ValueError("sim leak")
                    frames = old_frame[ids[cached]]
                    np.testing.assert_array_equal(
                        a["frame"][: len(frames) * 2 : 2], frames
                    )
                    np.savez(
                        root / f"{ep}.sim.npz",
                        priors=np.stack([c["priors"][cached] for c in caches]),
                        frames=frames,
                    )
                    stats["sim_events"] += len(frames) * len(caches)
                pred = unproject(a["z"], codec)
                np.savez(root / f"{ep}.npz", **a)
                r = {
                    "source": source,
                    "episode": ep,
                    "task": " ".join(e["tasks"]),
                    "fps": F,
                    "split": part,
                    "frames": len(q),
                    "events": len(x),
                    "rgb": False,
                    "video": v,
                    "start_pts_frame": i,
                    "codec_joint_mae": float(
                        np.mean(abs(pred[:, :, 6:] - x[:, :, 6:]))
                    ),
                }
                out.append(r)
                stats["episodes"] += 1
                stats["frames"] += len(q)
                stats[part] += len(x)
                if video.exists():
                    videos.setdefault(video, []).append((r, a["frame"] + i))

        def process(entry, check=check, source=source):
            video, items = entry
            check(video)
            items.sort(key=lambda entry: entry[1][0])
            requested = np.concatenate([f for r, f in items])
            rgb, _pts = sample(video, requested)
            start = 0
            for r, frames in items:
                end = start + len(frames)
                np.save(root / f"{r['episode']}.rgb.npy", rgb[start:end])
                r["rgb"] = True
                start = end
            print(source, video.name, len(requested), flush=True)

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(process, videos.items()))
    for r in out:
        if r["rgb"]:
            stats["paired_" + r["split"]] += r["events"]
            stats["paired_episodes"] += 1
    if not out or len({r["episode"] for r in out}) != len(out):
        raise ValueError("No or duplicate episodes")
    if args.complete and stats["paired_episodes"] != sum(
        s["available"] for s in provenance.values()
    ):
        raise ValueError("incomplete corpus")
    stats["max_abs_old_z"] = max_err if stats["matched_labels"] else None
    stats["tasks"] = len({r["task"] for r in out})
    stats["by_source"] = {
        s: {
            k: sum(r["events"] for r in out if r["source"] == s and r["split"] == k)
            for k in SPLITS
        }
        for s in SOURCES
    }
    stats["mean_episode_joint_mae"] = {
        k: float(np.mean([r["codec_joint_mae"] for r in out if r["split"] == k]))
        for k in SPLITS
        if any(r["split"] == k for r in out)
    }
    stats["sources"] = provenance
    stats["pca_sha256"] = sha256(args.codec)
    (root / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    stats["index_sha256"] = sha256(root / "index.jsonl")
    (root / "summary.json").write_text(
        json.dumps(dict(stats), indent=2, allow_nan=False) + "\n"
    )
    print(dict(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--index", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("data/streams"))
    p.add_argument("--pairs", type=Path, default=Path("data/mix/sft.npz"))
    p.add_argument(
        "--codec", type=Path, default=Path("runs/anchor/absolute/pca_ref_codes.npz")
    )
    p.add_argument("--recovery", type=Path, default=Path("runs/recovery"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--video-limit", type=int)
    p.add_argument("--paired-only", action="store_true")
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--complete", action="store_true")
    prepare(p.parse_args())
