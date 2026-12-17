"""Join left head camera frames to causal decision windows via per-shard PTS."""

import argparse
import json
from pathlib import Path

import av
import numpy as np

from .windows import CAM, SPLITS, F


def sample(path, requested):
    if not np.all(np.diff(requested) > 0):
        raise ValueError("video indices not unique and monotonic")
    frames = np.empty((len(requested), 96, 128, 3), dtype=np.uint8)
    pts = np.empty(len(requested))
    with av.open(str(path)) as media:
        stream = media.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = 4
        i = 0
        for frame in media.decode(stream):
            k = round(frame.time * F)
            if k < requested[i]:
                continue
            if k != requested[i] or abs(frame.time - requested[i] / F) > 1e-5:
                raise ValueError(
                    f"missing camera time {requested[i] / F} got {frame.time}"
                )
            frames[i] = frame.reformat(
                width=128, height=96, format="rgb24"
            ).to_ndarray()
            pts[i] = frame.time
            i += 1
            if i == len(requested):
                break
    if i != len(requested):
        raise ValueError("short recording")
    return frames, pts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, nargs="+", default=[Path("data/wbt")])
    p.add_argument("--data", type=Path, default=Path("data/g1"))
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    manifests = [json.loads((root / "source.json").read_text()) for root in args.root]
    a = np.load(args.data / "windows.npz")
    rows = np.where(a["shard"] < args.shards)[0]
    if args.shards < 1:
        raise ValueError("need video shards")
    rgbs, pts = [], []
    if list(dict.fromkeys(a["source"])) != [r.name for r in args.root]:
        raise ValueError("root order differs from windows")
    for root, manifest in zip(args.root, manifests):
        for shard in range(args.shards):
            f = CAM + f"chunk-000/file-{shard:03}.mp4"
            if f not in manifest["hashes"]:
                raise ValueError("run fetch_g1 with all requested video shards first")
            indices = np.where((a["shard"] == shard) & (a["source"] == root.name))[0]
            if not len(indices):
                raise ValueError("shard outside pose subset")
            rgb, ts = sample(root / f, a["video_frame"][indices])
            rgbs.append(rgb)
            pts.append(ts)
    rgb = np.concatenate(rgbs)
    ts = np.concatenate(pts)
    err = np.max(abs(ts - a["video_frame"][rows] / F))
    if err > 1e-5:
        raise ValueError("nonmonotonic shard join")
    np.savez_compressed(args.data / "rgb.npz", rgb=rgb, rows=rows, time=ts)
    labels = np.load(args.data / "codes.npz")
    stats = np.load(args.data / "prior_stats.npz")
    # Portable training bundle. Everything but the input fields stays on the label side.
    np.savez_compressed(
        args.data / "sft.npz",
        rgb=rgb,
        rows=rows,
        **{
            k: a[k][rows]
            for k in [
                "source",
                "ep",
                "frame",
                "task",
                "split",
                "prior",
                "lag",
                "target",
                "anchor",
            ]
        },
        **{k: labels[k][rows] for k in labels.files},
        **dict(stats),
    )
    print(
        json.dumps(
            {
                "episodes": len(np.unique(a["ep"][rows])),
                "windows": len(rows),
                "shape": list(rgb.shape),
                "max_pts_error_s": float(err),
                "split": {
                    s: int((a["split"][rows] == i).sum()) for i, s in enumerate(SPLITS)
                },
                "sources": [
                    {
                        "dataset": m["dataset"],
                        "revision": m["revision"],
                        "windows": int((a["source"][rows] == r.name).sum()),
                    }
                    for m, r in zip(manifests, args.root)
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
