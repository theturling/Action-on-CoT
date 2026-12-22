"""Make verified causal 5 Hz left-camera slices. No images for simulated records."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

from .acquire import matches

CAM = "videos/observation.images.head_stereo_left/"


def metadata(root, k, s):
    import pyarrow.parquet as pq

    fields = ["episode_index", "length", "tasks"] + [
        CAM + y for y in ["chunk_index", "file_index", "from_timestamp", "to_timestamp"]
    ]
    table = {}
    for f in s["files"]:
        if f.startswith("meta/episodes/"):
            if not matches(root / k / f, *s["files"][f]):
                raise ValueError(f"missing {k} {f}")
            for e in pq.read_table(
                root / k / f, columns=fields, use_threads=False
            ).to_pylist():
                i = e["episode_index"]
                video = (
                    CAM
                    + f"chunk-{e[CAM + 'chunk_index']:03d}/file-{e[CAM + 'file_index']:03d}.mp4"
                )
                off = round(30 * e[CAM + "from_timestamp"])
                if (
                    i in table
                    or abs(off - 30 * e[CAM + "from_timestamp"]) > 0.01
                    or abs(off + e["length"] - 30 * e[CAM + "to_timestamp"]) > 0.01
                ):
                    raise ValueError(f"video bounds {k}/{i}")
                table[i] = (video, off, e["length"], e["tasks"])
    if len(table) != s["episodes"]:
        raise ValueError("missing episode metadata")
    return table


def encode(job):
    import av

    root, out, k, f, s, requests = job
    dest = out / k / Path(f).parent.name / Path(f).stem
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = dest.with_suffix(".json")
    if result.exists():
        return
    if not matches(root / k / f, *s["files"][f]):
        raise ValueError("bad camera " + k + f)
    enc = av.CodecContext.create("mjpeg", "w")
    enc.width = 128
    enc.height = 96
    enc.pix_fmt = "yuvj420p"
    enc.time_base = Fraction(1, 5)
    enc.thread_count = 1
    enc.qmin = 5
    enc.qmax = 5
    order = sorted(requests)
    times = np.concatenate([np.arange(off + 6, off + n, 6) for off, n, e in order])
    if not (np.diff(times) > 0).all():
        raise ValueError("camera windows overlap")
    frames = []
    with av.open(str(root / k / f)) as video:
        st = video.streams.video[0]
        st.codec_context.thread_count = 2
        for frame in video.decode(st):
            t = frame.time * 30
            if t < times[len(frames)] - 0.001:
                continue
            if abs(t - times[len(frames)]) > 0.001:
                raise ValueError("missing PTS " + k + f)
            pic = frame.reformat(width=128, height=96, format="yuvj420p")
            pic.pts = len(frames)
            pic.time_base = enc.time_base
            packets = enc.encode(pic)
            if len(packets) != 1:
                raise ValueError("MJPEG buffering")
            frames.append(bytes(packets[0]))
            if len(frames) == len(times):
                break
    if len(frames) != len(times):
        raise ValueError("camera ended early")
    idx = {}
    j = 0
    with dest.with_suffix(".bin").open("wb") as fp:
        for off, n, e in order:
            m = (n - 1) // 6
            imgs = frames[j : j + m]
            j += m
            pos = fp.tell()
            fp.write(
                np.cumsum([4 * (m + 1)] + list(map(len, imgs)), dtype="<u4").tobytes()
            )
            fp.writelines(imgs)
            idx[e] = [pos, fp.tell() - pos]
    assert j == len(times)
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(idx))
    tmp.replace(result)
    print(k, f, len(idx), len(times), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lock", type=Path, default=Path("picked.json"))
    p.add_argument("--root", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=Path("cameras"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--available", action="store_true")
    a = p.parse_args()
    jobs = []
    for k, s in json.loads(a.lock.read_text()).items():
        if s["group"] not in ("wbt", "legacy"):
            continue
        videos = {
            f: [] for f in s["files"] if f.startswith(CAM) and (a.root / k / f).exists()
        }
        if not videos:
            continue
        if a.available and not all(
            (a.root / k / f).exists()
            for f in s["files"]
            if f.startswith("meta/episodes/")
        ):
            continue
        for i, (f, t, n, _) in metadata(a.root, k, s).items():
            if f in videos:
                videos[f].append((t, n, i))
        jobs.extend((a.root, a.out, k, f, s, req) for f, req in videos.items() if req)
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(encode, jobs))


if __name__ == "__main__":
    main()
