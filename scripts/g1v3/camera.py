"""Prepare causal 320x240 head-camera clips from pinned original 30 Hz MP4s.

Download one source at a time per worker. Only temporary MP4 copies are removed.
The cache table contains uint64 offsets for 5 Hz JPEGs across all retained spans.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from aoc.streams import sha256
from aoc.v3 import eye, select_eye
from scripts.g1v2.expand_rgb import decode
from scripts.g1v2.fetch import fetch, local_path, matches

FFMPEG = {
    "ffmpeg": "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99",
    "ffprobe": "4f231a1960d83e403d08f7971e271707bec278a9ae18e21b8b5b03186668450d",
}


def av1_available():
    """The head-camera files require a CPU decoder, including on download-only hosts."""
    if not all(shutil.which(binary) for binary in FFMPEG):
        return False
    try:
        subprocess.run(
            ["ffprobe", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=15,
        )
        decoders = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-decoders"],
            stderr=subprocess.STDOUT,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    # Some builds advertise only the hardware-dependent av1 or av1_cuvid entries.
    return bool(re.search(rb"(?m)^\s*V\S*\s+(?:libdav1d|libaom-av1)\s", decoders))


def tools(root):
    if av1_available():
        return
    bin_dir = root / "tools"
    bin_dir.mkdir(exist_ok=True, parents=True)
    for binary, h in FFMPEG.items():
        path = bin_dir / binary
        if path.exists():
            if sha256(path) != h:
                raise ValueError(f"unexpected binary {path}")
        else:
            with tempfile.TemporaryDirectory(dir=bin_dir) as t:
                target = Path(t) / binary
                url = f"https://github.com/eugeneware/ffmpeg-static/releases/download/b6.1.1/{binary}-linux-x64"
                subprocess.run(
                    [
                        "curl",
                        "-q",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--proto",
                        "=https",
                        "--max-filesize",
                        "81000000",
                        "-o",
                        target,
                        url,
                    ],
                    check=True,
                )
                if sha256(target) != h:
                    raise ValueError("incorrect FFmpeg checksum")
                target.replace(path)
        path.chmod(0o755)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]
    if not av1_available():
        raise RuntimeError(
            f"Cannot run FFprobe and a software AV1 decoder from {bin_dir}. "
            "Check executable permissions or install FFmpeg with libdav1d."
        )


def jobs(root):
    view = eye()
    folder = "ego" if view == "left" else "ego_right"
    locks = json.loads((root / "views.lock.json").read_text())
    groups = defaultdict(list)
    with (root / "index.jsonl").open() as fp:
        for r in map(json.loads, fp):
            if r["simulated"]:
                continue
            select_eye(r, view)
            src = r["source"]
            name, start = r["camera"]
            spec = locks[src]
            n, h = spec["files"][name]
            cache, offset, length = r["rgb"]
            if not (
                r["fps"] == 30
                and length == (r["frames"] - 1) // 6
                and start >= 0
                and re.fullmatch(r"[0-9a-f]{64}", h)
                and cache == f"rgb/{h}.bin"
                and re.fullmatch(r"G1_WBT_[A-Za-z0-9_]+", src)
                and re.fullmatch(
                    r"videos/observation[.]images[.]head_stereo_(left|right)/chunk-\d{3}/file-\d{3}[.]mp4",
                    name,
                )
                and r["ego"] == folder + "/" + src + "/" + name.split("/", 2)[-1]
            ):
                raise ValueError(f"bad camera pin {src}/{name}")
            groups[(src, name, r["ego"], n, h)].append((start, r["frames"], offset))
    if len({k[-1] for k in groups}) != len(groups):
        raise ValueError("duplicate MP4 with different clocks")
    for spans in groups.values():
        cursor = 0
        end = 0
        spans.sort()
        for start, n, first in spans:
            if start < end or n <= 6 or first != cursor:
                raise ValueError("invalid camera timeline")
            cursor += (n - 1) // 6
            end = start + n
    return sorted(groups.items())


def stamp(job):
    return hashlib.sha256(json.dumps(["g1-rgb320-v1", job]).encode()).hexdigest()


def encode(video, spans, path):
    with tempfile.TemporaryDirectory(dir=path.parent) as name:
        tmp = Path(name) / "spans.bin"
        locations = decode(video, spans, tmp, resolution=(320, 240))
        count = sum((n - 1) // 6 for _, n, _ in spans)
        bounds = [8 * (count + 1)]
        with tmp.open("rb") as fp, path.open("wb") as out:
            out.seek(bounds[0])
            for (index, start, size), (_, n, expected) in zip(
                locations, spans, strict=True
            ):
                m = (n - 1) // 6
                if index != expected or index != len(bounds) - 1 or start != fp.tell():
                    raise ValueError("span table order changed")
                local = np.frombuffer(fp.read(4 * (m + 1)), "<u4").astype("i8")
                if (
                    local[0] != 4 * (m + 1)
                    or local[-1] != size
                    or np.any(np.diff(local) <= 0)
                ):
                    raise ValueError("invalid JPEG bounds")
                bounds.extend((local[1:] - local[0] + bounds[-1]).tolist())
                out.write(fp.read(size - int(local[0])))
            if out.tell() != bounds[-1] or len(bounds) != count + 1:
                raise ValueError("invalid JPEG lengths")
            out.seek(0)
            out.write(np.asarray(bounds, dtype="<u8").tobytes())
    return count


def materialize(root, job, base, local=(), keep=False):
    (src, name, asset, n, h), spans = job
    dest = local_path(root, f"rgb/{h}.bin")
    marker = dest.with_suffix(".json")
    key = stamp(job)
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["key"] == key and matches(dest, saved["size"], saved["sha256"]):
            return saved
        raise ValueError(
            f"cache corrupt or obsolete: {dest}. Move this cache and .json aside."
        )
    dest.parent.mkdir(exist_ok=True, parents=True)
    video = next(
        (folder / src / name for folder in local if (folder / src / name).is_file()),
        None,
    )
    remove = False
    if video is not None:
        if not matches(video, n, h):
            raise ValueError(f"wrong source {video}")
    elif (root / asset).is_file():
        video = root / asset
        if not matches(video, n, h):
            raise ValueError(f"wrong native MP4 {video}")
    elif base:
        folder = root if keep else root / ".video-tmp"
        fetch(folder, base, asset, n, h, False)
        video = folder / asset
        remove = not keep
    else:
        raise FileNotFoundError(asset)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "cache"
        count = encode(video, spans, path)
        item = {
            "key": key,
            "sha256": sha256(path),
            "size": path.stat().st_size,
            "images": count,
        }
        path.replace(dest)
        tag = Path(tmp) / "marker"
        tag.write_text(json.dumps(item) + "\n")
        tag.replace(marker)
    if remove:
        video.unlink()
    return item


def run(root, base, local=(), keep=False, workers=4, available=False):
    group = jobs(root)
    if available:
        group = [
            j for j in group if any((p / j[0][0] / j[0][1]).is_file() for p in local)
        ]
    if not group or workers < 1:
        raise ValueError("empty camera job set or no workers")
    print(
        "Source assets, GB",
        len(group),
        round(sum(j[0][3] for j in group) / 1e9, 3),
        flush=True,
    )
    size = images = 0
    with (
        (root / ".rgb.lock").open("a") as lock,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A completed cache is usable offline without FFmpeg. Each marker and
        # its shard still go through materialize's full checksum validation.
        if any(not (root / "rgb" / f"{key[-1]}.json").is_file() for key, _ in group):
            tools(root)
        pending = {
            pool.submit(materialize, root, j, base, local, keep): j[0][2] for j in group
        }
        try:
            for i, future in enumerate(as_completed(pending), 1):
                row = future.result()
                size += row["size"]
                images += row["images"]
                if i % 10 == 0 or i == len(group) or i == 1:
                    print(
                        f"verified {i}/{len(group)} {images} frames {size / 1e9:.3f} GB",
                        flush=True,
                    )
        except BaseException:
            print("Failed camera", pending[future], flush=True)
            for f in pending:
                f.cancel()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--local", type=Path, action="append", default=[])
    parser.add_argument(
        "--available",
        action="store_true",
        help="Only validate existing local inputs during dataset QA",
    )
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    base = None
    if a.manifest:
        from scripts.g1v2.fetch import manifest

        repo, sha, _ = manifest(a.manifest)
        base = f"https://huggingface.co/datasets/{repo}/resolve/{sha}/"
    run(a.data.resolve(), base, a.local, a.keep, a.workers, a.available)


if __name__ == "__main__":
    main()
