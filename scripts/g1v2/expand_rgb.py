"""Materialize additional causal G1 left-eye clips in a separate local dataset."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from aoc.streams import sha256

from .fetch import fetch, matches
from .release import duration

CAMERA = re.compile(
    r"videos/observation\.images\.head_stereo_left/chunk-\d{3}/file-\d{3}\.mp4"
)
HOST = "https://huggingface.co"
FORMAT = "rgb128x96-5hz-jpeg85-v1"


def plan(rows, lock):
    jobs = defaultdict(list)
    for idx, r in enumerate(rows):
        if (
            r.get("rgb")
            or not r.get("camera")
            or r["source"] == "kimodo_mm"
            or r["simulated"]
        ):
            continue
        source = r["source"]
        name, start = r["camera"]
        s = lock[source]
        size, digest = s["files"][name]
        if not (
            re.fullmatch("G1_WBT_[a-zA-Z0-9_]+", source)
            and s["repo"] == "unitreerobotics/" + source
            and re.fullmatch("[0-9a-f]{40}", s["revision"])
            and s["group"] in ("wbt", "legacy")
            and r["fps"] == s["fps"] == 30
            and CAMERA.fullmatch(name)
            and re.fullmatch("[0-9a-f]{64}", digest)
            and type(size) is int
            and size > 0
            and type(start) is int
            and start >= 0
            and type(r["frames"]) is int
            and r["frames"] > 6
        ):
            raise ValueError(f"Invalid pinned camera or clock at row {idx}")
        jobs[source, name].append((start, r["frames"], idx))
    for pair, requests in jobs.items():
        requests.sort()
        if any(a + n > b for (a, n, _), (b, _, _) in itertools.pairwise(requests)):
            raise ValueError(f"overlapping camera spans {pair}")
    return sorted(jobs.items())


def probe(path, required):
    """Inspect presentation timestamps without a second full video decode."""
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,time_base,nb_frames:packet=pts",
            "-of",
            "json",
            path,
        ]
    )
    obj = json.loads(result)
    [stream] = obj["streams"]
    base = Fraction(stream["time_base"])
    pts = sorted(int(p["pts"]) for p in obj["packets"])
    if not (
        Fraction(stream["avg_frame_rate"]) == 30
        and (stream["width"], stream["height"]) == (640, 480)
        and len(pts) == int(stream["nb_frames"])
        and len(pts) >= required
    ):
        raise ValueError(f"Camera length, geometry or rate mismatch in {path}")
    if any(t * base.numerator * 30 != n * base.denominator for n, t in enumerate(pts)):
        raise ValueError(f"Irregular camera PTS in {path}")
    return base


@lru_cache(maxsize=1)
def passthrough():
    # FFmpeg 4 lacks fps_mode. FFmpeg 9 has removed vsync.
    opts = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "full"], stderr=subprocess.STDOUT
    )
    if b"-fps_mode" in opts:
        return ("-fps_mode", "passthrough")
    return ("-vsync", "0")


def decode(path, requests, dest, *, resolution=(128, 96)):
    width, height = resolution
    base = probe(path, max(a + n for a, n, _ in requests))
    expr = "+".join(
        f"between(n,{a + 6},{a + n - 1})*not(mod(n-{a},6))" for a, n, _ in requests
    )
    # Check the selected PTS as well as packet timestamps. Drop/repeated frames
    # would otherwise silently change the observation supplied to a decision.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-nostdin",
        "-xerror",
        "-threads",
        "2",
        "-filter_threads",
        "1",
        "-copyts",
        "-i",
        path,
        "-map",
        "0:v:0",
        "-vf",
        f"select='{expr}',showinfo,scale={width}:{height}:flags=bicubic",
        *passthrough(),
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    locations = []
    expected = []
    with tempfile.TemporaryFile() as log, dest.open("wb") as fp:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log) as proc:
            try:
                for a, n, idx in requests:
                    times = range(a + 6, a + n, 6)
                    expected.extend(times)
                    pos = fp.tell()
                    bounds = [4 * (len(times) + 1)]
                    fp.seek(pos + bounds[0])
                    for t in times:
                        data = proc.stdout.read(width * height * 3)
                        if len(data) != width * height * 3:
                            raise ValueError(f"Short camera decode at {t} in {path}")
                        image = Image.frombytes("RGB", resolution, data)
                        image.save(fp, format="JPEG", quality=85, subsampling=2)
                        bounds.append(fp.tell() - pos)
                    fp.seek(pos)
                    fp.write(np.asarray(bounds, dtype="<u4").tobytes())
                    fp.seek(pos + bounds[-1])
                    locations.append([idx, pos, bounds[-1]])
                if proc.stdout.read(1) or proc.wait():
                    raise ValueError(f"Unexpected camera output in {path}")
            except ValueError as exc:
                log.seek(max(0, log.tell() - 1000))
                raise ValueError(
                    f"{exc}\n{log.read().decode(errors='replace')}"
                ) from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
        log.seek(0)
        actual = [
            (int(i), int(p))
            for i, p in re.findall(rb"\bn:\s*(\d+)\s+pts:\s*(-?\d+)", log.read())
        ]
        if len(actual) != len(expected) or any(
            i != n or p * base * 30 != expected[n] for n, (i, p) in enumerate(actual)
        ):
            raise ValueError(f"Decoded camera PTS mismatch in {path}")
    return locations


def job_key(job):
    return hashlib.sha256(json.dumps(job).encode()).hexdigest()


def materialize(job, lock, stage, local):
    (k, name), requests = job
    src = lock[k]
    size, digest = src["files"][name]
    key = job_key(job)
    done = stage / "done" / (key + ".json")
    if done.exists():
        rec = json.loads(done.read_text())
        if not (
            rec["source"] == k
            and rec["camera"] == name
            and re.fullmatch("[0-9a-f]{64}", rec["sha256"])
            and [idx for idx, _, _ in rec["rows"]] == [idx for _, _, idx in requests]
        ):
            raise ValueError(f"Invalid resume marker {done}")
        pos = 0
        for (_, off, count), (_, n, _) in zip(rec["rows"], requests):
            if off != pos or count <= 4 * (1 + (n - 1) // 6):
                raise ValueError(f"Invalid resume offsets {done}")
            pos += count
        if pos != rec["size"]:
            raise ValueError(f"Invalid resume size {done}")
        if matches(
            stage / "data/rgb-extra" / (rec["sha256"] + ".bin"),
            rec["size"],
            rec["sha256"],
        ):
            return rec
    # Never pass a user-owned source path to a downloader. Only scratch copies
    # in this build can be removed after the JPEG shard commits successfully.
    folder = stage / "download" / k
    path = (local if local else stage / "download") / k / name
    if local:
        if not matches(path, size, digest):
            raise ValueError(f"Invalid local MP4 {path}")
    else:
        base = f"{HOST}/datasets/{src['repo']}/resolve/{src['revision']}/"
        fetch(folder, base, name, size, digest, check=False)
    tmp = stage / "done" / (key + ".tmp")
    loc = decode(path, requests, tmp)
    sha = sha256(tmp)
    rec = {
        "source": k,
        "camera": name,
        "sha256": sha,
        "size": tmp.stat().st_size,
        "rows": loc,
    }
    tmp.replace(stage / "data/rgb-extra" / (sha + ".bin"))
    tmp.write_text(json.dumps(rec))
    tmp.replace(done)
    if not local:
        path.unlink()
    return rec


def expand(data, out, limit=0, workers=3, local=None, dry=False):
    if out.is_symlink():
        raise ValueError("Output may not be a symlink")
    data, out = data.resolve(), out.resolve()
    if out.is_relative_to(data) or data.is_relative_to(out) or limit < 0 or workers < 1:
        raise ValueError(
            "Use disjoint source and output folders and a positive worker count"
        )
    stage = out.with_name("." + out.name + ".partial")
    if data.is_relative_to(stage) or stage.is_relative_to(data) or stage.is_symlink():
        raise ValueError("Staging must be separate from the input")
    if local:
        local = local.resolve()
        if (
            local.is_relative_to(stage)
            or stage.is_relative_to(local)
            or out.is_relative_to(local)
            or local.is_relative_to(out)
        ):
            raise ValueError("Use a separate read-only source video directory")
    if (data / "rgb-extra").exists() or (data / "expansion.json").exists():
        raise ValueError("Start from the original packed corpus")
    inputs = {p: sha256(data / p) for p in ("index.jsonl", "sources.lock.json")}
    lock = json.loads((data / "sources.lock.json").read_text())
    with (data / "index.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    jobs = plan(rows, lock)
    todo = jobs[: limit or None]
    report = {
        "missing_shards": len(jobs),
        "selected_shards": len(todo),
        "source_bytes": sum(lock[k]["files"][f][0] for (k, f), _ in todo),
        "additional_frames": sum(
            (n - 1) // 6 for _, spans in todo for _, n, _ in spans
        ),
        "additional_hours": sum(n - 1 for _, spans in todo for _, n, _ in spans)
        / 108000,
        "input_rgb_hours": sum(duration(r) for r in rows if r.get("rgb")),
    }
    print(json.dumps(report), flush=True)
    if dry:
        return report
    if not todo:
        raise ValueError("No eligible missing RGB spans")
    tools = ["ffmpeg", "ffprobe"] + ([] if local else ["curl"])
    for name in tools:
        if shutil.which(name) is None:
            raise RuntimeError(f"Missing required program: {name}")
    if b"-fps_mode" not in subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "full"]
    ):
        raise RuntimeError("Use ffmpeg with -fps_mode passthrough")
    if out.exists():
        raise FileExistsError(
            f"Choose a new destination. Existing dataset protected: {out}"
        )
    config = stage / "config.json"
    if stage.exists() and (not config.is_file() or config.is_symlink()):
        raise FileExistsError(f"Unrecognized staging directory: {stage}")
    # An interrupted build may have been moved or edited. Never write through
    # a staged link into the original dataset or a local source video folder.
    for p in stage.rglob("*"):
        if p.is_symlink() or (p.is_file() and p.stat().st_nlink != 1):
            raise ValueError(f"Unexpected link in staging directory: {p}")
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / "build.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            raise FileExistsError(out)
        inputs.update({p: sha256(data / p) for p in ("codec.npz", "stats.npz")})
        settings = {
            "format": FORMAT,
            "limit": limit,
            "data": str(data),
            "input": inputs,
        }
        if config.exists() and json.loads(config.read_text()) != settings:
            raise ValueError(
                "Different source, version or limit. Choose another output."
            )
        if not config.exists():
            config.write_text(json.dumps(settings))
        for d in ("data/rgb-extra", "done"):
            (stage / d).mkdir(parents=True, exist_ok=True)
        dest = stage / "data"
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(materialize, j, lock, stage, local) for j in todo]
            try:
                for i, future in enumerate(futures, 1):
                    rec = future.result()
                    for idx, off, size in rec["rows"]:
                        rows[idx]["rgb"] = [
                            "rgb-extra/" + rec["sha256"] + ".bin",
                            off,
                            size,
                        ]
                    if not i % 10 or i == len(todo):
                        print(f"Verified {i}/{len(todo)} shards", flush=True)
            except BaseException:
                for task in futures:
                    task.cancel()
                raise
        # Do not copy old release metadata or mutate a shared data inode.
        for src in data.iterdir():
            if src.name in ("RELEASE.json", "index.jsonl", ".git", ".cache"):
                continue
            if src.is_dir():
                shutil.copytree(src, dest / src.name, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dest / src.name)
        if any(sha256(data / p) != h for p, h in settings["input"].items()):
            raise ValueError("Base corpus changed during acquisition")
        with (dest / "index.jsonl").open("w") as writer:
            for row in rows:
                writer.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
        report["index_sha256"] = sha256(dest / "index.jsonl")
        report["output_rgb_hours"] = sum(duration(r) for r in rows if r.get("rgb"))
        (dest / "expansion.json").write_text(
            json.dumps({**report, **settings}, indent=2) + "\n"
        )
        if out.exists():
            raise FileExistsError(out)
        dest.rename(out)
        # Remove only our own markers and empty scratch directories.
        for job in todo:
            (stage / "done" / (job_key(job) + ".json")).unlink()
        config.unlink()
        (stage / "build.lock").unlink()
        for folder, _, files in os.walk(stage, topdown=False):
            if not files and not any(Path(folder).iterdir()):
                Path(folder).rmdir()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=0, help="First N missing source MP4s, 0 for all"
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--local",
        type=Path,
        help="Read only local ROOT/SOURCE/videos/... files, no network",
    )
    parser.add_argument(
        "--plan", action="store_true", help="Estimate coverage and transfer size only"
    )
    args = parser.parse_args()
    expand(args.data, args.out, args.limit, args.workers, args.local, args.plan)


if __name__ == "__main__":
    main()
