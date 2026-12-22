"""Acquire pinned LeRobot files. Alternative endpoint allowed only for hash-checked source bytes."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def matches(path, size, oid):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256() if len(oid) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as fp:
        for part in iter(lambda: fp.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest() == oid


def fetch(job):
    folder, ds, rev, f, size, oid, host = job
    target = folder / f
    target.parent.mkdir(parents=True, exist_ok=True)
    if matches(target, size, oid):
        return True
    temp = target.with_suffix(target.suffix + ".part")
    for retry in range(3):
        if retry:
            time.sleep(retry * 2)
        url = f"{host}/datasets/{ds}/resolve/{rev}/{f}"
        if temp.exists() and temp.stat().st_size >= size:
            if matches(temp, size, oid):
                temp.replace(target)
                return True
            temp.unlink()
        proc = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "260",
                "--speed-limit",
                "12000",
                "--speed-time",
                "40",
                "-C",
                "-",
                "--max-filesize",
                str(size + 1),
                url,
                "-o",
                str(temp),
            ],
            check=False,
            capture_output=True,
        )
        if not proc.returncode and matches(temp, size, oid):
            temp.replace(target)
            print("ok", size, ds, f, flush=True)
            return True
    print("FAILED", ds, f, proc.returncode, flush=True)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lock", type=Path, default=Path("lock.json"))
    p.add_argument("--root", type=Path, default=Path("raw"))
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--groups", nargs="+", default=["wbt", "v2", "v3"])
    p.add_argument("--part", choices=["body", "vision"], default="body")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    jobs = []
    shard, count = map(int, a.shard.split("/"))
    for k, s in json.loads(a.lock.read_text()).items():
        if s["group"] not in a.groups:
            continue
        n = 0
        for f, (size, oid) in sorted(s["files"].items()):
            if f.startswith("videos/") != (a.part == "vision"):
                continue
            if a.limit and n >= a.limit:
                break
            if Path(k).name != k or ".." in Path(f).parts or f.startswith("/"):
                raise ValueError(f)
            n += 1
            jobs.append(
                (a.root / k, s["repo"], s["revision"], f, size, oid, a.endpoint)
            )
    jobs.sort(
        key=lambda r: (
            not r[1].startswith("cagataydev"),
            not r[3].startswith("meta"),
            r[1],
            r[3],
        )
    )
    jobs = jobs[shard::count]
    print(len(jobs), sum(j[4] for j in jobs), flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        ok = list(pool.map(fetch, jobs))
    print("verified", sum(ok), len(ok))
    if not all(ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
