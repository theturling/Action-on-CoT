"""Recover full pinned WBT states and the ego camera only, verified before use."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.fetch_g1 import SOURCES, fetch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hub", default="https://hf-mirror.com")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--modelscope",
        action="store_true",
        help="Mirror transport only, still require the exact pinned HF hashes",
    )
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    inputs = []
    for source, (ds, rev) in SOURCES.items():
        listing = Path("data") / source / "index.json"
        if not listing.is_file():
            listing.parent.mkdir(parents=True, exist_ok=True)
            url = f"{args.hub}/api/datasets/{ds}/tree/{rev}?recursive=true&limit=1000"
            temp = listing.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "90",
                    url,
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            json.loads(temp.read_text())
            temp.replace(listing)
        meta = json.loads(listing.read_text())
        for i in meta:
            n = i["path"]
            if i["type"] != "file":
                continue
            video = n.startswith("videos/observation.images.head_stereo_left/")
            if (
                n.startswith(("meta/", "data/"))
                or n == "README.md"
                or (video and not args.no_video)
            ):
                inputs.append((video, source, n, i, ds, rev))

    def one(a):
        _video, source, n, i, ds, rev = a
        file = args.out / source / n
        if file.exists() and file.stat().st_size != i["size"]:
            raise ValueError(f"Incomplete existing file {file}")
        try:
            hub, revision = (
                ("https://www.modelscope.cn", "master")
                if args.modelscope
                else (args.hub, rev)
            )
            _, sha = fetch(args.out / source, n, i, hub, ds, revision)
            return source, n, sha
        except (OSError, ValueError, subprocess.CalledProcessError) as e:
            print("retry required", source, n, str(e), flush=True)
            return source, n, None

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, sorted(inputs)))
    files = {
        s: {
            "dataset": ds,
            "revision": rev,
            "hashes": {n: h for name, n, h in rows if name == s and h},
        }
        for s, (ds, rev) in SOURCES.items()
    }
    for s, v in files.items():
        (args.out / s / "source.json").write_text(json.dumps(v, indent=2) + "\n")
    if not all(r[-1] for r in rows):
        raise RuntimeError("Re-run to complete missing files")


if __name__ == "__main__":
    main()
