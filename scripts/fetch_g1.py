"""Retrieve a pinned subset from the original Hub. No remote code or auth."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DS = "unitreerobotics/G1_WBT_SMPL_Inspire_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher"
REV = "e93531d21480a5fc9f58e380e4a5bb22610ddd64"


SOURCES = {
    "wbt": (DS, REV),
    "box": (
        "unitreerobotics/G1_WBT_SMPL_Inspire_Box_From_Drawer_To_Coffee_Table",
        "a4ac904ab006a185fa57a3bd318a8ec3ea46ebf1",
    ),
}


def fetch(root, relative, info, hub, ds, rev):
    dest = root / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".part")
    if not dest.exists() and (not temp.exists() or temp.stat().st_size != info["size"]):
        link = f"{hub}/datasets/{ds}/resolve/{rev}/{relative}"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--http1.1",
                "-C",
                "-",
                "--connect-timeout",
                "15",
                "--retry",
                "3",
                "--max-time",
                "900",
                "--max-filesize",
                str(info["size"] + 1),
                link,
                "-o",
                str(temp),
            ],
            check=True,
        )
    f = dest if dest.exists() else temp
    if f.stat().st_size != info["size"]:
        raise ValueError(f"{f}: incomplete")
    digest = hashlib.sha256()
    with f.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    checksum = digest.hexdigest()
    if "lfs" in info:
        if checksum != info["lfs"]["oid"]:
            raise ValueError(f"{f}: failed sha256")
    else:
        git_digest = hashlib.sha1(
            f"blob {info['size']}\0".encode() + f.read_bytes()
        ).hexdigest()
        if git_digest != info["oid"]:
            raise ValueError(f"{f}: failed git blob")
    if not dest.exists():
        temp.rename(dest)
    print(relative, checksum, flush=True)
    return relative, checksum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--video-shards", type=int, default=1)
    ap.add_argument("--hub", default="https://huggingface.co")
    ap.add_argument("--source", choices=list(SOURCES), default="wbt")
    args = ap.parse_args()
    ds, rev = SOURCES[args.source]
    root = args.root or Path("data") / args.source
    root.mkdir(parents=True, exist_ok=True)
    listing = root / "index.json"
    if not listing.exists():
        url = f"{args.hub}/api/datasets/{ds}/tree/{rev}?recursive=true&limit=1000"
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
                str(listing),
            ],
            check=True,
        )
    meta = {i["path"]: i for i in json.loads(listing.read_text())}
    names = [
        "meta/episodes/chunk-000/file-000.parquet",
        "data/chunk-000/file-000.parquet",
        "meta/tasks.parquet",
        "meta/info.json",
        "README.md",
    ]
    names += [
        f"videos/observation.images.head_stereo_left/chunk-000/file-{i:03}.mp4"
        for i in range(args.video_shards)
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        files = dict(
            pool.map(
                lambda name: fetch(root, name, meta[name], args.hub, ds, rev), names
            )
        )
    (root / "source.json").write_text(
        json.dumps({"dataset": ds, "revision": rev, "hashes": files}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
