"""Preview or fetch original Unitree wrist MP4 shards for selected G1 v3 episodes.

Example (append --download to fetch the files shown)::

    python -m scripts.g1v3.wrists --data data/g1 --source G1_WBT_Brainco_Adjust_Sickbed --side left --episode 0

Several episodes can share a file. These optional 30 Hz shards never change
the head-camera cache, index or training inputs.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.g1v2 import fetch

CATALOG = Path(__file__).resolve().parents[2] / "results/v2/sources.json"
# Verify the index and file inventory independently of the supplied DATA dir.
# These pins cover the G1 v3.0 release, including its MP4 sizes and LFS hashes.
VIEWS_SHA = "68353b918be160ca34c29f8a1129666e7e74d256a50c3d78a42f79e1545c625c"
INDEX_SHA = "e35b814cdac117d891a2ff6d8e6421e532485e13f762de9b0b38049f69280c5b"


def _source(data, source):
    if not re.fullmatch(r"G1_WBT_[A-Za-z0-9_]+", source):
        raise ValueError("expected a G1_WBT_ dataset name")
    raw = (data / "views.lock.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != VIEWS_SHA:
        raise ValueError("views.lock.json differs from G1 v3.0")
    spec = json.loads(raw).get(source)
    repo = f"unitreerobotics/{source}"
    if (
        not spec
        or spec["repo"] != repo
        or not re.fullmatch(r"[0-9a-f]{40}", spec["revision"])
    ):
        raise ValueError("unknown Unitree wrist source or invalid revision")
    approved = [
        s
        for s in json.loads(CATALOG.read_text())["sources"]
        if s["repo"] == repo
        and s["revision"] == spec["revision"]
        and s["license"] == "apache-2.0"
        and s["gated"] is False
        and not s.get("private")
        and s["excluded"] is None
    ]
    if len(approved) != 1:
        raise ValueError("source is not in the approved public Unitree snapshot")
    return spec


def _select(data, source, spec, side, episodes):
    sides = ("left", "right") if side == "both" else (side,)
    if not set(sides) <= {"left", "right"}:
        raise ValueError("unknown wrist side")
    requested = set(episodes)
    found = set()
    files = {}
    digest = hashlib.sha256()
    with (data / "index.jsonl").open("rb") as lines:
        for line in lines:
            digest.update(line)
            row = json.loads(line)
            if row["source"] != source:
                continue
            number = row["original"]
            if requested and number not in requested:
                continue
            if (
                row["simulated"]
                or row["fps"] != 30
                or type(number) is not int
                or number < 0
                or row["episode"] != f"{source}/{number}"
            ):
                raise ValueError("invalid G1 episode")
            found.add(number)
            for camera in sides:
                name, start = row["views"][f"wrist_{camera}"]
                if (
                    type(start) is not int
                    or start < 0
                    or not re.fullmatch(
                        rf"videos/observation[.]images[.]wrist_{camera}/chunk-[0-9]{{3}}/file-[0-9]{{3}}[.]mp4",
                        name,
                    )
                ):
                    raise ValueError("invalid wrist camera reference")
                size, sha = spec["files"][name]
                if (
                    type(size) is not int
                    or size <= 0
                    or not re.fullmatch("[0-9a-f]{64}", sha)
                ):
                    raise ValueError("invalid wrist MP4 pin")
                files[name] = (size, sha)
    if digest.hexdigest() != INDEX_SHA:
        raise ValueError("index.jsonl differs from G1 v3.0")
    if not found or requested - found:
        raise ValueError(
            f"missing retained episodes in {source} {sorted(requested - found)}"
        )
    return len(found), files


def run(data, source, side="both", episodes=(), download=False):
    data = Path(data).resolve(strict=True)
    spec = _source(data, source)
    count, files = _select(data, source, spec, side, episodes)
    dest = data / "wrists" / source
    if dest.parent.is_symlink() or dest.is_symlink():
        raise ValueError("unsafe wrist destination")
    # Check all paths before making the first request. fetch() rechecks on use.
    for name in files:
        fetch.local_path(dest, name)
        fetch.local_path(dest, name + ".part")
    total = sum(size for size, _ in files.values())
    mode = "download" if download else "dry run"
    print(
        f"{mode} • {spec['repo']}@{spec['revision']} • {count} episode{'s' if count != 1 else ''} • "
        f"{len(files)} full MP4 file{'s' if len(files) != 1 else ''} • {total} bytes ({total / 2**30:.3f} GiB) • {dest}",
        flush=True,
    )
    for name in sorted(files):
        print(f"{name}  {files[name][0]} bytes")
    if not download:
        print(
            "No downloads. Add --download to fetch these complete shards, which may contain other episodes."
        )
        return
    base = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/"
    for i, name in enumerate(sorted(files), 1):
        fetch.fetch(dest, base, name, *files[name], check=False)
        print(f"{i}/{len(files)} verified {name}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="G1 v3.0 directory with index.jsonl and views.lock.json",
    )
    p.add_argument(
        "--source", required=True, help="exact source name in the release index"
    )
    p.add_argument("--side", choices=("left", "right", "both"), default="both")
    p.add_argument(
        "--episode",
        dest="episodes",
        action="append",
        type=int,
        default=[],
        help="original episode number within the source, repeatable (default all)",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="download to DATA/wrists after validation",
    )
    args = p.parse_args(argv)
    try:
        run(**vars(args))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
