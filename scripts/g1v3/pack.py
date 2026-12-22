"""Build v3 from pinned v2, original episode metadata, hands and per-camera LFS trees."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aoc.streams import sha256
from aoc.v2 import part
from aoc.v3 import FORMAT, decode_latent, encode_latent, slots
from scripts.g1v2.acquire import matches
from scripts.g1v2.expand_rgb import plan
from scripts.g1v2.pack import Pack
from scripts.g1v3.hands import decode_hand

VIEWS = ("head_stereo_left", "head_stereo_right", "wrist_left", "wrist_right")


def tree_lock(base, trees):
    """Consume the recursive HF trees at the pinned revisions, with LFS SHA-256s."""
    lock = json.loads((base / "sources.lock.json").read_text())
    result = {}
    for k, src in lock.items():
        if src["group"] not in ("wbt", "legacy"):
            continue
        files = {}
        path = trees / (src["revision"] + ".json")
        for r in json.loads(path.read_text()):
            name = r["path"]
            if (
                r["type"] == "file"
                and name.endswith(".mp4")
                and name.split("/")[0] == "videos"
            ):
                files[name] = [r["size"], r["lfs"]["oid"]]
        result[k] = {"repo": src["repo"], "revision": src["revision"], "files": files}
    return result


def view_index(raw, k, source):
    import pyarrow.parquet as pq

    result = {}
    for name, check in source["files"].items():
        if not name.startswith("meta/episodes/"):
            continue
        p = raw / k / name
        if not matches(p, *check):
            raise ValueError(f"wrong metadata {p}")
        cols = ["episode_index", "length"] + [
            f"videos/observation.images.{view}/{field}"
            for view in VIEWS
            for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
        ]
        for r in pq.read_table(p, columns=cols, use_threads=False).to_pylist():
            i = r["episode_index"]
            if i in result:
                raise ValueError("ambiguous video metadata")
            loc = {}
            for view in VIEWS:
                prefix = f"videos/observation.images.{view}/"
                c, f = r[prefix + "chunk_index"], r[prefix + "file_index"]
                start, end = (
                    r[prefix + "from_timestamp"] * 30,
                    r[prefix + "to_timestamp"] * 30,
                )
                if (
                    abs(round(start) - start) > 0.01
                    or abs(round(start) + r["length"] - end) > 0.01
                ):
                    raise ValueError(f"video clock {k} {i} {view}")
                loc[view] = [prefix + f"chunk-{c:03d}/file-{f:03d}.mp4", round(start)]
            result[i] = r["length"], loc
    return result


def add_right(rows, used):
    groups = defaultdict(list)
    for idx, row in enumerate(rows):
        if not row["simulated"]:
            name, first = row["views"]["head_stereo_right"]
            groups[row["source"], name].append((first, row["frames"], idx))
    for (src, name), spans in groups.items():
        h = used[src]["files"][name][1]
        offset = end = 0
        for start, length, idx in sorted(spans):
            if start < end:
                raise ValueError("overlapping right-camera intervals")
            count = (length - 1) // 6
            rows[idx]["rgb_right"] = [f"rgb/{h}.bin", offset, count]
            offset += count
            end = start + length


def make_index(base, raw, out, views):
    root = out.resolve()
    sources = json.loads((base / "sources.lock.json").read_text())
    rows = [json.loads(line) for line in (base / "index.jsonl").open()]
    hands = {h["hash"]: h for h in map(json.loads, (root / "hands/index.jsonl").open())}
    cams = {}
    used = {}
    pack = Pack(out, "hand_z")
    counts = defaultdict(Counter)
    stats = defaultdict(Counter)
    for r in rows:
        split = counts[r["split"]]
        split["spans"] += 1
        if r["simulated"]:
            split["sim_frames"] += r["frames"]
            continue
        k, i = r["source"], r["original"]
        if k not in cams:
            cams[k] = view_index(raw, k, sources[k])
            used[k] = {key: sources[k][key] for key in ("repo", "revision")}
            used[k]["files"] = {}
        length, loc = cams[k][i]
        if length != r["original_frames"] or r["fps"] != 30:
            raise ValueError("episode length")
        r["views"] = {}
        for view, (name, start) in loc.items():
            pin = views[k]["files"][name]
            if len(pin[1]) != 64 or (
                view == VIEWS[0] and pin != sources[k]["files"][name]
            ):
                raise ValueError("source hash mismatch")
            used[k]["files"][name] = pin
            r["views"][view] = [name, start + r["offset_frame"]]
        if r["camera"] != r["views"][VIEWS[0]]:
            raise ValueError("left eye offset mismatch")
        r.pop("rgb", None)
        h = hands.pop(r["hash"])
        if any(h[key] != r[key] for key in ("episode", "offset_frame", "frames")):
            raise ValueError("hand metadata mismatch")
        kind = h["hand_type"]
        r.update(hand=h["hand"], hand_type=kind)
        decoded = decode_hand(part(root, r["hand"]), kind)
        b = encode_latent(decoded, kind)
        x, valid = decode_latent(b, r["frames"])
        for j, key in enumerate(["state", "cmd"]):
            if not np.array_equal(
                x[j], slots(decoded[key], kind)
            ) or not np.array_equal(valid[j], slots(decoded[key + "_valid"], kind)):
                raise ValueError("hand slot mismatch")
            stats[kind][key + "_active_values"] += int(valid[j].sum())
        r["hand_z"] = pack.add(b)
        stats[kind]["frames"] += r["frames"]
        stats[kind]["spans"] += 1
        split["real_frames"] += r["frames"]
        split["real_spans"] += 1
        split["rgb_frames_5hz"] += (r["frames"] - 1) // 6
    pack.close()
    if hands:
        raise ValueError("unmatched hand spans")
    jobs = plan(rows, sources)
    for (k, name), requests in jobs:
        first = 0
        for start, n, idx in requests:
            r = rows[idx]
            r["ego"] = f"ego/{k}/" + name.split("/", 2)[-1]
            r["rgb"] = [
                "rgb/" + sources[k]["files"][name][1] + ".bin",
                first,
                (n - 1) // 6,
            ]
            first += (n - 1) // 6
    add_right(rows, used)
    if any(not r.get("rgb") for r in rows if not r["simulated"]):
        raise ValueError("missing ego")
    files = defaultdict(list)
    for source in used.values():
        for key, (size, digest) in source["files"].items():
            files[key.split("/")[1].split(".")[-1]].append(size)
    report = {
        "format": FORMAT,
        "splits": counts,
        "hand_slots": stats,
        "views": {
            name: {"files": len(values), "bytes": sum(values)}
            for name, values in files.items()
        },
    }
    with (out / "index.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    (out / "views.lock.json").write_text(json.dumps(used, sort_keys=True) + "\n")
    (out / "audit-v3.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def finalize(out):
    manifest = {
        str(p.relative_to(out)): sha256(p)
        for sub in ("hands", "phases", "hand_z")
        for p in sorted((out / sub).rglob("*"))
        if p.is_file()
    }
    for name in ["index.jsonl", "views.lock.json", "sources.lock.json", "reuse.json"]:
        manifest[name] = sha256(out / name)
    if "phases/manifest.json" not in manifest:
        raise ValueError("missing phase supervision")
    (out / "v3.json").write_text(
        json.dumps({"format": FORMAT, "sha256": manifest}, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base, out = args.base.resolve(), args.out.resolve()
    if out == base or (out / "v3.json").exists():
        raise ValueError("use a fresh v3 build directory")
    for k in ["real", "sim"]:
        shutil.copytree(base / k, out / k, dirs_exist_ok=True)
    for k in [
        "sources.lock.json",
        "reuse.json",
        "stats.npz",
        "codec.npz",
        "mm_pairs.npz",
        "benchmark.json",
        "benchmark.npz",
        "overlap.json",
        "LICENSE",
        "step5000.safetensors",
        "training-linux-x86_64.zip",
    ]:
        shutil.copyfile(base / k, out / k)
    views = (
        tree_lock(base, args.trees)
        if args.trees.is_dir()
        else json.loads(args.trees.read_text())
    )
    make_index(base, args.raw, out, views)
    finalize(out)


if __name__ == "__main__":
    main()
