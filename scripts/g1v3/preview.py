"""Extract a self-contained v3 pipeline check from verified caches. Preserve split membership."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from aoc.streams import sha256
from aoc.v2 import part
from aoc.v3_phases import PhaseBook
from scripts.g1v3.pack import finalize


def preview(root, dst):
    root = root.resolve()
    rows = list(map(json.loads, (root / "index.jsonl").open()))
    book = PhaseBook(root / "phases")
    ready = [
        r
        for r in rows
        if r.get("rgb") and (root / r["rgb"][0]).with_suffix(".json").is_file()
    ]
    selected = []
    for split, hand in [
        ("train", "Brainco"),
        ("train", "Inspire"),
        ("train", "Dex1"),
        ("val", None),
        ("test", None),
    ]:
        matches = [
            r
            for r in ready
            if r["split"] == split and (not hand or r["hand_type"] == hand)
        ]
        selected.append(
            min(
                matches,
                key=lambda r: (not r.get("go"), not r.get("reach"), r["frames"]),
            )
        )
    if not any(r.get("go") for r in selected if r["split"] == "train"):
        raise ValueError("training check needs an instruction pair")
    selected.append(
        next(
            r
            for r in rows
            if r["simulated"] and r["split"] == "train" and r.get("reach")
        )
    )
    dst.mkdir(parents=True, exist_ok=False)
    for k in ("codec.npz", "stats.npz"):
        shutil.copyfile(root / k, dst / k)
    for name in ("hands", "poses", "rgb", "hand_z", "phases"):
        (dst / name).mkdir()
    # Slice and remap actual bytes, with no references outside the small root.
    ids = []
    for i, r in enumerate(selected):
        ids.append(r["hash"])
        for key, name in [("pose", "poses"), ("hand", "hands"), ("hand_z", "hand_z")]:
            if key in r:
                buf = part(root, r[key])
                path = f"{name}/{i}.bin"
                (dst / path).write_bytes(buf)
                r[key] = [path, 0, len(buf)]
        if r.get("rgb"):
            name, first, n = r["rgb"]
            with (root / name).open("rb") as fp:
                fp.seek(8 * first)
                off = np.frombuffer(fp.read((n + 1) * 8), "<u8")
                fp.seek(int(off[0]))
                data = fp.read(int(off[-1] - off[0]))
            file = f"rgb/{i}.bin"
            (dst / file).write_bytes(
                (off - off[0] + 8 * (n + 1)).astype("<u8").tobytes() + data
            )
            r["rgb"] = [file, 0, n]
            for k in ["rgb_right", "views", "ego", "camera"]:
                r.pop(k, None)
    reused = json.loads((root / "reuse.json").read_text())
    (dst / "reuse.json").write_text(
        json.dumps({k: reused[k] for k in ids if k in reused}) + "\n"
    )
    (dst / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in selected))
    off = np.load(root / "phases/offsets.npy")
    off = off[np.isin(off["hash"], np.array(ids, dtype="S64"))]
    spans = []
    offset = 0
    for r in off:
        start, n = int(r["offset"]), int(r["count"])
        spans.append(book.labels_array[start : start + n])
        r["offset"] = offset
        offset += n
    np.save(dst / "phases/offsets.npy", off)
    np.save(dst / "phases/labels.npy", np.concatenate(spans))
    shutil.copyfile(root / "phases/phrases.json", dst / "phases/phrases.json")
    meta = {
        "version": book.manifest["version"],
        "spans": len(off),
        "events": offset,
        "preview": True,
    }
    (dst / "phases/manifest.json").write_text(json.dumps(meta) + "\n")
    for file in ("views.lock.json", "sources.lock.json"):
        (dst / file).write_text("{}\n")
    finalize(dst)
    meta = json.loads((dst / "v3.json").read_text())
    meta["preview"] = True
    for sub in ("poses", "rgb"):
        for p in (dst / sub).iterdir():
            meta["sha256"][str(p.relative_to(dst))] = sha256(p)
    (dst / "v3.json").write_text(json.dumps(meta, indent=2) + "\n")
    for r in selected:
        print(r["split"], r["episode"], r["frames"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    preview(args.root, args.dst)
