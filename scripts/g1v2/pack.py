"""Deterministic packs of independently compressed pose and camera spans."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .convert import BAD
from .vision import metadata


class Pack:
    def __init__(self, out, name):
        self.out = out
        self.name = name
        self.i = 0
        self.fp = None
        (out / name).mkdir(exist_ok=True, parents=True)

    def add(self, b):
        if self.fp is None or self.fp.tell() + len(b) > 32 * 2**20:
            self.close()
            self.file = f"{self.name}/{self.i:04}.bin"
            self.i += 1
            self.fp = (self.out / self.file).open("wb")
        off = self.fp.tell()
        self.fp.write(b)
        return [self.file, off, len(b)]

    def close(self):
        if self.fp:
            self.fp.close()


def segment(path, off, size):
    with path.open("rb") as f:
        f.seek(off)
        b = f.read(size)
    if len(b) != size:
        raise ValueError(path)
    return b


def poses(a, sources):
    sim = a.part == "sim"
    output = Pack(a.out, a.part)
    count = Counter()
    seen = set()
    ids = set()
    with (a.out / f"{a.part}.jsonl").open("w") as manifest:
        for k, s in sorted(sources.items()):
            if sim != (s["group"] in ("v2", "v3")):
                continue
            for f in sorted(s["files"]):
                if not f.startswith("data/") or (s["group"], f) in BAD:
                    continue
                path = a.stage / k / Path(f).parent.name / Path(f).stem
                meta = json.loads(path.with_suffix(".json").read_text())
                for i, n in meta["episodes"]:
                    if (k, i) in ids:
                        raise ValueError(f"split episode {k} {i}")
                    ids.add((k, i))
                    count["raw_frames"] += n
                count["invalid_clocks"] += len(meta["invalid_clocks"])
                for r in meta["rows"]:
                    if not isinstance(r["task"], str) or not r["task"].strip():
                        raise ValueError(k)
                    if r["hash"] in seen:
                        count["duplicates"] += 1
                        count["duplicate_frames"] += r["frames"]
                        continue
                    seen.add(r["hash"])
                    b = segment(
                        path.with_suffix(".bin"), r.pop("offset"), r.pop("size")
                    )
                    r["pose"] = output.add(b)
                    count["segments"] += 1
                    count["retained"] += r["frames"]
                    manifest.write(
                        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
    output.close()
    count["episodes"] = len(ids)
    (a.out / f"{a.part}.audit.json").write_text(json.dumps(count, indent=2))
    print(a.part, count, count["retained"] / (50 if sim else 30) / 3600)


def cameras(a, sources):
    output = Pack(a.out, "rgb")
    cache = {}
    meta = {}
    with (
        (a.out / "real.jsonl").open() as fp,
        (a.out / "paired.jsonl").open("w") as records,
    ):
        for line in fp:
            r = json.loads(line)
            k = r["source"]
            if k not in meta:
                meta[k] = metadata(a.root, k, sources[k])
            # One 581-frame tail exists only in the upstream Parquet, without
            # an episode entry. Its packed bytes never enter the published index.
            if (
                r["episode"] == "G1_WBT_Dex1_Put_Clothes_into_Washing_Machine/154"
                and r["original_frames"] == 581
                and 154 not in meta[k]
            ):
                continue
            f, start, n, tasks = meta[k][r["original"]]
            # The frame's task_index resolves to a paraphrase of the single
            # episode-level action in this particular legacy snapshot.
            same_meaning = (
                k == "G1_WBT_Brainco_Collect_Plates_Into_Dishwasher"
                and tasks == ["take plates into dishwasher"]
                and r["task"] == "Collect the plates into the dishwasher"
            )
            if n != r["original_frames"] or not (r["task"] in tasks or same_meaning):
                raise ValueError((k, r["original"], n, tasks, r["task"]))
            r["camera"] = [f, start + r["offset_frame"]]
            path = a.cameras / k / Path(f).parent.name / Path(f).stem
            loc = path.with_suffix(".json")
            if loc.is_file() and r["offset_frame"] == 0:
                if path not in cache:
                    cache[path] = json.loads(loc.read_text())
                off, size = cache[path][str(r["original"])]
                r["rgb"] = output.add(segment(path.with_suffix(".bin"), off, size))
            records.write(
                json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
    output.close()
    print("paired camera files", len(cache))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["sim", "real", "rgb"])
    for name, default in [
        ("root", "raw"),
        ("stage", "stage"),
        ("out", "release"),
        ("cameras", "cameras"),
        ("lock", "picked.json"),
    ]:
        p.add_argument("--" + name, type=Path, default=Path(default))
    a = p.parse_args()
    sources = json.loads(a.lock.read_text())
    (cameras if a.part == "rgb" else poses)(a, sources)


if __name__ == "__main__":
    main()
