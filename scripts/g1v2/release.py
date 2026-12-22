"""Build a deterministic split with independent Unitree task families for selection and test."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

OLD = {
    "G1_WBT_SMPL_Inspire_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher",
    "G1_WBT_SMPL_Inspire_Box_From_Drawer_To_Coffee_Table",
}


def canonical(s):
    return re.sub("[^a-z0-9]+", "", s.lower())


def families(rows):
    # Join hand variants, WBT versions, and repositories with identical instructions.
    names = {}
    parent = {}

    def root(k):
        while k != parent[k]:
            k = parent[k]
        return k

    for r in rows:
        k = r["source"]
        parent.setdefault(k, k)
        task = re.sub("^G1_WBT_(SMPL_)?(Brainco|Inspire|Dex1)_", "", k)
        for key in (canonical(task), canonical(r["task"])):
            if key:
                a, b = sorted((root(k), root(names.setdefault(key, k))))
                parent[b] = a
    return {k: root(k) for k in parent}


def duration(r):
    return (r["frames"] - 1) / r["fps"] / 3600


def assign(rows, target=5.7):
    mapping = families(rows)
    blocked = {mapping[k] for k in OLD if k in mapping}
    hours = Counter()
    vision = Counter()
    for r in rows:
        key = mapping[r["source"]]
        hours[key] += duration(r)
        if r.get("go") and r.get("rgb"):
            vision[key] += 1
    totals = Counter(val=0.0, test=0.0)
    held = {}
    order = sorted(
        set(hours) - blocked,
        key=lambda k: hashlib.sha256(("aoc2/" + k).encode()).digest(),
    )
    # Preserve task isolation under a fixed time budget. Reserve four
    # camera-rich forward families per split before the general draw.
    candidates = [k for k in order if hours[k] <= 1 and vision[k] >= 5]
    for i, key in enumerate(sorted(candidates, key=vision.get, reverse=True)[:8]):
        split = ("val", "test", "test", "val")[i % 4]
        if totals[split] + hours[key] <= target:
            held[key] = split
            totals[split] += hours[key]
    for key in order:
        if key in held or hours[key] > 1.5:
            continue
        split = min(totals, key=totals.get)
        if totals[split] + hours[key] > target:
            continue
        held[key] = split
        totals[split] += hours[key]
    for r in rows:
        k = r["source"]
        r["family"] = mapping[k]
        r["split"] = held.get(mapping[k], "train")
        if k in OLD and r["original"] % 10 >= 8:
            r["split"] = "retention"


def summarize(rows):
    fps = Counter()
    for r in rows:
        fps[r["fps"]] += r["frames"] - 1
    return {
        "hours": round(sum(n / hz / 3600 for hz, n in fps.items()), 6),
        "rgb_hours": round(sum(duration(r) for r in rows if "rgb" in r), 6),
        "simulated_hours": round(sum(duration(r) for r in rows if r["simulated"]), 6),
        "sources": len({r["source"] for r in rows}),
        "families_real": len({r["family"] for r in rows if not r["simulated"]}),
        "episodes": len({r["episode"] for r in rows}),
        "segments": len(rows),
        "frames": sum(r["frames"] for r in rows),
        "eligible_real_go_episodes": len(
            {r["episode"] for r in rows if r.get("go") and not r["simulated"]}
        ),
        "eligible_rgb_go_episodes": len(
            {r["episode"] for r in rows if r.get("go") and "rgb" in r}
        ),
        "event_indices": {
            ev: sum(len(r.get(ev, [])) for r in rows)
            for ev in ["start", "go", "stop", "reach", "idle"]
        },
    }


def build(src, out):
    def read(stem):
        return [json.loads(s) for s in (src / f"{stem}.jsonl").read_text().splitlines()]

    rows = read("paired")
    assign(rows)
    rows.extend(dict(r, split="train") for r in read("sim"))
    groups = defaultdict(list)
    splits = defaultdict(list)
    seen = set()
    videos = defaultdict(set)
    for r in rows:
        if r["hash"] in seen:
            raise ValueError("cross-source duplicate")
        seen.add(r["hash"])
        groups[r["group"]].append(r)
        splits[r["split"]].append(r)
        if "rgb" in r:
            videos[r["source"]].add(r["camera"][0])
    result = {
        "raw": {
            k: json.loads((src / (k + ".audit.json")).read_text())
            for k in ("real", "sim")
        },
        "all": summarize(rows),
        "groups": {k: summarize(v) for k, v in groups.items()},
        "splits": {k: summarize(v) for k, v in splits.items()},
        "videos": sum(map(len, videos.values())),
        "missing_metadata_frames_excluded": json.loads(
            (src / "real.audit.json").read_text()
        )["retained"]
        - sum(r["frames"] for r in rows if not r["simulated"]),
        "excluded_parquet": ["v2/file-054.parquet", "v3/file-121.parquet"],
    }
    sources = json.loads((out / "sources.lock.json").read_text())
    selected = {
        k: {
            **sources[k],
            "files": {f: sources[k]["files"][f] for f in sorted(videos[k])},
        }
        for k in sorted(videos)
    }
    (out / "vision.lock.json").write_text(json.dumps(selected, indent=2) + "\n")
    with (out / "index.jsonl").open("w") as fp:
        for r in rows:
            fp.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["splits"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.source, a.out)
