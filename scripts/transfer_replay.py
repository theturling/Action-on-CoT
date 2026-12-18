"""Lossless per-episode export/import of training-only simulated priors across hosts."""

import argparse
import json
from pathlib import Path

import numpy as np

from aoc.streams import manifest, sha256


def export(data, parts):
    parts.mkdir(exist_ok=True, parents=True)
    report = {}
    for r in manifest(data):
        ep = r["episode"]
        f = data / f"{ep}.sim.npz"
        if not f.exists():
            continue
        if r["split"] != "train":
            raise ValueError("invalid simulated split")
        with np.load(f) as a:
            for seed, x in enumerate(a["priors"]):
                path = parts / f"{seed}-{ep}.npz"
                mask = np.any(x != 0, axis=0)
                np.savez_compressed(path, v=x[:, mask], mask=mask, frame=a["frames"])
                report[path.name] = sha256(path)
    if not report:
        raise ValueError("missing replay")
    (parts / "hashes.json").write_text(json.dumps(report, indent=2) + "\n")


def attach(data, parts, partial):
    expected = json.loads((parts / "hashes.json").read_text())
    rows = {r["episode"]: r for r in manifest(data)}
    groups = {}
    for k, digest in expected.items():
        if Path(k).name != k:
            raise ValueError("invalid key")
        path = parts / k
        seed, ep = map(int, path.stem.split("-"))
        if not path.exists() or sha256(path) != digest:
            if partial:
                continue
            raise ValueError(f"incomplete part {k}")
        if rows[ep]["split"] != "train" or rows[ep]["fps"] != 30:
            raise ValueError("invalid episode")
        with np.load(data / f"{ep}.npz") as a:
            frames = a["frame"][::2]
        with np.load(path) as a:
            np.testing.assert_array_equal(a["frame"], frames[: len(a["frame"])])
            v = a["v"]
            x = np.zeros((len(v), 10, 76), "f")
            x[:, a["mask"]] = v
            if not np.isfinite(x).all() or np.any(x[:, :, 64:] != 0):
                raise ValueError("invalid simulated prior")
            groups.setdefault(ep, []).append((seed, x, a["frame"]))
    if not groups:
        raise ValueError("empty transfer")
    result = {}
    for ep, parts_for_episode in sorted(groups.items()):
        s, x, f = zip(*sorted(parts_for_episode), strict=True)
        if not all(np.array_equal(t, f[0]) for t in f):
            raise ValueError("time mismatch")
        file = data / f"{ep}.sim.npz"
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, priors=np.stack(x), frames=f[0], seeds=np.asarray(s) + 42)
        tmp.replace(file)
        result[str(ep)] = {
            "seeds": [i + 42 for i in s],
            "events": len(s) * len(f[0]),
            "sha256": sha256(file),
        }
    report = {
        "expected_parts": len(expected),
        "parts": sum(len(x) for x in groups.values()),
        "episodes": len(result),
        "sim_events": sum(r["events"] for r in result.values()),
        "files": result,
    }
    (data / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "files"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["export", "attach"])
    p.add_argument("data", type=Path)
    p.add_argument("parts", type=Path)
    p.add_argument(
        "--partial",
        action="store_true",
        help="explicitly select just the complete, verified transfer units",
    )
    a = p.parse_args()
    if a.mode == "export":
        export(a.data, a.parts)
    else:
        attach(a.data, a.parts, a.partial)
