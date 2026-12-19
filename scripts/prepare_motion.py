"""Index 5Hz decisions by 400ms pelvis travel; no test episodes or model inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from aoc.streams import manifest, sha256
from aoc.windows import orientation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    root = a.root
    base = root / "streams"
    rows = {r["episode"]: r for r in manifest(base) if r["split"] in ("train", "val")}
    a.out.mkdir(exist_ok=True, parents=True)
    arrays = {}
    for source, bias in [("wbt", 0), ("box", 1000000)]:
        for file in sorted(
            (root / "data" / source / "data/chunk-000").glob("*.parquet")
        ):
            qcol = "observation.state.robot_q_current"
            v = pq.read_table(file, columns=["episode_index", "frame_index", qcol])
            ix = v["episode_index"].to_numpy() + bias
            f = v["frame_index"].to_numpy()
            q = v[qcol].combine_chunks().values.to_numpy().reshape(-1, 36)
            for ep in np.unique(ix):
                if ep not in rows:
                    continue
                assert ep not in arrays and rows[ep]["source"] == source
                take = ix == ep
                pose = q[take]
                assert np.array_equal(f[take], np.arange(len(pose)))
                with np.load(base / f"{ep}.npz") as data:
                    t = data["frame"]
                    np.testing.assert_allclose(
                        pose[:, 7:], data["body"][:, :29], atol=1e-6
                    )
                assert len(t) == rows[ep]["events"] and np.all(np.diff(t) == 3)
                delta = pose[t + 12, :2] - pose[t, :2]
                yaw = orientation(pose[t, 3:7])[0][:, 2]
                c, s = np.cos(yaw), np.sin(yaw)
                x, y = delta.T
                arrays[int(ep)] = np.column_stack(
                    (c * x + s * y, c * y - s * x)
                ).astype("f")
    assert set(arrays) == set(rows)
    meta = {"index_hash": sha256(base / "index.jsonl"), "episodes": len(arrays)}
    for source in ["wbt", "box"]:
        for split in ["train", "val"]:
            keys = [
                e
                for e in arrays
                if rows[e]["source"] == source and rows[e]["split"] == split
            ]
            ms = [np.linalg.norm(arrays[e], axis=-1) for e in keys]
            seg = np.concatenate([(x[:-6] + x[2:-4] + x[4:-2] + x[6:]) / 4 for x in ms])
            meta[f"{source}_{split}"] = {
                "windows": len(seg),
                "fast": int((seg > 0.1).sum()),
                "rate": float(np.mean(seg > 0.1)),
            }
    np.savez_compressed(a.out / "motion.npz", **{str(k): v for k, v in arrays.items()})
    meta["motion_hash"] = sha256(a.out / "motion.npz")
    (a.out / "motion.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
