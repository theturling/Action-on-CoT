"""Replay the sampler, measuring actual training exposure to near-still starts."""

import json
from pathlib import Path

import numpy as np

from aoc.motion import Motion
from aoc.streams import Streams
from scripts.train_pair import select_batch

D = Path("runs/cause")


def main():
    run = json.loads((D / "run.json").read_text())
    cfg = run["pair"]
    st = Streams(D, split="train", hz=5, length=4, jitter=True)
    m = Motion("runs/p0", st)
    assert {s: len(w) for s, w in st.windows.items()} == run["train_windows"]
    assert cfg["world"] == 2 and run["training"] == "clean"
    # All eligible decisions on the training 10 Hz source grid. Past and future are label-only.
    starts = set()
    early = set()
    static = set()
    all_keys = set()
    fast = set()
    for e, seq in m.xy.items():
        d = np.linalg.norm(seq, axis=1)
        k = np.arange(4, len(d))
        all_keys.update((e, int(i)) for i in k)
        for dest, mask in [
            (starts, (d[k - 4] < 0.04) & (d[k] > 0.10)),
            (static, (d[k - 4] < 0.02) & (d[k] < 0.02)),
            (fast, d[k] > 0.10),
        ]:
            dest.update((e, int(j)) for j in k[mask])
        first = k[(k >= 6) & (k <= 30) & (k % 2 == 0) & (d[k] > 0.10)]
        if len(first) and d[first[0] - 4] < 0.04:
            early.add((e, int(first[0])))
    groups = {
        "eligible": all_keys,
        "start": starts,
        "early": early,
        "still": static,
        "fast": fast,
    }
    out = {
        "tasks": {
            src: sorted({r["task"] for r in st.rows if r["source"] == src})
            for src in st.windows
        },
        "pool": {k: len(v) for k, v in groups.items()},
        "episodes": len(st.rows),
        "candidates": sum(run["train_windows"].values()),
    }
    sampled = []
    w = []
    for step in range(5000):
        for rank in range(2):
            src = ["wbt", "box"][(step + rank) % 2]
            keys, _ = select_batch(
                m, src, cfg["seed"], step, rank, cfg["batch_per_rank"], cfg["fast"]
            )
            w.extend(keys)
            sampled.extend((e, j + i * 2) for e, j in keys for i in range(4))
        if step + 1 in (900, 5000):
            o = {
                "rows": len(w),
                "unique_windows": len(set(w)),
                "decisions": len(sampled),
            }
            for k, ref in groups.items():
                pairs = [p for p in sampled if p in ref]
                o[k] = {
                    "total": len(pairs),
                    "unique": len(set(pairs)),
                    "episodes": len({e for e, j in pairs}),
                }
            out[step + 1] = o
    catalog = [
        r for r in json.loads((D / "catalog.json").read_text()) if r["split"] == "train"
    ]
    out["subset_600ms"] = {
        "episodes": len(catalog),
        "eligible": sum(r["n"] - 3 for r in catalog),
        "start": sum(r["all_onsets"] for r in catalog),
    }
    (D / "exposure.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
