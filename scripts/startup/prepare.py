"""Pre-register matched windows using labels alone. Model inputs are gathered separately."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from aoc.anchors import absolute_joints
from aoc.latent import future

D = Path("runs/cause")
a = dict(np.load("runs/latent/poses.npz"))
co = dict(np.load(D / "codec.npz"))
rows, ref = future(a)
p = a["anchor"][rows]
ref = absolute_joints(ref, p)
eps = a["ep"][rows]
spl = a["split"][rows]
ts = a["frame"][rows]
bench = dict(np.load("runs/status/test-ground.npz"))
rng = np.random.default_rng(19834)
count = Counter()
windows = {}
export = {}
catalog = []
req = {}
allwin = {}


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1))


for ep in np.unique(eps):
    e = int(ep)
    idx = np.flatnonzero(eps == ep)
    n = len(idx)
    k = np.arange(n)
    b = p[idx]
    v = ref[idx, 19, :]
    dp = v[:, 6:] - b[:, 6:]
    future_xy = norm(v[:, :2])
    past = b - b[np.maximum(k - 3, 0)]
    recent = norm(past[:, :2])
    recent_arm = rms(past[:, 21:])
    onset = np.flatnonzero((k >= 3) & (k <= 15) & (future_xy > 0.10))
    stationary = np.flatnonzero(
        (k >= 3)
        & (k + 11 < n)
        & (future_xy < 0.02)
        & (recent < 0.02)
        & (rms(dp) < 0.04)
        & (norm(b[np.minimum(k + 10, n - 1), :2] - b[:, :2]) < 0.04)
    )
    reach = np.flatnonzero(
        (k >= 3)
        & (rms(dp[:, 15:]) > 0.08)
        & (recent_arm < 0.04)
        & (future_xy < 0.03)
        & (recent < 0.04)
    )
    cont = np.flatnonzero((k >= 3) & (recent > 0.15) & (future_xy > 0.14))
    ok = (
        len(onset) > 0
        and recent[onset[0]] < 0.06
        and len(stationary) > 0
        and len(cont) > 0
    )
    split = ["train", "val", "test"][int(spl[idx[0]])]
    src = ["wbt", "box"][int(e >= 1000000)]
    catalog.append(
        {
            "ep": e,
            "n": n,
            "split": split,
            "source": src,
            "first": int(onset[0]) if len(onset) else None,
            "usable": bool(ok),
            "arm": len(reach),
            "all_onsets": int(np.sum((recent < 0.04) & (future_xy > 0.10) & (k >= 3))),
            "all_arms": len(reach),
            "all_stationary": len(stationary),
        }
    )
    if not ok:
        continue
    assert np.array_equal(ts[idx], 6 * (k + 1))
    J = int(onset[0])
    idle = int(stationary[len(stationary) // 2])
    events = {
        "start": J,
        "before": max(J - 1, 3),
        "walk": int(cont[0]),
        "idle": idle,
        "early": 3,
        "after": J + 3,
    }
    if len(reach):
        events["arm"] = int(reach[0])
    allwin[e] = {"split": split, "source": src, "events": events}
for src in ["wbt", "box"]:
    for split, lim in [("train", 24), ("val", 4), ("test", 99)]:
        pool = [
            e for e, v in allwin.items() if v["source"] == src and v["split"] == split
        ]
        chosen = sorted(rng.choice(pool, min(lim, len(pool)), replace=False).tolist())
        for e in chosen:
            v = allwin[e]
            windows[e] = v
            idx = np.flatnonzero(eps == e)
            k = np.arange(len(idx))
            events = v["events"]
            J = events["start"]
            need = set(range(max(20, J + 5)))
            need.update(range(events["idle"] - 3, events["idle"] + 10))
            for last in events.values():
                need.update(range(last - 3, last + 1))
            req[e] = {2 * int(i) for i in need}
            export[f"p{e}"] = p[idx]
            export[f"r{e}"] = ref[idx].astype("f")
            export[f"f{e}"] = ts[idx]
            count[src, split] += 1
for e, t in zip(bench["ep"], bench["frames"]):
    req.setdefault(int(e), set()).update((int(i) - 6) // 3 for i in t)
    export["bench" + str(e)] = t
np.savez_compressed(D / "targets.npz", **export)
(D / "requests.json").write_text(json.dumps({e: sorted(v) for e, v in req.items()}))
(D / "catalog.json").write_text(json.dumps(catalog))
(D / "windows.json").write_text(json.dumps(windows, indent=1))
print(count, sum(map(len, req.values())), len(req))
print([e for e, v in windows.items() if v["split"] == "test"])
print(
    {
        k: sum(r[k] for r in catalog if r["split"] == "train")
        for k in ("all_onsets", "all_arms", "all_stationary", "n")
    }
)
