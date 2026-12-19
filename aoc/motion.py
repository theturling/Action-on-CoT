"""Motion-balanced training windows. Future movement only selects or scores rows."""

import json
from pathlib import Path

import numpy as np

from .latent import KEY
from .streams import sha256


class Motion:
    def __init__(self, path, stream):
        path = Path(path)
        meta = json.loads((path / "motion.json").read_text())
        if (
            sha256(stream.root / "index.jsonl") != meta["index_hash"]
            or sha256(path / "motion.npz") != meta["motion_hash"]
        ):
            raise ValueError("changed motion manifest")
        self.xy = {}
        self.groups = {}
        self.rate = {}
        if stream.length != 4 or stream.stride != 2:
            raise ValueError("motion indices require four 5 Hz decisions")
        with np.load(path / "motion.npz") as f:
            for row in stream.rows:
                ep = row["episode"]
                if row["split"] not in ("train", "val") or str(ep) not in f:
                    raise ValueError("invalid split")
                self.xy[ep] = f[str(ep)]
        self.mean = {}
        for ep, d in self.xy.items():
            x = np.linalg.norm(d, axis=1)
            self.mean[ep] = (x[:-6] + x[2:-4] + x[4:-2] + x[6:]) / 4
        for src, rows in stream.windows.items():
            flag = np.fromiter(
                (self.mean[ep][i] > 0.10 for ep, i in rows), dtype=bool, count=len(rows)
            )
            self.rate[src] = float(flag.mean())
            for fast in (0, 1):
                self.groups[src, fast] = rows[flag == fast]
                if not len(self.groups[src, fast]):
                    raise ValueError("empty motion bin")

    def select(self, src, rng, fast):
        rows = self.groups[src, int(fast)]
        return tuple(int(x) for x in rows[rng.integers(len(rows))])

    def pool(self, src, number, seed):
        """Disjoint class pools with a shared deterministic order and no replacement."""
        rng = np.random.default_rng(seed)
        pools = []
        for fast in (0, 1):
            g = self.groups[src, fast]
            pools.append(g[rng.choice(len(g), number // 2, replace=False)])
        return np.stack(pools, axis=1).reshape(-1, 2)

    def validation(self, src, seed):
        """One independently sampled window per available class in each validation episode."""
        rng = np.random.default_rng(seed)
        rows = []
        for ep in np.unique(
            self.groups[src, 0][:, 0].tolist() + self.groups[src, 1][:, 0].tolist()
        ):
            for fast in (0, 1):
                idx = np.flatnonzero((self.mean[ep] > 0.1) == fast)
                if len(idx):
                    rows.append((int(ep), int(rng.choice(idx))))
        return np.array(rows)

    def labels(self, stream, ep, i):
        """True joints and true planar motion are used after the forward pass."""
        data = stream.load(ep)
        ix = i + np.arange(4) * 2
        t = data["frame"][ix]
        dt = (KEY + 1) * 30
        idx = t[:, None] + dt[None, :] // 50
        frac = (dt % 50)[None, :, None].astype("f") / 50
        q = data["body"][:, :29]
        raw = q[idx] * (1 - frac) + q[idx + (frac[:, :, 0] > 0)] * frac
        return {
            "current": q[t],
            "prev": q[t - 1],
            "raw": raw,
            "xy": self.xy[ep][ix],
            "z": data["z"][ix],
            "fast": self.mean[ep][i] > 0.1,
        }
