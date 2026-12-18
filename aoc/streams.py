"""One record per G1 episode. Sample overlapping event sequences lazily by time."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .codec import encode
from .latent import KEY, rotate
from .windows import F, orientation, prior_masks


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for b in iter(lambda: file.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def knots(q, fps, t):
    """Absolute joints and relative root. 20 executable and 9 lookahead ticks."""
    if q.shape != (len(q), 36) or not np.isfinite(q).all():
        raise ValueError("Bad G1 poses")
    rpy, gravity = orientation(q[:, 3:7])
    body = np.column_stack((q[:, :3], rpy, q[:, 7:]))
    steps = (KEY + 1) * fps
    idx = t[:, None] + steps // 50
    frac = ((steps % 50) / 50)[None, :, None]
    x = body[idx] * (1 - frac) + body[idx + (frac[:, :, 0] > 0)] * frac
    x[:, :, :6] -= body[t, None, :6]
    x = rotate(x, -rpy[t, 2])
    return x.astype("f"), gravity


def project(x, c):
    return ((encode(x, c) - c["mu"]) / c["sd"]).astype("f")


def unproject(z, c):
    h = z * c["sd"] + c["mu"]
    return ((h * c["spread"]) @ c["basis"].T + c["center"]).reshape(
        *z.shape[:-1], 10, 35
    ) * c["scale"]


def records(q, c, fps=F):
    if fps not in (30, 50):
        raise ValueError("Unexpected sensor rate")
    t = np.arange(fps // 5, len(q) - (29 * fps + 49) // 50, fps // 10)
    if not len(t):
        raise ValueError("short episode")
    x, g = knots(q, fps, t)
    joint = q[:, 7:]
    body = np.column_stack(
        (joint, np.diff(joint, axis=0, prepend=joint[:1]) * fps, g)
    ).astype("f")
    z = project(x, c)
    if not np.isfinite(z).all():
        raise ValueError("invalid label")
    return {"frame": t.astype("i"), "body": body, "z": z}, x


def histories(body, frame, fps=F):
    t = np.atleast_1d(frame)
    b = np.arange(fps // 5)
    if t.min() < len(b) or t.max() >= len(body):
        raise ValueError("history crosses an episode")
    slots = 9 - b * 50 // fps
    lag = np.zeros((len(t), 10, 1), "f")
    x = np.zeros((len(t), 10, 76), "f")
    obs = body[t[:, None] - b]
    x[:, slots, :58] = obs[:, :, :58]
    x[:, slots, 61:64] = obs[:, :, 58:]
    lag[:, slots, 0] = b / fps
    valid, est = prior_masks(lag)
    valid[:, :, 64:] = False
    return x, valid, est & valid, lag


def manifest(root):
    return [
        json.loads(line)
        for line in (Path(root) / "index.jsonl").read_text().splitlines()
    ]


class Streams:
    """One fixed split per episode. Recovery views retain the original timestamps."""

    def __init__(
        self, root, split="train", hz=10, length=3, sim=False, vision=True, jitter=False
    ):
        if hz not in (5, 10) or length < 1:
            raise ValueError("bad cadence")
        self.root = Path(root)
        self.rows = [
            r
            for r in manifest(root)
            if r["split"] == split and (not vision or r["rgb"])
        ]
        if not self.rows:
            raise ValueError("No matching episodes")
        self.by_id = {r["episode"]: r for r in self.rows}
        if len(self.rows) != len(self.by_id):
            raise ValueError("duplicate episode")
        self.load = lru_cache(maxsize=24)(self._read)
        self.length = length
        self.stride = 10 // hz
        self.windows = {}
        self.sim = {}
        self.recovery = []
        for r in self.rows:
            ep = r["episode"]
            self.windows.setdefault(r["source"], []).extend(
                (ep, i)
                for i in range(
                    0,
                    r["events"] - (length - 1) * self.stride,
                    1 if jitter else self.stride,
                )
            )
            path = self.root / f"{ep}.sim.npz"
            if sim and path.exists():
                if split != "train":
                    raise ValueError("sim is train only")
                with np.load(path) as a:
                    self.sim[ep] = a["priors"]
                    with np.load(self.root / f"{ep}.npz") as base:
                        expected = base["frame"][::2]
                    n = self.sim[ep].shape[1]
                    if (
                        not np.array_equal(a["frames"], expected[:n])
                        or self.sim[ep].shape[2:] != (10, 76)
                        or not np.isfinite(self.sim[ep]).all()
                    ):
                        raise ValueError("wrong replay history")
                n = self.sim[ep].shape[1]
                self.recovery.extend((ep, j * 2) for j in range(n - length + 1))
        self.windows = {s: np.asarray(w) for s, w in self.windows.items()}

    def _read(self, ep):
        with np.load(self.root / f"{ep}.npz") as a:
            x = dict(a)
        if self.by_id[ep]["rgb"]:
            x["rgb"] = np.load(self.root / f"{ep}.rgb.npy", mmap_mode="r")
        return x

    def sequence(self, ep, i, seed=None):
        r = self.by_id[ep]
        a = self.load(ep)
        stride = self.stride if seed is None else 2
        j = i + np.arange(self.length) * stride
        if i < 0 or j[-1] >= r["events"]:
            raise ValueError("window crosses an episode")
        p = histories(a["body"], a["frame"][j], r["fps"])
        if seed is not None:
            if i % 2 or ep not in self.sim:
                raise ValueError("invalid sim index")
            p = (self.sim[ep][seed, j // 2], *p[1:])
        return {
            "ep": int(ep),
            "frame": a["frame"][j],
            "source": r["source"],
            "task": r["task"],
            "prior": p,
            "rgb": a["rgb"][j] if r["rgb"] else None,
            "z": a["z"][j],
            "sim": seed,
            "paired_view": seed,
        }

    def sample(self, rng, replay_rate=0.0, matched_clean=False):
        if replay_rate and rng.random() < replay_rate:
            ep, i = self.recovery[rng.integers(len(self.recovery))]
            seed = int(rng.integers(len(self.sim[ep])))
            if matched_clean:
                if self.stride != 2:
                    raise ValueError("aligned replay requires a 200 ms stride")
                item = self.sequence(ep, i)
                item["paired_view"] = seed
                return item
            return self.sequence(ep, i, seed)
        src = rng.choice(list(self.windows))
        choices = self.windows[src]
        return self.sequence(*choices[rng.integers(len(choices))])
