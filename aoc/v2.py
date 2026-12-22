"""Packed G1 poses, causal camera alignment and first-decision intent pairs."""

import io
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from .streams import histories, knots, project


# 0.1 mm / 0.1 mrad grid. Integer first differences compress at motion scale.
def compress(q):
    fixed = np.rint(q.astype("d") * 10000).astype("<i4")
    delta = np.diff(fixed, axis=0)
    if np.max(abs(delta)) > 32767:
        raise ValueError("unexpected discontinuity or wrap")
    return fixed[0].tobytes() + zlib.compress(delta.astype("<i2").T.tobytes(), 3)


def decompress(data):
    base = np.frombuffer(data, "<i4", count=36)
    diff = np.frombuffer(zlib.decompress(data[144:]), "<i2").reshape(36, -1).T
    q = np.empty((len(diff) + 1, 36), "<i4")
    q[0] = base
    np.cumsum(diff, axis=0, out=q[1:])
    q[1:] += base
    return q.astype("f") / 10000


def observation(q, fps, t):
    # The only future reads are in knots() to make the label. Gravity at t is local.
    raw, g = knots(q, fps, t)
    j = q[:, 7:]
    body = np.column_stack([j, np.diff(j, axis=0, prepend=j[:1]) * fps, g]).astype("f")
    return histories(body, t, fps), raw


def part(root, loc, extra=0):
    path, off, size = loc
    p = (root / path).resolve()
    if not p.is_relative_to(root) or size < 1 or off < 0:
        raise ValueError("invalid shard slice")
    with p.open("rb") as f:
        f.seek(off + extra)
        b = f.read(size)
    if len(b) != size:
        raise ValueError(f"short shard: {path}")
    return b


def images(root, loc, ids):
    from PIL import Image

    # local offsets within one episode, then concatenated 128x96 JPEGs
    data = part(root, loc)
    bounds = np.frombuffer(data, "<u4", count=int(ids.max()) + 2)
    frames = []
    for j in ids:
        with Image.open(io.BytesIO(data[bounds[j] : bounds[j + 1]])) as im:
            if im.size != (128, 96) or im.mode != "RGB":
                raise ValueError("camera schema mismatch")
            frames.append(np.asarray(im))
    return np.stack(frames)


PROMPTS = {
    "train": [
        ("Walk forward now.", "Stay still."),
        ("Move straight ahead.", "Hold your position."),
        ("Please step forward.", "Please wait here."),
        ("Go forward.", "Remain standing still."),
    ],
    "val": [("Start walking ahead.", "Stand in place.")],
    "test": [("Please walk forward now.", "Please stand still now.")],
}

MM_SOURCE = "kimodo_g1_morphmimic_sim"


def read_physical_pairs(path):
    """Read only held-out measured trajectories, ordered go then stand."""
    with np.load(path, allow_pickle=False) as data:
        ids = tuple(data["pair_id"].tolist())
        q = data["q"]
        if (
            data["split"].item() != "test"
            or data["source"].item() != MM_SOURCE
            or data["fps"].item() != 50
            or data["decision_frame"].item() != 40
            or data["branches"].tolist() != ["go", "stand"]
            or tuple(data["tasks"].tolist()) != PROMPTS["test"][0]
            or not ids
            or len(set(ids)) != len(ids)
            or q.shape != (len(ids), 2, 201, 36)
            or q.dtype != np.float32
            or not np.isfinite(q).all()
            or not np.array_equal(q[:, 0, :41], q[:, 1, :41])
        ):
            raise ValueError("invalid mm_pair metadata, shape or shared prefix")
    return ids, q


def example(root, codec, r, frame, kind="natural", prompt=None, *, image_reader=images):
    fps = r["fps"]
    q = decompress(part(root, r["pose"]))
    if len(q) != r["frames"] or fps not in (30, 50):
        raise ValueError("inconsistent episode")
    t = frame + np.arange(4) * (fps // 5)
    if frame < fps // 5 or t[-1] + (29 * fps + 49) // 50 >= len(q):
        raise ValueError("out of segment")
    rgb = None
    if r.get("rgb"):
        if frame % (fps // 5):
            raise ValueError("off camera clock")
        rgb = image_reader(root, r["rgb"], t // (fps // 5) - 1)
    if kind == "wait":
        # Construct the counterfactual only AFTER the shared causal observation.
        q[frame + 1 :] = q[frame]
        if rgb is not None:
            rgb[1:] = rgb[0]
    return _window(
        q,
        fps,
        t,
        codec,
        r["episode"],
        r["source"],
        prompt or r["task"],
        kind,
        rgb=rgb,
        offset=r["offset_frame"],
    )


def _window(q, fps, t, codec, episode, source, task, kind, *, rgb=None, offset=0):
    prior, raw = observation(q, fps, t)
    return {
        "ep": episode,
        "source": source,
        "frame": t + offset,
        "task": task,
        "kind": kind,
        "rgb": rgb,
        "prior": prior,
        "z": project(raw, codec),
        "raw": raw,
        "sim": None,
        "paired_view": None,
    }


def eligible_starts(row, duplicate_seconds):
    """Grid of valid four-decision starts, excluding repeated simulated seconds."""
    hz = row["fps"]
    high = row["frames"] - 3 * (hz // 5) - (29 * hz + 49) // 50
    starts = np.arange(hz // 5, high, hz // 10, dtype=np.int32)
    return starts[~np.isin(starts // hz, duplicate_seconds)]


class Corpus:
    def __init__(self, root, split="train"):
        self.root = Path(root).resolve()
        self.split = split
        self.codec = dict(np.load(self.root / "codec.npz", allow_pickle=False))
        self.pool = defaultdict(list)
        masks = self.root / "reuse.json"
        masked = (
            json.loads(masks.read_text())
            if split == "train" and masks.is_file()
            else {}
        )
        candidates = {}
        self.rows = []
        with (self.root / "index.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                if r["split"] != split:
                    continue
                self.rows.append(r)
                bucket = "rgb" if r.get("rgb") else "sim" if r["simulated"] else "body"
                if masked and bucket == "sim" and r["hash"] in masked:
                    duplicate = masked[r["hash"]]
                    allowed = eligible_starts(r, duplicate)
                    if not len(allowed):
                        continue
                    r = {**r, "available": allowed}
                    for kind in ("start", "reach", "stop", "idle"):
                        r[kind] = [
                            t for t in r.get(kind, []) if t // r["fps"] not in duplicate
                        ]
                self.pool[bucket, "natural"].append(r)
                for kind in ["start", "reach", "stop", "idle"]:
                    if r.get(kind):
                        self.pool[bucket, kind].append(r)
                if r.get("go") and not r["simulated"]:
                    candidates.setdefault(r["episode"], r)
        if not self.rows:
            raise ValueError(f"empty split {split}")
        self.pairs = list(candidates.values())
        np.random.default_rng(1940).shuffle(self.pairs)
        self.visual_pairs = [r for r in self.pairs if r.get("rgb")]
        self.n_pairs = len(self.pairs)
        # Independent probe set. Never add it to rows, sampling pools or n_pairs.
        self.physical_ids = ()
        mm = self.root / "mm_pairs.npz"
        if split == "test" and mm.is_file():
            self.physical_ids, self._physical = read_physical_pairs(mm)

    def physical_pair(self, i):
        """Two simulated futures with a common history, including natural stand sway."""
        if self.split != "test" or not self.physical_ids:
            raise ValueError("mm_pair requires the held-out test archive")
        frames = 40 + 10 * np.arange(4)
        return [
            _window(
                q, 50, frames, self.codec, self.physical_ids[i], MM_SOURCE, task, kind
            )
            for q, task, kind in zip(
                self._physical[i], PROMPTS["test"][0], ("go", "wait"), strict=True
            )
        ]

    def example(self, r, t, kind="natural", prompt=None):
        return example(self.root, self.codec, r, t, kind, prompt)

    def pair_at(self, i, seed=0):
        return self._pair(self.pairs[i], np.random.default_rng([seed, i]))

    def _pair(self, r, rng):
        t = int(rng.choice(r["go"]))
        words = PROMPTS["test" if self.split == "retention" else self.split]
        pos, neg = words[rng.integers(len(words))]
        return [self.example(r, t, k, w) for k, w in [("go", pos), ("wait", neg)]]

    def pair(self, seed, step, rank):
        rng = np.random.default_rng([seed, step, rank, 97])
        pool = (
            self.visual_pairs
            if self.visual_pairs and rng.random() < 0.5
            else self.pairs
        )
        return self._pair(pool[rng.integers(len(pool))], rng)

    def batch(self, seed, step, rank, size):
        rng = np.random.default_rng([seed, step, rank, 41])
        buckets = [b for b in ["rgb", "body", "sim"] if (b, "natural") in self.pool]
        weights = np.array(
            [{"rgb": 0.45, "body": 0.35, "sim": 0.2}[b] for b in buckets]
        )
        b = str(rng.choice(buckets, p=weights / weights.sum()))
        xs = []
        for _ in range(size):
            k = str(
                rng.choice(
                    ["natural", "start", "reach", "stop", "idle"],
                    p=[0.5, 0.2, 0.1, 0.1, 0.1],
                )
            )
            if (b, k) not in self.pool:
                k = "natural"
            pool = self.pool[b, k]
            r = pool[rng.integers(len(pool))]
            fps = r["fps"]
            if k == "natural" and "available" in r:
                t = int(rng.choice(r["available"]))
            elif k == "natural":
                stride = fps // (5 if b == "rgb" else 10)
                hi = r["frames"] - 3 * (fps // 5) - (29 * fps + 49) // 50
                t = (
                    int(rng.integers((hi - 1 - fps // 5) // stride + 1)) * stride
                    + fps // 5
                )
            else:
                t = int(rng.choice(r[k]))
            xs.append(self.example(r, t, k))
        return xs
