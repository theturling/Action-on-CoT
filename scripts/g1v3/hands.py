"""Lossless raw hand channels and explicit masks, aligned to the v2 motion spans."""

import argparse
import hashlib
import itertools
import json
import re
import struct
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# Model slots, not an assertion that different hands have identical mechanics.
# Unitree's Inspire DDS enum lists pinky first. LeRobot rows put the left hand first.
ORDER = {"Brainco": (0, 1, 2, 3, 4, 5), "Inspire": (4, 5, 3, 2, 1, 0), "Dex1": (0,)}
TYPES = tuple(ORDER)
KEYS = ("state", "cmd")
HEADER = struct.Struct("<4sBI")
MAGIC = b"G1H1"


def hand_type(source):
    m = re.match(r"^G1_WBT_(?:SMPL_)?(Brainco|Inspire|Dex1)_", source)
    if not m:
        raise ValueError(f"unknown hand source {source}")
    return m[1]


def _layout(kind):
    if kind not in ORDER:
        raise ValueError(f"unknown hand type {kind}")
    d = len(ORDER[kind])
    slots = np.array([0, 6]) if d == 1 else np.arange(12)
    order = np.array(ORDER[kind])
    return slots, np.r_[order, order + d]


def to_native(values, hand_type):
    """Invert the slot map, retaining measured overshoot. No controller clipping."""
    x = np.asarray(values, dtype="f")
    if x.shape[-2:] == (2, 7):
        if hand_type == "Dex1":
            return x[..., 6] * 5.5
        x = x[..., :6].reshape(*x.shape[:-2], 12)
    if x.shape[-1:] != (12,):
        raise ValueError("expected 12 storage slots or two 7-slot model hands")
    slots, order = _layout(hand_type)
    native = x[..., slots[np.argsort(order)]]
    if hand_type == "Brainco":
        return 1 - native
    if hand_type == "Dex1":
        return native * 5.5
    return native


def _valid(x, kind):
    # Per-frame only. Never let future motion change the historical sensor mask.
    lo, hi = (-0.5, 6.0) if kind == "Dex1" else (0.0, 1.0)
    return np.isfinite(x) & (x >= lo) & (x <= hi)


def encode_hand(state, cmd, hand_type):
    """Store two original float32 matrices and *separate* validity masks."""
    _, order = _layout(hand_type)
    raw = np.asarray([state, cmd], dtype="<f4")
    if raw.ndim != 3 or not len(raw[0]) or raw.shape[2] != len(order):
        raise ValueError("unexpected native hand dimensions")
    header = HEADER.pack(MAGIC, TYPES.index(hand_type), raw.shape[1])
    payload = raw.transpose(0, 2, 1).tobytes()
    mask = np.packbits(_valid(raw, hand_type), bitorder="little")
    return zlib.compress(header + payload + mask.tobytes(), level=3)


def native_hand(blob, hand_type):
    """Read original values bit for bit, even entries flagged as invalid."""
    _, order = _layout(hand_type)
    stream = zlib.decompressobj()
    raw = stream.decompress(blob, 64 << 20)
    if not stream.eof or stream.unused_data or len(raw) < HEADER.size:
        raise ValueError("truncated or oversized hand record")
    magic, code, frames = HEADER.unpack_from(raw)
    count = frames * len(order) * 2
    end = HEADER.size + 4 * count
    if (
        magic != MAGIC
        or code != TYPES.index(hand_type)
        or not frames
        or len(raw) != end + (count + 7) // 8
    ):
        raise ValueError("inconsistent hand record")
    x = np.frombuffer(raw, "<f4", count, HEADER.size)
    x = x.reshape(2, len(order), frames).transpose(0, 2, 1)
    m = np.unpackbits(
        np.frombuffer(raw, "u1", offset=end), count=count, bitorder="little"
    )
    return x, m.reshape(x.shape).astype(bool)


def decode_hand(blob, hand_type):
    """Return state, cmd and *_valid as [span frames, 12], left then right.

    0 closed, 1 open for flexion, with a separate thumb lateral channel.
    Dex1 uses only 0 and 6. Values outside [0, 1] are possible for Dex1.
    """
    native, valid = native_hand(blob, hand_type)
    slots, order = _layout(hand_type)
    values = native[:, :, order]
    if hand_type == "Brainco":
        values = 1 - values
    elif hand_type == "Dex1":
        values = values / 5.5
    x = np.zeros((*native.shape[:2], 12), dtype="f")
    m = np.zeros(x.shape, dtype=bool)
    m[:, :, slots] = valid[:, :, order]
    x[:, :, slots] = np.where(m[:, :, slots], values, 0)
    return {"state": x[0], "cmd": x[1], "state_valid": m[0], "cmd_valid": m[1]}


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for part in iter(lambda: fp.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def columns(group):
    if group not in ("wbt", "legacy"):
        raise ValueError("not a real G1 layout")
    return [
        "observation.state.hand_state",
        "action.hand" if group == "wbt" else "action.hand_cmd",
    ]


def matrix(table, name):
    a = table[name].combine_chunks()
    if a.null_count or a.values.null_count:
        raise ValueError(f"null in {name}")
    return a.values.to_numpy().reshape(len(a), -1)


def matches_pose(row, joints):
    # Same quantisation and fingerprint as scripts/g1v2/convert.py.
    q = np.rint(joints.astype("d") * 10000).astype("<i2")
    return hashlib.sha256(q.tobytes()).hexdigest() == row["hash"]


def _source(job):
    import pyarrow.parquet as pq

    raw, out, i, src, spec, rows = job
    kind = hand_type(src)
    group = spec["group"]
    stats = Counter()
    by_ep = defaultdict(list)
    for r in rows:
        if (
            r["fps"] != 30
            or r["group"] != group
            or r["episode"] != f"{src}/{r['original']}"
        ):
            raise ValueError("source identity mismatch")
        by_ep[r["original"]].append(r)
    body = [
        "observation.state." + field
        for field in (
            ["robot_q_current"]
            if group == "wbt"
            else ["lower_body", "left_arm", "right_arm"]
        )
    ]
    names = ["episode_index", "frame_index", *columns(group), *body]
    dest = out / f"{i:04d}.bin"
    tmp = dest.with_suffix(".tmp")
    results = []
    with tmp.open("wb") as writer:
        for name, (size, digest) in sorted(spec["files"].items()):
            if not name.startswith("data/"):
                continue
            file = raw / src / name
            if file.stat().st_size != size or _sha256(file) != digest:
                raise ValueError(f"unverified source {file}")
            stats["parquets"] += 1
            t = pq.read_table(file, columns=names, use_threads=False)
            ep, frame = [t[c].to_numpy() for c in names[:2]]
            s, c = [matrix(t, col) for col in columns(group)]
            if s.dtype != np.float32 or c.dtype != np.float32:
                raise ValueError("unexpected source precision")
            q = np.column_stack([matrix(t, col) for col in body])[:, -29:]
            edges = np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)]
            for lo, hi in itertools.pairwise(edges):
                for r in by_ep.pop(int(ep[lo]), []):
                    start = lo + r["offset_frame"]
                    n = r["frames"]
                    where = slice(start, start + n)
                    if (
                        hi - lo != r["original_frames"]
                        or start < lo
                        or start + n > hi
                        or not np.array_equal(
                            frame[where], np.arange(n) + r["offset_frame"]
                        )
                        or not matches_pose(r, q[where])
                    ):
                        raise ValueError(f"hand/body alignment failure {r['episode']}")
                    raw_values = [s[where], c[where]]
                    blob = encode_hand(*raw_values, kind)
                    x, valid = native_hand(blob, kind)
                    if x.tobytes() != np.stack(raw_values).tobytes():
                        raise ValueError("native channel mismatch")
                    rec = {
                        k: r[k] for k in ("episode", "offset_frame", "frames", "hash")
                    }
                    rec.update(
                        hand=[f"hands/{dest.name}", writer.tell(), len(blob)],
                        hand_type=kind,
                    )
                    for key, v, mask in zip(KEYS, x, valid, strict=True):
                        constant = (np.ptp(v, axis=0).reshape(2, -1) == 0).all(1)
                        rec[key + "_static"] = constant.tolist()
                        stats[key + "_constant_sides"] += int(constant.sum())
                        stats[key + "_constant_spans"] += int(constant.all())
                        stats[key + "_invalid"] += int((~mask).sum())
                        stats[key + "_zero_frames"] += int((v == 0).all(1).sum())
                    results.append(rec)
                    stats["frames"] += n
                    stats["spans"] += 1
                    stats["bytes"] += len(blob)
                    writer.write(blob)
    if by_ep or not results:
        raise ValueError(f"incomplete source {src}")
    tmp.replace(dest)
    return results, (kind, group), stats


def span_id(r):
    return r["episode"], r["offset_frame"], r["frames"], r["hash"]


def build(raw, lock, index, out, workers=4):
    specs = json.loads(lock.read_text())
    by_source = defaultdict(list)
    with index.open() as f:
        for row in map(json.loads, f):
            if not row["simulated"]:
                by_source[row["source"]].append(row)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "index.jsonl").exists():
        raise FileExistsError("choose an empty hand output directory")
    jobs = [
        (raw, out, i, src, specs[src], by_source[src])
        for i, src in enumerate(sorted(by_source))
    ]
    counts = defaultdict(Counter)
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for records, (kind, group), stats in pool.map(_source, jobs):
            counts[f"{kind}/{group}"].update(stats)
            for rec in records:
                if span_id(rec) in rows:
                    raise ValueError("duplicate hand record")
                rows[span_id(rec)] = rec
    audit = {
        "version": MAGIC.decode(),
        "index_sha256": _sha256(index),
        "sources": len(jobs),
        "groups": dict(counts),
        "total": dict(sum(counts.values(), Counter())),
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    tmp = out / "index.tmp"
    with index.open() as f, tmp.open("w") as writer:
        for row in map(json.loads, f):
            if not row["simulated"]:
                record = rows.pop(span_id(row))
                writer.write(json.dumps(record, separators=(",", ":")) + "\n")
    if rows:
        raise ValueError("unmatched hand rows")
    tmp.replace(out / "index.jsonl")
    print(audit["total"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "lock", "index", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    build(**vars(p.parse_args()))
