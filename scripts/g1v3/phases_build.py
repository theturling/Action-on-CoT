"""Build causal 10 Hz G1 motion phases from the released pose and hand tracks."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from aoc.v2 import decompress, part
from aoc.v3_phases import INDEX, LABEL, VERSION, PhaseBook, lexicon, render


def _rot(q):
    """Unit quaternion wxyz to matrix."""
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def wrists(angles):
    """Both wrist-yaw link origins in torso coordinates, G1 Amber, meters.

    Local link transforms from MorphMimic g1_amber.xml.  Traverse distal to
    proximal. The terminal yaw changes orientation but not its own origin.
    """
    q = np.asarray(angles, dtype=np.float64).reshape(-1, 2, 7)
    s = np.array([1.0, -1.0])
    x, y, z = np.broadcast_arrays(0.046, np.zeros(q.shape[:2]), 0.0)
    for k, axis, offset in [
        (5, 1, (0.038, 0, 0)),
        (4, 0, (0.1, 0.00188791 * s, -0.01)),
        (3, 1, (0.015783, 0, -0.080518)),
        (2, 2, (0, 0.00624 * s, -0.1032)),
        (1, 0, (0, 0.038 * s, -0.013831)),
        (0, 1, (0.0039563, [0.10022, -0.10021], 0.24778)),
    ]:
        a = q[..., k]
        c, b = np.cos(a), np.sin(a)
        if axis == 1:
            x, z = x * c + z * b, z * c - x * b
        elif axis == 0:
            y, z = y * c - z * b, z * c + y * b
        else:
            x, y = x * c - y * b, y * c + x * b
        if k in (1, 0):
            quat = (
                [0.990268, -0.139172, 0, 0]
                if k == 1
                else [0.990264, 0.139201, 1.38722e-5, -9.86868e-5]
            )
            mirror = np.array([1, -1, 1, -1])
            R = np.stack([_rot(quat), _rot(quat * mirror)])
            x, y, z = np.einsum("sij,nsj->ins", R, np.stack([x, y, z], axis=-1))
        x, y, z = x + offset[0], y + offset[1], z + offset[2]
    return np.stack([x, y, z], axis=-1)


def lagged(values, k):
    return np.concatenate([np.repeat(values[:1], k, axis=0), values], axis=0)[
        : len(values)
    ]


def body_codes(q, hz):
    """Use only t and earlier frames. Output row i is frame (i + 2) * hz/10."""
    if hz not in (30, 50) or q.shape[1:] != (36,) or len(q) < hz // 5 + 1:
        raise ValueError("invalid G1 clock or shape")
    p = q[:: hz // 10].astype("d")
    if not np.isfinite(p).all():
        raise ValueError("nonfinite motion")
    # Translation is relative to the pelvis heading at the start of the
    # trailing 200 ms. Do not smooth using later frames or episode statistics.
    diff = p[2:] - p[:-2]
    rot = p[:, 3:7]
    norm = np.linalg.norm(rot, axis=1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("undefined pelvis heading")
    w, x, y, z = (rot / norm).T
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(heading[:-2]), np.sin(heading[:-2])
    dx, dy, dz = diff[:, :3].T
    f, l = dx * c + dy * s, dy * c - dx * s
    turn = (heading[2:] - heading[:-2] + np.pi) % (2 * np.pi) - np.pi
    speed = np.hypot(f, l)
    leg = np.sqrt(np.mean(diff[:, 7:19] ** 2, axis=1))
    direction = np.where(
        np.abs(f) >= np.abs(l), np.where(f >= 0, 0, 1), np.where(l >= 0, 2, 3)
    )
    # Codes correspond to the verbs in phases.py. Sizes in meters / radians.
    translating = speed >= 0.032
    start = (speed >= 0.042) & (lagged(speed, 2) < 0.015)
    slow = (speed < 0.018) & (lagged(speed, 2) >= 0.047)
    # Guard against calling a root translation with fixed legs a step.
    move = 1 + direction + np.where(start, 8, np.where(leg >= 0.035, 4, 0))
    base = np.select(
        [
            (np.abs(dz) > 0.04) & (np.abs(dz) > speed * 0.75),
            (np.abs(turn) > 0.105) & (speed < 0.08),
            translating,
            slow,
            np.abs(diff[:, 19]) > 0.09,
            np.abs(diff[:, 21]) > 0.065,
            leg > 0.05,
        ],
        [
            np.where(dz > 0, 13, 14),
            np.where(turn > 0, 15, 16),
            move,
            17,
            np.where(diff[:, 19] > 0, 18, 19),
            np.where(diff[:, 21] > 0, 20, 21),
            22,
        ],
        default=0,
    )

    # Thorax-local wrist displacement removes whole-body locomotion.
    pos = wrists(p[:, 22:])
    delta = pos[2:] - pos[:-2]
    d = np.linalg.norm(delta, axis=-1)
    dq = diff[:, 22:].reshape(-1, 2, 7)
    twist = np.linalg.norm(dq[:, :, 4:], axis=2)
    axis = np.argmax(np.abs(delta), axis=2)
    main = np.take_along_axis(delta, axis[..., None], -1)[..., 0]
    event = np.where(
        d >= 0.032, axis * 2 + (main < 0) + 1, np.where(twist >= 0.16, 7, 0)
    )
    left, right = event.T
    # Favour a dominant side. Preserve bilateral matching directions and
    # opposing lateral motions as their own categories.
    strength = np.maximum(d, twist * 0.15) * (event != 0)
    arm = np.where(strength[:, 0] >= strength[:, 1], left, 7 + right)
    both = (left == right) & (left != 0)
    arm = np.where(both, 14 + left, arm)
    width = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1)
    change = width[2:] - width[:-2]
    arm = np.where((left == 4) & (right == 3) & (change < -0.045), 22, arm)
    arm = np.where((left == 3) & (right == 4) & (change > 0.045), 23, arm)
    return np.stack([base, arm], axis=1).astype("u1")


def _compute(job):
    root, rows = job
    arrays = []
    for r in rows:
        q = decompress(part(root, r["pose"]))
        if (
            len(q) != r["frames"]
            or hashlib.sha256(np.rint(q[:, 7:] * 10000).astype("<i2")).hexdigest()
            != r["hash"]
        ):
            raise ValueError("pose mismatch " + r["episode"])
        arrays.append(body_codes(q, r["fps"]))
    return np.concatenate(arrays)


def body_pass(root, rows, path, workers):
    def batches():
        for j in range(0, len(rows), 100):
            yield root, rows[j : j + 100]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with ProcessPoolExecutor(workers) as pool, tmp.open("wb") as out:
        for i, arr in enumerate(pool.map(_compute, batches())):
            out.write(arr.tobytes())
            if i % 50 == 0:
                print("processed", min(len(rows), (i + 1) * 100), flush=True)
    total = sum((r["frames"] - 1) // (r["fps"] // 10) - 1 for r in rows)
    if tmp.stat().st_size != 2 * total:
        raise ValueError("bad clock")
    tmp.replace(path)
    print("body labels", total, flush=True)


def hand_codes(obs, kind):
    """200 ms aperture change, no action commands or static-track flags."""
    state = obs["state"].reshape(-1, 2, 6)
    valid = obs["state_valid"].reshape(-1, 2, 6) & np.isfinite(state)
    if kind == "Dex1":
        keep = slice(0, 1)
        support = 1
    elif kind in ("Inspire", "Brainco"):
        keep = slice(2, 6)
        support = 3
    else:
        raise ValueError("unknown hand type")
    # Every used digit must be observed throughout the window, not just at
    # the two endpoints. Thumbs on multi-finger hands include abduction.
    ok = np.logical_and.reduce(
        [valid[i : i + len(state) - 6 : 3, :, keep] for i in range(7)]
    )
    delta = state[6::3, :, keep] - state[:-6:3, :, keep]
    sign = ((ok & (delta >= 0.08)).sum(-1) >= support).astype("i1") - (
        (ok & (delta <= -0.08)).sum(-1) >= support
    )
    left, right = sign.T
    code = np.select(
        [
            (left > 0) & (right < 0),
            (left < 0) & (right > 0),
            (left > 0) & (right > 0),
            (left < 0) & (right < 0),
            left > 0,
            left < 0,
            right > 0,
            right < 0,
        ],
        [7, 8, 5, 6, 1, 2, 3, 4],
        default=0,
    )
    return code.astype("u1")


def ticks(row):
    return (row["frames"] - 1) // (row["fps"] // 10) - 1


def hand_for(root, r, h):
    from scripts.g1v3.hands import decode_hand

    if h is None:
        if not r["simulated"]:
            raise ValueError("missing real hand track")
        return np.zeros(ticks(r), "u1")
    if (
        r["simulated"]
        or r["fps"] != 30
        or any(r[k] != h[k] for k in ("episode", "frames", "offset_frame", "hash"))
    ):
        raise ValueError("hand/pose alignment mismatch")
    obs = decode_hand(part(root, h["hand"]), h["hand_type"])
    if obs["state"].shape != (r["frames"], 12):
        raise ValueError("hand/pose clock mismatch")
    return hand_codes(obs, h["hand_type"])


def _hand_batch(job):
    root, pairs = job
    return np.concatenate([hand_for(root, r, h) for r, h in pairs])


def hand_pass(root, rows, path, workers):
    hand = {}
    with (root / "hands/index.jsonl").open() as lines:
        for h in map(json.loads, lines):
            if h["hash"] in hand:
                raise ValueError("duplicate hand span")
            hand[h["hash"]] = h
    if len(hand) != sum(not r["simulated"] for r in rows):
        raise ValueError("hand span count")

    def batches():
        for j in range(0, len(rows), 100):
            yield root, [(r, hand.get(r["hash"])) for r in rows[j : j + 100]]

    tmp = path.with_suffix(".partial")
    with ProcessPoolExecutor(workers) as pool, tmp.open("wb") as out:
        for i, arr in enumerate(pool.map(_hand_batch, batches())):
            out.write(arr.tobytes())
            if i % 50 == 0:
                print("hands", min(len(rows), (i + 1) * 100), flush=True)
    if tmp.stat().st_size != sum(map(ticks, rows)):
        raise ValueError("bad hand clock")
    tmp.replace(path)


def sha(path):
    d = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            d.update(block)
    return d.hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def encode(values):
    """Only store changes. Preserve short phases, even single-tick changes."""
    changes = np.r_[0, 1 + np.flatnonzero((values[1:] != values[:-1]).any(axis=1))]
    table = np.empty(len(changes), LABEL)
    table["tick"] = changes + 2
    for j, name in enumerate(("base", "arm", "hand")):
        table[name] = values[changes, j]
    return table


def unpack(table, n):
    ticks = table["tick"].astype("i8")
    if ticks[0] != 2 or ticks[-1] >= n + 2 or np.any(np.diff(ticks) <= 0):
        raise ValueError("nonmonotonic phase track")
    values = np.stack([table[k] for k in ("base", "arm", "hand")], axis=-1)
    return values.repeat(np.diff(np.r_[ticks, n + 2]), axis=0)


def pack(rows, work, out, provenance):
    """Write one immutable, mmap-compatible phase table across all splits."""
    out.mkdir(exist_ok=False, parents=True)
    words = lexicon()
    save_json(out / "phrases.json", words)
    body = np.memmap(work / "body.bin", "u1", mode="r").reshape(-1, 2)
    hand = np.memmap(work / "hand.bin", "u1", mode="r")
    n = sum(map(ticks, rows))
    if len(body) != n or len(hand) != n or len({r["hash"] for r in rows}) != len(rows):
        raise ValueError("bad phase inputs")
    labels = np.column_stack([body, hand])
    for i, k in enumerate(("base", "arm", "hand")):
        if labels[:, i].max() >= len(words[k]):
            raise ValueError("unknown phase id")
    offsets = np.empty(len(rows), INDEX)
    splits = defaultdict(Counter)
    groups = defaultdict(Counter)
    tables = []
    pos = off = 0
    for i, r in enumerate(rows):
        m = ticks(r)
        sub = labels[pos : pos + m]
        table = encode(sub)
        offsets[i] = (r["hash"], off, len(table), r["frames"], r["fps"])
        tables.append(table)
        counts = {
            "spans": 1,
            "ticks": m,
            "events": len(table),
            "hand_motion": int(np.count_nonzero(sub[:, 2])),
            "arm_motion": int(np.count_nonzero(sub[:, 1])),
            "base_motion": int(np.count_nonzero(sub[:, 0])),
            "quiet": int(np.count_nonzero(~np.any(sub, axis=1))),
        }
        splits[r["split"]].update(counts)
        groups[r["group"]].update(counts)
        pos += m
        off += len(table)
    np.save(out / "offsets.npy", offsets, allow_pickle=False)
    np.save(out / "labels.npy", np.concatenate(tables), allow_pickle=False)
    save_json(
        out / "manifest.json",
        {
            "version": VERSION,
            "spans": len(rows),
            "ticks": n,
            "events": off,
            "fps": 10,
            "first_tick": 2,
            "max_lookback_ms": 400,
            "split": splits,
            "group": groups,
            "inputs": provenance,
            "histograms": {
                k: np.bincount(labels[:, i], minlength=len(words[k])).tolist()
                for i, k in enumerate(("base", "arm", "hand"))
            },
            "sha256": {
                f: sha(out / f) for f in ("offsets.npy", "labels.npy", "phrases.json")
            },
            "scope": "Weak causal target text only. No contact or success labels. No commands in hand evidence.",
        },
    )
    print("phase spans, ticks, events", len(rows), n, off, flush=True)


def audit(rows, work, out, source, build):
    """Check every table against the dense intermediate and recompute prefixes."""
    book = PhaseBook(out)
    poses = np.memmap(work / "body.bin", "u1", mode="r").reshape(-1, 2)
    hands = np.memmap(work / "hand.bin", "u1", mode="r")
    with (build / "hands/index.jsonl").open() as f:
        tracks = {h["hash"]: h for h in map(json.loads, f)}
    confidence = defaultdict(Counter)
    intent = defaultdict(Counter)
    real_tasks, matched_tasks, active_tasks = set(), set(), set()
    goals = defaultdict(Counter)
    examples = {}
    vocabulary = Counter()
    prefix_count = prefix_real = pos = 0
    rng = np.random.default_rng(804)
    for i, r in enumerate(rows):
        table, stride = book._span(r)
        n = ticks(r)
        values = unpack(table, n)
        if not np.array_equal(
            values[:, :2], poses[pos : pos + n]
        ) or not np.array_equal(values[:, 2], hands[pos : pos + n]):
            raise ValueError("failed RLE restoration")
        pos += n
        # Count unique combinations, weighted by the number of decision ticks.
        keys = values.astype("i4") @ np.array([24 * 9, 9, 1], dtype="i4")
        active_ticks = 0
        ids, counts = np.unique(keys, return_counts=True)
        for key, count in zip(ids.tolist(), counts.tolist()):
            b, ah = divmod(key, 24 * 9)
            a, h = divmod(ah, 9)
            text, goal, level = render(book.words, r["task"], b, a, h, 0)
            confidence[r["group"]][level] += count
            if level == "task_intent":
                if r["simulated"]:
                    raise ValueError("real task override for a simulated span")
                active_ticks += count
            if level == "tentative_goal":
                goals[r["group"]][goal] += count
            vocabulary[text] += count
            for j in (1, 2):
                vocabulary[render(book.words, r["task"], b, a, h, j)[0]] += count
            if goal and (r["group"], goal) not in examples:
                t = (int(np.flatnonzero(keys == key)[0]) + 2) * stride
                examples[r["group"], goal] = dict(
                    hash=r["hash"], frame=t, **book.describe(r, t)
                )
        if not r["simulated"]:
            task = r["task"]
            real_tasks.add(task)
            match = task in book.words["targets"]
            if match:
                matched_tasks.add(task)
            if active_ticks:
                active_tasks.add(task)
            intent[r["split"]].update(
                real_spans=1,
                matched_spans=int(match),
                active_spans=int(active_ticks > 0),
                real_ticks=n,
                matched_ticks=n * int(match),
                active_ticks=active_ticks,
            )
        if i % 128 == 0:
            # Physical truncation, including raw finger-state masks. The same
            # final tick and frame lookup must survive removal of all future.
            t = int(rng.integers(2 * stride, r["frames"]))
            q = decompress(part(source, r["pose"]))[: t + 1]
            prefix = body_codes(q, r["fps"])
            if not np.array_equal(prefix, values[: len(prefix), :2]):
                raise ValueError("pose prefix failure")
            if not r["simulated"]:
                from scripts.g1v3.hands import decode_hand

                h = tracks[r["hash"]]
                obs = decode_hand(part(build, h["hand"]), h["hand_type"])
                cut = hand_codes(
                    {k: v[: t + 1] for k, v in obs.items()}, h["hand_type"]
                )
                if not np.array_equal(cut, values[: len(cut), 2]):
                    raise ValueError("hand prefix failure")
                prefix_real += 1
            d = book.describe(r, t)
            if [d[k] for k in ("base", "arm", "hand")] != values[
                t // stride - 2
            ].tolist() or d["observed_frame"] > t:
                raise ValueError("as-of lookup failure")
            prefix_count += 1
        if i % 10000 == 0:
            print("audit", i, flush=True)
    if pos != book.manifest["ticks"] or sum(vocabulary.values()) != 3 * pos:
        raise ValueError("partial audit")
    save_json(work / "vocabulary.json", vocabulary)
    save_json(
        out / "report.json",
        {
            "restored_spans": len(rows),
            "restored_ticks": pos,
            "prefix_checks": prefix_count,
            "hand_prefix_checks": prefix_real,
            "distinct_phrases": len(vocabulary),
            "confidence_by_group": confidence,
            "target_variant": 0,
            "target_audit": {
                "real_prompts": len(real_tasks),
                "matched_prompts": len(matched_tasks),
                "active_prompts": len(active_tasks),
                "split": intent,
            },
            "tentative_goal_by_group": goals,
            "examples": list(examples.values()),
            "caveats": [
                "Weak labels from trailing kinematics and the supplied task, not hand/object contact truth.",
                "Quiet means below the movement criteria, not a guarantee of physical rest.",
                "Confidence codes identify the evidence class, not calibrated probabilities.",
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="v2 root")
    parser.add_argument(
        "--build", required=True, type=Path, help="v3 root containing hands/"
    )
    parser.add_argument(
        "--work",
        required=True,
        type=Path,
        help="empty temporary directory on the same filesystem as --build",
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    source, build, work = [p.resolve() for p in (args.source, args.build, args.work)]
    if (build / "phases").exists() or (work.exists() and any(work.iterdir())):
        raise FileExistsError(
            "choose an empty work directory and an unused output path"
        )
    work.mkdir(exist_ok=True, parents=True)
    with (source / "index.jsonl").open() as f:
        rows = list(map(json.loads, f))
    provenance = {
        "v2_index_sha256": sha(source / "index.jsonl"),
        "hands_index_sha256": sha(build / "hands/index.jsonl"),
    }
    body_pass(source, rows, work / "body.bin", args.workers)
    hand_pass(build, rows, work / "hand.bin", args.workers)
    out = work / "phases"
    pack(rows, work, out, provenance)
    audit(rows, work, out, source, build)
    out.rename(build / "phases")


if __name__ == "__main__":
    main()
