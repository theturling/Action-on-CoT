"""Offline hand-onset sampling. Future measurements choose rows, never policy inputs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aoc.v2 import part
from aoc.v3 import HAND_NAMES, decode_latent
from aoc.v3_phases import PhaseBook

GROUPS = ("hand_open", "hand_close", "hand_both")
# Signed changes in the left and right aperture, in phases.lexicon order.
SIGN = np.asarray(
    [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)],
    dtype="i1",
)


def _windows(book, row):
    """Return legal starts, event kind (-1 for background) and active hands."""
    # Four observations at t, t+6, t+12, t+18. The last action also needs
    # ceil(29*30/50)=18 future samples. Camera index is local_frame//6 - 1.
    hi = row["frames"] - 36
    if row.get("rgb"):
        hi = min(hi, (row["rgb"][2] - 3) * 6 + 1)
    ts = np.arange(6, hi, 6, dtype=np.int32)
    events, stride = book._span(row)
    if stride != 3:
        raise ValueError("expected 30 Hz real hand data")
    # The causal hand code at tick j compares measurements j-2 and j.
    # Requiring an event at +200/+300/+400 ms makes the entire change
    # interval fall on/after t. A lone +100 ms code could be a stale tail.
    ticks = ts[:, None] // 3 + np.array([0, 2, 3, 4])
    idx = events["tick"].searchsorted(ticks, side="right") - 1
    codes = events["hand"][idx]
    changes = SIGN[codes[:, 1:]]
    active = (changes != 0).any(axis=1)
    # Use the first direction on each side, ignoring reversals later in this
    # window. Two active hands may have asynchronous or opposing onsets.
    first = np.take_along_axis(
        changes, (changes != 0).argmax(axis=1)[:, None, :], axis=1
    )[:, 0]
    kinds = np.where(active.all(axis=1), 2, np.where((first > 0).any(axis=1), 0, 1))
    kinds[(codes[:, 0] != 0) | ~active.any(axis=1)] = -1
    return ts, kinds, active


def event_frames(book, row):
    """Local 30 Hz starts. Only for offline sampling, never for causal text."""
    if row["simulated"] or not row.get("rgb") or row["fps"] != 30:
        return {k: [] for k in GROUPS}
    ts, kinds, _ = _windows(book, row)
    return {k: ts[kinds == i].tolist() for i, k in enumerate(GROUPS)}


def _pool(corpus):
    pool = defaultdict(lambda: defaultdict(list))
    for row in corpus.rows:
        if row["simulated"] or not row.get("rgb"):
            continue
        for group, starts in event_frames(corpus.phases, row).items():
            if starts:
                pool[row["hand_type"]][group].append((row, starts))
    if not pool:
        raise ValueError("no RGB hand-onset windows in this split")
    # Equal-frequency groups would oversample rare bilateral Dex1 starts
    # (54 of 11,685 train windows). Square-root weighting limits repeats.
    result = {}
    for name, groups in pool.items():
        weight = np.sqrt([sum(len(ts) for _, ts in spans) for spans in groups.values()])
        result[name] = (dict(groups), weight / weight.sum())
    return result


def hand_batch(corpus, seed, step, rank, size):
    """Balance hands, then sqrt-weight event groups. Spans are uniform per stratum."""
    if size < 1:
        raise ValueError("hand batch size must be positive")
    if not hasattr(corpus, "_hand_event_pool"):
        corpus._hand_event_pool = _pool(corpus)
    pool = corpus._hand_event_pool
    rng = np.random.default_rng([seed, step, rank, 173])
    xs = []
    while len(xs) < size:
        for hand in rng.permutation(list(pool)):
            by_kind, weights = pool[hand]
            kind = str(rng.choice(list(by_kind), p=weights))
            options = by_kind[kind]
            row, starts = options[rng.integers(len(options))]
            t = starts[rng.integers(len(starts))]
            # Leave phase, image, proprioception, and all labels to the same
            # natural-window reader. Kind is an analysis tag, not a prompt.
            xs.append(corpus.example(row, t, kind))
            if len(xs) == size:
                break
    return xs


def _aperture_errors(x, valid, hand, starts):
    """Compare holding t to measurements at t+1...t+12. Ignore thumb axes."""
    cols = slice(6, 7) if hand == "Dex1" else slice(2, 6)
    state = x[0, :, :, cols]
    ok = valid[0, :, :, cols]
    ix = starts[:, None] + np.arange(1, 13)
    common = ok[starts, None] & ok[ix]
    support = common.sum(axis=-1)
    delta = state[ix] - state[starts, None]
    # Compare the same valid digits on both ends. Match phase support (3/4
    # flexion channels on finger hands or the one gripper on Dex1).
    usable = support >= (1 if hand == "Dex1" else 3)
    aperture = np.abs(np.where(common, delta, 0).sum(axis=-1)) / support.clip(min=1)
    return np.where(usable, aperture, 0), usable


def _accumulate(total, errors, valid, active):
    end = valid[:, -1]
    chosen = end & active
    valid_path = valid & active[:, None]
    total.update(
        spans=1,
        windows=len(errors),
        valid_hands=int(end.sum()),
        valid_active_hands=int(chosen.sum()),
        active_samples=int(valid_path.sum()),
        active_paths=int(valid_path.any(axis=1).sum()),
        endpoint=float(errors[:, -1].sum()),
        active_endpoint=float(errors[:, -1][chosen].sum()),
        path=float(errors[valid_path].sum()),
        peak=float((errors.max(axis=1) * active).sum()),
    )


def _summary(total, available):
    def mean(key, n):
        return total[key] / total[n] if total[n] else None

    return {
        "rgb_spans": available["spans"],
        "eligible_starts": available["windows"],
        "spans": total["spans"],
        "windows": total["windows"],
        "valid_hands_400ms": total["valid_hands"],
        "valid_active_hands_400ms": total["valid_active_hands"],
        "hold_mae_400ms": mean("endpoint", "valid_hands"),
        "active_hold_mae_400ms": mean("active_endpoint", "valid_active_hands"),
        "active_hold_mae_1_to_12": mean("path", "active_samples"),
        "active_peak_400ms": mean("peak", "active_paths"),
    }


def statistics(root, splits=("train", "val", "test")):
    root = Path(root).resolve()
    book = PhaseBook(root / "phases")
    counts = defaultdict(Counter)
    available = defaultdict(Counter)
    event_spans = Counter()
    with (root / "index.jsonl").open() as f:
        for r in map(json.loads, f):
            s = r["split"]
            if s not in splits or r["simulated"] or not r.get("rgb"):
                continue
            ts, kinds, active = _windows(book, r)
            h = r["hand_type"]
            available[s, h].update(spans=1, windows=len(ts))
            if not len(ts):
                continue
            x, ok = decode_latent(part(root, r["hand_z"]), r["frames"])
            errors, valid = _aperture_errors(x, ok, h, ts)
            _accumulate(counts[s, h, "all"], errors, valid, np.ones_like(active))
            event_spans[s] += int((kinds >= 0).any())
            for i, k in enumerate(GROUPS):
                match = kinds == i
                if match.any():
                    _accumulate(
                        counts[s, h, k], errors[match], valid[match], active[match]
                    )
    aggregate = {}
    for s in splits:
        universe = sum((available[s, h] for h in HAND_NAMES[1:]), Counter())
        total = sum((counts[s, h, "all"] for h in HAND_NAMES[1:]), Counter())
        events = sum(
            (counts[s, h, k] for h in HAND_NAMES[1:] for k in GROUPS), Counter()
        )
        events["spans"] = event_spans[s]
        aggregate[s] = {
            "all": _summary(total, universe),
            "events": _summary(events, universe),
        }
    return {
        "aggregate": aggregate,
        "units": "mean absolute change of normalized aperture, compared with holding observed state at t",
        "scope": "all = all legal RGB starts, both hands. Events = disjoint groups, offline selection only. No model scores.",
        "splits": {
            s: {
                h: {
                    k: _summary(counts[s, h, k], available[s, h])
                    for k in ("all", *GROUPS)
                }
                for h in HAND_NAMES[1:]
            }
            for s in splits
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("runs/v3/data"))
    p.add_argument(
        "--split",
        choices=("train", "val", "test", "retention"),
        nargs="+",
        default=["train", "val", "test"],
    )
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = json.dumps(statistics(a.data, a.split), indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
