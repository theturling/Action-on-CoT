"""Re-read every hand record against pinned raw fields, including mapping controls."""

import argparse
import itertools
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .hands import (
    _sha256,
    columns,
    decode_hand,
    hand_type,
    matrix,
    native_hand,
    span_id,
    to_native,
)


def _corr(a, b):
    """Correlation per side. Require some signal on both traces."""
    good = (np.ptp(a, axis=0) >= 0.1) & (np.ptp(b, axis=0) >= 0.1)
    if not good.any():
        return []
    x = a[:, good].astype("d")
    y = b[:, good].astype("d")
    x -= x.mean(0)
    y -= y.mean(0)
    return (
        (x * y).sum(0) / np.sqrt(np.square(x).sum(0) * np.square(y).sum(0))
    ).tolist()


def _observe(m, state, cmd, arms, kind):
    """Diagnostic only. Summaries are never fed into the model."""
    for key, x in (("state", state), ("cmd", cmd)):
        side = x.reshape(-1, 2, 6)
        if kind != "Dex1":
            fingers = side[:, :, 2:]
            m[key + "_tied"].extend((np.ptp(fingers, axis=-1) < 1e-5).sum(0).tolist())
            m[key + "_thumb_corr"].extend(_corr(side[:, :, 0], fingers.mean(2)))
            # A reversed index/little label is observationally invisible when tied.
            m[key + "_index_little_mae"].extend(
                abs(fingers[:, :, 0] - fingers[:, :, 3]).mean(0).tolist()
            )

    def opening(x):
        x = x.reshape(-1, 2, 6)
        return x[:, :, 0] if kind == "Dex1" else x[:, :, 2:].mean(2)

    s, c = opening(state), opening(cmd)
    m["state_start"].extend(s[0].tolist())
    m["cmd_start"].extend(c[0].tolist())
    m["frames"].append(len(c))
    m["flat_state_active_cmd"].append(
        int(((np.ptp(s, axis=0) < 1e-6) & (np.ptp(c, axis=0) >= 0.1)).sum())
    )
    for lag in (-6, -3, 0, 3, 6, 9):
        y, x = (
            (s[lag:], c[:-lag])
            if lag > 0
            else ((s[:lag], c[-lag:]) if lag < 0 else (s, c))
        )
        m[f"feedback_lag_{lag}"].extend(_corr(y, x))
    m["sides_swapped_mae"].append(float(abs(s - c[:, ::-1]).mean()))
    m["sides_aligned_mae"].append(float(abs(s - c).mean()))
    # Informative single-arm examples separate a bilateral block swap from
    # positive state/cmd correlation, which is invariant to a simultaneous swap.
    active = np.ptp(c, axis=0) >= 0.2
    if active.sum() == 1 and np.ptp(c[:, ~active]) < 0.05:
        motion = np.abs(np.diff(arms.reshape(-1, 2, 7), axis=0)).sum((0, 2))
        m["arm_agreement"].append(int(motion[active][0] > motion[~active][0]))
    # If the wrong 6D layout is used, the four-channel group may contain a
    # thumb. Compare spread for both candidates without changing polarity.
    if kind != "Dex1":
        d = cmd.reshape(-1, 2, 6)
        alt = d[:, :, :4] if kind == "Brainco" else d[:, :, [3, 2, 0, 1]]
        for key, u in (("sdk", d[:, :, 2:]), ("other_layout", alt)):
            m[key + "_spread"].append(float(np.ptp(u, axis=-1).mean()))
        gap = m["other_layout_spread"][-1] - m["sdk_spread"][-1]
        m["layout_gap"].append(gap)


def _summarize(m):
    out = {"frames": sum(m["frames"]), "spans": len(m["frames"])}
    for key, vals in sorted(m.items()):
        if key == "frames":
            continue
        if not vals:
            out[key] = None
        elif key.endswith("_tied"):
            out[key] = sum(vals) / (out["frames"] * 2)
        elif key == "flat_state_active_cmd":
            out[key] = sum(vals)
        else:
            out[key] = {
                "n": len(vals),
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "negative": int((np.array(vals) < 0).sum()),
            }
    return out


def _check(job):
    import pyarrow.parquet as pq

    raw, root, src, spec, rows = job
    kind = hand_type(src)
    group = spec["group"]
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["original"]].append(r)
    m = defaultdict(list)
    aliases = defaultdict(list)
    errors = []
    ar = [
        "observation.state." + x
        for x in (["robot_q_current"] if group == "wbt" else ["left_arm", "right_arm"])
    ]
    aux = []
    if group == "legacy":
        aux = [
            p + "." + side + ("_gripper" if kind == "Dex1" else "_fig6d")
            for p in ("observation.state", "action")
            for side in ("left", "right")
        ]
    filename = rows[0]["hand"][0]
    offset = 0
    with (root / filename).open("rb") as bf:
        for name, (size, digest) in sorted(spec["files"].items()):
            if not name.startswith("data/"):
                continue
            f = raw / src / name
            if f.stat().st_size != size or _sha256(f) != digest:
                raise ValueError("upstream integrity")
            t = pq.read_table(
                f,
                columns=["episode_index", *columns(group), *ar, *aux],
                use_threads=False,
            )
            hands = [matrix(t, c) for c in columns(group)]
            arms = np.column_stack([matrix(t, c) for c in ar])[:, -14:]
            ep = t["episode_index"].to_numpy()
            if aux:
                # Legacy named fields can silently change order within one file.
                for key, x, c1, c2 in zip(
                    ("state", "cmd"), hands, aux[::2], aux[1::2], strict=True
                ):
                    named = np.column_stack([matrix(t, c1), matrix(t, c2)])
                    expected = 1 - x if kind == "Brainco" else x
                    if kind == "Inspire":
                        expected = x[:, [4, 5, 0, 1, 2, 3, 10, 11, 6, 7, 8, 9]]
                    wrong = np.max(abs(named - expected), axis=1) > 1e-6
                    if wrong.any():
                        if kind == "Dex1":
                            raise ValueError("named gripper mismatch " + src)
                        alternate = (
                            x
                            if kind == "Inspire"
                            else (1 - x[:, [4, 5, 0, 1, 2, 3, 10, 11, 6, 7, 8, 9]])
                        )
                        if not np.allclose(
                            named[wrong], alternate[wrong], atol=1e-6, rtol=0
                        ):
                            raise ValueError("unexplained layout mismatch " + src)
                        ids = np.unique(ep[wrong])
                        aliases[key].append(
                            [int(ids.min()), int(ids.max()), len(ids), int(wrong.sum())]
                        )
            edges = np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)]
            for lo, hi in itertools.pairwise(edges):
                for r in by_ep.pop(int(ep[lo]), []):
                    path, pos, n = r["hand"]
                    if path != filename or pos != offset or kind != r["hand_type"]:
                        raise ValueError("wrong source or offset")
                    blob = bf.read(n)
                    offset += n
                    payload, v = native_hand(blob, kind)
                    decoded = decode_hand(blob, kind)
                    start = lo + r["offset_frame"]
                    sl = slice(start, start + r["frames"])
                    if start + r["frames"] > hi or not v.all():
                        raise ValueError("hand masks or clock require review")
                    for i, key in enumerate(("state", "cmd")):
                        native = hands[i][sl]
                        if native.tobytes() != payload[i].tobytes():
                            raise ValueError("lossless check failed")
                        if decoded[key + "_valid"].sum() != native.size:
                            raise ValueError("mask count")
                        errors.append(
                            float(abs(to_native(decoded[key], kind) - native).max())
                        )
                    _observe(m, decoded["state"], decoded["cmd"], arms[sl], kind)
        if bf.read(1) or by_ep:
            raise ValueError("unread hand data")
    return src, kind + "/" + group, m, dict(aliases), max(errors)


def audit(raw, lock, index, root, out, workers):
    specs = json.loads(lock.read_text())
    by_source = defaultdict(list)
    with (root / "hands/index.jsonl").open() as f:
        records = {span_id(x): x for x in map(json.loads, f)}
    with index.open() as f:
        for x in map(json.loads, f):
            if not x["simulated"]:
                x.update(records.pop(span_id(x)))
                by_source[x["source"]].append(x)
    if records:
        raise ValueError("unmatched hand rows")
    jobs = [
        (raw, root, src, specs[src], rows) for src, rows in sorted(by_source.items())
    ]
    groups = defaultdict(lambda: defaultdict(list))
    sources = {}
    mismatches = {}
    max_error = 0.0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for src, group, m, aliases, error in pool.map(_check, jobs):
            for key, values in m.items():
                groups[group][key].extend(values)
            sources[src] = _summarize(m)
            max_error = max(max_error, error)
            if aliases:
                mismatches[src] = aliases
    report = {
        "index_sha256": _sha256(index),
        "max_inverse_abs": max_error,
        "legacy_alias_mismatch": mismatches,
        "groups": {k: _summarize(v) for k, v in groups.items()},
        "sources": sources,
    }
    out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(len(sources), max_error, mismatches, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "lock", "index", "root", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    audit(**vars(p.parse_args()))
