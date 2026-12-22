"""Recheck and merge matched 50 Hz physical pairs without loading teacher code."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def read_pair(src, seed, rows, group):
    q = {}
    ref = {}
    for mode in ("go", "stand"):
        row = rows[seed, mode]
        name = f"kg1_{seed}_{mode}.npz"
        if not (
            row["path"] == name
            and row["pair_id"] == f"kg1_{seed}"
            and row["metrics"] == group["scores"][mode]
            and row["metrics"]["passed"]
            and row["decision_frame"] == 40
            and row["fps"] == 50
            and row["frames"] == 201
        ):
            raise ValueError(f"unexpected metadata for {name}")
        path = src / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"bad SHA256, {name}")
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != ["q", "reference_q"]:
                raise ValueError(f"unexpected payload, {name}")
            q[mode], ref[mode] = data["q"], data["reference_q"]
        for arr in [q[mode], ref[mode]]:
            if (
                arr.shape != (201, 36)
                or arr.dtype != np.float32
                or not np.isfinite(arr).all()
            ):
                raise ValueError(f"bad shape, dtype or nonfinite q, {name}")
            np.testing.assert_allclose(
                np.linalg.norm(arr[:, 3:7], axis=-1), 1.0, atol=1e-5
            )
        x = q[mode]
        if (
            x[:, 2].min() <= 0.55
            or (1 - 2 * np.square(x[:, 4:6]).sum(1)).min() <= 0.75
            or np.abs(np.diff(x[:, 7:], axis=0)).max() * 50 >= 18
        ):
            raise ValueError(f"invalid simulator state, {name}")
        xy = x[40:, :2] - x[40, :2]
        scores = row["metrics"]
        joint_error = np.sqrt(np.mean((x[1:, 7:] - ref[mode][1:, 7:]) ** 2, axis=1))
        if (
            not scores["completed"]
            or scores["ticks"] != 200
            or scores["max_limit_correction_rad"] >= 0.2
            or joint_error.mean() >= 0.18
            or len(scores["swing_count"]) != 2
        ):
            raise ValueError(f"invalid tracking quality, {name}")
        np.testing.assert_allclose(joint_error.mean(), scores["joint_rad"], atol=1e-6)
        np.testing.assert_allclose(
            [xy[-1, 0], xy[-1, 1], xy[20, 0], np.linalg.norm(xy, axis=1).max()],
            [
                scores[k]
                for k in ("forward_m", "lateral_m", "first_400ms_m", "peak_xy_m")
            ],
            atol=1e-6,
        )
        if mode == "stand":
            ok = (
                abs(xy[20, 0]) < 0.01
                and np.linalg.norm(xy, axis=1).max() < 0.08
                and not any(scores["swing_count"])
            )
        else:
            ok = (
                xy[20, 0] > 0.03
                and xy[-1, 0] > 0.5
                and abs(xy[-1, 1]) < 0.35
                and min(scores["swing_count"]) >= 1
            )
        if not ok:
            raise ValueError(f"invalid branch behavior, {name}")
    np.testing.assert_array_equal(q["go"][:41], q["stand"][:41])
    np.testing.assert_array_equal(ref["go"][:51], ref["stand"][:51])
    if q["go"][:41].tobytes() != q["stand"][:41].tobytes():
        raise ValueError(f"prefix bytes differ for {seed}")
    return q


def assemble(inputs, output):
    if output.exists():
        raise FileExistsError(f"destination must be new, {output}")
    metas, groups, records, first_changes = [], [], [], []
    seen = set()
    initial = set()
    all_q = set()
    paths = []
    for source in inputs:
        meta = json.loads((source / "audit.json").read_text())
        rows = [
            json.loads(line)
            for line in (source / "index.jsonl").read_text().splitlines()
        ]
        index = {(r["seed"], r["branch"]): r for r in rows}
        if (
            len(index) != len(rows)
            or len(rows) != 2 * meta["accepted"]
            or len(meta["groups"]) != meta["attempts"]
        ):
            raise ValueError(f"unexpected counts in {source}")
        trial = meta.pop("groups")
        if [g["seed"] for g in trial] != list(
            range(meta["first"], meta["first"] + len(trial))
        ):
            raise ValueError("missing or out-of-order trials")
        if metas:
            for name in [
                "model",
                "model_sha256",
                "revision",
                "code",
                "steps",
                "batch_pairs",
                "joint_names",
                "torch",
                "mujoco",
            ]:
                if metas[0][name] != meta[name]:
                    raise ValueError(f"incompatible {name}")
        metas.append(meta)
        groups.extend(trial)
        expected = 0
        for group in trial:
            seed = group["seed"]
            if seed in seen:
                raise ValueError("duplicate seed")
            seen.add(seed)
            if not group["accepted"]:
                continue
            q = read_pair(source, seed, index, group)
            expected += 2
            initial.add(q["go"][0].tobytes())
            first_changes.append(int(np.flatnonzero((q["go"] != q["stand"]).any(1))[0]))
            for mode in ("go", "stand"):
                all_q.add(hashlib.sha256(q[mode].tobytes()).digest())
                row = index[seed, mode]
                records.append(row)
                paths.append(source / row["path"])
        if expected != len(rows):
            raise ValueError("metadata does not match accepted pairs")
    n = len(records) // 2
    if not n or n != len(initial) or 2 * n != len(all_q):
        raise ValueError("empty or repeated pose groups")
    output.mkdir(parents=True)
    for path in paths:
        shutil.copyfile(path, output / path.name)
    (output / "index.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
    )
    summary = {
        "attempted_pairs": len(groups),
        "accepted_pairs": n,
        "episodes": 2 * n,
        "unique_initial_states": len(initial),
        "unique_episodes": len(all_q),
        "first_changed_q_frame": sorted(set(first_changes)),
        "decision_frame_index": 40,
        "observation_prefix_bitwise_equal": True,
        "simulated_seconds": 8 * n,
        "seconds_excluding_shared_prefix": float(
            sum(8 - (k - 1) / 50 for k in first_changes)
        ),
        "index_sha256": hashlib.sha256(
            (output / "index.jsonl").read_bytes()
        ).hexdigest(),
    }
    for branch in ("go", "stand"):
        summary[branch] = {}
        for metric in [
            "first_400ms_m",
            "forward_m",
            "peak_xy_m",
            "joint_rad",
            "lateral_m",
            "max_abs_dq",
        ]:
            values = np.array(
                [r["metrics"][metric] for r in records if r["branch"] == branch]
            )
            summary[branch][metric] = {
                "min": float(values.min()),
                "mean": float(values.mean()),
                "max": float(values.max()),
            }
    for file, value in [
        ("summary.json", summary),
        ("audit.json", {"runs": metas, "groups": groups}),
    ]:
        (output / file).write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("runs", type=Path, nargs="+")
    args = ap.parse_args()
    print(json.dumps(assemble(args.runs, args.output), indent=2, allow_nan=False))
