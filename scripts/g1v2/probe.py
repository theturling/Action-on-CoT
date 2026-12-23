"""Held-out first-decision interventions. One forward per job, one vote per source episode."""

import argparse
import datetime as dt
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from aoc.grouped import decode, joint_forward
from aoc.latent import KEY
from aoc.qwen import REV
from aoc.streams import sha256
from aoc.v2 import MM_SOURCE
from aoc.v3_model import ARCHITECTURE, TARGETS, hand_metrics, summarize_hands
from scripts.g1v2.placement import configure_gpu
from scripts.train_v2 import (
    barrier,
    check_pair,
    check_params,
    configure_corpus,
    corpus_hashes,
    digest,
    expert_mode,
    gpu_budget,
    restore,
    savejson,
    setup,
)


def plan(corpus, limit):
    """Select one decision per eligible span per group without looking at model output."""
    groups = defaultdict(list)
    coverage = {"rgb_spans": 0, "rgb_without_idle": 0, "rgb_no_distinct_window": 0}
    grid = np.random.default_rng(20261222)
    for row in corpus.rows:
        source = "sim" if row["simulated"] else ("rgb" if row.get("rgb") else "body")
        for event in ("start", "reach"):
            if row.get(event):
                groups[f"{source}_{event}"].append((row, row[event][0], None, event))
        if not row.get("rgb"):
            continue
        coverage["rgb_spans"] += 1
        if hasattr(corpus, "phases"):
            from scripts.g1v3.hand_events import event_frames

            # Control: draw one legal start per span without event conditioning.
            times = range(6, row["frames"] - 36, 6)
            if times:
                t = times[grid.integers(len(times))]
                groups["rgb_grid"].append((row, t, None, "natural"))
            for kind, times in event_frames(corpus.phases, row).items():
                if times:
                    groups[f"rgb_{kind}"].append((row, times[0], None, kind))
        if not row.get("idle"):
            coverage["rgb_without_idle"] += 1
            continue
        # Prefer the first available onset. Otherwise use the earliest available
        # grid point, retaining its kind for interpreting possible null results.
        stride = row["fps"] // 5
        for event in ("start", "reach", "stop", "grid"):
            choices = row.get(event, []) if event != "grid" else [stride]
            if not choices:
                continue
            frame = choices[0]
            idle = max(row["idle"], key=lambda i: abs(i - frame))
            if frame != idle:
                groups[f"{source}_swap"].append((row, frame, idle, event))
                break
        else:
            coverage["rgb_no_distinct_window"] += 1
    for i, r in enumerate(corpus.pairs):
        if r["simulated"]:
            raise ValueError("simulated example in real instruction pairs")
        groups["rgb_pair" if r.get("rgb") else "body_pair"].append((r, i, None, "pair"))
    rng = np.random.default_rng(20261220)
    jobs = []
    for group, entries in sorted(groups.items()):
        coverage[group] = len(entries)
        rng.shuffle(entries)
        jobs.extend((group, *e) for e in entries[: limit or None])
    # Select these last to keep the original sampled jobs unchanged.
    if corpus.physical_ids:
        coverage["mm_pair"] = len(corpus.physical_ids)
        for i in rng.permutation(len(corpus.physical_ids))[: limit or None]:
            row = {"episode": corpus.physical_ids[i], "source": MM_SOURCE}
            jobs.append(("mm_pair", row, int(i), None, "pair"))
    return jobs, coverage


def prefix(x):
    """No other observation, GT, action marker history or future image is passed."""
    fields = {
        "task": x["task"],
        "rgb": None if x["rgb"] is None else x["rgb"][:1],
        "prior": tuple(v[:1] for v in x["prior"]),
    }
    if "hand_id" in x:
        fields.update(
            hand_id=x["hand_id"],
            hand_prior=x["hand_prior"][:1],
            hand_valid=x["hand_valid"][:1],
        )
    return fields


def intervention(x, fixed):
    history, valid, estimated, age = x["prior"]
    body = history.copy()
    body[..., 29:58] = 0
    if fixed:
        body[..., :29] = history[:, -1:, :29]
        body[..., 61:64] = history[:, -1:, 61:64]
    body[~valid] = 0.0
    np.testing.assert_array_equal(history[:, -1, :29], body[:, -1, :29])
    return dict(x, prior=(body, valid, estimated, age))


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def score(p, t, q):
    # p and t are the full 10-knot trajectories, t is never PCA-reconstructed.
    assert KEY[6] == 19
    xy = p[6, :2]
    arm = p[6, 21:] - q[15:]
    goal = t[6, 21:] - q[15:]
    return {
        "xy_error_m": float(np.linalg.norm(xy - t[6, :2])),
        "joint_rmse_rad": rms(p[:, 6:] - t[:, 6:]),
        "move_m": float(np.linalg.norm(xy)),
        "arm_along_rad": float(np.mean(arm * goal) / max(1e-8, rms(goal))),
    }


def pair_score(p, t, g, q, *, physical=False):
    go = score(p[0], t[0], q)
    wait = score(p[1], t[1], q)
    if physical:
        # Local +X is specified by the instruction. Standing has measured motion.
        along = p[:, 6, 0]
        target_gap = float(t[0, 6, 0] - t[1, 6, 0])
        pos = along[0] > 0.03 and g[0] > 0.5
        neg = abs(along[1]) < 0.01 and g[1] > 0.5
    else:
        goal = t[0, 6, :2]
        target_gap = float(np.linalg.norm(goal))
        along = p[:, 6, :2] @ (goal / max(target_gap, 1e-8))
        pos = along[0] >= 0.05 and g[0] > 0.5
        neg = wait["move_m"] < 0.05 and g[1] > 0.5
    gap = float(along[0] - along[1])
    return {
        "go_along_m": float(along[0]),
        "wait_along_m": float(along[1]),
        "go_gate": float(g[0]),
        "wait_gate": float(g[1]),
        "go_pass": float(pos),
        "wait_pass": float(neg),
        "both_pass": float(pos and neg),
        "gap_m": gap,
        "target_gap_m": target_gap,
        "gap_mae_m": abs(gap - target_gap),
        **{f"go_{k}": v for k, v in go.items()},
        **{f"wait_{k}": v for k, v in wait.items()},
    }


def contrasts(pred, gate, names, t, q, floor):
    held = np.broadcast_to(np.r_[np.zeros(6), q], t.shape)
    original = score(pred[0], t, q)
    out = {
        "target_arm_rad": rms(t[6, 21:] - q[15:]),
        "target_move_m": float(np.linalg.norm(t[6, :2])),
    }
    for name, v in [("hold", held), ("codec", floor)]:
        out.update({f"{name}_{k}": z for k, z in score(v, t, q).items()})
    for name, p, g in zip(names, pred, gate, strict=True):
        metrics = score(p, t, q)
        out[name + "_gate"] = float(g)
        out.update({f"{name}_{k}": v for k, v in metrics.items()})
        if name != "base":
            out[name + "_xy_change_m"] = float(np.linalg.norm((p - pred[0])[6, :2]))
            out[name + "_joint_change_rad"] = rms((p - pred[0])[:, 6:])
            for k in ("joint_rmse_rad", "xy_error_m", "arm_along_rad"):
                out[name + "_delta_" + k] = metrics[k] - original[k]
    return out


@torch.no_grad()
def evaluate(job, corpus, net, tok, c, device):
    group, r, j, idle, kind = job
    if kind == "pair":
        xs = corpus.physical_pair(j) if group == "mm_pair" else corpus.pair_at(j)
        check_pair(xs)
        x = xs[0]
        feed = {"go": prefix(x), "wait": prefix(xs[1])}
    else:
        x = corpus.example(r, j, kind)
        base = prefix(x)
        feed = {
            "base": base,
            "zero_dq": intervention(base, False),
            "fixed": intervention(base, True),
        }
        if "hand_id" in base:
            # Preserve the last observation (and thus the hand residual anchor).
            mask = base["hand_valid"] & base["hand_valid"][:, -1:]
            feed["fixed_hand"] = dict(
                base,
                hand_prior=np.where(mask, base["hand_prior"][:, -1:], 0.0),
                hand_valid=mask,
            )
        if idle is not None:
            other = corpus.example(r, idle)
            feed["idle_rgb"] = dict(base, rgb=other["rgb"][:1])
    z, g, _, _, *hands = joint_forward(
        net,
        tok,
        list(feed.values()),
        device,
        c,
        "residual",
        None,
        with_hands=hasattr(net, "hands"),
    )
    pred = decode(z[:, 0], c).cpu().numpy()
    gate = g[:, 0].sigmoid().cpu().numpy()
    q = x["prior"][0][0, -1, :29]
    if kind == "pair":
        values = pair_score(
            pred,
            np.stack([u["raw"][0] for u in xs]),
            gate,
            q,
            physical=group == "mm_pair",
        )
    else:
        floor = decode(torch.as_tensor(x["z"][0], device=device), c).cpu().numpy()
        values = contrasts(pred, gate, list(feed), x["raw"][0], q, floor)
    row = {
        "group": group,
        "episode": str(r["episode"]),
        "source": r["source"],
        "frame": int(x["frame"][0]),
        "event": kind,
        "idle_frame": None if idle is None else int(idle + r["offset_frame"]),
        "tasks": [v["task"] for v in feed.values()],
        "metrics": values,
    }
    if hands:
        # Attach labels only after the forward pass.
        refs = xs if kind == "pair" else [x] * len(feed)
        targets = [
            {**obs, **{k: ref[k][:1] for keys in TARGETS for k in keys}}
            for obs, ref in zip(feed.values(), refs, strict=True)
        ]
        records = hand_metrics(hands[0], targets, export=False)
        row["hands"] = dict(zip(feed, records, strict=True))
    return row


def summarize(rows, draws):
    # First collapse any split spans of a single physical demonstration.
    # Resample per-episode paired effects jointly, using identical weights.
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["group"]][row["source"], row["episode"]].append(row["metrics"])
    result = {}
    for group, episodes in sorted(grouped.items()):
        keys = sorted(next(iter(episodes.values()))[0])
        matrix = np.asarray(
            [
                np.mean([[o[k] for k in keys] for o in episodes[i]], axis=0)
                for i in sorted(episodes)
            ]
        )
        n = len(matrix)
        rng = np.random.default_rng(161)
        # Count equivalent row multiplicities, bounding memory for large splits.
        samples = []
        for j in range(0, draws, 128):
            weights = rng.multinomial(n, np.full(n, 1 / n), size=min(128, draws - j))
            samples.append((weights @ matrix) / n)
        lo, hi = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
        result[group] = {
            "episodes": n,
            "segments": sum(map(len, episodes.values())),
            "mean_ci95": {
                k: [float(v), float(l), float(h)]
                for k, v, l, h in zip(keys, matrix.mean(0), lo, hi, strict=True)
            },
        }
    return result


def run(a, rank, world):
    torch.set_num_threads(2)
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        if any(a.out.iterdir()):
            raise FileExistsError("use empty probe output directory")
        if not a.smoke:
            a.cache.parent.mkdir(parents=True, exist_ok=True)
    barrier()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    expected = corpus_hashes(a.data)
    if (
        meta["smoke"] != a.smoke
        or meta["hashes"] != expected
        or meta["revision"] != REV
        or digest(ck["params"]) != ck["hash"]
    ):
        raise ValueError("incompatible data or checkpoint")
    a.seed = meta["seed"]
    torch.manual_seed(a.seed)
    Corpus = configure_corpus(a, meta)
    corpus = Corpus(a.data, split=a.split)
    jobs, coverage = plan(corpus, a.limit)
    if not jobs:
        raise ValueError("no eligible held-out interventions")
    c = {
        k: torch.as_tensor(v, device=a.device, dtype=torch.float32)
        for k, v in corpus.codec.items()
    }
    net, tok, params = setup(a, rank, world, dict(np.load(a.data / "stats.npz")))
    restore(params, ck["params"])
    check_params(params, a.device, world)
    net.eval()
    # Each rank enters the same number of expert exchanges. Padding is never scored.
    with (a.out / f"rows-{rank}.jsonl").open("w") as fp:
        for k in range(0, len(jobs), world):
            i = k + rank
            row = evaluate(
                jobs[i] if i < len(jobs) else jobs[0], corpus, net, tok, c, a.device
            )
            if i < len(jobs):
                fp.write(json.dumps(row, allow_nan=False) + "\n")
            if rank == 0 and k % (100 * world) == 0:
                print("probe", k + 1, len(jobs), flush=True)
    barrier()
    if rank == 0:
        rows = []
        for worker in range(world):
            with (a.out / f"rows-{worker}.jsonl").open() as fp:
                rows.extend(map(json.loads, fp))
        if len(rows) != len(jobs):
            raise ValueError("missing results")
        report = {
            "step": ck["step"],
            "hash": ck["hash"],
            "data": expected,
            "smoke": a.smoke,
            "split": a.split,
            "draws": a.draws,
            "limit": a.limit,
            "eligible": coverage,
            "world": world,
            "expert_mode": a.expert_mode,
            "groups": summarize(rows, a.draws),
        }
        if a.v3:
            report.update(architecture=ARCHITECTURE, vision_width=a.vision_width)
            for name, group in report["groups"].items():
                items = [row["hands"] for row in rows if row["group"] == name]
                group["hands"] = {
                    condition: {
                        key: summarize_hands([item[condition] for item in items], key)
                        for key in ("hand", "hand_cmd")
                    }
                    for condition in items[0]
                }
        if corpus.physical_ids:
            report["data"]["mm_pairs.npz"] = sha256(corpus.root / "mm_pairs.npz")
        savejson(a.out / "probe.json", report)
        print(
            "Probe",
            a.out / "probe.json",
            {k: v["episodes"] for k, v in report["groups"].items()},
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("models/qwen4"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test", "retention"], default="test")
    p.add_argument(
        "--limit", type=int, default=0, help="Cap jobs per group (0 for all)"
    )
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--expert-mode", choices=["cpu", "shard"])
    p.add_argument("--limit-gib", type=float, default=21.0)
    p.add_argument("--spare-gib", type=float, default=1.0)
    a = p.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != int(os.environ.get("LOCAL_WORLD_SIZE", "1")) or rank != int(
        os.environ.get("RANK", "0")
    ):
        p.error("only single-node evaluation is supported")
    if a.draws < 1 or a.limit < 0:
        p.error("invalid limit or draw count")
    a.cache = a.cache or a.weights / f"shared-{REV[:12]}.pt"
    a.device = "cpu" if a.smoke else "cuda"
    a.expert_mode = expert_mode(a.expert_mode, world, a.smoke)
    if not a.smoke:
        configure_gpu(a, world, rank)
        torch.cuda.set_device(rank)
        gpu_budget(a, True)
    if world > 1:
        dist.init_process_group(
            "gloo" if a.smoke else "nccl", timeout=dt.timedelta(minutes=90)
        )
    try:
        run(a, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
