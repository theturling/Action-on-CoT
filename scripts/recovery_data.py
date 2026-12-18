"""Use the existing absolute-joint run. Capture training-only causal body histories."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from aoc.latent import absolute
from aoc.train import load
from scripts.anchor_rollouts import network, sim_prior, simulate
from scripts.fit_anchors import pose_windows
from scripts.fit_latents import Codec
from scripts.select_anchor import KINDS, SEEDS, TEST, VAL


def settings():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--path", type=Path, help="Output directory, default runs/recovery")
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    return p


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def join(rows, episodes, frames, split, a, part):
    """Camera index and codec index, chronological, including only complete horizons."""
    if not np.all(np.diff(rows) > 0) or not np.all(np.diff(a["rows"]) > 0):
        raise ValueError("unordered source indices")
    if np.intersect1d(episodes[split == part], episodes[split != part]).size:
        raise ValueError("episode crosses camera splits")
    idx = np.flatnonzero((split == part) & np.isin(rows, a["rows"]))
    ix = np.searchsorted(a["rows"], rows[idx])
    if not (
        len(ix)
        and np.array_equal(episodes[idx], a["ep"][ix])
        and np.array_equal(frames[idx], a["frame"][ix])
        and (a["split"][ix] == part).all()
        and np.all(np.diff(frames[idx])[np.diff(episodes[idx]) == 0] == 6)
    ):
        raise ValueError("bad video / pose join")
    return idx, ix


class Windows:
    def __init__(self, args, part):
        self.part = part
        self.name = f"{args.kind}_{args.seed}"
        self.kind, self.seed = args.kind, args.seed
        self.out = args.path or args.project / "runs/recovery"
        self.out.mkdir(parents=True, exist_ok=True)
        self.base = args.project / "runs/anchor/absolute"
        self.initial = self.base / (self.name + ".pt")
        self.cache = self.out / (self.name + ".npz")
        data = args.project / "data/mix"
        self.fields, _, split, _ = load(data)
        self.codec = Codec(self.base, args.kind)
        self.a = a = pose_windows(args.project / "runs/latent")
        if not np.array_equal(self.codec.rows, a["rows"]):
            raise ValueError("wrong codec rows")
        with np.load(data / "sft.npz") as f:
            self.idx, self.ix = join(f["rows"], f["ep"], f["frame"], split, a, part)
            self.ep = f["ep"][self.idx]
        ids = set(self.ep)
        if part == 0:
            if (
                ids.intersection((*VAL, *TEST))
                or len(ids) != 34
                or len(self.idx) != 6389
            ):
                raise ValueError("expected previous training split")
        elif ids != set(VAL if part == 1 else TEST):
            raise ValueError("wrong holdout episodes")

    def segment(self, body, ids):
        ix = self.ix[ids]
        pose = self.a["anchor"][ix]
        target = absolute(self.a["ref"][ix, :10], pose)
        fk = body.fk(target, pose)
        truth = np.concatenate([fk[0, :1], fk[:, 1:].reshape(-1, 240)])
        return pose, truth


@torch.inference_mode()
def collect(d, body):
    if d.part != 0:
        raise ValueError("recovery is train-only")
    predict = network(d.codec, d.base, d.kind, d.seed, d.fields)
    rows, priors, records = [], [], []
    started = time.monotonic()
    for ep in np.unique(d.ep):
        ids = np.flatnonzero(d.ep == ep)
        pose, truth = d.segment(body, ids)

        def policy(k, history, ids=ids):
            row = d.idx[ids[k]]
            # No clean prior, future or simulated world pose is input to the policy.
            rows.append(row)
            priors.append(sim_prior(history, d.fields, row)[0][0].numpy())
            return predict(row, history)

        result, _ = simulate(body, pose, truth, policy, "absolute", None, 5)
        records.append(dict(ep=int(ep), **result))
        print(
            d.name,
            ep,
            len(rows),
            result["stop"],
            round(time.monotonic() - started, 1),
            flush=True,
        )
    rows = np.asarray(rows)
    priors = np.stack(priors)
    if not np.isfinite(priors).all() or len(rows) != len(np.unique(rows)):
        raise ValueError("bad simulated history")
    sha = digest(d.initial)
    np.savez_compressed(d.cache, rows=rows, priors=priors, sha=sha)
    e = np.sqrt(
        np.mean(
            (priors[:, -1, :29] - d.fields["prior"][rows, -1, :29].numpy()) ** 2, axis=1
        )
    )
    info = {
        "model": d.name,
        "initial_sha256": sha,
        "rows": len(rows),
        "elapsed_s": time.monotonic() - started,
        "prior_q_rmse_percentiles_10_50_90": np.percentile(e, [10, 50, 90]).tolist(),
        "episodes": records,
    }
    (d.out / ("collect_" + d.name + ".json")).write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    from scripts.mm_latent import Body

    torch.set_num_threads(1)
    collect(Windows(settings().parse_args(), 0), Body())
