"""Optional eight-worker CPU check with the real Qwen weights. No optimizer step."""

import argparse
import datetime
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from aoc.qwen import REV
from aoc.v2 import example
from scripts.train_v2 import (
    avg_grads,
    check_pair,
    check_params,
    restore,
    setup,
    train_loss,
)


def run(a, rank):
    net, tok, params = setup(a, rank, 8, dict(np.load(a.data / "stats.npz")))
    restore(params, load_file(a.data / "step5000.safetensors"))
    print(rank, "loaded", check_params(params, "cpu", 8), flush=True)
    c = dict(np.load(a.data / "codec.npz"))
    with (a.data / "index.jsonl").open() as fp:
        candidates = (
            r
            for r in map(json.loads, fp)
            if r["split"] == "train"
            and r.get("go")
            and not r["simulated"]
            and bool(r.get("rgb")) == bool(rank % 2)
        )
        row = next(r for i, r in enumerate(candidates) if i == rank)
    xs = [
        example(a.data, c, row, row["go"][0], k, w)
        for k, w in [("go", "Walk forward now."), ("wait", "Stay still.")]
    ]
    check_pair(xs)
    codec = {k: torch.tensor(v, dtype=torch.float32) for k, v in c.items()}
    net.train()
    loss, values = train_loss(net, tok, xs, codec, a, 3, True)
    print(rank, row["episode"], "forward", values.tolist(), flush=True)
    loss.backward()
    norm = avg_grads(params, 8)
    print(rank, "gradient", float(norm), flush=True)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("invalid gradient")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/g1"))
    p.add_argument("--weights", type=Path, default=Path("models/qwen4"))
    p.add_argument("--cache", type=Path)
    p.set_defaults(
        device="cpu",
        smoke=False,
        seed=161,
        expert_mode="shard",
        xy_weight=0.15,
        pair_weight=0.2,
    )
    a = p.parse_args()
    a.data = a.data.resolve()
    a.cache = a.cache or a.weights / f"shared-{REV[:12]}.pt"
    if os.getenv("LOCAL_WORLD_SIZE") != "8" or os.getenv("WORLD_SIZE") != "8":
        p.error("expected 8 processes on one machine")
    torch.set_num_threads(2)
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=90))
    try:
        run(a, dist.get_rank())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
