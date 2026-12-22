"""Optional 5–8 worker CPU check with the real Qwen weights. No optimizer step."""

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
    GPU_WORLDS,
    avg_grads,
    check_pair,
    check_params,
    restore,
    setup,
    train_loss,
)


def run(a, rank):
    world = dist.get_world_size()
    net, tok, params = setup(a, rank, world, dict(np.load(a.data / "stats.npz")))
    restore(params, load_file(a.data / "step5000.safetensors"))
    # Emit one line per write so different workers' metrics stay separate.
    signature = check_params(params, "cpu", world)
    print(f"{rank} loaded {signature}\n", end="", flush=True)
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
    print(f"{rank} {row['episode']} forward {values.tolist()}\n", end="", flush=True)
    loss.backward()
    norm = avg_grads(params, world)
    print(f"{rank} gradient {float(norm)}\n", end="", flush=True)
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
    world = int(os.getenv("WORLD_SIZE", "1"))
    if int(os.getenv("LOCAL_WORLD_SIZE", "1")) != world or world not in GPU_WORLDS:
        p.error("expected 5–8 processes on one machine")
    torch.set_num_threads(2)
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=90))
    try:
        run(a, dist.get_rank())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
