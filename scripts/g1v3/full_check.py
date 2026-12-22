"""Optional CPU/Gloo integration check on 5–8 ranks with actual BF16 weights."""

import argparse
import datetime
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

from aoc.v3 import Corpus
from scripts.train_v2 import (
    GPU_WORLDS,
    avg_grads,
    check_params,
    corpus_hashes,
    initialize,
    setup,
    train_loss,
)


def check(a, rank, world):
    ds = Corpus(a.data)
    net, tok, params = setup(a, rank, world, dict(np.load(a.data / "stats.npz")))
    initialize(params, a.data / "step5000.safetensors", corpus_hashes(a.data), True)
    before = check_params(params, "cpu", world)
    codec = {k: torch.tensor(v, dtype=torch.float32) for k, v in ds.codec.items()}
    optimizer = torch.optim.AdamW(list(params.values()), lr=1e-4)
    kind = ("Brainco", "Inspire", "Dex1", "none")[rank % 4]
    r = next(
        row
        for row in ds.rows
        if row.get("hand_type", "none") == kind
        and (kind == "none" or (ds.root / row["rgb"][0]).is_file())
        and row.get("reach")
    )
    frame = r["reach"][0]
    sample = ds.example(r, frame, "reach")
    net.train()
    loss, values = train_loss(net, tok, [sample], codec, a, 0, False)
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite loss")
    loss.backward()
    norm = float(avg_grads(params, world))
    hand_norm = (
        sum(
            float(p.grad.square().sum())
            for k, p in params.items()
            if k.startswith("hands.")
        )
        ** 0.5
    )
    if not np.isfinite(norm) or min(norm, hand_norm) <= 0:
        raise ValueError("missing gradients")
    optimizer.step()
    after = check_params(params, "cpu", world)
    if after == before:
        raise ValueError("parameters did not change")
    return {
        "rank": rank,
        "episode": sample["ep"],
        "frame": int(sample["frame"][0]),
        "hand": kind,
        "label": sample["phase"][0],
        "loss": loss.item(),
        "norm": norm,
        "hand_norm": hand_norm,
        "before": before,
        "after": after,
        "params": sum(p.numel() for p in params.values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--vision-width", type=int, default=256)
    p.set_defaults(
        device="cpu",
        smoke=False,
        seed=161,
        expert_mode="shard",
        v3=True,
        xy_weight=0.15,
        pair_weight=0.2,
        hand_weight=1.0,
        hand_cmd_weight=0.25,
    )
    a = p.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    if world not in GPU_WORLDS or int(os.environ["LOCAL_WORLD_SIZE"]) != world:
        p.error("select 5–8 workers on one host")
    torch.set_num_threads(2)
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=60))
    try:
        result = check(a, dist.get_rank(), world)
        rows = [None] * world
        dist.all_gather_object(rows, result)
        if not dist.get_rank():
            print(
                json.dumps(
                    {
                        "torch": torch.__version__,
                        "world": world,
                        "width": a.vision_width,
                        "rows": rows,
                    }
                ),
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
