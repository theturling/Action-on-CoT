"""Exercise the same logical GPUs, dtype and collectives as G1 expert sharding."""

import argparse
import sys
import time
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.g1v2.placement import allocation


def report(start, message):
    # One write per line keeps concurrent rank messages readable in tmux.
    sys.stdout.write(f"[GPU +{time.monotonic() - start:.1f}s] {message}\n")
    sys.stdout.flush()


def test_rank(rank, count, rendezvous, start, limit, spare):
    report(start, f"GPU {rank} initializing CUDA")
    torch.cuda.set_device(rank)
    props = torch.cuda.get_device_properties(rank)
    if props.major < 8 or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"GPU {rank} ({props.name}) needs native BF16 support.")
    _, cap = allocation(count, rank, limit)
    free = torch.cuda.mem_get_info(rank)[0] / 2**30
    report(
        start,
        f"GPU {rank} ({props.uuid}): free {free:.2f} GiB, need {cap + spare:.2f} GiB",
    )
    if free < cap + spare:
        raise RuntimeError(
            f"GPU {rank} ({props.uuid}) has {free:.2f} GiB free, needs "
            f"{cap:.2f} + {spare:.2f} GiB. Check CUDA_VISIBLE_DEVICES and other jobs."
        )
    x = torch.ones((64, 64), device=rank, dtype=torch.bfloat16)
    if not (x @ x == 64).all().item():
        raise RuntimeError(f"BF16 check failed on {props.name}")
    report(start, f"GPU {rank} • {props.name} • BF16 OK, joining NCCL")
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=count,
        timeout=timedelta(seconds=90),
    )
    try:
        if rank == 0:
            report(start, "Checking NCCL all-to-all")
        payload = torch.full((count, 16), rank, device=rank, dtype=torch.bfloat16)
        received = torch.empty_like(payload)
        dist.all_to_all_single(received, payload)
        if not (received == torch.arange(count, device=rank)[:, None]).all().item():
            raise RuntimeError(f"All-to-all check failed on {props.name}")
        if rank == 0:
            report(start, "Checking NCCL all-reduce")
        dist.all_reduce(x)
        if not (x == count).all().item():
            raise RuntimeError(f"All-reduce check failed on {props.name}")
        report(start, f"GPU {rank} collectives passed, closing NCCL")
    finally:
        dist.destroy_process_group()
    report(start, f"GPU {rank} • {props.name} • BF16 and NCCL OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-gib", type=float, default=21.0)
    parser.add_argument("--spare-gib", type=float, default=1.0)
    a = parser.parse_args()
    start = time.monotonic()
    report(start, f"PyTorch {torch.__version__} loaded, checking CUDA")
    if torch.version.cuda != "12.8" or not dist.is_nccl_available():
        raise SystemExit("Expected the CUDA 12.8 build with NCCL.")
    torch.cuda.init()
    n = torch.cuda.device_count()
    if not 5 <= n <= 8:
        raise SystemExit(f"Detected {n} GPUs. Select 5–8 with CUDA_VISIBLE_DEVICES.")
    with TemporaryDirectory() as tmp:
        url = (Path(tmp).resolve() / "rendezvous").as_uri()
        report(start, f"Starting {n} GPU workers")
        mp.spawn(test_rank, args=(n, url, start, a.limit_gib, a.spare_gib), nprocs=n)
        report(start, f"Joined all {n} GPU workers")


if __name__ == "__main__":
    main()
