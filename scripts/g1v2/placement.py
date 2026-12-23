"""Optional single-host G1 allocation in CUDA_VISIBLE_DEVICES order."""

import math
import os


def allocation(world, rank, limit_gib, total=256):
    """Read one shared layout. Never expand the caller's allocator limit."""
    if not 0 <= rank < world:
        raise ValueError("invalid local rank")
    counts = None
    if "AOC_EXPERT_COUNTS" in os.environ:
        counts = tuple(int(v) for v in os.environ["AOC_EXPERT_COUNTS"].split(","))
        if len(counts) != world or min(counts) < 1 or sum(counts) != total:
            raise ValueError(
                f"AOC_EXPERT_COUNTS needs {world} positive counts summing to {total}"
            )
    if "AOC_GPU_LIMITS_GIB" in os.environ:
        caps = tuple(float(v) for v in os.environ["AOC_GPU_LIMITS_GIB"].split(","))
        if len(caps) != world or not all(math.isfinite(c) and c > 0 for c in caps):
            raise ValueError(f"AOC_GPU_LIMITS_GIB needs {world} positive finite limits")
        limit_gib = min(limit_gib, caps[rank])
    return counts, limit_gib


def configure_gpu(args, world, rank):
    args.expert_counts, args.limit_gib = allocation(world, rank, args.limit_gib)
    if args.expert_counts and args.expert_mode == "cpu":
        raise ValueError("AOC_EXPERT_COUNTS requires GPU expert sharding")
    if args.expert_counts or "AOC_GPU_LIMITS_GIB" in os.environ:
        print(
            f"rank={rank} experts={args.expert_counts or 'balanced'} "
            f"allocator_limit={args.limit_gib:g} GiB spare={args.spare_gib:g} GiB",
            flush=True,
        )
