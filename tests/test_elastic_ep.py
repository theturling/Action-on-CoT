"""Small CPU and optional GPU expert checks, including the Qwen4 expert count and top-k.

On Linux, run from the repository root with
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH=. python tests/test_elastic_ep.py
or set AOC_TEST_EP=1 for the opt-in multi-process tests under pytest.
To run the NCCL comparisons, select 5-8 visible devices and use
PYTHONPATH=. torchrun --standalone --nproc_per_node=gpu tests/test_elastic_ep.py --nccl
"""

import datetime as dt
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

try:
    from scripts.train_v2 import ExpertShard, expert_mode
except ModuleNotFoundError as exc:
    if exc.name != "transformers" or __name__ == "__main__":
        raise
    raise unittest.SkipTest("requires optional Qwen dependencies") from exc

WORLDS = (5, 6, 7, 8)


class _Bank(nn.Module):
    def __init__(self, size):
        super().__init__()
        rng = torch.Generator().manual_seed(1024 + size)
        self.num_experts = size
        self.act_fn = nn.SiLU()
        self.gate_up_proj = nn.Parameter(torch.randn(size, 12, 8, generator=rng) / 3)
        self.down_proj = nn.Parameter(torch.randn(size, 8, 6, generator=rng) / 3)


def _reference(bank, x, indices, scores):
    # Compute each route directly, without an owner map, sorting or padding.
    gate, up = torch.einsum("nkoh,nh->nko", bank.gate_up_proj[indices], x).chunk(
        2, dim=-1
    )
    y = torch.einsum("nkho,nko->nkh", bank.down_proj[indices], bank.act_fn(gate) * up)
    return (y * scores[..., None]).sum(1)


def _compare(bank, shard, rng, indices):
    device = bank.gate_up_proj.device
    indices = indices.to(device)
    x = torch.randn(len(indices), 8, generator=rng).to(device).requires_grad_()
    scores = torch.rand(indices.shape, generator=rng).to(device).requires_grad_()
    upstream = torch.randn(x.shape, generator=rng).to(device)
    expected = _reference(bank, x, indices, scores)
    expected.backward(upstream)
    x_grad, score_grad = x.grad, scores.grad
    x.grad = scores.grad = None
    actual = shard(x, indices, scores)
    actual.backward(upstream)
    for got, want in ((actual, expected), (x.grad, x_grad), (scores.grad, score_grad)):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def _worker(rank, world, uri, device="cpu"):
    torch.set_num_threads(1)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=uri,
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=90),
    )
    try:
        rng = torch.Generator().manual_seed(652 + rank)
        for size in (128, 256):
            bank = _Bank(size).requires_grad_(False).to(device)
            for layer in (0, 1, 39, 40):
                layout = None
                if layer == 40:
                    layout = [size // (2 * world)] * (world - 1)
                    layout.append(size - sum(layout))
                shard = ExpertShard(
                    bank, rank, world, device, layer_idx=layer, counts=layout
                )
                n = 41 + 3 * rank
                # Every rank touches every boundary, with unequal token counts.
                mixed = (
                    torch.randperm(size, generator=rng)
                    .repeat((n * 8 + size - 1) // size)[: n * 8]
                    .reshape(n, 8)
                )
                mixed[-1] = torch.tensor([size - 1, 1, 0, 1, size - 1, 3, 0, 0])
                _compare(bank, shard, rng, mixed)
                # One hot expert receives >256 routes per sender. Every other
                # rank must still enter both backward exchanges with zero input.
                hot = 0 if layer == 0 else size - 1
                _compare(bank, shard, rng, torch.full_like(mixed, hot))
                # The first rank routes nothing but still receives other ranks' tokens.
                _compare(bank, shard, rng, mixed[:0] if rank == 0 else mixed)
        if rank == 0:
            print(
                f"{world} {device} workers: forward, input and router gradients matched",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


def _run(world):
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(
            _worker,
            args=(world, (Path(tmp) / "group").as_uri()),
            nprocs=world,
            start_method="fork",
        )


class TestExpertShards(unittest.TestCase):
    def test_default_mode(self):
        for n in WORLDS:
            self.assertEqual(expert_mode(None, n, False), "shard")
            self.assertEqual(expert_mode("cpu", n, False), "cpu")
        for n in (1, 4, 9):
            with self.assertRaises(ValueError):
                expert_mode("shard", n, False)

    def test_partition(self):
        for size in (128, 256):
            bank = _Bank(size)
            for world in WORLDS:
                totals = [0] * world
                for layer in range(40):
                    shards = [
                        ExpertShard(bank, rank, world, "cpu", layer_idx=layer)
                        for rank in range(world)
                    ]
                    counts = [len(s.gate_up_proj) for s in shards]
                    self.assertEqual(sum(counts), size)
                    self.assertLessEqual(max(counts) - min(counts), 1)
                    for rank, count in enumerate(counts):
                        totals[rank] += count
                    # Check every prefix, including non-divisible layer counts.
                    self.assertLessEqual(max(totals) - min(totals), 1)
                    expected = torch.tensor(
                        [(i, j) for i, n in enumerate(counts) for j in range(n)]
                    )
                    for shard in shards:
                        self.assertTrue(torch.equal(shard.dispatch, expected))
                    for name in ("gate_up_proj", "down_proj"):
                        joined = torch.cat([getattr(s, name) for s in shards])
                        self.assertFalse(joined.requires_grad)
                        self.assertTrue(torch.equal(joined, getattr(bank, name)))

    @unittest.skipUnless(
        sys.platform == "linux"
        and (os.getenv("AOC_TEST_EP") == "1" or __name__ == "__main__")
        and dist.is_available()
        and dist.is_gloo_available(),
        "set AOC_TEST_EP=1 on Linux with Gloo to run 5–8 CPU workers",
    )
    def test_distributed(self):
        for world in WORLDS:
            with self.subTest(world=world):
                _run(world)
                print(f"{world} ranks: forward and both gradients matched", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--nccl"]:
        world = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["LOCAL_RANK"])
        if world not in WORLDS or world != torch.cuda.device_count():
            raise ValueError("select 5–8 visible devices with one worker per device")
        torch.cuda.set_device(rank)
        torch.cuda.set_per_process_memory_fraction(
            2 * 2**30 / torch.cuda.get_device_properties(rank).total_memory
        )
        _worker(rank, world, "env://", "cuda")
    else:
        unittest.main()
