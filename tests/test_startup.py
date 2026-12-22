"""The memory-bounded evaluator must preserve actual MoE dispatch and top-k order."""

import torch
from torch import nn

from aoc.qwen_memory import FrozenExperts
from scripts.startup.experts import TiledExperts


class Bank(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 7
        self.gate_up_proj = nn.Parameter(torch.randn(7, 32, 24) / 5)
        self.down_proj = nn.Parameter(torch.randn(7, 24, 16) / 4)
        self.act_fn = nn.SiLU()


@torch.no_grad()
def test_multi_tile_dispatch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(416)
        bank = Bank()
        x = torch.randn(491, 24)
        logits = torch.randn(491, 7)
        logits[:, 2] += 10
        logits[:, 5] -= 100
        v, idx = logits.topk(3, dim=-1)
        weights = v.softmax(-1)
        assert (idx == 2).sum() > 384 and (idx == 5).sum() == 0
        torch.testing.assert_close(
            TiledExperts(bank)(x, idx, weights), FrozenExperts(bank)(x, idx, weights)
        )
