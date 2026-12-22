"""Eval-only exact top-k MoE dispatch with bounded workspace for shared cards."""

import torch

from aoc.qwen_memory import FrozenExperts


class TiledExperts(FrozenExperts):
    def compute(self, x, index, w):
        assert not torch.is_grad_enabled()
        n, k = index.shape
        e = self.bank.num_experts
        order = index.flatten().argsort(stable=True)
        group = index.flatten()[order].long()
        counts = torch.bincount(group, minlength=e)
        assert len(counts) == e
        width = int(counts.max())
        offsets = counts.cumsum(0) - counts
        column = torch.arange(len(group), device=x.device) - offsets[group]
        gate_up = self.bank.gate_up_proj.to(x.device, non_blocking=True).transpose(1, 2)
        down = self.bank.down_proj.to(x.device, non_blocking=True).transpose(1, 2)
        selected = x.new_empty(len(group), x.shape[-1])
        tile = 192
        # All experts, identical top-k order and BF16 matrix products. No route dropped.
        for i in range(0, width, tile):
            size = min(width - i, tile)
            take = torch.nonzero((column >= i) & (column < i + size), as_tuple=True)[0]
            addr = group[take] * size + (column[take] - i)
            dst = order[take]
            routed = x.new_zeros((e * size, x.shape[-1])).index_copy_(
                0, addr, x[dst // k]
            )
            gate, up = torch.bmm(routed.view(e, size, -1), gate_up).chunk(2, -1)
            del routed
            y = torch.bmm(self.bank.act_fn(gate) * up, down)
            del gate, up
            selected.index_copy_(
                0, dst, (y.flatten(0, 1)[addr] * w.flatten()[dst, None]).to(x.dtype)
            )
            del y
        return selected.view(n, k, -1).sum(1)
