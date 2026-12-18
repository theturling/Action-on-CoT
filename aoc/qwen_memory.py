"""Frozen BF16 experts with differentiable routing and optional CPU weight staging."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class LowRank(nn.Module):
    """Keep the checkpoint projections frozen. Train an additive rank-r update."""

    def __init__(self, proj, rank):
        super().__init__()
        self.proj = proj
        self.a = nn.Linear(
            proj.in_features, rank, bias=False, device=proj.weight.device
        )
        self.b = nn.Linear(
            rank, proj.out_features, bias=False, device=proj.weight.device
        )
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.proj(x) + self.b(self.a(x.float())).to(x.dtype)


def adapt(base, rank=8, blocks=3):
    base.requires_grad_(False)
    layers = base.model.language_model.layers
    chosen = [i for i, block in enumerate(layers) if hasattr(block, "self_attn")][
        -blocks:
    ]
    if not chosen or blocks < 1:
        raise ValueError("no Qwen attention layer to adapt")
    for i in chosen:
        block = layers[i].self_attn
        for name in ("q_proj", "v_proj"):
            setattr(block, name, LowRank(getattr(block, name), rank))
    return chosen


class FrozenExperts(nn.Module):
    """Exact top-k routing, padded batched GEMM. Preserve input and gate gradients.

    CUDA forward stages at most one block of nonresident weights. Recompute
    during backward to avoid saving 40 blocks of routed weights on the GPU.
    No expert rows are quantized, dropped, or reassigned.
    """

    def __init__(self, original):
        super().__init__()
        self.bank = original.requires_grad_(False)

    def compute(self, x, index, w):
        n, k = index.shape
        e = self.bank.num_experts
        order = index.flatten().argsort(stable=True)
        group = index.flatten()[order].long()
        counts = torch.bincount(group, minlength=e)
        if len(counts) != e:
            raise ValueError("unsupported expert index")
        width = int(counts.max())
        start = counts.cumsum(0) - counts
        address = (
            group * width + torch.arange(len(group), device=x.device) - start[group]
        )
        # Dispatch each token to all its top-k experts, padding unused rows with zero.
        routed = x.new_zeros((e * width, x.shape[-1])).index_copy_(
            0, address, x[order // k]
        )
        gate, up = torch.bmm(
            routed.view(e, width, -1),
            self.bank.gate_up_proj.to(x.device).transpose(1, 2),
        ).chunk(2, -1)
        y = torch.bmm(
            self.bank.act_fn(gate) * up,
            self.bank.down_proj.to(x.device).transpose(1, 2),
        )
        selected = y.flatten(0, 1)[address]
        weighted = (selected * w.flatten()[order, None]).to(x.dtype)
        # Restore native token order before summing the k contributions.
        gathered = torch.empty_like(weighted).index_copy_(0, order, weighted)
        return gathered.view(n, k, -1).sum(1)

    def forward(self, x, index, w):
        if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
            return checkpoint(
                self.compute, x, index, w, use_reentrant=True, preserve_rng_state=False
            )
        return self.compute(x, index, w)


def stage(base, device, resident=0):
    """Move all but the routed banks and large PLE lookup table to CUDA."""
    base.requires_grad_(False)
    parked = []
    layers = base.model.language_model.layers
    for i, layer in enumerate(layers):
        bank = layer.mlp.experts
        if i >= resident:
            parked.append((layer.mlp, "experts", bank))
            layer.mlp.experts = None
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            parked.append((emb, "ngram_embedding", emb.ngram_embedding))
            emb.ngram_embedding = None
    try:
        base.to(device)
    finally:
        for parent, name, component in parked:
            setattr(parent, name, component)
    for layer in layers:
        layer.mlp.experts = FrozenExperts(layer.mlp.experts)
    return {
        dev: sum(
            p.numel() * p.element_size()
            for p in base.parameters()
            if p.device.type == dev
        )
        for dev in ("cpu", "cuda")
    }
