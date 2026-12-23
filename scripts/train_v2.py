"""Offline G1 SFT. No hardware interface or network downloads.

One process per device on one host. Dense BF16 weights are local, PLE tables
are file backed, and expert *activations* are exchanged with the owning rank.
The only replicated optimizer state and gradient all-reduce concern the FP32
adapters. --expert-mode cpu retains the old CPU-streamed expert implementation.
"""

import argparse
import datetime as dt
import gc
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from aoc.duplex import Duplex
from aoc.grouped import action_loss, decode, generate_phase, joint_forward
from aoc.qwen import NAME, REV, micro
from aoc.qwen_memory import adapt, stage
from aoc.streams import sha256
from aoc.v3_model import (
    ARCHITECTURE,
    Hands,
    check_hand_pair,
    hand_losses,
    hand_metrics,
    summarize_hands,
)
from scripts.g1v2.placement import configure_gpu
from scripts.train_duplex import gpu_budget
from scripts.train_pair import digest, emit, savejson, utc


class _Exchange(torch.autograd.Function):
    """Variable-length all-to-all, whose input gradient is the inverse exchange."""

    @staticmethod
    def forward(ctx, x, send, recv):
        ctx.send, ctx.recv = send, recv
        y = x.new_empty((sum(recv), *x.shape[1:]))
        dist.all_to_all_single(y, x.contiguous(), recv, send)
        return y

    @staticmethod
    def backward(ctx, grad):
        return _Exchange.apply(grad, ctx.recv, ctx.send), None, None


GPU_WORLDS = (5, 6, 7, 8)


def expert_mode(requested, world, smoke):
    """Shared training/evaluation default. Explicit CPU streaming remains available."""
    if requested is None:
        return "shard" if not smoke and world in GPU_WORLDS else "cpu"
    if requested == "shard" and world not in ((2, 3, 4) if smoke else GPU_WORLDS):
        raise ValueError(
            "sharding requires 5–8 GPUs for Qwen4 or 2–4 workers for --smoke"
        )
    return requested


def expert_counts(total, world, layer_idx):
    """Per-rank sizes, with the extra rows alternating across successive layers."""
    if world < 1 or total < world or layer_idx < 0:
        raise ValueError("invalid expert partition")
    size, extra = divmod(total, world)
    # The leftover rows of all layers form one circular sequence of ranks.
    # Across any prefix of layers, cumulative counts differ by at most one.
    first = layer_idx * extra % world
    return [size + int((i - first) % world < extra) for i in range(world)]


class ExpertShard(nn.Module):
    """No dropped routes. Multiply by soft router scores on the originating rank."""

    def __init__(self, bank, rank, world, device, layer_idx=0, counts=None):
        super().__init__()
        if counts is None:
            counts = expert_counts(bank.num_experts, world, layer_idx)
        elif len(counts) != world or min(counts) < 1 or sum(counts) != bank.num_experts:
            raise ValueError("expert placement does not match the loaded bank")
        if not 0 <= rank < world:
            raise ValueError("invalid expert rank")
        self.world = world
        self.count = counts[rank]
        self.start = sum(counts[:rank])
        self.act = bank.act_fn
        # Both routing and weight ownership use this layer's exact partition.
        routes = [(r, i) for r, n in enumerate(counts) for i in range(n)]
        self.register_buffer(
            "dispatch",
            torch.tensor(routes, dtype=torch.long, device=device),
            persistent=False,
        )
        for key in ("gate_up_proj", "down_proj"):
            weights = getattr(bank, key).detach()
            if weights.shape[0] != bank.num_experts:
                raise ValueError("expert axis does not match router")
            shard = weights.narrow(0, self.start, self.count)
            self.register_buffer(key, shard.to(device), persistent=False)

    def local(self, x, experts):
        if not len(x):
            # Preserve both backward exchanges even if this rank received no tokens.
            return x
        order = experts.argsort(stable=True)
        group = experts[order]
        sizes = torch.bincount(group, minlength=self.count)
        column = (
            torch.arange(len(group), device=x.device) - (sizes.cumsum(0) - sizes)[group]
        )
        width = int(sizes.max())
        # Tile skewed routes so that the workspace does not scale as
        # num_experts * global_batch * sequence_length.
        answer = torch.empty_like(x)
        for i in range(0, width, 256):
            n = min(256, width - i)
            keep = (column >= i) & (column < i + n)
            dst = order[keep]
            addr = group[keep] * n + column[keep] - i
            routed = x.new_zeros((self.count * n, x.shape[-1])).index_copy_(
                0, addr, x[dst]
            )
            gate, up = torch.bmm(
                routed.view(self.count, n, -1), self.gate_up_proj.transpose(1, 2)
            ).chunk(2, -1)
            z = torch.bmm(self.act(gate) * up, self.down_proj.transpose(1, 2))
            answer.index_copy_(0, dst, z.flatten(0, 1)[addr])
        return answer

    def forward(self, x, index, w):
        routes = index.reshape(-1).long()
        owner, local_id = self.dispatch.index_select(0, routes).unbind(1)
        order = owner.argsort(stable=True)
        nsend = torch.bincount(owner, minlength=self.world)
        nrecv = torch.empty_like(nsend)
        dist.all_to_all_single(nrecv, nsend)
        send, recv = nsend.tolist(), nrecv.tolist()
        local = _Exchange.apply(local_id[order], send, recv)
        routed = _Exchange.apply(x[order // index.shape[1]], send, recv)
        if torch.is_grad_enabled() and routed.requires_grad:
            out = checkpoint(
                self.local, routed, local, use_reentrant=True, preserve_rng_state=False
            )
        else:
            out = self.local(routed, local)
        back = _Exchange.apply(out, recv, send)
        full = (
            torch.empty_like(back)
            .index_copy_(0, order, back)
            .view(*index.shape, x.shape[-1])
        )
        return (full * w.unsqueeze(-1)).to(x.dtype).sum(1)


def build_cache(weights, file):
    # HF loading materializes concatenated PLE and MoE weights. Run it exactly
    # once, on CPU, and let every rank mmap the *same* post-conversion storages.
    if file.exists():
        return
    if shutil.disk_usage(file.parent).free < 107 * 2**30:
        raise RuntimeError("need 107 GiB free for the local BF16 cache")
    print("Preparing shared BF16 weight cache", file, flush=True)
    from transformers import Qwen4MoeForConditionalGeneration

    manifest = json.loads((weights / "verified.json").read_text())
    if (
        manifest["revision"] != REV
        or sum(k.endswith(".safetensors") for k in manifest["files"]) != 33
    ):
        raise ValueError("expected verified Qwen4 BF16 snapshot")
    # No device_map. HF materializes the converted tensors once on the CPU.
    base, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        weights, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    if any(
        info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")
    ) or any(
        "mtp" not in k and "rotary_emb.inv_freq" not in k
        for k in info.get("unexpected_keys", [])
    ):
        raise ValueError("incomplete model or unexpected Qwen4 tensors")
    if any(p.device.type != "cpu" for p in base.parameters()):
        raise ValueError("shared snapshot must load on CPU")
    tmp = file.with_name(f"{file.name}.{os.getpid()}.tmp")
    try:
        torch.save(cache_state(base), tmp)
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)
    del base
    gc.collect()


def cache_state(base):
    state = base.state_dict()
    # torch.device("meta") also places nonpersistent RoPE buffers on meta.
    # Save the actual CPU values from the authoritative HF load for those too.
    extra = {k: v for k, v in base.named_buffers() if k not in state}
    return {"revision": REV, "weights": state, "extra": extra}


def load_base(weights, cache, rank):
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    if rank == 0:
        build_cache(weights, cache)
    barrier()
    cfg = Qwen4MoeConfig.from_pretrained(weights, local_files_only=True)
    with torch.device("meta"):
        base = Qwen4MoeForConditionalGeneration(cfg)
    saved = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
    if saved["revision"] != REV:
        raise ValueError("cache is from a different Qwen revision")
    base.load_state_dict(saved["weights"], assign=True, strict=True)
    for k, v in saved["extra"].items():
        if base.get_buffer(k).shape != v.shape or k in saved["weights"]:
            raise ValueError(f"invalid buffer {k}")
        module, name = k.rsplit(".", 1)
        setattr(base.get_submodule(module), name, v)
    if any(v.is_meta for v in base.buffers()):
        raise ValueError("incomplete buffer cache")
    return base


class SmokeTokenizer:
    """Only for exercising forward/backward on the random Qwen micro configuration."""

    def apply_chat_template(self, turns, **kwargs):
        return turns[0]["content"]

    def encode(self, text, **kwargs):
        return [100 + i for i in text.encode("utf8")[:12]] or [100]

    def decode(self, ids, **kwargs):
        # A random micro model has no real vocabulary. Preserve every ID.
        return "".join(f"<{i}>" for i in ids)

    def convert_tokens_to_ids(self, tag):
        return {
            "<|image_pad|>": 248056,
            "<|vision_start|>": 248053,
            "<|vision_end|>": 248054,
            "<|im_end|>": 248046,
        }[tag]


def barrier():
    if dist.is_initialized():
        dist.barrier()


def avg_grads(params, world):
    gs = [p.grad for p in params.values()]
    if any(g is None or g.dtype != torch.float32 for g in gs):
        raise RuntimeError("expected a dense FP32 gradient on every trainable")
    if world > 1:
        flat = torch.cat([g.flatten() for g in gs])
        dist.all_reduce(flat)
        flat.div_(world)
        for g, v in zip(gs, flat.split([g.numel() for g in gs]), strict=True):
            g.copy_(v.view_as(g))
    return torch.nn.utils.clip_grad_norm_(
        list(params.values()), 1.0, error_if_nonfinite=True
    )


def check_params(params, device, world):
    sig = digest(params)
    if world > 1:
        own = torch.tensor(list(bytes.fromhex(sig)), device=device, dtype=torch.uint8)
        other = own.clone()
        dist.broadcast(other, src=0)
        if not torch.equal(own, other):
            raise RuntimeError("adapter weights diverged")
    return sig


@torch.no_grad()
def restore(params, saved):
    if set(saved) != set(params):
        raise ValueError("wrong adapter keys")
    for k, p in params.items():
        src = saved[k]
        if (
            src.shape != p.shape
            or src.dtype != p.dtype
            or not torch.isfinite(src).all()
        ):
            raise ValueError(f"incompatible adapter {k}")
        p.copy_(src)


def initialize(params, path, hashes, v3):
    """Only an initial transfer may omit the newly initialized hand branch."""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        if v3:
            expected = {
                "base": NAME,
                "base_revision": REV,
                "step": "5000",
                "codec_sha256": hashes["codec.npz"],
                "stats_sha256": hashes["stats.npz"],
            }
            metadata = f.metadata() or {}
            if any(metadata.get(k) != v for k, v in expected.items()):
                raise ValueError(
                    "v3 initialization requires the compatible v2 step 5000 adapter"
                )
            params = {k: p for k, p in params.items() if not k.startswith("hands.")}
        keys = f.keys()
        restore(params, {k: f.get_tensor(k) for k in keys})


def setup(a, rank, world, stats):
    if a.smoke:
        tok = SmokeTokenizer()
        base = micro()
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            a.weights / "tokenizer-compat", local_files_only=True
        )
        base = load_base(a.weights, a.cache, rank)
    stage(base, a.device, 0)
    if a.expert_mode == "shard":
        # Replay whole text blocks on backward. Small activation footprint
        # leaves room for NCCL and temporarily unbalanced MoE routing.
        base.model.language_model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": True}
        )
        for layer_idx, layer in enumerate(base.model.language_model.layers):
            layer.mlp.experts = ExpertShard(
                layer.mlp.experts.bank,
                rank,
                world,
                a.device,
                layer_idx=layer_idx,
                counts=getattr(a, "expert_counts", None),
            )
    # Explicit seeds after HF load, which takes different paths on worker zero.
    torch.manual_seed(a.seed)
    layers = adapt(base, rank=8, blocks=3)
    net = Duplex(base, stats, a.device)
    nn.init.zeros_(net.head[-1].weight)
    nn.init.zeros_(net.head[-1].bias)
    params = {k: p for k, p in net.named_parameters() if p.requires_grad}
    if not a.smoke and (
        layers != [31, 35, 39] or sum(p.numel() for p in params.values()) != 1677761
    ):
        raise ValueError("unexpected Qwen4 structure")
    if getattr(a, "v3", False):
        net.hands = Hands(base.config.text_config.hidden_size).to(a.device)
        net.vision_width = a.vision_width
        params = {k: p for k, p in net.named_parameters() if p.requires_grad}
    return net, tok, params


def target(batch, device):
    raw, z = (
        torch.as_tensor(
            np.stack([x[k] for x in batch]), device=device, dtype=torch.float32
        )
        for k in ("raw", "z")
    )
    if raw.shape != (len(batch), 4, 10, 35) or z.shape != (len(batch), 4, 64):
        raise ValueError("expected four G1 actions per sequence")
    if not (torch.isfinite(raw).all() and torch.isfinite(z).all()):
        raise ValueError("non-finite supervision")
    return raw, z


def check_pair(xs):
    a, b = xs
    if a["task"] == b["task"] or any(
        not np.array_equal(u[0], v[0])
        for u, v in zip(a["prior"], b["prior"], strict=True)
    ):
        raise ValueError("instruction pair must share the first body observation")
    if (a["rgb"] is None) != (b["rgb"] is None) or (
        a["rgb"] is not None and not np.array_equal(a["rgb"][0], b["rgb"][0])
    ):
        raise ValueError("instruction pair must share the first image")
    if "hand_id" in a or "hand_id" in b:
        check_hand_pair(a, b)


def gap(p, t):
    # Only decision zero has guaranteed equal body + image, so compare just
    # that proposal's endpoint (knot 6 = 400 ms), never a later observation.
    d = (p[0, 0, 6] - p[1, 0, 6]) - (t[0, 0, 6] - t[1, 0, 6])
    err = torch.nn.functional.smooth_l1_loss(
        d / 0.1, torch.zeros_like(d), reduction="none"
    )
    return err[:2].mean() + err[6:].mean()


def train_loss(net, tok, examples, c, a, step, paired):
    if paired:
        check_pair(examples)
    text_at = (step // 4 + step) % 4
    v3 = hasattr(net, "hands")
    z, gate, event, lm, *hands = joint_forward(
        net, tok, examples, a.device, c, "residual", text_at, with_hands=v3
    )
    raw, t = target(examples, a.device)
    loss, terms = action_loss(z, t, c, "residual")
    loss = loss + 0.05 * (event + lm)
    pose = decode(z, c)
    xy = torch.nn.functional.smooth_l1_loss(
        pose[..., 6, :2] / 0.1, raw[..., 6, :2] / 0.1
    )
    diff = gap(pose, raw) if paired else xy.new_zeros(())
    loss = loss + a.xy_weight * xy + a.pair_weight * diff
    hand_logs = []
    if v3:
        losses, counts = hand_losses(hands[0], examples)
        loss = loss + a.hand_weight * losses[0] + a.hand_cmd_weight * losses[1]
        hand_logs = [*losses, *counts]
    log = torch.stack(
        [
            loss,
            terms["latent"],
            terms["pose"],
            xy,
            event,
            lm,
            diff,
            gate.sigmoid().mean(),
            *hand_logs,
        ]
    ).detach()
    return loss, log


def samples(a, corpus, step, rank):
    paired = a.pair_every > 0 and (step + 1) % a.pair_every == 0
    if paired:
        return corpus.pair(a.seed, step, rank), True
    if (
        getattr(a, "v3", False)
        and hasattr(corpus, "phases")
        and np.random.default_rng([a.seed, step, rank, 919]).random()
        < a.hand_event_prob
    ):
        from scripts.g1v3.hand_events import hand_batch

        return hand_batch(corpus, a.seed, step, rank, a.batch), False
    return corpus.batch(a.seed, step, rank, a.batch), False


def summarize(rows):
    def mean(key, items):
        return float(np.mean([x for row in items for x in row[key]]))

    def measure(items):
        d = {}
        for k in ("joint", "xy", "gate", "move", "true_move", "hold"):
            d[k] = mean(k, items)
        for name, key, threshold in (
            ("along_recall", "along", 0.1),
            ("idle_false_move", "move", 0.02),
        ):
            picks = [
                v >= 0.05
                for r in items
                for v, t in zip(r[key], r["true_move"], strict=True)
                if (t >= threshold if name == "along_recall" else t <= threshold)
            ]
            d[name] = float(np.mean(picks)) if picks else None
            d[name + "_n"] = len(picks)
        d["windows"] = len(items)
        if items and "hand" in items[0]:
            for key in ("hand", "hand_cmd"):
                d[key] = summarize_hands(items, key)
        return d

    plain = [r for r in rows if not r["pair"]]
    pairs = [r for r in rows if r["pair"]]
    summary = {
        "all": measure(plain),
        "by_modality": {
            k: measure([x for x in plain if x.get("modality") == k])
            for k in sorted({x["modality"] for x in plain if "modality" in x})
        },
        "by_kind": {
            k: measure([x for x in plain if x["kind"] == k])
            for k in sorted({x["kind"] for x in plain})
        },
    }
    decoded = [r for r in rows if "pred_phase" in r]
    if decoded:
        summary["phase"] = {
            "samples": len(decoded),
            "stop_rate": float(np.mean([r["phase_stopped"] for r in decoded])),
            "exact_match": float(
                np.mean(
                    [
                        r["phase_stopped"] and r["pred_phase"] == r["target_phase"]
                        for r in decoded
                    ]
                )
            ),
        }
    if pairs:
        # Rank-local order is preserved by all_gather_object.
        pair = list(zip(pairs[::2], pairs[1::2], strict=True))
        gap = np.array([x["along"][0] - y["along"][0] for x, y in pair])
        expected = np.array([x["true_move"][0] - y["true_move"][0] for x, y in pair])
        summary["pairs"] = {
            "pair_gap": float(gap.mean()),
            "pair_gap_mae": float(abs(gap - expected).mean()),
            "n": len(pair),
            "go_along": float(np.mean([x["along"][0] for x, _ in pair])),
            "wait_move": float(np.mean([y["move"][0] for _, y in pair])),
            "target_go": float(np.mean([x["true_move"][0] for x, _ in pair])),
            "target_wait": float(np.mean([y["true_move"][0] for _, y in pair])),
            "both_pass": float(
                np.mean(
                    [
                        x["along"][0] >= 0.05
                        and y["move"][0] < 0.05
                        and x["gate"][0] > 0.5
                        and y["gate"][0] > 0.5
                        for x, y in pair
                    ]
                )
            ),
        }
    return summary


@torch.no_grad()
def validate(a, net, tok, c, corpus, rank, world):
    net.eval()
    rows = []
    # Keep collective counts identical even when the last pair round is partial.
    n_pairs = min(a.eval_pairs, (corpus.n_pairs + world - 1) // world)
    for j in range(a.val_batches + n_pairs):
        pair = j >= a.val_batches
        if pair:
            pair_id = (j - a.val_batches) * world + rank
            xs = corpus.pair_at(pair_id if pair_id < corpus.n_pairs else 0)
            check_pair(xs)
        else:
            xs = corpus.batch(3181, j, rank, a.batch)
        # No target words or actions are given to the model at validation time.
        pred, gate, _, _, *hands = joint_forward(
            net, tok, xs, a.device, c, "residual", None, with_hands=a.v3
        )
        language = None
        if a.v3 and a.evaluate and j < a.language_batches:
            # Also decode rank padding before skipping it to keep EP synchronized.
            language = generate_phase(net, tok, xs, a.device, a.language_tokens)
        if pair and pair_id >= corpus.n_pairs:
            continue
        hand_rows = hand_metrics(hands[0], xs, a.evaluate) if a.v3 else None
        t, _ = target(xs, a.device)
        pose = decode(pred, c)
        current = torch.as_tensor(
            np.stack([x["prior"][0][:, -1, :29] for x in xs]), device=a.device
        )
        xy = pose[..., 6, :2]
        goal = t[..., 6, :2]
        direction = goal
        if pair:
            direction = goal.clone()
            direction[1, 0] = goal[0, 0]
        stats = {
            "joint": (pose[..., 6:] - t[..., 6:]).square().mean((-1, -2)).sqrt(),
            "hold": (current.unsqueeze(-2) - t[..., 6:]).square().mean((-1, -2)).sqrt(),
            "xy": (xy - goal).norm(dim=-1),
            "move": xy.norm(dim=-1),
            "true_move": goal.norm(dim=-1),
            "along": (xy * direction).sum(-1) / direction.norm(dim=-1).clamp_min(1e-8),
            "gate": gate.sigmoid(),
        }
        for i, x in enumerate(xs):
            row = {
                "rank": rank,
                "ep": str(x["ep"]),
                "frame": np.asarray(x["frame"]).tolist(),
                "kind": str(x["kind"]),
                "modality": "rgb" if x["rgb"] is not None else "body",
                "pair": pair,
                "pair_id": pair_id if pair else None,
                "source": str(x.get("source", "unknown")),
                **{k: v[i].tolist() for k, v in stats.items()},
            }
            extra = {}
            if hand_rows is not None:
                extra = hand_rows[i]
                for key in ("hand_id", "hand", "hand_cmd"):
                    row[key] = extra.pop(key)
            if language is not None:
                row.update(
                    language[i],
                    phase_at=len(x["frame"]) - 1,
                    target_phase=x["phase"][-1],
                )
            if a.evaluate:
                emit(
                    a.out / f"predictions-{rank}.jsonl",
                    {
                        **row,
                        **extra,
                        "task": x["task"],
                        "pred_z": pred[i].tolist(),
                        "target": t[i].tolist(),
                    },
                )
            rows.append(row)
    if world > 1:
        batches = [None] * world
        dist.all_gather_object(batches, rows)
        rows = [r for batch in batches for r in batch]
    net.train()
    return summarize(rows)


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("models/qwen4"))
    p.add_argument(
        "--cache", type=Path, help="Shared file on local SSD, created once per host"
    )
    p.add_argument(
        "--init",
        type=Path,
        help="Adapter-only safetensors with matching codec and normalization",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Random native Qwen micro, mock tokenizer, CPU only",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument(
        "--evaluate", type=Path, help="Adapter checkpoint .pt, no training"
    )
    p.add_argument(
        "--split",
        choices=["val", "test", "retention"],
        default="val",
        help="For --evaluate only",
    )
    p.add_argument("--steps", type=int)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--val-batches", type=int)
    p.add_argument(
        "--eval-pairs",
        type=int,
        default=2,
        help="Matched pairs per rank, capped at one per episode",
    )
    p.add_argument("--seed", type=int, default=161)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--expert-mode", choices=["shard", "cpu"])
    p.add_argument("--limit-gib", type=float, default=21.0)
    p.add_argument("--spare-gib", type=float, default=1.0)
    p.add_argument(
        "--pair-every",
        type=int,
        default=4,
        help="Every Nth update uses one matched pair per rank; 0 disables",
    )
    p.add_argument("--pair-weight", type=float, default=0.2)
    p.add_argument("--xy-weight", type=float, default=0.15)
    p.add_argument(
        "--hand-event-prob",
        type=float,
        default=0.2,
        help="v3 fraction of non-paired batches focused on imminent hand motion",
    )
    p.add_argument("--hand-weight", type=float, default=1.0)
    p.add_argument("--hand-cmd-weight", type=float, default=0.25)
    p.add_argument(
        "--vision-width",
        type=int,
        choices=[128, 256, 320],
        help="v3 training width, default 256",
    )
    p.add_argument(
        "--language-batches",
        type=int,
        default=2,
        help="v3 greedy language batches per rank for --evaluate, 0 disables",
    )
    p.add_argument(
        "--language-tokens", type=int, default=20, help="v3 greedy decode token limit"
    )
    a = p.parse_args()
    if a.steps is None:
        a.steps = 2 if a.smoke else 50000
    if a.val_batches is None:
        a.val_batches = 1 if a.smoke else 4
    if (
        min(a.steps, a.val_every, a.save_every, a.batch, a.val_batches) < 1
        or min(a.seed, a.pair_every, a.pair_weight, a.xy_weight, a.eval_pairs) < 0
        or not 0 <= a.hand_event_prob <= 1
        or min(a.language_batches, a.language_tokens - 1) < 0
        or any(not np.isfinite(w) or w < 0 for w in (a.hand_weight, a.hand_cmd_weight))
    ):
        p.error("invalid training arguments")
    if a.smoke and a.init:
        p.error("the random micro model cannot load full adapters")
    if not a.evaluate and a.split != "val":
        p.error("test windows are reserved for --evaluate")
    a.device = "cpu" if a.smoke else "cuda"
    a.cache = a.cache or a.weights / f"shared-{REV[:12]}.pt"
    return a


def corpus_hashes(data):
    keys = ["codec.npz", "stats.npz", "index.jsonl"]
    for key in ("reuse.json", "v3.json"):
        if (data / key).is_file():
            keys.append(key)
    if "v3.json" in keys:
        for name in ("manifest.json", "phrases.json", "offsets.npy", "labels.npy"):
            key = f"phases/{name}"
            if (data / key).is_file():
                keys.append(key)
    hashes = {key: sha256(data / key) for key in keys}
    if "v3.json" in keys:
        from aoc.v3 import eye

        hashes["eye"] = eye()
    return hashes


def configure_corpus(a, recorded=None):
    a.v3 = (a.data / "v3.json").is_file()
    if recorded is not None and recorded.get("architecture") != (
        ARCHITECTURE if a.v3 else None
    ):
        raise ValueError("incompatible checkpoint architecture")
    if a.v3:
        from aoc.v3 import Corpus

        requested = getattr(a, "vision_width", None)
        width = recorded["vision_width"] if recorded is not None else requested or 256
        if width not in (128, 256, 320) or requested not in (None, width):
            raise ValueError("vision width must match the checkpoint")
        a.vision_width = width
    else:
        from aoc.v2 import Corpus

    return Corpus


def execute(a, rank, world):
    a.expert_mode = expert_mode(a.expert_mode, world, a.smoke)
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        if not a.resume and any(a.out.iterdir()):
            raise FileExistsError(
                "use an empty --out, or --resume to continue training"
            )
        if not a.smoke:
            a.cache.parent.mkdir(parents=True, exist_ok=True)
    barrier()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    run = a.out / "run.json"
    file = a.out / "latest.pt"
    hashes = corpus_hashes(a.data)
    config = {
        k: getattr(a, k)
        for k in (
            "smoke",
            "seed",
            "batch",
            "expert_mode",
            "pair_every",
            "pair_weight",
            "xy_weight",
            "val_batches",
            "eval_pairs",
        )
    }
    config.update(hashes=hashes, world=world, revision=REV)
    if a.init:
        config["init"] = sha256(a.init)
    ck = None
    if a.resume or a.evaluate:
        ck = torch.load(a.evaluate or file, map_location="cpu", weights_only=True)
    Corpus = configure_corpus(a, None if ck is None else ck["meta"])
    if a.v3:
        config.update(
            architecture=ARCHITECTURE,
            vision_width=a.vision_width,
            hand_event_prob=a.hand_event_prob,
            hand_weight=a.hand_weight,
            hand_cmd_weight=a.hand_cmd_weight,
        )
    if ck is not None:
        recorded = ck["meta"]
        if a.resume:
            if not a.init and "init" in recorded:
                config["init"] = recorded["init"]
            if recorded != config:
                raise ValueError("resume changes training conditions")
        if (
            any(recorded[k] != config[k] for k in ["hashes", "smoke", "revision"])
            or digest(ck["params"]) != ck["hash"]
        ):
            raise ValueError("checkpoint or data mismatch")
    valid = Corpus(a.data, split=a.split)
    if not a.evaluate:
        train = Corpus(a.data, split="train")
        if a.pair_every and not train.n_pairs:
            raise ValueError("no paired instructions; pass --pair-every 0 for baseline")
    c = {
        k: torch.as_tensor(v, dtype=torch.float32, device=a.device)
        for k, v in np.load(a.data / "codec.npz").items()
    }
    stats = dict(np.load(a.data / "stats.npz"))
    net, tok, params = setup(a, rank, world, stats)
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for k, p in params.items() if k.startswith("base.")],
                "lr": 3e-5,
            },
            {
                "params": [p for k, p in params.items() if not k.startswith("base.")],
                "lr": 1e-4,
            },
        ],
        weight_decay=0.01,
    )
    step = 0
    best = 1e6
    if ck:
        restore(params, ck["params"])
        if a.resume:
            opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
    elif a.init:
        initialize(params, a.init, hashes, a.v3)
    sig = check_params(params, a.device, world)
    if rank == 0:
        if not a.resume:
            savejson(
                run,
                {
                    **config,
                    "started": utc(time.time()),
                    "steps": a.steps,
                    "initial": sig,
                    "expert_counts": getattr(a, "expert_counts", None),
                    "trainable": sum(p.numel() for p in params.values()),
                    "split": a.split,
                },
            )
        elif step > a.steps:
            raise ValueError("requested steps below checkpoint step")
        elif step < a.steps:
            (a.out / "completed.json").unlink(missing_ok=True)
        print("READY", config, "step", step, flush=True)
    barrier()
    log = a.out / "metrics.jsonl"

    def save(improved=False):
        sig = check_params(params, a.device, world)
        if rank == 0:
            tmp = file.with_suffix(".tmp")
            torch.save(
                {
                    "meta": config,
                    "params": {k: p.detach().cpu() for k, p in params.items()},
                    "hash": sig,
                    "step": step,
                    "best": best,
                    "opt": opt.state_dict(),
                },
                tmp,
            )
            tmp.replace(file)
            if improved:
                shutil.copyfile(file, tmp)
                tmp.replace(a.out / "best.pt")
            savejson(
                a.out / "checkpoint.json",
                {"step": step, "sha256": sha256(file), "hash": sig},
            )
        barrier()

    def evaluate():
        nonlocal best
        report = validate(a, net, tok, c, valid, rank, world)
        # Explicit selection heuristic, lower is better. Keep every component
        # separately so changes in movement quality cannot hide lost compliance.
        score = report["all"]["joint"] / 0.1 + report["all"]["xy"] / 0.1
        score += 0.25 * (report["all"]["idle_false_move"] or 0.0)
        if "pairs" in report:
            score += (
                0.5 * (1.0 - report["pairs"]["both_pass"])
                + 0.25 * report["pairs"]["pair_gap_mae"] / 0.1
            )
        if a.v3:
            for key, weight in (("hand", 1.0), ("hand_cmd", 0.25)):
                mae = report["all"][key]["mae"]
                if mae is not None:
                    score += weight * mae / 0.1
            report.update(architecture=ARCHITECTURE, vision_width=a.vision_width)
        report.update(step=step, event=a.split, score=score, utc=utc(time.time()))
        if rank == 0:
            emit(log, report)
            print("EVAL", json.dumps(report), flush=True)
            if a.evaluate:
                savejson(a.out / "evaluation.json", report)
        if not a.evaluate:
            improved = score < best
            best = min(score, best)
            save(improved)

    if a.evaluate or not a.resume:
        evaluate()
    if a.evaluate:
        return
    net.train()
    while step < a.steps:
        start = time.monotonic()
        gpu_budget(a)
        # The sampler and any stochastic layers are functions of step and
        # worker. Resuming a checkpoint does not re-order future minibatches.
        torch.manual_seed(a.seed + world * step + rank)
        xs, paired = samples(a, train, step, rank)
        opt.zero_grad(set_to_none=True)
        loss, values = train_loss(net, tok, xs, c, a, step, paired)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        grad = float(avg_grads(params, world))
        opt.step()
        if a.v3:
            # Append rank fractions before the existing reduction. These are
            # sampling strata, not predictions of future hand motion.
            tags = ("hand_open", "hand_close", "hand_both")
            fractions = [sum(x["kind"] == k for x in xs) / len(xs) for k in tags]
            values = torch.cat((values, values.new_tensor(fractions)))
        if world > 1:
            dist.all_reduce(values)
            values.div_(world)
        step += 1
        keys = ["loss", "latent", "pose", "xy", "event_loss", "lm", "pair_gap", "gate"]
        if a.v3:
            keys.extend(
                (
                    "hand_loss",
                    "hand_cmd_loss",
                    "hand_valid_values",
                    "hand_cmd_valid_values",
                    "sample_open_fraction",
                    "sample_close_fraction",
                    "sample_both_fraction",
                )
            )
        numbers = dict(zip(keys, values.tolist(), strict=True))
        peak = 0.0 if a.smoke else torch.cuda.max_memory_allocated() / 2**30
        peak_max = peak
        if world > 1 and not a.smoke:
            max_used = values.new_tensor(peak)
            dist.all_reduce(max_used, op=dist.ReduceOp.MAX)
            peak_max = max_used.item()
        elapsed = time.monotonic() - start
        if rank == 0:
            line = dict(
                event="train",
                step=step,
                paired=paired,
                utc=utc(time.time()),
                grad=grad,
                seconds=elapsed,
                windows=world * len(xs),
                peak_gib_rank0=peak,
                peak_gib_max=peak_max,
                **numbers,
            )
            emit(log, line)
            if step <= 3 or step % 10 == 0:
                print("UPDATE", json.dumps(line), flush=True)
        if step % a.val_every == 0 or step == a.steps:
            evaluate()
        elif step == 1 or step % a.save_every == 0:
            save()
    if rank == 0:
        savejson(
            a.out / "completed.json",
            {
                "step": step,
                "best": best,
                "utc": utc(time.time()),
                "sha256": sha256(file),
            },
        )


def main():
    a = args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != int(os.environ.get("LOCAL_WORLD_SIZE", "1")) or rank != int(
        os.environ.get("RANK", "0")
    ):
        raise ValueError("use one host for the shared weight cache")
    if not a.smoke:
        configure_gpu(a, world, rank)
        torch.cuda.set_device(rank)
        gpu_budget(a, True)
    if world > 1:
        dist.init_process_group(
            "gloo" if a.smoke else "nccl", timeout=dt.timedelta(minutes=90)
        )
    try:
        execute(a, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
