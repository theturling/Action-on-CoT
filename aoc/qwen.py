"""Qwen4-MoE native vision + PLE-aware sensor slots, one stream per forward."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

from .codec import decode, metrics
from .model import Events, action_loss, event_loss
from .proprio import Prior
from .train import get_batch, load

NAME = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def micro():
    # Keep image / vocabulary IDs, native ViT, PLE, linear and indexed attention.
    cfg = Qwen4MoeConfig(
        text_config={
            "vocab_size": 248320,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hc_lowrank": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "shared_expert_intermediate_size": 64,
            "moe_intermediate_size": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "indexer_head_dim": 16,
            "indexer_n_heads": 2,
            "indexer_budget": 32,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [1],
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 256,
            "split_ngram_parts": 1,
            "eos_token_id": 248044,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "mrope_section": [3, 3, 2],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 128,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
        },
    )
    return Qwen4MoeForConditionalGeneration(cfg)


def patchify(rgb):
    # Equivalent spatial merge order to Qwen2VLImageProcessor for a 32-aligned single image.
    h, w, c = rgb.shape
    if h % 32 or w % 32 or c != 3:
        raise ValueError("expected HWC uint8 with 32-aligned sides")
    x = rgb.float() / 127.5 - 1.0
    patches = x.view(h // 32, 2, 16, w // 32, 2, 16, 3).permute(0, 3, 1, 4, 6, 2, 5)
    patches = (
        patches.reshape(-1, 3, 1, 16, 16).expand(-1, -1, 2, -1, -1).reshape(-1, 1536)
    )
    return patches, [1, h // 16, w // 16]


def prepare(tokenizer, instruction, rgb, exo=None):
    views = [rgb] if exo is None else [rgb, exo]
    content = [{"type": "image"} for _ in views] + [
        {"type": "text", "text": instruction}
    ]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    parts = prompt.split("<|image_pad|>")
    if len(parts) != len(views) + 1:
        raise ValueError("unexpected image slots")
    pixels, grid = zip(*(patchify(x) for x in views))
    prompt = parts[0]
    for text, g in zip(parts[1:], grid):
        prompt += "<|image_pad|>" * (g[1] * g[2] // 4) + text
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    return ids, torch.cat(pixels), torch.tensor(grid, device=rgb.device)


class QwenEvents(nn.Module):
    def __init__(self, base, mean, std, kind="continuous", bins=128, freeze=True):
        super().__init__()
        self.base = base
        if freeze:
            self.base.requires_grad_(False)
        d = base.config.text_config.hidden_size
        self.prior = Prior(mean, std, width=64, d_model=d)
        self.events = Events(d, kind, bins)

    def forward(self, prompt, prior, write=None, labels=None, history=()):
        ids, pixels, grid = prompt
        # Append typed action events and generated text from the actual prior stream.
        # Keep a real text id for the hashed PLE context. Only the embedding is replaced.
        slot = self.base.config.text_config.bos_token_id
        if slot is None:
            slot = 248044
        slots = self.prior(*prior)
        index = len(ids)
        ids = list(ids) + [slot] * 4
        for item in history:
            if isinstance(item, int):
                ids.append(item)
            else:
                ids.append(slot)
        n = len(ids)
        if write is not None:
            ids += [slot] + labels[0, :-1].tolist()
        ids = torch.tensor([ids], device=slots.device)

        def inject(module, inp, out):
            out = out.clone()
            out[:, index : index + 4] = slots.to(out)
            for k, h in enumerate(history):
                if not isinstance(h, int):
                    out[:, index + 4 + k] = self.events.write(h).to(out)
            if write is not None:
                out[:, n] = self.events.write(write).to(out)
            return out

        # This adapter serializes forwards. Never leave global hooks installed between calls.
        handle = self.base.get_input_embeddings().register_forward_hook(inject)
        try:
            features = self.base.model(
                input_ids=ids,
                pixel_values=pixels.to(self.base.dtype),
                image_grid_thw=grid,
                mm_token_type_ids=ids.eq(self.base.config.image_token_id).long(),
                use_cache=False,
                return_dict=True,
            )
        finally:
            handle.remove()
        h = features.last_hidden_state[:, n - 1 :]
        gate = self.events.gate(h.float()).squeeze(-1)
        _, act = self.events(h[:, 0].float())
        text = self.base.lm_head(h[:, 1:] if write is not None else h).float()
        return gate, act, text

    @torch.no_grad()
    def step(self, prompt, prior, history, tables=None):
        gate, pred, words = self(prompt, prior, history=history)
        if gate.item() <= 0:
            return int(words[0, -1].argmax())
        if self.events.kind == "pq":
            ids = pred.argmax(-1)
            return tables[torch.arange(16, device=ids.device), ids].reshape(1, 64)
        return pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/mix"))
    p.add_argument(
        "--tokenizer",
        default=None,
        help="Path to the official tokenizer-compat subfolder",
    )
    p.add_argument("--weights", choices=["micro", "pretrained"], default="micro")
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument(
        "--validate",
        action="store_true",
        help="Score recorded validation windows with batch size one",
    )
    p.add_argument("--kind", choices=["continuous", "pq"], default="continuous")
    p.add_argument("--out", type=Path, default=Path("runs/qwen"))
    args = p.parse_args()
    if args.steps < 1:
        p.error("need at least one training step")
    torch.manual_seed(123)
    torch.set_num_threads(3)
    tok = (
        AutoTokenizer.from_pretrained(args.tokenizer)
        if args.tokenizer
        else AutoTokenizer.from_pretrained(
            NAME, revision=REV, subfolder="tokenizer-compat"
        )
    )
    f, truth, split, source = load(args.data)
    tables = torch.from_numpy(np.load(args.data / "codec.npz")["tables"]).to(
        args.device
    )
    if args.weights == "micro":
        base = micro()
    else:
        base = Qwen4MoeForConditionalGeneration.from_pretrained(
            NAME, revision=REV, dtype=torch.bfloat16, device_map={"": args.device}
        )
    net = QwenEvents(
        base,
        f["mean"],
        f["std"],
        args.kind,
        tables.size(1),
        freeze=args.weights == "pretrained",
    ).to(args.device)
    opt = torch.optim.AdamW([t for t in net.parameters() if t.requires_grad], lr=0.0003)
    task = np.load(args.data / "sft.npz")["task"]
    train = np.where(split == 0)[0]
    rng = np.random.default_rng(42)
    losses = []
    grads = {}
    start = time.perf_counter()
    for i in range(args.steps):
        k = rng.choice(train)
        b, prior = get_batch(f, [k], args.device, "full")
        prompt = prepare(tok, str(task[k]), b["rgb"][0])
        label = {"wbt": "cup", "box": "box"}[source[k]]
        words = torch.tensor(
            [
                tok.encode(label, add_special_tokens=False)
                + [tok.convert_tokens_to_ids("<|im_end|>")]
            ],
            device=args.device,
        )
        write = (
            b["continuous"]
            if args.kind == "continuous"
            else tables[torch.arange(16, device=args.device), b["ids"].long()].view(
                1, -1
            )
        )
        gate, pred, txt = net(prompt, prior, write, words)
        act = action_loss(
            pred, b["continuous" if args.kind == "continuous" else "ids"], args.kind
        )
        lm = event_loss(gate, txt, words)
        loss = act + 0.15 * lm
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 0:
            for name, module in [
                ("prior", net.prior),
                ("vision", net.base.model.visual),
                ("event", net.events.predict),
                ("write", net.events.write),
            ]:
                grads[name] = sum(
                    float(t.grad.norm())
                    for t in module.parameters()
                    if t.grad is not None
                )
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append([act.item(), lm.item()])
    train_seconds = time.perf_counter() - start
    net.eval()
    with torch.no_grad():
        _g1, p1, _ = net(prompt, prior)
        _g2, p2, _ = net(prompt, prior, write, words)
        leak = float((p1 - p2).abs().max())
        if leak > 1e-4:
            raise ValueError("teacher forcing leak")
    args.out.mkdir(parents=True, exist_ok=True)
    save = {n: t.detach().cpu() for n, t in net.named_parameters() if t.requires_grad}
    torch.save(save, args.out / (args.weights + "_" + args.kind + ".pt"))
    validation = None
    if args.validate:
        valid = np.where(split == 1)[0]
        predicted = []
        latencies = []
        accepted = []
        with torch.inference_mode():
            for k in valid:
                b, prior = get_batch(f, [k], args.device, "full")
                started = time.perf_counter()
                prompt = prepare(tok, str(task[k]), b["rgb"][0])
                gate, payload, _ = net(prompt, prior)
                z = (
                    payload
                    if args.kind == "continuous"
                    else tables[
                        torch.arange(16, device=args.device), payload.argmax(-1)
                    ].reshape(1, -1)
                )
                predicted.append(z.cpu().numpy())
                accepted.append(gate.item() > 0)
                latencies.append((time.perf_counter() - started) * 1000.0)
        refs = decode(np.concatenate(predicted), dict(np.load(args.data / "codec.npz")))
        validation = {
            "windows": len(valid),
            "gate_rate": float(np.mean(accepted)),
            "prompt_and_forward_ms_p50_p95": np.percentile(
                latencies, [50, 95]
            ).tolist(),
            "metrics": metrics(refs, truth[valid]),
        }
    print(
        json.dumps(
            {
                "weights": args.weights,
                "revision": REV,
                "kind": args.kind,
                "steps": args.steps,
                "train_seconds": train_seconds,
                "validation": validation,
                "params": sum(t.numel() for t in base.parameters()),
                "device": args.device,
                "losses": losses,
                "first_grad_norm_sums": grads,
                "teacher_vs_prefix_max": leak,
                "action_shape": list(p1.shape),
                "image_grid": prompt[2].tolist(),
                "trainable": sum(t.numel() for t in save.values()),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
