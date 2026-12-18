"""Offline interleaved Qwen4 LoRA SFT. No command or hardware interface."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

from aoc.duplex import Duplex, objective, pack
from aoc.qwen import REV, micro
from aoc.qwen_memory import adapt, stage
from aoc.streams import Streams, sha256


def inputs():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--weights",
        type=Path,
        help="Pinned local Qwen4-35B-A3B. Omit ONLY with --micro",
    )
    p.add_argument("--tokenizer", default="data/qwen/tokenizer-compat")
    p.add_argument("--micro", action="store_true")
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--limit-gib", default=24.0, type=float)
    p.add_argument("--spare-gib", default=8.0, type=float)
    p.add_argument(
        "--resident", default=4, type=int, help="Number of resident expert banks"
    )
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--steps", default=120, type=int)
    p.add_argument("--save-every", default=10, type=int)
    p.add_argument("--val-every", default=60, type=int)
    p.add_argument("--val-per-task", default=2, type=int)
    p.add_argument("--length", type=int, default=4)
    p.add_argument("--lr", default=1e-4, type=float)
    p.add_argument("--adapter-lr", default=3e-5, type=float)
    p.add_argument("--lm", default=0.05, type=float)
    p.add_argument("--no-speech", action="store_true")
    p.add_argument(
        "--early",
        action="store_true",
        help="Ablate temporal emphasis at the four knots through 200 ms",
    )
    p.add_argument("--pose-weight", default=0.5, type=float)
    p.add_argument("--replay", default=0.0, type=float)
    p.add_argument(
        "--matched-clean",
        action="store_true",
        help="Sample identical replay keys and replace the simulated history with the aligned observation.",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--check-interval", type=int, default=1)
    a = p.parse_args()
    if bool(a.weights) == a.micro or (not a.micro and a.device != "cuda"):
        p.error("choose --weights on CUDA or --micro")
    if (
        min(
            a.steps,
            a.length,
            a.val_per_task,
            a.val_every,
            a.save_every,
            a.check_interval,
        )
        < 1
        or not 0 <= a.replay <= 1
    ):
        p.error("invalid training settings")
    if a.matched_clean and not a.replay:
        p.error("matched control needs a nonzero paired fraction")
    return a


def gpu_budget(a, initial=False):
    if a.device == "cpu":
        return
    free, total = torch.cuda.mem_get_info()
    available = free / 2**30
    if initial:
        if available < a.limit_gib + a.spare_gib:
            raise RuntimeError(f"not enough free GPU memory {available:.2f} GiB")
        torch.cuda.set_per_process_memory_fraction(a.limit_gib * 2**30 / total)
    if available < a.spare_gib:
        raise RuntimeError(f"GPU free space below shared floor {available:.2f} GiB")


def model(a):
    if a.micro:
        return micro()
    manifest = json.loads((a.weights / "verified.json").read_text())
    if (
        manifest["revision"] != REV
        or sum(n.endswith(".safetensors") for n in manifest["files"]) != 33
    ):
        raise ValueError("unverified BF16 snapshot")
    base, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        a.weights,
        dtype=torch.bfloat16,
        device_map={"": "cpu"},
        local_files_only=True,
        output_loading_info=True,
    )
    issues = {k: list(v)[:5] for k, v in info.items() if v}
    print("loading_info", issues, flush=True)
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("incomplete load")
    if any(
        not ("mtp" in k or "rotary_emb.inv_freq" in k)
        for k in info.get("unexpected_keys", [])
    ):
        raise ValueError("unexpected model weights")
    if len(base.model.language_model.layers) != 40:
        raise ValueError("wrong backbone")
    return base


def numbers(values):
    out = {k: float(v.detach()) for k, v in values.items()}
    if not all(math.isfinite(x) for x in out.values()):
        raise FloatingPointError(out)
    return out


def grad_norm(params):
    return math.sqrt(
        sum(float(t.grad.float().square().sum()) for t in params if t.grad is not None)
    )


def batch(net, tok, x, codec, a, text_at):
    p = pack(tok, x, a.device, text_at)
    out = net(p)
    z = torch.as_tensor(x["z"], device=a.device)
    loss, stats = objective(
        out, p, z, codec, a.lm, a.pose_weight, getattr(a, "early", False)
    )
    return (
        loss,
        {
            **stats,
            "loss": loss,
            "action_gate_rate": (out[1][: len(z)] > 0).float().mean(),
        },
        p,
        out,
    )


@torch.no_grad()
def validate(net, tok, stream, codec, a):
    # The validation prefix contains only task and observations (no speech, no labels).
    net.eval()
    samples = []
    for src, rows in stream.windows.items():
        for j in np.linspace(0, len(rows) - 1, a.val_per_task + 2, dtype=int)[1:-1]:
            gpu_budget(a)
            x = stream.sequence(*rows[j])
            _, stats, _p, _out = batch(net, tok, x, codec, a, None)
            flat = (
                (z := torch.as_tensor(x["z"], device=a.device)) * codec["sd"]
                + codec["mu"]
            ) * codec["spread"] @ codec["basis"].T + codec["center"]
            joint = (flat.reshape(len(z), 10, 35) * codec["scale"])[:, :, 6:]
            present = torch.as_tensor(x["prior"][0][:, -1, :29], device=a.device)
            stats["hold_rmse"] = (joint - present[:, None]).square().mean().sqrt()
            samples.append(
                dict(source=src, ep=x["ep"], frame=int(x["frame"][0]), **numbers(stats))
            )
    net.train()
    return {
        "per_sequence": samples,
        "mean": {name: float(np.mean([s[name] for s in samples])) for name in stats},
    }


@torch.no_grad()
def causal_audit(net, tok, x, codec, a):
    net.eval()
    # Overwrite later observations AND every label. The first action must be unchanged.
    y = dict(
        x, prior=tuple(t.copy() for t in x["prior"]), rgb=x["rgb"].copy(), z=x["z"] + 3
    )
    y["prior"][0][1:] = 0
    y["rgb"][1:] = 255 - y["rgb"][1:]
    p = pack(tok, x, a.device, 0)
    q = pack(tok, y, a.device, 0)
    z = net(p)[0]
    w = net(q)[0]
    first = float((z[0] - w[0]).abs().max())
    later = float((z[1:] - w[1:]).abs().max()) if len(z) > 1 else None
    if first > 1e-4 or (later is not None and later <= 0):
        raise ValueError(f"prefix check failed {first} {later}")
    net.train()
    return {"earliest_max_abs": first, "later_max_abs": later}


def main():
    a = inputs()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    gpu_budget(a, True)
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / "latest.pt"
    if not a.resume and (path.exists() or (a.out / "metrics.jsonl").exists()):
        raise FileExistsError("use a new run directory or --resume")
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    data = Streams(
        a.data, split="train", hz=5, length=a.length, sim=a.replay > 0, jitter=True
    )
    valid = Streams(a.data, split="val", hz=5, length=a.length)
    if a.replay and not data.recovery:
        raise ValueError("replay requested without valid priors")
    codec = {
        k: torch.as_tensor(v, device=a.device)
        for k, v in np.load(a.data / "codec.npz").items()
    }
    start = time.monotonic()
    print("loading", a.weights or "micro", flush=True)
    base = model(a)
    frozen = sum(t.numel() for t in base.parameters())
    gpu_budget(a, True)
    footprint = stage(base, a.device, a.resident)
    blocks = adapt(base, rank=a.rank, blocks=a.blocks)
    net = Duplex(base, dict(np.load(a.data / "stats.npz")), a.device)
    params = {k: t for k, t in net.named_parameters() if t.requires_grad}
    adapter = {k: t for k, t in params.items() if k.startswith("base.")}
    other = [t for k, t in params.items() if k not in adapter]
    opt = torch.optim.AdamW(
        [
            {"params": other, "lr": a.lr},
            {"params": list(adapter.values()), "lr": a.adapter_lr},
        ],
        weight_decay=0.01,
    )
    meta = {
        "backbone": "micro_random" if a.micro else "Qwen/Qwen4-35B-A3B",
        "revision": None if a.micro else REV,
        "base_params": frozen,
        "trainable": sum(t.numel() for t in params.values()),
        "qwen_lora": sum(t.numel() for t in adapter.values()),
        "layers": blocks,
        "rank": a.rank,
        "device": torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        "bank_bytes": footprint,
        "device_id": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "train_windows": {k: len(v) for k, v in data.windows.items()},
        "replay_windows": len(data.recovery),
        "load_s": time.monotonic() - start,
        "index_hash": sha256(a.data / "index.jsonl"),
        "codec_hash": sha256(a.data / "codec.npz"),
        "stats_hash": sha256(a.data / "stats.npz"),
        "input_embedding_rms": float(net.scale),
        "torch_version": str(torch.__version__),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
    }
    step = 0
    if (a.data / "replay.json").is_file() and a.replay:
        meta["replay_hash"] = sha256(a.data / "replay.json")
    if a.resume:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        for key in (
            "backbone",
            "revision",
            "layers",
            "rank",
            "index_hash",
            "codec_hash",
            "stats_hash",
            "replay_windows",
        ):
            if ck["meta"][key] != meta[key]:
                raise ValueError("cannot resume with changed " + key)
        for name in (
            "seed",
            "length",
            "replay",
            "lm",
            "pose_weight",
            "early",
            "no_speech",
            "matched_clean",
        ):
            if ck["meta"]["args"].get(name, False) != meta["args"][name]:
                raise ValueError("resume changed " + name)
        if ck["meta"].get("replay_hash", meta.get("replay_hash")) != meta.get(
            "replay_hash"
        ):
            raise ValueError("replay set changed")
        if set(params) != set(ck["params"]):
            raise ValueError("wrong adapter")
        with torch.no_grad():
            for k, t in params.items():
                t.copy_(ck["params"][k])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        if a.device == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        step = ck["step"]
        del ck
    (a.out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print("ready", meta, flush=True)

    def record(event, **metrics):
        payload = json.dumps(dict(step=step, event=event, **metrics), allow_nan=False)
        with (a.out / "metrics.jsonl").open("a") as f:
            f.write(payload + "\n")
        print(payload if event != "validation" else payload[-240:], flush=True)

    def save():
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "step": step,
                "meta": meta,
                "params": {k: t.detach().cpu() for k, t in params.items()},
                "opt": opt.state_dict(),
                "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if a.device == "cuda" else None,
            },
            tmp,
        )
        tmp.replace(path)

    net.train()
    if a.audit and not step:
        record(
            "audit",
            **causal_audit(net, tok, valid.sample(np.random.default_rng(32)), codec, a),
        )
    if not step:
        record("validation", **validate(net, tok, valid, codec, a))
    while step < a.steps:
        if step % a.check_interval == 0:
            gpu_budget(a)
        now = time.monotonic()
        x = data.sample(rng, a.replay, matched_clean=a.matched_clean)
        text_at = int(rng.integers(a.length))
        if a.no_speech:
            text_at = None
        opt.zero_grad(set_to_none=True)
        loss, stats, p, out = batch(net, tok, x, codec, a, text_at)
        loss.backward()
        evidence = {}
        if step == 0:
            grads = {
                "lora": grad_norm(adapter.values()),
                "prior": grad_norm(net.prior.parameters()),
                "head": grad_norm(net.head.parameters()),
                "gate": grad_norm(net.gate.parameters()),
            }
            if not all(v > 0 and math.isfinite(v) for v in grads.values()):
                raise ValueError(f"bad gradients {grads}")
            evidence["gradients"] = grads
            before = {k: v.detach().clone() for k, v in adapter.items()}
        norm = torch.nn.utils.clip_grad_norm_(
            list(params.values()), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if step == 0:
            delta = math.sqrt(
                sum(
                    float((adapter[k] - v).detach().square().sum())
                    for k, v in before.items()
                )
            )
            if not delta > 0:
                raise ValueError("no Qwen adapter update")
            evidence["lora_delta"] = delta
        step += 1
        values = numbers(stats)
        if step == 1 or step % a.save_every == 0 or step == a.steps:
            save()
        record(
            "train",
            ep=x["ep"],
            source=x["source"],
            frame=x["frame"].tolist(),
            replay=x["sim"],
            paired_view=x["paired_view"],
            text_at=text_at,
            context=p["ids"].numel(),
            grad_norm=float(norm),
            elapsed_s=time.monotonic() - now,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20
            if a.device == "cuda"
            else 0.0,
            **values,
            **evidence,
        )
        del loss, stats, p, out
        if step % a.val_every == 0 or step == a.steps:
            record("validation", **validate(net, tok, valid, codec, a))
    (a.out / "completed.json").write_text(
        json.dumps({"steps": step, "sha256": sha256(path)}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
