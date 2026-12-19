"""Two-rank Qwen4 Clean SFT. Frozen banks stay local. Only trainable gradients are averaged."""

import argparse
import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from aoc.grouped import action_loss, joint_forward, label_batch, metrics
from aoc.motion import Motion
from aoc.qwen_memory import FrozenExperts
from aoc.streams import Streams, sha256
from scripts.cache_motion import load
from scripts.train_duplex import gpu_budget


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()


def savejson(file, obj):
    tmp = file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)


def emit(file, obj):
    with file.open("a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")


def sync_vector(x):
    vec = torch.as_tensor(x, dtype=torch.float64, device="cuda")
    data = [torch.empty_like(vec) for _ in range(2)]
    dist.all_gather(data, vec)
    return torch.stack(data).cpu().tolist()


def timestamp():
    t = torch.tensor([time.time()], device="cuda", dtype=torch.float64)
    dist.broadcast(t, src=0)
    return float(t.item())


def digest(params):
    h = hashlib.sha256()
    for k, v in params.items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def agree(params):
    sig = digest(params)
    blob = torch.tensor(list(bytes.fromhex(sig)), dtype=torch.uint8, device="cuda")
    other = blob.clone()
    dist.broadcast(other, src=0)
    if not torch.equal(blob, other):
        raise RuntimeError("weights have diverged")
    return sig


def sync_grad(params):
    # All trainables are FP32. Never broadcast the CPU-resident BF16 MoE.
    tensors = [p.grad for p in params.values()]
    if any(g is None or g.dtype != torch.float32 for g in tensors):
        raise RuntimeError("unused or non-float adapter")
    vec = torch.cat([g.flatten() for g in tensors])
    local_norm = float(vec.norm())
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    vec.mul_(0.5)
    with torch.no_grad():
        for g, v in zip(tensors, torch.split(vec, [g.numel() for g in tensors])):
            g.copy_(v.view_as(g))
    return local_norm


def pin(net):
    # Avoid per-layer pageable transfers. Do not use if the machine lacks spare RAM.
    free = int(
        next(
            row
            for row in Path("/proc/meminfo").read_text().splitlines()
            if row.startswith("MemAvailable:")
        ).split()[1]
    )
    if free < 350 * 1024**2:
        return 0
    total = 0
    for layer in net.modules():
        if isinstance(layer, FrozenExperts):
            for p in layer.bank.parameters():
                if p.device.type == "cpu":
                    if p.requires_grad:
                        raise ValueError("expected frozen banks")
                    p.data = p.detach().pin_memory()
                    total += p.numel() * p.element_size()
    return total


def select_batch(motion, src, seed, step, rank, number, fast_rate):
    rng = np.random.default_rng([seed, step, rank])
    frac = motion.rate[src] if fast_rate < 0 else fast_rate
    flags = rng.random(number) < frac
    if frac == 0.5 and number % 2 == 0:
        flags = np.tile(np.array([0, 1]), number // 2)
        rng.shuffle(flags)
    return [motion.select(src, rng, f) for f in flags], int(rng.integers(4))


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--initial", type=Path, default=Path("runs/pilot/sft01-clean"))
    p.add_argument("--motion", type=Path, default=Path("runs/p0"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--mode", choices=("warm", "zero", "residual", "residual_xy"), required=True
    )
    p.add_argument("--fast", type=float, required=True)
    p.add_argument("--duration", type=int, default=36000)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=161)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--val-batches", type=int, default=4)
    p.add_argument("--limit", type=float, default=15.5)
    p.add_argument("--spare", type=float, default=6.0)
    p.add_argument("--pin", action="store_true")
    p.add_argument("--resume", action="store_true")
    cfg = p.parse_args()
    if (
        not (cfg.fast == -1 or 0 <= cfg.fast <= 1)
        or min(cfg.duration, cfg.batch, cfg.val_every, cfg.val_batches) < 1
    ):
        p.error("invalid setup")
    return cfg


def main():
    cfg = args()
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2:
        raise ValueError("expected exactly two ranks and GPUs")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=dt.timedelta(minutes=5))
    out = cfg.out
    out.mkdir(exist_ok=True, parents=True)
    if (out / "completed.json").exists():
        raise FileExistsError(out)
    if not cfg.resume and (out / "run.json").exists():
        raise FileExistsError("existing run")
    print(rank, "starting", torch.cuda.get_device_properties(rank).uuid, flush=True)
    torch.set_num_threads(2)
    # The current CUDA device is rank-local, including the staged CPU expert transfers.
    net, tok, a = load(cfg.initial, cfg.limit, cfg.spare, 0)
    net.train()
    if cfg.mode != "warm":
        torch.nn.init.zeros_(net.head[-1].weight)
        torch.nn.init.zeros_(net.head[-1].bias)
    pinned = pin(net) if cfg.pin else 0
    params = {k: v for k, v in net.named_parameters() if v.requires_grad}
    if sum(v.numel() for v in params.values()) != 1677761:
        raise ValueError("adapter count changed")
    opt = torch.optim.AdamW(
        [
            {
                "params": [v for k, v in params.items() if k.startswith("base.")],
                "lr": 3e-5,
            },
            {
                "params": [v for k, v in params.items() if not k.startswith("base.")],
                "lr": 1e-4,
            },
        ],
        weight_decay=0.01,
    )
    c = {
        k: torch.as_tensor(v, device="cuda")
        for k, v in np.load(a.data / "codec.npz").items()
    }
    train, val = (
        Streams(a.data, split=split, hz=5, length=4, jitter=True)
        for split in ("train", "val")
    )
    m, vm = Motion(cfg.motion, train), Motion(cfg.motion, val)
    source = ["wbt", "box"][rank]
    pairs = vm.validation(source, 98)
    # Draw the same balanced validation windows on every check, with broad episode coverage.
    order = np.random.default_rng(631).permutation(len(pairs) // 2)
    keys = pairs.reshape(-1, 2, 2)[order].reshape(-1, 2)
    if len(keys) < cfg.batch * cfg.val_batches:
        raise ValueError("too many validation windows")
    valkeys = keys[: cfg.batch * cfg.val_batches].reshape(cfg.val_batches, cfg.batch, 2)
    parent = json.loads((cfg.initial / "run.json").read_text())
    parent["args"].update(
        out=str(out),
        replay=0.0,
        matched_clean=False,
        steps=cfg.steps,
        limit_gib=cfg.limit,
        spare_gib=cfg.spare,
        resident=0,
        seed=cfg.seed,
    )
    for k in ["device_id", "replay_hash", "replay_windows", "load_s"]:
        parent.pop(k, None)
    spec = {
        "mode": cfg.mode,
        "fast": cfg.fast,
        "batch_per_rank": cfg.batch,
        "world": 2,
        "seed": cfg.seed,
        "duration": cfg.duration,
        "initial_hash": sha256(cfg.initial / "latest.pt"),
        "motion_hash": sha256(cfg.motion / "motion.npz"),
        "val_batches": cfg.val_batches,
        "val_every": cfg.val_every,
    }
    meta = {
        **parent,
        "pair": spec,
        "action_mode": cfg.mode,
        "initial_step": 160,
        "devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "pinned_per_rank": pinned,
        "training": "clean",
    }
    step = 0
    best = 1e6
    file = out / "latest.pt"
    if cfg.resume and file.exists():
        ck = torch.load(file, map_location="cpu", weights_only=True)
        if ck["meta"]["pair"] != spec:
            raise ValueError("resume arguments changed")
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(ck["params"][k])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        del ck
    first_hash = agree(params)
    print(rank, "ready", first_hash, "pinned_gib", pinned / 2**30, flush=True)
    if rank == 0 and not (out / "run.json").exists():
        savejson(out / "run.json", meta)
    dist.barrier()

    def checkpoint(promote=False, archive=False):
        sig = agree(params)
        if rank == 0:
            tmp = out / "latest.tmp"
            torch.save(
                {
                    "params": {k: t.detach().cpu() for k, t in params.items()},
                    "meta": meta,
                    "opt": opt.state_dict(),
                    "step": step,
                    "best": best,
                    "hash": sig,
                },
                tmp,
            )
            tmp.replace(file)
            for path, yes in [
                (out / "best.pt", promote),
                (out / f"step-{step:06}.pt", archive),
            ]:
                if yes:
                    temp = path.with_suffix(".link")
                    temp.unlink(missing_ok=True)
                    os.link(file, temp)
                    temp.replace(path)
            savejson(
                out / "checkpoint.json",
                {
                    "step": step,
                    "identical_on_both": True,
                    "hash": sig,
                    "sha256": sha256(file),
                    "utc": utc(time.time()),
                },
            )
        dist.barrier()
        return sig

    @torch.no_grad()
    def validate():
        net.eval()
        ys = []
        pred = []
        gates = []
        for rows in valkeys:
            gpu_budget(a)
            xs = [val.sequence(*key) for key in rows]
            labels = label_batch(val, vm, rows, "cuda")
            z, gate, _, _ = joint_forward(net, tok, xs, "cuda", c, cfg.mode, None)
            pred.append(z)
            ys.append(labels)
            gates.append(gate)
        y = {k: torch.cat([v[k] for v in ys]) for k in ys[0]}
        score = metrics(torch.cat(pred), y, c)
        emit(
            out / f"rank{rank}.jsonl",
            {
                "event": "val",
                "step": step,
                "task": source,
                "keys": valkeys.tolist(),
                "scores": score,
                "gate": float((torch.cat(gates) > 0).float().mean()),
            },
        )
        v = sync_vector(
            [
                score["all"]["joint"],
                score["all"]["xy_error"],
                score["all"]["hold"],
                score["output_sd"],
            ]
        )
        if rank == 0:
            emit(
                out / "metrics.jsonl",
                {
                    "event": "validation",
                    "step": step,
                    "utc": utc(time.time()),
                    "rank_metrics": v,
                    "joint": np.mean(v, axis=0)[0],
                    "xy": np.mean(v, axis=0)[1],
                },
            )
        net.train()
        return float(np.mean(v, axis=0)[0])

    # A shared immutable wall-clock deadline survives a worker or shell restart.
    if rank == 0 and not (out / "timer.json").exists():
        t = time.time()
        savejson(
            out / "timer.json",
            {
                "start": t,
                "until": t + cfg.duration,
                "start_utc": utc(t),
                "until_utc": utc(t + cfg.duration),
            },
        )
    dist.barrier()
    timer = json.loads((out / "timer.json").read_text())
    if step == 0:
        best = validate()
        checkpoint(promote=True)
    while True:
        now = timestamp()
        if now >= timer["until"] or (cfg.steps and step >= cfg.steps):
            break
        gpu_budget(a)
        src = ["wbt", "box"][(step + rank) % 2]
        keys, text_at = select_batch(m, src, cfg.seed, step, rank, cfg.batch, cfg.fast)
        xs = [train.sequence(*r) for r in keys]
        y = label_batch(train, m, keys, "cuda")
        opt.zero_grad(set_to_none=True)
        z, gate, event, lm = joint_forward(net, tok, xs, "cuda", c, cfg.mode, text_at)
        action, terms = action_loss(z, y["z"], c, cfg.mode)
        loss = action + 0.05 * event + 0.05 * lm
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        raw = sync_grad(params)
        grad = float(
            torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
        )
        opt.step()
        step += 1
        score = metrics(z.detach(), y, c)
        torch.cuda.synchronize()
        per = [
            float(loss.detach()),
            score["all"]["joint"],
            score["all"]["xy_error"],
            raw,
            torch.cuda.max_memory_allocated() / 2**20,
            torch.cuda.mem_get_info()[0] / 2**20,
        ]
        allr = sync_vector(per)
        line = {"step": step, "utc": utc(time.time()), "sec": time.time() - now}
        emit(
            out / f"rank{rank}.jsonl",
            dict(
                **line,
                event="train",
                keys=keys,
                task=src,
                text_at=text_at,
                loss=per[0],
                grad_before_sync=raw,
                grad_after_sync=grad,
                metrics=score,
                fast=int(y["fast"].sum()),
                gate=float((gate > 0).float().mean()),
                event_loss=float(event.detach()),
                lm=float(lm.detach()),
                **{k: float(v.detach()) for k, v in terms.items()},
            ),
        )
        if rank == 0:
            summary = dict(
                **line,
                event="train",
                loss=float(np.mean(allr, axis=0)[0]),
                rank_metrics=allr,
                seconds_left=timer["until"] - time.time(),
            )
            emit(out / "metrics.jsonl", summary)
            if step <= 3 or step % 10 == 0:
                print("UPDATE", json.dumps(summary), flush=True)
        if step % cfg.val_every == 0 and timestamp() < timer["until"] - 120:
            score = validate()
            improved = score < best
            best = min(best, score)
            checkpoint(improved, step % (cfg.val_every * 5) == 0)
        elif step <= 2 or step % 5 == 0:
            checkpoint()
    sig = checkpoint(archive=True)
    if rank == 0:
        savejson(
            out / "completed.json",
            {
                "step": step,
                "best": best,
                "sha256": sha256(file),
                "hash": sig,
                "utc": utc(time.time()),
                "elapsed": time.time() - timer["start"],
                "reason": "step limit"
                if cfg.steps and step >= cfg.steps
                else "deadline",
            },
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
