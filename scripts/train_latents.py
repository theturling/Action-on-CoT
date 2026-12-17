"""Identical mini-batches per seed, one event with a parallel variable-width payload."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from aoc.model import Tiny, action_loss, event_loss
from aoc.train import get_batch, load
from scripts.fit_latents import KINDS, Codec


def train(fields, split, rows, codec, args, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = args.device
    idx = np.flatnonzero(np.isin(rows, codec.rows))
    match = np.searchsorted(codec.rows, rows[idx])
    if not np.array_equal(codec.rows[match], rows[idx]):
        raise ValueError("invalid window join")
    values = torch.zeros(len(rows), codec.z.shape[1])
    values[idx] = torch.from_numpy(codec.z[match])
    fields["write"] = values
    model = Tiny(fields["mean"], fields["std"], payload=values.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008)
    training = idx[split[idx] == 0]
    evals = idx[split[idx] > 0]
    start = time.perf_counter()
    losses = []
    for _ in range(args.steps):
        batch, p = get_batch(fields, rng.choice(training, args.batch), device, "full")
        gate, z, txt = model(
            batch["task"], batch["rgb"], p, batch["write"], batch["labels"]
        )
        reg = action_loss(z, batch["write"], "continuous")
        event = event_loss(gate, txt, batch["labels"])
        loss = reg + 0.15 * event
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(reg.detach())
    reg = torch.stack(losses).cpu().numpy()
    seconds = time.perf_counter() - start
    model.eval()
    pred, gates = [], []
    with torch.inference_mode():
        for i in range(0, len(evals), args.batch):
            batch, p = get_batch(fields, evals[i : i + args.batch], device, "full")
            gate, z, _ = model(batch["task"], batch["rgb"], p)
            pred.append(z.cpu().numpy())
            gates.append(gate[:, 0].cpu().numpy() > 0)
    z = np.concatenate(pred)
    g = np.concatenate(gates)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite predictions")
    base = f"{codec.kind}_{seed}"
    torch.save(
        {"kind": codec.kind, "width": values.shape[1], "net": model.state_dict()},
        args.path / (base + ".pt"),
    )
    np.savez(args.path / (base + ".npz"), rows=rows[evals], gate=g, z=z)
    info = {
        "kind": codec.kind,
        "seed": seed,
        "torch": torch.__version__,
        "device": device,
        "width": values.shape[1],
        "params": sum(p.numel() for p in model.parameters()),
        "n_train": len(training),
        "n_val": int((split[evals] == 1).sum()),
        "n_test": int((split[evals] == 2).sum()),
        "steps": args.steps,
        "batch": args.batch,
        "train_s": seconds,
        "first20": float(reg[:20].mean()),
        "last20": float(reg[-20:].mean()),
        "val_gate": float(g[split[evals] == 1].mean()),
        "test_gate": float(g[split[evals] == 2].mean()),
    }
    (args.results / (base + ".json")).write_text(json.dumps(info, indent=2) + "\n")
    print(base, round(seconds, 2), info["test_gate"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, default=Path("runs/latent"))
    p.add_argument("--data", type=Path, default=Path("data/mix"))
    p.add_argument("--results", type=Path, default=Path("results/latent/train"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    args.results.mkdir(exist_ok=True, parents=True)
    f, _, split, _ = load(args.data)
    rows = np.load(args.data / "sft.npz")["rows"]
    for kind in args.kinds:
        codec = Codec(args.path, kind)
        for seed in args.seeds:
            train(f, split, rows, codec, args, seed)


if __name__ == "__main__":
    main()
