"""Cache first-event predictions from frozen micro weights for MM replay on a different host."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .codec import decode, metrics
from .qwen import NAME, REV, QwenEvents, micro, prepare
from .train import get_batch, load


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/mix"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("runs/qwen_1200/micro_continuous.pt")
    )
    p.add_argument("--tokenizer")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/micro_test.npz"))
    args = p.parse_args()
    torch.manual_seed(123)
    torch.set_num_threads(2)
    tok = (
        AutoTokenizer.from_pretrained(args.tokenizer)
        if args.tokenizer
        else AutoTokenizer.from_pretrained(
            NAME, revision=REV, subfolder="tokenizer-compat"
        )
    )
    f, target, split, _ = load(args.data)
    x = np.load(args.data / "sft.npz")
    rows = np.where(split == 2)[0]
    c = dict(np.load(args.data / "codec.npz"))
    net = QwenEvents(micro(), f["mean"], f["std"], freeze=False)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if set(saved) != set(dict(net.named_parameters())):
        raise ValueError("incomplete or incompatible micro checkpoint")
    net.load_state_dict(saved, strict=False)
    net.to(args.device).eval()
    tasks = x["task"]
    actions = []
    gate = []
    for i in rows:
        b, prior = get_batch(f, [i], args.device, "full")
        prompt = prepare(tok, str(tasks[i]), b["rgb"][0])
        g, z, _ = net(prompt, prior)
        actions.append(z[0].cpu().numpy())
        gate.append(g.item() > 0)
    delta = decode(np.asarray(actions), c)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        ep=x["ep"][rows],
        frame=x["frame"][rows],
        rows=rows,
        gate=gate,
        delta=delta,
    )
    print(
        json.dumps(
            {
                "model": "micro_continuous",
                "checkpoint": str(args.checkpoint.name),
                "windows": len(rows),
                "gate_rate": float(np.mean(gate)),
                "metrics": metrics(delta, target[rows]),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
