"""Full gradient sanity check on 16 training sequences, with no validation/test adaptation."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from aoc.grouped import features, label_batch, loss_terms, metrics
from aoc.motion import Motion
from aoc.streams import Streams
from scripts.cache_motion import load
from scripts.train_duplex import gpu_budget, grad_norm


def main():
    out = Path("runs/p0")
    net, tok, a = load(Path("runs/pilot/sft01-clean"), 24, 7, 0)
    c = {
        k: torch.as_tensor(v, device=a.device)
        for k, v in np.load(a.data / "codec.npz").items()
    }
    st = Streams(a.data, split="train", hz=5, length=4, jitter=True)
    m = Motion(out, st)
    batches = []
    for src in ["wbt", "box"]:
        keys = m.pool(src, 160, 97)[:8]
        print(src, keys.tolist(), flush=True)
        for subset in np.split(keys, 2):
            batches.append(
                (
                    [st.sequence(*key) for key in subset],
                    label_batch(st, m, subset, a.device),
                )
            )
    params = {k: v for k, v in net.named_parameters() if v.requires_grad}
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
    log = out / "overfit.jsonl"
    with log.open("x") as f:
        for step in range(20):
            t = time.monotonic()
            train = step < 16
            gpu_budget(a)
            net.train(train)
            x, y = batches[step % 4]
            opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                h, _, _ = features(net, tok, x, a.device)
                z = net.head(h)
                latent, pose = loss_terms(z, y["z"], c)
                loss = (
                    latent
                    + 0.5 * pose
                    + 0.05 * torch.nn.functional.softplus(-net.gate(h)).mean()
                )
                if train:
                    loss.backward()
            stat = {
                "step": step,
                "epoch": step // 4,
                "task": ["wbt", "box"][(step % 4) // 2],
                "sub": step % 4,
                "train": train,
                "loss": float(loss.detach()),
                "metrics": metrics(z.detach(), y, c),
            }
            if train:
                if step < 4:
                    stat["grads"] = {
                        g: grad_norm([v for k, v in params.items() if k.startswith(g)])
                        for g in ("base.", "prior.", "head.", "gate.")
                    }
                stat["gradient"] = float(
                    torch.nn.utils.clip_grad_norm_(
                        list(params.values()), 1.0, error_if_nonfinite=True
                    )
                )
                opt.step()
            stat["seconds"] = time.monotonic() - t
            stat["peak"] = torch.cuda.max_memory_allocated() / 2**20
            f.write(json.dumps(stat, allow_nan=False) + "\n")
            f.flush()
            print(
                step,
                round(stat["metrics"]["all"]["joint"], 4),
                round(stat["seconds"], 2),
                round(stat["peak"]),
                flush=True,
            )
    print("done")


if __name__ == "__main__":
    main()
