"""Matched one-event policies. Only the training grid changes, never control rate."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from aoc.latent import EXEC, KEY
from aoc.model import Tiny, action_loss, event_loss
from aoc.streams import Streams, histories, unproject
from aoc.train import get_batch, words


def load(root):
    arrays = []
    for part in ("train", "val"):
        stream = Streams(root, split=part, length=1)
        for r in stream.rows:
            a = stream.load(r["episode"])
            x, m, e, l = histories(a["body"], a["frame"])
            n = len(x)
            label = {"wbt": "cup", "box": "box"}[r["source"]]
            arrays.append(
                {
                    "prior": x,
                    "valid": m,
                    "estimated": e,
                    "lag": l,
                    "rgb": np.asarray(a["rgb"]),
                    "z": a["z"],
                    "frame": a["frame"],
                    "ep": np.full(n, r["episode"]),
                    "val": np.full(n, part == "val"),
                    "task": np.tile(words(r["task"]), (n, 1)),
                    "labels": np.tile(list(label.encode()) + [256], (n, 1)),
                }
            )
    return {
        k: torch.from_numpy(np.concatenate([a[k] for a in arrays])) for k in arrays[0]
    }


def scores(pred, true, ep, frm, c):
    delta = unproject(pred, c) - unproject(true, c)
    rmse = lambda x: float(np.sqrt((x**2).mean()))
    return {
        key: {
            "events": int(t.sum()),
            "q_rmse_rad": rmse(delta[t, :, 6:]),
            "q_at_400ms_rad": rmse(delta[t, KEY.tolist().index(EXEC - 1), 6:]),
            "xy_rmse_m": rmse(delta[t, :, :2]),
            "yaw_rmse_rad": rmse(delta[t, :, 5]),
            "z_mae": float(abs(pred[t] - true[t]).mean()),
            "per_episode_q_rmse": {
                str(epi): rmse(delta[t & (ep == epi), :, 6:])
                for epi in np.unique(ep[t])
            },
        }
        for key, t in [("all", frm > 0), ("base", frm % 6 == 0), ("mid", frm % 6 == 3)]
    }


def trial(f, stats, c, args, seed, hz):
    dev = args.device
    torch.manual_seed(seed)
    net = Tiny(stats["mean"], stats["std"], payload=64).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    train = np.flatnonzero((~f["val"].numpy()) & (f["frame"].numpy() % (30 // hz) == 0))
    val = np.flatnonzero(f["val"].numpy())
    # Uniform quantiles pair nearby times across rates.
    order = train[
        (np.random.default_rng(seed).random((args.steps, 32)) * len(train)).astype(int)
    ]
    start = time.monotonic()
    for rows in order:
        b, p = get_batch(f, rows, dev, "full")
        g, z, l = net(b["task"], b["rgb"], p, b["z"], b["labels"])
        loss = action_loss(z, b["z"], "continuous") + 0.15 * event_loss(
            g, l, b["labels"]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    net.eval()
    with torch.no_grad():
        pred = []
        for offset in range(0, len(val), 128):
            b, p = get_batch(f, val[offset : offset + 128], dev, "full")
            pred.append(net(b["task"], b["rgb"], p)[1].cpu().numpy())
    return {
        "seed": seed,
        "hz": hz,
        "steps": args.steps,
        "train": len(train),
        "unique": len(np.unique(order)),
        "seconds": time.monotonic() - start,
        "scores": scores(
            np.concatenate(pred),
            f["z"][val].numpy(),
            f["ep"][val].numpy(),
            f["frame"][val].numpy(),
            c,
        ),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = p.parse_args()
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(0)
        if torch.cuda.mem_get_info()[0] < 5 * 2**30:
            raise RuntimeError("Insufficient free memory")
        torch.cuda.set_per_process_memory_fraction(1.5 * 2**30 / props.total_memory)
    f = load(args.data)
    if len(f["frame"]) != 14060:
        raise ValueError("Expected 40-episode pilot, train and validation only")
    stats = {
        k: torch.from_numpy(v) for k, v in np.load(args.data / "stats.npz").items()
    }
    c = dict(np.load(args.data / "codec.npz"))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    report = {
        "device": torch.cuda.get_device_name()
        if args.device == "cuda"
        else args.device,
        "runs": [],
    }
    for seed in args.seeds:
        for hz in (5, 10):
            r = trial(f, stats, c, args, seed, hz)
            print(seed, hz, r["seconds"], r["scores"]["all"]["q_rmse_rad"], flush=True)
            report["runs"].append(r)
            report["max_cuda_mib"] = (
                torch.cuda.max_memory_allocated() / 2**20
                if args.device == "cuda"
                else 0.0
            )
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
