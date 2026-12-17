"""Frozen-checkpoint evaluation, no teacher payloads. Has no robot I/O."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np
import torch

from .codec import decode, dequantize, metrics
from .model import Tiny
from .stream import Duplex, Queue
from .train import get_batch, load


def restore(path, fields):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = Tiny(fields["mean"], fields["std"], ckpt["kind"], ckpt["bins"])
    net.load_state_dict(ckpt["net"])
    return net.eval()


def to_reference(delta, anchor):
    """Use the measured anchor at the proposal origin. No adjustment using future states."""
    body = delta.copy()
    c, s = np.cos(anchor[5]), np.sin(anchor[5])
    body[:, 0] = c * delta[:, 0] - s * delta[:, 1]
    body[:, 1] = s * delta[:, 0] + c * delta[:, 1]
    body[:, :35] += anchor
    return body


@torch.inference_mode()
def predict(model, fields, idx, c):
    b, p = get_batch(fields, idx, "cpu", "full")
    gate, pred, _ = model(b["task"], b["rgb"], p)
    z = pred.numpy()
    if model.events.kind == "pq":
        z = dequantize(z.argmax(-1), c["tables"])
    return gate[:, 0].numpy() > 0, decode(z, c)


def replay(net, f, rows, anchor, c):
    # 30 Hz recorded data yield 5 Hz snapshots. The 50 Hz queue never receives a future image.
    stride = 10
    used = []

    def worker(sample):
        i, stall = sample
        if stall:
            time.sleep(0.10)
        gate, delta = predict(net, f, [i], c)
        return to_reference(delta[0], anchor[i]) if gate[0] else None

    live = Duplex(worker, Queue(stride=stride))

    def sense(tick):
        return rows[tick // stride], tick == 30

    def consume(tick, win):
        used.append(win is not None)
        if tick == 31:
            live.interrupt()
        if tick == 49:
            live.interrupt(stop=False)

    asyncio.run(live.run(100, sense, consume))
    if any(used[32:50]):
        raise RuntimeError("dispatch after interrupt")
    return {
        "clock_hz": 50,
        "observation_hz": 5,
        "ticks": len(used),
        "submitted": sum(used),
        "preview_padded": live.queue.padded,
        "stop_after_tick": 31,
        "restart_after_tick": 49,
        "while_stopped": sum(used[32:50]),
        "requests": live.log,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/mix"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()
    torch.set_num_threads(2)
    fields, target, split, source = load(args.data)
    x = np.load(args.data / "sft.npz")
    ep = x["ep"]
    c = dict(np.load(args.data / "codec.npz"))
    test = np.where(split == 2)[0]
    base = np.zeros_like(target[test])
    base[:, :, 35:] = fields["prior"][test, -1:, 64:].numpy()
    out = {
        "n": len(test),
        "episodes": len(np.unique(ep[test])),
        "copy": metrics(base, target[test]),
        "models": [],
    }
    for kind in ["continuous", "pq"]:
        for seed in args.seeds:
            model = restore(args.runs / f"{kind}_full_{seed}.pt", fields)
            gates, pred = zip(
                *(predict(model, fields, idx, c) for idx in np.array_split(test, 12))
            )
            y = np.concatenate(pred)
            out["models"].append(
                {
                    "kind": kind,
                    "seed": seed,
                    "gate_rate": float(np.mean(np.concatenate(gates))),
                    "metrics": metrics(y, target[test]),
                    "episodes": {
                        str(k): metrics(y[ep[test] == k], target[test][ep[test] == k])
                        for k in np.unique(ep[test])
                    },
                }
            )
            if seed == args.seeds[0] and kind == "continuous":
                out["samples"] = []
                for task in np.unique(source[test]):
                    i = test[source[test] == task][0]
                    b, prior = get_batch(fields, [i], "cpu", "full")
                    stream = list(
                        model.generate(
                            model.prefix(b["task"], b["rgb"], prior),
                            torch.from_numpy(c["tables"]),
                            limit=8,
                        )
                    )
                    out["samples"].append(
                        {
                            "source": str(task),
                            "episode": int(ep[i]),
                            "frame": int(x["frame"][i]),
                            "events": [k for k, v in stream],
                            "text": bytes(v for k, v in stream if k == "byte").decode(
                                errors="replace"
                            ),
                            "actions": [
                                {"size": len(v), "first4": v[:4].tolist()}
                                for k, v in stream
                                if k == "action"
                            ],
                        }
                    )
                rows = test[ep[test] == ep[test[0]]][:10]
                if len(rows) != 10 or not np.all(np.diff(x["frame"][rows]) == 6):
                    raise ValueError("noncontiguous stream")
                out["duplex"] = replay(model, fields, rows, x["anchor"], c)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
