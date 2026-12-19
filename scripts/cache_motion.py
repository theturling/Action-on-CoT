"""Probe the real Clean-160 Qwen4 feature/target pairs without training on validation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from aoc.duplex import Duplex
from aoc.grouped import features
from aoc.motion import Motion
from aoc.qwen_memory import adapt, stage
from aoc.streams import Streams, sha256
from scripts.train_duplex import gpu_budget, model


def load(initial, limit, spare, resident, dev="cuda"):
    ck = torch.load(initial / "latest.pt", map_location="cpu", weights_only=True)
    meta = ck["meta"]
    if (
        ck["step"] != 160
        or sha256(initial / "latest.pt")
        != json.loads((initial / "completed.json").read_text())["sha256"]
    ):
        raise ValueError("unexpected parent")
    a = argparse.Namespace(**meta["args"])
    a.limit_gib = limit
    a.spare_gib = spare
    a.resident = resident
    a.data, a.weights = Path(a.data), Path(a.weights)
    a.device = dev
    gpu_budget(a, True)
    for key, f in [
        ("index_hash", "index.jsonl"),
        ("codec_hash", "codec.npz"),
        ("stats_hash", "stats.npz"),
    ]:
        if sha256(a.data / f) != meta[key]:
            raise ValueError("mismatched data")
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    base = model(a)
    stage(base, dev, resident)
    if list(adapt(base, a.rank, a.blocks)) != meta["layers"]:
        raise ValueError("layer mismatch")
    net = Duplex(base, dict(np.load(a.data / "stats.npz")), dev).eval()
    with torch.no_grad():
        if {k for k, v in net.named_parameters() if v.requires_grad} != set(
            ck["params"]
        ):
            raise ValueError("parameter mismatch")
        for k, v in net.named_parameters():
            if v.requires_grad:
                v.copy_(ck["params"][k])
    print("loaded", sha256(initial / "latest.pt"), flush=True)
    return net, tok, a


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", choices=["wbt", "box"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("runs/p0"))
    p.add_argument("--initial", type=Path, default=Path("runs/pilot/sft01-clean"))
    args = p.parse_args()
    net, tok, a = load(args.initial, 14, 6, 0)
    for split in ["train", "val"]:
        st = Streams(a.data, split=split, hz=5, length=4, jitter=True)
        m = Motion(args.out, st)
        src = args.src
        keys = m.pool(src, 160, 97) if split == "train" else m.validation(src, 98)
        for i in range(0, len(keys), args.batch):
            path = args.out / f"{src}-{split}-{i:03}.npz"
            if path.exists():
                continue
            gpu_budget(a)
            t = time.monotonic()
            rows = keys[i : i + args.batch]
            xs = [st.sequence(*key) for key in rows]
            h, _, _ = features(net, tok, xs, a.device)
            tasks = [m.labels(st, *key) for key in rows]
            data = {k: np.stack([row[k] for row in tasks]) for k in tasks[0]}
            data.update(
                h=h.cpu().numpy(),
                keys=rows,
                pred=net.head(h).cpu().numpy(),
                rate=m.rate[src],
            )
            if not all(np.isfinite(x).all() for x in data.values()):
                raise ValueError("nonfinite")
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(path)
            print(
                split,
                i,
                len(keys),
                round(time.monotonic() - t, 2),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
    print("done", flush=True)


if __name__ == "__main__":
    main()
