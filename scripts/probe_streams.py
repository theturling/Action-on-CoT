"""Matched sensor interventions on saved 40-episode micro checkpoints only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from aoc.duplex import Duplex
from aoc.latent import EXEC, interpolate
from aoc.qwen import micro
from aoc.qwen_memory import adapt, stage
from aoc.streams import Streams, unproject
from scripts.train_duplex import batch


def measured(body, t, decoded):
    """Compare to original WBT frames at +100/+200/+300/+400 ms, no PCA targets."""
    prediction = interpolate(decoded)[:, :EXEC, 6:]
    q = body[t, :29]
    dq = body[t, 29:58]
    out = {}
    for ms in (100, 200, 300, 400):
        truth = body[t + ms * 30 // 1000, :29]
        for key, x in (
            ("model", prediction[:, ms // 20 - 1]),
            ("hold", q),
            ("velocity", q + dq * (ms / 1000)),
        ):
            out[f"{key}_{ms}ms"] = float(np.sqrt(np.mean((x - truth) ** 2)))
    return out


@torch.no_grad()
def run(root, folder, tok):
    ck = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    assert ck["meta"]["backbone"] == "micro_random"
    a = argparse.Namespace(**ck["meta"]["args"])
    torch.manual_seed(a.seed)
    base = micro()
    stage(base, a.device, a.resident)
    adapt(base, rank=a.rank, blocks=a.blocks)
    net = Duplex(base, dict(np.load(root / "stats.npz")), a.device)
    for name, v in net.named_parameters():
        if v.requires_grad:
            v.copy_(ck["params"][name])
    net.eval()
    stream = Streams(root, split="val", hz=5, length=a.length)
    tasks = {r["source"]: r["task"] for r in stream.rows}
    codec = {
        k: torch.as_tensor(v, device=a.device)
        for k, v in np.load(root / "codec.npz").items()
    }
    cpu_codec = dict(np.load(root / "codec.npz"))
    rows_out = []
    for src, rows in stream.windows.items():
        for j in np.linspace(0, len(rows) - 1, a.val_per_task + 2, dtype=int)[1:-1]:
            x = stream.sequence(*rows[j])
            item = {"source": src, "ep": x["ep"], "frame": int(x["frame"][0])}
            for mode in ("full", "gray_rgb", "wrong_task", "last_only", "no_prior"):
                y = dict(x)
                if mode == "gray_rgb":
                    y["rgb"] = np.full_like(x["rgb"], 127)
                if mode == "wrong_task":
                    y["task"] = tasks["box" if src == "wbt" else "wbt"]
                if mode in ("last_only", "no_prior"):
                    y["prior"] = tuple(z.copy() for z in x["prior"])
                    y["prior"][1][:, : -1 if mode == "last_only" else None] = False
                _, stats, _, pred = batch(net, tok, y, codec, a, None)
                if mode == "full":
                    item.update(
                        measured(
                            stream.load(x["ep"])["body"],
                            x["frame"],
                            unproject(pred[0].cpu().numpy(), cpu_codec),
                        )
                    )
                item[mode] = float(stats["joint_rmse"])
            rows_out.append(item)
    saved = [
        x
        for x in map(json.loads, (folder / "metrics.jsonl").read_text().splitlines())
        if x["event"] == "validation"
    ][-1]
    np.testing.assert_allclose(
        [x["full"] for x in rows_out],
        [x["joint_rmse"] for x in saved["per_sequence"]],
        atol=2e-5,
    )
    return {"seed": a.seed, "step": ck["step"], "rows": rows_out}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(
        3 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "data/qwen/tokenizer-compat", local_files_only=True
    )
    summaries = [run(args.root, f, tokenizer) for f in args.folders]
    means = {
        k: float(np.mean([r[k] for a in summaries for r in a["rows"]]))
        for k in summaries[0]["rows"][0]
        if k not in ("source", "ep", "frame")
    }
    args.out.write_text(
        json.dumps({"means": means, "runs": summaries}, indent=2, allow_nan=False)
        + "\n"
    )
    print(means)
