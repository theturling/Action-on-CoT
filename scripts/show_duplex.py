"""One recorded validation segment, no teacher forcing and no robot interface."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from aoc.duplex import Duplex
from aoc.latent import EXEC, interpolate
from aoc.qwen_memory import adapt, stage
from aoc.streams import Streams, sha256, unproject
from scripts.train_duplex import batch, gpu_budget, model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit-gib", type=float, default=12)
    q = p.parse_args()
    ck = torch.load(q.checkpoint, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    a = argparse.Namespace(**meta["args"])
    a.limit_gib = q.limit_gib
    a.spare_gib = 6.0
    a.resident = 0
    a.data = Path(a.data)
    if a.weights:
        a.weights = Path(a.weights)
    gpu_budget(a, True)
    if (
        sha256(a.data / "index.jsonl") != meta["index_hash"]
        or sha256(a.data / "codec.npz") != meta["codec_hash"]
    ):
        raise ValueError("different data")
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    stream = Streams(a.data, split="val", hz=5, length=a.length)
    rows = stream.windows["wbt"]
    j = np.linspace(0, len(rows) - 1, a.val_per_task + 2, dtype=int)[1]
    x = stream.sequence(*rows[j])
    base = model(a)
    stage(base, a.device, 0)
    adapt(base, a.rank, a.blocks)
    net = Duplex(base, dict(np.load(a.data / "stats.npz")), a.device).eval()
    with torch.no_grad():
        for k, v in net.named_parameters():
            if v.requires_grad:
                v.copy_(ck["params"][k])
        co = dict(np.load(a.data / "codec.npz"))
        codec = {k: torch.as_tensor(v, device=a.device) for k, v in co.items()}
        net.action_mode = meta.get("action_mode", "warm")
        net.action_codec = codec
        _, stats, prompt, (z, gate, _) = batch(net, tok, x, codec, a, None)
        ref = interpolate(unproject(z.cpu().numpy(), co))
        sample = stream.load(x["ep"])
        # Output solely for inspection. All frames are from the same validation episode.
        q.out.mkdir(exist_ok=True, parents=True)
        inputs = x["rgb"]
        Image.fromarray(np.concatenate(inputs, axis=1)).save(q.out / "ego.png")
        t = x["frame"][0]
        offsets = np.arange(13)
        np.savez(
            q.out / "comparison.npz",
            pred=ref[:, :, 6:],
            actual=sample["body"][t + offsets, :29],
            frames=x["frame"],
        )
        report = {
            "step": ck["step"],
            "checkpoint_sha256": sha256(q.checkpoint),
            "task": x["task"],
            "source": x["source"],
            "ep": x["ep"],
            "frames": x["frame"].tolist(),
            "observed_tokens": prompt["ids"].shape[1],
            "teacher_words": len(prompt["speech"]),
            "gate": gate.sigmoid().cpu().tolist(),
            "action_head": z.cpu().tolist(),
            "knots": 10,
            "execution_ticks": EXEC,
            "total_reference_ticks": len(ref[0]),
            "rmse_all_knots_rad": float(stats["joint_rmse"]),
            "first_400ms_rmse_rad": float(
                np.sqrt(
                    np.mean((ref[0, EXEC - 1, 6:] - sample["body"][t + 12, :29]) ** 2)
                )
            ),
        }
        (q.out / "example.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print({k: v for k, v in report.items() if k != "action_head"}, flush=True)


if __name__ == "__main__":
    main()
