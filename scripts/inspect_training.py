"""Read-only pairing and checkpoint verification on the GPU host. No CUDA allocation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def read(path):
    items = [json.loads(x) for x in (path / "metrics.jsonl").read_text().splitlines()]
    training = [r for r in items if r["event"] == "train"]
    if not training or not all(r["step"] == i + 1 for i, r in enumerate(training)):
        raise ValueError("nonconsecutive steps")
    with (path / "latest.pt").open("rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
        f.seek(0)
        ck = torch.load(f, weights_only=True, map_location="cpu")
    params = ck["params"]
    if ck["step"] > len(training) or not all(
        torch.isfinite(t).all() for t in params.values()
    ):
        raise ValueError("invalid checkpoint or save in progress")
    lora = [v for k, v in params.items() if k.startswith("base.")]
    if sum(t.numel() for t in lora) != ck["meta"]["qwen_lora"] or not any(
        k.endswith("b.weight") and v.abs().max() > 0
        for k, v in params.items()
        if k.startswith("base.")
    ):
        raise ValueError("missing LoRA updates")
    if not all(int(v["step"]) == ck["step"] for v in ck["opt"]["state"].values()):
        raise ValueError("inconsistent optimizer steps")
    audit = next(r for r in items if r["event"] == "audit")
    if audit["earliest_max_abs"] > 1e-4 or audit["later_max_abs"] <= 0:
        raise ValueError("causality test failed")
    report = {
        "observed_steps": len(training),
        "checkpoint_step": ck["step"],
        "checkpoint_sha256": digest,
        "trainable": sum(t.numel() for t in params.values()),
        "trainable_tensors": len(params),
        "optimizer_tensors_with_state": len(ck["opt"]["state"]),
        "finite": True,
        "first_gradient_norms": training[0]["gradients"],
        "lora_first_update_norm": training[0]["lora_delta"],
        "peak_mib": max(r["peak_mib"] for r in training),
        "mean_step_s": sum(r["elapsed_s"] for r in training) / len(training),
        "replay_draws": sum(r["replay"] is not None for r in training),
    }
    return (
        training,
        report,
        next(r for r in items if r["event"] == "validation"),
        ck["meta"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("treated", type=Path)
    p.add_argument("control", type=Path)
    args = p.parse_args()
    tr, a, x, m = read(args.treated)
    co, b, y, n = read(args.control)
    for k in (
        "index_hash",
        "codec_hash",
        "stats_hash",
        "layers",
        "revision",
        "rank",
        "replay_windows",
    ):
        if m[k] != n[k]:
            raise ValueError("unpaired " + k)
    if x["mean"] != y["mean"] or x["per_sequence"] != y["per_sequence"]:
        raise ValueError("initial validation is different")
    if (args.treated / "replay.json").read_bytes() != (
        args.control / "replay.json"
    ).read_bytes():
        raise ValueError("different replay records")
    paired = min(len(tr), len(co))
    for r, c in zip(tr[:paired], co[:paired], strict=True):
        if (
            any(r[k] != c[k] for k in ("step", "source", "ep", "frame", "text_at"))
            or r["replay"] != c["paired_view"]
            or c["replay"] is not None
        ):
            raise ValueError("sampling mismatch")
    print(
        json.dumps(
            {
                "replay": a,
                "clean": b,
                "paired_steps": paired,
                "initial_validation_equal": True,
                "paired_sim_draws": sum(r["replay"] is not None for r in tr[:paired]),
                "validation_before_sft": x["mean"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
