"""Inspect one stable paired checkpoint and the two independent rank logs on CPU."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import torch


def inspect(out):
    checkpoint = out / "latest.pt"
    for _ in range(4):
        record = json.loads((out / "checkpoint.json").read_text())
        data = checkpoint.read_bytes()
        if hashlib.sha256(data).hexdigest() == record["sha256"]:
            break
    else:
        raise ValueError("no consistent checkpoint snapshot")
    ck = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    step = ck["step"]
    params = ck["params"]
    sig = hashlib.sha256()
    for k, v in params.items():
        if not torch.isfinite(v).all():
            raise ValueError(k)
        sig.update(k.encode())
        sig.update(v.contiguous().numpy().tobytes())
    if (
        not record["identical_on_both"]
        or not sig.hexdigest() == ck["hash"] == record["hash"]
        or record["step"] != step
    ):
        raise ValueError("rank or parameter integrity mismatch")
    if step < 1 or len(ck["opt"]["state"]) != len(params):
        raise ValueError("first optimizer update not verified")
    if any(int(s["step"]) != step for s in ck["opt"]["state"].values()):
        raise ValueError("optimizer count")

    def events(name):
        lines = (out / name).read_text().splitlines(keepends=True)
        return [json.loads(line) for line in lines if line.endswith("\n")]

    ranks = [events(f"rank{i}.jsonl") for i in range(2)]
    last = [
        next(x for x in reversed(rows) if x["event"] == "train" and x["step"] == step)
        for rows in ranks
    ]
    if last[0]["task"] == last[1]["task"] or last[0]["keys"] == last[1]["keys"]:
        raise ValueError("non-distinct batches")
    if not math.isclose(*[r["grad_after_sync"] for r in last], rel_tol=1e-5):
        raise ValueError("gradient discrepancy")
    metrics = events("metrics.jsonl")
    recent = [x for x in metrics if x["event"] == "train"][-10:]
    if not all(math.isfinite(x["loss"]) for x in recent):
        raise ValueError("nonfinite")
    done = out / "completed.json"
    return {
        "timer": json.loads((out / "timer.json").read_text()),
        "checkpoint": record,
        "optimizer_states": len(ck["opt"]["state"]),
        "models": ck["meta"]["devices"],
        "spec": ck["meta"]["pair"],
        "policy": ck["meta"]["training"],
        "tasks": [r["task"] for r in last],
        "local_grad_norm": [r["grad_before_sync"] for r in last],
        "averaged_grad_norm": [r["grad_after_sync"] for r in last],
        "last_step": recent[-1]["step"],
        "last_loss": recent[-1]["loss"],
        "last_utc": recent[-1]["utc"],
        "average_seconds": sum(x["sec"] for x in recent) / len(recent),
        "peak_mib": [row[4] for row in recent[-1]["rank_metrics"]],
        "validations": [x for x in metrics if x["event"] == "validation"][-2:],
        "finished": json.loads(done.read_text()) if done.exists() else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    print(json.dumps(inspect(p.parse_args().path), indent=2, allow_nan=False))
