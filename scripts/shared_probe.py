"""Opt-in short experiment, only with permission from the host user.
The host must expose the gpu-stat JSON cache and procfs process accounting.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def inspect(index):
    snapshot = json.loads(subprocess.check_output(["gpu-stat", "--json"], timeout=2))
    if (
        time.time() - snapshot["timestamp_ms"] / 1000 > 5
        or snapshot["daemon_status"]["state"] != "ok"
    ):
        raise RuntimeError("stale GPU cache")
    return next(g for g in snapshot["gpus"] if g["index"] == index)


def activity(pid):
    # Includes all threads. This is a proxy for client activity, not per-process SM utilization.
    stat = Path(f"/proc/{pid}/stat").read_text().split(") ")[-1].split()
    return sum(map(int, stat[11:13]))


def supervise(index, mode, steps, report):
    if not os.access("/dev/nvidia" + str(index), os.R_OK | os.W_OK):
        raise PermissionError("GPU device access denied")
    g = inspect(index)
    servers = {
        p["pid"]: p["used_memory_mib"]
        for p in g["processes"]
        if p["process_name"].endswith("/llama-server")
    }
    if len(servers) != len(g["processes"]) or not servers:
        raise RuntimeError("unexpected neighbors")
    tick = {p: activity(p) for p in servers}
    start = time.monotonic()
    child = None
    reason = "timeout"
    peak = 0
    try:
        while time.monotonic() - start < 65:
            gpu = inspect(index)
            jobs = {p["pid"]: p["used_memory_mib"] for p in gpu["processes"]}
            if gpu["uuid"] != g["uuid"] or gpu["memory_free_mib"] < 6000:
                reason = "memory pressure"
                break
            if any(jobs.get(pid) != size for pid, size in servers.items()):
                reason = "neighbor change"
                break
            if set(jobs) - set(servers) - ({child.pid} if child else set()):
                reason = "new client"
                break
            counts = {p: activity(p) for p in servers}
            if any(counts[p] - tick[p] >= 2 for p in servers):
                reason = "service active"
                break
            tick = counts
            if child is None:
                if gpu["utilization_gpu"] != 0:
                    reason = "busy"
                    break
                if time.monotonic() - start >= 5:
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=g["uuid"],
                        OMP_NUM_THREADS="2",
                        OPENBLAS_NUM_THREADS="1",
                    )
                    cmd = [
                        sys.executable,
                        "-m",
                        "scripts.shared_probe",
                        "--worker",
                        "--mode",
                        mode,
                        "--steps",
                        str(steps),
                    ]
                    child = subprocess.Popen(cmd, env=env)
            else:
                peak = max(peak, jobs.get(child.pid, 0))
                if peak > 2048:
                    reason = "process memory limit"
                    break
                if child.poll() is not None:
                    reason = "done" if child.returncode == 0 else "worker error"
                    break
            time.sleep(0.25)
    finally:
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        report.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "device": g["name"],
                    "index": index,
                    "reason": reason,
                    "neighbors": len(servers),
                    "seconds": time.monotonic() - start,
                    "peak_cached_mib": peak,
                    "allocator_limit_mib": 1024,
                    "process_abort_mib": 2048,
                },
                indent=2,
            )
            + "\n"
        )
    if reason != "done":
        raise SystemExit(reason)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=7)
    p.add_argument("--mode", choices=["tiny", "micro"], default="tiny")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--report", type=Path, default=Path("results/sharing.json"))
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if not args.worker:
        if os.getenv("CUDA_VISIBLE_DEVICES") is not None or os.getenv("SLURM_JOB_ID"):
            raise RuntimeError("do not override scheduler")
        return supervise(args.index, args.mode, args.steps, args.report)
    import torch

    torch.cuda.set_per_process_memory_fraction(
        1024 * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    )
    sys.argv = ["training", "--steps", str(args.steps), "--device", "cuda"]
    if args.mode == "micro":
        from aoc.qwen import main as train

        sys.argv.extend(["--tokenizer", "data/qwen/tokenizer-compat"])
    else:
        from aoc.train import main as train
    train()


if __name__ == "__main__":
    main()
