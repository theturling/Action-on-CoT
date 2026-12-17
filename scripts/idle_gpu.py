"""Choose only a repeatedly idle device. If unavailable, explicitly fall back or exit."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def query(kind, fields):
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-" + kind + "=" + fields,
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return [list(map(str.strip, row)) for row in csv.reader(out.splitlines()) if row]


def sample():
    if shutil.which("gpu-stat"):
        cache = json.loads(subprocess.check_output(["gpu-stat", "--json"], timeout=3))
        if (
            time.time() - cache["timestamp_ms"] / 1000 > 5
            or cache["daemon_status"]["state"] != "ok"
        ):
            raise RuntimeError("stale host GPU cache")
        return {
            str(g["index"]): {
                "used_mib": g["memory_used_mib"],
                "util": g["utilization_gpu"],
                "has_process": bool(g["processes"]),
                "accessible": os.access(
                    "/dev/nvidia" + str(g["index"]), os.R_OK | os.W_OK
                ),
            }
            for g in cache["gpus"]
        }
    gpus = query("gpu", "index,uuid,memory.used,utilization.gpu")
    jobs = query("compute-apps", "gpu_uuid,pid")
    active = {uuid for uuid, _ in jobs}
    return {
        idx: {
            "used_mib": int(used),
            "util": int(util),
            "has_process": uuid in active,
            "accessible": os.access("/dev/nvidia" + idx, os.R_OK | os.W_OK),
        }
        for idx, uuid, used, util in gpus
    }


def idle(samples):
    return sorted(
        k
        for k in samples[0]
        if all(
            k in s
            and s[k].get("accessible", True)
            and not s[k]["has_process"]
            and s[k]["used_mib"] < 512
            and s[k]["util"] <= 3
            for s in samples
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--cpu-fallback", action="store_true")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("args", nargs=argparse.REMAINDER)
    opts = p.parse_args()
    if "CUDA_VISIBLE_DEVICES" in os.environ or "SLURM_JOB_ID" in os.environ:
        raise RuntimeError("Use the scheduler allocation directly.")
    records = []
    for i in range(opts.attempts):
        samples = []
        for j in range(3):
            if j:
                time.sleep(3)
            samples.append(sample())
        free = idle(samples)
        records.append({"unix": time.time(), "free": free, "samples": samples})
        opts.log.write_text(json.dumps(records, indent=2) + "\n")
        if free:
            break
        if i + 1 < opts.attempts:
            time.sleep(15)
    if not free and not opts.cpu_fallback:
        sys.exit(75)
    gpu = free[0] if free else ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.nice(10)
    device = "cuda" if gpu else "cpu"
    train = opts.args[1:] if opts.args[:1] == ["--"] else opts.args
    os.execv(
        sys.executable, [sys.executable, "-m", "aoc.train", *train, "--device", device]
    )


if __name__ == "__main__":
    main()
