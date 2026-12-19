"""One wall-clock window. Retry interrupted DDP jobs without extending the recorded deadline."""

import argparse
import fcntl
import json
import os
import signal
import subprocess as sp
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--gpus", nargs=2, type=int, required=True)
    p.add_argument("--duration", type=int, default=36000)
    p.add_argument(
        "--mode", choices=["warm", "zero", "residual", "residual_xy"], required=True
    )
    p.add_argument("--fast", type=float, required=True)
    a = p.parse_args()
    if len(set(a.gpus)) != 2 or not 1 <= a.duration <= 36000:
        raise ValueError("expected two distinct GPUs, limited to ten hours")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "pair.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    timer = out / "timer.json"
    start = time.time()

    def deadline():
        if timer.exists():
            return json.loads(timer.read_text())["until"]
        return start + 600

    def log(*args):
        print(time.strftime("%Y-%m-%d %H:%M:%S %z"), *args, flush=True)

    stopped = out / "STOP"
    prog = None

    def finish(*_):
        if prog is not None and prog.poll() is None:
            os.killpg(prog.pid, signal.SIGTERM)
            try:
                prog.wait(timeout=30)
            except sp.TimeoutExpired:
                os.killpg(prog.pid, signal.SIGKILL)
                prog.wait()

    def on_stop(*_):
        finish()
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        "-m",
        "scripts.train_pair",
        "--out",
        str(out),
        "--mode",
        a.mode,
        "--fast",
        str(a.fast),
        "--duration",
        str(a.duration),
        "--batch",
        "2",
        "--limit",
        "15.5",
        "--spare",
        "6",
        "--pin",
        "--val-batches",
        "6",
        "--val-every",
        "100",
    ]
    attempts = 0
    while not (out / "completed.json").exists() and not stopped.exists():
        if time.time() >= deadline() or attempts >= 5:
            break
        rows = sp.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=20,
        )
        gpus = {
            int(ix): (uid.strip(), int(free))
            for ix, uid, free in (r.split(",") for r in rows.splitlines())
        }
        ids = ",".join(gpus[g][0] for g in a.gpus)
        if min(gpus[g][1] for g in a.gpus) < 22016:
            log("waiting for shared headroom on", a.gpus)
            time.sleep(30)
            continue
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=ids,
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_PROGRESS_BARS="1",
            TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        attempts += 1
        extra = ["--resume"] if (out / "run.json").exists() else []
        log("launch", attempts, a.gpus, ids, cmd + extra)
        with (out / "worker.log").open("a") as f:
            prog = sp.Popen(
                cmd + extra, stdout=f, stderr=sp.STDOUT, env=env, start_new_session=True
            )
            while prog.poll() is None:
                if stopped.exists() or time.time() > deadline() + 90:
                    finish()
                    break
                time.sleep(5)
        log("exit", prog.returncode)
        if not prog.returncode:
            break
        if time.time() < deadline():
            time.sleep(20)
    if not (out / "completed.json").exists():
        log("unfinished; inspect worker.log and checkpoint.json")
        sys.exit(1)
    log("complete", (out / "completed.json").read_text())


if __name__ == "__main__":
    main()
