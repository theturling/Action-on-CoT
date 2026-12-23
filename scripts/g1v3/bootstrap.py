"""Install and launch G1 v3 without root, Conda or a Python package index."""

import argparse
import fcntl
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

from scripts.g1v2 import fetch, wheels

PIN = fetch.CONFIG / "g1-runtime.json"
BUNDLE = "training-linux-x86_64.zip"
DRIVER_MIN = (525, 60, 13)


def driver_version(raw):
    versions = {line.strip() for line in raw.splitlines() if line.strip()}
    if len(versions) != 1:
        raise ValueError(f"Expected a single NVIDIA driver version, got {versions}")
    v = versions.pop()
    digits = v.split(".")
    if not 2 <= len(digits) <= 3 or not all(s.isdigit() for s in digits):
        raise ValueError(f"Unknown driver version {v!r}")
    parts = tuple(map(int, digits)) + (0,) * (3 - len(digits))
    if parts < DRIVER_MIN:
        raise ValueError(
            f"NVIDIA {v} is too old for CUDA 12. Upgrade to >=525.60.13 (prefer R570 or newer)."
        )
    return parts


def preflight(gpu):
    if (
        sys.platform != "linux"
        or platform.machine() != "x86_64"
        or sys.version_info < (3, 10)
    ):
        raise ValueError("Bootstrap needs Linux x86_64 with system Python >=3.10.")
    libc, version = platform.libc_ver()
    if libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 28):
        raise ValueError("The prebuilt PyTorch wheel needs glibc >=2.28.")
    for binary in ["curl", "tar"] + (["nvidia-smi"] if gpu else []):
        if not shutil.which(binary):
            raise ValueError(f"Missing {binary} on PATH.")
    if gpu:
        v = driver_version(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=20,
            )
        )
        print("NVIDIA driver", ".".join(map(str, v)), "• PyTorch 2.8.0 / CUDA 12.8")
        if v < (570, 124, 6):
            print(
                "Older driver. CUDA minor compatibility may limit PTX. Checking actual GPU kernels and NCCL."
            )


def install_base(payload, names, target, final):
    # Only the archive and wheels already verified against the pinned release enter this step.
    [archive] = [payload / n for n in names if n.endswith(".tar.gz")]
    base = [payload / n for n in names if n.endswith(".whl")]
    subprocess.run(
        ["tar", "--no-same-owner", "-xzf", archive, "-C", target], check=True
    )
    py = target / "python/bin/python3"
    bundle, rows = wheels.verified(payload / "runtime" / BUNDLE)
    # The launcher installs the full Transformers layer in its own venv.
    # Five wheels from that same lock also satisfy PyTorch's base imports.
    with bundle:
        for row in rows:
            if "3.12" in row["python"] and row["package"] in {
                "typing-extensions",
                "filelock",
                "jinja2",
                "markupsafe",
                "fsspec",
            }:
                dest = target / row["file"]
                dest.write_bytes(bundle.read(row["file"]))
                base.append(dest)
    pip = [py, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run(
        pip
        + [
            "install",
            "--no-index",
            "--no-deps",
            "--no-cache-dir",
            "--no-compile",
            *base,
        ],
        check=True,
    )
    subprocess.run(pip + ["check"], check=True)
    shutil.copyfile(payload / "runtime" / BUNDLE, target / BUNDLE)
    # Fix shebangs written by pip before publishing the staged directory.
    for entry in (target / "python" / "bin").iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        with entry.open("rb") as stream:
            prefix = stream.read(2)
        if prefix == b"#!":
            src = entry.read_bytes()
            if bytes(target) in src:
                entry.write_bytes(src.replace(bytes(target), bytes(final)))
    for wheel in target.glob("*.whl"):
        wheel.unlink()


def provision(root):
    _, rev, files = fetch.manifest(PIN)
    root.mkdir(parents=True, exist_ok=True)
    runtime = root / rev
    cache = root / ("downloads-" + rev)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not runtime.exists():
            cache.mkdir(exist_ok=True)
            present = sum(
                (cache / k).stat().st_size for k in files if (cache / k).is_file()
            )
            if shutil.disk_usage(root).free + present < 18 * 2**30:
                raise ValueError(
                    f"Allow 18 GiB for the runtime in {root} or set AOC_ENV_DIR."
                )
            fetch.install(PIN, cache, 4, dataset=True)
            with tempfile.TemporaryDirectory(dir=root, prefix=".base-") as work:
                install_base(cache, files, Path(work), runtime)
                Path(work).rename(runtime)
            for name in files:
                (cache / name).unlink()
    py = runtime / "python/bin/python3"
    if not py.is_file() or not fetch.matches(
        runtime / BUNDLE, wheels.SIZE, wheels.SHA256
    ):
        raise ValueError(
            f"Incomplete runtime {runtime}. Set AOC_ENV_DIR to a clean directory."
        )
    return runtime


def gpu_check_timeout():
    value = os.environ.get("AOC_GPU_CHECK_TIMEOUT", "900")
    try:
        seconds = int(value)
        if seconds > 0:
            return seconds
    except ValueError:
        pass
    raise ValueError("AOC_GPU_CHECK_TIMEOUT must be a positive integer in seconds.")


def run_gpu_check(py, timeout, *budget):
    """Bound the entire probe, including PyTorch imports and worker shutdown."""
    cmd = [py, "-m", "scripts.g1v3.gpu_check", *budget]
    print(f"GPU preflight starting (limit {timeout}s). Loading PyTorch...", flush=True)
    start = time.monotonic()
    # mp.spawn creates grandchildren. Isolate this probe from the shell and other jobs.
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= timeout:
                raise RuntimeError(
                    f"GPU preflight exceeded {timeout}s. Training has not started. "
                    "Check the last stage above. For slow startup, increase "
                    "AOC_GPU_CHECK_TIMEOUT and retry bash scripts/g1-auto.sh gpu-check."
                )
            try:
                code = proc.wait(timeout=min(60, timeout - elapsed))
                break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - start
                if elapsed < timeout:
                    print(
                        f"GPU preflight still running ({elapsed:.0f}s/{timeout}s)",
                        flush=True,
                    )
    except BaseException:
        # Kill the group before reaping its leader, even if only a worker is stuck.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    print(
        f"GPU preflight passed in {time.monotonic() - start:.1f}s. All workers exited.",
        flush=True,
    )


def launch(mode, extra):
    # The runtime is public. Keep inherited credentials out of all subprocesses.
    os.environ.pop("HF_TOKEN", None)
    gpu = mode in ("train", "eval", "probe", "gpu-check")
    if gpu:
        timeout = gpu_check_timeout()
    preflight(gpu)
    data = Path(os.environ.get("DATA") or "data/g1-v3").resolve()
    root = (
        Path(os.environ.get("AOC_ENV_DIR") or data.parent / ".aoc-runtime")
        .expanduser()
        .resolve()
    )
    runtime = provision(root)
    py = str(runtime / "python/bin/python3")
    os.environ.update(
        PYTHON=py,
        RUNTIME=str(runtime / "venv"),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    print("Using", py)
    if gpu:
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--limit-gib", type=float)
        parser.add_argument("--spare-gib", type=float)
        opts, _ = parser.parse_known_args(extra)
        budget = [
            f"--{k.replace('_', '-')}={v}"
            for k, v in vars(opts).items()
            if v is not None
        ]
        run_gpu_check(py, timeout, *budget)
        if mode == "gpu-check":
            return
    if mode == "env":
        subprocess.run(
            [
                py,
                "-m",
                "scripts.g1v2.wheels",
                runtime / BUNDLE,
                "--venv",
                runtime / "venv",
            ],
            check=True,
        )
        return
    # Seed the pinned shared zip once. Original launchers still verify its SHA-256.
    data.mkdir(parents=True, exist_ok=True)
    if not (data / BUNDLE).exists():
        with tempfile.TemporaryDirectory(dir=data) as tmp:
            local = Path(tmp) / BUNDLE
            shutil.copyfile(runtime / BUNDLE, local)
            try:
                os.link(local, data / BUNDLE)
            except FileExistsError:
                pass
    cmd = ["bash", "scripts/g1-v3.sh"]
    if mode == "train":
        subprocess.run(cmd + ["smoke"], check=True)
    os.execvp("bash", [*cmd, mode, *extra])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="train",
        choices=("train", "env", "prepare", "smoke", "eval", "probe", "gpu-check"),
    )
    args, extra = parser.parse_known_args()
    try:
        launch(args.mode, extra)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
        sys.exit(f"G1 setup stopped: {e}")
