"""Execute the real Bash launcher with a fake CUDA runtime and no network."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def launch(tmp_path):
    script = tmp_path / "scripts/g1-8x4090.sh"
    script.parent.mkdir()
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "scripts" / script.name, script
    )
    wrapper = script.with_name("g1-v3.sh")
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "scripts" / wrapper.name, wrapper
    )
    runtime = tmp_path / ".aoc-env/bin/python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("""#!/usr/bin/env bash
if [[ "$1" == "-" && $# == 1 ]]; then
    # Skip only the host platform/dependency check.
    exit 0
elif [[ "$1" == "-" ]]; then
    exec "$HOST_PYTHON" -S "$@"
fi
printf '%s\\n' "$@" > last-args
printf '%s\\n' "$@" "" >> calls
printf '%s' "${CUDA_VISIBLE_DEVICES-}" > last-mask
""")
    runtime.chmod(0o755)
    (tmp_path / "torch.py").write_text("""
import os
from types import SimpleNamespace
cuda = SimpleNamespace(device_count=lambda: int(os.environ["VISIBLE"]))
distributed = SimpleNamespace(is_nccl_available=lambda: os.environ["NCCL"] == "1")
""")

    def run(count, *args, mask=None, nccl=True, v3=False, **settings):
        env = {
            "PATH": os.environ["PATH"],
            "PYTHON": str(runtime),
            "HOST_PYTHON": sys.executable,
            "VISIBLE": str(count),
            "NCCL": str(int(nccl)),
            **settings,
        }
        if mask is not None:
            env["CUDA_VISIBLE_DEVICES"] = mask
        for name in ("last-args", "last-mask", "calls"):
            (tmp_path / name).write_text("")
        result = subprocess.run(
            ["bash", wrapper if v3 else script, *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        argv = (tmp_path / "last-args").read_text().splitlines()
        result.calls = [
            s.splitlines()
            for s in (tmp_path / "calls").read_text().strip().split("\n\n")
            if s
        ]
        assert (tmp_path / "last-mask").read_text() == (mask or "")
        return result, argv

    return run


@pytest.mark.parametrize(
    "count,mask",
    [(5, "0,1,3,5,7"), (6, "7,6,5,4,3,2"), (7, "0,1,2,3,4,5,6"), (8, None)],
)
def test_auto_gpu_workers(launch, count, mask):
    result, argv = launch(count, mask=mask)
    assert result.returncode == 0, result.stderr
    assert argv[:3] == ["-m", "torch.distributed.run", f"--nproc_per_node={count}"]
    assert "scripts.train_v2" in argv
    assert "--init" in argv and "--resume" not in argv and "cpu" not in argv


@pytest.mark.parametrize("mode", ["eval", "probe"])
def test_eval_can_use_fewer_gpus(launch, tmp_path, mode):
    saved_run(tmp_path, 8)
    result, argv = launch(5, mode, "--limit-gib", "20")
    assert result.returncode == 0, result.stderr
    assert "--nproc_per_node=5" in argv
    assert "runs/v2/best.pt" in argv
    assert ("scripts.g1v2.probe" if mode == "probe" else "scripts.train_v2") in argv
    assert argv[-2:] == ["--limit-gib", "20"]


def saved_run(tmp_path, count):
    run = tmp_path / "runs/v2"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    (run / "run.json").write_text(json.dumps({"world": count}))


def test_resume_checks_count(launch, tmp_path):
    saved_run(tmp_path, 6)
    result, argv = launch(6, "train")
    assert result.returncode == 0, result.stderr
    assert "--resume" in argv and "--init" not in argv
    result, argv = launch(7, "train")
    assert result.returncode != 0 and "RUN" in result.stderr
    assert "torch.distributed.run" not in argv


@pytest.mark.parametrize("mode", ["prepare", "smoke"])
def test_offline_modes_do_not_need_cuda(launch, mode):
    result, argv = launch(0, mode, nccl=False)
    assert result.returncode == 0, result.stderr
    assert "torch.distributed.run" not in argv
    assert ("--smoke" if mode == "smoke" else "--weights") in argv


@pytest.mark.parametrize("count,nccl", [(0, True), (4, True), (9, True), (6, False)])
def test_invalid_gpu_launch(launch, count, nccl):
    result, argv = launch(count, nccl=nccl)
    assert result.returncode != 0
    assert ("CUDA_VISIBLE_DEVICES" if nccl else "NCCL") in result.stderr
    assert "torch.distributed.run" not in argv
    assert not result.calls  # fail before downloading the corpus or weights


@pytest.mark.parametrize("mode", ["train", "eval", "probe", "prepare", "smoke"])
def test_custom_storage(launch, tmp_path, mode):
    data = str(tmp_path / "data disk" / "g1")
    weights = str(tmp_path / "model disk" / "Qwen")
    run = str(tmp_path / "checkpoints" / "5 GPUs")
    result, argv = launch(5, mode, DATA=data, WEIGHTS=weights, RUN=run)
    assert result.returncode == 0, result.stderr
    fetches = [c for c in result.calls if c[1] == "scripts.g1v2.fetch"]
    assert len(fetches) == (1 if mode == "smoke" else 2)
    assert (
        "--data-only" in fetches[0]
        and fetches[0][fetches[0].index("--data") + 1] == data
    )
    assert result.calls[1][2] == data + "/training-linux-x86_64.zip"
    if mode != "smoke":
        assert (
            "--weights-only" in fetches[1]
            and fetches[1][fetches[1].index("--weights") + 1] == weights
        )
    if mode != "prepare":
        assert argv[argv.index("--data") + 1] == data
    if mode in ("train", "eval", "probe"):
        assert argv[argv.index("--weights") + 1] == weights
    if mode == "train":
        assert argv[argv.index("--init") + 1] == data + "/step5000.safetensors"
        assert argv[argv.index("--out") + 1] == run
    if mode in ("eval", "probe"):
        assert run + "/best.pt" in argv and run + "-" + mode in argv
    assert not any("data/g1" in v for c in result.calls for v in c)


def test_expanded_dataset_keeps_original_source(launch, tmp_path):
    original = tmp_path / "original data"
    expanded = tmp_path / "expanded data"
    for directory in (original, expanded):
        directory.mkdir()
        (directory / "index.jsonl").touch()
    (expanded / "expansion.json").write_text(json.dumps({"data": str(original)}))
    result, argv = launch(6, DATA=str(expanded))
    assert result.returncode == 0, result.stderr
    assert str(original) in result.calls[0]
    assert argv[argv.index("--data") + 1] == str(expanded)
    assert argv[argv.index("--init") + 1] == str(original / "step5000.safetensors")
    moved = original.rename(tmp_path / "new directory")
    result, _ = launch(6, DATA=str(expanded))
    assert result.returncode and "BASE_DATA" in result.stderr and not result.calls
    result, argv = launch(6, DATA=str(expanded), BASE_DATA=str(moved))
    assert result.returncode == 0, result.stderr
    assert str(moved) in result.calls[0]
    assert str(moved / "training-linux-x86_64.zip") in result.calls[1]
    assert argv[argv.index("--data") + 1] == str(expanded)
    assert argv[argv.index("--init") + 1] == str(moved / "step5000.safetensors")


@pytest.mark.parametrize("count", range(5, 9))
def test_v3_separate_cache(launch, tmp_path, count):
    data = str(tmp_path / "my data")
    result, argv = launch(
        count, v3=True, DATA=data, WEIGHTS="w path", RUN="r path", EYE="right"
    )
    assert result.returncode == 0, result.stderr
    assert f"--nproc_per_node={count}" in argv and data in argv
    assert (
        "r path" in argv and "w path" in argv and data + "/step5000.safetensors" in argv
    )
    assert "g1-v3" in result.calls[0]
    assert any("scripts.g1v3.camera" in c and data in c for c in result.calls)
    result, argv = launch(0, "smoke", v3=True, DATA=data)
    assert result.returncode == 0 and "g1-v3-preview" in result.calls[0]
    assert "--smoke" in argv and data + "/preview" in argv
    assert not any("scripts.g1v3.camera" in c for c in result.calls)


def test_v3_will_not_overwrite_v2(launch, tmp_path):
    (tmp_path / "index.jsonl").touch()
    result, _ = launch(6, v3=True, DATA=str(tmp_path))
    assert result.returncode != 0 and not result.calls and "Preserving" in result.stderr
