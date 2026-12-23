"""Offline coverage for the host Python bootstrap and anonymous Hub downloads."""

import hashlib
import io
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from scripts.g1v2 import fetch
from scripts.g1v3 import bootstrap as boot


@pytest.mark.parametrize(
    "raw", ["", "not found", "525.59.9", "525.60.12", "535.1\n570.2"]
)
def test_driver_rejected(raw):
    with pytest.raises(ValueError):
        boot.driver_version(raw)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("525.60.13", (525, 60, 13)),
        ("535.104.05\n" * 8, (535, 104, 5)),
        ("580.42", (580, 42, 0)),
    ],
)
def test_driver_accepted(raw, expected):
    assert boot.driver_version(raw) == expected


def test_driver_failure_before_install(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(boot.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(boot.platform, "libc_ver", lambda: ("glibc", "2.35"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(boot.shutil, "which", lambda name: name)
    monkeypatch.setattr(boot.subprocess, "check_output", lambda *a, **kw: "520.1")
    monkeypatch.setattr(
        boot, "provision", lambda *_: pytest.fail("downloaded before driver check")
    )
    with pytest.raises(ValueError, match="too old"):
        boot.launch("train", [])


def test_private_hub_redirect(monkeypatch, tmp_path):
    headers, calls = [], []
    responses = iter(
        [
            b"HTTP/2 302\r\nLocation: https://cas-bridge.xethub.hf.co/object\r\n\r\n",
            b"HTTP/2 200\r\n\r\n123",
        ]
    )

    def fake(cmd, **kwargs):
        calls.append(cmd)
        return nullcontext(
            SimpleNamespace(
                stdin=SimpleNamespace(write=headers.append, close=lambda: None),
                stdout=io.BytesIO(next(responses)),
                wait=lambda: 0,
                poll=lambda: 0,
            )
        )

    monkeypatch.setattr(fetch.subprocess, "Popen", fake)
    fetch.fetch(
        tmp_path,
        "https://huggingface.co/",
        "wheel",
        3,
        hashlib.sha256(b"123").hexdigest(),
        False,
        token="hf_example",
    )
    assert headers == [b"Authorization: Bearer hf_example\n"]
    assert "--header" in calls[0] and "--header" not in calls[1]
    assert "hf_example" not in repr(calls)
    assert (tmp_path / "wheel").read_bytes() == b"123"


def test_reject_header_injection(tmp_path):
    with pytest.raises(ValueError, match="token format"):
        fetch.transfer(
            "https://huggingface.co/payload", tmp_path / "tmp", 1, token="bad\nheader"
        )


@pytest.mark.parametrize("logged_in", [False, True])
def test_anonymous_runtime_and_cache_reuse(monkeypatch, tmp_path, logged_in):
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    if logged_in:
        monkeypatch.setenv("HF_TOKEN", "hf_example")
        # Decoding this file would fail if the installer tried to load credentials.
        (tmp_path / "token").write_bytes(b"\xff")
    rev = "a" * 40
    archive = "runtime/interpreter.tar.gz"
    digest = hashlib.sha256(b"123").hexdigest()
    monkeypatch.setattr(
        fetch, "manifest", lambda _: ("turling/a", rev, {archive: [3, digest]})
    )
    monkeypatch.setattr(
        boot.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * 2**30)
    )
    monkeypatch.setattr(boot.wheels, "SIZE", 3)
    monkeypatch.setattr(boot.wheels, "SHA256", digest)
    requests = []

    def download(url, part, size):
        requests.append(url)
        part.write_bytes(b"123")

    def install(cache, files, stage, final):
        (stage / "python/bin").mkdir(parents=True)
        (stage / "python/bin/python3").touch()
        (stage / boot.BUNDLE).write_bytes((cache / archive).read_bytes())

    monkeypatch.setattr(fetch, "transfer", download)
    monkeypatch.setattr(boot, "install_base", install)
    assert boot.provision(tmp_path) == tmp_path / rev
    assert boot.provision(tmp_path) == tmp_path / rev
    assert requests == [
        f"https://huggingface.co/datasets/turling/a/resolve/{rev}/{archive}"
    ]


def test_train_order_and_user_paths(monkeypatch, tmp_path):
    calls = []
    (tmp_path / boot.BUNDLE).write_bytes(b"zip")
    monkeypatch.setenv("DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,3,5,6")
    monkeypatch.setenv("PYTHON", "python3")
    monkeypatch.setenv("HF_TOKEN", "hf_example")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.delenv("AOC_GPU_CHECK_TIMEOUT", raising=False)
    for name in [
        "RUNTIME",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
    ]:
        monkeypatch.setenv(name, boot.os.environ.get(name, ""))

    def preflight(gpu):
        assert "HF_TOKEN" not in boot.os.environ
        calls.append(gpu)

    monkeypatch.setattr(boot, "preflight", preflight)
    monkeypatch.setattr(boot, "provision", lambda root: tmp_path)
    monkeypatch.setattr(
        boot, "run_gpu_check", lambda py, timeout: calls.append((py, timeout))
    )
    monkeypatch.setattr(boot.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(boot.os, "execvp", lambda _, cmd: calls.append(cmd))
    boot.launch("train", ["--steps", "10"])
    assert calls == [
        True,
        (str(tmp_path / "python/bin/python3"), 900),
        ["bash", "scripts/g1-v3.sh", "smoke"],
        ["bash", "scripts/g1-v3.sh", "train", "--steps", "10"],
    ]
    assert boot.os.environ["PYTHON"] == str(tmp_path / "python/bin/python3")
    assert boot.os.environ["PATH"] == "/usr/bin:/bin"
    assert boot.os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,3,5,6"
    assert "HF_TOKEN" not in boot.os.environ


@pytest.mark.parametrize("value", ["0", "-1", "1.2", "inf", ""])
def test_invalid_probe_limit(monkeypatch, value):
    monkeypatch.setenv("AOC_GPU_CHECK_TIMEOUT", value)
    with pytest.raises(ValueError, match="AOC_GPU_CHECK_TIMEOUT"):
        boot.launch("train", [])


def test_probe_only_no_data_or_training(monkeypatch, tmp_path):
    data = tmp_path / "unprepared"
    monkeypatch.setattr(
        boot.os, "environ", {"DATA": str(data), "AOC_GPU_CHECK_TIMEOUT": "1234"}
    )
    monkeypatch.setattr(
        boot, "preflight", lambda enabled: enabled or pytest.fail("GPU check disabled")
    )
    monkeypatch.setattr(boot, "provision", lambda root: tmp_path)
    probes = []
    monkeypatch.setattr(boot, "run_gpu_check", lambda *args: probes.append(args))
    monkeypatch.setattr(boot.os, "execvp", lambda *_: pytest.fail("launched training"))
    boot.launch("gpu-check", [])
    assert probes == [(str(tmp_path / "python/bin/python3"), 1234)]
    assert not data.exists()


def test_probe_survives_slow_startup(monkeypatch, capsys):
    clock = SimpleNamespace(seconds=0)
    monkeypatch.setattr(boot, "time", SimpleNamespace(monotonic=lambda: clock.seconds))

    def start(cmd, *, start_new_session):
        assert start_new_session
        assert cmd == ["python3", "-m", "scripts.g1v3.gpu_check"]

        def wait(timeout):
            assert timeout == 60
            if clock.seconds == 300:
                return 0
            clock.seconds += timeout
            raise boot.subprocess.TimeoutExpired(cmd, timeout)

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(boot.subprocess, "Popen", start)
    boot.run_gpu_check("python3", 900)
    out = capsys.readouterr().out
    assert "240s/900s" in out and "GPU preflight passed in 300.0s" in out


def test_probe_timeout_kills_only_its_group(monkeypatch, capsys):
    events = []
    clock = SimpleNamespace(seconds=0)
    monkeypatch.setattr(boot, "time", SimpleNamespace(monotonic=lambda: clock.seconds))

    def wait(timeout=None):
        events.append(("wait", timeout))
        if timeout is not None:
            clock.seconds += timeout
            raise boot.subprocess.TimeoutExpired("probe", timeout)

    monkeypatch.setattr(
        boot.subprocess, "Popen", lambda cmd, **kw: SimpleNamespace(pid=987, wait=wait)
    )
    monkeypatch.setattr(boot.os, "killpg", lambda pid, sig: events.append((pid, sig)))
    with pytest.raises(RuntimeError, match="exceeded 75s"):
        boot.run_gpu_check("python3", 75)
    assert events == [
        ("wait", 60),
        ("wait", 15),
        (987, boot.signal.SIGKILL),
        ("wait", None),
    ]
    assert "preflight passed" not in capsys.readouterr().out


def test_failed_probe_blocks_training(monkeypatch, tmp_path, capsys):
    data = tmp_path / "unprepared"
    monkeypatch.setattr(boot.os, "environ", {"DATA": str(data)})
    monkeypatch.setattr(boot, "preflight", lambda gpu: None)
    monkeypatch.setattr(boot, "provision", lambda root: tmp_path)
    monkeypatch.setattr(
        boot.subprocess,
        "Popen",
        lambda *a, **kw: SimpleNamespace(wait=lambda timeout: 3),
    )
    monkeypatch.setattr(boot.os, "execvp", lambda *_: pytest.fail("launched training"))
    with pytest.raises(boot.subprocess.CalledProcessError) as error:
        boot.launch("train", [])
    assert error.value.returncode == 3
    assert "preflight passed" not in capsys.readouterr().out
    assert not data.exists()


def test_pinned_runtime_includes_host_and_training_layers():
    repo, _, files = fetch.manifest(boot.PIN)
    assert repo == "turling/Action-on-CoT-G1-runtime"
    assert all(name.startswith("runtime/") for name in files)
    assert sum(key.endswith(".whl") for key in files) == 22
    for prefix in [
        "cpython-3.12.",
        "torch-2.8.0-cp312-",
        "nvidia_nccl_cu12-",
        "triton-",
        "numpy-",
        "pillow-",
    ]:
        assert sum(k.startswith("runtime/" + prefix) for k in files) == 1
    assert files["runtime/" + boot.BUNDLE] == [boot.wheels.SIZE, boot.wheels.SHA256]
    assert {"runtime/ffmpeg", "runtime/ffprobe"}.isdisjoint(files)


def test_install_failure_does_not_publish_partial_runtime(tmp_path, monkeypatch):
    rev = "a" * 40
    archive = "runtime/interpreter.tar.gz"
    monkeypatch.setattr(
        boot.fetch, "manifest", lambda _: ("turling/a", rev, {archive: [3, "0" * 64]})
    )
    monkeypatch.setattr(
        boot.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * 2**30)
    )

    def download(pin, root, *args, **kwargs):
        (root / "runtime").mkdir()
        (root / archive).write_bytes(b"123")

    def fail(cache, files, stage, final):
        (stage / "partial").touch()
        raise RuntimeError("interrupted installation")

    monkeypatch.setattr(boot.fetch, "install", download)
    monkeypatch.setattr(boot, "install_base", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        boot.provision(tmp_path)
    assert not (tmp_path / rev).exists()
    assert not list(tmp_path.glob(".base-*"))
    assert (tmp_path / ("downloads-" + rev) / archive).read_bytes() == b"123"


def test_uneven_g1_placement(monkeypatch):
    from scripts.g1v2.placement import allocation

    monkeypatch.delenv("AOC_GPU_LIMITS_GIB", raising=False)
    monkeypatch.delenv("AOC_EXPERT_COUNTS", raising=False)
    assert allocation(6, 0, 21) == (None, 21)
    layout = (45, 39, 31, 39, 51, 51)
    monkeypatch.setenv("AOC_EXPERT_COUNTS", ",".join(map(str, layout)))
    monkeypatch.setenv("AOC_GPU_LIMITS_GIB", "19.25,18,16,17.75,20.5,20.5")
    assert allocation(6, 2, 21) == (layout, 16)
    assert allocation(6, 3, 17) == (layout, 17)
    with pytest.raises(ValueError, match="AOC_EXPERT_COUNTS"):
        allocation(5, 1, 21)
    with pytest.raises(ValueError, match="AOC_EXPERT_COUNTS"):
        allocation(6, 1, 21, total=128)
    for invalid in ("0,1,2,3,4,5", "1,2", "nan,1,2,3,4,5", "inf,1,2,3,4,5"):
        monkeypatch.setenv("AOC_GPU_LIMITS_GIB", invalid)
        with pytest.raises(ValueError, match="AOC_GPU_LIMITS_GIB"):
            allocation(6, 1, 21)


def test_forward_gpu_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(boot.os, "environ", {})
    monkeypatch.setattr(boot, "preflight", lambda gpu: None)
    monkeypatch.setattr(boot, "provision", lambda root: tmp_path)
    checks = []
    monkeypatch.setattr(boot, "run_gpu_check", lambda *a: checks.append(a[2:]))
    boot.launch("gpu-check", ["--limit-gib=20.25", "--spare-gib", "1.5"])
    assert checks == [("--limit-gib=20.25", "--spare-gib=1.5")]
