"""Offline FFmpeg compatibility and reuse of the v3 head-camera cache."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.g1v3 import camera


def binaries(folder, decoder, probe_exit=0):
    folder.mkdir()
    for program, body in (
        ("ffprobe", f'test "$1" = -version || exit 1\nexit {probe_exit}'),
        (
            "ffmpeg",
            f'test "$2" = -decoders || exit 1\necho " V....D {decoder} AV1 decoder"',
        ),
    ):
        exe = folder / program
        exe.write_text("#!/bin/sh\n" + body + "\n")
        exe.chmod(0o755)


@pytest.mark.parametrize("decoder", ["libdav1d", "libaom-av1"])
def test_system_software_decoder_needs_no_install(tmp_path, monkeypatch, decoder):
    system = tmp_path / "system"
    binaries(system, decoder)
    monkeypatch.setenv("PATH", str(system))
    camera.tools(tmp_path)
    assert not (tmp_path / "tools").exists()
    assert os.environ["PATH"] == str(system)


@pytest.mark.parametrize(
    "decoder,probe_exit", [("av1_cuvid", 0), ("av1", 0), ("libdav1d", 1)]
)
def test_fallback_uses_verified_binaries(tmp_path, monkeypatch, decoder, probe_exit):
    system = tmp_path / "system"
    binaries(system, decoder, probe_exit)
    monkeypatch.setenv("PATH", str(system))
    fallback = tmp_path / "pinned"
    binaries(fallback, "libdav1d")
    pins = {name: camera.sha256(fallback / name) for name in camera.FFMPEG}
    monkeypatch.setattr(camera, "FFMPEG", pins)
    run = subprocess.run
    downloaded = []

    def offline(argv, **kwargs):
        if argv[0] != "curl":
            return run(argv, **kwargs)
        target = Path(argv[argv.index("-o") + 1])
        assert argv[-1] == (
            "https://github.com/eugeneware/ffmpeg-static/releases/download/"
            f"b6.1.1/{target.name}-linux-x64"
        )
        downloaded.append(target.name)
        shutil.copyfile(fallback / target.name, target)

    monkeypatch.setattr(subprocess, "run", offline)
    for _ in range(2):
        monkeypatch.setenv("PATH", str(system))
        camera.tools(tmp_path)
        assert camera.av1_available()
        assert Path(shutil.which("ffmpeg")) == tmp_path / "tools/ffmpeg"
    assert sorted(downloaded) == ["ffmpeg", "ffprobe"]


def test_invalid_fallback_checksum_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "tools").mkdir()
    existing = tmp_path / "tools/ffmpeg"
    existing.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="unexpected binary"):
        camera.tools(tmp_path)
    assert existing.read_bytes() == b"unknown"


def job(number):
    data = f"native {number}".encode()
    return (
        (
            "source",
            f"video{number}",
            f"ego{number}",
            len(data),
            hashlib.sha256(data).hexdigest(),
        ),
        [(0, 7, 0)],
    )


def cached(root, item):
    path = root / "rgb" / f"{item[0][-1]}.bin"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"cache")
    record = {
        "key": camera.stamp(item),
        "size": path.stat().st_size,
        "sha256": camera.sha256(path),
        "images": 1,
    }
    path.with_suffix(".json").write_text(json.dumps(record))
    return path


def test_complete_cache_offline_still_verifies_bytes(tmp_path, monkeypatch):
    jobs = [job(0), job(1)]
    for item in jobs:
        path = cached(tmp_path, item)
    monkeypatch.setattr(camera, "jobs", lambda root: jobs)
    monkeypatch.setattr(
        camera, "tools", lambda *_: pytest.fail("unexpected FFmpeg setup")
    )
    monkeypatch.setattr(camera, "fetch", lambda *_: pytest.fail("unexpected download"))
    camera.run(tmp_path, base=None)
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="cache corrupt"):
        camera.run(tmp_path, base=None)


def test_partial_cache_checks_tools_once(tmp_path, monkeypatch):
    jobs = [job(i) for i in range(3)]
    cached(tmp_path, jobs[0])
    for i in (1, 2):
        (tmp_path / f"ego{i}").write_bytes(f"native {i}".encode())
    monkeypatch.setattr(camera, "jobs", lambda root: jobs)
    checks = []
    monkeypatch.setattr(camera, "tools", checks.append)
    encoded = []

    def encode(video, spans, path):
        encoded.append(video.name)
        path.write_bytes(b"cache")
        return 1

    monkeypatch.setattr(camera, "encode", encode)
    camera.run(tmp_path, base=None)
    camera.run(tmp_path, base=None)
    assert checks == [tmp_path]
    assert sorted(encoded) == ["ego1", "ego2"]
