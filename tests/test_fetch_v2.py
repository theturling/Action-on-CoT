"""Offline tests for the public, pinned Hub downloader."""

import hashlib
import io
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from scripts.g1v2 import fetch


def _pin(path, filename="body/000.bin", data=b"12345"):
    record = {
        "repo": "turling/Action-on-CoT-G1",
        "revision": "2" * 40,
        "files": {filename: [len(data), hashlib.sha256(data).hexdigest()]},
    }
    path.write_text(json.dumps(record))
    return record


def _mock(monkeypatch, *replies):
    calls = []
    answers = iter(replies)

    def fake(args, **kwargs):
        assert args[:2] == ["curl", "-q"]
        assert args[args.index("--proto") + 1] == "=https" and "-L" not in args
        calls.append(args)
        return nullcontext(
            SimpleNamespace(
                stdout=io.BytesIO(next(answers)), poll=lambda: 0, wait=lambda: 0
            )
        )

    monkeypatch.setattr(fetch.subprocess, "Popen", fake)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    return calls


def test_pin_matches_training_revision_and_shards():
    repo, rev, files = fetch.manifest(fetch.CONFIG / "qwen4-bf16.json")
    assert repo == "Qwen/Qwen4-35B-A3B"
    assert rev == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    assert {n for n in files if n.endswith(".safetensors")} == {
        f"model-{i:05}-of-00033.safetensors" for i in range(1, 34)
    }
    assert sum(s for s, _ in files.values()) == 113670786158
    assert {
        "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json",
        "config.json",
        "model.safetensors.index.json",
    } <= set(files)


def test_data_only_offline_and_resume(tmp_path, monkeypatch):
    item = _pin(tmp_path / "g1-v2.json")
    monkeypatch.setattr(fetch, "CONFIG", tmp_path)
    root = tmp_path / "data"
    partial = root / "body/000.bin.part"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"12")
    calls = _mock(
        monkeypatch,
        b"HTTP/2 307\r\nLocation: /api/resolve-cache/redirect\r\n\r\n",
        b"HTTP/2 302\r\nLocation: https://us.aws.cdn.hf.co/shard\r\n\r\n",
        b"HTTP/2 206\r\nContent-Range: bytes 2-4/5\r\n\r\n345",
    )
    args = ["fetch", "--data", str(root), "--data-only", "--workers", "2"]
    monkeypatch.setattr(sys, "argv", args)
    fetch.main()
    assert (
        calls[0][-1]
        == f"https://huggingface.co/datasets/{item['repo']}/resolve/{item['revision']}/body/000.bin"
    )
    assert calls[1][-1] == "https://huggingface.co/api/resolve-cache/redirect"
    assert calls[-1][-1] == "https://us.aws.cdn.hf.co/shard"
    assert all(a[a.index("--range") + 1] == "2-" for a in calls)
    assert not partial.exists()
    dest = root / "body/000.bin"
    assert dest.read_bytes() == b"12345"
    args.append("--check")
    fetch.main()
    dest.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        fetch.main()
    assert dest.read_bytes() == b"wrong" and len(calls) == 3


def test_invalid_checksum_retry_and_model_marker(tmp_path, monkeypatch):
    pin = tmp_path / "pin.json"
    item = _pin(pin, filename="config.json")
    model = tmp_path / "model"
    calls = _mock(monkeypatch, b"HTTP/2 200\r\n\r\nwrong", b"HTTP/2 200\r\n\r\n12345")
    fetch.install(pin, model, 1)
    assert len(calls) == 2
    assert json.loads((model / "verified.json").read_text()) == {
        "revision": item["revision"],
        "files": {"config.json": item["files"]["config.json"][1]},
    }
    fetch.install(pin, model, 1, check=True)
    assert len(calls) == 2


def test_redirect_and_local_path_guards(tmp_path, monkeypatch):
    pin = tmp_path / "pin.json"
    for name in (
        "../../bad",
        "../bad",
        "a/./bad",
        "/bad",
        "a//bad",
        "b\\bad",
        "a.part",
    ):
        _pin(pin, name)
        with pytest.raises(ValueError):
            fetch.manifest(pin)
    for url in (
        "file:///tmp/x",
        "http://huggingface.co/a",
        "https://hf.co.example.com/file",
        "https://evil.example@huggingface.co/a",
        "https://not-hf.co/file",
    ):
        with pytest.raises(ValueError):
            fetch.checked_url(url)
    _pin(pin)
    root = tmp_path / "data"
    root.mkdir()
    (root / "body").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        fetch.install(pin, root, 1)
    (root / "body").unlink()
    calls = _mock(
        monkeypatch, b"HTTP/2 302\r\nLocation: https://example.com/target\r\n\r\n"
    )
    with pytest.raises(ValueError):
        fetch.install(pin, root, 1)
    assert len(calls) == 1 and not (root / "verified.json").exists()


def test_weights_only_skips_dataset(tmp_path, monkeypatch):
    # There is intentionally no dataset manifest in this directory.
    _pin(tmp_path / "qwen4-bf16.json", filename="config.json")
    monkeypatch.setattr(fetch, "CONFIG", tmp_path)
    model = tmp_path / "model directory"
    data = tmp_path / "training set"
    calls = _mock(monkeypatch, b"HTTP/2 200\r\n\r\n12345")
    args = ["fetch", "--weights", str(model), "--weights-only", "--data", str(data)]
    monkeypatch.setattr(sys, "argv", args)
    fetch.main()
    args.append("--check")
    fetch.main()
    assert (model / "config.json").read_bytes() == b"12345"
    assert (model / "verified.json").is_file()
    assert not data.exists() and len(calls) == 1
    args.append("--data-only")
    with pytest.raises(SystemExit):
        fetch.main()
