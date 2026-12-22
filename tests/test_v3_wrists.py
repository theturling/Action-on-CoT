"""No-network tests of the optional, release-pinned G1 wrist downloader."""

import hashlib
import json

import pytest

from scripts.g1v3 import wrists

SOURCE = "G1_WBT_Brainco_Test"
REPO = f"unitreerobotics/{SOURCE}"
REVISION = "a" * 40
LEFT = "videos/observation.images.wrist_left/chunk-000/file-000.mp4"
RIGHT = "videos/observation.images.wrist_right/chunk-000/file-000.mp4"
HEAD = "videos/observation.images.head_stereo_left/chunk-000/file-000.mp4"


def write_lock(data, monkeypatch, spec, rows):
    view = json.dumps({SOURCE: spec}).encode()
    index = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
    (data / "views.lock.json").write_bytes(view)
    (data / "index.jsonl").write_bytes(index)
    monkeypatch.setattr(wrists, "VIEWS_SHA", hashlib.sha256(view).hexdigest())
    monkeypatch.setattr(wrists, "INDEX_SHA", hashlib.sha256(index).hexdigest())


@pytest.fixture
def sample(tmp_path, monkeypatch):
    # Use a tiny pinned substitute for the checked-in public source inventory.
    root = tmp_path.resolve()
    catalog = root / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "repo": REPO,
                        "revision": REVISION,
                        "license": "apache-2.0",
                        "gated": False,
                        "excluded": None,
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(wrists, "CATALOG", catalog)
    files = {
        name: [len(name), hashlib.sha256(name.encode()).hexdigest()]
        for name in [LEFT, RIGHT, HEAD]
    }
    spec = {"repo": REPO, "revision": REVISION, "files": files}
    rows = [
        {
            "source": SOURCE,
            "episode": f"{SOURCE}/{n}",
            "original": n,
            "fps": 30,
            "simulated": False,
            "views": {"wrist_left": [LEFT, n * 60], "wrist_right": [RIGHT, n * 60]},
        }
        for n in (0, 1)
    ]
    write_lock(root, monkeypatch, spec, rows)
    monkeypatch.setattr(
        wrists.fetch, "transfer", lambda *args: pytest.fail("unexpected network call")
    )
    return root, spec, rows


def test_default_preview_deduplicates_shared_files(sample, capsys):
    root, _, _ = sample
    wrists.main(
        ["--data", str(root), "--source", SOURCE, "--episode", "0", "--episode", "1"]
    )
    text = capsys.readouterr().out
    assert "dry run" in text and "2 episodes" in text and "2 full MP4" in text
    assert f"{len(LEFT) + len(RIGHT)} bytes" in text
    assert text.count(LEFT) == text.count(RIGHT) == 1 and HEAD not in text
    assert not (root / "wrists").exists()


def test_opt_in_side_download_reuses_verified_file(sample, monkeypatch):
    root, _, _ = sample
    calls = []

    def transfer(url, path, size):
        calls.append((url, size))
        path.write_bytes(RIGHT.encode())

    monkeypatch.setattr(wrists.fetch, "transfer", transfer)
    args = [
        "--data",
        str(root),
        "--source",
        SOURCE,
        "--side",
        "right",
        "--episode",
        "1",
        "--download",
    ]
    wrists.main(args)
    wrists.main(args)
    assert calls == [
        (
            f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{RIGHT}",
            len(RIGHT),
        )
    ]
    folder = root / "wrists" / SOURCE
    assert (folder / RIGHT).read_bytes() == RIGHT.encode()
    assert not (folder / LEFT).exists()
    (folder / RIGHT).write_bytes(b"preserve me")
    with pytest.raises(ValueError, match="preserved"):
        wrists.run(root, SOURCE, "right", download=True)
    assert (folder / RIGHT).read_bytes() == b"preserve me"


@pytest.mark.parametrize(
    "change",
    [
        {"license": "other"},
        {"gated": True},
        {"private": True},
        {"excluded": "duplicate"},
        {"revision": "b" * 40},
        {"repo": "elsewhere/" + SOURCE},
    ],
)
def test_catalog_excludes_unapproved_sources(sample, change):
    root, _, _ = sample
    info = json.loads(wrists.CATALOG.read_text())
    info["sources"][0].update(change)
    wrists.CATALOG.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="approved public Unitree"):
        wrists.run(root, SOURCE, download=True)


@pytest.mark.parametrize("name", ["views.lock.json", "index.jsonl"])
def test_modified_pin_is_rejected(sample, name):
    root, _, _ = sample
    path = root / name
    path.write_bytes(path.read_bytes().rstrip() + b" \n")
    with pytest.raises(ValueError, match="differs"):
        wrists.run(root, SOURCE, download=True)


@pytest.mark.parametrize(
    "bad", ["repo", "revision", "side", "head", "traversal", "size", "sha", "missing"]
)
def test_entire_selection_checked_before_any_transfer(sample, monkeypatch, bad):
    root, spec, rows = sample
    if bad == "repo":
        spec["repo"] = "elsewhere/" + SOURCE
    elif bad == "revision":
        spec["revision"] = "main"
    elif bad in ("side", "head", "traversal"):
        rows[1]["views"]["wrist_right"][0] = {
            "side": LEFT,
            "head": HEAD,
            "traversal": "../" + RIGHT,
        }[bad]
    elif bad == "size":
        spec["files"][RIGHT][0] = -1
    elif bad == "sha":
        spec["files"][RIGHT][1] = "wrong"
    else:
        del spec["files"][RIGHT]
    write_lock(root, monkeypatch, spec, rows)
    with pytest.raises((ValueError, KeyError)):
        wrists.run(root, SOURCE, download=True)
    assert not (root / "wrists").exists()


def test_missing_episode_and_symlink_safety(sample):
    root, _, _ = sample
    with pytest.raises(ValueError, match="missing retained"):
        wrists.run(root, SOURCE, episodes=[0, 2], download=True)
    with pytest.raises(ValueError):
        wrists.run(root, "../" + SOURCE, download=True)
    (root / "wrists").symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe"):
        wrists.run(root, SOURCE, download=True)


def test_download_requires_explicit_flag(sample):
    root, _, _ = sample
    with pytest.raises(SystemExit) as error:
        wrists.main(["--data", str(root), "--source", SOURCE, "--down"])
    assert error.value.code == 2
    assert not (root / "wrists").exists()
