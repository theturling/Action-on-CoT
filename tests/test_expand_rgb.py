import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from aoc.streams import sha256
from aoc.v2 import compress, images
from scripts.g1v2 import expand_rgb, fetch
from scripts.g1v2.audit import inspect

SOURCE = "G1_WBT_Test"
VIDEO = "videos/observation.images.head_stereo_left/chunk-000/file-000.mp4"
SECOND = VIDEO.replace("file-000", "file-001")


def save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture(scope="module")
def mp4(tmp_path_factory):
    if not all(shutil.which(exe) for exe in ("ffmpeg", "ffprobe")):
        pytest.skip("Requires ffmpeg and ffprobe")
    if b"fps_mode" not in subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-h", "full"]
    ):
        pytest.skip("Requires ffmpeg with -fps_mode")
    # A 17-level luma jump between adjacent frames detects a one-frame error.
    dest = tmp_path_factory.mktemp("camera") / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=640x480:r=30,geq=lum='16+mod(N*17,220)':cb='128':cr='128'",
            "-frames:v",
            "128",
            "-c:v",
            "mpeg4",
            "-q:v",
            "2",
            "-threads",
            "1",
            str(dest),
        ],
        check=True,
    )
    return dest


@pytest.fixture
def sample(tmp_path, mp4):
    data = tmp_path / "base"
    data.mkdir()
    local = tmp_path / "local"
    video = local / SOURCE / VIDEO
    video.parent.mkdir(parents=True)
    shutil.copy2(mp4, video)
    lock = {
        SOURCE: {
            "repo": f"unitreerobotics/{SOURCE}",
            "revision": "c" * 40,
            "fps": 30,
            "group": "wbt",
            "files": {
                name: [mp4.stat().st_size, sha256(mp4)] for name in (VIDEO, SECOND)
            },
        }
    }
    (data / "sources.lock.json").write_text(json.dumps(lock))
    for name in ("stats.npz", "NOTICE", "RELEASE.json", "mm_pairs.npz"):
        (data / name).write_bytes(b"x")
    np.savez(
        data / "codec.npz",
        mu=np.zeros(64),
        sd=np.ones(64),
        spread=np.ones(64),
        scale=np.ones(35),
        basis=np.eye(350, 64),
        center=np.zeros(350),
    )
    rows = []
    for idx, (start, n, offset) in enumerate([(3, 60, 3), (67, 61, 0)]):
        q = np.zeros((n, 36), "f")
        q[:, 3] = 1
        blob = compress(q)
        name = f"{idx}.bin"
        (data / name).write_bytes(blob)
        rows.append(
            {
                "source": SOURCE,
                "frames": n,
                "camera": [VIDEO, start],
                "fps": 30,
                "offset_frame": offset,
                "original_frames": n + offset + 2,
                "split": ["train", "test"][idx],
                "pose": [name, 0, len(blob)],
                "group": "wbt",
                "episode": str(idx),
                "hash": hashlib.sha256(np.zeros((n, 29), "<i2").tobytes()).hexdigest(),
                "simulated": False,
            }
        )
    rows.extend(
        [
            dict(rows[0], rgb=["rgb/001.bin", 0, 1]),
            dict(rows[0], simulated=True, source="kimodo_mm"),
            dict(rows[0], camera=None),
        ]
    )
    save(data / "index.jsonl", rows)
    return data, tmp_path / "out", local, rows


def test_alignment_and_audit(sample):
    data, out, local, rows = sample
    hashes = {
        f: sha256(f) for base in (local, data) for f in base.rglob("*") if f.is_file()
    }
    plan = expand_rgb.expand(data, out, dry=True)
    assert not out.exists() and not (out.parent / ".out.partial").exists()
    assert plan["selected_shards"] == 1
    assert plan["additional_frames"] == 19
    assert plan["source_bytes"] == (local / SOURCE / VIDEO).stat().st_size
    assert plan["additional_hours"] == pytest.approx(119 / 108000)
    result = expand_rgb.expand(data, out, local=local)
    assert result["index_sha256"] == sha256(out / "index.jsonl")
    changed = [
        json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()
    ]
    assert changed[2:] == rows[2:]
    assert inspect((out, changed[:2]))["total"]["camera_frames"] == 19
    for old, new in zip(rows[:2], changed[:2]):
        loc = new.pop("rgb")
        assert new == old
        assert sha256(out / loc[0]) == Path(loc[0]).stem
        ids = np.arange((old["frames"] - 1) // 6)
        x = images(out, loc, ids)
        expected = ((old["camera"][1] + 6 * ids + 6) * 17 % 220) * 255 / 219
        np.testing.assert_allclose(x.mean((1, 2, 3)), expected, atol=3)
    assert not (out / "RELEASE.json").exists()
    assert (out / "mm_pairs.npz").read_bytes() == b"x"
    assert not (data / "NOTICE").samefile(out / "NOTICE")
    assert all(sha256(f) == h for f, h in hashes.items())
    with pytest.raises(FileExistsError):
        expand_rgb.expand(data, out, local=local)


def test_resumes_only_matching_build_and_preserves_failed_output(sample, monkeypatch):
    data, out, local, rows = sample
    rows[1]["camera"][0] = SECOND
    save(data / "index.jsonl", rows)
    calls = []

    def transfer(url, dest, size):
        assert url.startswith(
            "https://huggingface.co/datasets/unitreerobotics/"
            + SOURCE
            + "/resolve/"
            + "c" * 40
            + "/"
        )
        calls.append(url.rsplit("/", 1)[-1])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        shutil.copy2(local / SOURCE / VIDEO, dest)

    monkeypatch.setattr(fetch, "transfer", transfer)
    with pytest.raises(RuntimeError, match="interrupted"):
        expand_rgb.expand(data, out, workers=1)
    assert not out.exists()
    with pytest.raises(ValueError, match="Different source"):
        expand_rgb.expand(data, out, workers=1, limit=1)
    link = out.parent / ".out.partial" / "data" / "NOTICE"
    link.symlink_to(data / "NOTICE")
    with pytest.raises(ValueError, match="Unexpected link"):
        expand_rgb.expand(data, out, workers=1)
    link.unlink()
    report = expand_rgb.expand(data, out, workers=1)
    assert report["selected_shards"] == 2
    assert calls == ["file-000.mp4", "file-001.mp4", "file-001.mp4"]
    assert not (out.parent / ".out.partial").exists()
    assert not list(out.rglob("*.mp4"))


def test_invalid_paths_hash_and_clock(sample):
    data, out, local, rows = sample
    with pytest.raises(ValueError):
        expand_rgb.expand(data, data / "nested", local=local)
    with pytest.raises(ValueError):
        expand_rgb.expand(data, local / "nested", local=local)
    with pytest.raises(ValueError, match="length"):
        expand_rgb.probe(local / SOURCE / VIDEO, 129)
    lock = json.loads((data / "sources.lock.json").read_text())
    with pytest.raises(ValueError, match="overlapping"):
        expand_rgb.plan(rows + rows, lock)
    with pytest.raises(ValueError, match="clock"):
        expand_rgb.plan([dict(rows[0], fps=50)], lock)
    (local / SOURCE / VIDEO).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Invalid local MP4"):
        expand_rgb.expand(data, out, local=local)
    assert not out.exists() and (local / SOURCE / VIDEO).read_bytes() == b"corrupt"


def test_invalid_packet_pts(monkeypatch):
    obj = {
        "streams": [
            {
                "width": 640,
                "height": 480,
                "avg_frame_rate": "30/1",
                "time_base": "1/30",
                "nb_frames": "3",
            }
        ],
        "packets": [{"pts": p} for p in (0, 1, 3)],
    }
    monkeypatch.setattr(subprocess, "check_output", lambda args: json.dumps(obj))
    with pytest.raises(ValueError, match="Irregular camera PTS"):
        expand_rgb.probe("fixture.mp4", 3)


def test_limit_and_existing_stage(sample):
    data, out, local, rows = sample
    rows[1]["camera"][0] = SECOND
    save(data / "index.jsonl", rows)
    stage = out.parent / ".out.partial"
    stage.mkdir()
    (stage / "existing").write_text("keep")
    with pytest.raises(FileExistsError, match="Unrecognized staging"):
        expand_rgb.expand(data, out, local=local, limit=1)
    assert (stage / "existing").read_text() == "keep"
    other = out.parent / "pilot"
    report = expand_rgb.expand(data, other, local=local, limit=1)
    assert report["missing_shards"] == 2 and report["selected_shards"] == 1
    changed = [
        json.loads(line) for line in (other / "index.jsonl").read_text().splitlines()
    ]
    assert "rgb" in changed[0]
    assert changed[1:] == rows[1:]


def test_v3_original_video_to_causal_cache(sample, monkeypatch):
    from aoc.v3 import rgb_frames, select_eye
    from scripts.g1v3 import camera

    root, _, local, rows = sample
    monkeypatch.setenv("AOC_V3_EYE", "left")
    video = local / SOURCE / VIDEO
    h = sha256(video)
    right = VIDEO.replace("_left/", "_right/")
    (root / "views.lock.json").write_text(
        json.dumps(
            {SOURCE: {"files": {k: [video.stat().st_size, h] for k in [VIDEO, right]}}}
        )
    )
    rows = rows[:2]
    for i, r in enumerate(rows):
        r.update(
            ego=f"ego/{SOURCE}/chunk-000/file-000.mp4",
            rgb=[f"rgb/{h}.bin", 9 * i, (r["frames"] - 1) // 6],
        )
        r.update(
            views={"head_stereo_right": [right, r["camera"][1]]}, rgb_right=r["rgb"]
        )
    save(root / "index.jsonl", rows)
    (job,) = camera.jobs(root)
    result = camera.materialize(root, job, None, [local])
    assert result["images"] == 19
    assert camera.materialize(root, job, None) == result
    for row in rows:
        ids = np.arange(row["rgb"][2])
        images = rgb_frames(root, row["rgb"], ids)
        assert images.shape == (len(ids), 240, 320, 3)
        expected = ((row["camera"][1] + 6 * ids + 6) * 17 % 220) * 255 / 219
        np.testing.assert_allclose(images.mean((1, 2, 3)), expected, atol=3)
        with pytest.raises(ValueError):
            rgb_frames(root, row["rgb"], np.array([len(ids)]))
        select_eye(row, "right")
        assert row["ego"].startswith("ego_right/")
        assert row["camera"][0] == right
    monkeypatch.setenv("AOC_V3_EYE", "right")
    assert camera.jobs(root)[0][0][1] == right
    (root / rows[0]["rgb"][0]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="cache corrupt"):
        camera.materialize(root, job, None)
