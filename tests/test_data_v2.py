import io
import json

import numpy as np
import pytest
from PIL import Image

from aoc.v2 import Corpus, compress, decompress
from scripts.g1v2.convert import events, spans
from scripts.g1v2.release import OLD, assign


def test_task_groups_and_retention():
    old = min(OLD)
    rows = [
        {"source": source, "original": i, "task": task, "frames": 301, "fps": 30}
        for source, task, i in [
            ("G1_WBT_Dex1_Carry_Cup", "Bring a cup.", 3),
            ("G1_WBT_SMPL_Inspire_Carry_Cup", "Carry the cup", 3),
            ("G1_WBT_Inspire_Fetch", "carry the cup!", 6),
            ("G1_WBT_Brainco_Open", "Open box", 3),
            (old, "Box", 0),
            (old, "Box", 8),
            ("G1_WBT_Inspire_Different", "BOX.", 8),
        ]
    ]
    assign(rows, target=0.01)
    assert len({r["family"] for r in rows[:3]}) == 1
    assert {r["split"] for r in rows[:4]} == {"val", "test"}
    assert [r["split"] for r in rows[4:]] == ["train", "retention", "train"]


@pytest.mark.parametrize("hz", [30, 50])
def test_discontinuities_and_roundtrip(hz):
    q = np.zeros((5 * hz, 36), "f")
    q[:, 2] = 0.75
    q[:, 3] = 1
    q[:, 8] = np.sin(np.arange(len(q)) / hz)
    q[2 * hz :, 0] = 4.0
    assert list(spans(q, hz, True)) == [(0, 2 * hz), (2 * hz, 5 * hz)]
    with pytest.raises(ValueError):
        compress(q)
    q[:, 0] = 0.0
    np.testing.assert_allclose(decompress(compress(q)), q, atol=0.00006)
    q[2 * hz, 1] = np.nan
    assert list(spans(q, hz, True)) == [(0, 2 * hz), (2 * hz + 1, 5 * hz)]


def test_causal_pair_and_camera_clock(tmp_path):
    q = np.zeros((90, 36), "f")
    q[:, 2] = 0.75
    q[:, 3] = 1
    q[:, 0] = 0.01 * np.maximum(np.arange(len(q)) - 24, 0)
    blob = compress(q)
    (tmp_path / "poses").write_bytes(blob)
    frames = []
    for j in range(1, 15):
        buf = io.BytesIO()
        Image.new("RGB", (128, 96), (j * 10,) * 3).save(buf, "JPEG")
        frames.append(buf.getvalue())
    rgb = np.cumsum([60, *map(len, frames)], dtype="<u4").tobytes() + b"".join(frames)
    (tmp_path / "video").write_bytes(rgb)
    row = {
        "task": "walk",
        "split": "train",
        "fps": 30,
        "episode": "A/1",
        "source": "A",
        "offset_frame": 0,
        "frames": 90,
        "simulated": False,
        "pose": ["poses", 0, len(blob)],
        "rgb": ["video", 0, len(rgb)],
        **events(q, 30),
    }
    assert 24 in row["go"]
    row["go"] = [24]
    (tmp_path / "index.jsonl").write_text(json.dumps(row))
    np.savez(
        tmp_path / "codec.npz",
        mu=np.zeros(64),
        sd=np.ones(64),
        scale=np.ones(35),
        center=np.zeros(350),
        basis=np.eye(350, 64),
        spread=np.ones(64),
    )
    c = Corpus(tmp_path)
    go, wait = c.pair_at(0)
    assert go["z"].shape == (4, 64)
    assert go["raw"][0, 6, 0] == pytest.approx(0.12)
    assert wait["raw"][0, 6, 0] == 0
    np.testing.assert_equal(go["rgb"][:, 0, 0, 0], [40, 50, 60, 70])
    np.testing.assert_equal(wait["rgb"][:, 0, 0, 0], [40] * 4)
    for a, b in zip(go["prior"], wait["prior"], strict=True):
        np.testing.assert_equal(a[0], b[0])
    assert all(
        x["rgb"].shape == (4, 96, 128, 3)
        for i in range(12)
        for x in c.batch(9, i, 2, 2)
    )


def test_simulation_repeats_are_not_window_starts(tmp_path):
    from scripts.g1v2.reuse import mask

    q = np.zeros((201, 36), "f")
    q[:, 2] = 0.75
    q[:, 3] = 1
    q[50:100, 7] = 0.1
    q[150:200, 7] = 0.2
    blob = compress(q)
    (tmp_path / "poses").write_bytes(blob)
    row = {
        "task": "walk",
        "split": "train",
        "fps": 50,
        "episode": "s/1",
        "source": "s",
        "offset_frame": 0,
        "frames": 201,
        "simulated": True,
        "hash": "demo",
        "pose": ["poses", 0, len(blob)],
        "start": [20, 100],
    }
    (tmp_path / "index.jsonl").write_text(json.dumps(row))
    duplicate = mask(tmp_path)
    assert duplicate == {"demo": [2]}
    (tmp_path / "reuse.json").write_text(json.dumps(duplicate))
    np.savez(tmp_path / "codec.npz", mu=np.zeros(64))
    c = Corpus(tmp_path)
    r = c.pool["sim", "natural"][0]
    assert r["start"] == [20]
    assert all(t < 100 for t in r["available"])
