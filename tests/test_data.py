"""Local checks, skipped on a source-only installation."""

import json
from pathlib import Path

import numpy as np
import pytest

data = Path("data/mix")


@pytest.mark.skipif(not (data / "sft.npz").is_file(), reason="build data first")
def test_data_join_and_split():
    from aoc.codec import encode

    a = np.load(data / "sft.npz")
    c = dict(np.load(data / "codec.npz"))
    w = np.load(data / "windows.npz")
    rgb = np.load(data / "rgb.npz")
    rows = a["rows"]
    assert np.all(np.diff(rows) > 0)
    assert np.array_equal(w["frame"][rows], a["frame"])
    assert np.array_equal(w["ep"][rows], a["ep"])
    assert np.allclose(rgb["time"], w["video_frame"][rows] / 30)
    assert np.array_equal(w["split"][rows], a["split"])
    assert len(rows) == sum(
        json.loads(Path("results/video.json").read_text())["split"].values()
    )
    groups = [set(w["ep"][w["split"] == i]) for i in range(3)]
    assert all(groups) and not (
        groups[0] & groups[1] or groups[1] & groups[2] or groups[2] & groups[0]
    )
    np.testing.assert_allclose(
        encode(a["target"][::31], c)[:, :64], a["continuous"][::31], atol=2e-4
    )
    assert c["tables"].shape[:2] == (16, 128)


def test_editor_files():
    for name in ("model", "training", "project"):
        path = Path("docs/figures") / name
        scene = json.loads(path.with_suffix(".excalidraw").read_text())
        assert scene["type"] == "excalidraw" and scene["version"] == 2
        assert sum(e["type"] == "text" for e in scene["elements"]) > 18
        assert not any(e["type"] == "image" for e in scene["elements"])
        assert path.with_suffix(".svg").read_text().startswith("<svg")
