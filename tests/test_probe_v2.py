"""Check causal interventions and the episode-clustered paired estimator."""

import io
import json
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from aoc.streams import sha256
from aoc.v2 import MM_SOURCE, PROMPTS, Corpus, compress
from scripts.g1v2 import probe


def test_single_observation_and_frozen_anchor():
    state = np.arange(4 * 10 * 76, dtype="f").reshape(4, 10, 76)
    valid = np.ones_like(state, bool)
    valid[:, 1] = False
    state[:, 1] = 0
    x = probe.prefix(
        {
            "task": "walk",
            "rgb": np.zeros((4, 2, 3, 3)),
            "prior": (state, valid, valid, np.zeros((4, 10, 1))),
            "raw": None,
        }
    )
    assert set(x) == {"task", "prior", "rgb"} and len(x["rgb"]) == 1
    zero, fixed = (probe.intervention(x, mode)["prior"][0] for mode in (False, True))
    np.testing.assert_equal(zero[..., :29], state[:1, ..., :29])
    assert not zero[..., 29:58].any() and not fixed[..., 29:58].any()
    assert not fixed[:, 1].any()
    np.testing.assert_equal(fixed[:, 0, :29], state[:1, -1, :29])


def test_pair_and_episode_units():
    goals = np.zeros((2, 10, 35))
    goals[0, 6, 0] = 0.13
    pred = goals.copy()
    pred[1, 6, 0] = 0.035
    row = probe.pair_score(pred, goals, np.ones(2), np.zeros(29))
    assert row["gap_m"] == pytest.approx(0.095)
    assert row["both_pass"] == 1
    pred[1, 6, 1] = 0.07
    assert probe.pair_score(pred, goals, np.ones(2), np.zeros(29))["wait_pass"] == 0
    g = [
        {"group": "a", "source": "wbt", "episode": i, "metrics": {"delta": v}}
        for i, v in [(0, 0.0), (0, 0.4), (1, 0.8)]
    ]
    out = probe.summarize(g, 500)["a"]
    assert out["episodes"] == 2 and out["segments"] == 3
    assert out["mean_ci95"]["delta"] == pytest.approx([0.5, 0.2, 0.8])


def test_mm_local_x_and_actual_wait():
    target = np.zeros((2, 10, 35))
    target[:, 6, :2] = [[0.045, 0.02], [-0.003, 0.01]]
    pred = target.copy()
    pred[:, 6, :2] = [[0.035, 0.06], [0.006, -0.06]]

    def score(gates=(1, 1)):
        return probe.pair_score(pred, target, gates, np.zeros(29), physical=True)

    assert score()["both_pass"] == 1
    assert score()["target_gap_m"] == pytest.approx(0.048)
    assert score()["gap_m"] == pytest.approx(0.029)
    assert score()["gap_mae_m"] == pytest.approx(0.019)
    assert score((1, 0.5))["both_pass"] == 0
    pred[:, 6, 0] = [0.03, -0.01]
    assert score()["go_pass"] == score()["wait_pass"] == 0


def mm_fixture(folder):
    q = np.zeros((1, 2, 201, 36), dtype="f")
    q[:, :, :, 2:4] = [0.75, 1.0]
    q[0, :, 41:61, 0] = np.array([0.044, 0.004])[:, None] * np.arange(1, 21) / 20
    q[0, :, 61:, 0] = q[0, :, 60:61, 0]
    q[0, 0, 41:, 7] = 0.03
    fields = {
        "q": q,
        "branches": ["go", "stand"],
        "pair_id": ["kg1_77"],
        "fps": 50,
        "decision_frame": 40,
        "tasks": PROMPTS["test"][0],
        "source": MM_SOURCE,
        "split": "test",
    }
    np.savez(folder / "mm_pairs.npz", **fields)
    return fields


def test_mm_test_only_and_reject_prefix_leak(tmp_path):
    (tmp_path / "index.jsonl").write_text(
        "".join(
            json.dumps({"episode": "s/0", "split": s, "simulated": True}) + "\n"
            for s in ("train", "val", "test")
        )
    )
    np.savez(tmp_path / "codec.npz")
    assert not Corpus(tmp_path, "test").physical_ids
    fields = mm_fixture(tmp_path)
    fields["q"][0, 1, 40, 9] = 0.1
    np.savez(tmp_path / "mm_pairs.npz", **fields)
    for split in ("train", "val"):
        c = Corpus(tmp_path, split)
        assert not c.physical_ids and "mm_pair" not in probe.plan(c, 0)[1]
        with pytest.raises(ValueError, match="held-out"):
            c.physical_pair(0)
    with pytest.raises(ValueError, match="shared prefix"):
        Corpus(tmp_path, "test")


def test_smoke_eval(tmp_path, monkeypatch):
    from PIL import Image

    from scripts.train_v2 import main as train

    data = tmp_path / "data"
    data.mkdir()
    q = np.zeros((150, 36), dtype="f")
    q[:, 3] = 1.0
    q[:, 0] = np.clip((np.arange(len(q)) - 12) * 0.01, 0, 0.3)
    q[:, 22:] = np.clip((np.arange(len(q)) - 60) * 0.01, 0, 0.2)[:, None]
    seq = compress(q)
    (data / "body.bin").write_bytes(seq)
    jpegs = []
    for i in range(24):
        buf = io.BytesIO()
        Image.new("RGB", (128, 96), (i * 8, 16, 32)).save(buf, format="JPEG")
        jpegs.append(buf.getvalue())
    imgs = np.cumsum(
        [4 * (len(jpegs) + 1)] + list(map(len, jpegs)), dtype="<u4"
    ).tobytes() + b"".join(jpegs)
    (data / "rgb.bin").write_bytes(imgs)
    rows = []
    for i, split in enumerate(["train", "val", "test", "test", "test"]):
        rows.append(
            {
                "episode": f"s/{i}",
                "source": "s",
                "split": split,
                "go": [12],
                "start": [12],
                "reach": [60],
                "idle": [90],
                "frames": len(q),
                "offset_frame": 0,
                "fps": 30,
                "pose": ["body.bin", 0, len(seq)],
                "task": "Walk.",
                "simulated": i == 4,
                "rgb": ["rgb.bin", 0, len(imgs)] if i == 2 else None,
            }
        )
    (data / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    np.savez(
        data / "codec.npz",
        basis=np.eye(350, 64, dtype="f"),
        scale=np.ones(35, "f"),
        spread=np.ones(64, "f"),
        sd=np.ones(64, "f"),
        mu=np.zeros(64, "f"),
        center=np.zeros(350, "f"),
    )
    np.savez(data / "stats.npz", mean=np.zeros(76, "f"), std=np.ones(76, "f"))
    out = tmp_path / "run"
    common = ["--smoke", "--data", str(data)]
    monkeypatch.setattr(
        sys, "argv", ["train_v2", *common, "--steps", "1", "--out", str(out)]
    )
    train()
    mm_fixture(data)
    corpus = Corpus(data, "test")
    assert len(corpus.rows) == 3 and corpus.n_pairs == 2
    xs = corpus.physical_pair(0)
    probe.check_pair(xs)
    assert [x["kind"] for x in xs] == ["go", "wait"]
    assert all(x["rgb"] is None and x["ep"] == "kg1_77" for x in xs)
    np.testing.assert_equal(xs[0]["frame"], [40, 50, 60, 70])
    assert xs[1]["raw"][0, 6, 0] == pytest.approx(0.004)
    assert not np.array_equal(xs[0]["prior"][0][1], xs[1]["prior"][0][1])
    probe_dir = tmp_path / "probes"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            *common,
            "--checkpoint",
            str(out / "best.pt"),
            "--out",
            str(probe_dir),
            "--draws",
            "100",
        ],
    )
    probe.main()
    report = json.loads((probe_dir / "probe.json").read_text())
    assert report["split"] == "test" and report["smoke"]
    g = report["groups"]
    assert g["rgb_pair"]["episodes"] == g["body_pair"]["episodes"] == 1
    assert "sim_pair" not in g
    assert report["data"]["mm_pairs.npz"] == sha256(data / "mm_pairs.npz")
    assert report["eligible"]["mm_pair"] == g["mm_pair"]["episodes"] == 1
    assert g["mm_pair"]["mean_ci95"]["target_gap_m"][0] == pytest.approx(0.04)
    assert g["rgb_swap"]["mean_ci95"]["target_move_m"][0] == pytest.approx(0.12)
    assert g["sim_reach"]["mean_ci95"]["target_arm_rad"][0] == pytest.approx(0.12)
    assert g["body_start"]["mean_ci95"]["hold_xy_error_m"][0] == pytest.approx(0.12)
    assert g["rgb_swap"]["mean_ci95"]["idle_rgb_delta_xy_error_m"][0] == pytest.approx(
        0, abs=0.001
    )
    assert g["rgb_swap"]["mean_ci95"]["codec_xy_error_m"][0] == pytest.approx(0.12)
    assert torch.isfinite(
        torch.tensor(g["rgb_start"]["mean_ci95"]["fixed_move_m"])
    ).all()
