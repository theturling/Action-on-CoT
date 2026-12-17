import numpy as np
import pytest
import torch

from aoc.latent import (
    KEY,
    absolute,
    active_plan,
    before,
    clock,
    future,
    hold,
    interpolate,
    segments,
)
from aoc.model import Tiny
from aoc.temporal import TemporalAE
from aoc.windows import windows


def test_junction_in_rotating_frame():
    n = 50
    t = np.arange(n) / 30
    q = np.zeros((n, 36), dtype="f")
    q[:, 0], q[:, 1] = t, 2 * t
    q[:, 3], q[:, 6] = np.cos(t / 2), np.sin(t / 2)
    q[:, 7] = t
    wrist = np.zeros((n, 12))
    a = windows(q, wrist, wrist)
    a["ep"] = np.zeros(len(a["frame"]), int)
    a["split"] = a["ep"].copy()
    rows, ref = future(a)
    assert len(rows) == len(a["ep"]) - 1
    end = absolute(ref, a["anchor"][rows])[:, -1]
    np.testing.assert_allclose(end[:, 0], a["frame"][rows] / 30 + 0.58, atol=1e-6)
    np.testing.assert_allclose(end[:, 1], 2 * end[:, 0], atol=1e-6)
    a["ep"][2:] = 1
    assert 1 not in future(a)[0]
    a["split"][1] = 1
    with pytest.raises(ValueError):
        future(a)


def test_interpolate_and_expire():
    y = np.arange(29 * 35, dtype="f").reshape(1, 29, 35)
    keys = interpolate(y[:, KEY])
    np.testing.assert_allclose(keys, y, atol=1e-4)
    assert KEY.tolist() == [0, 3, 6, 9, 12, 16, 19, 22, 25, 28]
    padded = hold(y[:, :20])
    assert np.all(padded[:, 19:] == y[:, 19:20])
    assert clock(14, 5) == (0, 14) and clock(15, 5) == (1, 5)
    assert active_plan(19, 5, {1}) == (0, 19)
    assert active_plan(20, 5, {1}) is None and active_plan(0, 5, {0}) is None
    assert active_plan(25, 5, {1}) == (2, 5)
    assert max(clock(i, 10)[1] for i in range(60)) == 19
    with pytest.raises(ValueError):
        clock(21, 11)
    assert before([2.0], 6) == 2.0
    assert before(np.arange(11), 1) == pytest.approx(10 - 50 / 30)
    assert segments(208, 50) == [(0, 50), (79, 129), (158, 208)]


@pytest.mark.parametrize("shape", [(20, 32), (10, 35), (20, 47)])
def test_temporal_and_typed_event(shape):
    torch.set_num_threads(1)
    net = TemporalAE(*shape)
    signal = torch.randn(2, *shape)
    assert net.encode(signal).shape == (2, 64)
    out = net(signal)
    assert out.shape == signal.shape
    out.mean().backward()
    assert net.enc[0].weight.grad.norm() > 0
    width = shape[0] * shape[1]
    model = Tiny(torch.zeros(76), torch.ones(76), payload=width).eval()
    x = torch.randn(2, 10, 76)
    p = (x, x > 0, x < 0, torch.zeros(2, 10, 1))
    args = (torch.ones(2, 256, dtype=torch.long), torch.zeros(2, 96, 128, 3), p)
    z = model(*args)[1]
    assert z.shape == (2, width)
    teacher = model(*args, signal.flatten(1), torch.zeros(2, 4, dtype=torch.long))[1]
    torch.testing.assert_close(z, teacher, rtol=1e-5, atol=1e-6)


def test_archived_latent_comparison():
    import json
    from pathlib import Path

    from scripts.summarize_latents import summarize

    root = Path("results/latent")
    s = summarize(root)
    assert json.loads((root / "summary.json").read_text()) == s
    assert (s["trials"], s["ticks"]) == (2256, 997797)
    assert len(s["kinds"]) == 9
    assert s["common_sim"]["n"] == 21 and s["common_factorial"]["n"] == 17
    assert all(r["n"] == 27 for r in s["closed"]["sim"].values())
    assert set(s["body_full"]["sim"]) == set(s["kinds"])
    assert all(r["n"] == 9 for r in s["body_full"]["sim"].values())
    for record in s["body_full"]["sim"].values():
        assert (
            record["complete"] + record["expired"] + record["tracker_fail"]
            == record["n"]
        )
    feedback = s["feedback"]["default"]
    assert feedback["online"] == feedback["exact"]
    assert feedback["pitch_online"]["complete"] == 9
    assert feedback["pitch_saved"]["complete"] == 0
