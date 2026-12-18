import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aoc.anchors import restore
from aoc.latent import active_plan
from aoc.windows import prior_masks
from scripts.anchor_rollouts import Feedback, sim_prior
from scripts.summarize_anchors import matched_ticks, read_csv, summary


def test_live_sensors_only():
    lag = np.zeros((1, 10, 1), "f")
    for age in range(6):
        lag[0, 9 - age * 50 // 30] = age / 30
    valid, estimated = prior_masks(lag)
    fields = {
        k: torch.from_numpy(v)
        for k, v in [("valid", valid), ("estimated", estimated), ("lag", lag)]
    }
    hist = [np.r_[np.full(29, t / 50), [0.0, 0.0, -1.0]] for t in range(11)]
    x, mask, _, _ = sim_prior(hist, fields, 0)
    slots = mask[0, :, 0]
    assert slots.sum() == 6 and not mask[..., 58:61].any() and not mask[..., 64:].any()
    assert fields["valid"][0, -1, 64:].all()
    np.testing.assert_allclose(x[0, slots, 29:58], 1.0, atol=1e-6)
    np.testing.assert_allclose(x[0, slots, 0], np.arange(1, 7) / 30, atol=1e-6)
    assert not sim_prior(hist[:1], fields, 0)[0][..., 29:58].any()


def test_replanning_uses_applied_tick_not_pending_proposal():
    q = np.zeros(36)
    q[3] = 1
    sim = SimpleNamespace(data=SimpleNamespace(qpos=q))
    body = SimpleNamespace(fk=lambda ref, origin: np.zeros((1, 30, 240)))
    y = np.zeros((29, 35))
    y[:, 6] = np.arange(1, 30)
    fb = Feedback(body, "previous", 0.25, lambda k, h: y)
    payload = np.zeros((4, 29, 240))
    for t in range(21):
        fb.sense(t, sim, payload)
        if t == 10:
            assert fb.previous[6] == 10 and fb.issued[1][0, 6] == 8.5
        if t == 14:
            assert fb.previous[6] == 14
        if t == 20:
            assert fb.previous[6] == 17.5 and fb.issued[2][0, 6] == 14.125
        fb.applied(*active_plan(t, 5, set()))
    assert Feedback(body, "previous", 0.25, lambda k, h: y).previous is None


def test_yaw_control_only_changes_origin_heading():
    y = np.ones((29, 35))
    live = np.zeros(35)
    last = np.ones(35)
    prior, origin = restore(y, live, last, "absolute_yaw", 0.25)
    assert origin[5] == 0.75 and np.count_nonzero(origin) == 1
    np.testing.assert_allclose(prior[:, 6:], 1.0)
    np.testing.assert_equal(live, 0.0)


def test_archive_reproduces_and_matches_previous_baseline():
    root = Path("results/anchor")
    rows = read_csv(root / "episodes.csv")
    report = summary(rows, json.loads((root / "selection.json").read_text())["gain"])
    assert report == json.loads((root / "summary.json").read_text())
    assert (report["runs"], report["ticks"]) == (339, 663764)
    cases = [r for r in rows if r["condition"] == "main"]
    assert len(cases) == 54
    with pytest.raises(ValueError):
        matched_ticks(cases[:-1])
    limits = matched_ticks(cases)
    seconds = read_csv(root / "seconds.csv")
    for r in cases:
        assert r["matched_ticks"] == limits[r["seed"], r["ep"]]
        series = [
            s
            for s in seconds
            if all(s[k] == r[k] for k in ("kind", "mode", "seed", "ep"))
        ]
        assert len(series) == r["ticks"] // 50
        assert sum(s["paired"] for s in series) == r["matched_ticks"] // 50
        assert np.mean([s["joint_rad"] for s in series[:10]]) == pytest.approx(
            r["first10_joint_rad"]
        )
        if r["mode"] == "current":
            old_file = (
                Path("results/latent/body_full") / f"sim_{r['kind']}_{r['seed']}.json"
            )
            old = next(
                o for o in json.loads(old_file.read_text()) if o["ep"] == r["ep"]
            )
            assert all(r[k] == old[k] for k in r.keys() & old.keys())


def test_drift_is_unwrapped_at_50hz_and_requires_consecutive_exceedances():
    from scripts.summarize_anchors import drift_trace

    degrees = np.arange(1, 161) * 5.0
    wrapped = np.deg2rad((degrees + 180) % 360 - 180)
    xy = np.r_[np.ones(49), 0.5, np.ones(50), np.zeros(60)]
    angle, start = drift_trace(wrapped, xy)
    np.testing.assert_allclose(angle, degrees, atol=1e-9)
    assert start == 1.02
    assert drift_trace(wrapped[:99], xy[:99])[1] is None
