import itertools

import numpy as np
import pytest

from aoc.anchors import GAINS, absolute_joints, corrected, restore
from aoc.latent import KEY, absolute, interpolate
from scripts.select_anchor import KINDS, SEEDS, VAL, select


def test_clean_demonstration_identical_at_knots_and_after_interpolation():
    rng = np.random.default_rng(8)
    live = rng.normal(size=35)
    relative = rng.normal(size=(1, 29, 35))
    expected = absolute(interpolate(relative[:, KEY]), live[None])[0]
    labels = absolute_joints(relative, live[None])
    for mode, alpha, y in [
        ("current", None, relative),
        ("absolute", None, labels),
        ("previous", 0.25, relative),
        ("previous_q", 0.25, relative),
    ]:
        cmd, anchor = restore(interpolate(y[:, KEY])[0], live, live, mode, alpha)
        np.testing.assert_allclose(cmd, expected, atol=1e-12)
        np.testing.assert_equal(anchor, live)


def test_anchors_respond_to_joint_error_as_specified():
    prior = np.zeros(35)
    live = prior.copy()
    live[[2, 7]] = 1
    for mode, alpha, expected in [
        ("current", None, (1, 1)),
        ("absolute", None, (1, 0)),
        ("previous", 0.25, (0.25, 0.25)),
        ("previous_q", 0.25, (1, 0.25)),
    ]:
        cmd, _ = restore(np.zeros((29, 35)), live, prior, mode, alpha)
        np.testing.assert_allclose(cmd[0, [2, 7]], expected)
    np.testing.assert_equal(corrected(live, None, 0), live)
    with pytest.raises(ValueError):
        corrected(live, prior, -0.1)


def test_anchor_blends_yaw_on_short_arc_not_joint_angles():
    old = np.zeros(35)
    old[5:7] = np.deg2rad(179)
    fused = corrected(-old, old, 0.5)
    np.testing.assert_allclose(fused[5:7], [np.pi, 0], atol=1e-12)


def test_gain_selection_never_uses_test_or_control():
    batch = [
        {
            "ep": e,
            "kind": k,
            "seed": s,
            "gain": g,
            "mode": "previous",
            "split": "val",
            "oracle": False,
            "delay_ms": 100,
            "completed": g == 0,
            "ticks": 10 if g == 0 else (8 if g == 0.5 else 5),
            "planned": 10,
            "joint_rad": g,
        }
        for k, s, e, g in itertools.product(KINDS, SEEDS, VAL, (0, *GAINS))
    ]
    assert select(batch)["gain"] == 0.5
    batch[0]["split"] = "test"
    with pytest.raises(ValueError):
        select(batch)
