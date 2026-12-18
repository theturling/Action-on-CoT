import numpy as np
import pytest

from aoc.latent import KEY
from aoc.recovery import recovery_targets, schedule, validate_cache
from scripts.recovery_scores import sustained


def test_bridge_has_no_root_change_and_expires():
    knots = np.arange(350, dtype="f").reshape(1, 10, 35) / 100
    start = np.zeros((1, 29), "f")
    y = recovery_targets(knots, start, start + 2)
    np.testing.assert_array_equal(knots[:, :, :6], y[:, :, :6])
    np.testing.assert_array_equal(knots[:, KEY >= 19], y[:, KEY >= 19])
    diff = y[0, :, 7] - knots[0, :, 7]
    assert 0.34 < diff[0] <= 0.35
    assert np.all(np.diff(diff) <= 0)


def test_holdout_rejected_and_order_fixed():
    tr = np.arange(3)
    x = np.zeros((3, 10, 76), "f")
    validate_cache(tr, x, tr, "a", "a")
    for bad in ((tr + 1, x, "a"), (tr, x, "b"), (tr, x + 1, "a"), (tr[::-1], x, "a")):
        with pytest.raises(ValueError):
            validate_cache(bad[0], bad[1], tr, bad[2], "a")
    for a, b in zip(schedule(42, 10, 9), schedule(42, 10, 9), strict=True):
        assert a.shape == (600, 16)
        np.testing.assert_array_equal(a, b)


def test_return_requires_ten_consecutive_ticks():
    x = np.r_[np.zeros(9), 1.0, np.zeros(10)]
    assert sustained(x[:-1], 0.1) is None
    assert sustained(x, 0.1) == 11 / 50
