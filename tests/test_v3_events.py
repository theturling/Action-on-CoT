"""Future hand changes affect offline selection only."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from aoc.v3_phases import LABEL
from scripts.g1v3.hand_events import (
    GROUPS,
    _accumulate,
    _aperture_errors,
    _summary,
    event_frames,
    hand_batch,
)


def recording(changes, frames=43, hand="Brainco", rgb=99):
    events = np.zeros(1 + len(changes), LABEL)
    events["tick"] = [2, *[frame // 3 for frame, _ in changes]]
    events["hand"] = [0, *[code for _, code in changes]]
    return {
        "simulated": False,
        "fps": 30,
        "hand_type": hand,
        "frames": frames,
        "rgb": ["data", 0, rgb],
        "offset_frame": 300,
        "changes": events,
    }


BOOK = SimpleNamespace(_span=lambda r: (r["changes"], 3))


@pytest.mark.parametrize(
    "code,k", [(1, 0), (2, 1), (3, 0), (4, 1), (5, 2), (6, 2), (7, 2), (8, 2)]
)
def test_400ms_is_inclusive_and_disjoint(code, k):
    row = recording([(18, code)])
    windows = event_frames(BOOK, row)
    assert windows == {group: ([6] if i == k else []) for i, group in enumerate(GROUPS)}
    assert not any(event_frames(BOOK, recording([(21, code)])).values())


def test_excludes_trailing_motion_and_checks_all_four_decisions():
    # A +100 ms code uses motion before the start, and is gone by +200 ms.
    assert not any(event_frames(BOOK, recording([(9, 1), (12, 0)])).values())
    # A code already active at frame 12 cannot count as a fresh onset.
    assert event_frames(BOOK, recording([(12, 2)], frames=76))["hand_close"] == [6]
    assert not any(event_frames(BOOK, recording([(12, 2)], frames=42)).values())
    assert not any(event_frames(BOOK, recording([(12, 2)], rgb=3)).values())
    assert not any(event_frames(BOOK, {"simulated": True}).values())
    # Both hands activate within 400 ms even if their onset times differ.
    b = recording([(12, 1), (15, 0), (18, 4)])
    assert event_frames(BOOK, b)["hand_both"] == [6]
    b = recording([(12, 1), (18, 2)])
    assert event_frames(BOOK, b)["hand_open"] == [6]


def test_stratification_and_no_extra_policy_features():
    rows = [
        recording([(12, code)], hand=h)
        for h in ("Brainco", "Inspire", "Dex1")
        for code in (1, 2, 5)
    ]
    rows.extend([{"simulated": True}, {"simulated": False, "rgb": None}])

    def example(r, t, kind):
        assert r["rgb"] and t == 6
        return (r["hand_type"], kind)

    c = SimpleNamespace(rows=rows, phases=BOOK, example=example)
    xs = hand_batch(c, 19, 4, 2, 9)
    assert xs == hand_batch(c, 19, 4, 2, 9)
    assert Counter(h for h, k in xs) == {"Brainco": 3, "Inspire": 3, "Dex1": 3}
    assert set(hand_batch(c, 19, 4, 2, 150)) == {
        (h, k) for h in ("Brainco", "Inspire", "Dex1") for k in GROUPS
    }
    assert all("phase" not in r for r in rows)
    with pytest.raises(ValueError, match="no RGB"):
        hand_batch(SimpleNamespace(rows=rows[-2:], phases=BOOK), 1, 1, 1, 1)


def test_aperture_errors_use_independent_masks_not_commands_or_thumb_axes():
    x = np.zeros((2, 25, 2, 7), "f")
    valid = np.ones_like(x, bool)
    x[1] = 8
    x[0, 7:, :, :2] = 10
    x[0, 7:, 0, 2:6] = 0.3
    x[0, 18, 0, 2:6] = 0.2
    x[0, 18, 1, 6] = 0.5
    valid[0, 18, 1, 2:4] = False
    e, ok = _aperture_errors(x, valid, "Brainco", np.array([6]))
    assert ok[0, -1].tolist() == [True, False]
    total = Counter()
    _accumulate(total, e, ok, np.array([[True, False]]))
    out = _summary(total, Counter())
    assert out["active_hold_mae_400ms"] == pytest.approx(0.2)
    assert out["active_peak_400ms"] == pytest.approx(0.3)
    e, ok = _aperture_errors(x, valid, "Dex1", np.array([6]))
    assert e[0, -1].tolist() == [0, 0.5]
    assert ok.all()


def test_group_probabilities_follow_square_root_of_start_counts():
    # An onset at frame 18 covers two legal starts (6,12). Two matching
    # spans therefore contribute four windows. A close at 12 covers one.
    rows = [recording([(18, 1)], frames=49) for _ in range(2)]
    rows.append(recording([(12, 2)]))
    c = SimpleNamespace(rows=rows, phases=BOOK, example=lambda r, t, k: k)
    hand_batch(c, 42, 1, 0, 1)
    groups, probabilities = c._hand_event_pool["Brainco"]
    weights = dict(zip(groups, probabilities, strict=True))
    assert weights == pytest.approx({"hand_open": 2 / 3, "hand_close": 1 / 3})
