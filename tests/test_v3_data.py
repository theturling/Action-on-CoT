from types import SimpleNamespace

import numpy as np
import pytest

from aoc.v3 import decode_latent, encode_latent, select_eye, unpack_hands
from scripts.train_v2 import samples


@pytest.mark.parametrize("hand", ["Brainco", "Inspire", "Dex1"])
def test_aligned_hand_windows(hand):
    q = np.repeat((np.arange(60, dtype="f") / 60)[:, None], 12, axis=1)
    ok = np.ones(q.shape, bool)
    inputs = {"state": q, "state_valid": ok, "cmd": 1 - q, "cmd_valid": ok}
    blob = encode_latent(inputs, hand)
    x, valid = decode_latent(blob, 60)
    assert x.shape == valid.shape == (2, 60, 2, 7)
    c = 6 if hand == "Dex1" else 2
    assert np.all(valid[..., c])
    assert not valid[..., 0 if hand == "Dex1" else 6].any()
    with pytest.raises(ValueError):
        decode_latent(blob + b"!", 60)
    t = np.arange(6, 30, 6)
    a = unpack_hands(x, valid, t, hand)
    assert a["hand_valid"][:, :, 0, c].sum() == 24
    np.testing.assert_allclose(a["hand_prior"][:, -1, 0, c], t / 60)
    np.testing.assert_allclose(a["hand_target"][:, 0, 0, c], (t + 0.6) / 60)
    np.testing.assert_allclose(a["hand_target"][:, 6, 0, c], (t + 12) / 60)
    np.testing.assert_allclose(a["hand_cmd_target"][:, 0, 0, c], 1 - t / 60)
    wait = unpack_hands(x, valid, t, hand, wait=True)
    np.testing.assert_allclose(wait["hand_target"][:, :, :, c], 0.1)
    assert not wait["hand_cmd_valid"].any()
    assert not wait["hand_cmd_target"].any()
    # All observations on the wait branch must survive future replacement.
    noisy = x.copy()
    noisy[:, 7:] += 3
    noisy[1] += 1
    changed = unpack_hands(noisy, valid, t, hand, wait=True)
    for name in wait:
        np.testing.assert_array_equal(changed[name], wait[name])
    live = unpack_hands(noisy, valid, t, hand)
    np.testing.assert_array_equal(live["hand_prior"][0], a["hand_prior"][0])
    assert np.any(live["hand_target"][0] != a["hand_target"][0])


def test_absent_sensors_are_masked():
    sample = unpack_hands(None, None, np.arange(4), "none")
    assert not any(v.any() for v in sample.values())
    select_eye({"simulated": True}, "right")


def test_hand_onset_sampler_preserves_pairs(monkeypatch):
    from scripts.g1v3 import hand_events

    a = SimpleNamespace(pair_every=4, seed=33, v3=True, hand_event_prob=1, batch=2)
    d = SimpleNamespace(
        phases=object(), pair=lambda *_: "pair", batch=lambda *_: "normal"
    )
    monkeypatch.setattr(hand_events, "hand_batch", lambda *_: "event")
    assert samples(a, d, 0, 0) == ("event", False)
    assert samples(a, d, 3, 0) == ("pair", True)
    a.hand_event_prob = 0
    assert samples(a, d, 0, 0) == ("normal", False)
