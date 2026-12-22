"""Checks for the target-only G1 phase stream."""

import hashlib
import json

import numpy as np
import pytest

from aoc.v2 import compress
from aoc.v3_phases import PhaseBook, lexicon, render
from scripts.g1v3.hands import encode_hand
from scripts.g1v3.phases_build import (
    _compute,
    audit,
    body_codes,
    encode,
    hand_codes,
    hand_for,
    pack,
    unpack,
    wrists,
)


def pose(n):
    q = np.zeros((n, 36), "f")
    q[:, 3] = 1
    return q


def test_wrist_origins_and_local_direction():
    # Independently evaluated with MuJoCo g1_amber.xml, at zero joint angles.
    np.testing.assert_allclose(
        wrists(np.zeros((1, 14)))[0],
        [[0.20373778, 0.14866142, 0.05123278], [0.20373778, -0.14865142, 0.05123278]],
        atol=1e-8,
    )
    q = pose(7)
    q[6:, 25] = 0.5
    assert body_codes(q, 30)[0].tolist() == [0, 6]
    q[6:, 32] = 0.5
    assert body_codes(q, 30)[0].tolist() == [0, 20]
    q[:, 3] = q[:, 6] = np.sqrt(0.5)
    q[6:, 1] = 0.1
    # World +y is forward after 90 degrees of yaw. Rigid translation of
    # the entire body must not create wrist motion relative to the torso.
    assert body_codes(q, 30)[0].tolist() == [1, 20]
    q[6:, 7:19] = 0.08
    assert body_codes(q, 30)[0].tolist() == [5, 20]
    q[:, 3:7] = 0
    with pytest.raises(ValueError, match="undefined pelvis"):
        body_codes(q, 30)


@pytest.mark.parametrize("hz", [30, 50])
def test_heading_wrap_onset_deceleration_and_future_invariance(hz):
    k = hz // 10
    q = pose(7 * k + 2)
    yaw = np.pi + np.linspace(-0.05, 0.05, len(q))
    q[:, 3] = np.cos(yaw / 2)
    q[:, 6] = np.sin(yaw / 2)
    q[4 * k :, 0] = -0.06
    events = body_codes(q, hz)
    assert events[:, 0].tolist() == [0, 0, 9, 9, 17, 17]
    cut = 4 * k + 1
    np.testing.assert_array_equal(body_codes(q[:cut], hz), events[:3])
    q[cut:, 7:] = 1.3
    q[cut:, 1] = 4.0
    np.testing.assert_array_equal(body_codes(q, hz)[:3], events[:3])


def test_state_only_hand_masks_polarity_and_opposing_motion():
    state = np.full((13, 12), 0.5)
    state[6:, 2:6] = 0.8
    state[6:, 8:12] = 0.2
    valid = np.ones_like(state, dtype=bool)
    obs = {"state": state, "state_valid": valid, "cmd": 1 - state}
    assert hand_codes(obs, "Brainco").tolist() == [7, 7, 0]
    # Ignore thumb motion, command, invalid samples and future state.
    obs["cmd"][:] = 100
    state[:, 1] = np.arange(len(state))
    state[7:] = 0
    assert hand_codes(obs, "Inspire")[0] == 7
    valid[3, 2:4] = False
    assert hand_codes(obs, "Inspire")[0] == 4
    valid[4, 8:10] = False
    assert hand_codes(obs, "Inspire")[0] == 0
    assert hand_codes(obs, "Dex1")[0] == 0
    state[6, 0] = 0
    state[6, 6] = 1
    assert hand_codes(obs, "Dex1")[0] == 8


def test_tentative_purpose_requires_task_and_motion():
    words = lexicon()
    assert render(words, "wave", 0, 22, 0)[1] == ""
    assert render(words, "clap", 0, 22, 0) == (
        "I bring my wrists together, possibly to clap.",
        "clap",
        "tentative_goal",
    )
    assert render(words, "Pick up the cup", 0, 0, 0)[1] == ""
    assert render(words, "Pick up the cup", 0, 0, 2)[1] == "grasp"
    assert render(words, "Place the cup", 0, 0, 1)[1] == "release"
    assert render(words, "Pick up the cup", 0, 0, 1)[2] == "task_context"
    values = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]], "u1")
    table = encode(values)
    assert table["tick"].tolist() == [2, 3, 4]
    np.testing.assert_array_equal(unpack(table, len(values)), values)


def test_end_to_end_two_rates_and_command_branches(tmp_path):
    base = tmp_path.resolve()
    (base / "hands").mkdir()
    rows = []
    for i, hz in enumerate([30, 50]):
        q = pose(hz)
        q[:, 8] = i
        q[3 * (hz // 10) :, 0] = 0.08
        path = f"pose{i}.bin"
        (base / path).write_bytes(compress(q))
        rows.append(
            {
                "episode": f"G1/{i}",
                "offset_frame": 300,
                "frames": len(q),
                "fps": hz,
                "split": "train",
                "group": "v3" if i else "wbt",
                "simulated": bool(i),
                "hash": hashlib.sha256(
                    np.rint(q[:, 7:] * 10000).astype("<i2")
                ).hexdigest(),
                "task": "Pick up the cup",
                "pose": [path, 0, (base / path).stat().st_size],
            }
        )
    r, s = rows
    raw = np.zeros((30, 12), "f")
    raw[6:, 2:6] = 0.4
    blob = encode_hand(raw, 1 - raw, "Brainco")
    (base / "hands/0.bin").write_bytes(blob)
    h = {**r, "hand_type": "Brainco", "hand": ["hands/0.bin", 0, len(blob)]}
    (base / "hands/index.jsonl").write_text(json.dumps(h) + "\n")
    with pytest.raises(ValueError, match="alignment"):
        hand_for(base, r, {**h, "offset_frame": 0})
    with pytest.raises(ValueError, match="pose mismatch"):
        _compute((base, [{**r, "hash": "0" * 64}]))
    _compute((base, rows)).tofile(base / "body.bin")
    np.concatenate([hand_for(base, r, h), hand_for(base, s, None)]).tofile(
        base / "hand.bin"
    )
    root = base / "phases"
    pack(rows, base, root, {})
    audit(rows, base, root, base, base)
    b = PhaseBook(root)
    assert b.describe(r, 5)["confidence"] == "insufficient"
    assert b.describe(r, 8)["observed_frame"] == 6
    assert b.describe(r, 8)["hand"] == 2
    assert b.describe(r, 8)["base"] == 0
    assert b.describe(r, 9)["base"] == 9
    assert b.describe(s, 14)["observed_frame"] == 10
    assert b.describe(s, 15)["base"] == 9
    assert b.describe(s, 15)["hand"] == 0
    assert len({b.text(r, 8, j) for j in range(3)}) == 3
    assert b.labels(r, [7, 9]) == [b.text(r, t) for t in [7, 9]]
    for k in ("go", "wait"):
        # A counterfactual has neither the original prompt nor a trajectory.
        bare = {"frames": 30}
        first = b.labels(bare, [6, 12, 18, 24], kind=k)
        assert first == b.labels(r, [6, 12, 18, 24], kind=k)
        assert len(set(first)) == 4
        assert b.describe(bare, 9, kind=k)["confidence"] == "intent_only"
    with pytest.raises(IndexError):
        b.text(r, 30)
    with pytest.raises(ValueError, match="clock"):
        b.text({**r, "fps": 50}, 10)


def test_exact_instruction_intent_and_abstention():
    words = lexicon()
    cup = "Walk over to the sink, pick up the cup, carry it to the dishwasher, place the cup inside the dishwasher, then close the dishwasher door."
    assert render(words, cup, 0, 8, 0) == (
        "I reach with my right arm to pick up the cup.",
        "pick up the cup",
        "task_intent",
    )
    assert (
        render(words, cup, 0, 0, 1)[0]
        == "I open my left hand to put the cup in the dishwasher."
    )
    assert render(words, cup, 0, 0, 4)[0] == "I close my right hand to grasp the cup."
    assert render(words, cup, 5, 0, 0)[2] != "task_intent"  # Two places, route unknown.
    assert render(words, cup, 0, 8, 7)[2] != "task_intent"  # Opposing hand evidence.
    assert render(words, cup, 0, 8, 0, 1)[2] == "tentative_goal"
    assert render(words, cup + " Then collect the plate.", 0, 8, 0)[2] != "task_intent"
    assert (
        render(words, "Put cup on coaster put tape in drawer.", 0, 8, 0)[2]
        != "task_intent"
    )
    assert (
        render(words, "Wipe mirror with pink towel.", 0, 3, 0)[1] == "wipe the mirror"
    )
    assert (
        render(
            words, "Walk to shelf, organize misplaced goods, keep shelf neat.", 5, 0, 0
        )[1]
        == "approach the shelf"
    )
