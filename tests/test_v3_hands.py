import hashlib
import json
import zlib

import numpy as np
import pytest

from scripts.g1v3.hands import (
    build,
    decode_hand,
    encode_hand,
    hand_type,
    native_hand,
    to_native,
)
from scripts.g1v3.hands_audit import audit


@pytest.mark.parametrize("kind", ["Brainco", "Inspire", "Dex1"])
def test_roundtrip_and_masks(kind):
    d = 2 if kind == "Dex1" else 12
    state = np.random.default_rng(41).uniform(size=(40, d)).astype("f")
    cmd = 1 - state
    state[0, 0] = np.nan
    cmd[3, -1] = np.inf
    state[5, -1] = -10
    saved = encode_hand(state, cmd, kind)
    values, mask = native_hand(saved, kind)
    assert values.tobytes() == np.stack([state, cmd]).tobytes()
    assert not mask[0, 0, 0] and mask[1, 0, 0]
    assert mask[0, 3, -1] and not mask[1, 3, -1]
    assert not mask[0, 5, -1]
    data = decode_hand(saved, kind)
    assert set(data) == {"state", "cmd", "state_valid", "cmd_valid"}
    for i, key in enumerate(("state", "cmd")):
        v, ok = data[key], data[key + "_valid"]
        assert v.shape == ok.shape == (40, 12)
        assert np.isfinite(v).all() and not v[~ok].any()
        assert ok.sum() == mask[i].sum()
        native = to_native(v, kind)
        model = np.zeros((len(v), 2, 7), dtype="f")
        if kind == "Dex1":
            model[:, :, 6] = v[:, [0, 6]]
        else:
            model[:, :, :6] = v.reshape(-1, 2, 6)
        np.testing.assert_array_equal(to_native(model, kind), native)
        np.testing.assert_allclose(
            native[mask[i]], values[i][mask[i]], atol=5e-7, rtol=0
        )
    # An edit to future values cannot alter sensor values or masks in the prefix.
    changed = state.copy()
    changed[10:] = 0
    rerun = decode_hand(encode_hand(changed, cmd, kind), kind)
    for key in data:
        np.testing.assert_array_equal(data[key][:10], rerun[key][:10])


def test_named_order_and_polarity():
    state = np.arange(12, dtype="f").reshape(1, -1) / 12
    for kind, order in [
        ("Brainco", range(12)),
        ("Inspire", [4, 5, 3, 2, 1, 0, 10, 11, 9, 8, 7, 6]),
    ]:
        record = decode_hand(encode_hand(state, 1 - state, kind), kind)
        assert record["state_valid"].all()
        exp = (1 - state if kind == "Brainco" else state)[:, order]
        np.testing.assert_array_equal(record["state"], exp)
        np.testing.assert_allclose(record["cmd"], 1 - exp, atol=1e-7)
    x = np.array([[-0.14, 5.96], [0.0, 5.5]], dtype="f")
    r = decode_hand(encode_hand(x, x, "Dex1"), "Dex1")
    np.testing.assert_array_equal(np.flatnonzero(r["state_valid"][0]), [0, 6])
    np.testing.assert_array_equal(r["state"][:, [0, 6]], x / 5.5)
    assert r["state"][0, 0] < 0 and r["state"][0, 6] > 1
    assert hand_type("G1_WBT_SMPL_Dex1_pick") == "Dex1"
    assert hand_type("G1_WBT_Inspire_pick") == "Inspire"
    with pytest.raises(ValueError):
        hand_type("unsupported")


def test_reject_wrong_record():
    x = np.zeros((3, 12), "f")
    with pytest.raises(ValueError):
        encode_hand(x, x, "Dex1")
    payload = encode_hand(x, x, "Inspire")
    with pytest.raises(ValueError):
        decode_hand(payload, "Brainco")
    for bad in (payload[:-1], payload + b"extra", zlib.compress(b"bad"), b"\x00"):
        with pytest.raises((ValueError, zlib.error)):
            decode_hand(bad, "Inspire")


def test_aligned_build_and_audit(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    source = "G1_WBT_SMPL_Inspire_small"
    root = tmp_path / "raw"
    name = "data/chunk-000/file-000.parquet"
    path = root / source / name
    path.parent.mkdir(parents=True)
    n = 84
    x = np.arange(n * 12, dtype="f").reshape(n, 12) / (n * 12)
    c = x[::-1].copy()
    q = np.zeros((n, 36), "f")
    q[:, 8] = np.arange(n) / 100

    def fixed(v):
        return pa.FixedSizeListArray.from_arrays(pa.array(v.flatten()), v.shape[1])

    table = pa.table(
        {
            "episode_index": [23] * n,
            "frame_index": np.arange(n),
            "observation.state.robot_q_current": fixed(q),
            "observation.state.hand_state": fixed(x),
            "action.hand": fixed(c),
        }
    )
    pq.write_table(table, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {source: {"group": "wbt", "files": {name: [path.stat().st_size, digest]}}}
        )
    )
    sl = slice(8, 74)
    fp = hashlib.sha256(
        np.rint(q[sl, 7:].astype("d") * 10000).astype("<i2").tobytes()
    ).hexdigest()
    row = {
        "source": source,
        "episode": f"{source}/23",
        "original": 23,
        "original_frames": n,
        "frames": 66,
        "offset_frame": 8,
        "fps": 30,
        "group": "wbt",
        "simulated": False,
        "hash": fp,
    }
    index = tmp_path / "v2.jsonl"
    index.write_text(json.dumps(row) + '\n{"simulated":true}\n')
    out = tmp_path / "hands"
    build(root, lock, index, out, workers=1)
    entry = json.loads((out / "index.jsonl").read_text())
    assert entry["episode"] == row["episode"]
    blob = (tmp_path / entry["hand"][0]).read_bytes()
    native, ok = native_hand(blob, "Inspire")
    assert ok.all()
    np.testing.assert_array_equal(native, np.stack([x[sl], c[sl]]))
    report = tmp_path / "compare.json"
    audit(root, lock, index, tmp_path, report, 1)
    assert json.loads(report.read_text())["groups"]["Inspire/wbt"]["frames"] == 66
    index.write_text(json.dumps({**row, "offset_frame": 9}) + "\n")
    with pytest.raises(ValueError, match="alignment"):
        build(root, lock, index, tmp_path / "wrong", workers=1)
