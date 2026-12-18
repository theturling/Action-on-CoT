import json

import numpy as np
import pytest
import torch

from aoc.anchors import absolute_joints
from aoc.codec import fit
from aoc.latent import KEY, future
from aoc.streams import Streams, histories, knots, records
from aoc.windows import prior_masks, windows


def demo():
    rng = np.random.default_rng(830)
    q = np.cumsum(rng.normal(size=(120, 36)) * 0.04, axis=0)
    yaw = np.linspace(2.95, 3.5, len(q))
    q[:, 3:7] = np.column_stack(
        (np.cos(yaw / 2), np.zeros((len(q), 2)), np.sin(yaw / 2))
    )
    return q.astype("f")


def test_parity_and_future_blindness():
    q = demo()
    hand = np.zeros((len(q), 12), "f")
    old = windows(q, hand, hand)
    old.update(ep=np.zeros(len(old["frame"])), split=np.zeros(len(old["frame"])))
    ix, ref = future(old)
    x, _ = knots(q, 30, old["frame"][ix])
    np.testing.assert_allclose(
        x, absolute_joints(ref[:, KEY], old["anchor"][ix]), atol=1e-5
    )
    c = fit(x, 8)
    c.update(mu=0.0, sd=1.0)
    a, _ = records(q, c)
    np.testing.assert_array_equal(a["frame"][::2][: len(ix)], old["frame"][ix])
    p = histories(a["body"], old["frame"][ix])
    np.testing.assert_allclose(p[0], old["prior"][ix], atol=1e-5)
    np.testing.assert_array_equal(
        p[1][:, :, :64], prior_masks(old["lag"][ix])[0][:, :, :64]
    )
    assert not p[1][:, :, 64:].any()
    q[7:, 7:] += 1.0
    b, _ = records(q, c)
    np.testing.assert_array_equal(histories(b["body"], [6])[0], p[0][:1])
    assert not np.allclose(a["z"][0], b["z"][0])


def test_stream_stride_and_boundaries(tmp_path):
    q = demo()
    x, _ = knots(q, 30, np.arange(6, 60, 3))
    c = fit(x, 8)
    c.update(mu=0.0, sd=1.0)
    a, _ = records(q, c)
    row = {
        "episode": 0,
        "events": len(a["z"]),
        "rgb": False,
        "split": "train",
        "task": "move",
        "fps": 30,
        "source": "g1",
    }
    (tmp_path / "index.jsonl").write_text(json.dumps(row))
    np.savez(tmp_path / "0.npz", **a)
    stream = Streams(tmp_path, hz=5, length=3, jitter=True, vision=False)
    np.testing.assert_array_equal(stream.windows["g1"][:2, 1], [0, 1])
    np.testing.assert_array_equal(stream.sequence(0, 1)["frame"], [9, 15, 21])
    with pytest.raises(ValueError):
        stream.sequence(0, len(a["z"]) - 4)
    with pytest.raises(ValueError):
        Streams(tmp_path, split="val", vision=False)
    with pytest.raises(ValueError):
        histories(a["body"], [0])


def test_staged_experts_match_reference_outputs_and_gradients():
    pytest.importorskip("transformers")
    from aoc.qwen import micro
    from aoc.qwen_memory import FrozenExperts

    torch.manual_seed(44)
    torch.set_num_threads(1)
    net = micro()
    ref = net.model.language_model.layers[0].mlp.experts
    bank = FrozenExperts(ref)
    h = torch.randn(19, 64, requires_grad=True)
    ix = torch.stack(
        [torch.zeros(19, dtype=torch.long), torch.arange(19) % 2 + 1], dim=1
    )
    w = torch.randn(19, 2, requires_grad=True)
    o = ref(h, ix, w)
    t = bank(h, ix, w)
    torch.testing.assert_close(o, t, atol=1e-6, rtol=1e-5)
    grad = torch.randn_like(o)
    o.backward(grad)
    first = h.grad.clone(), w.grad.clone()
    h.grad = w.grad = None
    t.backward(grad)
    torch.testing.assert_close(first[0], h.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(first[1], w.grad, atol=1e-6, rtol=1e-5)
    assert all(v.grad is None for v in bank.parameters())


def test_mixed_stream_causality_and_receipt():
    pytest.importorskip("transformers")
    from aoc.duplex import Duplex, pack
    from aoc.qwen import micro
    from aoc.qwen_memory import adapt, stage

    class Fake:
        @staticmethod
        def apply_chat_template(*args, **kw):
            return "task"

        @staticmethod
        def encode(text, **kw):
            return [23, 31]

        @staticmethod
        def convert_tokens_to_ids(s):
            return {
                "<|vision_start|>": 248053,
                "<|vision_end|>": 248054,
                "<|image_pad|>": 248056,
                "<|im_end|>": 248044,
            }[s]

    torch.manual_seed(7)
    torch.set_num_threads(1)
    net = micro()
    stage(net, "cpu")
    adapt(net)
    model = Duplex(
        net, {"mean": np.zeros(76, "f"), "std": np.ones(76, "f")}, "cpu"
    ).eval()
    p = np.zeros((3, 10, 76), "f")
    m = np.ones_like(p, dtype=bool)
    x = {
        "task": "move",
        "rgb": np.zeros((3, 96, 128, 3), np.uint8),
        "prior": (p, m, np.zeros_like(m), np.zeros((3, 10, 1), "f")),
    }
    with torch.no_grad():
        b = pack(Fake(), x, "cpu", 1)
        first = model(b)[0]
        x["rgb"][1:] = 255
        p[1:] = 3.0
        later = model(pack(Fake(), x, "cpu", 1))[0]
    assert first.shape == (3, 64) and b["query"][1] < b["speech"][0] < b["query"][2]
    torch.testing.assert_close(first[0], later[0], rtol=0, atol=1e-5)
    assert not torch.allclose(first[1:], later[1:])
    assert not net.get_input_embeddings()._forward_hooks


def test_replay_transport_exact_and_matched(tmp_path):
    from scripts.transfer_replay import attach, export

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    parts = tmp_path / "parts"
    frames = np.arange(6, 96, 3)
    r = {
        "episode": 0,
        "events": len(frames),
        "rgb": False,
        "split": "train",
        "task": "move",
        "fps": 30,
        "source": "g1",
    }
    for d in (src, dst):
        d.mkdir()
        (d / "index.jsonl").write_text(json.dumps(r))
        np.savez(
            d / "0.npz",
            frame=frames,
            body=np.zeros((100, 61), "f"),
            z=np.zeros((30, 64), "f"),
        )
    priors = np.zeros((3, 15, 10, 76), "f")
    priors[:, :, -1, 4] = np.arange(3)[:, None] + 1
    np.savez(src / "0.sim.npz", priors=priors, frames=frames[::2])
    export(src, parts)
    attach(dst, parts, False)
    s = Streams(dst, hz=5, jitter=True, length=4, sim=True, vision=False)
    np.testing.assert_array_equal(priors, s.sim[0])
    a = s.sample(np.random.default_rng(12), 1)
    b = s.sample(np.random.default_rng(12), 1, matched_clean=True)
    for key in ["frame", "z"]:
        np.testing.assert_array_equal(a[key], b[key])
    assert a["sim"] == b["paired_view"] and b["sim"] is None
    assert np.any(a["prior"][0] != b["prior"][0])
    f = parts / "0-0.npz"
    f.write_bytes(b"incomplete")
    with pytest.raises(ValueError):
        attach(dst, parts, False)


def test_real_horizons_and_early_emphasis():
    pytest.importorskip("transformers")
    from aoc.duplex import objective
    from aoc.latent import EXEC
    from scripts.probe_streams import measured

    q = np.zeros((70, 61))
    frame = np.array([6, 18])
    q[:, 0] = np.arange(len(q)) / 30.0
    q[:, 29] = 1.0
    x, _ = knots(demo(), 30, frame)
    x[:] = 0
    x[:, :, 6] = q[frame, None, 0] + (KEY + 1)[None, :] / 50.0
    m = measured(q, frame, x)
    assert m["model_400ms"] < 1e-6 and m["velocity_400ms"] < 1e-6
    assert KEY[6] + 1 == EXEC
    w = torch.ones(64)
    c = {"sd": w, "spread": w, "scale": torch.ones(35), "basis": torch.ones(350, 64)}
    output = (torch.ones(1, 64), torch.ones(1), None)
    target = torch.zeros(1, 64)
    _, m = objective(output, {}, target, c)
    _, e = objective(output, {}, target, c, early=True)
    torch.testing.assert_close(m["normalized_pose"], e["normalized_pose"])
