import numpy as np
import pytest
import torch

from aoc.grouped import action_loss, action_output, decode, reference_z
from aoc.streams import project, unproject


def test_hold_projection_and_gradient():
    rng = np.random.default_rng(33)
    c = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in {
            "basis": rng.normal(size=(350, 64)) * 0.03,
            "center": rng.normal(size=350) * 0.05,
            "spread": rng.uniform(0.5, 2, 64),
            "scale": rng.uniform(0.3, 2, 35),
            "mu": rng.normal(size=64),
            "sd": rng.uniform(0.4, 2, 64),
        }.items()
    }
    ct = {k: torch.tensor(v) for k, v in c.items()}
    q = rng.normal(size=(2, 4, 29)).astype("f")
    hold = np.repeat(
        np.pad(q.reshape(-1, 29), ((0, 0), (6, 0)))[:, None, :], 10, axis=1
    )
    ref = project(hold, c).reshape(2, 4, 64)
    pred = reference_z(torch.tensor(q), ct)
    np.testing.assert_allclose(pred.numpy(), ref, atol=2e-6)
    np.testing.assert_allclose(decode(pred, ct).numpy(), unproject(ref, c), atol=2e-6)
    head = torch.nn.Linear(12, 64)
    h = torch.randn(2, 4, 12, requires_grad=True)
    out = action_output(head, h, torch.tensor(q), ct, "residual_xy")
    loss, terms = action_loss(out, pred, ct, "residual_xy")
    torch.testing.assert_close(
        loss, terms["latent"] + 0.5 * terms["pose"] + 0.2 * terms["xy"]
    )
    loss.backward()
    assert h.grad.norm() > 0


def test_grouped_sensors_and_causality():
    pytest.importorskip("transformers")
    from aoc.duplex import Duplex, pack
    from aoc.grouped import features
    from aoc.qwen import micro
    from aoc.qwen_memory import adapt, stage

    class Tok:
        def apply_chat_template(self, *args, **kwargs):
            return "test"

        def encode(self, x, **kwargs):
            return [1300 + i for i in range(2 if "Little" in x else 4)]

        def convert_tokens_to_ids(self, x):
            return {
                "<|image_pad|>": 248056,
                "<|vision_start|>": 248053,
                "<|vision_end|>": 248054,
                "<|im_end|>": 248046,
            }[x]

    torch.set_num_threads(1)
    torch.manual_seed(22)
    base = micro()
    stage(base, "cpu")
    adapt(base, 8, 1)
    net = Duplex(
        base, {"mean": np.zeros(76, "f"), "std": np.ones(76, "f")}, "cpu"
    ).eval()
    tok = Tok()

    def ex(i):
        prior = np.zeros((4, 10, 76), "f")
        prior[:, 9, 15:22] = i
        return {
            "task": "same",
            "rgb": np.full((4, 96, 128, 3), i * 200, np.uint8),
            "prior": (
                prior,
                np.ones_like(prior, bool),
                np.zeros_like(prior, bool),
                np.zeros((4, 10, 1), "f"),
            ),
        }

    xs = [ex(0), ex(1)]
    h, words, labels = features(net, tok, xs, "cpu", 1)
    assert len(labels) == len(words) == 8
    for j, x in enumerate(xs):
        z, _, _ = net(pack(tok, x, "cpu", 1))
        torch.testing.assert_close(net.head(h[j]), z, rtol=3e-4, atol=3e-5)
    # The existing one-stream evaluator must add the same causal reference exactly once.
    codec = {
        "scale": torch.ones(35),
        "spread": torch.ones(64),
        "mu": torch.zeros(64),
        "sd": torch.ones(64),
        "center": torch.ones(350) * 0.02,
        "basis": torch.randn(350, 64) * 0.1,
    }
    net.action_mode = "residual"
    net.action_codec = codec
    pred = net(pack(tok, xs[1], "cpu", 1))[0]
    wanted = action_output(
        net.head,
        h[1],
        torch.from_numpy(xs[1]["prior"][0][:, -1, :29]),
        codec,
        "residual",
    )
    torch.testing.assert_close(pred, wanted, rtol=3e-4, atol=3e-5)
    ys = [ex(0), ex(1)]
    ys[1]["prior"][0][1:] += 3
    ys[1]["rgb"][1:] = 0
    h2, _, _ = features(net, tok, ys, "cpu", 1)
    torch.testing.assert_close(h[0], h2[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h[1, 0], h2[1, 0], rtol=1e-5, atol=1e-5)
    (h.square().mean() + words.float().square().mean()).backward()
    assert net.prior.proj.weight.grad.norm() > 0


def test_motion_bins_and_raw_labels(tmp_path):
    import json

    from aoc.motion import Motion
    from aoc.streams import Streams, sha256

    src = tmp_path / "data"
    src.mkdir()
    events = 37
    t = np.arange(events) * 3 + 6
    q = np.arange(150, dtype="f")[:, None] * np.ones((1, 29), "f")
    body = np.pad(q, ((0, 0), (0, 32)))
    row = {
        "source": "wbt",
        "episode": 2,
        "task": "move",
        "fps": 30,
        "split": "train",
        "frames": len(q),
        "events": events,
        "rgb": False,
    }
    (src / "index.jsonl").write_text(json.dumps(row))
    np.savez(src / "2.npz", body=body, frame=t, z=np.zeros((events, 64), "f"))
    xy = np.zeros((events, 2), "f")
    xy[20:, 1] = 0.14
    np.savez(tmp_path / "motion.npz", **{"2": xy})
    (tmp_path / "motion.json").write_text(
        json.dumps(
            {
                "index_hash": sha256(src / "index.jsonl"),
                "motion_hash": sha256(tmp_path / "motion.npz"),
            }
        )
    )
    stream = Streams(src, split="train", hz=5, length=4, jitter=True, vision=False)
    m = Motion(tmp_path, stream)
    assert len(m.groups["wbt", 1]) + len(m.groups["wbt", 0]) == events - 6
    for ep, i in m.pool("wbt", 8, 42):
        r = m.labels(stream, ep, i)
        assert r["fast"] == (np.linalg.norm(r["xy"], axis=-1).mean() > 0.1)
        np.testing.assert_allclose(
            r["current"], stream.sequence(ep, i)["prior"][0][:, -1, :29]
        )
        np.testing.assert_allclose(r["raw"][:, 6], q[t[i + np.arange(4) * 2] + 12])
