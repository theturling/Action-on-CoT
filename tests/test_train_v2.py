"""Small CPU checks for the v2 distributed trainer and action objective."""

import datetime as dt

import pytest
import torch
import torch.distributed as dist
from torch import nn

pytest.importorskip("transformers")

from aoc.qwen_memory import FrozenExperts
from scripts.train_v2 import ExpertShard, avg_grads


class _Bank(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 4
        self.act_fn = nn.SiLU()
        self.gate_up_proj = nn.Parameter(torch.randn(4, 12, 8) / 3)
        self.down_proj = nn.Parameter(torch.randn(4, 8, 6) / 3)


def _worker(rank, uri):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=uri,
        rank=rank,
        world_size=2,
        timeout=dt.timedelta(seconds=60),
    )
    try:
        torch.manual_seed(92)
        bank = _Bank()
        local = FrozenExperts(bank)
        torch.manual_seed(6 + rank)
        for destination in ("mixed", "rank0", "uneven"):
            counts = (1, 3) if destination == "uneven" else None
            sharded = ExpertShard(bank, rank, 2, "cpu", counts=counts)
            n = 301 + rank * 4
            x = torch.randn(n, 8, requires_grad=True)
            indices = torch.randint(4, (n, 2))
            indices[:, 0] = 0
            if destination == "rank0":
                indices[:, 1] = 1
            scores = torch.randn(n, 2, requires_grad=True)
            target = torch.randn(n, 8)
            expected = local(x, indices, scores)
            (expected * target).sum().backward()
            g1 = x.grad, scores.grad
            x.grad = scores.grad = None
            actual = sharded(x, indices, scores)
            (actual * target).sum().backward()
            g2 = x.grad, scores.grad
            torch.testing.assert_close(expected, actual)
            torch.testing.assert_close(g1, g2)
        p = nn.Parameter(torch.tensor([1.0]))
        p.grad = torch.tensor([0.25 + rank])
        avg_grads({"p": p}, 2)
        torch.testing.assert_close(p.grad, torch.tensor([0.75]))
        _mixed_rank_step(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="no CPU Gloo"
)
def test_two_rank_experts_and_gradients(tmp_path):
    torch.multiprocessing.spawn(
        _worker, args=((tmp_path / "worker").as_uri(),), nprocs=2
    )


def test_mmap_qwen_state_has_real_buffers(tmp_path):
    from scripts.train_v2 import cache_state, load_base, micro

    torch.set_num_threads(1)
    model = micro().eval()
    model.config.save_pretrained(tmp_path)
    ck = tmp_path / "cache.pt"
    torch.save(cache_state(model), ck)
    mapped = load_base(tmp_path, ck, rank=0).eval()
    assert not any(v.is_meta for v in [*mapped.buffers(), *mapped.parameters()])
    ids = torch.tensor([[9, 248044, 20, 47, 10]])
    with torch.no_grad():
        torch.testing.assert_close(
            mapped.model(input_ids=ids).last_hidden_state,
            model.model(input_ids=ids).last_hidden_state,
        )


def _examples():
    import numpy as np

    rng = np.random.default_rng(6)
    values = rng.uniform(-0.1, 0.1, (4, 10, 76)).astype("f")
    lag = np.zeros((4, 10, 1), "f")
    rgb = rng.integers(0, 255, (4, 32, 32, 3), dtype=np.uint8)
    out = []
    for k, task in enumerate(["Go.", "Keep still."]):
        body = values.copy()
        body[1:] *= k + 1
        raw = np.zeros((4, 10, 35), "f")
        raw[..., 0] = 0.12 * (1 - k)
        out.append(
            {
                "task": task,
                "kind": ("go", "wait")[k],
                "frame": np.arange(4),
                "ep": k,
                "prior": (
                    body,
                    np.ones_like(body, bool),
                    np.zeros_like(body, bool),
                    lag,
                ),
                "rgb": rgb.copy(),
                "raw": raw,
                "z": np.zeros((4, 64), "f"),
            }
        )
    return out


def test_mixed_tasks_batch_matches_single_and_prefix():
    from types import SimpleNamespace

    import numpy as np

    from aoc.grouped import features
    from scripts.train_v2 import check_pair, setup

    torch.set_num_threads(1)
    torch.manual_seed(31)
    net, tok, _ = setup(
        SimpleNamespace(smoke=True, device="cpu", expert_mode="cpu", seed=14),
        0,
        1,
        {"mean": np.zeros(76, "f"), "std": np.ones(76, "f")},
    )
    net.eval()
    with torch.no_grad():
        for visual in (True, False):
            xs = _examples()
            if not visual:
                for x in xs:
                    x["rgb"] = None
            check_pair(xs)
            h = features(net, tok, xs, "cpu")[0]
            single = torch.cat([features(net, tok, [x], "cpu")[0] for x in xs])
            torch.testing.assert_close(h, single, rtol=1e-4, atol=2e-5)
            xs[0]["prior"][0][1:] *= 9
            xs[0]["z"] += 1.0
            if visual:
                xs[0]["rgb"][1:] = 0
            changed = features(net, tok, xs, "cpu")[0]
            torch.testing.assert_close(h[:, 0], changed[:, 0])
            assert not torch.equal(h[:, 1:], changed[:, 1:])
            xs[0]["prior"][0][0] += 1.0
            with pytest.raises(ValueError):
                check_pair(xs)


def test_smoke_checkpoint_resume_evaluate(tmp_path, monkeypatch):
    import json
    import sys

    import numpy as np

    from aoc.v2 import compress
    from scripts.train_v2 import args, execute

    data = tmp_path / "data"
    data.mkdir()
    q = np.zeros((75, 36), dtype="f")
    q[:, 3] = 1.0
    q[:, 0] = np.maximum(np.arange(len(q)) - 6, 0) * 0.01
    buf = compress(q)
    (data / "p").write_bytes(buf)
    sample = {
        "source": "fixture",
        "task": "Move forward.",
        "fps": 30,
        "offset_frame": 0,
        "frames": len(q),
        "pose": ["p", 0, len(buf)],
        "simulated": False,
        "go": [6],
    }
    (data / "index.jsonl").write_text(
        "".join(
            json.dumps({**sample, "episode": i, "split": split}) + "\n"
            for i, split in enumerate(("train", "val", "test"))
        )
    )
    np.savez(data / "stats.npz", mean=np.zeros(76, "f"), std=np.ones(76, "f"))
    np.savez(
        data / "codec.npz",
        basis=np.eye(350, 64, dtype="f"),
        scale=np.ones(35, "f"),
        spread=np.ones(64, "f"),
        sd=np.ones(64, "f"),
        mu=np.zeros(64, "f"),
        center=np.zeros(350, "f"),
    )

    def launch(out, steps, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train_v2",
                "--smoke",
                "--data",
                str(data),
                "--out",
                str(out),
                "--steps",
                str(steps),
                "--pair-every",
                "2",
                *extra,
            ],
        )
        execute(args(), 0, 1)

    first, full = tmp_path / "incremental", tmp_path / "full"
    launch(first, 1)
    launch(first, 2, "--resume")
    launch(full, 2)

    def snapshot(root):
        return json.loads((root / "checkpoint.json").read_text())

    assert snapshot(first)["hash"] == snapshot(full)["hash"]
    last = tmp_path / "eval"
    launch(last, 2, "--evaluate", str(full / "latest.pt"), "--split", "test")
    report = json.loads((last / "evaluation.json").read_text())
    assert report["pairs"]["n"] == 1 and report["step"] == 2
    assert not (last / "latest.pt").exists()
    assert len((last / "predictions-0.jsonl").read_text().splitlines()) == 4


def _mixed_rank_step(rank):
    from types import SimpleNamespace

    import numpy as np

    from scripts.train_v2 import check_params, setup, train_loss

    torch.manual_seed(1)
    a = SimpleNamespace(
        smoke=True,
        device="cpu",
        expert_mode="shard",
        seed=14,
        pair_weight=0.2,
        xy_weight=0.15,
    )
    net, tok, params = setup(
        a, rank, 2, {"mean": np.zeros(76, "f"), "std": np.ones(76, "f")}
    )
    c = {
        "basis": torch.eye(350, 64),
        "scale": torch.ones(35),
        "spread": torch.ones(64),
        "mu": torch.zeros(64),
        "sd": torch.ones(64),
        "center": torch.zeros(350),
    }
    xs = _examples()
    if rank:
        for x in xs:
            x["rgb"] = None
    opt = torch.optim.SGD(params.values(), lr=0.01)
    sig = check_params(params, "cpu", 2)
    loss, _ = train_loss(net, tok, xs, c, a, 0, True)
    loss.backward()
    assert avg_grads(params, 2) > 0
    opt.step()
    assert check_params(params, "cpu", 2) != sig
