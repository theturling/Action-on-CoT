"""Native micro-Qwen checks for the v3 model, independent of G1 recordings."""

import copy
import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

pytest.importorskip("transformers")
from aoc.duplex import pack
from aoc.grouped import features, generate_phase, joint_forward
from aoc.qwen import NAME, REV
from aoc.v3_model import CHANNELS, TARGETS, hand_losses, hand_metrics, summarize_hands
from scripts.g1v2.probe import prefix
from scripts.train_v2 import (
    SmokeTokenizer,
    avg_grads,
    check_pair,
    check_params,
    initialize,
    restore,
    setup,
    train_loss,
    validate,
)


def example(ids=(1, 3), visual=True):
    rng = np.random.default_rng(91)
    body = rng.normal(0, 0.1, (4, 10, 76)).astype("f")
    shape = (4, 10, 2, 7)
    valid = np.broadcast_to(CHANNELS[list(ids)], shape).copy()
    x = {
        "task": "Pick up the box.",
        "frame": np.arange(4),
        "ep": "e",
        "kind": "natural",
        "prior": (
            body,
            np.ones_like(body, bool),
            np.zeros_like(body, bool),
            np.zeros((4, 10, 1), "f"),
        ),
        "rgb": rng.integers(0, 255, (4, 32, 32, 3), np.uint8) if visual else None,
        "raw": np.zeros((4, 10, 35), "f"),
        "z": np.zeros((4, 64), "f"),
        "phase": ["Reach.", "Grip.", "Lift.", "Hold."],
        "hand_id": np.array(ids),
        "hand_prior": np.where(valid, rng.random(shape), np.nan).astype("f"),
        "hand_valid": valid,
    }
    for key, mask in TARGETS:
        x[key] = np.where(valid, rng.random(shape), np.nan).astype("f")
        x[mask] = valid.copy()
    return x


def model(v3=True, rank=0, world=1):
    torch.set_num_threads(1)
    torch.manual_seed(92)
    a = SimpleNamespace(
        seed=91,
        expert_mode="shard" if world > 1 else "cpu",
        device="cpu",
        smoke=True,
        v3=v3,
        vision_width=256,
        hand_weight=1.0,
        hand_cmd_weight=0.25,
        pair_weight=0.2,
        xy_weight=0.15,
    )
    net, tok, params = setup(
        a, rank, world, {"mean": np.zeros(76, "f"), "std": np.ones(76, "f")}
    )
    c = {
        "basis": torch.eye(350, 64),
        "scale": torch.ones(35),
        "spread": torch.ones(64),
        "mu": torch.zeros(64),
        "sd": torch.ones(64),
        "center": torch.zeros(350),
    }
    return net, tok, params, c, a


def test_camera_tokens_and_phase_position():
    from aoc import v3, v3_model

    assert v3.HAND_NAMES == v3_model.HAND_NAMES
    x = example()
    x["rgb"] = np.zeros((4, 240, 320, 3), np.uint8)
    tok = SmokeTokenizer()
    for width, n in ((128, 12), (256, 48), (320, 80)):
        p = pack(tok, x, "cpu", 2, vision_width=width)
        assert p["ids"].eq(248056).sum() == n * 4
        assert p["labels"].tolist() == [*tok.encode(x["phase"][2]), 248046]
        assert p["query"][2] < p["speech"][0] == p["action"][2]
        assert p["speech"][-1] < p["query"][3]


def test_adapter_transfer_strict_resume_and_causal_inputs(tmp_path):
    from safetensors.torch import save_file

    old, tok, old_params, _, _ = model(v3=False)
    net, _, params, codec, _ = model()
    path = tmp_path / "step5000.safetensors"
    metadata = {
        "base": NAME,
        "base_revision": REV,
        "step": "5000",
        "codec_sha256": "c",
        "stats_sha256": "s",
    }
    save_file(old_params, path, metadata=metadata)
    hashes = {"codec.npz": "c", "stats.npz": "s"}
    with pytest.raises(ValueError, match="step 5000"):
        initialize(params, path, dict(hashes, **{"stats.npz": "wrong"}), True)
    initialize(params, path, hashes, True)
    with pytest.raises(ValueError, match="keys"):
        restore(params, old_params)
    old.eval()
    net.eval()
    x = example()

    @torch.no_grad()
    def predict(item, at=None):
        return joint_forward(
            net, tok, [item], "cpu", codec, "residual", at, with_hands=True
        )

    with torch.no_grad():
        before = features(old, tok, [x], "cpu")[0]
        initial = features(net, tok, [x], "cpu")[0]
        torch.testing.assert_close(before, initial, rtol=0, atol=0)
        # Exercise nonzero branches, so leakage cannot be hidden by fresh zero heads.
        for head in (
            net.hands.to_slots,
            net.hands.feedback,
            net.hands.command,
            net.head[-1],
        ):
            head.weight.normal_(0, 0.01)
        z, _, _, _, hands = predict(x)
        p = prefix(x)
        assert set(p) == {"task", "rgb", "prior", "hand_prior", "hand_valid", "hand_id"}
        z0, _, _, _, hands0 = predict(p)
        torch.testing.assert_close(z[:, :1], z0, atol=1e-5, rtol=1e-4)
        for full, short in zip(hands, hands0, strict=True):
            assert full.shape == (1, 4, 10, 2, 7)
            torch.testing.assert_close(full[:, :1], short, atol=1e-5, rtol=1e-4)
        altered = copy.deepcopy(x)
        altered["phase"] = ["Unrelated."] * 4
        altered["hand_prior"][~altered["hand_valid"]] = 400
        for name in ("raw", "z", "hand_target", "hand_cmd_target"):
            altered[name].fill(np.nan)
        z2, _, _, _, hands2 = predict(altered)
        torch.testing.assert_close(z, z2)
        for full, pred in zip(hands, hands2, strict=True):
            torch.testing.assert_close(full, pred)
        # Training labels follow the selected action and cannot affect it.
        torch.testing.assert_close(predict(x, 0)[0][:, 0], predict(altered, 0)[0][:, 0])
        for name in ("hand_prior", "rgb", "prior", "task"):
            y = copy.deepcopy(x)
            if name == "task":
                y["task"] = "Stand still now."
            else:
                field = y[name][0] if name == "prior" else y[name]
                field[1:] = 0
            yhat = predict(y)[0]
            if name != "task":
                torch.testing.assert_close(z[:, :1], yhat[:, :1])
            assert not torch.equal(z[:, 1:], yhat[:, 1:]), name
        assert generate_phase(net, tok, [x], "cpu", 3) == generate_phase(
            net, tok, [altered], "cpu", 3
        )


def test_wait_shared_prefix_and_frozen_supervision():
    go = example()
    wait = copy.deepcopy(go)
    wait.update(task="Stand still.", kind="wait")
    wait["hand_prior"][1:] = wait["hand_prior"][0, -1]
    wait["hand_target"][:] = wait["hand_prior"][0, -1]
    wait["hand_cmd_valid"][:] = False
    wait["rgb"][1:] = wait["rgb"][0]
    check_pair([go, wait])
    for name, index in (
        ("hand_prior", (0, 0, 0, 0)),
        ("hand_prior", (1, 0, 0, 0)),
        ("hand_target", (0, 0, 0, 0)),
        ("hand_cmd_valid", (1, 0, 0, 0)),
        ("rgb", (1, 0, 0, 0)),
    ):
        bad = copy.deepcopy(wait)
        bad[name][index] = 1 if bad[name][index] != 1 else 0
        with pytest.raises(ValueError):
            check_pair([go, bad])


def test_masked_losses_metrics_and_all_absent_gradients():
    net, tok, params, c, a = model()
    empty = example((0, 0), visual=False)
    loss, log = train_loss(net, tok, [empty], c, a, 1, False)
    assert torch.isfinite(loss) and not log[-4:].any()
    loss.backward()
    assert avg_grads(params, 1) > 0
    assert all(not p.grad.any() for p in net.hands.parameters())
    x = example((2, 3), visual=False)
    x["hand_prior"].fill(0.25)
    x["hand_target"].fill(0.75)
    x["hand_cmd_valid"].fill(False)
    y = torch.zeros(2, 4, 10, 2, 7)
    predictions = (y, y)
    losses, counts = hand_losses(predictions, [x, empty])
    torch.testing.assert_close(losses, torch.tensor([0.7, 0.0]))
    assert counts.tolist() == [4 * 10 * 7, 0]
    rows = hand_metrics(predictions, [x, empty], export=False)
    report = summarize_hands(rows, "hand")
    assert report["mae"] == report["paired_mae"] == report["rmse"] == 0.75
    assert report["hold_mae"] == 0.5 and report["valid_windows"] == 1
    assert report["active_at_400ms"] == 8 and report["direction_recall_400ms"] == 0
    correct = hand_metrics((1 - y, y), [x, empty], False)
    assert summarize_hands(correct, "hand")["direction_recall_400ms"] == 1
    assert report["by_type"]["Dex1"]["valid_values"] == 40
    assert report["by_type"]["Inspire"]["valid_values"] == 240
    assert summarize_hands(rows, "hand_cmd")["mae"] is None
    x["hand_target_valid"][0, 0, 1, 0] = True
    with pytest.raises(ValueError, match="channel"):
        hand_losses(predictions, [x, empty])


def test_export_actual_predictions_and_decode_budget(tmp_path):
    import json

    net, tok, _, c, a = model()
    x = example(visual=False)
    a.out = tmp_path
    a.batch = 1
    a.evaluate = True
    a.val_batches = 2
    a.eval_pairs = 0
    a.language_batches = 1
    a.language_tokens = 3
    corpus = SimpleNamespace(batch=lambda *_: [x], n_pairs=0)
    report = validate(a, net, tok, c, corpus, 0, 1)
    rows = list(
        map(json.loads, (tmp_path / "predictions-0.jsonl").read_text().splitlines())
    )
    assert report["all"]["hand"]["valid_windows"] == len(rows) == 2
    assert report["phase"]["samples"] == 1
    assert rows[0]["target_phase"] == "Hold." and rows[0]["phase_at"] == 3
    assert "pred_phase" not in rows[1]
    assert rows[0]["pred_phase"] == tok.decode(rows[0]["pred_phase_ids"])
    assert len(rows[0]["pred_phase_ids"]) <= 3
    for row in rows:
        assert (
            np.shape(row["pred_hand"])
            == np.shape(row["pred_hand_cmd"])
            == (4, 10, 2, 7)
        )
        assert np.shape(row["pred_z"]) == (4, 64)
        assert np.array_equal(row["hand_target_valid"], x["hand_target_valid"])


def worker(rank, uri):
    dist.init_process_group(
        "gloo",
        init_method=uri,
        rank=rank,
        world_size=2,
        timeout=dt.timedelta(seconds=60),
    )
    try:
        net, tok, params, c, a = model(rank=rank, world=2)
        x = example((0, 0) if rank else (1, 3), visual=not rank)
        opt = torch.optim.SGD(params.values(), lr=0.01)
        initial = check_params(params, "cpu", 2)
        loss, log = train_loss(net, tok, [x], c, a, 1, False)
        assert log[-2:].tolist() == [280, 280]
        local, _ = hand_losses((torch.zeros(1, 4, 10, 2, 7),) * 2, [x])
        dist.all_reduce(local)
        expected = example()
        for i, (key, mask) in enumerate(TARGETS):
            t = torch.from_numpy(expected[key][expected[mask]])
            ref = torch.nn.functional.smooth_l1_loss(torch.zeros_like(t), t, beta=0.1)
            torch.testing.assert_close(local[i] / 2, ref)
        loss.backward()
        assert avg_grads(params, 2) > 0
        opt.step()
        assert check_params(params, "cpu", 2) != initial
        net.eval()
        assert len(generate_phase(net, tok, [x], "cpu", 2)) == 1
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="no CPU Gloo"
)
def test_two_rank_missing_labels_and_expert_exchange(tmp_path):
    torch.multiprocessing.spawn(
        worker, args=((tmp_path / "worker").as_uri(),), nprocs=2
    )


def test_smoke_resume_evaluate_and_probe(tmp_path, monkeypatch):
    """Isolate the trainer from the recording archive using the v3 reader contract."""
    import json
    import sys
    from types import ModuleType

    from scripts.g1v2 import probe
    from scripts.train_v2 import args, execute

    class Corpus:
        def __init__(self, root, split):
            self.codec = dict(np.load(root / "codec.npz"))
            self.rows = [
                {"episode": "e", "source": "fixture", "simulated": False, "start": [1]}
            ]
            self.pairs = self.physical_ids = []
            self.n_pairs = 0

        def example(self, row, frame, kind):
            return example(visual=False)

        def batch(self, seed, j, rank, batch):
            return [example(visual=False) for _ in range(batch)]

    reader = ModuleType("aoc.v3")
    reader.Corpus = Corpus
    reader.eye = lambda: "left"
    monkeypatch.setitem(sys.modules, "aoc.v3", reader)
    data = tmp_path / "data"
    data.mkdir()
    for name in ("v3.json", "index.jsonl"):
        (data / name).write_text("{}")
    np.savez(
        data / "codec.npz",
        basis=np.eye(350, 64, dtype="f"),
        scale=np.ones(35, "f"),
        spread=np.ones(64, "f"),
        sd=np.ones(64, "f"),
        mu=np.zeros(64, "f"),
        center=np.zeros(350, "f"),
    )
    np.savez(data / "stats.npz", mean=np.zeros(76, "f"), std=np.ones(76, "f"))
    common = ["--smoke", "--data", str(data)]

    def launch(out, steps, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train",
                *common,
                "--out",
                str(out),
                "--steps",
                str(steps),
                "--pair-every",
                "0",
                "--language-batches",
                "0",
                *extra,
            ],
        )
        execute(args(), 0, 1)

    out = tmp_path / "resume"
    full = tmp_path / "full"
    launch(out, 1, "--vision-width", "128")
    launch(out, 2, "--resume")
    launch(full, 2, "--vision-width", "128")

    def snapshot(folder):
        return json.loads((folder / "checkpoint.json").read_text())

    assert snapshot(out)["hash"] == snapshot(full)["hash"]
    with pytest.raises(ValueError, match="vision width"):
        launch(out, 3, "--resume", "--vision-width", "320")
    with pytest.raises(ValueError, match="training conditions"):
        launch(out, 3, "--resume", "--hand-weight", "2")
    evaluation = tmp_path / "eval"
    checkpoint = str(out / "latest.pt")
    launch(evaluation, 2, "--evaluate", checkpoint, "--split", "test")
    report = json.loads((evaluation / "evaluation.json").read_text())
    assert report["step"] == 2 and report["vision_width"] == 128
    assert report["all"]["hand"]["valid_windows"] == 2
    probes = tmp_path / "probe"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            *common,
            "--checkpoint",
            checkpoint,
            "--out",
            str(probes),
            "--draws",
            "20",
        ],
    )
    probe.main()
    report = json.loads((probes / "probe.json").read_text())
    assert report["vision_width"] == 128
    group = report["groups"]["body_start"]
    assert group["hands"]["fixed_hand"]["hand"]["valid_values"] == 70
    (data / "v3.json").write_text('{"schema":"different"}')
    with pytest.raises(ValueError, match="training conditions"):
        launch(out, 3, "--resume")
