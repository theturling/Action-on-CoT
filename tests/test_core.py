import asyncio
import time
from dataclasses import replace

import numpy as np
import torch

from aoc.codec import dequantize, quantize
from aoc.model import Tiny, action_loss, event_loss
from aoc.posttrain import Outcome, reward, rloo
from aoc.proprio import Prior, Reading, sample_window
from aoc.stream import Duplex, Plan, Queue
from aoc.windows import prior_masks, split, windows
from scripts.idle_gpu import idle


def test_causal_history_and_target_time():
    q = np.zeros((40, 36), dtype="f")
    q[:, 3] = 1
    q[:, 7] = np.arange(40) / 30.0
    h = np.zeros((40, 12), dtype="f")
    a = windows(q, h, h)
    np.testing.assert_allclose(a["target"][0, :, 6], np.arange(1, 21) / 50, atol=1e-6)
    q[7:, 7] += 10
    h[7:] = 1
    b = windows(q, h, h)
    assert np.array_equal(a["prior"][0], b["prior"][0])
    assert not np.array_equal(a["target"][0], b["target"][0])
    valid, est = prior_masks(a["lag"])
    assert valid[0, :, 0].sum() == 6
    assert not valid[:, :, 58:61].any() and est[0, -1, 29]
    assert list(map(split, [0, 7, 8, 9, 10])) == [0, 0, 1, 2, 0]


def test_arrival_and_null():
    x = torch.randn(76)
    mask = torch.ones(76, dtype=torch.bool)
    r = Reading(0, 200, 201, x, mask, ~mask)
    a = sample_window([r], 0, 200, 210)
    b = sample_window(
        [r, replace(r, episode=1), replace(r, ready=211), replace(r, capture=201)],
        0,
        200,
        210,
    )
    assert all(torch.equal(i, j) for i, j in zip(a, b))
    prior = Prior(torch.zeros(76), torch.ones(76), d_model=64)
    p = prior(*[v[None] for v in sample_window([], 0, 200, 210)])
    assert p.shape == (1, 4, 64) and torch.isfinite(p).all()


def test_write_is_causal():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    p = torch.randn(2, 10, 76)
    stats = (torch.zeros(76), torch.ones(76))
    model = Tiny(*stats).eval()
    args = (
        torch.randint(0, 256, (2, 256)),
        torch.randint(0, 255, (2, 96, 128, 3)),
        (p, p > 0, p < 1, torch.zeros(2, 10, 1)),
    )
    labels = torch.tensor([[99, 117, 112, 256], [98, 111, 120, 256]])
    g, z, words = model(*args, torch.randn(2, 64), labels)
    _, prefix, _ = model(*args)
    torch.testing.assert_close(z, prefix, rtol=1e-5, atol=1e-6)
    loss = event_loss(g, words, labels) + action_loss(
        z, torch.zeros_like(z), "continuous"
    )
    loss.backward()
    for param in (
        model.prior.proj.weight,
        model.events.write.weight,
        model.vision[0].weight,
        model.events.predict[-1].weight,
    ):
        assert param.grad.norm() > 0


def test_pq():
    table = np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]])
    z = np.array([[1.0, 1.0, 2.0, 2.0]])
    np.testing.assert_array_equal(dequantize(quantize(z, table), table), z)


def test_queue_fence_preview_and_expiry():
    q = Queue()
    p = Plan(0, 0, 1, np.ones((20, 47)))
    assert not q.offer("<action>text</action>")
    assert not q.offer(replace(p, refs=np.full((20, 47), np.nan)))
    assert q.offer(p)
    p.refs[:] = 9
    assert q.pop()[0, 0] == 1
    assert not q.offer(p)
    q.interrupt()
    assert q.pop() is None
    q.interrupt(False)
    assert not q.offer(p)
    assert q.offer(Plan(q.epoch, q.now, 3, p.refs))
    for _ in range(20):
        assert q.pop().shape == (10, 47)
    assert q.pop() is None and q.padded == 9
    assert not q.offer(Plan(q.epoch, q.now - 16, 4, p.refs))


def test_inflight_stop():
    async def go():
        def worker(_):
            time.sleep(0.03)
            return np.ones((20, 47))

        live = Duplex(worker)
        job = asyncio.create_task(live.infer())
        live.ingest(0, "obs")
        await asyncio.sleep(0.002)
        live.interrupt()
        for _ in range(100):
            if live.log:
                break
            await asyncio.sleep(0.005)
        assert not live.log[0]["accepted"] and live.queue.pop() is None
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)

    asyncio.run(go())


def test_rloo_excludes_unconsumed():
    x = torch.zeros(2, 2, requires_grad=True)
    mask = torch.tensor([[True, False], [True, True]])
    a, b = Outcome(True), Outcome(True, ignored_stop=True)
    assert reward(b) < reward(Outcome(False)) < reward(a)
    loss, _ = rloo(x, x.detach(), mask, [a, b])
    loss.backward()
    assert x.grad[0, 0] < 0 and x.grad[1, 0] > 0 and x.grad[0, 1] == 0


def test_gpu_gate():
    free = {"used_mib": 3, "util": 0, "has_process": False}
    taken = {**free, "has_process": True}
    assert idle([{"1": free, "0": free}, {"1": free, "0": taken}]) == ["1"]
