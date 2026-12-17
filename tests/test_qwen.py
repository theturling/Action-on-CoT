import pytest
import torch


def test_native_qwen_sensor_slots():
    pytest.importorskip("transformers")
    from aoc.qwen import QwenEvents, micro, patchify

    torch.manual_seed(1)
    torch.set_num_threads(1)
    net = QwenEvents(micro(), torch.zeros(76), torch.ones(76)).eval()
    rgb = torch.zeros((96, 128, 3), dtype=torch.uint8)
    rgb[:64] = 255
    patches, grid = patchify(rgb)
    assert patches.shape == (48, 1536)
    # Native multimodal types, two independent camera views, one PLE-aware input.
    ids = [248053] + [248056] * 12 + [248054, 10212]
    prompt = (ids + ids, patches.repeat(2, 1), torch.tensor([grid, grid]))
    p = torch.randn(1, 10, 76)
    prior = (p, torch.ones_like(p, dtype=torch.bool), p < 0, torch.zeros(1, 10, 1))
    z = torch.randn(1, 64)
    words = torch.tensor([[3618, 248046]])
    g, a, txt = net(prompt, prior, z, words)
    g0, a0, _ = net(prompt, prior)
    torch.testing.assert_close(g0[:, 0], g[:, 0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a0, a, atol=1e-5, rtol=1e-5)
    _, _, step = net(prompt, prior, history=[z, 3618])
    torch.testing.assert_close(txt[:, -1], step[:, 0], atol=1e-5, rtol=1e-5)
    (a.square().mean() + txt[:, -1, 0].mean()).backward()
    assert net.prior.proj.weight.grad.norm() > 0
    assert net.events.write.weight.grad.norm() > 0
    assert all(p.grad is None for p in net.base.parameters())
