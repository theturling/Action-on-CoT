"""Portable version of the frozen Qwen4 evaluation with CPU expert staging."""

import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from aoc.duplex import Duplex, pack
from aoc.grouped import features, reference_z
from aoc.qwen_memory import FrozenExperts, adapt, stage
from aoc.streams import sha256
from scripts.startup.cases import CODEC, D
from scripts.startup.experts import TiledExperts
from scripts.train_duplex import gpu_budget, model

CHECKPOINTS = {
    900: (
        "latest.pt",
        "44159db5ec2953a25130d44ce3c80009d8d97e9242139dd973780311dde624a3",
    ),
    5000: (
        "step-005000.pt",
        "3650b02b81bd5773dcf3467ce9a79c4cb9272af01d795f0ae5fc71450949475f",
    ),
}


def load_ck(step):
    name, digest = CHECKPOINTS[step]
    if sha256(D / name) != digest:
        raise ValueError("checkpoint changed")
    ck = torch.load(D / name, map_location="cpu", weights_only=True)
    assert ck["step"] == step and ck["meta"]["action_mode"] == "residual"
    for key, f in [
        ("index_hash", "index.jsonl"),
        ("codec_hash", "codec.npz"),
        ("stats_hash", "stats.npz"),
    ]:
        assert sha256(D / f) == ck["meta"][key]
    return ck


def guard(spare, flag):
    # Never take space from other jobs, including at phase boundaries.
    while not flag.wait(1):
        if torch.cuda.mem_get_info()[0] < spare * 2**30:
            print("EXIT free memory below shared floor", flush=True)
            os._exit(85)


class Qwen:
    def __init__(self, root, limit=9.6, spare=3.2):
        ck = load_ck(5000)
        m = ck["meta"]
        a = argparse.Namespace(**m["args"])
        a.weights = Path(root)
        a.limit_gib = limit
        a.spare_gib = spare
        a.data = D
        device = a.device
        assert not a.micro and device == "cuda" and torch.cuda.device_count() == 1
        self.flag = threading.Event()
        gpu_budget(a, True)
        self.a = a
        self.step = None
        self.count = 0
        threading.Thread(target=guard, args=(spare, self.flag), daemon=True).start()
        torch.manual_seed(a.seed)
        t = time.time()
        self.tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
        base = model(a)
        print("base loaded", round(time.time() - t, 2), flush=True)
        # No text generation in this experiment. Keep the unused LM output matrix on CPU.
        lm = base.lm_head
        base.lm_head = None
        try:
            mem = stage(base, device, 0)
        finally:
            base.lm_head = lm
        assert list(adapt(base, a.rank, a.blocks)) == m["layers"]
        self.net = net = Duplex(base, dict(np.load(D / "stats.npz")), device).eval()
        self.c = {k: torch.as_tensor(v, device=device) for k, v in CODEC.items()}
        net.action_mode = "residual"
        net.action_codec = self.c
        self.reload(5000)
        pin = 0
        # Memory checked independently of GPU. Pin only immutable, read-only banks.
        if os.getenv("PIN_RAM", "0") == "1":
            for l in net.modules():
                if isinstance(l, FrozenExperts):
                    free = int(
                        next(
                            x
                            for x in Path("/proc/meminfo").read_text().splitlines()
                            if x.startswith("MemAvailable:")
                        ).split()[1]
                    )
                    if free < 135 * 1024**2:
                        break
                    for p in l.bank.parameters():
                        assert p.device.type == "cpu" and not p.requires_grad
                        p.data = p.detach().pin_memory()
                        pin += p.numel() * p.element_size()
        print(
            "ready",
            torch.cuda.get_device_name(0),
            torch.__version__,
            mem,
            "pinned",
            pin,
            "s",
            round(time.time() - t, 1),
            flush=True,
        )

    @torch.no_grad()
    def reload(self, step):
        if step == self.step:
            return
        ck = load_ck(step)
        net = self.net
        params = {k: v for k, v in net.named_parameters() if v.requires_grad}
        assert set(params) == set(ck["params"])
        for k, v in params.items():
            v.copy_(ck["params"][k])
        self.step = step
        self.heads = {"base": net.head}

    @torch.no_grad()
    def encode(self, samples):
        gpu_budget(self.a)
        t = time.monotonic()
        device = "cuda"
        n = len(samples)
        # Preserve order and exact task layout if a shared card cannot fit this batch.
        oom = False
        try:
            h = features(self.net, self.tok, samples, device)[0]
        except torch.cuda.OutOfMemoryError:
            if n <= 1:
                raise
            oom = True
        if oom:
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            print("split batch", n, flush=True)
            left = self.encode(samples[: n // 2])
            right = self.encode(samples[n // 2 :])
            return tuple(torch.cat([x, y]) for x, y in zip(left, right))
        gate = self.net.gate(h).squeeze(-1).sigmoid()
        assert torch.isfinite(h).all()
        self.count += 1
        if self.count < 4 or self.count % 5 == 0:
            print(
                "batch",
                self.step,
                self.count,
                n,
                "s",
                round(time.monotonic() - t, 2),
                "MiB",
                round(torch.cuda.max_memory_allocated() / 2**20),
                "free",
                round(torch.cuda.mem_get_info()[0] / 2**20),
                flush=True,
            )
        return h, gate

    @torch.no_grad()
    def check(self, s):
        z, g, _ = self.net(pack(self.tok, s, "cuda", None))
        if os.getenv("TILE_BANKS", "1") == "1":
            for layer in self.net.base.model.language_model.layers:
                layer.mlp.experts = TiledExperts(layer.mlp.experts.bank).eval()
        h, gg = self.encode([s])
        q = torch.as_tensor(s["prior"][0][:, -1, :29], device="cuda")
        y = self.net.head(h[0]) + reference_z(q, self.c)
        print(
            "check",
            float((y - z).abs().max()),
            float((g.sigmoid() - gg[0]).abs().max()),
            flush=True,
        )
        torch.testing.assert_close(y, z, rtol=2e-4, atol=2e-5)

    @torch.no_grad()
    def decide(self, batch):
        samples, anchors, names = zip(*batch)
        h, gates = self.encode(samples)
        h = h[:, -1]
        gates = gates[:, -1]
        q = torch.as_tensor(np.stack(anchors), device=h.device)
        z = reference_z(q, self.c)
        residual = {k: m(h) for k, m in self.heads.items()}
        z = z + torch.stack(
            [residual.get(k, residual["base"])[i] for i, k in enumerate(names)]
        )
        assert torch.isfinite(z).all()
        return list(zip(z.cpu().numpy(), gates.tolist()))
