"""Optional standalone rerun of the matched head study on cached activations."""

import json
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from scripts.startup.cases import CODEC, D
from scripts.startup.inference import load_ck
from scripts.startup.recovery import cache, fit


def main():
    assert torch.cuda.device_count() == 1
    free, total = torch.cuda.mem_get_info()
    assert free > 5 * 2**30
    torch.cuda.set_per_process_memory_fraction(1.5 * 2**30 / total)
    ck = load_ck(5000)
    model = nn.Sequential(nn.Linear(2048, 512), nn.SiLU(), nn.Linear(512, 64))
    model.load_state_dict(
        {k[5:]: v for k, v in ck["params"].items() if k.startswith("head.")}
    )
    qw = SimpleNamespace(
        step=5000,
        net=SimpleNamespace(head=model.cuda().eval()),
        c={k: torch.as_tensor(v, device="cuda") for k, v in CODEC.items()},
    )
    scaling = []
    test = cache("test")
    db = test[1]
    from aoc.grouped import reference_z

    with torch.no_grad():
        y = qw.net.head(db["h"]) + reference_z(db["q"], qw.c)
        assert (y - db["z"]).abs().max() < 0.001
    for seed in [42, 43, 44]:
        for n in [12, 24, 48]:
            out = fit(qw, seed=seed, n=n, test=test, scaling=scaling, save=False)
            if n == 48 and (D / f"fit{seed}" / "offline.npz").exists():
                with torch.no_grad(), np.load(D / f"fit{seed}" / "offline.npz") as raw:
                    for k, h in out.items():
                        pred = h(db["h"]) + reference_z(db["q"], qw.c)
                        delta = np.abs(pred.cpu().numpy() - raw[k]).max()
                        print(seed, n, k, "repeat max abs", delta)
                        assert delta < 0.002
            assert torch.cuda.mem_get_info()[0] > 3 * 2**30
    (D / "dose.json").write_text(json.dumps(scaling, allow_nan=False, indent=1))
    print(
        torch.cuda.get_device_name(),
        len(scaling),
        torch.cuda.max_memory_allocated() / 2**20,
    )


if __name__ == "__main__":
    main()
