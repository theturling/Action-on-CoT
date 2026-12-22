"""Factorial probe on identical Qwen4 frozen features, paired task and motion bins."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.probe_motion import cat, fit, init, read

D = Path("runs/cause")
S = D / "scale"
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(
    1.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory
)
torch.manual_seed(42)
c = {k: torch.as_tensor(v, device=dev) for k, v in np.load(D / "codec.npz").items()}
tr = cat([read(S, s + "-train", dev) for s in ("wbt", "box")])
val = cat([read(S, s + "-val", dev) for s in ("wbt", "box")])
head = init(S, dev)
assert tr["h"].shape == (320, 4, 2048) and len(val["h"]) == 112
assert not set(tr["keys"][:, 0].tolist()) & set(val["keys"][:, 0].tolist())
assert torch.equal(tr["fast"], torch.arange(320, device=dev) % 2 == 1)
with torch.no_grad():
    torch.testing.assert_close(head(tr["h"]), tr["pred"], rtol=1e-4, atol=1e-5)
out = []
start = time.time()
print(torch.cuda.get_device_name(0), flush=True)
for seed in (42, 43, 44):
    rng = np.random.default_rng(seed)
    pools = np.stack(
        [
            rng.permutation(np.arange(80) * 2 + t * 160 + f)
            for t in (0, 1)
            for f in (0, 1)
        ]
    )
    u = rng.random((640, 8))
    bins = np.broadcast_to([0, 0, 0, 1, 2, 2, 2, 3], u.shape)
    for n in (32, 128, 320):
        ix = pools[bins, (u * (n // 4)).astype(int)]
        order = torch.as_tensor(ix, device=dev)
        for mode in ("zero", "residual"):
            res = fit(head, tr, val, c, mode, order, 1e-4, {40, 160, 640})
            row = {
                "seed": seed,
                "n": n,
                "mode": mode,
                "episodes": len(torch.unique(tr["keys"][order, 0])),
                "result": res,
            }
            out.append(row)
            print(
                seed,
                n,
                mode,
                [round(r["all"]["joint"], 4) for r in res.values()],
                flush=True,
            )
            if torch.cuda.mem_get_info()[0] < 32 * 2**30:
                raise RuntimeError("headroom")
(D / "scaleprobe.json").write_text(
    json.dumps(
        {
            "device": torch.cuda.get_device_name(0),
            "peak": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "sec": time.time() - start,
            "rows": out,
        },
        indent=1,
        allow_nan=False,
    )
)
