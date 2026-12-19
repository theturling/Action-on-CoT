"""Paired P0 probes on frozen, real Qwen4 observations. No test examples."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aoc.grouped import decode, loss_terms, metrics, reference_z


def read(out, pat, dev, n=None):
    rows = []
    for path in sorted(out.glob(pat + "-[0-9][0-9][0-9].npz")):
        with np.load(path) as f:
            rows.append({k: f[k] for k in f.files if k != "rate"})
    if not rows:
        raise ValueError(pat)
    return {
        k: torch.as_tensor(np.concatenate([r[k] for r in rows])[:n], device=dev)
        for k in rows[0]
    }


def cat(xs):
    return {k: torch.cat([x[k] for x in xs]) for k in xs[0]}


def init(initial, dev):
    head = nn.Sequential(nn.Linear(2048, 512), nn.SiLU(), nn.Linear(512, 64)).to(dev)
    ck = torch.load(initial / "latest.pt", map_location="cpu", weights_only=True)
    head.load_state_dict(
        {k[5:]: v for k, v in ck["params"].items() if k.startswith("head.")}
    )
    return head


def get_base(x, mode, c):
    if mode in ["warm", "zero"]:
        return torch.zeros_like(x["z"])
    return reference_z(x["current"], c)


def fit(template, train, val, c, mode, order, lr, checkpoints):
    head = copy.deepcopy(template)
    if mode != "warm":
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    off = get_base(train, mode, c)
    offv = get_base(val, mode, c) if val else None
    record = {}
    for i in range(len(order) + 1):
        if i in checkpoints:
            with torch.no_grad():
                x = val if val else train
                z = head(x["h"]) + (offv if val else off)
                record[i] = metrics(z, x, c)
                if not val:
                    record[i]["latent_mae"] = float((z - x["z"]).abs().mean())
                    record[i]["decoded_target_rmse"] = float(
                        (decode(z, c)[..., 6:] - decode(x["z"], c)[..., 6:])
                        .square()
                        .mean()
                        .sqrt()
                    )
        if i == len(order):
            break
        ix = order[i]
        z = head(train["h"][ix]) + off[ix]
        target = train["z"][ix]
        latent, pose = loss_terms(z, target, c)
        loss = latent + 0.5 * pose
        if mode == "residual_xy":
            # Two of the 35 pose channels carry planar travel; preserve displacement at 400ms.
            diff = decode(z, c)[..., 6, :2] - decode(target, c)[..., 6, :2]
            loss = loss + 0.2 * F.smooth_l1_loss(diff / 0.1, torch.zeros_like(diff))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
    return record


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/p0"))
    p.add_argument("--initial", type=Path, default=Path("runs/pilot/sft01-clean"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--middle", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    srcs = ["wbt", "box"]
    dev = a.device
    torch.manual_seed(42)
    if dev == "cuda":
        mem, total = torch.cuda.mem_get_info()
        if mem < 5 * 2**30:
            raise RuntimeError("probe needs free memory")
        torch.cuda.set_per_process_memory_fraction(2 * 2**30 / total)
    c = {
        k: torch.as_tensor(v, device=dev)
        for k, v in np.load(a.data / "codec.npz").items()
    }
    n = 8 if a.overfit else 160
    train = cat([read(a.out, src + "-train", dev, n) for src in srcs])
    h = init(a.initial, dev)
    assert len(train["h"]) == 2 * n and torch.equal(
        train["fast"], torch.arange(2 * n, device=dev) % 2 == 1
    )
    with torch.no_grad():
        torch.testing.assert_close(h(train["h"]), train["pred"], rtol=1e-4, atol=1e-5)
    if a.overfit:
        order = torch.arange(16, device=dev).expand(512, -1)
        result = {"keys": train["keys"].tolist()}
        for mode in ["warm", "zero", "residual"]:
            result[mode] = fit(
                h, train, None, c, mode, order, 1e-4, {0, 8, 32, 128, 256, 512}
            )
            print(
                mode,
                [
                    (i, round(m["all"]["joint"], 4), round(m["output_sd"], 4))
                    for i, m in result[mode].items()
                ],
                flush=True,
            )
        (a.out / "head16.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        return
    val = cat([read(a.out, src + "-val", dev) for src in srcs])
    assert len(set(val["keys"][:, 0].tolist())) == 56
    assert not set(train["keys"][:, 0].tolist()).intersection(
        val["keys"][:, 0].tolist()
    )
    meta = json.loads((a.out / "motion.json").read_text())
    rate = np.array([meta[k + "_train"]["rate"] for k in srcs])
    rows = []
    for seed in [42, 43, 44]:
        rng = np.random.default_rng(seed)
        task = rng.integers(2, size=(320, 1))
        pos = rng.integers(n // 2, size=(320, 8))
        u = rng.random((320, 8))
        for policy, threshold in (
            [("quarter", 0.25), ("third", 1 / 3)]
            if a.middle
            else [("natural", rate[task]), ("balanced", 0.5)]
        ):
            keys = task * n + pos * 2 + (u < threshold)
            order = torch.as_tensor(keys, device=dev)
            for mode in ["warm", "zero", "residual", "residual_xy"]:
                rec = fit(h, train, val, c, mode, order, 1e-4, {0, 80, 160, 320})
                rows.append(
                    {
                        "seed": seed,
                        "policy": policy,
                        "mode": mode,
                        "fast_rate": float(np.mean(keys % 2)),
                        "metrics": rec,
                    }
                )
                print(
                    seed,
                    policy,
                    mode,
                    *[
                        round(rec[320][name][k], 4)
                        for name, k in [
                            ("all", "joint"),
                            ("fast", "xy_error"),
                            ("slow", "xy_error"),
                        ]
                    ],
                    flush=True,
                )
    result = {
        "train": train["keys"].tolist(),
        "val": val["keys"].tolist(),
        "rows": rows,
    }
    (a.out / ("sampling-middle.json" if a.middle else "sampling.json")).write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    run()
