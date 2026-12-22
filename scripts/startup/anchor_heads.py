"""Factor paired supervision and skip connection on exactly the same frozen Qwen states."""

import copy
import json
import time

import numpy as np
import torch
from torch import nn

from aoc.grouped import decode, loss_terms, reference_z
from aoc.latent import KEY
from scripts.startup.cases import CODEC, PLAN, A, D, episodes
from scripts.startup.recovery import cache, training_order


def indices(split, keys, name, op):
    return [keys[f"{e}:{name}:{op}"] for e in episodes(split)]


@torch.no_grad()
def measure(net, offset, data, keys, codec, split):
    pred = decode(net(data["h"]) + offset, codec)[:, -1].cpu().numpy()
    out = {}
    for case in ("start", "after", "idle"):
        target = np.stack(
            [A[f"r{e}"][PLAN[e]["events"][case], KEY] for e in episodes(split)]
        )
        gt = target[:, 6, :2] * 100
        direction = gt / np.maximum(np.linalg.norm(gt, axis=1, keepdims=True), 1e-6)
        for mode in ("orig", "stall"):
            y = pred[indices(split, keys, case, mode)]
            x = y[:, 6, :2] * 100
            along = (x * direction).sum(1)
            dist = np.linalg.norm(x, axis=1)
            out[case + "_" + mode] = {
                "along_cm": float(along.mean()),
                "move_cm": float(dist.mean()),
                "err_cm": float(np.linalg.norm(x - gt, axis=1).mean()),
                "joint_rad": float(
                    np.sqrt(
                        np.mean((target[:, :, 6:] - y[:, :, 6:]) ** 2, axis=(1, 2))
                    ).mean()
                ),
                "along_5": int((along >= 5).sum()),
                "move_5": int((dist >= 5).sum()),
            }
    return out


def main():
    assert torch.cuda.device_count() == 1
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(
        1.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    assert torch.cuda.mem_get_info()[0] > 8 * 2**30
    t0 = time.monotonic()
    codec = {k: torch.as_tensor(v, device=dev) for k, v in CODEC.items()}
    trkeys, data = cache("train")
    held = {s: cache(s) for s in ["val", "test"]}
    for split in held:
        assert not set(episodes("train")).intersection(episodes(split))
    offset = reference_z(data["q"], codec)
    anchor = {s: reference_z(v[1]["q"], codec) for s, v in held.items()}
    results = []
    for seed in [42, 43, 44]:
        torch.manual_seed(seed)
        # Shared fresh initialization including the hidden layer, zero at the output.
        proto = nn.Sequential(nn.Linear(2048, 512), nn.SiLU(), nn.Linear(512, 64)).to(
            dev
        )
        nn.init.zeros_(proto[-1].weight)
        nn.init.zeros_(proto[-1].bias)
        order = training_order(seed, 1800, 48)
        for regime in ["clean", "recover"]:
            plan = torch.as_tensor(
                [
                    [
                        trkeys[p + ("stall" if regime == "recover" and use else "orig")]
                        for p, use in b
                    ]
                    for b in order
                ],
                device=dev,
            )
            for skip in [False, True]:
                net = copy.deepcopy(proto)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
                off = offset if skip else torch.zeros_like(offset)
                for count, ii in enumerate(plan, 1):
                    pred = net(data["h"][ii]) + off[ii]
                    lat, pose = loss_terms(pred, data["target"][ii], codec)
                    opt.zero_grad(set_to_none=True)
                    (lat + 0.5 * pose).backward()
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1, error_if_nonfinite=True
                    )
                    opt.step()
                    if count in (120, 640, 1800):
                        row = {
                            "seed": seed,
                            "training": regime,
                            "residual": skip,
                            "step": count,
                        }
                        for split, (keys, db) in held.items():
                            row[split] = measure(
                                net,
                                anchor[split] if skip else 0,
                                db,
                                keys,
                                codec,
                                split,
                            )
                        results.append(row)
                        assert torch.cuda.mem_get_info()[0] > 6 * 2**30
                print(seed, regime, skip, time.monotonic() - t0, flush=True)
    report = {
        "device": torch.cuda.get_device_name(),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "elapsed": time.monotonic() - t0,
        "rows": results,
    }
    (D / "anchor_heads.json").write_text(json.dumps(report, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
