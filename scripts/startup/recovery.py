"""Paired head-only fine-tunes on real simulated lag vs aligned clean observations."""

import copy
import json

import numpy as np
import torch

from aoc.grouped import decode, loss_terms, reference_z
from scripts.startup.cases import PLAN, A, D, episodes


def cache(split, dev="cuda", step=5000):
    raw = dict(np.load(D / f"cache-{step}-{split}" / "features.npz"))
    lookup = {s: i for i, s in enumerate(raw.pop("key"))}
    assert all(
        int(s.split(":")[0]) in episodes(split) for s in lookup if ":natural:" not in s
    )
    return lookup, {k: torch.as_tensor(x, device=dev) for k, x in raw.items()}


def training_order(seed, steps, n=48):
    # Per step, each task has four matched windows, with one from each stratum.
    rng = np.random.default_rng(seed)
    sources = [
        [e for e in episodes("train") if PLAN[e]["source"] == s] for s in ("wbt", "box")
    ]
    assert n in (12, 24, 48)
    pool = np.random.default_rng([seed, 416])
    nested = [pool.permutation(src) for src in sources]
    plan = []
    for _ in range(steps):
        row = []
        for src, order in zip(sources, nested):
            for name in ["early", "start", "after", "idle"]:
                pick = rng.integers(len(src))
                # Keep the pre-registered full-pool order. Map each smaller draw to nested subsets.
                e = src[pick] if n == 48 else order[pick % (n // 2)]
                row.append((f"{e}:{name}:", rng.random() < 0.5))
        plan.append(row)
    return plan


def score(head, lookup, items, c):
    with torch.no_grad():
        z = reference_z(items["q"], c) + head(items["h"])
        ref = decode(items["target"], c)
        x = decode(z, c)
        metrics = {}
        for op in ("orig", "stall"):
            for name in ("start", "idle", "after"):
                idx = [
                    i for k, i in lookup.items() if k.endswith(":" + name + ":" + op)
                ]
                u = x[idx, -1, 6]
                v = ref[idx, -1, 6]
                metrics[f"{op}_{name}"] = {
                    "xy_cm": float((u[:, :2] - v[:, :2]).norm(dim=-1).mean() * 100),
                    "mag_cm": float(u[:, :2].norm(dim=-1).mean() * 100),
                    "joint": float(
                        (u[:, 6:] - v[:, 6:]).square().mean(-1).sqrt().mean()
                    ),
                }
    return metrics


@torch.no_grad()
def raw_scores(head, lookup, items, c):
    # No model choice or gradient depends on these held-out metrics.
    report = {}
    x = decode(reference_z(items["q"], c) + head(items["h"]), c)[:, -1, 6].cpu().numpy()
    for op in ("orig", "stall"):
        for case in ("start", "idle", "after"):
            ids = episodes("test")
            pred = x[[lookup[f"{e}:{case}:{op}"] for e in ids]]
            true = np.stack([A[f"r{e}"][PLAN[e]["events"][case], 19, :] for e in ids])
            diff = pred - true
            report[f"{op}_{case}"] = {
                "xy_cm": float(100 * np.linalg.norm(diff[:, :2], axis=-1).mean()),
                "move_cm": float(100 * np.linalg.norm(pred[:, :2], axis=-1).mean()),
                "joint": float(np.sqrt(np.mean(diff[:, 6:] ** 2, axis=-1)).mean()),
            }
    return report


def fit(qw, steps=120, seed=42, n=48, test=None, scaling=None, save=True):
    assert qw.step == 5000
    keys, items = cache("train")
    vk, val = cache("val")
    c = qw.c
    off = reference_z(items["q"], c)
    plan = training_order(seed, steps, n)
    hist = {"baseline": score(qw.net.head, vk, val, c)}
    heads = {}
    for mode in ("clean", "recover"):
        head = copy.deepcopy(qw.net.head).train()
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.01)
        states = {}
        for t, row in enumerate(plan, 1):
            ii = [
                keys[p + ("stall" if mode == "recover" and replay else "orig")]
                for p, replay in row
            ]
            torch.testing.assert_close(
                items["target"][ii],
                items["target"][[keys[p + "orig"] for p, _ in row]],
                atol=0,
                rtol=0,
            )
            pred = head(items["h"][ii]) + off[ii]
            z = items["target"][ii]
            lat, pose = loss_terms(pred, z, c)
            loss = lat + 0.5 * pose
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            if t in (20, 60, 120):
                states[t] = score(head, vk, val, c)
                if scaling is not None:
                    scaling.append(
                        {
                            "seed": seed,
                            "n": n,
                            "mode": mode,
                            "step": t,
                            "scores": raw_scores(head, *test, c),
                        }
                    )
        heads[mode] = head.eval()
        hist[mode] = states
    if n != 48 or not save:
        return heads
    dest = D / f"fit{seed}"
    dest.mkdir(exist_ok=True)
    for name, m in heads.items():
        torch.save(
            {k: v.detach().cpu() for k, v in m.state_dict().items()},
            dest / f"{name}.pt",
        )
    (dest / "val.json").write_text(json.dumps(hist, allow_nan=False, indent=1))
    return heads


def fit_all(qw, seeds=(42, 43, 44)):
    scaling = []
    lookup, db = cache("test")
    for seed in seeds:
        for n in (12, 24, 48):
            h = fit(qw, seed=seed, n=n, test=(lookup, db), scaling=scaling)
        if seed == 42:
            qw.heads.update(h)
        with torch.no_grad():
            preds = {
                m: (reference_z(db["q"], qw.c) + head(db["h"])).cpu().numpy()
                for m, head in h.items()
            }
        np.savez(D / f"fit{seed}" / "offline.npz", key=list(lookup), **preds)
    (D / "dose.json").write_text(json.dumps(scaling, allow_nan=False, indent=1))
    print("paired heads fitted", flush=True)
