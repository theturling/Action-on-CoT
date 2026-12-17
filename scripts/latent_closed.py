"""Policy with logged images and simulated body prior. No simulated hand or camera."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from aoc.latent import absolute, before, hold, segments
from aoc.model import Tiny
from aoc.train import get_batch, load
from aoc.windows import orientation
from scripts.fit_latents import Codec, load_cases
from scripts.latent_rollouts import rollout
from scripts.mm_latent import Body


@torch.inference_mode()
def evaluate(
    b, a, fields, rows, episodes, path, kind, seed, variant, blocks, truncate=False
):
    static = kind == "static"
    c = Codec(path, "pca" if static else kind)
    model = Tiny(fields["mean"], fields["std"], payload=c.z.shape[1])
    if not static:
        ck = torch.load(
            path / f"{kind}_{seed}.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(ck["net"])
    model.eval()
    results = []
    for e in episodes:
        idx = np.flatnonzero(a["ep"] == e)
        for start, stop in segments(len(idx), blocks):
            ix = idx[start:stop]
            logrows = np.searchsorted(rows, a["rows"][ix])
            if not np.array_equal(rows[logrows], a["rows"][ix]):
                raise ValueError("bad camera join")
            p = a["anchor"][ix]
            truth = b.fk(absolute(a["ref"][ix, :10], p), p)
            gt = np.concatenate([truth[0, :1], truth[:, 1:].reshape(-1, 240)])
            plan = np.zeros(
                (len(ix), 20, 32) if c.mm else (len(ix), 29, 240),
                dtype="f" if c.mm else float,
            )
            history = []

            def sense(t, sim, plan, history=history, logrows=logrows, p=p):
                # Reuse the logged image/command at t only. No logged body state after reset in 'sim'.
                q = sim.data.qpos.copy()
                rpy, g = orientation(q[None, 3:7])
                history.append(np.r_[q[7:], g[0]])
                if t % 10:
                    return
                k = t // 10
                if static:
                    origin = np.r_[q[:3], rpy[0], q[7:]][None]
                    plan[k] = b.fk(np.repeat(origin[:, None], 29, axis=1), origin)[
                        0, 1:
                    ]
                    return
                batch, prior = get_batch(fields, [logrows[k]], "cpu", "full")
                x, mask, est, lag = prior
                # No fingers in the plant. Compare simulation and log with the same hand mask.
                mask[:, :, 64:] = False
                if variant in ("sim", "prior"):
                    for ago in range(6):
                        slot = 9 - (ago * 50 // 30)
                        past = before(history, ago)
                        prev = before(history, ago + 1)
                        x[0, slot, :29] = torch.from_numpy(past[:29])
                        x[0, slot, 29:58] = torch.from_numpy(
                            (past[:29] - prev[:29]) * 30
                        )
                        x[0, slot, 61:64] = torch.from_numpy(past[29:])
                gate, z, _ = model(batch["task"], batch["rgb"], (x, mask, est, lag))
                if gate[0, 0] <= 0:
                    return False
                y = c.unpack(z.numpy())
                if truncate:
                    y = hold(y[:, :20])
                if c.mm:
                    plan[k] = y[0]
                else:
                    origin = (
                        np.r_[q[:3], rpy[0], q[7:]][None]
                        if variant in ("sim", "anchor")
                        else p[k : k + 1]
                    )
                    plan[k] = b.fk(absolute(y, origin), origin)[0, 1:]

            m, _ = rollout(b, p[0], gt, plan, c.mm, 5, 0, sense=sense)
            results.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "ep": int(e),
                    "start": int(start),
                    "variant": variant,
                    "delay_ms": 100,
                    "yaw_deg": 0,
                    **m,
                }
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--variant", choices=["sim", "logged", "prior", "anchor"], default="sim"
    )
    parser.add_argument("--blocks", type=int, default=50)
    parser.add_argument("--truncate", action="store_true")
    args = parser.parse_args()
    if args.truncate and args.kind not in ("knots", "ae_ref", "pca_ref"):
        parser.error("truncate only applies to 29-step references")
    torch.set_num_threads(1)
    body = Body()
    a = load_cases(args.path)
    data = args.path.parent.parent / "data/mix"
    f, _, split, _ = load(data)
    d = np.load(data / "sft.npz")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.kind == "static" and args.variant != "sim":
        raise ValueError("static benchmark uses simulated anchors only")
    for seed in [None] if args.kind == "static" else args.seeds:
        results = evaluate(
            body,
            a,
            f,
            d["rows"],
            np.unique(d["ep"][split == 2]),
            args.path,
            args.kind,
            seed,
            args.variant,
            args.blocks,
            args.truncate,
        )
        name = f"{args.variant}_{args.kind}_{seed}"
        if args.truncate:
            for row in results:
                row["truncate"] = True
            name += "_hold"
        (args.out / (name + ".json")).write_text(
            json.dumps(results, allow_nan=False) + "\n"
        )
        print(name, len(results), sum(r["completed"] for r in results), flush=True)
