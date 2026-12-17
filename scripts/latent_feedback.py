"""Isolate online torso feedback from codec distortion on the same reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from deploy.sim2sim import obs

from aoc.latent import KEY, absolute, clock, interpolate, segments
from scripts.fit_latents import load_cases
from scripts.latent_rollouts import rollout
from scripts.mm_latent import Body


def probe(b, a, ix, mode):
    p = a["anchor"][ix]
    truth = b.fk(absolute(a["ref"][ix, :10], p), p)
    gt = np.concatenate([truth[0, :1], truth[:, 1:].reshape(-1, 240)])
    st = b.fk(absolute(interpolate(a["ref"][ix][:, KEY]), p), p)
    payload = st[:, 1:]

    def sim(x, native=False, **kw):
        return rollout(b, p[0], gt, x, native, 5, 0, **kw)

    if mode in ("refresh2", "refresh5", "refresh10"):
        # Native labels conditioned on the current reference anchor have no
        # rotational residual. This diagnostic holds a periodically observed one.
        stride = int(mode[7:])
        return {mode: sim(payload, refresh=stride)[0]}
    if mode == "pitch_online":
        return {mode: sim(payload, pitch=1.0)[0]}
    if mode == "labels":
        # Rule out batch-dependent encoding and the normalize/undo step.
        raw = np.zeros_like(a["keys"][ix])
        diffs = []
        for t in range(len(gt) - 1):
            k, j = clock(t, 5)
            goal = obs.goal_motion(payload[k, j : j + 10], st[k, j, 128:132])
            raw[k, j] = b.encode(goal[None])[0]
            diffs.append(abs(raw[k, j] - a["keys"][ix[k], j]).max())
        run, _ = sim(raw, True)
        run["max_abs_batch_delta"] = float(max(diffs))
        return {mode: run}
    online, trace = sim(payload, save=True)
    if not online["completed"]:
        raise ValueError("online reference did not finish")
    codes = np.zeros_like(a["keys"][ix])
    for t, (_, _, z) in enumerate(trace):
        k, j = clock(t, 5)
        codes[k, j] = z
    exact, _ = sim(codes, True)
    if exact != online:
        raise ValueError("exact latent replay did not reproduce the online result")
    shifted, _ = sim(codes, True, pitch=1.0)
    return {"online": online, "exact": exact, "pitch_saved": shifted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=[
            "replay",
            "labels",
            "pitch_online",
            "refresh2",
            "refresh5",
            "refresh10",
        ],
        required=True,
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    b = Body()
    a = load_cases(args.path)
    d = np.load(args.path.parent.parent / "data/mix/sft.npz")
    records = []
    for e in np.unique(d["ep"][d["split"] == 2]):
        idx = np.flatnonzero(a["ep"] == e)
        for i, j in segments(len(idx), 50):
            for kind, metrics in probe(b, a, idx[i:j], args.mode).items():
                records.append({"ep": int(e), "start": int(i), "kind": kind, **metrics})
    args.out.write_text(json.dumps(records, allow_nan=False) + "\n")
    print(args.mode, len(records), sum(r["completed"] for r in records))
