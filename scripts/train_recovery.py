"""Continue the same absolute-joint checkpoint in three equal-budget conditions."""

import hashlib
import json
import time

import numpy as np
import torch

from aoc.anchors import absolute_joints
from aoc.latent import KEY
from aoc.model import Tiny, action_loss, event_loss
from aoc.recovery import (
    HALF_BATCH,
    LR,
    METHODS,
    pack,
    recovery_targets,
    schedule,
    validate_cache,
)
from aoc.train import get_batch
from scripts.recovery_data import Windows, digest, settings


def targets(d):
    if d.part != 0:
        raise ValueError("no recovery training on held-out windows")
    with np.load(d.cache) as f:
        rows, history = f["rows"], f["priors"]
        validate_cache(rows, history, d.idx, f["sha"].item(), digest(d.initial))
    ci = np.searchsorted(d.idx, rows)
    ix = d.ix[ci]
    pose = d.a["anchor"][ix]
    knots = absolute_joints(d.a["ref"][ix][:, KEY], pose)
    clean = d.codec.z[ix]
    np.testing.assert_allclose(pack(knots, d.codec), clean, atol=3e-5, rtol=1e-5)
    shifted = recovery_targets(knots, pose[:, 6:], history[:, -1, :29])
    labels = pack(shifted, d.codec)
    return ci, torch.from_numpy(history), torch.from_numpy(labels)


def train(d, mode, ci, history, labels):
    torch.manual_seed(1000 + d.seed)
    f = d.fields
    net = Tiny(f["mean"], f["std"], payload=64)
    net.load_state_dict(
        torch.load(d.initial, map_location="cpu", weights_only=True)["net"]
    )
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    values = torch.from_numpy(d.codec.z[d.ix])
    clean, cache = schedule(d.seed, len(d.idx), len(ci))
    act, event = [], []
    order = hashlib.sha256()
    start = time.monotonic()
    for x, j in zip(clean, cache):
        ii = np.concatenate([x, ci[j]])
        rows = d.idx[ii]
        order.update(rows.tobytes())
        b, prior = get_batch(f, rows, "cpu", "full")
        prior[1][:, :, 64:] = False
        write = values[ii]
        if mode != "clean":
            prior[0][HALF_BATCH:] = history[j]
        if mode == "bridge":
            write[HALF_BATCH:] = labels[j]
        gate, z, txt = net(b["task"], b["rgb"], prior, write, b["labels"])
        reg = action_loss(z, write, "continuous")
        ev = event_loss(gate, txt, b["labels"])
        loss = reg + 0.15 * ev
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        act.append(reg.item())
        event.append(ev.item())
    out = d.out / mode
    out.mkdir(exist_ok=True)
    path = out / (d.name + ".pt")
    torch.save({"net": net.state_dict(), "kind": d.kind, "width": 64}, path)
    report = {
        "model": d.name,
        "mode": mode,
        "initial_sha256": digest(d.initial),
        "weight_sha256": digest(path),
        "order_sha256": order.hexdigest(),
        "steps": len(act),
        "batch": 2 * HALF_BATCH,
        "lr": LR,
        "elapsed_s": time.monotonic() - start,
        "act_first50": float(np.mean(act[:50])),
        "act_last50": float(np.mean(act[-50:])),
        "event_last50": float(np.mean(event[-50:])),
    }
    path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(d.name, mode, round(report["elapsed_s"], 2), report["act_last50"], flush=True)


if __name__ == "__main__":
    p = settings()
    p.add_argument("--modes", nargs="+", choices=METHODS, default=METHODS)
    args = p.parse_args()
    torch.set_num_threads(1)
    windows = Windows(args, 0)
    cached = targets(windows)
    for mode in args.modes:
        train(windows, mode, *cached)
