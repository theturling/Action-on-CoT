"""Equal-batch counterfactuals. Body and output reference are independently controllable."""

import json
import os
from functools import lru_cache

import numpy as np
import torch

from aoc.grouped import reference_z
from scripts.startup.cases import (
    META,
    PLAN,
    TASKS,
    A,
    D,
    episodes,
    ix,
    observations,
    target,
)


@lru_cache(maxsize=256)
def stalled(e, phase):
    from scripts.startup.cases import segment

    path = D / "sim" / f"{e}-{phase}-hold"
    row = json.loads(path.with_suffix(".json").read_text())
    a = np.load(path.with_suffix(".npz"))
    start, n = segment(e, phase)
    assert row["completed"] and len(a["sensor"]) == n
    return start, a["sensor"]


def variant(e, kind, mode, donor=None):
    ids = ix(e, kind)
    s = observations(e, ids)
    q = s["prior"][0][:, -1, :29].copy()
    src = META[e]["source"]
    same = "box" if src == "wbt" else "wbt"
    if mode in ("stall_go", "stall_stop", "stall_goal"):
        s, q = variant(e, kind, "stall")
        s["task"] = {
            "stall_stop": "Please stand still now.",
            "stall_go": "Please walk forward now.",
            "stall_goal": TASKS[same],
        }[mode]
    elif mode == "swap_goal":
        s["task"] = TASKS[same]
    elif mode in ("go", "stop"):
        s["task"] = {
            "stop": "Please stand still now.",
            "go": "Please walk forward now.",
        }[mode]
    elif mode == "swap_view":
        if kind == "natural":
            s["rgb"] = observations(donor, ix(donor, kind))["rgb"]
        else:
            s["rgb"] = observations(e, ix(e, "start" if kind == "idle" else "idle"))[
                "rgb"
            ]
    elif mode == "freeze":
        s["rgb"] = s["rgb"][[0, 0, 0, 0]]
    elif mode == "no_velocity":
        s["prior"][0][:, :, 29:58] = 0
    elif mode == "past_still":
        x, v, _, _ = s["prior"]
        x[:] = x[0, -1].copy()
        x[:, :, 29:58] = 0
        x[~v] = 0
    elif mode == "swap_body":
        if kind == "natural":
            s["prior"] = observations(donor, ix(donor, kind))["prior"]
        else:
            s["prior"] = observations(e, ix(e, "start" if kind == "idle" else "idle"))[
                "prior"
            ]
    elif mode in (
        "stall",
        "stall_prior",
        "stall_q",
        "stall_qhist",
        "stall_v",
        "stall_g",
        "stall_view",
    ):
        phase = (
            "idle"
            if kind == "idle"
            else "initial"
            if PLAN[e]["split"] == "test"
            else "early"
        )
        start, x = stalled(e, phase)
        jj = ids // 2 - start
        assert jj[0] >= 0 and jj[-1] < len(x)
        body = x[jj].copy()
        real = s["prior"][0]
        if mode in ("stall", "stall_view", "stall_q"):
            q = body[:, -1, :29].copy()
        if mode in ("stall", "stall_view", "stall_prior"):
            real[:] = body
        if mode == "stall_view":
            s["rgb"] = observations(e, ix(e, "start" if kind == "idle" else "idle"))[
                "rgb"
            ]
        if mode == "stall_qhist":
            real[:, :, :29] = body[:, :, :29]
        if mode == "stall_v":
            real[:, :, 29:58] = body[:, :, 29:58]
        if mode == "stall_g":
            real[:, :, 61:64] = body[:, :, 61:64]
    elif mode not in ("orig", "repeat"):
        raise ValueError(mode)
    return s, q


def case_list(split):
    ids = episodes(split)
    items = []
    if split == "test":
        for e in sorted(i for i in META if f"bench{i}" in A):
            items.append((e, "natural"))
    for name in ["start", "before", "after", "idle", "arm", "walk", "early"]:
        for e in ids:
            if name in PLAN[e]["events"]:
                items.append((e, name))
    return items


def operations(split, name, step):
    ops = ["orig"]
    if name in ("start", "after", "idle", "early") and (
        name != "early" or split != "test"
    ):
        ops += ["stall"]
    if split == "test" and step == 5000:
        if name in ("natural", "start", "idle", "walk", "arm"):
            ops += [
                "swap_goal",
                "swap_view",
                "freeze",
                "swap_body",
                "no_velocity",
                "past_still",
                "go",
                "stop",
            ]
        if name in ("start", "after", "idle"):
            ops += [
                "stall_prior",
                "stall_q",
                "stall_qhist",
                "stall_v",
                "stall_g",
                "stall_view",
                "stall_go",
                "stall_stop",
                "stall_goal",
            ]
        if name == "start":
            ops += ["repeat"]
    return ops


def enumerate_views(split, step):
    allcases = case_list(split)
    out = {}
    for e, name in allcases:
        cand = [
            i
            for i, n in allcases
            if n == name and META[i]["source"] == META[e]["source"]
        ]
        donor = cand[(cand.index(e) + 1) % len(cand)]
        for op in operations(split, name, step):
            s, q = variant(e, name, op, donor)
            group = (s["task"], op if split == "test" else "train")
            out.setdefault(group, []).append((e, name, op, s, q))
    return out


@torch.no_grad()
def evaluate(qw, split, batch):
    step = qw.step
    out = D / f"cache-{step}-{split}"
    out.mkdir(exist_ok=True)
    path = out / "features.npz"
    if path.exists():
        return
    groups = enumerate_views(split, step)
    print(
        "eval", step, split, sum(map(len, groups.values())), "observations", flush=True
    )
    all_rows = []
    n = 0
    for entries in groups.values():
        for j in range(0, len(entries), batch):
            dest = out / f"part-{n:04d}.npz"
            n += 1
            xs = entries[j : j + batch]
            keys = np.asarray([f"{e}:{name}:{op}" for e, name, op, s, q in xs])
            if not dest.exists():
                samples = [x[3] for x in xs]
                samples.extend([samples[-1]] * (batch - len(samples)))
                h, gate = qw.encode(samples)
                h = h[: len(xs)]
                gate = gate[: len(xs)]
                q = np.stack([x[-1] for x in xs])
                res = qw.net.head(h)
                z = res + reference_z(torch.as_tensor(q, device=h.device), qw.c)
                lab = np.stack([target(e, ix(e, name)) for e, name, op, s, _ in xs])
                temp = dest.with_suffix(".part.npz")
                np.savez(
                    temp,
                    key=keys,
                    h=h.cpu().numpy(),
                    q=q,
                    z=z.cpu().numpy(),
                    gate=gate.cpu().numpy(),
                    target=lab,
                )
                os.replace(temp, dest)
            r = dict(np.load(dest))
            assert np.array_equal(keys, r["key"])
            all_rows.append(r)
    rows = {k: np.concatenate([r[k] for r in all_rows]) for k in all_rows[0]}
    assert len(set(rows["key"])) == len(rows["key"])
    temp = path.with_suffix(".part.npz")
    np.savez(temp, **rows)
    os.replace(temp, path)
    print("cache", step, split, len(rows["key"]), flush=True)


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        groups = enumerate_views(split, 5000)
        print(
            split,
            sum(map(len, groups.values())),
            sum((len(v) + 15) // 16 for v in groups.values()),
        )
