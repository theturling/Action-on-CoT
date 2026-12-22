"""Batch independent copies of the existing MuJoCo control loop at the 5 Hz query boundary."""

import json
import time
from functools import lru_cache

import numpy as np
import torch
from greenlet import getcurrent, greenlet

from aoc.latent import absolute, interpolate
from aoc.streams import unproject
from scripts.anchor_rollouts import sim_prior, simulate
from scripts.mm_latent import Body
from scripts.startup.cases import CODEC, PLAN, A, D, episodes, observations, segment


@lru_cache(maxsize=40)
def plant(slot):
    return Body()


def run(slot, e, phase, mode, delay=5):
    b = plant(slot)
    start, n = segment(e, phase)
    ids = np.arange(start, start + n)
    p = A[f"p{e}"][ids]
    reference = A[f"r{e}"][ids]
    label = absolute(reference[:, :10], p)
    label[:, :, 6:] = reference[:, :10, 6:]
    fk = b.fk(label, p)
    truth = np.concatenate([fk[0, :1], fk[:, 1:].reshape(-1, 240)])
    demo = label.reshape(-1, 35)
    pos = []
    refs = []
    priors = []
    proposals = []
    gates = []

    def capture(t, sim, r):
        pos.append(sim.data.qpos.copy())
        refs.append(r.copy())

    def policy(k, hist):
        q = hist[-1][:29].astype("f")
        j = 2 * ids[max(0, k - 3) : k + 1]
        logged = observations(e, j)
        fields = {
            key: torch.from_numpy(val[-1:])
            for key, val in zip(["valid", "estimated", "lag"], logged["prior"][1:])
        }
        priors.append(sim_prior(hist, fields, 0)[0][0].numpy())
        np.testing.assert_allclose(priors[-1][-1, :29], q, atol=1e-6)
        if mode == "oracle":
            return reference[k]
        if mode == "hold":
            return np.repeat(np.r_[np.zeros(6), q][None], 29, axis=0)
        sample = observations(e, j, priors[-4:])
        anchor = q
        # Only these oracle diagnostics may access recorded body data during inference.
        if mode in ("teacher_prior", "teacher_both"):
            sample = logged
        if mode in ("teacher_anchor", "teacher_both"):
            anchor = logged["prior"][0][-1, -1, :29]
        if mode in ("freeze", "idle_frame"):
            frame = start if mode == "freeze" else PLAN[e]["events"]["idle"]
            sample["rgb"] = np.repeat(observations(e, 2 * frame)["rgb"], len(j), axis=0)
        if mode in ("zero_speed", "fixed_initial"):
            # Intervention on Qwen inputs only. The output anchor and MM feedback are live.
            x, v, _, _ = sample["prior"]
            if mode == "fixed_initial":
                x[:] = priors[0][-1]
            x[:, :, 29:58] = 0
            x[~v] = 0
            np.testing.assert_array_equal(priors[-1][-1, :29], anchor)
        if mode == "stop":
            sample["task"] = "Please stand still now."
        if mode == "go":
            sample["task"] = "Please walk forward now."
        z, gate = getcurrent().parent.switch((sample, anchor, mode))
        proposals.append(z)
        gates.append(gate)
        if gate <= 0.5:
            return None
        decoded = interpolate(unproject(z[None], CODEC))[0]
        # Privileged post-decoder interventions. z remains the original model proposal.
        if mode == "oracle_xy":
            decoded[:, :2] = reference[k, :, :2]
        if mode == "oracle_legs":
            decoded[:, 6:18] = reference[k, :, 6:18]
        return decoded

    m, trace = simulate(b, p, truth, policy, "absolute", None, delay, capture)
    pos = np.asarray(pos).reshape(-1, 36)
    goal = demo[-1, :2] - p[0, :2]
    unit = goal / max(1e-8, np.linalg.norm(goal))
    disp = (pos[-1, :2] - p[0, :2]) if len(pos) else np.zeros(2)
    move = 100 * np.linalg.norm(pos[:, :2] - p[0, :2], axis=-1)
    along = 100 * disp @ unit
    result = dict(
        ep=e,
        phase=phase,
        mode=mode,
        start=start,
        delay=delay,
        cm=float(np.linalg.norm(disp) * 100),
        along=float(along),
        max_cm=float(move.max(initial=0)),
        goal=float(np.linalg.norm(goal) * 100),
        success=bool(m["completed"] and along >= 20),
        **m,
    )
    return result, {
        "pos": pos,
        "ref": refs,
        "trace": trace,
        "initial": p[0],
        "demo": demo,
        "sensor": priors,
        "z": proposals,
        "gate": gates,
    }


def run_group(cases, infer, path, delay=5):
    path.mkdir(parents=True, exist_ok=True)
    pending = {}
    t0 = time.time()
    states = {}

    def collect(i, data):
        if states[i].dead:
            row, trace = data
            name = "-".join(map(str, cases[i]))
            np.savez_compressed(path / (name + ".npz"), **trace)
            (path / (name + ".json")).write_text(
                json.dumps(row, allow_nan=False, default=float)
            )
        else:
            pending[i] = data

    for i, case in enumerate(cases):
        states[i] = greenlet(run)
        collect(i, states[i].switch(i, *case, delay))
    k = 0
    while pending:
        ix = list(pending)
        batch = [pending.pop(i) for i in ix]
        answers = infer(batch)
        assert len(answers) == len(ix)
        for i, ans in zip(ix, answers):
            collect(i, states[i].switch(ans))
        k += 1
        if k % 5 == 0:
            print("sim", cases[0], len(ix), k, round(time.time() - t0, 1), flush=True)
    return k


def prepare():
    out = D / "sim"
    out.mkdir(exist_ok=True)
    for e in episodes("test") + episodes("val") + episodes("train"):
        cases = [
            (e, "initial" if PLAN[e]["split"] == "test" else "early", "hold"),
            (e, "idle", "hold"),
        ]
        if PLAN[e]["split"] == "test":
            cases.append((e, "initial", "oracle"))
        for case in cases:
            name = "-".join(map(str, case))
            if not (out / (name + ".json")).exists():
                run_group([case], None, out)
        print("done", e, flush=True)
    run_group(
        [(e, "initial", "check") for e in [9, 19]],
        lambda b: [(np.zeros(64, "f"), 0.99) for s, q, m in b],
        D / "check",
    )


if __name__ == "__main__":
    prepare()
