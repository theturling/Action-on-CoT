"""Shared-prefix arm-error challenges and uninterrupted closed-loop testing."""

import hashlib
import json
import time

import numpy as np
import torch

from aoc.latent import segments
from aoc.recovery import METHODS
from scripts.anchor_rollouts import COLUMNS, network, simulate
from scripts.recovery_data import Windows, settings

# k=2,3,4 carry erroneous references. k>=5 uses the candidate. First affected
# control tick for k=5 is 55 (zero based). The command sees a 5-tick delivery lag.
DELAY = 5
HANDOVER = 5
RELEASE = 10 * HANDOVER + DELAY
BLOCKS = 16
HORIZON = 100
ARM = np.array(
    [0.5, 0.18, 0.28, -0.30, 0.20, 0, 0, -0.5, -0.18, -0.28, 0.30, -0.20, 0, 0]
)
VERSIONS = ("initial", *METHODS)


def perturb(y, sign, limits):
    """Wrong commands before handover, not teleported joints or modified physics."""
    if sign not in (-1, 0, 1):
        raise ValueError("invalid disturbance")
    if sign == 0 or y is None:
        return y
    out = y.copy()
    out[:, 21:] = np.clip(y[:, 21:] + sign * ARM, limits[:, 0], limits[:, 1])
    return out


def episode(d, body, ids, predict, *, sign=None, warm=None):
    pose, truth = d.segment(body, ids)
    rows = d.idx[ids]
    sim = body.sim
    limits = sim.model.jnt_range[sim.model.dof_jntid[sim.dadr[15:]]]
    if limits.shape != (14, 2) or not np.all(limits[:, 0] < limits[:, 1]):
        raise ValueError("invalid joint bounds")
    states, refs, proposal = [], [], []
    state_hash = hashlib.sha256()

    def capture(t, sim, ref):
        states.append(sim.data.qpos.copy())
        refs.append(ref[6:].copy())
        if t < RELEASE:
            for x in (sim.data.qpos, sim.data.qvel, ref):
                state_hash.update(x.tobytes())

    def policy(k, history):
        if sign is not None and k < HANDOVER:
            y = warm(rows[k], history)
            return perturb(y, sign, limits) if k >= 2 else y
        y = predict(rows[k], history)
        if sign is not None and k == HANDOVER and y is not None:
            proposal.append(y[DELAY : DELAY + 10, 6:])
        return y

    m, v = simulate(body, pose, truth, policy, "absolute", None, DELAY, capture)
    # Archive labels for scoring only, after the policy has finished the rollout.
    if len(states) == 0 or not np.isfinite(states).all():
        raise ValueError("empty or nonfinite rollout")
    out = {
        "metrics": v,
        "qpos": np.asarray(states),
        "target": truth[1:, :29],
        "ref": np.asarray(refs),
    }
    if sign is not None:
        # A bad prefix can terminate before any candidate gets control. Keep it
        # for failure accounting, with no invented post-handover observations.
        if len(v) > RELEASE:
            if len(proposal) != 1:
                raise ValueError("silent gate at handover")
            out["proposal"] = proposal[0]
        m.update(prefix=state_hash.hexdigest())
    return m, out


def run(d, body, version, folder):
    if d.part not in (1, 2):
        raise ValueError("evaluation requires held-out episodes")
    warm = network(d.codec, d.base, d.kind, d.seed, d.fields)
    predict = (
        warm
        if version == "initial"
        else network(d.codec, d.out / version, d.kind, d.seed, d.fields)
    )
    path = folder / (version + "_" + d.name)
    path.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    results = []
    for e in np.unique(d.ep):
        ids = np.flatnonzero(d.ep == e)
        m, data = episode(d, body, ids, predict)
        results.append(dict(ep=int(e), start=None, sign=None, **m))
        np.savez_compressed(path / f"{e}_full.npz", columns=COLUMNS, **data)
        for start, stop in segments(len(ids), BLOCKS):
            for sign in (0, -1, 1):
                m, data = episode(
                    d, body, ids[start:stop], predict, sign=sign, warm=warm
                )
                results.append(dict(ep=int(e), start=int(start), sign=sign, **m))
                np.savez_compressed(
                    path / f"{e}_{start}_{sign}.npz", columns=COLUMNS, **data
                )
        print(path.name, e, len(results), round(time.monotonic() - t, 2), flush=True)
    (path / "scores.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


@torch.inference_mode()
def main():
    from scripts.mm_latent import Body

    p = settings()
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--versions", choices=VERSIONS, nargs="+", default=VERSIONS)
    args = p.parse_args()
    torch.set_num_threads(1)
    body = Body()
    d = Windows(args, 1 if args.split == "val" else 2)
    for version in args.versions:
        run(d, body, version, d.out / args.split)


if __name__ == "__main__":
    main()
