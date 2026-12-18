"""Continuous 50 Hz MuJoCo evaluations. Run from the pinned MorphMimic checkout."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from aoc.anchors import MODES, absolute_joints, restore
from aoc.latent import KEY, absolute, before, interpolate
from aoc.model import Tiny
from aoc.train import load
from aoc.windows import orientation
from scripts.fit_anchors import pose_windows
from scripts.fit_latents import Codec

COLUMNS = (
    "joint_rad",
    "xy_m",
    "heading_deg",
    "wrist_m",
    "foot_m",
    "local_body_m",
    "ref_demo_rad",
    "body_ref_rad",
    "height_m",
    "tilt",
    "ref_step_rad",
    "switch",
    "signed_heading_rad",
)


def sim_prior(history, fields, row):
    # Only fixed timing and sensor metadata. Do not read the original body or actions.
    valid, est, lag = (
        fields[name][row : row + 1].clone() for name in ("valid", "estimated", "lag")
    )
    valid[:, :, 64:] = False
    x = torch.zeros_like(valid, dtype=torch.float32)
    for ago in range(6):
        slot = 9 - (ago * 50 // 30)
        past = before(history, ago)
        prev = before(history, ago + 1)
        x[0, slot, :29] = torch.from_numpy(past[:29])
        x[0, slot, 29:58] = torch.from_numpy((past[:29] - prev[:29]) * 30)
        x[0, slot, 61:64] = torch.from_numpy(past[29:])
    return x, valid, est, lag


class Feedback:
    def __init__(self, body, mode, gain, policy):
        self.body, self.mode, self.gain, self.policy = body, mode, gain, policy
        self.history = []
        self.previous = None
        self.last_id = None
        self.issued = {}

    def sense(self, t, sim, plan):
        q = sim.data.qpos.copy()
        rpy, gravity = orientation(q[None, 3:7])
        self.history.append(np.r_[q[7:], gravity[0]])
        if t % 10:
            return
        k = t // 10
        y = self.policy(k, self.history)
        if y is None:
            return False
        live = np.r_[q[:3], rpy[0], q[7:]]
        ref, origin = restore(y, live, self.previous, self.mode, self.gain)
        self.issued[k] = ref
        plan[k] = self.body.fk(ref[None], origin[None])[0, 1:]

    def applied(self, k, j):
        # Only the proposal actually selected by the scheduler may update memory.
        last = self.previous
        self.previous = self.issued[k][j]
        switch = self.last_id is not None and self.last_id != k
        self.last_id = k
        return last, self.previous, switch


def rms(x):
    return np.sqrt(np.mean(x * x))


def simulate(body, p, truth, policy, mode, gain, delay, capture=None):
    from scripts.latent_rollouts import rollout

    plan = np.zeros((len(p), 29, 240))
    fb = Feedback(body, mode, gain, policy)
    trace = []

    def observe(t, k, j, sim, row, wrist, foot):
        last, ref, switch = fb.applied(k, j)
        if capture is not None:
            capture(t, sim, ref)
        if last is None:
            last = p[0]
        trace.append(
            (
                row["joint_err"],
                np.hypot(row["drift_along"], row["drift_across"]),
                np.rad2deg(abs(row["heading_err"])),
                wrist,
                foot,
                row["body_err"],
                rms(ref[6:] - truth[t + 1, :29]),
                rms(sim.data.qpos[7:] - ref[6:]),
                row["e_z"],
                row["e_tilt"],
                rms(ref[6:] - last[6:]),
                int(switch),
                row["heading_err"],
            )
        )

    m, _ = rollout(
        body, p[0], truth, plan, False, delay, 0, sense=fb.sense, observe=observe
    )
    values = np.asarray(trace, dtype=float).reshape(-1, len(COLUMNS))
    if len(values) != m["ticks"] or not np.isfinite(values).all():
        raise ValueError("invalid trace")
    if m["expired"]:
        m["stop"] = "expired"
    elif m["completed"]:
        m["stop"] = "end"
    else:
        m["stop"] = "+".join(
            s
            for s, i, limit in [("height", 8, 0.25), ("tilt", 9, 0.8)]
            if values[-1, i] > limit
        )
        if not m["stop"]:
            raise ValueError("unexpected tracker failure")
    return m, values


def network(codec, path, kind, seed, fields):
    net = Tiny(fields["mean"], fields["std"], payload=64)
    ck = torch.load(path / f"{kind}_{seed}.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ck["net"])
    net.eval()

    def predict(row, history):
        prior = sim_prior(history, fields, row)
        gate, z, _ = net(
            fields["task"][row : row + 1], fields["rgb"][row : row + 1], prior
        )
        if gate[0, 0] <= 0:
            return None
        return codec.unpack(z.numpy())[0]

    return predict


@torch.inference_mode()
def main():
    from scripts.mm_latent import Body

    p = argparse.ArgumentParser()
    p.add_argument(
        "--base", type=Path, required=True, help="Existing 10-knot latent run"
    )
    p.add_argument("--data", type=Path, help="Existing WBT data/mix directory")
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--kind", choices=("pca_ref", "ae_ref", "raw"), required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--gain", type=float)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--oracle",
        action="store_true",
        help="Use known future codes only for the diagnostic runs",
    )
    p.add_argument("--delay", type=int, choices=range(11), default=5)
    args = p.parse_args()
    torch.set_num_threads(1)
    b = Body()
    data = args.data or args.base.parent.parent / "data/mix"
    fields, _, split, _ = load(data)
    fields = {
        key: fields[key]
        for key in ("valid", "estimated", "lag", "rgb", "task", "mean", "std")
    }
    with np.load(data / "sft.npz") as f:
        rows = f["rows"]
        subset = 1 if args.split == "val" else 2
        eps = np.unique(f["ep"][split == subset])
    a = pose_windows(args.base)
    path = (
        args.path / "absolute"
        if args.mode in ("absolute", "absolute_yaw")
        else args.base
    )
    if args.kind == "raw" and not args.oracle:
        p.error("uncompressed demonstration knots are diagnostic only")
    c = Codec(path, args.kind) if args.kind != "raw" else None
    if c is not None and not np.array_equal(c.rows, a["rows"]):
        raise ValueError("wrong action dataset")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.path / "traces").mkdir(exist_ok=True, parents=True)
    for seed in [None] if args.oracle else args.seeds:
        t = time.monotonic()
        records = []
        traces = {}
        name = "_".join(
            map(
                str,
                (
                    args.split,
                    args.kind,
                    args.mode,
                    args.gain,
                    args.delay,
                    "oracle" if args.oracle else seed,
                ),
            )
        )
        if not args.oracle:
            pred = network(c, path, args.kind, seed, fields)
        for ep in eps:
            ix = np.flatnonzero(a["ep"] == ep)
            ii = np.searchsorted(rows, a["rows"][ix])
            if not (
                np.array_equal(rows[ii], a["rows"][ix])
                and (split[ii] == subset).all()
                and (a["split"][ix] == subset).all()
                and (np.diff(a["frame"][ix]) == 6).all()
            ):
                raise ValueError("bad episode join")
            pose = a["anchor"][ix]
            fk = b.fk(absolute(a["ref"][ix, :10], pose), pose)
            gt = np.concatenate([fk[0, :1], fk[:, 1:].reshape(-1, 240)])
            if args.oracle:
                if c is None:
                    labels = a["ref"][ix]
                    if args.mode in ("absolute", "absolute_yaw"):
                        labels = absolute_joints(labels, pose)
                    decoded = interpolate(labels[:, KEY])
                else:
                    decoded = c.unpack(c.z[ix])

                def policy(k, history, decoded=decoded):
                    return decoded[k]
            else:

                def policy(k, history, ii=ii, pred=pred):
                    return pred(ii[k], history)

            m, v = simulate(b, pose, gt, policy, args.mode, args.gain, args.delay)
            records.append(
                dict(
                    split=args.split,
                    kind=args.kind,
                    mode=args.mode,
                    gain=args.gain,
                    delay_ms=args.delay * 20,
                    oracle=args.oracle,
                    seed=seed,
                    ep=int(ep),
                    **m,
                )
            )
            traces[str(ep)] = v
        np.savez_compressed(
            args.path / "traces" / f"{name}.npz", columns=COLUMNS, **traces
        )
        (args.out / f"{name}.json").write_text(
            json.dumps(records, allow_nan=False, indent=2) + "\n"
        )
        print(
            name,
            [r["ticks"] for r in records],
            round(time.monotonic() - t, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
