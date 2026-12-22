import json
from pathlib import Path

import numpy as np

from aoc.latent import interpolate
from aoc.streams import project, unproject

D = Path("runs/cause")
E = D.parent / "eval1548"
co = dict(np.load(D / "codec.npz"))


def anchor(q):
    return project(np.repeat(np.pad(q, ((0, 0), (6, 0)))[:, None, :], 10, axis=1), co)


def rms(x):
    return np.sqrt(np.mean(x**2, axis=-1))


def main():
    teach = {
        (r["ep"], r["k"]): r for r in map(json.loads, (E / "teacher.jsonl").open())
    }
    a = dict(np.load("runs/latent/poses.npz"))
    out = {}
    for ep in (9, 1000009):
        f = dict(np.load(E / f"current-{ep}.npz"))
        frames = f["frames"]
        m = [teach[ep, k] for k in range(20)]
        assert (np.array([r["frame"] for r in m]) == frames).all()
        idx = np.flatnonzero((a["ep"] == ep) & np.isin(a["frame"], frames))
        qd = a["anchor"][idx, 6:].astype("f")
        qs = f["sensed"][:, :29].astype("f")
        ad, az = anchor(qd), anchor(qs)
        rd = np.asarray([r["z"] for r in m], "f") - ad
        rs = f["z"].astype("f") - az
        gt = a["target"][idx, 19, :35].copy()
        gt[:, 6:] += qd
        y = {
            k: interpolate(unproject(res + anc, co))[:, 19]
            for k, res, anc in [
                ("DD", rd, ad),
                ("DS", rd, az),
                ("SD", rs, ad),
                ("SS", rs, az),
            ]
        }
        np.testing.assert_allclose(y["SS"], f["pred"][:, 19], atol=2e-6)
        np.testing.assert_allclose(
            y["DD"][:, :2], [r["pred400"][:2] for r in m], atol=2e-6
        )
        prior = y["DS"] - y["SS"]
        direct = y["SD"] - y["SS"]
        np.testing.assert_allclose(y["DD"] - y["SS"], direct + prior, atol=2e-6)

        def score(x, gt=gt):
            return {
                "forward_cm": float(100 * x[:, 0].mean()),
                "xy_err_cm": float(
                    100 * np.linalg.norm(x[:, :2] - gt[:, :2], axis=-1).mean()
                ),
                "leg_error": float(rms(x[:, 6:18] - gt[:, 6:18]).mean()),
                "joint_error": float(rms(x[:, 6:] - gt[:, 6:]).mean()),
            }

        def contrast(x):
            return {
                "forward_cm": float(100 * x[:, 0].mean()),
                "abs_xy_cm": float(100 * np.linalg.norm(x[:, :2], axis=-1).mean()),
                "leg_shift": float(rms(x[:, 6:18]).mean()),
                "joint_shift": float(rms(x[:, 6:]).mean()),
            }

        out[ep] = {k: score(v) for k, v in dict(gt=gt, **y).items()} | {
            "prior": contrast(prior),
            "anchor": contrast(direct),
            "k9": {
                k: float(v[9, 0] * 100)
                for k, v in dict(gt=gt, prior=prior, anchor=direct, **y).items()
            },
        }
        print(ep, out[ep])
        np.savez_compressed(
            D / f"pair-{ep}.npz",
            frames=frames,
            qd=qd,
            qs=qs,
            ad=ad,
            az=az,
            rd=rd,
            rs=rs,
            gt=gt,
            pred=f["pred"],
            demo=f["demo"],
            pos=f["pos"],
            **y,
        )
    (D / "factor.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
