"""Are the selected real RGB observations distinguishable without seeing any joint pose?"""

import json

import numpy as np

from scripts.startup.cases import PLAN, D, episodes, ix, observations
from scripts.startup.eval_cases import stalled


def obs(e, k):
    j = ix(e, k)
    s = observations(e, j)
    im = s["rgb"].astype(float) / 255
    im = im.reshape(4, 12, 8, 16, 8, 3).mean(axis=(2, 4))
    phase = (
        "idle" if k == "idle" else "initial" if PLAN[e]["split"] == "test" else "early"
    )
    offset, x = stalled(e, phase)
    return {
        "rgb": im,
        "last_rgb": im[-1],
        "frame_change": im[-1] - im[0],
        "logged_body": s["prior"][0][:, :, :64],
        "hold_body": x[j // 2 - offset, :, :64],
    }


def pair_ridge(x):
    # Fit a separate linear probe per source. Regularization is fixed a priori.
    x = x.astype(float)
    x = x.reshape(len(x) * 2, -1)
    n = 24 * 2
    x -= x[:n].mean(0)
    x /= max(1e-8, np.sqrt((x[:n] ** 2).sum(1).mean()))
    k = x @ x[:n].T
    score = k[n:] @ np.linalg.solve(k[:n] + np.eye(n), np.tile([1.0, -1.0], n // 2))
    return score.reshape(-1, 2)


def main():
    scores = {}
    for src in ["wbt", "box"]:
        ids = [
            e
            for split in ["train", "val", "test"]
            for e in episodes(split)
            if PLAN[e]["source"] == src
        ]
        assert all(PLAN[e]["split"] == "train" for e in ids[:24])
        assert all(PLAN[e]["split"] == "val" for e in ids[24:28])
        assert all(PLAN[e]["split"] == "test" for e in ids[28:])
        data = [obs(e, k) for e in ids for k in ("start", "idle")]
        path = D / "cache-5000-test" / "features.npz"
        if path.exists() and (D / "cache-5000-val" / "features.npz").exists():
            features = {}
            for split in ("train", "val", "test"):
                with np.load(D / f"cache-5000-{split}" / "features.npz") as f:
                    features.update(dict(zip(f["key"], f["h"][:, -1])))
            for i, e in enumerate(ids):
                for j, k in enumerate(("start", "idle")):
                    for op in ("orig", "stall"):
                        data[i * 2 + j]["hidden_" + op] = features[f"{e}:{k}:{op}"]
        for key in data[0]:
            x = np.stack([r[key].reshape(-1) for r in data]).reshape(len(ids), 2, -1)
            scores.setdefault(key, {}).update(dict(zip(ids[24:], pair_ridge(x))))
    out = {}
    for name, rows in scores.items():
        out[name] = {}
        for split in ("val", "test"):
            y = np.asarray([rows[e] for e in episodes(split)])
            out[name][split] = {
                "pairs": len(y),
                "start_ranks_higher": int(sum(y[:, 0] > y[:, 1])),
                "correct": int(sum(y[:, 0] > 0) + sum(y[:, 1] < 0)),
                "total": 2 * len(y),
            }
    print({k: v["test"] for k, v in out.items()})
    (D / "probe.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
