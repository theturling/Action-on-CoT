"""Fixed G1 cases. Selection uses labels, while observations() never reads any targets."""

import json
from pathlib import Path

import numpy as np

from aoc.latent import KEY
from aoc.streams import histories, project

D = Path("runs/cause")
PLAN = {int(e): x for e, x in json.loads((D / "windows.json").read_text()).items()}
META = {
    x["episode"]: x
    for x in map(json.loads, (D / "index.jsonl").read_text().splitlines())
}
CODEC = dict(np.load(D / "codec.npz"))
A = dict(np.load(D / "targets.npz"))
B = dict(np.load(D / "obs.npz"))
TASKS = {x["source"]: x["task"] for x in META.values()}
assert len({x["task"] for x in META.values()}) == 2
assert all(
    META[e]["split"] == x["split"] and META[e]["source"] == x["source"]
    for e, x in PLAN.items()
)


def episodes(split):
    return [ep for ep in PLAN if PLAN[ep]["split"] == split]


def ix(e, kind):
    if kind == "natural":
        return (A["bench" + str(e)] - 6) // 3
    end = PLAN[e]["events"][kind]
    return np.arange(end - 3, end + 1) * 2


def segment(e, phase):
    if phase == "initial":
        return 0, 20
    if phase == "idle":
        return PLAN[e]["events"]["idle"] - 3, 10
    if phase == "arm":
        return PLAN[e]["events"]["arm"] - 3, 10
    if phase == "early":
        return 0, PLAN[e]["events"]["start"] + 4
    raise ValueError(phase)


def observations(e, j, sensor=None):
    j = np.atleast_1d(j).astype(int)
    ids = B[f"j{e}"]
    pos = np.searchsorted(ids, j)
    if not np.array_equal(ids[pos], j):
        raise ValueError((e, j))
    b = histories(B[f"body{e}"], j * 3 + 6)
    if sensor is not None:
        b = (np.stack(sensor), *b[1:])
        assert b[0].shape == b[1].shape
    return {"task": META[e]["task"], "rgb": B[f"rgb{e}"][pos], "prior": b}


def target(e, j):
    ids = B[f"j{e}"]
    pos = np.searchsorted(ids, j)
    assert np.array_equal(ids[pos], j)
    return B[f"z{e}"][pos]


def verify():
    for e in PLAN:
        for name in PLAN[e]["events"]:
            j = ix(e, name)
            sample = observations(e, j)
            p = A[f"p{e}"][j // 2]
            ref = A[f"r{e}"][j // 2]
            np.testing.assert_allclose(
                sample["prior"][0][:, -1, :29], p[:, 6:], atol=1e-6
            )
            np.testing.assert_allclose(
                ref[:, 19, 6:], B[f"body{e}"][j * 3 + 6 + 12, :29], atol=1e-6
            )
            np.testing.assert_allclose(
                project(ref[:, KEY], CODEC), target(e, j), atol=2e-4, rtol=2e-5
            )
    print("verified", len(PLAN), "episodes", flush=True)


if __name__ == "__main__":
    verify()
