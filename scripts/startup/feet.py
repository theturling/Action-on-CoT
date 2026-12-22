"""Exploratory swing checks from the G1 collision capsules, independent of net root travel."""

import csv
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import mujoco as mj
import numpy as np

D = Path("runs/cause")
OUT = Path("results/startup")


def swing(z, along, threshold):
    # A threshold crossing alone does not count. Bracket the excursion with near-contact.
    contacts = np.flatnonzero(z <= 0.002)
    flights = []
    for a, b in pairwise(contacts):
        if b - a < 4 or along[b] - along[a] < 0.05:
            continue
        high = z[a + 1 : b] >= threshold
        if (high[2:] & high[1:-1] & high[:-2]).any():
            flights.append((int(a), int(b)))
    return flights


def main():
    model = mj.MjModel.from_xml_path("runs/recovery/assets/g1_amber.xml")
    d = mj.MjData(model)
    feet = ["left", "right"]
    ids = np.array(
        [
            [model.geom(f"robot/{side}_foot{i}_collision").id for i in range(1, 8)]
            for side in feet
        ]
    )
    sites = [model.site("robot/" + side + "_foot").id for side in feet]
    assert (model.geom_type[ids] == mj.mjtGeom.mjGEOM_CAPSULE).all()
    assert model.geom("terrain").pos[2] == 0
    r, l = model.geom_size[ids, 0], model.geom_size[ids, 1]
    rows = []
    for file in sorted(D.glob("live-*-5/*-initial-*.npz")) + sorted(
        (D / "sim").glob("*-initial-*.npz")
    ):
        e, _, mode = file.stem.split("-")
        record = json.loads(file.with_suffix(".json").read_text())
        step = 0 if file.parent.name == "sim" else int(file.parent.name.split("-")[1])
        row = {
            "ep": int(e),
            "step": step,
            "mode": mode,
            "along_cm": record["along"],
            "completed": record["completed"],
        }
        with np.load(file) as f:
            goal = f["demo"][-1, :2] - f["initial"][:2]
            unit = goal / np.linalg.norm(goal)
            points = []
            for pos in f["pos"]:
                d.qpos[:] = pos
                mj.mj_fwdPosition(model, d)
                heights = (
                    d.geom_xpos[ids, 2] - r - l * np.abs(d.geom_xmat[ids, 8])
                ).min(1)
                points.append(np.stack([heights, d.site_xpos[sites, :2] @ unit]))
            x = np.array(points)
            for mm in (5, 10, 15):
                cnt = []
                for i, side in enumerate(feet):
                    hits = swing(x[:, 0, i], x[:, 1, i], mm / 1000)
                    cnt.append(len(hits))
                    row[f"{side}_{mm}mm"] = len(hits)
                row[f"bilateral_{mm}mm"] = bool(min(cnt))
            rows.append(row)
    groups = defaultdict(list)
    for r0 in rows:
        groups[str(r0["step"]) + "_" + r0["mode"]].append(r0)
    for k, part in groups.items():
        print(
            k,
            len(part),
            [sum(x[f"bilateral_{mm}mm"] for x in part) for mm in (5, 10, 15)],
            np.mean([x["left_10mm"] + x["right_10mm"] for x in part]),
        )
    with (OUT / "feet.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
