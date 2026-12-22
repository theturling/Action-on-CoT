"""Audit public Unitree WBT snapshots without counting views or superseded releases.

Run from the project root. The default mode refreshes the official owner listing
if the cache is empty. To recheck a published snapshot, pass --snapshot with the
original sources.json and a fresh --cache path. The catalog needs only Python.
Optional calibration with PyArrow and MuJoCo:
python -m scripts.g1sources --snapshot results/v2/sources.json --probe-xml runs/recovery/assets/g1_amber.xml
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

OWNER = "unitreerobotics"
PREFIX = OWNER + "/G1_WBT_"
CAM = "observation.images.head_stereo_left"
VIDEO = "videos/" + CAM + "/"
STATE = "observation.state."
V3_COLLECTION = OWNER + "/unifolm-wbt-dataset-v30"
V2_COLLECTION = OWNER + "/unifolm-wbt-dataset-v20"
LEGACY = ["state_base_pose", "lower_body", "left_arm", "right_arm"]
OLD = "observation.state.ee_state"


def cached(path, url):
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(5):
        try:
            with urlopen("https://huggingface.co/" + url, timeout=60) as resp:
                data = resp.read()
            json.loads(data)
            path.write_bytes(data)
            return data
        except (OSError, ValueError) as e:
            if attempt == 4 or isinstance(e, HTTPError) and e.code in (401, 403, 404):
                raise
            time.sleep(
                (20 if isinstance(e, HTTPError) and e.code == 429 else 2)
                * (attempt + 1)
            )


def catalog(cache):
    entries = json.loads(
        cached(
            cache / "official.json", f"api/datasets?author={OWNER}&limit=1000&full=true"
        )
    )
    if len(entries) >= 1000:
        raise RuntimeError(
            "Owner listing may be truncated. Implement pagination before use."
        )
    membership = {}
    for key, name in (("v3", V3_COLLECTION), ("v2", V2_COLLECTION)):
        c = json.loads(
            cached(cache / (name.split("/")[-1] + ".json"), "api/collections/" + name)
        )
        membership[key] = {x["id"] for x in c["items"]}
    for x in entries:
        if not x["id"].startswith(PREFIX):
            continue
        yield {
            "repo": x["id"],
            "revision": x["sha"],
            "created": x["createdAt"],
            "license": x.get("cardData", {}).get("license"),
            "gated": x["gated"],
            "collections": [
                key for key, group in membership.items() if x["id"] in group
            ],
        }


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def inspect(r, cache):
    repo, revision = r["repo"], r["revision"]
    if (
        not repo.startswith(PREFIX)
        or "/" in repo[len(PREFIX) :]
        or len(revision) != 40
        or not all(c in "0123456789abcdef" for c in revision)
    ):
        raise ValueError(f"Invalid repository snapshot {repo}")
    if r["license"] != "apache-2.0" or r["gated"]:
        return r | {"excluded": "unverified_license_or_access"}, set()
    tree = json.loads(
        cached(
            cache / "tree" / (revision + ".json"),
            f"api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000",
        )
    )
    if len(tree) >= 1000:
        raise RuntimeError(f"Possible truncated tree for {repo}")
    files = [x for x in tree if x["type"] == "file"]
    [info] = [
        f
        for f in files
        if f["path"] == "meta/info.json" or f["path"].endswith("/meta/info.json")
    ]
    meta = cached(
        cache / "info" / (revision + ".json"),
        f"datasets/{repo}/resolve/{revision}/{info['path']}",
    )
    if info["oid"] != git_blob(meta):
        raise ValueError(f"Unexpected info.json for {repo}")
    m = json.loads(meta)
    features = m["features"]
    shapes = {k: v["shape"] for k, v in features.items()}
    if OLD in features:
        schema = "early"
    elif shapes.get(STATE + "robot_q_current") == [36]:
        schema = "wbt"
    elif [shapes.get(STATE + k) for k in LEGACY] == [[7], [15], [7], [7]]:
        schema = "legacy"
        if features[STATE + "state_base_pose"]["names"] != [
            "x",
            "y",
            "z",
            "qx",
            "qy",
            "qz",
            "qw",
        ]:
            raise ValueError(f"Unexpected root in {repo}")
    else:
        raise ValueError(f"Unknown G1 schema in {repo}")
    base = info["path"].removesuffix("meta/info.json")
    split = {
        k: [f for f in files if f["path"].startswith(base + prefix)]
        for k, prefix in (("data", "data/"), ("left", VIDEO), ("meta", "meta/"))
    }
    totals = {k: sum(f["size"] for f in fs) for k, fs in split.items()}
    totals["all"] = sum(f["size"] for f in files)
    if schema != "early" and not (
        m["fps"] == 30
        and m["codebase_version"] == "v3.0"
        and shapes.get(CAM) == [480, 640, 3]
        and totals["left"]
        and totals["data"]
    ):
        raise ValueError(f"Unexpected schema in {repo}")
    keys = {f["lfs"]["oid"] for f in split["data"] + split["left"]}
    details = {
        "schema": schema,
        "codebase": m["codebase_version"],
        "robot": m["robot_type"],
        "fps": m["fps"],
        "episodes": m["total_episodes"],
        "frames": m["total_frames"],
        "tasks": m["total_tasks"],
        "hours": m["total_frames"] / m["fps"] / 3600,
        "bytes": totals,
        "info_path": info["path"],
        "info_git_blob": info["oid"],
        "left_shards": len(split["left"]),
        "data_shards": len(split["data"]),
        "fields": shapes,
    }
    return r | details, keys


def summarize(rows):
    frames = sum(x["frames"] for x in rows)
    return {
        "repos": len(rows),
        "frames": frames,
        "episodes": sum(x["episodes"] for x in rows),
        "hours": round(sum(x["hours"] for x in rows), 8),
        "bytes": {
            group: sum(x["bytes"][group] for x in rows)
            for group in ("data", "left", "meta", "all")
        },
    }


def audit(entries, cache, workers):
    entries = sorted(entries, key=lambda x: (x["created"], x["repo"]), reverse=True)
    if len({e["repo"] for e in entries}) != len(entries):
        raise ValueError("Duplicate repository")
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(lambda x: inspect(x, cache), entries))
    # Prefer the current release. Earlier versions may contain some new data
    # but are never counted as independent hours without episode-level checks.
    seen = {}
    for row, keys in rows:
        row["shared_files_with_kept"] = dict(
            sorted(Counter(seen[k] for k in keys if k in seen).items())
        )
        if "excluded" in row:
            continue
        if row["repo"].endswith("_v0"):
            row["excluded"] = "superseded"
        elif row["schema"] == "early":
            row["excluded"] = "early_ee_schema"
        elif row["shared_files_with_kept"]:
            row["excluded"] = "shared_rgb_or_state_files"
        else:
            row["excluded"] = None
            seen.update({k: row["repo"] for k in keys})
    rows = sorted([v for v, _ in rows], key=lambda r: r["repo"])
    kept = [r for r in rows if not r["excluded"]]
    groups = {"all": kept, "official_v3": [x for x in kept if "v3" in x["collections"]]}
    groups.update({s: [x for x in kept if x["schema"] == s] for s in ("legacy", "wbt")})
    return {
        "description": "Candidate WBT catalog before episode QC or train/validation/test splits. "
        "Hours are total_frames/fps/3600. No duplicate camera hours. "
        "Older _v0 and ee_state releases excluded, then entire repositories sharing an "
        "identical data or left RGB LFS object excluded, preferring newer creation time. "
        "Renamed, reencoded or partly reused episodes may remain. Do not sum overlapping groups.",
        "collections": {"v2": V2_COLLECTION, "v3": V3_COLLECTION},
        "totals": {k: summarize(v) for k, v in groups.items()},
        "reasons": dict(Counter(r["excluded"] or "candidate" for r in rows)),
        "sources": rows,
    }


def legacy_probe(table, model):
    """Test all wrist permutations via constancy of the tool point in its wrist frame."""
    from itertools import permutations

    import mujoco as mj
    import numpy as np

    def col(key):
        return np.stack(table[STATE + key].to_pylist())

    x, y, z, w = col("state_base_pose")[:, 3:].T
    gravity = np.column_stack(
        [2 * (w * y - x * z), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1]
    )
    rms = float(np.sqrt(np.mean((gravity - col("state_base_rot")[:, :3]) ** 2)))
    poses = np.column_stack([col(name) for name in LEGACY[1:]])[::10]
    sides = ["left", "right"]
    ee = np.stack([col(s + "_ee_pose_gripper_torso") for s in sides], axis=1)[::10]
    wrists = [model.body(f"robot/{s}_wrist_yaw_link").id for s in sides]
    torso = model.body("robot/torso_link").id
    d = mj.MjData(model)
    errors = {}
    for perm in permutations([4, 5, 6]):
        offsets = []
        reordered = poses.copy()
        for start in (15, 22):
            reordered[:, start + 4 : start + 7] = poses[:, start + np.asarray(perm)]
        for q, tool in zip(reordered, ee, strict=True):
            d.qpos[7:] = q
            mj.mj_kinematics(model, d)
            world = tool[:, :3] @ d.xmat[torso].reshape(3, 3).T + d.xpos[torso]
            wrist_relative = np.einsum(
                "ni,nij->nj", world - d.xpos[wrists], d.xmat[wrists].reshape(2, 3, 3)
            )
            offsets.append(wrist_relative)
        errors["".join(map(str, perm))] = float(np.std(offsets, axis=0).mean() * 1000)
    return {"gravity_xyzw_rmse": rms, "poses": len(poses), "tool_offset_std_mm": errors}


def wbt_probe(table):
    import numpy as np

    q = np.stack(table[STATE + "robot_q_current"].to_pylist())
    ref = np.stack(table["action.robot_wrist_ref"].to_pylist())
    corr = np.corrcoef(q[:, [26, 27, 28, 33, 34, 35]].T, ref.T)[:6, 6:]
    return {
        "q_abs_mean_wxyz": np.abs(q[:, 3:7]).mean(0).tolist(),
        "max_abs_quat_norm_error": float(
            np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1))
        ),
        "max_correlation_index": corr.argmax(0).tolist(),
        "wrist_ref_same_index_correlations": np.diag(corr).tolist(),
    }


def probes(result, cache, xml):
    import mujoco as mj
    import pyarrow.parquet as pq

    from scripts.fetch_g1 import SOURCES, fetch

    model = mj.MjModel.from_xml_path(str(xml))
    if model.nq != 36:
        raise ValueError("Expected G1 29 DoF model")
    wanted = {
        PREFIX + "Brainco_Put_Clothes_Into_Washing_Machine": 2,
        PREFIX + "Brainco_Supermarket_Shelf_Organizing": 2,
        PREFIX + "Inspire_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher": 6,
        **{ds: 0 for ds, _ in SOURCES.values()},
    }
    rows = []
    for r in result["sources"]:
        repo, rev = r["repo"], r["revision"]
        if repo not in wanted:
            continue
        name = f"data/chunk-000/file-{wanted[repo]:03d}.parquet"
        tree = json.loads((cache / "tree" / (rev + ".json")).read_text())
        info = next(f for f in tree if f["path"] == name)
        root = cache / "raw" / repo.split("/")[-1]
        for label, ds in SOURCES.items():
            old = Path("data") / label
            if ds == (repo, rev) and (old / name).exists():
                root = old
        _, sha = fetch(root, name, info, "https://huggingface.co", repo, rev)
        table = pq.read_table(root / name)
        metrics = (
            legacy_probe(table, model) if r["schema"] == "legacy" else wbt_probe(table)
        )
        rows.append(
            {
                "repo": repo,
                "revision": rev,
                "path": name,
                "sha256": sha,
                "frames": table.num_rows,
                **metrics,
            }
        )
    if len(rows) != len(wanted):
        raise ValueError("Expected all five probe repositories")
    return {
        "model_xml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        "mujoco": mj.__version__,
        "method": "Legacy. Compare xyzw-derived projected gravity against state_base_rot over all rows. "
        "Use every tenth row with the torso-relative gripper point. Express it in the FK wrist-yaw frame. "
        "Report mean of the six within-shard coordinate standard deviations, in millimeters. "
        "456 uses raw arm array order and 564 follows declared wrist names. "
        "WBT. Compare the six measured wrist slots with the provided wrist references. "
        "The comparison cannot verify absolute joint conventions across all repositories.",
        "samples": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("runs/g1sources"))
    p.add_argument("--out", type=Path, default=Path("results/v2/sources.json"))
    p.add_argument(
        "--snapshot",
        type=Path,
        help="Recheck pinned repository revisions using original license and collection metadata",
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--probe-xml",
        type=Path,
        help="Run the optional five-shard calibration check with the G1 Amber XML, MuJoCo and PyArrow",
    )
    a = p.parse_args()
    if a.snapshot:
        rows = json.loads(a.snapshot.read_text())["sources"]
        entries = [
            {
                name: r[name]
                for name in [
                    "repo",
                    "revision",
                    "created",
                    "license",
                    "gated",
                    "collections",
                ]
            }
            for r in rows
        ]
    else:
        entries = list(catalog(a.cache))
    result = audit(entries, a.cache, a.workers)
    print(json.dumps(result["totals"], indent=2))
    print(result["reasons"])
    if a.probe_xml:
        checks = probes(result, a.cache, a.probe_xml)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    if a.probe_xml:
        a.out.with_name(a.out.stem + "_alignment.json").write_text(
            json.dumps(checks, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
