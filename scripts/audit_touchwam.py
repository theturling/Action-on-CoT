"""Download only pinned public G1 annotation indices, verify against upstream digests."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

SETS = [
    (
        "HumanoidEveryday",
        "18459b4cdfbac7fb5f459df2403a214ac91695ce",
        "humanoid_everyday_g1",
        "b8f1668b5b46945f25b2b0f3ae53a741a8831443a3eac58b4051749f27ed6758",
    ),
    (
        "Dex3",
        "24c86acb43a19fa9dd3579eab5e9bfb8317cf991",
        "dex3",
        "d46c9c0d09d9aa3bd4cae534de986fc1a7b659818eab1762d84c8db15ff977fc",
    ),
]


def fetch(url, path, digest):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.is_file():
        tmp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "120", "--retry", "2", url, "-o", str(tmp)],
            check=True,
        )
        tmp.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("hash mismatch")
    return path


def main():
    report = {}
    hub = os.getenv("HF_ENDPOINT", "https://huggingface.co")
    for name, rev, g1, checksum in SETS:
        root = Path("data/touchwam") / g1
        url = f"{hub}/datasets/PHANES-AI/TouchWAM-{name}/resolve/{rev}/annotations/"
        j = json.loads(
            fetch(url + "SNAPSHOT.json", root / "snapshot.json", checksum).read_text()
        )
        src = j["sources"][g1]
        meta = src["reader_config"]
        key = "sources/" + g1 + "/episodes.parquet"
        t = pq.read_table(fetch(url + key, root / "episodes.parquet", j["files"][key]))
        if len(t) != src["episodes"]:
            raise ValueError("index mismatch")
        report[g1] = dict(
            revision=rev,
            snapshot_sha256=checksum,
            episodes=len(t),
            hours=src["legal_hours"],
            windows=src["windows"],
            columns=t.column_names,
            **{
                k: meta[k]
                for k in ["modality", "action_representation", "anchor", "rotation"]
            },
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
