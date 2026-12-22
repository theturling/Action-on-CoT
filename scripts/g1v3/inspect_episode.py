"""Write an offline viewer from actual v3 observations and their weak annotations."""

import argparse
import base64
import itertools
import json
from pathlib import Path

import numpy as np

from aoc.v2 import part
from aoc.v3 import decode_latent
from aoc.v3_phases import PhaseBook


def observations(root, row, book):
    """Preserve the cached JPEG bytes. Hand traces use the original sensor clock."""
    x, valid = decode_latent(part(root, row["hand_z"]), row["frames"])
    hand = row["hand_type"]
    cols = slice(6, 7) if hand == "Dex1" else slice(2, 6)
    used = valid[..., cols]
    n = used.sum(-1)
    aperture = np.where(used, x[..., cols], 0).sum(-1) / n.clip(min=1)
    aperture = np.where(n >= (1 if hand == "Dex1" else 3), aperture.round(4), None)
    file, start, count = row["rgb"]
    if (
        not (root / file).resolve().is_relative_to(root)
        or count != (row["frames"] - 1) // 6
    ):
        raise ValueError("invalid preview")
    frames = []
    with (root / file).open("rb") as f:
        f.seek(8 * start)
        bounds = np.frombuffer(f.read((count + 1) * 8), "<u8").tolist()
        for j, (a, b) in enumerate(itertools.pairwise(bounds), 1):
            if not 0 < b - a < 1 << 20:
                raise ValueError("invalid JPEG table")
            f.seek(a)
            payload = f.read(b - a)
            if not (payload.startswith(b"\xff\xd8") and payload.endswith(b"\xff\xd9")):
                raise ValueError("invalid cached JPEG")
            t = 6 * j
            label = book.describe(row, t)
            frames.append(
                dict(frame=t, jpg=base64.b64encode(payload).decode("ascii"), **label)
            )
    return {
        "hand": hand,
        "id": row["episode"],
        "task": row["task"],
        "offset": row["offset_frame"],
        "traces": aperture.tolist(),
        "frames": frames,
        "split": row["split"],
    }


def render(data, episodes):
    data = data.resolve()
    if not episodes and not json.loads((data / "v3.json").read_text()).get("preview"):
        raise ValueError("specify --episode on the full corpus")
    book = PhaseBook(data / "phases")
    selected = []
    with (data / "index.jsonl").open() as f:
        for row in map(json.loads, f):
            if not row["simulated"] and (
                row["episode"] in episodes if episodes else row["split"] == "train"
            ):
                selected.append(observations(data, row, book))
    if not selected or set(episodes) - {r["id"] for r in selected}:
        raise ValueError("missing real recording")
    payload = json.dumps(
        selected, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    template = Path(__file__).with_name("inspect_episode.html").read_text()
    return template.replace("__PAYLOAD__", payload.replace("<", r"\u003c"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--episode", action="append", default=[])
    p.add_argument("--out", type=Path, default=Path("runs/g1-v3-preview.html"))
    a = p.parse_args()
    html = render(a.data, a.episode)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(html)
    print(a.out.resolve())


if __name__ == "__main__":
    main()
