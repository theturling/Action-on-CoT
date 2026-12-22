"""G1 v3. Body actions, independent hand measurements and commands, synchronized RGB."""

import io
import json
import os
import zlib
from pathlib import Path

import numpy as np

from aoc import v2
from aoc.latent import KEY
from aoc.v3_phases import PhaseBook

FORMAT = "g1-v3.0"
HAND_NAMES = ("none", "Brainco", "Inspire", "Dex1")


def slots(x, hand):
    """Map storage layout [left 6, right 6] to per-hand function slots."""
    x = x.reshape(-1, 2, 6)
    y = np.zeros((len(x), 2, 7), dtype=x.dtype)
    if hand == "Dex1":
        y[..., 6] = x[..., 0]
    elif hand in HAND_NAMES[1:3]:
        y[..., :6] = x
    else:
        raise ValueError("unknown hand")
    return y


def encode_latent(decoded, hand):
    """Serialize canonical per-frame feedback and command codes, with independent masks."""
    arrays = [
        np.stack([slots(decoded[k + suffix], hand) for k in ("state", "cmd")])
        for suffix in ("", "_valid")
    ]
    x, valid = arrays
    if not np.isfinite(x).all() or np.any(x[~valid]):
        raise ValueError("invalid masked hand latent")
    # Time-contiguous lanes compress inactive slots, repeats and quantized commands.
    raw = x.transpose(0, 2, 3, 1).astype("<f4").tobytes()
    return zlib.compress(raw + np.packbits(valid, bitorder="little").tobytes(), 3)


def decode_latent(blob, n):
    if not 1 <= n <= 500000:
        raise ValueError("bad hand length")
    count = n * 28
    size = 4 * count + (count + 7) // 8
    decoder = zlib.decompressobj()
    out = decoder.decompress(blob, size + 1)
    if not decoder.eof or decoder.unused_data or len(out) != size:
        raise ValueError("hand latent length mismatch")
    x = np.frombuffer(out, "<f4", count).reshape(2, 2, 7, n).transpose(0, 3, 1, 2)
    valid = np.unpackbits(
        np.frombuffer(out, "u1", offset=count * 4), count=count, bitorder="little"
    )
    return x, valid.reshape(x.shape).astype(bool)


def unpack_hands(x, valid, t, hand, wait=False):
    """Match the 10 proprio slots and 10 future body knots. No commands in the input."""
    if hand == "none":
        shape = (len(t), 10, 2, 7)
        state, cmd, prior = np.zeros((3, *shape), dtype="f")
        state_ok, cmd_ok, prior_ok = np.zeros((3, *shape), dtype=bool)
    else:
        # Sensor history: six most recent real samples at 30 Hz. Empty slots are masked.
        lag = np.arange(6)
        hist = t[:, None] - lag
        steps = (KEY + 1) * 30
        i = t[:, None] + steps // 50
        j = i + (steps % 50 != 0)
        if hist.min() < 0 or j.max() >= x.shape[1]:
            raise ValueError("hand window outside span")
        if wait:
            # Only the common observed prefix can be used on the counterfactual branch.
            hist = hist.clip(max=t[0])
            i = j = np.full_like(i, t[0])
        prior = np.zeros((len(t), 10, 2, 7), dtype="f")
        prior_ok = np.zeros(prior.shape, dtype=bool)
        ix = 9 - lag * 50 // 30
        prior[:, ix], prior_ok[:, ix] = x[0, hist], valid[0, hist]
        fraction = ((steps % 50) / 50).astype("f")[:, None, None]
        state_ok = valid[0, i] & valid[0, j]
        state = np.where(state_ok, x[0, i] * (1 - fraction) + x[0, j] * fraction, 0)
        # Commands are piecewise constant. Never interpolate across an actuator step.
        cmd, cmd_ok = x[1, i], valid[1, i]
        if wait:
            cmd.fill(0)
            cmd_ok.fill(False)
    return {
        "hand_id": np.full(2, HAND_NAMES.index(hand), dtype="i8"),
        "hand_prior": prior,
        "hand_valid": prior_ok,
        "hand_target": state,
        "hand_target_valid": state_ok,
        "hand_cmd_target": cmd,
        "hand_cmd_valid": cmd_ok,
    }


def rgb_frames(root, loc, ids):
    """Read only the requested JPEGs. loc uses frame indices in the 5 Hz cache."""
    from PIL import Image

    name, first, length = loc
    file = (root / name).resolve()
    if (
        not file.is_relative_to(root)
        or first < 0
        or ids.min() < 0
        or ids.max() >= length
    ):
        raise ValueError("invalid camera slice")
    frames = []
    with file.open("rb") as fp:
        for j in first + ids:
            fp.seek(int(j) * 8)
            a, b = (int(v) for v in np.frombuffer(fp.read(16), "<u8"))
            if not 0 < b - a <= 1 << 20:
                raise ValueError("bad camera table")
            fp.seek(a)
            with Image.open(io.BytesIO(fp.read(b - a))) as img:
                if img.mode != "RGB" or img.size != (320, 240):
                    raise ValueError("bad camera geometry")
                frames.append(np.asarray(img))
    return np.stack(frames)


def eye():
    value = os.getenv("AOC_V3_EYE", "left")
    if value not in ("left", "right"):
        raise ValueError("choose left or right")
    return value


def select_eye(row, view):
    if view == "right" and not row["simulated"]:
        name, start = row["views"]["head_stereo_right"]
        row["camera"] = [name, start]
        row["ego"] = f"ego_right/{row['source']}/" + name.split("/", 2)[-1]
        row["rgb"] = row["rgb_right"]


class Corpus(v2.Corpus):
    def __init__(self, root, split="train"):
        self.meta = json.loads((Path(root) / "v3.json").read_text())
        if self.meta["format"] != FORMAT:
            raise ValueError("unknown G1 v3 release")
        super().__init__(root, split)
        self.phases = PhaseBook(self.root / "phases")
        view = eye()
        for r in self.rows:
            select_eye(r, view)
            if r["simulated"]:
                if r.get("rgb") or r.get("hand_z"):
                    raise ValueError(
                        "synthetic motion must have no recorded sensor channels"
                    )
            elif not (r.get("rgb") and r.get("hand_z") and r["fps"] == 30):
                raise ValueError("missing G1 v3 modality")

    def example(self, r, t, kind="natural", prompt=None):
        sample = v2.example(
            self.root, self.codec, r, t, kind, prompt, image_reader=rgb_frames
        )
        frames = sample["frame"] - r["offset_frame"]
        x, valid = (
            (None, None)
            if r["simulated"]
            else decode_latent(v2.part(self.root, r["hand_z"]), r["frames"])
        )
        sample.update(
            unpack_hands(x, valid, frames, r.get("hand_type", "none"), kind == "wait")
        )
        variant = (int(t) // (r["fps"] // 5)) % 3 if self.split == "train" else 0
        sample["phase"] = self.phases.labels(
            r,
            frames,
            variant=variant,
            kind=kind if kind in ("go", "wait") else "natural",
        )
        return sample

    def physical_pair(self, i):
        xs = super().physical_pair(i)
        for x in xs:
            x.update(unpack_hands(None, None, x["frame"], "none"))
            x["phase"] = self.phases.labels(
                {"frames": int(x["frame"][-1]) + 1}, x["frame"], kind=x["kind"]
            )
        return xs
