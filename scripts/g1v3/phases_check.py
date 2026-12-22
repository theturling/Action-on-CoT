"""Optional independent FK and Qwen token-length checks for the phase release."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from aoc.v2 import decompress, part
from scripts.g1v3.phases_build import sha, wrists


def check_fk(root, xml):
    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    torso = model.body("robot/torso_link").id
    ids = [model.body(f"robot/{side}_wrist_yaw_link").id for side in ("left", "right")]
    spans = Counter()
    samples = Counter()
    maximum = 0.0
    with (root / "index.jsonl").open() as f:
        for row in map(json.loads, f):
            group = row["group"]
            if spans[group] >= 10:
                continue
            spans[group] += 1
            q = decompress(part(root, row["pose"]))[::19]
            local = wrists(q[:, 22:])
            for frame, expected in zip(q, local, strict=True):
                data.qpos[:] = frame
                mj.mj_normalizeQuat(model, data.qpos)
                mj.mj_kinematics(model, data)
                actual = (data.xpos[ids] - data.xpos[torso]) @ data.xmat[torso].reshape(
                    3, 3
                )
                maximum = max(
                    maximum, float(np.linalg.norm(expected - actual, axis=1).max())
                )
                samples[group] += 1
    if not samples or not np.isfinite(maximum) or maximum > 1e-8:
        raise ValueError("wrist FK mismatch")
    return {
        "xml_sha256": sha(xml),
        "sampled_spans": spans,
        "samples": samples,
        "max_error_m": maximum,
    }


def check_tokens(vocabulary, tokenizer):
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(tokenizer))
    counts = json.loads(vocabulary.read_text())
    hist = Counter()
    for phrase, n in counts.items():
        hist[len(t.encode(phrase, add_special_tokens=False).ids)] += n
    return {
        "tokenizer_sha256": sha(tokenizer),
        "phrases": len(counts),
        "weighted_histogram": hist,
        "max_tokens": max(hist),
        "mean_tokens": sum(k * v for k, v in hist.items()) / sum(hist.values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--xml", type=Path)
    p.add_argument("--vocabulary", type=Path)
    p.add_argument("--tokenizer", type=Path)
    a = p.parse_args()
    result = {}
    if a.xml and a.source:
        result["fk"] = check_fk(a.source.resolve(), a.xml)
    if a.vocabulary and a.tokenizer:
        result["tokens"] = check_tokens(a.vocabulary, a.tokenizer)
    if not result:
        p.error("supply --source and --xml, or --vocabulary and --tokenizer")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
