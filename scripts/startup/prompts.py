"""Paired 4 s simulation probes for equal-length unseen walk and stand instructions."""

import argparse
import copy
import time
from pathlib import Path

import torch

from aoc.duplex import tokens
from scripts.startup.cases import D, episodes, observations
from scripts.startup.inference import Qwen
from scripts.startup.plant import run_group

PROMPTS = {"go": "Please walk forward now.", "stop": "Please stand still now."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("--limit", type=float, default=10.5)
    p.add_argument("--spare", type=float, default=4)
    args = p.parse_args()
    t0 = time.time()
    q = Qwen(args.weights, args.limit, args.spare)
    q.check(observations(9, [0, 2, 4, 6]))
    assert all(len(tokens(q.tok, s)) == 5 for s in PROMPTS.values())
    dest = D / "live-5000-5"
    dest.mkdir(exist_ok=True)
    head = copy.deepcopy(q.net.head)
    head.load_state_dict(
        torch.load(D / "fit42/recover.pt", map_location="cpu", weights_only=True)
    )
    for mode, prompt in PROMPTS.items():
        name = "recover_" + mode
        q.heads[name] = head.eval()
        tasks = [(e, "initial", op) for op in [mode, name] for e in episodes("test")]
        if all((dest / f"{e}-{phase}-{op}.json").exists() for e, phase, op in tasks):
            continue

        def decide(requests, mode=mode, prompt=prompt):
            for sample, _, key in requests:
                if key == mode:
                    assert sample["task"] == prompt
                sample["task"] = prompt
            return q.decide(requests)

        run_group(tasks, decide, dest, delay=5)
    from scripts.startup.trigger import test_trigger

    test_trigger(q)
    q.flag.set()
    print(
        "finished",
        q.count,
        torch.cuda.max_memory_allocated() / 2**20,
        time.time() - t0,
        flush=True,
    )


if __name__ == "__main__":
    main()
