"""Run counterfactuals, dose, and real sensor-feedback evaluations from a separate worktree."""

import argparse
import time
from pathlib import Path

import torch

from scripts.startup.cases import PLAN, D, episodes, observations
from scripts.startup.eval_cases import evaluate
from scripts.startup.inference import Qwen
from scripts.startup.recovery import fit_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=float, default=9.8)
    p.add_argument("--spare", type=float, default=3.3)
    p.add_argument("--stage", default="all")
    a = p.parse_args()
    t0 = time.time()
    q = Qwen(a.weights, a.limit, a.spare)

    def roll(step, phase, modes, delay=5):
        from scripts.startup.plant import run_group

        q.reload(step)
        dest = D / f"live-{step}-{delay}"
        dest.mkdir(exist_ok=True)
        for src in ("wbt", "box"):
            jobs = [
                (e, phase, mode)
                for mode in modes
                for e in episodes("test")
                if PLAN[e]["source"] == src
            ]
            for k in range(0, len(jobs), a.batch):
                batch = jobs[k : k + a.batch]
                if not all(
                    (dest / ("-".join(map(str, row)) + ".json")).exists()
                    for row in batch
                ):
                    run_group(batch, q.decide, dest, delay)

    q.check(observations(9, [0, 2, 4, 6]))
    print("checked", flush=True)
    if a.stage in ("all", "cache"):
        evaluate(q, "test", a.batch)
        evaluate(q, "train", a.batch)
        evaluate(q, "val", a.batch)
        q.reload(900)
        evaluate(q, "test", a.batch)
    if a.stage in ("all", "sim"):
        q.reload(5000)
        fit_all(q)
        roll(
            5000,
            "initial",
            [
                "base",
                "clean",
                "recover",
                "teacher_prior",
                "teacher_anchor",
                "teacher_both",
                "oracle_xy",
                "oracle_legs",
            ],
        )
        roll(5000, "idle", ["base", "clean", "recover"])
        roll(900, "initial", ["base"])
    if a.stage == "early_cross":
        # Re-evaluate base at the same batch sizes as the three cross conditions.
        roll(
            900,
            "initial",
            ["paired", "teacher_prior", "teacher_anchor", "teacher_both"],
        )
    if a.stage == "sensory":
        roll(5000, "initial", ["freeze", "idle_frame", "zero_speed", "fixed_initial"])
    if a.stage == "delay":
        q.reload(5000)
        roll(5000, "initial", ["base"], 0)
    if a.stage == "prompt":
        q.reload(5000)
        for mode in ("go", "stop"):
            roll(5000, "initial", [mode])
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
