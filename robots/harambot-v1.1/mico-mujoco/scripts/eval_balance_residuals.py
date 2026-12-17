"""Held-out paired comparisons for train_balance_residuals.py. One JSON record per rollout."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from .train_balance_residuals import Case, bundle, simulate
else:
    from train_balance_residuals import Case, bundle, simulate


def selected(models, task, flavor):
    folder = models / f"{task}_{flavor}"
    step = json.loads((folder / "selection.json").read_text())["selected"]
    with np.load(folder / f"step_{step:02}.npz") as data:
        if data["task"] != task or data["actor"] != bundle()[1]["walk"]["run"]:
            raise ValueError(f"Wrong task or base actor in {folder}")
        return data["weights"].copy()


def holdout(task, seed, archive):
    for j, terrain in enumerate(("flat", "rough", "tiled")):
        base = seed + j * 100
        if task == "stand":
            for i, gesture in enumerate(("stand_arms", "stand_head", "stand_swing", "stand_combined")):
                for push in (0., .25):
                    yield Case(base + i, terrain, gesture, push=push, archive=archive)
            for i in range(4):
                axis = i % 2
                for noisy in (False, True):
                    for pushed in (False, True):
                        yield Case(base + 10 + i, terrain, "nod", axis=axis, archive=archive,
                                   hz=(4.1, 6.25, 4.55, 5.7)[i] if noisy else 0.,
                                   amplitude=(1.15, 1.55, 1.35, 1.45)[i] if noisy else 0.,
                                   push=(.24, .27, -.26, -.28)[i] if pushed else 0.)
        else:
            commands = ((.12, 0.), (.18, .24), (.21, -.30), (.25, 0.), (.25, .20), (.22, -.14))
            for i in range(12):
                vx, turn = commands[i % len(commands)]
                yield Case(base + 30 + i, terrain, "walk", drive=130 + (7*i + j*3) % 25,
                           speed=vx, turn=turn, grip=1.6 if i >= 6 else 0., archive=archive)
            for i in range(4):
                yield Case(base + 60 + i, terrain, "walk", drive=1500 + (7*i + j*3) % 25,
                           speed=.25, grip=1.4 if i % 2 else 0., archive=archive)


def evaluate(pool, cases, policies, path):
    with path.open("x") as f:
        jobs = [(case, k, w) for case in cases for k, w in policies.items()]
        for i, row in enumerate(pool.map(simulate, jobs), 1):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if i % 50 == 0:
                print(path.name, i, "/", len(jobs), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--task", choices=("stand", "walk"), required=True)
    parser.add_argument("--seed", type=int, default=815000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--archive", action="store_true", help="Repeat on reference/assets beside hardware/")
    parser.add_argument("--variants", nargs="+", help="Defaults to all applicable policies")
    args = parser.parse_args()
    task = args.task
    variants = ["stock", "off", "smooth", "plain"]
    if task == "walk":
        variants.extend(("instant", "no_lift", "learn_lift", "learn_stop"))
    policies = {}
    for kind in args.variants or variants:
        if kind not in variants:
            parser.error(f"{kind} is not valid for {task}")
        if kind in ("stock", "off", "instant", "no_lift"):
            policies[kind] = None
        else:
            policies[kind] = selected(args.models, task, "plain" if kind == "plain" else "smooth")
    cases = list(holdout(task, args.seed, args.archive))
    with ProcessPoolExecutor(args.workers) as pool:
        evaluate(pool, cases, policies, args.out)


if __name__ == "__main__":
    main()
