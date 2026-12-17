#!/usr/bin/env python3
"""Fit fall-to-all-fours motion primitives and qualify the handoff in MuJoCo."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import repeat
from pathlib import Path

import mujoco
import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM.parent / "hardware")]

from getup_reference import WAYPOINTS  # noqa: E402
from mico.env import ACT_JOINTS, SCENE_XML  # noqa: E402
from mico.fall_recovery import (  # noqa: E402
    ORIENTATIONS, PROFILES, RECOVERY_TIMEOUT, FallPlant, is_prone, play, prone_error, split_falls, stand_tail,
)

SPLIT_SEED = 1407
PREPARE_SECONDS = 1.15
ROLL_SECONDS = np.array([.58, .63])
ROLL_SETTLE = .92
PUSH_SECONDS = np.array([1.10, .25, .80, .35, 1., 1.])
PUSH_JOINTS = ("hip_pitch", "knee", "ankle", "shoulder_pitch", "shoulder_roll", "elbow", "neck_pitch")
STAGE_TIMEOUT = 15.
RETRY_REFERENCE_SECONDS = 1.66


@lru_cache(maxsize=None)
def plant_at(bundle: Path, profile: str) -> FallPlant:
    return FallPlant(bundle, profile)


def authored_poses(plant: FallPlant) -> np.ndarray:
    env = plant.env
    default = env.keyframes["walk_ready"][env.act_qpos]
    prone, reach, push = (np.array([joints.get(joint, angle) for joint, angle in zip(ACT_JOINTS, default)])
                          for _, joints, _, _ in WAYPOINTS[:3])
    fours = env.fours[0, env.act_qpos]
    return np.clip([prone, reach, push, fours], plant.lo, plant.hi)


def roll_points(plant: FallPlant, values: np.ndarray, prone: np.ndarray):
    goals = plant.lo + values[:-2].reshape(2, -1) * (plant.hi - plant.lo)
    times = ROLL_SECONDS * (.65 + .7 * values[-2:])
    return [*zip(goals, times), (prone, ROLL_SETTLE)]


def push_points(values: np.ndarray, authored: np.ndarray):
    _, reach, push, fours = authored.copy()
    offsets = .7 * (values[:-6].reshape(2, -1) - .5)
    for pose, delta in zip((reach, push), offsets):
        for joint, angle in zip(PUSH_JOINTS, delta):
            if joint == "neck_pitch":
                pose[ACT_JOINTS.index(joint)] += angle
            else:
                pose[ACT_JOINTS.index("left_" + joint)] += angle
                pose[ACT_JOINTS.index("right_" + joint)] -= angle
    times = PUSH_SECONDS * (.63 + .74 * values[-6:])
    return list(zip((reach, reach, push, push, fours, fours), times))


def reflect_roll(plant: FallPlant) -> bool:
    """Use the side already lower when the fall is noticeably asymmetric."""
    return bool(plant.feedback.gravity[0] > .035)


def stage_one(plant: FallPlant, stages: dict, *, impact: bool, retry: bool = False) -> tuple[bool, int, int]:
    poses = authored_poses(plant)
    prone = poses[0]
    authored_push = np.full(2 * len(PUSH_JOINTS) + 6, .5)
    push = np.asarray(stages.get("push", authored_push))
    roll = stages.get("roll")
    deadline = plant.seconds + STAGE_TIMEOUT
    options = dict(verify=True, record_impact=impact, deadline=deadline)
    rolled = pushed = 0
    reflected = False
    ready = play(plant, [(prone, PREPARE_SECONDS)], **options)
    while not ready and plant.seconds + plant.dt <= deadline + 1e-9:
        front = is_prone(plant, prone)
        if front and pushed < 2:
            ready = play(plant, push_points(push if pushed == 0 else authored_push, poses), **options)
            pushed += 1
            if not ready:
                ready = play(plant, [(prone, PREPARE_SECONDS)], **options)
        elif not front and roll is not None and rolled < 3:
            reflected = reflect_roll(plant) if rolled == 0 else not reflected
            ready = play(plant, roll_points(plant, np.asarray(roll), prone), reflect=reflected, **options)
            rolled += 1
        else:
            break
    if ready and retry:
        # Enter from a later supported reference pose after the first Recovery lost balance.
        entry = plant.recovery.ref_act[round(RETRY_REFERENCE_SECONDS / plant.dt)]
        play(plant, [(entry, 1.30)], record_impact=impact, deadline=deadline)
        ready = play(plant, [(entry, 1.20)], **options)
    return ready, rolled, pushed


def read_policy(path: Path, plant: FallPlant) -> dict:
    policy = json.loads(path.read_text())
    if policy["model"] != plant.env.model_id or policy["dt"] != plant.dt:
        raise ValueError("policy is for another scene or control rate")
    sizes = {"roll": 2 * len(plant.lo) + 2, "push": 2 * len(PUSH_JOINTS) + 6}
    stages = policy["stages"]
    if not stages or set(stages) - set(sizes):
        raise ValueError("invalid fall recovery stages")
    for name, params in stages.items():
        params = np.asarray(params)
        if params.shape != (sizes[name],) or not np.all((0. <= params) & (params <= 1.)):
            raise ValueError(f"invalid parameters for {name}")
    return stages


def trial_score(values, stage, bundle, trials, roll):
    scores, hits = [], 0
    for profile, index, seed in trials:
        plant = plant_at(bundle, profile)
        poses = authored_poses(plant)
        prone = poses[0]
        plant.reset(plant.env.fallen[index], seed)
        if stage == "push" and roll is not None:
            hit, _, _ = stage_one(plant, {"roll": roll, "push": values}, impact=False)
            elapsed = plant.seconds
            stood = hit and stand_tail(plant, "fours", RECOVERY_TIMEOUT, impact=False)[0]
            hits += int(stood)
            scores.append(7. * stood + 2. * hit - .04 * elapsed)
            continue
        play(plant, [(prone, PREPARE_SECONDS)])
        if stage == "roll":
            # Only collect credit for motion from poses that still need to turn over after preparation.
            if is_prone(plant, prone):
                continue
            play(plant, roll_points(plant, values, prone), reflect=reflect_roll(plant))
            error = prone_error(plant, prone)
            hit = is_prone(plant, prone)
            score = 2. * hit + 1. / (1. + error) - .025 * min(np.linalg.norm(plant.feedback.gyro), 4.)
        else:
            hit = play(plant, push_points(values, poses), verify=True)
            loads, other_load, _ = plant.loads()
            near = np.mean(np.minimum(loads / .7, 1.)) * np.exp(-other_load)
            score = 2. * hit + .5 * near - .08 * plant.seconds
        hits += int(hit)
        scores.append(score)
    return float(np.mean(scores)) if scores else 0., hits, len(scores)


def fit_stage(pool, bundle, fit, stage, rng, population, generations, stage_dir, warm, challenge, chain):
    plant = plant_at(bundle, "fitted")
    if stage == "roll":
        length = 2 * len(plant.lo) + 2
        center = np.full(length, .5)
        spread = np.full(length, .34)
        groups = ("back", "inverted", "left", "right")
        stage_pools = {}
        for name in groups:
            starts = []
            for index in fit[name][:30]:
                plant.reset(plant.env.fallen[index], index + 6701)
                prone = authored_poses(plant)[0]
                play(plant, [(prone, PREPARE_SECONDS)])
                if not is_prone(plant, prone):
                    starts.append(index)
            if not starts:
                raise ValueError(f"roll training has no qualifying {name} starts")
            stage_pools[name] = np.asarray(starts)
    else:
        length = 2 * len(PUSH_JOINTS) + 6
        center = np.full(length, .5)
        spread = np.full(length, .22)
        groups = ORIENTATIONS if chain else ("front",)
        stage_pools = {name: np.asarray(fit[name]) for name in groups}

    warm_start = warm.get(stage)
    if warm_start is not None:
        center = np.asarray(warm_start)
        if center.shape != (length,):
            raise ValueError(f"wrong warm start dimensions for {stage}")
        spread *= .55

    def batch(names, count):
        jobs = []
        for name in names:
            indices = stage_pools[name]
            for index in rng.choice(indices, min(count, len(indices)), replace=False):
                jobs.append((rng.choice(PROFILES), int(index), int(rng.integers(1 << 30))))
        return jobs

    # Keep one development panel from the training partition to compare finalists across generations.
    development = [*batch(groups, 5 if stage == "roll" else 4 if chain else 12), *challenge]
    leader, best = center.copy(), -np.inf
    log = []
    for generation in range(generations):
        count = 1 if stage == "roll" or chain else 4
        trials = [*batch(groups, count), *challenge]
        mutants = np.clip(rng.normal(center, spread, (population - 2, length)), 0., 1.)
        samples = np.vstack((leader, center, mutants))
        roll = warm.get("roll") if chain else None
        scores = list(pool.map(trial_score, samples, repeat(stage), repeat(bundle), repeat(trials), repeat(roll)))
        ranked = np.argsort([x[0] for x in scores])[::-1]
        elite = samples[ranked[:max(5, population // 10)]]
        center = .25 * center + .75 * elite.mean(axis=0)
        spread = .45 * spread + .55 * np.maximum(.09, elite.std(axis=0))
        finalists = np.vstack((leader, samples[ranked[:5]], center))
        compared = list(pool.map(trial_score, finalists, repeat(stage), repeat(bundle), repeat(development), repeat(roll)))
        champion = int(np.argmax([x[0] for x in compared]))
        score, hits, count = compared[champion]
        if score > best:
            leader, best = finalists[champion].copy(), score
        entry = dict(generation=generation + 1, population=population, score=score, successes=hits, trials=count)
        print(stage, entry, flush=True)
        log.append(entry)
        write_json(stage_dir / f"{stage}_training.json", log)
        write_json(stage_dir / f"{stage}_checkpoint.json", leader.tolist())
    return leader


def write_json(path: Path, data) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def stamp_run(path: Path, bundle: Path, args, model: FallPlant, fit, holdout) -> None:
    frozen = path / "frozen"
    frozen.mkdir(exist_ok=True)
    config = bundle / "robot.json"
    bundle_files = [config, *(bundle / file for file in json.loads(config.read_text())["policies"].values())]
    files = [Path(__file__), SIM / "scripts" / "getup_reference.py", SIM / "scripts" / "eval_fall_recovery.py",
             SIM / "pyproject.toml", SIM / "uv.lock", SIM.parent / "hardware" / "servo_bench.py",
             *sorted((SIM / "mico").glob("*.py")), *bundle_files,
             *sorted((SIM.parent / "hardware" / "harambot_runtime").glob("*.py")),
             *sorted(SCENE_XML.parent.rglob("*"))]
    hashes = {}
    for source in files:
        if source.is_file():
            destination = (source.relative_to(SIM.parent) if source.is_relative_to(SIM.parent)
                           else Path("bundle") / source.relative_to(bundle))
            raw = source.read_bytes()
            hashes[str(destination)] = hashlib.sha256(raw).hexdigest()
            target = frozen / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    write_json(path / "provenance.json", dict(
        model=model.env.model_id, dt=model.dt, bundle=str(bundle), arguments={
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        python=platform.python_version(), mujoco=mujoco.__version__, numpy=np.__version__,
        split_seed=SPLIT_SEED, fit=fit, holdout=holdout, sha256=hashes,
    ))
    for name in ("warm_start", "chain_challenges"):
        source = getattr(args, name)
        if source is not None:
            (path / f"{name}.json").write_bytes(source.read_bytes())


def challenges_at(path: Path, fit: dict, plant: FallPlant) -> list:
    report = json.loads(path.read_text())
    if report["partition"] != "fit" or report["model"] != plant.env.model_id:
        raise ValueError("chain challenges must come from the fit partition of the current model")
    cases = []
    for trial in report["trials"]:
        if trial["mode"] == "trained" and not trial["success"]:
            if trial["index"] not in fit[trial["orientation"]]:
                raise ValueError("chain challenge overlaps the holdout partition")
            cases.append((trial["profile"], trial["index"], trial["seed"]))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle", type=Path, default=SIM.parent / "out_robot")
    parser.add_argument("--stage", choices=("roll", "push", "both"), default="both")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--population", type=int, default=72)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--seed", type=int, default=43617)
    parser.add_argument("--warm-start", type=Path, help="optional policy.json from an earlier fit")
    parser.add_argument("--chain-challenges", type=Path,
                        help="fine-tune push on complete Recovery, including failures from this fit-partition report")
    args = parser.parse_args()
    if min(args.workers, args.generations) < 1 or args.population < 12:
        parser.error("workers and generations must be positive, with at least 12 candidates")
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = args.bundle.resolve()
    plant = plant_at(bundle, "fitted")
    fit, holdout = split_falls(plant.env.model_id, SPLIT_SEED)
    stages = ("roll", "push") if args.stage == "both" else (args.stage,)
    warm = read_policy(args.warm_start, plant) if args.warm_start else {}
    chain = bool(args.chain_challenges)
    if chain and (args.stage != "push" or set(warm) != {"roll", "push"}):
        parser.error("chain fine-tuning requires --stage push and a fully trained --warm-start")
    challenge = challenges_at(args.chain_challenges, fit, plant) if chain else []
    stamp_run(args.output, bundle, args, plant, fit, holdout)
    learned = warm.copy()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stage in stages:
            seed = args.seed + (0 if stage == "roll" else 1)
            params = fit_stage(pool, bundle, fit, stage, np.random.default_rng(seed), args.population,
                               args.generations, args.output, warm, challenge, chain)
            learned[stage] = params.tolist()
            write_json(args.output / "policy.json", dict(model=plant.env.model_id, dt=plant.dt, stages=learned))


if __name__ == "__main__":
    main()
