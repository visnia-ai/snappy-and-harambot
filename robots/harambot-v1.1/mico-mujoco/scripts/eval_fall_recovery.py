#!/usr/bin/env python3
"""Qualify the complete fall -> measured all-fours support -> existing Recovery -> Stand chain."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from train_fall_recovery import (
    SIM, SPLIT_SEED, plant_at, read_policy, stage_one, write_json,
)
from mico.fall_recovery import (
    MAX_OTHER_LOAD, MIN_LIMB_LOAD, ORIENTATIONS, PROFILES, RECOVERY_TIMEOUT, STAND_DWELL, SUPPORT_DWELL,
    orientation, split_falls, stand_tail, wait_for_rest,
)


def attempt(plant, stages: dict, *, impact: bool, retry: bool = False) -> dict:
    began = plant.seconds
    ready, rolled, pushed = stage_one(plant, stages, impact=impact, retry=retry)
    details = dict(reached_support=ready, rolls=rolled, pushes=pushed,
                   support_seconds=round(plant.seconds - began, 3) if ready else None)
    if not retry and impact:
        details["stage_peak_body_load_n"] = plant.peak_body_load
    if not ready:
        return details | dict(success=False, outcome="four_point_support_not_verified")

    loads, other, _ = plant.loads()
    details.update(handoff_loads_n=loads.tolist(), handoff_other_load_n=float(other),
                   verified_dwell_s=(plant.held - 1) * plant.dt)
    success, reason, phase, log = stand_tail(plant, "fours", RECOVERY_TIMEOUT, impact=impact)
    return details | dict(success=success, outcome=reason, recovery_phase_s=phase, transitions=log)


def evaluate(job):
    bundle, profile, name, index, qpos, seed, stages, baseline, impact = job
    plant = plant_at(bundle, profile)
    plant.reset(qpos, seed)
    details = dict(profile=profile, orientation=name, index=index, seed=seed, mode=baseline)
    if baseline == "current_getup":
        success, reason, phase, log = stand_tail(plant, "getup", 22., impact=impact)
        return details | dict(success=success, reached_support=None, outcome=reason, transitions=log,
                              peak_body_load_n=plant.peak_body_load if impact else None)

    first = attempt(plant, stages if baseline == "trained" else {}, impact=impact)
    details |= first | dict(first_attempt_success=first["success"], first_attempt_outcome=first["outcome"])
    if baseline == "trained" and first["outcome"] == "recovery_fell":
        if wait_for_rest(plant, impact=impact):
            second = attempt(plant, stages, impact=impact, retry=True)
            details.update(retry=second, success=second["success"], outcome=second["outcome"])
        else:
            details["outcome"] = "recovery_did_not_settle_for_retry"
    details["peak_body_load_n"] = plant.peak_body_load if impact else None
    return details


def choose_cases(plant, partition: str, bank_path: Path | None, count: int, seed: int):
    if bank_path is None:
        fit, holdout = split_falls(plant.env.model_id, SPLIT_SEED)
        groups = fit if partition == "fit" else holdout
        qpos = plant.env.fallen
    else:
        with np.load(bank_path) as bank:
            if str(bank["model_hash"]) != plant.env.model_id:
                raise ValueError("evaluation bank model stamp mismatch")
            qpos = bank["qpos"]
        groups = {name: [] for name in ORIENTATIONS}
        mat = np.empty(9)
        for index, pose in enumerate(qpos):
            mujoco.mju_quat2Mat(mat, pose[3:7])
            groups[orientation(mat[6:])].append(index)
        duplicate = set(map(bytes, qpos)) & set(map(bytes, plant.env.fallen))
        if duplicate:
            raise ValueError("independent pose bank overlaps the training bank")

    rng = np.random.default_rng(seed)
    cases = []
    for name in ORIENTATIONS:
        indices = groups[name]
        if not indices:
            raise ValueError(f"missing {name} samples in evaluation bank")
        for i in rng.choice(indices, min(count, len(indices)), replace=False):
            cases.append((name, int(i), qpos[i], int(rng.integers(1 << 30))))
    return cases


def summarize(results) -> dict:
    grouped = {}
    for mode in sorted({r["mode"] for r in results}):
        grouped[mode] = {}
        for profile in PROFILES:
            groups = grouped[mode][profile] = {}
            for name in ORIENTATIONS:
                rows = [r for r in results if (r["mode"], r["profile"], r["orientation"]) == (mode, profile, name)]
                if rows:
                    times = [r["support_seconds"] for r in rows if r["reached_support"]]
                    loads = [r["peak_body_load_n"] for r in rows if r.get("peak_body_load_n") is not None]
                    groups[name] = dict(trials=len(rows), full=sum(r["success"] for r in rows),
                                        supported=sum(bool(r["reached_support"]) for r in rows) if mode != "current_getup" else None,
                                        first_attempt=sum(r.get("first_attempt_success", r["success"]) for r in rows),
                                        retries=sum("retry" in r for r in rows),
                                        stage_median_s=float(np.median(times)) if times else None,
                                        peak_body_load_p95_n=float(np.quantile(loads, .95)) if loads else None,
                                        outcomes=dict(Counter(r["outcome"] for r in rows)))
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle", type=Path, default=SIM.parent / "out_robot")
    parser.add_argument("--partition", choices=("fit", "holdout"), default="holdout")
    parser.add_argument("--bank", type=Path, help="use a separately generated settled-fall bank")
    parser.add_argument("--per-orientation", type=int, default=20)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=713641)
    parser.add_argument("--baseline", choices=("authored_push", "current_getup"), action="append", default=[])
    parser.add_argument("--impact", action="store_true", help="measure peak head/torso load at 2 ms physics resolution")
    args = parser.parse_args()
    if min(args.workers, args.per_orientation) < 1:
        parser.error("workers and number of trials must be positive")
    if args.bank and args.partition == "fit":
        parser.error("an independent bank cannot be used as the fit partition")
    bundle = args.bundle.resolve()
    plant = plant_at(bundle, "fitted")
    policy_raw = args.policy.read_bytes()
    stages = read_policy(args.policy, plant)
    cases = choose_cases(plant, args.partition, args.bank, args.per_orientation, args.seed)
    jobs = [(bundle, profile, *case, stages, mode, args.impact)
            for mode in dict.fromkeys(["trained", *args.baseline]) for profile in PROFILES for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate, jobs, chunksize=1))
    summary = summarize(results)
    hashes = {str(path.relative_to(SIM.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (Path(__file__), SIM / "scripts" / "train_fall_recovery.py", SIM / "mico" / "fall_recovery.py",
                           SIM / "mico" / "env.py", SIM.parent / "hardware" / "harambot_runtime" / "controller.py",
                           SIM.parent / "hardware" / "harambot_runtime" / "robot.py")}
    report = dict(model=plant.env.model_id, hz=round(1 / plant.dt), support_dwell_s=SUPPORT_DWELL,
                  min_limb_load_n=MIN_LIMB_LOAD, max_other_load_n=MAX_OTHER_LOAD, stand_dwell_s=STAND_DWELL,
                  max_recovery_retries=1,
                  physics_hz=round(1 / plant.env.model.opt.timestep), source_sha256=hashes,
                  partition="independent" if args.bank else args.partition,
                  bank_sha256=hashlib.sha256(args.bank.read_bytes()).hexdigest() if args.bank else None,
                  policy_sha256=hashlib.sha256(policy_raw).hexdigest(), bundle=str(bundle),
                  bundle_config_sha256=hashlib.sha256((bundle / "robot.json").read_bytes()).hexdigest(),
                  policy_bundle_sha256={name: hashlib.sha256((bundle / "policies" / f"{name}.npz").read_bytes()).hexdigest()
                                        for name in ("recovery", "walk", "getup")},
                  summary=summary, trials=results)
    write_json(args.output, report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
