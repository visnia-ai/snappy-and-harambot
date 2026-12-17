"""Run uninterrupted fast-walk and run releases through the Studio skill controller."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mico.env import MicoWalkEnv, heading_yaw, task_config  # noqa: E402
from mico.skills import SkillController, load_policy  # noqa: E402

STAND_SECONDS = 1.5
AFTER_SECONDS = 6.0
STOP_SPEED = 0.05
STOP_TILT = 30.0
SETTLE_SECONDS = 3.0
TAIL_SECONDS = 2.0

_policies = {}
_environments = {}
_extent = 0


@dataclass(frozen=True)
class Trial:
    terrain: str
    command_mps: float
    approach_seconds: float
    seed: int
    perturb: bool


def initialize(runs, walk_step, run_step, extent):
    import torch

    global _extent
    _extent = extent
    torch.set_num_threads(1)
    for task, checkpoint in (("walk", walk_step), ("run", run_step), ("posture", None), ("getup", None)):
        run = ROOT / "runs" / runs[task]
        if checkpoint is None:
            _policies[task] = load_policy(run)
        else:
            _policies[task] = load_policy(run, f"ckpt_{checkpoint}_steps.zip", f"vecnormalize_{checkpoint}.pkl")


def evaluate_trial(trial):
    cfg = task_config("walk", terrain=trial.terrain, terrain_extent=_extent, terrain_random_starts=True,
                      randomize=True, obs_noise=1.0, push_velocity=0.0, episode_seconds=1e9,
                      init_joint_noise=0.0, init_base_velocity=0.0, init_base_angvel=0.0)
    if trial.terrain not in _environments:
        _environments[trial.terrain] = MicoWalkEnv(config=cfg)
    env = _environments[trial.terrain]
    env.set_config(cfg)
    env.reset(seed=trial.seed)
    controller = SkillController(env, _policies, randomize=True)
    data = env.data
    dt = env.dt
    moving_frame = round(STAND_SECONDS / dt)
    release_frame = moving_frame + round(trial.approach_seconds / dt)
    end_frame = release_frame + round(AFTER_SECONDS / dt)
    rng = np.random.default_rng(trial.seed)
    push_frame = moving_frame + round(trial.approach_seconds * rng.uniform(0.65, 0.85) / dt)
    push_angle = rng.uniform(-np.pi, np.pi)
    forward_speeds, stop_positions = [], []
    fall_phase, failure_time, settle_time = None, None, None
    terrain_ok, stop_tilt, quiet_steps = True, 0.0, 0
    speed = trial.command_mps

    for frame in range(end_frame):
        if frame == moving_frame:
            controller.set_command([speed, 0.0, 0.0])
        if frame == release_frame:
            controller.set_command([0.0, 0.0, 0.0])
            stop_positions.append(data.qpos[:2].copy())
        if trial.perturb and frame == push_frame:
            controller.push(0.16 * np.array([np.cos(push_angle), np.sin(push_angle)]))

        state = controller.step()
        finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        _, body_contact, _, _ = env._contacts()
        if not finite or body_contact or env._fallen() or state["state"] == "getup":
            fall_phase = "stand" if frame < moving_frame else "approach" if frame < release_frame else "stop"
            failure_time = state["time"]
            break
        if trial.terrain == "rough" and np.max(np.abs(data.qpos[:2])) > _extent - 0.3:
            terrain_ok = False
            break
        if moving_frame <= frame < release_frame:
            yaw = heading_yaw(env._base_rotation())
            forward_speeds.append(float(data.qvel[:2] @ [np.cos(yaw), np.sin(yaw)]))
        if frame >= release_frame:
            stop_positions.append(data.qpos[:2].copy())
            tilt = float(np.degrees(np.arccos(np.clip(state["up"], -1.0, 1.0))))
            stop_tilt = max(stop_tilt, tilt)
            quiet = state["speed"] < STOP_SPEED and state["up"] > 0.95 and state["state"] == "stand"
            quiet_steps = quiet_steps + 1 if quiet else 0

    # Each five-second window must track speed after the initial acceleration.
    moving = forward_speeds[round(2.0 / dt):]
    window = round(5.0 / dt)
    windows = [float(np.mean(moving[i:i + window])) for i in range(0, len(moving), window)]
    speed_ok = bool(windows) and min(windows) >= 0.65 * speed
    completed = fall_phase is None and terrain_ok and len(stop_positions) == 1 + round(AFTER_SECONDS / dt)
    end_drift, stop_distance = None, None
    if stop_positions:
        positions = np.asarray(stop_positions)
        stop_distance = float(np.linalg.norm(positions[-1] - positions[0]))
        if completed and quiet_steps >= round(TAIL_SECONDS / dt):
            settle_time = AFTER_SECONDS - quiet_steps * dt
            end_drift = float(np.linalg.norm(positions[-1] - positions[-1 - round(TAIL_SECONDS / dt)]))
    passed = (completed and speed_ok and settle_time is not None and settle_time <= SETTLE_SECONDS
              and stop_tilt <= STOP_TILT and end_drift <= 0.08)
    return {**asdict(trial), "gait": "run" if speed > 0.3 else "walk", "passed": passed,
            "fall_phase": fall_phase, "failure_time_s": failure_time, "terrain_ok": terrain_ok,
            "approach_window_speeds_mps": windows, "speed_ok": speed_ok,
            "peak_stop_tilt_deg": stop_tilt if stop_positions else None, "settled_after_s": settle_time,
            "stop_distance_m": stop_distance, "final_drift_m": end_drift, "transitions": controller.log}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/default_policies.json")
    parser.add_argument("--walk-step", type=int)
    parser.add_argument("--run-step", type=int)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--seed-offset", type=int, default=45000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--durations", type=float, nargs="+", default=(12.0, 30.0, 45.0))
    parser.add_argument("--speeds", type=float, nargs="+", default=(0.2, 0.25, 0.45, 0.65))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seeds < 1 or args.workers < 1 or args.seed_offset < 0 or not all(
        math.isfinite(value) and value >= 5.0 for value in args.durations
    ) or not all(math.isfinite(value) and 0.0 < value <= 0.65 for value in args.speeds):
        parser.error("Need positive seeds and workers, durations of at least 5 s, and speeds up to 0.65 m/s")
    runs = json.loads(args.runs.read_text())
    cases = [Trial(terrain, speed, seconds, args.seed_offset + i, bool(i % 2))
             for terrain, speed, seconds, i in product(("flat", "rough"), args.speeds, args.durations, range(args.seeds))]
    extent = math.ceil(max(args.durations) * max(args.speeds) * 1.15 + 4.0)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=initialize,
                             initargs=(runs, args.walk_step, args.run_step, extent)) as workers:
        rows = []
        for row in workers.map(evaluate_trial, cases):
            rows.append(row)
            if len(rows) % 32 == 0:
                print(f"{len(rows)}/{len(cases)} trials finished", flush=True)
    summary = {}
    for gait in sorted({row["gait"] for row in rows}):
        selection = [row for row in rows if row["gait"] == gait]
        summary[gait] = {"trials": len(selection), "passed": sum(row["passed"] for row in selection),
                         "falls": sum(row["fall_phase"] is not None for row in selection),
                         "approach_speed_failures": sum(not row["speed_ok"] for row in selection)}
    report = {"runs": runs, "walk_step": args.walk_step, "run_step": args.run_step,
              "settle_limit_s": SETTLE_SECONDS, "stop_tilt_limit_deg": STOP_TILT,
              "summary": summary, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
