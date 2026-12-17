"""The walk policy under the robot's control loop (TaskConfig.action_delay, target_filter), CPU env.

Two trials per seed and setting, as on the robot (randomised robot, sensor noise, no pushes):
- stand: 15 s at zero command, gait clock held (the skill controller's "stand");
- stop:  4 s walking at 0.2 m/s, then zero command with the clock held for 10 s.
Reported over the standing part: falls, worst tilt, time until the robot is still (gyro under 0.1 rad/s for 1 s),
and the sway and leg-target movement in the last 4 s.

    PYTHONPATH=. ../../../.venv/bin/python scripts/eval_hardware_loop.py [--seeds 24] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SETTINGS = {
    "sim as trained": dict(),
    "delay 10-20 ms": dict(action_delay=(0.010, 0.020)),
    "filter": dict(target_filter=True),
    "delay + filter": dict(action_delay=(0.010, 0.020), target_filter=True),
    "delay 20 ms + filter": dict(action_delay=(0.020, 0.020), target_filter=True),
    # experiment A's fit (2026-12-02, scripts/sysid_fit.py): D term, P gain x1.15, 12 ms
    "fitted servo": dict(servo_kd=0.03, servo_kp=36.8),
    "fitted + delay + filter": dict(servo_kd=0.03, servo_kp=36.8, action_delay=(0.008, 0.016), target_filter=True),
}
WALK_S, STAND_S, STOP_S, STILL_GYRO, STILL_FOR = 4.0, 15.0, 10.0, 0.1, 1.0


def trial(job):
    name, kind, seeds, run = job
    import torch

    from mico.env import LEG_JOINTS, MicoWalkEnv, task_config
    from mico.skills import load_policy

    torch.set_num_threads(1)
    policy = load_policy(run)
    env = MicoWalkEnv(config=task_config("walk", push_velocity=0.0, init_states=(("walk_ready", 1.0),), **SETTINGS[name]))
    rows = []
    for seed in seeds:
        env.fixed_command = np.array([0.2 if kind == "stop" else 0.0, 0.0, 0.0])
        obs, _ = env.reset(seed=20000 + seed)
        walk_steps = round(WALK_S / env.dt) if kind == "stop" else 0
        n = walk_steps + round((STOP_S if kind == "stop" else STAND_S) / env.dt)
        gyro, tilt, legs, fell = [], [], [], None
        for k in range(n):
            standing = k >= walk_steps
            if standing:
                env.fixed_command = np.zeros(3)
                env.command = np.zeros(3)
            obs, _, done, _, _ = env.step(policy.act(obs), advance_phase=not standing)
            if standing:
                gyro.append(float(np.linalg.norm(env.data.qvel[3:6])))
                tilt.append(float(np.degrees(np.arccos(np.clip(env._base_rotation()[2, 2], -1, 1)))))
                legs.append(env.targets[: len(LEG_JOINTS)].copy())
            if done:
                fell = (k - walk_steps) * env.dt
                break
        gyro, tilt, legs = np.array(gyro), np.array(tilt), np.array(legs)
        still_at = None
        if fell is None:
            quiet = gyro < STILL_GYRO
            w = round(STILL_FOR / env.dt)
            run_len = np.convolve(quiet, np.ones(w), "valid") >= w
            still_at = float(np.argmax(run_len) * env.dt) if run_len.any() else None
        last = slice(-round(4.0 / env.dt), None)
        rows.append(dict(setting=name, kind=kind, seed=seed, fell=fell, max_tilt=float(tilt.max()) if len(tilt) else None,
                         still_at=still_at, delay_ms=env.delay_substeps * env.model.opt.timestep * 1000,
                         sway=float(np.sqrt((gyro[last] ** 2).mean())) if fell is None else None,
                         leg_target_std=float(np.degrees(legs[last].std(0).mean())) if fell is None else None))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=None, help="default: the walk policy in runs/default_policies.json")
    p.add_argument("--seeds", type=int, default=24)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "hardware_loop_eval.json")
    args = p.parse_args()
    run = args.run or ROOT / "runs" / json.loads((ROOT / "runs" / "default_policies.json").read_text())["walk"]
    chunks = np.array_split(np.arange(args.seeds), max(1, args.seeds // 6))
    jobs = [(name, kind, [int(s) for s in c], run) for name in SETTINGS for kind in ("stand", "stop") for c in chunks]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(trial, jobs) for r in part]
    args.output.write_text(json.dumps(dict(run=run.name, seeds=args.seeds, rows=rows), indent=1))
    print(f"{run.name}, {args.seeds} seeds per cell; standing part only")
    print(f"{'setting':<22}{'trial':<7}{'falls':>7}{'tilt max':>10}{'tilt med':>10}{'never still':>13}"
          f"{'still after s':>15}{'sway rad/s':>12}{'leg tgt std':>13}")
    for name in SETTINGS:
        for kind in ("stand", "stop"):
            r = [x for x in rows if x["setting"] == name and x["kind"] == kind]
            up = [x for x in r if x["fell"] is None]
            still = [x["still_at"] for x in up if x["still_at"] is not None]
            med = lambda v: float(np.median(v)) if len(v) else float("nan")  # noqa: E731
            print(f"{name:<22}{kind:<7}{len(r) - len(up):>4}/{len(r):<2}{max(x['max_tilt'] for x in r):>10.1f}"
                  f"{med([x['max_tilt'] for x in r]):>10.1f}{len(up) - len(still):>10}/{len(up):<2}{med(still):>15.2f}"
                  f"{med([x['sway'] for x in up]):>12.3f}{med([x['leg_target_std'] for x in up]):>13.2f}")


if __name__ == "__main__":
    main()
