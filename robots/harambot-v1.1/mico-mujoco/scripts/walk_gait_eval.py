"""How a walk policy walks, CPU env: per command, over randomised robots, falls, speed against the command, sideways
drift and turning, how high each swinging foot lifts, how much the feet slide on the floor, and the worst tilt.
Written 2026-12-03: on the robot the walk drags its feet and drifts sideways.

    PYTHONPATH=. ../../../.venv/bin/python scripts/walk_gait_eval.py [--run RUN] [--robot] [--seeds 6] [--workers 4]

--robot: the measured control loop (servo fit, delay, target filter), give under the feet and zero errors, as
mico.env.robot_like() sets them. The same commands and seeds are used for every policy, so two runs compare directly.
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

COMMANDS = {"walk": [(0.05, 0.0, 0.0), (0.10, 0.0, 0.0), (0.20, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.6)],
            "run": [(0.30, 0.0, 0.0), (0.45, 0.0, 0.0), (0.65, 0.0, 0.0), (0.45, 0.0, 0.3), (0.45, 0.0, -0.3)]}
WARM_S, WALK_S = 2.0, 12.0


def trial(job):
    run, model_file, robot, seeds, symmetric, task = job
    import mujoco
    import torch

    from mico.env import MicoWalkEnv, heading_yaw, task_config
    from mico.skills import load_policy

    torch.set_num_threads(1)
    policy = load_policy(Path(run), model_file, model_file and model_file.replace("ckpt_", "vecnormalize_").replace("_steps.zip", ".pkl"))
    act = policy.act
    if symmetric:  # the mean of the policy's action and the mirrored action for the mirrored observation
        from mico.mirror import mirror_action, mirror_obs

        act = lambda obs: 0.5 * (policy.act(obs) + mirror_action(policy.act(mirror_obs(obs))))
    extra = {}
    if robot:
        from mico.env import robot_like

        extra = robot_like()
    env = MicoWalkEnv(config=task_config(task, push_velocity=0.0, init_states=(("walk_ready", 1.0),), **extra))
    m, d = env.model, env.data
    vel = np.zeros(6)
    rows = []
    for command in COMMANDS[task]:
        for seed in seeds:
            env.fixed_command = np.array(command)
            obs, _ = env.reset(seed=30000 + seed)
            n0, n1 = round(WARM_S / env.dt), round((WARM_S + WALK_S) / env.dt)
            start, peaks, peak, in_air, slip, tilt, fell = None, [], np.zeros(2), np.zeros(2, bool), [], 0.0, None
            air_steps = 0
            for k in range(n1):
                obs, _, done, _, _ = env.step(act(obs))
                if done:
                    fell = k * env.dt
                    break
                if k < n0:
                    continue
                R = env._base_rotation()
                if start is None:
                    start = (d.qpos[:2].copy(), heading_yaw(R))
                contact = env._contacts()[0]
                z = d.site_xpos[env.foot_sites, 2]
                for i in range(2):
                    if contact[i]:
                        if in_air[i]:
                            peaks.append(peak[i])
                        in_air[i], peak[i] = False, 0.0
                        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, int(env.foot_sites[i]), vel, 0)
                        slip.append(float(np.hypot(vel[3], vel[4])))
                    else:
                        in_air[i], peak[i] = True, max(peak[i], float(z[i]))
                        air_steps += 1
                tilt = max(tilt, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
            row = dict(command=command, seed=seed, fell=fell)
            if fell is None:
                p0, yaw0 = start
                c, s = np.cos(yaw0), np.sin(yaw0)
                delta = d.qpos[:2] - p0
                yaw = heading_yaw(env._base_rotation()) - yaw0
                row.update(forward=float(c * delta[0] + s * delta[1]), left=float(-s * delta[0] + c * delta[1]),
                           turn=float(np.degrees((yaw + np.pi) % (2 * np.pi) - np.pi)), tilt=tilt,
                           lift=float(np.median(peaks)) * 1000 if peaks else 0.0, steps=len(peaks),
                           air=air_steps / (2 * (n1 - n0)), slip=float(np.mean(slip)) * 1000 if slip else 0.0)
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=("walk", "run"), default="walk")
    p.add_argument("--run", type=Path, default=None, help="default: the task's policy in runs/default_policies.json")
    p.add_argument("--model-file", default=None, help="e.g. ckpt_2000000_steps.zip (default: the run's model.zip)")
    p.add_argument("--robot", action="store_true")
    p.add_argument("--symmetric", action="store_true", help="the policy made left/right symmetric (mico/mirror.py)")
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=None)
    a = p.parse_args()
    run = a.run or ROOT / "runs" / json.loads((ROOT / "runs" / "default_policies.json").read_text())[a.task]
    chunks = [c.tolist() for c in np.array_split(np.arange(a.seeds), min(a.workers, a.seeds))]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(trial, [(str(run), a.model_file, a.robot, c, a.symmetric, a.task) for c in chunks]) for r in part]
    print(f"{run.name} {a.model_file or ''} {'symmetric, ' if a.symmetric else ''}{'robot-like sim' if a.robot else 'sim as trained'}, {a.seeds} seeds, {WALK_S:.0f} s each")
    print("command vx,vy,yaw | falls | forward m (asked) | sideways m | turn deg (asked) | foot lift mm | steps | in air | slide mm/s | worst tilt")
    summary = []
    for command in COMMANDS[a.task]:
        rs = [r for r in rows if tuple(r["command"]) == command]
        ok = [r for r in rs if r["fell"] is None]
        mean = lambda k: float(np.mean([r[k] for r in ok])) if ok else float("nan")
        summary.append(dict(command=command, falls=len(rs) - len(ok), **{k: mean(k) for k in ("forward", "left", "turn", "lift", "steps", "air", "slip")},
                            tilt=max((r["tilt"] for r in ok), default=float("nan"))))
        s = summary[-1]
        print(f" {command[0]:+.2f} {command[1]:+.2f} {command[2]:+.1f}  |  {s['falls']}/{len(rs)}  |  {s['forward']:+.2f} ({command[0] * WALK_S:+.2f})    |  {s['left']:+.2f}     |"
              f"  {s['turn']:+5.0f} ({np.degrees(command[2] * WALK_S):+4.0f})   |   {s['lift']:5.1f}     | {s['steps']:4.0f}  | {100 * s['air']:3.0f} %  |   {s['slip']:5.1f}    | {s['tilt']:5.1f}")
    if a.output:
        a.output.write_text(json.dumps(dict(run=run.name, model_file=a.model_file, robot=a.robot, summary=summary, rows=rows), indent=1))


if __name__ == "__main__":
    main()
