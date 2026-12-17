"""Uninterrupted endurance and quantified push recovery, including standing/start/stop.

Push strength is horizontal impulse per kg (m/s), matching Studio's chest push.
Each push trial covers eight body-relative directions at different gait phases.
No fall or episode reset is hidden; missing later pushes count against completion.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv, heading_yaw, model_hash, task_config
from mico.skills import load_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--checkpoint', type=int)
    p.add_argument('--seeds', type=int, default=8)
    p.add_argument('--seed-start', type=int, default=3000)
    p.add_argument('--seconds', type=float, default=120)
    p.add_argument('--speeds', default='0,0.45')
    p.add_argument('--strengths', default='0,0.5,0.75')
    p.add_argument('--randomize', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if any(float(v) for v in a.strengths.split(',')) and a.seconds < 40:
        p.error('push trials need at least 40 seconds to allow 3 seconds between pushes')
    policy = (load_policy(a.run, f'ckpt_{a.checkpoint}_steps.zip', f'vecnormalize_{a.checkpoint}.pkl')
              if a.checkpoint else load_policy(a.run))
    rows = []
    for strength in map(float, a.strengths.split(',')):
        for speed in map(float, a.speeds.split(',')):
            for seed in range(a.seed_start, a.seed_start + a.seeds):
                env = MicoWalkEnv(config=task_config('run', randomize=a.randomize,
                    obs_noise=float(a.randomize), push_velocity=0., episode_seconds=a.seconds + 8))
                env.fixed_command = np.zeros(3)
                fingerprint = model_hash(env.model)
                obs, _ = env.reset(seed=seed)
                # Same directions, shuffled reproducibly across seeds, independent of policy/randomization.
                rng = np.random.default_rng(seed)
                directions = rng.permutation(8) * np.pi / 4
                push_steps = np.round((5 + np.arange(8) * ((a.seconds - 10) / 8)
                                      + rng.uniform(0, .35, 8)) / env.dt).astype(int)
                pushes, samples, windows = [], [], []
                fell = False
                run_start, stop_start = round(2/env.dt), round((a.seconds+2)/env.dt)
                for i in range(round((a.seconds+7)/env.dt)):
                    if i == run_start or i == stop_start:
                        env.fixed_command = env.command = np.array([speed if i == run_start else 0., 0., 0.])
                        obs = env._obs()
                    if strength and i in push_steps:
                        k = int(np.flatnonzero(push_steps == i)[0])
                        yaw = heading_yaw(env._base_rotation())
                        dv = strength * np.array([np.cos(yaw+directions[k]), np.sin(yaw+directions[k])])
                        env.push(dv)
                        # Like Studio, the policy first sees the perturbation on its next observation.
                        pushes.append(dict(time=i*env.dt, angle_degrees=float(np.degrees(directions[k])),
                                           impulse_per_kg=dv.tolist()))
                    obs, _, fell, truncated, _ = env.step(policy.act(obs))
                    yaw = heading_yaw(env._base_rotation())
                    vx = float(env.data.qvel[0]*np.cos(yaw) + env.data.qvel[1]*np.sin(yaw))
                    samples.append([vx, np.linalg.norm(env.data.qvel[:2]),
                                    env.data.qpos[2], env._base_rotation()[2,2],
                                    float(not env._contacts()[0].any())])
                    if fell or truncated:
                        break
                s = np.asarray(samples)
                for start in range(round(4/env.dt), min(len(s),stop_start), round(10/env.dt)):
                    v = s[start:min(start+round(10/env.dt),stop_start)]
                    windows.append(dict(time=start*env.dt, seconds=len(v)*env.dt,
                        mean_speed=float(v[:,0].mean()), flight_fraction=float(v[:,4].mean()),
                        min_height=float(v[:,2].min()), min_upright=float(v[:,3].min())))
                for kick in pushes:
                    begin = round(kick['time']/env.dt)
                    end = min(begin+round(3/env.dt),len(s))
                    v = s[max(begin,end-round(.5/env.dt)):end]
                    velocity_error = np.sqrt(np.maximum(0., v[:,1]**2 + speed**2 - 2*speed*v[:,0]))
                    kick['recovered_within_3s'] = bool(end-begin >= round(3/env.dt) and
                        np.mean(velocity_error) < .15 and np.min(v[:,3]) > .85)
                row = dict(seed=seed, command=speed, strength=strength, fell=bool(fell),
                    seconds=len(s)*env.dt, completed=bool(not fell and len(s)==round((a.seconds+7)/env.dt)),
                    final_speed=float(s[-1,1]), stopped=bool(not fell and s[-1,1]<.05),
                    pushes=pushes, windows=windows, model_hash=fingerprint)
                rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k not in ('windows','pushes')}) +
                      f' pushes={len(pushes)} recovered={sum(x["recovered_within_3s"] for x in pushes)}',flush=True)
                env.close()
                a.output.write_text(json.dumps(dict(policy=policy.label, randomized=a.randomize,
                    run_seconds=a.seconds, push_units='m/s horizontal chest impulse per kg',rows=rows),indent=2)+'\n')


if __name__ == '__main__':
    main()
