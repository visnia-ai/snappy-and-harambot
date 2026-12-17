"""Evaluate a locomotion policy on CPU without resets hiding falls; write measured gait metrics."""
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
    p.add_argument("run", type=Path)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--speeds", default="0,0.25,0.4,0.55")
    p.add_argument("--randomize", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=int, help="evaluate this exact saved step instead of the latest policy")
    args = p.parse_args()
    policy = (load_policy(args.run, f"ckpt_{args.checkpoint}_steps.zip", f"vecnormalize_{args.checkpoint}.pkl")
              if args.checkpoint is not None else load_policy(args.run))
    rows = []
    for speed in map(float, args.speeds.split(",")):
        for seed in range(args.seeds):
            cfg = task_config(policy.task, randomize=args.randomize, obs_noise=float(args.randomize),
                              push_velocity=0., episode_seconds=args.seconds)
            env = MicoWalkEnv(config=cfg)
            fingerprint = model_hash(env.model)
            env.fixed_command = np.array([speed, 0., 0.])
            obs, _ = env.reset(seed=seed + 1000)
            samples, contacts = [], []
            for i in range(round(args.seconds / env.dt)):
                obs, _, fell, truncated, _ = env.step(policy.act(obs))
                yaw = heading_yaw(env._base_rotation())
                fwd = np.cos(yaw) * env.data.qvel[0] + np.sin(yaw) * env.data.qvel[1]
                contact = env._contacts()[0]
                samples.append([fwd, env.data.qpos[2], np.max(np.abs(env.data.actuator_force[env.act_ids] / env.force_max))])
                contacts.append(contact.copy())
                if fell or truncated:
                    break
            # Exclude the initial settling drop; only surviving trials qualify as running.
            steady = np.asarray(samples)[round(2 / env.dt):]
            feet = np.asarray(contacts)[round(2 / env.dt):]
            flight = ~feet.any(axis=1) if len(feet) else np.zeros(0, bool)
            starts = int(np.count_nonzero(flight & ~np.r_[False, flight[:-1]])) if len(flight) else 0
            single = (feet & ~feet[:, ::-1]).mean(axis=0) if len(feet) else np.zeros(2)
            edges = np.diff(np.r_[False, flight, False].astype(int))
            durations = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * env.dt
            row = dict(command=speed, seed=seed + 1000, fell=bool(fell), seconds=(i + 1) * env.dt,
                       mean_speed=float(steady[:, 0].mean()) if len(steady) else None,
                       flight_fraction=float(flight.mean()) if len(flight) else None,
                       flight_phases=starts, duty_factor=feet.mean(axis=0).tolist() if len(feet) else None,
                       single_support_fraction=single.tolist(),
                       mean_flight_seconds=float(durations.mean()) if len(durations) else 0.,
                       peak_stall_fraction=float(np.max(np.asarray(samples)[:, 2])), model_hash=fingerprint)
            row["running"] = bool(not fell and speed >= .35 and len(steady) and
                                  row["mean_speed"] >= .8 * speed and
                                  starts >= max(6, round(len(flight) * env.dt * 2)) and
                                  .03 <= row["flight_fraction"] <= .5 and np.all(single >= .15))
            rows.append(row)
            print(json.dumps(row), flush=True)
            env.close()
    out = args.output or args.run / ("evaluation_randomized.json" if args.randomize else "evaluation_nominal.json")
    out.write_text(json.dumps(dict(policy=policy.label, task=policy.task, randomized=args.randomize,
                                   seconds=args.seconds, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
