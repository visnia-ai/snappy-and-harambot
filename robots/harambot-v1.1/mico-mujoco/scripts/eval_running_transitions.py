"""Measure standing, running, steering and stopping in one uninterrupted simulation."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv, task_config
from mico.skills import load_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--checkpoint", type=int)
    p.add_argument("--seeds", type=int, default=8)
    args = p.parse_args()
    policy = (load_policy(args.run, f"ckpt_{args.checkpoint}_steps.zip", f"vecnormalize_{args.checkpoint}.pkl")
              if args.checkpoint else load_policy(args.run))
    schedule = [(2., [0., 0., 0.]), (4., [.45, 0., 0.]), (3., [.55, 0., .15]),
                (3., [0., 0., 0.]), (4., [.55, 0., 0.]), (3., [0., 0., 0.])]
    rows = []
    for seed in range(2000, 2000 + args.seeds):
        env = MicoWalkEnv(config=task_config("run", randomize=True, push_velocity=0., episode_seconds=30))
        env.fixed_command = np.zeros(3)
        env.reset(seed=seed)
        fell, phases = False, []
        for seconds, command in schedule:
            env.fixed_command = env.command = np.array(command)
            obs = env._obs()
            for _ in range(round(seconds / env.dt)):
                obs, _, fell, _, _ = env.step(policy.act(obs))
                if fell:
                    break
            phases.append(dict(command=command, fell=bool(fell), end_speed=float(np.linalg.norm(env.data.qvel[:2]))))
            if fell:
                break
        stopped = not fell and phases[-1]["end_speed"] < .03
        rows.append(dict(seed=seed, fell=bool(fell), stopped=bool(stopped), phases=phases))
        print(json.dumps(rows[-1]), flush=True)
        env.close()
    (args.run / "evaluation_transitions.json").write_text(json.dumps(dict(policy=policy.label, rows=rows), indent=2))


if __name__ == "__main__":
    main()
