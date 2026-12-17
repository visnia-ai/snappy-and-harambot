"""Record running states from the active run policy, for the walk policy's "run" starts (stopping from a run).

    python scripts/run_states.py            # dry run: prints what it would save
    python scripts/run_states.py --save     # writes mico/assets/run_states.npz (stamped with the model's hash)

The skill controller runs the default run policy (runs/default_policies.json) on flat ground at a forward command drawn
from SPEEDS, with a small turn now and then; after SETTLE_S of running, every SAMPLE_EVERY steps one state (qpos with
its x/y zeroed, qvel) is kept, so the bank holds the states the walk policy is handed when running is released.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SPEEDS = (0.3, 0.65)  # m/s, the run task's command range (0.25..0.65) a little inside its low end
SETTLE_S, RUN_S, SAMPLE_EVERY = 2.5, 6.0, 10


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=48)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    from mico.env import collision_options, model_hash
    from mico.skills import SkillController, load_policy, make_sim

    runs = json.loads((ROOT / "runs/default_policies.json").read_text())
    policies = {t: load_policy(ROOT / "runs" / runs[t]) for t in ("walk", "run")}
    rng = np.random.default_rng(0)
    qpos, qvel, speeds, falls = [], [], [], 0
    for ep in range(a.episodes):
        env = make_sim(seed=ep)
        sc = SkillController(env, policies)
        speed = rng.uniform(*SPEEDS)
        turn = rng.choice([0.0, 0.0, rng.uniform(-0.3, 0.3)])
        sc.set_command([speed, 0.0, turn])
        for k in range(int((SETTLE_S + RUN_S) / env.dt)):
            s = sc.step()
            if sc.state != "run" or s["up"] < 0.9:
                falls += 1
                break
            if k * env.dt >= SETTLE_S and k % SAMPLE_EVERY == 0:
                q = env.data.qpos.copy()
                q[0:2] = 0.0
                qpos.append(q)
                qvel.append(env.data.qvel.copy())
                speeds.append(float(np.linalg.norm(env.data.qvel[0:2])))
    m = mujoco.MjModel.from_xml_path(str(ROOT / "mico/assets/scene.xml"))
    collision_options(m)
    h = model_hash(m)
    qpos, qvel, speeds = np.array(qpos), np.array(qvel), np.array(speeds)
    print(f"{len(qpos)} running states from {a.episodes} episodes ({falls} left run early); planar speed "
          f"{speeds.min():.2f}..{speeds.max():.2f} m/s (mean {speeds.mean():.2f}); run policy {runs['run']}; model {h}")
    if a.save:
        out = ROOT / "mico/assets/run_states.npz"
        np.savez(out, qpos=qpos, qvel=qvel, speed=speeds, model_hash=h, run_policy=runs["run"])
        print("wrote", out)


if __name__ == "__main__":
    main()
