"""Measure sagittal walking balance on matched terrain trials; positive is forward.

COM and contact centre of pressure are diagnostics, not policy observations.
Contact load is sampled at the control rate. Report sustained motion after 2 s.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv, task_config
from mico.skills import load_policy


def evaluate(run, output, seeds=3, seed_offset=200, randomized=False):
    torch.set_num_threads(1)
    policy = load_policy(run)
    rows = []
    for terrain in ('flat', 'rough'):
        env = MicoWalkEnv(config=task_config('walk', terrain=terrain,
            terrain_random_starts=True, terrain_extent=16., randomize=randomized,
            obs_noise=1. if randomized else 0., push_velocity=0.,
            init_states=(('walk_ready', 1.),)))
        for command in (0., .12, .22):
            env.fixed_command = np.array([command, 0., 0.])
            for seed in range(seed_offset, seed_offset+seeds):
                obs, _ = env.reset(seed=10000+seed)
                samples, failed = [], None
                for k in range(round(20./env.dt)):
                    obs, _, done, _, _ = env.step(policy.act(obs))
                    if done and failed is None:
                        failed = (k+1)*env.dt
                    if k < round(2./env.dt):
                        continue
                    d = env.data
                    R = env._base_rotation()
                    forward = -R[:,1].copy(); forward[2] = 0.
                    forward /= np.linalg.norm(forward)
                    feet = d.geom_xpos[env.foot_geoms].mean(axis=0)
                    com = env.robot_com()
                    cop, load, foot_offset = np.zeros(3), 0., 0.
                    for i, contact in enumerate(d.contact):
                        pair = (contact.geom1, contact.geom2)
                        if not any(g in env.floor_ids for g in pair):
                            continue
                        foot = next((g for g in pair if g in env.foot_geoms), None)
                        if foot is None:
                            continue
                        force = np.zeros(6)
                        mujoco.mj_contactForce(env.model, d, i, force)
                        weight = abs((contact.frame.reshape(3,3).T @ force[:3])[2])
                        cop += weight * contact.pos
                        foot_offset += weight * ((contact.pos-d.geom_xpos[foot]) @ forward)
                        load += weight
                    samples.append((np.degrees(env._pitch()), (com-feet)@forward,
                        foot_offset/load if load else np.nan,
                        (com-cop/load)@forward if load else np.nan,
                        d.qvel[:3]@forward, load))
                a = np.asarray(samples)
                row = dict(terrain=terrain, command=command, seed=seed,
                    first_failure_s=failed, torso_pitch_deg=float(np.mean(a[:,0])),
                    com_ahead_feet_mm=float(np.mean(a[:,1])*1000),
                    cop_ahead_foot_centres_mm=float(np.nanmean(a[:,2])*1000),
                    com_ahead_cop_mm=float(np.nanmean(a[:,3])*1000),
                    mean_speed=float(np.mean(a[:,4])),
                    backward_pitch_fraction=float(np.mean(a[:,0] < -3.)))
                rows.append(row)
                print(json.dumps(row), flush=True)
        env.close()
    report = dict(run=str(run), model_sha256=hashlib.sha256((run/'model.zip').read_bytes()).hexdigest(),
        randomized=randomized, seeds=seeds, seed_offset=seed_offset, rows=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, default=3); p.add_argument('--seed-offset', type=int, default=200)
    p.add_argument('--randomized', action='store_true')
    a = p.parse_args()
    evaluate(a.run, a.output, a.seeds, a.seed_offset, a.randomized)
