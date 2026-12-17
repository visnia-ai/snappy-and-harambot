"""Record real simulated glides as initial states for flat-ground braking training."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.rollerblade import RollerbladeEnv, skating_config, SKATING_XML
from mico.rollerblade_policy import load_controller, NORMAL_RUN, ARC_RUN, FAST_RUN
from mico.rollerblade_brake import BANK
from mico.rollerblade_spec import BEARING_SIZE_MM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normal-run', type=Path, default=ROOT/'runs'/NORMAL_RUN)
    parser.add_argument('--arc-run', type=Path, default=ROOT/'runs'/ARC_RUN)
    parser.add_argument('--fast-run', type=Path, default=ROOT/'runs'/FAST_RUN)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'runs'/'rollerblade_brake_20261023_provenance')
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = load_controller(args.normal_run, args.arc_run, args.fast_run)
    poses, velocities = [], []
    for seed in range(2):
        for speed in (.18, .25, .30, .35):
            env = RollerbladeEnv(skating_config(randomize=False, obs_noise=0., push_velocity=0., episode_seconds=50.))
            env.fixed_command = np.zeros(3)
            obs, _ = env.reset(seed=2400+seed)
            for stage, command, seconds in (('stand', 0., 8.), ('glide', speed, 12.)):
                env.fixed_command = np.array([command, 0., 0.])
                for step in range(round(seconds/env.dt)):
                    obs, _, fell, _, _ = env.step(policy.act(obs, env))
                    if fell:
                        raise RuntimeError((seed, speed, stage, 'fell while making starts'))
                    if step*env.dt > seconds-2. and step % 4 == 0:
                        pose = env.data.qpos.copy()
                        pose[:2] = 0.
                        # Remove accumulated yaw so reset may apply a fresh random heading.
                        from mico.env import heading_yaw
                        angle = heading_yaw(env._base_rotation()) + np.pi/2
                        yaw = np.array([np.cos(angle/2), 0., 0., -np.sin(angle/2)])
                        import mujoco
                        mujoco.mju_mulQuat(pose[3:7], yaw, pose[3:7].copy())
                        vel = env.data.qvel.copy()
                        c, s = np.cos(angle), np.sin(angle)
                        vel[:2] = [c*vel[0]+s*vel[1], -s*vel[0]+c*vel[1]]
                        poses.append(pose); velocities.append(vel)
            model_id = env.model_id
            env.close()
    np.savez(BANK, qpos=np.array(poses), qvel=np.array(velocities), model_hash=model_id,
             provenance='Physical rollouts on rigid flat ground; used only at episode reset')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out/'starts.json').write_text(json.dumps(dict(states=len(poses), model_hash=model_id,
        bank_sha256=hashlib.sha256(BANK.read_bytes()).hexdigest(), terrain='flat', bearings_mm=BEARING_SIZE_MM), indent=2))
    print(f'{len(poses)} simulated braking/standing starts -> {BANK}')


if __name__ == '__main__':
    main()
