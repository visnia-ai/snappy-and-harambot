"""16 monkeys walking in real time with the newest policy of a run (parade view).

    uv run mjpython scripts/watch_crowd.py runs/<run_name>              # all walk forward together
    uv run mjpython scripts/watch_crowd.py runs/<run_name> --vx 0.2
    uv run mjpython scripts/watch_crowd.py runs/<run_name> --mixed      # each robot gets its own commands

Each robot is its own simulation (same as training, without pushes) running at real-time speed;
the newest checkpoint is hot-loaded while training keeps going. A robot that falls respawns
next to the group.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).parent))
from watch import newest_checkpoint  # noqa: E402
from watch_training import build_crowd  # noqa: E402

from mico.env import MicoWalkEnv, WalkConfig  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("-n", "--num", type=int, default=16)
    p.add_argument("--vx", type=float, default=0.15, help="forward speed for the parade (m/s)")
    p.add_argument("--mixed", action="store_true", help="random command per robot instead of a parade")
    p.add_argument("--spacing", type=float, default=0.35)
    args = p.parse_args()

    cfg = WalkConfig(obs_noise=0.0, episode_seconds=1e9, push_interval=(1e9, 1e9))
    envs = [MicoWalkEnv(config=cfg) for _ in range(args.num)]
    model_vis, centers, adrs, cols = build_crowd(args.num, args.spacing)
    data_vis = mujoco.MjData(model_vis)
    nq = envs[0].model.nq

    def respawn(i: int, near_group: bool):
        env = envs[i]
        env.reset(seed=int(np.random.randint(1 << 30)))
        if not args.mixed:
            env.data.qpos[3:7] = [1, 0, 0, 0]  # everyone faces the same way (-Y)
            env.fixed_command = np.array([args.vx, 0.0, 0.0])
            env.command = env.fixed_command.copy()
            if near_group:
                others = [e.data.qpos[:2] for j, e in enumerate(envs) if j != i]
                env.data.qpos[1] = float(np.mean([o[1] for o in others]))
                env.data.qpos[0] = 0.0
            mujoco.mj_forward(env.model, env.data)
        return env._obs()

    obs = np.stack([respawn(i, near_group=False) for i in range(args.num)])
    model = norm = None
    loaded = None
    falls = 0

    with mujoco.viewer.launch_passive(model_vis, data_vis) as viewer:
        viewer.cam.elevation, viewer.cam.azimuth = -25, 140
        viewer.cam.distance = args.spacing * cols * 3.0
        last_check = 0.0
        while viewer.is_running():
            t0 = time.time()
            if t0 - last_check > 5.0:
                last_check = t0
                ck = newest_checkpoint(args.run_dir)
                if ck and ck[0] != loaded:
                    loaded = ck[0]
                    model = PPO.load(ck[1], device="cpu")
                    norm = VecNormalize.load(str(ck[2]), DummyVecEnv([lambda: MicoWalkEnv(config=cfg)]))
                    label = "final model" if ck[1].name == "model.zip" else f"{ck[0] / 1e6:.0f}M steps"
                    print(f"now playing {ck[1].name} ({label})", flush=True)

            if model is None:
                actions = np.zeros((args.num,) + envs[0].action_space.shape)
            else:
                actions, _ = model.predict(norm.normalize_obs(obs), deterministic=True)

            for i, env in enumerate(envs):
                o, _, terminated, _, _ = env.step(actions[i])
                if terminated:
                    falls += 1
                    print(f"  robot {i:2d} fell ({falls} falls so far), respawning", flush=True)
                    o = respawn(i, near_group=True)
                obs[i] = o
                q = env.data.qpos.copy()
                if args.mixed:  # each robot walks around its own cell, wrapping at the edges
                    cell = args.spacing * 2.5
                    q[0] = centers[i, 0] * 2.5 + ((q[0] + cell / 2) % cell - cell / 2)
                    q[1] = centers[i, 1] * 2.5 + ((q[1] + cell / 2) % cell - cell / 2)
                else:
                    q[0] += centers[i, 0]
                    q[1] += centers[i, 1]
                data_vis.qpos[adrs[i] : adrs[i] + nq] = q
            mujoco.mj_kinematics(model_vis, data_vis)
            if not args.mixed:  # follow the parade
                viewer.cam.lookat[:] = [0.0, float(np.mean([e.data.qpos[1] for e in envs])), 0.15]
            viewer.sync()
            time.sleep(max(0.0, envs[0].dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
