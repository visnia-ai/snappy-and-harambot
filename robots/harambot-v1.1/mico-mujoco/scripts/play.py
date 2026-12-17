"""Run a trained policy.

Live viewer (macOS needs mjpython for the MuJoCo viewer):
    uv run mjpython scripts/play.py runs/<name> --vx 0.15
Headless GIF:
    uv run python scripts/play.py runs/<name> --vx 0.15 --gif walk.gif --seconds 8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from mico.env import MicoWalkEnv, WalkConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--model", default="model.zip", help="model file inside run_dir (e.g. ckpt_10000000_steps.zip)")
    p.add_argument("--normalize", default="vecnormalize.pkl")
    p.add_argument("--vx", type=float, default=0.15)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--gif", type=Path, help="write a GIF instead of opening the viewer")
    p.add_argument("--clearance-guard", action="store_true", help="hold back targets as the robot does (mico/clearance.py)")
    args = p.parse_args()

    cfg = WalkConfig(randomize=False, obs_noise=0.0, episode_seconds=args.seconds, clearance_guard=args.clearance_guard)
    render_mode = "rgb_array" if args.gif else "human"
    env = MicoWalkEnv(render_mode=render_mode, config=cfg)
    env.fixed_command = np.array([args.vx, args.vy, args.wz])
    # Only the observation statistics are needed; step the raw env so its final state stays readable.
    norm = VecNormalize.load(str(args.run_dir / args.normalize), DummyVecEnv([lambda: MicoWalkEnv(config=cfg)]))
    model = PPO.load(args.run_dir / args.model, device="cpu")

    obs, _ = env.reset(seed=0)
    frames, start = [], env.data.qpos[:2].copy()
    for _ in range(int(args.seconds / env.dt)):
        t0 = time.time()
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        if args.gif and env.step_count % 2 == 0:
            frames.append(env.render())
        elif not args.gif:
            time.sleep(max(0.0, env.dt - (time.time() - t0)))
        if terminated:
            print(f"fell after {env.step_count * env.dt:.1f} s")
            break
        if truncated:
            break
    travelled = np.linalg.norm(env.data.qpos[:2] - start)
    print(f"travelled {travelled:.2f} m in {env.step_count * env.dt:.1f} s")
    if args.gif:
        from PIL import Image

        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=int(2000 * env.dt), loop=0)
        print(f"wrote {args.gif}")
    env.close()


if __name__ == "__main__":
    main()
