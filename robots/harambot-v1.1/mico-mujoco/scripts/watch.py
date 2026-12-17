"""Watch training live: plays the newest checkpoint of a run in the MuJoCo viewer and hot-swaps
to newer checkpoints as training saves them (every 2M steps).

    uv run mjpython scripts/watch.py runs/<run_name>            # macOS needs mjpython
    uv run mjpython scripts/watch.py runs/<run_name> --vx 0.2 --wz 0.3

Before the first checkpoint exists it shows the robot holding its default pose.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from mico.env import MicoWalkEnv, WalkConfig


def newest_checkpoint(run_dir: Path) -> tuple[int, Path, Path] | None:
    best = None
    for f in run_dir.glob("ckpt_*_steps.zip"):
        steps = int(re.search(r"ckpt_(\d+)_steps", f.name).group(1))
        norm = run_dir / f"vecnormalize_{steps}.pkl"
        if norm.exists() and (best is None or steps > best[0]):
            best = (steps, f, norm)
    final = run_dir / "model.zip"
    if final.exists() and (run_dir / "vecnormalize.pkl").exists():
        steps = 1 << 62  # the final model wins
        if best is None or final.stat().st_mtime > best[1].stat().st_mtime:
            best = (steps, final, run_dir / "vecnormalize.pkl")
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--vx", type=float, default=0.15)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--episode-seconds", type=float, default=10.0)
    args = p.parse_args()

    cfg = WalkConfig(randomize=False, obs_noise=0.0, episode_seconds=args.episode_seconds)
    env = MicoWalkEnv(config=cfg)
    env.fixed_command = np.array([args.vx, args.vy, args.wz])
    model = norm = None
    loaded_steps = None

    obs, _ = env.reset(seed=0)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.torso_id
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.9, -15, 135
        while viewer.is_running():
            # Between episodes: pick up a newer checkpoint if training saved one.
            if env.step_count == 0:
                ck = newest_checkpoint(args.run_dir)
                if ck and ck[0] != loaded_steps:
                    loaded_steps = ck[0]
                    model = PPO.load(ck[1], device="cpu")
                    norm = VecNormalize.load(str(ck[2]), DummyVecEnv([lambda: MicoWalkEnv(config=cfg)]))
                    label = "final model" if ck[1].name == "model.zip" else f"{ck[0] / 1e6:.0f}M steps"
                    print(f"now playing {ck[1].name} ({label})", flush=True)

            t0 = time.time()
            if model is None:
                action = np.zeros(env.action_space.shape)
            else:
                action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            viewer.sync()
            if terminated or truncated:
                print(f"  episode: {env.step_count * env.dt:4.1f} s, {'fell' if terminated else 'ok'}", flush=True)
                time.sleep(0.5)
                obs, _ = env.reset(seed=0)
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
