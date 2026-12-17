"""Render a measured locomotion rollout with contact state and speed overlaid."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv, heading_yaw, task_config
from mico.skills import load_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--speed", type=float, default=.45)
    p.add_argument("--seconds", type=float, default=7.)
    p.add_argument("--push-strength", type=float, default=0., help="horizontal chest impulse per kg in m/s")
    p.add_argument("--push-time", type=float, default=3.)
    p.add_argument("--push-angle", type=float, default=90., help="body-relative degrees: 0 forward, 90 left")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    policy = load_policy(args.run)
    env = MicoWalkEnv(render_mode="rgb_array", config=task_config(
        policy.task, randomize=False, obs_noise=0., push_velocity=0., episode_seconds=args.seconds))
    env.fixed_command = np.array([args.speed, 0., 0.])
    obs, _ = env.reset(seed=1000)
    frames = []
    for i in range(round(args.seconds / env.dt)):
        if args.push_strength and i == round(args.push_time / env.dt):
            angle = heading_yaw(env._base_rotation()) + np.radians(args.push_angle)
            env.push(args.push_strength * np.array([np.cos(angle), np.sin(angle)]))
        obs, _, fell, _, _ = env.step(policy.act(obs))
        if i % 2 == 0:
            frame = Image.fromarray(env.render())
            draw = ImageDraw.Draw(frame)
            yaw = heading_yaw(env._base_rotation())
            v = np.cos(yaw) * env.data.qvel[0] + np.sin(yaw) * env.data.qvel[1]
            contact = env._contacts()[0]
            support = "FLIGHT" if not contact.any() else "L + R" if contact.all() else "L foot" if contact[0] else "R foot"
            draw.rectangle((0, 0, 640, 42), fill=(20, 24, 30))
            draw.text((12, 8), f"Harambot v1.1 | command {args.speed:.2f} m/s | measured {v:.2f} m/s | {support}", fill="white")
            push = (f" | push {args.push_strength:.2f} m/s at {args.push_time:.1f}s"
                    if args.push_strength else "")
            draw.text((12, 25), f"Simulation | t={(i+1)*env.dt:.2f} s{push}", fill="white")
            frames.append(frame)
        if fell:
            print(f"Fell after {(i+1)*env.dt:.2f} s", flush=True)
            break
    out = args.output or args.run / "running.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=round(2000 * env.dt), loop=0)
    frames[len(frames)//2].save(out.with_suffix(".png"))
    env.close()
    print(out, flush=True)


if __name__ == "__main__":
    main()
