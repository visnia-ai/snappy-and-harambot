"""How fast a policy's joint targets move in simulation, per joint and command: the numbers the runtime's target rate
limit (controller.Safety.max_rate) must stay above, so the robot isn't slower than the vetted walk.
    .venv/bin/python robots/crab-hd1910-hang/runtime/target_rates.py gym/runs/<run> [--worlds 8 --seconds 6]
Commands in standing heights/s and rad/s, as analysis/gait.py's."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gym"))
COMMANDS = {"stand": (0, 0, 0), "forward": (2.0, 0, 0), "backward": (-1.2, 0, 0), "left": (0, 1, 0),
            "right": (0, -1, 0), "turn left": (0, 0, 1), "turn right": (0, 0, -1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=6.0)
    a = ap.parse_args()
    from robogym.evaluate import load_policy, start_poses
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task
    run = Path(a.run)
    robot = load_robot(str(REPO / "gym/robots/crab-hd1910-hang.toml"), n_variants=1)
    task = load_task(json.loads((run / "config.json").read_text())["task"])
    policy = load_policy(run / "policy.onnx")
    lo, hi = np.full(robot.n_joints if hasattr(robot, "n_joints") else len(robot.joints), -np.inf), None
    peak_all = np.zeros(len(robot.joints))
    rows = {}
    for label, cmd in COMMANDS.items():
        env = Env(robot, task, a.worlds, seed=100, evaluate=True, auto_reset=False, nthread=min(8, a.worlds))
        env.reset_to(start_poses(robot, "home", a.worlds))
        env.phase[:] = np.arange(a.worlds) * 2 * np.pi / a.worlds
        env.set_commands(np.array(cmd, float))
        obs = env.observe()
        tg, qd = [], []
        for k in range(int(a.seconds / robot.dt)):
            obs, _, _, _ = env.step(policy(obs))
            env.set_commands(np.array(cmd, float))
            if k * robot.dt >= 1.0:
                t = np.asarray(env.home) + env.action_scale_np * np.asarray(env.action)
                if env.target_bounds is not None:
                    t = np.clip(t, *map(np.asarray, env.target_bounds))
                tg.append(t)
                qd.append(np.asarray(env.sim.joint_vel).copy())
        env.close()
        rate = np.abs(np.diff(np.asarray(tg), axis=0)) / robot.dt            # (t, B, joints)
        peak = rate.max((0, 1))
        p99 = np.percentile(rate, 99, axis=(0, 1))
        peak_all = np.maximum(peak_all, peak)
        j = int(peak.argmax())
        rows[label] = dict(peak_rad_s=round(float(peak.max()), 2), joint=robot.joints[j],
                           p99_rad_s=round(float(p99.max()), 2), joint_speed_peak_rad_s=round(float(np.abs(qd).max()), 2))
        print(label, rows[label], flush=True)
    print("per joint peak target rate, rad/s:", dict(zip(robot.joints, peak_all.round(2).tolist())))


if __name__ == "__main__":
    main()
