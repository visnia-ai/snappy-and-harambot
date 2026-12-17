"""The shake of policy_shake.py looked for in simulation (2026-12-11): a style policy (the swing, the dance) run on the
current design at 7.4 V with the sensing made more like the robot's, then with candidate fixes.

Sensing: the readings (gyro, gravity, joint positions and speeds) a number of control steps late; the speeds taken
from successive encoder counts (4096 a turn) instead of the simulator's true speed.
Fixes (in what the runtime would do before/after the network): the speed input scaled, the gyro input scaled, the
gyro low-passed, the network's output low-passed harder than training's action filter.

    .venv/bin/python robots/crab-hd1910-hang/analysis/policy_shake_sim.py gym/runs/<run> [--seconds 12]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gym"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy_shake import fast_share  # noqa: E402

COUNT = 2 * np.pi / 4096


def run(robot, task, policy, seconds, worlds=8, delay=0, counts=False, speed_gain=1.0, gyro_gain=1.0, gyro_alpha=1.0,
        out_alpha=1.0, obs_alpha=1.0):
    from robogym.evaluate import start_poses
    from robogym.tasks import Env
    env = Env(robot, task, worlds, seed=7, evaluate=True, auto_reset=False, nthread=min(8, worlds))
    env.reset_to(start_poses(robot, "home", worlds))
    n = len(robot.joints)
    obs = np.asarray(env.observe()).copy()
    hist = [obs[:, :6 + 2 * n].copy()] * (delay + 2)
    gy_f, out_f, sens_f = obs[:, :3].copy(), np.zeros((worlds, n), np.float32), None
    tg, gy, tq, fallen, tilt = [], [], [], np.zeros(worlds, bool), []
    for _ in range(int(seconds / robot.dt)):
        hist.append(obs[:, :6 + 2 * n].copy())
        sens = hist[-1 - delay].copy()
        if counts:
            q_now, q_prev = (np.round(h[:, 6:6 + n] / COUNT) * COUNT for h in (hist[-1 - delay], hist[-2 - delay]))
            sens[:, 6:6 + n], sens[:, 6 + n:] = q_now, (q_now - q_prev) / robot.dt
        if obs_alpha < 1.0:
            sens_f = sens if sens_f is None else sens_f + obs_alpha * (sens - sens_f)
            sens = sens_f.copy()
        gy_f = gy_f + gyro_alpha * (sens[:, :3] - gy_f)
        sens[:, :3] = gy_f * gyro_gain
        sens[:, 6 + n:] *= speed_gain
        o = obs.copy()
        o[:, :6 + 2 * n] = sens
        raw = np.asarray(policy(o.astype(np.float32)))
        out_f = out_f + out_alpha * (raw - out_f) if out_alpha < 1.0 else raw
        obs, _, term, _ = env.step(out_f.astype(np.float32))
        obs = np.asarray(obs).copy()
        fallen |= np.asarray(term)
        tg.append(np.asarray(env.action).copy() * env.action_scale if np.ndim(env.action_scale) == 0
                  else np.asarray(env.action) * np.asarray(env.action_scale))
        gy.append(obs[:, :3].copy())
        tq.append(np.asarray(env.torque).copy())
        g = np.asarray(env.gravity)
        tilt.append(np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1))))
    env.close()
    tg, gy, tq = np.asarray(tg), np.asarray(gy), np.asarray(tq)
    legs = np.array([not j.startswith(("LF", "RF")) for j in robot.joints])
    k = int(2 / robot.dt)                                   # past the start
    acc = np.mean([fast_share(tg[k:, w])[1][legs].mean() for w in range(worlds)])
    share = np.mean([fast_share(tg[k:, w])[0][legs].mean() for w in range(worlds)])
    rated = np.where(np.isnan(robot.rated_nm), robot.stall_nm, robot.rated_nm)
    return dict(falls=int(fallen.sum()), leg_action_acc=round(float(acc), 1), leg_fast_share=round(float(share), 2),
                gyro_rms=round(float(np.sqrt((gy[k:] ** 2).mean())), 3), tilt_max=round(float(np.max(tilt)), 1),
                rms_pct_rated=round(100 * float((np.sqrt((tq[k:] ** 2).mean((0, 1))) / rated).max())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--robot", default=str(REPO / "gym/bundles/crab-hd1910-hang-20261210/crab-hd1910-hang-7v4.toml"))
    a = ap.parse_args()
    from robogym.evaluate import load_policy
    from robogym.robot import load_robot
    from robogym.tasks import load_task
    run_dir = Path(a.run)
    task = load_task(json.loads((run_dir / "config.json").read_text())["task"])
    robot = load_robot(a.robot, n_variants=1)
    policy = load_policy(run_dir / "policy.onnx")
    cases = [("simulation as trained", {}),
             ("readings 1 step late", dict(delay=1)),
             ("readings 1 step late, speeds from encoder counts", dict(delay=1, counts=True)),
             ("readings 2 steps late, speeds from counts", dict(delay=2, counts=True)),
             ("readings 3 steps late, speeds from counts", dict(delay=3, counts=True))]
    bad = dict(delay=2, counts=True)
    fixes = [("  + speeds x0", dict(speed_gain=0.0)), ("  + gyro x0", dict(gyro_gain=0.0)),
             ("  + speeds x0, gyro x0", dict(speed_gain=0.0, gyro_gain=0.0)),
             ("  + speeds x0.3, gyro x0.3", dict(speed_gain=0.3, gyro_gain=0.3)),
             ("  + output low-pass 0.5", dict(out_alpha=0.5)), ("  + output low-pass 0.25", dict(out_alpha=0.25)),
             ("  + output low-pass 0.25, speeds x0.3, gyro x0.3", dict(out_alpha=0.25, speed_gain=0.3, gyro_gain=0.3)),
             ("  + zero actions (the script alone)", None)]
    for name, kw in cases:
        print(f"{name:58s}", run(robot, task, policy, a.seconds, **kw), flush=True)
    print("fixes, on readings 2 steps late with speeds from counts:")
    for name, kw in fixes:
        if kw is None:
            zero = lambda o: np.zeros((o.shape[0], len(robot.joints)), np.float32)   # noqa: E731
            print(f"{name:58s}", run(robot, task, zero, a.seconds), flush=True)
        else:
            print(f"{name:58s}", run(robot, task, policy, a.seconds, **bad, **kw), flush=True)


if __name__ == "__main__":
    main()
