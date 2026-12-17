"""How smoothly trained crab-hd1910-hang policies move, on the same footing (2026-10-21, the user: the dance is the
baseline of smooth movement). Per run and command: 16 worlds (nominal robot, no noise, no pushes), each at its own
point of the gait clock, started in the task's own pose settled (its [home]; the robot's standing pose if it has
none), the command held for `seconds`, measured after the first 1.5 s:

  joint speed RMS (rad/s; all joints, legs, arms J0-J3, the claws' fingers J4), the filtered action's change per control step RMS (policy units,
  what action_rate prices) and the joint targets' change per step RMS (rad, what the servos are sent), joint
  acceleration and jerk RMS (finite differences of joint speed at the control rate, rad/s^2, rad/s^3; also without
  the fingers, whose snaps dominate the dance's), the body's
  roll and pitch rate RMS and peak (gyro x, y, deg/s), tilt RMS (deg), tracking (robogym.evaluate's figure: the
  achieved over the commanded speed along the command's axis; standing, 1 - wander / half a height per s), falls
  (the episode ended), each leg foot's share of time down, the `style` reward when the task has one, and the worst
  servo's RMS against its rating (a relative figure only).

    .venv/bin/python robots/crab-hd1910-hang/analysis/smoothness.py gym/runs/<run> [more runs] [--commands walk|stand|
        "label:vx,vy,wz;..."] [--worlds 16] [--seconds 8] [--out result.json]
  `walk`: stand, forward, backward, sideways left, turn left at the task's top speeds (robogym's standard commands,
  less the half and right-hand duplicates); `stand`: a zero command (the dance, the swing).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "gym"))

MANIFEST = REPO / "gym" / "robots" / "crab-hd1910-hang.toml"
LEGS = ["LM_foot", "RM_foot", "LR_foot", "RR_foot"]
SETTLE_S = 1.5


def commands_for(task, spec):
    from robogym.evaluate import standard_commands

    if spec == "stand":
        return [("stand", [0.0, 0.0, 0.0])]
    if spec == "walk":
        keep = ("stand", "forward", "backward", "sideways", "turn")
        return [(l, c) for l, c in standard_commands(task) if l in keep]
    out = []
    for item in spec.split(";"):
        label, vals = item.split(":")
        out.append((label, [float(v) for v in vals.split(",")]))
    return out


def start_qpos(robot, task, B):
    from robogym.evaluate import start_poses
    from robogym.starts import make_posed, pose_bank
    from robogym.tasks import task_home

    home = task_home(robot, task)
    if np.allclose(home, robot.home):
        return start_poses(robot, "home", B)
    q = pose_bank(robot, "task-home", make_posed, home=[round(float(v), 6) for v in home])[0].copy()
    q[robot.qpos_adr] = home
    q[robot.base_qpos:robot.base_qpos + 2] = 0.0
    q[robot.base_qpos + 2] += 0.004
    return np.tile(q, (B, 1))


def measure(robot, task, policy, cmd, B, seconds):
    from robogym.tasks import TERMS, Env

    dt = robot.dt
    env = Env(robot, task, B, seed=100, evaluate=True, auto_reset=False, nthread=min(8, B))
    obs = env.reset_to(start_qpos(robot, task, B))
    env.phase[:] = np.arange(B) * 2 * np.pi / B
    env.set_commands(cmd)
    obs = env.observe()
    legs = [robot.feet.index(f) for f in LEGS]
    skip = int(round(SETTLE_S / dt))
    qd, da, dtg, gyro, tilt, vel, down, tq, style = [], [], [], [], [], [], [], [], []
    fallen = np.zeros(B, bool)
    prev_target = None
    for k in range(int(round(seconds / dt))):
        obs, _, term, _ = env.step(policy(obs))
        env.set_commands(cmd)
        fallen |= np.asarray(term)
        target = np.asarray(env.style_ref) + env.action_scale_np * np.asarray(env.action)
        if env.target_bounds is not None:
            target = np.clip(target, *[np.asarray(b) for b in env.target_bounds])
        if k >= skip:
            qd.append(env.sim.joint_vel.copy())
            da.append(np.asarray(env.action - env.prev_action).copy())
            if prev_target is not None:
                dtg.append(target - prev_target)
            gyro.append(np.asarray(env.gyro)[:, :2].copy())
            tilt.append(np.degrees(np.arccos(np.clip(-np.asarray(env.gravity)[:, 2], -1, 1))))
            vel.append(np.concatenate([env.lin_vel[:, :2], env.gyro[:, 2:3]], 1))
            down.append(np.asarray(env.contact)[:, legs].copy())
            tq.append(env.torque.copy())
            if "style" in env.weights:
                style.append(TERMS["style"](env))
        prev_target = target
    env.close()
    qd, da, dtg, gyro, tilt, vel, down, tq = map(np.asarray, (qd, da, dtg, gyro, tilt, vel, down, tq))
    acc = np.diff(qd, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    leg_j = np.array([j[:2] in ("LM", "RM", "LR", "RR") for j in robot.joints])
    finger = np.array([j.endswith("J4_joint") for j in robot.joints])
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    h = robot.home_height
    got = vel.mean((0, 1))
    want = np.array([cmd[0] * h, cmd[1] * h, cmd[2]])
    if any(cmd):
        axis = int(np.abs(cmd).argmax())
        tracking = float(got[axis] / want[axis])
    else:
        tracking = float(1.0 - min(1.0, np.linalg.norm(got[:2]) / (0.5 * h)))
    rated = np.where(np.isnan(robot.rated_nm), robot.stall_nm, robot.rated_nm)
    srms = np.sqrt((tq ** 2).mean((0, 1))) / rated
    rate = np.degrees(gyro)
    out = dict(joint_speed_rms=rms(qd), joint_speed_rms_legs=rms(qd[..., leg_j]), joint_speed_rms_arms=rms(qd[..., ~leg_j & ~finger]),
               joint_speed_rms_fingers=rms(qd[..., finger]), joint_acc_rms_no_fingers=rms(acc[..., ~finger]),
               joint_jerk_rms_no_fingers=rms(jerk[..., ~finger]), target_change_rms_rad_no_fingers=rms(dtg[..., ~finger]),
               action_change_rms=rms(da), target_change_rms_rad=rms(dtg), joint_acc_rms=rms(acc), joint_jerk_rms=rms(jerk),
               roll_rate_rms_deg_s=rms(rate[..., 0]), pitch_rate_rms_deg_s=rms(rate[..., 1]),
               roll_rate_peak_deg_s=float(np.abs(rate[..., 0]).max()), pitch_rate_peak_deg_s=float(np.abs(rate[..., 1]).max()),
               tilt_rms_deg=rms(tilt), tracking=tracking, falls=int(fallen.sum()),
               leg_feet_down={f: float(down[..., i].mean()) for i, f in enumerate(LEGS)},
               rear_feet_both_down=float(down[..., 2:].all(-1).mean()),
               worst_servo=robot.joints[int(srms.argmax())], worst_servo_rms_pct_of_rated=float(100 * srms.max()))
    if style:
        out["style_reward"] = float(np.mean(style))
    return out


def rounded(d):
    if isinstance(d, dict):
        return {k: rounded(v) for k, v in d.items()}
    if isinstance(d, float):
        return round(d, 3 if abs(d) < 10 else 1)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--commands", default="walk")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--policy", default="policy.onnx")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from robogym.evaluate import load_policy
    from robogym.robot import load_robot
    from robogym.tasks import load_task

    robot = load_robot(str(MANIFEST), n_variants=1)
    res = {}
    for run in map(Path, a.runs):
        cfg = json.loads((run / "config.json").read_text())
        task = load_task(cfg["task"])
        policy = load_policy(run / a.policy)
        rows = {}
        for label, cmd in commands_for(task, a.commands):
            rows[label] = rounded(dict(command=cmd, **measure(robot, task, policy, np.array(cmd, float), a.worlds, a.seconds)))
            print(run.name, label, json.dumps(rows[label]), flush=True)
        keys = [k for k, v in next(iter(rows.values())).items() if isinstance(v, float) and k != "tracking"]
        mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in keys}
        mean["falls"] = int(sum(r["falls"] for r in rows.values()))
        mean["tracking_moving_mean"] = float(np.mean([r["tracking"] for r in rows.values() if any(r["command"])] or [np.nan]))
        res[run.name] = dict(task=cfg["task"], trained_hash=cfg.get("model_hash"), model_hash=robot.model_hash,
                             mean_over_commands=rounded(mean), commands=rows)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
