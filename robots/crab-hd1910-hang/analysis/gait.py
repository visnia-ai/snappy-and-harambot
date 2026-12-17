"""How a trained walk steps and how straight it goes (2026-12-10, the user: "limbs move smoother in longer strides,
compared to current shuffling and with straight directions (currently snappy tends to lean and slightly rotate
rather than straight line)"). Beside smoothness.py, which measures the joints' and the body's rates.

Per run and command: `worlds` worlds (nominal robot, no noise, no pushes), each at its own point of the gait clock,
from the standing pose, the command held for `seconds`, measured after the first 1.5 s:

  speed along and across the command's direction in the body's frame (m/s), the turn rate (rad/s) and the heading's
  change over the measured time (deg); the path in the world: how far it ends off the straight line it was told to
  walk, as a share of the distance covered (%); the body's mean roll and pitch (deg: a lean, not a sway) and their
  RMS about that mean; per leg foot: touchdowns a second, the mean time in the air (s), the share of time down, the
  highest it lifts (mm) and its stride (m: how far the body moves between two of its touchdowns); joint speed and
  acceleration RMS; the worst servo's RMS against its rating.

    .venv/bin/python robots/crab-hd1910-hang/analysis/gait.py gym/runs/<run> [more runs] [--robot <manifest>]
        [--commands "label:vx,vy,wz;..."] [--worlds 16] [--seconds 10] [--out result.json]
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
DEFAULT = "forward:2,0,0;forward half:1,0,0;backward:-1.5,0,0;left:0,1,0;right:0,-1,0;turn:0,0,1"


def yaw_of(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def roll_pitch(g):
    """Roll and pitch (deg) from gravity in the body's frame (level: 0, 0, -1)."""
    return np.degrees(np.arctan2(-g[:, 1], -g[:, 2])), np.degrees(np.arctan2(g[:, 0], -g[:, 2]))


def measure(robot, task, policy, cmd, B, seconds):
    from robogym.evaluate import start_poses
    from robogym.tasks import Env

    dt = robot.dt
    env = Env(robot, task, B, seed=100, evaluate=True, auto_reset=False, nthread=min(8, B))
    env.reset_to(start_poses(robot, "home", B))
    env.phase[:] = np.arange(B) * 2 * np.pi / B
    env.set_commands(cmd)
    obs = env.observe()
    legs = [robot.feet.index(f) for f in LEGS]
    skip = int(round(SETTLE_S / dt))
    pos, yaw, rp, vel, down, footz, qd, tq = [], [], [], [], [], [], [], []
    fallen = np.zeros(B, bool)
    for k in range(int(round(seconds / dt))):
        obs, _, term, _ = env.step(policy(obs))
        env.set_commands(cmd)
        fallen |= np.asarray(term)
        if k >= skip:
            pos.append(np.asarray(env.sim.base_pos)[:, :2].copy())
            yaw.append(yaw_of(np.asarray(env.sim.base_quat)))
            rp.append(np.stack(roll_pitch(np.asarray(env.gravity)), 1))
            vel.append(np.concatenate([env.lin_vel[:, :2], env.gyro[:, 2:3]], 1))
            down.append(np.asarray(env.contact)[:, legs].copy())
            footz.append(np.asarray(env.foot_pos)[:, legs, 2].copy())
            qd.append(env.sim.joint_vel.copy())
            tq.append(env.torque.copy())
    env.close()
    pos, yaw, rp, vel, down, footz, qd, tq = map(np.asarray, (pos, yaw, rp, vel, down, footz, qd, tq))
    T = len(pos) * dt
    yaw = np.unwrap(yaw, axis=0)
    got = vel.mean((0, 1))
    h = robot.home_height
    move = np.array([cmd[0], cmd[1]], float)
    out = dict(falls=int(fallen.sum()), turn_rate_rad_s=float(got[2]),
               heading_change_deg=float(np.degrees(yaw[-1] - yaw[0]).mean()),
               heading_change_abs_deg=float(np.abs(np.degrees(yaw[-1] - yaw[0])).mean()))
    if move.any():
        u = move / np.linalg.norm(move)
        want = float(np.linalg.norm(move) * h)
        out["speed_along_m_s"] = float(got[:2] @ u)
        out["speed_across_m_s"] = float(got[:2] @ np.array([-u[1], u[0]]))
        out["tracking"] = out["speed_along_m_s"] / want
        # the path in the world against the straight line the first heading and the command give
        c, s = np.cos(yaw[0]), np.sin(yaw[0])
        line = np.stack([c * u[0] - s * u[1], s * u[0] + c * u[1]], 1)            # (B, 2)
        d = pos[-1] - pos[0]
        along = (d * line).sum(1)
        across = d[:, 0] * -line[:, 1] + d[:, 1] * line[:, 0]
        out["path_m"] = float(along.mean())
        out["off_line_pct"] = float(100 * (np.abs(across) / np.maximum(np.abs(along), 1e-6)).mean())
        out["off_line_signed_pct"] = float(100 * (across / np.maximum(np.abs(along), 1e-6)).mean())
    else:
        out["tracking"] = float(got[2] / cmd[2]) if cmd[2] else 1.0
    mean_rp = rp.mean(0)                                                          # (B, 2): each world's lean
    out["roll_mean_deg"], out["pitch_mean_deg"] = (float(v) for v in mean_rp.mean(0))
    out["roll_sway_rms_deg"], out["pitch_sway_rms_deg"] = (float(v) for v in np.sqrt(((rp - mean_rp) ** 2).mean((0, 1))))
    td = (down[1:] & ~down[:-1])                                                  # touchdowns (t, B, legs)
    lo = (~down[1:] & down[:-1])
    rate = td.sum(0).mean(0) / T
    air = (~down).sum(0).mean(0) * dt / np.maximum(lo.sum(0).mean(0), 1e-6)
    speed = float(np.linalg.norm(got[:2]))
    rest = footz.min(0)
    out["feet"] = {f: dict(touchdowns_per_s=float(rate[i]), air_s=float(air[i]), down=float(down[..., i].mean()),
                           lift_mm=float(1000 * (footz[..., i].max(0) - rest[..., i]).mean()),
                           stride_m=float(speed / max(rate[i], 1e-6)))
                   for i, f in enumerate(LEGS)}
    out["touchdowns_per_s"] = float(rate.mean())
    out["stride_m"] = float(speed / max(rate.mean(), 1e-6))
    out["air_s"] = float(air.mean())
    out["lift_mm"] = float(np.mean([v["lift_mm"] for v in out["feet"].values()]))
    out["duty_spread"] = float(down.mean((0, 1)).max() - down.mean((0, 1)).min())
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    out["joint_speed_rms"] = rms(qd)
    out["joint_acc_rms"] = rms(np.diff(qd, axis=0) / dt)
    rated = np.where(np.isnan(robot.rated_nm), robot.stall_nm, robot.rated_nm)
    srms = np.sqrt((tq ** 2).mean((0, 1))) / rated
    out["worst_servo"] = robot.joints[int(srms.argmax())]
    out["worst_servo_rms_pct_of_rated"] = float(100 * srms.max())
    return out


def rounded(d):
    if isinstance(d, dict):
        return {k: rounded(v) for k, v in d.items()}
    if isinstance(d, float):
        return round(d, 3 if abs(d) < 10 else 1)
    return d


BRIEF = ("tracking", "speed_across_m_s", "turn_rate_rad_s", "heading_change_deg", "off_line_pct", "roll_mean_deg",
         "pitch_mean_deg", "touchdowns_per_s", "stride_m", "air_s", "lift_mm", "duty_spread", "joint_speed_rms",
         "joint_acc_rms", "worst_servo_rms_pct_of_rated", "falls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--robot", default=str(MANIFEST))
    ap.add_argument("--commands", default=DEFAULT)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--policy", default="policy.onnx")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from robogym.evaluate import load_policy
    from robogym.robot import load_robot
    from robogym.tasks import load_task

    robot = load_robot(a.robot, n_variants=1)
    res = {}
    for run in map(Path, a.runs):
        cfg = json.loads((run / "config.json").read_text())
        task = load_task(cfg["task"])
        policy = load_policy(run / a.policy)
        rows = {}
        for item in a.commands.split(";"):
            label, vals = item.split(":")
            cmd = np.array([float(v) for v in vals.split(",")])
            rows[label] = rounded(dict(command=cmd.tolist(), **measure(robot, task, policy, cmd, a.worlds, a.seconds)))
            print(run.name, label, json.dumps({k: rows[label][k] for k in BRIEF if k in rows[label]}), flush=True)
        res[run.name] = dict(task=cfg["task"], trained_hash=cfg.get("model_hash"), model_hash=robot.model_hash, commands=rows)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
