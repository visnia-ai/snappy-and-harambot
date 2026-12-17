"""Put a trained policy through fixed commands and report what a designer needs to know.

Beyond "does it walk": how hard each servo works against its rating, how fast
each joint has to move against what the servo can do, whether the feet slip,
and what it costs to move. These are the numbers that say whether the design,
not just the policy, is sound.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from .robot import Robot
from .sim import STATE
from .tasks import Env
from .visuals import visual_model

Policy = Callable[[np.ndarray], np.ndarray]
SETTLE_S = 1.5      # ignored at the start of every evaluation run, while the gait gets going


def load_policy(path: str | Path) -> Policy:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return lambda obs: session.run(None, {name: np.asarray(obs, np.float32)})[0]


LABEL = (236, 235, 228)     # caption colour: the top of every frame is dark sky


class FrontCamera:
    """Films a robot from ahead and a little to its right, looking back at its face, so
    walking forward comes toward the viewer and backward goes away.

    It follows the robot's position exactly and its heading with a lag of about a second:
    a turn still shows as the robot turning, and the camera then swings round to face it again.
    """

    OFFSET_DEG, LAG_S = 160.0, 1.0

    def __init__(self, distance: float, elevation: float):
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation = distance, elevation
        self.yaw: float | None = None

    def aim(self, pos: np.ndarray, quat: np.ndarray, dt: float) -> mujoco.MjvCamera:
        w, x, y, z = quat
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        if self.yaw is None:
            self.yaw = yaw
        else:
            self.yaw += ((yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi) * min(1.0, dt / self.LAG_S)
        self.cam.lookat[:] = pos
        self.cam.azimuth = np.degrees(self.yaw) + self.OFFSET_DEG
        return self.cam


def standard_commands(task: dict) -> list[tuple[str, list[float]]]:
    """One evaluation command per direction the task trains, in the task's own units."""
    c = task.get("commands", {})
    fwd, side, turn = c.get("forward", [0, 0]), c.get("sideways", [0, 0]), c.get("turn", [0, 0])
    out = [("stand", [0.0, 0.0, 0.0])]
    if fwd[1] > 0:
        out += [("forward", [fwd[1], 0, 0]), ("forward, half", [fwd[1] / 2, 0, 0])]
    if fwd[0] < 0:
        out.append(("backward", [fwd[0], 0, 0]))
    if side[1] > 0:
        out.append(("sideways", [0, side[1], 0]))
    if side[0] < 0:
        out.append(("sideways, right", [0, side[0], 0]))
    if turn[1] > 0:
        out.append(("turn", [0, 0, turn[1]]))
    if turn[0] < 0:
        out.append(("turn, right", [0, 0, turn[0]]))
    return out


def evaluate(robot: Robot, task: dict, policy: Policy, seconds: float = 10.0, worlds_per: int = 16,
             commands: list[tuple[str, list[float]]] | None = None, seed: int = 100) -> dict:
    commands = commands or standard_commands(task)
    C, B = len(commands), len(commands) * worlds_per
    env = Env(robot, task, B, seed=seed, evaluate=True)
    cmd = np.repeat(np.array([c for _, c in commands], float), worlds_per, 0)
    env.set_commands(cmd)
    obs = env.reset()
    env.set_commands(cmd)

    steps, skip = int(seconds / robot.dt), int(SETTLE_S / robot.dt)
    vel, tq, qd, contact, slip, power = [], [], [], [], [], []
    falls = np.zeros(B, int)
    for k in range(steps):
        obs, _, term, _ = env.step(policy(obs))
        env.set_commands(cmd)                   # a world that fell and reset keeps its command
        falls += term
        if k >= skip:
            vel.append(np.concatenate([env.lin_vel[:, :2], env.gyro[:, 2:3]], 1))
            tq.append(env.torque.copy())
            qd.append(env.sim.joint_vel.copy())
            contact.append(env.contact.copy())
            slip.append(np.linalg.norm(env.foot_vel[:, :, :2], axis=2) * env.contact)
            power.append(np.abs(env.torque * env.sim.joint_vel).sum(1))
    env.close()
    return summarize(robot, task["name"], commands, worlds_per, seconds, vel, tq, qd, contact, slip, power, falls)


def summarize(robot, task_name: str, commands, worlds_per: int, seconds: float, vel, tq, qd, contact, slip, power,
              falls) -> dict:
    """The vetting report from what was measured after the settling time, for any simulator that measured it the
    same way (Mico's own env does, in robots/mico/mico-mujoco/scripts/vet.py). Arrays are over (time, world, ...),
    worlds grouped by command, `worlds_per` each: vel (forward m/s, left m/s, yaw rad/s, in the robot's frame),
    tq and qd (servo torque N m and speed rad/s, robot.joints order), contact and slip (per foot, robot.feet
    order; slip = horizontal foot speed while down), power (mechanical W), falls (per world)."""
    vel, tq, qd = np.array(vel), np.array(tq), np.array(qd)             # (T, B, ...)
    contact, slip, power = np.array(contact), np.array(slip), np.array(power)
    falls = np.asarray(falls)

    h, rows = robot.home_height, []
    for i, (label, c) in enumerate(commands):
        w = slice(i * worlds_per, (i + 1) * worlds_per)
        got = vel[:, w].mean((0, 1))
        want = np.array([c[0] * h, c[1] * h, c[2]])
        axis = int(np.abs(c).argmax()) if any(c) else None
        if axis is None:        # standing: tracking is how little it wanders
            tracking = float(1.0 - min(1.0, np.linalg.norm(got[:2]) / (0.5 * h)))
        else:
            tracking = float(got[axis] / want[axis])
        speed = float(np.linalg.norm(got[:2]))
        watts = float(power[:, w].mean())
        rows.append(dict(label=label, command=c, commanded=want.round(4).tolist(), achieved=got.round(4).tolist(),
                         tracking=round(tracking, 3), falls=int(falls[w].sum()), mech_power_w=round(watts, 3),
                         cost_of_transport=round(watts / (robot.mass * 9.81 * speed), 2) if speed > 0.02 else None,
                         # share of the time each foot (robot.feet order) is on the ground, under this command
                         feet_duty=contact[:, w].mean((0, 1)).round(3).tolist()))

    rated = np.where(np.isnan(robot.rated_nm), robot.stall_nm, robot.rated_nm)
    rms = np.sqrt((tq ** 2).mean((0, 1))) / rated
    joints = [dict(name=j, rms_over_rated=round(float(rms[k]), 3),
                   peak_over_stall=round(float(np.abs(tq[..., k]).max() / robot.stall_nm[k]), 3),
                   time_over_rated=round(float((np.abs(tq[..., k]) > rated[k]).mean()), 3),
                   peak_speed_over_noload=None if np.isnan(robot.noload_rad_s[k]) else
                   round(float(np.abs(qd[..., k]).max() / robot.noload_rad_s[k]), 3))
              for k, j in enumerate(robot.joints)]
    worst = int(rms.argmax())
    feet = [dict(name=f, duty=round(float(contact[..., k].mean()), 3),
                 slip_mps=round(float(slip[..., k].sum() / max(1, contact[..., k].sum())), 4))
            for k, f in enumerate(robot.feet)]
    return dict(robot=robot.name, task=task_name, model_hash=robot.model_hash, seconds=seconds,
                worlds_per_command=worlds_per, mass_kg=round(robot.mass, 3), home_height_m=round(h, 4),
                commands=rows, falls=int(falls.sum()), joints=joints, worst_joint=robot.joints[worst],
                worst_rms_over_rated=round(float(rms[worst]), 3), feet=feet)


def evaluate_terrain(robot: Robot, task: dict, policy: Policy, seconds: float | None = None, worlds: int | None = None,
                     seed: int = 100) -> dict:
    """Walk each terrain band of the task ([terrain]) along +x at each of [evaluate_terrain] commands: `worlds` worlds
    a case, spread across the band's middle, starting level just before its first feature (nominal robot, no noise,
    no pushes, no restarts). The report is evaluate's (`summarize`: tracking, servo loads, feet; one row per band and
    command, labelled "band: command"), a fall being a world that ended its episode (tipped, or low) at any time, and
    each row also gives the distance covered along x (m), the highest ground reached under the base (m) and the share
    of worlds that got onto the band's top (steps and ramps: within 5 mm of its highest ground in the first 2 m)."""
    cfg = task.get("evaluate_terrain", {})
    seconds = float(seconds or cfg.get("seconds", 12.0))
    W = int(worlds or cfg.get("worlds", 8))
    commands = [(label, list(c)) for label, c in cfg.get("commands", [["forward", [1.0, 0.0, 0.0]]])]
    probe = Env(robot, task, 1, seed=seed, evaluate=True)
    T, sr, b = probe.terrain, probe.robot, probe.robot.base_qpos
    probe.close()
    if T is None:
        raise ValueError(f"task {task['name']!r} has no [terrain]")
    cases = [(band, label, c) for band in T.bands for label, c in commands]
    B = len(cases) * W
    env = Env(robot, task, B, seed=seed, evaluate=True, auto_reset=False)
    X = env.xp
    qpos = np.tile(sr.settled_qpos, (B, 1))
    spread = np.linspace(-0.3, 0.3, W)
    for i, (band, _, _) in enumerate(cases):
        rows = slice(i * W, (i + 1) * W)
        qpos[rows, b] = band.start_x - 0.15
        qpos[rows, b + 1] = (band.y0 + band.y1) / 2 + spread
    qpos[:, b + 2] += T.footprint_height(X, qpos[:, b:b + 2], 1.6 * sr.home_height) + 0.003
    obs = env.reset_to(qpos)
    cmd = np.repeat(np.array([c for _, _, c in cases], float), W, 0)
    env.set_commands(cmd)
    x0 = qpos[:, b].copy()
    steps, skip = int(seconds / robot.dt), int(SETTLE_S / robot.dt)
    vel, tq, qd, contact, slip, power = [], [], [], [], [], []
    fallen = np.zeros(B, bool)
    top = np.zeros(B)
    for k in range(steps):
        obs, _, term, _ = env.step(policy(obs))
        env.set_commands(cmd)
        fallen |= term
        top = np.maximum(top, env.ground)
        if k >= skip:
            vel.append(np.concatenate([env.lin_vel[:, :2], env.gyro[:, 2:3]], 1))
            tq.append(env.torque.copy())
            qd.append(env.sim.joint_vel.copy())
            contact.append(env.contact.copy())
            slip.append(np.linalg.norm(env.foot_vel[:, :, :2], axis=2) * env.contact)
            power.append(np.abs(env.torque * env.sim.joint_vel).sum(1))
    distance = env.sim.base_pos[:, 0] - x0
    env.close()
    labels = [(f"{band.name}: {label}", c) for band, label, c in cases]
    report = summarize(robot, task["name"], labels, W, seconds, vel, tq, qd, contact, slip, power, fallen.astype(int))
    xs = T.x0 + T.cell * np.arange(T.ncol)
    for i, ((band, label, c), row) in enumerate(zip(cases, report["commands"])):
        w = slice(i * W, (i + 1) * W)
        rows = (T.y0 + T.cell * np.arange(T.nrow) >= band.y0 + 0.4) & (T.y0 + T.cell * np.arange(T.nrow) <= band.y1 - 0.4)
        highest = float(T.heights[rows][:, (xs > band.start_x) & (xs < band.start_x + 2.0)].max()) if rows.any() else 0.0
        row.update(band=band.name, kind=band.kind, distance_m=round(float(distance[w].mean()), 3),
                   climbed_m=round(float(top[w].mean()), 4), band_top_m=round(highest, 4),
                   reached_top=round(float((top[w] >= highest - 0.005).mean()), 3) if band.kind in ("steps", "ramp")
                   else None)
    report.update(kind="terrain", falls_counted_as="worlds that ended their episode")
    return report


def _joint_rows(robot: Robot, tq: np.ndarray, qd: np.ndarray) -> tuple[list[dict], int, np.ndarray]:
    """Per servo: RMS torque against its continuous rating, peak against stall, time over rating, peak speed against
    no-load speed, over (time, world, joint) arrays; and the worst servo's index, and every servo's RMS / rating."""
    rated = np.where(np.isnan(robot.rated_nm), robot.stall_nm, robot.rated_nm)
    rms = np.sqrt((tq ** 2).mean((0, 1))) / rated
    rows = [dict(name=j, rms_over_rated=round(float(rms[k]), 3),
                 peak_over_stall=round(float(np.abs(tq[..., k]).max() / robot.stall_nm[k]), 3),
                 time_over_rated=round(float((np.abs(tq[..., k]) > rated[k]).mean()), 3),
                 peak_speed_over_noload=None if np.isnan(robot.noload_rad_s[k]) else
                 round(float(np.abs(qd[..., k]).max() / robot.noload_rad_s[k]), 3))
            for k, j in enumerate(robot.joints)]
    return rows, int(rms.argmax()), rms


def evaluate_reach(robot: Robot, task: dict, policy: Policy, seconds: float | None = None, worlds: int | None = None,
                   seed: int = 100) -> dict:
    """Reach and grasp ([object]): the robot standing at home, the box set on a grid over the task's [object] x and y
    ranges, half the worlds on the left and half on the right (nominal robot, no noise, no restarts), for `seconds`.
    Per side: the nearest claw's grasp point to the box at the end (mean and median, m) and at its closest, the share
    of worlds that came within 2 cm, that pinched it (task's pinch test) at any time, and that grasped it (pinched with
    the box lifted lift_m or more, held hold_s), with the mean time to the grasp; falls (the episode ended); and the
    servo loads over the whole run, as every evaluation reports them."""
    cfg = task.get("evaluate_reach", {})
    seconds = float(seconds or cfg.get("seconds", task.get("episode_s", 6.0)))
    W = int(worlds or cfg.get("worlds", 32))
    W -= W % 2
    env = Env(robot, task, W, seed=seed, evaluate=True, auto_reset=False)
    sr, o, b, n0 = env.robot, env.object, env.robot.base_qpos, robot.model.nq
    per = W // 2
    nx = max(1, int(round(np.sqrt(per))))
    ny = int(np.ceil(per / nx))
    gx, gy = np.meshgrid(np.linspace(o.x[0], o.x[1], nx), np.linspace(o.y[0], o.y[1], ny))
    xs, ys = gx.ravel()[:per], gy.ravel()[:per]
    qpos = np.tile(sr.settled_qpos, (W, 1))
    qpos[:, n0] = np.r_[xs, xs]
    qpos[:, n0 + 1] = np.r_[ys, -ys]
    qpos[:, n0 + 2] = o.half[2] + 0.0005
    qpos[:, n0 + 3:n0 + 7] = [1.0, 0.0, 0.0, 0.0]
    obs = env.reset_to(qpos)
    from .tasks import _claw_distance, _pinch

    dist, pinched, lift, fallen, tq, qd = [], [], [], np.zeros(W, bool), [], []
    for _ in range(int(round(seconds / robot.dt))):
        obs, _, term, _ = env.step(policy(obs))
        fallen |= term
        dist.append(_claw_distance(env).min(1))
        pinched.append(_pinch(env))
        lift.append(env.object_pos[:, 2] - env.object_rest_z)
        tq.append(env.torque.copy())
        qd.append(env.sim.joint_vel.copy())
    env.close()
    dist, pinched, lift, tq, qd = map(np.array, (dist, pinched, lift, tq, qd))     # (T, W)
    hold = max(1, int(round(float(cfg.get("hold_s", 0.5)) / robot.dt)))
    grasp_at = _held(pinched & (lift >= float(cfg.get("lift_m", 0.015))), hold)
    sides = []
    for label, w in (("left", slice(0, per)), ("right", slice(per, W))):
        got = grasp_at[w] >= 0
        sides.append(dict(label=label, worlds=per, end_distance_m=round(float(dist[-1, w].mean()), 4),
                          end_distance_median_m=round(float(np.median(dist[-1, w])), 4),
                          closest_m=round(float(dist[:, w].min(0).mean()), 4),
                          within_2cm=round(float((dist[:, w].min(0) < 0.02).mean()), 3),
                          pinched=round(float(pinched[:, w].any(0).mean()), 3),
                          grasped=round(float(got.mean()), 3),
                          time_to_grasp_s=round(float(((grasp_at[w][got] + 1) * robot.dt).mean()), 2) if got.any() else None,
                          best_lift_m=round(float(lift[:, w].max(0).mean()), 4), falls=int(fallen[w].sum())))
    joints, worst, _ = _joint_rows(robot, tq, qd)
    rows = [dict(label=f"{c['label']}: within 2 cm", command=[0.0, 0.0, 0.0], tracking=c["within_2cm"],
                 falls=c["falls"], mech_power_w=None, cost_of_transport=None) for c in sides]
    rows += [dict(label=f"{c['label']}: grasped", command=[0.0, 0.0, 0.0], tracking=c["grasped"], falls=0,
                  mech_power_w=None, cost_of_transport=None) for c in sides]
    return dict(robot=robot.name, task=task["name"], kind="reach", model_hash=robot.model_hash, seconds=seconds,
                worlds=W, worlds_per_command=per, mass_kg=round(robot.mass, 3), home_height_m=round(robot.home_height, 4),
                cases=sides, commands=rows, falls=int(fallen.sum()), joints=joints, worst_joint=robot.joints[worst],
                worst_rms_over_rated=joints[worst]["rms_over_rated"],
                grasp_rule=f"pinched, box lifted >= {cfg.get('lift_m', 0.015)} m, held {hold * robot.dt:.2f} s")


def evaluate_grasp(robot: Robot, task: dict, policy: Policy, seconds: float | None = None,
                   worlds_per: int | None = None, seed: int = 100) -> dict:
    """A hand-over and a walk ([item] with [stages]; tasks/grasp-carry.toml): every world starts standing in the task's
    pose and is told to offer at once; the person puts the item in and lets go on the schedule's middle values
    (Env._draw); the grip command comes at offer_s; from walk_s after it, one walking command per group of worlds
    (standard_commands, worlds_per each; nominal robot, no noise, no restarts). Per command: the share of worlds the
    item went into, that gripped it (both jaws pressing on it when the hand let go), and that still held it at the end;
    drops (and the mean time from the grip command), falls before any drop; the item's distance from the grip point and
    the finger's load (RMS over its rating) while held; and tracking over the walk after SETTLE_S, as `evaluate`. The
    servo loads are over the walk (the report's joints) and over the hand-over before it (handover_joints)."""
    cfg = task.get("evaluate_grasp", {})
    seconds = float(seconds or cfg.get("seconds", 20.0))
    per = int(worlds_per or cfg.get("worlds_per", 4))
    offer_s = float(cfg.get("offer_s", 3.0))
    commands = standard_commands(task)
    W = len(commands) * per
    env = Env(robot, task, W, seed=seed, evaluate=True, auto_reset=False)
    auto = bool(task["stages"].get("after_grip"))      # the crab takes it itself: no grip command, its own stage
    walk_from = float(cfg.get("walk_from_s", offer_s + float(env.stage_sched["walk_s"])))
    cmd = np.repeat(np.array([c for _, c in commands], float), per, 0)
    obs = env.reset()
    dt, steps = robot.dt, int(round(seconds / robot.dt))
    k_grip, k_walk = int(round(offer_s / dt)), int(round((walk_from + SETTLE_S) / dt))
    from .tasks import _gripping

    fi = env.finger_index
    gripped_at_release, fell, drop_step = np.zeros(W, bool), np.zeros(W, bool), np.full(W, -1)
    hold_d, finger, rec = [], [], {k: [] for k in ("vel", "tq", "qd", "contact", "slip", "power")}
    tq_hand, qd_hand = [], []
    was_released = np.zeros(W, bool)
    took = np.full(W, -1)
    for k in range(steps):
        if k == k_grip and not auto:
            env.set_stage(1)
        env.set_commands(cmd)
        obs, _, term, _ = env.step(policy(obs))
        released, dropped = np.asarray(env.item_released), np.asarray(env.item_dropped)
        gripped_at_release |= released & ~was_released & np.asarray(_gripping(env))
        was_released = released
        drop_step = np.where(dropped & (drop_step < 0), k, drop_step)
        took = np.where((np.asarray(env.stage) == 1) & (took < 0), k, took)
        fell |= term & ~dropped
        held = released & ~dropped
        hold_d.append(np.where(held, np.linalg.norm(env.item_pos - env.grip_pos, axis=1), np.nan))
        finger.append(np.where(held, env.torque[:, fi], np.nan))
        if k >= k_walk:
            rec["vel"].append(np.concatenate([env.lin_vel[:, :2], env.gyro[:, 2:3]], 1))
            rec["tq"].append(env.torque.copy())
            rec["qd"].append(env.sim.joint_vel.copy())
            rec["contact"].append(env.contact.copy())
            rec["slip"].append(np.linalg.norm(env.foot_vel[:, :, :2], axis=2) * env.contact)
            rec["power"].append(np.abs(env.torque * env.sim.joint_vel).sum(1))
        elif k < k_walk:
            tq_hand.append(env.torque.copy())
            qd_hand.append(env.sim.joint_vel.copy())
    placed, released = np.asarray(env.item_placed), np.asarray(env.item_released)
    env.close()
    report = summarize(robot, task["name"], commands, per, seconds, rec["vel"], rec["tq"], rec["qd"], rec["contact"],
                       rec["slip"], rec["power"], fell.astype(int))
    hold_d, finger = np.array(hold_d), np.array(finger)
    rated = robot.rated_nm[fi] if not np.isnan(robot.rated_nm[fi]) else robot.stall_nm[fi]
    cases = []
    for i, (label, c) in enumerate(commands):
        w = slice(i * per, (i + 1) * per)
        drops = drop_step[w] >= 0
        held_end = released[w] & (drop_step[w] < 0)          # the hand let go, and the claw still has it
        with np.errstate(invalid="ignore"):
            d = hold_d[:, w]
            f = finger[:, w]
            cases.append(dict(label=label, command=c, worlds=per, placed=round(float(placed[w].mean()), 3),
                              gripped=round(float(gripped_at_release[w].mean()), 3),
                              held_at_end=round(float(held_end.mean()), 3), drops=int(drops.sum()),
                              drop_after_grip_s=round(float(((drop_step[w][drops] - k_grip) * dt).mean()), 2)
                              if drops.any() else None,
                              hold_distance_mm=round(float(np.nanmean(d)) * 1000, 1) if np.isfinite(d).any() else None,
                              finger_rms_over_rated=round(float(np.sqrt(np.nanmean(f ** 2)) / rated), 3)
                              if np.isfinite(f).any() else None,
                              falls=int(fell[w].sum()),
                              **({"took_it": round(float((took[w] >= 0).mean()), 3),
                                  "took_it_at_s": round(float((took[w][took[w] >= 0] + 1).mean() * dt), 2)
                                  if (took[w] >= 0).any() else None} if auto else {})))
    positions = None
    if auto and env.item_mode == "in_front":            # where it was held: the box's centre and 8 corners (Env)
        names = ["centre"] + [f"x{'+' if i else '-'} y{'+' if j else '-'} z{'+' if k else '-'}"
                              for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        at = np.arange(W) % len(names)
        positions = [dict(position=n, worlds=int((at == i).sum()), took_it=int((took[at == i] >= 0).sum()),
                          held_at_end=int((released[at == i] & (drop_step[at == i] < 0)).sum()),
                          drops=int((drop_step[at == i] >= 0).sum())) for i, n in enumerate(names)]
    hand_joints, worst_h, _ = _joint_rows(robot, np.array(tq_hand), np.array(qd_hand))
    report.update(kind="grasp", cases=cases, offer_s=None if auto else offer_s, walk_from_s=walk_from, worlds=W,
                  took_it=round(float((took >= 0).mean()), 3) if auto else None, positions=positions,
                  placed=round(float(placed.mean()), 3), gripped=round(float(gripped_at_release.mean()), 3),
                  held_at_end=round(float((released & (drop_step < 0)).mean()), 3), drops=int((drop_step >= 0).sum()),
                  handover_joints=hand_joints, handover_worst_joint=robot.joints[worst_h],
                  handover_worst_rms_over_rated=hand_joints[worst_h]["rms_over_rated"],
                  grip_rule=f"both jaws over {env.p['grip_force']} N when the hand let go; dropped: the item over "
                            f"{env.p['drop_distance']} m from the grip point")
    return report


def evaluate_style(robot: Robot, task: dict, policy: Policy, seconds: float | None = None, worlds: int | None = None,
                   seed: int = 100) -> dict:
    """How well each move ([[style.move]]) is followed, standing: `worlds` worlds a move (nominal robot, no noise, no
    restarts, each at another point of the clock), measured after the settling time. Per move: the RMS error from the
    move's reference over the joints it lists (rad), and over the joints it moves (non-zero waves); the share of the
    reference's motion performed (each moving joint's RMS swing about its mean, the robot's over the reference's,
    averaged) and how in step it is (correlation with the reference, averaged); the mean `style` reward; base drift
    (m), heading change (rad) and tilt (RMS, degrees); falls (the episode ended); and servo loads over the whole run."""
    from .tasks import style_moves, style_reference

    cfg = task.get("evaluate_style", {})
    seconds = float(seconds or cfg.get("seconds", 8.0))
    W = int(worlds or cfg.get("worlds", 8))
    moves = style_moves(robot, task)
    M = len(moves["tables"])
    env = Env(robot, task, M * W, seed=seed, evaluate=True, auto_reset=False)
    obs = env.reset()
    env.set_move(np.repeat(np.arange(M), W))
    env.phase[:] = np.tile(np.arange(W) * 2 * np.pi / W, M)
    obs = env.observe()
    xy0 = env.sim.base_pos[:, :2].copy()
    q0 = env.sim.base_quat.copy()
    skip = int(SETTLE_S / robot.dt)
    q, ref, tilt, rew, tq, qd = [], [], [], [], [], []
    fallen = np.zeros(M * W, bool)
    from .tasks import TERMS
    for k in range(int(round(seconds / robot.dt))):
        obs, _, term, _ = env.step(policy(obs))
        fallen |= term
        if k >= skip:
            q.append(env.sim.joint_pos.copy())
            ref.append(env.style_ref.copy())
            tilt.append(np.degrees(np.arccos(np.clip(-env.gravity[:, 2], -1, 1))))
            rew.append(TERMS["style"](env))
            tq.append(env.torque.copy())
            qd.append(env.sim.joint_vel.copy())
    drift = np.linalg.norm(env.sim.base_pos[:, :2] - xy0, axis=1)

    def yaw(qq):
        w, x, y, z = qq[:, 0], qq[:, 1], qq[:, 2], qq[:, 3]
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    heading = np.abs((yaw(env.sim.base_quat) - yaw(q0) + np.pi) % (2 * np.pi) - np.pi)
    env.close()
    q, ref, tilt, rew, tq, qd = map(np.array, (q, ref, tilt, rew, tq, qd))
    rows = []
    for m, (name, table) in enumerate(zip(moves["names"], moves["tables"])):
        w = slice(m * W, (m + 1) * W)
        listed = table["mask"]
        moving = listed & ((np.abs(table["sin1"]) + np.abs(table["sin2"]) + np.abs(table["cos1"]) + np.abs(table["rise2"])) > 0)
        err = q[:, w] - ref[:, w]
        qm, rm = q[:, w][..., moving], ref[:, w][..., moving]
        swing_q = np.sqrt(((qm - qm.mean(0)) ** 2).mean(0))
        swing_r = np.sqrt(((rm - rm.mean(0)) ** 2).mean(0))
        cov = ((qm - qm.mean(0)) * (rm - rm.mean(0))).mean(0)
        corr = cov / np.maximum(swing_q * swing_r, 1e-9)
        rows.append(dict(label=name, worlds=W, rms_error_rad=round(float(np.sqrt((err[..., listed] ** 2).mean())), 4),
                         rms_error_moving_rad=round(float(np.sqrt((err[..., moving] ** 2).mean())), 4),
                         swing_share=round(float((swing_q / np.maximum(swing_r, 1e-9)).mean()), 3),
                         in_step=round(float(corr.mean()), 3), style_reward=round(float(rew[:, w].mean()), 3),
                         drift_m=round(float(drift[w].mean()), 4), heading_change_rad=round(float(heading[w].mean()), 3),
                         tilt_rms_deg=round(float(np.sqrt((tilt[:, w] ** 2).mean())), 2), falls=int(fallen[w].sum())))
    joints, worst, _ = _joint_rows(robot, tq, qd)
    commands = [dict(label=r["label"], command=[0.0, 0.0, 0.0], tracking=r["in_step"], falls=r["falls"],
                     mech_power_w=None, cost_of_transport=None) for r in rows]
    return dict(robot=robot.name, task=task["name"], kind="style", model_hash=robot.model_hash, seconds=seconds,
                worlds_per_command=W, mass_kg=round(robot.mass, 3), home_height_m=round(robot.home_height, 4),
                cases=rows, commands=commands, falls=int(fallen.sum()), joints=joints, worst_joint=robot.joints[worst],
                worst_rms_over_rated=joints[worst]["rms_over_rated"])


def stillness(robot: Robot, task: dict, policy: Policy, seconds: float = 20.0, worlds: int = 8, walk_s: float = 3.0,
              seed: int = 100) -> dict:
    """How still the robot stands when told to stand, beside a walk for comparison.

    Three cases of `worlds` worlds each (nominal robot, no noise, no pushes; each world starts at another point of
    the gait clock, or they would all be the same): "stand" (a zero command from the start), "stop" (forward at full
    speed for `walk_s`, then a zero command) and "walk" (forward at half speed). Each is measured over `seconds`
    after its zero command (stop) or its start, less the settling time: base drift (horizontal distance and heading
    change over the window, m and rad), base speed (horizontal, world frame, RMS m/s) and turning (gyro, RMS rad/s),
    joint speed (RMS over joints and time, rad/s), action rate (RMS change of the filtered action per control step,
    the task's action_rate term), foot slip (horizontal foot speed while down, m/s), touchdowns per second (all feet;
    a robot standing still makes none) and mechanical power (W)."""
    fwd = float(task.get("commands", {}).get("forward", [0.0, 0.0])[1])
    cases = [("stand", [0.0, 0.0, 0.0], 0.0), ("stop", [0.0, 0.0, 0.0], walk_s), ("walk", [fwd / 2, 0.0, 0.0], 0.0)]
    W, B, dt = worlds, len(cases) * worlds, robot.dt
    env = Env(robot, task, B, seed=seed, evaluate=True, auto_reset=False)    # no restart at the episode's end
    obs = env.reset()
    env.phase[:] = np.tile(np.arange(W) * 2 * np.pi / W, len(cases))     # each world at its own point of the clock
    obs = env.observe()
    before = np.repeat(np.array([[fwd, 0.0, 0.0] if lead else c for _, c, lead in cases]), W, 0)
    after = np.repeat(np.array([c for _, c, _ in cases]), W, 0)
    lead = np.repeat(np.array([lead for _, _, lead in cases]), W)
    t0 = lead + SETTLE_S                        # each world's measurement starts here
    steps = int(round((walk_s + seconds) / dt))
    rec = {k: [] for k in ("xy", "yaw", "speed", "turn", "qd", "rate", "slip", "down", "touch", "power", "on")}
    falls = np.zeros(B, int)
    for k in range(steps):
        t = k * dt
        cmd = np.where((t < lead)[:, None], before, after)
        env.set_commands(cmd)
        obs, _, term, _ = env.step(policy(obs))
        env.set_commands(cmd)
        falls += term
        s, q = env.sim, env.sim.base_quat
        rec["xy"].append(s.base_pos[:, :2].copy())
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        rec["yaw"].append(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        rec["speed"].append(np.linalg.norm(s.base_vel[:, :2], axis=1))
        rec["turn"].append(np.linalg.norm(env.gyro, axis=1))
        rec["qd"].append((s.joint_vel ** 2).mean(1))
        rec["rate"].append(((env.action - env.prev_action) ** 2).mean(1))
        rec["slip"].append((np.linalg.norm(env.foot_vel[:, :, :2], axis=2) * env.contact).sum(1))
        rec["down"].append(env.contact.sum(1))
        rec["touch"].append(env.first_contact.sum(1))
        rec["power"].append(np.abs(env.torque * s.joint_vel).sum(1))
        rec["on"].append((t + dt >= t0) & (t + dt < t0 + seconds - SETTLE_S + 1e-9))
    env.close()
    r = {k: np.array(v) for k, v in rec.items()}                          # (T, B, ...)
    on = r["on"]
    first, last = on.argmax(0), on.shape[0] - 1 - on[::-1].argmax(0)
    cols = np.arange(B)
    drift = np.linalg.norm(r["xy"][last, cols] - r["xy"][first, cols], axis=1)
    yaw = np.abs((r["yaw"][last, cols] - r["yaw"][first, cols] + np.pi) % (2 * np.pi) - np.pi)
    window = on.sum(0) * dt

    def mean_on(x):                     # per world, over its window
        return (x * on).sum(0) / np.maximum(on.sum(0), 1)

    out = []
    for i, (label, c, lead_s) in enumerate(cases):
        w = slice(i * W, (i + 1) * W)
        down = (r["down"] * on)[:, w].sum()
        out.append(dict(label=label, command=c, after_walking_s=lead_s, window_s=round(float(window[w].mean()), 2),
                        drift_m=round(float(drift[w].mean()), 4), drift_max_m=round(float(drift[w].max()), 4),
                        heading_drift_rad=round(float(yaw[w].mean()), 4),
                        base_speed_rms_mps=round(float(np.sqrt(mean_on(r["speed"] ** 2)[w].mean())), 4),
                        base_turn_rms_rad_s=round(float(np.sqrt(mean_on(r["turn"] ** 2)[w].mean())), 4),
                        joint_speed_rms_rad_s=round(float(np.sqrt(mean_on(r["qd"])[w].mean())), 4),
                        action_rate_rms=round(float(np.sqrt(mean_on(r["rate"])[w].mean())), 5),
                        foot_slip_mps=round(float((r["slip"] * on)[:, w].sum() / max(down, 1)), 4),
                        touchdowns_per_s=round(float((r["touch"] * on)[:, w].sum() / window[w].sum()), 2),
                        mech_power_w=round(float(mean_on(r["power"])[w].mean()), 3), falls=int(falls[w].sum())))
    return dict(robot=robot.name, task=task["name"], model_hash=robot.model_hash, seconds=seconds,
                worlds_per_case=W, cases=out)


# ---------------------------------------------------------------------------------------------- skills
# Getting up and sitting down are judged by whether, and how fast, the robot gets there, not by tracking a command.
# A task's [evaluate] table lists the cases: where each starts, the goal input it gets, and what counts as success.
# The thresholds are Mico's skill controller's (mico/skills.py, Thresholds), in standing heights:
STANDING_UP = 0.93            # the base's up axis, z component: upright
STANDING_HEIGHT = 0.874       # base above this share of the standing height (Mico: 0.165 m of 0.189)
STILL_SPEED = 0.795           # horizontal base speed below this, heights/s (0.15 m/s)
POSE_HEIGHT = 0.159           # at a pose: base within this of the pose's height (0.03 m)
POSE_ERROR = 0.03             # ... and joints within this mean squared error, rad^2 (Mico: 0.6 summed over 20)
DOWN_UP, DOWN_HEIGHT = 0.5, 0.583   # down again: up axis below 0.5, or base below 0.11 m of 0.189
DOWN_FOR_S = 0.15


def evaluate_follow(robot: Robot, task: dict, policy: Policy, seconds: float | None = None, worlds_per: int | None = None,
                    seed: int = 100) -> dict:
    """Following a spot that leads the robot ([target]): the robot standing at home, the spot `start` heights dead
    ahead, then led along each of [evaluate_follow] `paths` (name -> [speed heights/s, turn rad/s, weave rad/s]: the
    spot's course turns at `turn` + `weave` * sin(2 pi t / 4 s)) for `seconds`, `worlds_per` worlds a path (nominal
    robot, no noise, no restarts). As in training the spot waits while the robot is more than the task's `far`
    heights behind. Per path: the mean and the largest gap to the spot after the first 2 s (heights), the share of
    the time the spot was in the camera's view (within half `fov_deg` of dead ahead), the mean bearing off dead
    ahead (deg), how far the spot got as a share of its unhindered path (under 1: it had to wait), falls; `followed`
    is the share of worlds that never fell, kept the spot in view at least 95 % of the time and ended within
    `keep` + `slack` heights of it; and the servo loads over the whole run, as every evaluation reports them."""
    cfg, tc = task.get("evaluate_follow", {}), task["target"]
    seconds = float(seconds or cfg.get("seconds", 12.0))
    per = int(worlds_per or cfg.get("worlds", 4))
    paths = cfg.get("paths", {"straight": [1.0, 0.0, 0.0], "left": [1.0, 0.3, 0.0], "right": [1.0, -0.3, 0.0],
                              "weave": [1.0, 0.0, 0.6]})
    names = list(paths)
    W = len(names) * per
    env = Env(robot, task, W, seed=seed, evaluate=True, auto_reset=False)
    h, b, dt = robot.home_height, robot.base_qpos, robot.dt
    qpos = np.tile(env.robot.settled_qpos, (W, 1))
    env.reset_to(qpos)
    speed, turn, weave = (np.repeat([float(paths[n][k]) for n in names], per) for k in range(3))
    spot = qpos[:, b:b + 2] + np.array([float(cfg.get("start", 2.5)) * h, 0.0])      # (home faces +x)
    course, went = np.zeros(W), np.zeros(W)
    env.set_target(spot)
    obs = env.observe()
    far, half = float(tc.get("far", 5.0)) * h, np.radians(0.5 * float(tc.get("fov_deg", 102.0)))
    gap, off, fallen, tq, qd = [], [], np.zeros(W, bool), [], []
    steps = int(round(seconds / dt))
    for k in range(steps):
        obs, _, term, _ = env.step(policy(obs))
        fallen |= np.asarray(term)
        base = np.asarray(env.sim.base_pos, float)[:, :2]
        q = np.asarray(env.sim.base_quat, float)
        yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        d = spot - base
        gap.append(np.linalg.norm(d, axis=1))
        off.append((np.arctan2(d[:, 1], d[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
        tq.append(np.asarray(env.torque).copy())
        qd.append(np.asarray(env.sim.joint_vel).copy())
        course = course + (turn + weave * np.sin(2 * np.pi * k * dt / 4.0)) * dt
        v = np.where(gap[-1] > far, 0.0, speed * h)
        spot = spot + (v * dt)[:, None] * np.stack([np.cos(course), np.sin(course)], 1)
        went += v * dt
        env.set_target(spot)
    env.close()
    gap, off, tq, qd = map(np.array, (gap, off, tq, qd))
    k0 = min(int(2.0 / dt), steps - 1)
    in_view = (np.abs(off) <= half).mean(0)
    limit = float(tc.get("keep", 1.0)) + float(cfg.get("slack", 1.5))
    ok = ~fallen & (in_view >= 0.95) & (gap[-1] < limit * h)
    rows, out = [], []
    for k, n in enumerate(names):
        w = slice(k * per, (k + 1) * per)
        out.append(dict(label=f"{n}: {paths[n][0]:g} h/s", path=n, speed_h=float(paths[n][0]), worlds=per,
                        followed=round(float(ok[w].mean()), 3), gap_h=round(float(gap[k0:, w].mean() / h), 2),
                        max_gap_h=round(float(gap[k0:, w].max() / h), 2), in_view=round(float(in_view[w].mean()), 3),
                        bearing_deg=round(float(np.degrees(np.abs(off[k0:, w]).mean())), 1),
                        path_share=round(float((went[w] / np.maximum(speed[w] * h * steps * dt, 1e-9)).mean()), 3),
                        end_gap_h=round(float(gap[-1, w].mean() / h), 2), falls=int(fallen[w].sum())))
        rows.append(dict(label=out[-1]["label"], command=[float(paths[n][0]) * h, 0.0, float(paths[n][1])],
                         tracking=out[-1]["followed"], falls=out[-1]["falls"], mech_power_w=None,
                         cost_of_transport=None))
    joints, worst, _ = _joint_rows(robot, tq, qd)
    return dict(robot=robot.name, task=task["name"], kind="follow", model_hash=robot.model_hash, seconds=seconds,
                worlds=W, worlds_per_command=per, mass_kg=round(robot.mass, 3), home_height_m=round(h, 4),
                keep_h=float(tc.get("keep", 1.0)), end_within_h=limit, cases=out,
                followed=round(float(ok.mean()), 3), in_view=round(float(in_view.mean()), 3),
                gap_h=round(float(gap[k0:].mean() / h), 2), commands=rows, falls=int(fallen.sum()),
                joints=joints, worst_joint=robot.joints[worst], worst_rms_over_rated=joints[worst]["rms_over_rated"])


def is_skill_task(task: dict) -> bool:
    return bool(task.get("evaluate", {}).get("case"))


def evaluate_task(robot: Robot, task: dict, policy: Policy, seconds: float | None = None, quick: bool = False) -> dict:
    """The evaluation that suits the task: a skill's cases (getting up), each terrain band (terrain), reaching and
    grasping (an [object]), following a motion ([style] without commands), or tracking fixed commands (walking).
    `quick`: the short version the trainer runs at every evaluation."""
    if is_skill_task(task):
        return evaluate_skill(robot, task, policy, seconds=seconds)
    if task.get("terrain") and task.get("evaluate_terrain") is not None:
        return evaluate_terrain(robot, task, policy, seconds=seconds, worlds=4 if quick else None)
    if task.get("item"):
        return evaluate_grasp(robot, task, policy, seconds=seconds, worlds_per=1 if quick else None)
    if task.get("object"):
        return evaluate_reach(robot, task, policy, seconds=seconds, worlds=16 if quick else None)
    if task.get("target"):
        return evaluate_follow(robot, task, policy, seconds=seconds, worlds_per=1 if quick else None)
    if task.get("style") and task.get("evaluate_style") is not None:
        return evaluate_style(robot, task, policy, seconds=seconds)
    return evaluate(robot, task, policy, seconds=seconds or (8.0 if quick else 10.0), worlds_per=8 if quick else 16)


def start_poses(robot: Robot, start: str, count: int, seed: int = 1000) -> np.ndarray:
    """`count` start poses (count, nq) for an evaluation, the same for every trainer: fallen poses from a held-out
    bank (made like the training bank, with another seed), else a named pose or home, heading forward."""
    from .starts import LYING, make_fallen, make_lying, pose_bank

    if start == "fallen":
        bank = pose_bank(robot, "fallen-eval", make_fallen, n=max(64, count), seed=seed)
        return bank[:count].copy()
    if start in LYING:                          # on its back or a side: a held-out bank too
        bank = pose_bank(robot, f"{start}-eval", make_lying, way=start, n=max(32, count), seed=seed)
        return bank[:count].copy()
    q = robot.settled_qpos.copy() if start == "home" else robot.poses[start].copy()
    q[robot.base_qpos:robot.base_qpos + 2] = 0.0
    return np.tile(q, (count, 1))


def skill_cases(robot: Robot, task: dict) -> list[dict]:
    """The task's evaluation cases, each with its start poses and goal index."""
    ev = task["evaluate"]
    goals = list(task.get("goals", {}).get("poses", []))
    out = []
    for case in ev["case"]:
        goal = case.get("goal")
        out.append(dict(label=case["label"], start=case["start"], success=case["success"],
                        goal=goals.index(goal) if goal is not None else None, goal_name=goal,
                        worlds=int(case.get("worlds", 8)),
                        qpos=start_poses(robot, case["start"], int(case.get("worlds", 8)), int(ev.get("seed", 1000)))))
    return out


def evaluate_skill(robot: Robot, task: dict, policy: Policy, seconds: float | None = None) -> dict:
    """Run each [evaluate] case from its start poses for `seconds` (no noise, no pushes, nominal robot, no resets) and
    report success, time to success, falls and servo load (summarize_skill)."""
    cases = skill_cases(robot, task)
    seconds = float(seconds or task["evaluate"].get("seconds", task.get("episode_s", 10.0)))
    B = sum(c["worlds"] for c in cases)
    env = Env(robot, task, B, seed=100, evaluate=True, auto_reset=False)
    qpos = np.concatenate([c["qpos"] for c in cases])
    goal = np.concatenate([np.full(c["worlds"], c["goal"] if c["goal"] is not None else 0) for c in cases])
    obs = env.reset_to(qpos, goal=goal)
    m = dict(up=[], height=[], speed=[], feet=[], pose_err=[], terminated=[], torque=[], qd=[], contact=[], slip=[],
             power=[])
    targets = _case_targets(robot, cases)
    for _ in range(int(round(seconds / robot.dt))):
        obs, _, term, _ = env.step(policy(obs))
        s = env.sim
        x, y = s.base_quat[:, 1], s.base_quat[:, 2]
        m["up"].append(1.0 - 2.0 * (x * x + y * y))
        m["height"].append(s.base_pos[:, 2].copy())
        m["speed"].append(np.linalg.norm(s.base_vel[:, :2], axis=1))
        m["feet"].append(env.contact.all(1))
        m["pose_err"].append(((s.joint_pos - targets) ** 2).mean(1))
        m["terminated"].append(term.copy())
        m["torque"].append(env.torque.copy())
        m["qd"].append(s.joint_vel.copy())
        m["contact"].append(env.contact.copy())
        m["slip"].append(np.linalg.norm(env.foot_vel[:, :, :2], axis=2) * env.contact)
        m["power"].append(np.abs(env.torque * s.joint_vel).sum(1))
    env.close()
    return summarize_skill(robot, task, cases, seconds, robot.dt, **m)


def _case_targets(robot: Robot, cases: list[dict]) -> np.ndarray:
    """Per world, the joint angles of the pose its case must reach (home for "standing")."""
    rows = []
    for c in cases:
        q = robot.home if c["success"] == "standing" else robot.poses[c["success"]][robot.qpos_adr]
        rows.append(np.tile(q, (c["worlds"], 1)))
    return np.concatenate(rows)


def _held(cond: np.ndarray, steps: int) -> np.ndarray:
    """(T, B) -> the first time index at which `cond` has held for `steps` steps in a row, per world (-1: never)."""
    T, B = cond.shape
    run = np.zeros(B, int)
    first = np.full(B, -1)
    for t in range(T):
        run = np.where(cond[t], run + 1, 0)
        hit = (run >= steps) & (first < 0)
        first[hit] = t
    return first


def summarize_skill(robot: Robot, task: dict, cases: list[dict], seconds: float, dt: float, up, height, speed, feet,
                    pose_err, terminated, torque, qd, contact, slip, power) -> dict:
    """The skill report, from per-step measurements over (time, world), worlds grouped by case in `cases` order, for
    any simulator that measured them the same way (Mico's own env does, in robots/mico/mico-mujoco/scripts/vet.py):
    up (the base's up axis, z component), height (base, m), speed (horizontal base speed, m/s), feet (every foot
    down), pose_err (mean squared joint error to the case's target pose, rad^2), terminated (the task's own end of
    an episode: a fall), torque and qd (servo torque N m and speed rad/s, robot.joints order), contact and slip (per
    foot), power (mechanical W). Success: the case's state held for hold_s; a fall: the task's termination (posture)
    or, once up, coming down again (getup: up axis under 0.5 or base under 0.58 heights for 0.15 s)."""
    ev = task.get("evaluate", {})
    hold = max(1, int(round(float(ev.get("hold_s", 0.4)) / dt)))
    falls_by = ev.get("falls", "termination")
    up, height, speed, feet = map(np.asarray, (up, height, speed, feet))
    pose_err, terminated = np.asarray(pose_err), np.asarray(terminated, bool)
    tq, qd, contact, slip, power = map(np.asarray, (torque, qd, contact, slip, power))
    h = robot.home_height

    rows, case_rows, start = [], [], 0
    total_falls = 0
    for c in cases:
        w = slice(start, start + c["worlds"])
        start += c["worlds"]
        still = speed[:, w] < STILL_SPEED * h
        if c["success"] == "standing":
            ok = (up[:, w] > STANDING_UP) & (height[:, w] > STANDING_HEIGHT * h) & feet[:, w] & still
            target_h = None
        else:
            target_h = float(robot.poses[c["success"]][robot.base_qpos + 2])
            ok = (np.abs(height[:, w] - target_h) < POSE_HEIGHT * h) & (pose_err[:, w] < POSE_ERROR) & still
        first = _held(ok, hold)
        reached = first >= 0
        time_s = (first[reached] + 1) * dt
        if falls_by == "relapse":
            down = (up[:, w] < DOWN_UP) | (height[:, w] < DOWN_HEIGHT * h)
            T = down.shape[0]
            after = np.arange(T)[:, None] > np.where(reached, first, T)[None, :]
            fell_at = _held(down & after, max(1, int(round(DOWN_FOR_S / dt))))
            falls = int((fell_at >= 0).sum())
        else:
            falls = int(terminated[:, w].any(0).sum())
        total_falls += falls
        watts = float(power[:, w].mean())
        case_rows.append(dict(label=c["label"], start=c["start"], goal=c.get("goal_name"), success=c["success"],
                              worlds=c["worlds"], success_rate=round(float(reached.mean()), 3),
                              time_to_success_s=round(float(time_s.mean()), 2) if reached.any() else None,
                              at_end=round(float(ok[-1].mean()), 3), falls=falls, mech_power_w=round(watts, 3),
                              # how far it got, success or not: the base's best and final height (standing
                              # heights) and final up axis, means over the worlds
                              best_height_h=round(float(height[:, w].max(0).mean() / h), 3),
                              end_height_h=round(float(height[-1, w].mean() / h), 3),
                              end_up=round(float(up[-1, w].mean()), 3)))
        rows.append(dict(label=c["label"], command=[0.0, 0.0, 0.0], tracking=case_rows[-1]["success_rate"], falls=falls,
                         mech_power_w=round(watts, 3), cost_of_transport=None))

    rated = np.where(np.isnan(robot.rated_nm), robot.stall_nm, robot.rated_nm)
    rms = np.sqrt((tq ** 2).mean((0, 1))) / rated
    joints = [dict(name=j, rms_over_rated=round(float(rms[k]), 3),
                   peak_over_stall=round(float(np.abs(tq[..., k]).max() / robot.stall_nm[k]), 3),
                   time_over_rated=round(float((np.abs(tq[..., k]) > rated[k]).mean()), 3),
                   peak_speed_over_noload=None if np.isnan(robot.noload_rad_s[k]) else
                   round(float(np.abs(qd[..., k]).max() / robot.noload_rad_s[k]), 3))
              for k, j in enumerate(robot.joints)]
    worst = int(rms.argmax())
    feet_rows = [dict(name=f, duty=round(float(contact[..., k].mean()), 3),
                      slip_mps=round(float(slip[..., k].sum() / max(1, contact[..., k].sum())), 4))
                 for k, f in enumerate(robot.feet)]
    n_worlds = sum(c["worlds"] for c in cases)
    return dict(robot=robot.name, task=task["name"], kind="skill", model_hash=robot.model_hash, seconds=seconds,
                worlds_per_command=max(c["worlds"] for c in cases), worlds=n_worlds, mass_kg=round(robot.mass, 3),
                home_height_m=round(h, 4), hold_s=hold * dt, falls_counted_as=falls_by, cases=case_rows,
                success_rate=round(float(np.mean([r["success_rate"] for r in case_rows])), 3),
                commands=rows, falls=total_falls, joints=joints, worst_joint=robot.joints[worst],
                worst_rms_over_rated=round(float(rms[worst]), 3),
                rated_nm={j: round(float(x), 4) for j, x in zip(robot.joints, rated)}, feet=feet_rows)


def render_video(robot: Robot, task: dict, policy: Policy, path: str | Path,
                 script: list[tuple[str, list[float], float]] | str | None = None,
                 size: tuple[int, int] = (640, 480)) -> Path:
    """Film one robot following a script of (label, command, seconds). Needs ffmpeg on the PATH."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found; install it to write videos")
    from PIL import Image, ImageDraw

    starts: dict[int, tuple] = {}   # script line -> (start qpos, goal) for lines that begin from a pose of their own
    if is_skill_task(task) and script in (None, "brief"):
        # getting up, sitting down: each evaluation case from its first start pose (lying on its back, ...)
        cases = skill_cases(robot, task)
        script = [(c["label"], [0.0, 0.0, 0.0], 3.0 if script == "brief" else 5.0) for c in cases]
        starts = {k: (c["qpos"][:1], c["goal"]) for k, c in enumerate(cases)}
    elif (task.get("style") or {}).get("move") and script in (None, "brief"):
        names = [m.get("name", f"move {k}") for k, m in enumerate(task["style"]["move"])]
        script = [(name, [0.0, 0.0, 0.0], 4.0 if script == "brief" else 6.0) for name in names]
    script = script or [(label, c, 2.0 if label == "stand" else 5.0) for label, c in standard_commands(task)]
    if script == "brief":       # a short clip for the training dashboard: one pass through the main moves
        script = [(label, c, 1.0 if label == "stand" else 3.0) for label, c in standard_commands(task)
                  if label in ("stand", "forward", "sideways", "turn")]
    env = Env(robot, task, 1, seed=7, evaluate=True, auto_reset=not starts)
    obs = env.reset()
    model = visual_model(env.robot)                 # the robot in the task's scene (terrain, an object), if any
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=size[1], width=size[0])
    view = FrontCamera(5.5 * robot.home_height + 0.25, -20)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.part")  # a clip appears under its name only once complete
    fps = round(1 / robot.dt / 2)                   # every other control step
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
                             "-vcodec", "libx264", "-crf", "23", "-f", "mp4", str(partial)], stdin=subprocess.PIPE)
    step = 0
    for line, (label, command, seconds) in enumerate(script):
        if line in starts:
            qpos, goal = starts[line]
            obs = env.reset_to(qpos, goal=goal)
        if env.moves is not None:
            env.set_move(next((k for k, n in enumerate(env.move_names) if n == label), 0))
        env.set_commands(command)
        for _ in range(int(seconds / robot.dt)):
            obs, _, _, _ = env.step(policy(obs))
            env.set_commands(command)
            step += 1
            if step % 2:
                continue
            mujoco.mj_setState(model, data, env.sim.state[0], STATE)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=view.aim(env.sim.base_pos[0], env.sim.base_quat[0], 2 * robot.dt))
            frame = Image.fromarray(renderer.render())
            speed = np.linalg.norm(env.lin_vel[0, :2])
            ImageDraw.Draw(frame).text((10, 8), f"{robot.name}   {label}   {speed * 100:4.1f} cm/s", fill=LABEL)
            proc.stdin.write(np.asarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed writing {path.name}")
    partial.replace(path)
    renderer.close()
    env.close()
    return path


def render_grid(robot: Robot, task: dict, policy: Policy, path: str | Path, noise_std: np.ndarray | None = None,
                rows: int = 3, cols: int = 3, seconds: float = 8.0, tile: tuple[int, int] = (212, 160)) -> Path:
    """Film several training worlds side by side, as training runs them.

    Each tile is its own world with its own random command, its own randomised copy
    of the robot, and (given ``noise_std``) the exploration noise training adds. This
    is the batch as the trainer sees it; the single-robot clip is the same policy with
    the noise off.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found; install it to write videos")
    from PIL import Image, ImageDraw

    n = rows * cols
    env = Env(robot, task, n, seed=11)
    obs = env.reset()
    env.steps[:] = 0                                # no time-limit resets in the middle of the clip
    rng = np.random.default_rng(5)
    model = visual_model(env.robot)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=tile[1], width=tile[0])
    views = [FrontCamera(5.0 * robot.home_height + 0.2, -26) for _ in range(n)]     # each tile follows its own robot

    size = (cols * tile[0] + cols % 2 * 0, rows * tile[1])
    size = (size[0] + size[0] % 2, size[1] + size[1] % 2)       # x264 wants even dimensions
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.part")  # a clip appears under its name only once complete
    fps = round(1 / robot.dt / 2)
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
                             "-vcodec", "libx264", "-crf", "25", "-f", "mp4", str(partial)], stdin=subprocess.PIPE)
    for step in range(int(seconds / robot.dt)):
        action = policy(obs)
        if noise_std is not None:
            action = action + rng.normal(0, 1, action.shape) * noise_std
        obs, _, _, _ = env.step(action)
        if step % 2:
            continue
        sheet = Image.new("RGB", size, (26, 26, 25))
        draw = ImageDraw.Draw(sheet)
        for w in range(n):
            mujoco.mj_setState(model, data, env.sim.state[w], STATE)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=views[w].aim(env.sim.base_pos[w], env.sim.base_quat[w], 2 * robot.dt))
            x, y = (w % cols) * tile[0], (w // cols) * tile[1]
            sheet.paste(Image.fromarray(renderer.render()), (x, y))
            c = env.command[w] / np.array([1.0, 1.0, 1.0])
            label = "stand" if not c.any() else f"fwd {c[0] * 100:+.0f}  side {c[1] * 100:+.0f} cm/s  turn {c[2]:+.1f}"
            draw.text((x + 5, y + 4), label, fill=LABEL)
        proc.stdin.write(np.asarray(sheet).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed writing {path.name}")
    partial.replace(path)
    renderer.close()
    env.close()
    return path
