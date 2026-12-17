"""Paired, hardware-free voltage tests through the phone's Robot._run loop.

Run from mico-mujoco. Pass --bundle with the deployed export, --baseline-runtime
with the preceding robot.py, and --logs with completed push-up recordings.
An empty --logs list runs full three-repetition sequences. See --help.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import copy
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from dataclasses import replace
import sys
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_hardware_policies as ev
from harambot_runtime import robot, shove, studio_control
from mico.servo import ERROR_GAIN, HD1910_M6, MAX_PWM
from mico.stability import oscillation, settled

DT = robot.PERIOD
# Effective resistance in ohms (whole harness, leg feed, arm/neck feed, individual lead).
# Sensitivity models, not measured wire or battery resistances.
SUPPLIES = {
    "fit": (0.12, 0.34, 0.06, 0.10),
    "light": (0.08, 0.10, 0.09, 0.04),
    "shared": (0.12, 0.19, 0.19, 0.04),
    "legs": (0.105, 0.32, 0.075, 0.065),
    "heavy": (0.14, 0.25, 0.25, 0.08),
}


class Supply:
    """PWM motor model with shared losses. Each branch carries its downstream supply currents."""

    def __init__(self, names, resting, resistances):
        common, leg, other, lead = resistances
        self.resting = resting  # includes the constant background load
        group = [
            (
                n.split("_")[0] + ("_arm" if "shoulder" in n or "elbow" in n else "_leg")
                if not n.startswith("neck")
                else "neck"
            )
            for n in names
        ]
        group = np.array(group)
        feed = np.array([leg if g.endswith("_leg") else other for g in group])
        self.loss = common + (group[:, None] == group) * feed + lead * np.eye(len(names))
        self.v = np.full(len(names), float(resting))
        self.voltages = []
        self.amps = []

    def drive(self, env, targets, q, dq):
        motor = HD1910_M6
        gain = env.cfg.servo_kp * env.servo_gain * ERROR_GAIN * motor["error_gain_ratio"]
        duty = np.clip((targets - q) * gain - env.cfg.servo_kd * dq, -MAX_PWM, MAX_PWM)
        a = duty * duty / motor["R"]
        b = duty * motor["kt"] * dq / motor["R"]
        v = self.v
        # Solve the coupled circuit each 2 ms. No credit for regeneration.
        for _ in range(6):
            current = np.maximum(0.0, a * v - b)
            v = self.resting - self.loss @ current
        self.v = v
        self.voltages.append(v)
        total = float(current.sum())
        self.amps.append(total)
        torque = motor["kt"] * (duty * v - motor["kt"] * dq) / motor["R"]
        return torque, total

    def after_step(self, env):
        pass


@lru_cache(None)
def handoff(bundle, log):
    """Warm the actor on the observed push-up, including the last tick that enters fours_up."""
    with np.load(log, allow_pickle=False) as data:
        state = data["state"]
        starts = np.flatnonzero((state[1:] == "fours_up") & (state[:-1] == "pushup")) + 1
        if not len(starts) or starts[0] + 1 >= len(state):
            raise ValueError(f"{log} needs a push-up followed by recorded recovery frames")
        k = int(starts[0])
        last = np.flatnonzero(state[:k] != "pushup")
        if not len(last):
            raise ValueError(f"{log} needs a complete push-up before recovery")
        first = int(last[-1]) + 1
        q, dq, u, g, gyro = (data[key] for key in ("q", "dq", "targets", "gravity", "gyro"))
        ctl = ev.Controller(*ev.bundle_at(bundle))
        ctl.start("pushup", u[first])
        for j in range(first + 1, k + 1):
            ctl.step(gyro[j], g[j], q[j], dq[j])
        if ctl.state != "fours_up":
            raise ValueError(f"Recovery handoff mismatch in {log}")
        return ctl, u[k], int(data["status"][k + 1, 0]), (q[k + 1], dq[k + 1], gyro[k + 1], g[k + 1])


def place(env, sample):
    """Fit the measured joints and torso to a horizontal floor. Translation and speed are estimated."""
    m, d = env.model, env.data
    q, dq, gyro, gravity = sample
    d.qpos[env.act_qpos] = q - env.zero_offset
    d.qvel[env.act_qvel] = dq
    d.qvel[3:6] = gyro
    z = -gravity / np.linalg.norm(gravity)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    mujoco.mju_mat2Quat(d.qpos[3:7], np.stack([x, np.cross(z, x), z]).ravel())
    d.qpos[:3] = d.qvel[:3] = 0.0
    mujoco.mj_forward(m, d)
    points = []
    for gid in [*env.foot_geoms, *env.hand_geoms]:
        rot = d.geom_xmat[gid].reshape(3, 3)
        point = d.geom_xpos[gid] - rot @ (np.sign(rot[2]) * m.geom_size[gid])
        jac = np.empty((3, m.nv))
        mujoco.mj_jac(m, d, jac, None, point, int(m.geom_bodyid[gid]))
        points.append((point[2], jac @ d.qvel))
    height = min(z for z, _ in points)
    d.qpos[2] = -height
    d.qvel[:3] = -np.mean([speed for z, speed in points if z - height < 0.004], axis=0)
    mujoco.mj_forward(m, d)


class EndTrial(Exception):
    pass


class SimulatedDevices:
    """Buffer each write until the virtual clock advances. Status reads see the preceding interval."""

    def __init__(self, env, cfg, start_id, sample, weight):
        self.env = env
        joints = cfg["joints"]
        self.ids = [j["id"] for j in joints]
        self.index = {sid: i for i, sid in enumerate(self.ids)}
        shift = self.index[start_id]
        self.ids = self.ids[shift:] + self.ids[:shift]
        self.lo, self.hi = (np.array([j[key] for j in joints]) for key in ("lo", "hi"))
        self.active_joint_indices = np.arange(len(joints))
        self.scale = cfg["servo"]["ticks_per_rad"]
        self.sample = sample
        self.voltage = env.plant.v.copy()
        self.weight = weight
        self.tick = 0
        self.contact = False
        self.speeds = []
        self.reps = []
        self.entry = None
        self.previous = self.angles()
        self.start = 0 if sample else None
        self.up = None
        self.stop_id = None
        self.finished = False

    def quantize(self, x):
        return np.rint(x * self.scale) / self.scale

    def angles(self):
        return self.quantize(self.env.data.qpos[self.env.act_qpos] + self.env.zero_offset)

    def read(self):
        if self.finished:
            raise EndTrial()
        if self.tick == 0 and self.sample:
            self.previous = self.sample[0]
            return self.sample[:2]
        q = self.angles()
        dq = (q - self.previous) / DT
        self.previous = q
        return q, dq

    def imu(self):
        if self.tick == 0 and self.sample:
            return self.sample[2:]
        a = self.env.gyro_adr
        return self.env.data.sensordata[a : a + 3].copy(), -self.env._base_rotation()[2].copy()

    def read_reg(self, sid, reg, size, **kwargs):
        assert reg == 62 and size == 4
        self.stop_id = sid
        return bytes([round(10 * self.voltage[self.index[sid]]), 30, 0, 0])

    def write(self, targets):
        self.cmd = self.quantize(np.clip(targets, self.lo, self.hi))

    def monotonic(self):
        return self.tick * (DT + 1e-10)  # make four complete periods unambiguously >= 80 ms

    def sleep(self, seconds):
        env = self.env
        for sub in range(env.n_substeps):
            if sub == env.delay_substeps:
                env.targets = self.cmd
                env._set_ctrl()
            env._physics_step()
        if env.delay_substeps == env.n_substeps:
            env.targets = self.cmd
            env._set_ctrl()
        # Unknown response of the servo voltage register. This observation model applies
        # only to simulations, equally to both runtimes. Neither guard filters its input.
        interval = np.mean(env.plant.voltages[-env.n_substeps :], axis=0)
        self.voltage += self.weight * (interval - self.voltage)
        state = self.robot.ctl.state
        if self.start is None and state == "fours_up":
            self.start = self.tick + 1  # final push-up target already sent
        if self.start is not None and state == "stand" and self.up is None:
            self.up = self.tick
        feet, body, _, head = env._contacts(hands=True)
        self.speeds.append(np.linalg.norm(env.data.qvel[:2]))
        if state == "pushup_down" and self.entry is None:
            self.entry = self.tick
        if self.tick and self.robot.log["state"][-2] == "pushup":
            self.reps.append((env.data.qpos[2], bool(feet.all())))
        self.contact |= head or body
        self.tick += 1
        self.finished = self.contact or self.tick >= 1100 or (self.up is not None and self.tick >= self.up + 125)


class Session(studio_control.ControlSession):
    def __init__(self, devices, joints):
        super().__init__(-1, io.StringIO())
        self.devices = devices
        self.stand_pose = studio_control.StandPose(joints, devices.active_joint_indices)
        self.stand_pose.CROUCH = shove.STAND_CROUCH
        self.stand_pose.BRACE_RATE = shove.BRACE_RATE
        self.push_walk = shove.PushWalk(DT)
        self.released = False

    def guard(self):
        # The in-process simulated operator stays connected for the entire trial.
        if self.devices.sample is None and self.devices.tick == 75:
            self.policy = "pushup"

    def release(self, runtime, message):
        self.released = True


@lru_cache(None)
def world(floor):
    if floor == "soft":
        return ev.MicoWalkEnv(config=replace(ev.environment("fitted").cfg, terrain="soft"))
    return ev.environment(floor)


def run(runtime, bundle, log, seed, floor, volts, loss, phase, weight=1.0):
    cfg, files = ev.bundle_at(bundle)
    env = world(floor)
    env.reset(seed=seed)
    assert cfg["body_model_hash"] == env.model_id and env.dt == DT
    names = [j["name"] for j in cfg["joints"]]
    assert names == ev.ACT_JOINTS
    env.plant = supply = Supply(names, volts, SUPPLIES[loss])
    if log:
        ctl, initial, sid, sample = handoff(bundle, log)
        place(env, sample)
    else:
        initial = np.array([j["default"] for j in cfg["joints"]])
        sid, sample = cfg["joints"][0]["id"], None
    ids = [j["id"] for j in cfg["joints"]]
    sid = ids[(ids.index(sid) + phase) % len(ids)]
    bus = SimulatedDevices(env, cfg, sid, sample, weight)
    env.targets = bus.quantize(np.clip(initial, bus.lo, bus.hi))
    env._set_ctrl()
    remote = Session(bus, cfg["joints"])
    imu = type("IMU", (), {"read": bus.imu})()
    error = None
    with patch.object(runtime, "time", bus), patch.object(runtime, "load", return_value=(cfg, files)):
        worker = bus.robot = runtime.Robot(bundle, "simulated", devices=(bus, imu))
        worker.no_getup = True
        worker.root = None
        worker.ramp_to = lambda *_: None
        worker.save_log = lambda: None
        if log:
            worker.ctl = copy.deepcopy(ctl)
            worker.ctl.start = lambda *_: None
            worker.start_pose = lambda _: initial.copy()
        with redirect_stdout(io.StringIO()):
            try:
                worker._run("stand", controls=remote)
            except EndTrial:
                pass
            except RuntimeError as err:
                if "supply" in str(err):
                    error = "undervoltage"
                elif "the robot is down" in str(err):
                    error = "fallback"
                elif "lags its target" in str(err):
                    error = "lag"
                else:
                    raise
    assert remote.released
    if bus.contact:
        error = "contact"
    depth = support = None
    if not log and error is None:
        motion = worker.ctl.tasks["pushup"]
        cycle = round(motion.ref_cycle_duration / DT)
        reps = np.asarray(bus.reps[motion.ref_intro_steps : motion.ref_intro_steps + 3 * cycle])
        if len(reps) == 3 * cycle:
            reps = reps.reshape(3, cycle, 2)
            depth = float(np.min(np.ptp(reps[:, :, 0], axis=1)))
            support = float(np.min(np.mean(reps[:, :, 1], axis=1)))
        if depth is None or depth < 0.018 or support < 0.75:
            error = "incomplete_reps"
    rec = worker.log
    vs = np.array(rec["status"])[:, 1]
    states = np.array(rec["state"])
    start = bus.start
    before = start is None or start >= len(vs)
    m = 0 if start is None else start
    end = bus.up or len(states)
    n = round(2.0 / DT)
    ok = bool(
        error is None
        and bus.up is not None
        and len(states) >= n
        and (states[-n:] == "stand").all()
        and settled(np.mean(np.abs(rec["dq"]), axis=1), np.linalg.norm(rec["gyro"], axis=1), bus.speeds)
        and np.all(-np.asarray(rec["gravity"])[-n:, 2] > 0.93)
        and env._contacts()[0].all()
    )
    q = np.array(rec["q"])[m:end] if not before else []
    targets = np.array(rec["targets"])[m:end] if not before else []
    prefix = np.asarray(rec["targets"])[: bus.entry if bus.entry is not None else m]
    descent = np.flatnonzero(states == "pushup_down")
    descent_current = np.array(supply.amps).reshape(-1, env.n_substeps)[descent] if len(descent) else None
    current = np.asarray(supply.amps)[m * env.n_substeps : end * env.n_substeps] if not before else np.array([])
    budgets = np.array(rec.get("recovery_budget_a", np.zeros(len(states))))
    limited = np.asarray(rec["current"])[m:end] if not before else []
    window = supply.amps[m * env.n_substeps : (m + round(0.8 / DT)) * env.n_substeps] if not before else []
    # Record the observed dip separately from the contact/voltage stop and the final balance.
    return dict(
        ok=ok,
        reason=error or ("stand" if ok else "unsettled"),
        before=before,
        min_rep_depth_m=depth,
        min_rep_support=support,
        entry_tick=bus.entry,
        recovery_tick=start,
        opening_peak_a=round(float(max(window)), 3) if window else None,
        end_pitch=(
            round(float(np.degrees(np.arctan2(-rec["gravity"][-1][1], -rec["gravity"][-1][2]))), 2)
            if len(states)
            else None
        ),
        steps=int(len(states)),
        rise_s=None if bus.up is None else round((end - m) * DT, 3),
        min_v=None if before else float(min(vs[m:])),
        sequence_min_v=float(min(vs)),
        cutoff_s=round((len(vs) - m) * DT, 3) if not before and error == "undervoltage" else None,
        cutoff_id=bus.stop_id if error == "undervoltage" else None,
        descent_peak_a=round(float(descent_current.max()), 3) if descent_current is not None else None,
        descent_s=round(len(descent) * DT, 3),
        peak_a=round(float(env.peak_a), 3),
        initial_voltage=round(float(vs[m]), 1) if not before else None,
        min_terminal_v=(
            round(float(np.min(supply.voltages[m * env.n_substeps :])), 3)
            if not before and len(supply.voltages) > m * env.n_substeps
            else None
        ),
        recovery_peak_a=round(float(current.max()), 3) if current.size else None,
        peak80_a=(
            round(float(max(np.convolve(current, np.full(40, 1 / 40), "valid"))), 3) if len(current) >= 40 else None
        ),
        budget_steps=int(np.count_nonzero(budgets)),
        limited=int(np.sum(limited[:, 1] < limited[:, 0])) if len(limited) else 0,
        joint_jitter=bool(len(q) > 5 and oscillation(q, names)["failed"]),
        command_jitter=bool(len(targets) > 5 and oscillation(targets, names, threshold_deg=2.0)["failed"]),
        prefix=hashlib.sha256(prefix.tobytes()).hexdigest(),
        targets=hashlib.sha256(np.asarray(rec["targets"]).tobytes()).hexdigest(),
    )


def pair(job):
    path, bundle, log, seed, floor, volts, loss, phase, weight, recovery_only = job
    old = run(ev.runtime_at(path), bundle, log, seed, floor, volts, loss, phase, weight)
    new = run(robot, bundle, log, seed, floor, volts, loss, phase, weight)
    assert old["prefix"] == new["prefix"], "Motion changed before push-ups"
    result = dict(
        log=log.name if log else None,
        seed=seed,
        floor=floor,
        voltage=volts,
        loss=loss,
        phase=phase,
        weight=weight,
        baseline=old,
        candidate=new,
    )
    if recovery_only:
        single = run(ev.runtime_at(recovery_only), bundle, log, seed, floor, volts, loss, phase, weight)
        assert old["prefix"] == single["prefix"]
        result["recovery_only"] = single
    return result


if __name__ == "__main__":
    from itertools import product

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-runtime", type=Path, required=True)
    parser.add_argument(
        "--recovery-only-runtime", type=Path, help="Optional intermediate controller to isolate descent"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--logs", type=Path, nargs="*")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--offset", type=int, default=71200)
    parser.add_argument("--floors", choices=(*ev.FLOOR_PROFILES, "soft"), nargs="+", default=["fitted"])
    parser.add_argument("--volts", type=float, nargs="+", default=[7.2, 7.7])
    parser.add_argument("--loss", choices=SUPPLIES, nargs="+", default=["shared"])
    parser.add_argument(
        "--weight", type=float, default=1.0, help="Fraction of new interval in simulated voltage report"
    )
    parser.add_argument("--rotate", action="store_true", help="Vary which servo is read first")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.logs and "rough" in args.floors:
        parser.error("Use a horizontal surface for recorded handoffs")
    if any(not robot.V_MIN <= v <= 8.4 for v in args.volts):
        parser.error("Resting voltage should be between 6.6 and 8.4 V")
    if not 0 < args.weight <= 1 or args.seeds < 1 or args.workers < 1 or args.offset < 0:
        parser.error("Use a report weight in (0,1] and positive seed and worker counts")
    jobs = [
        (
            str(args.baseline_runtime.resolve()),
            args.bundle.resolve(),
            log,
            seed,
            f,
            v,
            loss,
            seed % 19 if args.rotate else 0,
            args.weight,
            args.recovery_only_runtime,
        )
        for log, seed, f, v, loss in product(
            args.logs or [None], range(args.offset, args.offset + args.seeds), args.floors, args.volts, args.loss
        )
    ]
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("x") as out:
        for i, row in enumerate(pool.map(pair, jobs), 1):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            if i % 20 == 0 or i == len(jobs):
                print(i, len(jobs), flush=True)
