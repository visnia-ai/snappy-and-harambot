"""Trim leg joints by eye: the robot lies on its back with both legs straight up (soles to the ceiling) and you
nudge each joint in 0.5 deg steps: the knees until thigh and shin are in one straight line, then the ankles until
each sole is square to that line.

On the Pi, from ~/harambot/hardware, Studio's Hardware tab closed:

    ../.venv/bin/python sysid_trim.py                                   # both ankles and both knees
    ../.venv/bin/python sysid_trim.py --start 0 -6.5 0 0                # from earlier trims, in --joints order
    ../.venv/bin/python sysid_trim.py --joints left_hip_pitch right_hip_pitch

Keys (- / + 0.5 deg), for the default joints:
       1 / 2   left ankle        9 / 0   right ankle
       q / w   left knee         o / p   right knee
       (a fifth and sixth joint: a / s and k / l)
       Return  done: the limbs are laid down, torque off, the trims printed and saved
       x or Ctrl-C  torque off at once (the trims so far are still printed)

Nothing is written to the servos' offsets or to calibration.json: the result is ~/harambot_logs/trim_<time>.json
(and the usual step log). A trim of +2 deg means the joint looks right when it is told +2 deg, so its zero is
2 deg off. Stops as sysid_symmetry.py; also after 10 min."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sysid_protocol as proto  # noqa: E402
from sysid_supine import PERIOD, RECORD, START_RAMP_S, Loop, Recorder, Stop, precheck, torque_off  # noqa: E402

STEP, TRIM_MAX, TIMEOUT_S, TURN_MAX = np.radians(0.5), np.radians(40.0), 900.0, np.radians(60.0)
KEY_PAIRS = ["12", "90", "qw", "op", "as", "kl"]  # (-, +) per joint, in --joints order
NUDGE = {k: (i, s) for i, pair in enumerate(KEY_PAIRS) for k, s in zip(pair, (-1, +1))}
DEFAULT_JOINTS = ["left_ankle", "right_ankle", "left_knee", "right_knee"]


class TrimKeys:
    """The keyboard: nudges and Return are taken here; x and Ctrl-C go on to the loop's stop."""

    def __init__(self, kb, n=2):
        self.kb, self.trim, self.done, self.changed, self.active = kb, np.zeros(n), False, False, False

    def key(self):
        k = self.kb.key() if self.kb is not None else None
        if not self.active and k not in ("x", "\x1b", "\x03"):
            return None  # nothing counts until the legs are up
        if k in NUDGE and NUDGE[k][0] < len(self.trim):
            i, s = NUDGE[k]
            self.trim[i] = np.clip(self.trim[i] + s * STEP, -TRIM_MAX, TRIM_MAX)
            self.changed = True
            return None
        if k in ("\n", "\r"):
            self.done = True
            return None
        return k if k in ("x", "\x1b", "\x03") else None


def experiment(servos, imu, recorder, joint_ids, joints, keyboard=None, say=print, timeout=TIMEOUT_S, start=None,
               **loop_kw):
    """Returns the trims [rad] of the joints."""
    keys = TrimKeys(keyboard, len(joints))
    keys.trim[:] = np.clip(np.zeros(len(joints)) if start is None else start, -TRIM_MAX, TRIM_MAX)
    first = proto.symmetry_pose(0)
    first[[proto.JOINTS.index(j) for j in joints]] += keys.trim  # the legs come up already trimmed
    loop = Loop(servos, imu, recorder, joint_ids, keys, turn_max=TURN_MAX, **loop_kw)
    idx = [proto.JOINTS.index(j) for j in joints]
    q0 = servos.angles()
    neck = [i for i, j in enumerate(proto.JOINTS) if j.startswith("neck")]

    def fixed(tg):
        tg = np.array(tg, dtype=float)
        tg[..., neck] = q0[neck]
        return tg

    rest, pose, first = fixed(proto.REST), fixed(proto.symmetry_pose(0)), fixed(first)  # legs straight up
    try:
        servos.write(q0)
        servos.torque(True)
        for tg in proto.ramp(q0, rest, START_RAMP_S):
            loop.step(tg, phase=1)
        loop.reference = loop.gravity.copy()
        for tg in proto.ramp(rest, first, proto.SYMMETRY_MOVE_S):
            loop.step(tg, phase=1)
        keys.active = True
        say("\n" + "    ".join(f"{pair[0]}/{pair[1]}: {j}" for pair, j in zip(KEY_PAIRS, joints)) + "    Return: done    x: torque off")
        target = pose.copy()
        for k in range(int(timeout / loop.period)):
            if keys.done:
                break
            if keys.changed or k == 0:
                keys.changed = False
                say("\r  " + "   ".join(f"{j} {np.degrees(t):+5.1f}" for j, t in zip(joints, keys.trim)) + "  deg   ", end="")
            target = pose.copy()
            target[idx] += keys.trim
            loop.step(target, phase=3)
        else:
            say(f"\nno Return within {timeout / 60:.0f} min")
        for tg in proto.ramp(target, rest, proto.SYMMETRY_MOVE_S):
            loop.step(tg, phase=1)
        torque_off(servos, "done")
    except KeyboardInterrupt:
        torque_off(servos, "stopped by the user")
    except BaseException as e:
        torque_off(servos, f"{type(e).__name__}: {e}")
        if not isinstance(e, Stop):
            raise
    return keys.trim.copy()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, default=HERE.parent / "out_robot")
    p.add_argument("--port", default="/dev/serial0")
    p.add_argument("--joints", nargs="+", default=DEFAULT_JOINTS, choices=proto.JOINTS[:10], metavar="JOINT",
                   help="up to 6 leg joints (default: both ankles, both knees)")
    p.add_argument("--start", nargs="+", type=float, default=None, metavar="DEG", help="trims to start from, per joint")
    a = p.parse_args()
    if len(a.joints) > len(KEY_PAIRS) or (a.start is not None and len(a.start) != len(a.joints)):
        raise SystemExit("give at most 6 joints, and one --start value per joint")

    from harambot_runtime.imu import IMU
    from harambot_runtime.robot import Keyboard, _performance_governor, _stop_on_termination
    from harambot_runtime.servos import Servos

    robot = json.loads((a.root / "robot.json").read_text())
    if [j["name"] for j in robot["joints"]] != proto.JOINTS:
        raise SystemExit("robot.json's joints are not in the protocol's order")
    joint_ids = [j["id"] for j in robot["joints"]]
    servos = Servos(robot, a.port)
    imu = IMU(robot, quiet=servos.quiet)
    folder = Path.home() / "harambot_logs"
    folder.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = folder / f"sysid_trim_{stamp}.bin"
    try:
        q0, gravity = precheck(servos, imu, joint_ids)
        recorder = Recorder(path, dict(experiment="trim", joints=proto.JOINTS, ids=joint_ids, trimmed=a.joints, period=PERIOD,
                                       raw_reg=56, started=time.strftime("%Y-%m-%d %H:%M:%S"), q_start=q0.tolist()))
        print("Both legs go straight up in 5 s: hands off. x or Ctrl-C: torque off.", flush=True)
        for s in range(5, 0, -1):
            print(f"\r  {s} ", end="", flush=True)
            time.sleep(1.0)
        print("\r  go", flush=True)
        trim = np.zeros(len(a.joints))
        try:
            with _stop_on_termination(), _performance_governor(), Keyboard() as kb:
                trim = experiment(servos, imu, recorder, joint_ids, a.joints, kb, start=None if a.start is None else np.radians(a.start),
                                  say=lambda s, end="\n": print(s, end=end, flush=True))
        finally:
            recorder.close()
            result = {j: round(float(np.degrees(t)), 2) for j, t in zip(a.joints, trim)}
            (folder / f"trim_{stamp}.json").write_text(json.dumps(dict(time=stamp, trim_deg=result, pose="legs straight up"), indent=1))
            print(f"\ntrims (deg): {result}   saved {folder / f'trim_{stamp}.json'}")
    finally:
        try:
            servos.torque_off_each()
        finally:
            servos.close()
            imu.close()


if __name__ == "__main__":
    main()
