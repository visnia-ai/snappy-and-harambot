"""Balance range on the robot: standing in the fixed stand pose (no policy), both ankles are tilted together in
0.5 deg steps from the keyboard to find where the robot starts to tip backwards and where forwards. The middle of
the two, against the simulator's (mico-mujoco/scripts/sysid_balance_sim.py), is the error common to both legs,
measured on the edges of the feet instead of by eye.

On the Pi, from ~/harambot/hardware, Studio's Hardware tab closed:

    ../.venv/bin/python sysid_balance.py

Keys:  1 / 2   both ankles - / + 0.5 deg (+ leans the robot forward)
       b       it tips BACK at this angle: recorded          f   it tips FORWARD at this angle: recorded
       Return  done: torque off at once, so hold the robot first       x or Ctrl-C  the same, nothing more recorded

What you do: hold the robot upright, feet flat, and start. The joints move to the stand pose in your hands (3 s).
Let go but keep your hands close. Step one way until it starts to go over, catch it, press b or f, step back two
or three presses so it stands again, then find the other side. Repeat each side two or three times.

Stops with torque off: as sysid_stand.py, but the torso may lean 35 deg. The log (sysid_supine.py's format) is
~/harambot_logs/sysid_balance_<time>.*; the result is ~/harambot_logs/balance_<time>.json."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sysid_protocol as proto  # noqa: E402
from sysid_supine import PERIOD, Loop, Recorder, Stop, torque_off  # noqa: E402
from sysid_stand import START_RAMP_S, UPRIGHT, precheck  # noqa: E402

STEP, OFFSET_MAX, TIMEOUT_S, TURN_MAX = np.radians(0.5), np.radians(30.0), 900.0, np.radians(35.0)
SIGNS = {"left_ankle": 1.0, "right_ankle": -1.0}  # as experiment B's "ankle +": the robot leans forward


class BalanceKeys:
    def __init__(self, kb):
        self.kb, self.offset, self.done, self.changed, self.active = kb, 0.0, False, True, False
        self.back, self.forward = [], []

    def key(self):
        k = self.kb.key() if self.kb is not None else None
        if not self.active and k not in ("x", "\x1b", "\x03"):
            return None
        if k in ("1", "2"):
            self.offset = float(np.clip(self.offset + (STEP if k == "2" else -STEP), -OFFSET_MAX, OFFSET_MAX))
            self.changed = True
        elif k in ("b", "f"):
            (self.back if k == "b" else self.forward).append(round(float(np.degrees(self.offset)), 2))
            self.changed = True
        elif k in ("\n", "\r"):
            self.done = True
        else:
            return k if k in ("x", "\x1b", "\x03") else None
        return None


def experiment(servos, imu, recorder, joint_ids, pose, keyboard=None, say=print, timeout=TIMEOUT_S, **loop_kw) -> dict:
    keys = BalanceKeys(keyboard)
    loop = Loop(servos, imu, recorder, joint_ids, keys, turn_max=TURN_MAX, **loop_kw)
    idx = np.array([proto.JOINTS.index(j) for j in SIGNS])
    sign = np.array(list(SIGNS.values()))
    q0 = servos.angles()
    why = "done"
    try:
        servos.write(q0)
        servos.torque(True)
        for tg in proto.ramp(q0, pose, START_RAMP_S):
            loop.step(tg, phase=1)
        loop.reference = loop.gravity.copy()
        keys.active = True
        say("\nstand pose reached: let go, hands close.   1/2: ankles -/+   b: tips back   f: tips forward   Return: torque off")
        for k in range(int(timeout / loop.period)):
            if keys.done:
                break
            if keys.changed or k % 25 == 0:
                keys.changed = False
                fwd, _ = proto.lean(loop.gravity)
                say(f"\r  ankles {np.degrees(keys.offset):+5.1f} deg   lean {fwd:+5.1f} deg forward   back at {keys.back}   "
                    f"forward at {keys.forward}      ", end="")
            target = pose.copy()
            target[idx] += sign * keys.offset
            loop.step(target, phase=3)
        else:
            why = f"no Return within {timeout / 60:.0f} min"
        torque_off(servos, why)
    except KeyboardInterrupt:
        torque_off(servos, "stopped by the user")
    except BaseException as e:
        torque_off(servos, f"{type(e).__name__}: {e}")
        if not isinstance(e, Stop):
            raise
    return dict(back_deg=keys.back, forward_deg=keys.forward)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, default=HERE.parent / "out_robot")
    p.add_argument("--port", default="/dev/serial0")
    a = p.parse_args()

    from harambot_runtime.imu import IMU
    from harambot_runtime.robot import Keyboard, _performance_governor, _stop_on_termination
    from harambot_runtime.servos import Servos

    robot = json.loads((a.root / "robot.json").read_text())
    if [j["name"] for j in robot["joints"]] != proto.JOINTS:
        raise SystemExit("robot.json's joints are not in the protocol's order")
    joint_ids = [j["id"] for j in robot["joints"]]
    pose = np.array([j["default"] for j in robot["joints"]], dtype=float)
    servos = Servos(robot, a.port)
    imu = IMU(robot, quiet=servos.quiet)
    folder = Path.home() / "harambot_logs"
    folder.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    try:
        q0, gravity = precheck(servos, imu)
        if -gravity[2] < UPRIGHT:
            raise SystemExit("not starting: hold the robot upright first (its torso is more than 25 deg from vertical)")
        recorder = Recorder(folder / f"sysid_balance_{stamp}.bin",
                            dict(experiment="balance", joints=proto.JOINTS, ids=joint_ids, pose=pose.tolist(), period=PERIOD,
                                 raw_reg=56, ankle_signs=SIGNS, started=time.strftime("%Y-%m-%d %H:%M:%S"), q_start=q0.tolist()))
        print("The joints move to the stand pose in 5 s: keep holding the robot upright, feet on the floor.", flush=True)
        for s in range(5, 0, -1):
            print(f"\r  {s} ", end="", flush=True)
            time.sleep(1.0)
        print("\r  go", flush=True)
        result = dict(back_deg=[], forward_deg=[])
        try:
            with _stop_on_termination(), _performance_governor(), Keyboard() as kb:
                result = experiment(servos, imu, recorder, joint_ids, pose, kb,
                                    say=lambda s, end="\n": print(s, end=end, flush=True))
        finally:
            recorder.close()
            out = folder / f"balance_{stamp}.json"
            out.write_text(json.dumps(dict(time=stamp, **result), indent=1))
            print(f"\nbalance range (ankle offset, deg): tips back at {result['back_deg']}, forward at {result['forward_deg']}"
                  f"   saved {out}")
    finally:
        try:
            servos.torque_off_each()
        finally:
            servos.close()
            imu.close()


if __name__ == "__main__":
    main()
