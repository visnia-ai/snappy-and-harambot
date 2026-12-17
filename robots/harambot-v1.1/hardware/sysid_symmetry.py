"""Symmetry check on the robot: on its back, both legs and then both arms raised into the same mirrored pose and
held, for a look or a photo from the side (sysid_protocol.py, SYMMETRY_POSES). A horn fitted one tooth off
(14.4 deg) shows as one foot, shin or forearm at a different angle from the other. About 2 min.

On the Pi, from ~/harambot/hardware, Studio's Hardware tab closed:

    ../.venv/bin/python sysid_symmetry.py            # x or Ctrl-C: torque off; space: next pose now
    ../.venv/bin/python sysid_symmetry.py --hold 60  # every pose held 60 s

Lay the robot on its back with no limb under the body and start; nothing needs holding. The body rocks on its
rounded back as the legs go up: that is expected. Each pose is held for its time, then the limbs are laid down
and torque goes off. The log (sysid_supine.py's format, `segment` = the pose) is ~/harambot_logs/sysid_symmetry_*.

Stops with torque off: as sysid_supine.py (the body may turn 60 deg here)."""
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

TURN_MAX = np.radians(60.0)


class Skippable:
    """The keyboard, with space taken as "next pose" instead of a mark."""

    def __init__(self, kb):
        self.kb, self.skip = kb, False

    def key(self):
        k = self.kb.key() if self.kb is not None else None
        if k == " ":
            self.skip = True
            return None
        return k


def experiment(servos, imu, recorder, joint_ids, hold=None, keyboard=None, say=print, first=0, **loop_kw) -> Loop:
    keys = Skippable(keyboard)
    loop = Loop(servos, imu, recorder, joint_ids, keys, turn_max=TURN_MAX, **loop_kw)
    q0 = servos.angles()
    neck = [i for i, j in enumerate(proto.JOINTS) if j.startswith("neck")]

    def fixed(tg):  # the head lies on the table: the neck stays where it was found
        tg = np.array(tg, dtype=float)
        tg[..., neck] = q0[neck]
        return tg

    rest = fixed(proto.REST)
    try:
        servos.write(q0)
        servos.torque(True)
        for tg in proto.ramp(q0, rest, START_RAMP_S):
            loop.step(tg, phase=1)
        loop.reference = loop.gravity.copy()
        at = rest
        for i, (label, _, seconds) in enumerate(proto.SYMMETRY_POSES):
            if i < first:
                continue
            pose = fixed(proto.symmetry_pose(i))
            for tg in proto.ramp(at, pose, proto.SYMMETRY_MOVE_S):
                loop.step(tg, segment=i, phase=1)
            seconds = hold or seconds
            say(f"\n{label}: held {seconds:.0f} s. Look from the side, then from the feet end (space: next)")
            keys.skip = False
            for k in range(int(seconds / loop.period)):
                if keys.skip:
                    break
                if k % 50 == 0:
                    say(f"\r  {seconds - k * loop.period:3.0f} s ", end="")
                loop.step(pose, segment=i, phase=3)
            at = pose
        for tg in proto.ramp(at, rest, proto.SYMMETRY_MOVE_S):
            loop.step(tg, phase=1)
        torque_off(servos, "done")
    except KeyboardInterrupt:
        torque_off(servos, "stopped by the user")
        raise
    except BaseException as e:
        torque_off(servos, f"{type(e).__name__}: {e}")
        raise
    return loop


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, default=HERE.parent / "out_robot")
    p.add_argument("--port", default="/dev/serial0")
    p.add_argument("--hold", type=float, default=None, help="seconds every pose is held (default: 25 legs, 20 arms)")
    p.add_argument("--first", type=int, default=1, help="start at this pose, 1-4 (default 1)")
    a = p.parse_args()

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
    path = folder / time.strftime("sysid_symmetry_%Y%m%d_%H%M%S.bin")
    try:
        q0, gravity = precheck(servos, imu, joint_ids)
        header = dict(experiment="symmetry", joints=proto.JOINTS, ids=joint_ids, poses=[p_[0] for p_ in proto.SYMMETRY_POSES],
                      targets=[proto.symmetry_pose(i).tolist() for i in range(len(proto.SYMMETRY_POSES))],
                      signs=[j.get("sign", robot["servo"]["sign"]) for j in robot["joints"]], period=PERIOD, raw_reg=56,
                      started=time.strftime("%Y-%m-%d %H:%M:%S"), q_start=q0.tolist(), gravity_start=gravity.tolist())
        calibration = HERE / "calibration.json"
        if calibration.exists():
            header["calibration"] = json.loads(calibration.read_text())
        recorder = Recorder(path, header)
        print("The limbs move in 5 s: hands off. x or Ctrl-C: torque off. Space: next pose.", flush=True)
        for s in range(5, 0, -1):
            print(f"\r  {s} ", end="", flush=True)
            time.sleep(1.0)
        print("\r  go", flush=True)
        try:
            with _stop_on_termination(), _performance_governor(), Keyboard() as kb:
                experiment(servos, imu, recorder, joint_ids, a.hold, kb, first=a.first - 1,
                           say=lambda s, end="\n": print(s, end=end, flush=True))
        except (KeyboardInterrupt, Stop):
            pass
        finally:
            out = recorder.close()
            print(f"log: {out} ({os.path.getsize(path) // RECORD.itemsize * PERIOD:.0f} s)")
    finally:
        try:
            servos.torque_off_each()
        finally:
            servos.close()
            imu.close()


if __name__ == "__main__":
    main()
