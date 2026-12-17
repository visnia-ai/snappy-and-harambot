"""Command line on the Pi (from ~/harambot/hardware, after runtime_setup.sh):

    ../.venv/bin/python -m harambot_runtime info                 # what is installed, what is still unconfirmed
    ../.venv/bin/python -m harambot_runtime check [--seconds 60] # torque off: joint angles, IMU gravity and gyro, height
    ../.venv/bin/python -m harambot_runtime run [--start sitting] # the skills, from the keyboard (x or Ctrl-C: torque off)

`run` refuses until robot.json says the active servo directions and the IMU axes are confirmed (servo.sign_confirmed,
imu.confirmed), unless --allow-unconfirmed is given."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "out_robot"


def main():
    p = argparse.ArgumentParser(prog="harambot_runtime")
    p.add_argument("command", choices=("info", "check", "run"))
    p.add_argument("--root", type=Path, default=ROOT, help="folder with robot.json and policies/ (default: %(default)s)")
    p.add_argument("--port", default="/dev/serial0")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--start", choices=("stand", "sitting"), default="stand")
    p.add_argument("--allow-unconfirmed", action="store_true")
    p.add_argument("--ankle-bias", type=float, default=0.0, metavar="DEG",
                   help="run: both ankles lean the robot DEG forward of the policy's frame (experiment, not saved)")
    p.add_argument("--lean-trim", type=float, nargs="?", const=1.0, default=None, metavar="DEG",
                   help="run: while standing, trim the ankles slowly until the torso leans DEG forward (default 1.0; "
                        "experiment, lean_trim.py)")
    p.add_argument("--no-getup", action="store_true",
                   help="run: when the robot falls, stop with torque off instead of getting up by itself")
    p.add_argument("--sit-current-limit", type=float, default=None, metavar="A",
                   help="Servo bus supply budget for Sit and Rise in amps. The default is 20 A for the battery. "
                        "Use 10 for the 10 A bench supply. Zero disables the estimate and cap.")
    a = p.parse_args()
    if a.command == "info":
        robot = json.loads((a.root / "robot.json").read_text())
        print(f"robot {robot['robot']}, body model {robot['body_model_hash']}, {1 / robot['dt']:.0f} Hz")
        print("skills:", ", ".join(robot["policies"]))
        servo = robot["servo"]
        active = set(servo.get("active_ids", [j["id"] for j in robot["joints"]]))
        print(f"active servo directions: {'confirmed' if servo['sign_confirmed'] else 'NOT confirmed'}")
        print(f"IMU axes: {'confirmed' if robot['imu']['confirmed'] else 'NOT confirmed'}")
        for joint in robot["joints"]:
            status = f"sign {joint.get('sign', servo['sign']):+d}" if joint["id"] in active else "inactive"
            print(f"  {joint['name']:22s} ID {joint['id']:2d}  {status}")
    elif a.command == "check":
        from .robot import check
        check(a.root, a.port, a.seconds)
    else:
        from .robot import Robot
        robot = Robot(a.root, a.port, a.allow_unconfirmed)
        if a.ankle_bias:
            if abs(a.ankle_bias) > 8.0:
                raise SystemExit("--ankle-bias is limited to 8 deg")
            robot.servos.ankle_bias(a.ankle_bias)
            robot.ankle_bias = a.ankle_bias
            print(f"ankle bias {a.ankle_bias:+.1f} deg (robot leans forward for +)", flush=True)
        if a.lean_trim is not None:
            from .lean_trim import LeanTrim
            from .robot import PERIOD

            robot.lean_trim = LeanTrim(a.lean_trim, PERIOD)
            print(f"lean trim on: target {a.lean_trim:+.1f} deg forward", flush=True)
        if a.sit_current_limit is not None:
            from .robot import sit_current_limiter

            if a.sit_current_limit < 0:
                raise SystemExit("--sit-current-limit cannot be negative")
            robot.current_limit = sit_current_limiter(a.sit_current_limit)
            print("sit current cap " + (f"{a.sit_current_limit:.1f} A" if a.sit_current_limit else "off"), flush=True)
        robot.no_getup = a.no_getup
        robot.run(a.start)


if __name__ == "__main__":
    main()
