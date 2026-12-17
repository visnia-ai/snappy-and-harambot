"""Experiment B on the robot: standing with the servos holding the stand pose (no policy), small offsets on both
legs (sysid_protocol.py, stand_schedule): ankles, hip pitch and hip roll, then a slow ankle sweep. 94 s.

On the Pi, from ~/harambot/hardware, Studio's Hardware tab closed:

    ../.venv/bin/python sysid_stand.py --dry-run    # torque stays off: checks, loop timing
    ../.venv/bin/python sysid_stand.py              # x or Ctrl-C: torque off (hold the robot first)

What you do: hold the robot upright by the torso with its feet on the floor and start. After the countdown the
joints move slowly (3 s) to the stand pose in your hands. Let go. Recording starts by itself once the robot has
stood still for 2 s; do not touch it until the script says so. At the end the robot keeps standing: hold it, then
press x for torque off. Any other key marks the log (touched it, something odd).

Stops with torque off (the robot goes limp): x, Ctrl-C, a closed terminal, any error, supply under 6.6 V, a servo
over 70 C, a joint more than 15 deg from its target for 1 s, the torso more than 20 deg from where it stood,
10 loop overruns in a row, or nobody pressing x within 2 min of the end.

The log has sysid_supine.py's format (~/harambot_logs/sysid_stand_<time>.bin, synced twice a second, .npz at the
end); `segment` is the move (the header's `moves`) and `joint` is -1, so registers 56-70 are read from one servo
after another."""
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
from sysid_supine import (PERIOD, RECORD, STILL_FOR, STILL_GYRO, STILL_TIMEOUT, V_MIN, Loop, Recorder, Stop,  # noqa: E402
                          torque_off)

START_RAMP_S, TURN_MAX, UPRIGHT, END_HOLD_S = 3.0, np.radians(20.0), 0.9, 120.0
PHASES = ("dry", "start_ramp", "settle", "test", "end_hold")


def precheck(servos, imu) -> tuple[np.ndarray, np.ndarray]:
    q = servos.angles()  # raises if a servo does not answer
    volts = {sid: v for sid, (v, _) in servos.status().items()}
    low = {sid: v for sid, v in volts.items() if v < V_MIN}
    if low:
        raise SystemExit(f"not starting: supply under {V_MIN} V at servos {low}")
    for _ in range(10):
        _, gravity = imu.read()
        time.sleep(0.02)
    fwd, left = proto.lean(gravity)
    print(f"supply {min(volts.values()):.1f}-{max(volts.values()):.1f} V; torso leaning {fwd:+.1f} deg forward, "
          f"{left:+.1f} deg to its left")
    return q, gravity


def experiment(servos, imu, recorder, joint_ids, pose, keyboard=None, dry_run_s=None, say=print, **loop_kw) -> Loop:
    loop = Loop(servos, imu, recorder, joint_ids, keyboard, turn_max=TURN_MAX, **loop_kw)
    if dry_run_s is not None:
        for _ in range(int(dry_run_s / loop.period)):
            loop.step(None, phase=0)
        return loop
    sched = proto.stand_schedule(pose)
    q0 = servos.angles()
    try:
        servos.write(q0)
        servos.torque(True)
        for tg in proto.ramp(q0, pose, START_RAMP_S):
            loop.step(tg, phase=1)
        say("stand pose reached: LET GO. Recording starts when the robot has stood still for 2 s.")
        still, waited = 0.0, 0.0
        while still < STILL_FOR:
            loop.step(pose, phase=2)
            upright = -loop.gravity[2] > UPRIGHT
            still = still + loop.period if upright and np.linalg.norm(loop.gyro) < STILL_GYRO else 0.0
            waited += loop.period
            if waited > STILL_TIMEOUT:
                raise Stop(f"not standing still within {STILL_TIMEOUT:.0f} s (gyro {np.linalg.norm(loop.gyro):.2f} rad/s)")
        loop.reference = loop.gravity.copy()
        fwd, left = proto.lean(loop.gravity)
        say(f"recording, {len(sched['move']) * loop.period:.0f} s: hands off (standing lean {fwd:+.1f} deg forward, "
            f"{left:+.1f} deg left)")
        last = None
        for k in range(len(sched["move"])):
            mv = int(sched["move"][k])
            if mv != last:
                say(f"\r{k * loop.period:6.1f} s  {proto.STAND_LABELS[mv]}            ")
                last = mv
            loop.step(sched["targets"][k], segment=mv, phase=3)
        say("\a\ndone. The robot is still standing with torque on: HOLD IT, then press x.")
        for _ in range(int(END_HOLD_S / loop.period)):
            loop.step(pose, phase=4)
        raise Stop(f"nobody pressed x within {END_HOLD_S:.0f} s")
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
    p.add_argument("--dry-run", action="store_true", help="torque stays off: checks, 10 s of loop timing, a log")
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
    path = folder / time.strftime("sysid_stand_%Y%m%d_%H%M%S.bin")
    try:
        q0, gravity = precheck(servos, imu)
        if not a.dry_run and -gravity[2] < UPRIGHT:
            raise SystemExit("not starting: hold the robot upright first (its torso is more than 25 deg from vertical)")
        header = dict(experiment="B stand", dry_run=a.dry_run, joints=proto.JOINTS, ids=joint_ids, phases=PHASES,
                      signs=[j.get("sign", robot["servo"]["sign"]) for j in robot["joints"]], moves=proto.STAND_LABELS,
                      pose=pose.tolist(), period=PERIOD, raw_reg=56, baud=robot["servo"]["baud"],
                      body_model_hash=robot.get("body_model_hash"), started=time.strftime("%Y-%m-%d %H:%M:%S"),
                      q_start=q0.tolist(), gravity_start=gravity.tolist())
        calibration = HERE / "calibration.json"
        if calibration.exists():
            header["calibration"] = json.loads(calibration.read_text())
        recorder = Recorder(path, header)
        if not a.dry_run:
            print(f"The joints move to the stand pose in 5 s (largest move {np.degrees(np.abs(pose - q0).max()):.0f} deg): keep "
                  "holding the robot upright, feet on the floor. x or Ctrl-C: torque off.", flush=True)
            for s in range(5, 0, -1):
                print(f"\r  {s} ", end="", flush=True)
                time.sleep(1.0)
            print("\r  go", flush=True)
        loop = None
        try:
            with _stop_on_termination(), _performance_governor(), Keyboard() as kb:
                loop = experiment(servos, imu, recorder, joint_ids, pose, kb, dry_run_s=10.0 if a.dry_run else None,
                                  say=lambda s: print(s, flush=True))
        except (KeyboardInterrupt, Stop):
            pass
        finally:
            out = recorder.close()
            n = os.path.getsize(path) // RECORD.itemsize
            print(f"log: {out} ({n} steps, {n * PERIOD:.0f} s)")
    finally:
        try:
            if not a.dry_run:
                servos.torque_off_each()
        finally:
            servos.close()
            imu.close()


if __name__ == "__main__":
    main()
