"""Bench commands for Snappy's runtime on the Pi (the server must not be running: one user of the bus).

    ~/snappy/bin/python ~/snappy-runtime/cli.py bus-test          # does SYNC READ work, and how long a frame's I/O takes
    ~/snappy/bin/python ~/snappy-runtime/cli.py imu-calibrate     # the IMU's mounting, from two still poses
    ~/snappy/bin/python ~/snappy-runtime/cli.py imu               # the IMU in the base frame, live"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hd1910 as hd  # noqa: E402
from hardware import Imu, Servos, imu_rotation  # noqa: E402


def load():
    return json.loads((HERE / "robot.json").read_text()), json.loads((HERE / "calibration.json").read_text())


def bus_test(n=100):
    robot, cal = load()
    s = Servos(hd.Bus.open(cal["port"], timeout=0.002), robot["joints"], cal["joints"])
    _, ok = s.read_state(allow_fallback=True)
    print(f"SYNC READ answered: {s.sync_read_ok}; servos read: {int(ok.sum())} of {len(ok)}")
    if not ok.all():
        print("silent:", [robot["joints"][i] for i in np.nonzero(~ok)[0]])
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.read_state(allow_fallback=False)
        t.append(time.perf_counter() - t0)
    t = np.array(t) * 1000
    print(f"group requests: median {np.median(t):.1f} ms, 95th percentile {np.percentile(t, 95):.1f} ms, worst {t.max():.1f} ms "
          f"(the frame is 20 ms; writes and the policy need about 3-12 ms more)")
    print("Packet errors", dict(s.errors), "missing by ID", dict(s.misses))


def imu_live(secs=10):
    _, cal = load()
    imu = Imu(cal["imu"]["R"])
    t0 = time.time()
    while time.time() - t0 < secs:
        g, grav = imu.read()
        print(f"gravity {grav.round(2)}  gyro {g.round(2)} rad/s  (level: gravity 0 0 -1)  "
              f"gyro {imu.rate_hz():.0f} reports/s, gyro and gravity ages {np.round(imu.ages(), 3)} s "
              f"({imu.error or imu.report_note})", flush=True)
        time.sleep(0.5)


def imu_calibrate():
    robot, cal = load()
    imu = Imu(np.eye(3))

    def still(label):
        input(f"{label}, hold it still, then press Enter")
        time.sleep(0.5)
        a = []
        for _ in range(20):
            if imu.error or imu.age() > 0.1:
                sys.exit(imu.error or "stale IMU during calibration")
            a.append(imu.grav_chip.copy())
            time.sleep(0.05)
        a = np.array(a)
        if np.ptp(a, axis=0).max() > 0.3:
            sys.exit("it moved while reading: try again")
        return a.mean(0)

    level = still("1. The robot on a level table, standing or lying level")
    nose = still("2. Tip the robot nose down, by about 30 deg (lift its tail)")
    R = imu_rotation(level, nose)
    print("chip to base:\n", R.round(3))
    near = np.round(R)
    if np.abs(R - near).max() < 0.15 and abs(abs(np.linalg.det(near)) - 1) < 1e-6:
        print("(within 9 deg of a right-angle mounting: rounded to it)")
        R = near
    cal["imu"]["R"] = R.round(4).tolist()
    cal["imu"]["verified"] = True
    cal["imu"]["_measured"] = time.strftime("%Y-%m-%d %H:%M")
    (HERE / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    print("written to calibration.json")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"bus-test": bus_test, "imu": imu_live, "imu-calibrate": imu_calibrate}.get(cmd, lambda: sys.exit(__doc__))()
