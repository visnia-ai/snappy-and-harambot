"""Experiment A on the robot: joint tests with the robot lying on its back (sysid_protocol.py has the motions).

On the Pi, from ~/harambot/hardware, Studio's Hardware tab closed:

    ../.venv/bin/python sysid_supine.py --dry-run          # torque stays off: checks, loop timing, a short log
    ../.venv/bin/python sysid_supine.py                    # the tests, about 7 min; x or Ctrl-C: torque off
    ../.venv/bin/python sysid_supine.py --joints left_knee left_ankle
    ../.venv/bin/python sysid_supine.py --convert ~/harambot_logs/sysid_....bin   # after a crash or power cut

Nobody touches the robot while it records: lay it on its back with no limb under the body, start, let go. The
limbs are moved slowly from wherever they lie to the rest pose, recording starts once the IMU has been still for
2 s, one limb at a time is raised and tested, the limbs are laid down again and torque goes off. Any key other than
x marks the log at that moment (touched the robot, something odd).

Every 20 ms step is written to ~/harambot_logs/sysid_<time>.bin as it happens and synced to the card twice a
second, so a reboot loses at most half a second; the .npz is made at the end. Per step: the times of the position
read and of the target write, all joint angles and targets, gyro and gravity, and registers 56-70 of the joint
under test (position, speed, load, voltage, temperature, current; raw bytes).

Stops with torque off: x, Ctrl-C, a closed terminal, any error, supply under 6.6 V, a servo over 70 C, the tested
joint more than 30 deg from its target for 1 s (15 deg for the others), the body turned more than 35 deg from
where it lay, 10 loop overruns in a row."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sysid_protocol as proto  # noqa: E402

PERIOD = proto.DT
V_MIN, T_MAX, IGNORE_TEMP = 6.6, 70, (31,)
LAG_TESTED, LAG_OTHER, LAG_FOR = np.radians(30.0), np.radians(15.0), 1.0
TURN_MAX = np.radians(35.0)
OVERRUN_MAX = 10
START_RAMP_S, STILL_GYRO, STILL_FOR, STILL_TIMEOUT = 4.0, 0.05, 2.0, 30.0
ON_BACK = 0.8  # gravity along the torso's +y (towards its back) when lying face up
RAW_REG, RAW_N = 56, 15
N = len(proto.JOINTS)
RECORD = np.dtype([("k", "<i4"), ("t", "<f8"), ("t_read0", "<f8"), ("t_read1", "<f8"), ("t_write", "<f8"),
                   ("dt", "<f8"), ("joint", "<i2"), ("segment", "<i1"), ("phase", "<i1"), ("mark", "<u1"),
                   ("q", "<f4", N), ("targets", "<f4", N), ("gyro", "<f4", 3), ("gravity", "<f4", 3),
                   ("raw_id", "<u1"), ("raw_ok", "<u1"), ("raw", "<u1", RAW_N), ("reread", "<u2"), ("stale", "<u2")])
PHASES = ("dry", "start_ramp", "settle", "test")


class Stop(Exception):
    pass


class Recorder:
    """Appends one record per step; a thread syncs the file to the card twice a second."""

    def __init__(self, path: Path, header: dict):
        self.path = path
        path.with_suffix(".json").write_text(json.dumps(header, indent=1))
        self.f = open(path, "wb", buffering=0)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sync, daemon=True)
        self._thread.start()

    def _sync(self):
        while not self._stop.wait(0.5):
            try:
                os.fsync(self.f.fileno())
            except (OSError, ValueError):
                return

    def write(self, rec: np.ndarray) -> None:
        self.f.write(rec.tobytes())

    def close(self) -> Path:
        self._stop.set()
        self._thread.join(timeout=2.0)
        os.fsync(self.f.fileno())
        self.f.close()
        return convert(self.path)


def convert(path: Path) -> Path:
    """The .bin (whole records only) and its .json header as one .npz."""
    path = Path(path).expanduser()
    raw = path.read_bytes()
    rec = np.frombuffer(raw[: len(raw) // RECORD.itemsize * RECORD.itemsize], dtype=RECORD)
    out = path.with_suffix(".npz")
    np.savez(out, header=path.with_suffix(".json").read_text(), **{name: rec[name] for name in RECORD.names})
    return out


def turned(gravity: np.ndarray, reference: np.ndarray) -> float:
    c = float(gravity @ reference / (np.linalg.norm(gravity) * np.linalg.norm(reference) + 1e-12))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


class Loop:
    """The 50 Hz step shared by the dry run, the start ramp, the settling wait and the tests."""

    def __init__(self, servos, imu, recorder: Recorder, joint_ids: list[int], keyboard=None, period: float = PERIOD,
                 sleep=time.sleep, clock=time.monotonic, turn_max: float = TURN_MAX):
        self.turn_max = turn_max
        self.servos, self.imu, self.rec, self.ids, self.kb = servos, imu, recorder, joint_ids, keyboard
        self.period, self.sleep, self.clock = period, sleep, clock
        self.k, self.t_start, self.next_t = 0, clock(), None
        self.overruns, self.lag_for, self.reference = 0, 0.0, None
        self.dts, self.marks = [], 0
        self.q = self.gyro = self.gravity = None

    def step(self, targets: np.ndarray | None, joint: int = -1, segment: int = 0, phase: int = 0) -> None:
        """Read, write `targets` (None: write nothing), read the tested joint's registers, check, record, wait."""
        if self.next_t is None:
            self.next_t = self.clock()
        t0 = self.clock()
        gyro, gravity = self.imu.read()
        t_r0 = self.clock()
        q, _ = self.servos.read()
        t_r1 = self.clock()
        t_w = np.nan
        if targets is not None:
            self.servos.write(targets)
            t_w = self.clock()
        sid = self.ids[joint] if joint >= 0 else self.ids[self.k % len(self.ids)]
        raw = self.servos.read_reg(sid, RAW_REG, RAW_N)
        mark = 0
        key = self.kb.key() if self.kb is not None else None
        if key in ("x", "\x1b", "\x03"):
            raise KeyboardInterrupt
        if key:
            mark, self.marks = 1, self.marks + 1
            print(f"\r  mark at {t0 - self.t_start:6.1f} s", flush=True)
        elapsed = self.clock() - t0
        r = np.zeros((), dtype=RECORD)
        r["k"], r["t"], r["t_read0"], r["t_read1"], r["t_write"], r["dt"] = self.k, t0, t_r0, t_r1, t_w, elapsed
        r["joint"], r["segment"], r["phase"], r["mark"] = joint, segment, phase, mark
        r["q"], r["gyro"], r["gravity"] = q, gyro, gravity
        r["targets"] = q if targets is None else targets
        r["raw_id"], r["raw_ok"] = sid, raw is not None
        if raw is not None:
            r["raw"] = np.frombuffer(raw, dtype=np.uint8)
        r["reread"], r["stale"] = self.servos.stats["reread"] & 0xFFFF, self.servos.stats["stale"] & 0xFFFF
        self.rec.write(r)
        self.q, self.gyro, self.gravity = q, gyro, gravity
        self.dts.append(elapsed)
        # ---- stops
        if raw is not None:
            volt, temp = raw[62 - RAW_REG] / 10.0, raw[63 - RAW_REG]
            if volt < V_MIN:
                raise Stop(f"servo {sid} supply {volt:.1f} V < {V_MIN} V")
            if temp > T_MAX and sid not in IGNORE_TEMP:
                raise Stop(f"servo {sid} at {temp} C > {T_MAX} C")
        if targets is not None:
            active = self.servos.active_joint_indices
            err = np.abs(q - targets)[active]
            limit = np.full(len(active), LAG_OTHER)
            limit[active == joint] = LAG_TESTED
            self.lag_for = self.lag_for + self.period if (err > limit).any() else 0.0
            if self.lag_for >= LAG_FOR:
                j = active[int(np.argmax(err - limit))]
                raise Stop(f"{proto.JOINTS[j]} is {np.degrees(abs(q[j] - targets[j])):.0f} deg from its target")
        if self.reference is not None and turned(gravity, self.reference) > self.turn_max:
            raise Stop(f"the body turned {np.degrees(turned(gravity, self.reference)):.0f} deg")
        self.overruns = self.overruns + 1 if elapsed > self.period else 0
        if self.overruns >= OVERRUN_MAX:
            raise Stop(f"the loop overran {1000 * self.period:.0f} ms {OVERRUN_MAX} times in a row")
        self.k += 1
        self.next_t += self.period
        self.sleep(max(0.0, self.next_t - self.clock()))


def torque_off(servos, why: str) -> None:
    try:
        servos.torque(False)
        time.sleep(0.01)
        servos.torque_off_each()
    finally:
        print(f"\ntorque off: {why}", flush=True)


def precheck(servos, imu, joint_ids) -> tuple[np.ndarray, np.ndarray]:
    q = servos.angles()  # raises if a servo does not answer
    volts = {sid: v for sid, (v, _) in servos.status().items()}
    low = {sid: v for sid, v in volts.items() if v < V_MIN}
    if low:
        raise SystemExit(f"not starting: supply under {V_MIN} V at servos {low}")
    for _ in range(10):  # let both IMU reports arrive
        _, gravity = imu.read()
        time.sleep(0.02)
    print(f"supply {min(volts.values()):.1f}-{max(volts.values()):.1f} V; gravity in the torso frame "
          f"{np.round(gravity, 2).tolist()} (on its back: about [0, 1, 0])")
    if gravity[1] < ON_BACK:
        raise SystemExit("not starting: the robot is not lying on its back (gravity along the torso's +y is "
                         f"{gravity[1]:.2f}, needs {ON_BACK})")
    return q, gravity


def experiment(servos, imu, recorder: Recorder, joint_ids, joints=None, keyboard=None, dry_run_s: float | None = None,
               **loop_kw) -> Loop:
    loop = Loop(servos, imu, recorder, joint_ids, keyboard, **loop_kw)
    if dry_run_s is not None:
        for _ in range(int(dry_run_s / loop.period)):
            loop.step(None, phase=0)
        return loop
    sched = proto.schedule(joints)
    q0 = servos.angles()
    keep = [i for i in range(N) if i not in set(servos.active_joint_indices.tolist()) or proto.JOINTS[i].startswith("neck")]

    def fixed(tg):  # the neck (the head lies on the table) stays where it was found
        tg = np.array(tg, dtype=float)
        tg[..., keep] = q0[keep]
        return tg

    rest = fixed(proto.REST)
    try:
        servos.write(q0)
        servos.torque(True)
        for tg in proto.ramp(q0, rest, START_RAMP_S):
            loop.step(tg, phase=1)
        print("limbs at rest; waiting for the robot to lie still (hands off)", flush=True)
        still = 0.0
        while still < STILL_FOR:
            loop.step(rest, phase=2)
            still = still + loop.period if np.linalg.norm(loop.gyro) < STILL_GYRO else 0.0
            if (loop.k - int(START_RAMP_S / loop.period)) * loop.period > STILL_TIMEOUT:
                raise Stop(f"not still within {STILL_TIMEOUT:.0f} s (gyro {np.linalg.norm(loop.gyro):.2f} rad/s)")
        loop.reference = loop.gravity.copy()
        targets, last = fixed(sched["targets"]), None
        for k in range(len(targets)):
            j, seg = int(sched["joint"][k]), int(sched["segment"][k])
            if (j, seg) != last and seg in (0, 4) and (last is None or last[0] != j):
                left = (len(targets) - k) * loop.period
                print(f"\r{k * loop.period:6.1f} s  " + ("moving a limb" if j < 0 else proto.JOINTS[j])
                      + f"   ({left / 60:.1f} min left)      ", flush=True)
            last = (j, seg)
            loop.step(targets[k], joint=j, segment=seg, phase=3)
        for _ in range(int(0.5 / loop.period)):
            loop.step(rest, phase=3)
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
    p.add_argument("--joints", nargs="*", default=None, choices=proto.TESTED, metavar="JOINT")
    p.add_argument("--dry-run", action="store_true", help="torque stays off: checks, 10 s of loop timing, a log")
    p.add_argument("--convert", type=Path, default=None, help="make the .npz of an unfinished .bin and quit")
    a = p.parse_args()
    if a.convert:
        print("log:", convert(a.convert))
        return

    from harambot_runtime.imu import IMU
    from harambot_runtime.robot import Keyboard, _performance_governor, _stop_on_termination
    from harambot_runtime.servos import Servos

    robot = json.loads((a.root / "robot.json").read_text())
    names = [j["name"] for j in robot["joints"]]
    if names != proto.JOINTS:
        raise SystemExit("robot.json's joints are not in the protocol's order")
    joint_ids = [j["id"] for j in robot["joints"]]
    servos = Servos(robot, a.port)
    imu = IMU(robot, quiet=servos.quiet)
    folder = Path.home() / "harambot_logs"
    folder.mkdir(exist_ok=True)
    path = folder / time.strftime("sysid_%Y%m%d_%H%M%S.bin")
    sched = proto.schedule(a.joints)
    try:
        q0, gravity = precheck(servos, imu, joint_ids)
        header = dict(experiment="A supine", dry_run=a.dry_run, joints=proto.JOINTS, ids=joint_ids, tested=a.joints or proto.TESTED,
                      signs=[j.get("sign", robot["servo"]["sign"]) for j in robot["joints"]], phases=PHASES,
                      segments=proto.SEGMENTS, pose=proto.POSE.tolist(), rest=proto.REST.tolist(), period=PERIOD,
                      raw_reg=RAW_REG, baud=robot["servo"]["baud"], body_model_hash=robot.get("body_model_hash"),
                      started=time.strftime("%Y-%m-%d %H:%M:%S"), q_start=q0.tolist(), gravity_start=gravity.tolist())
        calibration = HERE / "calibration.json"
        if calibration.exists():
            header["calibration"] = json.loads(calibration.read_text())
        recorder = Recorder(path, header)
        if not a.dry_run:
            print(f"{len(a.joints or proto.TESTED)} joints, {len(sched['joint']) * PERIOD / 60:.1f} min. The limbs move in 5 s: "
                  "hands off. x or Ctrl-C: torque off. Any other key: mark the log.", flush=True)
            for s in range(5, 0, -1):
                print(f"\r  {s} ", end="", flush=True)
                time.sleep(1.0)
            print("\r  go", flush=True)
        loop = None
        try:
            with _stop_on_termination(), _performance_governor(), Keyboard() as kb:
                loop = experiment(servos, imu, recorder, joint_ids, a.joints, kb, dry_run_s=10.0 if a.dry_run else None)
        except (KeyboardInterrupt, Stop):
            pass
        finally:
            out = recorder.close()
            n = os.path.getsize(path) // RECORD.itemsize
            print(f"log: {out} ({n} steps, {n * PERIOD:.0f} s)")
        if loop is not None and loop.dts:
            dt = 1000 * np.array(loop.dts)
            print(f"loop: median {np.median(dt):.1f} ms, p99 {np.percentile(dt, 99):.1f}, max {dt.max():.1f}; over "
                  f"{1000 * PERIOD:.0f} ms: {(dt > 1000 * PERIOD).sum()} of {len(dt)}; replies read again "
                  f"{servos.stats['reread']}, positions reused {servos.stats['stale']}; marks {loop.marks}")
    finally:
        try:
            if not a.dry_run:
                servos.torque_off_each()
        finally:
            servos.close()
            imu.close()


if __name__ == "__main__":
    main()
