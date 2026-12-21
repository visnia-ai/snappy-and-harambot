"""Snappy's supply: the current the servos are estimated to draw, and what the runtime does when the rail drops
(2026-12-15). numpy only: the runtime on the Pi, the log analysis and the simulation (sag_check.py) share it.

The estimate is the simulator's servo model (gym/robogym/bam.py, our own bench fit hd1910/m5-bench): the firmware turns
the position error into a duty cycle, clipped by the torque limit; the motor draws (volts * duty - KT * speed) / R_MOTOR;
the supply sees duty times that (a servo driven backwards is counted as 0). After Harambot's current_limit.py. It is an
estimate, made from 50 Hz samples: peaks between samples are higher (Harambot's simulation: 1.4 to 1.7 times).
"""
from __future__ import annotations

import json
from itertools import count
import os
import threading
import time
from pathlib import Path
from collections import deque
from queue import Empty, SimpleQueue

import numpy as np

KT = 0.5641211438417189       # N m / A, also V / (rad/s): PARAMS["hd1910/m5-bench"]["kt"]
R_MOTOR = 2.889056489375017   # ohm: ["R"]
DUTY_PER_RAD = 32 * 0.163     # the firmware's P register times BAM's error gain: full duty at 10.7 deg of error
MAX_PWM = 0.97
IDLE_A = 0.8                  # the Pi through the UBEC (about 3 W) and 22 idle servos: an estimate, not measured


def servo_current(lead, speed, volts, limit=1.0):
    """Supply current (A), one per servo: position error `lead` (target - angle, rad), joint speed (rad/s), the rail's
    volts, the torque limit as a share of full."""
    top = np.minimum(limit, MAX_PWM)
    duty = np.clip(np.asarray(lead) * DUTY_PER_RAD, -top, top)
    return np.maximum(duty * (np.asarray(volts) * duty - KT * np.asarray(speed)), 0.0) / R_MOTOR


def sagged(rest_v, ohm, lead, speed, limit=1.0, idle_a=IDLE_A):
    """(rail volts, amps) of a supply of `rest_v` open-circuit volts behind `ohm` (cells, protection board, plugs, leads),
    per row of lead and speed (worlds, servos)."""
    v = np.broadcast_to(np.asarray(rest_v, float), np.shape(lead)[:-1]).copy()
    for _ in range(12):                                       # settles: the draw falls with the voltage
        amps = servo_current(lead, speed, v[..., None], limit).sum(-1) + idle_a
        v = 0.5 * v + 0.5 * np.maximum(rest_v - ohm * amps, 0.5)
    return v, amps


class RailMonitor:
    """Voltage is diagnostic. Sampled limb medians never change the drive or control mode."""
    def __init__(self, threshold=6.6):
        self.threshold = threshold
        self.v, self.v_min, self.dips = None, float("inf"), 0
        self.soft_since = None
        self.recent = deque(maxlen=50)
        self.limbs = {}
        self.limb_notice_times = {}

    def add(self, now, v, limb=None, lowest=None, complete=None):
        self.v, self.v_min = v, min(self.v_min, v)
        self.recent.append((now, v))
        if v < self.threshold:
            if self.soft_since is None:
                self.soft_since, self.dips = now, self.dips + 1
        else:
            self.soft_since = None
        if limb is None:
            return None
        previous = self.limbs.get(limb)
        sample = now, v, v if lowest is None else lowest, complete
        self.limbs[limb] = sample
        return self._limb_notice(limb, sample, previous)

    def _limb_notice(self, limb, sample, previous):
        now, median, lowest, complete = sample
        if lowest >= self.threshold:
            return None
        # A low individual reading can precede a low complete limb median.
        # Keep both observations but bound log writes under threshold chatter.
        median_low = complete is True and median < self.threshold
        if previous is not None:
            then, prev_median, prev_lowest, prev_complete = previous
            previous_median_low = prev_complete is True and prev_median < self.threshold
            if now - then < 1. and prev_lowest < self.threshold and (not median_low or previous_median_low):
                return None
        key = limb, median_low
        if now - self.limb_notice_times.get(key, -float("inf")) < 1.:
            return None
        self.limb_notice_times[key] = now
        return {"limb": limb, "median_v": median, "min_v": lowest, "complete": complete,
                "sampled_at_s": round(now, 3)}

    def limb_snapshot(self, now):
        return {limb: {"median_v": median, "min_v": lowest,
                       "age_s": round(now - at, 3), "complete": complete}
                for limb, (at, median, lowest, complete) in self.limbs.copy().items()}

    def low_for(self, now):
        return 0.0 if self.soft_since is None else max(0., now - self.soft_since)


def boot_id(path="/proc/sys/kernel/random/boot_id"):
    """Different Linux boots have different identifiers. A service restart keeps the same one."""
    try:
        with open(path) as f:
            return f.read().strip() or None
    except OSError:
        return None


HWMON = "/sys/class/hwmon"


def undervolt_alarm(root=HWMON):
    """The kernel's under-voltage alarm of the Pi (its rpi_volt driver; found on the robot's Pi, 2026-12-15), or None."""
    for name in Path(root).glob("hwmon*/name"):
        if name.read_text().strip() == "rpi_volt":
            return name.parent / "in0_lcrit_alarm"
    return None


def pi_power(alarm, seen=False):
    """Whether the Pi's 5 V fell under 4.63 V within the last 2 s or so (the driver asks the firmware that often, for a
    flag that latches in between), and whether it ever did while this program ran. No process started."""
    try:
        now = alarm.read_text().strip() == "1"
    except (OSError, AttributeError):
        return {}
    return {"pi_undervolt_now": now, "pi_undervolt_seen": now or seen}


def sync_directory(path):
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class PowerLog:
    """Persist voltage and boot evidence even while disarmed. Keep the active cadence
    and use a slower idle cadence to limit writes to the card."""

    def __init__(self, path, sample, every_s=1.0, idle_every_s=15.0):
        self.path, self.sample, self.every_s = path, sample, every_s
        self.idle_every_s = idle_every_s
        self.alarm = undervolt_alarm()
        self.boot = boot_id()
        self.pi = pi_power(self.alarm)
        self.kick = threading.Event()               # set: write a line now
        self._events = SimpleQueue()
        self._event_ids = count()
        self._directory_synced = False
        self.started_ns = time.monotonic_ns()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="power log")
        self.mark("logger_started")
        self._thread.start()

    def mark(self, event, **fields):
        """Queue a transition for the writer without touching the disk on the control loop."""
        self._events.put({"event":event,"at_s":round(time.monotonic(),3),**fields,"event_id":next(self._event_ids)})
        self.kick.set()

    def _run(self):
        last_write = -float("inf")
        was_off = None
        events = []
        write_failures = 0
        while True:
            self.kick.wait(self.every_s)
            self.kick.clear()
            while True:
                try:
                    events.append(self._events.get_nowait())
                except Empty:
                    break
            stopping = self._stop.is_set()
            if stopping and not events:
                return
            previous_alarm = self.pi.get("pi_undervolt_now")
            self.pi = pi_power(self.alarm, self.pi.get("pi_undervolt_seen", False))
            alarm_changed = self.pi.get("pi_undervolt_now") != previous_alarm
            try:
                rec = self.sample()
            except Exception as error:  # noqa: BLE001 (disk events remain independent of live state)
                rec = {"sample_error": type(error).__name__}
            now = time.monotonic()
            off = None if rec is None or "mode" not in rec else rec["mode"] == "off"
            if events or alarm_changed or (rec is not None and (off is False or off != was_off
                                                               or now - last_write >= self.idle_every_s)):
                line = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "unix_ns": time.time_ns(),
                        "boot_id": self.boot, "uptime_s": round(now, 3), "pid": os.getpid(),
                        "logger_started_ns": self.started_ns,
                        **(rec or {}), **self.pi, "events": events}
                if write_failures:
                    line["prior_write_failures"] = write_failures
                try:
                    self._append(line)
                except (OSError, TypeError, ValueError):
                    write_failures += 1
                else:
                    events.clear()
                    write_failures = 0
                    last_write = now
                    if off is not None:
                        was_off = off
            if stopping:
                return

    def _append(self, line):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (json.dumps(line) + "\n").encode()
        with self.path.open("a+b") as f:
            # A previous interrupted append may have left an unterminated line.
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        if not self._directory_synced:
            sync_directory(self.path.parent)
            sync_directory(self.path.parent.parent)
            self._directory_synced = True

    def close(self):
        self._stop.set()
        self.kick.set()
        self._thread.join(timeout=2)
