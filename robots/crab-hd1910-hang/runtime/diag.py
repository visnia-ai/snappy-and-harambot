"""Snappy's diagnostics on the Pi, torque off, with the runtime stopped (2026-12-15).

Everything that turned torque off on 14 Dec, measured in one run so the robot's time goes on fixes, not on finding:
  system   the Pi's settings that bear on it: I2C clock (the BNO085 stretches the clock, which the Pi's I2C mishandles:
           corrupt packets, KeyError / 'Unprocessable Batch bytes' / EIO), the UART (PL011 or mini UART, a serial
           console on it), the CPU governor, throttling, the kernel's I2C and UART errors
  bus      the servo bus read as the runtime reads it, 50 Hz, for --seconds: alone, then with the IMU thread running,
           then with a busy Python thread (the GIL): misses per ID, whole-bus misses, bus errors, read and write times
  why      why IMU reads fail: the BNO085 read alone, then while the servos reply, whenever and in turns, through the
           runtime's direct reader and through Adafruit's driver; each phase --seconds at 100 Hz reports (yesterday's
           errors came soonest there). Prints which cause the numbers leave: the reply burst, the driver, the chip
           restarting (a supply dip), or the I2C link by itself (clock stretching)
  imu      the IMU and the bus together exactly as the runtime runs them, at each --imu-hz: the pass/fail check

Never turns torque on; refuses if any servo is on or if the runtime (server.py) is running (one bus user).
    ~/snappy/bin/python ~/snappy-runtime/diag.py                       # everything, 30 s a phase (~6 min)
    ~/snappy/bin/python ~/snappy-runtime/diag.py --only imu --imu-hz 50 --seconds 120
Writes logs/diag_<time>.json beside it and prints a summary.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"({e})"


def read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def i2c_clock_hz():
    """The I2C-1 bus clock the kernel uses (Blinka's frequency= argument is ignored on Linux)."""
    for p in glob.glob("/sys/class/i2c-adapter/i2c-1/of_node/clock-frequency") + \
            glob.glob("/proc/device-tree/soc/i2c@7e804000/clock-frequency"):
        try:
            return int.from_bytes(Path(p).read_bytes()[:4], "big")
        except OSError:
            pass
    return None


def system():
    cfg = read("/boot/firmware/config.txt") or read("/boot/config.txt")
    keep = ("i2c", "uart", "dtoverlay", "dtparam", "core_freq", "force_turbo", "arm_freq", "gpu_freq")
    out = {
        "model": read("/proc/device-tree/model").rstrip("\x00"),
        "kernel": sh("uname -r"),
        "os": sh(". /etc/os-release; echo $PRETTY_NAME"),
        "uptime_load": sh("uptime"),
        "governors": sorted(set(read(p) for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"))),
        "arm_clock": sh("vcgencmd measure_clock arm"),
        "core_clock": sh("vcgencmd measure_clock core"),
        "throttled": sh("vcgencmd get_throttled"),
        "temp": sh("vcgencmd measure_temp"),
        "serial0": os.path.realpath("/dev/serial0") if os.path.exists("/dev/serial0") else None,
        "serial_console": "serial0" in read("/proc/cmdline") or "ttyAMA0" in read("/proc/cmdline")
                          or "ttyS0" in read("/proc/cmdline"),
        "getty_on_serial": sh("systemctl is-active serial-getty@ttyAMA0.service serial-getty@ttyS0.service"),
        "i2c_clock_hz": i2c_clock_hz(),
        "config_lines": [ln for ln in cfg.splitlines() if ln.strip() and not ln.startswith("#")
                         and any(k in ln for k in keep)],
        "kernel_i2c_uart_errors": sh("(dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null) | grep -iE "
                                     "'i2c|ttyAMA|ttyS0|uart|pl011|under-voltage|throttl' | tail -15").splitlines(),
        "usb_serial": sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")),
    }
    flags = []
    if out["serial_console"] or "active" in out["getty_on_serial"].split():
        flags.append("a serial console or getty is on the servo UART: it writes to the bus (disable it)")
    if out["serial0"] and out["serial0"].endswith("ttyS0"):
        flags.append("serial0 is the mini UART (its baud follows the core clock): use the PL011 (dtoverlay=disable-bt)")
    if out["governors"] and out["governors"] != ["performance"]:
        flags.append(f"CPU governor {out['governors']}: try 'performance' if late frames or late reads remain")
    if out["i2c_clock_hz"] and out["i2c_clock_hz"] > 100_000:
        flags.append(f"I2C at {out['i2c_clock_hz'] / 1000:.0f} kHz: as on Harambot, which runs clean; lower it only if "
                     "'why' finds errors with the IMU alone")
    if "0x0" not in out["throttled"]:
        flags.append(f"throttling or under-voltage seen: {out['throttled']}")
    out["flags"] = flags
    return out


def pct(a, q):
    return None if not len(a) else round(float(np.percentile(a, q)), 2)


class TimedPort:
    """The serial port with each write() timed (pyserial raises its write timeout after the bytes went out)."""

    def __init__(self, port):
        self._p = port
        self.write_ms = []

    def write(self, b):
        t = time.perf_counter()
        try:
            return self._p.write(b)
        finally:
            self.write_ms.append((time.perf_counter() - t) * 1000)

    def __getattr__(self, k):
        return getattr(self._p, k)

    def __setattr__(self, k, v):
        if k in ("_p", "write_ms"):
            object.__setattr__(self, k, v)
        else:
            setattr(self._p, k, v)


def bus_phase(s, port, seconds, label, dt=0.02, after_read=None):
    s.errors.clear()
    s.misses.clear()
    s.late_reads = 0
    port.write_ms = []
    read_ms, missed, whole, late = [], collections.Counter(), 0, 0
    patterns, first = collections.Counter(), collections.Counter()   # which IDs miss together; the first in read order
    n = frames = 0
    nxt = time.monotonic()
    end = nxt + seconds
    while time.monotonic() < end:
        t = time.perf_counter()
        raw, ok = s.read_state(allow_fallback=False, retries=2)
        read_ms.append((time.perf_counter() - t) * 1000)
        if after_read is not None:
            after_read()
        frames += 1
        n = len(ok)
        if not ok.all():
            for i in np.flatnonzero(~ok):
                missed[int(s.ids[i])] += 1
            gone = [int(s.ids[i]) for i in np.flatnonzero(~ok)]
            patterns[",".join(map(str, gone)) if len(gone) < len(ok) else "all"] += 1
            first[gone[0]] += 1
            whole += int(not ok.any())
        nxt += dt
        wait = nxt - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        else:
            late += 1
            nxt = time.monotonic()
    w = np.asarray(port.write_ms)
    return {"phase": label, "frames": frames, "seconds": seconds, "servos": n,
            "misses_by_id": dict(sorted(missed.items())), "whole_bus_misses": whole,
            "miss_patterns": dict(patterns.most_common(10)), "first_missing_in_read_order": dict(first.most_common(5)),
            "read_order": [int(x) for x in s.ids],
            "bus_errors": dict(s.errors), "late_reads_used": s.late_reads, "late_frames": late,
            "read_ms": {"p50": pct(read_ms, 50), "p95": pct(read_ms, 95), "p99": pct(read_ms, 99),
                        "max": pct(read_ms, 100)},
            "write_ms": {"p99": pct(w, 99), "max": pct(w, 100), "over_5ms": int((w > 5).sum())}}


def hog(stop, busy_ms=8.0, every_ms=20.0):
    """A Python thread that keeps the GIL busy busy_ms of every every_ms (the IMU thread's work, exaggerated)."""
    while not stop.is_set():
        t = time.perf_counter()
        x = 0
        while (time.perf_counter() - t) * 1000 < busy_ms:
            x += 1
        time.sleep(every_ms / 1000)


def imu_phase(R, hz, seconds, *, label=None, driver="direct", servos=None, port=None, turns=False, make=None):
    """The IMU for `seconds`: alone (servos None), or while the servo bus is read at 50 Hz as the runtime reads it,
    `turns`: the two take turns (as the runtime), else each whenever it likes (as until 14 Dec)."""
    from hardware import Imu
    kw = dict(report_us=int(1e6 / hz), driver=driver, quiet=servos.lock if servos is not None and turns else None)
    imu = make(**kw) if make else Imu(R, **kw)
    ages, stop = [], threading.Event()

    def watch():
        while not stop.wait(0.01):
            ages.append(max(imu.ages()))

    try:
        t0 = time.monotonic()
        while not np.isfinite(imu.age()) and time.monotonic() - t0 < 5:      # opening the chip
            time.sleep(0.02)
        opened = np.isfinite(imu.age())
        imu.bad_reads, imu.chip_resets, opens = 0, 0, imu.opens
        imu.error_types.clear()
        imu.recent_errors.clear()
        imu.gaps.clear()
        threading.Thread(target=watch, daemon=True).start()
        bus = None
        if servos is None:
            time.sleep(seconds)
        else:
            bus = bus_phase(servos, port, seconds, label or "", after_read=imu.turn if turns else None)
        stop.set()
        a = np.asarray([x if np.isfinite(x) else 99 for x in ages])
        return {"phase": label or f"imu {hz:g} Hz", "asked_hz": hz, "driver": driver, "turns": turns, "opened": bool(opened),
                "measured_hz": round(imu.rate_hz(), 1), "note": imu.report_note, "bad_reads": imu.bad_reads,
                "error_types": dict(imu.error_types), "recent_errors": list(imu.recent_errors)[-20:],
                "chip_resets": imu.chip_resets, "reopens": imu.opens - opens, "error_now": imu.error,
                "poll_ms": {"p50": pct(list(imu.poll_ms), 50), "p95": pct(list(imu.poll_ms), 95),
                            "max": pct(list(imu.poll_ms), 100)},
                "gaps_over_50ms": list(imu.gaps), "age_p50_s": pct(a, 50), "age_p99_s": pct(a, 99),
                "age_max_s": pct(a, 100),
                "stale_fraction_over_0.1s": round(float((a > 0.1).mean()), 4) if len(a) else None, "bus": bus}
    finally:
        stop.set()
        imu.close()
        time.sleep(0.3)


WHY = [("IMU alone, direct", "direct", False, False), ("IMU + servo replies, whenever, direct", "direct", True, False),
       ("IMU + servo replies, in turns, direct", "direct", True, True),
       ("IMU alone, Adafruit's driver", "library", False, False),
       ("IMU + servo replies, whenever, Adafruit's driver (14 Dec)", "library", True, False)]


def verdict(phases):
    """What the five phases leave as the cause, and the next step. Counts of bad reads; a phase that never opened the
    chip counts as bad."""
    bad = {p["phase"]: p["bad_reads"] + (0 if p["opened"] else 1) for p in phases}
    alone, whenever, turns, lib_alone, lib_both = (bad[w[0]] for w in WHY)
    out = []
    if any(p["chip_resets"] for p in phases):
        out.append("the IMU restarted by itself: its 3.3 V dips. Look at the 3.3 V and ground at the bonnet, not at the I2C clock")
    if turns and not alone:
        out.append("errors only while servos reply, even in turns: the servo link still reaches the I2C wires: USB cable (plan, step 4)")
    if alone:
        out.append("errors with the servo bus silent: the I2C link itself: 100 kHz, then the software bus (plan, step 3)")
    if not alone and not turns and whenever:
        out.append("the servos' reply burst upsets the IMU: taking turns, which the runtime does now, fixes it")
    if not alone and not whenever and not turns and (lib_alone or lib_both):
        out.append("Adafruit's driver was the cause: the runtime's direct reader fixes it")
    if not any(bad.values()) and not out:
        out.append("no IMU error in any phase with torque off: what is left needs torque on (the 2-minute hold decides)")
    return out


def line(ph):
    bus = ph.get("bus")
    return (f"{ph['phase']:58s} {ph['measured_hz']:5.1f} Hz  bad reads {ph['bad_reads']:3d} {ph['error_types'] or ''}  "
            f"restarts {ph['chip_resets']}  poll p50/p95 {ph['poll_ms']['p50']}/{ph['poll_ms']['p95']} ms  age p50/max "
            f"{ph['age_p50_s']}/{ph['age_max_s']} s" + (
                f"  | bus: misses {sum(bus['misses_by_id'].values())}, errors {bus['bus_errors']}, late reads used "
                f"{bus['late_reads_used']}, read p99 {bus['read_ms']['p99']} ms" if bus else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--imu-hz", type=float, nargs="+", default=[50])
    ap.add_argument("--only", choices=["system", "bus", "why", "imu"], nargs="+")
    ap.add_argument("--port", help="the servo port (default: calibration.json's; e.g. /dev/ttyACM0 for USB)")
    a = ap.parse_args()
    only = set(a.only or ["system", "bus", "why", "imu"])
    if sh("pgrep -f '[s]erver.py'"):
        sys.exit("the runtime (server.py) is running: stop it first, the bus takes one user")
    cal = json.loads((HERE / "calibration.json").read_text())
    robot = json.loads((HERE / "robot.json").read_text())
    report = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a)}
    if "system" in only:
        report["system"] = system()
        print("system:", json.dumps({k: report["system"][k] for k in ("model", "serial0", "i2c_clock_hz",
                                                                      "governors", "throttled", "temp")}))
        for f in report["system"]["flags"]:
            print("  FLAG:", f)
    if only & {"bus", "why", "imu"}:
        import hd1910 as hd
        from hardware import Servos
        bus = hd.Bus.open(a.port or cal["port"], timeout=0.002)
        bus.port.write_timeout = 0.02
        port = TimedPort(bus.port)
        bus.port = port
        s = Servos(bus, robot["joints"], cal["joints"])
        on = s.torque_mismatches(False)
        if on:
            sys.exit(f"torque is on at IDs {on}: diag.py only runs with every servo off")
    if "bus" in only:
        report["bus"] = [bus_phase(s, port, a.seconds, "bus alone")]
        stop = threading.Event()
        threading.Thread(target=hog, args=(stop,), daemon=True).start()
        report["bus"].append(bus_phase(s, port, a.seconds, "bus + busy Python thread"))
        stop.set()
        sys.setswitchinterval(0.0005)
        stop = threading.Event()
        threading.Thread(target=hog, args=(stop,), daemon=True).start()
        report["bus"].append(bus_phase(s, port, a.seconds, "bus + busy thread, switch interval 0.5 ms"))
        stop.set()
        sys.setswitchinterval(0.005)
        for ph in report["bus"]:
            print(f"{ph['phase']:44s} frames {ph['frames']:5d}  whole-bus misses {ph['whole_bus_misses']:3d}  "
                  f"misses {sum(ph['misses_by_id'].values()):4d} {ph['misses_by_id'] or ''}  errors {ph['bus_errors']}  "
                  f"read p99 {ph['read_ms']['p99']} max {ph['read_ms']['max']} ms  write max {ph['write_ms']['max']} ms "
                  f"(>5 ms: {ph['write_ms']['over_5ms']})  late {ph['late_frames']}")
            if ph["miss_patterns"]:
                print(f"    {'':40s} together: {ph['miss_patterns']}  first in read order: "
                      f"{ph['first_missing_in_read_order']}")
    sys.setswitchinterval(0.0005)                           # from here on as the runtime sets it
    if "why" in only:
        report["why"] = []
        for label, driver, together, turns in WHY:
            ph = imu_phase(cal["imu"]["R"], 100, a.seconds, label=label, driver=driver, servos=s if together else None,
                           port=port, turns=turns)
            report["why"].append(ph)
            print(line(ph))
        report["verdict"] = verdict(report["why"])
        for v in report["verdict"]:
            print("  =>", v)
    if "imu" in only:
        report["imu"] = []
        for hz in a.imu_hz:
            ph = imu_phase(cal["imu"]["R"], hz, a.seconds, label=f"as the runtime runs, {hz:g} Hz", servos=s, port=port,
                           turns=True)
            ph["pass"] = bool(ph["opened"] and not ph["bad_reads"] and not ph["bus"]["misses_by_id"] and ph["age_max_s"] < 0.1)
            report["imu"].append(ph)
            print(line(ph), " PASS" if ph["pass"] else " FAIL")
    out = HERE / "logs" / f"diag_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("written:", out)


if __name__ == "__main__":
    main()
