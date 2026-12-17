"""Bench setup of Harambot's Feetech HD-1910-C001 servos, one at a time, before assembly.

Waveshare Bus Servo Adapter (A), jumper on B (USB), one servo on the bus, servo power from the bench supply.
The USB bench defaults to the factory baud rate. On the robot, use `--port /dev/serial0` for the Pi's configured
baud rate. `--baud` overrides either default. The serial setup uses the standard library.

    python servo_bench.py scan                     # who is on the bus (read-only)
    python servo_bench.py info   [--id 1]          # model, firmware, voltage, temperature, position (read-only)
    python servo_bench.py set-id 14 [--id 1]       # give the only servo on the bus its Harambot ID
    python servo_bench.py center [--id 14]         # torque on, move to 2048 (the CAD's zero), hold it there
    python servo_bench.py move 45 [--by] [--speed 20]  # slowly to +45 deg from centre (--by: from where it is)
    python servo_bench.py sweep 30 [--cycles 3] [--speed 20]  # back and forth +-30 deg about centre, in joint limits
    python servo_bench.py calibrate --id 14        # joint held in its CAD zero pose, torque off: set the servo's offset
    python servo_bench.py release [--id 14]        # torque off

Registers are Feetech's STS/SMS memory table (ID 5, lock 55, torque 40, goal position 42, present position 56,
voltage 62, temperature 63). The HD-1910 is assumed to share it: `info` reads it back so a mismatch shows before
anything is written. Limb IDs are the ones measured on the assembled robot.
"""

from __future__ import annotations

import argparse
import array
import fcntl
import glob
import json
import os
import select
import sys
import termios
import time
from pathlib import Path

BAUD = 1_000_000  # Feetech factory default
PI_BAUD = 500_000
PI_UART = "/dev/serial0"
IOSSIOSPEED = 0x80045402  # macOS: set an arbitrary baud rate
TCGETS2, TCSETS2 = 0x802C542A, 0x402C542B  # Linux termios2 on the Pi
BOTHER = 0x1000  # Linux: use the speeds stored in termios2

PING, READ, WRITE = 0x01, 0x02, 0x03
REG_FW_MAJOR, REG_MODEL, REG_ID, REG_BAUD = 0, 3, 5, 6
REG_MIN_ANGLE, REG_MAX_ANGLE = 9, 11
REG_TORQUE, REG_GOAL_POS, REG_LOCK = 40, 42, 55
REG_POS, REG_SPEED, REG_LOAD, REG_VOLT, REG_TEMP, REG_MOVING = 56, 58, 60, 62, 63, 66
CENTER = 2048
# move's ramp: below 0.1 deg/s the 0.088 deg encoder steps come minutes apart; 400 deg/s is about the HD-1910's
# no-load speed (datasheet 73 rpm = 438 deg/s), so asking for more just lets the servo lag its target.
MIN_SPEED, MAX_SPEED = 0.1, 400.0

HARAMBOT_IDS = {
    10: "right hip roll", 11: "right hip pitch", 12: "right knee", 13: "right ankle", 14: "right hip yaw",
    20: "left hip roll", 21: "left hip pitch", 22: "left knee", 23: "left ankle", 24: "left hip yaw",
    30: "right shoulder pitch", 31: "right shoulder roll", 32: "right elbow",
    40: "left shoulder pitch", 41: "left shoulder roll", 42: "left elbow",
    50: "neck yaw", 51: "neck pitch", 52: "neck roll",
}
# Each joint's safe travel either side of centre, in degrees: the smaller side of its JOINT_LIMITS range
# (mico_robot.py / the MJCF), since which way the servo turns for + is not mapped yet. sweep stays inside it.
SAFE_DEG = {
    10: 15, 20: 15,  # hip roll -0.27..0.28 rad
    11: 108, 21: 108,  # hip pitch -2.35..1.9
    12: 114, 22: 114,  # knee +-2.0
    13: 100, 23: 100,  # ankle +-1.75
    14: 80, 24: 80,  # hip yaw +-1.4
    30: 177, 40: 177,  # shoulder pitch +-3.1
    31: 34, 41: 34,  # shoulder roll -0.6..3.0
    32: 126, 42: 126,  # elbow +-2.2
    50: 128,  # neck yaw +-2.25
    51: 55,  # neck pitch -0.96..1.065
    52: 34,  # neck roll +-0.6
}
# The larger side of each range, for the seam check in `calibrate` (the worst case while the sign is unmapped).
FAR_DEG = {10: 16, 20: 16, 11: 135, 21: 135, 12: 115, 22: 115, 13: 100, 23: 100, 14: 80, 24: 80,
           30: 178, 40: 178, 31: 172, 41: 172, 32: 126, 42: 126, 50: 129, 51: 61, 52: 34}
HALF_TOOTH = 82  # steps: half of the 25-tooth spline's 14.4 deg; a larger offset means the horn is a tooth off

# Mounting offsets: position (steps) the servo reads with its joint at the CAD's zero pose, minus 2048.
# Measured by `calibrate` with the joint held in that pose; the robot's software subtracts them.
CALIBRATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


def load_calibration() -> dict:
    try:
        with open(CALIBRATION) as f:
            return json.load(f)
    except FileNotFoundError:
        return {"note": "servo position minus 2048 with each joint in the CAD's zero pose (servo_bench.py calibrate)",
                "offsets": {}}


def save_calibration(cal: dict):
    with open(CALIBRATION, "w") as f:
        json.dump(cal, f, indent=2, sort_keys=True)
        f.write("\n")


def pi_baud() -> int:
    config = Path.home() / "harambot" / "out_robot" / "robot.json"
    try:
        with config.open() as file:
            return int(json.load(file)["servo"]["baud"])
    except FileNotFoundError:
        return PI_BAUD


def linux_uart_settings(fd: int) -> array.array:
    settings = array.array("I", [0] * 11)
    fcntl.ioctl(fd, TCGETS2, settings, True)
    return settings


def configure_uart(fd: int, baud: int) -> None:
    """Set raw 8N1 and support arbitrary baud rates on the Pi and macOS."""
    darwin = sys.platform == "darwin"
    speed = None if darwin else getattr(termios, f"B{baud}", None)
    if speed is None and not (darwin or sys.platform == "linux"):
        raise ValueError(f"Unsupported baud rate {baud} on {sys.platform}")

    attrs = termios.tcgetattr(fd)
    attrs[:4] = [0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0]
    attrs[4] = attrs[5] = termios.B9600 if speed is None else speed
    attrs[6][termios.VMIN] = attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    if darwin:
        fcntl.ioctl(fd, IOSSIOSPEED, array.array("I", [baud]))
    elif speed is None:
        # The Pi's Linux termios2 layout has c_cflag at word 2 and the speeds at words 9 and 10.
        settings = linux_uart_settings(fd)
        settings[2] = (settings[2] & ~termios.CBAUD) | BOTHER
        settings[9] = settings[10] = baud
        fcntl.ioctl(fd, TCSETS2, settings)


class Bus:
    def __init__(self, port: str, baud: int = BAUD):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            configure_uart(self.fd, baud)
            termios.tcflush(self.fd, termios.TCIOFLUSH)
        except BaseException:
            os.close(self.fd)
            raise

    def close(self):
        os.close(self.fd)

    def _read(self, n: int, deadline: float) -> bytes:
        out = b""
        while len(out) < n:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                break
            out += os.read(self.fd, n - len(out))
        return out

    def transact(self, sid: int, instr: int, params: bytes = b"", timeout: float = 0.02):
        """Send one packet; return (error byte, params) of the reply, or None if nobody answered."""
        body = bytes([sid, len(params) + 2, instr]) + params
        packet = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
        termios.tcflush(self.fd, termios.TCIFLUSH)
        os.write(self.fd, packet)
        deadline = time.monotonic() + timeout
        buf = b""
        while True:  # find a reply header from this ID, skipping an echo of our own packet
            buf += self._read(1, deadline)
            if not buf or time.monotonic() > deadline and len(buf) < 4:
                return None
            if buf.startswith(packet):
                buf = buf[len(packet):]
                continue
            i = buf.find(b"\xff\xff")
            if i < 0 or len(buf) < i + 4:
                if time.monotonic() > deadline:
                    return None
                continue
            rid, length = buf[i + 2], buf[i + 3]
            if rid != sid or length < 2:
                buf = buf[i + 1:]
                continue
            rest = buf[i + 4:] + self._read(length - len(buf[i + 4:]), deadline)
            if len(rest) < length:
                return None
            err, data, chk = rest[0], rest[1:length - 1], rest[length - 1]
            if chk != ~(rid + length + err + sum(data)) & 0xFF:
                raise IOError("bad checksum from ID %d" % sid)
            return err, data

    def ping(self, sid: int) -> bool:
        return self.transact(sid, PING) is not None

    def read(self, sid: int, reg: int, n: int) -> bytes:
        r = self.transact(sid, READ, bytes([reg, n]))
        if r is None:
            raise IOError("ID %d did not answer" % sid)
        return r[1]

    def write(self, sid: int, reg: int, data: bytes):
        r = self.transact(sid, WRITE, bytes([reg]) + data)
        if r is None:
            raise IOError("ID %d did not acknowledge the write" % sid)
        if r[0]:
            print("  warning: ID %d status error 0x%02x" % (sid, r[0]))

    def u16(self, sid: int, reg: int) -> int:
        b = self.read(sid, reg, 2)
        return b[0] | b[1] << 8

    def s16(self, sid: int, reg: int) -> int:  # Feetech sign-magnitude, sign in bit 15
        v = self.u16(sid, reg)
        return -(v & 0x7FFF) if v & 0x8000 else v


def find_port() -> str:
    ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.wchusbserial*") + glob.glob("/dev/ttyUSB*")
                   + glob.glob("/dev/ttyACM*"))
    if len(ports) != 1:
        sys.exit("found %s; pass --port" % (ports or "no USB serial port"))
    return ports[0]


def scan(bus: Bus, full: bool = True) -> list[int]:
    """Ping IDs; each silent one costs the 20 ms timeout, so a full scan (0..253) takes about 5 s.
    full=False pings only the factory ID 1 and Harambot's 19 (about 0.4 s)."""
    ids = range(254) if full else [1] + sorted(HARAMBOT_IDS)
    return [i for i in ids if bus.ping(i)]


def info(bus: Bus, sid: int):
    major, minor = bus.read(sid, REG_FW_MAJOR, 2)
    pos = bus.u16(sid, REG_POS)
    print("ID %d  %s" % (sid, HARAMBOT_IDS.get(sid, "(not a Harambot ID)")))
    print("  model %d, firmware %d.%d" % (bus.u16(sid, REG_MODEL), major, minor))
    print("  ID register %d, baud code %d" % (bus.read(sid, REG_ID, 1)[0], bus.read(sid, REG_BAUD, 1)[0]))
    print("  angle limits %d..%d" % (bus.u16(sid, REG_MIN_ANGLE), bus.u16(sid, REG_MAX_ANGLE)))
    print("  voltage %.1f V, temperature %d C" % (bus.read(sid, REG_VOLT, 1)[0] / 10, bus.read(sid, REG_TEMP, 1)[0]))
    print("  torque %s, lock %d" % ("on" if bus.read(sid, REG_TORQUE, 1)[0] else "off", bus.read(sid, REG_LOCK, 1)[0]))
    raw = bus.u16(sid, REG_LOAD)  # 0.1 % of max PWM, direction in bit 10 (Feetech STS)
    load = -(raw & 0x3FF) if raw & 0x400 else raw & 0x3FF
    print("  position %d (%+.1f deg from centre), load %+.1f %%" % (pos, (pos - CENTER) * 360 / 4096, load / 10))
    ofs = read_offset(bus, sid)
    off = load_calibration()["offsets"].get(str(sid))
    print("  servo offset register %+d steps%s" % (ofs, "" if not off else "; joint at %+.1f deg from its zero pose" %
                                                    ((pos - CENTER - off["steps"]) * 360 / 4096)))
    if off and off.get("servo_offset") is not None and off["servo_offset"] != ofs:
        print("  WARNING: calibration.json has servo offset %+d, the servo %+d" % (off["servo_offset"], ofs))


def set_id(bus: Bus, old: int, new: int):
    present = scan(bus, full=False)
    if present != [old]:
        sys.exit("need exactly one servo on the bus at ID %d; found %s" % (old, present))
    if new not in HARAMBOT_IDS:
        sys.exit("%d is not a Harambot ID: %s" % (new, sorted(HARAMBOT_IDS)))
    bus.write(old, REG_LOCK, b"\x00")  # unlock EEPROM
    bus.write(old, REG_ID, bytes([new]))  # the reply comes from the old ID
    time.sleep(0.05)
    if not bus.ping(new):
        sys.exit("no answer at ID %d after the write" % new)
    bus.write(new, REG_LOCK, b"\x01")  # lock EEPROM: the ID survives a power cycle
    print("ID %d -> %d (%s). Write %d on the case." % (old, new, HARAMBOT_IDS[new], new))


def center(bus: Bus, sid: int):
    bus.write(sid, REG_TORQUE, b"\x01")
    bus.write(sid, REG_GOAL_POS, bytes([CENTER & 0xFF, CENTER >> 8]))
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3:
        time.sleep(0.05)
        pos = bus.u16(sid, REG_POS)
        if abs(pos - CENTER) <= 4 and not bus.read(sid, REG_MOVING, 1)[0]:
            break
    print("ID %d at %d (%+.2f deg from centre), torque on: it holds there for fitting the horn." %
          (sid, pos, (pos - CENTER) * 360 / 4096))


def move(bus: Bus, sid: int, deg: float, relative: bool, speed: float):
    """Ramp the goal in software at `speed` deg/s (no reliance on the speed register), then hold."""
    start = bus.u16(sid, REG_POS)
    goal = start + deg * 4096 / 360 if relative else CENTER + deg * 4096 / 360
    if not 0 <= goal <= 4095:
        print("  warning: %+.1f deg from centre is past the servo's range (-180..+180 deg from centre, 0..4095); "
              "stopping at the end. Turn back with a negative value." % ((goal - CENTER) * 360 / 4096))
    goal = int(round(min(max(goal, 0), 4095)))
    span = goal - start
    steps_per_s = speed * 4096 / 360
    duration = abs(span) / steps_per_s
    print("ID %d: %d -> %d (%+.1f deg from centre), %.1f s at %.0f deg/s" %
          (sid, start, goal, (goal - CENTER) * 360 / 4096, duration, speed))
    bus.write(sid, REG_GOAL_POS, bytes([start & 0xFF, start >> 8]))  # hold where it is before torque comes on
    bus.write(sid, REG_TORQUE, b"\x01")
    t0 = time.monotonic()
    while True:
        f = min((time.monotonic() - t0) / duration, 1.0) if duration > 0 else 1.0
        p = int(round(start + span * f))
        bus.write(sid, REG_GOAL_POS, bytes([p & 0xFF, p >> 8]))
        if f >= 1.0:
            break
        time.sleep(0.02)
    time.sleep(0.3)
    pos = bus.u16(sid, REG_POS)
    print("  at %d (%+.1f deg from centre), torque on: `release` to let go." % (pos, (pos - CENTER) * 360 / 4096))


REG_OFFSET = 31  # position correction, EEPROM; sign in bit 15 on the HD-1910 (bit 11, as on STS, is read as 2048+)
MAX_OFFSET = 2047  # steps


def read_offset(bus: Bus, sid: int) -> int:
    v = bus.u16(sid, REG_OFFSET)
    return -(v & 0x7FFF) if v & 0x8000 else v


def write_offset(bus: Bus, sid: int, off: int):
    enc = (abs(off) & 0x7FFF) | (0x8000 if off < 0 else 0)
    bus.write(sid, REG_LOCK, b"\x00")
    bus.write(sid, REG_OFFSET, bytes([enc & 0xFF, enc >> 8]))
    bus.write(sid, REG_LOCK, b"\x01")
    time.sleep(0.05)
    if read_offset(bus, sid) != off:
        sys.exit("ID %d: offset register reads %d after writing %d" % (sid, read_offset(bus, sid), off))


def calibrate(bus: Bus, sid: int):
    """With the joint held in its CAD zero pose (torque off), shift the servo's own position offset (register 31)
    so it reads 2048 there: the firmware then controls about that zero and the 0/4095 seam lands opposite it.
    The servo reports raw position minus the offset. Recorded in calibration.json too."""
    if sid not in HARAMBOT_IDS:
        sys.exit("ID %d is not a Harambot ID" % sid)
    if bus.read(sid, REG_TORQUE, 1)[0]:
        sys.exit("ID %d has torque on: run release, hold the joint in its zero pose, then calibrate" % sid)
    old = read_offset(bus, sid)
    pos = bus.u16(sid, REG_POS)
    err = pos - CENTER
    if err > 2048:
        err -= 4096
    elif err < -2048:
        err += 4096
    if pos > 4095:
        sys.exit("ID %d reads %d, past the 0/4095 seam (it counts on after power-up): hold the joint at zero, "
                 "unplug the servo's cable, plug it back and calibrate again" % (sid, pos))
    new = old + err
    if new > 2048:  # the offset works modulo a turn: take the equivalent inside the register's range
        new -= 4096
    elif new < -2048:
        new += 4096
    deg = new * 360 / 4096
    print("ID %d (%s): reads %d with offset %+d; mounting offset %+d steps (%+.1f deg)" %
          (sid, HARAMBOT_IDS[sid], pos, old, new, deg))
    if abs(new) > MAX_OFFSET:
        sys.exit("  not written: past the register's +-%d steps. Re-fit the horn (center, then a tooth over)." % MAX_OFFSET)
    if abs(new) > HALF_TOOTH:
        print("  note: more than half a tooth (%d steps); the horn is about %d tooth/teeth off (fixed in the servo)" %
              (HALF_TOOTH, round(abs(deg) / 14.4)))
    write_offset(bus, sid, new)
    print("  servo offset register set to %+d: it now reads %d here (seam opposite the zero pose)" %
          (new, bus.u16(sid, REG_POS)))
    cal = load_calibration()
    cal["offsets"].setdefault(str(sid), {}).update(joint=HARAMBOT_IDS[sid], servo_offset=new, steps=0,
                                                 deg=round(deg, 2), measured=time.strftime("%Y-%m-%d %H:%M"))
    save_calibration(cal)
    print("  recorded in %s" % os.path.relpath(CALIBRATION))


def sweep(bus: Bus, sid: int, amplitude: float, cycles: int, speed: float):
    """Back and forth amplitude degrees either side of the joint's zero, `cycles` times, then back to zero.
    The zero is the calibrated one (calibration.json) once the joint is calibrated, else the servo's centre."""
    limit = SAFE_DEG.get(sid)
    if limit is None:
        sys.exit("ID %d has no joint limits here; give it its Harambot ID first" % sid)
    if amplitude > limit:
        sys.exit("ID %d (%s) is safe to +-%d deg from zero; asked for +-%g" % (sid, HARAMBOT_IDS[sid], limit, amplitude))
    cal = load_calibration()["offsets"].get(str(sid))
    zero = cal["steps"] * 360 / 4096 if cal else 0.0
    print("ID %d (%s): +-%g deg about its %s, %d cycles at %g deg/s. Ctrl-C stops and holds." %
          (sid, HARAMBOT_IDS[sid], amplitude, "calibrated zero (%+.1f deg)" % zero if cal else "centre",
           cycles, speed))
    try:
        move(bus, sid, zero, False, speed)
        for i in range(cycles):
            print("cycle %d/%d" % (i + 1, cycles))
            move(bus, sid, zero + amplitude, False, speed)
            move(bus, sid, zero - amplitude, False, speed)
        move(bus, sid, zero, False, speed)
    except KeyboardInterrupt:
        pos = bus.u16(sid, REG_POS)
        bus.write(sid, REG_GOAL_POS, bytes([pos & 0xFF, pos >> 8]))
        print("\nstopped at %d (%+.1f deg from centre), holding" % (pos, (pos - CENTER) * 360 / 4096))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["scan", "info", "set-id", "center", "move", "sweep", "calibrate", "release"])
    ap.add_argument("value", nargs="?", help="set-id: the servo's new Harambot ID; move: degrees; sweep: amplitude in degrees (default 30)")
    ap.add_argument("--id", type=int, default=None, help="servo to talk to (default: the only one on the bus)")
    ap.add_argument("--by", action="store_true", help="move: turn by that many degrees from where it is")
    ap.add_argument("--speed", type=float, default=20.0, help="move: deg/s (default 20)")
    ap.add_argument("--cycles", type=int, default=3, help="sweep: how many back-and-forths (default 3)")
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", type=int, help="baud rate (defaults to the Pi configuration on serial0, or 1000000 over USB)")
    a = ap.parse_args()
    a.new_id = int(a.value) if a.command == "set-id" and a.value is not None else None
    port = a.port or find_port()
    baud = a.baud
    if baud is None:
        baud = pi_baud() if os.path.realpath(port) == os.path.realpath(PI_UART) else BAUD
    bus = Bus(port, baud)
    try:
        if a.command == "scan":
            found = scan(bus)
            print("servos at IDs:", found or "none (check power, ground, baud and adapter jumper A for UART or B for USB)")
            return
        sid = a.id
        if sid is None:
            found = scan(bus, full=False)
            if len(found) != 1:
                sys.exit("found %s at ID 1 or Harambot IDs; pass --id, or run scan for the full bus" % found)
            sid = found[0]
        if a.command == "info":
            info(bus, sid)
        elif a.command == "set-id":
            if a.new_id is None:
                sys.exit("set-id needs the new ID")
            set_id(bus, sid, a.new_id)
        elif a.command == "center":
            center(bus, sid)
        elif a.command == "move":
            if a.value is None:
                sys.exit("move needs degrees, e.g. move 45 (from centre) or move 45 --by (from where it is)")
            if not MIN_SPEED <= a.speed <= MAX_SPEED:
                sys.exit("--speed must be %g..%g deg/s" % (MIN_SPEED, MAX_SPEED))
            move(bus, sid, float(a.value), a.by, a.speed)
        elif a.command == "sweep":
            if not MIN_SPEED <= a.speed <= MAX_SPEED:
                sys.exit("--speed must be %g..%g deg/s" % (MIN_SPEED, MAX_SPEED))
            sweep(bus, sid, float(a.value) if a.value is not None else 30.0, a.cycles, a.speed)
        elif a.command == "calibrate":
            calibrate(bus, sid)
        elif a.command == "release":
            bus.write(sid, REG_TORQUE, b"\x00")
            print("ID %d torque off" % sid)
    finally:
        bus.close()


if __name__ == "__main__":
    main()
