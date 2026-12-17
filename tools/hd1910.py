"""Feetech HD-1910-C001 servos on the bench, from a Mac (elsewhere, give --port): find, number, set up, zero and limit them through a
USB bus adapter (the Waveshare Bus Servo Adapter (A) here). Feetech's own FD software is Windows only. Written for
Snappy v1 (robots/crab-hd1910-hang/docs/servo_calibration.md walks through it: A7 the IDs, C4 the zero, C6 the limits);
nothing in it is particular to one robot.

Any Python with pyserial runs it (BAM's environment has it; else `pip install pyserial`). An alias saves typing:

    alias hd="$HOME/Documents/ftservo-bam/.venv/bin/python $HOME/Documents/robotics/tools/hd1910.py"

    hd ports
    hd scan
    hd info 1
    hd set-id 1 21                     # a new servo is ID 1: one on the bus at a time
    hd setup 21                        # D = 0 kept in EEPROM; checks mode and P
    hd torque off 20 21 22
    hd zero 20 21 22                   # this position reads 2048 from now on
    hd zero 21 --pose 2061             # the pose that read 2061 (held with the torque on) reads 2048 from now on;
                                       # a held joint lets go for about 50 ms and holds again where it was
    hd watch 20 21 22
    hd goto 21 --rad 0.2               # torque limited to 30 % unless --limit
    hd limits 21 -0.85 1.35 --dir 1
    hd limits 11 -4.725 1.375 --dir 1 --mid 3140    # a range too wide for 2048 at its zero
    hd selftest                        # no servo needed

Every EEPROM write (ID, D, limits) and every zero is made with the torque off: firmware 3.46 takes a write made with
the torque on and reads it back, but loses it at power-off (found 2026-11-19).

The port: --port, else $HD1910_PORT, else the one USB serial port found. 1 Mbps, the servos' default.

The protocol is Feetech's (FF FF id length instruction parameters checksum). The registers are Feetech's HLS memory
table as the Microduck clone's HD-1910 tool lists it (github.com/fanhao375/microduck-replica,
tools/FeeTech_HD1910M_Servo/src/registers.rs, read 2026-10-28; Feetech's table is on doc.feetech.cn): EEPROM 5-39,
kept over power-off only when written with the lock (55) open; RAM 40-55, copied from EEPROM at power-up; feedback
56-75. Positions are 0-4095 for one turn, 2048 the middle; 2-byte values little-endian, signed ones sign-magnitude
(bit 15). The clone found on firmware 3.46: the old centring (128 written to 40) is ignored though the servo answers
OK, the 0x0B instruction works; and the factory EEPROM holds P 32, D 40, I 0, torque limit 1000.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

BAUD = 1_000_000
PING, READ, WRITE, REBOOT, CALIBRATE = 0x01, 0x02, 0x03, 0x08, 0x0B
# memory table (address, bytes)
FW_MAJOR, FW_MINOR = (0, 1), (1, 1)
ID, MIN_ANGLE, MAX_ANGLE, MAX_TORQUE = (5, 1), (9, 2), (11, 2), (16, 2)
EE_P, EE_D, EE_I, OFFSET, MODE = (21, 1), (22, 1), (23, 1), (31, 2), (33, 1)
TORQUE, GOAL, TORQUE_LIMIT, KP, KD, LOCK = (40, 1), (42, 2), (48, 2), (50, 1), (51, 1), (55, 1)
POS, SPEED, LOAD, VOLT, TEMP, STATUS, CURRENT = (56, 2), (58, 2), (60, 2), (62, 1), (63, 1), (65, 1), (69, 2)
COUNTS_PER_RAD = 4096 / (2 * math.pi)
MID = 2048


def checksum(body):
    return (~sum(body)) & 0xFF


def packet(sid, instruction, params=()):
    body = [sid, len(params) + 2, instruction, *params]
    return bytes([0xFF, 0xFF, *body, checksum(body)])


def to_word(v, sign_bit=15):
    """A signed value as the servo stores it: magnitude, the sign in sign_bit."""
    return (-v) | (1 << sign_bit) if v < 0 else v


def from_word(w, sign_bit=15):
    return -(w & ((1 << sign_bit) - 1)) if w & (1 << sign_bit) else w


class ServoError(RuntimeError):
    pass


class Bus:
    """One half-duplex Feetech bus. `port` is anything with write(), read(n), reset_input_buffer() (a pyserial port)."""

    def __init__(self, port):
        self.port = port
        self.warned = set()

    @classmethod
    def open(cls, name=None, timeout=0.02):
        import serial                                   # pyserial: only needed with a servo on the line
        return cls(serial.Serial(name or find_port(), BAUD, timeout=timeout))

    def _status(self, sid):
        """Read one status packet: FF FF id length error params checksum."""
        buf = b""
        t_end = time.monotonic() + 0.1
        while time.monotonic() < t_end:
            buf += self.port.read(64)
            i = buf.find(b"\xff\xff")
            while i >= 0 and len(buf) >= i + 4 and buf[i + 2] == 0xFF:   # a third FF: the header starts one later
                i += 1
            if i >= 0 and len(buf) >= i + 4:
                n = buf[i + 3]
                if len(buf) >= i + 4 + n:
                    pkt = buf[i + 2:i + 4 + n]          # id, length, error, params..., checksum
                    if checksum(pkt[:-1]) != pkt[-1]:
                        raise ServoError(f"ID {sid}: bad checksum in {pkt.hex(' ')}")
                    if pkt[0] != sid:
                        raise ServoError(f"ID {sid}: the answer came from ID {pkt[0]} (two servos on one ID?)")
                    return pkt[2], bytes(pkt[3:-1])
        raise ServoError(f"ID {sid}: no answer")

    def call(self, sid, instruction, params=(), answer=True):
        self.port.reset_input_buffer()
        self.port.write(packet(sid, instruction, params))
        if not answer:
            return 0, b""
        err, data = self._status(sid)
        if err & 0x7F and sid not in self.warned:
            # the error byte: bit 0 voltage, 1 encoder, 2 overheat, 3 overcurrent, 5 overload (Feetech's table); told
            # once, not raised, so a servo with a latched fault can still be read (info shows its status register)
            self.warned.add(sid)
            print(f"WARNING: ID {sid} reports error flags 0x{err:02x} (bit 0 voltage, 1 encoder, 2 overheat, "
                  f"3 overcurrent, 5 overload)", file=sys.stderr)
        return err, data

    def ping(self, sid):
        try:
            self.call(sid, PING)
            return True
        except ServoError as e:
            if "no answer" in str(e):
                return False
            raise

    def read(self, sid, reg, signed=False):
        addr, size = reg
        _, data = self.call(sid, READ, (addr, size))
        if len(data) != size:
            raise ServoError(f"ID {sid}: asked {size} bytes at {addr}, got {len(data)}")
        v = data[0] if size == 1 else data[0] | data[1] << 8
        return from_word(v) if signed else v

    def write(self, sid, reg, value):
        addr, size = reg
        v = to_word(value) if value < 0 else value
        data = (v & 0xFF,) if size == 1 else (v & 0xFF, v >> 8 & 0xFF)
        self.call(sid, WRITE, (addr, *data))

    def write_eeprom(self, sid, items):
        """EEPROM values that stay over power-off: the torque off, the lock opened, written, closed again (Feetech's
        sequence), the torque back on where it was. With the torque on, firmware 3.46 takes the write and reads it back
        but does not keep it over power-off (the bench servo, 2026-11-19: D 0 written after a test move, D 40 after a
        power-off; written with the torque off, D 0 stayed)."""
        held = self.read(sid, TORQUE) == 1
        if held:
            self.write(sid, TORQUE, 0)
        self.write(sid, LOCK, 0)
        try:
            for reg, value in items:
                if reg == ID:                           # its answer may come from either ID: none is waited for, the
                    self.call(sid, WRITE, (ID[0], value), answer=False)   # new ID is pinged instead
                    time.sleep(0.02)
                    sid = value
                    if not self.ping(sid):
                        raise ServoError(f"no answer on the new ID {sid}")
                else:
                    self.write(sid, reg, value)
        finally:
            self.write(sid, LOCK, 1)
            if held:                                    # hold where it is: no jump to an old goal
                self.write(sid, GOAL, self.read(sid, POS, signed=True))
                self.write(sid, TORQUE, 1)
        return sid

    def calibrate(self, sid, target=None):
        """Feetech's 0x0B: the present position reads `target` (2048 when none) from now on (it rewrites the offset, 31)."""
        params = () if target is None else (target & 0xFF, target >> 8 & 0xFF)
        self.call(sid, CALIBRATE, params)


WCH = 0x1A86            # WCH (QinHeng): the CH343 on the Waveshare bus adapter, and most cheap USB-serial chips
ESPRESSIF = 0x303A      # an ESP32's own USB (JTAG/serial debug unit): never a servo bus


def pick_port(ports):
    """The bus adapter among (device, vid) pairs: USB serial ports only, no Espressif board, a WCH chip first."""
    usb = [(d, v) for d, v in ports if d.startswith("/dev/cu.") and "Bluetooth" not in d
           and ("usb" in d.lower() or "wch" in d.lower()) and v != ESPRESSIF]
    wch = [d for d, v in usb if v == WCH]
    if len(wch) == 1:
        return wch[0]
    if len(usb) == 1:
        return usb[0][0]
    names = ", ".join(d for d, _ in usb) or "none"
    sys.exit(f"{'no' if not usb else len(usb)} USB serial ports that could be the bus adapter ({names}): give --port, "
             f"or set HD1910_PORT")


def find_port():
    name = os.environ.get("HD1910_PORT")
    if name:
        return name
    from serial.tools import list_ports
    return pick_port([(p.device, p.vid) for p in list_ports.comports()])


def deg(raw):
    return (raw - MID) * 360 / 4096


def snapshot(bus, sid):
    return {"pos": bus.read(sid, POS, signed=True), "volt": bus.read(sid, VOLT) / 10, "temp": bus.read(sid, TEMP),
            "current_mA": round(bus.read(sid, CURRENT, signed=True) * 6.5), "status": bus.read(sid, STATUS)}


def cmd_info(bus, a):
    for sid in a.ids:
        r = {k: bus.read(sid, reg) for k, reg in (("fw_major", FW_MAJOR), ("fw_minor", FW_MINOR), ("mode", MODE),
                                                  ("eeprom_P", EE_P), ("eeprom_D", EE_D), ("eeprom_I", EE_I),
                                                  ("min_angle", MIN_ANGLE), ("max_angle", MAX_ANGLE),
                                                  ("max_torque", MAX_TORQUE), ("torque_on", TORQUE),
                                                  ("ram_P", KP), ("ram_D", KD), ("torque_limit", TORQUE_LIMIT))}
        r["offset"] = bus.read(sid, OFFSET, signed=True)
        s = snapshot(bus, sid)
        print(f"ID {sid}: firmware {r['fw_major']}.{r['fw_minor']}, mode {r['mode']} (4 = position PD), "
              f"EEPROM P {r['eeprom_P']} D {r['eeprom_D']} I {r['eeprom_I']} (in use: P {r['ram_P']} D {r['ram_D']}), "
              f"limits {r['min_angle']}..{r['max_angle']}, offset {r['offset']}, max torque {r['max_torque']} "
              f"(in use {r['torque_limit']}), torque {'on' if r['torque_on'] == 1 else 'off'}")
        print(f"       position {s['pos']} ({deg(s['pos']):+.1f} deg from 2048), {s['volt']:.1f} V, {s['temp']} C, "
              f"{s['current_mA']} mA, status 0x{s['status']:02x}")


def cmd_scan(bus, a):
    found = []
    for sid in range(0, a.max + 1):
        if bus.ping(sid):
            found.append(sid)
            print(f"ID {sid}: firmware {bus.read(sid, FW_MAJOR)}.{bus.read(sid, FW_MINOR)}, position "
                  f"{bus.read(sid, POS, signed=True)}, {bus.read(sid, VOLT) / 10:.1f} V", flush=True)
    print(f"{len(found)} servo(s): {found}")


def cmd_set_id(bus, a):
    if not bus.ping(a.old):
        sys.exit(f"nothing answers on ID {a.old}")
    if bus.ping(a.new):
        sys.exit(f"ID {a.new} is taken on this bus")
    bus.write_eeprom(a.old, [(ID, a.new)])
    time.sleep(0.05)
    print(f"ID {a.old} -> {a.new}: {'answers' if bus.ping(a.new) else 'NO ANSWER'} on {a.new}")


def cmd_setup(bus, a):
    """The settings the gym's servo model assumes (gym/robogym/bam.py: a plain P law, no D): D 0 in EEPROM, so it is
    0 after every power-up, and now in RAM. P stays the factory 32 unless --p; the mode must be 4 (position PD)."""
    for sid in a.ids:
        items = [(EE_D, a.d)] + ([(EE_P, a.p)] if a.p is not None else [])
        bus.write_eeprom(sid, items)
        bus.write(sid, KD, a.d)
        if a.p is not None:
            bus.write(sid, KP, a.p)
        mode = bus.read(sid, MODE)
        print(f"ID {sid}: EEPROM D {bus.read(sid, EE_D)}, P {bus.read(sid, EE_P)}; in use D {bus.read(sid, KD)}, "
              f"P {bus.read(sid, KP)}; mode {mode}" + ("" if mode == 4 else "  <- NOT 4: see the tutorial, step A7"))


def cmd_torque(bus, a):
    for sid in a.ids:
        if a.state == "on":
            bus.write(sid, GOAL, bus.read(sid, POS, signed=True))   # hold where it is: no jump to an old goal
            bus.write(sid, TORQUE, 1)
        else:
            bus.write(sid, TORQUE, 0)
        print(f"ID {sid}: torque {a.state}")


def zero_target(before, to=None, pose=None):
    """The reading 0x0B gives the present position: `to` (2048 when None), or, with `pose` (the reading the joint had
    at its zero pose, found with the torque on), the reading that makes that pose read 2048 wherever the joint sagged
    to once the torque went off: every reading shifts by 2048 - pose."""
    if pose is None:
        return to
    target = before - pose + MID
    if not 0 <= target <= 4095:
        sys.exit(f"the pose's reading {pose} is {before - pose:+d} counts from here ({before}): too far, set a rough zero first")
    return target


def cmd_zero(bus, a):
    if a.pose is not None and (len(a.ids) != 1 or a.to is not None):
        sys.exit("--pose is for one servo at a time, without --to")
    for sid in a.ids:
        held = bus.read(sid, TORQUE) == 1
        bus.write(sid, TORQUE, 0)                       # 0x0B writes the offset to EEPROM: kept only with the torque off
        before = bus.read(sid, POS, signed=True)
        target = zero_target(before, a.to, a.pose)
        bus.calibrate(sid, target)
        time.sleep(0.05)
        want = MID if target is None else target
        if held:                                        # back where it was held: `before` reads `want` from now on, so
            bus.write(sid, GOAL, want)                  # the joint returns to it (it let go for about 50 ms)
            bus.write(sid, TORQUE, 1)
        after, off = bus.read(sid, POS, signed=True), bus.read(sid, OFFSET, signed=True)
        ok = abs(after - want) <= 3
        print(f"ID {sid}: read {before} before, {after} after (want {want}), offset register {off}"
              + ("" if ok else "  <- NOT SET: the servo answered but did not take it")
              + ("; holding again" if held else ""))


def cmd_goto(bus, a):
    raw = a.raw if a.raw is not None else round(a.mid + (math.radians(a.deg) if a.deg is not None else a.rad)
                                                * COUNTS_PER_RAD)
    if not 0 <= raw <= 4095:
        sys.exit(f"{raw} is outside 0..4095")
    bus.write(a.id, TORQUE_LIMIT, a.limit)
    bus.write(a.id, GOAL, raw)
    bus.write(a.id, TORQUE, 1)
    t_end = time.monotonic() + a.wait
    while time.monotonic() < t_end:
        time.sleep(0.1)
    s = snapshot(bus, a.id)
    print(f"ID {a.id}: goal {raw} ({deg(raw):+.1f} deg), at {s['pos']} ({deg(s['pos']):+.1f} deg), "
          f"{s['current_mA']} mA, {s['volt']:.1f} V, {s['temp']} C; torque limit {a.limit / 10:.0f} % until power-off")


def cmd_watch(bus, a):
    print("Ctrl-C to stop. ID: raw position, degrees from 2048")
    try:
        while True:
            row = []
            for sid in a.ids:
                p = bus.read(sid, POS, signed=True)
                row.append(f"{sid}: {p:4d} {deg(p):+6.1f}")
            print(("  ".join(row)).ljust(20), end="\r", flush=True)    # short: a line that wraps can't be redrawn
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def joint_counts(lo, hi, direction, mid=MID):
    """A joint's range (rad, the model's) as the servo's min and max angle limits, `mid` (2048) at the joint's zero."""
    a, b = (round(mid + direction * q * COUNTS_PER_RAD) for q in (lo, hi))
    return min(a, b), max(a, b)


def centred_mid(lo, hi, direction):
    """The reading to give a joint's zero so that its range sits in the middle of 0..4095: for a range too wide to fit
    round 2048 (the arms' roll, -4.725..1.375 rad: 3140 with dir +1, 956 with dir -1)."""
    return round(MID - direction * (lo + hi) / 2 * COUNTS_PER_RAD)


def cmd_limits(bus, a):
    mn, mx = joint_counts(a.lo, a.hi, a.dir, a.mid)
    if not (0 <= mn < mx <= 4095):
        c = centred_mid(a.lo, a.hi, a.dir)
        sys.exit(f"{mn}..{mx} is outside 0..4095 with the zero at {a.mid}. Give the joint's zero the reading {c} "
                 f"(at its zero pose: hd zero {a.id} --to {c}), then: hd limits {a.id} {a.lo} {a.hi} --dir {a.dir} "
                 f"--mid {c}")
    bus.write_eeprom(a.id, [(MIN_ANGLE, mn), (MAX_ANGLE, mx)])
    print(f"ID {a.id}: limits {bus.read(a.id, MIN_ANGLE)}..{bus.read(a.id, MAX_ANGLE)} "
          f"(joint {a.lo:+.3f}..{a.hi:+.3f} rad, direction {a.dir:+d})")


class FakeServo:
    """A servo's memory table behind a fake port, for the self-test: answers ping, read, write and 0x0B."""

    def __init__(self, sid=1, pos=3000):
        self.mem = bytearray(87)
        self.mem[ID[0]], self.mem[FW_MAJOR[0]], self.mem[FW_MINOR[0]] = sid, 3, 46
        self.mem[EE_P[0]], self.mem[EE_D[0]], self.mem[MODE[0]], self.mem[LOCK[0]] = 32, 40, 4, 1
        self.mem[KP[0]], self.mem[KD[0]], self.mem[VOLT[0]] = 32, 40, 74
        self.mem[MAX_ANGLE[0]:MAX_ANGLE[0] + 2] = (4095).to_bytes(2, "little")
        self.shaft = pos                                # the encoder's own reading; POS = shaft + offset
        self.saved = set()                              # EEPROM addresses written with the lock open, torque off
        self.rx, self.out = b"", b""
        self._pos()

    def _pos(self):
        off = from_word(int.from_bytes(self.mem[OFFSET[0]:OFFSET[0] + 2], "little"))
        self.mem[POS[0]:POS[0] + 2] = ((self.shaft + off) % 4096).to_bytes(2, "little")

    def reset_input_buffer(self):
        self.out = b""

    def read(self, n):
        d, self.out = self.out[:n], self.out[n:]
        return d

    def write(self, data):
        sid, n, ins = data[2], data[3], data[4]
        params = data[5:3 + n]                          # length counts the instruction and the checksum
        assert checksum(data[2:-1]) == data[-1]
        self._pos()
        if sid != self.mem[ID[0]]:
            return
        if ins == READ:
            body = [sid, params[1] + 2, 0, *self.mem[params[0]:params[0] + params[1]]]
        else:
            if ins == WRITE:
                addr = params[0]
                self.mem[addr:addr + len(params) - 1] = bytes(params[1:])
                if 5 <= addr <= 39 and self.mem[LOCK[0]] == 0 and self.mem[TORQUE[0]] == 0:
                    self.saved.add(addr)                # as firmware 3.46 does: kept only with the torque off
            elif ins == CALIBRATE:
                want = MID if len(params) == 0 else params[0] | params[1] << 8
                self.mem[OFFSET[0]:OFFSET[0] + 2] = to_word(want - self.shaft).to_bytes(2, "little")
            body = [self.mem[ID[0]], 2, 0]
        self._pos()
        self.out += bytes([0xFF, 0xFF, *body, checksum(body)])


def selftest():
    # packets as the Microduck clone's tool builds them (protocol.rs, its tests) and as the servo's manual shows
    assert packet(1, CALIBRATE, (0x00, 0x08)) == bytes.fromhex("ffff01040b0008e7")
    assert packet(1, CALIBRATE) == bytes.fromhex("ffff01020bf1")
    assert packet(1, WRITE, (40, 1)) == bytes.fromhex("ffff0104032801ce")
    assert from_word(to_word(-123)) == -123 and to_word(-1) == 0x8001
    assert joint_counts(-0.85, 1.35, 1) == (2048 - 554, 2048 + 880)
    assert joint_counts(-0.85, 1.35, -1) == (2048 - 880, 2048 + 554)
    assert centred_mid(-4.725, 1.375, 1) == 3140 and centred_mid(-4.725, 1.375, -1) == 956   # the arms' roll
    assert joint_counts(-4.725, 1.375, 1, 3140) == (60, 4036) and joint_counts(-4.725, 1.375, -1, 956) == (60, 4036)
    fake = FakeServo(sid=1, pos=3000)
    bus = Bus(fake)
    assert bus.ping(1) and not bus.ping(2)
    assert bus.read(1, POS) == 3000
    assert bus.write_eeprom(1, [(ID, 21)]) == 21 and bus.ping(21) and not bus.ping(1)
    assert ID[0] in fake.saved and fake.mem[LOCK[0]] == 1
    fake.mem[TORQUE[0]] = 1                            # torque on, as after a test move: still saved, then held again
    bus.write_eeprom(21, [(EE_D, 0)])
    assert bus.read(21, EE_D) == 0 and EE_D[0] in fake.saved and fake.mem[TORQUE[0]] == 1
    assert bus.read(21, GOAL) == bus.read(21, POS)
    bus.calibrate(21)
    assert bus.read(21, POS) == 2048 and bus.read(21, OFFSET, signed=True) == 2048 - 3000
    fake.shaft = 3000 + 100                            # the joint turned 100 counts: the reading follows
    assert bus.read(21, POS) == 2148
    bus.calibrate(21, 1000)
    assert bus.read(21, POS) == 1000
    bus.write(21, GOAL, 2100)
    assert bus.read(21, GOAL) == 2100
    # zero --pose: the pose read 2060 while held (torque on); with the torque off the joint sagged to 2041
    bus.calibrate(21)                                   # a rough zero
    fake.shaft += 12                                    # held at the measured pose: it reads 2060
    assert bus.read(21, POS) == 2060
    fake.shaft -= 19                                    # torque off: it sags 19 counts
    bus.calibrate(21, zero_target(bus.read(21, POS, signed=True), pose=2060))
    assert bus.read(21, POS) == 2048 - 19               # the sagged position reads 19 below zero ...
    fake.shaft += 19
    assert bus.read(21, POS) == 2048                    # ... and the measured pose reads 2048
    assert zero_target(1500) is None and zero_target(1500, to=1000) == 1000
    # the port: the WCH adapter beside an ESP32 board (2026-11-20), an Espressif board alone is never picked
    adapter, esp = ("/dev/cu.usbmodem5B901518651", WCH), ("/dev/cu.usbmodem101", ESPRESSIF)
    assert pick_port([esp, adapter, ("/dev/cu.Bluetooth-Incoming-Port", None)]) == adapter[0]
    assert pick_port([("/dev/cu.usbserial-10", 0x0403)]) == "/dev/cu.usbserial-10"
    try:
        pick_port([esp])
        raise AssertionError("an ESP32 alone was taken for the bus adapter")
    except SystemExit:
        pass
    # zero on a held joint: it holds again, its goal the position it had, so it doesn't drop
    from types import SimpleNamespace
    fake.mem[TORQUE[0]] = 1
    held_at = bus.read(21, POS, signed=True)
    cmd_zero(bus, SimpleNamespace(ids=[21], to=None, pose=held_at + 30))
    assert fake.mem[TORQUE[0]] == 1 and bus.read(21, GOAL) == bus.read(21, POS) == 2048 - 30
    fake.mem[TORQUE[0]] = 0                            # not held: stays limp
    cmd_zero(bus, SimpleNamespace(ids=[21], to=None, pose=None))
    assert fake.mem[TORQUE[0]] == 0 and bus.read(21, POS) == 2048
    print("selftest: packets, sign-magnitude, joint limits and the set-id / setup / zero (and zero --pose) sequences "
          "OK (fake servo)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", help="serial port (default: $HD1910_PORT, else the one USB serial port)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ports", help="list the serial ports")
    sub.add_parser("selftest", help="check the packets and sequences against a fake servo")
    p = sub.add_parser("scan", help="ping every ID")
    p.add_argument("--max", type=int, default=253)
    for name, helptext in (("info", "firmware, mode, gains, limits, offset, position, voltage"),
                           ("zero", "0x0B: this position reads 2048 (or --to) from now on")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("ids", type=int, nargs="+")
        if name == "zero":
            p.add_argument("--to", type=int, help="the reading to give this position (default 2048)")
            p.add_argument("--pose", type=int, help="the reading the joint had at its zero pose, held there with the "
                                                    "torque on: that pose reads 2048 from now on, however far the joint "
                                                    "sags when the torque goes off (one servo)")
    p = sub.add_parser("set-id", help="renumber one servo (alone on the bus if it is ID 1)")
    p.add_argument("old", type=int)
    p.add_argument("new", type=int)
    p = sub.add_parser("setup", help="D (default 0) into EEPROM and RAM; check the mode")
    p.add_argument("ids", type=int, nargs="+")
    p.add_argument("--d", type=int, default=0)
    p.add_argument("--p", type=int, help="also the P gain (factory 32)")
    p = sub.add_parser("torque", help="torque on (holding where it is) or off")
    p.add_argument("state", choices=("on", "off"))
    p.add_argument("ids", type=int, nargs="+")
    p = sub.add_parser("goto", help="move one servo, torque limited")
    p.add_argument("id", type=int)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--raw", type=int)
    g.add_argument("--deg", type=float, help="degrees from 2048 (or --mid)")
    g.add_argument("--rad", type=float, help="radians from 2048 (or --mid)")
    p.add_argument("--mid", type=int, default=MID, help="the reading at the joint's zero, when it isn't 2048 (the arms' roll)")
    p.add_argument("--limit", type=int, default=300, help="torque limit, 0.1 %% units (default 300 = 30 %%)")
    p.add_argument("--wait", type=float, default=1.5)
    p = sub.add_parser("watch", help="print positions until Ctrl-C")
    p.add_argument("ids", type=int, nargs="+")
    p = sub.add_parser("limits", help="a joint's range (rad) as the servo's angle limits")
    p.add_argument("id", type=int)
    p.add_argument("lo", type=float)
    p.add_argument("hi", type=float)
    p.add_argument("--dir", type=int, choices=(-1, 1), required=True, help="+1 when a higher reading is the joint's +")
    p.add_argument("--mid", type=int, default=MID, help="the reading at the joint's zero (default 2048); a range too wide "
                                                       "to fit round 2048 says which to use")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    try:
        import serial  # noqa: F401
    except ImportError:
        sys.exit("needs pyserial: run it with BAM's Python (docs/servo_calibration.md, A6), or pip install pyserial")
    if a.cmd == "ports":
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(p.device, "-", p.description)
        return
    bus = Bus.open(a.port)
    try:
        {"scan": cmd_scan, "info": cmd_info, "set-id": cmd_set_id, "setup": cmd_setup, "torque": cmd_torque,
         "zero": cmd_zero, "goto": cmd_goto, "watch": cmd_watch, "limits": cmd_limits}[a.cmd](bus, a)
    except ServoError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
