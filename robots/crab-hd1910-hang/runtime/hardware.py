"""Snappy's hardware on the Pi: the 22 servos on one Feetech bus (the Waveshare adapter on the Pi's UART) and the
BNO085 on the bonnet. Joint space in, joint space out: radians in the policies' joint order, the MuJoCo model's signs.

The bus protocol is tools/hd1910.py's (copied beside this file on the Pi); this adds Feetech's group instructions,
SYNC READ (0x82: one request, every servo answers in turn) and SYNC WRITE (0x83: one packet, no answer), so a 50 Hz
frame costs one read and a few writes instead of 44 round trips. The control loop always uses group reads. Only
bench callers may fall back to individual reads on a silent group."""
from __future__ import annotations

import collections
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[2] / "tools"):     # hd1910.py: beside us on the Pi, in tools/ in the repository
    if (p / "hd1910.py").exists():
        sys.path.insert(0, str(p))
        break
import hd1910 as hd  # noqa: E402

SYNC_READ, SYNC_WRITE, BROADCAST = 0x82, 0x83, 0xFE
CPR = hd.COUNTS_PER_RAD
GROUP_READ_S = 0.010    # all positions in one SYNC READ with torque on (3.8 ms median on the robot; 7 ms until 12-15)
BURST_END_S = 0.002     # replies started, then nothing for this long: the burst is over, no use waiting for the rest
LATE_DRAIN_S = 0.004    # past a deadline, bytes already received are still taken for at most this long


def limb_of(joint: str) -> str:
    return joint.split("_")[0]


class Servos:
    """The servos of `joints` (names in the policies' order) on `bus` (an hd1910.Bus), mapped by `cal`
    ({joint: {id, dir, zero}})."""

    def __init__(self, bus, joints: list[str], cal: dict):
        self.bus, self.joints = bus, list(joints)
        missing = [j for j in joints if j not in cal]
        if missing:
            raise ValueError(f"calibration.json has no entry for {missing}")
        self.ids = np.array([cal[j]["id"] for j in joints], int)
        self.dir = np.array([cal[j]["dir"] for j in joints], float)
        self.zero = np.array([cal[j]["zero"] for j in joints], float)
        self.limbs: dict[str, list[int]] = {}
        for i, j in enumerate(joints):
            self.limbs.setdefault(limb_of(j), []).append(i)
        self.sync_read_ok: bool | None = None       # None: not tried yet
        if len(set(self.ids)) != len(joints) or np.any((self.ids < 0) | (self.ids >= BROADCAST)):
            raise ValueError("servo IDs must be unique unicast addresses")
        self.errors = collections.Counter()
        self.late_reads = 0             # complete reads that ended past their deadline (used, not errors)
        self._write_timeouts = collections.deque()
        self.retries = collections.Counter()
        self.misses = collections.Counter()
        self.last_retried = []
        self.armed_raw = np.zeros(len(joints), int)
        self.lock = threading.Lock()                # one user of the bus at a time (control loop, telemetry)

    # ---- units
    def to_rad(self, raw):
        return self.dir * (np.asarray(raw, float) - self.zero) / CPR

    def to_raw(self, q):
        return np.clip(np.round(self.zero + self.dir * np.asarray(q, float) * CPR), 0, 4095).astype(int)

    # ---- group instructions
    def _sync_write(self, idx, addr, size, values):
        params = [addr, size]
        for i, v in zip(idx, values):
            v = hd.to_word(int(v)) if v < 0 else int(v)
            params += [int(self.ids[i])] + ([v & 0xFF] if size == 1 else [v & 0xFF, v >> 8 & 0xFF])
        self._send(hd.packet(BROADCAST, SYNC_WRITE, params))

    def _send(self, packet):
        try:
            sent = self.bus.port.write(packet)
        except Exception as e:
            if type(e).__name__ != "SerialTimeoutException":
                raise
            # pyserial 3.5 raises its write timeout only after os.write has taken the packet: it then checks the clock
            # and waits for the port to be writable, so a thread held off the CPU or the GIL for write_timeout gets
            # the exception for a packet already sent (the robot, 2026-12-14: one cut torque after 45 s of hold).
            # Counted; only WRITE_TIMEOUTS_PER_S of them inside a second mean a real stall and are raised.
            self.errors["write_timeout"] += 1
            now = time.monotonic()
            self._write_timeouts.append(now)
            while now - self._write_timeouts[0] > 1.0:
                self._write_timeouts.popleft()
            if len(self._write_timeouts) >= WRITE_TIMEOUTS_PER_S:
                raise
            return
        if sent is not None and sent != len(packet):
            raise hd.ServoError(f"short UART write ({sent}/{len(packet)})")

    def _exchange(self, request, idx, size, deadline):
        """Read fixed-size statuses, consuming only a byte after bad framing. Caller owns the bus.
        Ambiguous duplicates and device faults are ineligible for a position retry.

        Whatever has arrived is parsed, also when this thread wakes after the deadline (counted in late_reads). Until
        2026-12-15 a chunk read past the deadline was thrown away unparsed: 22 good replies became "22 of 22 joints"
        missing with one deadline error (14 Dec), and the wait gave up one port timeout (2 ms) early, which lost the
        tail of the read order (IDs 52, 60-62, 40-44; RF_J2-J4)."""
        port = self.bus.port
        by_id = {int(self.ids[i]): i for i in idx}
        width = 6 + size
        buf, got, rejected = bytearray(), {}, set()
        port.reset_input_buffer()
        self._send(request)
        last_rx = None
        while True:
            left = deadline - time.monotonic()
            need = max(1, (len(idx) - len(got) - len(rejected)) * width - len(buf))
            if len(buf) >= 4 and request.startswith(buf):
                need = max(need, len(request) - len(buf))
            if left < port.timeout:
                # A blocking read could overrun the budget: take only what is waiting, and look again until the deadline.
                need = min(need, getattr(port, "in_waiting", 0))
                if not need or left < -LATE_DRAIN_S:
                    if left > 0 and not (last_rx and time.monotonic() - last_rx > BURST_END_S):
                        time.sleep(min(left, 0.0002))
                        continue
                    self.errors["short" if left > 0 else "deadline"] += 1
                    break
            chunk = port.read(need)
            if not chunk:
                if last_rx and time.monotonic() - last_rx > BURST_END_S and not getattr(port, "in_waiting", 0):
                    self.errors["short"] += 1           # a reply lost or damaged: the rest has been received
                    break
                continue
            last_rx = time.monotonic()
            buf.extend(chunk)
            while len(buf) >= 4:
                if not buf.startswith(b"\xff\xff"):
                    del buf[0]
                    self.errors["noise_bytes"] += 1
                    continue
                if buf.startswith(request):
                    del buf[:len(request)]
                    self.errors["echo"] += 1
                    continue
                if request.startswith(buf):   # possibly a split echo
                    break
                i = by_id.get(buf[2])
                if i is None or buf[3] != size + 2:
                    self.errors["id" if i is None else "length"] += 1
                    del buf[0]
                    continue
                if len(buf) < width:
                    break
                if hd.checksum(buf[2:width - 1]) != buf[width - 1]:
                    self.errors["checksum"] += 1
                    del buf[0]
                    continue
                if i in got or i in rejected or buf[4]:
                    self.errors["status" if buf[4] else "duplicate"] += 1
                    rejected.add(i)
                    got.pop(i, None)
                else:
                    got[i] = bytes(buf[5:width - 1])
                del buf[:width]
            if len(got) + len(rejected) == len(idx) and not getattr(port, "in_waiting", 0):
                self.late_reads += time.monotonic() > deadline
                break
        return got, rejected

    def _group(self, idx, addr, size, deadline):
        request = hd.packet(BROADCAST, SYNC_READ, [addr, size] + [int(self.ids[i]) for i in idx])
        return self._exchange(request, idx, size, deadline)

    def _sync_read(self, idx, addr, size, timeout=0.012):
        return self._group(idx, addr, size, time.monotonic() + timeout)[0]

    def read_state(self, *, allow_fallback=True, retries=0):
        """Raw positions and validity. A blind group never becomes a sequential control frame.
        Only retry small gaps, once per ID, within 12 ms for the whole position read."""
        idx = range(len(self.ids))
        raw, ok = np.zeros(len(idx)), np.zeros(len(idx), bool)
        with self.lock:
            self.last_retried = []
            start = time.monotonic()
            got, rejected = self._group(idx, hd.POS[0], 2, start + (GROUP_READ_S if retries else 0.012))
            self.sync_read_ok = bool(got)
            missing = [i for i in idx if i not in got and i not in rejected]
            diagnostic = allow_fallback and not got and not rejected
            if diagnostic or (got and len(missing) <= min(retries, 2)):
                for i in missing:
                    remaining = start + 0.012 - time.monotonic()
                    if not diagnostic and remaining < self.bus.port.timeout:
                        break
                    sid = int(self.ids[i])
                    self.last_retried.append(sid)
                    self.retries[sid] += 1
                    b = self._read_block(i, *hd.POS, timeout=0.006 if diagnostic else min(0.0024, remaining))
                    if b is not None:
                        got[i] = b
            for i, b in got.items():
                pos = int.from_bytes(b, "little")
                if pos > 4095:
                    self.errors["position"] += 1
                    continue
                raw[i], ok[i] = pos, True
            self.misses.update(int(self.ids[i]) for i in np.flatnonzero(~ok))
        return raw, ok

    def torque_mismatches(self, enabled):
        idx = range(len(self.ids))
        with self.lock:
            got = self._sync_read(idx, *hd.TORQUE)
        return [int(self.ids[i]) for i in idx if got.get(i) != bytes([int(enabled)])]

    def read_effort(self, idx) -> dict:
        """{index: decoded registers 56-70} for the servos of idx that answered one SYNC READ (load, current, speed,
        voltage, temperature, status). The loop calls it after a frame's writes, one limb at a time."""
        with self.lock:
            got = self._sync_read(list(idx), hd.POS[0], FRAME_BLOCK, timeout=0.004)
        return {i: decode_block(b) for i, b in got.items()}

    def write_targets(self, q, groups: list[list[int]] | None = None, gap_s: float = 0.0, *, deadline=None,
                      before_last=None):
        """Goal positions for joint targets q, one SYNC WRITE per group (all at once when none), gap_s apart.
        before_last() is called as the gap before the last group starts: the IMU's turn (Imu.turn)."""
        if not np.isfinite(q).all():
            raise ValueError("non-finite servo target")
        raw = self.to_raw(q)
        groups = groups or [list(range(len(self.ids)))]
        for g, idx in enumerate(groups):
            if before_last is not None and g == len(groups) - 1:
                before_last()
            if g and gap_s > 0:
                time.sleep(gap_s)
            with self.lock:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("limb write missed its deadline")
                self._sync_write(idx, hd.GOAL[0], 2, raw[idx])

    def outside_stored_limits(self, tolerance: int = 12) -> list[tuple[int, int, int, int]]:
        """(index, reading, min, max) of every servo standing outside the angle limits stored in it. Torque on there
        and the servo drives straight to its limit (its goal clamped), so torque_on refuses until it is moved in."""
        out = []
        with self.lock:
            for i in range(len(self.ids)):
                pos = self._checked_read(i, hd.POS)
                lo, hi = self._checked_read(i, hd.MIN_ANGLE), self._checked_read(i, hd.MAX_ANGLE)
                if not (0 <= lo < hi <= 4095 and pos <= 4095):
                    raise hd.ServoError(f"ID {self.ids[i]} invalid angle or stored limits")
                if not (lo - tolerance <= pos <= hi + tolerance):     # (12 counts, 1 deg: a claw closed on its stop)
                    out.append((i, pos, lo, hi))
        return out

    def torque_on_staggered(self, limit: int, stagger_s: float, order: list[int] | None = None, stop=None):
        """Each servo in turn: its goal set to where it is, its torque limit, then its torque on, stagger_s apart (no
        two servos start drawing at once, none jumps). Returns the indices switched on."""
        done = []
        for i in order or range(len(self.ids)):
            if stop is not None and stop():
                break
            with self.lock:
                pos = self._checked_read(i, hd.POS)
                lo, hi = self._checked_read(i, hd.MIN_ANGLE), self._checked_read(i, hd.MAX_ANGLE)
                if not (0 <= lo < hi <= 4095 and pos <= 4095 and lo - 12 <= pos <= hi + 12):
                    raise hd.ServoError(f"ID {self.ids[i]} invalid position at enable")
                self._checked_write(i, hd.GOAL, pos)
                self._checked_write(i, hd.TORQUE_LIMIT, limit)
                goal = self._checked_read(i, hd.GOAL)
                if goal not in (pos, min(max(pos, lo), hi)) or self._checked_read(i, hd.TORQUE_LIMIT) != limit:
                    raise hd.ServoError(f"ID {self.ids[i]} goal or torque limit not confirmed")
                if stop is not None and stop():
                    break
                self.armed_raw[i] = pos
                self._checked_write(i, hd.TORQUE, 1)
            done.append(i)
            time.sleep(stagger_s)
        return done

    def torque_off_all(self):
        with self.lock:
            self._sync_write(range(len(self.ids)), hd.TORQUE[0], 1, [0] * len(self.ids))

    def set_torque_limit(self, limit: int):
        with self.lock:
            self._sync_write(range(len(self.ids)), hd.TORQUE_LIMIT[0], 2, [int(limit)] * len(self.ids))

    def _read_block(self, i: int, addr: int, size: int, timeout=0.006) -> bytes | None:
        """One READ of `size` bytes from `addr`, waiting only for the answer's exact length (hd1910.Bus.read reads in
        64-byte chunks and so waits out the port's timeout, 2 ms, on every read: 5 reads cost a frame 10+ ms)."""
        request = hd.packet(int(self.ids[i]), hd.READ, [addr, size])
        got, _ = self._exchange(request, [i], size, time.monotonic() + timeout)
        return got.get(i)

    def _checked_read(self, i, reg):
        data = self._read_block(i, *reg)
        if data is None:
            raise hd.ServoError(f"ID {self.ids[i]} invalid read at {reg[0]}")
        return int.from_bytes(data, "little")

    def _checked_write(self, i, reg, value):
        addr, size = reg
        request = hd.packet(int(self.ids[i]), hd.WRITE, [addr, *int(value).to_bytes(size, "little")])
        got, _ = self._exchange(request, [i], 0, time.monotonic() + 0.006)
        if i not in got:
            raise hd.ServoError(f"ID {self.ids[i]} invalid acknowledgement at {addr}")

    def health(self, i: int) -> dict:
        """One servo's voltage, temperature, current, load and status, in one read of registers 56-70 (the loop
        reads one servo per frame, in turn). Load: 0.1 % of the maximum, its sign in bit 10 (Feetech's)."""
        with self.lock:
            b = self._read_block(i, hd.POS[0], 15)
        if b is None:
            return {"error": "no answer"}
        return health_of(decode_block(b))


FRAME_BLOCK = 15            # registers 56-70: position 56, speed 58, load 60, voltage 62, temperature 63, status 65,
                            # current 69 (one limb of 3-5 servos: 63-105 bytes, under 1.1 ms on the wire at 1 Mbaud)
EXTRA = ("load", "current_mA", "speed_raw", "volt", "temp", "status")


def decode_block(b) -> dict:
    """Registers 56-70 of one servo. load: the drive, 0.1 % of the maximum (1000 = full), sign in bit 10 (Feetech's);
    current_mA: register 69 x 6.5 mA, signed in bit 15 (not trusted as amps: judge by load, error and heat);
    speed_raw: register 58 as it reads, signed in bit 15 (its units on the HD-1910 are not known)."""
    w = lambda a: b[a - 56] | b[a - 55] << 8      # noqa: E731
    return {"load": hd.from_word(w(hd.LOAD[0]), sign_bit=10), "current_mA": hd.from_word(w(hd.CURRENT[0])) * 6.5,
            "speed_raw": hd.from_word(w(hd.POS[0] + 2)), "volt": b[hd.VOLT[0] - 56] / 10,
            "temp": b[hd.TEMP[0] - 56], "status": b[hd.STATUS[0] - 56]}


def health_of(d: dict) -> dict:
    return {"volt": d["volt"], "temp": int(d["temp"]), "current_mA": round(d["current_mA"]), "load": int(d["load"]),
            "status": int(d["status"])}


class Velocity:
    """Joint speeds from successive positions (the servos' speed register's units on the HD-1910 are not known):
    a difference over the measured frame time (unfiltered by default). Encoder steps are 1.5 mrad, so at 50 Hz one step is
    0.077 rad/s, inside the 0.3 rad/s noise the policies were trained with."""

    def __init__(self, n, alpha=1.0):     # 1: no filter (sim trained on the true speed + 0.3 rad/s noise; a
                                             # low-pass adds lag the policy never saw)
        self.prev, self.t, self.v, self.alpha = None, None, np.zeros(n), alpha

    def update(self, q, t):
        if self.prev is not None and t > self.t:
            self.v += self.alpha * ((q - self.prev) / (t - self.t) - self.v)
        self.prev, self.t = q.copy(), t
        return self.v


WRITE_TIMEOUTS_PER_S = 5  # the port's write timeouts inside one second that stop the loop (fewer are counted)
REPORT_US = 20_000      # BNO085 gyro and gravity reports: every 20 ms (50 Hz), one per control frame (the user,
                        # 2026-12-14: at 100 Hz bursts of 20-40 I2C errors within 20 s; at 50 Hz one in 60 s)
POLL_S = 0.005          # the thread looks for new reports this often when no control loop gives it turns
TURN_S = 0.025          # with a control loop: look anyway if no turn came for this long (the loop stalled, arming)
IMU_STALL_S = 1.0       # no new report this long: the driver is opened again
IMU_REOPEN_S = 0.5      # wait before opening it again


BNO_ADDRESS = 0x4A
CH_EXECUTABLE, CH_REPORTS = 1, 3            # SHTP channels
GYRO, GRAVITY = 0x02, 0x06
REPORT_LEN = {0xFB: 5, 0xFA: 5,             # time base, time rebase
              0x01: 10, 0x02: 10, 0x03: 10, 0x04: 10, 0x05: 14, 0x06: 10, 0x07: 16, 0x08: 12, 0x09: 14}


class BadPacket(RuntimeError):
    """A packet from the IMU that cannot be right."""


class ChipReset(RuntimeError):
    """The IMU restarted by itself: its reports are off until it is opened again."""


class BnoReports:
    """The newest gyro and gravity reports from the BNO085, read with as few I2C transfers as the protocol allows:
    read(n) does one I2C read of n bytes. After Harambot's RawReports (hardware/harambot_runtime/imu.py, the same chip,
    Pi and 400 kHz: 3,000 cycles without an I2C error, about half the time of Adafruit's driver).

    Each read starts with a 4-byte header: the length (header included; bit 15: the rest of an earlier packet), the
    channel, a sequence number. SHTP has no checksum, so a packet is refused by its form and its values' range."""
    MAX_PACKETS = 6                                 # per poll; a longer backlog is finished on the next one
    WIDTH = 4 + 5 + 10 + 10                         # header, time base, both reports

    def __init__(self, read):
        self._read, self._rest, self._parsing = read, b"", False
        self.values, self.times, self.packets = {}, {GYRO: 0.0, GRAVITY: 0.0}, 0

    def poll(self):
        seen, width = set(), self.WIDTH
        for _ in range(self.MAX_PACKETS):
            b = bytes(self._read(width))
            if len(b) < 4:
                raise BadPacket(f"{len(b)} of 4 header bytes")
            length, channel = (b[0] | b[1] << 8) & 0x7FFF, b[2]
            if length in (0, 4):                                # nothing waiting
                return
            if length < 4 or length > 2048 or channel > 5:      # (ff ff ff ff: the chip was not driving the line)
                self._rest, self._parsing = b"", False
                raise BadPacket(f"header {b[:4].hex(' ')}")
            self.packets += 1
            if not b[1] & 0x80 or channel != CH_REPORTS:        # a new packet, not the rest of the last one
                self._rest, self._parsing = b"", channel == CH_REPORTS
            cargo = b[4:length]
            if channel == CH_EXECUTABLE and cargo[:1] == b"\x01" and self.values:
                raise ChipReset("the IMU restarted by itself (a dip of its 3.3 V?)")
            if self._parsing:
                seen |= self._parse(self._rest + cargo)
            width = (4 + length - len(b) if length > len(b) else 4 if len(seen) == 2 else self.WIDTH)
            width = min(width, 256)

    def _parse(self, stream):
        seen, i = set(), 0
        self._rest = b""
        while i < len(stream):
            rid = stream[i]
            n = REPORT_LEN.get(rid)
            if n is None:
                self._parsing = False
                raise BadPacket(f"report 0x{rid:02x} at byte {i} of {stream[:32].hex(' ')}")
            if i + n > len(stream):
                self._rest = stream[i:]             # cut off: completed by the rest of the packet
                break
            if rid in (GYRO, GRAVITY):
                v = np.frombuffer(stream, "<i2", 3, i + 4) / (512.0 if rid == GYRO else 256.0)
                if (np.abs(v).max() > 36.0) if rid == GYRO else not 8.0 < np.linalg.norm(v) < 11.6:
                    raise BadPacket(f"report 0x{rid:02x} out of range: {v.round(2).tolist()}")
                self.values[rid], self.times[rid] = v, time.monotonic()
                seen.add(rid)
            i += n
        return seen


class DevI2C:
    """What Adafruit's driver needs of an I2C bus, on /dev/i2c-N (Blinka only opens the Pi's own bus 1)."""

    def __init__(self, n):
        import fcntl
        self._fcntl, self.fd = fcntl, os.open(f"/dev/i2c-{n}", os.O_RDWR)

    def _to(self, address):
        self._fcntl.ioctl(self.fd, 0x0703, address)             # I2C_SLAVE

    def try_lock(self):
        return True

    def unlock(self):
        pass

    def writeto(self, address, buffer, *, start=0, end=None, stop=True):
        data = bytes(buffer)[start:end]
        if data:                                                # (the driver's probe is an empty write)
            self._to(address)
            os.write(self.fd, data)

    def readfrom_into(self, address, buffer, *, start=0, end=None, stop=True):
        end = len(buffer) if end is None else end
        self._to(address)
        buffer[start:end] = os.read(self.fd, end - start)

    def deinit(self):
        os.close(self.fd)


class QuietI2C:
    """An I2C bus whose every transfer waits until the servo bus is quiet (`lock`, Servos.lock)."""

    def __init__(self, i2c, lock):
        self._i2c, self._quiet = i2c, lock

    def writeto(self, *a, **k):
        with self._quiet:
            return self._i2c.writeto(*a, **k)

    def readfrom_into(self, *a, **k):
        with self._quiet:
            return self._i2c.readfrom_into(*a, **k)

    def __getattr__(self, k):
        return getattr(self._i2c, k)


class Imu:
    """The BNO085 read in a thread of its own (an I2C read can take milliseconds): angular rate and gravity in the
    base frame, as the policies see them (robogym: gravity a unit vector, (0, 0, -1) when level; gyro in rad/s).
    R turns the chip's axes into the base's (calibration.json, imu).

    quiet: the servo bus's lock (Servos.lock). The chip is then only read while no servo exchange runs, and the control
    loop gives it one turn a frame (turn()): on Harambot the BNO085 refused I2C reads while 19 servos replied in one
    burst, and I2C traffic corrupted servo replies. None: read whenever (bench, and diag.py's comparison).
    driver: "direct" (BnoReports; Adafruit's driver only opens the chip) or "library" (Adafruit's driver reads too, as
    until 2026-12-15); SNAPPY_IMU_DRIVER sets the default.

    Track report reception independently. Polling cached properties never refreshes either clock."""

    def __init__(self, R, source=None, report_us=None, *, quiet=None, driver=None):
        self.R = np.asarray(R, float)
        self.quiet = quiet if quiet is not None else threading.Lock()
        self.driver = driver or os.environ.get("SNAPPY_IMU_DRIVER", "direct")
        if self.driver not in ("direct", "library"):
            raise ValueError(f"unknown IMU driver {self.driver!r}")
        self._slot, self._paced = threading.Event(), False
        self.poll_ms = collections.deque(maxlen=500)        # how long each look at the chip took
        self.chip_resets = 0
        self.report_us = report_us or REPORT_US     # diag.py tries other rates
        self.error_types = collections.Counter()  # bad reads by exception type (2026-12-15 diagnostics)
        self.recent_errors = collections.deque(maxlen=50)   # (time, type, message) of the last bad reads
        self.gaps = collections.deque(maxlen=20)   # the longest spells without a new gyro report this run
        self.gyro_chip = np.zeros(3)
        self.grav_chip = np.array([0.0, 0.0, 9.81])
        self._times = (0.0, 0.0)
        self._lock = threading.Lock()
        self.error: str | None = None   # set only while the reader has no good data
        self.last_error: str | None = None
        self.bad_reads, self.opens = 0, 0
        self._i2c = self._raw_bus = None
        self.source = source            # a callable () -> (gyro xyz, gravity xyz) in the chip frame, for tests
        self.report_note = ""           # how the reports were enabled (the library may not take an interval)
        self._reports = collections.deque(maxlen=400)
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="imu").start()

    def _open(self):
        """The reader: the driver opened afresh (the BNO085 soft-reset by the library), or the test source."""
        if self.source is not None:
            return self.source
        import board
        import busio
        from adafruit_bno08x import BNO_REPORT_GRAVITY, BNO_REPORT_GYROSCOPE
        from adafruit_bno08x.i2c import BNO08X_I2C
        stamps = {}

        class TimestampedDriver(BNO08X_I2C):
            def _process_report(driver, report_id, report_bytes):
                super()._process_report(report_id, report_bytes)
                if report_id in (BNO_REPORT_GYROSCOPE, BNO_REPORT_GRAVITY):
                    stamps[report_id] = time.monotonic()

        if self.driver == "library" and not hasattr(BNO08X_I2C, "_process_report"):
            raise RuntimeError("BNO08X driver cannot timestamp individual reports")
        if self._i2c is not None and hasattr(self._i2c, "deinit"):
            try:
                self._i2c.deinit()          # the previous bus, before opening it again
            except Exception:
                pass
        bus_no = os.environ.get("SNAPPY_I2C_BUS")
        if bus_no:
            # another I2C bus by number, e.g. the i2c-gpio overlay's software bus, which honours the BNO085's clock
            # stretching (2026-12-15, a test option)
            self._i2c = DevI2C(int(bus_no))
            self.report_note = f"I2C bus {bus_no}; "
        else:
            self._i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)   # (Linux ignores the frequency: config.txt)
        bno = TimestampedDriver(QuietI2C(self._i2c, self.quiet))
        for feature in (BNO_REPORT_GYROSCOPE, BNO_REPORT_GRAVITY):
            try:
                bno.enable_feature(feature, report_interval=self.report_us)
                self.report_note = (self.report_note if bus_no else "") + f"reports every {self.report_us / 1000:.0f} ms asked"
            except TypeError:       # an older adafruit_bno08x: its fixed default interval
                bno.enable_feature(feature)
                self.report_note = "this adafruit_bno08x takes no report interval: its default"

        if self.driver == "direct":
            raw_bus = DevI2C(int(bus_no or 1))
            raw_bus._to(BNO_ADDRESS)
            if self._raw_bus is not None:
                self._raw_bus.deinit()
            self._raw_bus = raw_bus
            chip = BnoReports(lambda n: os.read(raw_bus.fd, n))
            self.report_note += ", read directly"

            def read_direct():
                with self.quiet:
                    chip.poll()
                return (chip.values.get(GYRO, np.zeros(3)), chip.values.get(GRAVITY, np.zeros(3)),
                        chip.times[GYRO], chip.times[GRAVITY])
            return read_direct

        def read():
            # Each property can drain both channels. Save its timestamp immediately.
            gyro = bno.gyro
            tg = stamps.get(BNO_REPORT_GYROSCOPE, 0.0)
            gravity = bno.gravity
            return gyro, gravity, tg, stamps.get(BNO_REPORT_GRAVITY, 0.0)
        return read

    def _run(self):
        """Read until closed. A bad read (the library raises on a malformed packet or an I2C error: KeyError: 0,
        OSError 5 on the robot, 2026-12-14, in bursts) is skipped and counted; only no new report for IMU_STALL_S opens
        the driver again (reopening on a burst made the outage longer than any gate allows). self.error is set only while the reader has no good data (so the controller's gate
        refuses), cleared on the next good read; the freshness gate (report ages) still decides every frame. With a
        control loop the chip is looked at once a frame, in the loop's turn; alone, every POLL_S."""
        while not self._stop.is_set():
            try:
                read = self._open()
                self.opens += 1
            except Exception as e:
                self.error = f"{type(e).__name__}: {e} (opening again)"
                self._stop.wait(IMU_REOPEN_S)
                continue
            bad, opened = 0, time.monotonic()
            while not self._stop.is_set():
                try:
                    t0 = time.monotonic()
                    values = read()
                    self.poll_ms.append((time.monotonic() - t0) * 1000)
                    self._publish(*values)
                    bad = 0
                    self.error = None
                except Exception as e:
                    bad += 1
                    self.bad_reads += 1
                    self.last_error = f"{type(e).__name__}: {e}"
                    self.error_types[type(e).__name__] += 1
                    if isinstance(e, ChipReset):        # its reports are off: no use waiting IMU_STALL_S for one
                        self.chip_resets += 1
                        self.error = self.last_error
                        break
                    self.recent_errors.append((round(time.monotonic(), 3), type(e).__name__, str(e)[:80]))
                    if self.source is not None and bad >= 20:      # a test source failing for good: open it again
                        self.error = f"{self.last_error} ({bad} in a row; opening again)"
                        break
                if self.source is None and time.monotonic() - opened > IMU_STALL_S and max(self.ages()) > IMU_STALL_S:
                    self.error = f"no IMU report for {IMU_STALL_S:.0f} s (opening again)"
                    break
                self._wait_turn()
            self._stop.wait(IMU_REOPEN_S if self.error else 0)
        if self._raw_bus is not None:
            self._raw_bus.deinit()

    def turn(self):
        """The control loop's word that the servo bus is quiet now: look for new reports (once a frame)."""
        self._paced = True
        self._slot.set()

    def _wait_turn(self):
        if not self._paced:
            self._stop.wait(POLL_S)
            return
        self._slot.wait(TURN_S)
        self._slot.clear()

    def _publish(self, gyro, gravity, tg=None, ta=None):
        g, a = np.asarray(gyro, float), np.asarray(gravity, float)
        if (g.shape != (3,) or a.shape != (3,) or not np.isfinite(g).all()
                or not np.isfinite(a).all() or np.linalg.norm(a) < 1.0):
            return
        with self._lock:
            if tg is None:   # synthetic source with no report IDs, one sample per call
                tg = ta = time.monotonic()
                new = not np.array_equal(g, self.gyro_chip)
            else:
                new = tg > self._times[0]
            if new:
                if self._reports and tg - self._reports[-1] > 0.05:      # a spell without reports: kept for the page
                    self.gaps.append((round(tg, 3), round(tg - self._reports[-1], 3)))
                self._reports.append(tg)
            self.gyro_chip, self.grav_chip, self._times = g.copy(), a.copy(), (tg, ta)

    def ages(self):
        with self._lock:
            now = time.monotonic()
            return tuple(now - t if t else math.inf for t in self._times)

    def age(self):
        return max(self.ages())

    def rate_hz(self, window_s=2.0):
        """Rate of distinct gyro reports consumed by the thread."""
        now = time.monotonic()
        with self._lock:
            recent = [t for t in self._reports if now - t <= window_s]
        return (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 2 and recent[-1] > recent[0] else 0.0

    def fresh_age(self):
        return self.age()

    def sample(self):
        """One coherent set of vectors and the ages of the reports that supplied them."""
        with self._lock:
            g = self.R @ self.grav_chip
            now = time.monotonic()
            ages = tuple(now - t if t else math.inf for t in self._times)
            return self.R @ self.gyro_chip, -g / max(np.linalg.norm(g), 1e-9), ages

    def read(self):
        return self.sample()[:2]

    def close(self):
        self._stop.set()
        self._slot.set()


def imu_rotation(level_chip, nose_down_chip):
    """The chip-to-base rotation from two still readings of the chip's gravity report (which points up, as the
    accelerometer feels it): the robot level, then its nose tipped down by 20-40 deg. Up gives the base's z; tipped
    nose down, up leans toward the base's -x, which gives x."""
    z = np.asarray(level_chip, float)
    z /= np.linalg.norm(z)
    u = np.asarray(nose_down_chip, float)
    u /= np.linalg.norm(u)
    x = -(u - (u @ z) * z)
    if np.linalg.norm(x) < 0.2:
        raise ValueError("the second reading is not tipped enough (want 20-40 deg nose down)")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])
