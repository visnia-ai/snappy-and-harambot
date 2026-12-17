"""The HD-1910s on the Pi's UART (serial0 -> ttyAMA0, Waveshare bus adapter), in policy joint order.

Positions are read with one SYNC READ (0x82) when the servos answer it, else one READ per servo; targets go out in
one SYNC WRITE (0x83), which nobody answers. A reply that is missing or fails its checksum is read again, that
servo alone (READ_TRIES tries); a servo still unread keeps its last position for that step, and STALE_MAX such
steps in a row raise (2026-11-28: noise picked up by the UART wires near the UBEC corrupts 2-25 % of replies;
every corrupted one failed its checksum). Joint angle = joint sign * (position - 2048) / ticks_per_rad.
When robot.json lists active servo IDs, only those IDs are addressed and the other policy slots use their model
defaults. The offsets written by servo_bench.py calibrate put 2048 at the CAD's zero. Positions past 4095 (the
seam after power-up, servo_bench.py) are folded back into one turn. Joint speeds are the change of the angle over
the measured loop time, as the servo's own speed register is not characterised for the HD-1910."""
from __future__ import annotations

import errno
import fcntl
import os
import sys
import termios
import threading
import time
from array import array
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from servo_bench import (Bus, REG_GOAL_POS, REG_POS, REG_TEMP, REG_TORQUE, REG_VOLT)  # noqa: E402

SYNC_READ, SYNC_WRITE, BROADCAST = 0x82, 0x83, 0xFE
SYNC_READ_500K_GROUP_SIZE = 10
SYNC_READ_500K_GAP = 0.0008  # s between reply bursts on Harambot's 500 kbaud bus
READ = 0x02
READ_TRIES = 3  # single READs of one servo after a missing or corrupted reply
READ_TIMEOUT = 0.002  # s per single READ: request and reply take about 1 ms at 250k (measured 2026-11-28)
FIRST_TRIES = 12  # for a servo with no position yet (start-up: nothing to fall back on, and no hurry)
STALE_MAX = 5  # steps in a row a servo may keep its last position (0.1 s at 50 Hz)
TX_STATUS = getattr(termios, "TIOCSERGETLSR", 0x5459)  # Linux serial line status
TX_EMPTY = getattr(termios, "TIOCSER_TEMT", 1)  # FIFO and shift register both empty


class Servos:
    def __init__(self, robot: dict, port: str = "/dev/serial0"):
        s, joints = robot["servo"], robot["joints"]
        all_ids = {j["id"] for j in joints}
        active = set(s.get("active_ids", all_ids))
        if len(all_ids) != len(joints) or not active or active - all_ids:
            raise ValueError("Expected unique joints and a nonempty subset of active servo IDs")
        self.active_joint_indices = np.array([i for i, j in enumerate(joints) if j["id"] in active])
        hardware = [joints[i] for i in self.active_joint_indices]
        self.ids = [j["id"] for j in hardware]
        self.lo = np.array([j["lo"] for j in hardware])
        self.hi = np.array([j["hi"] for j in hardware])
        self.sign = np.array([j.get("sign", s["sign"]) for j in hardware], dtype=float)
        if not np.all(np.abs(self.sign) == 1):
            raise ValueError("Each active servo sign must be -1 or +1")
        self.center, self.tpr = int(s["center"]), float(s["ticks_per_rad"])
        self.default_angles = np.array([j.get("default", 0.0) for j in joints], dtype=float)
        self.names = [j.get("name", "") for j in hardware]
        self.bias = np.zeros(len(hardware))  # joint frame, rad: servo angle = joint angle + bias (ankle_bias)
        self.baud = int(s["baud"])
        self.bus = Bus(port, self.baud)
        self._tx_status = array("i", [0])
        self._can_check_tx = sys.platform == "linux"
        self.quiet = threading.RLock()  # the UART and any IMU poll use the same lock
        self.sync_read = None  # unknown until tried
        self._last = None  # (time, angles) for the speeds
        self._raw = {}  # last good raw position per servo
        self._stale = dict.fromkeys(self.ids, 0)  # steps in a row without a good position
        self.stats = {"steps": 0, "reread": 0, "stale": 0}  # steps; replies read again; positions reused

    def close(self):
        self.bus.close()

    # ---------------------------------------------------------------- packets
    def _send(self, body: bytes) -> int:
        packet = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
        termios.tcflush(self.bus.fd, termios.TCIFLUSH)
        started = time.monotonic_ns()
        if os.write(self.bus.fd, packet) != len(packet):
            raise OSError("Short servo UART write")
        return started

    def _wait_transmit(self, started: int, size: int) -> None:
        fd = self.bus.fd
        if self._can_check_tx:
            # An 8N1 packet takes ten line bits per byte. Near the end, check that the
            # kernel's queue and the hardware shifter have both emptied before the next read.
            expected = started + (size * 10_000_000_000 + self.baud - 1) // self.baud
            delay = expected - time.monotonic_ns() - 120_000
            if delay > 0:
                time.sleep(delay * 1e-9)
            deadline = expected + 2_000_000
            try:
                while True:
                    fcntl.ioctl(fd, TX_STATUS, self._tx_status, True)
                    if self._tx_status[0] & TX_EMPTY:
                        return
                    if time.monotonic_ns() >= deadline:
                        break
                    time.sleep(0.00005)
            except OSError as exc:
                if exc.errno not in (errno.ENOTTY, errno.EINVAL, errno.EOPNOTSUPP):
                    raise
                self._can_check_tx = False
        termios.tcdrain(fd)

    def _sync_write(self, reg: int, per_id: list[bytes]) -> None:
        with self.quiet:
            n = len(per_id[0])
            params = bytes([reg, n]) + b"".join(bytes([sid]) + d for sid, d in zip(self.ids, per_id))
            body = bytes([BROADCAST, len(params) + 2, SYNC_WRITE]) + params
            started = self._send(body)
            self._wait_transmit(started, len(body) + 3)

    def _sync_read_positions(self, timeout: float = 0.012) -> dict[int, int]:
        """Read all active positions, pacing the reply bursts at 500 kbaud."""
        group_size = SYNC_READ_500K_GROUP_SIZE
        if self.baud != 500_000 or len(self.ids) <= group_size:
            return self._sync_read_group(self.ids, timeout)

        group_count = (len(self.ids) + group_size - 1) // group_size
        group_timeout = max(0.0, (timeout - (group_count - 1) * SYNC_READ_500K_GAP) / group_count)
        positions = {}
        for start in range(0, len(self.ids), group_size):
            if start:
                # With all 19 replying in one 500 kbaud burst, the BNO085 started NACKing I2C reads.
                time.sleep(SYNC_READ_500K_GAP)
            positions.update(self._sync_read_group(self.ids[start:start + group_size], group_timeout))
        return positions

    def _sync_read_group(self, ids: list[int], timeout: float) -> dict[int, int]:
        """Return the checksum-verified position replies for one SYNC READ request."""
        params = bytes([REG_POS, 2]) + bytes(ids)
        body = bytes([BROADCAST, len(params) + 2, SYNC_READ]) + params
        packet = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
        self._send(body)
        deadline, buf = time.monotonic() + timeout, b""
        want = 8 * len(ids)  # FF FF id len err p0 p1 chk
        strip = lambda b: b[len(packet):] if b.startswith(packet) else b  # the adapter may echo our own packet
        while len(strip(buf)) < want and time.monotonic() < deadline:
            got = self.bus._read(want - len(strip(buf)), deadline)
            if not got:
                break
            buf += got
        return parse_positions(strip(buf), ids)

    def read_reg(self, sid: int, reg: int, n: int, tries: int = READ_TRIES) -> bytes | None:
        """READ n bytes from one servo, again after a missing or corrupted reply; None if every try failed."""
        with self.quiet:
            for _ in range(tries):
                try:
                    r = self.bus.transact(sid, READ, bytes([reg, n]), timeout=READ_TIMEOUT)
                except IOError:  # bad checksum
                    r = None
                if r is not None and len(r[1]) == n:
                    return r[1]
            return None

    # ---------------------------------------------------------------- reading
    def positions(self) -> np.ndarray:
        """Raw positions (steps), one turn."""
        with self.quiet:
            got = {}
            if self.sync_read is not False:
                got = self._sync_read_positions()
                if self.sync_read is None:
                    self.sync_read = bool(got)  # no frame at all: these servos do not answer SYNC READ
            self.stats["steps"] += 1
            for sid in self.ids:
                if sid not in got:
                    if self.sync_read:
                        self.stats["reread"] += 1
                    b = self.read_reg(sid, REG_POS, 2, READ_TRIES if sid in self._raw else FIRST_TRIES)
                    if b is not None:
                        got[sid] = b[0] | b[1] << 8
                if sid in got:
                    self._raw[sid], self._stale[sid] = got[sid], 0
                    continue
                self._stale[sid] += 1
                self.stats["stale"] += 1
                if sid not in self._raw:
                    raise IOError("ID %d did not answer" % sid)
                if self._stale[sid] > STALE_MAX:
                    raise IOError("ID %d: no good position for %d steps" % (sid, self._stale[sid]))
            return np.array([self._raw[sid] for sid in self.ids], dtype=np.int64) % 4096

    def angles(self) -> np.ndarray:
        steps = (self.positions() - self.center + 2048) % 4096 - 2048
        q = self.default_angles.copy()
        q[self.active_joint_indices] = self.sign * steps / self.tpr - self.bias
        return q

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """(angles, speeds) in the joint frame, rad and rad/s."""
        t, q = time.monotonic(), self.angles()
        dq = np.zeros_like(q) if self._last is None else (q - self._last[1]) / max(t - self._last[0], 1e-3)
        self._last = (t, q)
        return q, dq

    def status(self) -> dict[int, tuple[float, int]]:
        """Per active servo: (supply voltage V, temperature C). One READ each."""
        out = {}
        for sid in self.ids:
            b = self.read_reg(sid, REG_VOLT, 2)
            if b is None:
                raise IOError("ID %d did not answer" % sid)
            out[sid] = (b[0] / 10.0, b[1])
        return out

    # ---------------------------------------------------------------- writing
    def write(self, targets: np.ndarray) -> None:
        q = np.clip(np.asarray(targets, dtype=float)[self.active_joint_indices], self.lo, self.hi)
        steps = np.clip(np.round(self.center + self.sign * (q + self.bias) * self.tpr), 0, 4095).astype(int)
        self._sync_write(REG_GOAL_POS, [bytes([s & 0xFF, s >> 8]) for s in steps])

    def ankle_bias(self, degrees: float) -> None:
        """Experiment (2026-12-02, balance range off centre): both ankles lean the robot `degrees` forward of what
        the caller commands and reads, as if both ankle zeros were shifted. Nothing is written to the servos' EEPROM."""
        self.bias[:] = 0.0
        for name, sign in (("left_ankle", 1.0), ("right_ankle", -1.0)):  # as sysid_balance.py's SIGNS
            self.bias[self.names.index(name)] = sign * np.radians(degrees)

    def torque(self, on: bool) -> None:
        self._sync_write(REG_TORQUE, [bytes([1 if on else 0])] * len(self.ids))

    def torque_off_each(self) -> None:
        """Torque off servo by servo with acknowledgement (the e-stop's second try)."""
        with self.quiet:
            for sid in self.ids:
                try:
                    self.bus.write(sid, REG_TORQUE, b"\x00")
                except IOError:
                    pass


def parse_positions(buf: bytes, ids: list[int]) -> dict[int, int]:
    """{id: position} from concatenated 8-byte status packets (FF FF id 04 err p0 p1 chk); a packet with a wrong
    length or checksum, or from an ID not asked, is dropped and the search goes on one byte later."""
    out, i = {}, 0
    while i + 8 <= len(buf):
        frame = buf[i + 2:i + 8]
        if (buf[i:i + 2] == b"\xff\xff" and frame[1] == 4 and frame[0] in ids
                and frame[-1] == ~sum(frame[:-1]) & 0xFF):
            out.setdefault(frame[0], frame[3] | frame[4] << 8)
            i += 8
        else:
            i += 1
    return out


assert REG_TEMP == REG_VOLT + 1  # status() reads both in one READ
