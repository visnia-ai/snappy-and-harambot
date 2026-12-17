"""The BNO085 on I2C (bonnet J4, address 0x4A): gyro and gravity in the torso frame, as the simulator's
imu_gyro sensor and -R[2] give them (mico.env.MicoWalkEnv._obs).

Uses Adafruit's CircuitPython driver (adafruit-circuitpython-bno08x on Blinka, hardware/runtime_setup.sh): the
calibrated gyroscope and the game rotation vector (gyro + accelerometer, no magnetometer, so the servo motors don't
disturb it). Gravity in the chip frame is R_chip^T (0, 0, -1) of the game rotation; robot.json "imu.to_torso"
turns both into the torso frame.

The original mode requests both reports at 50 Hz. The independent reader can request different
gyro and orientation rates and publishes the latest pair atomically. Use sequence numbers to
distinguish fresh identical readings from a repeated sample, including when standing still.

The phone can request stream_hz on the 500 kbaud configuration with separate I2C and UART locks.
Other callers keep the original synchronous path or explicitly pass a shared quiet lock.

On the robot Adafruit's driver enables reports, then RawReports reads them straight from /dev/i2c-1. It requests
enough bytes for a typical report in one transfer. The SHTP header indicates the valid length, including the
header itself. Longer packets continue under a new header with the continuation bit. A null header ends the poll.

read() raises when either required report is older than STALE_S. Reading an empty packet or receiving just one
of the two reports does not refresh the other report's timestamp."""
from __future__ import annotations

import os
import struct
import threading
import time
from typing import NamedTuple

import numpy as np

POLL_S = 0.002  # pause between drains of the chip's queue
STALE_S = 0.1  # read() raises past this age


CHANNEL_REPORTS = 3  # SHTP channel of the input sensor reports
REPORT_GYRO, REPORT_GAME_QUAT = 0x02, 0x08
REPORT_LEN = {0xFB: 5, 0xFA: 5,  # time base, time rebase
              0x01: 10, 0x02: 10, 0x03: 10, 0x04: 10, 0x05: 14, 0x06: 10, 0x07: 16, 0x08: 12, 0x09: 14}
MAX_PACKETS = 12  # per poll; a backlog longer than that is finished on the next one
MAX_CARGO = 1024  # bytes read of one packet at a time; the rest follows as a continuation
SENSOR_READ_BYTES = 4 + REPORT_LEN[0xFB] + REPORT_LEN[REPORT_GAME_QUAT]


class ReportStamp(NamedTuple):
    """Monotonic host receipt and SH-2 timing relative to the interrupt (not wired on J4)."""

    received: float
    sequence: int
    offset_us: int
    count: int
    missing: int


def _decode(stream: bytes, reference: int):
    """Track base and rebase across continuations. SH-2 uses signed 100 us ticks."""
    out, i = [], 0
    while i < len(stream):
        rid = stream[i]
        n = REPORT_LEN.get(rid)
        if n is None:
            return out, b"", reference
        if i + n > len(stream):
            break
        if rid == 0xFB:
            reference = -struct.unpack_from("<i", stream, i + 1)[0]
        elif rid == 0xFA:
            reference += struct.unpack_from("<i", stream, i + 1)[0]
        elif rid in (REPORT_GYRO, REPORT_GAME_QUAT):
            delay = ((stream[i + 2] & 0xFC) << 6) | stream[i + 3]
            fmt, scale = ("<3h", 512.) if rid == REPORT_GYRO else ("<4h", 16384.)
            values = tuple(v / scale for v in struct.unpack_from(fmt, stream, i + 4))
            out.append((rid, values, stream[i + 1], (reference + delay) * 100))
        i += n
    return out, stream[i:], reference


def parse_reports(stream: bytes) -> tuple[list[tuple[int, tuple]], bytes]:
    """([(report id, values)], bytes left over) from the cargo of sensor-report packets. Gyro: (x, y, z) rad/s
    (Q9); game rotation: (i, j, k, real) (Q14). A report cut off by the end of a read is left over, to be
    completed by the continuation; an unknown report id ends the parse, as its length is not known."""
    reports, rest, _ = _decode(stream, 0)
    return [(rid, values) for rid, values, _, _ in reports], rest


class RawReports:
    """The newest gyro and game rotation from the chip, read with as few I2C transfers as the protocol allows.
    read(n) does one I2C read of n bytes (os.read on /dev/i2c-1 with the chip's address set)."""

    def __init__(self, read):
        self._read = read
        self._rest = b""  # a report cut off at the end of a read
        self._parsing = False  # the packet being continued is a sensor-report packet
        self.gyro = self.game_quaternion = None
        self.report_times: dict[int, float] = {}
        self.stamps: dict[int, ReportStamp] = {}
        self._reference = 0
        self.repeats = self.full_polls = 0
        self.packets = 0

    def poll(self, *, single=False) -> int:
        """Drain the queue, or return at a complete packet for immediate publication by the reader."""
        got, seen = 0, set()
        width = min(MAX_CARGO, SENSOR_READ_BYTES)
        for _ in range(MAX_PACKETS):
            packet = self._read(width)
            received = time.monotonic()
            if len(packet) < 4:
                raise IOError("Incomplete IMU packet header")
            length = (packet[0] | packet[1] << 8) & 0x7FFF
            if length <= 4 or length == 0x7FFF:  # nothing waiting (0), or a bus that returned FF FF
                break
            self.packets += 1
            if not packet[1] & 0x80 or packet[2] != CHANNEL_REPORTS:
                self._rest, self._parsing, self._reference = b"", packet[2] == CHANNEL_REPORTS, 0
            if self._parsing:
                reports, self._rest, self._reference = _decode(self._rest + packet[4:length], self._reference)
                for rid, values, seq, offset in reports:
                    old = self.stamps.get(rid)
                    if old is not None and old.sequence == seq:
                        self.repeats += 1
                        continue
                    missing = old.missing + ((seq - old.sequence - 1) & 255) if old else 0
                    self.stamps[rid] = ReportStamp(received, seq, offset, old.count + 1 if old else 1, missing)
                    if rid == REPORT_GYRO:
                        self.gyro = values
                    else:
                        self.game_quaternion = values
                    self.report_times[rid] = received
                    seen.add(rid)
                    got += 1
            if length > len(packet):
                width = min(MAX_CARGO, 4 + length - len(packet))
            elif single and got:
                break
            else:
                width = 4 if len(seen) == 2 else min(MAX_CARGO, SENSOR_READ_BYTES)
        else:
            self.full_polls += 1
        return got


def quat_to_matrix(i: float, j: float, k: float, w: float) -> np.ndarray:
    return np.array([[1 - 2 * (j * j + k * k), 2 * (i * j - k * w), 2 * (i * k + j * w)],
                     [2 * (i * j + k * w), 1 - 2 * (i * i + k * k), 2 * (j * k - i * w)],
                     [2 * (i * k - j * w), 2 * (j * k + i * w), 1 - 2 * (i * i + j * j)]])


class IMU:
    def __init__(self, robot: dict, bno=None, quiet=None, threaded: bool = False, raw=None, *,
                 gyro_hz: int = 50, orientation_hz: int = 50):
        """quiet: a lock held whenever the servo bus is in use (Servos.quiet); the chip is only read outside it.
        bno: a driver object to read through its gyro / game_quaternion properties (tests; raw=False forces it on
        the robot). raw: a RawReports to read with (made on the robot when not given)."""
        cfg = robot["imu"]
        if "stream_hz" in cfg:
            if robot["servo"]["baud"] != 500_000:
                raise ValueError("Independent phone IMU requires the 500 kbaud bus")
            gyro_hz, orientation_hz = cfg["stream_hz"]
            threaded, quiet = True, None
        if any(type(hz) is not int or not 50 <= hz <= 400 for hz in (gyro_hz, orientation_hz)):
            raise ValueError("IMU rates must be integers between 50 and 400 Hz")
        if not threaded and max(gyro_hz, orientation_hz) > 50:
            raise ValueError("High rates require the independent reader")
        self.threaded = threaded
        self._poll_s = min(POLL_S, .15 / max(gyro_hz, orientation_hz))
        self._fd = None
        self._i2c = None
        self.quiet = quiet if quiet is not None else threading.RLock()
        self.to_torso = np.array(cfg["to_torso"], dtype=float)
        driver_times = None
        if bno is None:
            try:
                bno, raw, driver_times = self._open(cfg, raw, gyro_hz, orientation_hz)
            except BaseException:
                self._close_bus()
                raise
        self.bno = bno
        self.raw = raw or None
        self._report_times = self.raw.report_times if self.raw else driver_times
        self.stats = {"samples": 0, "new": 0, "errors": 0}
        self._lock = threading.Lock()
        self._sample = None  # oldest receipt, gyro, gravity, pair of report stamps
        self._error = None
        self._stop = threading.Event()
        self._last_raw = None
        self._thread = threading.Thread(target=self._run, name="imu", daemon=True) if threaded else None
        if self._thread:
            self._thread.start()
        try:
            deadline = time.monotonic() + 2.0
            while self._sample is None:
                if not threaded:
                    self._drain()
                if time.monotonic() > deadline:
                    raise IOError(f"the IMU gave no sample in 2 s ({self._error!r})")
                time.sleep(0.005)
        except BaseException:
            self.close()
            raise

    def _open(self, cfg, raw, gyro_hz, orientation_hz):
        driver_times = None
        import board  # Blinka
        import busio
        from adafruit_bno08x import BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_GYROSCOPE
        from adafruit_bno08x.i2c import BNO08X_I2C

        i2c = busio.I2C(board.SCL, board.SDA, frequency=400_000)
        self._i2c = i2c
        if raw is False:
            driver_times = {}

            class TimestampedDriver(BNO08X_I2C):
                def _process_report(self, report_id, report):
                    super()._process_report(report_id, report)
                    if report_id in (REPORT_GYRO, REPORT_GAME_QUAT):
                        driver_times[report_id] = time.monotonic()

            bno = TimestampedDriver(i2c, address=int(cfg["address"]))
        else:
            bno = BNO08X_I2C(i2c, address=int(cfg["address"]))
        bno.enable_feature(BNO_REPORT_GYROSCOPE, round(1_000_000 / gyro_hz))
        bno.enable_feature(BNO_REPORT_GAME_ROTATION_VECTOR, round(1_000_000 / orientation_hz))
        if raw is None:
            import fcntl

            fd = os.open("/dev/i2c-1", os.O_RDWR)
            self._fd = fd
            fcntl.ioctl(fd, 0x0703, int(cfg["address"]))  # I2C_SLAVE
            raw = RawReports(lambda n: os.read(fd, n))
        return bno, raw, driver_times

    def _drain(self) -> bool:
        """Take the packets waiting in the chip; keep the newest gyro and gravity."""
        try:
            with self.quiet:
                if self.raw:
                    if not self.raw.poll(single=self.threaded):
                        return False
                    raw = (self.raw.gyro, self.raw.game_quaternion)
                    if None in raw:
                        return True  # Wait for the first pair before publishing.
                else:
                    raw = (self.bno.gyro, self.bno.game_quaternion)  # each drains the packets waiting in the chip
                if raw[0] is None or raw[1] is None:
                    raise IOError("no gyro or rotation report yet")
                # A test driver supplied directly returns samples on read. Both actual driver paths track packets.
                times = self._report_times
                oldest = time.monotonic() if times is None else min(times[REPORT_GYRO], times[REPORT_GAME_QUAT])
            gyro = np.array(raw[0], dtype=float)
            R = quat_to_matrix(*raw[1])  # chip -> world (z up)
            gravity = R.T @ np.array([0.0, 0.0, -1.0])
            stamps = (self.raw.stamps[REPORT_GYRO], self.raw.stamps[REPORT_GAME_QUAT]) if self.raw else None
            sample = (oldest, self.to_torso @ gyro, self.to_torso @ gravity, stamps)
            with self._lock:
                self._sample = sample
                self.stats["samples"] += 1
                self.stats["new"] += raw != self._last_raw
            self._last_raw = raw
            return bool(self.raw)
        except Exception as e:  # a bad packet or an I2C error: the next drain tries again; read() raises if they go on
            self._error = e
            self.stats["errors"] += 1
            return False

    def _run(self) -> None:
        while not self._stop.is_set():
            # A second report can already be waiting. Only sleep on an empty queue or an error.
            if not self._drain():
                self._stop.wait(self._poll_s)

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                raise IOError("IMU reader did not stop")
        self._close_bus()

    def _close_bus(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if self._i2c is not None:
            self._i2c.deinit()
            self._i2c = None

    def age(self) -> float:
        """Age in seconds of the older of the two required reports."""
        return time.monotonic() - self._sample[0]

    def read_stamped(self):
        """Return the exact report stamps paired with these values, or None for a driver without metadata."""
        if not self.threaded:
            self._drain()
        with self._lock:
            t, gyro, gravity, stamps = self._sample
        age = time.monotonic() - t
        if age > STALE_S:
            raise IOError(f"an IMU gyro or rotation report is {1000 * age:.0f} ms old ({self._error!r})")
        return gyro.copy(), gravity.copy(), stamps

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """(gyro rad/s, gravity unit vector), both in the torso frame: the newest sample."""
        gyro, gravity, _ = self.read_stamped()
        return gyro, gravity
