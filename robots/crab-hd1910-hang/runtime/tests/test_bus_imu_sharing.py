"""The servo bus and the IMU side by side (2026-12-15): replies that arrive late are used, the BNO085 is read directly,
and only while no servo replies. The causes behind most of 14 December's stops."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import hardware  # noqa: E402
from controller import Controller, Safety  # noqa: E402
from test_runtime import ROBOT, rig  # noqa: E402


# ---- the bus read
class SlowPort:
    """A port whose replies come in over time, as on the wire: `at(k)` is when byte k is in, after the request."""

    def __init__(self, port, at):
        self._p, self._at, self._t = port, at, 0.0

    def write(self, b):
        self._t = time.monotonic()
        return self._p.write(b)

    def _ready(self):
        dt, n = time.monotonic() - self._t, len(self._p.out)
        taken = self._total - n if hasattr(self, "_total") else 0
        return sum(1 for k in range(taken, taken + n) if self._at(k) <= dt)

    @property
    def in_waiting(self):
        return self._ready()

    def reset_input_buffer(self):
        self._p.reset_input_buffer()

    def read(self, n):
        end = time.monotonic() + self.timeout
        while self._ready() < n and time.monotonic() < end:
            time.sleep(0.0001)
        return self._p.read(min(n, self._ready()))

    def __getattr__(self, k):
        return getattr(self._p, k)


def slow(s, port, at):
    sp = SlowPort(port, at)
    write = sp.write

    def counted(b):
        r = write(b)
        sp._total = len(port.out)
        return r
    sp.write = counted
    s.bus.port = sp
    return sp


def test_replies_received_while_the_thread_was_held_off_are_used():
    port, s, _ = rig()
    read = port.read

    def held_off(n):
        b = read(n)
        time.sleep(0.012)                   # the replies came in time, this thread got the CPU back late
        return b
    port.read = held_off
    raw, ok = s.read_state(allow_fallback=False, retries=2)
    assert ok.all() and np.array_equal(raw, s.zero) and s.late_reads == 1 and not s.errors


def test_a_slow_tail_is_waited_for():
    """The last servos in read order answering 6.5 ms after the request (the right side's, 14 Dec): inside the budget."""
    port, s, _ = rig()
    slow(s, port, lambda k: 0.003 + 0.0035 * k / 176)
    _, ok = s.read_state(allow_fallback=False, retries=2)
    assert ok.all() and not s.errors


def test_one_lost_reply_does_not_spend_the_budget():
    port, s, _ = rig()
    port.servos.pop(s.ids[4])
    slow(s, port, lambda k: 0.001)
    t = time.monotonic()
    _, ok = s.read_state(allow_fallback=False, retries=2)
    assert list(np.flatnonzero(~ok)) == [4] and time.monotonic() - t < 0.011\
        and s.last_retried == [int(s.ids[4])]


# ---- the IMU's packets
def report(rid, v, scale):
    return bytes([rid, 1, 3, 0]) + np.round(np.asarray(v) * scale).astype("<i2").tobytes()


GOOD = bytes([0xFB, 0, 0, 0, 0]) + report(2, (0.5, -0.25, 1.0), 512) + report(6, (0, 0, 9.8125), 256)


class Chip:
    """The BNO085's side of a read: a packet under a 4-byte header; a short read is continued under a new header with
    the continuation bit; zeros when nothing waits."""

    def __init__(self):
        self.queue, self.seq, self.reads, self.cont = [], 0, [], False

    def put(self, cargo, channel=3):
        self.queue.append((channel, bytes(cargo)))

    def read(self, n):
        self.reads.append(n)
        if not self.queue:
            return bytes(n)
        channel, cargo = self.queue[0]
        length = len(cargo) + 4
        head = bytes([length & 255, length >> 8 | (0x80 if self.cont else 0), channel, self.seq])
        self.seq = (self.seq + 1) & 255
        sent, rest = cargo[:n - 4], cargo[max(n - 4, 0):]
        if rest:
            self.queue[0], self.cont = (channel, rest), True
        else:
            self.queue.pop(0)
            self.cont = False
        return (head + sent).ljust(n, b"\0")


def test_both_reports_in_one_transfer_and_a_check():
    chip = Chip()
    r = hardware.BnoReports(chip.read)
    r.poll()
    assert not r.values and chip.reads == [r.WIDTH]             # nothing waiting: one read
    chip.reads.clear()
    chip.put(GOOD)
    r.poll()
    assert np.allclose(r.values[2], (0.5, -0.25, 1.0)) and np.allclose(r.values[6], (0, 0, 9.8125))
    assert chip.reads == [r.WIDTH, 4] and min(r.times.values()) > 0


def test_a_long_packet_is_completed_by_its_continuation():
    chip = Chip()
    r = hardware.BnoReports(chip.read)
    chip.put(GOOD[:5] + report(2, (0.1, 0.2, 0.3), 512) * 3 + GOOD[5:])
    r.poll()
    assert np.allclose(r.values[2], (0.5, -0.25, 1.0)) and 6 in r.values


@pytest.mark.parametrize("cargo, raw, what", [
    (b"\0" * 25, None, "report 0x00"),                         # Adafruit's "KeyError: 0"
    (GOOD[:15] + report(6, (90, 0, 0), 256), None, "out of range"),
    (None, b"\xff" * 29, "header"), (None, b"\x1d\x00\x0b\x00" + bytes(25), "header")])
def test_a_corrupt_packet_is_refused_and_the_next_one_read(cargo, raw, what):
    chip = Chip()
    read = chip.read
    r = hardware.BnoReports(lambda n: raw[:n] if raw and not r.packets_seen else read(n))
    r.packets_seen = 0
    if cargo:
        chip.put(cargo)
    with pytest.raises(hardware.BadPacket, match=what):
        r.poll()
    r.packets_seen = 1
    chip.put(GOOD)
    r.poll()
    r.poll()
    assert np.allclose(r.values[2], (0.5, -0.25, 1.0))


def test_a_chip_that_restarted_is_told_apart():
    chip = Chip()
    r = hardware.BnoReports(chip.read)
    chip.put(b"\x01", channel=1)
    r.poll()                                                    # at start-up it is the chip's hello
    chip.put(GOOD)
    r.poll()
    chip.put(b"\x01", channel=1)
    with pytest.raises(hardware.ChipReset):
        r.poll()


# ---- taking turns
def sharing(monkeypatch, quiet):
    """The control loop on the fake bus, with an IMU that refuses a read while the servos reply (Harambot, 2026-12)."""
    port, s, _ = rig()
    replying = threading.Event()
    read = port.read

    def burst(n):
        replying.set()
        time.sleep(0.004)
        replying.clear()
        return read(n)
    port.read = burst

    def opened(self):
        chip = Chip()
        last = [0.0]

        def wire(n):
            if replying.is_set():
                raise OSError(5, "Input/output error")
            if time.monotonic() - last[0] > 0.02:
                last[0] = time.monotonic()
                chip.put(GOOD)
            time.sleep(0.0005)
            if replying.is_set():
                raise OSError(5, "Input/output error")
            return chip.read(n)
        r = hardware.BnoReports(wire)

        def read_direct():
            with self.quiet:
                r.poll()
            return r.values.get(2, np.zeros(3)), r.values.get(6, np.zeros(3)), r.times[2], r.times[6]
        return read_direct
    monkeypatch.setattr(hardware.Imu, "_open", opened)
    imu = hardware.Imu(np.eye(3), quiet=s.lock if quiet else None)
    if not quiet:
        imu.turn = lambda: None                                 # as until 14 Dec: whenever it likes
    ctl = Controller(s, imu, ROBOT, True, Safety(stagger_s=0.001))
    ctl.start()
    try:
        ages = []
        for _ in range(60):
            time.sleep(0.02)
            ages.append(imu.age())
        return imu, np.array(ages[10:]), ctl
    finally:
        ctl.close()


def test_the_imu_is_read_only_while_no_servo_replies(monkeypatch):
    imu, _, _ = sharing(monkeypatch, quiet=False)
    assert imu.error_types["OSError"] > 5                       # the fault, reproduced
    imu, ages, ctl = sharing(monkeypatch, quiet=True)
    assert not imu.bad_reads and np.median(ages) < 0.045 and ages.max() < 0.1
    assert ctl.snapshot()["imu_chip_resets"] == 0


def test_a_move_planned_during_a_stall_starts_at_its_start():
    _, _, ctl = rig()
    ctl.plan = (None, 5.0, 100.0, "getup")
    ctl._shift_clock(0.9, 100.02)                               # the stall was before the plan began
    assert ctl.plan[2] == 100.02
    ctl.plan = (None, 5.0, 100.0, "getup")
    ctl._shift_clock(0.3, 102.0)                                # a stall in the middle: paused by its length
    assert ctl.plan[2] == pytest.approx(100.3)


# ---- what the diagnostic concludes
@pytest.mark.parametrize("bad, resets, says", [
    ((0, 9, 0, 0, 9), 0, "taking turns"), ((5, 9, 5, 5, 9), 0, "100 kHz"), ((0, 0, 0, 3, 9), 0, "Adafruit's driver"),
    ((0, 9, 4, 0, 9), 0, "USB cable"), ((2, 0, 0, 0, 0), 1, "3.3 V"), ((0, 0, 0, 0, 0), 0, "torque on")])
def test_diag_names_the_cause(bad, resets, says):
    import diag
    ph = [{"phase": w[0], "bad_reads": b, "opened": True, "chip_resets": resets} for w, b in zip(diag.WHY, bad)]
    assert any(says in v for v in diag.verdict(ph))


def test_diag_imu_phase_runs_beside_the_bus():
    import diag
    port, s, _ = rig()
    tp = diag.TimedPort(port)
    s.bus.port = tp

    def make(**kw):
        return hardware.Imu(np.eye(3), source=lambda: (np.random.rand(3), (0, 0, 9.81)), **kw)
    ph = diag.imu_phase(None, 50, 0.4, label="x", servos=s, port=tp, turns=True, make=make)
    assert ph["opened"] and ph["bad_reads"] == 0 and ph["bus"]["frames"] > 5 and ph["age_max_s"] < 0.1
    assert "restarts 0" in diag.line(ph)
