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

    def __init__(self, port, at, clock=time):
        self._p, self._at, self._t = port, at, 0.0
        self._clock = clock

    def write(self, b):
        self._t = self._clock.monotonic()
        return self._p.write(b)

    def _ready(self):
        dt, n = self._clock.monotonic() - self._t, len(self._p.out)
        taken = self._total - n if hasattr(self, "_total") else 0
        return sum(1 for k in range(taken, taken + n) if self._at(k) <= dt)

    @property
    def in_waiting(self):
        return self._ready()

    def reset_input_buffer(self):
        self._p.reset_input_buffer()

    def read(self, n):
        end = self._clock.monotonic() + self.timeout
        while self._ready() < n and self._clock.monotonic() < end:
            self._clock.sleep(0.0001)
        return self._p.read(min(n, self._ready()))

    def __getattr__(self, k):
        return getattr(self._p, k)


def slow(s, port, at, clock=time):
    sp = SlowPort(port, at, clock)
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


class WireClock:
    def __init__(self):
        self.now = 4.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_one_lost_reply_does_not_spend_the_budget(monkeypatch):
    port, s, _ = rig()
    port.servos.pop(s.ids[4])
    clock = WireClock()
    monkeypatch.setattr(hardware, "time", clock)
    slow(s, port, lambda k: 0.001, clock)
    t = clock.monotonic()
    _, ok = s.read_state(allow_fallback=False, retries=2)
    assert list(np.flatnonzero(~ok)) == [4] and clock.monotonic() - t < 0.011\
        and s.last_retried == [int(s.ids[4])]


@pytest.mark.parametrize("resume_s,recovered", [(0.0101, True), (0.0111, False)])
def test_retry_fits_remaining_position_deadline_after_late_group(monkeypatch, resume_s, recovered):
    port, s, ctl = rig(safety=Safety(stagger_s=0, write_gap_s=0))
    assert ctl.torque_on() == "22 servos on"
    sid = int(s.ids[4])
    write = port.write

    def skip_in_group(request):
        if request[4] != hardware.SYNC_READ:
            return write(request)
        servo = port.servos.pop(sid)
        try:
            return write(request)
        finally:
            port.servos[sid] = servo

    port.write = skip_in_group
    clock = WireClock()
    monkeypatch.setattr(hardware, "time", clock)
    wire = slow(s, port, lambda k: .001, clock)
    read = wire.read
    start = clock.monotonic()
    stalled = False

    def resumed_read(n):
        nonlocal stalled
        data = read(n)
        if not stalled:
            stalled = True
            clock.now = start + resume_s
        return data

    wire.read = resumed_read
    raw, ok = s.read_state(allow_fallback=False, retries=2)
    assert clock.monotonic() - start <= .012
    assert list(np.flatnonzero(~ok)) == ([] if recovered else [4])
    assert s.last_retried == ([sid] if recovered else [])
    if recovered:
        assert raw[4] == s.zero[4]
        for _ in range(ctl.safety.ride_misses + 2):
            clock.now = start + ctl.dt
            start = clock.monotonic()
            stalled = False
            ctl._step(start)
            assert ctl.st.ok.all() and ctl.miss_run == 0
        assert ctl.st.mode == "hold" and not ctl.fault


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


def test_paced_reader_avoids_empty_probes_and_catches_up(monkeypatch):
    chip = Chip()
    clock = [4.]
    monkeypatch.setattr(hardware, "time", type("Clock", (), {"monotonic":lambda:clock[0]}))
    r = hardware.BnoReports(chip.read)
    for i in range(17):
        clock[0] += .02
        chip.put(GOOD)
        if i == 6:
            chip.put(GOOD)  # a slip between the sensor and host clocks
        r.poll(paired=True)
        if i in (0, 8, 16):
            assert not chip.queue
    assert r.stats["paired_stops"] == 14 and r.stats["empty_probe"] == 3
    clock[0] += .044
    chip.put(GOOD)
    chip.put(GOOD)
    r.poll(paired=True)
    assert not chip.queue and r.stats["empty_probe"] == 4
    clock[0] += .02
    chip.put(GOOD[:15])
    chip.put(GOOD[:5]+GOOD[15:])
    r.poll(paired=True)
    assert not chip.queue and r.stats["paired_stops"] == 15
    assert min(r.times.values()) == clock[0]


def test_failure_trace_identifies_empty_probe_and_partial_header(monkeypatch):
    chip = Chip()
    chip.put(GOOD)
    clock = [0.]
    monkeypatch.setattr(hardware, "time", type("Clock", (), {"monotonic":lambda:clock[0]}))
    def fail_probe(n):
        clock[0] += .002
        if n == 4:
            raise OSError(5, "I/O error")
        return chip.read(n)
    r = hardware.BnoReports(fail_probe)
    with pytest.raises(OSError) as exc:
        r.poll()
    trace = r.failure_trace(exc.value)
    assert [t["stage"] for t in trace["reads"]] == ["packet", "probe"]
    assert trace["reads"][-1] == dict(start_s=.002, duration_us=2000, stage="probe",
                                      requested=4, received=0, head="", trailing_ff=0, errno=5)
    r._read = lambda n: b"\x09" + b"\xff"*(n-1)
    with pytest.raises(hardware.BadPacket) as exc:
        r.poll()
    end = r.failure_trace(exc.value)["reads"][-1]
    assert end["head"] == "09ffffff" and end["trailing_ff"] == r.WIDTH-1
    r._read = chip.read
    for _ in range(60):
        r.poll()
    assert len(r.transfers) == 32 and len(trace["reads"]) == 2


def test_reset_in_a_queue_resets_both_sample_clocks():
    chip = Chip()
    r = hardware.BnoReports(chip.read)
    chip.put(GOOD)
    chip.put(b"\x01", channel=1)
    with pytest.raises(hardware.ChipReset):
        r.poll(paired=True)
    assert not r.values and not max(r.times.values())
    chip.put(GOOD[:15])
    r.poll(paired=True)
    assert r.times[2] and not r.times[6]


def test_a_long_packet_is_completed_by_its_continuation():
    chip = Chip()
    r = hardware.BnoReports(chip.read)
    chip.put(GOOD[:5] + report(2, (0.1, 0.2, 0.3), 512) * 3 + GOOD[5:])
    r.poll()
    assert np.allclose(r.values[2], (0.5, -0.25, 1.0)) and 6 in r.values


@pytest.mark.parametrize("extra_reports", [0, 3])
def test_corrupt_payload_cannot_refresh_an_earlier_report(extra_reports):
    chip = Chip()
    reader = hardware.BnoReports(chip.read)
    chip.put(GOOD)
    reader.poll(paired=True)
    timestamps = reader.times.copy()
    original = reader.values[hardware.GYRO].copy()

    changed = report(2, (2., 3., 4.), 512)
    corrupt = report(6, (90., 0., 0.), 256)
    chip.put(GOOD[:5] + changed * (extra_reports+1) + corrupt)
    with pytest.raises(hardware.BadPacket, match="out of range"):
        reader.poll(paired=True)
    reader.poll(paired=True)
    assert reader.times == timestamps
    np.testing.assert_array_equal(reader.values[hardware.GYRO], original)

    chip.put(GOOD[:5] + changed)
    reader.poll(paired=True)
    assert reader.times[hardware.GYRO] > timestamps[hardware.GYRO]
    assert reader.times[hardware.GRAVITY] == timestamps[hardware.GRAVITY]
    np.testing.assert_array_equal(reader.values[hardware.GYRO], (2., 3., 4.))


def test_read_failure_discards_unfinished_payload():
    chip = Chip()
    interrupted = False

    def wire(width):
        nonlocal interrupted
        if chip.cont and not interrupted:
            interrupted = True
            raise OSError(5, "continuation interrupted")
        return chip.read(width)

    reader = hardware.BnoReports(wire)
    chip.put(GOOD + GOOD[5:])
    with pytest.raises(OSError, match="continuation interrupted"):
        reader.poll()
    reader.poll()
    assert not reader.values and not max(reader.times.values())
    chip.put(GOOD)
    reader.poll()
    assert set(reader.values) == {hardware.GYRO, hardware.GRAVITY}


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
    assert ph["distinct_gyro"] > 0 and ph["observed_s"] >= .39
    assert ph["resets_per_min"] == 0 and not ph["imu_transfers"]
    assert "restarts 0" in diag.line(ph)


@pytest.mark.parametrize("stall", [0.008, 0.030, 0.120])
def test_replies_waiting_after_a_long_stall_are_used(stall):
    """The thread held off far past the deadline (a garbage collection, another process): the replies are in the port's
    buffer by then. A single read that was thrown away refused torque-on (15 Dec, found by a test that failed at times)."""
    port, s, _ = rig()
    write = port.write

    def stalled(b):
        n = write(b)
        time.sleep(stall)
        return n
    port.write = stalled
    _, ok = s.read_state(allow_fallback=False)
    assert ok.all() and not s.errors["deadline"]
    assert s._checked_read(5, hardware.hd.POS) == s.zero[5]


def test_a_port_that_babbles_past_the_deadline_is_left():
    port, s, _ = rig()
    port.write = lambda b: len(b)
    port.read = lambda n: b"\x00" * n                    # noise for ever, never a reply
    type(port).in_waiting, keep = property(lambda self: 64), type(port).in_waiting
    try:
        t = time.monotonic()
        _, ok = s.read_state(allow_fallback=False)
        assert not ok.any() and time.monotonic() - t < 0.1
    finally:
        type(port).in_waiting = keep


def test_diags_hold_traffic_moves_nothing():
    """The traffic of a hold with torque off: six writes a frame of each servo's own torque limit, no goal, no torque."""
    import diag
    port, s, _ = rig()
    hd = hardware.hd
    before = {i: (f.get(hd.GOAL), f.get(hd.TORQUE_LIMIT), f.get(hd.TORQUE)) for i, f in port.servos.items()}
    sent, write = [], port.write
    port.write = lambda b: (sent.append(bytes(b)), write(b))[1]
    go = diag.same_limit_writes(s, [[0, 1, 2], list(range(3, 22))], gap_s=0)
    sent.clear()
    go()
    assert len(sent) == 2 and all(b[4] == 0x83 and b[5] == hd.TORQUE_LIMIT[0] for b in sent)
    assert before == {i: (f.get(hd.GOAL), f.get(hd.TORQUE_LIMIT), f.get(hd.TORQUE)) for i, f in port.servos.items()}


@pytest.mark.parametrize("downtime", [0., .1])
def test_a_restarted_chip_gets_its_reports_back_at_once(monkeypatch, downtime):
    """The robot, 15 Dec: every ~30 s one garbled read, no answer for ~0.1 s, then the chip's hello, its reports off.
    Opening it again through Adafruit's driver took 1.8 s, past what a get-up waits; asking for the reports again does not."""
    chip, state = Chip(), {"on": {2, 6}, "down": 0.0, "last": 0.0, "opens": 0, "cause": 1}

    def opened(self):
        state["opens"] += 1

        def wire(n):
            now = time.monotonic()
            if now < state["down"]:
                raise OSError(5, "Input/output error")
            if state["on"] == {2, 6} and now - state["last"] > 0.02:
                state["last"] = now
                chip.put(GOOD)
            return chip.read(n)
        r = hardware.BnoReports(wire)

        def reenable():
            for rid in (2, 6):
                self._commands += 1
                b = hardware.feature_command(rid, self.report_us, self._commands)
                if time.monotonic() < state["down"]:
                    raise OSError(5, "Input/output error")
                if state["cause"]:
                    chip.put(bytes([0xF8, state["cause"]]) + bytes(14), channel=2)
                    state["cause"] = 0
                assert len(b) == b[0] == 21 and b[2] == 2 and b[4] == 0xFD and int.from_bytes(b[9:13], "little") == 20000
                state["on"].add(b[5])
        self._reenable, self._cause = reenable, lambda: r.reset_cause

        def read_direct():
            r.poll()
            return r.values.get(2, np.zeros(3)), r.values.get(6, np.zeros(3)), r.times[2], r.times[6]
        return read_direct
    monkeypatch.setattr(hardware.Imu, "_open", opened)
    imu = hardware.Imu(np.eye(3), report_us=20000)
    try:
        time.sleep(0.2)
        assert imu.age() < 0.05
        chip.queue.clear()
        state["on"], state["down"] = set(), time.monotonic() + downtime
        chip.put(b"\x00" * 30, channel=0)
        chip.put(b"\x01", channel=1)
        worst = 0.0
        for _ in range(100):
            time.sleep(0.01)
            worst = max(worst, imu.age())
        assert imu.resets[0]["cause"]=="power-on reset"
        assert imu.chip_resets == 1 and state["opens"] == 1 and worst < 0.3 and imu.age() < 0.05 and imu.error is None
    finally:
        imu.close()


def test_the_frame_keeps_room_for_the_voltage_beside_the_imus_turn():
    """(Judged by the plan of the frame, not this machine's clock.) A hold on the robot (15 Dec): 4 ms of bus read, 4 ms for the IMU and five 2 ms gaps put the last write at 18.4 ms,
    and the voltage guard went blind for up to 2.5 s. The gaps make room: written by 14 ms, the voltage read each frame."""
    port, s, ctl = rig()
    read = s.read_state
    s.read_state = lambda **k: (time.sleep(0.0035), read(**k))[1]
    ctl.imu.poll_ms = [4.2] * 50
    ctl.imu.turn = lambda: time.sleep(0.0042)
    ctl.start()
    try:
        assert ctl.torque_on() == "22 servos on"
        time.sleep(0.5)
        plans, write = [], s.write_targets

        def planned(tgt, groups, gap, **k):
            plans.append(time.monotonic() - ctl.frame_t0 + gap * (len(groups) - 1) + 0.0042)
            write(tgt, groups, gap, **k)
        s.write_targets = planned
        time.sleep(1.0)
        assert len(plans) > 30 and np.median(plans) < ctl.safety.write_by_s + 0.0005
    finally:
        ctl.close()


def test_an_imu_restart_is_noted_with_the_supplies(tmp_path):
    _, _, ctl = rig()
    ctl.log_dir = tmp_path
    ctl.imu.resets, ctl.imu.chip_resets = [{"t": "16:20:00", "cause": hardware.RESET_CAUSES[1]}], 1
    ctl.start()
    try:
        time.sleep(0.5)
        e = [x for x in ctl.st.events if "IMU restarted" in x]
        assert len(e) == 1 and "power-on reset" in e[0] and "7.4 V" in e[0]
        assert ctl.snapshot()["imu_resets"][0]["servo_v_min"] == 7.4
        assert "imu_restart" in (ctl.log_dir / "power.txt").read_text()         # with torque off too
    finally:
        ctl.close()


def test_closed_controller_releases_gc_hook():
    import gc
    _, _, ctl = rig()
    ctl.start()
    try:
        assert ctl._gc_timer in gc.callbacks
    finally:
        ctl.close()
    assert ctl._gc_timer not in gc.callbacks


def test_imu_pause_log_distinguishes_report_ages_from_poll_progress(monkeypatch):
    from types import SimpleNamespace
    _, _, ctl = rig()
    events = []
    ctl.power_log = SimpleNamespace(mark=lambda event, **data: events.append((event,data)))
    ctl.st.mode = "policy"
    ctl.policy = SimpleNamespace(name="walk")
    ctl.imu_ages = (.123, float("inf"))
    ctl.imu.last_turn, ctl.imu.poll_started, ctl.imu.bus_acquired = 10., 10.001, 10.002
    monkeypatch.setattr(time, "monotonic", lambda: 10.02)
    ctl._pause_imu(10.)
    ctl._pause_imu(10.02)
    ctl._resume_imu(10.14)
    assert [k for k,_ in events] == ["imu_interruption", "imu_resumed"]
    assert events[0][1]["sample_ms"] == [123., None]
    assert events[0][1]["milestone_age_ms"] == dict(last_turn=20., poll_started=19., bus_acquired=18.)
    assert events[1][1]["paused_ms"] == 140.

@pytest.mark.parametrize("codes,expected", [([3,0,0],3), ([0,4,0],4), ([0,0],None), ([255,1],1)])
def test_system_reset_cause_survives_subsystem_replies(codes, expected):
    chip = Chip()
    reader = hardware.BnoReports(chip.read)
    for code in codes:
        chip.put(bytes([0xF8, code]) + bytes(14), channel=2)
    reader.poll()
    assert reader.reset_cause == expected
    assert [bytes.fromhex(reply)[1] for reply in reader.product_replies] == codes
    chip.put(GOOD)
    reader.poll()
    chip.put(b"\x01", channel=1)
    with pytest.raises(hardware.ChipReset):
        reader.poll()
    assert reader.reset_cause is None and not reader.product_replies
