"""Servos.positions() on a bus that corrupts replies: every value used passed its checksum, a bad reply is read
again, a servo that stays unread keeps its last position and then raises. No hardware: the bus is faked."""
import errno
import random

import numpy as np
import pytest

from harambot_runtime import servos as sv
from harambot_runtime.config import apply_calibration

IDS = [10, 11, 12, 20, 21]
ROBOT = {"servo": {"sign": 1, "center": 2048, "ticks_per_rad": 651.9, "baud": 250000},
         "joints": [{"id": i, "lo": -1.0, "hi": 1.0} for i in IDS]}


def frame(sid, pos):
    body = bytes([sid, 4, 0, pos & 0xFF, pos >> 8])
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


def drop_ones(b, rng, p):
    """The bus's fault: 1-bits read as 0."""
    return bytes(x & ~sum(1 << k for k in range(8) if rng.random() < p) & 0xFF for x in b)


class FakeBus:
    def __init__(self, p=0.0, sync=True, dead=(), seed=0):
        self.fd, self.p, self.sync, self.dead, self.rng = -1, p, sync, set(dead), random.Random(seed)
        self.pos = {i: 1000 + 37 * k for k, i in enumerate(IDS)}
        self.singles = 0
        self._pending = b""

    def close(self):
        pass

    def sync_request(self):
        self._pending = b"".join(drop_ones(frame(i, self.pos[i]), self.rng, self.p)
                                 for i in IDS if i not in self.dead) if self.sync else b""

    def _read(self, n, deadline):
        out, self._pending = self._pending[:n], self._pending[n:]
        return out

    def transact(self, sid, instr, params=b"", timeout=0.02):
        self.singles += 1
        if sid in self.dead:
            return None
        r = drop_ones(frame(sid, self.pos[sid]), self.rng, self.p)
        if r[:4] != frame(sid, 0)[:4]:
            return None
        if r[-1] != ~sum(r[2:-1]) & 0xFF:
            raise IOError("bad checksum")
        return r[4], r[5:7]


def make(monkeypatch, **kw):
    bus = FakeBus(**kw)
    monkeypatch.setattr(sv, "Bus", lambda port, baud: bus)
    monkeypatch.setattr(sv.Servos, "_send", lambda self, body: bus.sync_request())
    return sv.Servos(ROBOT), bus


def test_clean_bus_needs_no_reread(monkeypatch):
    s, bus = make(monkeypatch)
    assert s.positions().tolist() == [bus.pos[i] for i in IDS]
    assert s.sync_read is True and bus.singles == 0 and s.stats["reread"] == 0


@pytest.mark.parametrize("baud", [250_000, 500_000])
def test_sync_read_groups_preserve_joint_order_and_reread_a_missing_position(monkeypatch, baud):
    ids = list(range(10, 29))
    robot = {"servo": dict(ROBOT["servo"], baud=baud),
             "joints": [{"id": sid, "lo": -1.0, "hi": 1.0} for sid in ids]}
    bus = FakeBus()
    bus.pos = {sid: 1500 + sid for sid in ids}
    events = []

    def send(self, body):
        group = list(body[5:])
        events.append(group)
        bus._pending = b"".join(frame(sid, bus.pos[sid]) for sid in group if sid != ids[-1])

    monkeypatch.setattr(sv, "Bus", lambda port, speed: bus)
    monkeypatch.setattr(sv.Servos, "_send", send)
    monkeypatch.setattr(sv.time, "sleep", events.append)
    servos = sv.Servos(robot)

    assert servos.positions().tolist() == list(bus.pos.values())
    expected = [ids[:10], sv.SYNC_READ_500K_GAP, ids[10:]] if baud == 500_000 else [ids]
    assert events == expected
    assert bus.singles == servos.stats["reread"] == 1


def test_corrupted_replies_never_give_a_wrong_position(monkeypatch):
    s, bus = make(monkeypatch, p=0.006)  # about a fifth of the 8-byte replies corrupted
    truth = [bus.pos[i] for i in IDS]
    for _ in range(2000):
        assert s.positions().tolist() == truth
    assert s.sync_read is True and 1000 < s.stats["reread"] < 3500 and s.stats["stale"] < 80


def test_without_sync_read_falls_back_to_single_reads(monkeypatch):
    s, bus = make(monkeypatch, sync=False)
    assert s.positions().tolist() == [bus.pos[i] for i in IDS]
    assert s.sync_read is False and bus.singles == len(IDS)


def test_unread_servo_keeps_its_position_then_raises(monkeypatch):
    s, bus = make(monkeypatch)
    first = s.positions()
    bus.dead.add(12)
    bus.pos[10] += 5
    for _ in range(sv.STALE_MAX):
        q = s.positions()
        assert q[2] == first[2] and q[0] == first[0] + 5
    with pytest.raises(IOError):
        s.positions()


def test_servo_silent_from_the_start_raises(monkeypatch):
    s, _ = make(monkeypatch, dead=[20])
    with pytest.raises(IOError):
        s.positions()


def test_parser_resyncs_after_a_bad_packet():
    good = frame(11, 2222)
    bad = bytearray(frame(10, 1111)); bad[5] &= 0x0F
    assert sv.parse_positions(bytes(bad) + good, IDS) in ({11: 2222}, {10: 1111 & 0x0FFF, 11: 2222})
    assert sv.parse_positions(b"\x00\xff" + good, IDS) == {11: 2222}
    assert np.array(list(sv.parse_positions(good + good, IDS).values())).tolist() == [2222]


def test_transmit_wait_checks_the_hardware_empty_bit(monkeypatch):
    s, bus = make(monkeypatch)
    s._can_check_tx = True
    states = iter((0, sv.TX_EMPTY))
    calls = []

    def ioctl(fd, request, status, mutate):
        assert (fd, request, mutate) == (bus.fd, sv.TX_STATUS, True)
        calls.append("status")
        status[0] = next(states)

    monkeypatch.setattr(sv.fcntl, "ioctl", ioctl)
    monkeypatch.setattr(sv.time, "sleep", lambda _: None)
    monkeypatch.setattr(sv.time, "monotonic_ns", lambda: 0)
    monkeypatch.setattr(sv.termios, "tcdrain", lambda _: pytest.fail("Hardware wait unexpectedly fell back"))
    s._wait_transmit(0, 65)
    assert calls == ["status", "status"]


def test_transmit_wait_falls_back_on_an_unsupported_port(monkeypatch):
    s, bus = make(monkeypatch)
    s._can_check_tx = True
    calls = []

    def ioctl(*args):
        calls.append("status")
        raise OSError(errno.ENOTTY, "unsupported ioctl")

    monkeypatch.setattr(sv.fcntl, "ioctl", ioctl)
    monkeypatch.setattr(sv.time, "sleep", lambda _: None)
    monkeypatch.setattr(sv.termios, "tcdrain", lambda fd: calls.append(fd))
    s._wait_transmit(0, 65)
    s._wait_transmit(0, 65)
    assert calls == ["status", bus.fd, bus.fd]


def test_calibrated_servo_mapping_and_signs_preserve_inactive_policy_slots(monkeypatch):
    neck = dict(id=50, name="neck_yaw", lo=-1.0, hi=1.0, default=0.25)
    robot = dict(servo=dict(ROBOT["servo"]), imu=dict(address=74, confirmed=False), joints=[
        dict(id=10, name="left_hip_roll", lo=-1.0, hi=1.0), neck,
        dict(id=20, name="right_hip_roll", lo=-1.0, hi=1.0),
    ])
    axes = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]
    apply_calibration(robot, {"offsets": {"10": {"joint": "right hip roll", "sign": 1},
                                         "20": {"joint": "left hip roll", "sign": -1}},
                              "imu": dict(to_torso=axes, confirmed=True)})
    assert robot["joints"][1] == dict(id=50, name="neck_yaw", lo=-1.0, hi=1.0, default=0.25)
    assert robot["imu"]["to_torso"] == axes and robot["imu"]["confirmed"]
    bus = FakeBus()
    counts = {10: 1914, 20: 2176}
    packets, releases = [], []

    def send(self, body):
        packets.append(body)
        if body[2] == sv.SYNC_READ:
            bus._pending = b"".join(frame(sid, counts[sid]) for sid in body[5:])
        return 0  # transmit timestamp

    monkeypatch.setattr(sv, "Bus", lambda port, baud: bus)
    monkeypatch.setattr(sv.Servos, "_send", send)
    monkeypatch.setattr(sv.Servos, "_wait_transmit", lambda self, started, size: None)
    monkeypatch.setattr(bus, "write", lambda *args: releases.append(args), raising=False)
    servos = sv.Servos(robot)
    assert servos.active_joint_indices.tolist() == [0, 2]
    q = servos.angles()
    np.testing.assert_allclose(q, [-(2176 - 2048) / servos.tpr, 0.25, (1914 - 2048) / servos.tpr])
    servos.write(q)
    servos.torque(True)
    servos.torque_off_each()
    assert packets[0][3:] == bytes([sv.REG_POS, 2, 20, 10])
    assert packets[1][3:] == bytes([sv.REG_GOAL_POS, 2, 20, 128, 8, 10, 122, 7])
    assert packets[2][3:] == bytes([sv.REG_TORQUE, 1, 20, 1, 10, 1])
    assert releases == [(20, sv.REG_TORQUE, b"\x00"), (10, sv.REG_TORQUE, b"\x00")]


def test_ankle_bias_shifts_both_ankles_in_targets_and_readings(monkeypatch):
    """--ankle-bias: the servo is commanded bias further and read back bias less, mirrored left and right, so the
    caller's frame is unchanged; the other joints are untouched."""
    robot = dict(servo=dict(ROBOT["servo"], sign=-1), joints=[
        dict(id=10, name="left_ankle", lo=-1.0, hi=1.0), dict(id=11, name="right_ankle", lo=-1.0, hi=1.0),
        dict(id=12, name="left_knee", lo=-1.0, hi=1.0)])
    bus, packets = FakeBus(), []
    counts = {10: 2048, 11: 2048, 12: 2048}

    def send(self, body):
        packets.append(body)
        if body[2] == sv.SYNC_READ:
            bus._pending = b"".join(frame(sid, counts[sid]) for sid in body[5:])
        return 0

    monkeypatch.setattr(sv, "Bus", lambda port, baud: bus)
    monkeypatch.setattr(sv.Servos, "_send", send)
    monkeypatch.setattr(sv.Servos, "_wait_transmit", lambda self, started, size: None)
    servos = sv.Servos(robot)
    servos.ankle_bias(3.5)
    b = np.radians(3.5)
    np.testing.assert_allclose(servos.angles(), [-b, b, 0.0], atol=1e-12)  # servos at their zeros
    servos.write(np.zeros(3))
    ticks = round(b * servos.tpr)  # 40
    sent = packets[-1][5:]
    steps = {sent[i]: sent[i + 1] | sent[i + 2] << 8 for i in range(0, len(sent), 3)}
    assert steps == {10: 2048 - ticks, 11: 2048 + ticks, 12: 2048}
    counts.update(steps)
    np.testing.assert_allclose(servos.angles(), 0.0, atol=1 / servos.tpr)  # reads back what was commanded
    servos.ankle_bias(0.0)
    assert not servos.bias.any()
