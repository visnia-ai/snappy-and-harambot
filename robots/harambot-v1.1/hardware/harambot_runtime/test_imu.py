"""IMU.read(), in the loop and from the background thread: the newest sample in the torso frame, driver errors ridden out, an IOError
once samples stop. No hardware: the driver is faked."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from harambot_runtime import imu as im

ROBOT = {"imu": {"address": 74, "to_torso": [[0, -1, 0], [0, 0, -1], [1, 0, 0]]}}


class FakeBNO:
    def __init__(self):
        self.g, self.q, self.fail = (0.1, 0.2, 0.3), (0.0, 0.0, 0.0, 1.0), False

    @property
    def gyro(self):
        if self.fail:
            raise RuntimeError("bad packet")
        return self.g

    @property
    def game_quaternion(self):
        return self.q


def wait(cond, s=1.0):
    t = time.monotonic() + s
    while not cond() and time.monotonic() < t:
        time.sleep(0.002)
    assert cond()


@pytest.mark.parametrize("threaded", [False, True])
def test_read_gives_the_newest_sample_in_the_torso_frame(threaded):
    bno = FakeBNO()
    imu = im.IMU(ROBOT, bno, threaded=threaded)
    try:
        gyro, gravity = imu.read()
        assert np.allclose(gyro, [-0.2, -0.3, 0.1])  # to_torso @ (0.1, 0.2, 0.3)
        assert np.allclose(gravity, [0, 1, 0])  # chip upright: (0, 0, -1) in the chip frame
        bno.g = (1.0, 0.0, 0.0)
        wait(lambda: np.allclose(imu.read()[0], [0, 0, 1]))
        assert imu.age() < 0.05
    finally:
        imu.close()


def test_threaded_read_does_not_wait_for_the_bus():
    imu = im.IMU(ROBOT, FakeBNO(), threaded=True)
    try:
        t = time.perf_counter()
        for _ in range(1000):
            imu.read()
        assert (time.perf_counter() - t) / 1000 < 0.0005
    finally:
        imu.close()


def test_a_few_driver_errors_are_ridden_out_then_stale_raises(monkeypatch):
    monkeypatch.setattr(im, "STALE_S", 0.05)
    bno = FakeBNO()
    imu = im.IMU(ROBOT, bno, threaded=True)
    try:
        bno.fail = True
        imu.read()  # the last good sample still serves
        wait(lambda: imu.stats["errors"] > 0)
        time.sleep(0.08)
        with pytest.raises(IOError):
            imu.read()
        bno.fail = False
        wait(lambda: imu.age() < 0.02)
        imu.read()
    finally:
        imu.close()


def test_no_sample_at_start_raises(monkeypatch):
    bno = FakeBNO()
    bno.fail = True
    monkeypatch.setattr(im.time, "monotonic", lambda t=iter(range(0, 10**6, 1)): next(t) * 0.5)
    with pytest.raises(IOError):
        im.IMU(ROBOT, bno)


def test_in_loop_read_rides_out_errors_then_stale_raises(monkeypatch):
    monkeypatch.setattr(im, "STALE_S", 0.05)
    bno = FakeBNO()
    imu = im.IMU(ROBOT, bno)
    bno.fail = True
    imu.read()
    time.sleep(0.08)
    with pytest.raises(IOError):
        imu.read()
    bno.fail = False
    imu.read()


def test_threaded_drain_stays_out_of_the_servo_bus_lock():
    import threading
    quiet = threading.RLock()
    imu = im.IMU(ROBOT, FakeBNO(), quiet=quiet, threaded=True)
    try:
        with quiet:
            time.sleep(0.02)
            n = imu.stats["samples"]
            time.sleep(0.05)
            assert imu.stats["samples"] == n  # no chip traffic while the servo bus is in use
        wait(lambda: imu.stats["samples"] > n)
    finally:
        imu.close()


# ---------------------------------------------------------------- raw packets (bytes captured from the chip, 2026-11-28)
GYRO = bytes.fromhex("02 01 00 00 01 00 01 00 ff ff")  # (1, 1, -1) / 512
QUAT = bytes.fromhex("08 00 03 00 6f ff d6 26 69 ff dd 32")
TIME = bytes.fromhex("fb 17 00 00 00")


class FakeChip:
    """Answers reads as the BNO085 does: length counts the header; a short read is continued under a header with
    the continuation bit; nothing waiting reads as zeros."""

    def __init__(self, packets):
        self.queue = [(ch, bytes(cargo), False) for ch, cargo in packets]
        self.reads = []

    def read(self, n):
        self.reads.append(n)
        if not self.queue:
            return bytes(n)
        ch, cargo, cont = self.queue[0]
        length = len(cargo) + 4
        head = bytes([length & 0xFF, length >> 8 | (0x80 if cont else 0), ch, 0])
        take = max(n - 4, 0)
        if take >= len(cargo):
            self.queue.pop(0)
        else:
            self.queue[0] = (ch, cargo[take:], True)
        return (head + cargo[:take] + bytes(n))[:n]


def test_parse_reports_values_and_leftover():
    reports, rest = im.parse_reports(TIME + GYRO + QUAT[:5])
    assert reports == [(0x02, (1 / 512, 1 / 512, -1 / 512))] and rest == QUAT[:5]
    reports, rest = im.parse_reports(rest + QUAT[5:])
    assert rest == b"" and reports[0][0] == 0x08
    assert np.allclose(reports[0][1], [-145 / 16384, 9942 / 16384, -151 / 16384, 13021 / 16384])
    assert im.parse_reports(b"\x77" + GYRO) == ([], b"")  # unknown report: stop


def test_raw_reports_reads_small_packets_in_one_transfer_each():
    chip = FakeChip([(3, TIME + GYRO), (3, TIME + QUAT)])
    r = im.RawReports(chip.read)
    assert r.poll() == 2
    assert chip.reads == [21, 21, 4]
    assert r.gyro == (1 / 512, 1 / 512, -1 / 512)
    assert r.game_quaternion is not None


def test_raw_reports_keeps_the_newest_value_in_a_continued_packet():
    newer = bytes.fromhex("02 02 00 00 00 02 00 00 00 00")  # (1, 0, 0) rad/s
    chip = FakeChip([(3, TIME + GYRO), (3, TIME + QUAT + newer)])
    r = im.RawReports(chip.read)
    assert r.poll() == 3
    assert chip.reads == [21, 21, 14, 4]
    assert r.gyro == (1.0, 0.0, 0.0) and abs(r.game_quaternion[3] - 13021 / 16384) < 1e-9
    assert r.poll() == 0 and r.gyro == (1.0, 0.0, 0.0)


def test_raw_reports_skips_other_channels_and_follows_a_long_packet(monkeypatch):
    monkeypatch.setattr(im, "MAX_CARGO", 16)  # the 31-byte packet now comes in three parts
    chip = FakeChip([(2, bytes.fromhex("fc 02 00 00")), (3, TIME + GYRO + QUAT)])
    r = im.RawReports(chip.read)
    assert r.poll() == 2
    assert r.gyro == (1 / 512, 1 / 512, -1 / 512) and r.game_quaternion is not None


def test_imu_reads_through_raw_reports():
    chip = FakeChip([(3, TIME + GYRO + QUAT)])
    imu = im.IMU(ROBOT, bno=object(), raw=im.RawReports(chip.read))
    gyro, gravity = imu.read()
    assert np.allclose(gyro, im.np.array(ROBOT["imu"]["to_torso"]) @ [1 / 512, 1 / 512, -1 / 512])
    assert abs(np.linalg.norm(gravity) - 1) < 1e-3


@pytest.mark.parametrize("remaining", [None, GYRO, QUAT], ids=["both missing", "rotation missing", "gyro missing"])
def test_raw_watchdog_ages_each_required_report(monkeypatch, remaining):
    now = 1.0
    monkeypatch.setattr(im.time, "monotonic", lambda: now)
    chip = FakeChip([(3, TIME + GYRO + QUAT)])
    imu = im.IMU(ROBOT, bno=object(), raw=im.RawReports(chip.read))
    expected = np.array(imu.read())
    now += 2 * im.STALE_S
    if remaining:
        chip.queue.append((3, TIME + remaining, False))
    with pytest.raises(IOError, match="gyro or rotation report"):
        imu.read()

    # The same values in new packets are fresh, including while the board is motionless.
    chip.queue.append((3, TIME + next_report(GYRO) + next_report(QUAT), False))
    np.testing.assert_array_equal(imu.read(), expected)
    assert imu.age() == 0


def next_report(report, advance=1):
    return report[:1] + bytes([(report[1] + advance) % 256]) + report[2:]


def test_stamps_follow_the_published_pair_across_continuations(monkeypatch):
    clock = [1.]
    monkeypatch.setattr(im.time, "monotonic", lambda: clock[0])
    # Base -23 ticks, then rebase +7 and a 258 tick report delay. QUAT spans two reads.
    rebased = bytes.fromhex("fa 07 00 00 00") + QUAT[:2] + bytes([7, 2]) + QUAT[4:]
    chip = FakeChip([(3, TIME + GYRO + rebased)])
    sensor = im.IMU(ROBOT, bno=object(), raw=im.RawReports(chip.read))
    _, _, (gyro, quat) = sensor.read_stamped()
    assert gyro == im.ReportStamp(1., 1, -2300, 1, 0)
    assert quat == im.ReportStamp(1., 0, 24200, 1, 0)
    clock[0] += .005
    chip.queue.append((3, TIME + next_report(GYRO, 2), False))
    _, _, (fresh, same) = sensor.read_stamped()
    assert fresh == im.ReportStamp(clock[0], 3, -2300, 2, 1)
    assert same == quat
    assert gyro.count == 1


def test_report_sequence_wrap_and_duplicate_do_not_refresh_watchdog(monkeypatch):
    now = [1.]
    monkeypatch.setattr(im.time, "monotonic", lambda: now[0])
    chip = FakeChip([(3, TIME + next_report(GYRO, 254) + QUAT)])
    sensor = im.IMU(ROBOT, bno=object(), raw=im.RawReports(chip.read))
    now[0] += .01
    chip.queue.append((3, TIME + next_report(GYRO, 255), False))
    _, _, (gyro, _) = sensor.read_stamped()
    assert (gyro.sequence, gyro.count, gyro.missing) == (0, 2, 0)
    now[0] += .11
    chip.queue.append((3, TIME + next_report(GYRO, 255) + next_report(QUAT), False))
    with pytest.raises(IOError, match="gyro or rotation"):
        sensor.read()
    assert sensor.raw.repeats == 1


@pytest.mark.parametrize("options", [dict(gyro_hz=200), dict(threaded=True, gyro_hz=401),
                                     dict(orientation_hz=0), dict(orientation_hz=True)])
def test_invalid_rate_or_missing_independent_reader(options):
    with pytest.raises(ValueError):
        im.IMU(ROBOT, bno=FakeBNO(), **options)


def test_phone_stream_uses_independent_lock_and_rates(monkeypatch):
    import threading

    cfg = dict(ROBOT, servo={"baud": 500_000}, imu=dict(ROBOT["imu"], stream_hz=(200, 100)))
    chip = FakeChip([(3, TIME + GYRO), (3, TIME + QUAT)])

    def connect(self, device, raw, gyro_hz, orientation_hz):
        assert (gyro_hz, orientation_hz) == (200, 100)
        return object(), im.RawReports(chip.read), None

    monkeypatch.setattr(im.IMU, "_open", connect)
    lock = threading.RLock()
    with lock:
        sensor = im.IMU(cfg, quiet=lock)
        try:
            assert sensor.quiet is not lock and sensor.threaded
            gyro, gravity, stamps = sensor.read_stamped()
            np.testing.assert_allclose(gyro, np.array(ROBOT["imu"]["to_torso"]) @ [1/512, 1/512, -1/512])
            assert abs(np.linalg.norm(gravity) - 1) < 1e-3
            assert [s.sequence for s in stamps] == [1, 0]
        finally:
            sensor.close()
    assert not sensor._thread.is_alive()
    with pytest.raises(ValueError, match="500 kbaud"):
        im.IMU(dict(cfg, servo={"baud": 250_000}))


def test_independent_publication_does_not_wait_for_empty_packet():
    chip = FakeChip([(3, TIME + GYRO), (3, TIME + QUAT), (3, TIME + next_report(GYRO))])
    reader = im.RawReports(chip.read)
    assert reader.poll(single=True) == 1 and len(chip.reads) == 1
    assert reader.poll(single=True) == 1 and len(chip.reads) == 2
    assert reader.stamps[im.REPORT_GYRO].sequence == 1
    assert reader.poll(single=True) == 1 and reader.stamps[im.REPORT_GYRO].sequence == 2


@pytest.mark.parametrize("failed_read", [1, 3], ids=["before torque", "during ramp"])
def test_ramp_checks_imu_before_and_after_enabling_torque(monkeypatch, failed_read):
    from harambot_runtime.robot import Robot

    reads = 0
    targets, torque = [], []

    def read():
        nonlocal reads
        reads += 1
        if reads == failed_read:
            raise IOError("stale orientation")

    robot = Robot.__new__(Robot)
    robot.imu = SimpleNamespace(read=read)
    robot.servos = SimpleNamespace(angles=lambda: np.zeros(1), active_joint_indices=np.array([0]),
                                   write=targets.append, torque=torque.append)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(IOError, match="stale orientation"):
        robot.ramp_to(np.ones(1))
    assert len(targets) == failed_read - 1
    assert torque == ([True] if failed_read > 1 else [])
