"""Failure injection for Snappy's 50 Hz runtime. No serial port or IMU required."""
import asyncio
import json
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_runtime import HERE, ROBOT, Safety, hd, rig
import hardware
from style import INSET_TASKS, RUNTIME_INSETS, inset_home


def fast():
    return rig(safety=Safety(stagger_s=0, write_gap_s=0))


def damage_positions(port, change):
    """Edit only full group position replies, preserving individual reads for recovery."""
    original = port.write
    count = 0

    def write(request):
        nonlocal count
        original(request)
        if request[4] == hardware.SYNC_READ and request[5:7] == bytes(hd.POS):
            count += 1
            change(port.out, count)
    port.write = write


@pytest.mark.parametrize("index", [0, 6, 21])
@pytest.mark.parametrize("byte, reason", [(3, "length"), (7, "checksum"), (2, "id")])
def test_corrupt_packet_preserves_every_other_reply(index, byte, reason):
    port, s, _ = fast()

    def corrupt(out, _):
        out[8 * index + byte] ^= 128
    damage_positions(port, corrupt)
    raw, ok = s.read_state(allow_fallback=False)
    assert np.flatnonzero(~ok).tolist() == [index]
    assert np.array_equal(raw[ok], s.zero[ok])
    assert s.errors[reason] == 1
    assert s.misses == {s.ids[index]: 1}


def test_noise_split_echo_and_split_response():
    port, s, _ = fast()
    write, read = port.write, port.read

    def echo(pkt):
        write(pkt)
        port.out[:0] = b"\x00\xff" + pkt

    port.write = echo
    port.read = lambda n: read(min(n, 3))
    assert s.read_state(allow_fallback=False)[1].all()
    assert s._checked_read(0, hd.POS) == s.zero[0]
    s._checked_write(0, hd.TORQUE, 0)
    assert s.errors["echo"] == 3


@pytest.mark.parametrize("bad", ["status", "duplicate", "range", "signed"])
def test_valid_checksum_is_insufficient(bad):
    port, s, _ = fast()

    def change(out, _):
        if bad == "duplicate":
            out.extend(out[0:8])
        else:
            if bad == "status":
                out[4] = 8
            else:
                out[6] = 0x10 if bad == "range" else 0x80
            out[7] = hd.checksum(out[2:7])
    damage_positions(port, change)
    _, ok = s.read_state(allow_fallback=False, retries=2)
    assert list(np.flatnonzero(~ok)) == [0] and not s.last_retried


@pytest.mark.parametrize("count", [1, 2, 3, 22])
def test_small_gaps_retry_once_only(count):
    port, s, ctl = fast()
    damage_positions(port, lambda out, _: out.__delitem__(slice(0, 8 * count)))
    raw, ok = s.read_state(allow_fallback=False, retries=2)
    assert len(s.last_retried) == (count if count <= 2 else 0)
    assert ok.sum() == (22 if count <= 2 else 22 - count)
    assert np.array_equal(raw[ok], s.zero[ok])
    assert ctl.snapshot()["retries_by_id"] == {sid: 1 for sid in s.last_retried}


def test_empty_first_group_recovers_and_never_arms_in_fallback():
    port, s, ctl = fast()
    port.sync_read = False
    assert ctl.torque_on().startswith("refused")
    assert not any(w[1] == "write" for w in port.writes)
    assert ctl.torque_unknown == s.ids.tolist()
    ctl._step(time.monotonic())
    assert not s.sync_read_ok and not s.retries
    port.sync_read = True
    assert ctl.torque_on() == "22 servos on" and s.sync_read_ok and not ctl.torque_unknown


@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("index", [0, 6, 21])
def test_partial_pre_or_post_arm_read_never_seeds_a_goal(group, index):
    port, s, ctl = fast()
    for i, sid in enumerate(s.ids):
        port.servos[sid].pos = s.to_raw(ctl.home)[i]

    def corrupt(out, n):
        if n == group:
            out[index * 8 + 7] ^= 1
    damage_positions(port, corrupt)
    assert "incomplete" in ctl.torque_on()
    assert ctl.st.mode == "off" and ctl.st.target is None and not ctl.torque_unknown
    assert not any(sv.get(hd.TORQUE) for sv in port.servos.values())
    assert not s.retries
    ctl._step(time.monotonic())
    assert not any(w[1:3] == ("sync_write", hd.GOAL[0]) for w in port.writes)
    if group == 1:
        assert not any(w[1] == "write" for w in port.writes)


@pytest.mark.parametrize("fault", ["slip", "torque", "ack", "imu", "write", "silent"])
def test_partial_enable_rolls_back_or_reports_unknown(fault):
    port, s, ctl = fast()
    write = port.write
    sid = s.ids[6]

    def inject(pkt):
        write(pkt)
        if pkt[2] == sid and pkt[4:7] == bytes([hd.WRITE, hd.TORQUE[0], 1]):
            if fault == "slip":
                port.servos[sid].pos += 800
            elif fault == "torque":
                port.servos[sid].set(hd.TORQUE, 0)
            elif fault == "ack":
                port.out[-1] ^= 1
            elif fault == "imu":
                ctl.imu.age = lambda: 1.0
            elif fault == "write":
                raise OSError("broken wire")
            else:
                port.sync_read = False
                raise OSError("UART lost")

    port.write = inject
    result = ctl.torque_on()
    assert result.startswith("refused") and ctl.st.mode == "off"
    assert not any(sv.get(hd.TORQUE) for sv in port.servos.values())
    if fault == "silent":
        assert "UNKNOWN" in result and ctl.snapshot()["torque_unknown"] == s.ids.tolist()
    else:
        assert not ctl.torque_unknown


def test_stop_interrupts_stagger(monkeypatch):
    port, s, ctl = fast()
    enabled = threading.Event()
    release = threading.Event()
    stagger = s.torque_on_staggered

    def pause(*args, **kwargs):
        done = stagger(*args, order=[0], **kwargs)
        enabled.set()
        release.wait(2)
        return done

    monkeypatch.setattr(s, "torque_on_staggered", pause)
    thread = threading.Thread(target=ctl.torque_on)
    thread.start()
    try:
        assert enabled.wait(1)
        assert ctl.stop() == "torque off"
        assert not any(sv.get(hd.TORQUE) for sv in port.servos.values())
        assert "already" in ctl.torque_on()
    finally:
        release.set()
        thread.join(2)
    assert ctl.st.mode == "off" and not thread.is_alive()


@pytest.mark.parametrize("reg,value", [(hd.VOLT, 65), (hd.TEMP, 55), (hd.STATUS, 8)])
def test_bad_health_prevents_enable_and_trips_in_motion(reg, value):
    port, s, ctl = fast()
    servo = port.servos[s.ids[0]]
    normal = servo.get(reg)
    servo.set(reg, value)
    assert "refused" in ctl.torque_on()
    servo.set(reg, normal)
    assert ctl.torque_on() == "22 servos on"
    ctl.pose("home")
    servo.set(reg, value)
    ctl._read_effort(time.monotonic())
    assert ctl.st.mode == "off" and not servo.get(hd.TORQUE)


def test_one_missing_joint_cancels_motion_and_recovery_cannot_restart_it():
    port, s, ctl = fast()
    ctl.torque_on()
    ctl.pose("home")
    prev = ctl.st.target.copy()
    now = time.monotonic()
    ctl._step(now - ctl.dt)                          # one good frame: last good positions
    lost = port.servos.pop(s.ids[6])
    for k in range(ctl.safety.ride_misses):          # a few missed reads are ridden through (the user, 2026-12-14)
        ctl._step(now + k * ctl.dt)
        assert not ctl.fault
    assert ctl.ridden == ctl.safety.ride_misses
    ctl._step(now + ctl.safety.ride_misses * ctl.dt)  # the next one in a row faults
    assert ctl.st.mode == "hold" and ctl.blend is None and ctl.fault
    port.servos[s.ids[6]] = lost
    prev = ctl.st.target.copy()
    port.writes.clear()                              # (the ridden frames wrote goals)
    ctl._step(now + 4)
    assert np.array_equal(ctl.st.target, prev)
    assert not any(w[1:3] == ("sync_write", hd.GOAL[0]) for w in port.writes)
    assert "re-arm" in ctl.pose("home")
    ctl.stop()
    assert ctl.torque_on() == "22 servos on" and not ctl.fault


def test_imu_flapping_never_drops_the_robot():
    """2026-12-15 (the user: a working, stable robot first): an IMU flapping stale and fresh holds; it never turns
    torque off (the rule of 12 Dec counted it as feedback loss and released, dropping a standing robot)."""
    _, _, ctl = fast()
    ctl.torque_on()
    now = time.monotonic()
    for i in range(20):
        ctl.imu.age = lambda: 1 if i % 2 else 0
        ctl._step(now + i * ctl.dt)
    assert ctl.st.mode == "hold"


@pytest.mark.parametrize("mode", ["blend", "policy", "plan", "hold"])
@pytest.mark.parametrize("ages", [(0.101, 0), (0, 0.101)])
def test_one_stalled_imu_channel_by_mode(mode, ages):
    """A stale channel: a policy holds at once (it acts on the gyro); a plan or blend waits up to imu_pause_s,
    then holds; a hold carries on. None of them turns torque off, and the hold's fault clears once healthy."""
    port, _, ctl = fast()
    ctl.torque_on()
    ctl.st.mode = mode
    stale = tuple(ctl.safety.imu_max_s + 0.001 if a else 0 for a in ages)     # just past the limit
    ctl.imu.ages = lambda: stale
    ctl.imu.age = lambda: max(stale)
    now = time.monotonic()
    ctl._step(now)
    if mode == "policy":
        assert ctl.fault and ctl.st.mode == "hold" and "IMU" in ctl.st.note
        assert not any(w[1:3] == ("sync_write", hd.GOAL[0]) for w in port.writes)
    elif mode in ("plan", "blend"):
        assert not ctl.fault and ctl.st.mode == mode and ctl.imu_stale_since == now
        ctl._step(now + ctl.safety.imu_pause_s + 0.05)
        assert ctl.fault and ctl.st.mode == "hold" and "IMU" in ctl.fault
    else:
        assert not ctl.fault and ctl.st.mode == "hold"
    ctl._step(now + 5)
    assert ctl.st.mode == "hold"                       # never off
    fresh = (0.0, 0.0)
    ctl.imu.ages = lambda: fresh
    ctl.imu.age = lambda: 0.0
    t = now + 6
    for k in range(int(ctl.safety.fault_clear_s / ctl.dt) + 3):
        ctl._step(t + k * ctl.dt)
    assert not ctl.fault and ctl.st.mode == "hold"     # cleared by itself, holding where it stopped


def test_driver_timestamps_identical_reports_and_ignores_cached_properties(monkeypatch):
    class Driver:
        def __init__(self, _):
            self.live = {2, 6}
            drivers.append(self)

        def enable_feature(self, feature, report_interval):
            assert report_interval == hardware.REPORT_US

        def _process_report(self, report_id, report_bytes):
            pass

        @property
        def gyro(self):
            if 2 in self.live:
                self._process_report(2, b"")
            return (0, 0, 0)

        @property
        def gravity(self):
            if 6 in self.live:
                self._process_report(6, b"")
            return (0, 0, 9.81)

    drivers = []
    for key, module in {
        "board": SimpleNamespace(SCL=0, SDA=1),
        "busio": SimpleNamespace(I2C=lambda *args, **kwargs: None),
        "adafruit_bno08x": SimpleNamespace(BNO_REPORT_GYROSCOPE=2, BNO_REPORT_GRAVITY=6),
        "adafruit_bno08x.i2c": SimpleNamespace(BNO08X_I2C=Driver),
    }.items():
        monkeypatch.setitem(sys.modules, key, module)
    imu = hardware.Imu(np.eye(3), driver="library")
    try:
        end = time.monotonic() + 1
        while not imu.rate_hz() and time.monotonic() < end:
            time.sleep(0.005)
        assert imu.rate_hz() and imu.age() < 0.1
        drivers[0].live.remove(6)
        time.sleep(0.13)
        tg, ta = imu.ages()
        assert tg < 0.1 < ta and imu.age() > 0.1
    finally:
        imu.close()


def test_late_frame_pauses_a_blend_holds_a_policy_and_never_disarms():
    """2026-12-15: a late frame pauses a blend's clock (no jump ahead), holds a policy, and a long gap no longer turns
    torque off (the robot, 14 Dec: one 168 ms stall froze a hold and the next disarmed)."""
    _, _, ctl = fast()
    ctl.torque_on()
    ctl.pose("home")
    t0 = ctl.blend[3]
    ctl._check_timing(10)
    ctl._check_timing(10.045)
    assert not ctl.fault and ctl.st.mode == "blend" and ctl.blend[3] == pytest.approx(t0 + 0.045 - ctl.dt)
    ctl.st.mode = "policy"
    ctl._check_timing(10.25)
    assert ctl.fault and ctl.st.mode == "hold"
    ctl._check_timing(11.0)
    assert ctl.st.mode == "hold" and ctl.counts["late_frames"] == 3


@pytest.mark.parametrize("fault", ["lag", "health", "overruns", "nan"])
def test_control_loop_guards(fault):
    _, _, ctl = fast()
    ctl.torque_on()
    ctl.frame_t0 = now = time.monotonic()
    if fault == "lag":
        ctl.st.target[0] += 1.0
        ctl.lag_since[0] = now - 1.1
    elif fault == "health":
        ctl.health_times[0] -= 2
    elif fault == "overruns":                       # a hold carries on (a policy would hold: test above)
        ctl.late_frames = ctl.safety.max_overruns
        ctl._check_timing(now)
        assert ctl.st.mode == "hold" and not ctl.fault and ctl.counts["late_frames"] == 1
        return
    else:
        ctl._write(np.full(22, np.nan))
        assert ctl.st.mode == "off"
        return
    ctl._step(now)
    if fault == "health":                           # 2026-12-15: old health data is noted, never torque off
        assert ctl.st.mode == "hold" and any("health data older" in e for e in ctl.st.events)
        return
    assert ctl.st.mode == "off" and not ctl.torque_unknown


@pytest.mark.parametrize("mm", [20, 30])
@pytest.mark.parametrize("task", INSET_TASKS)
def test_inset_keeps_yaw_height_and_every_unrelated_joint(mm, task):
    _, _, ctl = fast()
    kin = ctl._kin()
    q = np.array(ROBOT["home"])
    idx = []
    for leg, sign in (("LM", 1), ("RM", -1)):
        j = kin.joints.index(leg + "_J0_joint")
        q[j:j+3] = np.array([-0.45, 0.4, -1.469]) * sign
        idx.extend([j+1, j+2])
    meta = dict(ROBOT, home=q.tolist(), task=task, style={"move": [{}]})
    adjusted = inset_home(kin, meta, ROBOT, mm)
    assert np.array_equal(np.flatnonzero(q != adjusted), idx)
    for foot in ("LM_foot", "RM_foot"):
        p, a = kin.foot(q, foot), kin.foot(adjusted, foot)
        assert p[2] == pytest.approx(a[2], abs=1e-5)
        assert np.linalg.norm(p[:2]) - np.linalg.norm(a[:2]) == pytest.approx(mm / 1000, abs=1e-5)
    for change in (dict(task="walk-stride13"), dict(home=adjusted), dict(model_hash="other")):
        with pytest.raises(ValueError):
            inset_home(kin, {**meta, **change}, ROBOT, mm)


@pytest.mark.parametrize("task", INSET_TASKS)
def test_inset_at_policy_entry_reference_and_observation(tmp_path, task):
    run = HERE.parents[2] / "gym" / "runs" / f"crab-hang3-{task}-7v4-s0"
    if not (run / "policy.onnx").is_file():
        pytest.skip("local late2 runs unavailable")
    pytest.importorskip("onnxruntime")
    meta = json.loads((run / "policy.json").read_text())
    for name in ("policy.json", "policy.onnx"):
        (tmp_path / name).symlink_to(run / name)
    (tmp_path / "bounds.json").write_text(json.dumps({"?F_J1_joint": [-3.1416, 3.1416]}))
    _, _, ctl = fast()
    ctl.torque_on()
    mm = RUNTIME_INSETS[task][-1]
    ctl.insets_mm = {task: mm}
    assert ctl.start_policy(tmp_path).startswith("to policy")
    p = ctl.policy
    assert ctl.snapshot()["middle_inset_mm"] == mm
    assert np.allclose(p.home, inset_home(ctl._kin(), meta, ROBOT, mm))
    assert np.allclose(ctl.blend[1], np.clip(p.base(0, np.zeros(3)), ctl.lo, ctl.hi))
    assert np.array_equal(p.home, p.style.home)
    obs = ctl._observe(p, p.home, np.zeros(22), *ctl.imu.read())
    assert not obs[6:28].any()


def test_slow_group_cannot_spend_another_frame_on_retries(monkeypatch):
    port, s, _ = fast()
    now = [1.0]
    monkeypatch.setattr(hardware, "time", SimpleNamespace(monotonic=lambda: now[0]))
    read = port.read

    def late(n):
        now[0] += 0.013
        return read(n)

    port.read = late                                # 22 good replies, the thread back only after the deadline: used
    _, ok = s.read_state(allow_fallback=False, retries=2)
    assert ok.all() and not s.last_retried and s.late_reads == 1 and not s.errors
    port.read = lambda n: late(n) and b""           # nothing received at all: given up, no retries
    _, ok = s.read_state(allow_fallback=False, retries=2)
    assert not ok.any() and not s.last_retried and s.errors["deadline"] == 1


def test_stop_from_the_same_socket_during_enable(monkeypatch, tmp_path):
    pytest.importorskip("aiohttp")
    import server
    port, s, ctl = fast()
    ctl.safety.stagger_s = 0.02
    stopped = asyncio.Event()

    class Socket:
        closed = False

        async def prepare(self, request):
            pass

        async def send_str(self, raw):
            if json.loads(raw).get("reply") == "stop: torque off":
                stopped.set()

        async def __aiter__(self):
            yield SimpleNamespace(type=server.web.WSMsgType.TEXT, data='{"op":"torque_on"}')
            while not port.servos[s.ids[0]].get(hd.TORQUE):
                await asyncio.sleep(0.002)
            yield SimpleNamespace(type=server.web.WSMsgType.TEXT, data='{"op":"stop"}')
            await stopped.wait()

    async def drive():
        request = SimpleNamespace(app={"ctl": ctl, "policies": tmp_path})
        await asyncio.wait_for(server.ws_handler(request), timeout=2)

    monkeypatch.setattr(server.web, "WebSocketResponse", lambda **kwargs: Socket())
    asyncio.run(drive())
    count = sum(w[1:3] == ("write", hd.TORQUE[0]) for w in port.writes)
    assert 0 < count < 22 and ctl.st.mode == "off" and not ctl.torque_unknown


def test_loop_exception_during_goal_write_requests_release():
    port, _, ctl = fast()
    ctl.torque_on()
    write = port.write

    def short_write(pkt):
        if pkt[4:6] == bytes([hardware.SYNC_WRITE, hd.GOAL[0]]):
            return 1
        return write(pkt)

    port.write = short_write
    ctl.start()
    try:
        end = time.monotonic() + 1
        while ctl.st.mode != "off" and time.monotonic() < end:
            time.sleep(0.005)
        assert ctl.snapshot()["mode"] == "off" and "short UART write" in ctl.st.note
        assert not any(sv.get(hd.TORQUE) for sv in port.servos.values())
    finally:
        ctl.close()


def test_log_records_feedback_quality(tmp_path):
    port, s, ctl = fast()
    ctl.log_dir = tmp_path
    ctl.torque_on()
    damage_positions(port, lambda out, _: out.__delitem__(slice(0, 8)))
    ctl.imu.ages = lambda: (0.008, 0.013)
    now = time.monotonic()
    ctl._step(now)
    ctl._record(now)
    ctl.flush_log(background=True)
    ctl.close()
    with np.load(next(tmp_path.glob("run_*.npz"))) as log:
        row = dict(zip(log["columns"], log["frames"][0]))
    assert row["age_gravity_s"] == 0.013 and row["age_gyro_s"] == 0.008
    assert row["retries"] == 1 and not row["invalid_positions"]
    assert s.retries == {s.ids[0]: 1}
