"""Exercise the hardware loop's timing and voltage safeguards with simulated feedback."""
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harambot_runtime import robot, stock_wave, studio_control


class Controller:
    def __init__(self):
        self.command = np.zeros(3)
        self.task = "walk"
        self.tasks = {"walk": SimpleNamespace(vx_range=(-0.1, 0.25), vy_range=(-0.08, 0.08))}
        self.th = {"standing_up": 0.93, "standing_height": 0.15, "fallen_for": 0.15}
        self.height = 0.17
        self.down_for = 0.0
        self.run_stopping = False

    def start(self, state, _pose):
        self.state = state

    def set_command(self, command):
        self.command = np.asarray(command)
        self.state = "walk" if self.command.any() else "stand"

    def step(self, gyro, gravity, _q, _dq):
        up = -gravity[2]
        self.last_measure = {"up": up, "height": self.height}
        self.down_for = 0.0 if up > 0.5 else self.down_for + robot.PERIOD
        return np.array([self.command[0] + gyro[0]])


class Rig:
    def __init__(self, monkeypatch, durations, *, keys=None, fault=None, fault_at=11, voltage_samples=None, imu=None):
        self.now = 0.0
        self.writes, self.torque = [], []
        self.durations = durations
        self.fault, self.fault_at = fault, fault_at
        self.keys = keys or {}
        self.voltage_samples = voltage_samples or {}
        self.status_reads = []
        self.before_read = lambda: None
        self.pose = np.zeros(1)
        self.stale = {1: 0}
        self.controller = Controller()
        cfg = {"servo": {"sign_confirmed": True}, "imu": {"confirmed": True}, "joints": [{"default": 0.0}]}
        servos = SimpleNamespace(ids=[1], active_joint_indices=[0], angles=lambda: self.pose,
                                 read=self.read_servos, write=lambda target: self.writes.append(target.item()),
                                 torque=self.torque.append, torque_off_each=lambda: None,
                                 read_reg=self.read_status, _stale=self.stale)
        monkeypatch.setattr(robot, "load", lambda _root: (cfg, {}))
        monkeypatch.setattr(robot, "Controller", lambda *_args: self.controller)
        monkeypatch.setattr(robot, "Keyboard", lambda: nullcontext(SimpleNamespace(key=self.key)))
        monkeypatch.setattr(robot.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(robot.time, "sleep", self.sleep)
        self.runtime = robot.Robot(Path("."), "/mock", devices=(servos, imu or SimpleNamespace(read=self.read_imu)))
        self.runtime.ramp_to = self.ramp_to
        self.runtime.save_log = lambda: None

    def ramp_to(self, _pose, controls):
        self.torque.append(True)
        if controls is not None:
            controls.armed = True

    def key(self):
        index = len(self.writes)
        return self.keys.get(index, "x" if index == len(self.durations) else None)

    def sleep(self, seconds):
        self.now += seconds
        if self.fault == "gap" and len(self.writes) == self.fault_at:
            self.now += 0.045

    def read_imu(self):
        index = len(self.writes)
        if self.fault == "imu" and index == self.fault_at:
            raise OSError("the IMU report is too old")
        up = not (self.fault == "fall" and index >= self.fault_at)
        return np.array([index * 0.001, 0.0, 0.0]), np.array([0.0, float(not up), -float(up)])

    def read_servos(self):
        self.before_read()
        if self.fault == "encoder" and len(self.writes) == self.fault_at:
            raise OSError("ID 1: no good position for 6 steps")
        self.stale[1] = int(self.fault == "reused" and len(self.writes) == self.fault_at)
        return self.pose, self.pose

    def read_status(self, sid, _reg, _size):
        if not self.torque:
            return bytes([77, 27, 0, 0])
        index = len(self.status_reads)
        self.now += self.durations[index]
        self.status_reads.append((sid, self.now))
        voltage = 57 if self.fault == "voltage" and index == self.fault_at else self.voltage_samples.get(index, 77)
        return None if voltage is None else bytes([voltage, 27, 0, 0])


def test_parallel_imu_starts_at_the_cycle_offset_and_overlaps_the_servos():
    servo_started, imu_started = threading.Event(), threading.Event()
    observed = []
    runtime = robot.Robot.__new__(robot.Robot)

    def read_servos():
        servo_started.set()
        assert imu_started.wait(1)
        return "position", "velocity"

    def read_imu():
        assert servo_started.wait(1)
        observed.append(time.monotonic())
        imu_started.set()
        return "gyro", "gravity"

    runtime.servos = SimpleNamespace(read=read_servos)
    runtime.imu = SimpleNamespace(read=read_imu)
    with ThreadPoolExecutor(max_workers=1) as worker:
        started = time.monotonic()
        assert runtime._read_parallel_sensors(worker, started) == ("gyro", "gravity", "position", "velocity")
    assert observed[0] - started >= robot.IMU_READ_OFFSET - 0.0001


def test_parallel_feedback_releases_torque_before_waiting_for_the_imu_worker(monkeypatch):
    rig = Rig(monkeypatch, [0.010])
    runtime = rig.runtime
    runtime.servos.baud = robot.PARALLEL_SENSOR_BAUD
    shared = threading.RLock()
    runtime.imu.quiet = runtime.servos.quiet = shared
    shutdown = []

    class Worker:
        def __init__(self, *, max_workers, thread_name_prefix):
            assert max_workers == 1 and thread_name_prefix == "imu"

        def submit(self, target):
            return SimpleNamespace(result=lambda *, timeout: target())

        def shutdown(self, *, wait, cancel_futures):
            assert wait and cancel_futures
            assert rig.torque == [True, False]
            shutdown.append(True)

    def read_failure(worker, started):
        assert runtime.imu.quiet is not runtime.servos.quiet
        raise OSError("IMU report is too old")

    monkeypatch.setattr(robot, "ThreadPoolExecutor", Worker)
    monkeypatch.setattr(runtime, "_read_parallel_sensors", read_failure)
    with pytest.raises(OSError, match="IMU report is too old"):
        runtime._run("stand")
    assert shutdown == [True]
    assert runtime.imu.quiet is shared


@pytest.mark.parametrize("stale", [False, True])
def test_streaming_stand_refreshes_after_policy_and_logs_both_samples(monkeypatch, stale):
    from harambot_runtime.imu import ReportStamp

    events = []
    gravity = np.array([0., 0., -1.])

    def sample():
        events.append("sample")
        n = events.count("sample")
        if stale and n == 2:
            raise OSError("old IMU")
        stamp = ReportStamp(rig.now, n, -100, n, 0)
        return np.array([n * .01, 0., 0.]), gravity, (stamp, stamp)

    imu = SimpleNamespace(threaded=True, read=lambda: (np.zeros(3), gravity), read_stamped=sample)
    rig = Rig(monkeypatch, [.010], imu=imu)
    rig.runtime.servos.baud = robot.PARALLEL_SENSOR_BAUD
    rig.before_read = lambda: events.append("encoders")
    rig.runtime.root = None

    def update(*_args):
        if rig.writes:
            raise KeyboardInterrupt
        return False

    def apply(state, previous, desired, *, gyro, gravity):
        events.append("correction")
        assert state == "stand" and gyro[0] == pytest.approx(.02)
        return desired

    pose = SimpleNamespace(observed=lambda q, dq: (q, dq), apply=apply, wrote=lambda *_: None)
    controls = SimpleNamespace(stand_pose=pose, update=update, wave_requested=False, ready=lambda *_: None,
                               release=lambda *_: rig.runtime.servos.torque(False))
    if stale:
        with pytest.raises(OSError, match="old IMU"):
            rig.runtime._run("stand", controls=controls)
        assert not rig.writes
    else:
        rig.runtime._run("stand", controls=controls)
        assert events[:4] == ["encoders", "sample", "sample", "correction"]
        log = rig.runtime.log
        assert log["policy_imu"][0][0][1] == 1 and log["balance_imu"][0][0][1] == 2
        assert log["gyro"][0][0] == .01 and log["balance_gyro"][0][0] == .02
        assert len(log["write_s"]) == len(rig.writes) == 1
    assert rig.torque == [True, False]


def wave_rig(monkeypatch, *, keys, fault=None, fault_at=90):
    rig = Rig(monkeypatch, [0.010] * 275, keys=keys, fault=fault, fault_at=fault_at)
    rig.pose = np.zeros(19)
    stand = rig.pose.copy()
    stand[14] = np.radians(10.)  # The learned Stand differs from the exported arm pose.
    rig.runtime.start_pose = lambda _state: np.zeros(19)
    rig.runtime.ctl.step = lambda *_args: stand
    servos = rig.runtime.servos
    servos.ids = list(range(1, 20))
    servos.active_joint_indices = np.arange(19)
    read_status = servos.read_reg
    checked = []

    def read_reg(sid, reg, size, **kwargs):
        if reg == robot.REG_TORQUE:
            checked.append(sid)
            return bytes([rig.torque[-1]])
        return read_status(sid, reg, size)

    def write(target):
        rig.pose = target.copy()
        rig.writes.append(rig.pose)

    servos.read_reg, servos.write = read_reg, write
    arm = np.zeros((151, 3))
    arm[:, 0] = .5 * np.sin(np.linspace(0., np.pi, len(arm))) ** 2
    wave = stock_wave.StockWave(np.array([13, 14, 15]), arm, robot.PERIOD)
    monkeypatch.setattr(stock_wave, "prepare", lambda *_args: (wave, None))
    return rig, wave, checked


def test_keyboard_wave_plays_checked_frames_at_50_hz_and_returns_to_stand(monkeypatch):
    rig, wave, checked = wave_rig(monkeypatch, keys={15: "y", 90: "w"})
    rig.runtime._run("stand")
    log = rig.runtime.log
    wave_cycles = np.flatnonzero(np.asarray(log["state"]) == "wave")
    targets = np.asarray(log["targets"])
    first_peak = np.argmax(targets[:, 13])
    first_frame = first_peak - np.argmax(wave.targets[:, 0])
    np.testing.assert_allclose(targets[first_frame:first_frame + len(wave.targets), wave.indices], wave.targets)
    np.testing.assert_allclose(np.diff(np.asarray(log["t"])[wave_cycles]), robot.PERIOD, atol=1e-12)
    assert log["state"][wave_cycles[-1] + 1] == "stand"
    assert not np.any(log["command"])
    assert checked == rig.runtime.servos.ids
    assert len(log["status"]) == len(log["t"])
    assert rig.torque == [True, False]


@pytest.mark.parametrize("outcome", ["complete", "stop", "raised", "unavailable"])
def test_phone_wave_uses_checked_playback_and_blocks_other_commands(monkeypatch, outcome):
    import pose_setup_pi

    rig, wave, checked = wave_rig(monkeypatch, keys={})
    if outcome == "unavailable":
        monkeypatch.setattr(stock_wave, "prepare", lambda *_args: (None, None))
    monkeypatch.setattr(pose_setup_pi, "release", lambda servos: servos.torque(False))
    reader, writer = os.pipe()
    output = io.StringIO()
    session = studio_control.ControlSession(reader, output)
    joints = [dict(name=f"joint{i}", lo=-3., hi=3.) for i in range(19)]
    for i, name in [(10, "left_shoulder_pitch"), (11, "left_shoulder_roll"),
                    (13, "right_shoulder_pitch"), (14, "right_shoulder_roll"), (16, "neck_yaw"), (17, "neck_pitch")]:
        joints[i]["name"] = name
    session.stand_pose = studio_control.StandPose(joints, range(19))

    def send(**message):
        os.write(writer, (json.dumps(message) + "\n").encode())

    def commands():
        frame = len(rig.writes)
        if frame == 0 and outcome == "raised":
            send(type="heartbeat", pose=dict(stand_id=session.stand_pose.session, left=1, right=0, yaw=0, pitch=0))
        elif frame == 15:
            send(type="policy", policy="wave")
        elif frame == 90:
            send(type="heartbeat", direction="forward")
            send(type="policy", policy="wave")
        elif frame % 10 == 0:
            send(type="heartbeat", direction=None)
        if frame == {"complete": 270, "stop": 95, "raised": 20, "unavailable": 20}[outcome]:
            send(type="stop")

    try:
        rig.before_read = commands
        send(type="heartbeat", direction=None)
        rig.runtime._run("stand", controls=session)
    finally:
        os.close(reader)
        os.close(writer)
    events = list(map(json.loads, output.getvalue().splitlines()))
    assert events[-1]["torque_off"] and rig.torque == [True, False]
    ready = next(e for e in events if e["type"] == "ready")
    assert ("wave" in ready["policies"]) == (outcome != "unavailable")
    replies = [e for e in events if e["type"] == "policy"]
    if outcome in ("raised", "unavailable"):
        assert not replies[0]["accepted"] and not checked
        assert "wave" not in rig.runtime.log["state"]
        return
    assert replies[0]["accepted"] and checked == rig.runtime.servos.ids
    states = [e for e in events if e["type"] == "state"]
    assert states[0] == dict(type="state", state="wave", can_walk=False, policies=[])
    assert not np.any(rig.runtime.log["command"])
    if outcome == "stop":
        assert len(states) == 1 and rig.runtime.log["state"][-1] == "wave"
    else:
        targets = np.asarray(rig.writes)
        start = np.argmax(targets[:, 13]) - np.argmax(wave.targets[:, 0])
        np.testing.assert_allclose(targets[start:start + len(wave.targets), wave.indices], wave.targets)
        assert len(states) == 2 and states[-1]["state"] == "stand"
        assert states[-1]["stand_id"] != ready["stand_id"]


@pytest.mark.parametrize("stop", ["key", "tilt"])
def test_keyboard_wave_releases_torque_when_stopped(monkeypatch, stop):
    keys = {15: "y", 90: "x"} if stop == "key" else {15: "y"}
    rig, _, _ = wave_rig(monkeypatch, keys=keys, fault="fall" if stop == "tilt" else None)
    if stop == "tilt":
        with pytest.raises(RuntimeError, match="torso tilted"):
            rig.runtime._run("stand")
    else:
        rig.runtime._run("stand")
    assert rig.runtime.log["state"][-1] == "wave"
    assert rig.torque == [True, False]


def test_small_overruns_keep_balancing_and_require_a_new_command(monkeypatch, capsys):
    rig = Rig(monkeypatch, [0.021] * 25 + [0.019] * 13, keys={0: "w", 10: "w", 33: "w", 37: "w"})
    rig.runtime._run("stand")
    log = rig.runtime.log
    assert log["timing_hold"] == [False] * 10 + [True] * 25 + [False] * 3
    assert np.asarray(log["command"])[:, 0] == pytest.approx([0.05] * 10 + [0.0] * 27 + [0.05])
    assert set(log["state"][10:37]) == {"stand"}
    assert np.ptp(rig.writes[10:35]) > 0.0  # still writing targets from the balance policy
    np.testing.assert_allclose(np.diff(log["t"][25:35]), robot.PERIOD, atol=1e-12)
    assert rig.torque == [True, False]
    output = capsys.readouterr().out
    assert "Timing hold." in output and "Timing recovered." in output


def test_an_on_time_cycle_breaks_the_overrun_streak(monkeypatch):
    rig = Rig(monkeypatch, ([0.021] * 9 + [0.019]) * 2, keys={0: "w"})
    rig.runtime._run("stand")
    assert not any(rig.runtime.log["timing_hold"])
    assert all(command[0] == 0.05 for command in rig.runtime.log["command"])


@pytest.mark.parametrize("reason", ["large overrun", "reused position", "low stance", "sitting"])
def test_hold_requires_small_overruns_and_a_safe_standing_transition(monkeypatch, reason):
    durations = [0.021] * 10
    if reason == "large overrun":
        durations[4] = 0.026
    fault = "reused" if reason == "reused position" else None
    rig = Rig(monkeypatch, durations, fault=fault, fault_at=9)
    if reason == "low stance":
        rig.controller.height = 0.12
    with pytest.raises(RuntimeError, match="10 times in a row"):
        rig.runtime._run("sitting" if reason == "sitting" else "stand")
    assert not any(rig.runtime.log["timing_hold"])
    assert rig.torque == [True, False]


@pytest.mark.parametrize(("fault", "error", "match"), [
    ("imu", OSError, "IMU report is too old"),
    ("encoder", OSError, "no good position"),
    ("voltage", RuntimeError, "5.7 V < 5.8 V"),
    ("fall", RuntimeError, "lost balance"),
    ("gap", RuntimeError, "missed an update"),
    ("slow", RuntimeError, "exceeded its 24 ms limit"),
])
def test_timing_hold_releases_torque_when_control_is_lost(monkeypatch, fault, error, match):
    durations = [0.021] * 22
    if fault == "slow":
        durations[11] = 0.026
    rig = Rig(monkeypatch, durations, fault=fault)
    with pytest.raises(error, match=match):
        rig.runtime._run("stand")
    assert any(rig.runtime.log["timing_hold"])
    assert rig.torque == [True, False]


def test_brief_dip_rechecks_the_same_servo_then_resumes_rotation(monkeypatch):
    rig = Rig(monkeypatch, [0.019] * 8, voltage_samples={1: 58, 2: None, 3: 66})
    rig.runtime.servos.ids = [1, 2, 3]
    rig.runtime._run("stand")
    assert [sid for sid, _ in rig.status_reads] == [1, 2, 2, 2, 3, 1, 2, 3]
    assert len(rig.writes) == 8
    assert rig.runtime.end_reason == "stopped by the user"
    assert rig.torque == [True, False]


@pytest.mark.parametrize(("recheck", "message"), [
    (64, "supply stayed below 6.6 V"),
    (None, "supply recovery could not be verified"),
])
def test_unresolved_dip_stops_at_the_time_limit(monkeypatch, recheck, message):
    samples = {frame: recheck for frame in range(1, 9)}
    samples[0] = 58
    rig = Rig(monkeypatch, [0.021] * 9, voltage_samples=samples)
    with pytest.raises(RuntimeError, match=message):
        rig.runtime._run("stand")
    assert rig.status_reads[-1][1] - rig.status_reads[0][1] == pytest.approx(0.084)
    assert len(rig.writes) == 4  # the cutoff check ran before writing the fifth target
    assert rig.torque == [True, False]


def test_dip_below_the_hard_floor_stops_on_the_recheck(monkeypatch):
    rig = Rig(monkeypatch, [0.019] * 4, voltage_samples={0: 58, 1: 57})
    with pytest.raises(RuntimeError, match="5.7 V < 5.8 V"):
        rig.runtime._run("stand")
    assert len(rig.writes) == 1
    assert rig.torque == [True, False]


def test_studio_discards_held_direction_and_keeps_stop_available(monkeypatch):
    import pose_setup_pi

    rig = Rig(monkeypatch, [0.021] * 12 + [0.019] * 13)
    monkeypatch.setattr(pose_setup_pi, "release", lambda servos: servos.torque(False))
    reader, writer = os.pipe()
    output = io.StringIO()
    session = studio_control.ControlSession(reader, output)

    def send(**message):
        os.write(writer, (json.dumps(message) + "\n").encode())

    def commands():
        index = len(rig.writes)
        if index in (0, 11, 22, 24):
            send(type="heartbeat", direction="forward")
        if index == 11:
            send(type="policy", policy="sit")
        if index == 23:
            send(type="heartbeat", direction=None)
        if index == 25:
            send(type="stop")

    rig.before_read = commands
    try:
        send(type="heartbeat", direction=None)
        rig.runtime._run("stand", controls=session)
    finally:
        os.close(reader)
        os.close(writer)
    log = rig.runtime.log
    assert log["command"][9][0] > 0.0
    assert not np.any(log["command"][10:24])
    assert log["command"][24][0] > 0.0
    events = list(map(json.loads, output.getvalue().splitlines()))
    assert {"type": "state", "state": "timing_hold", "can_walk": False, "policies": []} in events
    assert any(event.get("policy") == "sit" and not event["accepted"] for event in events)
    assert events[-1] == {"type": "ended", "message": "Stopped in Studio.", "torque_off": True}
    assert rig.torque == [True, False]
