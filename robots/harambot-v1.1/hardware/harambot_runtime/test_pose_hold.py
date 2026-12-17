"""Hold Default Pose with the robot held by hand: the joints are frozen first, the route is planned after.

A fake bus stands in for the servos: with torque off the joints drift a little at every reading (a hand),
with torque on they sit at their goal.
"""
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

import pose_setup_pi as pose
import servo_bench as bench
from harambot_runtime import stock_wave, studio_control
from harambot_runtime.motion_profile import POSITION_MAX_ACCELERATION, POSITION_MAX_SPEED, minimum_jerk

TPR = 4096 / (2 * math.pi)


class FakeServos:
    ids = [10, 11, 12]
    center, sign, tpr = 2048, np.ones(3), TPR
    lo, hi = np.full(3, -2.0), np.full(3, 2.0)

    def __init__(self, start, drift_deg, clock):
        self.actual = np.array(start, dtype=float)
        self.drift = math.radians(drift_deg)
        self.clock = clock
        self.stats = {"stale": 0}
        self.goal = [0, 0, 0]
        self.commands = []
        self.command_times = []
        self.on = False
        self.events = []

    def angles(self):
        self.clock[0] += 0.01
        if self.on:
            self.actual = (np.array(self.goal) - self.center) / TPR
        else:
            self.actual = self.actual + self.drift
        self._raw = {sid: int(round(self.center + a * TPR)) for sid, a in zip(self.ids, self.actual)}
        return self.actual.copy()

    def read_reg(self, sid, address, size, tries=3):
        i = self.ids.index(sid)
        if address == bench.REG_MIN_ANGLE:
            return (0).to_bytes(2, "little") + (4095).to_bytes(2, "little")
        if address == bench.REG_GOAL_POS:
            return int(self.goal[i]).to_bytes(2, "little")
        if address == bench.REG_VOLT:
            return bytes([80, 30])
        if address == bench.REG_TORQUE:
            return bytes([self.on])
        raise AssertionError(address)

    def _sync_write(self, address, words):
        assert address == bench.REG_GOAL_POS
        self.goal = [int.from_bytes(word, "little") for word in words]
        self.commands.append(self.goal)
        self.command_times.append(self.clock[0])

    def torque(self, on):
        self.on = on
        self.events.append("torque on" if on else "torque off")


@pytest.fixture
def rig(monkeypatch):
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(pose.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(pose.time, "sleep", sleep)
    monkeypatch.setattr(pose, "health", lambda boot: None)
    sensor = type("Sensor", (), {"read": lambda self: (np.zeros(3), np.array([0.0, 0.0, -1.0]))})()
    return clock, sensor


def test_a_hand_held_robot_is_frozen_then_planned_then_moved(rig):
    clock, sensor = rig
    servos = FakeServos([0.5, -0.4, 0.3], drift_deg=0.3, clock=clock)  # 30 deg/s: no fixed plan survives
    target = np.zeros(3)
    seen = {}

    def replan(q, tick):
        assert servos.on, "the route is planned with the joints already held"
        seen["q"], seen["goal"] = q.copy(), list(servos.goal)
        for _ in range(100):  # a slow planner: the hold's guards keep running
            tick()
            clock[0] += 0.03
        servos.events.append("planned")
        return np.vstack([q, target]), 1.45, 0.12

    result = pose.ramp_pose(
        servos, sensor, None, "boot", arm=lambda seconds: servos.events.append(("arm", seconds)),
        keep_going=lambda: True, max_speed=math.radians(35.0), include_feedback=True, replan=replan,
        on_ramp=lambda seconds: servos.events.append(("ramp", round(seconds, 2))))
    final, _sample, _feedback = result
    seconds = 1.875 * float(np.max(np.abs(seen["q"] - target))) / math.radians(35.0)
    assert servos.events == [("arm", None), "torque on", "planned", ("ramp", round(seconds, 2))]
    # The planner was given the pose the servos were told to hold (within half a tick), not the first reading.
    np.testing.assert_allclose(seen["q"], (np.array(seen["goal"]) - 2048) / TPR, atol=0.51 / TPR)
    assert np.min(np.abs(seen["q"] - np.array([0.5, -0.4, 0.3]))) > math.radians(0.5)
    np.testing.assert_allclose(final, target)
    assert servos.goal == [2048, 2048, 2048]


def test_slow_feedback_does_not_skip_pose_targets(rig, monkeypatch):
    clock, sensor = rig
    servos = FakeServos([0.6, -0.5, 0.3], drift_deg=0.0, clock=clock)
    start, target = servos.actual.copy(), np.zeros(3)
    get_angles = servos.angles
    delayed = False

    def angles():
        nonlocal delayed
        if servos.on and len(servos.commands) == 23 and not delayed:
            clock[0] += 0.12
            delayed = True
        return get_angles()

    monkeypatch.setattr(servos, "angles", angles)
    pose.ramp_pose(servos, sensor, [start, target], "boot", arm=lambda seconds: None, keep_going=lambda: True,
                   max_speed=POSITION_MAX_SPEED, min_segment=0.12)
    assert delayed
    targets = (np.array(servos.commands) - servos.center) / TPR
    assert np.abs(np.diff(targets, axis=0)).max() <= POSITION_MAX_SPEED * pose.PERIOD + 1 / TPR
    assert np.diff(servos.command_times[1:]).min() >= pose.PERIOD - 1e-9
    np.testing.assert_array_equal(targets[-1], target)


@pytest.mark.parametrize("distance", [0.02, 0.4, 1.5])
def test_position_profile_respects_speed_and_acceleration(distance):
    (_, _, seconds), = pose.ramp_segments(np.array([[0.0], [distance]]), max_speed=POSITION_MAX_SPEED,
                                         min_segment=0.12)
    t = np.linspace(0.0, 1.0, 1001)
    angles = distance * minimum_jerk(t)
    dt = seconds / (len(t) - 1)
    assert np.diff(angles).max() / dt <= POSITION_MAX_SPEED
    assert np.abs(np.diff(angles, n=2)).max() / dt**2 <= POSITION_MAX_ACCELERATION


def test_a_robot_moving_fast_is_not_powered(rig):
    clock, sensor = rig
    servos = FakeServos([0.5, -0.4, 0.3], drift_deg=3.0, clock=clock)
    with pytest.raises(pose.PoseMoved, match="Hold Harambot still"):
        pose.ramp_pose(servos, sensor, None, "boot", arm=lambda seconds: servos.events.append("arm"),
                       keep_going=lambda: True, replan=lambda q, tick: pytest.fail("planned without torque"))
    assert servos.events == [] and not servos.on


def test_no_route_from_the_frozen_pose_leaves_the_release_to_the_caller(rig):
    clock, sensor = rig
    servos = FakeServos([0.5, -0.4, 0.3], drift_deg=0.0, clock=clock)

    def replan(q, tick):
        raise RuntimeError("No collision-free route to the default pose.")

    with pytest.raises(RuntimeError, match="No collision-free route"):
        pose.ramp_pose(servos, sensor, None, "boot", arm=lambda seconds: servos.events.append("arm"),
                       keep_going=lambda: True, replan=replan)
    assert servos.events == ["arm", "torque on"]  # armed before torque, so the session releases it


def test_a_stalled_planner_stops_the_hold(rig):
    clock, sensor = rig
    servos = FakeServos([0.5, -0.4, 0.3], drift_deg=0.0, clock=clock)

    def replan(q, tick):
        clock[0] += 0.5  # no tick for half a second
        tick()

    with pytest.raises(TimeoutError, match="timely feedback"):
        pose.ramp_pose(servos, sensor, None, "boot", arm=lambda seconds: None, keep_going=lambda: True,
                       replan=replan)


def test_the_fixed_route_mode_still_refuses_a_moved_pose(rig):
    clock, sensor = rig
    servos = FakeServos([0.5, -0.4, 0.3], drift_deg=0.0, clock=clock)
    path = np.array([[0.56, -0.4, 0.3], [0.0, 0.0, 0.0]])  # planned 3.4 deg away from where the robot is
    with pytest.raises(pose.PoseMoved, match="limp pose moved"):
        pose.ramp_pose(servos, sensor, path, "boot", arm=lambda seconds: pytest.fail("armed"),
                       keep_going=lambda: True)
    assert not servos.on


class Output:
    """Studio's side of the session: answers each route request, presses Hold, then starts a policy."""

    def __init__(self, pipe):
        self.pipe, self.events, self.text = pipe, [], ""

    def send(self, **message):
        os.write(self.pipe, json.dumps(message).encode() + b"\n")

    def write(self, text):
        self.text += text
        while "\n" in self.text:
            line, self.text = self.text.split("\n", 1)
            event = json.loads(line)
            if event["type"] == "pulse":
                continue
            self.events.append(event)
            if event["type"] == "plan_request":
                self.send(type="pose_plan", path=[event["q"], [0.0, 0.0, 0.0]])
            elif event["type"] == "prepared":
                self.send(type="hold")
            elif event["type"] == "ready":
                self.send(type="policy", policy="stand")

    def flush(self):
        pass


class Session(studio_control.ControlSession):
    def read(self):
        os.write(self.output.pipe, b'{"type": "heartbeat", "direction": null}\n')
        super().read()


def test_studio_session_waits_limp_then_freezes_plans_and_ramps(rig, monkeypatch):
    clock, sensor = rig
    monkeypatch.setattr(stock_wave, "prepare", lambda *args: (_ for _ in ()).throw(OSError("no wave here")))
    servos = FakeServos([0.5, -0.4, 0.3], drift_deg=0.3, clock=clock)
    servos.default_angles = np.zeros(3)
    runtime = SimpleNamespace(imu=sensor, servos=SimpleNamespace(active_joint_indices=[0, 1, 2]),
                              ctl=SimpleNamespace(state="stand", tasks={"walk": None}))
    cfg = {"body_model_hash": "model", "joints": [{"name": f"j{i}"} for i in range(3)]}
    reader, writer = os.pipe()
    try:
        session = Session(reader, Output(writer), prepare=True)
        ids = session.position(runtime, np.zeros(3), full_servos=servos, cfg=cfg, boot="boot")
    finally:
        os.close(reader)
        os.close(writer)
    assert ids == servos.ids and session.armed and servos.on
    events = session.output.events
    assert [event["type"] for event in events] == ["plan_request", "prepared", "frozen", "plan_request", "ramping",
                                                   "ready"]
    limp, frozen = np.array(events[0]["q"]), np.array(events[3]["q"])
    assert np.min(np.abs(frozen - limp)) > math.radians(1.0)  # the hand moved it while it waited
    assert events[4]["seconds"] >= 1.4 and events[5]["state"] == "hold"
    assert servos.goal == [2048, 2048, 2048]
