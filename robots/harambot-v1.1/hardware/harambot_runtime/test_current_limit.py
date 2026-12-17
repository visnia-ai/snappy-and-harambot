import sys
from pathlib import Path

import numpy as np
import pytest

from harambot_runtime import current_limit, robot
from harambot_runtime.current_limit import CurrentLimit, bus_current
from test_timing_hold import Rig

STALL = current_limit.NOMINAL_VOLTS * current_limit.MAX_PWM / current_limit.R  # A per servo


def test_constants_match_the_simulated_servo():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mico-mujoco"))
    servo = pytest.importorskip("mico.servo")
    p = servo.HD1910_M6
    assert (current_limit.KT, current_limit.R, current_limit.MAX_PWM) == (p["kt"], p["R"], servo.MAX_PWM)
    assert current_limit.DUTY_PER_RAD == pytest.approx(servo.MICO_KP * servo.ERROR_GAIN * p["error_gain_ratio"])
    assert current_limit.NOMINAL_VOLTS == servo.SUPPLY_VOLTAGE
    # One stalled servo at full duty draws what the simulator's motor does.
    torque = servo.motor_torque(np, 1.0, 0.0, 0.0)
    assert bus_current(np.array([1.0]), np.zeros(1)) == pytest.approx(servo.MAX_PWM * torque / p["kt"])


def test_estimate_counts_stalled_servos_and_ignores_returned_current():
    assert bus_current(np.full(19, 1.0), np.zeros(19)) == pytest.approx(19 * current_limit.MAX_PWM * STALL)
    # Turning faster than the applied voltage can drive it, a servo returns current: it is counted as 0.
    assert bus_current(np.array([0.01]), np.array([5.0])) == 0.0
    # Pushed back against its target it draws more than at rest.
    assert bus_current(np.array([0.05]), np.array([-2.0])) > bus_current(np.array([0.05]), np.zeros(1))


def test_targets_under_the_budget_are_not_touched():
    q, targets = np.zeros(19), np.full(19, np.radians(1.0))
    out, asked, after = CurrentLimit(10.0).apply(targets, q, np.zeros(19), np.arange(19))
    assert out is targets and asked == after < 10.0


def test_targets_over_the_budget_keep_their_direction_and_meet_it():
    rng = np.random.default_rng(1)
    q, dq = rng.uniform(-1, 1, 19), rng.uniform(-2, 2, 19)
    targets = q + rng.uniform(-0.6, 0.6, 19)
    limiter = CurrentLimit(10.0)
    out, asked, after = limiter.apply(targets, q, dq, np.arange(19), 7.9)
    assert asked > 20.0 and 9.0 < after <= 10.0
    assert after == pytest.approx(bus_current(out - q, dq, 7.9))
    scale = (out - q) / (targets - q)
    assert np.allclose(scale, scale[0]) and 0.0 < scale[0] < 1.0
    assert "acted on 1 steps" in limiter.report() and limiter.report() is None


def test_only_servos_that_exist_count_and_move():
    q, targets = np.zeros(19), np.full(19, 0.5)
    active = np.arange(3)  # three servos cannot reach 10 A
    out, asked, _ = CurrentLimit(10.0).apply(targets, q, np.zeros(19), active)
    assert out is targets and asked == pytest.approx(3 * current_limit.MAX_PWM * STALL)
    out, _, after = CurrentLimit(2.0).apply(targets, q, np.zeros(19), active)
    assert after <= 2.0 and np.all(out[3:] == 0.5) and np.all((0 < out[:3]) & (out[:3] < 0.5))


def test_a_low_voltage_reading_does_not_raise_the_allowed_targets():
    q, targets, dq, active = np.zeros(19), np.full(19, 0.5), np.zeros(19), np.arange(19)
    nominal, *_ = CurrentLimit(10.0).apply(targets, q, dq, active, 7.4)
    sagging, *_ = CurrentLimit(10.0).apply(targets, q, dq, active, 6.0)
    unread, *_ = CurrentLimit(10.0).apply(targets, q, dq, active)
    assert np.array_equal(nominal, sagging) and np.array_equal(nominal, unread)
    higher, *_ = CurrentLimit(10.0).apply(targets, q, dq, active, 8.4)
    assert np.all(higher < nominal)


def test_estimate_only_leaves_the_targets():
    q, targets = np.zeros(19), np.full(19, 0.5)
    limiter = CurrentLimit(10.0)
    out, asked, after = limiter.apply(targets, q, np.zeros(19), np.arange(19), limit=False)
    assert out is targets and asked == after > 10.0 and limiter.report() is None


def test_the_default_cap_is_set_below_the_supply_limit():
    assert robot.sit_current_limiter().amps == pytest.approx(robot.SIT_CURRENT_LIMIT * robot.CURRENT_SET_POINT)
    assert robot.SIT_CURRENT_LIMIT == 20.0
    assert robot.sit_current_limiter().amps == pytest.approx(12.0)
    assert robot.sit_current_limiter(10.0).amps == pytest.approx(6.0)
    assert robot.sit_current_limiter(0) is None
    rig_free = robot.Robot.__new__(robot.Robot)
    assert getattr(rig_free, "current_limit", None) is None  # a Robot built without __init__ runs uncapped


def posture_rig(monkeypatch, state, steps):
    """The timing tests' one-servo loop, in `state`, with the policy asking for 0.2 rad (full duty, 1.8 A)."""
    rig = Rig(monkeypatch, [0.001] * steps)
    rig.controller.start = lambda *_: None
    rig.controller.state = state
    rig.controller.step = lambda *_: np.array([0.2])
    return rig


@pytest.mark.parametrize("state, capped", [("sitting_down", True), ("sitting", True), ("standing_up", True),
                                           ("stand", False), ("dance", False)])
def test_the_loop_caps_the_posture_states_and_logs_the_estimate(monkeypatch, state, capped):
    rig = posture_rig(monkeypatch, state, 6)
    rig.runtime.current_limit = CurrentLimit(0.1)  # one servo: 0.1 A is 2.3 deg of lead
    rig.runtime.run()
    asked, after = np.array(rig.runtime.log["current"]).T
    assert len(asked) == 6 and np.all(asked > 0.1)
    if capped:
        assert np.all(after <= 0.1) and max(rig.writes) < 0.05
    else:
        assert np.array_equal(asked, after) and max(rig.writes) > 0.15


def test_the_cap_stays_on_for_a_second_after_rising(monkeypatch):
    rig = posture_rig(monkeypatch, "standing_up", robot.CURRENT_LIMIT_SETTLE_STEPS + 6)
    calls = []

    def step(*_):
        calls.append(None)
        if len(calls) == 3:
            rig.controller.state = "stand"
        return np.array([0.2])

    rig.controller.step = step
    rig.runtime.current_limit = CurrentLimit(0.1)
    rig.runtime.run()
    asked, after = np.array(rig.runtime.log["current"]).T
    capped = after < asked
    assert capped[:2 + robot.CURRENT_LIMIT_SETTLE_STEPS].all() and not capped[2 + robot.CURRENT_LIMIT_SETTLE_STEPS:].any()


def test_without_a_limiter_the_loop_writes_the_policy_targets(monkeypatch):
    rig = posture_rig(monkeypatch, "sitting_down", 6)
    rig.runtime.current_limit = None
    rig.runtime.run()
    assert max(rig.writes) > 0.15 and np.all(np.array(rig.runtime.log["current"]) == 0.0)
