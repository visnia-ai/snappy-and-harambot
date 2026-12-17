"""Replay voltage readings through the recovery limiter and the guarded 50 Hz loop."""

import numpy as np
import pytest

from harambot_runtime import robot
from harambot_runtime.test_timing_hold import Rig


FOURS = np.array([0.0, -np.sin(1.2), -np.cos(1.2)])
UPRIGHT = np.array([0.0, 0.0, -1.0])


def test_recovery_budget_tracks_early_voltage_then_latches_sag_until_stand():
    policy = robot.RecoveryLimit()
    normal = robot.sit_current_limiter()

    def step(voltage, state="fours_up", gravity=FOURS):
        return policy.select(state, gravity, voltage, normal, False)

    # Volts are from the preceding status register. Leave a healthy supply alone.
    for _ in range(policy.SAMPLE_STEPS):
        assert step(7.6) == (normal, False)
    assert step(6.8) == (normal, False)
    cap, enabled = step(6.7)
    assert enabled and cap.amps == pytest.approx(2.15)
    assert step(7.5)[0].amps == pytest.approx(2.15)
    assert step(6.5)[0].amps == pytest.approx(1.9)
    assert step(7.8)[0].amps == pytest.approx(1.9)
    assert step(7.1, gravity=UPRIGHT) == (normal, False)
    assert policy.budget_a == 0.0
    assert step(7.1, state="stand") == (normal, False)
    assert policy.steps == 0
    assert step(7.7) == (normal, False)


def test_supply_estimate_uses_only_opening_samples_and_respects_a_lower_limit():
    policy = robot.RecoveryLimit()
    normal = robot.sit_current_limiter()
    for i in range(policy.SAMPLE_STEPS):
        volts = 7.4 if i == 1 else 7.1
        cap, active = policy.select("fours_up", FOURS, volts, normal, False)
        assert active
        assert cap.amps == pytest.approx(3.2 if i else 2.2)
    cap, _ = policy.select("fours_up", FOURS, 7.8, normal, False)
    assert cap.amps == pytest.approx(3.2)
    assert normal.amps == 12.0
    tighter = robot.CurrentLimit(1.2)
    assert policy.select("fours_up", FOURS, 7.2, tighter, True)[0].amps == 1.2
    assert policy.select("sitting", FOURS, 7.1, normal, True) == (normal, True)


def test_early_sag_is_retained_and_seated_cap_is_independent():
    policy = robot.RecoveryLimit()
    for volts in (6.6, 7.2, 7.8):
        cap, active = policy.select("fours_up", FOURS, volts, None, False)
        assert active and cap.amps == pytest.approx(1.9)
    assert policy.select("stand", UPRIGHT, 7.7, None, False) == (None, False)
    assert policy.select("fours_up", FOURS, 7.7, None, False) == (None, False)


@pytest.mark.parametrize(
    "state",
    [None, "sitting_down", "sitting", "standing_up", "walk", "stand", "getup", "fours", "pushup_down", "pushup"],
)
def test_no_interference_with_other_skills_or_their_current_caps(state):
    normal = robot.sit_current_limiter()
    policy = robot.RecoveryLimit()
    policy.select("fours_up", FOURS, 6.7, normal, False)
    for enabled in (False, True):
        assert policy.select(state, FOURS, 6.4, normal, enabled) == (normal, enabled)
        assert policy.budget_a == 0.0 and policy.steps == 0


def recovery_rig(monkeypatch, voltages):
    rig = Rig(monkeypatch, [0.010] * 16, voltage_samples=voltages)
    rig.pose = np.zeros(19)
    rig.runtime.robot["joints"] = [dict(name=f"joint{i}") for i in range(19)]
    rig.runtime.servos.active_joint_indices = np.arange(19)
    rig.runtime.servos.write = lambda q: rig.writes.append(q.copy())
    rig.runtime.start_pose = lambda _: rig.pose
    rig.runtime.imu.read = lambda: (np.zeros(3), FOURS)
    rig.controller.start = lambda *_: None
    rig.controller.state = "pushup"
    rig.controller.task = "pushup"

    def step(*_):
        rig.controller.state, rig.controller.task = "fours_up", "recovery"
        return np.full_like(rig.pose, 0.15)

    rig.controller.step = step
    return rig


def test_loop_only_limits_recovery_targets_and_logs_the_applied_budget(monkeypatch):
    rig = recovery_rig(monkeypatch, {i: 72 for i in range(16)})
    rig.runtime._run("stand")
    log = rig.runtime.log
    asked, allowed = np.asarray(log["current"]).T
    assert asked[0] == allowed[0] > 2.2  # The first fours_up row is the last push-up action.
    assert log["recovery_budget_a"] == [0.0] + [2.2] * 15
    assert np.all(allowed[1:] <= 2.2) and np.all(asked[1:] > allowed[1:])
    assert max(rig.writes[1]) < max(rig.writes[0])


@pytest.mark.parametrize("volts,reason", [(57, "immediate cutoff"), (63, "stayed below")])
def test_recovery_cannot_override_the_runtime_voltage_stop(monkeypatch, volts, reason):
    rig = recovery_rig(monkeypatch, {i: 72 if i < 3 else volts for i in range(16)})
    with pytest.raises(RuntimeError, match=reason):
        rig.runtime._run("stand")
    assert rig.torque == [True, False]
    assert rig.runtime.log["recovery_budget_a"][1] == 2.2
    assert rig.runtime.log["status"][-1][1] == volts / 10


def test_low_voltage_descent_gives_the_arms_a_head_start_then_ramps_only_legs():
    pose = robot.PoseHandoff()
    previous = np.zeros(19)
    target = np.linspace(-0.3, 0.3, 19)
    for k in range(45):
        desired, _ = pose.apply("pushup_down", previous, target)
        filtered = robot.limit_targets(previous, desired, policy_state="pushup_down", body_step=pose.body_step)
        original = filtered.copy()
        # A rebound cannot cancel the stagger mid-descent.
        written = pose.descent(previous, filtered, 7.2 if k == 0 else 7.7)
        np.testing.assert_array_equal(filtered, original)
        np.testing.assert_array_equal(written[robot.N_LEG :], filtered[robot.N_LEG :])
        if k < 9:
            assert not written[: robot.N_LEG].any()
            assert written[robot.N_LEG :].any()
        elif k < 12:
            assert np.degrees(previous[0] - written[0]) == pytest.approx(1.0 + 0.5 * (k - 9))
        previous = written
    np.testing.assert_allclose(previous[: robot.N_LEG], target[: robot.N_LEG])


def test_descent_schedule_is_chosen_once_and_resets_on_interruption():
    pose = robot.PoseHandoff()
    previous, target = np.zeros(19), np.full(19, 0.1)
    for state, voltage in [
        ("pushup_down", 7.7),
        ("pushup_down", 6.7),
        ("pushup", 7.1),
        ("fours", 7.1),
        ("fours_up", 7.1),
        ("sitting_down", 7.1),
        ("stand", 7.1),
    ]:
        pose.apply(state, previous, target)
        assert pose.descent(previous, target, voltage) is target
    pose.apply("pushup_down", previous, target)
    assert not pose.descent(previous, target, 7.2)[: robot.N_LEG].any()
