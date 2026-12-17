"""Backward-roll landing tests use synthetic signals and no device connections."""
from types import SimpleNamespace
import math

import numpy as np
import pytest

from harambot_runtime import studio_control
from harambot_runtime.controller import Controller, MONKEY_ROLL, MonkeyLanding, ReverseRollLanding, RollStalled


LEVEL = np.array([0., 0., -1.])
ZERO = np.zeros(19)
HI = np.full(19, 2.)


def shape(landing, target, time, pitch=0., rate=0.):
    landing.slow(time)
    gravity = np.array([0., -math.sin(pitch), -math.cos(pitch)])
    return landing.shape(target, time, LEVEL, (rate, 0., 0.), gravity, -HI, HI)


def test_landing_shape_does_not_change_launch_or_arm_and_neck_targets():
    landing = ReverseRollLanding()
    raw = np.linspace(-1., 1., 19)
    copy = raw.copy()
    assert shape(landing, raw, 4.50, .6, 2.) is raw
    assert landing.ticks == 0
    out = shape(landing, raw, 4.7, .6, 2.)
    np.testing.assert_array_equal(raw, copy)
    np.testing.assert_array_equal(out[10:], raw[10:])
    assert out[2] < raw[2] and out[3] > raw[3] and out[4] < raw[4]
    np.testing.assert_allclose(out[:5] - raw[:5], raw[5:10] - out[5:10])


@pytest.mark.parametrize('joint', [3, 4, 8, 9])
def test_reversals_are_damped_without_freezing_the_leg(joint):
    landing = ReverseRollLanding()
    samples = []
    for k in range(16):
        raw = ZERO.copy()
        raw[joint] = .07 * (-1)**k
        samples.append(shape(landing, raw, 4.7 + k*.02)[joint])
    assert np.ptp(samples[-8:]) < .04
    assert landing.damp_until > landing.ticks
    large = ZERO.copy()
    large[joint] = .55
    assert shape(landing, large, 5.1)[joint] >= .47 - 1e-10
    for i in range(10):
        shape(landing, large, 5.12 + i*.02)
    assert landing.ticks >= landing.damp_until


def test_torso_correction_changes_direction_and_fades_without_exceeding_limits():
    for sign in (-1., 1.):
        landing = ReverseRollLanding()
        for i in range(8):
            out = shape(landing, ZERO, 4.7 + .02*i, sign*.25, sign*.5)
        assert out[4] * sign < 0 and out[9] == -out[4]
        assert abs(landing.ankle) == pytest.approx(.10)
        assert np.all(np.abs(shape(landing, sign*HI, 5., sign*.65, sign*2.)) <= HI)
        for k in range(35):
            out = shape(landing, ZERO, 5.65 + k*.02, sign*.5)
        assert landing.ankle == landing.brace == 0.
        assert np.max(np.abs(out)) < 1e-4


def controller(start=5.62):
    c = Controller.__new__(Controller)
    c.task = c.state = "reverse_somersault"
    c.reverse_entry = None
    c.reverse_landing = ReverseRollLanding()
    c.time = c.down_for = c.timer = 0.
    c.targets = ZERO.copy()
    c.dt, c.ref_final_t = .02, 5.62
    c.th = dict(standing_up=.93, standing_height=.15, fallen_up=.5, fallen_height=.11,
                fallen_for=.15, settle_for=.4, somersault_land=2.)
    c.kin = SimpleNamespace(height=lambda *_: .18)
    t = SimpleNamespace(ref_t=start, ref_duration=6.04, ref_gravity=[LEVEL], ref_index=lambda: 0,
                        ctrl_lo=-HI, ctrl_hi=HI, observation=lambda *_: None, apply_action=lambda _: ZERO.copy())
    t.advance = lambda **_: setattr(t, "ref_t", t.ref_t + c.dt)
    c.tasks = {c.task: t, "getup": object()}
    c.policies = {c.task: SimpleNamespace(act=lambda _: None)}
    c._enter = lambda state: setattr(c, 'state', state)
    return c


def test_slow_rise_does_not_pause_sensor_updates_or_extend_timeout():
    c = controller(4.52)
    c.kin.height = lambda *_: .146
    squat = ZERO.copy()
    squat[3], squat[8] = -1.55, 1.55
    while c.current.ref_t < 5.6:
        c.step(np.zeros(3), np.array([0., -.25, -.968]), squat, ZERO)
    landing = c.reverse_landing
    assert landing.waited == landing.SQUAT_QUIET
    assert landing.holds == 9  # The 18 squat samples also advance the five-tick cadence.
    assert c.current.ref_t - 4.52 == pytest.approx(c.time - c.dt * (landing.holds + landing.waited))
    while c.state == "reverse_somersault":
        c.step(np.ones(3), LEVEL, ZERO, ZERO)
        assert c.time < 3.6
    assert c.state == "getup"
    assert c.time == pytest.approx(6.04 + 2. - 4.52, abs=.021)


@pytest.mark.parametrize('problem', ['moving', 'tilted', 'ankle'])
def test_requires_continuous_stability_before_stand(problem):
    c = controller()
    for _ in range(19):
        c.step(np.zeros(3), LEVEL, ZERO, ZERO)
    speed = ZERO.copy()
    if problem == 'ankle':
        speed[9] = 2.
    c.step(np.ones(3) if problem == 'moving' else np.zeros(3),
           np.array([0., -.28, -.96]) if problem == 'tilted' else LEVEL, ZERO, speed)
    assert c.timer == 0.
    for _ in range(19):
        c.step(np.zeros(3), LEVEL, ZERO, ZERO)
    assert c.state == 'reverse_somersault'
    c.step(np.zeros(3), LEVEL, ZERO, ZERO)
    assert c.state == 'stand'


def test_final_handoff_accepts_small_simultaneous_tip_and_twist_after_20_samples():
    c = controller()
    gyro = np.array([.31, .03, -.42])
    assert not c.measure(gyro, LEVEL, ZERO, ZERO)["still"]  # Other states keep the combined limit.
    for _ in range(19):
        c.step(gyro, LEVEL, ZERO, ZERO)
    assert c.state == "reverse_somersault"
    c.step(gyro, LEVEL, ZERO, ZERO)
    assert c.state == "stand"


@pytest.mark.parametrize("gyro", [
    [.4, .4, 0.], [.5, 0., 0.], [0., -.5, 0.], [0., 0., .5], [0., 0., -.5],
])
def test_excess_tilt_or_twist_independently_restarts_the_handoff(gyro):
    c = controller()
    for _ in range(19):
        c.step(np.zeros(3), LEVEL, ZERO, ZERO)
    c.step(np.array(gyro), LEVEL, ZERO, ZERO)
    assert c.timer == 0. and c.state == "reverse_somersault"


def test_handoff_resolves_rotation_about_measured_gravity():
    angle = .16
    up = np.array([0., math.sin(angle), math.cos(angle)])
    across = np.array([0., math.cos(angle), -math.sin(angle)])
    gyro = .47 * up + .47 * across
    assert gyro[1] > .5
    assert ReverseRollLanding.steady_for_stand(gyro, -up * 1.01, ZERO)
    gyro = .52 * up + .28 * across
    assert max(abs(gyro)) < .5
    assert not ReverseRollLanding.steady_for_stand(gyro, -up * 1.01, ZERO)
    assert not ReverseRollLanding.steady_for_stand(np.zeros(3), LEVEL, np.ones(19))
    assert not ReverseRollLanding.steady_for_stand(np.zeros(3), np.zeros(3), ZERO)


def test_sustained_fall_ends_rise_but_does_not_interrupt_inversion():
    c = controller(3.2)
    for _ in range(20):
        c.step(np.zeros(3), -LEVEL, ZERO, ZERO)
    c.step(np.zeros(3), LEVEL, ZERO, ZERO)
    c.current.ref_t = 5.12
    for _ in range(7):
        c.step(np.zeros(3), (0., -1., 0.), ZERO, ZERO)
    with pytest.raises(RollStalled, match="lost support"):
        c.step(np.zeros(3), (0., -1., 0.), ZERO, ZERO)


def test_squat_height_cannot_preload_the_tilt_timer():
    c = controller(4.86)
    c.kin.height = lambda *_: .09
    for _ in range(10):
        c.step(np.zeros(3), LEVEL, ZERO, ZERO)
    assert c.down_for > c.th["fallen_for"]
    for _ in range(7):
        c.step(np.zeros(3), (0., -1., 0.), ZERO, ZERO)
    c.step(np.zeros(3), LEVEL, ZERO, ZERO)
    assert c.reverse_landing.tilted_for == 0.
    assert c.state == "reverse_somersault"


def test_unsettled_timeout_cannot_force_stand_without_getup():
    c = controller(8.04)
    del c.tasks["getup"]
    with pytest.raises(RollStalled, match="did not settle"):
        c.step(np.ones(3), LEVEL, ZERO, ZERO)


@pytest.mark.parametrize("start,short,enabled", [
    ("stand", True, True), ("stand", False, False), ("walk", True, False), ("run", True, False),
])
def test_only_the_short_backward_roll_from_stand_uses_the_landing(start, short, enabled):
    c = controller()
    c.task, c.state = "walk", start
    c.short_reverse = short
    c.command, c.log = np.zeros(3), []
    t = c.tasks["reverse_somersault"]
    t.restart_reference = lambda: None
    t.ref_act, t.dt = np.zeros((303, 19)), c.dt
    t.action_for_targets = lambda x: x.copy()
    previous = c.reverse_landing
    Controller._enter(c, "reverse_somersault")
    assert (c.reverse_entry is not None) == enabled
    assert (c.reverse_landing is not None) == enabled
    assert c.reverse_landing is not previous


def test_advance_requires_early_rotation_after_inversion_and_is_bounded():
    landing = ReverseRollLanding()
    t = SimpleNamespace(dt=.02, ref_index=lambda: 0, ref_gravity=[(0., -1., 0.)])
    for ref, rate, gravity in [(3.2, -3., LEVEL), (3.8, 3., LEVEL), (3.8, -3., (0., -1., 0.)),
                               (3.8, -3., (.6, 0., -.8)), (4.16, -3., LEVEL)]:
        t.ref_t = ref
        landing.synchronize(t, (rate, 0., 0.), gravity)
        assert t.ref_t == ref
    t.ref_t = 3.70
    for _ in range(12):
        before = t.ref_t
        landing.synchronize(t, (-3., 0., 0.), LEVEL)
        assert before <= t.ref_t <= before + .04 + 1e-8
        t.ref_t += t.dt
    assert landing.advanced == landing.MAX_ADVANCE


@pytest.mark.parametrize("disturbance", ["torso", "ankle", "knee", "tilt", "height"])
def test_squat_wait_restarts_on_motion_or_loss_of_support(disturbance):
    c = controller(4.96)
    q, dq = ZERO.copy(), ZERO.copy()
    q[3], q[8] = -1.5, 1.5
    g = np.array([0., -.26, -.966])
    c.kin.height = lambda *_: .145
    for _ in range(17):
        c.step(np.zeros(3), g, q, dq)
    assert c.reverse_landing.quiet == 17
    unsteady = q.copy()
    if disturbance == "knee":
        unsteady[3] = 0.
    if disturbance == "ankle":
        dq[4] = 2.
    if disturbance == "height":
        c.kin.height = lambda *_: .09
    c.step(np.ones(3) if disturbance == "torso" else np.zeros(3),
           LEVEL if disturbance == "tilt" else g, unsteady, dq)
    assert c.reverse_landing.quiet == 0
    c.kin.height = lambda *_: .145
    for _ in range(18):
        c.step(np.zeros(3), g, q, ZERO)
        assert c.current.ref_t == 4.96
    for _ in range(2):
        c.step(np.zeros(3), g, q, ZERO)
    assert c.current.ref_t > 4.96


def test_unsettled_squat_stops_instead_of_extending():
    c = controller(4.96)
    with pytest.raises(RollStalled, match="squat"):
        for _ in range(65):
            c.step(np.ones(3), LEVEL, ZERO, ZERO)
    assert c.current.ref_t == 4.96


def test_monkey_is_a_separate_stand_only_request_that_reuses_the_actor():
    c = controller()
    del c._enter
    t = c.current
    t.restart_reference = lambda: None
    t.ref_act, t.dt = np.zeros((303, 19)), c.dt
    t.action_for_targets = lambda x: x.copy()
    c.command, c.log, c.short_reverse = np.ones(3), [], True
    c.state, c.task = "stand", "walk"
    assert MONKEY_ROLL not in studio_control.available_policies(c)
    c.tasks["knuckle_walk"] = SimpleNamespace(fours_act=ZERO)
    assert {"reverse_somersault", MONKEY_ROLL} <= set(studio_control.available_policies(c))
    for c.state, c.short_reverse in [("walk", True), ("run", True), ("stand", False)]:
        assert MONKEY_ROLL not in studio_control.available_policies(c)
        c.trick(MONKEY_ROLL)
        assert c.task == "walk"
    c.short_reverse = True
    c.trick(MONKEY_ROLL)
    assert c.state == MONKEY_ROLL and c.task == "reverse_somersault"
    assert c.reverse_landing.monkey is not None and not c.command.any()
    assert not studio_control.ControlSession.can_walk(c)
    assert studio_control.available_policies(c) == []


@pytest.mark.parametrize("blocked", [10, 13])
def test_monkey_waits_for_both_shoulders_before_lowering(blocked):
    goal = np.linspace(-1., 1., 19)
    goal[10], goal[13] = -1.8, 1.8
    landing = MonkeyLanding(goal)
    q = goal.copy()
    q[blocked] = 0.
    m = dict(pitch=.3, roll=0., height=.14, still=True)
    for _ in range(27):
        target = ZERO.copy()
        assert not landing.step(target, q, ZERO, m)
        assert not target[:10].any()
    with pytest.raises(RollStalled, match="arms"):
        landing.step(target, q, ZERO, m)


def test_slow_shoulder_gets_bounded_extra_time_only_while_moving_forward():
    goal = ZERO.copy()
    goal[10], goal[13] = -1.8, 1.8
    landing = MonkeyLanding(goal)
    q, dq = goal.copy(), ZERO.copy()
    q[13], dq[13] = .45, 2.
    m = dict(pitch=.3, roll=0., height=.14, still=False)
    for _ in range(35):
        assert not landing.step(ZERO.copy(), q, dq, m)
        assert landing.legs_tick == 0
    with pytest.raises(RollStalled, match="arms"):
        landing.step(ZERO.copy(), q, dq, m)


def test_monkey_rejects_missed_catch_and_cannot_wait_forever_for_floor_support():
    pose = ZERO.copy()
    pose[10], pose[13] = -1.8, 1.8
    with pytest.raises(RollStalled, match="missed"):
        MonkeyLanding(pose).step(ZERO.copy(), pose, ZERO, dict(pitch=1.55, roll=0.))
    landing = MonkeyLanding(pose)
    low = dict(pitch=1.12, roll=.03, height=.07, still=True)
    with pytest.raises(RollStalled, match="did not settle"):
        for _ in range(84):
            assert not landing.step(ZERO.copy(), pose, ZERO, low)


def test_monkey_requires_still_support_before_enabling_steering():
    c = controller(4.62)
    goal = ZERO.copy()
    goal[10], goal[13] = -1.8, 1.8
    c.state, c.command = MONKEY_ROLL, np.zeros(3)
    c.reverse_landing = ReverseRollLanding(goal)
    c.kin.height = lambda *_: .12
    c.tasks["knuckle_walk"] = SimpleNamespace(fours_act=goal)
    g = np.array([0., -math.sin(1.11), -math.cos(1.11)])
    for _ in range(42):
        c.step(np.zeros(3), g, goal, ZERO)
    c.step(np.ones(3), g, goal, ZERO)
    for _ in range(10):
        assert c.state == MONKEY_ROLL
        c.step(np.zeros(3), g, goal, ZERO)
    assert c.state == "fours" and c.down_for == 0.
    assert c.reverse_landing.waited == 0
    assert studio_control.ControlSession.can_walk(c)
    assert "stand" in studio_control.available_policies(c)
