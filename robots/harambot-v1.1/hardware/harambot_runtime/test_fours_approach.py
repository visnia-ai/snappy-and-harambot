"""Transitions into the knuckle-walk policy without a servo bus."""
from types import SimpleNamespace

import numpy as np
import pytest

from harambot_runtime.controller import Controller
from harambot_runtime.robot import MAX_STEP, PoseHandoff, limit_targets
from harambot_runtime.studio_control import StandPose

GRAVITY = np.array([0., 0., -1.])
START = np.radians([0, 0, 24, 52, -28, 0, 0, -24, -52, 28, -1, 17, -28, 0, -18, 27, 0, 0, 0])
HIPS_KNEES = [2, 3, 7, 8]


def descent(start, state, volts):
    handoff = PoseHandoff()
    if start:
        handoff.apply(start, START, START)
    previous = START
    for tick in range(50):
        desired, upper = handoff.apply(state, previous, previous + 1.)
        filtered = limit_targets(previous, desired, policy_state=state, upper_step=upper, body_step=handoff.body_step)
        # A voltage change after entry must not switch schedules.
        supply = volts if tick == 0 else (8.2 if volts < 7.5 else 7.2)
        written = handoff.descent(previous, filtered, supply, gravity=GRAVITY)
        yield written - previous
        previous = written


@pytest.mark.parametrize("start", [None, "stand", "walk", "run"])
@pytest.mark.parametrize("volts", [8.2, 7.5, 7.2])
def test_all_fours_uses_pushup_descent(start, volts):
    steps = np.array(list(descent(start, "fours", volts)))
    np.testing.assert_array_equal(steps, list(descent(start, "pushup_down", volts)))
    assert np.abs(steps).max() <= MAX_STEP + 1e-12
    assert np.all(steps[0, [10, 13]] > 0.)
    lead = 9 if volts < 7.5 else 0
    assert not steps[:lead, HIPS_KNEES].any()
    assert np.all(steps[lead, HIPS_KNEES] > 0.)


@pytest.mark.parametrize("state", ["fours", "pushup_down"])
def test_previous_arm_gesture_does_not_delay_hand_contact(state):
    joints = [dict(name=name, lo=-3., hi=3.) for name, *_ in StandPose.AXES]
    pose = StandPose(joints, range(len(joints)))
    pose.enable(True)
    previous = np.zeros(len(joints))
    pose.levels = (1.,) * len(joints)
    previous = pose.apply("stand", previous, previous)
    pose.enable(False)
    goal = previous + 1.
    result = pose.apply(state, previous, goal)
    for i, joint in enumerate(joints):
        if "shoulder" in joint["name"]:
            assert result[i] == goal[i] and i not in pose.limited
        else:
            assert result[i] - previous[i] == pytest.approx(pose.HANDOFF_STEP)


def test_fours_drops_previous_walk_command_but_accepts_new_steering():
    ctl = Controller.__new__(Controller)
    ctl.state = ctl.task = "walk"
    ctl.command = np.array([.15, 0., .3])
    ctl.tasks = {"knuckle_walk": SimpleNamespace(action_for_targets=lambda q: q)}
    ctl.targets, ctl.log, ctl.time = START, [], 0.
    ctl.fours()
    assert ctl.state == "fours" and not ctl.current.command.any()
    ctl.set_command([.1, 0., .2])
    np.testing.assert_array_equal(ctl.current.command, [.1, 0., .2])
    ctl.set_command([0., 0., 0.])
    assert ctl.state == "fours" and not ctl.current.command.any()


@pytest.mark.parametrize("state", ["fours_up", "pushup", "pushup_down", "reverse_somersault"])
def test_a_return_to_fours_skips_the_descent(state):
    handoff = PoseHandoff()
    handoff.apply(state, START, START)
    target = START + MAX_STEP
    handoff.apply("fours", START, target)
    assert handoff.descent(START, target, 7.2, gravity=GRAVITY) is target


def test_starting_already_on_four_limbs_skips_the_low_voltage_delay():
    handoff = PoseHandoff()
    target = START + MAX_STEP
    handoff.apply("fours", START, target)
    assert handoff.descent(START, target, 7.2, gravity=np.array([0., -.94, -.34])) is target
