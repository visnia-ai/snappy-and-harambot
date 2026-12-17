"""Seated-rise feedback on synthetic sensor frames, without opening a device."""
import numpy as np
import pytest

from harambot_runtime import robot
from harambot_runtime.test_timing_hold import Rig


JOINTS = [dict(name=name, lo=-1., hi=1.) for name in ("right_ankle", "knee", "left_ankle")]
UP = np.array([0., 0., -1.])
FORWARD = np.array([0., -np.sin(.12), -np.cos(.12)])
BACKWARD = np.array([-2., 0., 0.])
POSE = np.zeros(3)


@pytest.mark.parametrize("state", ["stand", "walk", "sitting", "sitting_down", "getup", "fours_up", "pushup"])
def test_only_the_seated_rise_can_start_the_brake(state):
    brake = robot.RiseBrake(JOINTS)
    assert brake.apply(state, POSE, BACKWARD, FORWARD, .17) is POSE
    assert not brake.active("stand")


@pytest.mark.parametrize("pitch,height", [(.12, .15), (.45, .17), (-.65, .17)])
def test_no_braking_low_or_far_from_upright(pitch, height):
    brake = robot.RiseBrake(JOINTS)
    gravity = np.array([0., -np.sin(pitch), -np.cos(pitch)])
    for _ in range(10):
        assert brake.apply("standing_up", POSE, BACKWARD, gravity, height) is POSE


def test_only_backward_pitch_above_the_deadband_brakes():
    brake = robot.RiseBrake(JOINTS)
    for gyro in ([3., 0., 0.], [0., -4., 1.], [-.25, 0., 0.]):
        for _ in range(30):
            assert brake.apply("standing_up", POSE, gyro, FORWARD, .17) is POSE
    brake.reset()
    # First filtered sample is -0.35 rad/s. Joint order here differs from the robot.
    out = brake.apply("standing_up", POSE, [-1., 0., 0.], FORWARD, .17)
    np.testing.assert_allclose(out, [-.0065, 0., .0065])
    np.testing.assert_array_equal(POSE, np.zeros(3))


def test_no_late_start_near_vertical_but_an_active_brake_can_cross_it():
    brake = robot.RiseBrake(JOINTS)
    for _ in range(10):
        brake.apply("standing_up", POSE, BACKWARD, FORWARD, .13)
    # At 2 rad/s, .075 rad leaves less than the 45 ms needed to start.
    near = np.array([0., -np.sin(.075), -np.cos(.075)])
    for g in (near, UP, near):
        assert brake.apply("standing_up", POSE, BACKWARD, g, .17) is POSE
    assert brake.apply("standing_up", POSE, BACKWARD, FORWARD, .17)[2] > 0.
    assert brake.apply("stand", POSE, BACKWARD, UP, .17)[2] > 0.


def test_bounded_attack_fade_and_expiry_even_if_rotation_continues():
    brake = robot.RiseBrake(JOINTS)
    rising = [brake.apply("standing_up", POSE, BACKWARD, FORWARD, .17)[2] for _ in range(10)]
    np.testing.assert_allclose(rising[:4], [.028, .056, .065, .065])
    after = [brake.apply("stand", POSE, BACKWARD, UP, .17)[2] for _ in range(30)]
    np.testing.assert_allclose(after[14:20], [.065, .051, .037, .023, .009, 0.])
    assert not any(after[20:]) and brake.rate == brake.offset == 0.
    assert brake.apply("standing_up", POSE, [0., 0., 0.], UP, .17) is POSE


def test_both_ankles_share_the_smaller_remaining_travel():
    brake = robot.RiseBrake(JOINTS)
    target = np.array([-.99, .1, .95])
    corrected = brake.apply("standing_up", target, BACKWARD, FORWARD, .17)
    np.testing.assert_allclose(corrected, [-1., .1, .96])
    assert brake.apply("walk", target, BACKWARD, UP, .17) is target
    assert brake.apply("stand", target, BACKWARD, UP, .17) is target
    assert brake.offset == brake.rate == 0.
    assert robot.RiseBrake(JOINTS[:2]).apply("standing_up", target, BACKWARD, FORWARD, .17) is target
    assert not robot.RiseBrake(JOINTS, active=[1, 2]).active("standing_up")


def test_loop_logs_requested_offset_before_the_current_cap_and_clears_on_walk(monkeypatch):
    rig = Rig(monkeypatch, [.001] * 8)
    rig.pose = POSE.copy()
    rig.runtime.robot["joints"] = JOINTS
    rig.runtime.imu.read = lambda: (BACKWARD, FORWARD)
    rig.runtime.start_pose = lambda _: POSE.copy()
    rig.runtime.servos.active_joint_indices = np.arange(3)
    rig.runtime.servos.write = lambda target: rig.writes.append(target.copy())
    rig.runtime.current_limit = robot.CurrentLimit(.05)
    rig.controller.last_measure = dict(height=.17)

    def step(*_):
        rig.controller.state = ("standing_up" if len(rig.writes) < 4 else
                                "stand" if len(rig.writes) < 6 else "walk")
        return POSE

    rig.controller.step = step
    rig.runtime._run("stand")
    log = rig.runtime.log
    np.testing.assert_allclose(log["rise_brake_rad"], [.028, .056, .065, .065, .065, .065, 0., 0.])
    asked, allowed = np.asarray(log["current"]).T
    assert (asked > allowed).any() and allowed.max() <= .05
    assert 0 < rig.writes[3][2] < .065
    np.testing.assert_allclose(np.asarray(rig.writes)[:, 0], -np.asarray(rig.writes)[:, 2])
