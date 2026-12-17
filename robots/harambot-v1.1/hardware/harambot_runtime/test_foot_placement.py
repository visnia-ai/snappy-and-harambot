"""Exercise grip compensation with synthetic measurements only."""
from types import SimpleNamespace

import numpy as np
import pytest

from harambot_runtime.controller import Controller, stalled_tuck
from harambot_runtime.robot import FootPlacement, RecoveryLimit


JOINTS = [dict(name=f"{side}_{joint}", lo=-2.5, hi=2.5)
          for side in ("left", "right")
          for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle", "shoulder_pitch")]
POSE = np.zeros(len(JOINTS))
LEVEL = np.array([0., 0., -1.])
LEAN = np.array([.16, 0., -.987])
STILL = np.zeros(3)
FORWARD = np.array([.20, 0., 0.])


def gravity(degrees):
    a = np.radians(degrees)
    return np.array([0., -np.sin(a), -np.cos(a)])


def test_clearance_distinguishes_encoder_delay_from_persistent_drag():
    feet = FootPlacement(JOINTS)
    last = POSE.copy()
    for k in range(25):
        written = POSE.copy()
        written[0] = .08 * (-1)**k
        assert feet.walk(POSE, .30, FORWARD, written, last, LEVEL, STILL) is POSE
        last = written
    # One delayed joint misses two consecutive requested changes.
    written = POSE.copy()
    written[0] = .10
    assert feet.walk(POSE, .30, FORWARD, written, POSE, LEVEL, STILL) is POSE
    out = feet.walk(POSE, .30, FORWARD, written, POSE, LEVEL, STILL)
    assert out[9] == pytest.approx(-.036)
    np.testing.assert_array_equal(out[:6], POSE[:6])
    assert not POSE.any()
    feet.reset_walk()
    assert feet.walk(POSE, .30, FORWARD, written, POSE, LEVEL, STILL) is POSE


def test_lift_alternates_and_fades_without_moving_the_support_foot():
    feet = FootPlacement(JOINTS)
    for _ in range(8):
        feet.walk(POSE, .30, FORWARD, POSE, POSE, LEAN, STILL)
    right = feet.walk(POSE, .30, FORWARD, POSE, POSE, LEVEL, STILL)
    left = feet.walk(POSE, .80, FORWARD, POSE, POSE, LEVEL, STILL)
    np.testing.assert_allclose(right[6:], -left[:6])
    np.testing.assert_array_equal(right[:6], POSE[:6])
    np.testing.assert_array_equal(left[6:], POSE[6:])
    assert left[3] == pytest.approx(.18)
    assert left[2] - left[3] - left[4] == pytest.approx(0.)
    slow = feet.walk(POSE, .80, (.10, 0., 0.), POSE, POSE, LEVEL, STILL)
    np.testing.assert_allclose(slow, left / 2)
    for command in ((0., 0., .4), (.02, .08, 0.), (-.10, 0., 0.), (.02, 0., 0.)):
        assert feet.walk(POSE, .80, command, POSE, POSE, LEAN, STILL) is POSE


def test_steering_scales_clearance_without_latching_or_exceeding_joint_limits():
    feet = FootPlacement(JOINTS)
    turn = (.20, 0., .125)
    target = feet.walk(POSE, .80, turn, POSE, POSE, LEVEL, STILL)
    assert feet.swing == pytest.approx(.09) and target[3] == pytest.approx(.09)
    assert feet.walk(POSE, .80, FORWARD, POSE, POSE, LEVEL, STILL) is POSE
    assert feet.swing == 0.
    near_limit = POSE.copy()
    near_limit[3] = 2.48
    bounded = feet.walk(near_limit, .80, turn, POSE, POSE, LEVEL, STILL)
    assert bounded[3] == 2.5 and near_limit[3] == 2.48


def test_interrupted_or_fast_rotation_does_not_latch_lift():
    feet = FootPlacement(JOINTS)
    blocked = POSE.copy()
    blocked[0] = .12
    for _ in range(10):
        assert feet.walk(POSE, .30, FORWARD, blocked, POSE, LEVEL, np.array([3., 0., 0.])) is POSE
    for _ in range(2):
        feet.walk(POSE, .30, FORWARD, blocked, POSE, LEVEL, STILL)
    assert feet.lift > 0.
    assert feet.walk(POSE, .30, (0., 0., 0.), blocked, POSE, LEVEL, STILL) is POSE
    assert not feet.lift and not feet.swing


def test_tuck_requires_both_arms_forward_and_a_late_torso():
    feet = FootPlacement(JOINTS)
    q = POSE.copy()
    q[5], q[11] = -2.1, 2.1
    for t, pitch in ((.8, 84), (2., 65), (3.8, 84)):
        assert feet.recover(POSE, t, q, gravity(pitch)) is POSE
    assert feet.transfer is None
    for t in np.arange(1.7, 2.6, .02):
        assert feet.recover(POSE, t, np.minimum(q, 0.), gravity(84)) is POSE
    assert feet.transfer is None
    for t in np.arange(1.7, 2.6, .02):
        feet.recover(POSE, t, q, gravity(84))
    start = feet.transfer
    assert start is not None
    first = feet.recover(POSE, start + .30, q, gravity(84))
    second = feet.recover(POSE, start + .90, q, gravity(80))
    assert first[3] == first[9] < 0 and first[4] == first[10] > 0
    np.testing.assert_allclose(first, -second)
    assert feet.recover(POSE, start + 1.3, q, gravity(84)) is POSE
    assert feet.recover(POSE, 6.6, q, gravity(0)) is POSE
    assert not POSE.any()


def test_stalled_tuck_only_blocks_extension_at_the_arm_handoff():
    assert not stalled_tuck(4.08, np.radians(79))
    assert not stalled_tuck(4.10, np.radians(55))
    assert not stalled_tuck(4.12, np.radians(66))
    assert stalled_tuck(4.10, np.radians(67))
    assert stalled_tuck(4.38, np.radians(69))
    assert not stalled_tuck(4.40, np.radians(79))


@pytest.mark.parametrize("pitch", [67, 79, 83])
def test_stalled_pull_in_hands_the_measured_pose_to_all_fours_without_steering(pitch):
    ctl = Controller.__new__(Controller)
    ctl.state, ctl.task = "fours_up", "recovery"
    ctl.command = np.array([.12, 0., .2])
    ctl.dt, ctl.time, ctl.down_for, ctl.timer = .02, 0., 0., 0.
    ctl.th = dict(standing_up=.93, standing_height=.15, fours_height=.08,
                  fours_pitch=(-.6, 1.9), fours_roll=.6)
    ctl.log = []
    ctl.measure = lambda *_: dict(up=.1, height=.12, still=True, roll=0., pitch=np.radians(pitch))
    task = SimpleNamespace(ref_t=4.16, observation=lambda *_: None, apply_action=lambda _: POSE + .5)
    task.advance = lambda **_: setattr(task, "ref_t", task.ref_t + ctl.dt)
    ctl.tasks = {"recovery": task, "knuckle_walk": SimpleNamespace(action_for_targets=lambda x: x)}
    ctl.policies = {"recovery": SimpleNamespace(act=lambda _: None)}
    q = POSE + .15
    target = ctl.step(STILL, gravity(pitch), q, POSE)
    assert ctl.state == "fours" and not ctl.command.any()
    assert not ctl.current.command.any()
    np.testing.assert_array_equal(target, q)
    assert target is not q


def test_return_limit_is_temporary_and_never_weakens_a_stricter_limit():
    policy = RecoveryLimit()
    standby = SimpleNamespace(amps=1.7)
    policy.returning_to_fours()
    for _ in range(150):
        cap, enabled = policy.select("fours", LEVEL, 7.3, standby, True)
        assert enabled and cap.amps <= 1.7
    assert policy.select("fours", LEVEL, 7.3, standby, False) == (standby, False)
    assert policy.budget_a == 0.
    policy.returning_to_fours()
    cap, enabled = policy.select("fours", LEVEL, 7.3, standby, False)
    assert enabled and cap.amps == pytest.approx(1.9)
    assert policy.select("stand", LEVEL, 7.3, standby, False) == (standby, False)
    assert not policy.settle_steps


def test_blocked_hip_relief_only_after_an_assisted_rise_and_while_quiet():
    feet = FootPlacement(JOINTS)
    desired = POSE.copy()
    desired[1] = -.12
    for _ in range(5):
        assert feet.settle(desired, POSE, POSE, STILL, busy=False) is desired
    feet.transfer = 2.12
    feet.handover("fours_up", "stand")
    for _ in range(3):
        assert feet.settle(desired, POSE, POSE, STILL, busy=False) is desired
    relieved = feet.settle(desired, POSE, POSE, STILL, busy=False)
    assert relieved[1] == pytest.approx(-.068) and desired[1] == -.12
    np.testing.assert_array_equal(relieved[2:], desired[2:])
    for busy, gyro, dq in ((True, STILL, POSE), (False, np.array([.6, 0., 0.]), POSE),
                           (False, STILL, POSE + .3)):
        for _ in range(4):
            feet.settle(desired, POSE, POSE, STILL, busy=False)
        assert feet.settle(desired, POSE, dq, gyro, busy=busy) is desired
        assert not any(feet.stuck)
    feet.handover("walk", "walk")
    assert not feet.planted and feet.transfer is None
