"""Regression cases for a forward nod while the arms are raised in Stand."""
import math

import numpy as np
import pytest

from mico.env import ACT_JOINTS
from mico.hardware_control import studio_control

UP = (0., 0., -1.)


def standing():
    joints = [dict(name=name, lo=-3., hi=3.) for name in ACT_JOINTS]
    pose = studio_control.StandPose(joints, range(len(joints)))
    pose.enable(True)
    pose.levels = (.68, .34, 0., 1., .68, .88)
    q = np.zeros(len(joints))
    for _ in range(20):
        pose.apply("stand", q, q, gravity=UP, gyro=(0., 0., 0.))
    return pose, q


def sample(pose, q, rate, lean=0., lateral=0., roll=0.):
    gravity = (roll, -lean, -math.sqrt(1 - lean**2 - roll**2))
    pose.observed(q, np.zeros_like(q))
    return pose.apply("stand", q, np.zeros_like(q), gravity=gravity, gyro=(rate, lateral, 0.))


@pytest.mark.parametrize("direction", [-1, 1])
def test_nod_does_not_launch_a_step_on_the_first_rate_spike(direction):
    pose, q = standing()
    # Dec 16, 49.235 s. Forward rotation at 1.4 degrees of pitch, with weak lateral motion.
    for rate in [-.32, -.393, -.525, -.303, -.301, .01, .113, -.131, .121, .631, .627, 1.012]:
        sample(pose, q, direction * rate, direction * .025, -.025, -.011)
    assert pose.recovery is None
    sample(pose, q, .8 * direction, .045 * direction, .025)
    assert pose.recovery and pose.recovery[0] and pose.recovery[1] * direction > 0.


def test_rocking_reduces_ankle_prediction_and_restores_it_when_quiet():
    pose, q = standing()
    ankle = ACT_JOINTS.index("left_ankle")
    hip = ACT_JOINTS.index("left_hip_pitch")
    first = sample(pose, q, .45)
    for k in range(1, 26):
        current = sample(pose, q, .45 * math.cos(2 * math.pi * 4 * k * .02))
    assert 0 < abs(current[ankle]) < abs(first[ankle])
    assert current[hip] == pytest.approx(first[hip])
    assert pose.recovery is None
    for _ in range(50):
        sample(pose, q, 0.)
    assert sample(pose, q, .45)[ankle] == pytest.approx(first[ankle])
    pose.enable(False)
    assert not pose.head_ticks and not pose.pitch_damping and pose.swing_side is None


@pytest.mark.parametrize("side, sign", [("left", 1), ("right", -1)])
def test_nearly_straight_catch_swings_the_shorter_leg_and_keeps_it(side, sign):
    pose, q = standing()
    q[ACT_JOINTS.index(side + "_hip_pitch")] = .55 * sign
    q[ACT_JOINTS.index(side + "_knee")] = 1.1 * sign
    q[ACT_JOINTS.index(side + "_ankle")] = -.55 * sign
    out = sample(pose, q, 1.1, .09, -.02 * sign)
    assert pose.recovery[0] and pose.swing_side == sign
    assert abs(out[ACT_JOINTS.index(side + "_knee")]) > .12
    sample(pose, np.zeros_like(q), 1.2, .11, -.9 * sign)
    assert pose.swing_side == sign
    pose.enable(False)
    assert pose.recovery is None and pose.legs_seen is None and pose.swing_side is None


@pytest.mark.parametrize("sign", [-1, 1])
def test_equal_reach_uses_recent_lateral_motion_and_preserves_a_side_catch(sign):
    pose, q = standing()
    for _ in range(4):
        sample(pose, q, 0., lateral=.22 * sign)
    sample(pose, q, 1.8, .01, -.02 * sign)
    assert pose.recovery[0] and pose.swing_side == sign
    pose, q = standing()
    sample(pose, q, .05, lateral=1.6 * sign)
    assert pose.recovery[0] and pose.recovery[2] * sign > 0 and pose.swing_side is None
