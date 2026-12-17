"""Numerical and fitted-loop tests for the optional Stand balance filter."""
import numpy as np
import pytest

from mico.env import ACT_JOINTS, MicoWalkEnv, robot_like, task_config
from mico.hardware_control import robot, studio_control
from mico.stand_filter import SplitStandPose


N = len(ACT_JOINTS)
ZERO = np.zeros(3)
STILL = dict(gyro=ZERO, gravity=np.array([0., 0., -1.]))
ANKLE = ACT_JOINTS.index("left_ankle")
ROLL = ACT_JOINTS.index("right_hip_roll")


def pose(pitch, roll):
    joints = [dict(name=name, lo=-2.5, hi=2.5) for name in ACT_JOINTS]
    control = SplitStandPose(joints, range(N), pitch=pitch, roll=roll)
    control.enable(True)
    return control


def write(control, previous, desired, **sensors):
    goal = control.apply("stand", previous, desired, **sensors)
    kwargs = dict(policy_state="stand", walk_command=ZERO)
    normal = robot.limit_targets(previous, goal, **kwargs)
    return control.limit_targets(previous, goal, **kwargs), normal


@pytest.mark.parametrize("fraction", [0., .5, 1.])
def test_feedback_step_hold_and_removal_do_not_double_count(fraction):
    control = pose(fraction, 0.)
    control.levels = (1., 0., 0., 0., 0., 0.)
    previous = desired = np.zeros(N)
    for _ in range(20):
        previous, _ = write(control, previous, desired, **STILL)
    expected_slow = 0.
    for error in [.02] * 10 + [-.015] * 4 + [0.] * 8:
        gravity = np.array([.01, error, -np.sqrt(1 - .01**2 - error**2)])
        previous, normal = write(control, previous, desired, gyro=ZERO, gravity=gravity)
        expected_slow += robot.WALK_LEG_BLEND * (error - expected_slow)
        assert previous[ANKLE] == pytest.approx((1 - fraction) * expected_slow + fraction * error)
        unaffected = np.setdiff1d(np.arange(N), control.indices)
        np.testing.assert_array_equal(previous[unaffected], normal[unaffected])


def test_normal_movement_and_crouch_are_still_filtered():
    control = pose(1., 1.)
    control.CROUCH = .30
    control.levels = (0., 1., 0., .7, 0., 0.)
    previous = np.zeros(N)
    for i in range(60):
        previous, normal = write(control, previous, np.full(N, .04 * np.sin(.1*i)), **STILL)
        np.testing.assert_array_equal(previous, normal)


def test_slew_limit_catch_and_handoff():
    control = pose(1., 1.)
    control.levels = (0., 1., 0., 0., 0., 0.)
    previous = desired = np.zeros(N)
    for _ in range(20):
        previous, _ = write(control, previous, desired, **STILL)
    for tilt in [.10, -.10]:
        target, _ = write(control, previous, desired, gyro=ZERO, gravity=np.array([tilt, 0., -.995]))
        assert abs(target[ROLL] - previous[ROLL]) == pytest.approx(robot.WALK_LEG_MAX_STEP)
        previous = target
    catch, normal = write(control, previous, desired, gyro=np.array([1.5, 0., 0.]), gravity=STILL["gravity"])
    assert control.recovery[0]
    np.testing.assert_array_equal(catch, normal)
    assert not control.last_balance.any()
    control.enable(False)
    walk = dict(walk_command=np.array([.12, 0., 0.]), policy_state="walk")
    np.testing.assert_array_equal(control.limit_targets(catch, desired, **walk),
                                  robot.limit_targets(catch, desired, **walk))


def test_joint_limit_and_reentry_after_steering():
    control = pose(1., 0.)
    control.levels = (1., 0., 0., 0., 0., 0.)
    desired = np.zeros(N)
    desired[ANKLE] = 2.49
    previous = desired.copy()
    for _ in range(20):
        previous, _ = write(control, previous, desired, **STILL)
    lean = dict(gyro=ZERO, gravity=np.array([0., .04, -.9992]))
    previous, _ = write(control, previous, desired, **lean)
    assert previous[ANKLE] == pytest.approx(2.5)
    # The first acceleration step can still report Stand.
    goal = control.apply("stand", previous, desired, **lean)
    moving = dict(policy_state="stand", walk_command=np.array([.01, 0., 0.]))
    target = control.limit_targets(previous, goal, **moving)
    np.testing.assert_array_equal(target, robot.limit_targets(previous, goal, **moving))
    assert not control.last_balance.any()
    target, normal = write(control, target, desired, **STILL)
    np.testing.assert_array_equal(target, normal)


@pytest.mark.parametrize("pitch,roll", [(-.1, 0.), (0., 1.1), (np.nan, 0.)])
def test_invalid_fraction(pitch, roll):
    with pytest.raises(ValueError):
        pose(pitch, roll)


@pytest.mark.parametrize("direct", [(), (1., 0.), (0., 1.)])
@pytest.mark.parametrize("balance", [(), (1., .08, .06)])
def test_fitted_stand_uses_the_selected_filter(direct, balance):
    cfg = task_config("walk", **robot_like(), stand_balance_direct=direct, stand_balance=balance,
                      init_states=(("walk_ready", 1.),), randomize=False, push_velocity=0.)
    env = MicoWalkEnv(config=cfg)
    try:
        env.reset(seed=0)
        ctrl = env.body_control
        p = ctrl.stand_pose
        assert isinstance(p, studio_control.StandPose)
        assert isinstance(p, SplitStandPose) == bool(direct)
        p.levels = (1., 0., 0., 0., 0., 0.)
        base = ctrl.previous.copy()

        def update(gravity):
            return ctrl.apply(base, ZERO, np.array(gravity), 7.4, applied_state="stand", state="stand",
                              walk_command=ZERO, run_stopping=False)

        for _ in range(20):
            update([0., 0., -1.])
        target = update([.01, .02, -np.sqrt(1 - .0005)])
        pitch, roll = direct or (0., 0.)
        assert target[ANKLE] - base[ANKLE] == pytest.approx(.02 * (pitch or robot.WALK_LEG_BLEND))
        assert target[ROLL] - base[ROLL] == pytest.approx(-.012 * (roll or robot.WALK_LEG_BLEND))
    finally:
        env.close()
