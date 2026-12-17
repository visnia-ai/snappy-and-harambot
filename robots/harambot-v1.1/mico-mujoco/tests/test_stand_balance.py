"""Stand must recover in place during each disturbance, even if the last hold looks fine."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mico.env import ACT_JOINTS
from mico.stand_balance import STAND, StandTrial, stand_seconds
from mico.terrain import LABELS
from scripts.eval_stability import DELAYS, ROOT, scenarios, trial


def test_stand_matrix_includes_motion_alone_and_with_pushes():
    from scripts.eval_hardware_policies import CASES

    suite = list(scenarios())
    for task in STAND:
        assert CASES[task].seconds == 1 + stand_seconds(task)
        for surface in LABELS:
            for delay in DELAYS:
                pushes = [p for t, f, d, _, p in suite if (t, f, d) == (task, surface, delay)]
                assert len(pushes) == 6
                assert set(pushes) == ({.1} if task == "stand_push" else {0., .1, -.1})


def world():
    n = len(ACT_JOINTS)
    pushes = []
    return SimpleNamespace(dt=.02, ctrl_lo=np.full(n, -3.), ctrl_hi=np.full(n, 3.),
                           push=pushes.append, pushes=pushes,
                           act_qpos=np.arange(n) + 7, act_qvel=np.arange(n) + 6,
                           data=SimpleNamespace(qpos=np.zeros(7 + n), qvel=np.zeros(6 + n)),
                           _base_rotation=lambda: np.eye(3))


def test_four_distinct_impulses_follow_heading_and_do_not_persist():
    env = world()
    env._base_rotation = lambda: np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    test = StandTrial("stand_push", env, .1)
    for tick, delta in zip((0, 100, 200, 300), ((.1, 0), (-.1, 0), (0, .1), (0, -.1))):
        test.drive(env, tick)
        test.drive(env, tick + 1)
        assert len(env.pushes) == 1
        np.testing.assert_allclose(env.pushes.pop(), delta, atol=1e-12)
        np.testing.assert_array_equal(env.data.qvel, 0.)


WARMUP = 75


def replay(task, disturb=lambda env, tick: None):
    env = world()
    test = StandTrial(task, env, .1)
    neutral = np.zeros(len(ACT_JOINTS))
    target = neutral
    for tick in range(-WARMUP, test.length):
        test.drive(env, tick)
        target = test.pose.apply("stand", target, neutral)
        env.data.qpos[env.act_qpos] = target
        env.data.qpos[:3] = [0., 0., .17]
        env.data.qvel[:] = 0.
        disturb(env, tick)
        test.record(env, "stand", [True, True])
    return test


@pytest.mark.parametrize("task", STAND)
def test_balanced_replay_and_interrupted_tail(task):
    test = replay(task)
    result = test.score(WARMUP)
    assert result["executed"] and result["recovered"]
    test.samples.pop()
    assert not test.score(WARMUP)["recovered"]


@pytest.mark.parametrize("task,joint", [
    ("stand_arms", "left_shoulder_roll"), ("stand_arms", "right_shoulder_roll"),
    ("stand_swing", "left_shoulder_pitch"), ("stand_swing", "right_shoulder_pitch"),
    ("stand_head", "neck_pitch"), ("stand_head", "neck_yaw"),
    ("stand_combined", "neck_yaw"), ("stand_combined", "right_shoulder_roll"),
])
def test_request_alone_cannot_pass_if_a_joint_does_not_move(task, joint):
    def blocked(env, tick):
        env.data.qpos[env.act_qpos[ACT_JOINTS.index(joint)]] = 0.

    result = replay(task, blocked).score(WARMUP)
    assert result["recovered"] and not result["executed"]


def test_held_pose_must_rebalance_before_release():
    def drift(env, tick):
        if 110 <= tick < 150:
            env.data.qpos[0] = .04

    report = replay("stand_combined", drift).score(WARMUP)
    assert report["executed"] and not report["recovered"]
    assert report["phases"]["left_down"]["missed"] == ["drift"]
    assert report["phases"]["release"]["recovered"]


def test_push_must_recover_within_one_second_and_stay_quiet():
    def delayed(env, tick):
        if tick == 50:
            env.data.qvel[3] = .7

    report = replay("stand_push", delayed).score(WARMUP)
    assert not report["recovered"]
    assert report["phases"]["forward"]["recovery_s"] == 1.02


def test_stuck_release_and_short_loss_of_support_fail_separately():
    def stuck(env, tick):
        if tick >= 450:
            env.data.qpos[env.act_qpos[ACT_JOINTS.index("right_shoulder_roll")]] = -1.

    report = replay("stand_arms", stuck).score(WARMUP)
    assert not report["executed"] and report["recovered"]
    assert not report["phases"]["release"]["pose_ok"]
    test = replay("stand_push")
    i = WARMUP + 80
    xyz, up, angles, stand, _, *speeds = test.samples[i]
    test.samples[i] = xyz, up, angles, stand, False, *speeds
    report = test.score(WARMUP)
    assert report["executed"] and not report["recovered"]
    assert report["phases"]["forward"]["missed"] == ["feet"]


def test_pose_feedback_is_mirrored_bounded_and_only_active_during_manual_stand():
    pose = StandTrial("stand_arms", world(), 0.).pose
    neutral = np.zeros(len(ACT_JOINTS))
    still = dict(gyro=(0., 0., 0.), gravity=(0., 0., -1.))
    lean = dict(gyro=(.8, -.8, 0.), gravity=(-.12, -.15, -.98))
    assert pose.apply("stand", neutral, neutral, **still) is neutral
    pose.levels = (1., *pose.NEUTRAL[1:])
    target = neutral
    for _ in range(10):
        target = pose.apply("stand", target, neutral, **still)
    legs = [ACT_JOINTS.index(f"{side}_{joint}") for side in ("left", "right")
            for joint in ("hip_roll", "hip_pitch", "ankle")]
    adjusted = pose.apply("stand", target, neutral, **lean)
    np.testing.assert_allclose(adjusted[legs], [.08, .06, -.08, .08, -.06, .08])
    np.testing.assert_array_equal(neutral, 0.)
    np.testing.assert_array_equal(pose.apply("walk", adjusted, neutral, **lean)[legs], 0.)
    pose.enable(False)
    for _ in range(15):
        adjusted = pose.apply("stand", adjusted, neutral, **lean)
        np.testing.assert_array_equal(adjusted[legs], 0.)
    assert pose.reference is None and not pose.limited
    assert pose.apply("stand", adjusted, neutral, **lean) is neutral


def test_neutral_release_damps_remaining_motion_then_relinquishes_the_legs():
    pose = StandTrial("stand_head", world(), 0.).pose
    neutral = np.zeros(len(ACT_JOINTS))
    target = neutral
    pose.levels = (0., 0., 1., *pose.NEUTRAL[3:])
    for _ in range(10):
        target = pose.apply("stand", target, neutral, gyro=(0., 0., 0.), gravity=(0., -.02, -1.))
    pose.levels = pose.NEUTRAL
    ankle = ACT_JOINTS.index("left_ankle")
    corrections = []
    for _ in range(70):
        target = pose.apply("stand", target, neutral, gyro=(.2, 0., 0.), gravity=(0., -.02, -1.))
        corrections.append(target[ankle])
    assert corrections[0] < corrections[10] < corrections[20] < 0.
    assert target is neutral and pose.reference is None


def test_head_turn_after_idle_crouch_starts_from_settled_tilt():
    # The phone log of 2026-12-15 18:40 started 4.85 degrees back, then
    # settled 1.93 degrees forward before the first yaw request.
    pose = StandTrial("stand_head", world(), 0.).pose
    pose.CROUCH = .30
    neutral = np.zeros(len(ACT_JOINTS))
    ankle = ACT_JOINTS.index("left_ankle")

    def tick(previous, pitch):
        angle = np.radians(pitch)
        gravity = (0., -np.sin(angle), -np.cos(angle))
        return pose.apply("stand", previous, neutral, gravity=gravity, gyro=(0., 0., 0.))

    target = tick(neutral, -4.85)
    for _ in range(100):
        target = tick(target, 1.93)
    assert pose.crouch == .30 and pose.balance_weight == 0.
    initial = target[ankle]
    pose.levels = (0., 0., .85, 0., 0., 0.)
    for _ in range(6):
        target = tick(target, 1.93)
        assert abs(target[ankle] - initial) < np.radians(.5)
    for _ in range(100):
        target = tick(target, 1.93)
    assert abs(pose.reference[1]) < .001


@pytest.mark.parametrize("axis", [0, 1, 2, 3, 4, 5])
def test_manual_stand_ramps_both_directions_and_clears_on_handoff(axis):
    pose = StandTrial("stand_combined", world(), 0.).pose
    neutral = np.zeros(len(ACT_JOINTS))
    i, extent, step, *_ = pose.axes[axis]
    target = neutral
    samples = [0.]
    for level, ticks in [(1., 10), (-1. if axis >= 2 else .1, 55), (0., 55)]:
        levels = list(pose.NEUTRAL)
        levels[axis] = level
        pose.levels = tuple(levels)
        for _ in range(ticks):
            target = pose.apply("stand", target, neutral)
            samples.append(target[i])
        if ticks == 55:
            assert target[i] == pytest.approx(level * extent)
    velocity = np.diff(samples, prepend=0.)
    assert max(abs(velocity)) == pytest.approx(step)
    assert max(abs(np.diff(velocity))) <= step / pose.GESTURE_RAMP + 1e-10
    assert not pose.limited and not pose.pose_steps
    pose.levels = (0., 0., 1., 0., 0., 0.)
    target = pose.apply("stand", target, neutral)
    pose.enable(False)
    assert not pose.pose_steps
    np.testing.assert_allclose(pose.apply("walk", target, neutral), neutral)


def test_stand_assists_a_large_lean_without_a_gesture_and_resets_on_disable():
    pose = StandTrial("stand_push", world(), .1).pose
    neutral = np.zeros(len(ACT_JOINTS))

    def tipped(lean):
        return pose.apply("stand", neutral, neutral, gyro=(0., 0., 0.),
                          gravity=(0., -lean, -np.sqrt(1 - lean**2)))

    assert tipped(.05) is neutral
    left, right = (ACT_JOINTS.index(f"{side}_ankle") for side in ("left", "right"))
    small, large = tipped(.08), tipped(.16)
    assert -.08 <= large[left] < small[left] < 0.
    assert large[right] == -large[left]
    pose.enable(False)
    assert tipped(.16) is neutral
    assert pose.reference is None and not pose.balance_weight


def test_stand_damps_a_developing_tip_before_the_static_threshold():
    pose = StandTrial("stand_push", world(), .1).pose
    neutral = np.zeros(len(ACT_JOINTS))
    gravity = (.04, 0., -np.sqrt(1 - .04**2))
    assert pose.apply("stand", neutral, neutral, gyro=(0., 0., 0.), gravity=gravity) is neutral
    target = pose.apply("stand", neutral, neutral, gyro=(0., .5, 0.), gravity=gravity)
    for side in ("left", "right"):
        assert -.08 <= target[ACT_JOINTS.index(f"{side}_hip_roll")] < 0.


def raised_arms():
    pose = StandTrial("stand_arms", world(), 0.).pose
    pose.levels = (1., 1., 0., 0., 0., 0.)
    neutral = np.zeros(len(ACT_JOINTS))
    target = neutral

    def tick(roll, pitch=0., lean=0.):
        nonlocal target
        target = pose.apply("stand", target, neutral, gyro=(pitch, roll, 0.),
                            gravity=(lean, 0., -np.sqrt(1 - lean**2)))
        return target

    for _ in range(50):
        tick(0.)
    return pose, tick


def test_raised_arm_rocking_damps_hips_without_swinging_a_leg():
    # 16 December, 11:28:20 recording. Last 12 roll samples up to the catch.
    pose, tick = raised_arms()
    for rate in (.87, .42, -.20, -.80, -.92, -.41, .55, 1.01, 1.15, .50, -.79, -1.363):
        target = tick(rate, lean=-.025)
    assert pose.roll_damping and pose.recovery is None
    for side in ("left", "right"):
        assert target[ACT_JOINTS.index(f"{side}_hip_roll")] == pytest.approx(.03)
        assert target[ACT_JOINTS.index(f"{side}_knee")] == 0.
    # The same gyro peak must still produce a right-leg catch on a large lean.
    tick(-1.5, lean=-.11)
    assert pose.recovery[0] and pose.recovery[2] < 0.


@pytest.mark.parametrize("frequency", [5., 6.25, 7.5])
def test_rocking_during_release_does_not_brace_or_step_and_then_clears(frequency):
    pose, tick = raised_arms()
    for k in range(100):
        if k == 16:
            pose.levels = pose.NEUTRAL
        tick(min(2.2, k * .08) * np.sin(2 * np.pi * frequency * k * .02))
        assert pose.recovery is None
    assert not pose.limited and pose.roll_damping
    for _ in range(50):
        tick(0.)
    assert not pose.roll_damping and not pose.tip_rates
    tick(1.5)
    assert pose.recovery[0] and pose.recovery[2] > 0.


def test_rocking_does_not_mask_a_forward_push_and_history_cannot_cross_sessions():
    pose, tick = raised_arms()
    for rate in [-.5, -.8, -.5, 0., .5, .8, .5, 0.] * 2:
        tick(rate)
    tick(-1.5, pitch=1.2)
    assert pose.recovery == (True, 1., 0.)
    pose.enable(False)
    assert not pose.recovery and not pose.tip_rates and not pose.roll_damping


def test_sustained_roll_breaks_through_even_before_large_lean():
    pose, tick = raised_arms()
    for rate in [-.6, -.9, -.6, 0., .6, .9, .6, 0.] * 2:
        tick(rate)
    for _ in range(5):
        tick(-1.6)
        if pose.recovery:
            break
    assert pose.recovery[0] and pose.recovery[2] < 0.


@pytest.mark.parametrize("task,terrain,delay,seed,push", [
    *((task, "flat", 12, 14202, .10) for task in STAND),
    *((task, "flat", 12, 14207, .25) for task in STAND),  # Studio's standard push.
    ("stand_combined", "rough", 14, 14223, 0.),  # Lateral sway on release.
    ("stand_combined", "rough", 8, 582715, -.10),  # Delayed drift after two pushes.
])
def test_fitted_stand_recovers_in_place(task, terrain, delay, seed, push):
    manifest = ROOT / "runs/studio_policies.json"
    if not manifest.exists():
        pytest.skip("No local Studio policies")
    walk = manifest.parent / json.loads(manifest.read_text())["walk"]
    if not walk.exists():
        pytest.skip("No local Walk checkpoint")
    row = trial({"walk": str(walk)}, task, terrain, delay, seed, push)
    assert row["states"] == [(0., "stand")]
    assert row["passed"], row["balance"]
    assert list(row["balance"]["phases"]) == [p.name for p in STAND[task]]


@pytest.mark.parametrize("case,profile,seed,push", [
    ("stand_combined", "fitted", 62101, .10),
    ("stand_combined", "fitted", 62101, .25),
    ("stand_combined", "rough", 62102, .10),  # Both feet must stay planted after release.
    ("stand_push", "rough", 62100, .10),  # The unassisted controller leans too far on this slope.
])
def test_exported_policy_recovers_with_and_without_a_gesture(case, profile, seed, push):
    from scripts.eval_hardware_policies import ROBOT_ROOT, paired_trial

    bundle = "out_robot_walk_lift2m_sym"
    if not (ROBOT_ROOT / bundle / "robot.json").exists():
        pytest.skip("No exported phone bundle")
    pair = paired_trial((case, bundle, profile, seed, None, None), push=push)
    assert pair["candidate"]["passed"], pair["candidate"]
    phases = pair["candidate"]["detail"]["balance"]["phases"]
    baseline = pair["baseline"]["detail"]["balance"]["phases"]
    for name, phase in baseline.items():
        if "push_mps" in phase:
            assert phase["push_mps"] == phases[name]["push_mps"]
    if case == "stand_combined":
        assert phases["held_push"]["push_mps"] == ([push, 0.] if seed == 62101 else [0., 0.])
        assert phases["release"]["pose_ok"]
