"""The hardware target filter damps jitter and still follows sustained motion."""
import numpy as np
import pytest

from harambot_runtime.controller import POLICY_OF
from harambot_runtime.robot import (
    CHEST_BEAT_MAX_STEP, MAX_STEP, N_ARM, N_LEG, PERIOD, PoseHandoff, RapidReversals, TargetSmoothing, limit_targets,
)


def run(desired, *, measured=None, **options):
    out = [desired[0].copy()]
    if measured is None:
        measured = desired[np.maximum(np.arange(len(desired)) - 1, 0)]
    commands, feedback = RapidReversals(out[0]), RapidReversals(measured[0])
    for row, actual in zip(desired[1:], measured[1:], strict=True):
        rapid = commands.update(row) & feedback.update(actual) if options.get("policy_state") else None
        out.append(limit_targets(out[-1], row, **options, reversals=rapid))
    return np.array(out)


def test_chest_beat_uses_stronger_leg_damping():
    n = N_LEG + N_ARM + 3
    flip = np.radians(4.5) * (-1.0) ** np.arange(200)
    desired = np.tile(flip[:, None], (1, n))
    plain, smooth = run(desired), run(desired, policy_state="chest_beat")
    assert np.allclose(plain, desired)  # 4.5 deg a step is under MAX_STEP: nothing stopped it before
    ripple = np.degrees(np.ptp(smooth[100:, :N_LEG], axis=0)) / 2
    assert np.all(ripple < 1.0)  # +-4.5 deg in, under +-1 deg out
    assert np.all(ripple < np.degrees(np.ptp(smooth[100:, N_LEG:], axis=0)).min() / 2)


def test_a_slow_leg_move_still_arrives():
    n = N_LEG + N_ARM + 3
    ramp = np.minimum(np.arange(150) * 0.02 * 0.5, 0.4)  # 0.4 rad at 0.5 rad/s
    desired = np.tile(ramp[:, None], (1, n))
    smooth = run(desired, policy_state="chest_beat")
    assert np.all(np.abs(np.diff(smooth[:, :N_LEG], axis=0)) <= CHEST_BEAT_MAX_STEP + 1e-12)
    assert np.all(np.abs(smooth[:, :N_LEG] - desired[:, :N_LEG]) < np.radians(2.0))  # lags by about 60 ms
    assert np.allclose(smooth[-1], desired[-1], atol=1e-3)


def test_chest_beat_handoffs_start_at_the_transmitted_pose_and_settle():
    pose = np.zeros(N_LEG + N_ARM + 3)
    ready = pose.copy()
    ready[N_LEG:] = np.radians(19.0)
    handoff = PoseHandoff()
    for state, desired in (("stand", pose.copy()), ("chest_beat", ready), ("stand", np.zeros_like(ready))):
        steps = [pose]
        for _ in range(75):
            target, upper_step = handoff.apply(state, pose, desired)
            pose = limit_targets(pose, target, policy_state=state, upper_step=upper_step)
            steps.append(pose)
        np.testing.assert_array_equal(steps[0], steps[1])
        assert np.degrees(np.abs(np.diff(steps, axis=0))).max() < 3.0
        np.testing.assert_allclose(pose, desired, atol=1e-6)


def test_pose_handoff_keeps_the_balance_leg_targets():
    pose = np.zeros(N_LEG + N_ARM + 3)
    desired = np.linspace(-0.2, 0.2, pose.size)
    handoff = PoseHandoff()
    handoff.apply("stand", pose, pose)
    target, upper_step = handoff.apply("chest_beat", pose, desired)
    limited = limit_targets(pose, target, policy_state="chest_beat", upper_step=upper_step)
    expected = limit_targets(pose, desired, policy_state="chest_beat")
    np.testing.assert_array_equal(limited[:N_LEG], expected[:N_LEG])
    np.testing.assert_array_equal(limited[N_LEG:], pose[N_LEG:])


@pytest.mark.parametrize(("start", "state"), [
    ("stand", "fours"), ("stand", "pushup_down"), ("stand", "sitting_down"),
    ("sitting", "standing_up"), ("sitting_down", "standing_up"), (None, "fours"),
])
def test_pose_approach_caps_the_first_step_then_restores_the_policy_rate(start, state):
    pose = np.zeros(N_LEG + N_ARM + 3)
    desired = np.full_like(pose, 2.0)
    handoff = PoseHandoff()
    if start is not None:
        handoff.apply(start, pose, pose)
    step_limits = np.r_[np.radians([5.0, 7.5, 10.0, 12.5, 15.0]), MAX_STEP, MAX_STEP]
    for expected in step_limits:
        target, upper_step = handoff.apply(state, pose, desired)
        next_pose = limit_targets(pose, target, policy_state=state, upper_step=upper_step,
                                  body_step=handoff.body_step)
        np.testing.assert_allclose(next_pose - pose, expected)
        pose = next_pose


def test_pushup_return_to_all_fours_uses_the_regular_step_limit():
    pose = np.zeros(N_LEG + N_ARM + 3)
    handoff = PoseHandoff()
    handoff.apply("pushup", pose, pose)
    handoff.apply("fours", pose, pose)
    assert handoff.body_step == MAX_STEP


def test_flipping_arm_and_neck_targets_are_smoothed_and_a_move_still_arrives():
    n = N_LEG + N_ARM + 3
    flip = np.radians(1.5) * (-1.0) ** np.arange(200)
    desired = np.tile(flip[:, None], (1, n))
    smooth = run(desired, policy_state="dance")
    assert np.all(np.degrees(np.ptp(smooth[100:, :N_LEG], axis=0)) / 2 < 0.5)
    assert np.all(np.degrees(np.ptp(smooth[100:, N_LEG:], axis=0)) / 2 < 0.5)  # +-1.5 deg in, under +-0.5 out
    ramp = np.minimum(np.arange(150) * 0.02 * 3.0, 1.2)  # an arm swing: 1.2 rad at 3 rad/s
    moved = run(np.tile(ramp[:, None], (1, n)), policy_state="dance")
    assert np.all(np.abs(moved[:, N_LEG:] - ramp[:, None]) < np.radians(7.0))  # lags by about 30 ms
    assert np.allclose(moved[-1], 1.2, atol=1e-3)


@pytest.mark.parametrize(("state", "command"), [
    *((state, None) for state in POLICY_OF),
    ("stand", np.zeros(3)), ("walk", np.array([-.1, 0., 0.])),
    ("walk", np.array([0., .08, 0.])), ("walk", np.array([0., -.08, 0.])),
])
def test_each_policy_smooths_legs_arms_and_neck(state, command):
    n = N_LEG + N_ARM + 3
    desired = np.tile((.02 * (-1.) ** np.arange(60))[:, None], (1, n))
    output = run(desired, policy_state=state, walk_command=command)
    assert np.all(np.ptp(output[30:], axis=0) < np.ptp(desired[30:], axis=0))


def test_a_single_roll_direction_change_does_not_delay_leg_targets():
    n = N_LEG + N_ARM + 3
    steps = np.array([0., .04, .08, .04, .0, -.05, -.10])
    desired = np.tile(steps[:, None], (1, n))
    output = run(desired, policy_state="reverse_somersault")
    np.testing.assert_array_equal(output[:, :N_LEG], desired[:, :N_LEG])


def test_target_reversals_with_steady_feedback_do_not_delay_roll_legs():
    n = N_LEG + N_ARM + 3
    desired = np.tile((.02 * (-1.) ** np.arange(60))[:, None], (1, n))
    output = run(desired, measured=np.zeros_like(desired), policy_state="reverse_somersault")
    np.testing.assert_array_equal(output[:, :N_LEG], desired[:, :N_LEG])


def test_roll_only_applies_extra_damping_to_fast_reversals_while_upright_and_slow():
    n = N_LEG + N_ARM + 3
    pose = np.zeros(n)
    smoothing = TargetSmoothing(pose, pose)
    gravity = np.array([0., 0., -1.])
    for frame in range(16):
        angles = np.full(n, .03 * (-1.) ** frame)
        assert smoothing.update(angles, angles, np.array([1., 0., 0.]), gravity,
                                state="somersault", run_stopping=False, elapsed=frame * PERIOD) is None
    quiet_mask = smoothing.update(-angles, -angles, np.zeros(3), gravity,
                                  state="somersault", run_stopping=False, elapsed=16 * PERIOD)
    assert quiet_mask.all()


def test_run_to_stand_retains_strict_leg_damping_through_the_handoff():
    n = N_LEG + N_ARM + 3
    pose = np.zeros(n)
    smoothing = TargetSmoothing(pose, pose)
    gravity = np.array([0., 0., -1.])
    for frame in range(120):
        angles = np.full(n, .01 * (-1.) ** frame)
        state = "run" if frame < 20 else "walk" if frame < 40 else "stand"
        mask = smoothing.update(angles, angles, np.zeros(3), gravity, state=state,
                                run_stopping=state == "walk", elapsed=frame * PERIOD)
        if 10 <= frame < 95:
            assert not mask[:N_LEG].any()
        if frame > 105:
            assert mask[:N_LEG].all()


def test_walk_uses_the_stricter_reversal_threshold_for_the_neck():
    n = N_LEG + N_ARM + 3
    pose = np.zeros(n)
    smoothing = TargetSmoothing(pose, pose)
    gravity = np.array([0., 0., -1.])
    oscillation = np.r_[np.full(N_LEG, .01), np.full(N_ARM + 3, .004)]
    for frame in range(16):
        angles = oscillation * (-1.) ** frame
        mask = smoothing.update(angles, angles, np.zeros(3), gravity, state="walk",
                                run_stopping=False, elapsed=frame * PERIOD)
    assert mask[:N_LEG].all()
    assert not mask[N_LEG + N_ARM:].any()
