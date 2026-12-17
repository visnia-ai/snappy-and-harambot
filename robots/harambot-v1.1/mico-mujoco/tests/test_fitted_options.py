"""TaskConfig options added with the stress tests: each must change what it names and nothing else."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mico import stand_catch
from mico.env import ACT_JOINTS, LEG_JOINTS, MicoWalkEnv, robot_like, task_config
from mico.mirror import mirror_action
from mico.skills import RUN_BRAKE_MIN_S, RUN_BRAKE_S, SkillController
from mico.stand_catch import StandCatch

N = len(ACT_JOINTS)
QUIET = dict(push_velocity=0., episode_seconds=1e9, randomize=False, init_joint_noise=0., init_base_velocity=0.,
             init_base_angvel=0., obs_noise=0.)


def fitted(**options):
    env = MicoWalkEnv(config=replace(task_config("walk", **QUIET, **robot_like()), **options))
    env.reset(seed=0)
    return env


def actor():
    return SimpleNamespace(act=lambda obs: np.zeros(N))


def written(env, state, desired):
    """One fitted-loop write of `desired` in `state`."""
    gyro, gravity = env.imu()
    return env.body_control.apply(desired, np.asarray(gyro), np.asarray(gravity), 7.4, applied_state=state,
                                  state=state, walk_command=np.zeros(3), run_stopping=False)


def test_run_filters_slow_their_joints_in_run_only():
    plain, slow = fitted(), fitted(run_yaw_filter=.05, run_roll_filter=.02, run_arm_filter=.06)
    try:
        blend = slow.body_control.blend["run"]
        filtered = [name.endswith(("hip_yaw", "hip_roll", "shoulder_pitch", "shoulder_roll", "elbow"))
                    for name in ACT_JOINTS]
        assert ((blend < 1.) == filtered).all()
        yaw, roll = ACT_JOINTS.index("left_hip_yaw"), ACT_JOINTS.index("left_hip_roll")
        assert blend[yaw] == pytest.approx(1 - np.exp(-.02 / .05))
        assert blend[roll] == pytest.approx(1 - np.exp(-.02 / .02))
        assert not plain.body_control.blend and "walk" not in slow.body_control.blend
        change = np.where(np.arange(N) % 2, .02, -.02)
        # Outside Run the option does nothing.
        step = plain.body_control.previous + change
        np.testing.assert_array_equal(written(plain, "stand", step), written(slow, "stand", step))
        before = plain.body_control.previous.copy()
        a, b = written(plain, "run", before + change), written(slow, "run", before + change)
        free = ~np.array(filtered)
        np.testing.assert_array_equal(a[free], b[free])
        assert (np.abs(a - before)[filtered] > 1e-4).all()
        assert (np.abs(b - before)[filtered] < np.abs(a - before)[filtered]).all()
    finally:
        plain.close()
        slow.close()


def test_state_filters_slow_the_named_joints_in_their_state_and_leave_a_catch_as_written():
    filters = (("kick", "right_ankle", .015), ("fours_up", "ankle", .02), ("fours_up", "knee", .02),
               ("stand", "hip_yaw", .03), ("walk", "neck_yaw", .04))
    change = np.where(np.arange(N) % 2, .02, -.02)
    ankle = ACT_JOINTS.index("right_ankle")
    yaw = [ACT_JOINTS.index("left_hip_yaw"), ACT_JOINTS.index("right_hip_yaw")]
    plain, slow = fitted(), fitted(walk_yaw_filter=.03, state_filters=filters)
    try:
        blend = slow.body_control.blend
        named = {state: {ACT_JOINTS[i] for i in np.flatnonzero(share < 1.)} for state, share in blend.items()}
        assert named == {"kick": {"right_ankle"}, "stand": {"left_hip_yaw", "right_hip_yaw"},
                         "fours_up": {"left_ankle", "right_ankle", "left_knee", "right_knee"},
                         "walk": {"left_hip_yaw", "right_hip_yaw", "neck_yaw"}}  # with the option for Walk's hip yaw
        assert blend["kick"][ankle] == pytest.approx(1 - np.exp(-.02 / .015))
        assert blend["walk"][ACT_JOINTS.index("neck_yaw")] == pytest.approx(1 - np.exp(-.02 / .04))
        assert blend["walk"][yaw[0]] == pytest.approx(1 - np.exp(-.02 / .03))
        before = plain.body_control.previous.copy()
        a, b = written(plain, "kick", before + change), written(slow, "kick", before + change)
        np.testing.assert_array_equal(np.delete(a, ankle), np.delete(b, ankle))
        assert abs(a[ankle] - before[ankle]) > 1e-4 and abs(b[ankle] - before[ankle]) < abs(a[ankle] - before[ankle])
    finally:
        plain.close()
        slow.close()
    plain, slow = fitted(), fitted(state_filters=filters)
    try:
        before = plain.body_control.previous.copy()
        for env in (plain, slow):  # a catch in progress: its targets are written as they were fitted
            env.body_control.stand_catch.update = lambda gyro, gravity, neutral: before + change
        caught = written(plain, "stand", before)
        np.testing.assert_array_equal(caught, written(slow, "stand", before))
        for env in (plain, slow):
            env.body_control.stand_catch.update = lambda gyro, gravity, neutral: None
        a, b = written(plain, "stand", caught - change), written(slow, "stand", caught - change)
        free = np.ones(N, bool)
        free[yaw] = False
        np.testing.assert_array_equal(a[free], b[free])
        assert (np.abs(a - caught)[yaw] > 1e-4).all()
        assert (np.abs(b - caught)[yaw] < np.abs(a - caught)[yaw]).all()
    finally:
        plain.close()
        slow.close()


def test_state_play_does_not_write_a_reversal_inside_its_band_and_trails_a_long_stroke_by_half_of_it():
    band = np.radians(4.)
    knee, hip = ACT_JOINTS.index("left_knee"), ACT_JOINTS.index("left_hip_pitch")
    plain, quiet = fitted(), fitted(state_play=(("run", "knee", band),))
    try:
        assert set(quiet.body_control.play) == {"run"}
        assert {ACT_JOINTS[i] for i in np.flatnonzero(quiet.body_control.play["run"])} == {"left_knee", "right_knee"}
        start = quiet.body_control.previous.copy()
        wanted = start.copy()
        for step in (.3, -.6, .6, -.6):  # reversals of 0.6 of the band about where it stands: never out of it
            wanted[[knee, hip]] += step * band
            a, b = written(plain, "run", wanted), written(quiet, "run", wanted)
            assert b[knee] == start[knee] and a[knee] != start[knee]
            assert b[hip] == a[hip]  # a joint without a band is written as before
        wanted[knee] = start[knee]
        for _ in range(60):  # a long stroke: behind the plain controller's by half the band
            wanted[knee] += .01
            a, b = written(plain, "run", wanted), written(quiet, "run", wanted)
        assert a[knee] - b[knee] == pytest.approx(band / 2, abs=2e-3)
        assert written(quiet, "walk", wanted)[knee] > b[knee]  # the band is Run's only
    finally:
        plain.close()
        quiet.close()


def test_state_hold_waits_out_a_short_reversal_and_writes_a_long_one_and_any_onward_move_in_full():
    band = np.radians(8.)
    knee = ACT_JOINTS.index("left_knee")
    plain, held = fitted(), fitted(state_hold=(("run", "knee", band),))
    try:
        assert {ACT_JOINTS[i] for i in np.flatnonzero(held.body_control.hold["run"])} == {"left_knee", "right_knee"}
        wanted = held.body_control.previous.copy()
        for _ in range(8):  # onward: written as the plain controller writes it, nothing trails
            wanted[knee] += .01
            a, top = written(plain, "run", wanted), written(held, "run", wanted)
            np.testing.assert_array_equal(top, a)
        for back in (.3, .6, .9):  # a reversal inside the band: the top is kept
            wanted[knee] = top[knee] - back * band
            a = written(plain, "run", wanted)
            assert written(held, "run", wanted)[knee] == top[knee] and a[knee] < top[knee]
        wanted[knee] = top[knee] + .01  # going on up from there is written at once
        higher = written(held, "run", wanted)
        assert higher[knee] > top[knee]
        wanted[knee] = higher[knee] - 1.1 * band  # a reversal past the band is taken, and then followed all the way
        assert written(held, "run", wanted)[knee] < higher[knee]
        for _ in range(40):
            down = written(held, "run", wanted)
        assert down[knee] == pytest.approx(wanted[knee], abs=1e-3)
        assert written(held, "walk", wanted - .5 * band)[knee] < down[knee]  # the hold is Run's only
    finally:
        plain.close()
        held.close()


def test_hold_upright_lets_every_reversal_through_while_the_torso_is_tipped():
    band = np.radians(8.)
    knee = ACT_JOINTS.index("left_knee")
    gated = fitted(state_hold=(("run", "knee", band),), hold_upright=(("run", .966),))
    try:
        assert gated.body_control.hold_upright == {"run": .966}
        tipped = np.array([0., -np.sin(np.radians(20.)), -np.cos(np.radians(20.))])
        for gravity, kept in ((np.array([0., 0., -1.]), True), (tipped, False)):
            wanted = gated.body_control.previous.copy()
            for _ in range(8):
                wanted[knee] += .01
                top = written(gated, "run", wanted)
            gated.imu = lambda: (np.zeros(3), gravity)
            wanted[knee] = top[knee] - .5 * band
            assert (written(gated, "run", wanted)[knee] == top[knee]) == kept
    finally:
        gated.close()


def test_stand_step_walks_the_way_a_lean_goes_over_and_stands_again():
    env = fitted(stand_step=(.13, .2, .1, .4, 2, .2))
    try:
        ctl = SkillController(env, {"walk": actor()})
        assert ctl.stand_step == (.13, .2, .1, .4, 2, .2)
        upright = (np.zeros(3), np.array([0., 0., -1.]))
        forward = (np.array([.3, 0., 0.]), np.array([0., -.14, -.99]))  # 8 deg forward and still going
        backward = (np.array([-.3, 0., 0.]), np.array([0., .14, -.99]))
        for seen, speed in ((forward, .2), (backward, -.1)):
            env.imu = lambda: upright
            ctl._lean_step()
            assert ctl.state == "stand" and ctl.stepping is None
            env.imu = lambda: seen
            ctl._lean_step()
            assert ctl.state == "stand"  # one sample past the lean is not enough
            ctl._lean_step()
            assert ctl.state == "walk" and ctl.command[0] == pytest.approx(speed) and not ctl.command[1:].any()
            for _ in range(round(.4 / env.dt) - 1):
                ctl._lean_step()
                assert ctl.state == "walk"
            ctl._lean_step()
            assert ctl.state == "stand" and not ctl.command.any() and ctl.stepping is None
            for _ in range(round(.2 / env.dt)):  # still leaning: the next walk waits out the rest
                ctl._lean_step()
                assert ctl.state == "stand"
        env.imu = lambda: upright
        ctl._lean_step()
        env.imu = lambda: forward
        catch = env.body_control.stand_catch
        catch.samples = [(1., 0.)]  # the hand catch is reading this shove: it decides first
        for _ in range(4):
            ctl._lean_step()
            assert ctl.state == "stand"
        catch.samples = None
        ctl._lean_step()
        ctl._lean_step()
        assert ctl.state == "walk"
        ctl.set_command([0., 0., .3])  # another request during the step: the reflex lets go of the command
        ctl._lean_step()
        assert ctl.stepping is None and ctl.command[2] == pytest.approx(.3)
    finally:
        env.close()
    env = fitted()
    try:
        ctl = SkillController(env, {"walk": actor()})
        env.imu = lambda: (np.array([.3, 0., 0.]), np.array([0., -.14, -.99]))
        for _ in range(5):
            ctl.step()
        assert ctl.state == "stand" and not ctl.stand_step  # off unless asked for
    finally:
        env.close()


def test_stand_step_takes_one_lean_forward_and_another_backward():
    env = fitted(stand_step=((.14, .11), .2, .1, .4, 2, .2))
    try:
        ctl = SkillController(env, {"walk": actor()})
        forward = (np.array([.1, 0., 0.]), np.array([0., -.115, -.993]))  # 0.123 with its rate: under 0.14
        backward = (np.array([-.1, 0., 0.]), np.array([0., .115, -.993]))  # the same backward: past 0.11
        env.imu = lambda: forward
        for _ in range(4):
            ctl._lean_step()
            assert ctl.state == "stand"
        env.imu = lambda: backward
        ctl._lean_step()
        assert ctl.state == "stand"
        ctl._lean_step()
        assert ctl.state == "walk" and ctl.command[0] == pytest.approx(-.1)
    finally:
        env.close()


def test_stand_burst_walks_when_the_reflex_is_spent_and_the_torso_still_turns():
    env = fitted(stand_burst=(.5, .15, .1, .4, .2, .3))
    try:
        ctl = SkillController(env, {"walk": actor()})
        pose, catch = env.body_control.stand_pose, env.body_control.stand_catch
        forward = (np.array([.6, 0., 0.]), np.array([0., -.05, -.999]))  # going over forward at 0.6 rad/s
        backward = (np.array([-.6, 0., 0.]), np.array([0., .05, -.999]))
        walk, rest = round(.4 / env.dt), round(.2 / env.dt)

        def steps(count, state):
            for _ in range(count):
                ctl._lean_step()
                assert ctl.state == state

        env.imu = lambda: forward
        pose.recovery, pose.steady_ticks = None, pose.READY_TICKS  # armed: the reflex answers this tip itself
        steps(1, "stand")
        pose.recovery, pose.recovery_tick = (False, 1., 0.), 3  # its brace may still become a step
        steps(1, "stand")
        pose.recovery_tick = 6  # spent
        catch.samples = [(1., 0.)]  # the hand catch is reading: it decides first
        steps(1, "stand")
        catch.samples = None
        steps(1, "walk")
        assert ctl.command[0] == pytest.approx(.15) and not ctl.command[1:].any()
        steps(walk - 1, "walk")  # a walk of fixed length: the gait turns the torso as much as a push does
        steps(1, "stand")
        assert not ctl.command.any() and ctl.stepping is None
        steps(rest - 1, "stand")  # still spent and turning: the next walk waits out the rest
        steps(walk, "walk")
        steps(1, "stand")
        pose.recovery, pose.steady_ticks = None, 0  # the reflex is over and not armed again,
        env.imu = lambda: backward
        steps(rest + 5, "stand")  # but it last answered a tip more than 0.3 s ago: this is no series
        pose.recovery, pose.recovery_tick = (False, -1., 0.), 2
        steps(1, "stand")  # the reflex answers a new tip
        pose.recovery = None
        steps(1, "walk")  # and is spent while the torso still turns
        assert ctl.command[0] == pytest.approx(-.1)
    finally:
        env.close()
    env = fitted()
    try:
        ctl = SkillController(env, {"walk": actor()})
        assert not ctl.stand_burst  # off unless asked for
    finally:
        env.close()


def test_pose_step_rate_starts_the_step_sooner_while_a_gesture_holds_the_arms():
    still = (np.zeros(3), np.array([0., 0., -1.]))
    tip = (np.array([.7, 0., 0.]), np.array([0., -.05, -.999]))  # forward at 0.7 rad/s: under the step rate

    def answer(env, posing):
        pose = env.body_control.stand_pose
        pose._reset_recovery()
        for _ in range(pose.READY_TICKS):
            pose._sense_tip(*still, False)
        pose._sense_tip(*tip, posing)
        return pose.recovery

    env = fitted(pose_step_rate=.6)
    try:
        step = answer(env, True)
        assert step is not None and step[0] and step[1] == pytest.approx(1.)  # a step, forward
        brace = answer(env, False)
        assert brace is not None and not brace[0]  # arms free: the brace, as without the option
    finally:
        env.close()
    env = fitted()
    try:
        assert answer(env, True) is None  # the runtime's reflex leaves this tip unanswered while posing
        brace = answer(env, False)
        assert brace is not None and not brace[0]
    finally:
        env.close()


@pytest.mark.parametrize("release", (0, 1))
def test_pose_yield_ends_a_gesture_at_a_push_and_braces(release):
    still = (np.zeros(3), np.array([0., 0., -1.]))
    slow = (np.array([.4, 0., 0.]), np.array([0., -.03, -.999]))  # what a gesture itself can do to the torso
    tip = (np.array([.7, 0., 0.]), np.array([0., -.05, -.999]))  # forward at 0.7 rad/s
    roll = ACT_JOINTS.index("left_shoulder_roll")
    raised = (.8, 0., 0., 0., 0., 0.)

    def gesture(env):
        pose = env.body_control.stand_pose
        pose._reset_recovery()
        pose.levels = raised
        pose.limited.add(roll)
        for _ in range(pose.READY_TICKS):
            pose._sense_tip(*still, True)
        return pose

    env = fitted(pose_yield=(.6, release))
    try:
        pose = gesture(env)
        pose._sense_tip(*slow, True)
        assert pose.levels == raised and pose.recovery is None  # under the rate: the gesture holds
        pose._sense_tip(*tip, True)
        assert pose.levels == pose.NEUTRAL and pose.yields == 1
        assert pose.recovery is not None and not pose.recovery[0]  # the brace, as with free arms
        assert roll in pose.limited  # this step still wrote the gesture
        pose._sense_tip(*tip, True)
        assert (roll in pose.limited) == (not release)
        assert pose.recovery is not None  # and the brace is not taken back while the arm returns
        # The next gesture is held again.
        pose._reset_recovery()
        pose.limited.clear()
        pose = gesture(env)
        pose._sense_tip(*slow, True)
        assert pose.levels == raised and pose.recovery is None
    finally:
        env.close()
    env = fitted()
    try:
        pose = gesture(env)
        pose._sense_tip(*tip, True)
        assert pose.levels == raised and pose.recovery is None  # the runtime's reflex: the gesture holds, no answer
    finally:
        env.close()


def test_stand_balance_sets_the_gain_and_bounds_of_the_lean_feedback_on_ankles_and_hip_pitch():
    ankles = [ACT_JOINTS.index(f"{side}_ankle") for side in ("left", "right")]
    hips = [ACT_JOINTS.index(f"{side}_hip_pitch") for side in ("left", "right")]
    changes = []
    for options in ({}, dict(stand_balance=(1., .08, .06)), dict(stand_balance=(2., .2, .12))):
        env = fitted(**options)
        try:
            pose = env.body_control.stand_pose
            pose.balance_weight, pose.reference = 1., (0., 0.)
            target = env.targets.copy()
            pose._balance(target, np.array([0., -.15, -.99]), (0., -.15))  # 8.6 deg forward
            changes.append(target - env.targets)
        finally:
            env.close()
    plain, same, strong = changes
    assert np.array_equal(plain, same)  # the runtime's own gain and bounds
    assert np.abs(plain[ankles]) == pytest.approx(.08) and np.abs(plain[hips]) == pytest.approx(.06)
    assert np.abs(strong[ankles]) == pytest.approx(.2) and np.abs(strong[hips]) == pytest.approx(.12)
    assert np.array_equal(np.sign(plain), np.sign(strong))
    others = np.setdiff1d(np.arange(N), ankles + hips)
    assert not plain[others].any() and not strong[others].any()


def test_upper_filter_slows_shoulder_roll_elbows_and_neck_where_no_body_control_runs():
    def world(**options):
        env = MicoWalkEnv(config=replace(task_config("walk", **QUIET), **options))
        env.reset(seed=0)
        return env

    plain, slow = world(), world(upper_filter=.04)
    try:
        assert plain.body_control is None
        action = np.where(np.arange(N) % 2, .5, -.5)
        held = plain.targets.copy()
        np.testing.assert_array_equal(held, slow.targets)
        plain.apply_action(action)
        slow.apply_action(action)
        upper = np.array([name.endswith(("shoulder_roll", "elbow")) or name.startswith("neck") for name in ACT_JOINTS])
        assert upper.sum() == 7 and not upper[:len(LEG_JOINTS)].any()
        np.testing.assert_array_equal(plain.targets[~upper], slow.targets[~upper])  # legs and shoulder pitch
        moved = plain.targets[upper] - held[upper]
        assert np.abs(moved).min() > .001 and np.abs(plain.targets - held)[~upper].min() > .001
        np.testing.assert_allclose(slow.targets[upper] - held[upper], (1 - np.exp(-.02 / .04)) * moved, atol=1e-9)
    finally:
        plain.close()
        slow.close()


def test_low_battery_declines_moves_and_keeps_gestures():
    env = fitted(supply_reference=7.4, low_battery_a=5.5)
    try:
        ctl = SkillController(env, {"walk": actor(), "posture": actor()})
        assert not env.supply.low_battery
        ctl.set_command([.2, 0., 0.])
        assert ctl.command[0] == pytest.approx(.2) and not ctl.declined
        ctl.set_command([0., 0., 0.])
        env.supply.low_battery = True
        ctl.set_command([.2, 0., 0.])
        assert not np.any(ctl.command)
        ctl.sit()
        assert ctl.state == "stand"
        assert [request for _, request in ctl.declined] == ["move", "sit"]
        ctl.wave()
        assert ctl.state == "wave"
    finally:
        env.close()


def test_a_supply_without_the_rule_never_declines():
    env = fitted(supply_reference=7.4)
    try:
        ctl = SkillController(env, {"walk": actor(), "posture": actor()})
        for _ in range(50):
            env.supply.update(6.0, 12.)  # a rail far under the runtime's floor
        assert not env.supply.low_battery
        ctl.set_command([.2, 0., 0.])
        assert ctl.command[0] == pytest.approx(.2) and not ctl.declined
    finally:
        env.close()


def test_run_brake_slows_inside_run_and_hands_over_level_at_a_stride_boundary(monkeypatch):
    env = fitted(run_brake=True)
    try:
        ctl = SkillController(env, {"walk": actor(), "run": actor()})
        ctl.state = "run"
        ctl.set_command([0., 0., 0.])
        assert ctl.state == "run" and ctl.run_stopping
        assert env.command[0] == pytest.approx(ctl.configs["run"].vx_range[0])
        level, tipped = np.array([0., 0., -1.]), np.array([0., -np.sin(.25), -np.cos(.25)])

        def after(seconds, gravity, phase):
            ctl.state, ctl.run_stopping, ctl.run_stop_elapsed = "run", True, seconds - env.dt
            env.phase = phase
            monkeypatch.setattr(env, "imu", lambda: (np.zeros(3), gravity))
            return ctl._next_state()

        assert after(RUN_BRAKE_MIN_S - .1, level, 0.) != "walk"  # too early
        assert after(RUN_BRAKE_MIN_S + .02, level, .25) != "walk"  # mid stride
        assert after(RUN_BRAKE_MIN_S + .02, tipped, 0.) != "walk"  # nose down
        assert after(RUN_BRAKE_MIN_S + .02, level, .5) == "walk"
        assert after(RUN_BRAKE_S, tipped, .25) == "walk"  # never longer than this
    finally:
        env.close()


def test_without_run_brake_walk_takes_over_at_once():
    env = fitted()
    try:
        ctl = SkillController(env, {"walk": actor(), "run": actor()})
        ctl.state = "run"
        ctl.set_command([0., 0., 0.])
        assert ctl.state == "walk" and ctl.run_stopping
    finally:
        env.close()


def test_run_command_gain_shows_the_run_actor_a_larger_speed_up_to_the_top_of_its_range():
    plain, gained = fitted(), fitted(run_command_gain=1.2)
    try:
        walked = []
        for env, gain in ((plain, 1.), (gained, 1.2)):
            ctl = SkillController(env, {"walk": actor(), "run": actor()})
            top = ctl.configs["run"].vx_range[1]
            ctl.set_command([.2, 0., 0.])
            ctl.step()
            assert ctl.state == "walk" and 0. < env.command[0] <= .2
            walked.append(env.command[0])
            ctl.set_command([.45, 0., 0.])
            assert ctl.state == "run"
            ctl.step()
            assert ctl.command[0] == pytest.approx(.45)  # the request itself is kept
            assert env.command[0] == pytest.approx(.45 * gain)
            ctl.set_command([.6, 0., 0.])
            ctl.step()
            assert env.command[0] == pytest.approx(min(top, .6 * gain))
        assert gained.command[0] == pytest.approx(top) and plain.command[0] < top
        assert walked[0] == walked[1]  # Walk is shown the speed asked for either way
    finally:
        plain.close()
        gained.close()


def graded_shove(samples, catch=None):
    """A graded detector fed these (pitch, roll) rates after a settled start, and what it wrote at each."""
    catch = catch or StandCatch(graded=True)
    upright = np.array([0., 0., -1.])
    for _ in range(StandCatch.READY_TICKS):
        assert catch.update(np.zeros(3), upright, True) is None
    return catch, [catch.update(np.array([pitch, roll, 0.]), upright, True) for pitch, roll in samples]


def recorded_shoves():
    """(strength m/s, bearing deg, three (pitch, roll) rates) of every shove the graded detector was built from."""
    data = json.loads(Path(stand_catch.__file__).with_name("stand_catch_graded.json").read_text())["templates"]
    shoves = zip(data["strength"], data["bearing"], np.array(data["rates"]).reshape(-1, 3, 2))
    # The rates are relative to the sample before the shove. Fed after a rest at zero, the first one must itself
    # count as disturbed, as it did when recorded.
    return [shove for shove in shoves if np.hypot(*shove[2][0]) >= .15]


def test_graded_catch_tells_strength_and_side_from_three_samples():
    seen = 0
    for strength, bearing, rates in recorded_shoves():
        if not 30 <= bearing <= 150 or not StandCatch.WEAKEST <= strength < StandCatch.FULL:
            continue
        catch, written = graded_shove(rates)
        assert written[0] is None and catch.strength == strength
        motion = catch.graded["motions"][catch.level(strength), bearing]
        other, mirrored = graded_shove(rates * [1., -1.])
        if motion is None:  # this strength and bearing are left to the Stand reflex
            assert written[2] is None and mirrored[2] is None and catch.bearing is None
            continue
        seen += 1
        assert catch.bearing == bearing and other.bearing == -bearing
        np.testing.assert_array_equal(written[2], motion[0])
        np.testing.assert_array_equal(mirrored[2], mirror_action(motion)[0])
    assert seen > 50


def test_graded_catch_leaves_weak_shoves_to_the_reflex_and_full_ones_to_the_fitted_motions():
    weak = [shove for shove in recorded_shoves() if shove[0] < StandCatch.WEAKEST]
    full = [shove for shove in recorded_shoves() if shove[0] >= 1.5]
    assert len(weak) > 50 and len(full) > 25
    for strength, bearing, rates in weak:
        catch, written = graded_shove(np.r_[rates, np.zeros((5, 2))])
        assert all(target is None for target in written) and catch.bearing is None
    for strength, bearing, rates in full:
        catch, written = graded_shove(rates)
        assert written[2] is not None and catch.sequence is None
        assert abs(abs(catch.bearing) - bearing) <= 15  # the fitted library's own bearings, 15 degrees apart
        np.testing.assert_array_equal(written[2], catch.motions[catch.bearing][catch.tick - 1])


def test_graded_catch_writes_nothing_where_the_library_has_no_motion():
    strength, bearing, rates = next(shove for shove in recorded_shoves() if shove[0] == .8 and shove[1] == 90)
    assert StandCatch(graded=True).level(.45) == .5 and StandCatch(graded=True).level(.44) == .4
    catch = StandCatch(graded=True)
    catch.graded = {**catch.graded, "motions": dict.fromkeys(catch.graded["motions"])}
    catch, written = graded_shove(np.r_[rates, np.zeros((5, 2))], catch)
    assert all(target is None for target in written) and catch.strength == strength and catch.bearing is None


def test_catch_graded_installs_the_graded_detector():
    plain, graded = fitted(), fitted(catch_graded=True)
    try:
        assert plain.body_control.stand_catch.graded is None
        assert graded.body_control.stand_catch.graded is not None
    finally:
        plain.close()
        graded.close()


def test_stand_brace_rate_sets_the_tip_rate_that_swings_the_arms():
    plain, calm = fitted(), fitted(stand_brace_rate=.7)
    try:
        assert plain.body_control.stand_pose.BRACE_RATE == pytest.approx(.34)
        assert calm.body_control.stand_pose.BRACE_RATE == pytest.approx(.7)
    finally:
        plain.close()
        calm.close()


def test_stand_crouch_flexes_the_knees_in_stand_and_hides_it_from_the_policy():
    env = fitted(stand_crouch=.15)
    try:
        pose = env.body_control.stand_pose
        assert pose.CROUCH == pytest.approx(.15) and len(pose.limbs) == 2
        desired = np.zeros(len(ACT_JOINTS))
        for i, (lo, hi) in pose.bounds.items():
            desired[i] = .5 * (lo + hi)
        pose.session = pose.session or 1
        for _ in range(20):
            out = pose.apply("stand", desired, desired)
        assert pose.crouch == pytest.approx(.15)  # faded in at CROUCH_STEP per step
        moved = set(np.flatnonzero(np.abs(out - desired) > 1e-9))
        for sign, (_, hip, knee, ankle, _, _) in pose.limbs:
            assert out[knee] - desired[knee] == pytest.approx(sign * .15)
            assert out[hip] - desired[hip] == pytest.approx(sign * .075)
            assert out[ankle] - desired[ankle] == pytest.approx(-sign * .075)
            moved -= {hip, knee, ankle}
        assert not moved  # nothing but the six leg pitch joints
        pose.wrote(out, desired, .02)
        pose.wrote(out, desired, .02)  # the second step at the full crouch: its rate is zero
        q, dq = pose.observed(out.copy(), np.zeros(len(out)))
        np.testing.assert_allclose(q, desired, atol=1e-12)  # the policy sees its own stance
        np.testing.assert_allclose(dq, 0., atol=1e-12)
        first = pose.apply("walk", out, desired)  # leaving Stand: it fades out, no jump
        assert np.max(np.abs(first - out)) <= pose.CROUCH_STEP + 1e-9
        for _ in range(20):
            out = pose.apply("walk", out, desired)
        np.testing.assert_allclose(out, desired)
    finally:
        env.close()


def test_catch_weakest_moves_where_the_hands_start_with_its_own_value_for_shoves_from_the_front():
    one, pair = fitted(catch_graded=True, catch_weakest=.5), fitted(catch_graded=True, catch_weakest=(.56, .43))
    try:
        assert (one.body_control.stand_catch.WEAKEST, one.body_control.stand_catch.WEAKEST_BACK) == (.5, .5)
        assert (pair.body_control.stand_catch.WEAKEST, pair.body_control.stand_catch.WEAKEST_BACK) == (.56, .43)
    finally:
        one.close()
        pair.close()
    shoves = [shove for shove in recorded_shoves() if shove[0] == .45 and shove[1] in (0, 180)]
    assert {shove[1] for shove in shoves} == {0, 180}
    for strength, bearing, rates in shoves:
        catch = StandCatch(graded=True)
        catch.WEAKEST, catch.WEAKEST_BACK = .56, .43
        catch, written = graded_shove(rates, catch)
        assert catch.read == (strength, bearing) and catch.reads == 1
        assert (catch.sequence is not None) == (bearing == 180)  # hands for the shove from the front only


PUSH_WALK = (.325, .6, .6, .6, 1., 2., .3, .1, .26, 1.5)


def pushed(env, ctl, strength, bearing):
    """The controller's answer to a shove the detector has just read, as the command it gives."""
    catch = env.body_control.stand_catch
    catch.reads, catch.read = catch.reads + 1, (strength, bearing)
    ctl.push_stepping, ctl.push_rest = None, 0
    ctl.state, ctl.command, ctl.run_stopping = "stand", np.zeros(3), False
    ctl.time += 2.  # alone: not one of a series
    ctl._push_walk()
    return ctl.command.copy()


def test_stand_push_walk_walks_the_way_a_shove_sends_the_torso():
    env = fitted(catch_graded=True, catch_weakest=(.56, .43), stand_push_walk=PUSH_WALK)
    try:
        ctl = SkillController(env, {"walk": actor()})
        low, high = ctl.configs["walk"].vx_range
        assert not pushed(env, ctl, .3, 0).any() and ctl.state == "stand"  # too weak: the standing reflex's
        np.testing.assert_allclose(pushed(env, ctl, .4, 0), [.24, 0., 0.], atol=1e-9)  # from behind: forward
        assert ctl.state == "walk" and env.body_control.walk_steps == 1 and env.phase == 0.
        assert pushed(env, ctl, .4, 180)[0] == pytest.approx(low)  # from the front: backward, as fast as Walk goes
        left = pushed(env, ctl, .4, 90)
        assert left[0] == pytest.approx(.1) and left[1] > 0 and env.phase == .5  # sideways, a little forward too
        right = pushed(env, ctl, .4, -90)
        assert right[1] == pytest.approx(-left[1]) and env.phase == 0.
        assert pushed(env, ctl, .5, 0)[0] == pytest.approx(high)  # no run policy: Walk's top speed
        ctl.time -= 1.  # 1 s after the last one: one of a series, the reflex's
        assert not pushed(env, ctl, .4, 0).any() and ctl.state == "stand"
    finally:
        env.close()


def test_stand_push_walk_runs_from_a_hard_shove_from_behind_and_stops_when_the_torso_is_calm(monkeypatch):
    env = fitted(catch_graded=True, catch_weakest=(.56, .43), stand_push_walk=PUSH_WALK)
    try:
        ctl = SkillController(env, {"walk": actor(), "run": actor()})
        assert pushed(env, ctl, .5, 0)[0] == pytest.approx(.4) and ctl.state == "run"  # 0.6 x 0.5 + 0.1 m/s
        monkeypatch.setattr(env, "imu", lambda: (np.array([.5, 0., 0.]), np.array([0., 0., -1.])))
        for _ in range(round(.6 / env.dt) - 1):
            ctl._push_walk()
        assert ctl.command[0] == pytest.approx(.4) and ctl.push_stepping is not None
        ctl._push_walk()  # a run is never calm: it gets its 0.6 s and stops
        assert not ctl.command.any() and ctl.push_stepping is None
        assert pushed(env, ctl, .4, 0)[0] == pytest.approx(.24) and ctl.state == "walk"
        monkeypatch.setattr(env, "imu", lambda: (np.array([.5, 0., 0.]), np.array([0., 0., -1.])))
        for _ in range(round(1. / env.dt)):
            ctl._push_walk()
        assert ctl.command[0] == pytest.approx(.24)  # still turning past the 0.6 s: keeps walking
        monkeypatch.setattr(env, "imu", lambda: (np.zeros(3), np.array([0., 0., -1.])))
        ctl._push_walk()
        assert not ctl.command.any() and ctl.push_stepping is None and ctl.push_rest == round(.6 / env.dt)
        assert env.body_control.walk_steps is None
    finally:
        env.close()


def test_without_stand_push_walk_a_read_shove_gives_no_command():
    env = fitted(catch_graded=True)
    try:
        ctl = SkillController(env, {"walk": actor()})
        catch = env.body_control.stand_catch
        catch.reads, catch.read = 1, (.4, 0)
        ctl.step()
        assert not ctl.command.any()
    finally:
        env.close()


def test_fitted_rises_hand_over_upright_and_high_without_waiting_for_stillness(monkeypatch):
    env = fitted()
    try:
        ctl = SkillController(env, {"walk": actor(), "getup": actor(), "recovery": actor()})
        shaking = (np.array([1., 0., 0.]), np.array([0., 0., -1.]))  # upright, and never "still"
        monkeypatch.setattr(env, "imu", lambda: shaking)
        assert not env.body_control.still(shaking[0])

        def after(state, seconds):
            ctl.state, ctl.timer, ctl.down_for = state, 0., 0.
            return [ctl._next_state() for _ in range(round(seconds / env.dt))]

        for state in ("fours_up", "standing_up"):
            steps = after(state, ctl.th.settle_for)
            assert steps[-1] == "stand" and set(steps[:-1]) == {None}  # upright and high for settle_for
        assert set(after("getup", 2 * ctl.th.settle_for)) == {None}  # getup still waits for a still robot
    finally:
        env.close()
