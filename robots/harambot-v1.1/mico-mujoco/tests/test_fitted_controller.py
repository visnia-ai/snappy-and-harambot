"""Fitted CPU path vs the Pi's 50 Hz controller. No hardware connections."""
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest

from mico.env import ACT_JOINTS
from mico.hardware_control import WalkRamp, encoder, robot, studio_control
from mico.skills import SkillController, make_sim


@pytest.fixture
def env():
    world = make_sim(hardware_fitted=True)
    yield world
    world.close()


def zero_policy():
    return SimpleNamespace(act=lambda obs: np.zeros(len(ACT_JOINTS)))


def test_fitted_posture_uses_battery_budget_on_start_and_reset(env):
    assert env.body_control.limiter.amps == pytest.approx(12.)
    env.body_control.limiter = robot.sit_current_limiter(10.)
    env.reset(seed=7)
    assert env.body_control.limiter.amps == pytest.approx(12.)


def test_ramp_matches_pi_joystick_including_mid_ramp_redirect():
    session = studio_control.ControlSession(-1, StringIO())
    ramp = WalkRamp()
    walk = SimpleNamespace(vx_range=(-.1, .25), vy_range=(-.08, .08))
    ctrl = SimpleNamespace(state="walk", tasks={"walk": walk}, set_command=lambda cmd: None)
    for direction, speed, ticks in [((0., 1.), .08, 3), ((1., 0.), .2, 6), ((0., -1.), .08, 12),
                                    ((-1., 0.), .09, 14), ((-1., 0.), .05, 12)]:
        session.direction, session.speed = direction, speed
        request = np.r_[np.array(direction) * speed, 0.]
        for _ in range(ticks):
            session._apply_direction(ctrl)
            np.testing.assert_allclose(ramp.advance(request), session.walk_command, atol=1e-14)


def test_target_pipeline_matches_pi_across_handoffs_damping_and_cap(env):
    ctrl = env.body_control
    q, target = ctrl.q.copy(), ctrl.previous.copy()
    smooth = robot.TargetSmoothing(target, q)
    limiter, handoff = robot.sit_current_limiter(), robot.PoseHandoff()
    gyro, gravity = np.zeros(3), np.array([0., 0., -1.])
    seen_damping = False
    rng = np.random.default_rng(16)
    until, tick = 0, 0
    for actor, n in [("stand", 20), ("chest_beat", 24), ("dance", 22), ("kick", 22),
                     ("sitting_down", 12), ("sitting", 8), ("standing_up", 12), ("stand", 55),
                     ("somersault", 16), ("walk", 17)]:
        for i in range(n):
            # The last kick target is made by Kick, then filtered in Stand.
            state = "stand" if actor == "kick" and i == n - 1 else actor
            command = np.zeros(3) if state == "stand" else np.array([0., .08, 0.]) if state == "walk" else None
            raw = env.default_act + (-1)**i * rng.uniform(.14, .3, len(ACT_JOINTS))
            # A sustained load exercises the battery cap even after reversal damping.
            loaded = actor == "sitting_down" and i < 4
            if loaded:
                raw = env.default_act + .5
            prev_q = q
            if tick:
                actual = env.default_act if loaded else env.default_act + (-1)**i * .035
                ctrl.feedback(actual)
                q = encoder(actual)
            dq = (q - prev_q) / robot.PERIOD
            desired, upper = handoff.apply(actor, target, raw)
            reversals = smooth.update(desired, q, gyro, gravity, state=state,
                                      run_stopping=False, elapsed=(tick + 1) * robot.PERIOD)
            if reversals is not None:
                seen_damping |= bool(reversals.any())
            target = robot.limit_targets(target, desired, walk_command=command, policy_state=state,
                                         reversals=reversals, upper_step=upper, body_step=handoff.body_step)
            if state in robot.CURRENT_LIMITED_STATES:
                until = tick + 1 + robot.CURRENT_LIMIT_SETTLE_STEPS
            target, asked, allowed = limiter.apply(target, q, dq, np.arange(len(q)), 7.65, limit=tick < until)
            out = ctrl.apply(raw, gyro, gravity, 7.65, applied_state=actor, state=state,
                             walk_command=command, run_stopping=False)
            np.testing.assert_allclose(out, target, atol=1e-14)
            np.testing.assert_array_equal(ctrl.dq, dq)
            assert ctrl.amps == pytest.approx((asked, allowed))
            if tick < until:
                assert allowed <= limiter.amps
            else:
                assert allowed == asked
            tick += 1
    assert seen_damping and limiter.limited_steps > 0
    assert limiter.limited_steps == ctrl.limiter.limited_steps


def test_repeated_previews_do_not_advance_the_loop_or_the_feedback(env):
    ctrl = env.body_control
    q0 = ctrl.q.copy()
    action = np.full(env.action_space.shape, .55)
    env.apply_action(action)
    env.apply_action(action)
    assert ctrl.tick == 0
    env.step(action)
    assert ctrl.tick == 1
    np.testing.assert_allclose(ctrl.q, encoder(env.data.qpos[env.act_qpos] + env.zero_offset))
    np.testing.assert_allclose(ctrl.dq, (ctrl.q - q0) / env.dt)
    np.testing.assert_array_equal(env.targets, encoder(np.clip(ctrl.previous, env.ctrl_lo, env.ctrl_hi)))
    assert not np.array_equal(ctrl.raw, ctrl.previous)
    env.reset(seed=0)
    assert env.body_control is not ctrl and env.body_control.tick == 0
    assert not env.body_control.dq.any()
    np.testing.assert_array_equal(env.body_control.q, q0)


def test_walk_stop_matches_pi_then_blends_once_and_can_be_interrupted(env):
    ctl = SkillController(env, {"walk": zero_policy()})
    ctrl = env.body_control
    walk = SimpleNamespace(vx_range=(-.1, .25), vy_range=(-.08, .08), gait_period=.5, dt=.02)
    phone = studio_control.ControlSession(-1, StringIO())
    pi = SimpleNamespace(state="walk", tasks={"walk": walk}, set_command=lambda cmd: None)
    phone.direction, phone.speed = "forward", .2
    for _ in range(12):
        phone._apply_direction(pi)
        ctl.set_command([.2, 0., 0.])
        ctl.step()
    np.testing.assert_allclose(env.command, [.2, 0., 0.])
    phone.direction = None
    walk.phase = env.phase
    for _ in range(5):
        phone._apply_direction(pi)
        ctl.set_command(np.zeros(3))
        ctl.step()
        np.testing.assert_allclose(env.command, phone.walk_command, atol=1e-14)
        assert ctl.state == "walk" and ctrl.release is None
    before = env.command[0]
    ctl.set_command([.2, 0., 0.])
    ctl.step()
    assert before < env.command[0] < .2 and not ctrl.walk.stop_steps
    for _ in range(studio_control.WALK_BRAKE_MAX):
        anchor, tick = ctrl.previous.copy(), ctrl.tick
        ctl.set_command(np.zeros(3))
        ctl.step()
        if ctl.state == "stand":
            break
    assert ctl.state == "stand"
    np.testing.assert_array_equal(ctrl.release[1], anchor)
    for _ in range(4):
        ctl.set_command([0., 0., 0.])
        ctl.step()
        assert ctrl.release[0] == tick
        np.testing.assert_array_equal(ctrl.release[1], anchor)
    ctl.set_command([.2, 0., 0.])
    ctl.step()
    assert ctrl.release is None
    assert 0. < env.command[0] < .02
    # A tap still returns to Stand immediately.
    anchor = ctrl.previous.copy()
    ctl.set_command([0., 0., 0.])
    for _ in range(robot.WALK_RELEASE_STEPS):
        ctl.step()
        assert ctrl.release is not None
        np.testing.assert_array_equal(ctrl.release[1], anchor)
    ctl.step()
    assert ctrl.release is None


def test_fitted_run_release_goes_directly_to_walk_then_stand(env):
    ctl = SkillController(env, {"walk": zero_policy(), "run": zero_policy()})
    ctl.set_command([.55, 0., 0.])
    assert ctl.state == "run"
    ctl.set_command([0., 0., 0.])
    assert ctl.state == "walk" and ctl.run_stopping
    np.testing.assert_allclose(env.command, [.22, 0., 0.])
    duration = max(ctl.th.run_stop_walk_for, ctl.configs["walk"].gait_period)
    for _ in range(round(duration / env.dt)):
        assert ctl.state == "walk"
        ctl.set_command([0., 0., 0.])
        ctl.step()
    assert ctl.state == "stand" and not ctl.run_stopping
    assert env.body_control.release is None
    assert env.body_control.applied_state == "walk"
    assert env.body_control.state == "stand"


def test_fitted_forward_roll_waits_for_pitch_without_stopping_physics(env, monkeypatch):
    ctl = SkillController(env, {task: zero_policy() for task in ("walk", "somersault")})
    ctl.somersault()
    pitch = np.deg2rad(32.)
    monkeypatch.setattr(env, "imu", lambda: (np.zeros(3), np.array([0., -np.sin(pitch), -np.cos(pitch)])))
    env.ref_t = .58
    before = env.data.time
    ctl.step()
    assert env.data.time == pytest.approx(before + env.dt)
    assert env.ref_t == pytest.approx(.58)
    pitch = np.deg2rad(42.)
    ctl.step()
    assert env.ref_t == pytest.approx(.60)
    assert env.body_control.forward_roll.waited == 1


def test_fitted_finish_matches_the_pi_and_clears_on_stand(env):
    ctrl = env.body_control
    joints = [dict(name=name, lo=lo, hi=hi) for name, lo, hi in zip(ACT_JOINTS, env.ctrl_lo, env.ctrl_hi)]
    finish = robot.RecoveryFinish(joints)
    for k, pitch in enumerate(np.linspace(.65, 0., 25)):
        gravity = np.array([0., -np.sin(pitch), -np.cos(pitch)])
        target = env.default_act.copy()
        target[4] += (-1)**k * .05
        desired = finish.apply(target, ctrl.q, gravity, ctrl.kin.height(ctrl.q, gravity))
        expected = robot.limit_targets(ctrl.previous, desired, policy_state="fours_up")
        written = ctrl.apply(target, np.zeros(3), gravity, 8., applied_state="fours_up",
                             state="fours_up", walk_command=None, run_stopping=False)
        np.testing.assert_allclose(written, expected, atol=1e-14)
    assert ctrl.finish.previous is not None
    ctrl.apply(env.default_act, np.zeros(3), gravity, 8., applied_state="fours_up",
               state="stand", walk_command=np.zeros(3), run_stopping=False)
    assert ctrl.finish.previous is None and not ctrl.finish.offset


def test_fitted_tuck_uses_the_pi_targets_then_returns_to_fours(env):
    ctrl = env.body_control
    joints = [dict(name=name, lo=lo, hi=hi) for name, lo, hi in zip(ACT_JOINTS, env.ctrl_lo, env.ctrl_hi)]
    feet = robot.FootPlacement(joints)
    desired = env.default_act.copy()
    gyro = np.zeros(3)
    g = np.array([0., -np.sin(1.46), -np.cos(1.46)])
    ctrl.q[[10, 13]] = [-2.10, 2.10]
    for t in np.arange(2., 3.6, env.dt):
        shaped = feet.recover(desired, t, ctrl.q, g)
        expected = robot.limit_targets(ctrl.previous, shaped, policy_state="fours_up")
        actual = ctrl.apply(desired, gyro, g, 8., applied_state="fours_up", state="fours_up",
                            walk_command=None, run_stopping=False, recovery_time=t)
        np.testing.assert_allclose(actual, expected)
    assert ctrl.feet.transfer is not None
    assert ctrl.stalled_tuck(4.2, 1.46) and not ctrl.stalled_tuck(4.2, .8)
    ctrl.apply(desired, gyro, g, 8., applied_state="fours_up", state="fours",
               walk_command=None, run_stopping=False, recovery_time=4.2)
    np.testing.assert_allclose(ctrl.raw, ctrl.q)
    assert ctrl.feet.transfer is None and ctrl.recovery_limit.settle_steps > 0


def test_fitted_swing_clearance_stays_out_of_run_braking(env):
    ctrl = env.body_control
    desired = env.default_act.copy()
    cmd = np.array([.22, 0., 0.])
    for stopping in (False, True):
        for _ in range(10):
            ctrl.apply(desired, np.zeros(3), np.array([.15, 0., -.989]), 8., applied_state="walk",
                       state="walk", walk_command=cmd, run_stopping=stopping, phase=.30)
        assert bool(ctrl.feet.lift) == (not stopping)
        np.testing.assert_array_equal(ctrl.raw, desired)


def test_held_pose_uses_encoder_motion_to_decide_stillness(env):
    ctrl = env.body_control
    assert ctrl.still(np.zeros(3))
    assert not ctrl.still(np.array([0., 0., 1.]))
    ctrl.feedback(ctrl.q + .02)
    assert not ctrl.still(np.zeros(3))


def test_seated_start_exercises_rise_without_a_successful_sit():
    from scripts.eval_stability import pristine, schedule
    from mico.env import MicoWalkEnv

    world = MicoWalkEnv(config=pristine(False, "flat", False, False, seated=True).cfg)
    world.reset(seed=5)
    np.testing.assert_array_equal(world.body_control.previous, world.goal_act[1])
    ctl = SkillController(world, {"walk": zero_policy(), "posture": zero_policy()})
    ctl._enter("sitting")
    ctl.step()
    events, _ = schedule("rise", 1, 10)
    assert events == [(0, "stand", None)]
    ctl.stand()
    ctl.step()
    assert world.body_control.applied_state == "standing_up"
    assert world.body_control.capped_until > world.body_control.tick
    world.close()


def test_fitted_rise_brake_matches_runtime_through_handoff_and_reset(env):
    ctrl = env.body_control
    expected = robot.RiseBrake([dict(name=name, lo=lo, hi=hi)
                                for name, lo, hi in zip(ACT_JOINTS, env.ctrl_lo, env.ctrl_hi)])
    gyro, gravity = np.array([-1.8, 0., 0.]), np.array([0., -np.sin(.06), -np.cos(.06)])
    target = ctrl.previous.copy()
    before = target.copy()
    height = ctrl.kin.height(ctrl.q, gravity)
    assert height > .15
    for k in range(30):
        state = "standing_up" if k < 5 else "stand"
        requested = expected.apply(state, target, gyro, gravity, height)
        command = None if state == "standing_up" else np.zeros(3)
        written = ctrl.apply(target, gyro, gravity, 7.4, applied_state="standing_up" if k <= 5 else "stand",
                             state=state, walk_command=command, run_stopping=False)
        assert ctrl.rise_brake.offset == pytest.approx(expected.offset)
        if k == 0:
            assert expected.offset == pytest.approx(.0247)
            np.testing.assert_allclose(written, requested)
        np.testing.assert_array_equal(ctrl.raw, before)
    assert ctrl.rise_brake.offset == 0.
    ctrl.apply(target, gyro, gravity, 7.4, applied_state="standing_up", state="standing_up",
               walk_command=None, run_stopping=False)
    assert ctrl.rise_brake.offset > 0.
    env.reset(seed=5)
    assert not env.body_control.rise_brake.active("stand")


def test_fitted_tuck_bends_both_elbows_only_on_a_slow_forward_entry(env):
    ctrl = env.body_control
    desired = env.default_act.copy()
    gyro = np.array([4.3, 0., 0.])
    g = np.array([0., -np.sin(.63), -np.cos(.63)])
    assert ctrl.forward_roll.hold(.58, env.dt, g, gyro)
    expected = ctrl.forward_roll.arm_targets(desired, env.ctrl_lo, env.ctrl_hi)
    assert expected[12] > desired[12] and expected[15] < desired[15]
    for state in ('somersault', 'reverse_somersault', 'stand'):
        ctrl.apply(desired, gyro, g, 7.5, applied_state=state, state=state,
                   walk_command=None, run_stopping=False)
        np.testing.assert_allclose(ctrl.raw, expected if state == 'somersault' else desired)


def test_fitted_roll_matches_low_supply_push_off_and_extension(env):
    ctrl = env.body_control
    desired = np.zeros_like(ctrl.q)
    for t, angle in [(0., 0.), (.20, 10.), (.58, 49.), (.80, 125.)]:
        pitch = np.deg2rad(angle)
        gravity = np.array([0., -np.sin(pitch), -np.cos(pitch)])
        ctrl.forward_roll.hold(t, robot.PERIOD, gravity)
        ctrl.apply(desired, np.zeros(3), gravity, 6.4 if t == .20 else 7.3, applied_state="somersault",
                   state="somersault", walk_command=None, run_stopping=False)
        expected = desired.copy()
        if t == .58:
            expected[[4, 9]] = np.array([-.07, .07]) * np.sin(np.pi * .10 / .22)**2
        np.testing.assert_allclose(ctrl.raw, np.clip(expected, ctrl.ctrl_lo, ctrl.ctrl_hi))
    assert ctrl.amps[1] <= 7. + 1e-6
