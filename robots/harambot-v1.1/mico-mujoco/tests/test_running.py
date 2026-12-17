"""Running must preserve the robot physics and distinguish flight from grounded walking."""
import numpy as np
import pytest

from mico.env import MicoWalkEnv, task_config


def test_running_uses_same_physical_robot_and_walk_termination():
    walk = MicoWalkEnv(config=task_config("walk", randomize=False))
    run = MicoWalkEnv(config=task_config("run", randomize=False))
    for field in ("body_mass", "body_inertia", "jnt_range", "geom_friction", "actuator_forcerange"):
        np.testing.assert_array_equal(getattr(run.model, field), getattr(walk.model, field))
    assert run.cfg.servo == walk.cfg.servo == "bam"
    run.reset(seed=7)
    run.data.qpos[2] = 0.03
    assert run.step(np.zeros(run.action_space.shape))[2]


@pytest.mark.parametrize("phase,feet", [(0.2, [True, False]), (0.45, [False, False]),
                                      (0.7, [False, True]), (0.95, [False, False])])
def test_running_contact_reward_has_alternating_stance_and_flight(phase, feet):
    env = MicoWalkEnv(config=task_config("run", randomize=False))
    env.reset(seed=7)
    env.command = np.array([0.45, 0., 0.])
    env.phase = phase
    terms = env._walk_terms(np.zeros(env.action_space.shape), np.array(feet), False)
    assert terms["contact_phase"] == 1.0
    env.command[:] = 0.
    terms = env._walk_terms(np.zeros(env.action_space.shape), np.ones(2, bool), False)
    assert terms["contact_phase"] == 1.0


def test_studio_running_command_reaches_environment():
    from mico.studio_adapter import MicoRobot

    robot = MicoRobot()
    env = robot.make_env("run", 2., False, [.45, 0., 0.])
    env.reset(seed=7)
    np.testing.assert_allclose(env.command, [.45, 0., 0.])
    robot.set_command(env, [0., 0., 0.])
    np.testing.assert_array_equal(env.command, 0.)


def test_flight_bonus_requires_forward_motion_and_scheduled_flight():
    from mico.env import heading_yaw

    env = MicoWalkEnv(config=task_config("run", randomize=False))
    env.reset(seed=7)
    env.command, env.phase = np.array([.45, 0., 0.]), .45
    action, airborne = np.zeros(19), np.zeros(2, bool)
    env.data.qvel[:] = 0.
    assert env._walk_terms(action, airborne, False)["flight"] == 0.
    yaw = heading_yaw(env._base_rotation())
    env.data.qvel[:2] = .45 * np.array([np.cos(yaw), np.sin(yaw)])
    assert env._walk_terms(action, airborne, False)["flight"] == 1.
    assert env._walk_terms(action, np.ones(2, bool), False)["flight"] == 0.
    env.phase = .2
    assert env._walk_terms(action, airborne, False)["flight"] == 0.


def test_combined_skills_route_g_to_running_and_release_to_forward_walk():
    from mico.skills import SkillController, make_sim

    env = make_sim(seed=7)
    controller = SkillController(env, {"walk": object(), "run": object()})
    assert controller.task_of("stand") == "walk"
    controller.set_command([.22, 0., 0.])
    assert env.cfg.task == "walk"
    controller.set_command([.45, 0., 0.])
    assert controller.state == "run" and env.cfg.task == "run"
    np.testing.assert_allclose(env.command, [.45, 0., 0.])
    controller.set_command([.67, .08, .6])  # G combined with the walking keys
    np.testing.assert_allclose(env.command, [.65, .03, .3])
    qpos, qvel, ctrl = env.data.qpos.copy(), env.data.qvel.copy(), env.data.ctrl.copy()
    controller.set_command([0., 0., 0.])
    assert controller.state == "walk" and env.cfg.task == "walk"
    np.testing.assert_allclose(env.command, [.22, 0., 0.])
    np.testing.assert_array_equal(controller.command, 0.)
    np.testing.assert_array_equal(env.data.qpos, qpos)
    np.testing.assert_array_equal(env.data.qvel, qvel)
    np.testing.assert_array_equal(env.data.ctrl, ctrl)
    env.close()


def test_run_stop_waits_for_walking_and_slowing_despite_repeated_release(monkeypatch):
    from mico.skills import SkillController, make_sim

    class Zero:
        def act(self, obs):
            return np.zeros(19)

    env = make_sim(seed=7)
    controller = SkillController(env, {"walk": Zero(), "run": Zero()})
    monkeypatch.setattr(env, "step", lambda action, **kwargs: None)
    measure = [1., .17, .45, True, 0.]
    monkeypatch.setattr(controller, "_measure", lambda: measure)
    controller.set_command([.45, 0., 0.])
    controller.set_command([0., 0., 0.])
    for _ in range(round(1.2 / env.dt)):
        controller.set_command([0., 0., 0.])
        controller.step()
    assert controller.state == "walk"  # still too fast to stop
    measure[2] = .22
    for _ in range(round(controller.th.settle_for / env.dt) + 1):
        controller.set_command([0., 0., 0.])
        controller.step()
    assert controller.state == "stand"
    assert not controller.run_stopping
    np.testing.assert_array_equal(env.command, 0.)
    assert [state for _, state in controller.log] == ["stand", "run", "walk", "stand"]
    env.close()


def test_run_stop_requires_a_full_walking_interval(monkeypatch):
    from mico.skills import SkillController, make_sim

    class Zero:
        def act(self, obs):
            return np.zeros(19)

    env = make_sim(seed=7)
    controller = SkillController(env, {"walk": Zero(), "run": Zero()})
    monkeypatch.setattr(env, "step", lambda action, **kwargs: None)
    monkeypatch.setattr(controller, "_measure", lambda: (1., .17, .22, True, 0.))
    controller.set_command([.45, 0., 0.])
    controller.set_command([0., 0., 0.])
    for _ in range(round(controller.th.run_stop_walk_for / env.dt) - 1):
        controller.step()
    assert controller.state == "walk"
    controller.step()
    assert controller.state == "stand"
    env.close()


@pytest.mark.parametrize("command,state", [([.45, 0., 0.], "run"), ([.12, 0., 0.], "walk")])
def test_new_motion_cancels_run_stop(command, state):
    from mico.skills import SkillController, make_sim

    env = make_sim(seed=7)
    controller = SkillController(env, {"walk": object(), "run": object()})
    controller.set_command([.45, 0., 0.])
    controller.set_command([0., 0., 0.])
    controller.set_command(command)
    assert controller.state == state and not controller.run_stopping
    np.testing.assert_allclose(env.command, command)
    env.close()


def test_run_stop_falls_back_to_running_balance_without_walk_policy():
    from mico.skills import SkillController, make_sim

    env = make_sim(seed=7)
    controller = SkillController(env, {"run": object()})
    controller.set_command([.45, 0., 0.])
    controller.set_command([0., 0., 0.])
    assert controller.state == "stand" and not controller.run_stopping
    np.testing.assert_array_equal(env.command, 0.)
    env.close()


def test_missing_running_skill_never_overdrives_walking():
    from mico.skills import SkillController, make_sim

    env = make_sim(seed=7)
    controller = SkillController(env, {"walk": object()})
    controller.set_command([.45, 0., 0.])
    assert controller.state == "walk"
    assert env.command[0] == task_config("walk").vx_range[1]
    env.close()


@pytest.mark.parametrize("speed,pitch,steps", [(.25,.05,10), (.51,.05,30), (.51,.24,60)])
def test_fitted_braking_is_phase_aware_bounded_and_cancelable(monkeypatch, speed, pitch, steps):
    from mico.skills import SkillController, make_sim

    class Zero:
        def act(self, _):
            return np.zeros(19)

    # This alternative phase-aware brake is simulator-only. The Pi changes gait on release.
    env = make_sim(hardware_fitted=True, hardware_control=False)
    ctl = SkillController(env, {"walk":Zero(), "run":Zero()})
    monkeypatch.setattr(ctl, "_measure", lambda: (1., .17, speed, True, 0.))
    monkeypatch.setattr(env, "_pitch", lambda: pitch)

    def advance(_):
        env.phase = (env.phase + env.dt/env.cfg.gait_period) % 1.

    monkeypatch.setattr(env, "step", advance)
    ctl.set_command([.55,0.,0.])
    ctl.set_command([0.,0.,0.])
    for _ in range(steps):
        assert ctl.run_stopping and ctl.state == "run"
        np.testing.assert_array_equal(env.command, [.31,0.,0.])
        ctl.set_command([0.,0.,0.])
        ctl.step()
    assert ctl.state == "walk" and ctl.run_stopping
    np.testing.assert_allclose(env.command, [.15,0.,0.])
    ctl.set_command([.1,0.,0.])
    assert not ctl.run_stopping
    np.testing.assert_array_equal(env.command, [.1,0.,0.])
    env.close()
