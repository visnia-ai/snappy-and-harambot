"""The robot-like options of the CPU env (zero errors, softer feet) and the walk's foot-lift and drift terms."""
import math

import mujoco
import numpy as np
import pytest

from mico.env import ACT_JOINTS, WALK_REWARDS, MicoWalkEnv, heading_yaw, robot_like, task_config

QUIET = dict(randomize=False, obs_noise=0.0, init_joint_noise=0.0, init_base_velocity=0.0, init_base_angvel=0.0)


def test_off_by_default():
    env = MicoWalkEnv(config=task_config("walk"))
    nominal = env.model.geom_solref[env.foot_geoms].copy()
    env.reset(seed=3)
    assert not env.zero_offset.any()
    assert np.array_equal(env.model.geom_solref[env.foot_geoms], nominal)
    assert "foot_clearance" not in WALK_REWARDS and "mean_velocity" not in WALK_REWARDS


def test_zero_error_moves_the_joint_not_the_reading():
    env = MicoWalkEnv(config=task_config("walk", zero_error=math.radians(1.0), **QUIET))
    obs, _ = env.reset(seed=1)
    off = env.zero_offset.copy()
    assert 0 < np.abs(off).max() <= math.radians(1.0) and np.abs(off).min() < np.abs(off).max()
    n = len(ACT_JOINTS)
    # the servo reads joint + offset: at reset it reads the start pose it holds, and the policy sees that reading
    q = env.data.qpos[env.act_qpos]
    assert np.allclose(env.targets, q + off)
    assert np.allclose(obs[9 : 9 + n], q + off - env.default_act, atol=1e-6)
    # the servo acts on its reading: holding joint + offset it pushes as a servo without the error holding the joint
    plain = MicoWalkEnv(config=task_config("walk", **QUIET))
    plain.reset(seed=1)
    env._physics_step(), plain._physics_step()
    assert np.allclose(env.data.ctrl[env.bam_act], plain.data.ctrl[plain.bam_act], atol=1e-9)
    env.reset(seed=1)
    env.targets = env.data.qpos[env.act_qpos].copy()  # asked for the joint angle itself: an error of one offset
    env._physics_step()
    assert not np.allclose(env.data.ctrl[env.bam_act], plain.data.ctrl[plain.bam_act], atol=1e-4)
    other = MicoWalkEnv(config=task_config("walk", zero_error=math.radians(1.0), **QUIET))
    other.reset(seed=2)
    assert not np.allclose(other.zero_offset, off)


def test_foot_solref_is_drawn_and_restored():
    env = MicoWalkEnv(config=task_config("walk", foot_solref=(0.05, 0.1), **QUIET))
    nominal = env._nominal["foot_solref"].copy()
    env.reset(seed=0)
    drawn = env.model.geom_solref[env.foot_geoms, 0]
    assert drawn[0] == drawn[1] and 0.05 <= drawn[0] <= 0.1
    env.set_config(task_config("walk", **QUIET))
    env.reset(seed=0)
    assert np.array_equal(env.model.geom_solref[env.foot_geoms], nominal)


def lift_env():
    cfg = task_config("walk", **QUIET)
    cfg.rewards.update(foot_clearance=-1.0, mean_velocity=-0.5)
    env = MicoWalkEnv(config=cfg)
    env.reset(seed=0)
    return env


def clearance(env, phase, command=(0.1, 0.0, 0.0), raise_left=0.0):
    env.command[:] = command
    env.phase = phase
    mujoco.mj_forward(env.model, env.data)
    env.data.site_xpos[env.foot_sites[0], 2] += raise_left
    return env._walk_terms(np.zeros(len(ACT_JOINTS)), np.ones(2, bool), 0)["foot_clearance"]


def test_foot_clearance_follows_the_gait_clock():
    env = lift_env()
    assert clearance(env, 0.75) == pytest.approx(1.0)  # left at mid swing, on the floor: short of all of it
    assert clearance(env, 0.25) == pytest.approx(1.0)  # right at mid swing
    assert clearance(env, 0.5) == pytest.approx(0.0, abs=1e-9)  # swing starts on the floor
    assert clearance(env, 0.75, raise_left=env.cfg.foot_clearance) == pytest.approx(0.0)
    assert clearance(env, 0.75, raise_left=env.cfg.foot_clearance / 2) == pytest.approx(0.25)
    assert clearance(env, 0.75, command=(0.0, 0.0, 0.0)) == 0.0  # standing: nothing asked


def test_mean_velocity_sees_slow_drift():
    env = lift_env()
    env.command[:] = (0.1, 0.0, 0.0)
    yaw = heading_yaw(env._base_rotation())
    c, s = math.cos(yaw), math.sin(yaw)
    value = 0.0
    for _ in range(200):  # walking as asked, drifting 0.02 m/s to the left
        fwd, left = 0.1, 0.02
        env.data.qvel[:] = 0.0
        env.data.qvel[0:2] = c * fwd - s * left, s * fwd + c * left
        value = env._walk_terms(np.zeros(len(ACT_JOINTS)), np.ones(2, bool), 0)["mean_velocity"]
    assert value == pytest.approx(1.0, rel=0.02)
    for _ in range(200):  # five times that: linear beyond 1, not capped
        env.data.qvel[:] = 0.0
        env.data.qvel[0:2] = c * 0.1 - s * 0.1, s * 0.1 + c * 0.1
        value = env._walk_terms(np.zeros(len(ACT_JOINTS)), np.ones(2, bool), 0)["mean_velocity"]
    assert value == pytest.approx(9.0, rel=0.02)
    env.reset(seed=0)
    assert not env.mean_vel_error.any()


def test_robot_like_config_runs():
    env = MicoWalkEnv(config=task_config("walk", **robot_like()))
    env.reset(seed=0)
    for _ in range(20):
        obs, reward, *_ = env.step(np.zeros(len(ACT_JOINTS)))
    assert np.isfinite(obs).all() and math.isfinite(reward)


def test_policies_tab_keeps_fitted_servo_timing_across_skills_and_resets(monkeypatch):
    from types import SimpleNamespace

    from mico.studio_adapter import MicoLiveSession, MicoRobot

    def action(_obs):
        return np.zeros(len(ACT_JOINTS))

    loaded = SimpleNamespace(
        act=action, model=SimpleNamespace(predict=lambda obs, **_: (action(obs), None)),
        norm=SimpleNamespace(normalize_obs=lambda obs: obs),
    )
    store = SimpleNamespace(
        load=lambda *_: loaded, best=lambda _: {"file": "checkpoint", "label": "test"},
        task=lambda run: run,
    )
    session = MicoLiveSession(MicoRobot(), store)

    def check_fitted():
        env = session.env
        for name, value in robot_like().items():
            assert getattr(env.cfg, name) == value
        timing = session.frame()["simulation_timing"]
        assert timing["body_controller"] and "current_limited" in timing
        assert timing["posture_budget_a"] == 20.
        assert timing["posture_setpoint_a"] == 12.
        assert timing["rate_hz"] == 50
        assert 8 <= timing["command_delay_ms"] <= 16
        assert 0 < np.abs(env.zero_offset).max() <= math.radians(1.0)
        assert np.all((0.02 <= env.model.geom_solref[env.foot_geoms, 0])
                      & (env.model.geom_solref[env.foot_geoms, 0] <= 0.12))

    check_fitted()
    np.testing.assert_array_equal(session.env.command, session.command)
    session.set_skills({"walk": "walk", "posture": "posture"})
    check_fitted()
    env = session.env
    before = env.targets.copy()
    delay = env.delay_substeps
    session.handle({"type": "sit"})
    assert env.cfg.task == "posture" and env.delay_substeps == delay
    check_fitted()

    sent = []
    physics_step = env._physics_step

    def record_targets():
        sent.append(env.targets.copy())
        physics_step()

    monkeypatch.setattr(env, "_physics_step", record_targets)
    assert session.step()["time"] == pytest.approx(0.02)
    np.testing.assert_array_equal(sent[:delay], np.tile(before, (delay, 1)))
    assert not np.array_equal(sent[delay], before)

    session.reset()
    check_fitted()
    session.handle({"type": "terrain", "terrain": "rough"})
    assert session.env.terrain_kind == "rough"
    check_fitted()

    session.handle({"type": "skills", "enabled": False})
    session.set_policy("posture", "checkpoint")
    session.reset()
    assert session.env.cfg.task == "posture"
    check_fitted()
