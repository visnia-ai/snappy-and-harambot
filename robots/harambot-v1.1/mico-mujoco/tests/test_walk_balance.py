"""Training-only balance rewards keep the existing actor and other skills intact."""
from types import SimpleNamespace
import mujoco
import numpy as np
import pytest
from mico.env import MicoWalkEnv, task_config


def balance_env():
    cfg = task_config('walk', terrain='flat', randomize=False, obs_noise=0.)
    cfg.rewards.update(rearward_com=-.75, backward_lean=-6.)
    env = MicoWalkEnv(config=cfg)
    env.reset(seed=0)
    return env


def terms(env, speed=.12, com_offset=-.025, pitch=-.15, yaw=0.):
    env.command[:] = [speed, 0., 0.]
    # Place a known orientation and COM relative to the actual foot midpoint.
    qpitch = np.array([np.cos(pitch/2), np.sin(pitch/2), 0., 0.])
    qyaw = np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)])
    mujoco.mju_mulQuat(env.data.qpos[3:7], qyaw, qpitch)
    mujoco.mj_forward(env.model, env.data)
    forward = -env._base_rotation()[:,1].copy(); forward[2] = 0.; forward /= np.linalg.norm(forward)
    desired = env.data.geom_xpos[env.foot_geoms].mean(axis=0) + com_offset*forward
    env.data.xipos[env.robot_body_ids] += desired - env.robot_com()
    return env._walk_terms(np.zeros(19), np.zeros(2, bool), 0)


def test_balance_sign_yaw_and_command_gating():
    e = balance_env()
    base = terms(e)
    assert base['rearward_com'] == pytest.approx(.64)
    assert base['backward_lean'] == pytest.approx(np.sin(.15)**2)
    rotated = terms(e, yaw=1.7)
    for key in ('rearward_com', 'backward_lean'):
        assert rotated[key] == pytest.approx(base[key])
        assert terms(e, speed=0.)[key] == 0.
        assert terms(e, speed=-.1)[key] == 0.
        assert terms(e, com_offset=.01, pitch=.1)[key] == 0.
    assert terms(e, com_offset=-.5)['rearward_com'] == 4.
    e.close()


def test_balance_rewards_do_not_change_actor_inputs_or_targets():
    e = balance_env()
    before = e._obs().copy()
    action = np.linspace(-.2, .2, 19)
    e.apply_action(action)
    target = e.targets.copy()
    e.cfg.rewards.pop('rearward_com'); e.cfg.rewards.pop('backward_lean')
    np.testing.assert_array_equal(e._obs(), before)
    assert before.shape == (69,)
    e.apply_action(action)
    np.testing.assert_array_equal(e.targets, target)
    e.close()


def test_cpu_gpu_balance_reward_parity():
    pytest.importorskip('brax')
    import jax.numpy as jnp
    from mico.mjx_env import MicoWalkMjx
    e = balance_env()
    # Compare reward algebra on identical kinematics, without GPU integration drift.
    proxy = SimpleNamespace(cfg=e.cfg, torso_id=e.torso_id, foot_geoms=e.foot_geoms,
        robot_body_ids=jnp.asarray(e.robot_body_ids), robot_body_mass=jnp.asarray(e.model.body_mass[e.robot_body_ids]),
        leg_qpos=e.leg_qpos, default_leg=e.default_leg, act_ids=e.act_ids,
        force_max=e.force_max, style_qpos=e.style_qpos, leg_qvel=e.leg_qvel,
        hip_roll_idx=e.hip_roll_idx, base_height_target=e.base_height_target, dt=e.dt,
        _site_velocity=lambda data, i: jnp.zeros(6))
    nominal_mass = e.model.body_mass[e.torso_id]
    for speed, offset, pitch, yaw, mass_scale in ((.12,-.025,-.15,0.,1.), (.22,-.05,-.2,1.7,1.15), (0.,-.1,-.3,0.,.9), (-.1,-.1,-.3,0.,1.), (.12,.01,.1,0.,1.)):
        e.model.body_mass[e.torso_id] = nominal_mass * mass_scale
        cpu = terms(e, speed, offset, pitch, yaw)
        data = SimpleNamespace(**{k:jnp.asarray(getattr(e.data,k)) for k in
            ('xmat','qvel','qpos','actuator_force','xipos','geom_xpos')})
        data.xmat = data.xmat.reshape(-1,3,3)
        info = dict(command=jnp.asarray(e.command), phase=jnp.array(e.phase), dr={'mass_scale':jnp.array(mass_scale)},
            feet_air_time=jnp.zeros(2), last_contact=jnp.zeros(2,bool),
            style_ref=jnp.asarray(e.style_ref), last_action=jnp.asarray(e.last_action))
        gpu,_ = MicoWalkMjx._walk_terms(proxy,data,info,jnp.zeros(19),jnp.zeros(2,bool),jnp.array(0))
        for key in ('rearward_com','backward_lean'):
            assert float(gpu[key]) == pytest.approx(cpu[key], abs=2e-6)
    e.close()


def test_randomized_com_is_translation_invariant_and_excludes_external_bodies():
    from mico.football import place_ball
    e = MicoWalkEnv(config=task_config('walk', terrain='rough', terrain_random_starts=True))
    e.reset(seed=10300)
    com = e.robot_com()
    translation = np.array([7., -4., .2])
    e.data.qpos[:3] += translation
    mujoco.mj_forward(e.model, e.data)
    np.testing.assert_allclose(e.robot_com(), com+translation, atol=1e-12)
    place_ball(e)
    before = e.robot_com()
    e.model.body_mass[e.model.body('practice_ball').id] *= 1000
    mujoco.mj_forward(e.model, e.data)
    np.testing.assert_allclose(e.robot_com(), before, atol=1e-12)
    e.close()
