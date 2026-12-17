"""A repetition must move physically, retain support, wrap smoothly and hand off at the top."""
import mujoco
import numpy as np
from mico.env import MicoWalkEnv, task_config
from mico.skills import SkillController, make_sim


def nominal():
    return MicoWalkEnv(config=task_config('pushup', randomize=False, obs_noise=0., init_joint_noise=0.,
                                        init_base_velocity=0., init_base_angvel=0., init_states=(('fours', 1.),)))


def test_zero_residual_completes_real_repetitions_with_four_supports():
    e = nominal()
    e.reset(seed=0)
    heights, support, angles = [], [], []
    for _ in range(e.max_steps):
        obs, _, ended, _, _ = e.step(np.zeros(e.action_space.shape))
        assert not ended
        assert np.isfinite(obs).all()
        np.testing.assert_allclose(e.phase, e._pushup_phase(), atol=1e-8)
        heights.append(e.data.qpos[2])
        support.append(e._contacts(hands=True)[0])
        if e.ref_t >= e.ref_intro_steps * e.dt + e.ref_cycle_duration:
            up = e.data.geom_xmat[e.hand_geoms].reshape(2, 3, 3)[:, 2, 2]
            angles.append(np.rad2deg(np.arccos(np.clip(up, -1., 1.))))
            for side in ('left', 'right'):
                for joint in ('knee', 'hip_pitch'):
                    assert abs(e.data.qpos[e.model.joint(side + '_' + joint).qposadr[0]]) < np.deg2rad(8)
    start = e.ref_intro_steps + round(e.ref_cycle_duration / e.dt)
    steps = round(e.ref_cycle_duration / e.dt)
    for cycle in np.asarray(heights)[start:start + 3 * steps].reshape(3, steps):
        assert np.ptp(cycle) > .018
    assert np.min(np.mean(support[start:], axis=0)) > .95
    assert np.max(angles) < 5.


def test_phase_wraps_and_standing_still_does_not_satisfy_the_bottom_target():
    e = nominal()
    e.reset(seed=0)
    e.ref_t = e.ref_intro_steps * e.dt
    top, obs = e._action_base().copy(), e._obs().copy()
    e.ref_t += 3. * e.ref_cycle_duration
    np.testing.assert_allclose(e._action_base(), top)
    np.testing.assert_allclose(e._obs()[-1], obs[-1], atol=1e-6)
    assert e._ref_index() == e.ref_intro_steps
    e.ref_t = e.ref_intro_steps * e.dt + e.ref_cycle_duration / 2
    wrong = e._getup_terms(np.zeros(e.action_space.shape))[0]['track_height']
    e.data.qpos[:] = e.ref_qpos[e._ref_index()]
    mujoco.mj_forward(e.model, e.data)
    right = e._getup_terms(np.zeros(e.action_space.shape))[0]['track_height']
    assert right > wrong + .8


def test_three_repetitions_return_to_fours_without_a_getup_policy():
    class Zero:
        def __init__(self, task): self.task = task
        def act(self, obs): return np.zeros(19)

    e = make_sim()
    ctl = SkillController(e, {t: Zero(t) for t in ('walk', 'knuckle_walk', 'pushup')})
    e.data.qpos[:] = e.fours[0]
    e.data.qvel[:] = 0
    mujoco.mj_forward(e.model, e.data)
    ctl._enter('fours')
    ctl.pushup()
    assert ctl.state == 'pushup' and e.phase == -1.
    for _ in range(555): ctl.step()
    assert ctl.state == 'fours'


def test_crouched_or_edge_supported_pose_loses_form_rewards():
    e = nominal()
    e.reset(seed=0)
    e.ref_t = e.ref_intro_steps * e.dt
    e.data.qpos[:] = e.ref_qpos[e._ref_index()]
    mujoco.mj_forward(e.model, e.data)
    action = np.zeros(e.action_space.shape)
    good = e._pushup_terms(action, np.ones(4, dtype=bool), False)[0]
    e.data.qpos[e.model.joint('left_knee').qposadr[0]] = -.8
    e.data.qpos[e.model.joint('left_elbow').qposadr[0]] += .4
    mujoco.mj_forward(e.model, e.data)
    bad = e._pushup_terms(action, np.ones(4, dtype=bool), False)[0]
    assert good['flat_hands'] > bad['flat_hands'] + .9
    assert good['straight_legs'] > bad['straight_legs'] + .9
