"""New skills retain physical state at handover and share training/runtime semantics."""
import numpy as np
import mujoco
import pytest
from mico.env import MicoWalkEnv, task_config
from mico.skills import SkillController, make_sim

@pytest.mark.parametrize('task', ['reverse_somersault','recovery','dance','kick','chest_beat'])
def test_reference_and_finite_rollout(task):
    e=MicoWalkEnv(config=task_config(task,randomize=False,obs_noise=0))
    e.reset(seed=3)
    assert task not in e.reference_problems
    for _ in range(10):
        obs,r,_,_,_=e.step(np.zeros(19))
        assert np.isfinite(obs).all() and np.isfinite(r)
    assert e.observation_space.shape == (69,)


def test_reverse_rewards_backward_rotation_only():
    e=MicoWalkEnv(config=task_config('reverse_somersault',randomize=False))
    e.reset(seed=1)
    e.rotation=0
    e.pitch=e._pitch()+.1
    assert e._somersault_terms(np.zeros(19))[0]['rotation'] > 0
    e.pitch=e._pitch()-.1
    assert e._somersault_terms(np.zeros(19))[0]['rotation'] < 0
    assert e.ref_turned[-1] < -6


def test_dance_loops_and_has_real_motion():
    e=MicoWalkEnv(config=task_config('dance',randomize=False))
    e.reset(seed=0)
    e.ref_t=0
    a=e._action_base().copy()
    e.ref_t=e.ref_duration
    np.testing.assert_allclose(a,e._action_base())
    assert np.ptp(e.ref_act,axis=0).max() > .4


def test_recovery_starts_from_fours_without_replaying_plank():
    e=MicoWalkEnv(config=task_config('recovery',init_states=(('fours',1.),), randomize=False))
    e.reset(seed=0)
    assert e.ref_t > 1.5


def test_skill_requests_preserve_physics_and_missing_policies_are_ignored():
    class Zero:
        def act(self,obs): return np.zeros(19)
    e=make_sim()
    ctl=SkillController(e,{t:Zero() for t in ('walk','dance','kick','reverse_somersault','recovery','knuckle_walk')})
    for task in ('dance','kick','reverse_somersault'):
        ctl._enter('stand'); q=e.data.qpos.copy(); v=e.data.qvel.copy()
        getattr(ctl,task)()
        assert ctl.state==task
        np.testing.assert_array_equal(e.data.qpos,q)
        np.testing.assert_array_equal(e.data.qvel,v)
    ctl._enter('fours'); ctl.stand()
    assert ctl.task_of(ctl.state)=='recovery'


@pytest.mark.parametrize("terrain", ["flat", "rough", "soft", "obstacles"])
def test_kick_balance_only_corrects_uneven_ground_and_bounds_servo_offsets(terrain):
    class Zero:
        def act(self, obs):
            return np.zeros(19)

    env = make_sim(terrain=terrain, hardware_fitted=True)
    ctl = SkillController(env, {"walk": Zero(), "kick": Zero()})
    ctl.kick()
    env.data.qvel[3:5] = [40., -40.]
    action = np.zeros(19)
    correction = ctl._balance(action) * env.action_scales
    np.testing.assert_array_equal(action, np.zeros(19))
    if terrain == "rough":
        np.testing.assert_allclose(correction[:5], [0., -.05, -.06, 0., .06])
        np.testing.assert_allclose(correction[5:10], [0., -.05, .06, 0., -.06])
        np.testing.assert_array_equal(correction[10:], np.zeros(9))
    else:
        np.testing.assert_array_equal(correction, np.zeros(19))
    env.close()


def test_ball_preserves_robot_state_and_supports_policy_switches():
    from mico.football import place_ball
    e=make_sim()
    q=e.data.qpos.copy();v=e.data.qvel.copy()
    ball,adr,_=place_ball(e)
    np.testing.assert_array_equal(e.data.qpos[:adr],q)
    np.testing.assert_array_equal(e.data.qvel[:len(v)],v)
    assert e.model.nq == len(q)+7
    assert e.model.geom('ball').size[0] == .035
    for task in ('kick','recovery','getup','walk'):
        e.set_config(task_config(task,randomize=False))
        assert np.isfinite(e._obs()).all()
        e.step(np.zeros(19))
    place_ball(e)  # reuses the same sphere, no repeated bodies
    assert e.model.nq == len(q)+7
    e.set_config(task_config('kick',randomize=True,init_states=(('walk_ready',1.),)))
    e.reset(seed=0)
    assert e.data.qpos.shape == (len(q)+7,)

    e.set_config(task_config('getup',randomize=False,init_states=(('fallen',1.),)))
    e.reset(seed=0)
    assert e.data.qpos.shape == (len(q)+7,)


def test_chest_reference_has_six_alternating_strokes_and_returns_home():
    import mujoco
    from scipy.signal import find_peaks
    e=MicoWalkEnv(config=task_config('chest_beat',randomize=False))
    distances=[]
    for q in e.ref_qpos:
        e.data.qpos[:]=q;mujoco.mj_forward(e.model,e.data)
        distances.append([mujoco.mj_geomDistance(e.model,e.data,int(g),e.model.geom('torso_collision').id,1.,None) for g in e.hand_geoms])
    window=np.array(distances)[35:193]
    peaks=[find_peaks(-window[:,side],prominence=.012,distance=17)[0] for side in range(2)]
    assert [len(p) for p in peaks]==[3,3]
    order=sorted([(i,side) for side,p in enumerate(peaks) for i in p])
    assert [s for _,s in order]==[0,1,0,1,0,1]
    np.testing.assert_allclose(e.ref_qpos[-1][e.act_qpos],e.ref_qpos[0][e.act_qpos],atol=.002)
    assert np.min(window)>=0  # the reference does not interpenetrate the chest
