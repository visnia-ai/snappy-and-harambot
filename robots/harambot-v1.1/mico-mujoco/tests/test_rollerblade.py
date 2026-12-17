"""Focused tests for the detachable v1.1 skating world (no design checklist)."""
import json
import mujoco
import numpy as np
from mico.rollerblade import CAD, ASSEMBLY_XML, SKATING_XML, SCENE_XML, RollerbladeEnv, skating_config
from mico.rollerblade_spec import AXLE_Z, SOLE_LIFT, WHEEL_RADIUS, WHEEL_Y


def test_accessories_park_separately_and_do_not_change_robot():
    base=mujoco.MjModel.from_xml_path(str(SCENE_XML))
    display=mujoco.MjModel.from_xml_path(str(ASSEMBLY_XML))
    assert display.nq==base.nq and display.nu==base.nu
    for s,x in (('left',.160),('right',.230)):
        b=display.body(f'{s}_rollerblade_display')
        assert b.parentid[0]==0 and b.jntnum[0]==0
        np.testing.assert_allclose(b.pos,[x,0,SOLE_LIFT*.001])
    np.testing.assert_array_equal(base.body_mass,display.body_mass[:base.nbody])


def test_attached_model_preserves_named_servo_keys_and_adds_only_passive_wheels():
    base=mujoco.MjModel.from_xml_path(str(SCENE_XML))
    skate=mujoco.MjModel.from_xml_path(str(SKATING_XML))
    assert skate.nq==base.nq+6 and skate.nu==base.nu==19
    for j in range(1,base.njnt):
        name=base.joint(j).name
        assert skate.key('walk_ready').qpos[skate.joint(name).qposadr[0]]==base.key('walk_ready').qpos[base.jnt_qposadr[j]]
    mass=sum(p['mass'] for p in json.loads((CAD/'parts.json').read_text()))
    assert np.isclose(skate.body_mass.sum()-base.body_mass.sum(),2*mass,rtol=2e-5)
    data = mujoco.MjData(skate)
    mujoco.mj_forward(skate, data)
    for s in ('left','right'):
        assert skate.body(skate.body(f'{s}_skate').parentid[0]).name==f'{s}_foot'
        foot_axes = data.body(f'{s}_foot').xmat.reshape(3, 3)
        skate_center = data.body(f'{s}_skate').xpos
        for i, y in enumerate(WHEEL_Y):
            j=skate.joint(f'{s}_wheel_{i}')
            assert not j.limited[0]
            assert j.id not in skate.actuator_trnid[:,0]
            wheel = data.body(f'{s}_wheel_{i}').xpos
            np.testing.assert_allclose(foot_axes.T @ (wheel - skate_center), [0, y*.001, AXLE_Z*.001], atol=1e-10)
            np.testing.assert_allclose(foot_axes.T @ data.xaxis[j.id], [1, 0, 0], atol=1e-10)


def test_wheels_roll_under_forward_motion_and_contacts_count_as_feet():
    env=RollerbladeEnv(skating_config(randomize=False,obs_noise=0,init_joint_noise=0,
                                    init_base_velocity=0,init_base_angvel=0))
    obs,_=env.reset(seed=0)
    assert obs.shape==(69,) and env.action_space.shape==(19,)
    assert len(env.studio_qpos())==26
    R=env._base_rotation()
    env.data.qvel[:3]=-.2*R[:,1]
    for _ in range(10):
        obs,reward,_,_,_=env.step(np.zeros(19))
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
    assert np.mean(np.abs(env.data.qvel[env.wheel_dofs]))>2.
    assert env._contacts()[0].any()
    assert all(env._geom_kind[g] in (1,2) for g in env.wheel_geoms)


def test_adapter_routes_skating_without_changing_skill_controller():
    from mico.studio_adapter import MicoRobot
    r=MicoRobot()
    assert 'rollerblade' in [t.id for t in r.tasks]
    assert 'rollerblade' not in r.skill_tasks
    e=r.make_env('rollerblade',5,False,[.2,0,0]);e.reset(seed=1)
    assert isinstance(e,RollerbladeEnv) and len(r.qpos(e))==26
    assert set(r.frame_info(e)['body_poses'])=={'left_rollerblade_display','right_rollerblade_display'}
    r.set_command(e,[-.2,.2,1.])
    np.testing.assert_allclose(e.command,[0,0,0])
    r.set_command(e,[.4,0,-.6])
    np.testing.assert_allclose(e.command,[.18,0,-.35])


def test_speed_feedback_and_rolling_slip_are_independent_of_wheel_angle():
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0,init_joint_noise=0,
                                  init_base_velocity=0,init_base_angvel=0))
    e.reset(seed=0)
    e.data.qpos[3:7]=[1,0,0,0]
    e.data.qvel[:]=0;e.data.qvel[1]=-.2;e.data.qvel[e.wheel_dofs]=20.
    values=[]
    for angle in (0.,.8,2.):
        for side in ('left','right'):
            for i in range(3):
                e.data.qpos[e.model.joint(f'{side}_wheel_{i}').qposadr[0]]=angle
        mujoco.mj_forward(e.model,e.data)
        values.append(e._walk_terms(np.zeros(19),e._contacts()[0],0)['rolling_slip'])
        assert np.isclose(e._obs()[-1],.8)
    assert max(values)<1e-7


def test_skating_reflection_is_involutive_and_idle_has_no_gait_cycle():
    from mico.rollerblade import mirror_observation
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0))
    o=np.arange(69,dtype=np.float32)
    reflected=mirror_observation(np,o,e.mirror_index,e.mirror_sign)
    np.testing.assert_array_equal(mirror_observation(np,reflected,e.mirror_index,e.mirror_sign),o)
    np.testing.assert_array_equal(e.mirror_sign[:10],-np.ones(10))
    np.testing.assert_array_equal(reflected[:9],o[:9]*[1,-1,-1,-1,1,1,1,-1,-1])
    e.fixed_command=np.zeros(3);e.reset(seed=3);e.phase=.3
    np.testing.assert_allclose(e._obs()[-3:-1],[0,1])


def test_equipment_routes_automatically_and_restores_barefoot_skills(tmp_path):
    from mico.studio_adapter import MicoRobot, MicoLiveSession
    robot = MicoRobot()
    robot.root = tmp_path
    robot.runs_dir.mkdir()
    (robot.runs_dir / 'default_policies.json').write_text(json.dumps({'walk': 'old_walk'}))
    assert robot.studio_runs() == {'walk': 'old_walk'}
    picks = {'rollerblade_' + role: 'new_' + role for role in ('normal', 'arc', 'fast', 'brake')}
    (robot.runs_dir / 'studio_policies.json').write_text(json.dumps(dict(picks, walk='bare_walk')))
    fast = robot.runs_dir / 'new_fast'
    fast.mkdir()
    (fast / 'approval.json').write_text(json.dumps({'passed': True, 'max_forward_speed': .35}))
    for name in ('model.zip', 'vecnormalize.pkl'):
        (fast / name).touch()
    loaded = []
    class Zero:
        model = norm = None
        def act(self,obs): return np.zeros(19)
    class Store:
        def best(self,run): return {'file':'model.zip','label':'final'}
        def task(self,run): return 'walk' if run=='bare_walk' else 'rollerblade'
        def load(self,run,file):
            loaded.append(run)
            return Zero()
    s=MicoLiveSession(robot,Store())
    s.set_skills({'walk':'bare_walk'})
    s.handle({'type':'equipment','id':'rollerblades','equipped':True})
    assert s.skills is None and isinstance(s.env,RollerbladeEnv)
    assert loaded == ['bare_walk', *picks.values()]
    assert not s.frame()['simulation_timing']['body_controller']
    assert 8 <= s.frame()['simulation_timing']['command_delay_ms'] <= 16
    assert s.skating.brake is not None  # main equipment path must load the braking actor too
    assert s.frame()['equipment']['rollerblades']
    s.handle({'type':'skate_support','leg':'left'})
    s.set_command([.22,0,.6])
    np.testing.assert_allclose(s.env.command,[.14,1.,0.])
    s.handle({'type':'skate_support','leg':'right'})
    s.set_skills({'walk':'bare_walk'})  # delayed picks cannot take skates off
    assert s.equipped and s.env.command[1]==-1
    s.set_policy('bare_walk','model.zip')  # delayed individual picks also cannot override equipment
    assert s.task=='rollerblade'
    s.reset()
    assert s.env.skating_speed_limit == .35
    assert not s.frame()['simulation_timing']['body_controller']
    assert 8 <= s.frame()['simulation_timing']['command_delay_ms'] <= 16
    assert s.support_leg==-1 and s.env.command[1]==-1
    s.set_command([0,0,0])
    assert s.env.command[1]==0 and s.support_leg==-1
    s.handle({'type':'equipment','id':'rollerblades','equipped':False})
    assert s.skills is not None and not isinstance(s.env,RollerbladeEnv)
    assert s.frame()['simulation_timing']['body_controller']
    assert not s.frame()['equipment']['rollerblades']


def test_skate_stride_starts_at_a_consistent_phase_only_from_rest():
    from mico.rollerblade_policy import RollerbladeController

    class Zero:
        def act(self, obs): return np.zeros(19)

    c=RollerbladeController(Zero(),Zero())
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0))
    e.fixed_command=np.zeros(3)
    obs,_=e.reset(seed=7)
    obs[-1]=0.
    e.phase=.72
    c.act(obs,e)
    e.fixed_command=np.array([.18,0.,0.])
    c.act(obs,e)
    assert e.phase==.875
    e.phase=.13
    c.act(obs,e)
    assert e.phase==.13
    e.fixed_command=np.zeros(3)
    c.act(obs,e)
    obs[-1]=.8
    e.fixed_command=np.array([.18,0.,0.])
    c.act(obs,e)
    assert e.phase==.13
    e.close()


def test_skating_controller_keeps_arc_balance_until_both_skates_are_lowered():
    from mico.rollerblade_policy import RollerbladeController
    class Constant:
        def __init__(self,value): self.value=value
        def act(self,obs): return self.value
    c=RollerbladeController(Constant(0),Constant(1))
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0))
    e.fixed_command=np.array([.18,0.,.35]);e.reset(seed=1)
    assert c.act(None,e)==1
    np.testing.assert_allclose(e.command,[.18,0.,0.])
    np.testing.assert_allclose(e.fixed_command,[.18,0.,.35])
    e.data.time=3.
    assert c.act(None,e)==0
    assert e.command[2]==.35
    e.fixed_command[1]=1
    assert c.act(None,e)==1
    for sign in (-1.,1.):
        e.fixed_command[1]=sign
        for goal, command in [(0., .51), (.25, .755), (.50, 1.)]:
            e.goal=sign*goal
            assert c.act(None,e)==1
            np.testing.assert_allclose(e.command[1],sign*command)
            assert e.fixed_command[1]==sign
    e.fixed_command[1]=0;e.goal=.25
    assert c.act(None,e)==1
    e.goal=0.
    assert c.act(None,e)==0
    e.reset(seed=2)
    assert c.act(None,e)==1


def test_single_support_reward_requires_lifted_opposite_wheels():
    from mico.rollerblade import support_terms, reflect_command
    for leg,contact,height in [(1,[1.,0.],[0.,.025]),(-1,[0.,1.],[.025,0.])]:
        cmd=np.array([.15,leg,0.])
        good=support_terms(np,cmd,np.array(contact),np.array(height))
        assert good=={'single_support':1.,'double_support':0.,'lift':1.}
        assert support_terms(np,cmd,np.ones(2),np.zeros(2))=={'single_support':0.,'double_support':1.,'lift':0.}
        assert reflect_command(np,cmd)==(leg<0)


def test_balanced_curriculum_starts_never_replace_live_one_leg_transition():
    from mico.rollerblade import balanced_skating_starts
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0))
    poses=balanced_skating_starts(e.model)
    for side,q in enumerate(poses):
        assert np.all(q[e.act_qpos]>=e.ctrl_lo) and np.all(q[e.act_qpos]<=e.ctrl_hi)
        e.data.qpos[:]=q;mujoco.mj_forward(e.model,e.data)
        heights=(e.data.geom_xpos[e.wheel_geoms,2].reshape(2,3)-WHEEL_RADIUS*.001).min(axis=1)
        assert heights[1-side]>.019
        assert abs(heights[side])<.001
    e.fixed_command=np.array([.14,1.,0.]);e.reset(seed=1)
    assert e.goal==0.  # live/evaluation always enters from both legs
    base=e._action_base().copy()
    e.step(np.zeros(19))
    assert np.max(np.abs(e._action_base()-base))<.02
    assert np.max(np.abs(e.data.xfrc_applied))==0.


def test_skating_rejects_hand_or_chassis_support_even_with_wheel_contacts():
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0))
    e.reset(seed=0)
    e.data.qpos[:]=e.keyframes['all_fours']
    e.data.qpos[2]-=SOLE_LIFT*.001+.001
    mujoco.mj_forward(e.model,e.data)
    contact,fatal,undesired,_=e._contacts()
    assert contact.any() and undesired>0
    assert fatal  # a lifted skate cannot hide palm/chassis floor support


def test_yellow_boot_fairings_touching_floor_are_not_wheel_support():
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0))
    e.reset(seed=0)
    geoms=[e.model.geom(f'{side}_skate_fairing_collision_{i}').id
           for side in ('left','right') for i in range(2)]
    assert all(e._geom_kind[g]==4 for g in geoms)
    # Isolate real fairing/floor contacts so a palm or wheel cannot mask an
    # incorrectly classified boot contact.
    e.model.geom_contype[:]=0;e.model.geom_conaffinity[:]=0
    floor=e.model.geom('floor').id
    e.model.geom_contype[floor]=1;e.model.geom_conaffinity[floor]=2
    e.model.geom_contype[geoms]=2;e.model.geom_conaffinity[geoms]=1
    low=[]
    for g in geoms:
        mesh=e.model.geom_dataid[g]
        first,count=e.model.mesh_vertadr[mesh],e.model.mesh_vertnum[mesh]
        points=e.model.mesh_vert[first:first+count]@e.data.geom_xmat[g].reshape(3,3).T+e.data.geom_xpos[g]
        low.append(points[:,2].min())
    e.data.qpos[2]-=min(low)+.001
    mujoco.mj_forward(e.model,e.data)
    contact,fatal,undesired,_=e._contacts()
    assert e.data.ncon>0 and not contact.any()
    assert fatal and undesired>0


def test_faster_curriculum_keeps_both_legs_and_extends_only_high_speed_strokes():
    from mico.rollerblade import skating_offset
    from mico.rollerblade_fast import FastRollerbladeEnv
    e=FastRollerbladeEnv()
    e.reset(seed=12)
    for _ in range(40):
        e._sample_command()
        assert e.command[1]==0 and 0<=e.command[0]<=.36
    slow=skating_offset(np,0.,np.array([.18,0.,0.]))
    fast=skating_offset(np,0.,np.array([.35,0.,0.]))
    assert slow[0]==-.3 and slow[5]==.3
    assert abs(fast[0])>1.8*abs(slow[0])
    assert np.max(np.abs(fast))<.65


def test_fast_equipment_speed_requires_a_passing_review_and_both_policy_files(tmp_path):
    from mico.rollerblade_policy import FAST_RUN, approved_fast_speed
    d=tmp_path/FAST_RUN;d.mkdir()
    (d/'approval.json').write_text(json.dumps({'passed':True,'max_forward_speed':.35}))
    assert approved_fast_speed(tmp_path)==.18
    for name in ('model.zip','vecnormalize.pkl'):(d/name).write_bytes(b'test')
    assert approved_fast_speed(tmp_path)==.35
    (d/'approval.json').write_text(json.dumps({'passed':False,'max_forward_speed':.35}))
    assert approved_fast_speed(tmp_path)==.18


def test_fast_handover_brakes_before_single_support_and_lowers_before_accelerating():
    from mico.env import heading_yaw
    from mico.rollerblade_policy import RollerbladeController
    class Constant:
        def __init__(self,value):self.value=value
        def act(self,obs):return self.value
    c=RollerbladeController(Constant(0),Constant(1),Constant(2))
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0))
    e.fixed_command=np.array([.35,0.,0.]);e.reset(seed=3)
    assert c.act(e._obs(),e)==1 and e.command[0]==.18
    e.data.time=4.
    assert c.act(e._obs(),e)==2
    yaw=heading_yaw(e._base_rotation())
    def velocity(speed):e.data.qvel[:3]=speed*np.array([np.cos(yaw),np.sin(yaw),0.])
    velocity(.3);e.fixed_command=np.zeros(3)
    assert c.act(e._obs(),e)==0
    np.testing.assert_allclose(e.command,[.14,0,0])
    np.testing.assert_allclose(e.fixed_command,[0,0,0])
    e.data.time=6.1;velocity(.1);c.act(e._obs(),e)
    np.testing.assert_allclose(e.command,[0,0,0])
    e.data.time=7.;velocity(.3);e.fixed_command=np.array([.14,1.,0.])
    assert c.act(e._obs(),e)==2 and e.command[1]==0
    velocity(.15);e.data.time=9.6
    assert c.act(e._obs(),e)==1 and .5<e.command[1]<1
    e.goal=1.;e.data.time=10.;e.fixed_command=np.array([.35,0.,.25])
    assert c.act(e._obs(),e)==1
    np.testing.assert_allclose(e.command,[.14,0,0])
    e.goal=0.;e.data.time=12.6
    assert c.act(e._obs(),e)==2 and e.command[0]<.2
    assert np.max(np.abs(e.data.xfrc_applied))==0.


def test_trained_brake_uses_zero_target_and_preserves_turn_and_one_leg_routes():
    from mico.env import heading_yaw
    from mico.rollerblade_policy import RollerbladeController
    class Constant:
        def __init__(self,value): self.value=value
        def act(self,obs): return self.value
    c=RollerbladeController(Constant(0),Constant(1),Constant(2),Constant(3))
    e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0))
    e.fixed_command=np.array([.35,0.,0.]);e.reset(seed=3)
    c.act(e._obs(),e);e.data.time=4.
    yaw=heading_yaw(e._base_rotation())
    def velocity(speed): e.data.qvel[:3]=speed*np.array([np.cos(yaw),np.sin(yaw),0.])
    velocity(.35);e.fixed_command=np.zeros(3)
    assert c.act(e._obs(),e)==3
    np.testing.assert_array_equal(e.command,np.zeros(3))
    velocity(0.);e.data.time=8.
    assert c.act(e._obs(),e)==3  # hold the stop without a policy discontinuity
    for turn in (-.25,.25):
        e.fixed_command=np.array([.3,0.,turn]);c.act(e._obs(),e);e.data.time+=3.
        assert c.act(e._obs(),e)==2 and e.command[2]==turn
    velocity(.3);e.fixed_command=np.array([.14,1.,0.])
    assert c.act(e._obs(),e)==3
    np.testing.assert_array_equal(e.command,np.zeros(3))
    velocity(0.);e.data.time+=3.
    assert c.act(e._obs(),e)==3 and e.command[1]==0.
    e.data.time+=.3
    assert c.act(e._obs(),e)==3 and e.command[1]==0.
    e.data.time+=.6
    assert c.act(e._obs(),e)==1 and e.command[1]==0.
    e.data.time+=1.5
    assert c.act(e._obs(),e)==1 and .5<e.command[1]<1
    e.goal=1.;e.fixed_command=np.zeros(3)
    assert c.act(e._obs(),e)==1
    np.testing.assert_allclose(e.command,[.14,0.,0.])
    e.goal=0.
    velocity(.1)
    assert c.act(e._obs(),e)==3
    assert np.max(np.abs(e.data.xfrc_applied))==0.
