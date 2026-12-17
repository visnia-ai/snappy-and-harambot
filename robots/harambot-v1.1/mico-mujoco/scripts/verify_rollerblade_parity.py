"""Compare native CPU reward/observation with GPU algebra on identical physical states."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import mujoco
from mico.rollerblade import RollerbladeEnv,skating_config,reflect_command
from mico.rollerblade_mjx import RollerbladeMjx

env_class,gpu_class,config_factory=RollerbladeEnv,RollerbladeMjx,skating_config
if '--fast' in sys.argv:
    from mico.rollerblade_fast import FastRollerbladeEnv,fast_skating_config
    from mico.rollerblade_fast_mjx import FastRollerbladeMjx
    env_class,gpu_class,config_factory=FastRollerbladeEnv,FastRollerbladeMjx,fast_skating_config
cfg=config_factory(randomize=False,obs_noise=0,init_joint_noise=0,init_base_velocity=0,init_base_angvel=0)
cpu=env_class(cfg)
gpu=gpu_class(cfg,impl='warp',max_envs=1)
cpu.model=gpu.mj_model;cpu.data=mujoco.MjData(cpu.model)
cpu.reset(seed=4)
for angle,forward,support,turn in ((0.,.2,0.,.3),(.8,.2,0.,-.3),(2.,0.,0.,0.),(.8,.14,1.,.1),(.8,.14,-1.,-.1),(.8,.35,0.,.25),(2.,.36,0.,-.25)):
    cpu.data.qpos[3:7]=[1,0,0,0]
    for side in ('left','right'):
        for i in range(3):
            cpu.data.qpos[cpu.model.joint(f'{side}_wheel_{i}').qposadr[0]]=angle
    cpu.data.qvel[:]=0.;cpu.data.qvel[1]=-.2;cpu.data.qvel[cpu.wheel_dofs]=20.
    cpu.command=np.array([forward,support,turn]);cpu.phase=.25;cpu.goal=.75*support
    mujoco.mj_forward(cpu.model,cpu.data)
    d=cpu.data
    data=SimpleNamespace(**{k:jnp.asarray(getattr(d,k)) for k in ('qpos','qvel','xmat','cvel','subtree_com','geom_xpos','sensordata','actuator_force')})
    data.xmat=data.xmat.reshape(-1,3,3)
    info=dict(command=jnp.array(cpu.command),phase=jnp.asarray(cpu.phase),last_action=jnp.asarray(cpu.last_action),goal=jnp.asarray(cpu.goal))
    contact,_,undesired,_=cpu._contacts()
    probe=np.linspace(-.2,.2,19,dtype=np.float32)
    expected=probe[cpu.mirror_index]*cpu.mirror_sign if reflect_command(np,cpu.command) else probe
    np.testing.assert_allclose(expected,gpu.transform_action(jnp.asarray(probe),info),atol=1e-6)
    a=np.zeros(19)
    np.testing.assert_allclose(cpu._action_base(),gpu.modify_action_base(gpu.default_act,info),atol=1e-6)
    ct=cpu._walk_terms(a,contact,undesired)
    gt,next_info=gpu._walk_terms(data,info,jnp.asarray(a),jnp.asarray(contact),jnp.asarray(undesired))
    np.testing.assert_allclose(cpu.goal,next_info['goal'],atol=1e-6)
    for key in ct:
        np.testing.assert_allclose(ct[key],gt[key],atol=1e-5,rtol=1e-4,err_msg=key)
    np.testing.assert_allclose(cpu._obs(),gpu._obs(data,info,jax.random.PRNGKey(0)),atol=1e-5)
    assert ct['rolling_slip']<1e-7
print('PASS: CPU/GPU priors, support ramps, reflection, rewards and 69 observations match for turns, both support legs and idle; ideal rolling is unpenalized')
