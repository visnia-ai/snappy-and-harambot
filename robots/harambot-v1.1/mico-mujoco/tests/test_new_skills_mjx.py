"""CPU/GPU parity of the new task definitions at identical physical states."""
import numpy as np
import pytest
jax=pytest.importorskip('jax')
pytest.importorskip('brax')
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from mico.env import MicoWalkEnv,task_config
from mico.mjx_env import MicoWalkMjx

@pytest.mark.parametrize('task',['dance','kick','recovery','reverse_somersault','chest_beat'])
def test_reward_observation_and_action_parity(task):
    cfg=task_config(task,randomize=False,obs_noise=0.,servo='position')
    cpu=MicoWalkEnv(config=cfg);gpu=MicoWalkMjx(config=cfg)
    cpu.reset(seed=1)
    for frac in (.0,.35,.9,1.2):
        cpu.ref_t=frac*cpu.ref_duration
        cpu.data.qpos[:]=cpu.ref_qpos[cpu._ref_index()]
        mujoco.mj_forward(cpu.model,cpu.data)
        cpu.phase=cpu._pushup_phase() if task=='dance' else .2
        cpu.last_action=np.zeros(19);cpu.command=np.zeros(3);cpu.goal=0;cpu.rotation=0.;cpu.pitch=cpu._pitch()
        data=mjx.forward(gpu.sys, mjx.put_data(gpu.mj_model,cpu.data))
        info=dict(ref_t=jnp.float32(cpu.ref_t),phase=jnp.float32(cpu.phase),last_action=jnp.zeros(19),
                  command=jnp.zeros(3),goal=jnp.int32(0),pitch=jnp.float32(cpu.pitch),rotation=jnp.float32(0))
        np.testing.assert_allclose(cpu._obs(),gpu._obs(data,info,jax.random.PRNGKey(0)),atol=2e-5)
        action=np.full(19,.02)
        if task=='reverse_somersault':
            ct,cd=cpu._somersault_terms(action);gt,_,gd=gpu._somersault_terms(data,info,jnp.asarray(action))
        else:
            contact=cpu._contacts()[0]
            ct,cd=cpu._motion_terms(action,contact);gt,gd=gpu._motion_terms(data,info,jnp.asarray(action),jnp.asarray(contact))
        assert ct.keys()==gt.keys()
        for key in ct: np.testing.assert_allclose(ct[key],gt[key],atol=2e-5,rtol=2e-4,err_msg=key)
        assert bool(cd)==bool(gd)
