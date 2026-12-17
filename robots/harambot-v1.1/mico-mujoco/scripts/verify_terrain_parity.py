"""Bounded CPU/Warp dynamics comparison for all terrain contacts (requires GPU)."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import jax,jax.numpy as jp,mujoco,numpy as np
from mico.env import MicoWalkEnv,task_config
from mico.mjx_env import MicoWalkMjx
from mico.terrain import apply
cfg=task_config('walk',terrain='mixed',randomize=False,obs_noise=0.,push_velocity=0.,init_joint_noise=0.,init_base_velocity=0.,init_base_angvel=0.)
cpus=[MicoWalkEnv(config=cfg) for _ in range(2)]
for i,e in enumerate(cpus):
 e.reset(seed=0);apply(e,('flat','rough')[i]);e.command=np.array([.18,0,0]);e.next_resample=100;e.phase=.1;mujoco.mj_forward(e.model,e.data)
e=MicoWalkMjx(config=cfg,impl='warp',max_envs=2)
qpos=jp.array(np.stack([c.data.qpos for c in cpus]));qvel=jp.array(np.stack([c.data.qvel for c in cpus]))
mocap=jp.array(np.stack([c.data.mocap_pos for c in cpus]))  # the floors where apply() put them (they move with data, not dr)
@jax.jit
def run():
 s=jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0),2));info={**s.info,'dr':{**s.info['dr'],'terrain':jp.arange(2)},'command':jp.tile(jp.array([.18,0,0]),(2,1)),'phase':jp.full(2,.1),'next_resample':jp.full(2,100.)}
 d=s.pipeline_state.replace(qpos=qpos,qvel=qvel,mocap_pos=mocap);d=jax.vmap(lambda dr,d:mujoco.mjx.forward(e._model(dr),d))(info['dr'],d)
 s=s.replace(pipeline_state=d,info=info)
 def step(s,_):
  s=jax.vmap(e.step)(s,jp.zeros((2,19)));return s,s.pipeline_state.qpos
 return jax.lax.scan(step,s,None,length=10)[1]
gpu=np.asarray(run());cpu=[]
for _ in range(10):
 for c in cpus:c.step(np.zeros(19))
 cpu.append(np.stack([c.data.qpos.copy() for c in cpus]))
cpu=np.array(cpu);rows=[]
for i,t in enumerate(('flat','rough')):
 rows.append(dict(terrain=t,max_height_error_m=float(abs(cpu[:,i,2]-gpu[:,i,2]).max()),max_joint_error_rad=float(abs(cpu[:,i,7:]-gpu[:,i,7:]).max())))
print(json.dumps(rows,indent=2));assert all(r['max_height_error_m']<.002 and r['max_joint_error_rad']<.03 for r in rows)
