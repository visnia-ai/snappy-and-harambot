"""One-step CPU/Warp comparisons from identical recorded braking states.

Free-running contact trajectories drift; compare one control step after syncing,
as in tests/test_mjx_env.py. Each CPU env owns its mutable BAM friction model.
"""
from pathlib import Path
import sys, copy
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np
from mico.rollerblade_brake import BrakeRollerbladeEnv, braking_config
from mico.rollerblade_brake_mjx import BrakeRollerbladeMjx

cfg = braking_config(randomize=False, obs_noise=0.)
gpu = BrakeRollerbladeMjx(config=cfg, impl='warp', max_envs=1)
cpu = BrakeRollerbladeEnv(cfg)
cpu.model = copy.copy(gpu.mj_model)
cpu.data = mujoco.MjData(cpu.model)
reset, step = jax.jit(gpu.reset), jax.jit(gpu.step)
rows = []
for seed in range(8):
    cpu.reset(seed=100+seed)
    state = reset(jax.random.PRNGKey(seed))
    data = state.pipeline_state.replace(qpos=jp.array(cpu.data.qpos), qvel=jp.array(cpu.data.qvel))
    system = gpu.sys.tree_replace({'dof_frictionloss':jp.array(cpu.model.dof_frictionloss),
                                  'dof_damping':jp.array(cpu.model.dof_damping)})
    mujoco.mj_forward(cpu.model, cpu.data)
    state = state.replace(pipeline_state=mjx.forward(system, data))
    obs, reward, done, _, _ = cpu.step(np.zeros(19))
    state = step(state, jp.zeros(19))
    delta = np.abs(np.asarray(state.pipeline_state.qpos)-cpu.data.qpos)
    robot_error = float(max(delta[:7].max(), delta[cpu.act_qpos].max()))
    wheel_surface_error = float(delta[[cpu.model.joint(f'{s}_wheel_{i}').qposadr[0]
                                      for s in ('left','right') for i in range(3)]].max()*.01)
    rows.append((robot_error, wheel_surface_error))
    assert np.isfinite(state.obs).all() and np.isfinite(float(state.reward))
    assert bool(state.done) == done
assert max(x[0] for x in rows) < .003, rows
assert max(x[1] for x in rows) < .001, rows
print('PASS: 8 matched braking states; max robot qpos error %.6g, wheel surface error %.6g m' %
      (max(x[0] for x in rows), max(x[1] for x in rows)), flush=True)
