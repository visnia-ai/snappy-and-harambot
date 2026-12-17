"""Evaluate real push-up depth, four-support contact and repeated cycles; CPU or MJX/Warp.

python scripts/eval_pushup.py --run runs/NAME --out runs/NAME/evaluation_gpu.json
python scripts/eval_pushup.py --cpu --n-envs 32 --run runs/NAME --out runs/NAME/evaluation_cpu.json
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from mico.env import MicoWalkEnv, task_config


def summarize(qpos, supports, ended, geometry, dt, period, intro):
    # qpos: time x environments x nq; ignore the first repetition's settling transient.
    cycle, start = round(period/dt), round((intro + period)/dt)
    stop = start + 3*cycle
    z = qpos[start:stop,:,2].reshape(3,cycle,qpos.shape[1])
    depth = np.ptp(z,axis=1)
    contact = supports[start:stop].mean(axis=0)
    survived = ~ended.any(axis=0)
    good_depth = (depth >= .018).all(axis=0)
    supported = (contact >= .90).all(axis=1)
    angles = geometry[start:stop]
    hand_p95 = np.percentile(angles[:,:,:2],95,axis=(0,2))
    leg_p95 = np.percentile(angles[:,:,2:],95,axis=(0,2))
    form = (hand_p95 <= 5.) & (leg_p95 <= 8.)
    ok = survived & good_depth & supported & form
    return dict(n_envs=len(ok),successful=int(ok.sum()),survived=int(survived.sum()),
                three_full_repetitions=int(good_depth.sum()),four_supports=int(supported.sum()),straight_legs_and_flat_hands=int(form.sum()),
                worst_hand_tilt_p95_deg=float(hand_p95.max()),worst_leg_bend_p95_deg=float(leg_p95.max()),
                maximum_hand_tilt_deg=float(angles[:,:,:2].max()),maximum_leg_bend_deg=float(angles[:,:,2:].max()),
                median_depth_mm=float(np.median(depth)*1000),minimum_support_fraction=float(contact.min()),
                success_criteria='No termination, at least 18 mm torso excursion in each of three full 3 s cycles after entry and settling, each hand/foot contacts at least 90% of samples, per-environment p95 palm tilt <= 5 deg and knee/hip bend <= 8 deg.',
                depth_mm_by_repetition=(depth*1000).tolist(),successful_envs=ok.tolist())


def cpu(args,cfg):
    import torch
    from mico.skills import load_policy
    torch.set_num_threads(1)
    policy = load_policy(args.run)
    trajectories, supports, ended, geometry = [], [], [], []
    for seed in range(args.n_envs):
        env = MicoWalkEnv(config=cfg)
        obs,_ = env.reset(seed=seed)
        qs,cs,ds,gs = [],[],[],[]
        legs=[env.model.joint(s+'_'+n).qposadr[0] for s in ('left','right') for n in ('knee','hip_pitch')]
        for _ in range(env.max_steps):
            obs,_,done,_,_ = env.step(policy.act(obs))
            qs.append(env.data.qpos.copy());cs.append(env._contacts(hands=True)[0]);ds.append(done)
            up=env.data.geom_xmat[env.hand_geoms].reshape(2,3,3)[:,2,2]
            gs.append(np.rad2deg(np.r_[np.arccos(np.clip(up,-1.,1.)),np.abs(env.data.qpos[legs])]))
        trajectories.append(qs);supports.append(cs);ended.append(ds);geometry.append(gs)
    return (np.swapaxes(trajectories,0,1),np.swapaxes(supports,0,1),np.swapaxes(ended,0,1),np.swapaxes(geometry,0,1),env.dt,env.ref_cycle_duration,env.ref_intro_steps*env.dt)


def gpu(args,cfg):
    import pickle
    import jax
    import jax.numpy as jnp
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from mico.mjx_env import MicoWalkMjx
    from mico.policy_export import network_factory
    with (args.run/'brax_params.pkl').open('rb') as f:saved=pickle.load(f)
    env=MicoWalkMjx(config=cfg,impl='warp',max_envs=args.n_envs)
    nets=network_factory()(env.observation_size,env.action_size,
                           preprocess_observations_fn=running_statistics.normalize)
    policy=ppo_networks.make_inference_fn(nets)(saved['params'],deterministic=True)
    @jax.jit
    def run():
        s=jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(1),args.n_envs))
        def step(s,_):
            action,_=policy(s.obs,jax.random.PRNGKey(0))
            s=jax.vmap(env.step)(s,action)
            cs=jax.vmap(lambda d:env._contacts(d,hands=True)[0])(s.pipeline_state)
            d=s.pipeline_state
            up=d.geom_xmat[:,jnp.array(env.hand_geoms),2,2]
            gs=jnp.rad2deg(jnp.concatenate([jnp.arccos(jnp.clip(up,-1.,1.)),jnp.abs(d.qpos[:,env.pushup_leg_qpos])],axis=-1))
            return s,(d.qpos,cs,s.done>0,gs)
        return jax.lax.scan(step,s,(),env.max_steps)[1]
    qs,cs,ds,gs=jax.device_get(run())
    return qs,cs,ds,gs,env.dt,env.ref_cycle_duration,env.ref_intro_steps*env.dt


def main():
    p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true');p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--n-envs',type=int,default=128)
    args=p.parse_args();cfg=task_config('pushup',init_states=(('fours',1.),))
    print(f'Evaluating {args.run} on {"CPU" if args.cpu else "GPU"}, {args.n_envs} randomized starts',flush=True)
    t0=time.time();qs,cs,ds,gs,dt,period,intro=(cpu if args.cpu else gpu)(args,cfg)
    report=summarize(qs,cs,ds,gs,dt,period,intro)
    report.update(run=str(args.run),simulator='CPU' if args.cpu else 'MJX/Warp',randomize=True,wall_s=time.time()-t0)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    np.savez(args.out.with_suffix('.npz'),qpos=qs[:,:8],supports=cs,ended=ds,geometry_deg=gs,dt=dt,intro_s=intro,period_s=period)
    print(json.dumps({k:v for k,v in report.items() if k not in ('depth_mm_by_repetition','successful_envs')},indent=2),flush=True)

if __name__=='__main__':main()
