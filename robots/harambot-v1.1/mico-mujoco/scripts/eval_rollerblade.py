"""Continuous CPU/BAM skating evaluation. Falls end trials; no automatic resets."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mico.rollerblade import RollerbladeEnv,skating_config,SKATING_XML
from mico.env import heading_yaw
from mico.skills import load_policy


def evaluate(run,seeds=4,seconds=15.,checkpoint=None,gif=None,output=None):
    import torch
    torch.set_num_threads(1)
    policy=load_policy(run,*( (f'ckpt_{checkpoint}_steps.zip',f'vecnormalize_{checkpoint}.pkl') if checkpoint else () ))
    if policy.task!='rollerblade':
        raise ValueError('Expected a rollerblade policy')
    source_hash=hashlib.sha256((ROOT/"mico/rollerblade.py").read_bytes()).hexdigest()
    rows=[];frames=[]
    for speed,yawrate in ((0.,0.),(.10,0.),(.18,0.),(.15,.15),(.15,-.15)):
        for seed in range(seeds):
            env=RollerbladeEnv(skating_config(randomize=False,obs_noise=0,push_velocity=0,
                                              episode_seconds=seconds), render_mode="rgb_array" if gif else None)
            env.fixed_command=np.array([speed,0.,yawrate]);obs,_=env.reset(seed=100+seed)
            start=env.data.qpos[:2].copy();samples=[];fell=False
            for step in range(round(seconds/env.dt)):
                obs,_,fell,_,_=env.step(policy.act(obs))
                yaw=heading_yaw(env._base_rotation());vel=env.data.qvel[:2]
                samples.append([np.cos(yaw)*vel[0]+np.sin(yaw)*vel[1],
                                env.data.qvel[5],np.mean(np.abs(env.data.qvel[env.wheel_dofs])),
                                *env._contacts()[0],env.data.qpos[2]])
                if gif and speed==.18 and yawrate==0 and seed==0 and step%3==0:
                    frames.append(env.render())
                if fell:
                    break
            samples=np.asarray(samples);steady=samples[min(100,len(samples)-1):]
            row=dict(seed=100+seed,command=[speed,0.,yawrate],fell=bool(fell),seconds=(step+1)*env.dt,
                     displacement=float(np.linalg.norm(env.data.qpos[:2]-start)),
                     mean_speed=float(steady[:,0].mean()),mean_yaw_rate=float(steady[:,1].mean()),
                     mean_wheel_speed=float(steady[:,2].mean()),wheel_support_fraction=float(steady[:,3:5].any(axis=1).mean()))
            row['passed']=bool(not fell and abs(row['mean_speed']-speed)<(.02 if speed==0 else .07) and
                                abs(row['mean_yaw_rate']-yawrate)<(.1 if yawrate==0 else .08) and
                                ((row['displacement']<.15) if speed==0 else row['mean_wheel_speed']>3.))
            rows.append(row);print(json.dumps(row),flush=True);env.close()
    report=dict(policy=policy.label,environment_source_sha256=source_hash,model_sha256=hashlib.sha256(SKATING_XML.read_bytes()).hexdigest(),rows=rows,
                passed=sum(r['passed'] for r in rows),total=len(rows),simulation_only=True)
    destination=output or run/(f'evaluation_{checkpoint}.json' if checkpoint else 'evaluation.json')
    destination.write_text(json.dumps(report,indent=2))
    if gif and frames:
        from PIL import Image
        images=[Image.fromarray(frame) for frame in frames]
        images[0].save(gif,save_all=True,append_images=images[1:],duration=60,loop=0)
    return report


def evaluate_sequence(run,seeds=4):
    import torch
    torch.set_num_threads(1)
    policy=load_policy(run);rows=[]
    stages=[('stand',0.,0.,3.),('forward',.18,0.,12.),('left',.18,.2,8.),
            ('right',.18,-.2,8.),('stop',0.,0.,10.)]
    for seed in range(seeds):
        env=RollerbladeEnv(skating_config(randomize=False,obs_noise=0,push_velocity=0,episode_seconds=60.))
        env.fixed_command=np.zeros(3);obs,_=env.reset(seed=1000+seed)
        fell=False;segments=[]
        for name,speed,turn,seconds in stages:
            env.fixed_command=env.command=np.array([speed,0.,turn]);vel=[];wheels=[]
            for i in range(round(seconds/env.dt)):
                obs,_,fell,_,_=env.step(policy.act(obs))
                yaw=heading_yaw(env._base_rotation())
                vel.append(np.cos(yaw)*env.data.qvel[0]+np.sin(yaw)*env.data.qvel[1])
                wheels.append(np.mean(np.abs(env.data.qvel[env.wheel_dofs])))
                if fell: break
            tail=np.asarray(vel)[min(100,len(vel)-1):]
            segments.append(dict(stage=name,seconds=(i+1)*env.dt,mean_speed=float(tail.mean()),
                                 final_speed=float(vel[-1]),wheel_speed=float(np.mean(wheels)),fell=bool(fell)))
            if fell:break
        success=bool(not fell and len(segments)==5 and abs(segments[-1]['final_speed'])<.04
                     and segments[1]['mean_speed']>.11 and segments[1]['wheel_speed']>3.)
        row=dict(seed=1000+seed,passed=success,segments=segments);rows.append(row);print(json.dumps(row),flush=True)
        env.close()
    report=dict(policy=policy.label,rows=rows,passed=sum(r['passed'] for r in rows),total=len(rows),simulation_only=True)
    (run/'evaluation_sequence.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--seeds',type=int,default=4);p.add_argument('--seconds',type=float,default=15.)
    p.add_argument('--checkpoint',type=int);p.add_argument('--gif',type=Path);p.add_argument('--sequence',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.sequence:
        evaluate_sequence(a.run,a.seeds)
    else:
        evaluate(a.run,a.seeds,a.seconds,a.checkpoint,a.gif,a.output)
