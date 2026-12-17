"""Continuous CPU/BAM walking trials on each real collision terrain; no fall resets."""
import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mico.env import MicoWalkEnv,task_config,heading_yaw
from mico.skills import load_policy


def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--seeds',type=int,default=8)
 p.add_argument('--seconds',type=float,default=12);p.add_argument('--output',type=Path);p.add_argument('--randomize',action='store_true')
 a=p.parse_args();policy=load_policy(a.run);rows=[]
 for terrain in ('flat','rough'):
  for speed in (.12,.22):
   for seed in range(a.seeds):
    e=MicoWalkEnv(config=task_config('walk',terrain=terrain,randomize=a.randomize,obs_noise=float(a.randomize),push_velocity=0.,episode_seconds=a.seconds))
    e.fixed_command=np.array([speed,0,0]);obs,_=e.reset(seed=1000+seed);vel=[];start=e.data.qpos[:2].copy()
    heights=[]
    for i in range(round(a.seconds/e.dt)):
     obs,_,fell,_,_=e.step(policy.act(obs));yaw=heading_yaw(e._base_rotation())
     vel.append(float(np.cos(yaw)*e.data.qvel[0]+np.sin(yaw)*e.data.qvel[1]));heights.append(float(e.data.qpos[2]))
     if fell:break
    mean=float(np.mean(vel[min(100,len(vel)//2):]))
    row=dict(terrain=terrain,speed=speed,seed=seed,fell=bool(fell),seconds=(i+1)*e.dt,mean_speed=mean,distance=float(np.linalg.norm(e.data.qpos[:2]-start)),min_height=min(heights),success=bool(not fell and mean>=speed*.65))
    rows.append(row);print(json.dumps(row),flush=True);e.close()
 out=dict(model_sha256=hashlib.sha256((a.run/policy.label.rsplit('/',1)[-1]).read_bytes()).hexdigest(),randomized=a.randomize,rows=rows)
 (a.output or a.run/'terrain_evaluation.json').write_text(json.dumps(out,indent=2))
 print({t:sum(r['success'] for r in rows if r['terrain']==t) for t in ('flat','rough')})
if __name__=='__main__':main()
