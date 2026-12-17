"""Continuous stand / command / stop trials for a single universal walking actor."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv, task_config, heading_yaw
from mico.skills import load_policy, SkillController


def main():
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--seed-offset',type=int,default=0)
    a=p.parse_args(); torch.set_num_threads(1); policy=load_policy(a.run); rows=[]
    commands={'forward':(.18,0,0),'reverse':(-.08,0,0),'left':(0,.06,0),
              'right':(0,-.06,0),'turn_left':(.12,0,.4),'turn_right':(.12,0,-.4)}
    for terrain in ('flat','rough'):
        for label, command in commands.items():
            for seed in range(a.seed_offset,a.seed_offset+a.seeds):
                e=MicoWalkEnv(config=task_config('walk',terrain=terrain,terrain_extent=16.,
                    terrain_random_starts=True,randomize=True,push_velocity=0.,
                    init_joint_noise=0.,init_base_velocity=0.,init_base_angvel=0.))
                e.reset(seed=65000+seed)
                ctl=SkillController(e,{'walk':policy},randomize=True)
                measured=[]; stopped=[]; fail=None
                for k in range(round(11/e.dt)):
                    if k==round(1/e.dt):ctl.set_command(command)
                    if k==round(8/e.dt):ctl.set_command([0,0,0])
                    sample=ctl.step()
                    if (sample['up'] < .6 or e.data.qpos[2] < .09) and fail is None:fail=ctl.time
                    R=e._base_rotation();yaw=heading_yaw(R);c,s=np.cos(yaw),np.sin(yaw)
                    vx,vy=e.data.qvel[:2];angular=R@e.data.qvel[3:6]
                    if 3<=k*e.dt<8: measured.append([c*vx+s*vy,-s*vx+c*vy,angular[2]])
                    if k*e.dt>=10: stopped.append(sample['speed'])
                row=dict(terrain=terrain,command=label,seed=seed,target=command,
                    mean_velocity=np.mean(measured,axis=0).tolist(),first_failure_s=fail,
                    final_up=sample['up'],stopped_speed=float(np.mean(stopped)),
                    stable_stop=bool(fail is None and sample['up']>.93 and np.mean(stopped)<.08))
                rows.append(row);print(json.dumps(row),flush=True);e.close()
    a.output.write_text(json.dumps(dict(run=str(a.run),rows=rows),indent=2))


if __name__=='__main__':main()
