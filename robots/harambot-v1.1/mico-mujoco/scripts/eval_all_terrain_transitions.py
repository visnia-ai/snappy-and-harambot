"""Exercise the selected policy suite through real controller handovers on every surface."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mico.env import MicoWalkEnv,task_config
from mico.skills import SkillController,load_policy
from mico.football import place_ball


def main():
    p=argparse.ArgumentParser();p.add_argument('selection',type=Path);p.add_argument('--seeds',type=int,default=2)
    p.add_argument('--tasks',nargs='+',help='Optional subset of the selected suite')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    selected=json.loads(a.selection.read_text())
    tasks=a.tasks or list(selected)
    if set(tasks)-set(selected):p.error('Every requested task must have a selected policy')
    policies={task:load_policy(ROOT/'runs'/name) for task,name in selected.items()}
    rows=[]
    for terrain in ('flat','rough'):
        for task in tasks:
            if task=='getup':continue  # stratified fallen orientations are tested by eval_all_terrain.py
            for seed in range(a.seeds):
                e=MicoWalkEnv(config=task_config('walk',terrain=terrain,terrain_extent=16.,
                    terrain_random_starts=True,randomize=True,push_velocity=0.,init_joint_noise=0.,
                    init_base_velocity=0.,init_base_angvel=0.))
                e.reset(seed=45000+seed)
                ctl=SkillController(e,policies,randomize=True)
                requested=False;stopped=False;visited=set();samples=[];stable=0.;distance=0.;start=None
                ball=None;ball_hits=set();forward=None
                for k in range(2500):
                    t=k*e.dt
                    if not requested and t>=1.:
                        start=e.data.qpos[:2].copy()
                        if task in ('walk','run'):ctl.set_command([.18 if task=='walk' else .5,0.,0.])
                        elif task in ('knuckle_walk','recovery'):ctl.fours()
                        elif task=='posture':ctl.sit()
                        else:
                            if task=='kick':
                                ball=place_ball(e)
                                forward=-e._base_rotation()[:,1].copy();forward[2]=0.
                                forward/=np.linalg.norm(forward)
                            getattr(ctl,task)()
                        requested=True
                    if not stopped and requested and t>=9.:
                        if task in ('walk','run'):ctl.set_command([0.,0.,0.])
                        elif task in ('knuckle_walk','recovery','posture','dance'):ctl.stand()
                        stopped=True
                        distance=float(np.linalg.norm(e.data.qpos[:2]-start))
                    sample=ctl.step();samples.append(sample);visited.add(ctl.state)
                    if ball:
                        for contact in e.data.contact:
                            if ball[0] in (contact.geom1,contact.geom2):
                                other=contact.geom2 if contact.geom1==ball[0] else contact.geom1
                                if other not in e.floor_ids:ball_hits.add(e.model.geom(other).name)
                    ready=requested and t>9 and ctl.state=='stand' and sample['speed']<.15 and sample['up']>.93
                    stable=stable+e.dt if ready else 0.
                    if stable>=1.:break
                wanted={'recovery':'fours_up','knuckle_walk':'fours','posture':'sitting'}.get(task,task)
                success=stable>=1. and wanted in visited and 'getup' not in visited
                if task in ('walk','run'):success &= distance>(.8 if task=='walk' else 2.)
                ball_forward=float((e.data.qpos[ball[1]:ball[1]+3]-ball[2])@forward) if ball else None
                if ball:success &= ball_forward>.1 and 'right_foot_collision' in ball_hits
                row=dict(terrain=terrain,task=task,seed=seed,success=bool(success),seconds=ctl.time,
                    end_state=ctl.state,states=ctl.log,distance_m=distance,final_speed=samples[-1]['speed'])
                if ball:row.update(ball_forward_m=ball_forward,ball_contacts=sorted(ball_hits))
                rows.append(row);print(json.dumps(row),flush=True);e.close()
    report=dict(selection=selected,rows=rows,passed=sum(r['success'] for r in rows),trials=len(rows))
    a.output.write_text(json.dumps(report,indent=2));print(report['passed'],report['trials'])


if __name__=='__main__':main()
