"""Continuous CPU/BAM evaluation: no resets after a fall, optional physical ball and GIF."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from mico.env import MicoWalkEnv, task_config, collision_options, use_bam_servos
from mico.skills import load_policy
from mico.football import place_ball




def evaluate(run,seeds=8,output=None,gif=None,ball=False,start=None):
    policy=load_policy(run)
    task=policy.task
    policy_file=run / policy.label.rsplit("/",1)[-1]
    policy_hash=hashlib.sha256(policy_file.read_bytes()).hexdigest()
    rows=[]
    for seed in range(seeds):
        initial=start or ('fours' if task=='recovery' else 'walk_ready')
        e=MicoWalkEnv(config=task_config(task,randomize=seed>0,obs_noise=1. if seed>0 else 0.,
                        init_states=((initial,1.),),init_joint_noise=.02 if seed>0 else 0.,
                        init_base_velocity=.02 if seed>0 else 0.,init_base_angvel=.05 if seed>0 else 0.))
        obs,_=e.reset(seed=1000+seed)
        if initial=='reference' and task=='recovery':
            e.data.qpos[:]=e.ref_qpos[0];e.data.qvel[:]=0;e.ref_t=0
            mujoco.mj_forward(e.model,e.data);obs=e._obs()
        ball_info=place_ball(e) if ball else None
        forward=-e._base_rotation()[:,1].copy();forward[2]=0;forward/=np.linalg.norm(forward)
        seconds=12. if task=='dance' else e.ref_duration+2.
        first_fail=None; heights=[];ups=[];q=[];feet=[];contacts=[];angular=[];speed=[];frames=[];ball_contacts=set()
        chest_dist=[]
        foot_vel=[];vel=np.zeros(6)
        for k in range(round(seconds/e.dt)):
            obs,_,done,_,_=e.step(policy.act(obs))
            if done and first_fail is None: first_fail=round((k+1)*e.dt,3)
            if task=='chest_beat':
                chest_dist.append([mujoco.mj_geomDistance(e.model,e.data,int(g),e.model.geom('torso_collision').id,1.,None) for g in e.hand_geoms])
            heights.append(float(e.data.qpos[2]));ups.append(float(e._base_rotation()[2,2]))
            speed.append(float(np.linalg.norm(e.data.qvel[:2])))
            q.append(e.data.qpos[e.act_qpos].copy());feet.append(e.data.geom_xpos[e.foot_geoms].copy())
            contacts.append(e._contacts()[0]);angular.append(float(np.linalg.norm(e.data.qvel[3:6])))
            mujoco.mj_objectVelocity(e.model,e.data,mujoco.mjtObj.mjOBJ_SITE,int(e.foot_sites[1]),vel,0)
            foot_vel.append(float(vel[3:]@forward))
            if ball_info:
                for c in e.data.contact:
                    if ball_info[0] in (c.geom1,c.geom2):
                        other=c.geom2 if c.geom1==ball_info[0] else c.geom1
                        if other!=e.floor_id: ball_contacts.add(e.model.geom(other).name)
            if gif and seed==0 and k%3==0:
                from PIL import Image,ImageDraw
                e.render_mode='rgb_array'
                im=Image.fromarray(e.render());ImageDraw.Draw(im).text((12,12),f'{task} | {k*e.dt:.2f}s | CPU / BAM simulation',fill='white')
                frames.append(im)
        standing=min(ups[-25:])>.93 and min(heights[-25:])>.15 and np.mean(speed[-25:])<.15
        row=dict(seed=seed,first_failure_s=first_fail,standing_final=bool(standing),
                 min_height=min(heights),final_height=heights[-1],final_up=ups[-1],
                 rotation=float(e.rotation),max_angular_speed=max(angular),max_kick_speed=max(foot_vel),
                 joint_excursion=float(np.ptp(q,axis=0).max()),two_feet_fraction=float(np.mean(np.all(contacts,axis=1))))
        success=standing and first_fail is None
        if task=='reverse_somersault': success &= e.rotation < -e.cfg.somersault_turn
        if task=='dance': success &= row['joint_excursion']>.35
        if task=='chest_beat':
            from scipy.signal import find_peaks
            distances=np.asarray(chest_dist)
            window=distances[round(.7/e.dt):round(3.85/e.dt)]
            peaks=[find_peaks(-window[:,side],prominence=.012,distance=round(.35/e.dt))[0] for side in range(2)]
            order=[side for _,side in sorted((int(k),side) for side,p in enumerate(peaks) for k in p)]
            row.update(chest_strokes=[len(p) for p in peaks],chest_stroke_order=order,chest_min_distance_m=window.min(axis=0).tolist())
            row['gesture_success'] = bool(success and order==[0,1,0,1,0,1])
            row['reach_success'] = bool(np.max(window.min(axis=0)) < .035)
            success &= row['gesture_success'] and row['reach_success']
        if task=='kick': success &= max(foot_vel)>.3
        if ball_info:
            delta=e.data.qpos[ball_info[1]:ball_info[1]+3]-ball_info[2]
            row.update(ball_forward_m=float(delta@forward),ball_contacts=sorted(ball_contacts),ball_radius_m=.035,ball_mass_kg=.030)
            success &= delta@forward>.1 and 'right_foot_collision' in ball_contacts
        row['success']=bool(success);rows.append(row)
        print(json.dumps(row),flush=True)
        if frames:
            gif.parent.mkdir(parents=True,exist_ok=True)
            frames[0].save(gif,save_all=True,append_images=frames[1:],duration=60,loop=0)
            frames[len(frames)//2].save(gif.with_suffix('.png'))
        e.close()
    result=dict(task=task,passed=sum(r['success'] for r in rows),trials=len(rows),trials_detail=rows,
                policy_file=str(policy_file), model_sha256=policy_hash,
                reference_sha256=hashlib.sha256((ROOT/'mico/assets'/f'{task}_reference.npz').read_bytes()).hexdigest())
    (output or run/'evaluation.json').write_text(json.dumps(result,indent=2))
    print(f"{task}: {result['passed']}/{len(rows)} passed",flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--seeds',type=int,default=8)
    p.add_argument('--output',type=Path);p.add_argument('--gif',type=Path);p.add_argument('--ball',action='store_true');p.add_argument('--start',choices=['fours','reference'])
    a=p.parse_args();evaluate(a.run,a.seeds,a.output,a.gif,a.ball,a.start)
