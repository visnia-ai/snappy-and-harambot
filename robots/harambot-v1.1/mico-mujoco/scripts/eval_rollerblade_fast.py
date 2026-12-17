"""No-reset speed, steering and braking evaluation for the actual skating controller."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mico.rollerblade import RollerbladeEnv,skating_config,SKATING_XML
from mico.rollerblade_policy import load_controller,NORMAL_RUN,ARC_RUN
from mico.env import heading_yaw


def evaluate(fast_run,seeds=4,output=None,fast_speed=.35,brake_run=None,normal_run=None,arc_run=None):
    import torch
    torch.set_num_threads(1)
    normal_run=normal_run or ROOT/'runs'/NORMAL_RUN
    arc_run=arc_run or ROOT/'runs'/ARC_RUN
    policy=load_controller(normal_run,arc_run,fast_run,brake_run)
    rows=[]
    cases=[('moderate',.25,0.),('fast',fast_speed,0.),('left',min(fast_speed,.30),.25),('right',min(fast_speed,.30),-.25)]
    for seed in range(seeds):
        for name,speed,turn in cases:
            e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0.,push_velocity=0.,episode_seconds=100.))
            e.fixed_command=np.zeros(3);obs,_=e.reset(seed=1700+seed);fell=False;segments=[]
            for stage,cmd,seconds in [('stand',[0,0,0],8.),('accelerate',[speed,0,turn],12.),('stop',[0,0,0],8.)]:
                e.fixed_command=np.array(cmd,float);samples=[];start_xy=e.data.qpos[:2].copy()
                for step in range(round(seconds/e.dt)):
                    obs,_,fell,_,_=e.step(policy.act(obs,e))
                    warmup = 6. if stage=='stand' else 4. if stage=='accelerate' else 2.
                    if step*e.dt>=warmup:
                        R=e._base_rotation();yaw=heading_yaw(R)
                        velocity=np.cos(yaw)*e.data.qvel[0]+np.sin(yaw)*e.data.qvel[1]
                        spin=np.mean(np.abs(e.data.qvel[e.wheel_dofs]))
                        contact=e._contacts()[0]
                        samples.append([velocity,(R@e.data.qvel[3:6])[2],spin,float(contact.any()),np.linalg.norm(e.data.qvel[:2])])
                    if fell:break
                a=np.asarray(samples).reshape(-1,5)
                row=dict(stage=stage,seconds=e.data.time,fell=bool(fell),mean_speed=float(a[:,0].mean()) if len(a) else 0.,mean_yaw_rate=float(a[:,1].mean()) if len(a) else 0.,mean_wheel_speed=float(a[:,2].mean()) if len(a) else 0.)
                row.update(mean_planar_speed=float(a[:,4].mean()) if len(a) else 0.,
                           p95_planar_speed=float(np.quantile(a[:,4],.95)) if len(a) else 0.)
                passed=not fell and len(a)>0
                if stage=='accelerate':
                    passed=passed and abs(row['mean_speed']-speed)<.07 and row['mean_wheel_speed']>3.
                    passed=passed and (abs(row['mean_yaw_rate'])<.12 if turn==0 else .12<np.sign(turn)*row['mean_yaw_rate']<.5)
                    if name=='fast':passed=passed and row['mean_speed']>.28
                elif stage in ('stand','stop'):
                    passed=passed and row['mean_planar_speed']<.03 and row['p95_planar_speed']<.05 and abs(row['mean_yaw_rate'])<.12
                    if stage=='stop':
                        row['stop_distance_m']=float(np.linalg.norm(e.data.qpos[:2]-start_xy))
                        passed=passed and row['stop_distance_m']<.5
                elif stage=='slow':passed=passed and abs(row['mean_speed']-.14)<.07
                row['passed']=bool(passed);segments.append(row)
                if fell:break
            row=dict(seed=1700+seed,trial=name,target_speed=speed,target_yaw_rate=turn,passed=len(segments)==3 and all(x['passed'] for x in segments),segments=segments)
            rows.append(row);print(json.dumps(row),flush=True);e.close()
    paths={'fast/model.zip':fast_run/'model.zip','fast/vecnormalize.pkl':fast_run/'vecnormalize.pkl','mico/rollerblade.py':ROOT/'mico/rollerblade.py','mico/rollerblade_policy.py':ROOT/'mico/rollerblade_policy.py','rollerblade_scene.xml':SKATING_XML}
    for kind,run in [('normal',normal_run),('arc',arc_run)]:
        paths.update({f'{kind}/{name}':run/name for name in ('model.zip','vecnormalize.pkl')})
    if brake_run is not None:
        paths.update({f'brake/{name}':brake_run/name for name in ('model.zip','vecnormalize.pkl')})
    report=dict(policy=policy.label,rows=rows,passed=sum(x['passed'] for x in rows),total=len(rows),baseline_speed=.18,target_fast_speed=fast_speed,minimum_fast_speed=.28,simulation_only=True,hashes={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in paths.items()})
    (output or fast_run/'speed_evaluation.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--seeds',type=int,default=4);p.add_argument('--output',type=Path);p.add_argument('--speed',type=float,default=.35)
    p.add_argument('--brake-run',type=Path)
    p.add_argument('--normal-run',type=Path);p.add_argument('--arc-run',type=Path)
    args=p.parse_args();r=evaluate(args.run,args.seeds,args.output,args.speed,args.brake_run,args.normal_run,args.arc_run);sys.exit(0 if r['passed']==r['total'] else 1)
