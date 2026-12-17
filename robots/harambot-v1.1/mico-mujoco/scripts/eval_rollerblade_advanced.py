"""No-reset steering and one-leg transition trials for Harambot v1.1."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mico.rollerblade import RollerbladeEnv,skating_config,SKATING_XML
from mico.rollerblade_spec import WHEEL_RADIUS
from mico.env import heading_yaw
from mico.skills import load_policy
from mico.rollerblade_policy import load_controller


def provenance(run,arc_run=None,fast_run=None,brake_run=None):
    paths={'normal/model.zip':run/'model.zip','normal/vecnormalize.pkl':run/'vecnormalize.pkl',
           'mico/rollerblade.py':ROOT/'mico/rollerblade.py',
           'mico/rollerblade_policy.py':ROOT/'mico/rollerblade_policy.py',
           'rollerblade_scene.xml':SKATING_XML}
    if arc_run:
        paths.update({f'arc/{f}':arc_run/f for f in ('model.zip','vecnormalize.pkl')})
    if fast_run:
        paths.update({f"fast/{f}":fast_run/f for f in ("model.zip","vecnormalize.pkl")})
    if brake_run:
        paths.update({f'brake/{f}':brake_run/f for f in ('model.zip','vecnormalize.pkl')})
    return {name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()}


# One-leg arcs deliberately have no straight-heading requirement: the user
# accepted the fixed mount's natural cambered arc. Require wheel-only support,
# measured clearance, forward rolling, a bounded arc rate and no fall instead.
CRITERIA=dict(single_support_fraction_min=.90,clearance_10th_percentile_min_m=.001,
              mean_swing_clearance_min_m=.012,arc_yaw_rate_range_rad_s=[.3,3.],
              arc_yaw_rate_std_max_rad_s=1.2,turn_yaw_rate_range_rad_s=[.15,.5],
              notes='No resets; any hand, knee or skate chassis floor contact ends the trial. Brief free-wheel taps remain possible.')


def evaluate(run,seeds=4,checkpoint=None,output=None,gif=None,arc_run=None,fast_run=None,brake_run=None):
    import torch
    torch.set_num_threads(1)
    policy=load_controller(run,arc_run,fast_run,brake_run) if arc_run or fast_run else load_policy(run,*((f'ckpt_{checkpoint}_steps.zip',f'vecnormalize_{checkpoint}.pkl') if checkpoint else ()))
    rows=[];frames=[]
    for seed in range(seeds):
        for name,command in [('straight',[.18,0,0]),('left',[.18,0,.35]),('right',[.18,0,-.35]),
                             ('left_leg',[.14,1,0]),('right_leg',[.14,-1,0])]:
            e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0,push_velocity=0,episode_seconds=60.),
                            render_mode='rgb_array' if gif else None)
            e.fixed_command=np.zeros(3);obs,_=e.reset(seed=500+seed)
            fell=False;samples=[]
            stages=[([.18,0,0],5.),(command,10.),([.14,0,0],3.),([0,0,0],5.)]
            for stage,(cmd,seconds) in enumerate(stages):
                e.fixed_command=e.command=np.asarray(cmd,float)
                for step in range(round(seconds/e.dt)):
                    obs,_,fell,_,_=e.step(policy.act(obs,e) if arc_run or fast_run else policy.act(obs))
                    if stage==1 and step>=round(2./e.dt):
                        yaw=heading_yaw(e._base_rotation())
                        speed=np.cos(yaw)*e.data.qvel[0]+np.sin(yaw)*e.data.qvel[1]
                        c=e.data.contact
                        other=np.where(np.isin(c.geom1,e.floor_ids),c.geom2,
                                       np.where(np.isin(c.geom2,e.floor_ids),c.geom1,-1))
                        contact=[np.isin(other,e.wheel_geoms[:3]).any(),np.isin(other,e.wheel_geoms[3:]).any()]
                        clearance=(e.data.geom_xpos[e.wheel_geoms,2].reshape(2,3)-WHEEL_RADIUS*.001).min(axis=1)
                        w=e._base_rotation()@e.data.qvel[3:6]
                        spin=np.mean(np.abs(e.data.qvel[e.wheel_dofs]).reshape(2,3),axis=1)
                        samples.append([speed,w[2],*contact,*clearance,*spin])
                    if gif and seed==0 and name in ('left','left_leg','right_leg') and step%4==0:
                        frames.append(e.render())
                    if fell: break
                if fell: break
            a=np.asarray(samples).reshape(-1,8)
            row=dict(seed=500+seed,trial=name,command=command,fell=bool(fell),seconds=e.data.time)
            row.update(mean_speed=float(a[:,0].mean()) if len(a) else 0.,mean_yaw_rate=float(a[:,1].mean()) if len(a) else 0.)
            passed=not fell and len(a)>=350 and abs(row['mean_speed']-command[0])<.06
            if command[1]:
                stance=0 if command[1]>0 else 1;swing=1-stance
                row['single_support_fraction']=float(((a[:,2+stance]>0)&(a[:,2+swing]==0)).mean()) if len(a) else 0.
                row['swing_clearance_10th_percentile']=float(np.quantile(a[:,4+swing],.1)) if len(a) else 0.
                row['mean_swing_clearance']=float(a[:,4+swing].mean()) if len(a) else 0.
                row['yaw_rate_std']=float(a[:,1].std()) if len(a) else 0.
                row['stance_wheel_speed']=float(a[:,6+stance].mean()) if len(a) else 0.
                passed=passed and row['single_support_fraction']>.90 and row['swing_clearance_10th_percentile']>.001 and row['mean_swing_clearance']>.012 and row['stance_wheel_speed']>3. and .3 < -np.sign(command[1])*row['mean_yaw_rate'] < 3. and row['yaw_rate_std']<1.2
            else:
                passed=passed and (abs(row['mean_yaw_rate'])<.10 if not command[2] else .15 < np.sign(command[2])*row['mean_yaw_rate'] < .5)
            row['passed']=bool(passed);rows.append(row);print(json.dumps(row),flush=True)
            e.close()
    files=[f'ckpt_{checkpoint}_steps.zip',f'vecnormalize_{checkpoint}.pkl'] if checkpoint else ['model.zip','vecnormalize.pkl']
    result=dict(policy=policy.label,policy_hashes={f:hashlib.sha256((run/f).read_bytes()).hexdigest() for f in files},rows=rows,passed=sum(r['passed'] for r in rows),total=len(rows),simulation_only=True,
                source_sha256=hashlib.sha256((ROOT/'mico/rollerblade.py').read_bytes()).hexdigest(),
                model_sha256=hashlib.sha256(SKATING_XML.read_bytes()).hexdigest(),hashes=provenance(run,arc_run,fast_run,brake_run),criteria=CRITERIA)
    (output or run/'advanced_evaluation.json').write_text(json.dumps(result,indent=2))
    if gif and frames:
        from PIL import Image
        imgs=[Image.fromarray(f) for f in frames]
        imgs[0].save(gif,save_all=True,append_images=imgs[1:],duration=80,loop=0)
    return result


def sequence(run,seeds=4,output=None,arc_run=None,fast_run=None,brake_run=None):
    import torch
    torch.set_num_threads(1);policy=load_controller(run,arc_run,fast_run,brake_run) if arc_run or fast_run else load_policy(run);rows=[]
    stages=[('forward',[.18,0,0],5.),('left',[.18,0,.35],6.),('right',[.18,0,-.35],6.),
            ('straight',[.18,0,0],3.),('left_leg',[.14,1,0],10.),('both',[.14,0,0],3.),
            ('right_leg',[.14,-1,0],10.),('stop',[0,0,0],8.)]
    if fast_run:
        stages=[('stand',[0,0,0],8.),('forward',[.35,0,0],10.),('left',[.30,0,.25],6.),
                ('right',[.30,0,-.25],6.),('brake_before_arc',[0,0,0],4.),
                ('arc_entry',[.14,0,0],3.),('left_leg',[.14,1,0],10.),('both',[.14,0,0],3.),
                ('right_leg',[.14,-1,0],10.),('stop',[0,0,0],8.)]
    for seed in range(seeds):
        e=RollerbladeEnv(skating_config(randomize=False,obs_noise=0,push_velocity=0,episode_seconds=100.))
        e.fixed_command=np.zeros(3);obs,_=e.reset(seed=900+seed)
        segments=[];fell=False
        for name,cmd,seconds in stages:
            e.fixed_command=e.command=np.asarray(cmd,float);values=[]
            for step in range(round(seconds/e.dt)):
                obs,_,fell,_,_=e.step(policy.act(obs,e) if arc_run or fast_run else policy.act(obs))
                if step>=round((4. if fast_run and name=='forward' else 2.)/e.dt):
                    yaw=heading_yaw(e._base_rotation());R=e._base_rotation()
                    other=np.where(np.isin(e.data.contact.geom1,e.floor_ids),e.data.contact.geom2,
                                   np.where(np.isin(e.data.contact.geom2,e.floor_ids),e.data.contact.geom1,-1))
                    contact=[np.isin(other,e.wheel_geoms[:3]).any(),np.isin(other,e.wheel_geoms[3:]).any()]
                    clearance=(e.data.geom_xpos[e.wheel_geoms,2].reshape(2,3)-.01).min(axis=1)
                    values.append([np.cos(yaw)*e.data.qvel[0]+np.sin(yaw)*e.data.qvel[1],(R@e.data.qvel[3:6])[2],*contact,*clearance,np.linalg.norm(e.data.qvel[:2])])
                if fell:break
            a=np.asarray(values).reshape(-1,7)
            row=dict(stage=name,mean_speed=float(a[:,0].mean()) if len(a) else 0.,mean_yaw_rate=float(a[:,1].mean()) if len(a) else 0.)
            passed=not fell and len(a)>0 and abs(row['mean_speed']-cmd[0])<(.02 if name=='stop' else .07)
            if name=='stop':
                row['mean_planar_speed']=float(a[:,6].mean()) if len(a) else 0.
                passed=passed and row['mean_planar_speed']<.03
            if cmd[1]:
                stance=int(cmd[1]<0);swing=1-stance
                row['single_support_fraction']=float(((a[:,2+stance]>0)&(a[:,2+swing]==0)).mean()) if len(a) else 0.
                row['mean_swing_clearance']=float(a[:,4+swing].mean()) if len(a) else 0.
                row['yaw_rate_std']=float(a[:,1].std()) if len(a) else 0.
                row['clearance_10th_percentile']=float(np.quantile(a[:,4+swing],.1)) if len(a) else 0.
                passed=passed and row['single_support_fraction']>.90 and row['clearance_10th_percentile']>.001 and row['mean_swing_clearance']>.012 and .3 < -np.sign(cmd[1])*row['mean_yaw_rate'] < 3. and row['yaw_rate_std']<1.2
            elif cmd[2]:passed=passed and .15 < np.sign(cmd[2])*row['mean_yaw_rate'] < .5
            row['passed']=bool(passed);segments.append(row)
            if fell:break
        row=dict(seed=900+seed,fell=bool(fell),seconds=e.data.time,segments=segments,passed=all(s['passed'] for s in segments) and len(segments)==len(stages))
        rows.append(row);print(json.dumps(row),flush=True);e.close()
    report=dict(policy=policy.label,rows=rows,passed=sum(r['passed'] for r in rows),total=len(rows),simulation_only=True,hashes=provenance(run,arc_run,fast_run,brake_run),criteria=CRITERIA)
    (output or run/'advanced_sequence.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--seeds',type=int,default=4)
    p.add_argument('--checkpoint',type=int);p.add_argument('--output',type=Path);p.add_argument('--gif',type=Path)
    p.add_argument('--sequence',action='store_true');p.add_argument('--arc-run',type=Path);p.add_argument('--fast-run',type=Path)
    p.add_argument('--brake-run',type=Path)
    a=p.parse_args()
    if a.sequence:result=sequence(a.run,a.seeds,a.output,a.arc_run,a.fast_run,a.brake_run)
    else:result=evaluate(a.run,a.seeds,a.checkpoint,a.output,a.gif,a.arc_run,a.fast_run,a.brake_run)
    sys.exit(0 if result["passed"]==result["total"] else 1)
