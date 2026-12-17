"""Test skill handovers continuously, including real push-ups before recovery."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from mico.skills import SkillController,make_sim,load_policy

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--seeds',type=int,default=8);p.add_argument('--pushup',action='store_true');p.add_argument('--walk-run',default='walk_newleg_gpu_2');p.add_argument('--output',type=Path);a=p.parse_args()
 chosen={'walk':a.walk_run,'run':'run_20261021','getup':'getup_newleg_gpu_2','posture':'posture_newleg_gpu_2','knuckle_walk':'knuckle_walk_newleg_gpu_2','pushup':'pushup_plank_20261021'}
 policies={t:load_policy(ROOT/'runs'/n) for t,n in chosen.items()};new=load_policy(a.run);policies[new.task]=new
 trials=[]
 for seed in range(a.seeds):
  e=make_sim(seed=700+seed,randomize=seed>0);ctl=SkillController(e,policies,randomize=seed>0)
  requested=False;stop=False;rows=[]
  for k in range(2000):
   t=k*e.dt
   if not requested and t>=1.:
    if new.task=='recovery': ctl.pushup() if a.pushup else ctl.fours()
    else:getattr(ctl,new.task)()
    requested=True
   if not stop and ((new.task=='dance' and t>=10) or (new.task=='recovery' and not a.pushup and t>=5)):
    ctl.stand();stop=True
   row=ctl.step();rows.append(row)
   if requested and t>8 and ctl.state=='stand' and (new.task!='dance' or stop):break
  states=[v for _,v in ctl.log]
  success=ctl.state=='stand' and 'getup' not in states and (('fours_up' in states) if new.task=='recovery' else new.task in states)
  trial=dict(seed=seed,success=success,end_state=ctl.state,seconds=ctl.time,states=ctl.log,
             min_height=min(r['height'] for r in rows),min_up=min(r['up'] for r in rows))
  trials.append(trial);print(json.dumps(trial),flush=True);e.close()
 report=dict(walk_run=a.walk_run,passed=sum(r['success'] for r in trials),trials=len(trials),detail=trials,pushup=a.pushup)
 (a.output or a.run/('transitions_pushup.json' if a.pushup else 'transitions.json')).write_text(json.dumps(report,indent=2))
 print(report['passed'],'/',report['trials'],'passed')
if __name__=='__main__':main()
