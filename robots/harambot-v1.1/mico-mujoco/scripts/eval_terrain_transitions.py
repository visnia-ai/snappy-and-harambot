"""Standing -> walking -> standing on each terrain using the real skill controller."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mico.skills import load_policy,make_sim,SkillController

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--seeds',type=int,default=8);a=p.parse_args()
 policies={'walk':load_policy(a.run),'run':load_policy(ROOT/'runs/run_20261021'),'getup':load_policy(ROOT/'runs/getup_newleg_gpu_2')}
 rows=[]
 for terrain in ('flat','rough'):
  for seed in range(a.seeds):
   e=make_sim(seed=seed+500,randomize=seed>0,terrain=terrain);ctl=SkillController(e,policies,randomize=seed>0)
   start=None;distance=0.;samples=[]
   for i in range(750):
    if i==100:ctl.set_command([.18,0,0]);start=e.data.qpos[:2].copy()
    if i==600:distance=float(np.linalg.norm(e.data.qpos[:2]-start));ctl.set_command([0,0,0])
    samples.append(ctl.step())
   success=ctl.state=='stand' and all(s!='getup' for _,s in ctl.log) and min(r['up'] for r in samples)>.6 and samples[-1]['speed']<.08 and distance>1.1
   row=dict(terrain=terrain,seed=seed,success=bool(success),states=ctl.log,distance=distance,final_height=samples[-1]['height'],final_speed=samples[-1]['speed']);rows.append(row);print(json.dumps(row),flush=True);e.close()
 out=dict(passed=sum(r['success'] for r in rows),trials=len(rows),rows=rows)
 (a.run/'terrain_transitions.json').write_text(json.dumps(out,indent=2));print(out['passed'],out['trials'])
if __name__=='__main__':main()
