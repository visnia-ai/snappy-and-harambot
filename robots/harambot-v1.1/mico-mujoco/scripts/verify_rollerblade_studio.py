"""Exercise the automatically loaded main equipment controller without fall resets."""
import sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from mico.studio_adapter import MicoRobot
from mico.rollerblade_policy import NORMAL_RUN,FAST_RUN
from studio.runs import RunStore
from studio.policy import PolicyStore

torch.set_num_threads(1)
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=3100);p.add_argument('--output',type=Path)
args=p.parse_args()
r=MicoRobot();store=PolicyStore(RunStore(r));s=r.live_session(store)
s.handle({'type':'equipment','id':'rollerblades','equipped':True})
s.obs,_=s.env.reset(seed=args.seed)
fast=s.skating.fast is not None
brake=s.skating.brake is not None
forward=next(x for x in r.manifest()['equipment'] if x['id']=='rollerblades')['forward_speed']
stages=[('both',[0,0,0],8),('both',[forward,0,0],10),('both',[forward,0,.6],6),
        ('both',[forward,0,-.6],6),('both',[0,0,0],8),('both',[forward,0,0],8),
        ('left',[forward,0,0],10),('both',[forward,0,0],8),('right',[forward,0,0],10),('both',[0,0,0],8)]
rows=[]
for leg,cmd,seconds in stages:
    s.handle({'type':'skate_support','leg':leg});s.set_command(cmd)
    support=[]
    for k in range(round(seconds/s.dt)):
        f=s.step()
        if leg!='both' and k*s.dt>=4.:
            contact=s.env._contacts()[0];stance=int(leg=='right')
            support.append(float(contact[stance] and not contact[1-stance]))
        if s.fell_at is not None:break
    rows.append(dict(stance=leg,requested=cmd,actual=f['command'],seconds=f['time'],fallen=f['fallen'],velocity=f['velocity'],
                     single_support_fraction=float(np.mean(support)) if support else None))
    if s.fell_at is not None:break
report=dict(seed=args.seed,auto_loaded=True,fast_loaded=fast,brake_loaded=brake,policy=s.policy_label,passed=(not fast or brake) and not any(x['fallen'] for x in rows) and len(rows)==len(stages) and all(x['single_support_fraction']>.9 for x in rows if x['stance']!='both'),rows=rows)
print(json.dumps(report,indent=2))
(args.output or r.runs_dir/(FAST_RUN if fast else NORMAL_RUN)/'studio_validation.json').write_text(json.dumps(report,indent=2))
s.handle({'type':'equipment','id':'rollerblades','equipped':False})
assert not s.equipped
sys.exit(0 if report['passed'] else 1)
