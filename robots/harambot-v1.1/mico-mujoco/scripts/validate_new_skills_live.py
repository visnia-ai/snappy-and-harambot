"""Exercise the deployed Studio websocket continuously, including repeated physical kicks."""
import asyncio,json
from pathlib import Path
import numpy as np
import websockets
ROOT=Path(__file__).resolve().parent.parent
async def main():
 picks={'walk':'walk_newleg_gpu_2','run':'run_20261021','getup':'getup_newleg_gpu_2','posture':'posture_newleg_gpu_2','knuckle_walk':'knuckle_walk_newleg_gpu_2','pushup':'pushup_plank_20261021','recovery':'recovery_20261022_b','dance':'dance_20261022_a','kick':'kick_20261022_b'}
 states=[];rows=[];sent=set();balls=[];last_time=0;reset=False
 async with websockets.connect('ws://127.0.0.1:8769/ws/r/harambot-v1.1/live',max_size=2**22) as ws:
  await ws.send(json.dumps({'type':'skills','runs':picks}))
  while True:
   f=json.loads(await asyncio.wait_for(ws.recv(),30))
   if f.get('type')=='error':raise RuntimeError(f)
   if not f.get('skill_runs') or 'kick' not in f['skill_runs']:continue
   t=f['time'];reset|=t<last_time-1e-6;last_time=t
   if not states or states[-1]['state']!=f['skill']:states.append(dict(time=t,state=f['skill'],task=f['task']))
   rows.append(dict(t=t,state=f['skill'],height=f['qpos'][2],nq=len(f['qpos'])))
   if f.get('spheres'):balls.append([t,*f['spheres'][0]['position']])
   for when,kind in ((1,'kick'),(8,'kick'),(15,'kick'),(23,'fours'),(27,'stand'),(34,'pushup')):
    if t>=when and when not in sent:
     await ws.send(json.dumps({'type':kind}));sent.add(when)
   if t>=55:break
 result=dict(seconds=last_time,reset=reset,states=states,min_height=min(r['height'] for r in rows),
             failed_recovery=any(r['state']=='getup' for r in states),final_state=f['skill'],
             robot_qpos_sizes=sorted({r['nq'] for r in rows}),ball_samples=balls,
             success=not reset and f['skill']=='stand' and not any(r['state']=='getup' for r in states))
 out=ROOT/'runs/skills_20261022_provenance/studio_live.json';out.write_text(json.dumps(result,indent=2))
 print(json.dumps({k:v for k,v in result.items() if k!='ball_samples'}),flush=True)
if __name__=='__main__':asyncio.run(main())
