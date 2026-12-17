"""Verify terrain changes, walk/stop and gestures against the running Studio websocket."""
import argparse,asyncio,json
from pathlib import Path
import numpy as np
import websockets
ROOT=Path(__file__).resolve().parents[1]
async def trial(walk,terrain,motion):
 picks={'walk':walk,'run':'run_20261021','getup':'getup_newleg_gpu_2','dance':'dance_fast_20261022','chest_beat':'chest_beat_20261022'}
 rows=[];states=[];metadata=None;sent=set();last=-1.;reset=False
 async with websockets.connect('ws://127.0.0.1:8769/ws/r/harambot-v1.1/live',max_size=2**22) as ws:
  await ws.send(json.dumps({'type':'terrain','terrain':terrain}))
  await ws.send(json.dumps({'type':'skills','runs':picks}))
  while True:
   f=json.loads(await asyncio.wait_for(ws.recv(),30))
   if f.get('type')=='error':raise RuntimeError(f)
   if 'terrain' in f:metadata=f['terrain']
   if not f.get('skill_runs') or not f['skill_runs'].get('walk','').startswith(walk+'/'):continue
   t=f['time'];reset|=t<last;last=t;q=f['qpos'];up=1-2*(q[4]**2+q[5]**2)
   if not states or states[-1][1]!=f['skill']:states.append([t,f['skill']])
   rows.append([t,q[0],q[1],q[2],up])
   events=([(2,{'type':'command','command':[.18,0,0]}),(12,{'type':'command','command':[0,0,0]})] if motion=='walk' else
           [(1,{'type':motion})]+([(9,{'type':'dance'})] if motion=='dance' else []))
   for when,event in events:
    if t>=when and when not in sent:await ws.send(json.dumps(event));sent.add(when)
   if t>=(15 if motion=='walk' else 12 if motion=='dance' else 9):break
 a=np.array(rows);distance=float(np.linalg.norm(a[np.argmin(abs(a[:,0]-12)),1:3]-a[np.argmin(abs(a[:,0]-2)),1:3])) if motion=='walk' else None
 result=dict(terrain=terrain,motion=motion,states=states,reset=bool(reset),terrain_received=metadata and metadata['kind'],min_up=float(a[:,4].min()),distance=distance,
             success=bool(not reset and metadata and metadata['kind']==terrain and states[-1][1]=='stand' and all(s!='getup' for _,s in states) and a[:,4].min()>.6 and (distance is None or distance>1.1)))
 print(json.dumps(result),flush=True);return result
async def main():
 p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();rows=[]
 for terrain in ('flat','rough'): rows.append(await trial(a.run,terrain,'walk'))
 for motion in ('dance','chest_beat'): rows.append(await trial(a.run,'flat',motion))
 (ROOT/'runs'/a.run/'studio_live.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':asyncio.run(main())
