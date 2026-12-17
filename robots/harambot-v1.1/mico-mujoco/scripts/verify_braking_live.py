"""Exercise main-window equipment actions against the running Harambot Studio."""
import asyncio
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[1]


async def main():
    manifest = json.load(urlopen('http://127.0.0.1:8769/api/robot'))
    assert [t['id'] for t in manifest['terrains']] == ['flat', 'rough']
    walk = manifest['default_skill_runs']['walk']
    assert walk == 'walk_rigid_20261023'
    stages = [('stand', 'both', [0,0,0], 3), ('fast', 'both', [.35,0,0], 10),
              ('fast_stop', 'both', [0,0,0], 5), ('left', 'both', [.35,0,.6], 4),
              ('right', 'both', [.35,0,-.6], 4), ('stop', 'both', [0,0,0], 5),
              ('restart', 'both', [.35,0,0], 6), ('left_leg', 'left', [.35,0,0], 9),
              ('both', 'both', [.14,0,0], 3), ('right_leg', 'right', [.14,0,0], 9),
              ('final_stop', 'both', [0,0,0], 6)]
    rows=[]
    async with websockets.connect('ws://127.0.0.1:8769/ws/r/harambot-v1.1/live',max_size=2**23) as ws:
        await ws.send(json.dumps({'type':'skills','runs':{'walk':walk}}))
        while True:
            frame=json.loads(await ws.recv())
            if frame.get('type')=='error':raise RuntimeError(frame)
            if (frame.get('skill_runs') or {}).get('walk','').startswith(walk+'/'):break
        await ws.send(json.dumps({'type':'equipment','id':'rollerblades','equipped':True}))
        while True:
            frame=json.loads(await ws.recv())
            if frame.get('type')=='error':raise RuntimeError(frame)
            if frame.get('equipment',{}).get('rollerblades'):break
        last=float(frame['time'])
        for name,leg,command,seconds in stages:
            await ws.send(json.dumps({'type':'skate_support','leg':leg}))
            await ws.send(json.dumps({'type':'command','command':command}))
            start=last;values=[];failed=False
            while last-start<seconds:
                frame=json.loads(await asyncio.wait_for(ws.recv(),30))
                if frame.get('type')=='error':raise RuntimeError(frame)
                now=float(frame['time'])
                if frame['fallen'] or now<last:failed=True;break
                last=now
                warmup=6 if leg!='both' else 4 if name in ('fast','restart') else 3 if 'stop' in name else 2
                if now-start>=warmup:
                    velocity=np.asarray(frame['velocity'])
                    contact=frame['contact'];stance=int(leg=='right')
                    single=leg!='both' and contact[stance] and not contact[1-stance]
                    values.append([np.linalg.norm(velocity[:2]),velocity[2],float(single)])
            a=np.asarray(values).reshape(-1,3)
            passed=not failed and len(a)>0
            if 'stop' in name:passed=passed and a[:,0].mean()<.03
            if name in ('fast','restart'):passed=passed and a[:,0].mean()>.28
            if name in ('left','right'):passed=passed and .12<np.sign(command[2])*a[:,1].mean()<.55
            if leg!='both':passed=passed and a[:,2].mean()>.9
            row=dict(stage=name,passed=bool(passed),seconds=last,mean_planar_speed=float(a[:,0].mean()) if len(a) else None,
                     mean_yaw_rate=float(a[:,1].mean()) if len(a) else None,single_support_fraction=float(a[:,2].mean()) if len(a) else None)
            rows.append(row);print(json.dumps(row),flush=True)
            if failed:break
        await ws.send(json.dumps({'type':'equipment','id':'rollerblades','equipped':False}))
    report=dict(passed=len(rows)==len(stages) and all(r['passed'] for r in rows),walk_default=walk,terrains=manifest['terrains'],rows=rows)
    (ROOT/'runs/rollerblade_brake_20261023_provenance/live_websocket.json').write_text(json.dumps(report,indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':asyncio.run(main())
