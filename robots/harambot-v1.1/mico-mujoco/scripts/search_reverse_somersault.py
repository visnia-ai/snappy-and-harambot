"""Search a dynamically achievable backward roll without changing existing references."""
from __future__ import annotations
import argparse,sys,json,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from mico.env import MicoWalkEnv,task_config,ACT_JOINTS
from getup_reference import sym
JOINTS=('hip','knee','ankle','shoulder','elbow','neck')
NAMES=('left_hip_pitch','left_knee','left_ankle','left_shoulder_pitch','left_elbow','neck_pitch')
E=None

def init():
    global E
    E=MicoWalkEnv(config=task_config('walk',randomize=False,obs_noise=0,push_velocity=0))

def play(x,save=False):
    import mujoco
    e=E;e.reset(seed=0);m,d=e.model,e.data
    d.qpos[:]=e.keyframes['walk_ready'];d.qvel[:]=0
    mujoco.mj_forward(m,d)
    home=d.qpos[e.act_qpos].copy();previous=home;pitch=e._pitch();rotation=0.;traj=[d.qpos.copy()];turn=[0.]
    for row in x.reshape(-1,8):
        target=sym(**dict(zip(JOINTS,row[:6])))
        target=np.array([target.get(j,home[k]) for k,j in enumerate(ACT_JOINTS)])
        move,hold=row[6:]
        for k in range(max(1,round((move+hold)/e.dt))):
            t=min(1,(k+1)*e.dt/move);blend=.5-.5*math.cos(math.pi*t)
            e.targets=np.clip(previous+blend*(target-previous),e.ctrl_lo,e.ctrl_hi);e._set_ctrl()
            for _ in range(e.n_substeps): e._physics_step()
            p=e._pitch();rotation+=(p-pitch+math.pi)%(2*math.pi)-math.pi;pitch=p
            if save: traj.append(d.qpos.copy());turn.append(rotation)
        previous=target
    contacts,fatal,_,_=e._contacts();up=e._base_rotation()[2,2]
    direction=-rotation;goal=e.cfg.somersault_turn
    # A full signed backward rotation must precede any landing reward.
    progress=np.clip(direction/goal,-1,1)
    off=np.linalg.norm(d.subtree_com[e.torso_id,:2]-d.geom_xpos[e.foot_geoms,:2].mean(axis=0))
    score=6*progress + (max(0,progress)**3)*(up+contacts.sum()-.5*fatal-8*off) - 2*abs(e._base_rotation()[2,0])
    landed=direction>goal and up>.8 and contacts.all() and d.qpos[2]>.08
    score+=2*landed
    return (score,rotation,landed,np.array(traj),np.array(turn)) if save else (score,rotation,landed)

def main():
    p=argparse.ArgumentParser();p.add_argument('--iterations',type=int,default=25);p.add_argument('--population',type=int,default=48);p.add_argument('--workers',type=int,default=6);p.add_argument('--output',type=Path,default=ROOT/'runs/skills_20261022_provenance/reverse_search.npz');a=p.parse_args()
    init();e=E
    # The reference can be stale precisely when a repair is needed. Seed from the recorded joint targets;
    # every candidate is then simulated on the current model, never treated as an accepted reference.
    from skills_reference import REVERSE_WAYPOINTS
    mean=np.asarray(REVERSE_WAYPOINTS,dtype=float).ravel()
    bounds=e.model.jnt_range[[e.model.joint(n).id for n in NAMES]]
    lo=np.tile(np.r_[bounds[:,0],.08,0.],6);hi=np.tile(np.r_[bounds[:,1],1.,1.],6)
    mean=np.clip(mean,lo,hi)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    std=np.tile(np.r_[np.full(6,.35),.12,.12],6);rng=np.random.default_rng(42)
    best=(-1e9,mean.copy(),0.,False)
    with ProcessPoolExecutor(a.workers,initializer=init) as pool:
        for it in range(a.iterations):
            xs=np.clip(mean+rng.normal(size=(a.population,len(mean)))*std,lo,hi);xs[0]=best[1]
            res=list(pool.map(play,xs));order=np.argsort([r[0] for r in res])[::-1]
            k=order[0]
            if res[k][0]>best[0]:best=(res[k][0],xs[k].copy(),res[k][1],res[k][2])
            elite=xs[order[:8]];mean=elite.mean(0);std=np.maximum(elite.std(0),np.tile(np.r_[np.full(6,.06),.02,.02],6))
            print(f'{it+1}: score={best[0]:.3f}, rotation={best[2]:.3f}, landed={best[3]}',flush=True)
            result=play(best[1],True)
            np.savez(a.output,x=best[1],score=best[0],qpos=result[3],turned=result[4],model_hash=e.model_id,dt=e.dt)
    print(a.output,flush=True)
if __name__=='__main__':main()
