"""Model-stamped training targets for the October 2026 skills.

These are kinematic training targets, not validated policies. Reverse somersault
uses a dynamically searched BAM rollout followed by a kinematic rise target.
Dance and kick solve planted-foot geometry and centre of mass with the actual model.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import math
import numpy as np
import mujoco
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv, task_config, MOTION_TASKS, LEG_JOINTS
from getup_reference import slerp
from somersault_reference import turned_along

TASKS = ('reverse_somersault', *MOTION_TASKS)


def smooth(t):
    t = np.clip(t, 0., 1.)
    return t**3 * (10 - 15*t + 6*t*t)


def blend(a, b, seconds, dt):
    out = []
    for t in np.linspace(0, 1, round(seconds / dt) + 1)[1:]:
        f = smooth(t)
        q = a + f * (b-a)
        q[3:7] = slerp(a[3:7], b[3:7], f)
        out.append(q)
    return out


def recovery(env):
    # Retain the supported push-back route, compress its long pauses, and anchor
    # the soles in world coordinates instead of pinning the moving torso.
    import getup_reference as g
    g.PUSH_SEGMENT_S, g.SEGMENT_S, g.END_HOLD_S = .65, .5, .6
    start = env.fours[0].copy()
    qpos = np.concatenate([start[None], g.kinematic_part(env, start)])
    d = mujoco.MjData(env.model)
    d.qpos[:] = start
    mujoco.mj_kinematics(env.model, d)
    anchor = d.geom_xpos[env.foot_geoms].mean(axis=0)
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(env.model, d)
        q[:2] += anchor[:2] - d.geom_xpos[env.foot_geoms].mean(axis=0)[:2]
    plank = env.references['pushup']['qpos'][:env.references['pushup']['intro_steps']+1][::-1].copy()
    # Align the end of the reversed entry with the recovery's feet.
    d.qpos[:] = plank[-1]; mujoco.mj_kinematics(env.model, d)
    plank[:,:2] += anchor[:2] - d.geom_xpos[env.foot_geoms].mean(axis=0)[:2]
    transition = blend(plank[-1], qpos[0], .4, env.dt)
    return np.concatenate([plank, transition, qpos[1:]]), 0


def standing_motion(env, task):
    m, dt = env.model, env.dt
    d = mujoco.MjData(m)
    home = env.keyframes['walk_ready'].copy()
    d.qpos[:] = home
    mujoco.mj_forward(m, d)
    feet0 = d.geom_xpos[env.foot_geoms].copy()
    foot_rot = d.geom_xmat[env.foot_geoms].reshape(2, 3, 3).copy()
    torso_geom = m.geom('torso_collision').id
    torso_axes = d.geom_xmat[torso_geom].reshape(3, 3)
    torso_box = m.geom_aabb[torso_geom]
    chest = d.geom_xpos[torso_geom] + torso_axes @ torso_box[:3]
    chest_size = np.abs(torso_axes) @ torso_box[3:]
    leg = env.leg_qpos
    ids = np.r_[np.arange(3), leg]
    low = np.r_[[-.3, -.3, .08], m.jnt_range[[m.joint(n).id for n in LEG_JOINTS], 0]]
    high = np.r_[[.3, .3, .3], m.jnt_range[[m.joint(n).id for n in LEG_JOINTS], 1]]
    last = home.copy()
    out = []
    seconds = 2.0 if task == 'dance' else 4.4
    for t in np.arange(round(seconds/dt)+1)*dt:
        q = home.copy()
        feet = feet0.copy()
        if task == 'dance':
            a = 2*math.pi*t/seconds
            beat = math.sin(a)**2
            q[2] -= .009 * beat
            q[m.joint('neck_yaw').qposadr[0]] = .3*math.sin(a)
            q[m.joint('neck_roll').qposadr[0]] = .10*math.sin(2*a)
            for sg, side in ((1,'left'),(-1,'right')):
                q[m.joint(side+'_shoulder_pitch').qposadr[0]] += sg * (.35*beat + .25*math.sin(a))
                q[m.joint(side+'_shoulder_roll').qposadr[0]] += sg * .45*beat
                q[m.joint(side+'_elbow').qposadr[0]] -= sg * .4*beat
            com_target = feet.mean(axis=0)[:2] + [.009*math.sin(a), 0]
        elif task == 'chest_beat':
            # Six alternating near-chest taps, then smoothly lower the arms.
            # The shoulder limits prevent the palms reaching the chest centre;
            # aim at the outer upper chest without widening mechanical limits.
            envelope = smooth(t/.7) * (1-smooth((t-3.7)/.7))
            for sg, side in ((1,'left'),(-1,'right')):
                arm = [m.joint(side+'_'+n) for n in ('shoulder_pitch','shoulder_roll','elbow')]
                ai = np.array([j.qposadr[0] for j in arm]); bounds=np.array([j.range for j in arm])
                hand = m.geom(side+'_hand_collision').id
                centers = (1.0, 2.0, 3.0) if side=='left' else (1.5, 2.5, 3.5)
                pulse = max(math.exp(-((t-c)/.11)**2) for c in centers)
                def hand_error(x):
                    d.qpos[:]=home;d.qpos[ai]=x;mujoco.mj_kinematics(m,d)
                    R=d.geom_xmat[hand].reshape(3,3)
                    depth=np.abs(R[1])@m.geom_size[hand]
                    target=chest+np.array([sg*(chest_size[0]+.0275),-chest_size[1]-depth-.002-.045*(1-pulse),.014])
                    return (d.geom_xpos[hand]-target)*100
                seed=np.array([-.4,-.59,-2.1])*sg
                sol=least_squares(hand_error,seed,bounds=(bounds[:,0],bounds[:,1]),max_nfev=50)
                q[ai]=home[ai]+envelope*(sol.x-home[ai])
            q[m.joint('neck_pitch').qposadr[0]] += .08*envelope
            com_target = feet.mean(axis=0)[:2]
        else:
            # Load the left foot, cock the right leg, swing forward (-Y), replace it.
            shift = smooth(t/.8) * (1-smooth((t-3.0)/.8))
            lift = smooth((t-.8)/.5) * (1-smooth((t-2.6)/.4))
            swing = -.035*smooth((t-.9)/.5) + .115*smooth((t-1.65)/.35) - .08*smooth((t-2.2)/.7)
            feet[1, 1] -= swing
            feet[1, 2] += .035*lift
            com_target = (1-shift)*feet0.mean(axis=0)[:2] + shift*feet0[0,:2]
            q[m.joint('left_shoulder_roll').qposadr[0]] += .45*shift
            q[m.joint('right_shoulder_roll').qposadr[0]] -= .45*shift
            q[m.joint('right_shoulder_pitch').qposadr[0]] -= .3*lift
        target_z = q[2]
        def residual(x):
            d.qpos[:] = q
            d.qpos[ids] = x
            mujoco.mj_kinematics(m,d)
            mujoco.mj_comPos(m,d)
            rotations = d.geom_xmat[env.foot_geoms].reshape(2,3,3)
            return np.r_[(d.geom_xpos[env.foot_geoms]-feet).ravel()*40,
                         (rotations-foot_rot).ravel()*2,
                         (d.subtree_com[env.torso_id,:2]-com_target)*30,
                         (x[2]-target_z)*15,
                         (x[3:]-home[leg])*.04]
        sol=least_squares(residual, np.clip(last[ids], low+1e-6, high-1e-6), bounds=(low,high), max_nfev=60)
        q[ids]=sol.x
        q[env.act_qpos]=np.clip(q[env.act_qpos], env.ctrl_lo,env.ctrl_hi)
        out.append(q.copy()); last=q
    # Exact smooth closure at walk_ready is required for continuous dance.
    out=np.array(out)
    if task == 'dance':
        out[-1]=out[0]
    else:
        out=np.concatenate([out, np.repeat(out[-1:], 30, axis=0)])
    return out, 0


# CEM search through the BAM servos, 2026-10-22; re-searched 2026-10-27 for the 6 mm servo screws and 3.5 mm horn
# plates, each warm-started from the one before (runs/skills_20261027_reverse_research, ..._20261027b_...); again on
# 2026-11-03 for the screwed ears (runs/retrain_20261103_22fb42d2_provenance/reverse_search.npz); on 2026-11-04
# for the 15 mm taller neck (runs/retrain_20261104_2faa8a9f_provenance/references/reverse_search.npz); on 2026-11-06
# for model 54f23c267af23580 (runs/retrain_20261106_54f23c26_provenance/references/reverse_search.npz).
# Six mirrored joint targets (hip, knee, ankle, shoulder, elbow, neck, move seconds, hold seconds).
# Re-searched on 2026-11-11 for model 2166924e6efe738c (runs/retrain_20261111_2166924e_provenance/references/reverse_search.npz).
# Re-searched on 2026-12-14 for model 4ede75fcca1d73c8, the limb contact boxes (runs/references_20261214_limbs/reverse_search.npz).
REVERSE_WAYPOINTS = [
    [-1.3514007647470625, -1.8277023356537938, -1.6257299559032814, 0.21778267520496383, -1.7471473380078166, 0.4069787529150748, 0.29313723152680193, 0.2177302374312143],
    [-1.9943593710877108, -1.9416033411940843, 0.024147609607088262, 0.7840513807525444, 0.5798344814684172, -0.06327623852748719, 0.5671822247117414, 0.024023899087971954],
    [-1.8270339440198151, -1.5864954676136263, -0.8783194864620001, -1.5507840934676587, -0.6606302470362885, 0.9970726342203691, 0.6827972639151264, 0.08919551348684802],
    [-1.7216996721203053, -0.807392024149156, 1.5077116853986758, 0.16032162439101746, -0.3442183233188759, 0.8879922211425479, 0.12548985829204007, 0.1509577635296287],
    [0.36489003133927467, -0.5120913839544611, -1.1939778236208916, 1.3526258986749031, -2.1284076843577324, -0.8458764316916764, 0.0914096200104456, 0.9111208198701614],
    [-2.178961589705873, -0.720099744464806, 1.6860131631835837, 3.057457020606569, 0.14674214726062085, 1.0508802201741858, 0.31613213118193473, 0.8000464730098652],
]


def reverse(env):
    import search_reverse_somersault as search
    from somersault_reference import kinematic_part
    search.E = env
    _, rotation, landed, trajectory, turned = search.play(np.array(REVERSE_WAYPOINTS).ravel(), save=True)
    if not landed:
        raise RuntimeError(f"Backward roll no longer lands on this model (rotation {rotation:.3f})")
    rise = kinematic_part(env, trajectory[-1])
    return np.concatenate([trajectory, rise]), 0, len(trajectory)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task', choices=TASKS+('all',), default='all')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    env=MicoWalkEnv(config=task_config('walk',randomize=False,obs_noise=0,push_velocity=0))
    env.reset(seed=0)
    for task in TASKS if a.task=='all' else (a.task,):
        q,intro,*simulated = reverse(env) if task=='reverse_somersault' else recovery(env) if task=='recovery' else standing_motion(env,task)
        turned=turned_along(env,q,0.)
        assert np.isfinite(q).all()
        # Dynamic simulations may exceed stops slightly; preserve the source roll.
        if task in MOTION_TASKS:
            q[:,env.act_qpos]=np.clip(q[:,env.act_qpos],env.ctrl_lo,env.ctrl_hi)
        print(f'{task}: {len(q)} frames, {(len(q)-1)*env.dt:.2f}s, rotation {turned[-1]:.3f}',flush=True)
        if a.save:
            np.savez(ROOT/'mico/assets'/f'{task}_reference.npz',qpos=q,turned=turned,dt=env.dt,
                     model_hash=env.model_id,intro_steps=intro,simulated_steps=simulated[0] if simulated else len(q),
                     provenance='kinematic training target; requires policy evaluation')

if __name__=='__main__': main()
