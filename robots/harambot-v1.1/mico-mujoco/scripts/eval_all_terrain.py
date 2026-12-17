"""Held-out CPU/BAM trials for every skill on every surface, without resetting failures.

Rough starts are outside the entry pad. Get-up starts are stratified by fallen orientation.
Reports task completion separately from survival and preserves the existing strict gesture/form criteria.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import mujoco
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv, task_config, heading_yaw, ROLL_TASKS, quat_mul
from mico.skills import load_policy
from mico.football import place_ball


def orientation_groups(env):
    groups = {name: [] for name in ('front', 'back', 'left', 'right', 'inverted')}
    rotation = np.empty(9)
    for i, q in enumerate(env.fallen):
        mujoco.mju_quat2Mat(rotation, q[3:7])
        up = rotation.reshape(3, 3)[2]
        if up[2] < -.5:
            name = 'inverted'
        elif abs(up[1]) >= abs(up[0]):
            name = 'front' if up[1] > 0 else 'back'
        else:
            name = 'left' if up[0] < 0 else 'right'
        groups[name].append(i)
    return groups


def cases(task):
    if task == 'getup':
        return [(name, None) for name in ('front', 'back', 'left', 'right', 'inverted', 'sit')]
    if task == 'posture':
        return [('walk_ready', 1), ('sit', 0)]
    if task in ('walk', 'run', 'knuckle_walk'):
        speeds = {'walk': (.12, .22), 'run': (.45, .55), 'knuckle_walk': (.08, .15)}[task]
        return [('fours' if task == 'knuckle_walk' else 'walk_ready', speed) for speed in speeds]
    if task == 'recovery':
        return [('fours', None), ('reference', None)]
    return [('fours' if task == 'pushup' else 'walk_ready', None)]


def evaluate(run, seeds=4, model=None, output=None, seed_offset=0):
    torch.set_num_threads(1)
    norm = f'vecnormalize_{model.split("_")[1]}.pkl' if model and model.startswith('ckpt_') else None
    policy = load_policy(run, model, norm)
    task, rows = policy.task, []
    for terrain in ('flat', 'rough'):
        for start, command in cases(task):
            fall = start in ('front', 'back', 'left', 'right', 'inverted')
            cfg = task_config(task, terrain=terrain, terrain_random_starts=True, randomize=True,
                terrain_extent=16. if task in ('walk','run','knuckle_walk') else 3.,
                push_velocity=0., init_states=((('fallen' if fall else start), 1.),))
            e = MicoWalkEnv(config=cfg)
            groups = orientation_groups(e) if fall else None
            for seed in range(seed_offset, seed_offset+seeds):
                if task in ('walk', 'run', 'knuckle_walk'):
                    e.fixed_command = np.array([command, 0., 0.])
                if task == 'posture':
                    e.fixed_goal = command
                obs, _ = e.reset(seed=10000+seed)
                if fall:
                    candidates = groups[start]
                    if not candidates:
                        raise RuntimeError(f'No {start} fallen states')
                    q = e.fallen[np.random.default_rng(20000+seed).choice(candidates)].copy()
                    q[:2] = e.data.qpos[:2]
                    if terrain == 'rough': q[2] += .008
                    yaw = np.random.default_rng(30000+seed).uniform(-np.pi, np.pi)
                    q[3:7] = quat_mul(np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)]), q[3:7])
                    e.data.qpos[:] = q
                    e.data.qvel[:] = 0
                    e.targets = q[e.act_qpos].copy(); e._set_ctrl()
                    mujoco.mj_forward(e.model, e.data)
                    e.pitch = e._pitch(); obs = e._obs()
                if task == 'recovery' and start == 'reference':
                    xy = e.data.qpos[:2].copy()
                    e.data.qpos[:] = e.ref_qpos[0]; e.data.qpos[:2] = xy
                    e.data.qpos[2] += .008 if terrain == 'rough' else 0.
                    e.data.qvel[:] = 0.; e.ref_t = 0.
                    e.targets = e.data.qpos[e.act_qpos].copy(); e._set_ctrl()
                    mujoco.mj_forward(e.model, e.data); obs = e._obs()
                ball = place_ball(e) if task == 'kick' else None
                forward = -e._base_rotation()[:,1].copy(); forward[2] = 0.; forward /= np.linalg.norm(forward)
                seconds = 20. if task == 'run' else cfg.episode_seconds
                if task in (*ROLL_TASKS, 'recovery', 'kick', 'chest_beat'): seconds = e.ref_duration+2.
                hs, ups, speeds, qs, supports, geometry, distances, forward_speeds = [], [], [], [], [], [], [], []
                failed, first_stable, stable_for, angular, ball_hits = None, None, 0., [], set()
                leg_ids = [e.model.joint(s+'_'+n).qposadr[0] for s in ('left','right') for n in ('knee','hip_pitch')]
                for k in range(round(seconds/e.dt)):
                    obs, _, done, _, _ = e.step(policy.act(obs))
                    if done and failed is None: failed = round((k+1)*e.dt, 3)
                    hs.append(float(e.data.qpos[2])); ups.append(float(e._base_rotation()[2,2]))
                    speeds.append(float(np.linalg.norm(e.data.qvel[:2])))
                    qs.append(e.data.qpos.copy()); angular.append(float(np.linalg.norm(e.data.qvel[3:6])))
                    contacts = e._contacts(hands=task in ('pushup','knuckle_walk'))[0]; supports.append(contacts)
                    yaw = heading_yaw(e._base_rotation())
                    forward_speeds.append(float(np.cos(yaw)*e.data.qvel[0]+np.sin(yaw)*e.data.qvel[1]))
                    stable = ups[-1] > .93 and hs[-1] > .15 and speeds[-1] < .15 and all(contacts[:2])
                    stable_for = stable_for+e.dt if stable else 0.
                    if stable_for >= .4 and first_stable is None: first_stable = (k+1)*e.dt
                    if task == 'pushup':
                        palms = e.data.geom_xmat[e.hand_geoms].reshape(2,3,3)[:,2,2]
                        geometry.append(np.rad2deg(np.r_[np.arccos(np.clip(palms,-1,1)), np.abs(e.data.qpos[leg_ids])]))
                    if task == 'chest_beat':
                        distances.append([mujoco.mj_geomDistance(e.model,e.data,int(g),e.model.geom('torso_collision').id,1.,None) for g in e.hand_geoms])
                    if ball:
                        for c in e.data.contact:
                            if ball[0] in (c.geom1,c.geom2):
                                other = c.geom2 if c.geom1 == ball[0] else c.geom1
                                if other not in e.floor_ids: ball_hits.add(e.model.geom(other).name)
                standing = min(ups[-25:])>.93 and min(hs[-25:])>.15 and np.mean(speeds[-25:])<.15
                row = dict(terrain=terrain, start=start, command=command, seed=seed,
                    first_failure_s=failed, standing_final=bool(standing), first_stable_s=first_stable,
                    final_height=hs[-1], final_up=ups[-1], max_angular_speed=max(angular))
                success = standing and failed is None
                if task in ('walk','run','knuckle_walk'):
                    mean = float(np.mean(forward_speeds[100:]))
                    row.update(mean_speed=mean, flight_fraction=float(np.mean(~np.any(supports,axis=1))))
                    success = failed is None and mean >= command*.65
                    if task == 'run': success &= row['flight_fraction'] >= .01
                elif task in ROLL_TASKS:
                    row['rotation'] = float(e.rotation)
                    success &= e.rotation*cfg.rotation_direction >= cfg.somersault_turn
                elif task == 'posture':
                    err = np.sum((e.data.qpos[e.act_qpos]-e.goal_act[command])**2)
                    row['pose_error'] = float(err)
                    success = failed is None and err < .5 and abs(hs[-1]-e.goal_height[command]) < .025 and np.mean(speeds[-25:])<.15
                elif task == 'pushup':
                    from eval_pushup import summarize
                    report = summarize(np.asarray(qs)[:,None,:],np.asarray(supports)[:,None,:],
                        np.full((len(qs),1), failed is not None),np.asarray(geometry)[:,None,:],e.dt,
                        e.ref_cycle_duration,e.ref_intro_steps*e.dt)
                    row['pushup'] = report; success = report['successful'] == 1
                elif task == 'dance':
                    row['joint_excursion'] = float(np.ptp(np.asarray(qs)[:,e.act_qpos],axis=0).max())
                    success &= row['joint_excursion'] > .35
                elif task == 'kick':
                    delta = e.data.qpos[ball[1]:ball[1]+3]-ball[2]
                    row.update(ball_forward_m=float(delta@forward),ball_contacts=sorted(ball_hits))
                    success &= delta@forward>.1 and 'right_foot_collision' in ball_hits
                elif task == 'chest_beat':
                    from scipy.signal import find_peaks
                    window = np.asarray(distances)[round(.7/e.dt):round(3.85/e.dt)]
                    peaks = [find_peaks(-window[:,side],prominence=.012,distance=round(.35/e.dt))[0] for side in range(2)]
                    order = [side for _,side in sorted((int(k),side) for side,p in enumerate(peaks) for k in p)]
                    row.update(stroke_order=order, gesture_success=bool(success and order==[0,1,0,1,0,1]),
                        reach_success=bool(np.max(window.min(axis=0)) < .035),chest_min_distance_m=window.min(axis=0).tolist())
                    success = row['gesture_success'] and row['reach_success']
                row['success'] = bool(success); rows.append(row)
                print(json.dumps(row), flush=True)
            e.close()
    path = run / policy.label.rsplit('/',1)[-1]
    report = dict(task=task, policy_file=str(path), model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        seeds=seeds, seed_offset=seed_offset, rough_starts_outside_pad=True, randomized=True, rows=rows,
        surfaces={t:dict(passed=sum(r['success'] for r in rows if r['terrain']==t),
            trials=sum(r['terrain']==t for r in rows)) for t in ('flat','rough')})
    if task == 'chest_beat':
        report['gesture_surfaces'] = {t:sum(r['gesture_success'] for r in rows if r['terrain']==t) for t in ('flat','rough')}
    (output or run/'all_terrain_evaluation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['surfaces']), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('run',type=Path); p.add_argument('--seeds',type=int,default=4)
    p.add_argument('--model'); p.add_argument('--output',type=Path); p.add_argument('--seed-offset',type=int,default=0)
    a = p.parse_args(); evaluate(a.run,a.seeds,a.model,a.output,a.seed_offset)
