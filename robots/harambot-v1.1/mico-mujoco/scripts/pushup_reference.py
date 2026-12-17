"""Straight-leg, flat-palm push-ups, with a physical entry from all fours.

Run from mico-mujoco: ../../../.venv/bin/python scripts/pushup_reference.py --save
Only a reference that passes unassisted BAM-servo playback is saved.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv, task_config

PERIOD_S, DEPTH_M, INTRO_S = 2.2, 0.025, 2.0  # PERIOD_S was 3.0 until 2026-11-06
REFERENCE = ROOT / 'mico/assets/pushup_reference.npz'


def build(env: MicoWalkEnv, depth: float = DEPTH_M) -> np.ndarray:
    """Solve each frame: straight hips/knees, planted toes, horizontal palm faces.

    The feet pivot on their front edges, as toes do in a human push-up. Requiring flat soles as well would force
    hip flexion. There are no wrists: shoulder pitch and elbow angle together keep the forearms vertical.
    """
    m, d = env.model, env.data
    base = m.key_qpos[m.key('walk_ready').id].copy()
    base[7:] = 0.
    foot, hand = (m.geom('left_' + n + '_collision').id for n in ('foot', 'hand'))
    names = ('ankle', 'shoulder_pitch', 'elbow')
    height, toe_pitch = .110, .8

    def pose(x, z):
        ankle, shoulder, elbow, pitch, y = x
        q = base.copy()
        q[:3] = [0., y, z]
        q[3:7] = [math.cos(pitch / 2), math.sin(pitch / 2), 0., 0.]
        for sign, side in ((1, 'left'), (-1, 'right')):
            for name, value in zip(names, x[:3]):
                q[m.joint(side + '_' + name).qposadr[0]] = sign * value
        q[m.joint('neck_pitch').qposadr[0]] = -.7
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        return q

    def toe():
        return d.geom_xpos[foot] + d.geom_xmat[foot].reshape(3, 3) @ np.array(
            [0., -m.geom_size[foot, 1], -m.geom_size[foot, 2]])

    def top_error(v):
        pitch, elbow = v
        pose([pitch - toe_pitch, -pitch - elbow, elbow, pitch, 0.], height)
        return [toe()[2] * 100, (d.geom_xpos[hand, 2] - m.geom_size[hand, 2]) * 100]

    top = least_squares(top_error, [1.2, 1.2], bounds=([.5, 0.], [1.7, 2.2]), max_nfev=250)
    if np.linalg.norm(top.fun) > 1e-5:
        raise RuntimeError('No straight-leg, flat-palm starting pose')
    pitch, elbow = top.x
    x = np.array([pitch - toe_pitch, -pitch - elbow, elbow, pitch, 0.])
    pose(x, height)
    target_foot, target_hand = toe()[1:].copy(), d.geom_xpos[hand, 1:].copy()
    joints = [m.joint('left_' + n) for n in names]
    lo = np.r_[[j.range[0] for j in joints], .5, -.15]
    hi = np.r_[[j.range[1] for j in joints], 1.7, .15]

    def residual(v, z):
        pose(v, z)
        return np.r_[(toe()[1:] - target_foot) * 100,
                     (d.geom_xpos[hand, 1:] - target_hand) * 100,
                     (v[3] + v[1] + v[2]) * 3]  # palms' normal exactly vertical

    cycle = []
    for k in range(round(PERIOD_S / env.dt) + 1):
        z = height - depth * (.5 - .5 * math.cos(2 * math.pi * k * env.dt / PERIOD_S))
        sol = least_squares(residual, x, args=(z,), bounds=(lo, hi), max_nfev=150,
                            xtol=1e-10, ftol=1e-10, gtol=1e-10)
        if not sol.success or np.linalg.norm(sol.fun) > 1e-5:
            raise RuntimeError(f'No planted, flat-palm pose at frame {k}: {sol.fun}')
        x = sol.x
        cycle.append(pose(x, z).copy())
    cycle = np.asarray(cycle)
    cycle[-1] = cycle[0]

    # Record the actual torso path of a gentle servo-target blend from the walking stance. Training includes this
    # entry once; only the subsequent three-second repetition loops. Pads/feet may reposition during the entry.
    d.qpos[:], d.qvel[:] = env.fours[0], 0.
    env.targets = env.fours[0, env.act_qpos].copy()
    if env.guard is not None:
        env.guard.reset(env.targets)
    env._set_ctrl()
    mujoco.mj_forward(m, d)
    entry = []
    for k in range(round(INTRO_S / env.dt)):
        a = .5 - .5 * math.cos(math.pi * min(k * env.dt / 1.5, 1.))
        target = (1 - a) * env.fours[0, env.act_qpos] + a * cycle[0, env.act_qpos]
        q = d.qpos.copy()
        q[env.act_qpos] = target  # nominal servo targets; torso follows the physical simulation
        entry.append(q)
        env.targets = target.copy()
        env._set_ctrl()
        for _ in range(env.n_substeps):
            env._physics_step()
    cycle[:, :2] += d.qpos[:2] - cycle[0, :2]
    return np.concatenate([entry, cycle])


def verify(env: MicoWalkEnv, qpos: np.ndarray) -> dict:
    """Play entry and four complete physical repetitions, judging all three settled repetitions."""
    m, d = env.model, env.data
    d.qpos[:], d.qvel[:] = qpos[0], 0.
    env.targets = qpos[0, env.act_qpos].copy()
    if env.guard is not None:
        env.guard.reset(env.targets)
    env._set_ctrl()
    mujoco.mj_forward(m, d)
    intro, steps = round(INTRO_S / env.dt), round(PERIOD_S / env.dt)
    frames, contacts, tilt, torque, bad = [], [], [], [], set()
    allowed = {s + '_' + n + '_collision' for s in ('left', 'right') for n in ('foot', 'hand')}
    knees = [m.joint(s + '_knee').qposadr[0] for s in ('left', 'right')]
    hips = [m.joint(s + '_hip_pitch').qposadr[0] for s in ('left', 'right')]
    for k in range(intro + 4 * steps):
        j = k + 1 if k + 1 < intro else intro + (k + 1 - intro) % steps
        env.targets = qpos[j, env.act_qpos].copy()
        env._set_ctrl()
        for _ in range(env.n_substeps):
            env._physics_step()
        for c in d.contact[:d.ncon]:
            if env.floor_id in (c.geom1, c.geom2):
                name = m.geom(c.geom1 if c.geom2 == env.floor_id else c.geom2).name
                if name not in allowed:
                    bad.add(name)
        if k >= intro + steps:
            frames.append(d.qpos.copy())
            contacts.append(env._contacts(hands=True)[0])
            up = d.geom_xmat[env.hand_geoms].reshape(2, 3, 3)[:, 2, 2]
            tilt.append(np.rad2deg(np.arccos(np.clip(up, -1., 1.))))
            torque.append(np.max(np.abs(d.actuator_force[env.act_ids]) / env.force_max))
    frames, tilt = np.asarray(frames), np.asarray(tilt)
    depths = np.ptp(frames[:, 2].reshape(3, steps), axis=1)
    report = dict(model_hash=env.model_id, intro_s=INTRO_S, period_s=PERIOD_S, target_depth_m=DEPTH_M,
                  measured_depth_mm=(depths * 1000).tolist(), support_fraction=np.mean(contacts, axis=0).tolist(),
                  max_hand_tilt_deg=float(tilt.max()), max_knee_bend_deg=float(np.rad2deg(np.abs(frames[:, knees])).max()),
                  max_hip_bend_deg=float(np.rad2deg(np.abs(frames[:, hips])).max()),
                  unexpected_floor_contacts=sorted(bad), peak_fraction_of_model_stall_torque=float(max(torque)))
    if (min(depths) < .018 or min(report['support_fraction']) < .95 or bad or
            report['max_hand_tilt_deg'] > 5 or report['max_knee_bend_deg'] > 8 or report['max_hip_bend_deg'] > 8):
        raise RuntimeError(f'Push-up did not pass physical playback: {report}')
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save', action='store_true')
    p.add_argument('--report', type=Path)
    args = p.parse_args()
    e = MicoWalkEnv(config=task_config('knuckle_walk', randomize=False, obs_noise=0., push_velocity=0.))
    qpos = build(e)
    report = verify(e, qpos)
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    if args.save:
        np.savez(REFERENCE, qpos=qpos, turned=np.zeros(len(qpos)), dt=e.dt, model_hash=e.model_id,
                 intro_steps=round(INTRO_S / e.dt))
        print(f'wrote {REFERENCE}')

if __name__ == '__main__':
    main()
