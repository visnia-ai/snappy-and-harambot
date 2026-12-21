"""Two independent flat-floor MuJoCo takes. No hardware connection."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

ROBOT = Path(__file__).resolve().parents[2]
SIM = ROBOT / "mico-mujoco"
OUT = ROBOT / "out_social/banana"
sys.path.insert(0, str(SIM))
from mico.skills import SkillController, load_policy, make_sim

FPS = 30
CUTS = {
    0: "Walk, stop, look left",
    90: "Face",
    120: "Banana",
    147: "Eyes",
    164: "Banana detail",
    176: "Drop and dash",
    271: "Three bites",
}
N = 342


def shoot(policies, walking):
    env = make_sim(seed=0, terrain="flat", hardware_fitted=True, tuned=True)
    skill = SkillController(env, policies)
    assert np.isclose(env.dt, 0.02)
    take = []
    for i in range(390 if walking else 824):
        if walking:
            if i == 50:
                skill.set_command([0.16, 0, 0])
            if i == 182:
                skill.set_command([0, 0, 0])
            if i >= 213:
                # The same head axes as the phone in Stand. A small second dip on the eyes cut.
                assert skill.state == "stand"
                env.body_control.stand_pose.levels = (0, 0, 0.84, 0.42 if i < 331 else 0.62, 0, 0)
        else:
            if i == 50:
                skill.fours()
            if i == 92:
                skill.set_command([0.20, 0, 0])
            if i == 312:
                skill.set_command([0, 0, 0])
            if i == 337:
                # The head dips of three push-ups sell the replacement animation.
                skill.pushup()
        skill.step()
        take.append(env.data.qpos.copy())
    print(skill.log, flush=True)
    env.close()
    return np.array(take)


def direction(degrees):
    a = np.radians(degrees)
    return np.array([np.sin(a), -np.cos(a), 0.0])


def at(model, seq, t):
    j = int(t)
    v = np.empty(model.nv)
    q = seq[j].copy()
    mj.mj_differentiatePos(model, v, 1, q, seq[j + 1])
    mj.mj_integratePos(model, q, v, t - j)
    return q


def stage(seq, anchor, heading):
    # A rigid change of coordinates for a complete take, including every ground contact.
    xy = seq[anchor, :2].copy()
    angle = np.radians(heading)
    cs, sn = np.cos(angle), np.sin(angle)
    seq[:, :2] = (seq[:, :2] - xy) @ [[cs, sn], [-sn, cs]]
    rotate = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
    for q in seq:
        mj.mju_mulQuat(q[3:7], rotate, q[3:7].copy())
    return seq


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    runs = json.loads((SIM / "runs/studio_policies.json").read_text())
    selected = {s: runs[s] for s in ("walk", "knuckle_walk", "pushup")}
    policies = {s: load_policy(SIM / "runs" / run) for s, run in selected.items()}
    model = mj.MjModel.from_xml_path(str(SIM / "mico/assets/mico.xml"))
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    rest = d.xpos.copy()
    basis = d.xmat.copy().reshape(-1, 3, 3)
    names = [model.body(b).name for b in range(model.nbody)]
    look, rush = (shoot(policies, take) for take in (True, False))
    np.savez(OUT / "takes.npz", look=look, rush=rush, dt=0.02, runs=json.dumps(selected))

    # Look along the second take. The reverse angle of the fruit hides the reset.
    start_fwd = look[181, :2] - look[85, :2]
    look = stage(look, 256, 12 - np.degrees(np.arctan2(start_fwd[0], -start_fwd[1])))
    d.qpos[:] = look[260]
    mj.mj_kinematics(model, d)
    fwd = -d.body("head").xmat.reshape(3, 3)[:, 1]
    bearing = np.degrees(np.arctan2(fwd[0], -fwd[1]))
    delta = rush[330, :2] - rush[45, :2]
    rush = stage(rush, 45, bearing - np.degrees(np.arctan2(delta[0], -delta[1])))
    fruit = direction(bearing) * (np.linalg.norm(delta) + 0.247)
    rate = np.arange(N)
    # The drop plays at 1.45x and the running section at 1.89x. Match each dip to a bite.
    times = np.where(
        rate < 176,
        84 + rate * 50 / FPS,
        np.interp(
            rate,
            [176, 195, 265, 270, 271, 278, 283, 288, 292, 297, 301, 306, 316, 341],
            [46, 92, 312, 322, 335, 371, 430, 480, 545, 601, 655, 711, 763, 804],
        ),
    )
    positions, rotations, qpos = [], [], []
    for frame, t in enumerate(times):
        d.qpos[:] = at(model, look if frame < 176 else rush, t)
        mj.mj_kinematics(model, d)
        positions.append(d.xpos.copy())
        rotations.append(d.xmat.copy().reshape(-1, 3, 3))
        qpos.append(d.qpos.copy())
    qpos = np.array(qpos)
    assert np.all(np.isfinite(qpos))
    assert 44 < np.rad2deg(qpos[108, model.joint("neck_yaw").qposadr[0]]) < 60
    assert qpos[:176, 2].min() > 0.135 and qpos[199:, 2].min() > 0.085
    assert np.linalg.norm(qpos[269, :2] - qpos[194, :2]) > 0.48
    print("Gaze and run bearing", round(bearing, 1), "fruit (m)", fruit.round(3), selected)
    np.savez(
        OUT / "motion.npz",
        xyz=positions,
        rot=rotations,
        rest=rest,
        basis=basis,
        bodies=names,
        qpos=qpos,
        fruit=fruit,
        times=times,
        cuts=list(CUTS),
        titles=list(CUTS.values()),
        fps=FPS,
    )


if __name__ == "__main__":
    main()
