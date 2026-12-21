"""Generate two independent flat-lane policy rollouts and judge the race on the foremost CAD point."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/tile-sprint"
CRAB = ROOT / "robots/crab-hd1910-hang/out"
MONKEY = ROOT / "robots/harambot-v1.1/mico-mujoco"
sys.path[:0] = [str(ROOT / "gym"), str(MONKEY)]
START = 135
TRACK = 2.0
DT = 0.02
TICKS = 1110


def crab():
    from robogym.evaluate import load_policy, start_poses
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task

    r = load_robot(str(ROOT / "gym/robots/crab-hd1910-hang.toml"), n_variants=1)
    r.bam.vin, r.bam.vin_range = 7.4, (6.6, 8.4)
    task = load_task(str(ROOT / "gym/tasks/walk-stride13.toml"))
    run = "crab-hang3-walk-stride13-7v4-s0"
    policy = load_policy(ROOT / "gym/runs" / run / "policy.onnx")
    env = Env(r, task, 1, seed=10, evaluate=True, auto_reset=False)
    env.reset_to(start_poses(r, "home", 1))
    seq, speeds, contacts = [], [], []
    for i in range(TICKS):
        t = (i - START) * DT
        cmd = 0 if t < 0 else 2.0 if t < 4.4 else 1.24 if t < 9.0 else 2.0
        env.set_commands([[cmd, 0.0, 0.0]])
        _, _, term, _ = env.step(policy(env.observe()))
        assert not term[0], ("Snappy fell", i)
        seq.append(env.sim.qpos[0].copy())
        speeds.append(cmd * env.h)
        contacts.append(np.asarray(env.contact[0]).copy())
    model = mj.MjModel.from_xml_path(str(CRAB / "mjcf/crab_hd1910.xml"))
    assert [r.model.joint(j).name for j in range(r.model.njnt)] == [
        model.joint(j).name for j in range(model.njnt)
    ]
    env.close()
    return model, np.array(seq), np.array(speeds), np.array(contacts), run


def monkey():
    import torch
    from mico.skills import SkillController, load_policy, make_sim

    torch.set_num_threads(1)
    run = json.loads((MONKEY / "runs/studio_policies.json").read_text())["walk"]
    env = make_sim(seed=0, terrain="flat", hardware_fitted=True, tuned=True)
    skill = SkillController(env, {"walk": load_policy(MONKEY / "runs" / run)})
    seq, speeds, contacts = [], [], []
    last = 0.0
    for i in range(TICKS):
        t = (i - START) * DT
        if t < 0:
            env.body_control.stand_pose.levels = (
                0,
                0,
                -0.61 if -1.96 <= t < -0.74 else 0,
                0.27 if -1.96 <= t < -0.74 else 0,
                0,
                0,
            )
        cmd = 0 if t < 0 else 0.094 if t < 5.3 else 0.225 if t < 8.3 else 0.101
        if cmd != last:
            skill.set_command([cmd, 0, 0])
            last = cmd
        skill.step()
        seq.append(env.data.qpos.copy())
        contacts.append(env._contacts(hands=False)[0].copy())
        speeds.append(cmd)
    print("Harambot transitions", skill.log, flush=True)
    assert np.min(np.array(seq)[:, 2]) > 0.125
    model = mj.MjModel.from_xml_path(str(MONKEY / "mico/assets/mico.xml"))
    env.close()
    return model, np.array(seq), np.array(speeds), np.array(contacts), run


def local_hulls(folder, names, rest, basis):
    parts = json.loads((folder / "parts.json").read_text())["parts"]
    buf = (folder / "parts.bin").read_bytes()
    hulls = {}
    for b, name in enumerate(names):
        blocks = [
            np.frombuffer(buf, "<f4", p["nvert"] * 3, p["offset"]).reshape(-1, 3)
            for p in parts
            if p["body"] == name
        ]
        if not blocks:
            continue
        v = np.vstack(blocks) * 0.001
        v = v[ConvexHull(v).vertices]
        hulls[b] = (v - rest[b]) @ basis[b]
    return hulls


def stage(name, model, seq, speed, contacts, run):
    # Rotate and translate the entire take once; preserve stride length and lateral wander.
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    rest = d.xpos.copy()
    basis = d.xmat.copy().reshape(-1, 3, 3)
    names = [model.body(i).name for i in range(model.nbody)]
    vec = seq[START + 750, :2] - seq[START - 1, :2]
    align = Rotation.from_euler("z", -np.arctan2(vec[1], vec[0]))
    seq[:, :3] = align.apply(seq[:, :3] - np.r_[seq[START - 1, :2], 0])
    seq[:, 3:7] = (align * Rotation.from_quat(seq[:, [4, 5, 6, 3]])).as_quat()[
        :, [3, 0, 1, 2]
    ]
    xyz, rot = [], []
    for q in seq:
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        xyz.append(d.xpos.copy())
        rot.append(d.xmat.copy().reshape(-1, 3, 3))
    xyz, rot = np.array(xyz), np.array(rot)
    hulls = local_hulls(
        CRAB / "studio" if name == "Snappy" else MONKEY / "cad", names, rest, basis
    )
    lows, highs = [], []
    for b, v in hulls.items():
        local = np.einsum("tij,kj->tik", rot[:, b], v)
        lows.append(xyz[:, b] + local.min(axis=2))
        highs.append(xyz[:, b] + local.max(axis=2))
    lo, hi = np.min(lows, axis=0), np.max(highs, axis=0)
    offset = np.array(
        [-0.018 - hi[START - 1, 0], -0.300 if name == "Snappy" else 0.300, 0]
    )
    lo += offset
    hi += offset
    xyz[:, 1:] += offset
    seq[:, :3] += offset
    print(
        name,
        run,
        "y extent",
        lo[:, 1].min().round(3),
        hi[:, 1].max().round(3),
        "ground",
        np.percentile(lo[:, 2], [0, 50, 100]).round(4),
        "z peak",
        hi[:, 2].max().round(3),
        flush=True,
    )
    np.savez(
        OUT / f"{name}.npz",
        xyz=xyz,
        rot=rot,
        rest=rest,
        basis=basis,
        bodies=names,
        low=lo,
        high=hi,
        qpos=seq,
        run=run,
        speed=speed,
        contacts=contacts,
        dt=DT,
        start=START,
    )
    return hi[:, 0]


def crossing(x):
    j = np.where(x >= TRACK)[0][0]
    return j - 1 + (TRACK - x[j - 1]) / (x[j] - x[j - 1])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    s = stage("Snappy", *crab())
    h = stage("Harambot", *monkey())
    x = np.arange(START, TICKS, 50)
    print(
        "seconds / Snappy / Harambot / lead",
        np.c_[(x - START) * DT, s[x], h[x], s[x] - h[x]].round(3),
        sep="\n",
    )
    print("finish", [(crossing(y) - START) * DT for y in [s, h]])
