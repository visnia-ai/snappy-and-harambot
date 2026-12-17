"""Pollen's production Microduck walk (velstand.onnx, v8) in our simulator: the servo duty of an XL330 robot that is
proven on real hardware, to calibrate what robogym calls an XL330's continuous torque.

    cd gym && ../.venv/bin/python references/microduck/vet_velstand.py      # -> references/microduck/duty.json

The policy is run as Pollen's own simulator runs it (pollen-robotics/microduck_rl, scripts/infer_policy.py, read):
- observation (61): IMU gyro (`imu_ang_vel`), gravity projected into the trunk frame, joint positions relative to
  DEFAULT_POSE, joint velocities, the last action, and the 13-slot command [vx, vy, wz, head (4), body pose (6)];
- action (14, in DEFAULT_POSE's joint order): servo target = DEFAULT_POSE + action (scale 1.0), no delay;
- 200 Hz physics, 50 Hz policy; the servos are BAM's XL330 m6 at firmware gain 200 and 7.4 V (their defaults).
The robot is Pollen's ground-contact model (robot_groundcontact.xml from microduck_rl at the policy's training
commit 3750776, put next to our bundle's meshes in gym/bundles/microduck/mjcf: see PROVENANCE.md), with robogym's BAM
port (robogym/bam.py). Differences from Pollen's rehearsal: their BAM sags the supply under load (gain 0.1 V per N m,
floor 6 V; ours holds --vin), and the policy was trained with +-1 deg servo backlash. Our replay walks forward slower
than commanded (about a third), so its walking duty probably understates the robot's: on the safe side.

Every command runs in --worlds worlds for --seconds; the first 1.5 s are ignored. Per servo, the RMS torque over all
the walking commands together is the duty the real robot sustains; the worst servo's is the proven-safe line.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from robogym.bam import bam_step_cpu
from robogym.evaluate import SETTLE_S, summarize
from robogym.robot import load_robot

HERE = Path(__file__).resolve().parent
GYM = HERE.parents[1]
POLICY_JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
                 "head_pitch", "head_yaw", "head_roll", "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
                 "right_knee", "right_ankle"]
DEFAULT_POSE = np.array([0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491, 0.0, 0.0,
                         0.0, 0.0873, 0.4579, 0.0049, -0.4530], np.float32)
# Commands in m/s and rad/s, inside what it was trained on (vx +-0.4, vy +-0.3, wz +-1.0).
COMMANDS = [("stand", (0.0, 0.0, 0.0)), ("forward", (0.4, 0.0, 0.0)), ("forward, half", (0.2, 0.0, 0.0)),
            ("backward", (-0.4, 0.0, 0.0)), ("sideways", (0.0, 0.3, 0.0)), ("sideways, right", (0.0, -0.3, 0.0)),
            ("turn", (0.0, 0.0, 1.0)), ("turn, right", (0.0, 0.0, -1.0))]


def gravity_in(quat: np.ndarray) -> np.ndarray:
    """World gravity (0, 0, -1) in the frame of a body with orientation `quat` (w, x, y, z)."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat)
    return R.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, default=HERE / "velstand.onnx")
    ap.add_argument("--robot", type=Path, default=GYM / "bundles" / "microduck" / "microduck-bam-pollen-gc.toml")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--vin", type=float, default=7.4, help="supply voltage (V)")
    ap.add_argument("--out", type=Path, default=HERE / "duty.json")
    a = ap.parse_args()
    t0 = time.time()

    r = load_robot(str(a.robot), n_variants=1)             # BAM actuators, armature and friction as robogym trains
    m = r.model
    assert r.dt == 0.02 and abs(m.opt.timestep - 0.005) < 1e-9, "Pollen's policy runs 200 Hz physics, 50 Hz control"
    jid = [m.joint(j).id for j in POLICY_JOINTS]
    pq, pv = np.array([m.jnt_qposadr[j] for j in jid]), np.array([m.jnt_dofadr[j] for j in jid])
    to_rg = np.array([POLICY_JOINTS.index(j) for j in r.joints])        # policy order -> robogym's (actuator) order
    by_joint = {int(m.actuator_trnid[k, 0]): k for k in range(m.nu)}
    act = np.array([by_joint[j] for j in jid])                          # actuators in policy order
    gyro = m.sensor("imu_ang_vel")
    gyro_adr = int(m.sensor_adr[gyro.id])
    trunk = m.body(r.manifest["base_body"]).id
    back = np.array([POLICY_JOINTS.index(j) for j in r.joints])         # policy order -> robogym's, for the report
    feet = [m.geom(f).id for f in r.feet]
    floor = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE}
    policy = ort.InferenceSession(str(a.policy), providers=["CPUExecutionProvider"])
    inp = policy.get_inputs()[0].name
    bam = r.bam

    worlds = []
    for label, c in COMMANDS:
        for k in range(a.worlds):
            d = mujoco.MjData(m)
            d.qpos[:] = r.settled_qpos
            yaw = np.random.default_rng(100 + k).uniform(-np.pi, np.pi)    # heading does not matter
            d.qpos[r.base_qpos + 3:r.base_qpos + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mujoco.mj_forward(m, d)
            worlds.append(dict(d=d, cmd=np.array([*c, *[0.0] * 10], np.float32), last=np.zeros(14, np.float32)))

    steps, skip = int(a.seconds / r.dt), int(SETTLE_S / r.dt)
    vel, tq, qd, contact, slip, power = [], [], [], [], [], []
    falls = np.zeros(len(worlds), int)
    for t in range(steps):
        rows = [[] for _ in range(6)]
        for i, w in enumerate(worlds):
            d = w["d"]
            obs = np.concatenate([d.sensordata[gyro_adr:gyro_adr + 3], gravity_in(d.xquat[trunk]),
                                  d.qpos[pq] - DEFAULT_POSE, d.qvel[pv], w["last"], w["cmd"]]).astype(np.float32)
            action = policy.run(None, {inp: obs[None]})[0][0].astype(np.float32)
            w["last"] = action
            target = (DEFAULT_POSE + action)[to_rg]
            for _ in range(r.decimation):
                bam_step_cpu(bam, m, d, target[r.bam_joints], r.qpos_adr[r.bam_joints], r.dof_adr[r.bam_joints],
                             a.vin, bam.kp_fw, 1.0, act=r.bam_joints)
            if t >= skip:
                v6 = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, trunk, v6, 1)   # trunk frame: x forward
                force, dq = d.actuator_force[act], d.qvel[pv]
                touch = np.zeros(len(feet), bool)
                for con in d.contact[:d.ncon]:
                    for f, g in enumerate(feet):
                        if (con.geom1 == g and con.geom2 in floor) or (con.geom2 == g and con.geom1 in floor):
                            touch[f] = True
                fv = []
                for g in feet:
                    gv = np.zeros(6)
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, gv, 0)
                    fv.append(np.hypot(gv[3], gv[4]))
                for lst, val in zip(rows, (np.array([v6[3], v6[4], v6[2]]), force[back], dq[back], touch,
                                           np.array(fv) * touch, float(np.abs(force * dq).sum()))):
                    lst.append(val)
            up = -gravity_in(d.xquat[trunk])[2]
            if up < np.cos(np.radians(60)) or d.qpos[r.base_qpos + 2] < 0.4 * r.home_height:
                falls[i] += 1                                   # down: count it and stand it up again
                d.qpos[:], d.qvel[:] = r.settled_qpos, 0.0
                mujoco.mj_forward(m, d)
                w["last"] = np.zeros(14, np.float32)
        if t >= skip:
            for lst, x in zip((vel, tq, qd, contact, slip, power), rows):
                lst.append(x)

    h = r.home_height
    task_cmds = [(label, [c[0] / h, c[1] / h, c[2]]) for label, c in COMMANDS]     # summarize's units
    report = summarize(r, "velstand v8 (Pollen), as their simulator runs it", task_cmds, a.worlds, a.seconds,
                       vel, tq, qd, contact, slip, power, falls)
    T = np.array(tq)                                                    # (time, world, joint), N m
    walking = slice(a.worlds, len(worlds))                              # every command but "stand"
    rms_walk = np.sqrt((T[:, walking] ** 2).mean((0, 1)))
    rms_stand = np.sqrt((T[:, :a.worlds] ** 2).mean((0, 1)))
    per_cmd = {label: dict(zip(r.joints, np.round(np.sqrt((T[:, i * a.worlds:(i + 1) * a.worlds] ** 2).mean((0, 1))), 4)))
               for i, (label, _) in enumerate(COMMANDS)}
    worst = int(rms_walk.argmax())
    report.update(
        policy=str(a.policy.name), supply_v=a.vin, firmware_kp=float(bam.kp_fw),
        duty=dict(rms_nm_walking=dict(zip(r.joints, np.round(rms_walk, 4).tolist())),
                  rms_nm_standing=dict(zip(r.joints, np.round(rms_stand, 4).tolist())),
                  worst_walking_joint=r.joints[worst], worst_walking_rms_nm=round(float(rms_walk[worst]), 4),
                  rms_nm_by_command={k: {j: float(v) for j, v in d.items()} for k, d in per_cmd.items()}),
        seconds_wall=round(time.time() - t0, 1))
    a.out.write_text(json.dumps(report, indent=1))
    print(", ".join(f"{c['label']} {c['tracking']:.0%}" for c in report["commands"]), f"| falls {report['falls']}")
    print(f"walking duty, RMS N m (worst first): " + ", ".join(
        f"{r.joints[k]} {rms_walk[k]:.3f}" for k in np.argsort(-rms_walk)[:6]))
    print(f"standing, worst: {r.joints[int(rms_stand.argmax())]} {rms_stand.max():.3f} N m | {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
