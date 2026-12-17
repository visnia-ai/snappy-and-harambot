"""Export Harambot's active body policies for the robot (hardware/harambot_runtime, numpy only) and check them.

    cd robots/harambot-v1.1/mico-mujoco && ../../../.venv/bin/python ../hardware/export_robot_policies.py

Writes ../out_robot/ (generated, not committed): policies/<task>.npz per skill in runs/default_policies.json,
robot.json and the stock right-arm wave. Then, per skill, steps the simulator with the SB3 policy for
CHECK_STEPS and requires the runtime to give the same observation, action and servo targets at every step
(harambot_runtime.task / policy), and the torso height from the joint angles (harambot_runtime.kinematics) to match
the simulator's while the robot stands or sits. A mismatch stops the export.

--policy TASK=RUN --out DIR exports other runs for a test without touching ../out_robot: DIR gets a copy of the
existing bundle with those skills' policies replaced (and checked). A run made by scripts/make_symmetric_policy.py
is exported with its mirror mapping (harambot_runtime/policy.py). On the Pi: `-m harambot_runtime run --root DIR`.

Skating policies are not exported: they need the skates fitted and their own env (mico.rollerblade).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import asdict, fields
from pathlib import Path

import mujoco
import numpy as np

MICO = Path.cwd()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(MICO)), sys.path.insert(0, str(HERE))
from mico import wave  # noqa: E402
from mico.env import (ACT_JOINTS, LEG_JOINTS, REFERENCE_TASKS, MicoWalkEnv, task_config)  # noqa: E402
from mico.servo import MICO_KP  # noqa: E402
from mico.skills import Thresholds, load_policy, uses_gait_clock  # noqa: E402
from harambot_runtime.config import apply_calibration  # noqa: E402
from harambot_runtime.kinematics import Kinematics  # noqa: E402
from harambot_runtime.policy import Policy  # noqa: E402
from harambot_runtime.task import Task  # noqa: E402
import servo_bench  # noqa: E402

OUT = HERE.parent / "out_robot"
CHECK_STEPS = 300  # 6 s per skill
CONTACT_GEOMS = ("left_foot_collision", "right_foot_collision", "left_hand_collision", "right_hand_collision",
                 "torso_collision", "head_collision")
# Body frame of the BNO085 chip in the torso (CAD frame: +X the robot's left, -Y forward, +Z up). The CAD puts the
# Adafruit 4754 board with its STEP x up, y to the robot's right, z toward the belly (mico_robot.py, imu_cs); the
# chip's sensor axes are taken to be the board's STEP axes: confirm with `python -m harambot_runtime check`.
IMU_TO_TORSO = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]  # columns: board x, y, z in the torso frame


def export_task(task: str, run: Path) -> tuple[dict, MicoWalkEnv]:
    pol = load_policy(run)
    assert pol.task == task, (run, pol.task, task)
    env = MicoWalkEnv(config=task_config(task, push_velocity=0.0, episode_seconds=1e9, randomize=False, obs_noise=0.0))
    env.set_gait_clock(uses_gait_clock(task, pol.model))
    env.reset(seed=0)
    sd = {k: v.detach().cpu().numpy() for k, v in pol.model.policy.state_dict().items()}
    lin = sorted({int(k.split(".")[2]) for k in sd if k.startswith("mlp_extractor.policy_net.") and k.endswith(".weight")})
    acts = [type(m).__name__ for m in pol.model.policy.mlp_extractor.policy_net if not hasattr(m, "weight")]
    assert set(acts) == {"ELU"}, acts
    assert not pol.model.policy.squash_output
    ws = [sd[f"mlp_extractor.policy_net.{i}.weight"] for i in lin] + [sd["action_net.weight"]]
    bs = [sd[f"mlp_extractor.policy_net.{i}.bias"] for i in lin] + [sd["action_net.bias"]]
    cfg, st = env.cfg, env.cfg.style
    data = dict(task=task, run=run.name, dt=env.dt, gait_period=cfg.gait_period, n_layers=len(ws),
                obs_mean=pol.norm.obs_rms.mean, obs_var=pol.norm.obs_rms.var, obs_epsilon=pol.norm.epsilon,
                clip_obs=pol.norm.clip_obs, action_scales=env.action_scales, ctrl_lo=env.ctrl_lo, ctrl_hi=env.ctrl_hi,
                default_act=env.default_act, goal_act=env.goal_act, goal_height=env.goal_height, obs_scale=env._obs_scale,
                ref_act=env.ref_act, ref_gravity=env.ref_gravity, ref_intro_steps=env.ref_intro_steps,
                track_pose_sigma=cfg.track_pose_sigma, track_gravity_sigma=cfg.track_gravity_sigma,
                vx_range=cfg.vx_range, vy_range=cfg.vy_range, wz_range=cfg.wz_range,
                **{f"w{i}": w for i, w in enumerate(ws)}, **{f"b{i}": b for i, b in enumerate(bs)},
                **{f"style_{f.name}": getattr(st, f.name) for f in fields(st)})
    if type(pol.model.policy).__name__ == "SymmetricPolicy":
        from mico.mirror import JOINT_PERM, JOINT_SIGN, OBS_PERM, OBS_SIGN

        p = pol.model.policy
        assert np.allclose(p.obs_mean.numpy(), pol.norm.obs_rms.mean, atol=1e-6) and np.allclose(p.obs_var.numpy(), pol.norm.obs_rms.var, rtol=1e-5)
        data.update(mirror_obs_perm=OBS_PERM, mirror_obs_sign=OBS_SIGN, mirror_act_perm=JOINT_PERM, mirror_act_sign=JOINT_SIGN)
    if task == "knuckle_walk":
        env.set_config(env.cfg)  # makes fours_act
        data["fours_act"] = env.fours_act
    return data, env


def check_task(data: dict, env: MicoWalkEnv, kin: Kinematics) -> dict:
    """Step the simulator with SB3 and the runtime side by side; returns the largest differences."""
    pol = load_policy(MICO / "runs" / data["run"])
    task, runtime, net = data["task"], Task(data), Policy(data)
    cmd = np.array([0.15, 0.0, 0.2]) if task in ("walk", "knuckle_walk") else np.array([0.5, 0, 0]) if task == "run" else np.zeros(3)
    env.fixed_command, env.command = cmd.copy(), cmd.copy()
    if task == "posture":
        env.fixed_goal, env.goal = 1, 1  # sit down: exercises the goal pose
    if task in REFERENCE_TASKS:
        env.restart_reference()
    runtime.command, runtime.goal = env.command.copy(), int(env.goal)
    runtime.phase, runtime.ref_t, runtime.last_action = float(env.phase), float(env.ref_t), env.last_action.copy()
    m, d = env.model, env.data
    worst = dict(obs=0.0, action=0.0, targets=0.0, height=0.0, height_samples=0)
    obs = env._obs()
    for _ in range(CHECK_STEPS):
        R = env._base_rotation()
        gyro = d.sensordata[env.gyro_adr:env.gyro_adr + 3].copy()
        q, dq = d.qpos[env.act_qpos].copy(), d.qvel[env.act_qvel].copy()
        mine = runtime.observation(gyro, -R[2], q, dq)
        worst["obs"] = max(worst["obs"], float(np.abs(mine - obs).max()))
        a_sb3, a_np = pol.act(obs), net.act(obs)
        worst["action"] = max(worst["action"], float(np.abs(np.clip(a_sb3, -1, 1) - a_np).max()))
        targets = runtime.apply_action(a_sb3)
        env.step(a_sb3)
        worst["targets"] = max(worst["targets"], float(np.abs(targets - env.targets).max()))
        runtime.advance()
        obs = env._obs()
        R = env._base_rotation()
        feet, _, _, _ = env._contacts(hands=task in ("knuckle_walk", "pushup"))
        if R[2, 2] > 0.9 and np.linalg.norm(d.qvel[:6]) < 0.3 and (feet.all() or task == "posture"):
            h = kin.height(d.qpos[env.act_qpos], -R[2])
            worst["height"] = max(worst["height"], abs(h - float(d.qpos[2])))
            worst["height_samples"] += 1
    return worst


def kinematics_spec(m: mujoco.MjModel) -> dict:
    torso = m.body("torso").id
    joint_index = {m.joint(j).id: i for i, j in enumerate(ACT_JOINTS)}
    chains = []
    for name in CONTACT_GEOMS:
        g = m.geom(name)
        b, path = int(g.bodyid[0]), []
        while b != torso:
            path.append(b)
            b = int(m.body_parentid[b])
        bodies = []
        for b in reversed(path):
            js = [j for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
            assert len(js) <= 1 and all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in js), m.body(b).name
            j = js[0] if js else None
            bodies.append(dict(body=m.body(b).name, pos=m.body_pos[b].tolist(), quat=m.body_quat[b].tolist(),
                               joint=joint_index[j] if j is not None else None,
                               axis=m.jnt_axis[j].tolist() if j is not None else None,
                               joint_pos=m.jnt_pos[j].tolist() if j is not None else None))
        Rg = np.zeros(9)
        mujoco.mju_quat2Mat(Rg, m.geom_quat[g.id])
        Rg, pg = Rg.reshape(3, 3), m.geom_pos[g.id]
        if m.geom_type[g.id] == mujoco.mjtGeom.mjGEOM_BOX:
            s = m.geom_size[g.id]
            local = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
            radii = np.zeros(8)
        elif m.geom_type[g.id] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g.id]
            local = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            radii = np.zeros(len(local))
        elif m.geom_type[g.id] == mujoco.mjtGeom.mjGEOM_SPHERE:
            local, radii = np.zeros((1, 3)), np.array([m.geom_size[g.id][0]])
        else:
            raise ValueError(f"{name}: geom type {m.geom_type[g.id]}")
        pts = pg + local @ Rg.T
        chains.append(dict(geom=name, bodies=bodies, points=pts.round(6).tolist(), radii=radii.tolist()))
    return dict(chains=chains)


def export_wave(robot):
    joints = robot["joints"]
    indices = wave.act_indices([joint["name"] for joint in joints])
    base = np.array([joints[i]["default"] for i in indices])
    period = robot["dt"]
    times = np.linspace(0., wave.DURATION, round(wave.DURATION / period) + 1)
    targets = np.array([(1. - wave.weight(t)) * base + wave.weight(t) * wave.pose_at(t) for t in times])
    (OUT / "wave.json").write_text(json.dumps(dict(
        model=robot["body_model_hash"], period=period, joints=wave.ARM, targets=targets.tolist(),
    ), separators=(",", ":")) + "\n")


def export_variant(runs: dict, out: Path, base: Path = OUT):
    if not runs or out is None:
        raise SystemExit("--policy and --out go together")
    out, base = out.resolve(), base.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists: choose a new folder")
    robot = json.loads((base / "robot.json").read_text())
    env0 = MicoWalkEnv(config=task_config("walk"))
    if robot["body_model_hash"] != env0.model_id:
        # A model change that leaves the joints and the legs' kinematics alone (contact shapes, 2026-12-14) keeps the
        # base's other skills valid: a skill without a reference motion may then be replaced on its own. Its check
        # below still steps the current simulator beside the runtime.
        same = _same_numbers(kinematics_spec(env0.model), robot["kinematics"])
        stamped = sorted(set(runs) & set(REFERENCE_TASKS))
        if not same or stamped:
            raise SystemExit(f"{base} is for body model {robot['body_model_hash']}, the simulator is {env0.model_id}"
                             f"{'' if same else ' with other leg kinematics'}"
                             f"{f' and {stamped} use reference motions' if stamped else ''}: export the whole bundle first")
        print(f"{base.name}: body model {robot['body_model_hash']}, simulator {env0.model_id}; kinematics identical, "
              f"replacing {sorted(runs)} only", flush=True)
    kin = Kinematics(robot["kinematics"])
    shutil.copytree(base, out, ignore=shutil.ignore_patterns(".DS_Store", "robot.json.*"))
    for task, run in runs.items():
        assert task in robot["policies"], task
        data, env = export_task(task, MICO / "runs" / run)
        np.savez(out / "policies" / f"{task}.npz", **{k: np.asarray(v) for k, v in data.items()})
        worst = check_task(dict(np.load(out / "policies" / f"{task}.npz")), env, kin)
        robot["check"][task] = dict(run=run, body_model_hash=env0.model_id, **worst)
        ok = worst["obs"] < 1e-4 and worst["action"] < 1e-4 and worst["targets"] < 1e-6 and worst["height"] < 0.006
        print(f"{task:20s} {run}  obs {worst['obs']:.1e}  action {worst['action']:.1e}  targets {worst['targets']:.1e}  "
              f"height {worst['height'] * 1000:.1f} mm ({worst['height_samples']} samples)  {'ok' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            shutil.rmtree(out)
            raise SystemExit(f"{task}: the runtime does not match the simulator")
    (out / "robot.json").write_text(json.dumps(robot, indent=1) + "\n")
    print("wrote", out)


def _same_numbers(a, b, tol=1e-9) -> bool:
    """Two JSON-like structures equal, numbers within tol."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_numbers(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_numbers(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave-only", action="store_true", help="export the stock wave for the existing robot bundle")
    parser.add_argument("--policy", action="append", default=[], metavar="TASK=RUN", help="with --out: a run to export for a skill")
    parser.add_argument("--out", type=Path, help="with --policy: new bundle folder, a copy of --base with those policies")
    parser.add_argument("--base", type=Path, default=OUT, help="with --policy: the bundle to copy (default ../out_robot)")
    args = parser.parse_args()
    if args.wave_only:
        export_wave(json.loads((OUT / "robot.json").read_text()))
        return
    if args.policy or args.out:
        export_variant(dict(p.split("=", 1) for p in args.policy), args.out, args.base)
        return
    defaults = json.loads((MICO / "runs/default_policies.json").read_text())
    (OUT / "policies").mkdir(parents=True, exist_ok=True)
    env0 = MicoWalkEnv(config=task_config("walk"))
    m = env0.model
    kin_spec = kinematics_spec(m)
    kin = Kinematics(kin_spec)
    names = {v.replace(" ", "_"): k for k, v in servo_bench.HARAMBOT_IDS.items()}
    report = {}
    for task, run in defaults.items():
        data, env = export_task(task, MICO / "runs" / run)
        np.savez(OUT / "policies" / f"{task}.npz", **{k: np.asarray(v) for k, v in data.items()})
        worst = check_task(dict(np.load(OUT / "policies" / f"{task}.npz")), env, kin)
        report[task] = dict(run=run, **worst)
        ok = worst["obs"] < 1e-4 and worst["action"] < 1e-4 and worst["targets"] < 1e-6 and worst["height"] < 0.006
        print(f"{task:20s} obs {worst['obs']:.1e}  action {worst['action']:.1e}  targets {worst['targets']:.1e}  "
              f"height {worst['height'] * 1000:.1f} mm ({worst['height_samples']} samples)  {'ok' if ok else 'MISMATCH'}",
              flush=True)
        if not ok:
            raise SystemExit(f"{task}: the runtime does not match the simulator")
    robot = dict(
        robot="harambot-v1.1", body_model_hash=env0.model_id, dt=env0.dt,
        joints=[dict(name=j, id=names[j], lo=float(env0.ctrl_lo[i]), hi=float(env0.ctrl_hi[i]),
                     default=float(env0.default_act[i])) for i, j in enumerate(ACT_JOINTS)],
        legs=len(LEG_JOINTS),
        servo=dict(center=servo_bench.CENTER, ticks_per_rad=4096 / (2 * math.pi), kp=MICO_KP, baud=servo_bench.PI_BAUD,
                   sign=1, sign_confirmed=False,
                   note="joint angle = sign * (position - center) / ticks_per_rad: the MJCF's + turns the horn "
                        "positively about the servo's mate z against the case (export_mujoco.py), the same for every "
                        "joint; whether the Feetech position counts that way is not measured yet (servo_bench.py)"),
        imu=dict(address=0x4A, to_torso=IMU_TO_TORSO, confirmed=False,
                 note="columns: the BNO085's x, y, z in the torso frame, from the CAD board placement"),
        kinematics=kin_spec, thresholds=asdict(Thresholds()), goal_height=env0.goal_height.tolist(),
        policies={t: f"policies/{t}.npz" for t in defaults}, check=report)
    apply_calibration(robot, servo_bench.load_calibration())
    (OUT / "robot.json").write_text(json.dumps(robot, indent=1) + "\n")
    export_wave(robot)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
