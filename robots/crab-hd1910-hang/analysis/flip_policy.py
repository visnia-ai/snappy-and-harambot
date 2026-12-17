"""A trained flip policy of crab-hd1910-hang (a backflip, a barrel roll, any task with act_on_reference), played from
standing with the reference at t = 0, in robogym's CPU sim: did each world go upside down (the base's up axis, z
component, below -0.8), did it end standing (the last 0.4 s upright above 0.93, the base above 0.874 standing heights;
also with every foot down), how long it took (upside down; standing again, held 0.4 s), how violent it was (peak body
spin, rad/s; peak servo torque against stall; servo RMS against rated, a relative figure), and how often it strayed
from the reference far enough to end a training episode. The reference itself is measured the same way.

Two sets of worlds: the nominal robot with each world's joints started up to +-joint_noise rad off (seeded), and the
randomised robot (training's spread of mass, friction, servo gains, sensor noise; no pushes). Films world 0 of the
nominal set in the print colours (flip_replay.py's film), at half speed.

    .venv/bin/python robots/crab-hd1910-hang/analysis/flip_policy.py gym/runs/<run> [--policy policy.onnx | zero]
        [--task NAME] [--worlds 16] [--seconds S] [--film out/pictures/<name>.mp4] [--out result.json]
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(REPO / "gym"))
sys.path.insert(0, str(HERE / "analysis"))

MANIFEST = REPO / "gym" / "robots" / "crab-hd1910-hang.toml"
UPSIDE_DOWN = -0.8
STAND_UP, STAND_H, HOLD_S = 0.93, 0.874, 0.4


def held_from(ok, hold):
    """(T, B) bool -> (B,) first step index from which ok holds `hold` steps in a row, -1 if never."""
    T, B = ok.shape
    out = np.full(B, -1)
    run = np.zeros(B, int)
    for t in range(T):
        run = np.where(ok[t], run + 1, 0)
        hit = (run >= hold) & (out < 0)
        out[hit] = t - hold + 1
    return out


def rollout(robot, task, policy, qpos, randomised, seconds, seed=100):
    from robogym.tasks import Env

    B = len(qpos)
    env = Env(robot, task, B, seed=seed, evaluate=not randomised, auto_reset=False, nthread=min(8, B))
    obs = env.reset_to(qpos, ref_t=0.0)
    env.set_commands(np.zeros(3))
    up, hz, spin, tq, feet, term, frames, err, down = [], [], [], [], [], [], [], [], []
    for _ in range(int(round(seconds / robot.dt))):
        obs, _, tm, _ = env.step(policy(obs))
        s = env.sim
        x, y = s.base_quat[:, 1], s.base_quat[:, 2]
        up.append(1.0 - 2.0 * (x * x + y * y))
        hz.append(np.asarray(env.base_z).copy())
        spin.append(np.linalg.norm(np.asarray(s.qvel)[:, 3:6], axis=1))
        tq.append(np.asarray(env.torque).copy())
        feet.append(np.asarray(env.contact).all(1))
        down.append(np.asarray(env.contact).copy())
        err.append(np.asarray(s.joint_pos) - np.asarray(env.ref_now("joints")))
        term.append(np.asarray(tm).copy())
        frames.append(np.asarray(s.qpos)[0, :robot.model.nq].copy())
    env.close()
    return {k: np.asarray(v) for k, v in dict(up=up, hz=hz, spin=spin, tq=tq, feet=feet, term=term, err=err,
                                                                    down=down).items()}, frames


def summarise(robot, r, dt):
    up, hz, spin = r["up"], r["hz"], r["spin"]
    h = robot.home_height
    hold = int(round(HOLD_S / dt))
    flipped = (up < UPSIDE_DOWN).any(0)
    t_flip = np.where(flipped, (up < UPSIDE_DOWN).argmax(0) * dt + dt, np.nan)
    upright = (up > STAND_UP) & (hz > STAND_H * h)
    end_up = upright[-hold:].all(0)
    end_feet = (upright & r["feet"])[-hold:].all(0)
    # standing again after being upside down, held 0.4 s
    after = upright & (np.arange(len(up))[:, None] * dt >= np.nan_to_num(t_flip, nan=1e9)[None])
    k = held_from(after, hold)
    t_stand = np.where(k >= 0, (k + hold) * dt, np.nan)
    ok = flipped & end_up
    rated = np.where(np.isnan(robot.rated_nm), robot.stall_nm, robot.rated_nm)
    rms = np.sqrt((r["tq"] ** 2).mean((0, 1))) / rated
    peak = np.abs(r["tq"]).max((0, 1)) / robot.stall_nm
    f = lambda v, n=2: None if v is None or not np.isfinite(v) else round(float(v), n)
    return dict(worlds=int(up.shape[1]), flipped_share=f(flipped.mean()), end_standing_share=f(end_up.mean()),
                end_standing_feet_down_share=f(end_feet.mean()), flipped_and_standing_share=f(ok.mean()),
                upside_down_at_s_mean=f(np.nanmean(t_flip)) if flipped.any() else None,
                standing_again_at_s_mean=f(np.nanmean(t_stand)) if np.isfinite(t_stand).any() else None,
                standing_again_at_s_max=f(np.nanmax(t_stand)) if np.isfinite(t_stand).any() else None,
                min_up_z_mean=f(up.min(0).mean()),
                peak_spin_rad_s_mean=f(spin.max(0).mean()), peak_spin_rad_s_max=f(spin.max()),
                strayed_share=f(r["term"].any(0).mean()),
                tilt_peak_deg=f(np.degrees(np.arccos(np.clip(up, -1, 1))).max(), 1),
                joint_error_rms_rad=f(np.sqrt((r["err"] ** 2).mean()), 3),
                joint_error_rms_rad_worst=dict(zip(*[[robot.joints[k] for k in np.argsort(-np.sqrt((r["err"] ** 2).mean((0, 1))))[:3]],
                                                     [f(v, 3) for v in np.sort(-np.sqrt((r["err"] ** 2).mean((0, 1))))[:3] * -1]])),
                feet_down_share={ft: f(r["down"][..., i].mean()) for i, ft in enumerate(robot.feet)},
                peak_torque_of_stall=f(peak.max()), worst_servo=robot.joints[int(rms.argmax())],
                worst_servo_rms_pct_of_rated=f(100 * rms.max(), 1))


def reference_figures(robot, task, dt):
    from robogym.starts import load_reference

    ref = load_reference(robot, task["reference"]["name"])
    q = ref[:, robot.base_qpos + 3:robot.base_qpos + 7]
    up = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    k = int((up < UPSIDE_DOWN).argmax()) if (up < UPSIDE_DOWN).any() else -1
    return dict(seconds=round((len(ref) - 1) * dt, 2), upside_down_at_s=round(k * dt, 2) if k >= 0 else None,
                min_up_z=round(float(up.min()), 2))


def film(robot, frames, path, dt, azimuth):
    import mujoco
    from hang_compare import colour, glb_items

    M = robot.model
    D = mujoco.MjData(M)
    tree = json.loads((OUT / "tree.json").read_text())
    links = [l["name"] for l in tree["links"]]
    info = {(it["link"], it["name"]): it for it in tree["items"]}
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 900, 700
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.4] * 3, [0.6] * 3
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.01], rgba=[0.8, 0.8, 0.8, 1])
    k = 0
    for nm in links:
        b = spec.worldbody.add_body(name=f"b_{nm}", mocap=True)
        for name, mesh in glb_items(OUT, nm).items():
            if name.startswith("wiring_body"):
                continue
            it = info.get((nm, name)) or {"name": name, "printable": False}
            spec.add_mesh(name=f"m{k}", uservert=(mesh.vertices / 1000).ravel(),
                          userface=np.asarray(mesh.faces, np.int32).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=list(colour(nm, it)), contype=0, conaffinity=0)
            k += 1
    model = spec.compile()
    data = mujoco.MjData(model)
    rend = mujoco.Renderer(model, 600, 800)
    bid = {nm: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in links}
    path.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "800x600",
                           "-r", "25", "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    every = max(1, int(round(1 / (25 * 2 * dt))))          # half speed
    for i, qpos in enumerate(frames):
        if i % every:
            continue
        D.qpos[:] = qpos
        mujoco.mj_kinematics(M, D)
        for nm in links:
            j = model.body(f"b_{nm}").mocapid[0]
            qq = np.zeros(4)
            mujoco.mju_mat2Quat(qq, D.xmat[bid[nm]])
            data.mocap_pos[j], data.mocap_quat[j] = D.xpos[bid[nm]], qq
        mujoco.mj_forward(model, data)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [D.xpos[1][0], D.xpos[1][1], 0.08]
        cam.distance, cam.azimuth, cam.elevation = 0.9, azimuth, -12
        rend.update_scene(data, cam)
        ff.stdin.write(rend.render().tobytes())
    ff.stdin.close()
    ff.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="")
    ap.add_argument("--policy", default="policy.onnx")
    ap.add_argument("--task", default="")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--joint-noise", type=float, default=0.05)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--no-randomised", action="store_true")
    ap.add_argument("--film", default="")
    ap.add_argument("--azimuth", type=float, default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from robogym.evaluate import load_policy, start_poses
    from robogym.robot import load_robot
    from robogym.tasks import load_task

    run = Path(a.run) if a.run else None
    cfg = json.loads((run / "config.json").read_text()) if run else {}
    task = load_task(a.task or cfg["task"])
    robot = load_robot(str(MANIFEST), n_variants=8)
    dt = robot.dt
    if a.policy == "zero":
        policy = lambda obs: np.zeros((np.asarray(obs).shape[0], robot.n), np.float32)
    else:
        policy = load_policy(run / a.policy)
    seconds = a.seconds or float(task.get("evaluate", {}).get("seconds", task.get("episode_s", 8.0)))
    B = a.worlds
    q0 = start_poses(robot, "home", B)
    rng = np.random.default_rng(7)
    qn = q0.copy()
    qn[:, robot.qpos_adr] = np.clip(q0[:, robot.qpos_adr] + rng.uniform(-a.joint_noise, a.joint_noise, (B, robot.n)),
                                    robot.limits[:, 0], robot.limits[:, 1])
    qn[0] = q0[0]                                         # world 0 (the film) starts exactly at home
    res = dict(run=str(run) if run else None, policy=a.policy, task=task["name"], model_hash=robot.model_hash,
               trained_hash=cfg.get("model_hash"), seconds=seconds, joint_noise_rad=a.joint_noise,
               reference=reference_figures(robot, task, dt))
    r, frames = rollout(robot, task, policy, qn, False, seconds)
    res["nominal"] = summarise(robot, r, dt)
    if not a.no_randomised:
        r2, _ = rollout(robot, task, policy, qn, True, seconds, seed=200)
        res["randomised"] = summarise(robot, r2, dt)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text, flush=True)
    if a.film:
        az = a.azimuth if a.azimuth is not None else (180.0 if "roll" in task["name"] else 90.0)
        film(robot, frames, Path(a.film), dt, az)
        print(a.film)


if __name__ == "__main__":
    main()
