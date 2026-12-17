"""Replay what flip_search.py found for crab-hd1910-hang (a barrel roll or a backflip): the same staged controller in
the same sim, one world. Reports whether it is the turn it claims (the other axes' tilt along the way), how violent
it is (the body's peak spin, how high it is thrown, the servos' peak torque against stall), how long it takes, and
whether it ends standing; films it in the print colours.

    .venv/bin/python robots/crab-hd1910-hang/analysis/flip_replay.py ["barrel roll" | backflip] [max_off] [max_spin]
        [--reference NAME] -> out/flip_replay_<tag>.json, out/pictures/flip_<tag>.mp4 (the search's limits pick its
        result); --reference also saves the motion as robogym reference NAME (qpos at the control rate, half a second
        standing first, stamped with the model's hash): out/NAME_reference.npz and the bundle's copy
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(HERE / "analysis"))
from flip_search import FILTER, POP, QUARTER_S, STAND_S, tag, turn_angle  # noqa: E402


def main(turn="barrel roll", max_off=180.0, max_spin=1e3, reference=None, hurry=10.0):
    import mujoco
    sys.path.insert(0, str(REPO / "gym"))
    from hang_compare import colour, glb_items
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task
    run_tag = tag(turn, max_off, max_spin, hurry)
    found = json.loads((OUT / f"flip_search_{run_tag}.json").read_text())
    r = load_robot(str(REPO / "gym" / "robots" / "crab-hd1910-hang.toml"), n_variants=1)
    task = dict(load_task("walk-v4"), name="flip-search", episode_s=1000.0,
                termination={"max_tilt_deg": 180.0, "min_height": 0.0},
                action={"scale": 1.0, "clip": 8.0, "filter": FILTER}, disturb={})
    # as many worlds as the search ran, each playing the same plan (world 0 recorded), and each quarter restarted from
    # the state the last one ended in, as the search did (2026-10-22: one world, played straight through, rounds
    # differently in the servo model and the barrel roll, which is chaotic, ended elsewhere)
    env = Env(r, task, POP, evaluate=True, auto_reset=False)
    X = env.xp

    def restart():
        q0, v0, a0 = (np.repeat(np.asarray(v)[:1], POP, 0) for v in (env.sim.qpos, env.sim.qvel, env.action))
        env._start(X.bools(POP, True), X.asarray(q0), X.asarray(v0), X.zeros(POP))
        env.action[:] = X.asarray(a0)
        env._read()
    if r.bam is not None:                            # the servos nominal, as the search's (flip_search.py)
        sim, bam = env.sim, r.bam
        sim.bam_vin[:] = bam.vin
        sim.bam_kp[:] = bam.kp_fw
        sim.bam_fscale[:] = 1.0
        sim.bam_lag[:] = bam.delay_steps(env.robot.sim_dt)
    home = np.asarray(env.home_np, float)
    dt = r.dt
    env.reset()
    for _ in range(int(0.5 / dt)):
        env.step(np.zeros((POP, r.n)))
    restart()
    h0 = float(np.asarray(env.base_z)[0])
    standing = np.asarray(env.sim.qpos)[0].copy()
    stall = np.asarray(r.stall_nm, float)
    rows, ang = [], 0.0
    prev = float(turn_angle(turn, np.asarray(env.gravity))[0])
    off = 0 if turn == "barrel roll" else 1                       # the gravity component that should stay small
    stats = {"peak_spin_rad_s": 0.0, "peak_height_mm": 0.0, "peak_torque_of_stall": 0.0, "max_off_axis_deg": 0.0}
    quarters = found["quarters"]
    t_all, qi, t_in = 0.0, 0, 0.0
    times = []
    done = False
    while t_all < 4 * QUARTER_S + STAND_S + 1:
        Q = quarters[qi]
        k1 = np.array([Q["keyframe_1"][j] for j in r.joints])
        k2 = np.array([Q["keyframe_2"][j] for j in r.joints])
        q = k2 if t_in >= Q["switch_s"] else k1
        if done:
            q = home
        env.step(np.tile(np.clip(q - home, -8, 8), (POP, 1)))
        g = np.asarray(env.gravity)[0]
        a = float(turn_angle(turn, g[None])[0])
        ang += math.degrees((a - prev + math.pi) % (2 * math.pi) - math.pi)
        prev = a
        w = np.asarray(env.sim.qvel)[0, 3:6]
        stats["peak_spin_rad_s"] = max(stats["peak_spin_rad_s"], float(np.linalg.norm(w)))
        stats["peak_height_mm"] = max(stats["peak_height_mm"], float(np.asarray(env.base_z)[0]) * 1000)
        stats["peak_torque_of_stall"] = max(stats["peak_torque_of_stall"], float(np.max(np.abs(np.asarray(env.torque)[0]) / stall)))
        stats["max_off_axis_deg"] = max(stats["max_off_axis_deg"], math.degrees(math.asin(min(1.0, abs(float(g[off]))))))
        rows.append((np.asarray(env.sim.qpos)[0].copy(), ang))
        t_all += dt
        t_in += dt
        if not done and ang >= Q["to_deg"]:
            times.append(round(t_all, 2))
            if qi + 1 < len(quarters):
                qi, t_in = qi + 1, 0.0
                restart()
                prev = float(turn_angle(turn, np.asarray(env.gravity))[0])
            elif Q["to_deg"] == 360.0:
                done, t_done = True, t_all
        if done and t_all - t_done >= STAND_S:
            break
        if not done and t_in > QUARTER_S:
            break
    g = np.asarray(env.gravity)[0]
    stood = bool(g[2] < -0.95 and float(np.asarray(env.base_z)[0]) > 0.6 * h0)
    out = {"turn": turn, "quarter_ends_s": times, "furthest_deg": round(max(a for _, a in rows), 1), "stood": stood,
           "seconds": round(t_all, 2), **{k: round(v, 2) for k, v in stats.items()}, "standing_height_mm": round(h0 * 1000, 1)}
    (OUT / f"flip_replay_{run_tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    if reference:
        qpos = np.vstack([np.repeat(standing[None], int(round(0.5 / dt)), 0), np.array([q for q, _ in rows])])
        for path in (OUT / f"{reference}_reference.npz", REPO / "gym" / "bundles" / "crab-hd1910-hang" / f"{reference}_reference.npz"):
            np.savez(path, qpos=qpos, dt=dt, mjcf_sha256=r.model_hash)
            print(path, qpos.shape, flush=True)

    # the film: the robot's links as mocap bodies in the print colours
    M = r.model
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
            spec.add_mesh(name=f"m{k}", uservert=(mesh.vertices / 1000).ravel(), userface=np.asarray(mesh.faces, np.int32).ravel(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=list(colour(nm, it)), contype=0, conaffinity=0)
            k += 1
    model = spec.compile()
    data = mujoco.MjData(model)
    rend = mujoco.Renderer(model, 600, 800)
    bid = {nm: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in links}
    film = OUT / "pictures" / f"flip_{run_tag}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "800x600", "-r", "25",
                           "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(film)], stdin=subprocess.PIPE)
    slow = 2                                          # half speed: 25 frames a second of film per 0.5 s of sim
    every = max(1, int(round(1 / (25 * slow * dt))))
    for i, (qpos, _) in enumerate(rows):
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
        cam.lookat[:] = [D.xpos[1][0], D.xpos[1][1], 0.08]                 # (the base's position)
        cam.distance, cam.azimuth, cam.elevation = 0.9, (180 if turn == "barrel roll" else 90), -12
        rend.update_scene(data, cam)
        ff.stdin.write(rend.render().tobytes())
    ff.stdin.close()
    ff.wait()
    print(film)


if __name__ == "__main__":
    a = sys.argv[1:]
    ref = None
    if "--reference" in a:
        i = a.index("--reference")
        ref, a = a[i + 1], a[:i] + a[i + 2:]
    main(a[0] if a else "barrel roll", float(a[1]) if len(a) > 1 else 180.0, float(a[2]) if len(a) > 2 else 1e3, ref,
         float(a[3]) if len(a) > 3 else 10.0)
