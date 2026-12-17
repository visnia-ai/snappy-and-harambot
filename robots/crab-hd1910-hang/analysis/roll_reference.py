"""A barrel roll for crab-hd1910-hang to follow (2026-10-21, the user: a controlled barrel roll from standing): stand, tuck
the limbs in close to the roll axis, roll a full turn about the body's forward (x) axis with the body held so its lowest
point stays on the floor, untuck and stand. Saved as a robogym reference motion (qpos at the control rate, stamped with
the model's hash), for the gym manifest (out/ in place) and for the bundle GPU runs train from, which robogym's tasks
track with track_orientation, track_height and track_pose (tasks/barrel-roll.toml).

The tuck: each leg's hip lift and knee, and each arm's roll, elbow and wrist, searched on a grid for the pose that keeps
the limb's farthest point nearest the roll axis, the whole robot then checked for clashes (out/glb meshes). The rolling
height: the tucked robot's lowest point at each roll angle, from its meshes. Kinematics only: whether the servos can
push the body over each edge is the policy's to find out.

    .venv/bin/python robots/crab-hd1910-hang/analysis/roll_reference.py [--show]
        -> out/roll_reference.npz, gym/bundles/crab-hd1910-hang/roll_reference.npz, out/pictures/roll_reference.mp4
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE / "analysis"))
from hang_compare import colour, glb_items  # noqa: E402

OUT = HERE / "out"
TIMES = {"stand": 0.5, "tuck": 0.8, "roll": 3.0, "untuck": 1.0, "hold": 0.7}    # s, in order
LEGS, ARM = ("LM", "LR"), "LF"


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def main():
    import mujoco
    import trimesh
    sys.path.insert(0, str(REPO / "gym"))
    from robogym.robot import load_robot
    tree = json.loads((OUT / "tree.json").read_text())
    links = [l["name"] for l in tree["links"]]
    m = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "crab_hd1910.xml"))
    d = mujoco.MjData(m)
    bid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in links}
    jid = {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in tree["home"]}
    rng = {j: tuple(m.jnt_range[i]) for j, i in jid.items()}
    parts = {n: {k: v for k, v in glb_items(OUT, n).items() if not k.startswith(("screws", "wiring_body"))} for n in links}
    pts = {n: np.vstack([v.vertices for v in parts[n].values()])[::7] / 1000 for n in links}
    home = dict(tree["home"])

    def pose(q):
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        for j, v in q.items():
            if j in jid:
                d.qpos[m.jnt_qposadr[jid[j]]] = v
        mujoco.mj_kinematics(m, d)

    def world(n):
        return d.xpos[bid[n]] + pts[n] @ d.xmat[bid[n]].reshape(3, 3).T

    def radius(ns):                          # the farthest point of these links from the roll axis (the base's x)
        p = np.vstack([world(n) for n in ns])
        return float(np.hypot(p[:, 1], p[:, 2]).max())

    def mirror(q):                           # the right side from the left: the roll (arm J1) turns the same way
        out = dict(q)
        for j, v in q.items():
            if j[0] == "L":
                out["R" + j[1:]] = v if j == "LF_J1_joint" else -v
        return out

    # the clash test: every part against every other link's
    cm = {n: trimesh.collision.CollisionManager() for n in links}
    for n in links:
        for k, v in parts[n].items():
            cm[n].add_object(k, v)

    def clashes(q, pairs):
        pose(q)
        for n in links:
            T = np.eye(4)
            T[:3, :3] = d.xmat[bid[n]].reshape(3, 3)
            T[:3, 3] = d.xpos[bid[n]] * 1000
            for k in parts[n]:
                cm[n].set_transform(k, T)
        hits = set()
        for a, b in pairs:
            hit, cd = cm[a].in_collision_other(cm[b], return_data=True)
            if hit:
                hits |= {(a, b) for c in cd if not all(("cable" in x or "wires" in x) for x in c.names)}
        return hits

    tuck = dict(home)
    # legs: hip lift and knee
    for leg in LEGS:
        ns = [f"{leg}_thigh_link", f"{leg}_calf_link"]
        j1, j2 = f"{leg}_J1_joint", f"{leg}_J2_joint"
        cands = []
        for a1 in np.linspace(*rng[j1], 31):
            for a2 in np.linspace(*rng[j2], 31):
                pose(dict(tuck, **{j1: a1, j2: a2}))
                cands.append((radius(ns), a1, a2))
        cands.sort()
        others = [n for n in links if not n.startswith(leg)]
        for r_, a1, a2 in cands[:60]:
            q = dict(tuck, **{j1: a1, j2: a2})
            if not clashes(mirror(q), [(n, o) for n in ns for o in others]):
                tuck = q
                print(f"{leg}: hip lift {math.degrees(a1):+.0f}, knee {math.degrees(a2):+.0f} deg, reaching {r_ * 1000:.0f} mm "
                      "from the roll axis")
                break
    # arm: roll, elbow and wrist (yaw as standing), the finger closed
    ans = [f"{ARM}_upper_arm_link", f"{ARM}_forearm_link", f"{ARM}_palm_link", f"{ARM}_finger_link"]
    js = [f"{ARM}_J1_joint", f"{ARM}_J2_joint", f"{ARM}_J3_joint"]
    grid = [np.linspace(max(rng[js[0]][0], -math.pi), rng[js[0]][1], 18)] + [np.linspace(*rng[j], 12) for j in js[1:]]
    cands = []
    for vals in itertools.product(*grid):
        pose(dict(tuck, **dict(zip(js, vals))))
        cands.append((radius(ans), vals))
    cands.sort(key=lambda c: c[0])
    others = [n for n in links if not n.startswith(ARM) or n == f"{ARM}_shoulder_link"]
    for r_, vals in cands[:200]:
        q = dict(tuck, **dict(zip(js, vals)), **{f"{ARM}_J4_joint": 0.0})
        if not clashes(mirror(q), [(n, o) for n in ans for o in others if o not in ans]):
            tuck = q
            print(f"arm: roll {math.degrees(vals[0]):+.0f}, elbow {math.degrees(vals[1]):+.0f}, wrist {math.degrees(vals[2]):+.0f} "
                  f"deg, reaching {r_ * 1000:.0f} mm from the roll axis")
            break
    tuck = mirror(tuck)
    pose(tuck)
    allp = np.vstack([world(n) for n in links])
    body_r = float(np.hypot(allp[:, 1], allp[:, 2]).max())
    print(f"tucked: the robot's farthest point {body_r * 1000:.0f} mm from the roll axis")

    # the timeline
    dt = 0.02
    n = {k: int(round(v / dt)) for k, v in TIMES.items()}
    T = sum(n.values())
    joints = list(tree["home"])
    qh, qt = np.array([home[j] for j in joints]), np.array([tuck[j] for j in joints])

    def lowest(q, phi):                       # the robot's lowest point at roll phi, the base at the origin
        pose(dict(zip(joints, q)))
        p = np.vstack([world(nm) for nm in links])
        z = p[:, 1] * math.sin(phi) + p[:, 2] * math.cos(phi)
        return float(z.min())

    rows = []                                 # (joint angles, roll, base height)
    for k in range(T):
        t = k
        if t < n["stand"]:
            q, phi = qh, 0.0
        elif (t := t - n["stand"]) < n["tuck"]:
            q, phi = qh + (qt - qh) * smooth(t / n["tuck"]), 0.0
        elif (t := t - n["tuck"]) < n["roll"]:
            q, phi = qt, 2 * math.pi * smooth(t / n["roll"])
        elif (t := t - n["roll"]) < n["untuck"]:
            q, phi = qt + (qh - qt) * smooth(t / n["untuck"]), 0.0
        else:
            q, phi = qh, 0.0
        rows.append((q, phi, -lowest(q, phi) + 0.001))
    z0 = rows[0][2]
    print(f"standing base {z0 * 1000:.0f} mm, tucked on its belly {rows[n['stand'] + n['tuck'] - 1][2] * 1000:.0f} mm, "
          f"highest while rolling {max(r[2] for r in rows) * 1000:.0f} mm")

    for manifest, out in ((REPO / "gym/robots/crab-hd1910-hang.toml", OUT / "roll_reference.npz"),
                          (REPO / "gym/bundles/crab-hd1910-hang/crab-hd1910-hang.toml",
                           REPO / "gym/bundles/crab-hd1910-hang/roll_reference.npz")):
        r = load_robot(str(manifest), n_variants=1)
        qpos = np.zeros((T, r.model.nq))
        names = r.joints
        for k, (q, phi, z) in enumerate(rows):
            qpos[k, r.base_qpos + 2] = z
            qpos[k, r.base_qpos + 3:r.base_qpos + 7] = [math.cos(phi / 2), math.sin(phi / 2), 0.0, 0.0]
            qd = dict(zip(joints, q))
            for i, j in enumerate(names):
                qpos[k, r.qpos_adr[i]] = qd[j]
        np.savez(out, qpos=qpos, dt=r.dt, mjcf_sha256=r.model_hash)
        print(f"{out} ({T} steps, {T * r.dt:.1f} s) for model {r.model_hash}")
    json.dump({"tuck": {j: float(v) for j, v in tuck.items() if j in joints}, "times_s": TIMES},
              open(OUT / "roll_reference.json", "w"), indent=1)

    if "--show" in sys.argv:                  # a film of the reference, coloured, from the front
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 900, 700
        spec.visual.headlight.ambient = [0.4] * 3
        spec.visual.headlight.diffuse = [0.6] * 3
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01], rgba=[0.8, 0.8, 0.8, 1])
        info = {(it["link"], it["name"]): it for it in tree["items"]}
        mocap = {}
        k = 0
        for nm in links:
            b = spec.worldbody.add_body(name=f"b_{nm}", mocap=True)
            mocap[nm] = b
            for name, mesh in parts[nm].items():
                it = info.get((nm, name)) or {"name": name, "printable": False}
                spec.add_mesh(name=f"m{k}", uservert=(mesh.vertices / 1000).ravel(),
                              userface=np.asarray(mesh.faces, np.int32).ravel(),
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=list(colour(nm, it)), contype=0,
                           conaffinity=0)
                k += 1
        model = spec.compile()
        data = mujoco.MjData(model)
        rend = mujoco.Renderer(model, 600, 800)
        import subprocess
        film = OUT / "pictures" / "roll_reference.mp4"
        ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "800x600",
                               "-r", "25", "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(film)],
                              stdin=subprocess.PIPE)
        for k, (q, phi, z) in enumerate(rows):
            if k % 2:
                continue
            pose(dict(zip(joints, q)))
            Rb = np.array([[1, 0, 0], [0, math.cos(phi), -math.sin(phi)], [0, math.sin(phi), math.cos(phi)]])
            for nm in links:
                p = Rb @ d.xpos[bid[nm]] + [0, 0, z]
                R = Rb @ d.xmat[bid[nm]].reshape(3, 3)
                qq = np.zeros(4)
                mujoco.mju_mat2Quat(qq, R.ravel())
                i = model.body(f"b_{nm}").mocapid[0]
                data.mocap_pos[i], data.mocap_quat[i] = p, qq
            mujoco.mj_forward(model, data)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0, 0, 0.07]
            cam.distance, cam.azimuth, cam.elevation = 0.75, 180, -12
            rend.update_scene(data, cam)
            ff.stdin.write(rend.render().tobytes())
        ff.stdin.close()
        ff.wait()
        print(film)


if __name__ == "__main__":
    main()
