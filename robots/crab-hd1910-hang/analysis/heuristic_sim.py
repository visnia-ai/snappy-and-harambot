"""Shared pieces of the scripted-controller studies of crab-hd1910-hang (jump_search.py, climb_search.py; 2026-10-21):
robogym's own physics (the CPU Env, evaluate=True: the nominal model, BAM's HD-1910 servo model at 6 V, the collision
hulls it trains on), set up as flip_search.py does, plus what a jump or a climb needs to be judged:

- `Probe`: per world, after a control step, whether anything of the robot touches the ground and what. It reads
  MuJoCo's own contact list from each world's MjData (BAM's servos step every world in its own MjData, robogym/sim.py),
  so a belly or a knee on the floor counts, not only the feet; and the lowest point of all of the robot's collision
  hulls above the ground under it (for links that only collide through their foot, robot._limb_collisions, the hull
  can pass into the floor without a contact: the lowest point catches that too). The feet's touch sensors are read at
  every physics step of the control step (sim.touch_peak), the rest at its last one.
- `mirror`: left-side joint angles to the whole robot (the right side mirrored), so a symmetric motion is searched
  over 11 numbers a pose instead of 22.
- `film`: a run's qpos rows filmed in the print colours (flip_replay.py's way), with the terrain when there is one.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "out"
MANIFEST = REPO / "gym" / "robots" / "crab-hd1910-hang.toml"
NTHREAD = 6                    # the user's cap for local searches


def setup(pop, filt=0.3, seed=0, task_extra=None, manifest=MANIFEST, randomise=False):
    """(robot, env): pop worlds of robogym's CPU Env, the action = joint targets - home (scale 1, clip 8 rad, the
    given low-pass filter), no termination, no disturbances.

    Nominal by default: the nominal model in every world (evaluate=True) and BAM's servos at their nominal supply,
    firmware gain, friction and command delay in every world. (BatchSim draws those four per world from the
    manifest's ranges even for an evaluation, sim._bam_draw; a search over worlds that differ would pick the luckiest
    servos.) randomise=True: robogym's training randomisation instead (4 randomised model copies, as training's: mass,
    friction, gains, damping; and the per-world servo draws), to see how sensitive a scripted motion is."""
    sys.path.insert(0, str(REPO / "gym"))
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task
    r = load_robot(str(manifest), n_variants=4 if randomise else 1)   # (each copy ~0.3 GB)
    task = dict(load_task("walk-v4"), name="heuristic-search", episode_s=1000.0,
                termination={"max_tilt_deg": 180.0, "min_height": 0.0},
                action={"scale": 1.0, "clip": 8.0, "filter": filt}, disturb={}, **(task_extra or {}))
    env = Env(r, task, pop, seed=seed, nthread=NTHREAD, evaluate=not randomise, auto_reset=False)
    if not randomise and env.robot.bam is not None:
        sim, bam = env.sim, env.robot.bam
        sim.bam_vin[:] = bam.vin
        sim.bam_kp[:] = bam.kp_fw
        sim.bam_fscale[:] = 1.0
        sim.bam_lag[:] = bam.delay_steps(env.robot.sim_dt)
    return r, env


def snapshot(env, rows=None):
    s = {"qpos": np.asarray(env.sim.qpos).copy(), "qvel": np.asarray(env.sim.qvel).copy(),
         "action": np.asarray(env.action).copy(), "target": np.asarray(env.sim.target).copy()}
    if rows is not None:
        s = {k: v[rows] for k, v in s.items()}
    return s


def restore(env, st):
    """Every world to state st (arrays (B, ...)), the action filter's state and the servos' targets with it; an exact
    snapshot (exact_snapshot) exactly."""
    if st.get("exact"):
        return exact_restore(env, st)
    X = env.xp
    env._start(X.bools(env.B, True), X.asarray(st["qpos"]), X.asarray(st["qvel"]), X.zeros(env.B))
    env.action[:] = X.asarray(st["action"])
    if "target" in st:
        env.sim.target[:] = st["target"]
        env.sim.prev_target[:] = st["target"]
    env._read()


def exact_snapshot(env, w=0):
    """World w's whole state, exactly: the sim's state and sensors, the servos' targets, the action filter, and a copy
    of its MjData (BAM's servos read the last physics step's forces from it, which a qpos/qvel restore leaves stale;
    about 18 MB)."""
    import copy
    sim = env.sim
    return {"exact": True, "state": sim.state[w].copy(), "sens": sim.sens[w].copy(), "touch_peak": sim.touch_peak[w].copy(),
            "target": sim.target[w].copy(), "prev_target": sim.prev_target[w].copy(),
            "action": np.asarray(env.action)[w].copy(), "data": copy.copy(sim._wdata[w])}


def exact_restore(env, snap):
    """Every world to exact snapshot `snap` (exact_snapshot): then the same controller gives the same motion as a
    continuous run would."""
    import mujoco
    sim, X, B = env.sim, env.xp, env.B
    q = snap["state"][sim._q0:sim._v0]
    v = snap["state"][sim._v0:sim._v0 + env.robot.model.nv]
    env._start(X.bools(B, True), np.tile(q, (B, 1)), np.tile(v, (B, 1)), X.zeros(B))
    sim.state[:] = snap["state"]
    sim.sens[:] = snap["sens"]
    sim.touch_peak[:] = snap["touch_peak"]
    sim.target[:] = snap["target"]
    sim.prev_target[:] = snap["prev_target"]
    env.action[:] = snap["action"]
    for w in range(B):
        mujoco.mj_copyData(sim._wdata[w], sim.models[w], snap["data"])
    env._read()


def tile(st, i, n):
    """World i's state, for all n worlds."""
    return {k: np.repeat(v[i:i + 1], n, 0) for k, v in st.items()}


def mirror_map(r):
    """For each joint: (the left joint's index, sign) so that q = sign * q_left; left joints map to themselves."""
    left = [j for j in r.joints if j.startswith("L")]
    lo, hi = r.limits[:, 0], r.limits[:, 1]
    src, sign = np.zeros(r.n, int), np.ones(r.n)
    for i, j in enumerate(r.joints):
        if j.startswith("L"):
            src[i] = r.joints.index(j)
            continue
        k = r.joints.index("L" + j[1:])
        src[i] = k
        if abs(lo[i] + hi[k]) < 1e-3 and abs(hi[i] + lo[k]) < 1e-3:
            sign[i] = -1.0
        elif abs(lo[i] - lo[k]) < 1e-3 and abs(hi[i] - hi[k]) < 1e-3:
            sign[i] = 1.0
        else:
            raise ValueError(f"{j}: limits {lo[i]:.3f}..{hi[i]:.3f} mirror neither way of {r.joints[k]}'s")
    li = np.array([r.joints.index(j) for j in left])
    return left, li, src, sign


def mirror(r, left_q):
    """Left joints' angles (..., 11) -> all joints (..., 22), the right side mirrored."""
    left, li, src, sign = mirror_map(r)
    full = np.zeros(left_q.shape[:-1] + (r.n,))
    full[..., li] = left_q
    return full[..., src] * sign


class Probe:
    """What touches the ground in each world, and the robot's lowest point above it (module docstring)."""

    def __init__(self, env):
        import mujoco
        from scipy.spatial import ConvexHull
        self.env, m = env, env.robot.model
        self.m = m
        self.ground = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and (m.geom_contype[g] or m.geom_conaffinity[g])])
        robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] > 0 and (m.geom_contype[g] or m.geom_conaffinity[g])
                       and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        # a robot geom's role: which body it is on; the feet and claw pads are the manifest's feet
        self.geom_body = m.geom_bodyid.copy()
        self.feet = set(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in env.robot.feet)
        verts, gid = [], []
        for g in robot_geoms:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            a = m.mesh_graphadr[k]
            if a >= 0:                           # MuJoCo's own hull of the mesh (what collides): its vertices
                nv = int(m.mesh_graph[a])
                v = v[m.mesh_graph[a + 2 + nv:a + 2 + 2 * nv]]
            else:
                v = v[ConvexHull(v).vertices]
            if len(v) > 128:                     # a smooth hull (feet, pads, body): its support points along 500
                k = np.arange(500) + 0.5         # directions; the lowest point is then found within ~0.1 mm
                phi, th = np.arccos(1 - 2 * k / 500), np.pi * (1 + 5 ** 0.5) * k
                dirs = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
                v = v[np.unique(np.argmax(v @ dirs.T, axis=0))]
            verts.append(v)
            gid += [g] * len(v)
        self.V, self.gid = np.vstack(verts), np.array(gid)
        self.body_names = [m.body(b).name for b in range(m.nbody)]
        self.terrain = env.robot.extras.get("terrain")

    def datas(self):
        return self.env.sim._wdata

    def lowest(self):
        """(B,) the lowest point of the robot's collision hulls above the ground under it (m), and (B, 3) where."""
        out, where = np.zeros(self.env.B), np.zeros((self.env.B, 3))
        for w, d in enumerate(self.datas()):
            R = d.geom_xmat.reshape(-1, 3, 3)
            p = d.geom_xpos[self.gid] + np.einsum("nij,nj->ni", R[self.gid], self.V, optimize=False)
            z = p[:, 2]
            if self.terrain is not None:
                from robogym.xp import NumpyXP
                z = z - self.terrain.height_at(NumpyXP(), p[:, :2])
            i = int(np.argmin(z))
            out[w], where[w] = z[i], p[i]
        return out, where

    def contacts(self, w):
        """World w's contacts with the ground: (robot geoms (k,), ground geoms (k,), positions (k, 3), normals (k, 3)
        pointing from the ground into the robot)."""
        d = self.datas()[w]
        g = d.contact.geom[:d.ncon]
        if not len(g):
            return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3))
        first = np.isin(g[:, 0], self.ground)
        second = np.isin(g[:, 1], self.ground)
        sel = first | second
        rg = np.where(first, g[:, 1], g[:, 0])[sel]
        gg = np.where(first, g[:, 0], g[:, 1])[sel]
        n = d.contact.frame[:d.ncon, :3][sel] * np.where(first[sel], 1.0, -1.0)[:, None]   # frame: geom1 -> geom2
        return rg, gg, d.contact.pos[:d.ncon][sel].copy(), n

    def touching(self):
        """(B,) any contact of the robot with the ground at the control step's last physics step, (B,) any foot's touch
        sensor during the control step, and (B, nbody) which bodies touch the ground."""
        B = self.env.B
        any_c, bodies = np.zeros(B, bool), np.zeros((B, self.m.nbody), bool)
        for w in range(B):
            rg = self.contacts(w)[0]
            if len(rg):
                any_c[w] = True
                bodies[w, self.geom_body[rg]] = True
        feet = np.asarray(self.env.sim.touch_peak) > 0.0
        return any_c, feet.any(1), bodies


def film(robot, rows, path, cam=None, terrain=None, slow=2, size=(800, 600), follow=True, sheet=None):
    """Film qpos rows (the robot's own nq, at the control rate) in the print colours: the links as mocap bodies,
    the floor, and the terrain's height field if one is given. cam: dict(distance, azimuth, elevation, lookat_z).
    sheet: instead of a film, a picture of the rows at these indices with captions [(index, caption), ...], 3 a row."""
    import mujoco
    sys.path.insert(0, str(HERE / "analysis"))
    from hang_compare import colour, glb_items
    cam = {"distance": 0.9, "azimuth": 90.0, "elevation": -12.0, "lookat_z": 0.08, **(cam or {})}
    # cam may fix where it looks: lookat = [x, y, z] (else it follows the base, or holds the first frame's)
    M = robot.extras.get("base_robot", robot).model
    D = mujoco.MjData(M)
    tree = json.loads((OUT / "tree.json").read_text())
    links = [l["name"] for l in tree["links"]]
    info = {(it["link"], it["name"]): it for it in tree["items"]}
    spec = mujoco.MjSpec()
    W, H = size
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.4] * 3, [0.6] * 3
    if cam.get("fovy"):                              # a narrow field from far away: nearly a side elevation
        spec.visual.global_.fovy = cam["fovy"]
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.01], rgba=[0.85, 0.85, 0.85, 1],
                            pos=[0, 0, -0.002 if terrain is not None else 0.0])
    if terrain is not None:
        T = terrain
        rx, ry = (T.ncol - 1) * T.cell / 2, (T.nrow - 1) * T.cell / 2
        Hm = T.heights.copy()
        if cam.get("strip"):                         # only a strip of the ground along the robot's path, so a side
            yc, half = cam["strip"]                  # view shows the terrain's profile
            y = T.y0 + T.cell * np.arange(T.nrow)
            Hm[np.abs(y - yc) > half] = 0.0
        spec.add_hfield(name="terrain", size=[rx, ry, T.top, 0.05], nrow=T.nrow, ncol=T.ncol,
                        userdata=(Hm / T.top).ravel().astype(np.float32).tolist())
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain", pos=[T.x0 + rx, T.y0 + ry, 0],
                                rgba=[0.42, 0.52, 0.66, cam.get("terrain_alpha", 1.0)], contype=0, conaffinity=0)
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
    rend = mujoco.Renderer(model, H, W)
    bid = {nm: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in links}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def frame(qpos, look):
        D.qpos[:] = qpos[:M.nq]
        mujoco.mj_kinematics(M, D)
        for nm in links:
            j = model.body(f"b_{nm}").mocapid[0]
            qq = np.zeros(4)
            mujoco.mju_mat2Quat(qq, D.xmat[bid[nm]])
            data.mocap_pos[j], data.mocap_quat[j] = D.xpos[bid[nm]], qq
        mujoco.mj_forward(model, data)
        c = mujoco.MjvCamera()
        c.lookat[:] = look if look is not None else [D.xpos[1][0], D.xpos[1][1], cam["lookat_z"]]
        c.distance, c.azimuth, c.elevation = cam["distance"], cam["azimuth"], cam["elevation"]
        rend.update_scene(data, c)
        return rend.render()

    if sheet is not None:
        from PIL import Image, ImageDraw
        D.qpos[:] = rows[sheet[0][0]][:M.nq]
        mujoco.mj_kinematics(M, D)
        look = cam.get("lookat") or (None if follow else [D.xpos[1][0], D.xpos[1][1], cam["lookat_z"]])
        tiles = []
        for i, cap in sheet:
            im = Image.fromarray(frame(rows[i], look))
            ImageDraw.Draw(im).text((10, 10), cap, fill=(255, 255, 255))
            tiles.append(im)
        cols = min(3, len(tiles))
        nrow = (len(tiles) + cols - 1) // cols
        out = Image.new("RGB", (W * cols, H * nrow), (255, 255, 255))
        for k, im in enumerate(tiles):
            out.paste(im, ((k % cols) * W, (k // cols) * H))
        out.save(path)
        rend.close()
        return path
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", "25", "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    every = max(1, int(round(1 / (25 * slow * robot.dt))))
    look = None
    for i, qpos in enumerate(rows):
        if i % every:
            continue
        D.qpos[:] = qpos[:M.nq]
        mujoco.mj_kinematics(M, D)
        for nm in links:
            j = model.body(f"b_{nm}").mocapid[0]
            qq = np.zeros(4)
            mujoco.mju_mat2Quat(qq, D.xmat[bid[nm]])
            data.mocap_pos[j], data.mocap_quat[j] = D.xpos[bid[nm]], qq
        mujoco.mj_forward(model, data)
        c = mujoco.MjvCamera()
        if cam.get("lookat"):
            look = cam["lookat"]
        elif look is None or follow:
            look = [D.xpos[1][0], D.xpos[1][1], cam["lookat_z"]]
        c.lookat[:] = look
        c.distance, c.azimuth, c.elevation = cam["distance"], cam["azimuth"], cam["elevation"]
        rend.update_scene(data, c)
        ff.stdin.write(rend.render().tobytes())
    ff.stdin.close()
    ff.wait()
    rend.close()
    return path


def save_reference(robot, rows, name, standing=None, lead_s=0.5):
    """rows (T, nq of the robot) at the control rate as robogym reference `name`: out/NAME_reference.npz and the
    bundle's copy, stamped with the model's hash (flip_replay.py's format); `lead_s` of `standing` first."""
    qpos = np.array(rows)
    if standing is not None and lead_s > 0:
        qpos = np.vstack([np.repeat(np.asarray(standing)[None], int(round(lead_s / robot.dt)), 0), qpos])
    paths = []
    for path in (OUT / f"{name}_reference.npz", REPO / "gym" / "bundles" / "crab-hd1910-hang" / f"{name}_reference.npz"):
        np.savez(path, qpos=qpos, dt=robot.dt, mjcf_sha256=robot.model_hash)
        paths.append(path)
    return qpos, paths
