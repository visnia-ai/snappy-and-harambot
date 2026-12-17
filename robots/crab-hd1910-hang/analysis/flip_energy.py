"""How high crab-hd1910-hang's centre of mass must climb to turn over: a barrel roll (about its forward axis, to its
right) against a backflip (about its left-right axis, nose up and over the tail) (2026-10-21). At each angle of the
body through the turn, the lowest the centre of mass can be with the robot lying on the floor, over sampled limb poses
(the joints anywhere in their ranges, no clash between limbs, none deeper into the body's hull than at home; laid on
its lowest points, robogym's collision meshes). The highest of these lowest heights, above standing folded, is the
turn's energy barrier: work the limbs must do (m g dh) however they do it, unless momentum carries the body across.
The sampling finds an upper bound on each lowest height, so the barriers are upper bounds too.

    .venv/bin/python robots/crab-hd1910-hang/analysis/flip_energy.py [samples] -> out/flip_energy.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "out"
STEP_DEG = 5
PEN_MM = 3.0
TURNS = {"barrel roll": np.array([1.0, 0.0, 0.0]), "backflip": np.array([0.0, -1.0, 0.0])}


def rot(axis, ang):
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def main(n_samples=6000, seed=0):
    import mujoco
    from scipy.spatial import ConvexHull
    sys.path.insert(0, str(REPO / "gym"))
    from robogym.robot import load_robot
    r = load_robot(str(REPO / "gym" / "robots" / "crab-hd1910-hang.toml"), n_variants=1)
    M = r.model
    D = mujoco.MjData(M)
    rng = np.random.default_rng(seed)
    mass = float(M.body_subtreemass[1])
    geoms = [g for g in range(M.ngeom) if M.geom_contype[g] and M.geom_bodyid[g] > 0]
    body_hull = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_GEOM, "body_hull")
    local = {}
    for g in geoms:
        mid = M.geom_dataid[g]
        v = M.mesh_vert[M.mesh_vertadr[mid]:M.mesh_vertadr[mid] + M.mesh_vertnum[mid]].astype(float)
        local[g] = v[ConvexHull(v).vertices]
    jids = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j) for j in r.joints]
    qadr = np.array([M.jnt_qposadr[j] for j in jids])
    lo, hi = r.limits[:, 0], r.limits[:, 1]
    home = np.asarray(r.home, float)
    deep = [g for g in geoms if g != body_hull and M.body_parentid[M.geom_bodyid[g]] != 1]
    fromto = np.zeros(6)

    def place(q):
        D.qpos[:] = 0
        D.qpos[2], D.qpos[3] = 1.0, 1.0
        D.qpos[qadr] = q
        mujoco.mj_fwdPosition(M, D)

    def depths():
        return np.array([mujoco.mj_geomDistance(M, D, body_hull, g, 0.02, fromto) for g in deep])

    place(home)
    allow = np.minimum(depths(), 0.0) - PEN_MM / 1000
    thetas = np.radians(np.arange(0, 360, STEP_DEG))
    rots = {t: np.stack([rot(a, th) for th in thetas]) for t, a in TURNS.items()}
    lowest = {t: np.full(len(thetas), np.inf) for t in TURNS}
    folded = np.inf
    kept = 0
    for s in range(n_samples):
        q = home.copy() if s == 0 else np.clip(
            np.where(rng.random(len(home)) < 0.3, home + rng.normal(0, 0.15, len(home)), rng.uniform(lo, hi)), lo, hi)
        place(q)
        if any(M.geom_bodyid[c.geom1] and M.geom_bodyid[c.geom2] and c.dist < -0.002 for c in D.contact[:D.ncon]):
            continue
        if not (depths() >= allow).all():
            continue
        kept += 1
        base = D.qpos[:3].copy()
        P = np.concatenate([D.geom_xpos[g] + local[g] @ D.geom_xmat[g].reshape(3, 3).T for g in geoms]) - base
        com = D.subtree_com[1] - base
        for t in TURNS:
            z = np.einsum("tj,nj->tn", rots[t][:, 2, :], P)           # each point's height at each angle
            h = rots[t][:, 2, :] @ com - z.min(1)
            lowest[t] = np.minimum(lowest[t], h)
    out = {"samples": n_samples, "kept": kept, "mass_kg": mass, "angle_deg": np.degrees(thetas).round(1).tolist(), "turns": {}}
    for t in TURNS:
        lw = lowest[t] * 1000
        i = int(np.argmax(lw))
        out["turns"][t] = {"lowest_com_mm": lw.round(1).tolist(), "standing_folded_mm": round(float(lw[0]), 1),
                           "barrier_mm": round(float(lw.max() - lw[0]), 1), "barrier_at_deg": float(np.degrees(thetas[i])),
                           "barrier_j": round(mass * 9.81 * float(lw.max() - lw[0]) / 1000, 3)}
        print(t, {k: v for k, v in out["turns"][t].items() if k != "lowest_com_mm"}, flush=True)
    (OUT / "flip_energy.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6000)
