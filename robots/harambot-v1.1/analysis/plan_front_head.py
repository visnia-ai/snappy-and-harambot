"""Search front Pi/bonnet poses against the head cavity and neck keepouts.

An engineering layout aid, not a design-check runner. Uses the saved pre-edit
robot, bounding boxes as conservative keepouts, and the actual Pi solids.
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr

OUT = BASE / "out_front_head" / "upper_pi_search"
OUT.mkdir(exist_ok=True)
SIGNS = np.array(np.meshgrid((-1, 1), (-1, 1), (-1, 1))).reshape(3, -1).T


def box(shape):
    b = shape.optimalBoundingBox(False, False)
    lo, hi = np.array((b.XMin, b.YMin, b.ZMin)), np.array((b.XMax, b.YMax, b.ZMax))
    return (lo + hi) / 2, (hi - lo) / 2


def separated(ca, ha, ra, cb, hb, rb, gap=.75):
    """Vectorised separating-axis test: one candidate OBB against several OBBs."""
    rel = np.einsum("ji,njk->nik", ra, rb)
    aa = np.abs(rel) + 1e-9
    t = (cb - ca) @ ra
    a = ha + gap / 2
    b = hb + gap / 2
    sep = np.any(np.abs(t) > a + np.einsum("nij,nj->ni", aa, b), axis=1)
    sep |= np.any(np.abs(np.einsum("ni,nij->nj", t, rel)) > np.einsum("i,nij->nj", a, aa) + b, axis=1)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for u in range(3):
            v, w = (u + 1) % 3, (u + 2) % 3
            lhs = np.abs(t[:, k] * rel[:, j, u] - t[:, j] * rel[:, k, u])
            rhs = a[j] * aa[:, k, u] + a[k] * aa[:, j, u] + b[:, v] * aa[:, i, w] + b[:, w] * aa[:, i, v]
            sep |= lhs > rhs
    return sep


def main():
    robot=pickle.load((BASE/"out_front_head/search_robot.pkl").open("rb"))
    hc = np.array((0, -12, mr.HEAD_Z + mr.HIP_YAW_LIFT))
    keep=[p for p in robot.parts if not p["body"].deleted and (p["name"] in ("Head frame","Head yaw bracket","Horn 50") or p["name"].startswith(("Servo 50 ","Servo 52 ","Screw J50 drive horn ","Screw J52 case ")))]
    kc, kh = zip(*(box(p["body"].shape) for p in keep))
    kc, kh = np.array(kc) - hc, np.array(kh)
    kr = np.tile(np.eye(3), (len(keep), 1, 1))
    static_mask=np.array([p["name"].startswith(("Servo 50 ","Servo 52 ")) for p in keep])
    pi, bonnet = mr.pi3a_bonnet_shapes()
    solids = pi.Solids + bonnet.Solids
    pc, ph = zip(*(box(s) for s in solids))
    pc, ph = np.array(pc), np.array(ph)
    corners = np.concatenate([c + SIGNS * h for c, h in zip(pc, ph)])
    local_mid = np.array((32.5, 28, 0))
    rows = []
    for side in (-1,):
        for tilt in range(-10,31,2):
            a = math.radians(tilt)
            n = np.array((0, side * math.cos(a), math.sin(a)))
            ey = np.cross(n, (1, 0, 0))
            for spin in (180,):
                b = math.radians(spin)
                ex = np.array((1, 0, 0)) * math.cos(b) + ey * math.sin(b)
                r = np.stack((ex, np.cross(n, ex), n), axis=1)
                rotated = (corners - local_mid) @ r.T
                for x in (0,):
                    for z in range(12,21):
                        centers=np.array([(x,y,z) for y in np.arange(-28,-14.9,1)])
                        radii = np.linalg.norm(rotated[None, :, :] + centers[:, None, :], axis=2).max(axis=1)
                        for mid, radius in zip(centers, radii):
                            if radius > mr.HEAD_R - mr.HEAD_WALL - .75:
                                continue
                            t = mid - r @ local_mid
                            good = True
                            for c, h in zip(pc, ph):
                                if not np.all(separated(r @ c + t, h, r, kc[static_mask], kh[static_mask], kr[static_mask])):
                                    good = False
                                    break
                            if not good:
                                continue
                            socket = r @ np.array((44.9, 12, 6.9)) + t
                            nose = np.array((0, -43, -28))
                            dist = np.linalg.norm(socket - nose)
                            score=dist+(0 if side<0 else 20)+abs(x)*.1-z*.6
                            rows.append(dict(score=float(score), side=side, tilt_deg=tilt, spin_deg=spin,
                                             center_mm=mid.tolist(), corner_mm=t.tolist(), axes=r.tolist(),
                                             sphere_clearance_mm=float(mr.HEAD_R-mr.HEAD_WALL-radius),
                                             csi_socket_mm=socket.tolist(), socket_to_nose_mm=float(dist)))
    rows=[v for v in rows if v["side"]==-1 and v["spin_deg"]==180 and v["center_mm"][2]>=12]
    rows.sort(key=lambda v: -5*v["center_mm"][2]-min(v["sphere_clearance_mm"],3)+abs(v["tilt_deg"]-3)*.03)
    (OUT / "pi_candidates.json").write_text(json.dumps(rows, indent=2))
    print("Conservative static candidates:", len(rows), flush=True)
    def rot(axis, angle):
        u = np.array(axis, float)
        skew = np.array(((0, -u[2], u[1]), (u[2], 0, -u[0]), (-u[1], u[0], 0)))
        return math.cos(angle)*np.eye(3)+(1-math.cos(angle))*np.outer(u,u)+math.sin(angle)*skew

    # Relative motion of the neck inside the head: inverse roll, then inverse yaw.
    oy, ore=np.array((0,0,mr.NECK_YAW_Z-mr.HEAD_Z)),np.array((5,mr.NECK_ROLL_Y,25))
    # Mesh distance resolves false positives from the irregular head frame's box.
    sys.path.append(str(BASE.parents[1] / ".venv/lib/python3.12/site-packages"))
    import fcl

    def mesh(shape, origin=(0,0,0)):
        vv, ff = shape.tessellate(.35)
        model = fcl.BVHModel()
        model.beginModel(len(ff), len(vv))
        model.addSubModel(np.array([tuple(v) for v in vv])-origin, np.array(ff, dtype=np.int32))
        model.endModel()
        return model

    pcb = [mesh(s) for s in (pi, bonnet)]
    fixtures = [mesh(p["body"].shape, hc) for p in keep]
    poses = []
    for p, fixture in zip(keep, fixtures):
        rolls = (0,) if p["group"] == "Head" else np.linspace(*mr.JOINT_LIMITS["neck_roll"], 11)
        yaws = np.linspace(*mr.JOINT_LIMITS["neck_yaw"], 17) if p["group"] == "Neck 1" else (0,)
        for roll in rolls:
            rr = rot((0,1,0),float(roll))
            for yaw in yaws:
                ry = rot((0,0,1),-float(yaw))
                rm = rr @ ry
                tm = rr @ (oy-ry@oy-ore)+ore
                poses.append((p["name"],float(roll),float(yaw),fcl.CollisionObject(fixture,fcl.Transform(rm,tm))))
    motion = []
    for k, row in enumerate(rows):
        objects = [fcl.CollisionObject(s, fcl.Transform(np.array(row["axes"]), np.array(row["corner_mm"]))) for s in pcb]
        best, bad = 1e9, None
        for name, roll, yaw, obstacle in poses:
            for obj in objects:
                d=fcl.distance(obj, obstacle, fcl.DistanceRequest(),fcl.DistanceResult())
                best=min(best,d)
                if d < .75:
                    bad=(name, roll,yaw,d)
                    break
            if bad:
                break
        if not bad:
            motion.append(dict(row, motion_clearance_mm=best))
            (OUT / "pi_motion_candidates.json").write_text(json.dumps(motion, indent=2))
        if not bad or k % 100 == 0:
            print("mesh",k,"pass" if not bad else bad,flush=True)
        if len(motion) >= 5:
            break
    (OUT / "pi_motion_candidates.json").write_text(json.dumps(motion, indent=2))
    print("Mesh full-motion candidates:",len(motion),flush=True)
    print(json.dumps(motion[:12], indent=2), flush=True)


if __name__ == "__main__":
    main()
