"""Find a standing pose for the Mini that keeps every servo well under its rated torque (MuJoCo, out_mini model).

The starting pose (START_HOME) puts each foot well outboard of its knee and hangs the claws off their roll joints,
which loads the Mini's hip-lift servos to nearly 90 % of their continuous rating. This script
  1. searches leg poses (thigh, knee, middle-leg yaw) with the claws in the air, for the lowest leg torque;
  2. searches arm poses by geometry: every pose that rests a claw skid on the foot plane with nothing else touching,
     scored by the joint torque that one newton on the skid would cause;
  3. simulates the best combinations standing on six contacts and walking (one limb lifted, tripod), and keeps the
     pose whose worst crawl-gait torque is lowest.
Knees stop 0.15 rad short of their limit.

Run: python analysis/mini_stance.py      (after cad/crab_mini.py)  -> analysis/mini_home.json
Then rebuild with cad/crab_mini.py, which reads that file and repeats the collision checks at the new pose.
"""

import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out_mini"
summary = json.loads((OUT / "summary.json").read_text())
RATED = summary["servo"]["rated_nm"]
START_HOME = {
    "LF_J0_joint": -0.5507, "LF_J1_joint": -1.0658, "LF_J2_joint": -0.4408, "LF_J3_joint": -1.374, "LF_J4_joint": 0.0,
    "RF_J0_joint": 0.5524, "RF_J1_joint": -1.066, "RF_J2_joint": 0.4414, "RF_J3_joint": 1.4173, "RF_J4_joint": 0.0,
    "LM_J0_joint": 0.0012, "LM_J1_joint": 0.5356, "LM_J2_joint": -1.8271,
    "RM_J0_joint": -0.0012, "RM_J1_joint": -0.5376, "RM_J2_joint": 1.8313,
    "LR_J0_joint": 0.6313, "LR_J1_joint": 0.5534, "LR_J2_joint": -1.8648,
    "RR_J0_joint": -0.6326, "RR_J1_joint": -0.5548, "RR_J2_joint": 1.8678,
}
# the starting pose is not quite mirror-symmetric; start from the mirrored average so the body stands level
SYM = dict(START_HOME)
for j in [k for k in START_HOME if k.startswith("L")]:
    r = "R" + j[1:]
    flip = 1 if j == "LF_J1_joint" else -1                              # arm roll keeps its sign when mirrored
    v = (START_HOME[j] + flip * START_HOME[r]) / 2
    SYM[j], SYM[r] = v, flip * v
ARM_SIGN = {"J0": -1, "J1": 1, "J2": -1, "J3": -1, "J4": -1}            # right-arm angle = sign * left-arm angle

m = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "crab_bot.xml"))
LIMITS = {m.joint(i).name: tuple(m.jnt_range[i]) for i in range(1, m.njnt)}       # self-contact limits from the CAD sweep
m.jnt_range[1:, 0], m.jnt_range[1:, 1] = -6.3, 6.3                      # search freely; the CAD rebuild re-checks contact
m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1] = -6.3, 6.3
scratch = mujoco.MjData(m)
MIN_H = 62.0                                                            # body-origin height (mm): keeps ~55 mm under the belly
KNEE_MIN = -2.25                                                        # stand at least 0.15 rad inside the knee limit (-2.4)
ADR = {m.joint(i).name: m.jnt_qposadr[i] for i in range(1, m.njnt)}
DOF = {m.joint(i).name: m.jnt_dofadr[i] for i in range(1, m.njnt)}
FEET = {n: m.geom(f"{n}_foot").id for n in ("LM", "RM", "LR", "RR")}
TAGS = [t for t in ("b", "f") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"LF_{t}_pad") >= 0]   # skids the CAD defines
PADS = {f"{n}_{t}": m.geom(f"{n}_{t}_pad").id for n in ("LF", "RF") for t in TAGS}
LIMBS = ("LM", "RM", "LR", "RR", "LF", "RF")
ARM_LINKS = ["LF_shoulder_link", "LF_upper_arm_link", "LF_forearm_link", "LF_palm_link", "LF_finger_link"]
HULL = {}                                                               # convex-hull points of each left arm link (m)
for n in ARM_LINKS:
    HULL[n] = np.asarray(trimesh.load(OUT / "mesh" / f"{n}.stl").convex_hull.vertices) / 1000


def kin(q):
    scratch.qpos[:] = 0
    scratch.qpos[3] = 1
    for j, v in q.items():
        scratch.qpos[ADR[j]] = v
    mujoco.mj_kinematics(m, scratch)
    mujoco.mj_comPos(m, scratch)


def pad_low(g):
    """Lowest point of a capsule geom (world position, m)."""
    axis = scratch.geom_xmat[g].reshape(3, 3)[:, 2]
    end = scratch.geom_xpos[g] - np.sign(axis[2] or 1) * axis * m.geom_size[g][1]
    return end - np.array([0, 0, m.geom_size[g][0]])


def low_points(q):
    """Lowest point of each contact in the body frame (m): four feet, and for each claw its lower skid."""
    kin(q)
    out = {n: scratch.geom_xpos[g][2] - m.geom_size[g][0] for n, g in FEET.items()}
    for n in ("LF", "RF"):
        out[n] = min(pad_low(PADS[f"{n}_{t}"])[2] for t in TAGS)
    return out


def legs(thigh, knee, yaw_mid=0.0, yaw_rear=0.0, arms=None):
    q = dict(SYM)
    for L in ("LM", "RM", "LR", "RR"):
        s = 1 if L[0] == "L" else -1
        q[f"{L}_J1_joint"], q[f"{L}_J2_joint"] = s * thigh, s * max(knee, KNEE_MIN)
        q[f"{L}_J0_joint"] += s * (yaw_mid if L[1] == "M" else yaw_rear)
    set_arms(q, arms or {"J0": -0.55, "J1": -2.6, "J2": -0.4, "J3": -0.6})          # default: claws held up
    return q


def set_arms(q, arm):
    for k, v in arm.items():
        q[f"LF_{k}_joint"] = v
        q[f"RF_{k}_joint"] = ARM_SIGN[k] * v
    q.setdefault("LF_J4_joint", 0.0)
    q.setdefault("RF_J4_joint", 0.0)


def arm_candidates(q, plane, keep=12):
    """Left-arm poses that rest a skid on the plane z = `plane` (body frame) with nothing else of the arm below it.
    Score: the largest joint torque that 1 N pushing up on the skid would cause (N.m per N)."""
    palm = m.body("LF_palm_link").id
    jac = np.zeros((3, m.nv))
    found = []
    j1s = np.arange(LIMITS["LF_J1_joint"][0] + 0.05, LIMITS["LF_J1_joint"][1] - 0.04, 0.05)
    for j0, j2, j3 in itertools.product(np.arange(-1.0, 0.21, 0.2), np.arange(-2.0, 1.51, 0.1), np.arange(-1.9, 1.51, 0.1)):
        prev = None
        for j1 in j1s:
            qq = dict(q)
            qq.update({"LF_J0_joint": j0, "LF_J1_joint": j1, "LF_J2_joint": j2, "LF_J3_joint": j3})
            kin(qq)
            c = min((pad_low(PADS[f"LF_{t}"]) for t in TAGS), key=lambda p: p[2])
            gap = c[2] - plane
            if prev is not None and prev[0] * gap < 0 and abs(gap) + abs(prev[0]) < 0.012:      # crossed the plane
                f = prev[0] / (prev[0] - gap)
                j1c = prev[1] + f * (j1 - prev[1])
                qq["LF_J1_joint"] = j1c
                kin(qq)
                tag = min(TAGS, key=lambda t: pad_low(PADS[f"LF_{t}"])[2])
                c = pad_low(PADS[f"LF_{tag}"])
                under = min(float((scratch.xpos[m.body(n).id] + HULL[n] @ scratch.xmat[m.body(n).id].reshape(3, 3).T)[:, 2].min())
                            for n in ARM_LINKS)
                if under > plane - 0.0015 and c[0] > 0.045 and c[1] > 0.025:       # skid is the lowest thing; ahead, on its own side
                    mujoco.mj_jac(m, scratch, jac, None, c, palm)
                    tq = {k: float(jac[2, DOF[f"LF_{k}_joint"]]) for k in ("J0", "J1", "J2", "J3")}
                    found.append((max(abs(v) for v in tq.values()), {"J0": float(j0), "J1": float(j1c), "J2": float(j2), "J3": float(j3)},
                                  tag, [round(float(v) * 1000, 1) for v in c], {k: round(v * 1000, 1) for k, v in tq.items()}))
            prev = (gap, j1)
    found.sort(key=lambda t: t[0])
    out = []
    for cand in found:                                                  # keep distinct poses
        if all(sum(abs(cand[1][k] - o[1][k]) for k in cand[1]) > 0.5 for o in out):
            out.append(cand)
        if len(out) == keep:
            break
    return out


def stand(q, steps=2000):
    d = mujoco.MjData(m)
    for j, v in q.items():
        d.qpos[ADR[j]] = v
        d.ctrl[m.actuator(j).id] = v
    lp = low_points(q)
    d.qpos[2] = -min(lp.values()) + 0.002
    for _ in range(steps):
        mujoco.mj_step(m, d)
    tq = np.abs(d.actuator_force)
    names = {m.geom(g).name for i in range(d.ncon) for g in (d.contact[i].geom1, d.contact[i].geom2)}
    feet = sorted({n[:2] for n in names if n.endswith(("_foot", "_pad"))})
    belly = any(n == "" for n in names)                                 # unnamed geom = the body's collision box
    tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2), -1, 1))))
    return {"max": float(tq.max()), "worst": m.actuator(int(tq.argmax())).name, "h": float(d.qpos[2] * 1000), "tilt": tilt,
            "feet": feet, "belly": belly, "sum": float(tq.sum()),
            "torques": {m.actuator(i).name: round(float(d.actuator_force[i]), 4) for i in range(m.nu)}}


def lifted(q, limb, clear=0.006):
    """Copy of pose q with one limb's contact raised at least `clear` (m) off the plane of the others."""
    plane = min(low_points(q).values())
    j = f"{limb}_J1_joint"
    for step in np.arange(0.05, 1.5, 0.05):
        for sign in (1, -1):
            qq = dict(q)
            qq[j] = q[j] + sign * step
            if low_points(qq)[limb] - plane >= clear:
                return qq
    raise RuntimeError(f"cannot lift {limb}")


GAITS = {   # which contacts are in the air at the worst moment of each way of walking
    "one leg lifted (crawl)": [("LM",), ("RM",), ("LR",), ("RR",)],
    "one claw lifted": [("LF",), ("RF",)],
    "both claws lifted (legs only)": [("LF", "RF")],
    "three lifted (tripod)": [("LF", "RM", "LR"), ("RF", "LM", "RR")],
}


def gait_loads(q, steps=1500):
    """Worst joint torque for each gait, holding still at its worst moment."""
    out = {}
    for name, sets in GAITS.items():
        worst = None
        for up in sets:
            qq = dict(q)
            for limb in up:
                qq = lifted(qq, limb)
            r = stand(qq, steps)
            fell = len(r["feet"]) != 6 - len(up) or r["belly"] or r["tilt"] > 6 or r["h"] < 45
            if worst is None or fell or (r["max"] > worst["max"] and not worst["fell"]):
                worst = {"max": r["max"], "worst": r["worst"], "tilt": r["tilt"], "h": r["h"], "fell": fell,
                         "lifted": list(up), "contacts": r["feet"]}
            if fell:
                break
        out[name] = worst
    return out


def pct(v):
    return f"{100 * v / RATED:3.0f}% rated"


if __name__ == "__main__":
    base = stand(SYM)
    print(f"starting pose (mirrored): max {base['max']:.3f} N.m ({pct(base['max'])}, {base['worst'][:5]}), height {base['h']:.0f} mm")
    # 1. leg poses, claws in the air
    leg_c = []
    for t, k, ym in itertools.product(np.round(np.arange(0.15, 0.76, 0.1), 2), (-2.25, -2.15, -2.05, -1.95, -1.85),
                                      (-0.45, -0.3, -0.15, 0.0)):
        r = stand(legs(float(t), k, ym), 1200)
        if len(r["feet"]) == 4 and not r["belly"] and r["tilt"] < 2.0 and r["h"] >= MIN_H:
            leg_c.append((r["max"], dict(thigh=float(t), knee=k, yaw_mid=ym), r["h"]))
    leg_c.sort(key=lambda c: c[0])
    print("leg poses, claws up (max N.m, pose, height):", [(round(c[0], 3), c[1], round(c[2])) for c in leg_c[:5]])
    # 2 + 3. arm poses by geometry, then the full walking check
    best = None
    picked = []
    for mx, lk, h in leg_c:                                             # a spread of body heights, best first
        if all(abs(h - p[2]) > 4 for p in picked):
            picked.append((mx, lk, h))
        if len(picked) == 3:
            break
    for mx, lk, h in picked:
        q0 = legs(**lk)
        plane = low_points(q0)["LM"]
        arms = arm_candidates(q0, plane)
        print(f"legs {lk}, height {h:.0f} mm: {len(arms)} arm poses; best torque per newton (mN.m):",
              [(round(a[0] * 1000, 1), a[2]) for a in arms[:5]])
        for sc, arm, tag, c, tq in arms[:6]:
            q = legs(**lk, arms=arm)
            r = stand(q, 1500)
            if len(r["feet"]) != 6 or r["belly"] or r["tilt"] > 1.5:
                continue
            g = gait_loads(q, 1000)
            if g["one leg lifted (crawl)"]["fell"] or g["one claw lifted"]["fell"]:
                continue
            score = max(r["max"], g["one leg lifted (crawl)"]["max"], g["one claw lifted"]["max"])
            print(f"   arm {({k: round(v, 2) for k, v in arm.items()})} skid {tag} at {c}: stand {pct(r['max'])}, "
                  f"crawl {pct(g['one leg lifted (crawl)']['max'])}, tripod {pct(g['three lifted (tripod)']['max'])}"
                  f"{' (falls)' if g['three lifted (tripod)']['fell'] else ''}")
            if best is None or score < best[0]:
                best = (score, lk, arm, tag, c)
    _, lk, arm, tag, c = best
    q = legs(**lk, arms=arm)
    final = stand(q, 5000)
    g = gait_loads(q, 2500)
    print(f"chosen: legs {lk}, arm {({k: round(v, 3) for k, v in arm.items()})}, skid {tag} at {c} mm")
    print(f"  standing on six: {final['max']:.3f} N.m ({pct(final['max'])}, {final['worst'][:5]}), height {final['h']:.0f} mm, tilt {final['tilt']:.1f}")
    for name, w in g.items():
        print(f"  {name:32s} {w['max']:.3f} N.m ({pct(w['max'])}, {w['worst'][:5]}), lifted {w['lifted']}, tilt {w['tilt']:.1f}"
              f"{'  FELL' if w['fell'] else ''}")
    home = {j: round(float(v), 4) for j, v in q.items()}
    (ROOT / "analysis" / "mini_home.json").write_text(json.dumps(
        {"home": home, "choice": {"legs": lk, "arm": arm, "skid": tag, "skid_at_mm": c},
         "start_pose": {"max_nm": round(base["max"], 4), "worst": base["worst"], "height_mm": round(base["h"], 1)},
         "chosen": {"max_nm": round(final["max"], 4), "worst": final["worst"], "height_mm": round(final["h"], 1),
                    "tilt_deg": round(final["tilt"], 2), "sum_nm": round(final["sum"], 3)}}, indent=1))
    print({k.replace("_joint", ""): v for k, v in final["torques"].items()})
