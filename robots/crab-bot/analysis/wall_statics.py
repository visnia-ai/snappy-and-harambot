"""What adhesion would Crab Bot Lite need to climb? Static analysis in MuJoCo.

Each foot tip and claw pad is pinned to the surface with a ball-joint ('connect') constraint: an ideal adhesive that
carries force but no moment. Contacts are switched off so the pins carry everything. The surface stays the z=0 plane
and gravity is tilted instead:  g = -9.81 * (cos(a) * z + sin(a) * h), h = the uphill direction in the surface.
The servos hold the standing pose (position control, torque-limited to stall). For each case it reports the worst
joint torque, and per contact the pull-off (tension) and in-plane shear the adhesive must supply.
It also reports the tipping limit: the steepest slope each support set survives with perfect friction and no adhesion.

Run: python analysis/wall_statics.py [out_lite]
"""

import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTD = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "out_lite")
tree = json.loads((OUTD / "tree.json").read_text())
summary = json.loads((OUTD / "summary.json").read_text())
HOME = tree["home"]
RATED, STALL = summary["servo"]["rated_nm"], summary["servo"]["stall_nm"]

xml = (OUTD / "mjcf" / "crab_bot.xml").read_text()
# contact anchors: foot spheres and claw-pad capsules, read from the generated MJCF
anchors = {}
for m in re.finditer(r'<geom name="(\w\w)_foot" type="sphere" size="[\d.]+" pos="([-\d. ]+)"', xml):
    anchors[m.group(1)] = (f"{m.group(1)}_calf_link", [float(v) for v in m.group(2).split()])
for m in re.finditer(r'<geom name="(\w\w)_pad" type="capsule" fromto="([-\d. ]+)" size="([\d.]+)"', xml):
    v = [float(x) for x in m.group(2).split()]
    mid = [(v[0] + v[3]) / 2, (v[1] + v[4]) / 2, (v[2] + v[5]) / 2 - float(m.group(3))]
    body = f"{m.group(1)}_arm_link" if f"{m.group(1)}_arm_link" in xml else f"{m.group(1)}_palm_link"
    anchors[m.group(1)] = (body, mid)
eq = "\n".join(f'    <connect name="pin_{k}" body1="{b}" anchor="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f}"/>'
               for k, (b, a) in anchors.items())
xml = xml.replace("</worldbody>", "</worldbody>\n  <equality>\n" + eq + "\n  </equality>", 1)
xml = xml.replace('meshdir="."', f'meshdir="{(OUTD / "mjcf").as_posix()}"')
model = mujoco.MjModel.from_xml_string(xml)
model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
names = list(anchors)
total_mass = float(sum(model.body_mass))


def set_pose(d, q, base_z=0.2):
    d.qpos[:] = 0
    d.qpos[2] = base_z
    d.qpos[3] = 1.0
    for j, v in q.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        d.qpos[model.jnt_qposadr[jid]] = v
        d.ctrl[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j)] = v


def anchor_world(d, k):
    body, a = anchors[k]
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    return d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ np.array(a)


def settle_on_floor(q):
    """Stand on the floor with normal contacts (as in the CAD stance test) and return the settled state."""
    d = mujoco.MjData(model)
    set_pose(d, q)
    mujoco.mj_forward(model, d)
    d.qpos[2] -= min(anchor_world(d, k)[2] for k in names) - 0.02
    model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    model.opt.gravity[:] = [0, 0, -9.81]
    d.eq_active[:] = 0
    for _ in range(3000):
        mujoco.mj_step(model, d)
    return d


SIGN = None


def solve(q, active, angle_deg, heading):
    global SIGN
    d = settle_on_floor(q)
    for i, k in enumerate(names):                         # glue each active contact where it stands
        model.eq_data[i, 3:6] = anchor_world(d, k)
        d.eq_active[i] = 1 if k in active else 0
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    a = np.radians(angle_deg)
    h = np.array(heading, float) / np.linalg.norm(heading)
    model.opt.gravity[:] = -9.81 * (np.cos(a) * np.array([0, 0, 1.0]) + np.sin(a) * h)
    d.qvel[:] = 0
    for _ in range(4000):
        mujoco.mj_step(model, d)
    mujoco.mj_forward(model, d)
    tq = np.abs(d.actuator_force)
    raw = {}
    for r in range(d.nefc):
        if d.efc_type[r] == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
            raw.setdefault(names[d.efc_id[r]], []).append(d.efc_force[r])
    if SIGN is None:                                      # calibrate on the floor: the surface must push up by m*g
        SIGN = 1.0 if sum(f[2] for f in raw.values()) > 0 else -1.0
    out, fsum = {}, np.zeros(3)
    for k, f in raw.items():
        f = SIGN * np.array(f[:3])                        # force the surface applies to the robot
        fsum += f
        out[k] = {"normal_N": round(float(f[2]), 2), "shear_N": round(float(np.hypot(f[0], f[1])), 2)}
    drift = max(np.linalg.norm(anchor_world(d, k) - model.eq_data[names.index(k), 3:6]) for k in active) * 1000
    return {"max_torque_nm": round(float(tq.max()), 3), "worst_joint": model.actuator(int(tq.argmax())).name,
            "saturated": int((tq > 0.98 * STALL).sum()), "contacts": out, "pin_drift_mm": round(float(drift), 2),
            "balance_N": [round(float(v), 2) for v in fsum + total_mass * model.opt.gravity]}


ALL = names
TRI_A = [k for k in ("LF", "RM", "LR") if k in names]
TRI_B = [k for k in ("RF", "LM", "RR") if k in names]
cases = [("floor", 0, (1, 0, 0)), ("incline 30°", 30, (1, 0, 0)), ("incline 45°", 45, (1, 0, 0)),
         ("incline 60°", 60, (1, 0, 0)), ("wall, nose up", 90, (1, 0, 0)), ("wall, side up (crab)", 90, (0, 1, 0)),
         ("ceiling", 180, (1, 0, 0))]
results = []
solve(HOME, names, 0, (1, 0, 0))                          # sets SIGN from the floor case
crouch = dict(HOME)
for L in ("LM", "LR", "RM", "RR"):                       # lower the body (CoM ~8 mm closer): less peel moment
    s = 1 if L[0] == "L" else -1
    crouch[f"{L}_J1_joint"] = HOME[f"{L}_J1_joint"] + s * 0.25
for pose_name, q in (("standing pose", HOME), ("crouched", crouch)):
    for cname, ang, head in cases:
        for sname, act in (("6 contacts", ALL), ("3 contacts (walking)", TRI_A), ("3 contacts (other tripod)", TRI_B)):
            r = solve(q, act, ang, head)
            c = r["contacts"]
            pull = max([-v["normal_N"] for v in c.values()] + [0.0])
            shear = max(v["shear_N"] for v in c.values())
            results.append({"pose": pose_name, "case": cname, "support": sname, "max_torque_nm": r["max_torque_nm"],
                            "worst_joint": r["worst_joint"], "saturated": r["saturated"], "max_pull_N": round(pull, 2),
                            "max_shear_N": round(shear, 2), "drift_mm": r["pin_drift_mm"], "contacts": c,
                            "balance_N": r["balance_N"]})


def tip_angle(com, pts, h):
    """Steepest slope (deg) before the CoM, projected along gravity onto the surface, leaves the support polygon.
    On a slope a with uphill direction h, that projection sits H*tan(a) downhill of the CoM's footprint."""
    from scipy.spatial import ConvexHull
    c, h = com[:2], np.array(h, float)
    poly = pts[ConvexHull(pts).vertices]
    best = np.inf
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):    # ray c - t*h against each hull edge
        m = np.column_stack([-h, a - b])
        if abs(np.linalg.det(m)) < 1e-12:
            continue
        t, s = np.linalg.solve(m, a - c)
        if t > 0 and -1e-9 <= s <= 1 + 1e-9:
            best = min(best, t)
    return round(float(np.degrees(np.arctan2(best, com[2]))), 1)


tipping = []
LIFTS = {"6 contacts": [()], "5 contacts (worst single lift)": [(k,) for k in names],
         "4 legs (both claws up)": [("LF", "RF")], "3 contacts (tripod)": [tuple(TRI_B), tuple(TRI_A)]}
HEADS = {"nose up": [(1, 0)], "nose down": [(-1, 0)], "side up": [(0, 1), (0, -1)]}
for pose_name, q in (("standing pose", HOME), ("crouched", crouch)):
    d = settle_on_floor(q)
    com = d.subtree_com[0].copy()
    P = {k: anchor_world(d, k)[:2] for k in names}
    for sname, lifts in LIFTS.items():
        row = {"pose": pose_name, "support": sname, "com_height_mm": round(com[2] * 1000, 1)}
        for hname, hs in HEADS.items():
            row[hname] = min(tip_angle(com, np.array([P[k] for k in names if k not in lift]), hh)
                             for lift in lifts for hh in hs)
        tipping.append(row)
(OUTD / "wall_statics.json").write_text(json.dumps({"mass_kg": total_mass, "rated_nm": RATED, "stall_nm": STALL,
                                                    "results": results, "tipping": tipping}, indent=1))
print("\nTipping limits (deg of slope before the CoM leaves the support polygon, perfect friction):")
for t in tipping:
    print(f"  {t['pose']:14s} {t['support']:32s} CoM {t['com_height_mm']:5.1f} mm  nose up {t['nose up']:5.1f}  "
          f"nose down {t['nose down']:5.1f}  side up {t['side up']:5.1f}")
print("sign", SIGN, "| floor balance check (should be ~0):", results[0]["balance_N"], "| ceiling:",
      [r["balance_N"] for r in results if r["case"] == "ceiling"][0])
print(f"mass {total_mass:.3f} kg, weight {total_mass * 9.81:.1f} N, servo rated {RATED} / stall {STALL} N.m")
print(f"{'pose':14s} {'case':22s} {'support':26s} {'torque':>7s} {'%rated':>7s} {'sat':>3s} {'pull N':>7s} {'shear N':>8s} {'drift':>6s}  worst")
for r in results:
    print(f"{r['pose']:14s} {r['case']:22s} {r['support']:26s} {r['max_torque_nm']:7.3f} {100 * r['max_torque_nm'] / RATED:6.0f}% "
          f"{r['saturated']:3d} {r['max_pull_N']:7.2f} {r['max_shear_N']:8.2f} {r['drift_mm']:6.1f}  {r['worst_joint']}")
