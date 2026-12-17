"""Load checks for the Mini at its standing pose (MuJoCo, out_mini model): standing, walking and using the claws.

Every case is a static hold at the worst moment of the motion: the limbs that would be in the air are raised 6 mm and
the model settles on the rest. Joint torques are compared with the servo's continuous rating (1.5 kg.cm at 6 V) and
its stall torque (4.5 kg.cm). Accelerations, impacts and slipping feet are not in these numbers.

Run: python analysis/mini_checks.py      (after mini_stance.py and a rebuild)  -> out_mini/mini_checks.json
"""

import json
from pathlib import Path

import mujoco
import numpy as np

import mini_stance as S

OUT = S.OUT
tree = json.loads((OUT / "tree.json").read_text())
HOME = tree["home"]
RATED, STALL = S.RATED, S.summary["servo"]["stall_nm"]
KT = 3.5 * 0.0980665            # N.m per A (maker's spec sheet: 3.5 kg.cm/A)
IDLE_A, V_SERVO, PACK_WH = 0.020, 6.0, 2 * 2.8 * 3.6
m = S.m


def row(name, r, extra=None):
    out = {"case": name, "max_nm": round(r["max"], 4), "worst": r["worst"].replace("_joint", ""),
           "pct_rated": round(100 * r["max"] / RATED), "pct_stall": round(100 * r["max"] / STALL),
           "tilt_deg": round(r["tilt"], 1), "height_mm": round(r["h"], 1)}
    out.update(extra or {})
    return out


rows = []
stand = S.stand(HOME, 5000)
rows.append(row("Standing on all six", stand, {"contacts": stand["feet"], "fell": len(stand["feet"]) != 6}))
gaits = S.gait_loads(HOME, 3000)
label = {"one leg lifted (crawl)": "Crawl: one leg in the air", "one claw lifted": "Crawl: one claw in the air",
         "both claws lifted (legs only)": "Both claws in the air (free to grip)", "three lifted (tripod)": "Tripod: three in the air"}
for k, w in gaits.items():
    rows.append(row(label[k], w, {"lifted": w["lifted"], "fell": bool(w["fell"]), "contacts": w["contacts"]}))

# the same on a slippery floor: with less friction the splayed legs lean harder on their servos
grip0 = m.geom_friction[:, 0].copy()
m.geom_friction[:, 0] = 0.3
slip_stand = S.stand(HOME, 5000)
slip_gaits = S.gait_loads(HOME, 3000)
m.geom_friction[:, 0] = grip0
slippery = [row("Standing on all six", slip_stand, {"fell": len(slip_stand["feet"]) != 6})]
for k, w in slip_gaits.items():
    slippery.append(row(label[k], w, {"fell": bool(w["fell"])}))

# current and runtime while standing, from the torque each servo holds
amps = stand["sum"] / KT + 22 * IDLE_A
watts = amps * V_SERVO / 0.9 + 1.8                                     # 90 % regulator, Pi + camera + eyes ~1.8 W
power = {"servo_amps": round(amps, 2), "watts": round(watts, 1), "runtime_h": round(PACK_WH * 0.85 / watts, 1),
         "pack_wh": round(PACK_WH, 1), "kt_nm_per_a": round(KT, 3)}

# claw arm held straight out, level: what the elbow holds, and what it could carry on top
d = mujoco.MjData(m)
q = dict(HOME)
q.update({"LF_J0_joint": 0.0, "LF_J1_joint": 0.0, "LF_J2_joint": 0.0, "LF_J3_joint": 0.0, "LF_J4_joint": 0.0})
d.qpos[3] = 1
for j, v in q.items():
    d.qpos[S.ADR[j]] = v
mujoco.mj_forward(m, d)
hold = {k: float(abs(d.qfrc_bias[S.DOF[f"LF_{k}_joint"]])) for k in ("J1", "J2", "J3", "J4")}
grip_y = 0.070                                                         # payload held mid-jaw, 70 mm beyond the wrist
elbow = m.body("LF_forearm_link").id
wrist = m.body("LF_palm_link").id
reach = float(np.linalg.norm(d.xpos[wrist] - d.xpos[elbow])) + grip_y
payload_g = 1000 * (RATED - hold["J2"]) / (9.81 * reach)
arm = {"elbow_nm": round(hold["J2"], 4), "elbow_pct_rated": round(100 * hold["J2"] / RATED),
       "wrist_nm": round(hold["J3"], 4), "reach_mm": round(reach * 1000),
       "payload_g_rated": round(payload_g), "payload_g_stall": round(1000 * (STALL - hold["J2"]) / (9.81 * reach)),
       "grip_n_rated": round(RATED / 0.045, 1), "grip_n_stall": round(STALL / 0.045, 1)}

out = {"rated_nm": RATED, "stall_nm": STALL, "mass_g": S.summary["total_g"], "cases": rows, "slippery_cases": slippery,
       "friction": {"normal": 0.9, "slippery": 0.3}, "power": power, "arm": arm,
       "start_pose": json.loads((S.ROOT / "analysis" / "mini_home.json").read_text())["start_pose"],
       "torques_standing": {k.replace("_joint", ""): v for k, v in stand["torques"].items()}}
(OUT / "mini_checks.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(f"{r['case']:40s} {r['max_nm']:.3f} N.m  {r['pct_rated']:3d}% rated  {r['pct_stall']:3d}% stall  worst {r['worst']:6s} "
          f"tilt {r['tilt_deg']}{'  FELL' if r.get('fell') else ''}")
for r in slippery:
    print(f"  friction 0.3: {r['case']:34s} {r['max_nm']:.3f} N.m  {r['pct_rated']:3d}% rated  worst {r['worst']:6s}"
          f"{'  FELL' if r.get('fell') else ''}")
print(power)
print(arm)
