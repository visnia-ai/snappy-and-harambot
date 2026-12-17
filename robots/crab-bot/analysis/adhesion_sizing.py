"""Size adhesive feet and claw pads for Crab Bot Lite from the wall-statics loads.

Per-foot demand = worst contact while walking on a tripod (standing pose), times a safety factor of 2.
Each technology is reduced to a shear and a pull-off capacity per unit area, from the sources in docs/adhesion.md.
Directional (gecko microwedge) pads also have a load-angle limit: they only resist pull-off while dragged in
shear, up to pull/shear = K. Numbers marked 'assumed' are my planning estimates, not measurements.

Run: python analysis/adhesion_sizing.py [out_lite]   (after analysis/wall_statics.py)
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTD = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "out_lite")
ws = json.loads((OUTD / "wall_statics.json").read_text())
SF = 2.0
CASES = {"incline 45°": ["incline 45°"], "incline 60°": ["incline 60°"],
         "wall": ["wall, nose up", "wall, side up (crab)"], "ceiling": ["ceiling"]}

# --- per-foot design loads --------------------------------------------------------------------------------------------
loads = {}
for label, names in CASES.items():
    rows = [r for r in ws["results"] if r["pose"] == "standing pose" and r["case"] in names and r["support"].startswith("3")]
    pull = max(r["max_pull_N"] for r in rows)
    shear = max(r["max_shear_N"] for r in rows)
    ratio = max((-c["normal_N"] / c["shear_N"] for r in rows for c in r["contacts"].values() if c["normal_N"] < 0), default=0)
    loads[label] = {"pull_N": round(SF * pull, 1), "shear_N": round(SF * shear, 1), "worst_pull_over_shear": round(ratio, 2)}

# --- technologies: shear and pull-off capacity in kPa (= mN/mm^2 = 0.1 N/cm^2) -------------------------------------------
TECH = [
    # name, shear kPa, pull kPa, max pull/shear (directional only), basis
    ("Nano tape (PU gel)", 1.6, None, None, "tesa Nano 5 kg/m rating on 30 mm tape [S16]; pull-off not rated"),
    ("Gecko microwedges, DIY cast", 10.0, 3.0, 0.30, "assumed: ~1/4 of lab values for a hobby mold"),
    ("Gecko microwedges, lab grade", 37.0, 13.0, 0.35, "Stanford microwedges without post-treatment [S1]"),
    ("Gecko microwedges, lab best", 49.0, 38.0, 0.78, "with post-treatment, 1.2 cm2 sample [S1]"),
    ("Electroadhesion pad", 8.0, 4.0, None, "SRI 2–14 kPa shear, mid value [S19]; pull assumed half of shear"),
    ("Vacuum cup at −50 kPa", 25.0, 50.0, None, "F = ΔP·A [S32]; shear via cup friction μ≈0.5 (assumed)"),
]
sizing = []
for name, tau, sig, kmax, basis in TECH:
    row = {"tech": name, "shear_kPa": tau, "pull_kPa": sig, "max_pull_over_shear": kmax, "basis": basis, "cases": {}}
    for label, L in loads.items():
        a_s = L["shear_N"] / tau * 10                          # cm^2
        a_p = L["pull_N"] / sig * 10 if sig else None
        area = max(a_s, a_p or 0)
        c = {"area_cm2": round(area, 1), "square_mm": round(10 * area ** 0.5), "limited_by": "pull" if a_p and a_p > a_s else "shear"}
        if sig is None:
            c["note"] = "pull-off unknown: area is a lower bound"
        if kmax is not None and L["worst_pull_over_shear"] > kmax:
            # pad must be dragged harder than gravity alone does: extra in-plane load from legs pulling against each other
            c["angle_ok"] = False
            c["shear_needed_N"] = round(L["pull_N"] / kmax, 1)
        elif kmax is not None:
            c["angle_ok"] = True
        if name.startswith("Vacuum"):
            c["cup_diameter_mm"] = round(2 * (area / np.pi) ** 0.5 * 10)
        row["cases"][label] = c
    sizing.append(row)

# Microspines: shear only, counted per spine. Asbeck et al.: 1–2 N per engaged spine, 30–40 % engage [S39].
spines = {label: int(np.ceil(L["shear_N"] / (1.5 * 0.35))) for label, L in loads.items()}

# --- claw: pinch and surface grasp ----------------------------------------------------------------------------------------
xml = (OUTD / "mjcf" / "crab_bot.xml").read_text().replace('meshdir="."', f'meshdir="{(OUTD / "mjcf").as_posix()}"')
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
arm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "LF_arm_link")
j1 = m.body_pos[arm]                                         # J1 axis is x through the arm_link origin (parent frame)
pad = np.array([-0.020, 0.100, -0.008])                      # LF_pad capsule midpoint in the arm_link frame
lever = float(np.hypot(pad[1], pad[2]))
arm_mass = float(m.body_subtreemass[arm])
arm_com = d.subtree_com[arm] - d.xpos[arm]
self_tq = arm_mass * 9.81 * float(np.hypot(*(d.xmat[arm].reshape(3, 3).T @ arm_com)[1:]))
RATED = ws["rated_nm"]
payload_rated_N = (RATED - self_tq) / lever                 # arm held horizontal, continuous rating

SQ = (2.0, 3.0, 4.0)                                         # SCS0009 jaw squeeze range, N (feasibility.md)
TILE = 4.0                                                   # cm^2 per jaw (20 x 20 mm)
claw = {
    "arm_lever_mm": round(lever * 1000), "arm_mass_g": round(arm_mass * 1000), "arm_self_torque_nm": round(self_tq, 3),
    "arm_payload_rated_N": round(payload_rated_N, 1),
    "pinch_N": {
        "hard plastic jaws (μ≈0.3, assumed)": [round(2 * 0.3 * s, 1) for s in SQ],
        "silicone jaws (μ≈1.0, assumed)": [round(2 * 1.0 * s, 1) for s in SQ],
        "silicone + DIY gecko tiles": [round(2 * 1.0 * s + 2 * 10.0 * TILE / 10, 1) for s in SQ],
        "silicone + lab-grade gecko tiles": [round(2 * 1.0 * s + 2 * 37.0 * TILE / 10, 1) for s in SQ],
    },
    # surface grasp: press both jaw tiles on a flat top face, close the claw -> each tile sheared inward by the squeeze
    "surface_lift_N": {
        "DIY gecko tiles": [round(2 * min(0.30 * s, 3.0 * TILE / 10), 1) for s in SQ],
        "lab-grade gecko tiles": [round(2 * min(0.35 * s, 13.0 * TILE / 10), 1) for s in SQ],
        "lab best gecko tiles": [round(2 * min(0.78 * s, 38.0 * TILE / 10), 1) for s in SQ],
    },
    "squeeze_N": SQ, "tile_cm2": TILE,
}

out = {"safety_factor": SF, "design_loads_per_foot": loads, "sizing": sizing, "microspines_per_foot": spines,
       "claw": claw, "tipping": ws["tipping"]}
(OUTD / "adhesion_sizing.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

print(f"Design loads per foot (x{SF}):")
for k, v in loads.items():
    print(f"  {k:12s} pull {v['pull_N']:5.1f} N  shear {v['shear_N']:5.1f} N  worst pull/shear {v['worst_pull_over_shear']:.2f}")
print("\nPad area per foot, cm2 (square side mm) [limited by]:")
for r in sizing:
    cells = []
    for k, c in r["cases"].items():
        s = f"{c['area_cm2']:6.1f} ({c['square_mm']:3d}) {c['limited_by'][0]}"
        if c.get("angle_ok") is False:
            s += f" ANGLE: needs {c['shear_needed_N']} N drag"
        if "cup_diameter_mm" in c:
            s += f" Ø{c['cup_diameter_mm']}"
        cells.append(f"{k}: {s}")
    print(f"  {r['tech']:30s} " + " | ".join(cells))
print("\nMicrospines per foot:", spines)
print("\nClaw:", json.dumps(claw, indent=1, ensure_ascii=False))
