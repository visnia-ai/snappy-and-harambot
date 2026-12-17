"""Inputs for the head shell's fall FEM (analysis/fem_head_shell.py): the printed shell (with the eye inlays printed
in it) as BREP, and a JSON with the fixings, the Pi posts, the masses and the fall energy.

    uv run python analysis/fem_head_shell_export.py          # writes out/fem_head/
    HEAD_FEM_SHELL=60,3 uv run python ...                    # another shell (outer radius, wall) for comparison:
                                                             # rebuilt without the cache, into out/fem_head_60_3/

The fall: the robot topples from standing (the design pose) and lands on its head. All the potential energy its
centre of mass loses (down to LYING_COM_Z, lying) goes into the shell (conservative: no hand or limb lands first, the
floor and the neck give nothing). Masses are the mass model's (mico_robot.mass_props); for the effective mass at the
head the parts count as points at their centroids (an estimate: their own inertia is left out).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "checks"))
VARIANT = os.environ.get("HEAD_FEM_SHELL")  # "R,wall" (mm), or the design's own
OUT = os.path.join(ROOT, "out", "fem_head" + ("_" + VARIANT.replace(",", "_") if VARIANT else ""))
LYING_COM_Z = 30.0  # mm, the centre of mass's height lying on the floor (estimate: about half the torso's depth)
PRINTED_WITH_SHELL = ("Head shell", "Eye outline", "Eye white ", "Eye pupil ", "Eye catch-light ")
PI_STACK = ("Compute board", "Compute bonnet", "Pi and bonnet carrier", "Screw Pi", "Insert Pi",
            "Screw bonnet", "Insert bonnet")

if __name__ == "__main__":
    import math

    import numpy as np

    import mico_robot as mr
    import robot_model as rm

    if VARIANT:
        r_out, wall = (float(x) for x in VARIANT.split(","))
        mr.HEAD_R, mr.HEAD_WALL, mr.HEAD_DR, mr.NOSE_DIST = r_out, wall, r_out - 56.0, r_out
        mico = mr.MicoRobot().run(cache=False)
        mr.delete_parts(mico, mr.PART_STUDIO_DELETED)
        R = rm.Robot(mico)
    else:
        R = rm.load()
        mico = R.mico
    parts = [p for p in mico.parts if not p["body"].deleted]
    os.makedirs(OUT, exist_ok=True)

    shell = mr.fuse([mr.Body(p["body"].shape.copy()) for p in parts if p["name"].startswith(PRINTED_WITH_SHELL)])
    shell.shape.exportBrep(os.path.join(OUT, "head_shell.brep"))

    def grams(prefixes):
        return sum(mr.mass_props(p["name"], p["body"].shape.Volume)[2] for p in parts if p["name"].startswith(prefixes))

    m = np.array([mr.mass_props(p["name"], p["body"].shape.Volume)[2] for p in parts]) / 1000.0  # kg
    c = np.array([tuple(p["body"].shape.CenterOfMass) for p in parts])  # mm
    M = m.sum()
    com = m @ c / M
    I = float(m @ ((c[:, 1] - com[1]) ** 2 + c[:, 2] ** 2))  # kg mm^2, about the floor line under the com (x)

    roll = next(j for j in R.joints if j.name == "J52")
    Hc = roll.anchor - np.array([5.0, -18.0, 25.0])  # the neck-roll servo sits at Hc + (5, -18, 25)
    t = math.radians(mr.PI_TILT)
    n = np.array([0.0, math.cos(t), math.sin(t)])  # the Pi posts' axis (Pi -> shell)
    posts = [np.array(p["meta"]["top_at"]) for p in parts
             if p["name"].startswith("Insert Pi") and p["meta"].get("host") == "Head shell"]
    info = {
        "head_centre": Hc.tolist(), "R_out": mr.HEAD_R, "R_in": mr.HEAD_R - mr.HEAD_WALL,
        "screws": [{"seat": p["meta"]["head_at"], "u": p["meta"]["u"], "d": p["meta"]["d"], "dk": p["meta"]["dk"]}
                   for p in parts if p["name"].startswith("Screw head shell")],
        "boss_r": 3.2, "post_r": 2.9, "insert_hole_r": mr.fl.INSERTS[2.0]["hole"] / 2,
        "posts": [{"top": q.tolist(), "u": n.tolist()} for q in posts],
        "pi_stack_g": grams(PI_STACK), "shell_g": grams(PRINTED_WITH_SHELL),
        "shell_volume_mm3": shell.shape.Volume,
        "robot_kg": M, "com_mm": com.tolist(), "lying_com_z_mm": LYING_COM_Z,
        "fall_energy_J": M * 9.81 * (com[2] - LYING_COM_Z) / 1000.0, "I_floor_line_kg_mm2": I,
    }
    with open(os.path.join(OUT, "head_shell.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps({k: v for k, v in info.items() if k not in ("screws", "posts")}, indent=2))
