"""Head shell fall check in FreeCAD FEM / CalculiX: the robot topples and lands on its head.

Run with FreeCAD's Python after analysis/fem_head_shell_export.py (which writes out/fem_head/):

    /Applications/FreeCAD.app/Contents/Resources/bin/freecadcmd analysis/fem_head_shell.py
    HEAD_FEM_LEVEL=medium ... (screen | coarse | medium | fine: the mesh; compare two levels for convergence;
    CalculiX crashes past ~1 M unknowns here)

Model: the shell (eye inlays printed in it) as solid PLA, clamped at its four M2 screws (the screw head's annulus
outside and the head frame boss's face inside, all fixed: the frame and the rest of the robot behind it). The
floor's push is a force on a 3 mm patch where the head lands; the Pi stack (on its four posts) decelerates with
the robot and loads its posts. The shell's own inertia is left out, so all the force goes through the screws
(conservative there). Each case is a static step at F0; the peak force comes from the fall energy: the shell
stores it as strain energy U, which grows with F^2, so F_peak = F0 sqrt(E / U(F0)) (all the energy into the shell,
none into the floor, the neck or a hand: conservative). Stresses then scale with F_peak / F0.

Limits: static and linear (no dynamics, no contact, no large deflection); PLA as isotropic and solid (the 2 mm
wall prints as 2 + 2 perimeters, nearly solid); the impact point is placed on the shell, so a hit landing on the
nose or an ear (bonded on) spreads wider than this; screw and insert pull-out are reported as forces only.
"""
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import FreeCAD as App
import Fem
import ObjectsFem
import Part
from femmesh import gmshtools
from femtools import ccxtools

ROOT = Path(__file__).resolve().parents[1]
IN = Path(os.environ.get("HEAD_FEM_IN", ROOT / "out" / "fem_head"))  # the export's folder
LEVEL = os.environ.get("HEAD_FEM_LEVEL", "coarse")
MAX_MM, MIN_MM = {"screen": (2.0, 0.6), "coarse": (1.6, 0.5), "medium": (1.1, 0.4), "fine": (0.8, 0.3)}[LEVEL]
OUT = IN / LEVEL
OUT.mkdir(parents=True, exist_ok=True)
BIN = Path("/Applications/FreeCAD.app/Contents/Resources/bin")
E_MPA, NU = 2750.0, 0.35  # PLA Basic bending modulus (higher E: stiffer shell, higher peak force: conservative)
STRENGTH = {"in layer": 35.0, "across layers": 31.0}  # MPa, PLA Basic tensile (CLAUDE.md)
F0 = 100.0  # N, the unit load each step is solved at
PATCH_R = 3.0  # mm, the floor contact patch
# (name, direction from the head centre to where the head lands, axis the robot topples about)
CASES = [("back", (0, 1, 0), "x"), ("back-top", (0, 0.71, 0.71), "x"), ("top", (0, 0, 1), "x"),
         ("side-top", (1, 0, 0.45), "y"), ("forehead", (0, -0.85, 0.53), "x")]

info = json.loads((IN / "head_shell.json").read_text())
Hc = App.Vector(*info["head_centre"])
R_OUT, R_IN = info["R_out"], info["R_in"]
App.ParamGet("User parameter:BaseApp/Preferences/Mod/Fem/Gmsh").SetString("gmshBinaryPath", str(BIN / "gmsh"))
App.ParamGet("User parameter:BaseApp/Preferences/Mod/Fem/Ccx").SetString("ccxBinaryPath", str(BIN / "ccx"))

doc = App.newDocument("HeadShellFall")
part = doc.addObject("Part::Feature", "Shell")
part.Shape = Part.read(str(IN / "head_shell.brep"))
analysis = ObjectsFem.makeAnalysis(doc, "Analysis")
solver = ObjectsFem.makeSolverCalculiXCcxTools(doc, "Solver")
solver.AnalysisType = "static"
solver.WorkingDir = str(OUT)
analysis.addObject(solver)
material = ObjectsFem.makeMaterialSolid(doc, "PLA")
material.Material = {"Name": "PLA Basic, solid", "YoungsModulus": f"{E_MPA} MPa", "PoissonRatio": str(NU),
                     "Density": "1240 kg/m^3"}
analysis.addObject(material)
mesh = ObjectsFem.makeMeshGmsh(doc, "Mesh")
mesh.Shape = part
mesh.CharacteristicLengthMax = f"{MAX_MM} mm"
mesh.CharacteristicLengthMin = f"{MIN_MM} mm"
mesh.ElementOrder = "2nd"
mesh.SecondOrderLinear = True
analysis.addObject(mesh)
doc.recompute()
mesh_file = OUT / "shell.unv"
if mesh_file.exists() and mesh_file.stat().st_mtime > (IN / "head_shell.brep").stat().st_mtime:
    mesh.FemMesh = Fem.read(str(mesh_file))
else:
    mesher = gmshtools.GmshTools(mesh)
    print(f"meshing ({LEVEL})", flush=True)
    if not mesher.run(blocking=True):
        raise RuntimeError("meshing failed")
    shutil.copy2(mesher.temp_file_mesh, mesh_file)
doc.recompute()
nodes = mesh.FemMesh.Nodes
print(f"{mesh.FemMesh.NodeCount} nodes, {mesh.FemMesh.VolumeCount} tets", flush=True)


def radial(p):
    return (p - Hc).Length


def axis_dist(p, a, u):
    w = p - a
    return (w - u * w.dot(u)).Length


fixed = {}
for k, s in enumerate(info["screws"]):
    u = App.Vector(*s["u"]).normalize()  # into the head
    seat = App.Vector(*s["seat"])
    rh, rb = s["d"] / 2 + 0.15, info["boss_r"]
    fixed[k] = [n for n, p in nodes.items()
                if (abs((p - seat).dot(u)) < 0.08 and rh <= axis_dist(p, seat, u) <= s["dk"] / 2)
                or (abs(radial(p) - R_IN) < 0.08 and rh <= axis_dist(p, seat, u) <= rb)]
posts = []
for q in info["posts"]:
    top, u = App.Vector(*q["top"]), App.Vector(*q["u"]).normalize()
    posts.append([n for n, p in nodes.items() if abs((p - top).dot(u)) < 0.08
                  and info["insert_hole_r"] - 0.05 <= axis_dist(p, top, u) <= info["post_r"] + 0.05])
if min(len(v) for v in fixed.values()) < 12 or min(len(g) for g in posts) < 6:
    raise ValueError(f"too few clamp / post nodes: {[len(v) for v in fixed.values()]} {[len(g) for g in posts]}")

cases = []
com = info["com_mm"]
for name, d, about in CASES:
    d = App.Vector(*d).normalize()
    hit = Hc + d * R_OUT
    patch = [n for n, p in nodes.items() if abs(radial(p) - R_OUT) < 0.08 and (p - hit).Length <= PATCH_R]
    if len(patch) < 6:
        raise ValueError(f"{name}: only {len(patch)} patch nodes (an opening there?)")
    r2 = ((hit.y - com[1]) ** 2 if about == "x" else (hit.x - com[0]) ** 2) + hit.z ** 2  # from the floor line
    cases.append({"name": name, "dir": [d.x, d.y, d.z], "patch": patch, "m_eff_kg": info["I_floor_line_kg_mm2"] / r2})

# The model data from FreeCAD, then our own steps: one per case, every load replaced (OP=NEW).
runner = ccxtools.FemToolsCcx(analysis, solver)
runner.update_objects()
runner.setup_ccx(str(BIN / "ccx"))
runner.setup_working_dir(str(OUT))
runner.write_inp_file()
inp = Path(runner.inp_file_name)
text = inp.read_text()
model = text[:re.search(r"(?im)^\*STEP", text).start()]
lines = [model, "** clamps (screw head + frame boss), posts", "*NSET,NSET=NFIX"]
lines += [f"{n}," for v in fixed.values() for n in v]
for k, v in fixed.items():
    lines += [f"*NSET,NSET=NFIX{k}"] + [f"{n}," for n in v]
pi_kg = info["pi_stack_g"] / 1000.0
for c in cases:
    d = c["dir"]
    a0 = F0 / c["m_eff_kg"]  # m/s^2 at F0 (N / kg)
    lines += ["*STEP", "*STATIC", "*BOUNDARY,OP=NEW", "NFIX,1,3,0", "*CLOAD,OP=NEW"]
    f = F0 / len(c["patch"])
    lines += [f"{n},{i + 1},{-f * d[i]:.9g}" for n in c["patch"] for i in range(3)]  # the floor pushes inward
    fp = pi_kg * a0 / 4  # each post: a quarter of the Pi stack, pushed toward the floor (in the decelerating frame)
    for g in posts:
        lines += [f"{n},{i + 1},{fp / len(g) * d[i]:.9g}" for n in g for i in range(3)]
    lines += ["*NODE FILE", "U", "*EL FILE", "S"]
    for k in fixed:
        lines += [f"*NODE PRINT,NSET=NFIX{k},TOTALS=ONLY", "RF"]
    lines += ["*END STEP"]
inp.write_text("\n".join(lines) + "\n")

result = subprocess.run([str(BIN / "ccx"), "-i", inp.stem], cwd=OUT, env={**os.environ, "OMP_NUM_THREADS": "4"},
                        capture_output=True, text=True)
(OUT / "solver-stdout.log").write_text(result.stdout)
(OUT / "solver-stderr.log").write_text(result.stderr)
if result.returncode:
    raise RuntimeError(f"CalculiX failed ({result.returncode}): see {OUT}/solver-stdout.log")


def read_frd(path):
    """Per step: {node: (ux, uy, uz)} and {node: (sxx, syy, szz, sxy, syz, szx)} (nodal, extrapolated)."""
    steps, cur, block = [], None, None
    for line in open(path):
        if line.startswith(" -4"):
            block = line.split()[1]
            if block == "DISP":
                cur = {"U": {}, "S": {}}
                steps.append(cur)
            continue
        if line.startswith(" -1") and block in ("DISP", "STRESS"):
            n = int(line[3:13])
            vals = [float(line[13 + 12 * i:25 + 12 * i]) for i in range((len(line.rstrip()) - 13) // 12)]
            cur["U" if block == "DISP" else "S"][n] = vals
        elif line.startswith(" -3"):
            block = None
    return steps


def principal(s):
    import numpy as np
    sxx, syy, szz, sxy, syz, szx = s
    return np.linalg.eigvalsh(np.array([[sxx, sxy, szx], [sxy, syy, syz], [szx, syz, szz]]))


def von_mises(s):
    sxx, syy, szz, sxy, syz, szx = s
    return math.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + syz ** 2 + szx ** 2))


def reactions(path):
    """Per step, per clamp: the total reaction force (N) printed in the .dat."""
    out, txt = [], Path(path).read_text()
    for blk in re.findall(r"total force \(fx,fy,fz\) for set NFIX(\d+) and time\s+[\d.E+-]+\s*\n\s*([-\d.E+ ]+)", txt):
        out.append((int(blk[0]), [float(x) for x in blk[1].split()]))
    return out


steps = read_frd(OUT / f"{inp.stem}.frd")
rf = reactions(OUT / f"{inp.stem}.dat")
energy_nmm = info["fall_energy_J"] * 1000.0
near = set(n for v in fixed.values() for n in v)
report = {"level": LEVEL, "nodes": mesh.FemMesh.NodeCount, "max_mm": MAX_MM, "min_mm": MIN_MM,
          "E_mpa": E_MPA, "fall_energy_J": info["fall_energy_J"], "pi_stack_g": info["pi_stack_g"],
          "strength_mpa": STRENGTH, "cases": []}
for c, st, k in zip(cases, steps, range(len(cases))):
    d = c["dir"]
    U = st["U"]
    work = sum(-(F0 / len(c["patch"])) * sum(U[n][i] * d[i] for i in range(3)) for n in c["patch"])
    a0 = F0 / c["m_eff_kg"]
    for g in posts:
        work += sum(pi_kg * a0 / 4 / len(g) * sum(U[n][i] * d[i] for i in range(3)) for n in g)
    U0 = 0.5 * work  # N mm, strain energy at F0
    scale = math.sqrt(energy_nmm / U0)
    hit = Hc + App.Vector(*d) * R_OUT
    # stresses away from the load patch and the clamps (local peaks there are the idealised loads' own)
    far = {n for n, p in nodes.items() if (p - hit).Length > PATCH_R + 3 and n not in near
           and all(axis_dist(p, App.Vector(*s["seat"]), App.Vector(*s["u"]).normalize()) > info["boss_r"] + 2
                   for s in info["screws"])}
    s1 = {n: principal(s)[2] * scale for n, s in st["S"].items()}
    vm = {n: von_mises(s) * scale for n, s in st["S"].items()}
    worst = max(far, key=lambda n: s1.get(n, -1e9))
    p = nodes[worst] - Hc
    dmax = max(math.sqrt(sum(x * x for x in u)) for u in U.values()) * scale
    dhit = -sum(sum(U[n][i] * d[i] for i in range(3)) for n in c["patch"]) / len(c["patch"]) * scale
    screws = [[round(x * scale, 1) for x in f] for j, f in rf[k * len(fixed):(k + 1) * len(fixed)]] if rf else []
    report["cases"].append({
        "case": c["name"], "lands_at_dir": d, "m_eff_kg": round(c["m_eff_kg"], 3),
        "k_N_per_mm": round(F0 / max(dhit / scale, 1e-9), 1), "F_peak_N": round(F0 * scale, 1),
        "decel_g": round(F0 * scale / c["m_eff_kg"] / 9.81, 1),
        "contact_deflection_mm": round(dhit, 3), "max_deflection_mm": round(dmax, 3),
        "max_principal_mpa_all": round(max(s1.values()), 1), "max_von_mises_mpa_all": round(max(vm.values()), 1),
        "max_principal_mpa_away": round(s1[worst], 1), "at_mm_from_head_centre": [round(x, 1) for x in (p.x, p.y, p.z)],
        "safety_factor_across_layers": round(STRENGTH["across layers"] / max(s1[worst], 1e-9), 2),
        "screw_reactions_N": screws, "pi_post_load_N": round(pi_kg * a0 * scale / 4, 1)})
(OUT / "result.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
os._exit(0)  # (closing the document after a run this size crashes freecadcmd on exit: the results are written)
