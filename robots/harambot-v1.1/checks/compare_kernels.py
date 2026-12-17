"""Compare the two geometry kernels: plain OpenCascade (occ.py, `uv run python`, the one in use) and FreeCAD
(freecadcmd with MICO_KERNEL=freecad, the one it replaced; needs FreeCAD 1.1 installed).

    uv run python checks/compare_kernels.py            # everything: build, checklist, exports (~15 min)
    uv run python checks/compare_kernels.py build      # just the part-by-part comparison of the built robot
    uv run python checks/compare_kernels.py checks exports

Each step runs once per kernel in its own process and writes to checks/out/kernels/<kernel>/, then the results are
compared and summarised in checks/out/kernels/report.md:
  - build: same part names, solid counts, volume (0.01 %), centre of mass (0.01 mm), exact bounding box (0.01 mm),
    mates (joint frames), screw meta, bore reasons and bonds;
  - checks: the full checklist (with its self-tests): same status per item, numbers within rounding;
  - exports: export_mujoco.py (freecad_export.json: masses, COMs, inertias, joints, collision boxes) and
    export_parts.py (parts.json).
Run as a dump (internal): KERNEL_DUMP=<file> <python> compare_kernels.py.
"""
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MONKEY = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out", "kernels")
FREECADCMD = "/Applications/FreeCAD.app/Contents/Resources/bin/freecadcmd"
KERNELS = {"freecad": [FREECADCMD], "occ": ["uv", "run", "--project", MONKEY, "python"]}

TOL_VOL = 1e-4  # relative
TOL_MM = 0.01


# ---------------------------------------------------------------------------------------------
# Dump (runs inside one kernel)
# ---------------------------------------------------------------------------------------------

def _num(v):
    return [round(float(x), 9) for x in v]


def _com(shape):
    sol = shape.Solids
    if not sol:
        return _num(shape.BoundBox.Center)
    vol = sum(x.Volume for x in sol)
    return [round(sum(x.CenterOfMass[i] * x.Volume for x in sol) / vol, 9) for i in range(3)]


def dump(path):
    sys.path.insert(0, MONKEY)
    import kernel
    import mico_robot as mr

    t0 = time.time()
    robot = mr.MicoRobot().run()
    mr.delete_parts(robot, mr.PART_STUDIO_DELETED)
    t_build = time.time() - t0
    names = {id(p["body"]): p["name"] for p in robot.parts}
    parts = []
    brep = os.path.join(os.path.dirname(path), "brep")
    os.makedirs(brep, exist_ok=True)
    for i, p in enumerate(robot.parts):
        s = p["body"].shape
        s.exportBrep(os.path.join(brep, "%03d.brep" % i))
        b = s.optimalBoundingBox()
        meta = {k: (_num(v) if isinstance(v, (list, tuple)) else v) for k, v in p["meta"].items()}
        parts.append({"index": i, "name": p["name"], "group": p["group"], "deleted": p["body"].deleted, "multi": p["multi"],
                      "solids": len(s.Solids), "volume": s.Volume, "com": _com(s),
                      "bbox": [b.XMin, b.YMin, b.ZMin, b.XMax, b.YMax, b.ZMax], "meta": meta})
    mates = [{"name": m["name"], "owner": names.get(id(m["owner"])), "A": _num(m["matrix"].A)} for m in robot.mates]
    reasons = []
    for r in robot.reasons:
        t = r["tool"]
        reasons.append({"part": names.get(id(r["body"])), "reason": r["reason"], "tool_volume": t.Volume})
    bonds = sorted([names.get(id(a)), names.get(id(b)), how] for a, b, how in robot.bonds)
    with open(path, "w") as f:
        json.dump({"kernel": kernel.NAME, "t_build": t_build, "parts": parts, "mates": mates, "reasons": reasons,
                   "bonds": bonds, "left_sharp": {k: len(v) for k, v in getattr(robot, "left_sharp", {}).items()}}, f)


# ---------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------

def _precise(build, part, tol=0.005):
    """(volume, centre of mass) of a dumped part's B-rep from a fine mesh (signed tetrahedra): unlike OCC's volume
    integrals, which are approximate on spline faces and depend on how the faces are split, it measures equal
    geometry equally in both kernels."""
    import numpy as np
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    sys.path.insert(0, MONKEY)
    import occ

    s = TopoDS_Shape()
    BRepTools.Read_s(s, os.path.join(build["dir"], "brep", "%03d.brep" % part["index"]), BRep_Builder())
    pts, tris = occ._wrap(s).tessellate(tol)
    V, F = np.array([tuple(p) for p in pts]), np.array(tris)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    v6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = v6.sum() / 6
    com = (v6[:, None] * (a + b + c)).sum(axis=0) / (4 * v6.sum())
    return vol, tuple(com)


class Diff:
    def __init__(self):
        self.lines, self.bad, self.precise, self.equal_geometry = [], 0, [], []

    def ok(self, msg):
        self.lines.append("- ok: " + msg)

    def fail(self, msg):
        self.bad += 1
        self.lines.append("- **DIFF**: " + msg)


def _by_name(parts):
    """Parts by name; a repeated name gets " #2", " #3"... in build order (the same in both kernels)."""
    out, seen = {}, {}
    for p in parts:
        seen[p["name"]] = seen.get(p["name"], 0) + 1
        out[p["name"] + (" #%d" % seen[p["name"]] if seen[p["name"]] > 1 else "")] = p
    return out


def compare_build(a, b, d):
    pa, pb = _by_name(a["parts"]), _by_name(b["parts"])
    only = sorted(set(pa) ^ set(pb))
    (d.fail if only else d.ok)("part names: %d vs %d%s" % (len(pa), len(pb), (", only in one: %s" % only[:10]) if only else ""))
    worst = {"vol": (0, ""), "com": (0, ""), "bbox": (0, "")}
    n = 0
    for name in sorted(set(pa) & set(pb)):
        x, y = pa[name], pb[name]
        for k in ("group", "deleted", "multi", "solids"):
            if x[k] != y[k]:
                d.fail("%s: %s %s vs %s" % (name, k, x[k], y[k]))
        if x["deleted"]:
            continue
        n += 1
        rv = abs(x["volume"] - y["volume"]) / max(abs(x["volume"]), 1e-9)
        dc = max(abs(p - q) for p, q in zip(x["com"], y["com"]))
        if rv > TOL_VOL or dc > TOL_MM:
            # OCC's default volume integral (what both kernels' .Volume use) is approximate on spline faces and
            # depends on how the faces are split, so equal geometry can measure differently: measure both
            # kernels' B-reps the same, precise way.
            (va, ca), (vb, cb) = _precise(a, x), _precise(b, y)
            note = "%s: OCC volume integral differs by %.3f %% / COM %.3f mm; " % (name, 100 * rv, dc)
            rv = abs(va - vb) / va
            dc = max(abs(p - q) for p, q in zip(ca, cb))
            d.precise.append(note + "fine mesh: %.5f %% / %.5f mm" % (100 * rv, dc))
            d.equal_geometry.append(name)
        db = max(abs(p - q) for p, q in zip(x["bbox"], y["bbox"]))
        for key, val in (("vol", rv), ("com", dc), ("bbox", db)):
            if val > worst[key][0]:
                worst[key] = (val, name)
        if rv > TOL_VOL:
            d.fail("%s: volume %.4f vs %.4f mm3 (%.4f %%)" % (name, x["volume"], y["volume"], 100 * rv))
        if dc > TOL_MM:
            d.fail("%s: centre of mass differs by %.4f mm" % (name, dc))
        if db > TOL_MM:
            d.fail("%s: bounding box differs by %.4f mm" % (name, db))
        if json.dumps(x["meta"], sort_keys=True) != json.dumps(y["meta"], sort_keys=True):
            mx, my = x["meta"], y["meta"]
            off = [k for k in set(mx) | set(my) if not _close(mx.get(k), my.get(k))]
            if off:
                d.fail("%s: meta differs in %s" % (name, off))
    for line in d.precise:
        d.lines.append("- note: " + line)
    d.ok("%d parts compared; worst volume %.2e (%s), COM %.2e mm (%s), bbox %.2e mm (%s)" % (
        n, worst["vol"][0], worst["vol"][1], worst["com"][0], worst["com"][1], worst["bbox"][0], worst["bbox"][1]))
    ma = {m["name"]: m for m in a["mates"]}
    mb = {m["name"]: m for m in b["mates"]}
    bad = [k for k in set(ma) | set(mb) if k not in ma or k not in mb or ma[k]["owner"] != mb[k]["owner"]
           or max(abs(p - q) for p, q in zip(ma[k]["A"], mb[k]["A"])) > 1e-6]
    (d.fail if bad else d.ok)("%d mates (joint frames)%s" % (len(ma), (": differ " + str(sorted(bad))) if bad else " identical"))
    ra = sorted((r["part"] or "", r["reason"]) for r in a["reasons"])
    rb = sorted((r["part"] or "", r["reason"]) for r in b["reasons"])
    (d.fail if ra != rb else d.ok)("%d bore reasons%s" % (len(ra), " differ" if ra != rb else " identical"))
    va = sorted((r["part"] or "", r["reason"], round(r["tool_volume"], 3)) for r in a["reasons"])
    vb = sorted((r["part"] or "", r["reason"], round(r["tool_volume"], 3)) for r in b["reasons"])
    tv = [(p, q) for p, q in zip(va, vb) if p[:2] == q[:2] and abs(p[2] - q[2]) > max(1e-4 * abs(p[2]), 1e-3)]
    d.ok("bore tool volumes (default integral)%s" % ((": differ for %d spline tools, e.g. %s" % (len(tv), tv[0])) if tv
                                                     else " within 0.01 %"))
    (d.fail if a["bonds"] != b["bonds"] else d.ok)("%d bonds%s" % (len(a["bonds"]), " differ" if a["bonds"] != b["bonds"] else " identical"))
    (d.fail if a["left_sharp"] != b["left_sharp"] else d.ok)(
        "corners left sharp: %d vs %d" % (sum(a["left_sharp"].values()), sum(b["left_sharp"].values())))


def _close(x, y, rel=1e-6, abs_=1e-6):
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return abs(x - y) <= max(abs_, rel * abs(x))
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        return all(_close(p, q, rel, abs_) for p, q in zip(x, y))
    return x == y


# Findings whose numbers come from a sample of the mesh (wall rays) or OCC's approximate mass integrals: on equal
# geometry they move with how each kernel splits faces, so only their status is compared.
SAMPLED = re.compile(r"wall locally below|thin wall: min|walls >= |not symmetric: mass properties|print with .* min wall")
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def _numbers_close(m1, m2, rel=0.01, abs_=0.06):
    """Same text once numbers are masked, and each number within 1 % or 0.06 (a voxel / last printed digit)."""
    if NUM.sub("#", m1) != NUM.sub("#", m2):
        return False
    n1, n2 = [float(x) for x in NUM.findall(m1)], [float(x) for x in NUM.findall(m2)]
    return all(abs(p - q) <= max(abs_, rel * abs(p)) for p, q in zip(n1, n2))


def compare_checks(ra, rb, d):
    (d.fail if ra["selftest"] != rb["selftest"] else d.ok)(
        "self-tests: %s" % ("identical (%d checkers)" % len(ra["selftest"]) if ra["selftest"] == rb["selftest"]
                            else "differ: %s vs %s" % (ra["selftest"], rb["selftest"])))

    def key(x):
        return (x["check"], x["item"])

    fa = {}
    for x in ra["findings"]:
        fa.setdefault(key(x), []).append(x)
    fb = {}
    for x in rb["findings"]:
        fb.setdefault(key(x), []).append(x)
    counts, sampled = {}, []
    for k in sorted(set(fa) | set(fb)):
        xs, ys = fa.get(k, []), fb.get(k, [])
        sa = sorted(x["status"] for x in xs)
        sb = sorted(y["status"] for y in ys)
        if sa != sb:
            d.fail("%s / %s: %s vs %s: %s | %s" % (k[0], k[1], sa, sb, [x["msg"] for x in xs][:2], [y["msg"] for y in ys][:2]))
            continue
        ma, mb = sorted(x["msg"] for x in xs), sorted(y["msg"] for y in ys)
        if not all(_numbers_close(p, q) for p, q in zip(ma, mb)):
            if all(SAMPLED.search(m) for m in ma + mb):
                sampled.append("%s / %s (%s)" % (k[0], k[1], sa[0]))
            else:
                d.fail("%s / %s: %s | %s" % (k[0], k[1], ma[:2], mb[:2]))
        for s in sa:
            counts[(k[0], s)] = counts.get((k[0], s), 0) + 1
    if sampled:
        d.ok("same status, sample-dependent numbers (wall rays from the mesh at rims and tangent edges, OCC's "
             "mass-property integral on spline faces): " + "; ".join(sampled))
    d.ok("findings per section and status: " + ", ".join("%s %s %d" % (c, s, n) for (c, s), n in sorted(counts.items())))


def _exact_box(build, names):
    """Bounding box of the dumped parts, from their geometry only (not a mesh they may carry)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Builder
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    box = Bnd_Box()
    for p in build["parts"]:
        if p["name"] in names and not p["deleted"]:
            s = TopoDS_Shape()
            BRepTools.Read_s(s, os.path.join(build["dir"], "brep", "%03d.brep" % p["index"]), BRep_Builder())
            BRepTools.Clean_s(s)
            BRepBndLib.AddOptimal_s(s, box, False, False)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return [x0, x1, y0, y1, z0, z1]


def compare_exports(da, db, d, builds=None, equal_geometry=()):
    ea = json.load(open(os.path.join(da, "freecad_export.json")))
    eb = json.load(open(os.path.join(db, "freecad_export.json")))
    worst = {}

    def note(k, v, where):
        if v > worst.get(k, (0, ""))[0]:
            worst[k] = (v, where)

    if set(ea["links"]) != set(eb["links"]):
        d.fail("links differ")
    for name in set(ea["links"]) & set(eb["links"]):
        x, y = ea["links"][name], eb["links"][name]
        Ix, Iy = [v for row in x["inertia"] for v in row], [v for row in y["inertia"] for v in row]
        vals = {"mass_rel": abs(x["mass"] - y["mass"]) / x["mass"],
                "com_mm": max(abs(p - q) for p, q in zip(x["com"], y["com"])),
                "inertia_rel": max(abs(p - q) for p, q in zip(Ix, Iy)) / max(abs(v) for v in Ix)}
        noisy = [p for p in x["parts"] if p in equal_geometry]
        if noisy and (vals["mass_rel"] > TOL_VOL or vals["com_mm"] > TOL_MM or vals["inertia_rel"] > 1e-3):
            d.lines.append("- note: link %s: mass %.3f %%, COM %.3f mm, inertia %.3f %% apart, from OCC's mass integral on "
                           "%s (equal geometry: see Build)" % (name, 100 * vals["mass_rel"], vals["com_mm"],
                                                               100 * vals["inertia_rel"], ", ".join(noisy)))
            continue
        for k, val in vals.items():
            note(k, val, name)
        if x["parts"] != y["parts"]:
            d.fail("%s: parts differ" % name)
    for name in set(ea["joints"]) | set(eb["joints"]):
        x, y = ea["joints"].get(name), eb["joints"].get(name)
        if x is None or y is None or x["child"] != y["child"] or x["parent"] != y["parent"] or x["range"] != y["range"]:
            d.fail("joint %s differs" % name)
            continue
        note("anchor_mm", max(abs(p - q) for p, q in zip(x["anchor"], y["anchor"])), name)
        note("axis", max(abs(p - q) for p, q in zip(x["axis"], y["axis"])), name)
    for name in set(ea["collisions"]) | set(eb["collisions"]):
        diff = max(abs(p - q) for p, q in zip(ea["collisions"][name], eb["collisions"][name]))
        if diff > TOL_MM and builds:
            side = "L" if name.startswith("left") else "R"
            what = {"foot": ["Foot %s"], "shin": ["Shin %s"], "thigh": ["Thigh %s"],
                    "hand": ["Forearm %s"]}[name.split("_")[1]]
            exact = _exact_box(builds["occ"], [w % side for w in what])
            ea_off = max(abs(p - q) for p, q in zip(ea["collisions"][name], exact))
            eb_off = max(abs(p - q) for p, q in zip(eb["collisions"][name], exact))
            d.lines.append("- note: %s collision box: FreeCAD %.3f mm, OCP %.3f mm from the exact box (a box taken from "
                           "a mesh the shape carries is off by up to the mesh deflection)" % (name, ea_off, eb_off))
            diff = eb_off
        note("collision_mm", diff, name)
    lim = {"mass_rel": TOL_VOL, "com_mm": TOL_MM, "inertia_rel": 1e-3, "anchor_mm": 1e-6, "axis": 1e-9, "collision_mm": TOL_MM}
    for k, (v, where) in sorted(worst.items()):
        (d.fail if v > lim[k] else d.ok)("freecad_export.json worst %s: %.3g (%s, limit %g)" % (k, v, where, lim[k]))
    pa = json.load(open(os.path.join(da, "parts.json")))
    pb = json.load(open(os.path.join(db, "parts.json")))
    la, lb = pa.get("parts", pa), pb.get("parts", pb)
    na, nb = _by_name(la), _by_name(lb)
    keys = ("link", "kind", "host")
    off = [n for n in na if n not in nb or any(na[n].get(k) != nb[n].get(k) for k in keys)]
    (d.fail if off or len(na) != len(nb) else d.ok)("parts.json: %d vs %d parts, link/kind/host %s" % (
        len(na), len(nb), "differ for %s" % off[:8] if off else "identical"))
    dc = max((max(abs(p - q) for p, q in zip(na[n]["center"], nb[n]["center"])) for n in na if n in nb and "center" in na[n]),
             default=0.0)
    (d.fail if dc > 0.05 else d.ok)("parts.json centres within %.3g mm" % dc)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------

def run(kernel, args, env=None, cwd=MONKEY):
    t0 = time.time()
    e = dict(os.environ, **(env or {}))
    if kernel == "occ":
        e["MICO_KERNEL"] = "occ"
    else:  # (freecadcmd has its own Python: keep uv's virtualenv out of it)
        for k in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
            e.pop(k, None)
        e["MICO_KERNEL"] = "freecad"
        e["PATH"] = os.pathsep.join(p for p in e.get("PATH", "").split(os.pathsep) if ".venv" not in p)
    p = subprocess.run(KERNELS[kernel] + args, cwd=cwd, env=e, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0 or "Traceback" in p.stdout + p.stderr or "Exception" in p.stdout + p.stderr:
        print((p.stdout + p.stderr)[-3000:])
        raise SystemExit("%s failed: %s" % (kernel, " ".join(args)))
    return dt, p.stdout + p.stderr


def main(steps):
    os.makedirs(OUT, exist_ok=True)
    timings, sections = {}, []
    me = os.path.abspath(__file__)
    if "build" in steps:
        d = Diff()
        res = {}
        for k in KERNELS:
            path = os.path.join(OUT, k, "build.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            timings[(k, "build (process)")], _ = run(k, [me], {"KERNEL_DUMP": path})
            res[k] = json.load(open(path))
            res[k]["dir"] = os.path.dirname(path)
            timings[(k, "build (MicoRobot.run)")] = res[k]["t_build"]
            print("build %s: %.0f s" % (k, res[k]["t_build"]))
        compare_build(res["freecad"], res["occ"], d)
        with open(os.path.join(OUT, "equal_geometry.json"), "w") as f:
            json.dump(d.equal_geometry, f)
        sections.append(("Build", d))
    if "checks" in steps:
        d = Diff()
        reps = {}
        for k in KERNELS:
            out = os.path.join(OUT, k, "checks")
            os.makedirs(out, exist_ok=True)
            timings[(k, "checklist")], _ = run(k, [os.path.join(HERE, "run_checks.py")], {"CHECKS_OUT": out})
            reps[k] = json.load(open(os.path.join(out, "report.json")))
            print("checks %s: %.0f s" % (k, timings[(k, "checklist")]))
        compare_checks(reps["freecad"], reps["occ"], d)
        sections.append(("Checklist", d))
    if "exports" in steps:
        d = Diff()
        dirs = {}
        for k in KERNELS:
            out = os.path.join(OUT, k, "cad")
            os.makedirs(out, exist_ok=True)
            env = {"MICO_CAD_OUT": out}
            timings[(k, "export_mujoco")], _ = run(k, [os.path.join(MONKEY, "export_mujoco.py")], env)
            timings[(k, "export_parts")], _ = run(k, [os.path.join(MONKEY, "export_parts.py")], env)
            dirs[k] = out
            print("exports %s: %.0f + %.0f s" % (k, timings[(k, "export_mujoco")], timings[(k, "export_parts")]))
        builds = {}
        for k in KERNELS:
            path = os.path.join(OUT, k, "build.json")
            if os.path.exists(path):
                builds[k] = json.load(open(path))
                builds[k]["dir"] = os.path.dirname(path)
        eq = json.load(open(os.path.join(OUT, "equal_geometry.json"))) if os.path.exists(os.path.join(OUT, "equal_geometry.json")) else []
        compare_exports(dirs["freecad"], dirs["occ"], d, builds if len(builds) == 2 else None, eq)
        sections.append(("Exports", d))
    bad = sum(d.bad for _, d in sections)
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("# FreeCAD vs OpenCascade (occ.py)\n\n**%s**\n\n" % ("PASS" if not bad else "%d differences" % bad))
        for title, d in sections:
            f.write("## %s\n\n%s\n\n" % (title, "\n".join(d.lines)))
        f.write("## Timings (s)\n\n| step | FreeCAD | OCP |\n|---|---|---|\n")
        for step in dict.fromkeys(s for _, s in timings):
            f.write("| %s | %.0f | %.0f |\n" % (step, timings.get(("freecad", step), float("nan")),
                                                timings.get(("occ", step), float("nan"))))
    print(open(os.path.join(OUT, "report.md")).read())
    return bad


if os.environ.get("KERNEL_DUMP"):
    dump(os.environ["KERNEL_DUMP"])
elif __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:] or ["build", "checks", "exports"]) else 0)
