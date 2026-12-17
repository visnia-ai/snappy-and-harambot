"""The design checks (spec, motion, geometry, edges, printability, fasteners, holes).

Each check appends findings to a Report. A finding is FAIL (must fix), WARN (look at it) or INFO (a
measurement). Run through run_checks.py, which first proves every checker on a part with a known error
(selftest.py) and only then runs it on the robot.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernel import Part, Vector  # noqa: E402  (FreeCAD or OpenCascade: ../kernel.py)

import geom

FAIL, WARN, INFO = "FAIL", "WARN", "INFO"


class Report:
    def __init__(self):
        self.items = []

    def add(self, check, status, item, msg, **vals):
        self.items.append({"check": check, "status": status, "item": item, "msg": msg, **vals})

    def of(self, check, status=None):
        return [f for f in self.items if f["check"] == check and (status is None or f["status"] == status)]

    def count(self, check, status):
        return len(self.of(check, status))


def _bb(shape):
    b = shape.optimalBoundingBox(False, False)  # exact (BoundBox is loose on spline faces, or taken from a mesh)
    return np.array([b.XMin, b.YMin, b.ZMin]), np.array([b.XMax, b.YMax, b.ZMax])


def solids_com(shape):
    vol = sum(s.Volume for s in shape.Solids)
    c = sum((s.CenterOfMass * s.Volume for s in shape.Solids), Vector())
    return c * (1.0 / vol), vol


# ---------------------------------------------------------------------------------------------
# 1. Spec check
# ---------------------------------------------------------------------------------------------

# (item, how to measure -> value, intended value, tolerance, source of the intent)
def spec_table(robot):
    import mico_robot as mr

    def part(name):
        return robot.part(name).shape

    def tight(shape):  # BoundBox is loose on trimmed spline surfaces; this one is exact
        return shape.optimalBoundingBox()

    def dims(shape):
        b = tight(shape)
        return sorted([round(b.XLength, 2), round(b.YLength, 2), round(b.ZLength, 2)], reverse=True)

    def servo_envelope():
        case, _ = mr.servo_shapes()
        shell = sorted(case.Solids, key=lambda x: -x.Volume)[:3]  # the case's three covers
        b = Part.makeCompound(shell).common(mr.mk_box(-20, 20, -40, 20, -26.0, 1).shape).BoundBox  # less the idler hub
        return sorted([round(b.XLength, 2), round(b.YLength, 2), round(b.ZLength, 2)], reverse=True)

    def horn_d():
        _, horns = mr.servo_shapes()
        disc = max(horns.Solids, key=lambda h: h.BoundBox.XLength)
        return round(disc.common(mr.mk_box(-10, 10, -10, 10, disc.BoundBox.ZMin + 1.0, disc.BoundBox.ZMin + 1.2).shape)
                     .BoundBox.XLength, 2)  # mid-disc, inside the rim

    def mass_total():
        return sum(mr.mass_props(p.name, p.shape.Volume)[2] for p in robot.parts)

    def com():
        m, c = 0.0, Vector()
        for p in robot.parts:
            g = mr.mass_props(p.name, p.shape.Volume)[2]
            pc, _ = solids_com(p.shape)
            m, c = m + g, c + pc * g
        return c * (1 / m)

    def feet_centre_y():
        lo = min(part("Foot L").BoundBox.YMin, part("Foot R").BoundBox.YMin)
        hi = max(part("Foot L").BoundBox.YMax, part("Foot R").BoundBox.YMax)
        return (lo + hi) / 2

    def width_x(name):
        return round(tight(part(name)).XLength, 2)

    def arm_len():
        return 190 + mr.HIP_YAW_LIFT - part("Forearm L").BoundBox.ZMin

    def leg_len():
        return 150 - 0.0  # hip roll axis (the hip yaw stage above it lifts the torso, not the leg)

    return [
        ("HD-1910 case (mm)", servo_envelope, [34, 23, 20], 0.3, "Feetech HD-1910-C001 drawing: 34 x 20 x 23, 29 over both horns"),
        ("HD-1910 horn diameter (mm)", horn_d, 16, 0.2, "Feetech HD-1910-C001 drawing: horn 16"),
        ("Battery NP-F550 (mm)", lambda: dims(part("Battery NP-F550 (7.4 V, 2600 mAh)")), [70.6, 38.2, 20.5], 0.3, "Sony NP-F550 datasheet 38.2 x 20.5 x 70.6"),
        ("Total mass (g)", mass_total, 1085, 100, "README: ~1.09 kg"),
        ("Arms longer than legs (shoulder-palm minus hip-sole, mm)", lambda: arm_len() - leg_len(), 10, 10, "monkey proportions (arms longer than legs)"),
        ("CoM over the middle of the feet (CoM y - feet centre y, mm)", lambda: com().y - feet_centre_y(), 0, 6, "mico_robot.leg comment"),
    ]


def check_spec(robot, rep, table=None):
    for item, fn, want, tol, src in (table or spec_table(robot)):
        try:
            got = fn()
        except Exception as e:  # a missing part is a spec failure too
            rep.add("spec", FAIL, item, f"cannot measure: {e}")
            continue
        if isinstance(want, list):
            off = max(abs(a - b) for a, b in zip(got, want)) if len(got) == len(want) else float("inf")
        else:
            off = abs(got - want)
        st = INFO if off <= tol else FAIL
        rep.add("spec", st, item, f"measured {fmtv(got)}, intended {fmtv(want)} +-{tol} ({src})", measured=got, intended=want)


def fmtv(x):
    if isinstance(x, (list, tuple)):
        return "x".join(f"{v:g}" for v in x)
    return f"{x:.2f}" if isinstance(x, float) else str(x)


# ---------------------------------------------------------------------------------------------
# 2. Motion check: every joint through its range, voxel proxies, bounding-box culling
# ---------------------------------------------------------------------------------------------

def _surface_points(vx):
    occ = vx.occ
    inner = occ.copy()
    for ax in range(3):
        for sh in (1, -1):
            inner &= np.roll(occ, sh, axis=ax)
    inner[0, :, :] = inner[-1, :, :] = False
    inner[:, 0, :] = inner[:, -1, :] = False
    inner[:, :, 0] = inner[:, :, -1] = False
    surf = occ & ~inner
    idx = np.argwhere(surf)
    return vx.o + (idx + 0.5) * vx.h


def joint_exempt(robot, j):
    """Part pairs that turn against each other by design at joint j (servo case vs its own horns)."""
    sid = j.name[1:]
    case = next((p.name for p in robot.parts if p.name.startswith(f"Servo {sid} ")), None)
    return {(case, f"Horn {sid}")}


def check_motion(robot, rep, steps=241, h=0.5, min_vox=3, joints=None, voxels=None, log=print, cache_dir=None):
    """Each joint alone through its whole range (`steps` positions) from the design pose: the surface voxels of
    every part moved by the joint are tested against the voxel grid of every part that stays. Only pairs whose
    swept bounding boxes meet are tested, and per pair only the points whose sweep can reach the static part
    (conservative culling: the result is the same as testing everything)."""
    voxels = voxels or {}
    for p in robot.parts:
        if p.name not in voxels:
            voxels[p.name] = geom.voxels_cached(p.shape, h, cache_dir)
    surf = {n: _surface_points(v) for n, v in voxels.items()}
    link_of = {p.name: p.group for p in robot.parts}
    clear = {frozenset(pr) for pr in getattr(robot, "clearance_pairs", [])}
    bbs = {p.name: _bb(p.shape) for p in robot.parts}
    corners = lambda lo, hi: np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    for j in (joints or robot.joints):
        if j.range is None or j.mj_axis is None:
            rep.add("motion", FAIL, j.name, "no joint range/axis in the MuJoCo model")
            continue
        child = robot.child_of_joint[j.name]
        moving_links = set(robot.subtree(child))
        # A cable run that crosses a joint ("flex") bends with it instead of moving with one link: not tested here.
        mov = [p for p in robot.parts if p.group in moving_links and len(surf[p.name]) and not p.meta.get("flex")]
        stat = [p for p in robot.parts if p.group not in moving_links and not p.meta.get("flex")]
        ex = joint_exempt(robot, j)
        ex |= {(b, a) for a, b in ex}
        qs = np.linspace(j.range[0], j.range[1], steps)
        Rs = [geom.rot_matrix(j.mj_axis, q) for q in np.r_[0.0, qs]]
        ax = np.asarray(j.mj_axis, float) / np.linalg.norm(j.mj_axis)
        s_lo = np.array([bbs[p.name][0] for p in stat]) - h
        s_hi = np.array([bbs[p.name][1] for p in stat]) + h
        # per moving part: the statics its swept box meets, and per pair the points that can reach the static box
        pairs = []
        for m in mov:
            c = corners(*bbs[m.name]) - j.anchor
            sw = np.array([c @ R.T for R in Rs]) + j.anchor
            lo, hi = sw.reshape(-1, 3).min(axis=0), sw.reshape(-1, 3).max(axis=0)
            hit = np.all((hi >= s_lo) & (lo <= s_hi), axis=1)
            P = surf[m.name] - j.anchor
            a_p = P @ ax
            r_p = np.linalg.norm(P - np.outer(a_p, ax), axis=1)
            for k in np.flatnonzero(hit):
                sname = stat[k].name
                if (m.name, sname) in ex:
                    continue
                cb = corners(s_lo[k], s_hi[k]) - j.anchor
                ca = cb @ ax
                rmax = np.linalg.norm(cb - np.outer(ca, ax), axis=1).max()
                sel = (a_p >= ca.min()) & (a_p <= ca.max()) & (r_p <= rmax)
                if sel.any():
                    pairs.append((m.name, sname, P[sel], s_lo[k], s_hi[k]))

        def count(R):
            out = {}
            for mname, sname, P, lo, hi in pairs:
                Q = P @ R.T + j.anchor
                inb = np.all((Q >= lo) & (Q <= hi), axis=1)
                if inb.any():
                    n = int(voxels[sname].contains(Q[inb]).sum())
                    if n:
                        out[(mname, sname)] = out.get((mname, sname), 0) + n
            return out

        base = count(Rs[0])
        hits = {}
        for q, R in zip(qs, Rs[1:]):
            for key, n in count(R).items():
                if n - base.get(key, 0) >= min_vox:
                    hits.setdefault(key, []).append((q, n - base.get(key, 0)))
        # Parts on two limbs the clearance policy keeps apart (mico_robot.CLEARANCE_LIMBS) may meet within the limits:
        # reported, not failed. The rest bounds the joint.
        guarded = {k: v for k, v in hits.items() if frozenset((link_of[k[0]], link_of[k[1]])) in clear}
        hits = {k: v for k, v in hits.items() if k not in guarded}
        for (a_, b_), v in sorted(guarded.items()):
            qa = [q for q, _ in v]
            rep.add("motion", INFO, f"{j.name} {j.mj}", f"{a_} meets {b_} at {min(qa):+.2f}..{max(qa):+.2f} rad: "
                    f"kept apart by the clearance policy ({link_of[a_]} / {link_of[b_]})", joint=j.mj, pair=[a_, b_],
                    q=[min(qa), max(qa)], guarded=True)
        bad_q = sorted({q for v in hits.values() for q, _ in v})
        lo_ok = max([q for q in bad_q if q < 0], default=None)
        hi_ok = min([q for q in bad_q if q > 0], default=None)
        safe = (j.range[0] if lo_ok is None else lo_ok, j.range[1] if hi_ok is None else hi_ok)
        if not hits:
            rep.add("motion", INFO, f"{j.name} {j.mj}", f"free over {j.range[0]:+.2f}..{j.range[1]:+.2f} rad ({steps} positions)")
        for (a_, b_), v in sorted(hits.items(), key=lambda kv: -max(n for _, n in kv[1])):
            qa = [q for q, _ in v]
            vol = max(n for _, n in v) * h ** 3
            rep.add("motion", FAIL, f"{j.name} {j.mj}", f"{a_} hits {b_} at {min(qa):+.2f}..{max(qa):+.2f} rad "
                    f"(up to {vol:.1f} mm3 overlap); collision-free range {safe[0]:+.2f}..{safe[1]:+.2f}",
                    joint=j.mj, pair=[a_, b_], q=[min(qa), max(qa)], safe=list(safe))
        for (a_, b_), n in base.items():
            if n >= min_vox:
                rep.add("motion", WARN, f"{j.name} {j.mj}", f"{a_} already overlaps {b_} at 0 rad ({n * h ** 3:.1f} mm3)")
        log(f"  motion {j.name:9s} {j.mj:20s} pairs hit: {len(hits)}")
    return voxels


# ---------------------------------------------------------------------------------------------
# 3. Geometry check
# ---------------------------------------------------------------------------------------------

LIMITS = {"small_face_mm2": 0.05, "sliver_mm": 0.2, "short_edge_mm": 0.1, "wall_fail": 0.8, "wall_warn": 1.2}


def check_geometry_part(name, shape, rep, limits=LIMITS, samples=None, multi=False, inlay=0):
    # One printed part = one solid: pieces that only touch (a face, an edge) stay separate solids after a fuse,
    # and would print as loose parts. Only imported multi-solid compounds (finish(..., multi=True)) may have more.
    n = len(shape.Solids)
    if n == 0 or (n > 1 and not multi):
        vols = ", ".join("%.0f" % so.Volume for so in sorted(shape.Solids, key=lambda so: -so.Volume))
        rep.add("geometry", FAIL, name, f"{n} separate solids (volumes {vols} mm3): pieces not joined to the part")
    for f in shape.Faces:
        a = f.Area
        per = sum(e.Length for e in f.Edges)
        c = f.CenterOfMass
        if a < limits["small_face_mm2"]:
            rep.add("geometry", FAIL, name, f"very small face {a:.3f} mm2 at {fmtp(c)}")
        elif per > 0 and 2 * a / per < limits["sliver_mm"]:
            rep.add("geometry", FAIL, name, f"very thin face (width {2 * a / per:.3f} mm, area {a:.2f} mm2) at {fmtp(c)}")
    for e in shape.Edges:
        if e.Length < limits["short_edge_mm"] and not getattr(e, "Degenerated", False):
            rep.add("geometry", FAIL, name, f"very short edge {e.Length:.3f} mm at {fmtp(e.CenterOfMass)}")
    # inlay: the last solids are a multi-material inlay (spots) flush in the part's surface; walls are the part's own
    wall = shape if not inlay else Part.makeCompound(shape.Solids[:-inlay])
    P, t, A = samples if samples is not None else geom.thickness_samples(wall)
    fin = np.isfinite(t)
    if fin.any():
        tmin = float(t[fin].min())
        thin = fin & (t < limits["wall_fail"])
        warn = fin & (t < limits["wall_warn"]) & ~thin
        p = P[np.argmin(np.where(fin, t, np.inf))]
        if thin.any() and A[thin].sum() < limits.get("thin_area_mm2", 1.0):
            rep.add("geometry", WARN, name, f"wall locally below {limits['wall_fail']} mm (min {tmin:.2f} at {fmtp(p)}) "
                    f"over only {A[thin].sum():.2f} mm2: a rim or tangent edge, not a wall", wall_min=tmin)
        elif thin.any():
            rep.add("geometry", FAIL, name, f"wall too thin: min {tmin:.2f} mm at {fmtp(p)}, {A[thin].sum():.1f} mm2 below "
                    f"{limits['wall_fail']} mm", wall_min=tmin)
        elif warn.any():
            rep.add("geometry", WARN, name, f"thin wall: min {tmin:.2f} mm at {fmtp(p)}, {A[warn].sum():.1f} mm2 below "
                    f"{limits['wall_warn']} mm", wall_min=tmin)
        else:
            rep.add("geometry", INFO, name, f"walls >= {tmin:.2f} mm", wall_min=tmin)
    if np.isinf(t).sum() > 0.01 * len(t):
        rep.add("geometry", FAIL, name, f"{int(np.isinf(t).sum())} rays left the part without hitting a wall (open shell?)")
    return P, t, A


def fmtp(p):
    return "(%.1f, %.1f, %.1f)" % (p[0], p[1], p[2]) if not hasattr(p, "x") else "(%.1f, %.1f, %.1f)" % (p.x, p.y, p.z)


def mirror_x(shape):
    return shape.mirror(Vector(0, 0, 0), Vector(1, 0, 0))


def asymmetry(a, b):
    """Volume fraction by which a differs from b (0 = identical). Falls back to voxels when the boolean fails
    (it can on mirrored B-spline surfaces)."""
    try:
        common = a.common(b).Volume
    except Exception:
        common = 0.0
    d = (a.Volume + b.Volume - 2 * common) / max(a.Volume, 1e-9)
    if d > 0.5 and a.BoundBox.intersect(b.BoundBox):
        va, vb = geom.Voxels(a, 0.3), geom.Voxels(b, 0.3)
        P = va.centres()
        both = vb.contains(P).sum() * va.h ** 3
        d = (va.volume + vb.volume - 2 * both) / max(va.volume, 1e-9)
        d = max(0.0, d - 0.02)  # voxel noise at the surface
    return d


# Parts that are not meant to be mirror-symmetric (about x = 0, or with their right-hand twin), and why.
ASYMMETRIC_OK = {
    "Head frame": "its plate follows the neck-roll servo, which sits 5 mm off the centreline",
    "Ear inner L": "only the left ear has a microphone: its sound port goes through the inner ear",
}


def symmetry_cases(robot):
    """(label, shape A, shape B mirrored): left/right pairs and parts centred on x = 0."""
    names = {p.name: p for p in robot.printed()}
    out = []
    for n, p in names.items():
        for a, b in ((" L", " R"), ("left", "right")):
            if a in n:
                m = n.replace(a, b)
                if m in names and n not in ASYMMETRIC_OK:
                    out.append((f"{n} <-> {m}", p.shape, mirror_x(names[m].shape)))
                break
        if " L" not in n and " R" not in n and n not in ASYMMETRIC_OK:
            lo, hi = _bb(p.shape)
            if abs(lo[0] + hi[0]) < 0.1:
                out.append((f"{n} (about x = 0)", p.shape, mirror_x(p.shape)))
    return out


def mass_props(shape):
    """(volume, centre, inertia 3x3 about the centre, unit density) summed over the solids."""
    sols = shape.Solids
    vol = sum(x.Volume for x in sols)
    c = sum((x.CenterOfMass * x.Volume for x in sols), Vector()) * (1 / vol)
    I = np.zeros((3, 3))
    for x in sols:
        d = np.array(x.CenterOfMass - c)
        I += np.array(x.MatrixOfInertia.A).reshape(4, 4)[:3, :3] + x.Volume * (d @ d * np.eye(3) - np.outer(d, d))
    return vol, c, I


def moment_mismatch(a, b):
    """Relative difference of volume, centre of mass and inertia tensor between a and b (exact, no booleans):
    0 when b is a copy of a."""
    va, ca, Ia = mass_props(a)
    vb, cb, Ib = mass_props(b)
    size = a.BoundBox.DiagonalLength
    return max(abs(va - vb) / va, (ca - cb).Length / size, np.abs(Ia - Ib).max() / np.abs(Ia).max())


def check_symmetry(cases, rep, tol=1e-3):
    """Mirror symmetry: the mirrored part must have the same volume, centre of mass and inertia tensor (exact);
    the boolean difference is reported alongside where it works."""
    for label, a, b in cases:
        mm = moment_mismatch(a, b)
        if mm > tol:
            d = asymmetry(a, b)
            rep.add("geometry", FAIL, label, f"not symmetric: mass properties differ by {100 * mm:.3f} % "
                    f"(volume difference {100 * d:.2f} %)", asym=mm)
        else:
            rep.add("geometry", INFO, label, f"symmetric (mass properties within {100 * mm:.4f} %)", asym=mm)


# ---------------------------------------------------------------------------------------------
# 4. Edge check
# ---------------------------------------------------------------------------------------------

def edge_key(e):
    c = e.CenterOfMass
    return [round(c.x, 1), round(c.y, 1), round(c.z, 1), round(e.Length, 1)]


def load_permitted(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def permitted_match(name, e, permitted, tol=0.15):
    k = edge_key(e)
    for p in permitted:
        if p.get("approved") and p["part"] == name and all(abs(a - b) <= tol for a, b in zip(p["key"], k)):
            return p
    return None


def check_edges_part(name, shape, rep, permitted=(), limit_deg=10.0):
    sharp = geom.sharp_edges(shape, limit_deg)
    bad = []
    for e, ang in sharp:
        if permitted_match(name, e, permitted):
            continue
        bad.append((e, ang))
    if bad:
        rep.add("edges", FAIL, name, f"{len(bad)} sharp edges without a radius (of {len(shape.Edges)})",
                edges=[edge_key(e) + [round(a, 1)] for e, a in bad])
    else:
        rep.add("edges", INFO, name, f"all {len(shape.Edges)} edges rounded or approved sharp")
    return bad


# ---------------------------------------------------------------------------------------------
# 5. Manufacturability (FDM print): orientation, support area, minimum wall
# ---------------------------------------------------------------------------------------------

def _rot_to_down(d):
    """Rotation matrix taking unit vector d to (0, 0, -1)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    t = np.array([0, 0, -1.0])
    v = np.cross(d, t)
    c = float(np.dot(d, t))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def support_area(V, F, down, overhang_deg=45.0, bed_tol=0.3):
    R = _rot_to_down(down)
    W = V @ R.T
    N, A = geom.tri_normals(W, F)
    zc = W[F].mean(axis=1)[:, 2]
    z0 = W[:, 2].min()
    on_bed = zc < z0 + bed_tol
    need = (N[:, 2] < -math.cos(math.radians(overhang_deg))) & ~on_bed
    bed = on_bed & (N[:, 2] < -0.999)
    return float(A[need].sum()), float(A[bed].sum())


def robust_wall_min(t, A, area=1.0):
    """Smallest wall thickness that covers at least `area` mm2 of surface (ignores rim/tangent artifacts)."""
    fin = np.isfinite(t)
    if not fin.any():
        return None
    order = np.argsort(t[fin])
    cum = np.cumsum(A[fin][order])
    k = int(np.searchsorted(cum, area))
    return float(t[fin][order][min(k, len(order) - 1)])


def check_print_part(name, shape, rep, wall_min=None):
    V, F = geom.mesh(shape, 0.05)
    cands = [np.array(v, float) for v in ((0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
    planars = sorted([f for f in shape.Faces if f.Surface.TypeId == "Part::GeomPlane"], key=lambda f: -f.Area)[:4]
    for f in planars:
        u0, u1, v0, v1 = f.ParameterRange
        n = f.normalAt((u0 + u1) / 2, (v0 + v1) / 2)
        cands.append(np.array([n.x, n.y, n.z]))
    best = None
    for d in cands:
        sup, bed = support_area(V, F, d)
        key = (round(sup, 1), -bed)
        if best is None or key < best[0]:
            best = (key, d, sup, bed)
    _, d, sup, bed = best
    msg = f"print with {fmtp(d)} down: support {sup:.0f} mm2, bed contact {bed:.0f} mm2"
    if wall_min is not None:
        msg += f", min wall {wall_min:.2f} mm"
    st = FAIL if (wall_min is not None and wall_min < LIMITS["wall_fail"]) else INFO
    rep.add("print", st, name, msg, support_mm2=sup, bed_mm2=bed, down=list(map(float, d)), wall_min=wall_min)
    return sup


# ---------------------------------------------------------------------------------------------
# 6. Fastener check
# ---------------------------------------------------------------------------------------------

def _perp_dirs(u, n=8):
    u = np.asarray(u, float)
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return np.array([math.cos(2 * math.pi * k / n) * e1 + math.sin(2 * math.pi * k / n) * e2 for k in range(n)])


MESH_CACHE = None  # set by run_checks: directory for cached part meshes


def _cached_mesh(shape, tol):
    if MESH_CACHE is None:
        return geom.mesh(shape, tol)
    import hashlib
    import os
    key = hashlib.sha1(shape.exportBrepToString().encode() + str(tol).encode() + b"mesh1").hexdigest()
    path = os.path.join(MESH_CACHE, key + ".npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["V"], d["F"]
    V, F = geom.mesh(shape, tol)
    os.makedirs(MESH_CACHE, exist_ok=True)
    np.savez(path, V=V, F=F)
    return V, F


class _PartRays:
    """A part's triangles (with per-solid groups for inside/outside parity), cut down per screw to the ones near its
    axis: a screw only ever looks within a few millimetres of it."""

    def __init__(self, shape):
        sols = shape.Solids if len(shape.Solids) > 1 else [shape]
        tol = 0.02 if len(sols) == 1 else 0.05  # bought multi-solid compounds (servos) are big meshes
        self.groups = []
        self.full = []  # all triangles per solid: the parity ray along a screw must see every crossing
        for so in sols:
            V, F = _cached_mesh(so, tol)
            T = V[F]
            self.groups.append((V, F, T.min(axis=1), T.max(axis=1)))
            self.full.append(geom.RayCaster(V, F))
        self.shape = shape

    def near(self, lo, hi):
        """(caster for all triangles, [caster per solid]) restricted to triangles whose box meets [lo, hi]."""
        allV, allF, per = [], [], []
        off = 0
        for V, F, tlo, thi in self.groups:
            keep = np.all((thi >= lo) & (tlo <= hi), axis=1)
            Fk = F[keep]
            per.append(geom.RayCaster(V, Fk) if len(Fk) else None)
            allV.append(V)
            allF.append(Fk + off)
            off += len(V)
        V, F = np.concatenate(allV), np.concatenate(allF)
        return (geom.RayCaster(V, F) if len(F) else None), [c for c in per if c is not None]


def _radial(pr, H, u, stations, dirs, reach, seg=2.0):
    """Radial ray distances (n stations x n dirs), against the triangles near each 2 mm slice of the axis."""
    T = np.full((len(stations), len(dirs)), np.inf)
    if not len(stations):
        return T
    n = len(dirs)
    bins = np.floor(stations / seg).astype(int)
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        pts = H[None] + stations[idx, None] * u[None]
        lo, hi = pts.min(axis=0) - reach - 0.5, pts.max(axis=0) + reach + 0.5
        rc, _ = pr.near(lo, hi)
        if rc is None:
            continue
        O = np.repeat(pts, n, axis=0)
        D = np.tile(dirs, (len(pts), 1))
        T[idx] = rc.first_hit(O, D, t_min=0.0).reshape(len(pts), n)
    return T


def _classify(t, reach):
    if np.any(~np.isfinite(t)) or np.any(t > reach):
        return None
    off = 2 * (_classify.dirs * t[:, None]).mean(axis=0)  # centre of the bore relative to the axis (circle fit)
    return (float(t.mean()), float(np.linalg.norm(off)))


def _profile(pr, H, u, stations, dirs, reach=6.0, coarse=3):
    """Along a screw axis: per station 'solid', None (the part is not around the axis there) or
    (bore radius, bore centre offset). Solid stretches come from one ray along the axis (crossing parity per
    solid); the bore from rays square to it, taken on every `coarse`-th station and filled in at full resolution
    wherever the reading changes between two of them."""
    back = 400.0
    hit_sets = [c.all_hits(H - u * back, u) - back for c in pr.full]
    solid = np.array([any(np.searchsorted(h, sd) % 2 == 1 for h in hit_sets) for sd in stations])
    _classify.dirs = dirs
    out = [None] * len(stations)
    done = np.zeros(len(stations), bool)

    def measure(idx):
        idx = [i for i in idx if not done[i] and not solid[i]]
        if idx:
            T = _radial(pr, H, u, stations[idx], dirs, reach)
            for i, t in zip(idx, T):
                out[i] = _classify(t, reach)
                done[i] = True

    def same(a, b):
        if a is None or b is None or a == "solid" or b == "solid":
            return a == b
        return abs(a[0] - b[0]) < 0.005 and abs(a[1] - b[1]) < 0.005

    for i in np.flatnonzero(solid):
        out[i] = "solid"
        done[i] = True
    coarse_idx = list(range(0, len(stations), coarse)) + [len(stations) - 1]
    measure(coarse_idx)
    for a, b in zip(coarse_idx[:-1], coarse_idx[1:]):
        if b - a > 1 and not same(out[a], out[b]):
            measure(range(a + 1, b))
        elif b - a > 1:  # unchanged between two samples: the stations between read the same
            for i in range(a + 1, b):
                if not done[i]:
                    out[i] = out[a]
                    done[i] = True
    return out


def head_intrusion(pr, H, u, dk, k, n=16):
    """Does a part reach into a screw head (a cylinder dk across, k tall, on the far side of the seat H)?
    Rays from the head axis out to its rim at three heights, rays from the head top down to just above the seat
    at three radii, and the head centre's inside/outside parity. Returns a short description or None.
    (Replaces a B-rep boolean per part; checks/selftest.py proves both agree.)"""
    top = H - u * k
    lo = np.minimum(top, H) - dk / 2 - 1
    hi = np.maximum(top, H) + dk / 2 + 1
    rc, _ = pr.near(lo, hi)
    if rc is None:
        return None
    dirs = _perp_dirs(u, n)
    r = dk / 2 - 0.02
    O = np.array([H - u * (f * k) for f in (0.15, 0.5, 0.85) for _ in range(n)])
    D = np.tile(dirs, (3, 1))
    t = rc.first_hit(O, D, t_min=0.0)
    if np.any(t < r):
        return "part surface within the head, %.2f mm from its axis" % float(t.min())
    O = np.array([top + dv * (f * r) for f in (0.0, 0.45, 0.9) for dv in dirs[::2]])
    t = rc.first_hit(O, np.repeat(u[None], len(O), 0), t_min=0.0)
    if np.any(t < k - 0.02):
        return "part surface within the head, %.2f mm below its top" % float(t.min())
    c = H - u * (k / 2)
    back = 400.0
    if any(np.searchsorted(cst.all_hits(c - u * back, u) - back, 0.0) % 2 == 1 for cst in pr.full):
        return "head buried in the part"
    return None


def required_engagement(anchor_name, d, avail, meta):
    if anchor_name.startswith("Nut "):
        return meta.get("nut_m", 1.6) - 0.05, "full nut height"
    if anchor_name.startswith("Insert "):
        L = meta.get("insert_len", 4.0)
        return 0.9 * min(L, 1.5 * d), "0.9 x min(insert length, 1.5 d)"
    if anchor_name.startswith(("Servo ", "Horn ")):
        return max(2.3, min(2 * d, 0.85 * avail)), \
            "servo/horn threaded hole: 2 x d, or >= 85 % of a shallower hole (and not bottoming)"
    return 2 * d, "2 x d thread-forming into PLA"


def check_fasteners(robot, rep, step=0.1, screws=None, log=None):
    parts = [p for p in robot.parts]
    screws = screws or [p for p in parts if p.name.startswith("Screw ")]
    rays = {}
    bbs = {}
    for i_s, s in enumerate(screws):
        if log and i_s % 20 == 0:
            log(f"  fasteners {i_s}/{len(screws)}")
        m = s.meta
        d, L, u, H = m["d"], m["L"], np.array(m["u"], float), np.array(m["head_at"], float)
        u = u / np.linalg.norm(u)
        dirs = _perp_dirs(u)
        seg_lo, seg_hi = np.minimum(H, H + u * (L + 3)) - 3, np.maximum(H, H + u * (L + 3)) + 3
        cand = []
        for p in parts:
            if p is s or p.name.startswith("Screw "):
                continue
            if p.name not in bbs:
                bbs[p.name] = _bb(p.shape)
            lo, hi = bbs[p.name]
            if np.any(hi < seg_lo) or np.any(lo > seg_hi):
                continue
            if p.name not in rays:
                rays[p.name] = _PartRays(p.shape)
            cand.append(p)
        stations = np.arange(step / 2, L + 3, step)
        prof = {p.name: _profile(rays[p.name], H, u, stations, dirs) for p in cand}
        problems = []
        anchors = {}
        tip_i = int(round(L / step))
        for p in cand:
            seq = prof[p.name]
            for i, b in enumerate(seq[:tip_i]):
                if b == "solid":
                    problems.append(f"shank runs into solid {p.name} at {stations[i]:.1f} mm (no hole, misaligned or too long)")
                    break
            thr = [i for i, b in enumerate(seq[:tip_i]) if isinstance(b, tuple) and b[0] < d / 2 - 0.02]
            tight = [i for i, b in enumerate(seq[:tip_i]) if isinstance(b, tuple) and d / 2 - 0.02 <= b[0] < d / 2 + 0.1]
            if thr:
                anchors[p.name] = (p, thr)
            if tight and p.cat == "printed":
                r = seq[tight[0]][0]
                problems.append(f"no clearance in {p.name}: hole dia {2 * r:.2f} for a {d:g} mm screw (needs >= {d + 0.2:.1f})")
        if not anchors:
            problems.append("does not engage any thread (no threaded hole, nut or insert on its axis)")
        for name, (p, thr) in anchors.items():
            seq = prof[name]
            eng = len(thr) * step
            # depth available in the threaded hole beyond the first engaged station
            j = thr[0]
            while j < len(seq) and isinstance(seq[j], tuple) and seq[j][0] < d / 2 - 0.02:
                j += 1
            avail = (j - thr[0]) * step
            need, why = required_engagement(name, d, avail, s.meta)
            if eng + 1e-6 < need:
                problems.append(f"engages {eng:.1f} mm in {name}, needs {need:.1f} ({why})")
            offs = [seq[i][1] for i in thr]
            if max(offs) > 0.15:
                problems.append(f"misaligned with the threaded hole in {name} by {max(offs):.2f} mm")
            if j < len(seq) and seq[j] == "solid" and (j * step) < L + 0.2:
                problems.append(f"bottoms out in {name} (hole ends {j * step:.1f} mm below the head, screw is {L:g})")
        # head seating: rays from the head underside annulus along the screw
        hd = m["dk"]
        ring = [H + dv * r - u * 0.02 for dv in dirs for r in (d / 2 + 0.35, (d / 2 + hd / 2) / 2)]
        gaps = []
        R_ = np.array(ring)
        for p in cand:
            rc, _ = rays[p.name].near(R_.min(axis=0) - 1, R_.max(axis=0) + 1)
            if rc is not None:
                gaps.append(rc.first_hit(R_, np.repeat(u[None], len(ring), 0), t_min=0.0))
        g = np.min(np.array(gaps), axis=0) if gaps else np.full(len(ring), np.inf)
        if np.mean(g < 0.08) < 0.5:
            problems.append(f"head not seated (gap {np.median(g):.2f} mm under the head)")
        for p in cand:
            d = head_intrusion(rays[p.name], H, u, hd, m["k"])
            if d is not None:
                problems.append(f"head collides with {p.name} ({d})")
        joins = {p.name for p in cand if any(isinstance(b, tuple) for b in prof[p.name][:tip_i + 1])}
        if not hasattr(rep, "joins"):
            rep.joins = {}
        rep.joins[s.name] = joins
        if problems:
            for msg in problems:
                rep.add("fasteners", FAIL, s.name, msg)
        else:
            a = ", ".join(f"{n} {len(t) * step:.1f} mm" for n, (_, t) in anchors.items())
            rep.add("fasteners", INFO, s.name, f"clearance ok, aligned, engages {a}")


# ---------------------------------------------------------------------------------------------
# 7. Hole check
# ---------------------------------------------------------------------------------------------

def _loop_connects(shape, face, wire):
    """Flood the faces on the far side of `wire` (not crossing its edges): do they reach the rest of the part?"""
    loop = list(wire.Edges)
    seen, todo = [], [g for e in loop for g in shape.ancestorsOfType(e, Part.Face) if not g.isSame(face)]
    while todo:
        g = todo.pop()
        if any(g.isSame(x) for x in seen):
            continue
        if g.isSame(face):
            return True
        seen.append(g)
        if len(seen) > 400:
            return True
        for e in g.Edges:
            if any(e.isSame(x) for x in loop):
                continue
            todo += [h for h in shape.ancestorsOfType(e, Part.Face) if not any(h.isSame(x) for x in seen)]
    return False


def hole_features(shape):
    """Holes and openings of a part: bores (concave cylinders) and inner boundary loops of faces."""
    feats = []
    for f, r, p0, a, L in geom.concave_cylinders(shape):
        c = p0 + a * (L / 2)
        u0, u1, v0, v1 = f.ParameterRange
        feats.append({"kind": "bore", "r": r, "c": c, "axis": a, "len": L, "wall": f.valueAt((u0 + u1) / 2, (v0 + v1) / 2)})
    bores = [x for x in feats]
    for f in shape.Faces:
        outer = f.OuterWire
        for w in f.Wires:
            if w.isSame(outer):
                continue
            c = w.CenterOfMass if hasattr(w, "CenterOfMass") else w.BoundBox.Center
            # The faces inside the loop must connect back to the rest of the part (a through-hole); a dimple, a
            # mating face or a boss closes off inside the loop and is no opening.
            if not _loop_connects(shape, f, w):
                continue
            # An opening has air on both sides of the loop (a boss footprint has material under it).
            ns = []
            for vx in w.Vertexes[:6] or []:
                try:
                    u, vv = f.Surface.parameter(vx.Point)
                    ns.append(f.normalAt(u, vv))
                except Exception:
                    pass
            if not ns:
                continue
            nrm = sum(ns, Vector()).normalize() if sum(ns, Vector()).Length > 1e-9 else ns[0]
            if any(shape.isInside(c + nrm * k, 1e-6, False) for k in (-1.0, -0.3, 0.0, 0.3, 1.0)):
                continue
            owned = False
            for b in bores:
                d = c - b["c"]
                along = d.dot(b["axis"])
                radial = (d - b["axis"] * along).Length
                if radial < max(0.3, 0.3 * b["r"]) and abs(along) <= b["len"] / 2 + 0.5:
                    owned = True
                    break
            if not owned:
                feats.append({"kind": "opening", "r": w.BoundBox.DiagonalLength / 2, "c": c, "axis": None, "len": 0})
    return feats


def _on_screw(feat, screws, tol=0.3):
    for s in screws:
        m = s.meta
        u = Vector(*m["u"]).normalize()
        H = Vector(*m["head_at"])
        d = feat["c"] - H
        radial = (d - u * d.dot(u)).Length
        if radial < tol and -40 <= d.dot(u) <= m["L"] + 1:  # incl. a counterbore above the head
            if feat["axis"] is None or abs(abs(feat["axis"].dot(u)) - 1) < 1e-3:
                return s
    return None


def _reason_for(part_name, feat, reasons):
    for r in reasons:
        if r["part"] != part_name:
            continue
        tool = r["tool"]
        c = feat["c"]
        if tool.isInside(c, 0.05, True):
            return r
        if feat["kind"] == "bore":  # the bore's wall lies on the cut tool's surface (also for rings, grooves)
            w = feat["wall"]
            if tool.isInside(w, 0.05, True) or tool.distToShape(Part.Vertex(w))[0] < 0.05:
                return r
    return None


def check_holes(robot, rep, reasons=()):
    screws = [p for p in robot.parts if p.name.startswith("Screw ")]
    for p in robot.printed():
        feats = hole_features(p.shape)
        bad = []
        n_fast, n_reason = 0, 0
        for f in feats:
            if _on_screw(f, screws):
                n_fast += 1
                continue
            r = _reason_for(p.name, f, reasons)
            if r:
                n_reason += 1
                continue
            bad.append(f)
        for f in bad:
            what = f"bore dia {2 * f['r']:.2f}" if f["kind"] == "bore" else f"opening ~{2 * f['r']:.1f} across"
            rep.add("holes", FAIL, p.name, f"{what} at {fmtp(f['c'])} has no fastener and no recorded reason")
        if feats and not bad:
            rep.add("holes", INFO, p.name, f"{len(feats)} holes: {n_fast} with fasteners, {n_reason} with a recorded reason")


def check_attachment(robot, rep, joins, bonds=()):
    """Every part of a link must hang together through fasteners or recorded bonds (no floating parts)."""
    fasteners = {p.name for p in robot.parts if p.name.startswith(("Screw ", "Insert ", "Nut "))}
    by_link = {}
    for p in robot.parts:
        if p.name not in fasteners and p.cat != "graphic":  # graphics are pictures on a screen, not parts
            by_link.setdefault(p.group, []).append(p.name)
    adj = {}

    def link(a, b):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    for screw, parts in joins.items():
        parts = [x for x in parts if x not in fasteners or x.startswith(("Insert ", "Nut "))]
        for a in parts:
            for b in parts:
                if a != b:
                    link(a, b)
    # an insert or nut stands for the part it sits in: join it to every part touching its screw
    for a, b, _ in bonds:
        if a and b:
            link(a, b)
    for g, names in by_link.items():
        if len(names) < 2:
            continue
        printed = [n for n in names if robot.part(n).cat == "printed"] or names
        seen, todo = set(), [max(printed, key=lambda n: robot.part(n).shape.Volume)]  # the link's main printed part
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            todo += [m for m in adj.get(n, ()) if m not in seen]
        loose = [n for n in names if n not in seen]
        if loose:
            for n in loose:
                rep.add("fasteners", FAIL, n, f"not attached to the rest of '{g}' (no fastener or recorded bond)")
        else:
            rep.add("fasteners", INFO, g, f"all {len(names)} parts attached")


def check_clash(robot, rep, h=0.5, voxels=None, min_mm3=0.05, cache_dir=None):
    """Parts that overlap in the design pose. A screw against the parts it passes through or threads into, and an
    insert in its host, are left to the fastener check."""
    voxels = voxels or {}
    parts = [p for p in robot.parts if not p.name.startswith("Screw ")]
    for p in parts:
        if p.name not in voxels:
            voxels[p.name] = geom.voxels_cached(p.shape, h, cache_dir)
    bbs = {p.name: _bb(p.shape) for p in parts}
    n_found = 0
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            (alo, ahi), (blo, bhi) = bbs[a.name], bbs[b.name]
            if np.any(ahi < blo) or np.any(alo > bhi):
                continue
            if a.name.startswith("Insert ") or b.name.startswith("Insert "):
                continue  # pressed in by design; checked through its screw
            if a.meta.get("harness") and a.meta.get("harness") == b.meta.get("harness"):
                continue  # runs, splices and plugs of one harness meet and share a sleeve by design
            P = voxels[a.name].centres()
            if len(P) == 0 or not voxels[b.name].contains(P).any():
                continue
            vol = sum(x.common(y).Volume for x in a.shape.Solids for y in b.shape.Solids if x.BoundBox.intersect(y.BoundBox))
            if vol > min_mm3:
                n_found += 1
                rep.add("motion", FAIL, f"{a.name} | {b.name}", f"overlap at rest: {vol:.2f} mm3", pair=[a.name, b.name])
    if not n_found:
        rep.add("motion", INFO, "rest pose", "no overlapping parts")
    return voxels


# ---------------------------------------------------------------------------------------------
# 9. Cable check (not run in v1.1 for now: no cables are modelled; see ../monkey/cables.py for the v1 harness)
# ---------------------------------------------------------------------------------------------

def check_cables(robot, rep, static_k=1.0, flex_k=4.0):
    """Every bus servo has a bus plug; every cable bend is at least static_k (flex runs: flex_k) times the
    cable's diameter (centreline radius). Reports each harness (length, joints crossed) and the holes cut for
    cables, so a messy routing shows up as numbers."""
    plugs = {p.name for p in robot.parts if p.name.startswith("Plug ")}
    for p in robot.parts:
        if p.name.startswith("Servo "):
            sid = p.name.split()[1]
            if not any(f" J{sid} " in n for n in plugs):
                rep.add("cables", FAIL, p.name, "no bus cable plugged into this servo")
    harness = {}
    for p in robot.parts:
        h = p.meta.get("harness")
        if not h:
            continue
        s = harness.setdefault(h, {"length": 0.0, "runs": 0, "flex": 0, "splices": 0, "plugs": 0})
        if p.name.startswith("Plug "):
            s["plugs"] += 1
        elif p.name.startswith("Cable splice"):
            s["splices"] += 1
        else:
            s["runs"] += 1
            s["length"] += p.meta.get("length", 0.0)
            s["flex"] += bool(p.meta.get("flex"))
            d, bend = p.meta.get("d"), p.meta.get("bend_r")
            if d and bend is not None:
                k = flex_k if p.meta.get("flex") else static_k
                if bend < k * d - 0.1:  # (0.1 mm: rounding of the route corners)
                    rep.add("cables", FAIL, p.name, f"bend radius {bend:.1f} mm < {k:g} x its {d:g} mm diameter")
    for h, s in sorted(harness.items()):
        rep.add("cables", INFO, h, f"{s['length']:.0f} mm in {s['runs']} runs ({s['flex']} across joints), "
                f"{s['plugs']} plugs, {s['splices']} splices")
    holes = {}
    for r in getattr(robot, "reasons", []):
        if r["reason"].startswith("cable:"):
            holes.setdefault(r["part"], []).append(r["reason"][6:].strip())
    for part, why in sorted(holes.items()):
        rep.add("cables", INFO, f"holes in {part}", f"{len(why)} for cables: " + "; ".join(why))
    if not harness:
        rep.add("cables", FAIL, "robot", "no cables modelled")
