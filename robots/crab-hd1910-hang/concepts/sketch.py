"""Concept sketches for the HD-1910 crab: one leg and one arm, in two styles, with the daisy-chained cables.

    cd robots/crab-hd1910 && ../../.venv/bin/python concepts/sketch.py      # -> concepts/out/*.png

Concept level, for choosing a direction: the HD-1910-C001's outline from Feetech's drawing (no STEP exists), A4's
joint layout, every joint a two-sided U-yoke (front horn and rear disc, no bearings), each limb centred on the joint
above it. No screws, no edge rounding, no checks.

  A, "plates":  flat 3 mm plates and U-yokes; a servo pair is held by two 2 mm side plates on its horn faces.
  B, "shells":  Microduck's coverage: each servo pair sits in one rounded tub (sides, ends and bottom, open on top),
                the yokes are thicker and rounder; the cables run inside the tubs.
Cables: one daisy chain per limb from the bus, servo to servo through the two sockets on each case; a cable crosses
a joint in a short loop close to its axis.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from build123d import (Align, Box, Cylinder, Location, Plane, Polygon, Pos, Rot, Sphere, extrude)
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
OUT = HERE / "out"

# ---------------------------------------------------------------- the servo (Feetech drawing, A/0 2026-09-07)
CASE = (34.0, 20.0, 23.0)       # long x wide x thick (along the axis)
AX_END = 9.5                    # the axis from the near end
HORN = (8.0, 3.0)               # front horn and rear disc: radius, height off the case
HALF = CASE[2] / 2              # 11.5: case face from its mid-plane
FACE = HALF + HORN[1]           # 14.5: horn / disc face from the mid-plane, where a yoke's arm bears
ARM_T, SIDE_T = 3.0, 2.0        # yoke arms; the side plates on a pair's horn faces (inside the horns' 3 mm)

GREY, SILVER, WHITE, PALE = (0.16, 0.16, 0.17, 1), (0.72, 0.72, 0.74, 1), (0.93, 0.93, 0.91, 1), (0.80, 0.82, 0.84, 1)
BLUE, ORANGE, BODY = (0.12, 0.42, 0.85, 1), (0.95, 0.45, 0.15, 1), (0.85, 0.40, 0.30, 0.35)


def frame(origin, z, x):
    return Location(Plane(origin=tuple(origin), x_dir=tuple(x), z_dir=tuple(z)))


def servo(origin, axis, long):
    """Solids of one HD-1910: origin on the axis at the case's front face, `axis` out of the horn, `long` toward the
    far end. Sockets: one on each side face, by the rear face, at the far end."""
    L = frame(origin, axis, long)
    case = Pos(CASE[0] / 2 - AX_END, 0, -CASE[2] / 2) * Box(*CASE)
    horn = Cylinder(HORN[0], HORN[1], align=(Align.CENTER, Align.CENTER, Align.MIN))
    disc = Pos(0, 0, -CASE[2] - HORN[1]) * Cylinder(HORN[0], HORN[1], align=(Align.CENTER, Align.CENTER, Align.MIN))
    out = [(L * case, GREY), (L * horn, SILVER), (L * disc, SILVER)]
    for s in (1, -1):
        out.append((L * Pos(20.0, s * (CASE[1] / 2 + 0.6), -19.5) * Box(6.0, 1.2, 6.0), (0.9, 0.9, 0.85, 1)))
    return out


def socket(origin, axis, long, side):
    """A socket's mouth (world point), side +1 / -1."""
    L = frame(origin, axis, long)
    p = L * Pos(20.0, side * (CASE[1] / 2 + 1.5), -19.5)
    return np.array(tuple(p.position))


def hull_face(circles, n=40):
    pts = np.array([(u + r * math.cos(a), v + r * math.sin(a)) for (u, v, r) in circles
                    for a in np.linspace(0, 2 * math.pi, n, endpoint=False)])
    h = ConvexHull(pts)
    return Polygon(*[tuple(p) for p in pts[h.vertices]], align=None)


def yz(x0, x1, circles):
    """A plate between x0 and x1; outline the hull of (y, z, r) circles."""
    return Plane(origin=(min(x0, x1), 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * extrude(hull_face(circles), abs(x1 - x0))


def xz(y0, y1, circles):
    """A plate between y0 and y1; outline the hull of (x, z, r) circles."""
    return (Plane(origin=(0, min(y0, y1), 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0))
            * extrude(hull_face([(u, -v, r) for (u, v, r) in circles]), abs(y1 - y0)))


def xy(z0, z1, circles):
    return Pos(0, 0, min(z0, z1)) * extrude(hull_face(circles), abs(z1 - z0))


def tube(pts, r=1.2):
    """A cable through the points (a sketch: straight runs with balls at the corners)."""
    from build123d import Cylinder as C
    out = None
    P = [np.array(p, float) for p in pts]
    for a, b in zip(P, P[1:]):
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            continue
        x = np.cross(d, [0, 0, 1]) if abs(d[2]) < 0.9 * L else np.cross(d, [1, 0, 0])
        seg = frame(a, d / L, x / np.linalg.norm(x)) * C(r, L, align=(Align.CENTER, Align.CENTER, Align.MIN))
        out = seg if out is None else out + seg
    for p in P[1:-1]:
        out = out + Pos(*p) * Sphere(r)
    return out


def loop(c, axis_dir, r, a0, a1, n=8):
    """Points of an arc round an axis through c (a cable's loop across a joint)."""
    axis_dir = np.asarray(axis_dir, float)
    u = np.cross(axis_dir, [0, 0, 1]) if abs(axis_dir[2]) < 0.9 else np.cross(axis_dir, [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(axis_dir, u)
    return [np.asarray(c) + r * (math.cos(a) * u + math.sin(a) * v) for a in np.linspace(a0, a1, n)]


def T(loc, shape):
    return loc * shape


def rotx(q):
    return Rot(math.degrees(q), 0, 0)


def rotz(q):
    return Rot(0, 0, math.degrees(q))


def roty(q):
    return Rot(0, math.degrees(q), 0)


# ---------------------------------------------------------------- one leg (left middle), A4's layout, centred
COXA_L, COXA_D, THIGH_L, CALF_L, R_B = 30.0, 22.0, 30.0, 75.5, 44.0


def leg(style, q=(0.0, 0.114, -1.83)):
    """(name, solid, rgba) in the hip frame (origin: the hip-yaw horn face, z up)."""
    parts = []
    # the body servo, horn down, its case in the body (context)
    parts += servo((0, 0, 0), (0, 0, -1), (-1, 0, 0))
    t0 = rotz(q[0])
    t1 = t0 * Pos(0, COXA_L, -COXA_D) * rotx(q[1])
    t2 = t1 * Pos(0, THIGH_L, 0) * rotx(q[2])
    a = ARM_T + (1.0 if style == "B" else 0.0)
    # coxa: a plate under the body servo's horn and a U round the hip-lift servo (its horn and its rear disc)
    zt = (-HORN[1] - 0.5, -HORN[1] - 0.5 - a)
    coxa = xy(*zt, [(0, 0, 11.0), (FACE + a - 4, COXA_L - 6, 4), (-FACE - a + 4, COXA_L - 6, 4),
                    (FACE + a - 4, COXA_L + 4, 4), (-FACE - a + 4, COXA_L + 4, 4)])
    for s in (1, -1):
        x0 = s * FACE
        coxa = coxa + yz(x0, x0 + s * a, [(COXA_L, -COXA_D, 10.0 if style == "A" else 11.5),
                                         (COXA_L - 6, zt[1] + 3, 3), (COXA_L + 6, zt[1] + 3, 3)])
    coxa = coxa - Pos(0, COXA_L, -COXA_D) * Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80)
    parts.append((t0 * coxa, WHITE if style == "B" else PALE))
    # thigh: the hip-lift servo (horn +x) and the knee servo (turned round, horn -x), both hanging below their axes
    s1 = ((HALF, 0, 0), (1, 0, 0), (0, 0, -1))
    s2 = ((-HALF, THIGH_L, 0), (-1, 0, 0), (0, 0, -1))
    for s in (s1, s2):
        parts += [(t1 * sol, c) for sol, c in servo(*s)]
    prof = [(0, 0, 12.0), (THIGH_L, 0, 12.0), (0, -21.0, 12.0), (THIGH_L, -21.0, 12.0)]
    holes = Pos(0, 0, 0) * Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80) + Pos(0, THIGH_L, 0) * Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80)
    if style == "A":
        thigh = yz(HALF, HALF + SIDE_T, prof) + yz(-HALF, -HALF - SIDE_T, prof)
    else:
        outer = yz(-HALF - SIDE_T - 0.5, HALF + SIDE_T + 0.5, [(0, -3, 14.5), (THIGH_L, -3, 14.5), (-1, -22.0, 12.5),
                                                              (THIGH_L + 1, -22.0, 12.5)])
        inner = yz(-HALF - 0.1, HALF + 0.1, [(-9.1, -23.6, 1), (39.1, -23.6, 1), (-9.1, 8.6, 1), (39.1, 8.6, 1)])
        thigh = outer - inner
    thigh = thigh - holes
    parts.append((t1 * thigh, WHITE if style == "B" else PALE))
    # calf: a U round the knee servo, its bridge 44 mm out, then the blade to the foot
    calf = None
    for s in (1, -1):
        arm = yz(s * FACE, s * (FACE + a), [(0, 0, 10.0 if style == "A" else 11.5), (R_B, 0, 7.0 if style == "A" else 9.0)])
        calf = arm if calf is None else calf + arm
    calf = calf + xz(R_B - 3, R_B + 4, [(-FACE - a + 3, 0, 4), (FACE + a - 3, 0, 4)])
    blade = 5.0 if style == "A" else 8.0
    calf = calf + yz(-blade, blade, [(R_B + 2, 0, 7.0 if style == "A" else 9.0), (CALF_L, 0, 4.0)])
    calf = calf - Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80)
    parts.append((t2 * calf, WHITE if style == "B" else PALE))
    parts.append((t2 * Pos(0, CALF_L + 3, 0) * Sphere(5.5), ORANGE))
    # the daisy chain: bus -> body servo -> (yaw, hip-lift loops) -> hip-lift servo -> jumper -> knee servo
    J0 = socket((0, 0, 0), (0, 0, -1), (-1, 0, 0), -1)
    ptsA = [J0, J0 + (0, 0, -1), (-14.0, -6.0, 0.6)] + loop((0, 0, 0.6), (0, 0, 1), 11.0, math.radians(200), math.radians(260), 4)
    cab = [tube(ptsA)]
    # in the coxa: under its plate, over the thigh's top, into the thigh by the hip-lift servo's rear face
    p_c = [np.array(tuple((t0 * Pos(*p)).position)) for p in
           [(-4.0, -11.0, zt[1] - 1.5), (-6.0, 8.0, zt[1] - 1.5), (-6.0, COXA_L - 13.0, zt[1] - 1.5)]]
    cab.append(tube([ptsA[-1]] + p_c))
    s1_sock = np.array(tuple((t1 * Pos(*socket(*s1, -1))).position))
    p_t = [np.array(tuple((t1 * Pos(*p)).position)) for p in [(-6.0, -13.0, 7.0), (-6.0, -11.6, -4.0), (-6.0, -11.6, -16.0)]]
    cab.append(tube([p_c[-1]] + p_t + [s1_sock]))
    a1, b2 = socket(*s1, 1), socket(*s2, -1)
    mid = (a1 + b2) / 2
    cab.append(tube([np.array(tuple((t1 * Pos(*p)).position)) for p in [a1, (a1[0], 13.0, a1[2] - 3), (b2[0], 17.0, b2[2] - 3), b2]]))
    for c in cab:
        parts.append((c, BLUE))
    return parts


# ---------------------------------------------------------------- one arm (left front), centred pincer
ZR, YE, FL, YC, PALM_L, FING = -22.0, 33.0, 32.0, 48.5, 98.5, 44.0


def arm(style, q=(0.0, 0.0, 0.3, -1.2, 0.0)):
    """In the shoulder frame (origin: the shoulder-yaw horn face). Roll axis along y, elbow, wrist and claw along x."""
    parts = []
    a = ARM_T + (1.0 if style == "B" else 0.0)
    col = WHITE if style == "B" else PALE
    parts += servo((0, 0, 0), (0, 0, -1), (1, 0, 0))
    t0 = rotz(q[0])
    roll = ((0, HALF, ZR), (0, 1, 0), (1, 0, 0))                       # the roll servo, in the shoulder
    parts += [(t0 * s, c) for s, c in servo(*roll)]
    zt = (-HORN[1] - 0.5, -HORN[1] - 0.5 - a)
    if style == "A":
        sh = xy(*zt, [(0, 0, 11.0), (24.0, 11.0, 3), (24.0, -11.0, 3)])
        for s in (1, -1):
            sh = sh + xz(s * HALF, s * (HALF + SIDE_T), [(13.0, zt[1] + 1, 2), (25.0, zt[1] + 1, 2), (13.0, ZR - 8.5, 2), (25.0, ZR - 8.5, 2)])
        sh = sh + yz(24.5 + 0.2, 27.0, [(-11.0, zt[1] + 1, 2.5), (11.0, zt[1] + 1, 2.5), (-11.0, ZR - 8.5, 2.5), (11.0, ZR - 8.5, 2.5)])
    else:
        sh = xy(*zt, [(0, 0, 11.5), (24.0, 11.0, 4), (24.0, -11.0, 4)])
        cup = yz(-HALF - SIDE_T, HALF + SIDE_T, [(-10.5, zt[1] + 3, 3), (10.5, zt[1] + 3, 3), (-10.5, ZR - 9, 3), (10.5, ZR - 9, 3)])
        sh = sh + (Plane(origin=(12.0, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * extrude(
            hull_face([(-HALF - SIDE_T + 3, zt[1] + 3, 3), (HALF + SIDE_T - 3, zt[1] + 3, 3),
                       (-HALF - SIDE_T + 3, ZR - 9, 3), (HALF + SIDE_T - 3, ZR - 9, 3)]), 15.5)
               - Pos(7.5 + 6, 0, ZR) * Box(30.0, CASE[2] + 0.2, CASE[1] + 0.2))
    parts.append((t0 * sh, col))
    t1 = t0 * Pos(0, 0, ZR) * roty(q[1])
    # upper arm: a U round the roll servo (its bridge behind it) and a U round the elbow servo, out along y
    ua = xz(FACE, FACE + a, [(0, 0, 10.0), (-FACE - a + 3, 0, 3.0), (FACE + a - 3, 0, 3.0)])
    ua = ua + xz(-FACE, -FACE - a, [(0, 0, 10.0), (-15.0, 0, 3.0)])
    ua = ua + yz(-18.5, -15.0, [(-FACE - a + 2, 0, 5.0), (FACE + a - 2, 0, 5.0)])
    for s in (1, -1):
        ua = ua + yz(s * FACE, s * (FACE + a), [(FACE + 2, 0, 6.0), (YE, 0, 10.0)])
    ua = ua - Rot(90, 0, 0) * Cylinder(HORN[0] + 0.6, 80) - Pos(0, YE, 0) * Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80)
    parts.append((t1 * ua, col))
    t2 = t1 * Pos(0, YE, 0) * rotx(q[2])
    el = ((HALF, 0, 0), (1, 0, 0), (0, 0, -1))
    wr = ((-HALF, FL, 0), (-1, 0, 0), (0, 0, 1))
    for s in (el, wr):
        parts += [(t2 * sol, c) for sol, c in servo(*s)]
    prof = [(0, 0, 12.0), (FL, 0, 12.0), (0, -21.0, 12.0), (FL, 21.0, 12.0)]
    holes = Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80) + Pos(0, FL, 0) * Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80)
    if style == "A":
        fa = yz(HALF, HALF + SIDE_T, prof) + yz(-HALF, -HALF - SIDE_T, prof)
    else:
        fa = yz(-HALF - SIDE_T, HALF + SIDE_T, [(0, 0, 13.5), (FL, 0, 13.5), (0, -21.5, 12.5), (FL, 21.5, 12.5)])
        fa = fa - yz(-HALF - 0.1, HALF + 0.1, [(-9.1, -23.6, 1), (9.1, -23.6, 1), (-9.1, 8.6, 1), (9.1, 8.6, 1),
                                                (FL - 9.1, 23.6, 1), (FL + 9.1, 23.6, 1), (FL - 9.1, -8.6, 1), (FL + 9.1, -8.6, 1)])
    fa = fa - holes
    parts.append((t2 * fa, col))
    t3 = t2 * Pos(0, FL, 0) * rotx(q[3])
    # palm: a U round the wrist servo, a bridge, two side plates round the claw servo's far end, the fixed jaw below
    claw = ((HALF, YC, 0), (1, 0, 0), (0, -1, 0))
    parts += [(t3 * sol, c) for sol, c in servo(*claw)]
    pa = None
    for s in (1, -1):
        arm_ = yz(s * FACE, s * (FACE + a), [(0, 0, 10.0), (19.0, 0, 9.0)])
        pa = arm_ if pa is None else pa + arm_
    pa = pa + xz(17.0, 21.0, [(-FACE - a + 3, 0, 6), (FACE + a - 3, 0, 6)])
    for s in (1, -1):
        pa = pa + yz(s * HALF, s * (HALF + SIDE_T), [(19.0, 0, 9.5), (YC - 6.0, 0, 9.5)])
    pa = pa + yz(-4.0, 4.0, [(21.0, -9.0, 3.0), (PALM_L - 4, -13.0, 2.0), (PALM_L, -15.0, 1.5), (21.0, -13.0, 3.0)])
    pa = pa - Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80)
    parts.append((t3 * pa, col))
    t4 = t3 * Pos(0, YC, 0) * rotx(q[4])
    fi = None
    for s in (1, -1):
        arm_ = yz(s * FACE, s * (FACE + a), [(0, 0, 10.0), (15.5, 0, 8.0)])
        fi = arm_ if fi is None else fi + arm_
    fi = fi + xz(14.5, 18.0, [(-FACE - a + 3, 0, 5), (FACE + a - 3, 0, 5)])
    fi = fi + yz(-4.0, 4.0, [(17.0, 0.0, 4.0), (FING, -7.0, 1.5)])
    fi = fi - Rot(0, 90, 0) * Cylinder(HORN[0] + 0.6, 80)
    parts.append((t4 * fi, col))
    # the daisy chain: body servo -> roll servo (yaw loop) -> elbow (roll and elbow loops) -> wrist -> claw (wrist loop)
    J0 = socket((0, 0, 0), (0, 0, -1), (1, 0, 0), 1)
    r_in = np.array(tuple((t0 * Pos(*socket(*roll, 1))).position))
    cab = [tube([J0, J0 + (0, 0, -1), (10.0, -9.0, 0.6), (16.0, -10.0, zt[1] - 1.5), (20.0, -10.0, zt[1] - 1.5), r_in])]
    r_out = np.array(tuple((t0 * Pos(*socket(*roll, -1))).position))
    p = [r_out, np.array(tuple((t0 * Pos(4.0, -9.0, ZR - 12.0)).position)),
         np.array(tuple((t1 * Pos(-6.0, 4.0, -12.5)).position)), np.array(tuple((t1 * Pos(-6.0, FACE + 6, -11.0)).position)),
         np.array(tuple((t2 * Pos(-6.0, -12.5, 6.0)).position)), np.array(tuple((t2 * Pos(*socket(*el, -1))).position))]
    cab.append(tube(p))
    e1, w1 = socket(*el, 1), socket(*wr, -1)
    cab.append(tube([np.array(tuple((t2 * Pos(*v)).position)) for v in [e1, (e1[0], 13.0, e1[2] + 2), (w1[0], 19.0, w1[2] - 2), w1]]))
    w2 = np.array(tuple((t2 * Pos(*socket(*wr, 1))).position))
    c1 = np.array(tuple((t3 * Pos(*socket(*claw, -1))).position))
    cab.append(tube([w2, np.array(tuple((t2 * Pos(-6.0, FL + 13.0, 13.0)).position)),
                     np.array(tuple((t3 * Pos(-6.0, 12.0, 11.0)).position)), c1]))
    for c in cab:
        parts.append((c, BLUE))
    return parts


# ---------------------------------------------------------------- render
def mesh_of(solid):
    import trimesh
    from checks.common import fast_triangles
    v, f = fast_triangles(solid, 0.1, 0.4)
    return trimesh.Trimesh(np.asarray(v), np.asarray(f), process=False)


def shots(parts, views, size=(720, 560), distance=None):
    from checks.pictures import _scene, render
    items = [(f"p{k}", mesh_of(s), c, None) for k, (s, c) in enumerate(parts)]
    model = _scene(items)
    return render(model, views=views, size=size, distance=distance)


def robot(style):
    """Both sides: the left limbs at A4's standing pose (arms 8 mm forward), mirrored; the body a rounded slab."""
    import json
    from build123d import mirror
    home = json.loads((REPO / "robots/crab-a4/out/tree.json").read_text())["home"]
    q = lambda pre, n: tuple(home[f"{pre}_J{i}_joint"] for i in range(n))
    parts = [(xy(-12.0, 26.0, [(-59.0, 34.0, 20.0), (57.0, 34.0, 20.0), (-59.0, -34.0, 20.0), (57.0, -34.0, 20.0)]), BODY[:3] + (1,))]
    limbs = [((-4.4, 41.0, -12.0), leg(style, q("LM", 3))), ((-49.0, 34.0, -12.0), leg(style, q("LR", 3))),
             ((47.0, 37.0, -12.0), arm(style, q("LF", 5)))]
    for o, ps in limbs:
        for sol, c in ps:
            w = Pos(*o) * sol
            parts.append((w, c))
            parts.append((mirror(w, about=Plane.XZ), c))
    return parts


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    views_leg = {"leg from the front": (180, -5), "leg, front-left above": (210, -25), "leg from outside": (270, -8)}
    views_arm = {"arm, front-left above": (215, -30), "arm from above": (90, -89.9), "arm from outside": (270, -8)}
    views_bot = {"front-left, above": (215, -22), "from above": (90, -89.9), "from the front": (180, -4)}
    rows = {}
    for style in ("A", "B"):
        rows[style] = (shots(robot(style), views_bot, size=(900, 680), distance=0.40),
                       shots(leg(style), views_leg, size=(760, 600), distance=0.29),
                       shots(arm(style), views_arm, size=(760, 600), distance=0.40))
        print("rendered", style, flush=True)
    names = {"A": "A: plates and U-yokes (servos exposed)", "B": "B: Microduck-style shells (servos enclosed)"}
    for style, (R, L, Aa) in rows.items():
        fig, axs = plt.subplots(3, 3, figsize=(16, 13.5))
        for r, sh in enumerate((R, L, Aa)):
            for ax, (k, img) in zip(axs[r], sh.items()):
                ax.imshow(img); ax.set_title(k, fontsize=10); ax.axis("off")
        fig.suptitle(f"HD-1910 crab, concept {names[style]}\nservos dark grey, printed parts white, daisy chain blue; "
                     "A4's layout and standing pose", fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT / f"sketch_{style}.png", dpi=80)
        plt.close(fig)
        print("wrote", OUT / f"sketch_{style}.png", flush=True)


if __name__ == "__main__":
    main()
