"""Crab HD-1910: the 22-joint crab on Feetech HD-1910-C001 servos, with the shared electronics set (parts/ELECTRONICS.md).

The Mini's joint layout and names (4 legs x 3 joints, 2 claw arms x 5), A4's body layout (the HD-1910 has the XL330's
outline), the Mini's limbs: every joint past the body is a two-sided yoke over a servo's horn and rear disc, and two
servos that follow each other ride end to end in one rounded shell (thigh, forearm). Microduck's look: a few smooth
shells over the servos, the servo cases as the structure, cables inside the shells.

Draft 1 (2026-10-16) is for fit, mass and torque: every servo, board, cable plug and printed part at its real size and
mass, the joints, the standing pose, the MJCF and a stance test. Screws are counted and lumped; edge rounding,
screw holes and the checklist come once the layout is agreed.

Frame: x forward, y left, z up, origin at the body centre. Units: mm, g.
Run (from the repository root): .venv/bin/python robots/crab-hd1910-hang/cad/crab_hd1910.py  -> robots/crab-hd1910-hang/out/
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from build123d import (Axis, Box, CenterOf, Circle, Color, Compound, Cone, Cylinder, Kind, Location, Plane, Pos, RectangleRounded,
                       Polygon, Rot, SlotCenterToCenter, Sphere, export_gltf, export_step, extrude, loft, make_hull, mirror, offset)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import hardware as hw  # noqa: E402
import cadcache  # noqa: E402                    (OpenCascade's answers kept by the shape: mass properties, tags)

T0 = time.time()
OUT = ROOT / "out"
for sub in ("step", "glb", "mjcf", "mesh", "pictures"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)


def log(what):
    print(f"[{time.time() - T0:5.0f} s] {what}", flush=True)


# ============================================================== parameters
ARM_BEARINGS = (os.environ.get("CRAB_HIP", "hang") == "hang" and os.environ.get("CRAB_ARM_BEARINGS", "1") == "1")
# (6703 bearings at the arm's yaw and roll, the user 2026-10-23: each on a printed boss past its horn, as the legs')
HANG = os.environ.get("CRAB_HIP", "hang") == "hang"   # the legs' yaw servos hang in their coxas, their horns bolted
# under the body (this folder's design, the user 2026-10-20); "body": in the body as in robots/crab-hd1910
P = dict(
    # Feetech HD-1910-C001, from the maker's drawing (datasheet A/0, 2026-09-07; no STEP exists): case 34 x 20 x 23
    # (23 along the axis), the axis 9.5 from the near end; the horn and the rear disc dia 16, each 3 mm proud of the
    # case (29 over both), 8 x M2 on dia 12; dia 1.6 holes on 30 x 16 in both large faces; two 2.0 mm sockets
    S_NEAR=9.5, S_FAR=24.5, S_HW=10.0, S_T=23.0, DISC_H=3.0, DISC_R=8.0, S_MASS=21.0,
    WALL=3.0,                      # yoke arm on a horn or a disc
    SIDE=2.0,                      # a shell's side plate on a case face, round the horn (inside the horn's 3 mm)
    BAND=1.8,                      # a shell's band round the cases' narrow sides
    GAP=0.2,                       # clearance between parts that move against each other
    BAY=8.0,                       # a shell's cable bay over the sockets: a plug (6 mm) and its cable's bend
    # body: A4's hip and shoulder axes (the HD-1910 has the XL330's outline); the six body servos stand horn-down
    J0_Z=-12.0,
    LM=(float(os.environ.get("CRAB_LM_X", 10.0 if HANG else -4.4)), 48.0 if HANG else 41.0),   # (hanging: out and
    # forward, nearer the shell's edge and its middle, the user 2026-10-21)
    LR=(float(os.environ.get("CRAB_LR_X", -53.0)), 29.0 if HANG else 39.0),   # hanging: the rear hip-lift axes where they
    # stood, the middle ones 7 mm further out (1.2 x as far out as the rear ones); LR 9 mm
    # further back than A4: the middle and rear legs' yaws need the room (2026-10-17)
    LF=((62.0 if os.environ.get("CRAB_ARM_YAW", "front") == "front" else 47.0), 41.0),   # the arm's yaw axis (ARM_YAW below),
    # as far out as the middle legs' (37, A4's, until 2026-10-19)
    # legs: J0 -> J1 out and down; J1 -> J2 the thigh (two cases end to end need 49); J2 -> the foot pad's base
    COXA_L=55.0 if HANG else 30.0,     # (hanging: 55; the user 2026-10-21: the thigh
    # further out, so its plates clear the shell as it turns)
 COXA_D=14.5 if HANG else 16.5, THIGH_L=50.0, CALF_BAR=48.0, CALF_L=92.0,
    # (hanging: J1 40 out from the yaw axis, at the yaw case's mid-height: its horn's face to the case's middle)
    # arms: J0 -> J1 (roll) down and out; upper arm; forearm (two cases end to end); palm: wrist bar, claw axis
    SH_DROP=float(os.environ.get("CRAB_SH_DROP", 21.5)), SH_OUT=14.0, UPPER_L=26.0, FORE_L=50.0, PALM_BAR=16.5, J4_Y=35.0,
    # SH_DROP: the roll axis under the yaw horn; 27 let the upper arm's drum lid and elbow yoke (21-24 mm from the roll axis)
    # roll under the body and the shoulder plate (measured 2026-10-19; the plugs sit within the case's height)
        # SH_DROP: the roll axis under the yaw horn. The upper arm rolls round it: only its 14 mm hub (the drum's lid) turns
    # under the body's front edge, its yoke starting 7 mm out (UA_ROOT), ahead of the body with the arm forward; 21.5
    # leaves its rolled yoke 1.4 mm under the shell at the roll's end (20: 0.07, measured) and the cable from the yaw's
    # slot room over the case (27 before 2026-10-19, when
    # the yoke and a 20 mm drum rolled under the body). UPPER_L 26: the forearm's near end swings clear of the yoke's
    # cross bar
    PALM_L=106.0, FINGER_L=71.0,   # jaw tips: from the wrist axis, from the claw axis (the claw axis 35 past the wrist)
    PLATE_T=2.0,
    SHELL_T=1.2, SHELL_TOP=30.0,   # body shell: wall, dome height above the top plate (room for a Pi 3 A+ stack)
    EYE_PITCH=31.0, EYE_D=18.0, EYE_T=2.8,       # Waveshare 0.71in DualEye: 18 mm screens 31 apart (thickness: estimate)
    FACE_TILT=20.0, FACE_FOOT=4.0,               # the face leans back 20 deg, from 4 mm above the rim
    EYE_V=31.0, LENS_V=16.0, MIC_U=24.0, MIC_V=13.0,   # (the eyes and the mics 3 mm lower since 2026-10-23, the user:
    # the bevelled face, its top edge bevelled 4 mm, which the eyes 2.5 mm under it did not leave room for, and the eye
    # module then met the mics; the camera 3 mm lower ran into the face bracket's foot, and lies inside the new window)
    FACE_BEVEL=4.0, FACE_ROLL=9.0,               # the face's flat meets the dome in a 4 mm bevel over its top half and
    # a 9 mm round over its bottom half, the bevel fading out across the middle of the sides (the user, 2026-10-23: the
    # bevel all round was a little much; the top as option C, the bottom as option B, whose round was 10: at 10 it
    # touches 3.99 mm back at the top, where the bevel's 4 then left sliver faces beside it)
    CAM_LENS=8.07,                 # lens tip to the camera board's front, from Raspberry Pi's model
    SPK_X=-48.0, SPK_T=3.9,        # 20 mm speaker under the dome, at the back
    PI=os.environ.get("CRAB_PI", "3A+"),          # computer the body is drawn round: "3A+" or "Zero"
    # how a servo pair (thigh, forearm) and a lone limb servo (shoulder roll, claw) are held (analysis/holders.py):
    # A full shell; B two face plates, the cases bare (Microduck's rigidity plate); C B plus a cover over the top plugs
    HOLDER=os.environ.get("CRAB_HOLDER", "F"),     # F: the plates, the cables on the rear face under a cover plate
    # the arms' yaw servos: "front" turns them round (the user, 2026-10-19) so the horn is at the front end of the case, 15 mm
    # further forward than "back" (the Mini's way) in the same footprint: the shoulder and elbow come out ahead of the body
    ARM_YAW=os.environ.get("CRAB_ARM_YAW", "front"),
)
S_NEAR, S_FAR, S_HW, S_T, DH, DR = P["S_NEAR"], P["S_FAR"], P["S_HW"], P["S_T"], P["DISC_H"], P["DISC_R"]
SPAN = S_T + 2 * DH                                # 29: horn face to rear disc face
W, SIDE, BAND, G = P["WALL"], P["SIDE"], P["BAND"], P["GAP"]
# The servo's sockets face out of its rear face (Feetech's drawing), so a yoke's rear arm stands SPACER off the rear
# disc on a printed boss: the plugs, and the cable that crosses the joint round the boss, sit in that gap, in the
# arm's shadow.
SPACER, BOSS_R = 6.0, 8.0          # the boss: 0.9 mm of wall outside the disc screws' holes (dia 2.2 on dia 12)
HORN_RING = 2.0                    # a yoke's horn arm stands this far off the horn on a printed ring: the front plates'
                                   # screw heads (1.55 mm, on the plate 1 mm under the horn's face) pass under the arm, and
                                   # an M2 x 8 through arm and ring ends at the horn's back face
XA = (G + HORN_RING, G + HORN_RING + W)            # yoke arm on the horn (joint axis +x, horn face at x = 0)
XB = (-SPAN - SPACER - G - W, -SPAN - SPACER - G)  # yoke arm off the rear disc, on its boss
XM = (XA[1] + XB[0]) / 2                           # a limb's mid-plane
XOFF = -(XA[1] + XB[0]) / 2                        # x of a horn face that centres the limb on its parent joint
# the legs' yokes (2026-10-22, the user): the thigh's front plate keeps only its middle 4 screws, so nothing stands under
# the coxa's and the calf's horn-side arms and each sits straight on its horn, no ring; 3.2 mm thick there, so a
# standard M2 x 6 reaches 2.6 mm into the horn
HORN_ARM_W = 3.2
XA_LEG = (G, G + HORN_ARM_W) if HANG else XA
XOFF_LEG = -(XA_LEG[1] + XB[0]) / 2                # the thigh's horn face on the coxa's, the limb centred
XM_LEG = -XOFF_LEG                                 # the calf's mid-plane
CASE_X = (-SPAN + DH, -DH)                         # the case between its two large faces, along the axis
SHELL_X = (CASE_X[0] - SIDE, CASE_X[1] + SIDE)     # a shell's side plates sit on the case faces
HW_ = S_HW + G + BAND                              # half height of a shell round a case (narrow sides + band)
POD = 11.8                                         # round end of a yoke arm round a disc: over the screw circle and the cable's loop
DISC_SCREW_R = 6.0
CASE_HOLES = [(7.5, 8.0), (7.5, -8.0), (-22.5, 8.0), (-22.5, -8.0)]   # servo frame: dia 1.6 on 30 x 16
# HD-1910 at 7.4 V (the pack's nominal; it runs from 8.4 V full to the 6.6 V cut-off): 1.47 N m stall, 0.36 rated,
# 113 rpm. The torque budget uses the 6 V rating, 0.29 N m, so it holds down to a tired pack.
STALL_NM, RATED_NM, RATED_6V_NM = 15 * 0.0980665, 3.7 * 0.0980665, 3.0 * 0.0980665
NOLOAD_RAD_S = 113 * 2 * math.pi / 60

PLA = 1.24e-3                      # PLA Basic, g/mm3 (Bambu's TDS)
THIN, BEAM = 0.95, 0.60            # effective density: thin walls print solid; thick blocks at 30 % infill (estimate)
FOOT_FRICTION = 0.8                # a TPU 90A toe on a hard floor: an estimate (vendor figures 0.7-0.9 on hardwood; to
                                   # replace with a pull test on the real floor)
TPU = 1.22e-3                      # TPU 90A, g/mm3 (an estimate for Bambu's; printed solid at the toe's sizes)
TOE_REACH = 5.1                    # the toe's tip past the calf's length (where the Bumpon's dome reached)
# print colours (the user, 2026-10-21: variant 4 of analysis/colour_variants.py, red and black): Bambu PLA Basic Red for
# the shell, the brackets, the claws and the rear covers, Black for the limbs' side plates and the body plates; the TPU
# parts black (Bambu TPU 90A). Swatches approximate. (Until then an off-white shell and side plates, red-orange limbs.)
RED, BLACK = Color(0.76, 0.18, 0.12), Color(0.10, 0.10, 0.11)
C = {                              # the servos' horns and discs dark metal grey, unlike either printed colour
    "servo": Color(0.13, 0.13, 0.14), "horn": Color(0.42, 0.44, 0.47), "shell": RED, "side": BLACK,
    "joint": RED, "plate": BLACK, "visor": Color(0.07, 0.08, 0.10),
    "eye": Color(0.30, 0.90, 1.00), "pcb": Color(0.10, 0.48, 0.26), "cell": Color(0.22, 0.38, 0.82),
    "foot": Color(0.14, 0.14, 0.15), "plug": Color(0.92, 0.90, 0.84), "cable": Color(0.85, 0.62, 0.12),
    "misc": Color(0.55, 0.30, 0.25), "perf": Color(0.82, 0.72, 0.50), "fuse": Color(0.9, 0.2, 0.2),
    "wire": Color(0.10, 0.10, 0.10),
}


# ============================================================== helpers
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


TE_PLUG = hw.vendor_model("drawn/te-179228-3.step")       # 8.0 x 4.6 x 6.6, mating face z = 0
TE_HEADER = hw.vendor_model("drawn/te-292253-3.step")     # pins along -y at z -2.0, base at -1.7


def frame_loc(origin, x_dir, z_dir):
    return Location(Plane(origin=tuple(map(float, origin)), x_dir=tuple(map(float, x_dir)),
                          z_dir=tuple(map(float, z_dir))))


def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))


def cyl_x(x0, x1, y, z, r):
    return Pos((x0 + x1) / 2, y, z) * Rot(0, 90, 0) * Cylinder(r, abs(x1 - x0))


def cyl_y(y0, y1, x, z, r):
    return Pos(x, (y0 + y1) / 2, z) * Rot(90, 0, 0) * Cylinder(r, abs(y1 - y0))


def cyl_z(z0, z1, x, y, r):
    return Pos(x, y, (z0 + z1) / 2) * Cylinder(r, abs(z1 - z0))


def _hull(circles):
    """The convex hull of circles (u, v, r). A circle that adds under 0.4 mm of arc to the outline is left out when
    the outline without it misses it by under 0.03 mm (so short an arc's faces are too small to print or round). Each
    circle's seam is turned toward the middle, off the outline (a seam at a tangent point leaves a sliver)."""
    from scipy.spatial import ConvexHull
    circles = list(circles)
    a_ = np.radians(np.arange(0.0, 360.0, 0.25))
    ring = lambda c_: np.c_[c_[0] + c_[2] * np.cos(a_), c_[1] + c_[2] * np.sin(a_)]
    while len(circles) > 1:
        pts = np.concatenate([ring(c_) for c_ in circles])
        on = np.zeros(len(pts), bool)
        on[ConvexHull(pts).vertices] = True
        arcs = [on[k * len(a_):(k + 1) * len(a_)].sum() * np.radians(0.25) * c_[2] for k, c_ in enumerate(circles)]
        dropped = False
        for k in np.argsort(arcs):
            if arcs[k] >= 0.4:
                break
            rest = [c_ for j, c_ in enumerate(circles) if j != k]
            if len(rest) > 1:
                eq = ConvexHull(np.concatenate([ring(c_) for c_ in rest])).equations
                out = float((ring(circles[k]) @ eq[:, :2].T + eq[:, 2]).max())    # how far it lies outside
            else:
                out = 1.0
            if out < 0.03:
                del circles[k]
                dropped = True
                break
        if not dropped:
            break
    if len(circles) == 1:
        return Pos(circles[0][0], circles[0][1]) * Circle(circles[0][2])
    sk = None
    cu, cv = np.mean([c_[0] for c_ in circles]), np.mean([c_[1] for c_ in circles])
    for (u, v, r) in circles:
        ang = math.degrees(math.atan2(cv - v, cu - u)) if math.hypot(cu - u, cv - v) > 1e-6 else 180.0
        c = Pos(u, v) * Rot(0, 0, ang) * Circle(r)
        sk = c if sk is None else sk + c
    return make_hull(sk.edges())


def slot_x(x0, x1, ya, yb, z, r):
    """A slot from x0 to x1: two circles of radius r at (ya, z) and (yb, z) and the band between them, as one outline
    (a box tangent to two cylinders leaves slivers)."""
    return (Location(Plane(origin=(min(x0, x1), (ya + yb) / 2, z), x_dir=(0, 1, 0), z_dir=(1, 0, 0)))
            * extrude(SlotCenterToCenter(abs(yb - ya), 2 * r), abs(x1 - x0)))


def yz_plate(xr, circles):
    """Plate between x = xr[0] and xr[1]; its outline is the convex hull of circles (y, z, r)."""
    return (Location(Plane(origin=(min(xr), 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)))
            * extrude(_hull(circles), abs(xr[1] - xr[0])))


def xy_plate(zr, circles):
    """Plate between z = zr[0] and zr[1]; its outline is the convex hull of circles (x, y, r)."""
    return Pos(0, 0, min(zr)) * extrude(_hull(circles), abs(zr[1] - zr[0]))


def xz_plate(yr, circles):
    """Plate between y = yr[0] and yr[1]; its outline is the convex hull of circles (x, z, r)."""
    return (Location(Plane(origin=(0, max(yr), 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)))
            * extrude(_hull([(u, v, r) for (u, v, r) in circles]), abs(yr[1] - yr[0])))


def blade(sections, xc=None):
    """Smooth tapered limb: a loft through rounded rectangles (y, z centre, width along x, height, corner radius). A
    run of identical sections at the start is a straight prism, the loft starting at its end: lofted through a repeated
    section, the spline faces folded where the run ended, and their mesh did not close (the calf blade's STL, 30 open
    edges at its start, 2026-10-27)."""
    xc = XM if xc is None else xc
    sec = lambda y, zc, w, h, r: Plane(origin=(xc, y, zc), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * RectangleRounded(w, h, r)  # noqa: E731
    k = 0
    while k + 1 < len(sections) and sections[k + 1][1:] == sections[0][1:]:
        k += 1
    if k == 0:
        return loft([sec(*s_) for s_ in sections])
    y0, y1 = sections[0][0], sections[k][0]
    prism = extrude(sec(*sections[0]), amount=y1 - y0, dir=(0, 1, 0))
    return prism if k == len(sections) - 1 else prism + loft([sec(*s_) for s_ in sections[k:]])


def trapezoid_loft(stations, xc=None):
    """A loft through trapezoids across y: stations (y, z at one side, z at the other, width there, width here) (a
    dovetail's sections)."""
    xc = XM if xc is None else xc
    secs = []
    for (y, z0, z1, w0, w1) in stations:            # the plane's own second axis is -z: the points carry -z
        pts = [(-w0 / 2, -z0), (w0 / 2, -z0), (w1 / 2, -z1), (-w1 / 2, -z1)]
        secs.append(Plane(origin=(xc, y, 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * Polygon(*pts, align=None))
    return loft(secs)


# The claw's jaws (2026-10-19, the pincer shape the user chose): two slender jaws that bow apart into an
# open window and meet at their tips. Each carries a TPU 90A grip strip in a T-slot channel along its inner face
# (closed at the jaw's root, open at its end) and ends in a barbed stub; a TPU cap pushed onto the stub, as the legs'
# toes are, closes the channel: its back face stops the strip. The fixed jaw's cap is the claw's walking toe.
CLAW_TIP = 71.0                    # both tips this far past the claw axis (88 until 2026-10-19, when the
                                   # user found the arms too long: wrist to tip 110, the Mini's share of its body length)
STRIP_T = 2.2                      # the grip strip's thickness over the jaw's face
TSLOT = (3.6, 1.0, 6.0, 1.5, 0.15) # the channel, a T-slot: its neck's width and depth at the face, the slot's width and
                                   # depth under it, the tongue's clearance a side (a sliding fit in TPU 90A: an estimate,
                                   # to be set with a test print). Square lips 1 mm thick (a dovetail's sharp lip printed
                                   # and measured as a knife edge)
CAP_WALL, CAP_GRIP = 1.2, 0.4      # the cap stands 1.2 proud of the jaw; its bore grips the stub 0.4 a side under the jaw's
CAP_L = 12.0                       # the stub's length (the cap's socket)


def _at(secs, y):
    """A jaw's section (z centre, width, height, corner radius) at y, between its stations."""
    ys = [s_[0] for s_ in secs]
    return tuple(float(np.interp(y, ys, [s_[k] for s_ in secs])) for k in range(1, 5))


def claw_jaw(secs, inner, y0, face, xc=None, sole=(CAP_WALL, CAP_WALL)):
    """A jaw lofted through secs [(y, z centre, width, height, corner radius)] ending at its tip, whose grip face (inner
    +1: on top) is the plane through the line face = ((y, z), (y, z)) from y0 on (the loft's inner side stands past it),
    carrying the strip's T-slot. Flat, the channel and the strip are straight extrusions (a curved face left slivers
    wherever two lofts met). sole: the cap's thickness under the jaw's outer face at its back and at the tip (the fixed
    jaw's cap is the claw's walking toe). Returns {jaw, stub, strip, cap, channel}."""
    import math as _m
    from build123d import Align, Box
    xc = XM if xc is None else xc
    tip = secs[-1][0]
    ys = tip - CAP_L                                # where the stub starts: the cap's back face
    (ya, za), (yb, zb) = face
    L_ = _m.hypot(yb - ya, zb - za)
    ty, tz = (yb - ya) / L_, (zb - za) / L_       # the face's direction, in y and z
    fz = lambda y: za + (zb - za) * (y - ya) / (yb - ya)
    out = (inner * -tz, inner * ty)                # its normal, out of the jaw (y, z)
    # the jaw: the loft, cut flat along the face from y0 on (a shoulder at y0 stops the strip), short of the stub
    half = (Plane(origin=(xc, ya, za), x_dir=(1, 0, 0), z_dir=(0, out[0], out[1]))
            * Box(400, 400, 60, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    body = (blade(secs, xc) - (half & box(-200, 200, y0, 400, -200, 200))) & box(-200, 200, -200, ys, -200, 200)

    def eff(y):                                     # the jaw's section past y0: its outer side and the flat face
        zc_, w_, h_, r_ = _at(secs, y)
        z_out, z_in = zc_ - inner * h_ / 2, fz(y)
        hh = abs(z_in - z_out)
        return (z_out + z_in) / 2, w_, hh, min(r_, hh / 2 - 0.1, w_ / 2 - 0.1), z_out, z_in
    g = CAP_GRIP

    A_ = (lambda zc_, w_, h_, r_, *_r: (zc_, w_ - 2 * g, h_ - 2 * g, max(r_ - g, 0.8)))(*eff(ys - 0.5))
    B_ = (lambda zc_, w_, h_, r_, *_r: (zc_, w_ - 2 * g - 0.4, h_ - 2 * g - 0.4, max(r_ - g - 0.2, 0.8)))(*eff(tip - 1.0))

    def stub_sec(y, grow=0.0):                     # the stub's own (straight) loft between its ends, grown by `grow`
        t_ = (y - (ys - 0.5)) / ((tip - 1.0) - (ys - 0.5))
        zc_, w_, h_, r_ = (a_ + (b_ - a_) * t_ for a_, b_ in zip(A_, B_))
        return (y, zc_, w_ + grow, h_ + grow, max(r_ + grow / 2, 0.6))
    stub = (blade([stub_sec(ys - 0.5), stub_sec(tip - 1.0)], xc)
            + blade([stub_sec(ys + 4.2, -1.0), stub_sec(ys + 5.4, 0.6), stub_sec(ys + 8.2, -1.0)], xc))  # the barb
    # (the barb drawn as the stub's own sections grown: from the jaw's sections, it grazed the stub and left slivers)
    # the channel and the strip in the face's own frame: local x across, local y into the jaw, local z along the face
    d = 1.0 if inner > 0 else -1.0                 # (local y is (0, tz, -ty): into the fixed jaw, out of the finger)
    nw, nd, sw, sd, clr = TSLOT
    lz = lambda y: (y - ya) / ty                   # a point's distance along the face from (ya, za)

    def frame(y):
        return Plane(origin=(xc, y, fz(y)), x_dir=(1, 0, 0), z_dir=(0, ty, tz))

    def prism(y_from, y_to, pts):                  # (the direction given: a profile flipped for the finger turns over)
        return extrude(frame(y_from) * Polygon(*[(u, d * v) for u, v in pts], align=None), lz(y_to) - lz(y_from),
                       dir=(0, ty, tz))
    c0, c1 = y0 + 0.5, ys + 1.0
    channel = (prism(c0, c1, [(-nw / 2, -0.6), (nw / 2, -0.6), (nw / 2, nd + 0.1), (-nw / 2, nd + 0.1)])
               + prism(c0, c1, [(-sw / 2, nd), (sw / 2, nd), (sw / 2, nd + sd), (-sw / 2, nd + sd)]))
    jaw = (body - channel + stub).clean()
    s0, s1 = c0 + 0.3, ys - 1.0                    # (the stub starts 0.5 before the cap's back face)
    w0, w1 = max(_at(secs, s0)[1] - 6.0, 8.0), max(_at(secs, s1)[1] - 3.0, 8.0)
    # (0.1 mm off the face: drawn on it, the rounding's rebuilt face crossed it by a hair; the TPU rests on it)
    slab = loft([frame(y) * Polygon(*[(u, d * v) for u, v in ((-w / 2, -STRIP_T), (w / 2, -STRIP_T), (w / 2, -0.1),
                                                                    (-w / 2, -0.1))], align=None)
                 for y, w in ((s0, w0), (s1, w1))])
    tongue = (prism(s0, s1, [(-nw / 2 + clr, -0.1), (nw / 2 - clr, -0.1), (nw / 2 - clr, nd + clr + 0.3),
                             (-nw / 2 + clr, nd + clr + 0.3)])
              + prism(s0, s1, [(-sw / 2 + clr, nd + clr), (sw / 2 - clr, nd + clr), (sw / 2 - clr, nd + sd - clr),
                               (-sw / 2 + clr, nd + sd - clr)]))
    strip = slab + tongue
    for y in np.arange(s0 + 3.5, s1 - 2.0, 3.5):   # grooves across its face, 0.7 deep
        strip = strip - prism(y - 0.55, y + 0.55, [(-20, -STRIP_T - 1), (20, -STRIP_T - 1), (20, -STRIP_T + 0.7),
                                                   (-20, -STRIP_T + 0.7)])
    # the cap: 1.2 proud of the jaw, its inner side over the strip's end, a round end
    def cap_sec(y, extra_end=0.0):
        zc_, w_, h_, r_, z_out, z_in = eff(min(y, tip))
        top = z_in + inner * (STRIP_T + 0.3)
        bot = z_out - inner * float(np.interp(y, [ys, tip], sole))
        hh, ww = abs(top - bot) - extra_end, w_ + 2 * CAP_WALL - extra_end
        return (y, (top + bot) / 2, ww, hh, min(r_ + CAP_WALL, hh / 2 - 0.05, ww / 2 - 0.05))
    cap = blade([cap_sec(ys), cap_sec(tip - 3.0), cap_sec(tip + 1.6, 1.6)], xc)
    cap = cap.fillet(2.0, [e for e in cap.edges() if abs(e.center().Y - (tip + 1.6)) < 1e-3])    # its round end
    cap = cap - stub - body
    return {"jaw": jaw, "stub": stub, "strip": strip, "cap": cap, "channel": channel}


# servo parts in the servo's own frame: shaft along +z, horn's outer face at z = 0, the case below it, the case's far end
# toward -x. The two sockets (Feetech's drawing, rear view): pockets at the rear face's two long edges, 4.8 to 13.1 mm
# from the axis toward the far end and 5.4 mm in from the edge, the header's mouth 2.5 mm inside the rear face; the
# plug goes in along the shaft from the rear face, its three pins in a row along the case's length.
REAR = -DH - S_T                                   # the rear face (z = -26)
POCKET = (-13.1, -4.8, S_HW - 5.4)                 # x span; the pocket's inner edge from the centre line
SOCK_X, SOCK_Y = -9.2, 8.2                         # a plug's centre: its inner edge clears the rear disc (dia 16)
SOCK_END = abs(SOCK_X) - 8.0 / 2                   # a plug's end nearest its servo's shaft (5.2 mm from the axis)
SOCK_Z = REAR + 2.5                                # the header's mouth
SOCKET_X, SOCKET_Z = SOCK_X, SOCK_Z                # (older names)


def _case():
    c = box(-S_FAR, S_NEAR, -S_HW, S_HW, REAR, -DH)
    for s in (1, -1):
        c = c - box(POCKET[0], POCKET[1], s * POCKET[2], s * (S_HW + 0.1), REAR - 0.1, REAR + 7.7)
    for (hx, hy) in CASE_HOLES:                    # dia 1.6 corner holes on both large faces (Feetech's drawing)
        c = c - cyl_z(-DH - CASE_HOLE_DEPTH, -DH + 0.1, hx, hy, 0.8) - cyl_z(REAR - 0.1, REAR + CASE_HOLE_DEPTH, hx, hy, 0.8)
    return c


CASE_HOLE_DEPTH = 6.0              # how deep an M2 goes into a corner hole: my assumption, to measure on a servo
HORN_HOLES = [22.5 + 45 * k for k in range(8)]     # 8 x M2 on dia 12, tapped (the drawing's "8-M2")


def _eight(z0, z1):
    out = None
    for a in HORN_HOLES:
        h = cyl_z(z0, z1, DISC_SCREW_R * math.cos(math.radians(a)), DISC_SCREW_R * math.sin(math.radians(a)), 0.8)
        out = h if out is None else out + h
    return out


def _sockets():
    """The two headers in their pockets (the plug's mouth faces the rear face)."""
    out = None
    for s in (1, -1):
        b = box(POCKET[0] + 0.4, POCKET[1] - 0.4, s * (POCKET[2] + 0.4), s * (S_HW - 0.4), SOCK_Z, REAR + 7.7)
        out = b if out is None else out + b
    return out


def _horn():
    """The horn turns 0.2 mm clear of the case face (the drawing's 3 mm, horn and gap together)."""
    return cyl_z(-DH + G, 0, 0, 0, DR) - cyl_z(-DH - 0.1, 0.1, 0, 0, 1.3) - _eight(-DH, 0.1)


def _disc():
    return cyl_z(-SPAN, -SPAN + DH - G, 0, 0, DR) - cyl_z(-SPAN - 0.1, -SPAN + DH + 0.1, 0, 0, 2.8) - _eight(-SPAN - 0.1, -SPAN + DH)


def sloc(face, out_dir, long_dir):
    """Servo whose horn face is at `face`, shaft along out_dir, case extending along long_dir from the shaft."""
    return frame_loc(face, -unit(long_dir), unit(out_dir))


def socket_point(face, out_dir, long_dir, side, lift=0.0):
    """A socket's mouth (side +1 / -1 along the servo's y), in the frame `face` is given in; `lift` mm out of it, along
    the plug (toward the rear face and past it)."""
    loc = sloc(face, out_dir, long_dir)
    p = (loc * Pos(SOCK_X, side * SOCK_Y, SOCK_Z - lift)).position
    return np.array([p.X, p.Y, p.Z])


@dataclass
class Item:
    name: str
    solid: object
    color: Color
    mass_g: float
    geo: str = "design"            # design | datasheet | drawing | placeholder
    msrc: str = "CAD volume"       # CAD volume | datasheet | estimate
    printable: bool = False
    bom: str = ""
    notes: str = ""


@dataclass
class Link:
    name: str
    parent: str | None
    joint: str | None = None
    origin: tuple = (0, 0, 0)      # joint origin in the parent link frame (mm)
    axis: tuple = (0, 0, 1)
    limit: tuple = (0.0, 0.0)      # rad
    items: list = field(default_factory=list)

    def add(self, name, solid, color, *, mass=None, density=PLA * THIN, geo="design", msrc=None,
            printable=False, bom="", notes=""):
        if printable:
            try:
                cleaned = solid.clean()
                v0, v1 = cadcache.volume(solid), cadcache.volume(cleaned)       # (kept by the shape: cadcache.py)
                if cleaned.is_valid and abs(v1 - v0) < 1e-3 * max(v0, 1.0):
                    solid = cleaned
            except Exception:
                pass
        if mass is None:
            mass = cadcache.volume(solid) * density
            msrc = msrc or "CAD volume"
        solid.color = color
        solid.label = name
        self.items.append(Item(name, solid, color, float(mass), geo, msrc or "datasheet", printable, bom, notes))
        if printable and len(solid.solids()) > 1:
            print(f"WARNING: {self.name}/{name} is {len(solid.solids())} separate solids "
                  f"({[round(x.volume) for x in solid.solids()]} mm3)", flush=True)
        if printable and not self.name.startswith("R"):     # the cuts made in this link that reach this part
            bb = solid.bounding_box()
            for ln, tool, why in PENDING_CUTS:
                if ln == self.name:
                    tb = tool.bounding_box()
                    if (tb.min.X <= bb.max.X and tb.max.X >= bb.min.X and tb.min.Y <= bb.max.Y and tb.max.Y >= bb.min.Y
                            and tb.min.Z <= bb.max.Z and tb.max.Z >= bb.min.Z):
                        hw.BORES.append(hw.Bore(f"{self.name}/{name}", tool, why))
            for ln, pt, why in PENDING_AXES:
                if ln == self.name and all(getattr(bb.min, a_) - 30 <= pt[i] <= getattr(bb.max, a_) + 30 for i, a_ in enumerate("XYZ")):
                    hw.reason(f"{self.name}/{name}", pt, why)


links: dict[str, Link] = {}


def link(name, parent=None, joint=None, origin=(0, 0, 0), axis=(0, 0, 1), limit=(0, 0)):
    links[name] = Link(name, parent, joint, tuple(map(float, origin)), tuple(map(float, axis)), limit)
    return links[name]


SERVO_NOTE = "Feetech HD-1910-C001: 4-8.4 V, 15 kg.cm stall and 3.7 rated at 7.4 V, 21 g; drawn from the maker's drawing"
M_HORN, M_DISC = 1.0, 0.8          # my split of the 21 g between the case and its two discs


def add_case(lk, name, face, out_dir, long_dir, disc=False):
    """The servo case rides in this link; its horn and disc are bolted to the neighbouring link (or stay here)."""
    loc = sloc(face, out_dir, long_dir)
    lk.add(name, loc * (_case() + _sockets()), C["servo"], mass=P["S_MASS"] - M_HORN - M_DISC, geo="drawing",
           msrc="datasheet", bom="servo", notes=SERVO_NOTE)
    if disc:
        lk.add(name + "_disc", loc * _disc(), C["horn"], mass=M_DISC, geo="drawing", msrc="estimate",
               notes="Rear disc of the servo, unused on this joint")


def add_discs(lk, joint, face, out_dir, long_dir=(0, 1, 0), disc=True, rot=0.0):
    """rot: the horn and disc turned this far (deg) about the shaft, as fitted on the spline (disc_holes' rot)."""
    loc = sloc(face, out_dir, long_dir) * Rot(0, 0, rot)
    lk.add(f"{joint}_horn", loc * _horn(), C["horn"], mass=M_HORN, geo="drawing", msrc="estimate",
           notes="Servo horn (ships on the servo): dia 16, 8 x M2 on dia 12, 25T spline, M2.5 x 6 centre screw")
    if disc:
        lk.add(f"{joint}_disc", loc * _disc(), C["horn"], mass=M_DISC, geo="drawing", msrc="estimate",
               notes="Rear disc (ships on the servo, an idler): dia 16, 8 x M2 on dia 12")


HORN_N, DISC_N = 4, 2              # M2 screws into a horn (it carries the torque) and into a rear disc (it locates)
SCREWS: dict[str, int] = {}        # per link, counted as the parts are cut (a cross-check of the screws placed)
CUR = ["base_link"]
PENDING_CUTS: list = []            # (link, tool, reason): a cut on purpose, recorded against the parts it reaches
PENDING_AXES: list = []            # (link, point, reason): a hole's axis (the check matches a coaxial hole of any extent)


def count_screws(n):
    SCREWS[CUR[0]] = SCREWS.get(CUR[0], 0) + n


def cut(solid, tool, why):
    """solid - tool, the tool recorded with its reason (check 7) against the printed part it ends up in."""
    PENDING_CUTS.append((CUR[0], tool, why))
    return solid - tool


BED_CHAMFER = 0.8                  # mm, 45 deg: the outline of the face a part prints standing on


def bed_chamfer(solid, n, c=BED_CHAMFER, name=""):
    """The outline of the face a part prints standing on, chamfered at 45 deg (the user, 2026-10-23: left sharp it did
    not fit the rounded rest; the rounding leaves a bed face's outline sharp, as a round there prints as an overhang,
    and a chamfer prints and takes the first layer's spread). The bed face: the plane faces with outward normal n (an
    axis) at the part's extreme along n, their outer outline as one; holes' rims stay as they are. Made as a cut, as
    OpenCascade's chamfer would not take these outlines: within c of the bed, what lies outside a 45 deg taper from the
    outline offset c inward (at the bed) to the outline itself (c in). Tried at c, then smaller (an outline's short
    edges stop the inward offset); left out if none works (logged)."""
    from build123d import Face, GeomType, Kind, Vector, offset
    n = np.asarray(n, float)
    bb = solid.bounding_box()
    lim = float(np.dot([bb.max.X, bb.max.Y, bb.max.Z], np.clip(n, 0, 1)) + np.dot([bb.min.X, bb.min.Y, bb.min.Z], np.clip(n, -1, 0)))
    bed = [f for f in solid.faces() if f.geom_type == GeomType.PLANE and float(np.dot(tuple(f.normal_at()), n)) > 0.999
           and abs(float(np.dot(tuple(f.center()), n)) - lim) < 1e-4]
    outline = None
    for f in bed:
        outline = Face(f.outer_wire()) if outline is None else outline.fuse(Face(f.outer_wire()))
    outline = Face(max(outline.faces(), key=lambda f: f.area).outer_wire())   # (the bed faces' outlines as one)
    d = Vector(*(-n))
    for c_ in (c, 0.6, 0.5, 0.4):
        if c_ > c:
            continue
        try:
            keep = extrude(offset(outline, -c_, kind=Kind.ARC).faces()[0], amount=c_, dir=d, taper=-45)
            band = extrude(offset(outline, 5.0).faces()[0], amount=c_, dir=d)
            out = solid - (band - keep)
            if out.is_valid and len(out.solids()) == 1:
                if c_ < c:
                    log(f"bed chamfer {name}: {c_} mm ({c} would not offset)")
                return out.solids()[0]
        except Exception:                                 # noqa: BLE001  (the offset or the boolean failing)
            pass
    log(f"bed chamfer left out: {name}")
    return solid


def disc_holes(solid, plane_axis, at, span, n, tip=None, rot=0.0, centre=True):
    """The centre hole (clears the centre screw's head of the horn or the rear disc: 5 mm across, 0.8 and 0.4 mm proud
    in Feetech's STEP) and n screw holes on the 12 mm circle, through a plate across `plane_axis` ("x", "y" or "z")
    spanning `span`, centred at `at` (the other two coordinates in x, y, z order). tip: the direction that faces up
    as the part prints (across the axis): the centre hole is then a teardrop pointing that way, its top a 45 deg roof
    that prints without support (the user, 2026-10-22); else round. rot: the screw holes turned this far (deg) round
    the axis (the horn fitted on its spline to match; the servo's zero is set in software). centre=False: the screw
    holes only (an arm past a ring of its own, which clears the screw head)."""
    count_screws(n)
    a, b = min(span) - 1, max(span) + 1
    pl = {"x": Plane(origin=(a, at[0], at[1]), x_dir=(0, 1, 0), z_dir=(1, 0, 0)),
          "y": Plane(origin=(at[0], b, at[1]), x_dir=(1, 0, 0), z_dir=(0, -1, 0)),
          "z": Plane(origin=(at[0], at[1], a), x_dir=(1, 0, 0), z_dir=(0, 0, 1))}[plane_axis]
    angles = [a_ + rot for a_ in {4: (22.5, 112.5, 202.5, 292.5), 2: (22.5, 202.5)}[n]]
    sk = None
    for ang in angles:
        c_ = Pos(DISC_SCREW_R * math.cos(math.radians(ang)), DISC_SCREW_R * math.sin(math.radians(ang))) * Circle(1.1)
        sk = c_ if sk is None else sk + c_
    if centre:
        centre = Circle(3.0)
        if tip is not None:                              # the plane's own x and y directions: the tip's in them
            ex, ey = {"x": ((0, 1, 0), (0, 0, 1)), "y": ((1, 0, 0), (0, 0, 1)), "z": ((1, 0, 0), (0, 1, 0))}[plane_axis]
            t2 = np.array([np.dot(tip, ex), np.dot(tip, ey)], float)
            th = math.atan2(t2[1], t2[0])
            pts = [(0.0, 0.0)] + [(3.0 * math.cos(th + s_ * math.pi / 4), 3.0 * math.sin(th + s_ * math.pi / 4)) for s_ in (-1,)] \
                + [(3.0 * math.sqrt(2) * math.cos(th), 3.0 * math.sqrt(2) * math.sin(th))] \
                + [(3.0 * math.cos(th + math.pi / 4), 3.0 * math.sin(th + math.pi / 4))]
            centre = centre + Polygon(*pts, align=None)
        solid = cut(solid, Location(pl) * extrude(centre, b - a), "clears the horn's centre screw head and the disc's hub"
                    + (" (a teardrop: it prints without support)" if tip is not None else ""))
        mid = (a + b) / 2
        PENDING_AXES.append((CUR[0], {"x": (mid, at[0], at[1]), "y": (at[0], mid, at[1]), "z": (at[0], at[1], mid)}[plane_axis],
                             "the centre hole: clears the horn's centre screw head and the disc's hub"))
    return solid - Location(pl) * extrude(sk, b - a)


BAR_IN = 0.3                       # a bar between a yoke's two arms ends this far inside their outer faces (flush faces
                                   # left OpenCascade's union dropping an arm)


HUB_END = 2.0 if hw.THREE else 1.0  # the coxa's block over the yaw case ends this far past the case's far end (1 mm
                                   # longer round the TP screws' sunk heads: 0.45 mm of wall at 1)
TRAY_SINK = 5.2                    # (the TP screws, 2026-10-26) the coxa's two TP screws' heads sunk this far into its 7.2 mm
                                   # over the yaw case: a TP 2 x 6 then reaches 4 mm into the corner hole (an M2 x 12 before)
DISC_SINK = 1.8                    # (2026-10-26, M2 x 10 and x 6 only) the rear-disc screws' heads sunk into the yoke's 3 mm rear arm, as
                                   # the palm's horn screws are (1.2 mm of arm under the head): the 9.2 mm grip on arm and
                                   # ring becomes 7.4, so an M2 x 10 reaches 2.6 mm into the disc (an M2 x 12 before)
HORN_SINK = 1.8                    # mm: the palm's and the finger's horn screws' heads sunk in their arms (a 5.2 mm grip on
                                   # the horn ring and arm took M2 x 8; 3.4 takes M2 x 6, the coxa's and calf's length:
                                   # the user, 2026-10-23, fewer screw lengths)


def horn_sinks(at, x_seat, n=HORN_N, rot=0.0):
    """The counterbores of a yoke's horn screws (joint axis +x through (y, z) = at, the horn face at x = 0), their heads'
    seats at x_seat (the screws pointing -x, into the horn)."""
    out = None
    for ang in [a_ + rot for a_ in {4: (22.5, 112.5, 202.5, 292.5), 2: (22.5, 202.5)}[n]]:
        q = (x_seat, at[0] + DISC_SCREW_R * math.cos(math.radians(ang)), at[1] + DISC_SCREW_R * math.sin(math.radians(ang)))
        cb = hw.counterbore(q, (-1, 0, 0), HORN_SINK)
        out = cb if out is None else out + cb
    return out


def joint_screws(lk, part, joint, plane_axis, at, face, sign, horn=None, disc_outer=None, n_horn=HORN_N, n_disc=DISC_N,
                 through=(), rot=0.0):
    """M2 screws through printed `part` into the tapped holes of `joint`'s horn and rear disc (items f"{joint}_horn",
    f"{joint}_disc" of link lk). The joint's axis runs along plane_axis through `at` (the other two coordinates, as
    disc_holes); `face` is the horn's outer face on that axis and `sign` the shaft's direction along it (+1/-1). horn:
    how far the part reaches past the horn's outer face (its outer surface); disc_outer: how far it reaches past the
    rear disc's outer face (the arm's outer surface over the boss). A screw is the shortest standard length that
    reaches 2.4 mm or more into the 2.8 mm disc. through: other printed parts of lk the screws pass through too (or
    {"horn": (...), "disc": (...)}, each side's)."""
    k = "xyz".index(plane_axis)
    u_, v_ = [i for i in range(3) if i != k]
    if plane_axis == "y":
        u_, v_ = 0, 2

    def pt(coord, ang):
        q = np.zeros(3)
        q[k] = coord
        q[u_] = at[0] + DISC_SCREW_R * math.cos(math.radians(ang))
        q[v_] = at[1] + DISC_SCREW_R * math.sin(math.radians(ang))
        return q
    ax = np.zeros(3)
    ax[k] = sign
    for side, reach, n in (("horn", horn, n_horn), ("disc", disc_outer, n_disc)):
        if reach is None:
            continue
        outer = face + sign * reach if side == "horn" else face - sign * (SPAN + reach)
        d = -ax if side == "horn" else ax
        grip = reach
        fits = [L_ for L_ in hw.LENGTHS if 2.4 <= L_ - grip <= DH - G + 0.15]
        if not fits and hw.THREE and side == "disc":   # the heads sunk DISC_SINK into the rear arm: an M2 x 10
            sink_ = DISC_SINK
            outer, grip = outer + sign * sink_, grip - sink_
            it_ = [x for x in lk.items if x.name == part][0]
            for ang in [a_ + rot for a_ in {4: (22.5, 112.5, 202.5, 292.5), 2: (22.5, 202.5)}[n]]:
                it_.solid = it_.solid - hw.counterbore(pt(outer, ang), d, sink_)
            fits = [L_ for L_ in hw.LENGTHS if 2.4 <= L_ - grip <= DH - G + 0.15]
        if not fits:                                 # the tip would stop short of 2.4 mm or reach the case
            raise ValueError(f"{lk.name}/{part}: no standard M2 length for a {grip:.2f} mm grip into the {side}")
        length = fits[0]
        eng = min(L_ for L_ in (length - grip, DH - G))
        for ang in [a_ + rot for a_ in {4: (22.5, 112.5, 202.5, 292.5), 2: (22.5, 202.5)}[n]]:
            extra = through.get(side, ()) if isinstance(through, dict) else through
            hw.place_screw(lk, f"{joint}_{side}_screw_{int(ang)}", pt(outer, ang), d, length, [part, *extra], f"{joint}_{side}",
                           min_engagement=round(eng - 0.05, 2), color=C["horn"],
                           note=f"ISO 14580 M2 x {length} into the {side}'s tapped hole")


def yoke(yc, zc, tail, x_face=0.0, rings=None, xa=XA, tip=None, rot=0.0, arm_centre=True):
    """Two arms that bolt to the horn and the rear disc of a servo whose shaft is +x through (yc, zc): a round pod on
    each disc, tapering to the circle `tail` = (y, z, r) (or a list of circles) where the rest of the link starts. rings: a dict to take the
    horn ring and the rear boss as rings of their own ("horn", "disc": solids with the arms' holes), clamped by the
    same screws, the arms then plain plates (2026-10-22: on the arms' inner faces their undersides printed on tall
    support trees, the arms standing up)."""
    out = None
    for xr, n in ((xa, HORN_N), (XB, DISC_N)):
        xr = (x_face + xr[0], x_face + xr[1])
        tails = list(tail) if isinstance(tail, list) else [tail]
        arm = arm_on_disc(yz_plate(xr, [(yc, zc, POD), *tails]), xr, n, yc, zc, x_face, rings, xa, tip, rot, arm_centre)
        out = arm if out is None else out + arm
    return out


def arm_on_disc(a, xr, n, yc, zc, x_face=0.0, rings=None, xa=XA, tip=None, rot=0.0, arm_centre=True):
    """A yoke's arm a (x span xr) on the horn (n = HORN_N: on its ring, or straight on the horn when xa starts at the
    gap) or the rear disc (on its boss), with the holes: the ring or boss part of the arm, or (rings a dict) a ring of
    its own, rings["horn"] or rings["disc"]. tip: disc_holes' (a teardrop centre hole). arm_centre=False: with a ring
    of its own, the arm has no centre hole (the ring's clears the screw head)."""
    if n == DISC_N:
        ring, side, rspan, full = rear_boss(yc, zc, x_face), "disc", (xr[1], x_face - SPAN), (xr[0], x_face - SPAN)
    elif xa[0] <= G + 1e-6:                          # straight on the horn: no ring
        return disc_holes(a, "x", (yc, zc), xr, n, tip, rot)
    else:
        ring, side, rspan, full = horn_ring(yc, zc, x_face, xa), "horn", (x_face + G, xr[0]), (x_face + G, xr[1])
    if rings is None:
        return disc_holes(a + ring, "x", (yc, zc), full, n, tip, rot)
    ring = cyl_x(*rspan, yc, zc, BOSS_R)              # apart, flush with the arm's face (the union's 0.01 mm overlap gone)
    rings[side] = disc_holes(ring, "x", (yc, zc), rspan, n, None, rot)   # (it prints flat: a round hole)
    SCREWS[CUR[0]] -= n                              # (the same screws as the arm's, counted there)
    return disc_holes(a, "x", (yc, zc), xr, n, tip, rot, centre=arm_centre)


COXA_ROOT = os.environ.get("CRAB_COXA_ROOT", "flush")   # "sunk": the coxa's arms end 0.4 mm inside its tray, whose face
                                                   # then prints flat on the bed (2026-10-22)
RINGS = os.environ.get("CRAB_RINGS", "0") == "1"   # the yokes' horn rings and rear bosses as rings of their own (2026-10-22;
                                                   # off since: the user, the bosses on the arms, fewer parts)


# the side these parts print facing up (checks/printability.py's ORIENT keys), forced, and that direction in the part's
# frame (their centre holes are teardrops pointing that way): the coxa on its top face (2026-10-22: flat, the yaw
# bearing's seat and the arms' tops in it). (The calf blade keeps round holes and the check's own orientation: the
# user, 2026-10-22, its shape and orientation are a discussion of their own.)
FORCED_UP = {"coxa_bracket": "-z", "calf_blade": "-y", "upper_arm_bracket": "+z", "shoulder_bracket": "-x",
             "plate_bottom": "-z"}
FORCED_UP_DIR = {"coxa_bracket": (0.0, 0.0, -1.0), "calf_blade": (0.0, -1.0, 0.0), "upper_arm_bracket": (0.0, 0.0, 1.0),
                 "shoulder_bracket": (-1.0, 0.0, 0.0), "plate_bottom": (0.0, 0.0, -1.0)}
# (the shoulder bracket standing on its far end, as the check chose it, its bed face chamfered; the bottom plate upside
# down, its top face on the bed, since the hip bosses and the arm's yaw seats are part of it: 2026-10-23)
# (the calf standing on its toe's stub, the knee up, as Bambu Studio's auto-orient sets it and the user prints it,
# 2026-10-22; lying on its inner face before. The upper arm lying, as the check chose it, until its roll hub changes)
J2_ROT = 22.5                      # the knee's and the elbow's the same, for the calf's and the upper arm's teardrops
J1_ROT = 22.5                      # the hip-lift's horn and disc screw holes turned (deg): the coxa's teardrops then point
                                   # midway between two of its screws, 45 deg from each (the user, 2026-10-22; at 0 the tip
                                   # sat 22.5 deg from one, 1.5 mm of wall)


def ring_dict():
    """A dict for yoke(rings=...) / arm_on_disc to fill when the rings print apart (RINGS), else None (on the arms)."""
    return {} if RINGS else None


def ring_screws(joint):
    """joint_screws' through= for a yoke whose rings print apart (RINGS)."""
    return {"horn": (f"{joint}_ring_horn",), "disc": (f"{joint}_ring_disc",)} if RINGS else ()


def add_rings(lk, joint, rings):
    """A yoke's horn ring and rear boss as printed rings of their own (yoke(rings=...)), clamped between arm and
    horn or disc by the joint's screws; nothing when they are part of the arms (rings None)."""
    if rings is None:
        return
    if "horn" in rings:
        lk.add(f"{joint}_ring_horn", rings["horn"], C["joint"], printable=True,
               notes=f"PLA ring, 2 mm: the yoke's arm stands on it off {joint}'s horn (the plates' screw heads pass under "
                     "the arm); clamped by the horn's 4 screws")
    lk.add(f"{joint}_ring_disc", rings["disc"], C["joint"], printable=True,
           notes=f"PLA ring, {SPACER:g} mm: the yoke's rear arm stands on it off {joint}'s rear disc (the plugs and the "
                 "crossing cable sit in the gap); clamped by the disc's 2 screws")


def horn_ring(yc, zc, x_face=0.0, xa=XA):
    """The printed ring a yoke's horn arm stands on, bearing on the horn (shaft +x through (yc, zc), horn face x_face)."""
    return cyl_x(x_face + G, x_face + xa[0] + 0.01, yc, zc, BOSS_R)


def rear_boss(yc, zc, x_face=0.0):
    """The printed boss from a yoke's rear arm to the servo's rear disc (shaft +x through (yc, zc), horn face at x_face)."""
    return cyl_x(x_face + XB[1] - 0.01, x_face - SPAN, yc, zc, BOSS_R)


def pair_shell(L, bays=("top", "bottom"), name="", top_bay=(None, None), bot_bay=(None, None)):
    """Rounded shell round two servos end to end (shafts +x, horn faces at x = 0, axes at y = 0 and y = L, cases toward
    each other): a band round the narrow sides, side plates on both case faces with round windows for the horns and
    discs, and cable bays over the sockets in the middle (where both cases' far ends meet). Printed in two halves split
    at the mid-plane; the four servos' corner holes take the screws that hold each half (two per case face)."""
    y0, y1 = -S_NEAR - G, L + S_NEAR + G
    r_out = 6.0
    circles = [(y0 - BAND + r_out, HW_ - r_out, r_out), (y1 + BAND - r_out, HW_ - r_out, r_out),
               (y0 - BAND + r_out, -HW_ + r_out, r_out), (y1 + BAND - r_out, -HW_ + r_out, r_out)]
    sx0, sx1 = (S_FAR - 4.5) - 6.0, L - (S_FAR - 4.5) + 6.0        # the sockets' span along the shell
    by = (sx0 - 2.0, sx1 + 2.0) if top_bay[0] is None else top_bay
    if "top" in bays:
        circles += [(by[0] + 5, HW_ + P["BAY"] - 5, 5), (by[1] - 5, HW_ + P["BAY"] - 5, 5)]
    if "bottom" in bays:
        bb = (sx0 - 2.0, sx1 + 2.0) if bot_bay[0] is None else bot_bay
        circles += [(bb[0] + 5, -HW_ - P["BAY"] + 5, 5), (bb[1] - 5, -HW_ - P["BAY"] + 5, 5)]
    outer = yz_plate(SHELL_X, circles)
    cavity = box(CASE_X[0], CASE_X[1], y0, y1, -S_HW - G, S_HW + G)
    if "top" in bays:
        cavity = cavity + box(CASE_X[0], CASE_X[1], by[0] + BAND, by[1] - BAND, 0, HW_ + P["BAY"] - BAND)
    if "bottom" in bays:
        cavity = cavity + box(CASE_X[0], CASE_X[1], bb[0] + BAND, bb[1] - BAND, -HW_ - P["BAY"] + BAND, 0)
    shell = outer - cavity
    for yc in (0.0, L):
        shell = shell - cyl_x(SHELL_X[0] - 1, SHELL_X[1] + 1, yc, 0, DR + 0.6)
    count_screws(8)
    return shell


def face_plates(y_axes, y0, y1, holes, window=None, plugs=(), rear=True, zh=S_HW + 1.0):
    """Two 2 mm plates on the cases' large faces (round the horns and the discs), screwed into the cases' corner holes;
    an optional rounded window (y_a, y_b) between the horns. Shafts +x, horn faces at x = 0, the cases between y0, y1.
    rear=False: the horn-side plate only (holder F's rear shell holds the rear faces). zh: its half height."""
    r = 4.0
    out = None
    for xr in ((CASE_X[1], CASE_X[1] + SIDE), (CASE_X[0] - SIDE, CASE_X[0]))[:2 if rear else 1]:
        p = yz_plate(xr, [(y0 + r, zh - r, r), (y1 - r, zh - r, r), (y0 + r, -zh + r, r), (y1 - r, -zh + r, r)])
        for yc in y_axes:
            p = cut(p, cyl_x(xr[0] - 1, xr[1] + 1, yc, 0, DR + 0.6), "the servo's horn or rear disc turns in it")
        if window:
            p = cut(p, yz_plate((xr[0] - 1, xr[1] + 1), [(window[0], 0, 4.5), (window[1], 0, 4.5)]),
                    "a window between the horns: lighter, and the servos' labels show")
        for (hy, hz) in holes:
            p = p - cyl_x(xr[0] - 1, xr[1] + 1, hy, hz, 1.1)
        if xr[1] <= CASE_X[0] + 0.01:                 # the rear plate: an opening round each plug
            for (py, pz) in plugs:
                p = cut(p, box(xr[0] - 1, xr[1] + 1, py - PLUG[0] / 2 - 0.5, py + PLUG[0] / 2 + 0.5, pz - PLUG[1] / 2 - 0.5,
                               pz + PLUG[1] / 2 + 0.5), "a plug stands through it in the servo's socket")
        out = p if out is None else out + p
    count_screws((2 if rear else 1) * len(holes))
    return out


FRONT_SEAT = CASE_X[1] + SIDE       # a front-plate screw's head bears on the plate's outer face, under the yoke's arm
REAR_SEAT = -SPAN + DH - SIDE - 3.6 - 1.8 - 1.2 + 1.55 + 0.25   # a rear shell's screw head, sunk into its boss
REAR_GRIP = 2.0                    # (the TP screws, 2026-10-26) a rear shell's TP 2 x 6: its head 2 mm off the case's face, in
if hw.THREE:                       # a counterbore down its boss, so it reaches 4 mm into the corner hole as the front
    REAR_SEAT = CASE_X[0] - REAR_GRIP   # plates' do (4.9); an M2 x 12 before, from the boss's outer end


FRONT_SINK = 0.9                  # (middle-only front plate) its 4 screws' heads sunk this far into it, in two slots: the
                                   # calf's horn arm passes over the lower pair when the knee folds past -131 deg; the
                                   # upper pair the same (the user, 2026-10-22: symmetric)


def pair_plates(L, lips=None, rear=True, outer=True):
    """Holder B for two servos end to end (axes at y = 0 and L): two face plates, a window between the horns, all four
    corner holes of each case face used (eight screws a plate). Holder D: lips = {"top": (y0, y1), "bottom": (y0, y1)},
    the plates grown up or down over those spans to the height of the plugs' wires plus 2 mm, so the plugs and the cable
    run in an open channel between the two plates, hidden from the sides. outer=False (the legs' thigh, 2026-10-22,
    the user): the horn-face plate only across the cases' far ends, their 4 far-end corner holes, the heads sunk
    FRONT_SINK in a slot per pair (nothing then stands under the yokes' horn arms, which sit straight on the horns)."""
    holes = [(-7.5, 8.0), (-7.5, -8.0), (22.5, 8.0), (22.5, -8.0), (L + 7.5, 8.0), (L + 7.5, -8.0), (L - 22.5, 8.0), (L - 22.5, -8.0)]
    plugs = [(-SOCK_X, SOCK_Y), (-SOCK_X, -SOCK_Y), (L + SOCK_X, SOCK_Y), (L + SOCK_X, -SOCK_Y)]
    if not outer:
        assert not rear and not lips
        mid = [(22.5, 8.0), (22.5, -8.0), (L - 22.5, 8.0), (L - 22.5, -8.0)]
        out = face_plates((), 15.0, L - 15.0, mid, None, (), rear=False, zh=S_HW + 1.3)   # (0.3 taller: the wall
        # under a slot's edge was 0.8 mm, at the printer's limit)
        r_cb = hw.cb_r(hw.CASE)
        for hz in (8.0, -8.0):                       # a slot per pair: two counterbores 5 mm apart left a 0.6 mm wall
            out = cut(out, slot_x(FRONT_SEAT - FRONT_SINK, FRONT_SEAT + 1.0, 22.5, L - 22.5, hz, r_cb),
                      "two screws' heads sunk in one slot: the calf's horn arm passes over the lower pair")
        return out
    out = face_plates((0.0, L), -S_NEAR - 1.0, L + S_NEAR + 1.0, holes, (S_NEAR + 7.0, L - S_NEAR - 7.0), plugs, rear)
    for side, span in (lips or {}).items():
        sg = 1 if side == "top" else -1
        zl = span[2] + COVER_GAP + 0.6                      # over the plugs, wires and cables on that side
        for xr in ((CASE_X[1], CASE_X[1] + SIDE), (CASE_X[0] - SIDE, CASE_X[0])):
            out = out + yz_plate(xr, [(span[0] + 4, sg * (zl - 4), 4), (span[1] - 4, sg * (zl - 4), 4),
                                      (span[0] + 4, sg * 6, 4), (span[1] - 4, sg * 6, 4)])
    return out


COVER_GAP = 0.6                    # a cover's or a lip's inside clears the plugs, wires and cables it hides by this much


def top_cover(L, hump, t=1.2):
    """Holder C's cover: a rounded 1.2 mm cover over the cases' top face and both ends down to the axes, raised over
    `hump` = (y0, y1, z_top): the span and the highest point of what lies on top (plugs, wires, cables), plus
    COVER_GAP. Where a cable leaves, a notch is cut once the cables are drawn. Screwed to the plates' top corners."""
    y0, y1 = -S_NEAR - G, L + S_NEAR + G
    r_out = 6.0
    zt = hump[2] + COVER_GAP + t
    circ = [(y0 - t - 1.0 + r_out, HW_ + 1.0 - r_out, r_out), (y1 + t + 1.0 - r_out, HW_ + 1.0 - r_out, r_out),
            (y0 - t - 1.0 + 1, -1.0, 1.0), (y1 + t + 1.0 - 1, -1.0, 1.0),
            (max(hump[0], y0) + 5, zt - 5, 5), (min(hump[1], y1) - 5, zt - 5, 5)]
    outer = yz_plate((CASE_X[0] - SIDE, CASE_X[1] + SIDE), circ)
    inner = yz_plate((CASE_X[0] - SIDE - 1, CASE_X[1] + SIDE + 1),
                     [(y0 - 1.0 + r_out - t, HW_ + 1.0 - r_out, r_out - t), (y1 + 1.0 - r_out + t, HW_ + 1.0 - r_out, r_out - t),
                      (y0 - 1.0, -2.0, 0.5), (y1 + 1.0, -2.0, 0.5),
                      (max(hump[0], y0) + 5, zt - 5, 5 - t), (min(hump[1], y1) - 5, zt - 5, 5 - t)])
    count_screws(4)
    return (outer - inner) & box(-100, 100, -100, 200, 0.0, 100)


def rear_shell(y0, y1, axes, lips=(), bosses=(), x_lip=None, lip_z=None, case_y=None, start_open=False, boss_r=3.0,
               corner_r=4.0, lip_y=None):
    """Holder F's rear shell, one part over the cases' rear faces: a 1.2 mm skin over the channel where the plugs and
    cables lie (from y0 to y1), open round each joint's boss (axes); lips = [(y_a, y_b)] along both long edges, down
    over the cases' long edges (to x_lip) so the channel is closed from the sides (open at the ends, where a cable
    crosses a joint); bosses = [(y, z)] from the skin to the cases' far-end corner holes (an M2 through each).
    lip_y = (y_a, y_b): the lips run this far, past the skin's ends (the legs' thigh, 2026-10-22, the user: a short
    skin over the screws like the front plate, the lips on to cover the sockets); there they stand on the bed."""
    lz = lip_z or LIP_Z
    zh, r = lz[1], corner_r
    r_cb = hw.cb_r(hw.CASE)
    if hw.THREE:                                   # the TP's 4.5 mm head sunk down the boss: 0.85 mm of wall round it
        boss_r = max(boss_r, r_cb + 0.85)
    x_lip = CASE_X[0] + 2.0 if x_lip is None else x_lip
    c = yz_plate(REAR_COVER, [(y0 + r, zh - r, r), (y1 - r, zh - r, r), (y0 + r, -zh + r, r), (y1 - r, -zh + r, r)])
    for ya in axes:
        if y0 - 1 < ya < y1 + 1 or lip_y is None:
            c = cut(c, cyl_x(REAR_COVER[1] - 1, REAR_COVER[0] + 1, ya, 0, BOSS_R + 1.0), "the yoke's boss passes to the rear disc")
    if not isinstance(lips, dict):
        lips = {"top": lips, "bottom": lips}
    t_ = lz[1] - lz[0]
    ly0, ly1 = lip_y if lip_y else (y0, y1)
    x_bed = min(REAR_COVER) if lip_y else REAR_COVER[0] - 0.3   # past the skin the lips reach down to its bed face
    rim = (yz_plate((x_lip, x_bed), [(ly0 + r, zh - r, r), (ly1 - r, zh - r, r), (ly0 + r, -zh + r, r),
                                     (ly1 - r, -zh + r, r)])
           - yz_plate((x_lip - 1, REAR_COVER[0] - 1.3), [(ly0 + r, zh - r, r - t_), (ly1 - r, zh - r, r - t_),
                                                        (ly0 + r, -zh + r, r - t_), (ly1 - r, -zh + r, r - t_)]))
    if case_y is not None:                         # clear of the cases (their ends and faces), 0.2 mm
        rim = rim - box(CASE_X[0] - G, 50, -200, 200, -lz[0] + 0.3, lz[0] - 0.3)   # (short of the lips: cut into them,
        # they were 0.9 mm thick and their rounded tips thinner still)
    keep = None
    for edge, spans in lips.items():
        s_ = 1 if edge == "top" else -1
        for ya, yb in spans:
            ya = max(ya, ly0 + r + 0.5) if start_open or case_y is not None else ya   # no end wall where the cable
            yb = min(yb, ly1 - r - 0.5) if case_y is not None else yb      # comes in; square lip ends off the corner arcs
            k_ = box(x_lip - 1, REAR_COVER[1] - 1, ya, yb, 0, s_ * (zh + 1))      # into the skin: the lip joins it
            keep = k_ if keep is None else keep + k_
    if keep is not None:
        c = c + (rim & keep)
    pairs = [(a_, b_) for a_ in bosses for b_ in bosses if a_[1] == b_[1] and 0 < b_[0] - a_[0] < 7.0]
    merged = {q for ab in pairs for q in ab}       # two counterbores closer than 7 mm: one slot, no thin wall between
    ends = box(-200, 200, y0, y1, -200, 200)       # a boss near the shell's end is cut flush with it
    for (yb_, zb_) in bosses:
        if (yb_, zb_) not in merged:
            c = c + (cyl_x(CASE_X[0] - 0.05, REAR_COVER[0] - 0.3, yb_, zb_, boss_r) & ends)
    for (a_, b_) in pairs:
        c = c + (slot_x(CASE_X[0] - 0.05, REAR_COVER[0] - 0.3, a_[0], b_[0], a_[1], boss_r) & ends)
    for (yb_, zb_) in bosses:
        c = c - cyl_x(CASE_X[0] + 1.0, REAR_COVER[1] - 1.0, yb_, zb_, 1.1)
        if (yb_, zb_) not in merged:
            c = c - hw.counterbore((REAR_SEAT, yb_, zb_), (1, 0, 0), REAR_SEAT - REAR_COVER[1], standard=hw.CASE)
    for (a_, b_) in pairs:
        c = cut(c, slot_x(REAR_COVER[1] - 1.0, REAR_SEAT, a_[0], b_[0], a_[1], r_cb),
                "two screw heads' counterbores merged into one slot")
    count_screws(len(bosses))
    return c


def pair_screws(lk, L, servos, front, rear, outer=True):
    """The screws of a servo pair's holder F: the front plate's into the cases' horn-face corner holes, the rear shell's
    into their far-end rear-face holes. servos: the cases' item names at y = 0 and y = L; front, rear: the holder's
    item names. outer=False: the front plate's middle 4 only, their heads sunk (pair_plates)."""
    front_holes = [(-7.5, 8.0), (-7.5, -8.0), (22.5, 8.0), (22.5, -8.0), (L + 7.5, 8.0), (L + 7.5, -8.0),
                   (L - 22.5, 8.0), (L - 22.5, -8.0)]
    if not outer:
        front_holes = [(22.5, 8.0), (22.5, -8.0), (L - 22.5, 8.0), (L - 22.5, -8.0)]
    for (hy, hz) in front_holes:
        sv = servos[0] if hy < L / 2 else servos[1]
        seat = FRONT_SEAT - (FRONT_SINK if not outer else 0.0)
        hw.place_screw(lk, f"{front}_screw_{hy:+.0f}_{hz:+.0f}", (seat, hy, hz), (-1, 0, 0), 6, [front], sv,
                       min_engagement=2.95, color=C["horn"], note="ISO 14580 M2 x 6 into the case's corner hole"
                       + (" (its head sunk 0.9 mm in the plate)" if seat < FRONT_SEAT else ""), standard=hw.CASE)
    for (hy, hz) in [(22.5, 8.0), (22.5, -8.0), (L - 22.5, 8.0), (L - 22.5, -8.0)]:
        sv = servos[0] if hy < L / 2 else servos[1]
        hw.place_screw(lk, f"{rear}_screw_{hy:+.0f}_{hz:+.0f}", (REAR_SEAT, hy, hz), (1, 0, 0), 6 if hw.THREE else 12,
                       [rear], sv, min_engagement=3.0, color=C["horn"], standard=hw.CASE,
                       note="ISO 14580 M2 x 12 through the boss into the case's corner hole")


def lip_spans(y0, y1, swept):
    """Where a rear shell's two lips can run: the spans of [y0, y1] along each edge that stay clear of the other links'
    cables swinging round the crossed axes. swept = {y_axis: (a_lo, a_hi)}: the angles (deg, from +y toward +z round
    the axis at (y_axis, 0)) that a crossing cable passes through over the joint's whole range, in this link's frame."""
    zl = (LIP_Z[0] + LIP_Z[1]) / 2
    out = {}
    for edge, zs in (("top", zl), ("bottom", -zl)):
        ys = np.arange(y0, y1 + 0.01, 0.5)
        free = []
        for yq in ys:
            ok = True
            for ya, (lo, hi) in swept.items():
                r = math.hypot(yq - ya, zs)
                if r > CROSS_CLEAR + 2.0:
                    continue
                a = math.degrees(math.atan2(zs, yq - ya)) % 360.0
                m = math.degrees(math.asin(min(1.0, (CABLE_R + 1.2 + (LIP_Z[1] - LIP_Z[0])) / r))) + 4.0
                if ((a - (lo - m)) % 360.0) <= (hi - lo + 2 * m):
                    ok = False
            free.append(ok)
        spans, start = [], None
        for yq, ok in zip(list(ys) + [None], free + [False]):
            if ok and start is None:
                start = yq
            elif not ok and start is not None:
                end = yq - 0.5 if yq is not None else y1
                if end - start >= 3.0:
                    spans.append((float(start), float(end)))
                start = None
        out[edge] = spans
    return out


def sweep_of(arc_deg, joint, sign=-1, rng=None):
    """The angles a crossing cable passes through in this link's frame. arc_deg = (a0, a1): the angles the other link's
    part of it spans near the axis (within the lips' reach) in the standing pose; over the joint's whole range (JLIM,
    or rng) that arc turns with the joint. sign -1: that part rides on the parent (this link turns by q); +1: on the child."""
    lo, hi = rng or JLIM[joint]
    q0 = HOME_GUESS.get(joint, 0.0)
    a = [ad + sign * math.degrees(q - q0) for q in (lo, hi) for ad in arc_deg]
    return (min(a), max(a))


def short_lips(L, used, free=None):
    """A short rear cover's lips (pair_holder, outer=False): used = {"top": (at y = 0, at y = L), "bottom": (...)}, the
    sockets in use; a lip runs from the skin on to each used socket (past it 2.5 mm), and stops at the skin's end where
    its socket is empty (the user, 2026-10-22: no lip in the direction where there is no connection). free: lip_spans'
    spans along each edge clear of a crossing cable's swing; a lip is cut back to them (the skin's own stays)."""
    out = {}
    for edge, (a_, b_) in used.items():
        if a_ or b_:
            lo, hi = (SOCK_END - 2.5 if a_ else 15.0, L - SOCK_END + 2.5 if b_ else L - 15.0)
            if free is None:
                out[edge] = [(lo, hi)]
                continue
            spans = sorted([(max(lo, f0), min(hi, f1)) for f0, f1 in free[edge] if min(hi, f1) - max(lo, f0) >= 3.0]
                           + [(max(lo, 15.0), min(hi, L - 15.0))])   # (along the skin a lip only stiffens it)
            merged = []
            for s0, s1 in spans:                                        # merged where they overlap
                if merged and s0 <= merged[-1][1] + 1e-6:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], s1))
                else:
                    merged.append((s0, s1))
            out[edge] = [m_ for m_ in merged if m_[0] <= L - 15.0 and m_[1] >= 15.0]   # (only what joins the skin: a
            # piece of lip beyond a cut would print loose)
    return out


ELBOW_KEEP = (-1.55, 1.65)        # the elbow (J2) travel the forearm's rear cover keeps clear of the chain coming in: the
                                   # barrel roll's reference bends it back to -1.48, the roll's to -1.25 (2026-10-23)


def pair_holder(L, lips=None, hump=None, hump_bottom=None, crossed=(0.0,), swept=None, outer=True, used=None, trim=None):
    """The printed parts that hold a servo pair, in the chosen style: [(name, solid, note)]. `crossed`: the axes (y = 0
    and/or L) a cable crosses at; `swept`: the angles each crossing cable passes through (holder F's lips keep clear).
    used: the sockets in use, for a short rear cover's lips (short_lips; the thigh's by default); trim: {axis: the angles
    its crossing cable passes through} a short cover's lips are cut back from (sweep_of)."""
    h = P["HOLDER"]
    if h == "F":                                     # the cables on the rear face, under a cover plate
        y0, y1 = -S_NEAR - 1.0, L + S_NEAR + 1.0
        span = lip_spans(y0, y1, swept) if swept else \
            [(CROSS_CLEAR if 0.0 in crossed else y0, L - CROSS_CLEAR if L in crossed else y1)]
        bosses = [(22.5, 8.0), (22.5, -8.0), (L - 22.5, 8.0), (L - 22.5, -8.0)]    # the cases' far-end corner holes
        return [("plates", pair_plates(L, rear=False, outer=outer),
                 "PLA: a 2 mm plate on the cases' horn faces, 8 x M2 into the corner holes" if outer else
                 "PLA: a 2 mm plate across the cases' far ends on their horn faces, 4 x M2 into the far-end corner holes "
                 "(their heads sunk 0.9 mm, in two slots)"),
                ("rear", rear_shell(y0, y1, (0.0, L), span, bosses, case_y=(-S_NEAR, L + S_NEAR), boss_r=3.3) if outer else
                 rear_shell(15.0, L - 15.0, (0.0, L),        # (the legs' thigh, 2026-10-22, the user: lips over the plugs in use:
                            short_lips(L, used or {"top": (True, True), "bottom": (True, False)},   # the thigh's: the
                                       lip_spans(y0, y1, trim) if trim else None),
                            bosses, case_y=(-S_NEAR, L + S_NEAR), boss_r=3.3, corner_r=2.0,   # jumper's at both top
                            lip_y=(SOCK_END - 3.0, L - SOCK_END + 3.0),        # sockets, the chain's into the hip-lift's
                            # bottom one, the knee's bottom socket empty; 0.3 mm out, clear of the latches
                            lip_z=(LIP_Z[0] + 0.3, LIP_Z[1] + 0.3)),   # into
                 # the lips (a boss ending 0.1 under a lip leaves slivers)
                 ("PLA, one part on the cases' rear faces: a 1.2 mm skin over the plugs, jumper and cable, lips down over the "
                  "cases' edges, 4 bosses, 4 x M2 into the far-end corner holes (it ties the two cases on that side)") if outer else
                 ("PLA, on the cases' rear faces: a 1.2 mm skin over their far ends (the 4 screws and the jumper, as the front "
                  "plate), lips along the edges on to the sockets in use, 4 x M2 into the far-end corner holes (it ties the two "
                  "cases on that side); prints on its skin with support off (the screws' pockets bridge)"))]
    if h == "E":                                     # a sleeve all round: the plates, a cover on top and one underneath
        return [("plates", pair_plates(L), "PLA: two 2 mm plates on the cases' faces, 8 x M2 each into the corner holes"),
                ("cover", top_cover(L, hump), "PLA: a 1.2 mm cover over the top plugs and cable, 4 x M2 into the plates"),
                ("cover_under", mirror(top_cover(L, hump_bottom), about=Plane.XY),
                 "PLA: a 1.2 mm cover over the underside's plugs and cable, 4 x M2 into the plates")]
    if h == "D":
        return [("plates", pair_plates(L, lips), "PLA: two 2 mm plates on the cases' faces, 8 x M2 each; lips over the plugs "
                 "and the cable form an open channel between them")]
    if h == "A":
        return [("shell", pair_shell(L), "PLA, two halves: round both servos, screwed to their case corners; cable bays over the sockets")]
    out = [("plates", pair_plates(L), "PLA: two 2 mm plates on the cases' faces, 8 x M2 each into the corner holes; the cases bare")]
    if h == "C":
        out.append(("cover", top_cover(L, hump), "PLA: a 1.2 mm cover over the top plugs and cable, 4 x M2 into the plates"))
    return out


PLUG = (8.0, 4.0, 6.6)             # AMP2.0-3P housing, TE 179228-3 (TE's model): along its row of 3 contacts, across
                                   # (its latch 0.6 more on one side), its length
X_C = CASE_X[0] - SIDE - 3.6       # the cable's plane on a limb's rear side: past the rear plate, short of the rear arm
REAR_COVER = (X_C - 1.8, X_C - 3.0)   # the cover plate over that channel (x span), 0.6 clear of cable and arm


def plug(origin_pt, out_dir, row_dir=None):
    """A cable plug in a socket: the AMP2.0-3P housing (TE 179228-3, TE's model) standing out of the socket along
    out_dir, its mating face at origin_pt, its three contacts in a row along row_dir (the servo's length). In TE's model
    the mating face is z = 0 with the body below it and the latch toward -y: turned over about its row."""
    d = unit(out_dir)
    r = unit(row_dir) if row_dir is not None else unit(np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.9 else np.cross(d, [1, 0, 0]))
    r = unit(r - np.dot(r, d) * d)
    return frame_loc(origin_pt, r, d) * Rot(180, 0, 0) * TE_PLUG


def plug_wires(origin_pt, out_dir, row_dir, along, run=12.0, rise=2.1):
    """The plug's three wires: out of the housing `rise` mm (to the cable's plane), a tight bend, then along `along`."""
    d, r, a = unit(out_dir), unit(row_dir), unit(along)
    r = unit(r - np.dot(r, d) * d)
    top = np.asarray(origin_pt, float) + d * PLUG[2]
    out = None
    spread = r * 2.0 if abs(np.dot(r, a)) < 0.5 else unit(np.cross(d, a)) * 1.1   # side by side, across their run
    for k in (-1, 0, 1):
        q0 = top + spread * k
        q1 = q0 + d * rise
        q2 = q1 + a * run
        seg = hw.cylinder_along(q0, d, 0.55, rise) + Pos(*q1) * Sphere(0.55) + hw.cylinder_along(q1, a, 0.55, run)
        out = seg if out is None else out + seg
    return out


def add_plug(lk, name, p0, d, row, along, run=12.0, rise=2.1):
    lk.add(f"plug_{name}", plug(p0, d, row), C["plug"], mass=0.4, geo="datasheet", msrc="estimate", bom="servo_plug",
           notes="AMP2.0-3P plug of a servo cable (TE 179228-3), in a socket")
    lk.add(f"wires_{name}", plug_wires(p0, d, row, along, run, rise), C["wire"], mass=0.1, geo="drawing", msrc="estimate",
           bom="servo_cable", notes="the plug's three wires leaving it (the cable's rest is drawn as a tube or coiled)")


# ============================================================== base (body)
base = link("base_link")
JZ = P["J0_Z"]
PT = P["PLATE_T"]
hip_pts = {"LM": P["LM"], "LR": P["LR"], "LF": P["LF"]}
body_pts = {"LF": P["LF"]} if HANG else hip_pts    # the yaw servos inside the body
long_body = {"LM": (-1, 0, 0), "LR": (-1, 0, 0), "LF": (-1, 0, 0) if P["ARM_YAW"] == "front" else (1, 0, 0)}
LF_CASE_FRONT = P["LF"][0] + (S_NEAR if long_body["LF"][0] < 0 else S_FAR)   # the arm yaw servo case's front end
Z_BOT = (JZ + DH - PT, JZ + DH)                     # bottom plate, under the six body servos' front faces
Z_TOP = (JZ + DH + S_T, JZ + DH + S_T + PT)         # top plate, on their rear faces: the servos space the plates
ZT = Z_TOP[1]
GAP_Z = (Z_BOT[1], Z_TOP[0])                        # 23 mm between the plates
# hanging hips: a boss under the bottom plate round each leg's yaw axis takes the yaw horn (4 x M2 down through plate
# and boss); the case hangs from it, the coxa on its horn face. A yaw bearing per hip (the user, 2026-10-22, as
# Harambot's and XGO-Duck's on the same servo): its inner ring on the boss, its outer ring in the coxa's seat, so the
# leg's bending goes into the body, not through the yaw servo's output. The boss is the bearing's bore from the horn's
# face for the ring (4 mm, from BRG_Z), a shoulder over it up to the plate; the coxa's top face flush with the
# bearing's, its 2 screws' heads on it 0.6 under the plate. The bore must be 16 mm or more: the boss carries the horn's
# 4 screws, whose holes reach 7.1 mm out
BRG = (17.0, 23.0, 4.0)                             # bore, outside, width: a standard 6703 / 61703 (the user, 2026-10-23:
# stocked in the EU, 10 for EUR 9.82 on Amazon.de; the 16 x 22 x 4 before (SMR2216-ZZ) comes cheap only from China, EUR
# 27 each from the one EU stockist found). 1 mm more bore and outside, the same width: the legs stay where they were
BRG_RACES_R = (9.65, 10.35)                         # inner ring's outside, outer ring's inside radius (the balls between;
                                                    # an estimate: the 16 x 22 x 4's 1.15 mm ring sections, no 61703
                                                    # drawing found yet)
BRG_Z = (0.2, 4.2)                                  # (hip frame, the horn's face at 0) the bearing
BRG_SHOULDER_R = 9.8                                # the boss's shoulder over the inner ring, clear of the outer
BRG_PIN = BRG[0] - 0.05                             # the bosses the yaw bearings' inner rings slide on: a snug fit (0.05
                                                    # mm clear; checks/printer.py's window 0 to 0.10), their outer rings
                                                    # pressed in (2026-10-23)
BRG_G = 3.2                                         # g (estimate: the 16 x 22 x 4's 3.0 g scaled by the rings' volume),
                                                    # split 45/55 inner/outer ring
BRG_NAME = "bearing 6703ZZ"                         # its BOM line (any 6703 / 61703, ZZ or 2RS; model_sources.py)
J0_SINK = 0.9                                       # the yaw horn's screw heads sunk into the bottom plate's top face:
                                                    # M2 x 10 then reaches 2.55 mm into the horn
HIP_BOSS, HIP_BOSS_R = BRG_Z[1] + 1.55 + 0.6, 8.8   # 6.35: the coxa's screw heads (1.55) 0.6 under the plate
JZ_LEG = Z_BOT[0] - HIP_BOSS if HANG else JZ        # the legs' yaw joints: the horn's outer face
TRAY_Z = (-DH, -DH + 2.0)                           # (hip frame) the tray's plate on the case's horn face
YAW_SLOT = {"LM": (-1.0, 0.45), "LR": (-0.1, 1.475)}   # the legs' yaw ranges (the built whole-robot sweep's), which the
# cable's slot spans: the cable comes down beside the case's horn side over all of it. The middle legs turn further
# forward than the sweep allows today (the user, 2026-10-20: more range toward the front; the sweep sets the joint's
# range to where its parts first touch)


TRAY_HW = S_HW + 2.5                                 # the narrow tray's half-width round the yaw servo: its case and
# its corner screws (the user, 2026-10-21: a narrower, simpler bracket)
HIP_COVER = os.environ.get("CRAB_HIP_COVER", "0" if HANG else "1") == "1"   # the flat cover under a hanging yaw servo's
# plugs: gone (the user, 2026-10-21: it held nothing, it only hid the wires)


def slot_r(key):
    """How far from the yaw axis the hub's cable comes down: far enough that over the yaw's range it stays beside the
    narrow tray (its half-width, the cable, 1.2 mm), not over it."""
    lo, hi = YAW_SLOT[key]
    return max(12.9, (TRAY_HW + CABLE_R + 1.2) / math.cos((hi - lo) / 2 + 0.05))


CABLE_DIR = {"LM": math.pi + 0.436, "LR": 0.0}   # (rad, hip frame) where the hub's cable comes down beside the
# hanging case at mid-yaw: the rear legs' in front of the case, the middle legs' behind it and 25 deg inward, toward
# the body's middle and out of the arms' way (the user, 2026-10-21)


def cable_side(key):
    """+1: the cable comes down on the case's +x side (into its +x socket), -1: on its -x side."""
    return 1 if math.cos(CABLE_DIR[key]) > 0 else -1


def hip_opening(key, side):
    """The plate's opening the cable comes down through (body frame): beside the hanging case at mid-yaw."""
    x, y = P[key]
    lo, hi = YAW_SLOT[key]
    th, r = (lo + hi) / 2 + CABLE_DIR[key], slot_r(key)
    return np.array([x + r * math.cos(th), side * (y + r * math.sin(th))]), th
X0, X1 = (-81.0 if HANG else P["LR"][0] - S_FAR - 5.0), LF_CASE_FRONT + 5.0   # hanging: the bus adapter on the top
# plate (to x -72.3, 31.6 high) sets the back, under the dome's rounding (1.5 shorter than with the rear servos inside)
# the plates reach 9 mm past the hip servos' outer faces: the plug in each servo's outer socket (6 mm) and its cable's
# bend fit inside the shell (the user, 2026-10-16: widen the body rather than run plugs through the skirt)
YH = (P["LF"] if HANG else P["LM"])[1] + S_HW + 10.0
CABLE_R = 1.2                                      # a servo cable: three 26 AWG wires, about 2.4 mm across
CABLE_G_PER_MM = 0.0025                            # about 2.5 g/m (my estimate for 3 x 26 AWG silicone)
YAW_CABLE_R = S_HW + 1.2 + CABLE_R                 # the cable passes the yaw this far from its axis, outside the case
YAW_DISC_R = YAW_CABLE_R + CABLE_R + 0.6 + 2.0     # a yaw plate's disc: 2 mm of plate outside the cable's slot
# the arm's bearings (ARM_BEARINGS): at the yaw (J0) the inner ring on the shoulder bracket's boss under the horn, the
# outer ring in a seat ring under the bottom plate (the body's, held by the yaw servo's two far-end screws through its
# tongue); at the roll (J1) the inner ring on the upper arm's boss past the roll horn, the outer ring in a seat ring on
# the bracket's horn-face plate. Each bearing 0.4 mm past its horn's face; the yaw's cable comes down outside the seat
ARM_BZ = (-BRG[2] - 0.4, -0.4)                     # (shoulder frame) the yaw bearing; at the roll (upper arm frame) +0.4..+4.4
ARM_SEAT_R = BRG[1] / 2 + 1.5                      # 13.0: the seat rings' outside
ARM_LIP_R = 10.0                                   # their lip over the outer ring: clear of the inner ring (9.65), the horn (8)
ARM_HUB_Z = (-P["SH_DROP"] + S_HW + 1.1, ARM_BZ[0] - 0.2)   # (-10.4, -4.6) the bracket's hub, 0.2 under the bearing,
# down to 1.1 over the roll servo (2026-10-23, the user: no empty gap; its top plug stands 0.8 proud of the case: 0.3 over it)
ARM_HUB_CB = 3.0                                   # the yaw horn's 4 screws' heads sunk in the hub (M2 x 10, 2.6 mm in the horn;
# 1 mm and M2 x 12 before: the user, 2026-10-23, fewer screw lengths)
# the yaw cable with the bearings (2026-10-23, the user: no notch in the hub, no gap under it): it leaves the bottom plate
# behind the yaw axis (outside where the seat's tongue was, before the seat became part of the plate), so over the yaw
# it comes down past the roll servo's near end or behind
# its rear face, never over the hub; a free span round the hub's rim to a snap-in slot in its near end, the tie point
ARM_EXIT = (18.0, 128.0)                           # (r mm, deg from +x toward +y, the left arm, body frame) out of the plate
ARM_EXIT_D = ((ARM_EXIT[0] * math.cos(math.radians(ARM_EXIT[1])), ARM_EXIT[0] * math.sin(math.radians(ARM_EXIT[1])))
              if ARM_BEARINGS else (0.0, YAW_CABLE_R))   # (x, y) from the yaw axis
ARM_CABLE_R = ARM_EXIT[0] if ARM_BEARINGS else YAW_CABLE_R
ARM_DROP = -2.5                                    # (shoulder frame z) the body's piece of it ends here, 3.5 under the plate
ARM_SLOT = (12.0, 198.0)                           # (shoulder frame: r, deg) the slot in the hub's rim: a keyhole (2.6 mm)
# with a 2 mm neck out to the rim the 2.4 mm cable is pressed through, under a 4.4 mm notch it comes in by; past the
# case's near end (0.7 mm), 28 deg round from where the cable comes down standing (room for its two turns)
ARM_NOTCH_Z = -8.6                                 # the notch's floor, the keyhole under it
ARM_SPAN = (17.5, ARM_DROP - 3.5)                  # (r, z) the free span's loop round the hub, under the plate,
# turned into from the drop on a 3.5 mm radius; it turns in to the slot on a 2.4 mm radius, radial at r 14.9, then down
# on a 3 mm radius into the keyhole, under the seat ring all the way
ARM_HUB_R = ARM_SEAT_R + 1.0                       # 14: the hub's round end and its straight sides, on the U's outer faces
ARM_J1_CROSS = BRG[2] + 0.4 + 1.6                  # 6.0: (upper arm frame) the elbow's cable crosses the roll past the seat
HOLE_OUT = S_HW + CABLE_R + 3.3                    # a body servo's cable goes down through the top plate this far from its
HOLE_IN = S_HW + CABLE_R + 2.6                     # axis: room for a 2.4 mm bend radius over its plug (the inner one: as
                                                   # little as that, the Pi's edge is near)
LIP_Z = (SOCK_Y + CABLE_R + 1.4, SOCK_Y + CABLE_R + 2.6)   # a cover's lips: past the plugs' latches and the cables
CROSS_CLEAR = 16.5                 # a cover's lips stay this far from an axis a cable crosses (the other link's cable
                                   # and the rear plate's corners swing through there)
# holder F at the arm roll: the elbow's cable crosses the roll joint in a free loop this far under the axis, past the
# upper arm's flange
R_ROLL_F = (ARM_SEAT_R + 0.5 if ARM_BEARINGS else POD) + CABLE_R + 1.0   # (past the roll bearing's seat with them)
UA_ROOT = 7.0                                      # the upper arm's yoke starts this far out along the roll axis
FLANGE_Y = (G + 2.4, G + 2.4 + W)                  # the upper arm's flange off the roll horn's face: a 2.4 mm hub inside
                                                   # the screw circle lifts it over the horn-face plate's screw heads (and
                                                   # makes a standard M2 x 8 into the horn)
Y_RC = P["SH_OUT"] - DH - S_T - SIDE - 3.6 - (PLUG[2] - 6.0)   # the cables' plane behind the roll servo's rear face
                                                   # (shoulder frame), clear of its plugs' ends
RC_Y = (Y_RC - 3.2, Y_RC - 2.0)                    # the cover over it (its inside 0.2 clear of the cables' notches)
# the claw flipped (the user, 2026-10-21): the moving jaw (the "thumb", on the claw servo's horn) below the fixed one,
# so the claw stands on the thumb's tip cap, pressed shut against the fixed jaw; both jaws mirrored about the palm's
# mid-plane, the claw servo's plug on its other socket (CZ: the finger's side of the palm, +1 above the fixed jaw)
CLAW_FLIP = os.environ.get("CRAB_CLAW_FLIP", "1" if HANG else "0") == "1"
CZ = -1.0 if CLAW_FLIP else 1.0
CLAW_TOE = "finger_cap" if CLAW_FLIP else "claw_pad"   # the claw's walking toe (the MJCF's ?F_claw_pad geom)
TOE_LINK = "finger" if CLAW_FLIP else "palm"
# the palm's cover starts this far from the wrist axis: from the claw servo's near end in the fork (the user, 2026-10-21:
# reaching on to the wrist it did nothing and stopped the wrist at -107 deg, against the forearm's cover)
PALM_COVER_Y0 = P["J4_Y"] - P["S_NEAR"] - 0.5 if HANG else 16.5
PALM_LIP_Z = (LIP_Z[0] + 0.8, LIP_Z[1] + 0.8)      # the palm's lips stand wider: its cable passes under the finger's boss
ROLL_FRONT_HOLES = [(-7.5, 8.0), (-7.5, -8.0), (22.5, 8.0), (22.5, -8.0)]   # the roll servo's horn-face corner holes (x, z)
SHOULDER_COVER = os.environ.get("CRAB_SHOULDER_COVER", "0" if HANG else "1") == "1"   # the flat cover over the arm
# roll servo's plugs: gone in this fork (the user, 2026-10-20: it does nothing for the cables and takes space; the
# middle leg's coxa met it turning forward)
NECK_BOSS = (0.5, -G - W - 0.2 - 0.9 - 3.0)   # (x, z): the shoulder's cover screws into the neck here, its boss (r 3)
                                   # 0.9 mm under the cover's top edge, clear of the top plug


TUBE_PATH: list = []               # the centreline the last tube() swept, sampled (check 12 measures its bends)


def tube(pts, r=CABLE_R, bend=5.0):
    """A cable through the points: straight runs joined by circular arcs, each corner as round as its two runs allow
    (up to `bend` mm; a gentle corner of a loop's dense points takes its full radius); a circle swept along it.
    Returns (solid, length mm); TUBE_PATH holds its centreline."""
    from build123d import Line, ThreePointArc, Wire, sweep
    P_ = [np.asarray(p, float) for p in pts]
    P_ = [p_ for k, p_ in enumerate(P_) if k == 0 or np.linalg.norm(p_ - P_[k - 1]) > 1e-3]
    k = 1
    while k < len(P_) - 1:                              # a point straight on between its neighbours is no corner:
        if unit(P_[k] - P_[k - 1]) @ unit(P_[k + 1] - P_[k]) > 1 - 1e-9:      # its runs need not share it
            del P_[k]
        else:
            k += 1
    TUBE_PATH[:] = [np.asarray(p_, float) for p_ in P_]
    if len(P_) == 2:
        L = float(np.linalg.norm(P_[1] - P_[0]))
        return hw.cylinder_along(P_[0], P_[1] - P_[0], r, L), L
    path_pts = [P_[0]]
    edges, last = [], P_[0]
    tup = lambda q: tuple(map(float, q))
    last_k = len(P_) - 3
    for k_, (a_, b_, c_) in enumerate(zip(P_, P_[1:], P_[2:])):
        u, v = b_ - a_, c_ - b_
        uh, vh = unit(u), unit(v)
        th = math.acos(float(np.clip(uh @ vh, -1.0, 1.0)))
        if th < 1e-3:
            continue                                     # straight on: no corner here
        fu = 0.95 if k_ == 0 else 0.49                     # an end segment has no other bend to share it with
        fv = 0.95 if k_ == last_k else 0.49
        t_max = min(fu * np.linalg.norm(u), fv * np.linalg.norm(v))
        R_ = t_max / math.tan(th / 2)
        if th > math.radians(15):
            R_ = min(R_, bend)
        t_ = R_ * math.tan(th / 2)
        s0, s1 = b_ - uh * t_, b_ + vh * t_
        w = unit(vh - uh)
        mid = b_ + w * (R_ / math.cos(th / 2) - R_)
        if np.linalg.norm(s0 - last) < 0.2:             # too short a straight bit: the arc starts where the last ended
            s0 = last
        else:
            edges.append(Line(tup(last), tup(s0)))
        edges.append(ThreePointArc(tup(s0), tup(mid), tup(s1)))
        last = s1
        path_pts += [s0, s1]
    if np.linalg.norm(P_[-1] - last) < 0.2 and len(edges) and isinstance(edges[-1], ThreePointArc):
        a0, am = edges[-1].position_at(0), edges[-1].position_at(0.5)
        edges[-1] = ThreePointArc(tuple(a0), tuple(am), tup(P_[-1]))
    else:
        edges.append(Line(tup(last), tup(P_[-1])))
    path_pts.append(P_[-1])
    try:
        path = Wire(edges)
        t0 = path.tangent_at(0)
        solid = sweep(Plane(origin=tuple(map(float, path_pts[0])), z_dir=(t0.X, t0.Y, t0.Z)) * Circle(r), path)
        expect = math.pi * r * r * float(path.length)
        bb = solid.bounding_box()
        span = np.ptp(np.array(path_pts), axis=0) + 2 * r + 2.0
        if solid.is_valid and 0.8 * expect < solid.volume < 1.1 * expect and bb.size.X < span[0] + 4 \
                and bb.size.Y < span[1] + 4 and bb.size.Z < span[2] + 4:      # a sweep that went wrong falls back
            n_ = max(8, int(float(path.length) / 0.4))
            TUBE_PATH[:] = [np.array(tuple(path.position_at(t))) for t in np.linspace(0, 1, n_)]
            return solid, float(path.length)
    except Exception:
        pass
    return tube_polyline(P_, r)


def tube_polyline(pts, r=CABLE_R):
    """The fallback: straight runs with a ball at each corner."""
    out, length = None, 0.0
    P_ = [np.asarray(p, float) for p in pts]
    for a, b in zip(P_, P_[1:]):
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            continue
        seg = hw.cylinder_along(a, b - a, r, L)
        out = seg if out is None else out + seg
        length += L
    for p_ in P_[1:-1]:
        out = out + Pos(*p_) * Sphere(r)
    return out, length


def yaw_slot(r, a0, a1, w=CABLE_R + 0.6, h=(-50, 50)):
    """An arc-shaped slot (a cable's path round a yaw axis at the origin, angles a0..a1 rad from +x toward +y)."""
    n = max(4, int(abs(a1 - a0) / 0.15))
    out = None
    for a in np.linspace(a0, a1, n):
        c = cyl_z(*h, r * math.cos(a), r * math.sin(a), w)
        out = c if out is None else out + c
    pts = [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(a0, a1, n)]
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        L = math.hypot(xb - xa, yb - ya)
        out = out + Pos((xa + xb) / 2, (ya + yb) / 2, (h[0] + h[1]) / 2) * Rot(0, 0, math.degrees(math.atan2(yb - ya, xb - xa))) * Box(L, 2 * w, h[1] - h[0])
    return out


BODY_SCREWS: list = []             # (name, start, axis, plate, servo): placed once the plates are parts
outline = box(-300, 300, -300, 300, 0, PT)          # trimmed to the cavity all round, so the shell sits on the plates' edges
bottom = Pos(0, 0, Z_BOT[0]) * outline
top = Pos(0, 0, Z_TOP[0]) * outline
for side in (1, -1):
    for key, (x, y) in body_pts.items():
        tag = ("L" if side > 0 else "R") + key[1]
        add_case(base, f"servo_{tag}_J0", (x, side * y, JZ), (0, 0, -1), long_body[key], disc=True)
        bottom = cut(bottom, cyl_z(-50, 50, x, side * y, DR + 0.6), f"servo_{tag}_J0's horn passes through to the limb")
        loc_ = sloc((x, side * y, JZ), (0, 0, -1), long_body[key])
        for k_, (hx_, hy_) in enumerate(CASE_HOLES):    # the far-end corners underneath, the near ones on top
            q = (loc_ * Pos(hx_, hy_, 0)).position
            if k_ in (2, 3):
                bottom = bottom - cyl_z(-50, 50, q.X, q.Y, 1.1) - hw.counterbore((q.X, q.Y, Z_BOT[0] + 0.65), (0, 0, 1), 0.65,
                                                                                  standard=hw.CASE)
                BODY_SCREWS.append((f"servo_{tag}_J0_screw_{k_}", (q.X, q.Y, Z_BOT[0] + 0.65), (0, 0, 1), "plate_bottom", f"servo_{tag}_J0"))
            else:
                top = top - cyl_z(-50, 50, q.X, q.Y, 1.1)
                BODY_SCREWS.append((f"servo_{tag}_J0_screw_{k_}", (q.X, q.Y, Z_TOP[1]), (0, 0, -1), "plate_top", f"servo_{tag}_J0"))
        # its two plugs stand up through the top plate; each cable goes back down through a hole beside the case
        corners = []                                    # one opening round its rear disc and both plugs
        for sk in (1, -1):
            pm = socket_point((x, side * y, JZ), (0, 0, -1), long_body[key], sk)
            corners += [(pm[0] + a_ * (PLUG[0] / 2 - 0.7), pm[1] + b_ * (PLUG[1] / 2 - 0.7), 1.5)     # 0.8 mm round it
                        for a_ in (1, -1) for b_ in (1, -1)]
        top = cut(top, xy_plate((-50, 50), corners + [(x, side * y, DR + 0.6)]),
                  f"servo_{tag}_J0's rear disc turns in it and its plugs stand up through it")
        for sk in (1, -1):
            pm = socket_point((x, side * y, JZ), (0, 0, -1), long_body[key], sk)
            sg_ = np.sign(pm[1] - side * y)
            yh = side * y + sg_ * (HOLE_IN if sg_ == -side else HOLE_OUT)
            # (2026-10-23, the user: a 3.6 mm hole no plug passes could never be threaded) a channel from the cable's
            # place into the opening round the plugs (11 mm from the axis), so the cable is laid in through that
            top = cut(top, xy_plate((-50, 50), [(pm[0], yh, CABLE_R + 0.6), (pm[0], side * y + sg_ * 10.0, CABLE_R + 0.6)]),
                      f"servo_{tag}_J0's cable back down beside the case, laid in from the plugs' opening")
        # its cable down to the limb, through the bottom plate just outside the case, close to the yaw axis: in a slit
        # open to the plate's side edge (4.9 mm out), laid in from outside before the shell goes on (the user,
        # 2026-10-23: no plug passes a 3.6 mm hole)
        ex_, ey_ = x + ARM_EXIT_D[0], side * (y + ARM_EXIT_D[1])
        if ARM_BEARINGS:                                # behind the yaw axis (ARM_EXIT), the slit straight out
            bottom = bottom - xy_plate((-50, 50), [(ex_, ey_, CABLE_R + 0.6), (ex_, ey_ + side * 16.0, CABLE_R + 0.6)])
        else:
            bottom = bottom - xy_plate((-50, 50), [(ex_, ey_, CABLE_R + 0.6),
                                                   (x + 0.6 * 9.0, side * (y + ARM_CABLE_R + 0.8 * 9.0), CABLE_R + 0.6)])
            # (toward the plate's front-outboard corner, square to its edge: straight out it left a 0.2 mm sliver)
        hw.reason(f"base_link/plate_bottom", (ex_, ey_, Z_BOT[0]), f"servo_{tag}_J0's cable down to its limb")
        if ARM_BEARINGS:
            # the yaw bearing's seat: a ring under the plate round the horn, part of the plate (2026-10-23, the user: one
            # part, not a seat on a tongue under the yaw servo's far-end screws; the plate prints upside down), the
            # outer ring pressed in, a lip over it
            zb_ = JZ + ARM_BZ[0]
            bottom = bottom + cyl_z(zb_, Z_BOT[0] + 0.5, x, side * y, ARM_SEAT_R)
            bottom = cut(bottom, cyl_z(zb_ - 1, JZ + ARM_BZ[1], x, side * y, BRG[1] / 2),
                         f"servo_{tag}_J0's yaw bearing's seat: its outer ring pressed in")
            bottom = cut(bottom, cyl_z(zb_ - 1, Z_BOT[0], x, side * y, ARM_LIP_R),
                         f"servo_{tag}_J0's horn and the bearing's inner ring turn in it (a lip over the outer ring)")
            bottom = cut(bottom, cyl_z(-50, 50, x, side * y, DR + 0.6), f"servo_{tag}_J0's horn passes through to the limb")
            outer_ = (cyl_z(zb_, JZ + ARM_BZ[1], x, side * y, BRG[1] / 2) - cyl_z(zb_ - 1, JZ + 1, x, side * y, BRG_RACES_R[1]))
            base.add(f"{tag}_J0_bearing_outer", outer_, C["horn"], mass=0.55 * BRG_G, geo="drawing", msrc="estimate",
                     bom=BRG_NAME, notes=f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g} bearing's outer ring (with its share of the "
                                         "balls), pressed into the bottom plate's seat; its inner ring slid on the "
                                         "shoulder bracket's boss")
# the shell's posts: each takes an M2 heat-set insert, a screw up through the top plate holds it, driven from below
# through a hole in the bottom plate (2026-10-25, the user: the shell comes off with the plates together). The front pair
# moved from (22, +-38), straight over the middle legs' coxas, and the rear pair from (-34, +-40), whose holes ran into the
# rear hips' cable slots (a 0.12 mm sliver), to where a driver from below clears every part, the post's column clears
# the parts on the top plate and the dome stands 10 mm or more over it (a grid search, 2 mm then 1 mm: each point's
# neighbours clear too; the rear holes 4.4 mm of plate from the slots)
SHELL_POSTS = [(32.0, 44.0), (32.0, -44.0), (-28.0, 37.0), (-28.0, -37.0)]
SHELL_DRIVER_R = 2.25                    # the bottom plate's hole under a post: the screw's head (3.73) and a 3 mm blade
J0_DRIVER_R = 8.5                        # the top plate's hole over a hanging hip: a 3 mm blade reaches the yaw horn's 4
#                                          screws (on dia 12) and its centre screw, each head (3.73) passes (2026-10-25)
REAR_J0_ROT = 23.4                       # the rear hips' yaw horn screws turned (deg): clear of the bus adapter over them
# for a driver through that hole (20-25 deg clear; 23.4 is where the horn's 8 holes, 45 deg apart, come with it seated
# 11 teeth, 158.4 deg, round its 25-tooth spline; the servo's 360 deg magnetic encoder has no end stop: the leg's zero
# moves in software)
HIP_OPENINGS = {}
if HANG:
    for side in (1, -1):
        for key in ("LM", "LR"):
            x, y = P[key]
            tag = ("L" if side > 0 else "R") + key[1]
            rot_ = REAR_J0_ROT if key == "LR" else 0.0
            # the horn and rear disc ride on the shaft: fixed to the body; the case turns with the leg
            add_discs(base, f"{tag}_J0", (x, side * y, JZ_LEG), (0, 0, 1), (0, side, 0), rot=rot_)
            # the boss between plate and horn, part of the plate (2026-10-23, the user: one part; a part of its own
            # since 2026-10-22, when on the plate it stood against the hub's bosses on the top face and the plate printed
            # on its edge with 11 g of support: now the plate's top is flat and it prints upside down). The yaw bearing's
            # inner ring slides on its BRG_PIN part, under the shoulder (a snug fit: the outer ring is pressed into the
            # coxa first, which a press on the boss as well would load through the balls)
            bottom = (bottom + cyl_z(JZ_LEG, Z_BOT[0] + 0.5, x, side * y, BRG_PIN / 2)
                      + cyl_z(JZ_LEG + BRG_Z[1] + 0.05, Z_BOT[0] + 0.5, x, side * y, BRG_SHOULDER_R))
            inner = (cyl_z(JZ_LEG + BRG_Z[0], JZ_LEG + BRG_Z[1], x, side * y, BRG_RACES_R[0])
                     - cyl_z(JZ_LEG, JZ_LEG + BRG_Z[1] + 1, x, side * y, BRG[0] / 2))
            base.add(f"{tag}_J0_bearing_inner", inner, C["horn"], mass=0.45 * BRG_G, geo="drawing", msrc="estimate",
                     bom=BRG_NAME, notes=f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g} bearing's inner ring (with its share of the "
                                         "balls), slid on the bottom plate's hip boss; the outer ring pressed into the "
                                         "coxa's seat")
            for a_ in (22.5 + rot_, 112.5 + rot_, 202.5 + rot_, 292.5 + rot_):   # the horn's screws' heads sunk
                bottom = cut(bottom, hw.counterbore((x + DISC_SCREW_R * math.cos(math.radians(a_)),   # into its top face
                                                     side * y + DISC_SCREW_R * math.sin(math.radians(a_)), Z_BOT[1] - J0_SINK),
                                                    (0, 0, -1), J0_SINK),
                             f"{tag}_J0's horn screw's head sunk 0.9 mm: an M2 x 10 then reaches 2.55 mm into the horn")
            bottom = cut(bottom, cyl_z(-50, 50, x, side * y, 2.6), f"a driver reaches {tag}_J0's horn's centre screw")
            bottom = disc_holes(bottom, "z", (x, side * y), (JZ_LEG - 1, Z_BOT[1] + 1), HORN_N, rot=rot_)
            top = cut(top, cyl_z(-50, 50, x, side * y, J0_DRIVER_R),
                      f"a driver reaches {tag}_J0's horn screws and centre screw through it, the body built")
            op, th = hip_opening(key, side)
            u_ = np.array([math.cos(th), side * math.sin(th)])
            HIP_OPENINGS[tag] = op
            # (12 x 6: the plug's 8 x 4.6 face goes through; 9 x 5.5 before, whose round ends cut its corners)
            bottom = cut(bottom, xy_plate((-50, 50), [(op[0] - 2.9 * u_[0], op[1] - 2.9 * u_[1], 3.0),
                                                      (op[0] + 2.9 * u_[0], op[1] + 2.9 * u_[1], 3.0)]),
                         f"{tag}'s cable, its plug first, down to the hanging yaw servo")
for k_, (x_, y_) in enumerate(SHELL_POSTS):        # the shell posts' screws, and the driver's way to them
    top = top - cyl_z(-50, 50, x_, y_, 1.1)
    bottom = cut(bottom, cyl_z(-50, 50, x_, y_, SHELL_DRIVER_R),
                 f"the shell's screw {k_} and a driver go up through it to the post over it")
top = cut(top, box(-28.0, 28.0, -6.0, 6.0, -50, 50), "the wires between the boards below and the Pi above")
top = cut(top, box(X1 - 16.0, X1 + 5, -25.0, 25.0, -50, 50), "the face's boards lean back through here")   # 1.2 mm
                                                   # of plate left beside the front plugs' openings
plate_note = "2 mm PLA; the six body servos screw to it by their case corners and space the two plates 23 mm apart"
base.add("plate_bottom", bottom, C["plate"], printable=True, notes=plate_note)
base.add("plate_top", top, C["plate"], printable=True, notes=plate_note)
for nm_, st_, ax_, pl_, sv_ in BODY_SCREWS:
    hw.place_screw(base, nm_, st_, ax_, 6, [pl_], sv_, min_engagement=2.95, color=C["horn"], standard=hw.CASE,
                   note="ISO 14580 M2 x 6 through the plate into the body servo's corner hole")
if HANG:                                           # the hanging yaw horns: down through the plate and its bosses
    for side in (1, -1):
        for key in ("LM", "LR"):
            x, y = P[key]
            tag = ("L" if side > 0 else "R") + key[1]
            joint_screws(base, "plate_bottom", f"{tag}_J0", "z", (x, side * y), JZ_LEG, 1, horn=Z_BOT[1] - J0_SINK - JZ_LEG,
                         rot=REAR_J0_ROT if key == "LR" else 0.0)

# ---- between the plates (23 mm): the battery at the back, the hub in front of it with its sockets on its two side
# edges (the user, 2026-10-21: the hub nearer the middle for shorter cables, the battery's weight further back);
# the 5 V regulator on the top plate. The battery is Hiwonder's 2S 2200 mAh pack with its own protection board, so
# there is no fuse (the user's parts list, 2026-10-21)
STANDOFF = (5.0, 6.0, 5.0, 3.0)                            # M2.5 hex standoff, male-female: body, stud, across flats,
# female thread's depth (the GeeekPi kit's 5 + 6 mm size, the user 2026-10-23, which owns one; drawn to Wuerth 971050154's
# published size, the same: RS lists 5 mm across flats and a 3 mm hole, no STEP found)
HZ = GAP_Z[0] + STANDOFF[0]                                # the hub on two standoffs (2026-10-23: printed 2.5 mm bosses before,
                                                           # the bottom plate's only features on its top face)
BAT = (69.5, 37.0, 19.0)                                   # Hiwonder 7.4 V 2200 mAh 10C 2S, 69.5 x 37 x 19 (listing)
BAT_X = (-77.0, -77.0 + BAT[0])                            # against its rear stop at the bottom plate's back
HUB = (BAT_X[1] + 2.4 + 6.0, BAT_X[1] + 2.4 + 6.0 + 28.0)   # x span: 6 mm past the battery's front stop for its leads'
HUB_HW = 26.0                                              # bend; 28 x 52, 14 x 26 pitches of the 2.0 mm grid, cut from
HUB_GRID = 2.0                                             # the 6 x 8 cm board along hole lines (2026-10-27: 26 x 52 before,
# which put the headers off the grid): its edges through hole centres, so its holes are at HUB[0] + 2 i, -HUB_HW + 2 j
HUB_HOLES = [(HUB[0] + 14.0, 12.0), (HUB[0] + 14.0, -12.0)]   # M2.5 into the standoffs: 2.7 mm drilled on a grid hole,
                                                              # inside the headers' backs (16.3 from the middle)
_hub = box(*HUB, -HUB_HW, HUB_HW, HZ, HZ + 1.6)
for (hx_, hy_) in HUB_HOLES:
    _hub = _hub - cyl_z(HZ - 1, HZ + 3, hx_, hy_, 1.35)
base.add("hub_board", _hub, C["perf"], mass=4.5, geo="drawing", msrc="estimate",
         bom="hub", notes="Hub: 2.0 mm-pitch perfboard cut to 28 x 52 mm (14 x 26 pitches, along hole lines, from the "
                          "6 x 8 cm board)")
# six TE 292253-3 right-angle headers, three along each side edge facing out, each limb's cable leaving toward it: rear
# leg, middle leg, arm from back to front. In TE's model the header seats on the board by its face y = 0, its tails go
# down (-y) through the board at z -2.0, and its pins (x -1.7, 0.3, 2.3 at y 2.1) run along +z, the way the plug goes
# on: turned so it lies on the board facing out (2026-10-27: it stood on its end, the board through its housing and the
# plug drawn on its tails). On the grid: its tails in the 4th row in from the side edge (its front 0.9 inside the
# edge), its middle pin on a hole, the headers 10 mm apart (8.5 before, off the grid; at 8 the 8 mm plugs would touch)
HUB_TAIL_IN = 4 * HUB_GRID                         # the headers' tail rows from the side edges
HUB_PIN_Z = HZ + 1.6 + 2.1                         # the pins' height, 2.1 over the board
HUB_SOCK = {}                                      # k -> (middle pin's x, side): 0-2 right (rear, middle, arm), 3-5 left


def hub_at(k):
    """Header k's placement: TE's model on the board, its pins' root 2.0 out from its tails, its middle pin on xk."""
    xk, side = HUB_SOCK[k]
    return (Pos(xk + 0.3 * side, side * (HUB_HW - HUB_TAIL_IN + 2.0), HZ + 1.6) * Rot(0, 0, 180 if side > 0 else 0)
            * Rot(90, 0, 0))


for side, keys in ((-1, ("LR", "LM", "LF")), (1, ("LF", "LM", "LR"))):
    for key in keys:
        k = {"LF": 2, "LM": 1, "LR": 0}[key] if side < 0 else {"LF": 3, "LM": 4, "LR": 5}[key]
        HUB_SOCK[k] = (HUB[0] + {"LR": 4.0, "LM": 14.0, "LF": 24.0}[key], side)
        base.add(f"hub_socket_{k}", hub_at(k) * TE_HEADER, C["plug"], mass=0.4, geo="datasheet", msrc="estimate",
                 bom="hub_socket", notes="TE 292253-3, 2.0 mm 3-pin right-angle header (TE's model), lying on the board "
                                         "facing out over its side edge, its tails through the grid's holes")
        # mated, in the header's frame: TE 179228-3 turned about y (its contacts at x -2.3, -0.3, 1.7 onto the pins),
        # on the header's floor between its end walls (its key tab in the floor's slot), its face on the pins' root
        base.add(f"hub_plug_{k}", hub_at(k) * Pos(0, 3.1, 0) * Rot(0, 180, 0) * TE_PLUG, C["plug"],
                 mass=0.4, geo="datasheet", msrc="estimate", bom="servo_plug",
                 notes="the plug of a limb's cable on the hub's header")


def hub_end(k):
    """Where a cable leaves the back of its plug on the hub's header k."""
    xk, side = HUB_SOCK[k]
    return np.array([xk, side * (HUB_HW - HUB_TAIL_IN + 2.0 + PLUG[2] + 2.4), HUB_PIN_Z])


_cap = hw.vendor_model("drawn/nichicon-8x16-lead.step") & box(-10, 10, -1, 15.6, -10, 10)   # the can
base.add("hub_capacitor", Pos(HUB[0] + 6.0, -8.0, HZ + 1.6 + 4.0) * _cap, C["servo"], mass=1.5, geo="datasheet",
         msrc="estimate", bom="cap", notes="1000 uF 16 V low-ESR in an 8 x 16 mm can (the listing's), lying; Nichicon's "
                                           "model of the case, its straight leads left off (they bend down to the board)")
base.add("battery", box(*BAT_X, -BAT[1] / 2, BAT[1] / 2, GAP_Z[0], GAP_Z[0] + BAT[2]), C["cell"], mass=105.0,
         geo="drawing", msrc="datasheet", bom="battery",
         notes="Hiwonder 7.4 V 2200 mAh 10C 2S Li-ion with its protection board (overcharge, over-current, over-discharge, "
               "short circuit), 69.5 x 37 x 19 mm, 105 g (listing); its output and DC charging leads out of its front end, "
               "the SM-2P output plug swapped for an XT30")
# held between the plates (2026-10-23, the user: no strap in the BOM, and its slots had ended up round the pack's front
# end only): the stops front and back with side arms 8 mm along it, 0.3 mm clear (the front one on +y only: the XT30
# pair lies beside the pack's front end on -y); a 5 mm EVA foam pad under
# the top plate presses it down (4 mm between the pack and the plate: 1 mm of squeeze)
_arms = lambda x0_, x1_: (box(x0_, x1_, BAT[1] / 2 + 0.3, BAT[1] / 2 + 1.9, GAP_Z[0], GAP_Z[0] + 8.0)   # noqa: E731
                          + box(x0_, x1_, -BAT[1] / 2 - 1.9, -BAT[1] / 2 - 0.3, GAP_Z[0], GAP_Z[0] + 8.0))
base.add("battery_stop_rear", box(BAT_X[0] - 2.4, BAT_X[0], -BAT[1] / 2 - 1.9, BAT[1] / 2 + 1.9, GAP_Z[0], GAP_Z[0] + 8.0)
         + _arms(BAT_X[0] - 0.01, BAT_X[0] + 8.0), C["joint"], printable=True,
         notes="PLA: the battery's rear stop on the bottom plate, two side arms along the pack")
base.add("battery_stop_front", box(BAT_X[1], BAT_X[1] + 2.4, -BAT[1] / 2 - 2.4, BAT[1] / 2 + 2.4, GAP_Z[0], GAP_Z[0] + 8.0)
         - box(BAT_X[1] - 1, BAT_X[1] + 3, -10, 10, GAP_Z[0] + 1.0, GAP_Z[0] + 9)
         + box(BAT_X[1] - 8.0, BAT_X[1] + 0.01, BAT[1] / 2 + 0.3, BAT[1] / 2 + 1.9, GAP_Z[0], GAP_Z[0] + 8.0),
         C["joint"], printable=True,
         notes="PLA: the battery's front stop on the bottom plate (its leads pass through the gap), a side arm along the "
               "pack on the +y side (the XT30 pair lies on the other)")
base.add("battery_pad", box(BAT_X[0] + 6.0, BAT_X[1] - 6.0, -BAT[1] / 2 + 4.0, BAT[1] / 2 - 4.0, GAP_Z[0] + BAT[2], Z_TOP[0]),
         C["servo"], mass=0.8, geo="drawing", msrc="estimate", bom="foam",
         notes="5 mm EVA foam pad cut 57 x 29 mm, stuck under the top plate, squeezed to 4 mm on the battery (mass an "
               "estimate)")
# the XT30 pair (the battery's female on the hub's male pigtail: the off switch) beside the battery's front end
XT_Y, XT_Z, XT_E = -25.0, GAP_Z[0] + 0.5 + 2.7, 5.0   # the pair's axis; how far the female goes into the male (estimate)
XT_X = BAT_X[1] - 14.0
_xm = Location(Plane(origin=(XT_X, XT_Y, XT_Z), x_dir=(0, 1, 0), z_dir=(1, 0, 0))) * \
    hw.vendor_model("drawn/xt30u-m.step")                                  # its mating end (z +6.8) forward
_xf = Location(Plane(origin=(XT_X + 13.0 - XT_E, XT_Y, XT_Z), x_dir=(0, 0, 1), z_dir=(-1, 0, 0))) * \
    hw.vendor_model("drawn/xt30u-f.step")                                  # its mating end (z +6.0) back, into the male
base.add("xt30_pair", Compound(children=[_xm, _xf]), C["perf"], mass=6.0, geo="datasheet",
         msrc="estimate", bom="xt30", notes="XT30U male and female mated (Amass's XT30U, drawn from its sizes: tools/drawn_parts.py), "
                                             "lying beside the battery; their pigtails' wires not drawn")
_ubec = hw.vendor_model("drawn/hobbywing-ubec-3a.step")                 # its body
base.add("ubec", Pos(46.0, 0.5, ZT + 0.5) * _ubec, C["servo"], mass=14.0, geo="datasheet", msrc="estimate", bom="ubec",
         notes="Hobbywing UBEC 3A, drawn as its 24 x 43 x 8 body (tools/drawn_parts.py; its input wires and "
               "output lead left off: they are flexible), jumper on 5 V; on the top plate in front of the Pi, foam "
               "tape and a cable tie")
# the cables from the hub to the six body servos' inner sockets, and from their outer sockets down to the limbs: the
# plugs stand up out of each servo's top face (its rear face) through the top plate; each cable bends over and goes
# back down beside the case through its own hole
WIRE_UP = 2.1                                      # the wires leave a plug and bend at this height over its end
BODY_CENTRELINES: list = []
ARM_BODY_LEN = {}                                  # the arm yaw servo's cable to its limb: its length inside the body
for side in (1, -1):
    for k, (key, (x, y)) in enumerate(body_pts.items()):
        tag = ("L" if side > 0 else "R") + key[1]
        face, out, lng = (x, side * y, JZ), (0, 0, -1), long_body[key]
        si = side if lng[0] < 0 else -side          # the socket toward the body's middle
        ends = {}
        for nm, sk in (("in", si), ("out", -si)):
            p0 = socket_point(face, out, lng, sk)
            d = unit(socket_point(face, out, lng, sk, 1.0) - p0)
            toward = np.array([0.0, np.sign(p0[1] - side * y), 0.0])
            add_plug(base, f"{tag}_J0_{nm}", p0, d, lng, toward, run=2.5, rise=WIRE_UP)
            top_end = p0 + d * (PLUG[2] + WIRE_UP) + toward * 2.5
            hole = np.array([p0[0], side * y + toward[1] * (HOLE_IN if toward[1] == -side else HOLE_OUT), top_end[2]])
            ends[nm] = (top_end, hole)
        # to the hub: down beside the case's inner face to the hub's pins' height, back along the body to its own
        # header on the hub's side edge, and into it from outside
        hk = {"LF": 3, "LM": 4, "LR": 5}[key] if side > 0 else {"LF": 2, "LM": 1, "LR": 0}[key]
        he = hub_end(hk)
        te, ho = ends["in"]
        out_y = he[1] + side * 7.0                   # 7 mm outside the plug's end: the turns into it at 3.4 mm
        pts = [te, ho, (ho[0], ho[1], he[2] + 3.0), (he[0] + 7.0, ho[1], he[2]), (he[0] + 7.0, out_y, he[2]),
               (he[0], out_y, he[2]), he]          # (back along inside the servo's inner face, then out round the
        # plug and into it from outside: straight out it ran through the case, a tight turn grazed the plugs)
        cab, L = tube(pts)
        BODY_CENTRELINES.append(("base_link", f"cable_hub_{tag}", list(TUBE_PATH)))
        base.add(f"cable_hub_{tag}", cab, C["wire"], mass=L * CABLE_G_PER_MM, geo="design", msrc="estimate",
                 bom="servo_cable", notes=f"servo cable, hub to servo_{tag}_J0 ({L:.0f} mm drawn; the 15 cm cable's rest tied)")
        # to the limb: down beside the case's outer face, under the bottom plate beside the yaw axis
        te, ho = ends["out"]
        ex_, ey_ = x + ARM_EXIT_D[0], side * (y + ARM_EXIT_D[1])
        pts = [te, ho, (ho[0], ho[1], GAP_Z[0] + 8.0), (ex_, ey_, GAP_Z[0] + 5.0),
               (ex_, ey_, JZ + ARM_DROP if ARM_BEARINGS else Z_BOT[0] - 0.6)]   # (with the bearings: on under the seat's
        # tongue, where the shoulder's free span takes over: a piece turning with the shoulder there met the tongue)
        cab, L = tube(pts)
        BODY_CENTRELINES.append(("base_link", f"cable_{tag}_in_body", list(TUBE_PATH)))
        base.add(f"cable_{tag}_in_body", cab, C["wire"], mass=L * CABLE_G_PER_MM, geo="design", msrc="estimate",
                 bom="servo_cable", notes=f"servo cable from servo_{tag}_J0 down to its limb, inside the body")
        ARM_BODY_LEN[tag] = L                       # (counted in the limb cable's length: it was left out, 2026-10-23)
LEG_BODY_LEN = {}                                  # the hub's cable to a hanging leg: its length inside the body
if HANG:
    for side in (1, -1):
        for key in ("LM", "LR"):
            tag = ("L" if side > 0 else "R") + key[1]
            hk = {"LM": 4, "LR": 5}[key] if side > 0 else {"LM": 1, "LR": 0}[key]
            he = hub_end(hk)
            op = HIP_OPENINGS[tag]
            # from the hub's side header straight out, across to over the bottom plate's opening at its own height
            # (the rear legs' higher, over the middle legs'), and down through it to the hanging yaw servo
            lane_z = {"LM": he[2], "LR": 6.0}[key]
            pts = [he, he + (0, side * 4.0, 0), (op[0], op[1], lane_z), (op[0], op[1], Z_BOT[0] - 0.6)]
            cab, L = tube(pts)
            BODY_CENTRELINES.append(("base_link", f"cable_{tag}_in_body", list(TUBE_PATH)))
            base.add(f"cable_{tag}_in_body", cab, C["wire"], mass=L * CABLE_G_PER_MM, geo="design", msrc="estimate",
                     bom="servo_cable", notes=f"servo cable from the hub down to {tag}'s hanging yaw servo, inside the body")
            LEG_BODY_LEN[tag] = L
# the bus adapter, Waveshare's model (board 42 x 33), on the top plate behind the Pi (the user, 2026-10-16): its
# servo-port lead goes down through the top plate's slot to the hub, its UART wires to the Pi
AD = hw.vendor_model("drawn/waveshare-bus-servo-adapter-a.step")
_ad_bb = AD.bounding_box()
AD_X, AD_Y = (-71.5, -71.5 + 33.0), (-19.0, 23.0)          # turned: 33 along x, 42 across, clear of the fuse window
                                                           # and of the rear hip servo's inner cable
base.add("bus_adapter", Pos(AD_X[1] + _ad_bb.min.Y, AD_Y[0] - _ad_bb.min.X, ZT + 1.0 - _ad_bb.min.Z) * Rot(0, 0, 90) * AD,
         C["pcb"], mass=9.0, geo="datasheet", msrc="estimate", bom="adapter",
         notes="Waveshare Bus Servo Adapter (A), Waveshare's STEP, on 1 mm bosses; its USB-C reachable with the shell off")
base.add("wiring_body", box(-40, 40, -14, 14, GAP_Z[1] - 2.0, GAP_Z[1] - 0.5), C["misc"], mass=14.0, geo="placeholder",
         msrc="estimate", notes="Power and signal wires in the body (18 and 26 AWG, heat-shrink), lumped")

# ---- above the top plate: the Pi with its bonnet, the 5 V regulator
PI_ZERO = P["PI"] == "Zero"
PI_HOLES: list = []
PI_W, PI_D = (65.0, 30.0) if PI_ZERO else (65.0, 56.0)
PI_X = (-34.0, -34.0 + PI_W)
PZ = ZT + 5.5                                              # on 5.5 mm standoffs: the body servos' plugs and cables pass under its edge
if PI_ZERO:
    base.add("pi", Pos(PI_X[0], -PI_D / 2, PZ) * hw.vendor_model("drawn/raspberry-pi-zero-2-w.step"), C["pcb"], mass=11.0,
             geo="datasheet", msrc="datasheet", bom="pi_zero",
             notes="Raspberry Pi Zero 2 WH, drawn from Raspberry Pi's drawing (tools/drawn_parts.py): its header "
                   "along +y, its sockets along -y")
    BON_Y = (-PI_D / 2, PI_D / 2)
else:
    pi = Pos(PI_X[0], -PI_D / 2, PZ) * hw.vendor_model("drawn/raspberry-pi-3-model-a-plus.step")
    PI_HOLES = [(PI_X[0] + 3.5, sy * (PI_D / 2 - 3.5)) for sy in (1, -1)] + [(PI_X[0] + 61.5, sy * (PI_D / 2 - 3.5)) for sy in (1, -1)]
    base.add("pi", pi, C["pcb"], mass=29.0, geo="datasheet", msrc="datasheet", bom="pi",
             notes="Raspberry Pi 3 A+ (65 x 56 board, 29 g), drawn from Raspberry Pi's drawing (tools/drawn_parts.py): its header "
                   "along +y, USB-A at +x")
    BON_Y = (PI_D / 2 - 30.0, PI_D / 2)
BZ = PZ + (1.4 if PI_ZERO else 1.5) + 2.5 + 8.5            # the bonnet on the header (board, 2.5 base, 8.5 socket)
base.add("bonnet", box(*PI_X, *BON_Y, BZ, BZ + 1.6), C["pcb"], mass=6.0, geo="drawing", msrc="estimate", bom="bonnet",
         notes="Adafruit Perma Proto Bonnet Mini (3203), Pi Zero size, on the Pi's header")
_imu = hw.vendor_model("adafruit/4754-bno085.step")
base.add("imu", Pos(PI_X[0] + 3.0, BON_Y[0] + 3.0, BZ + 1.6 + 1.0) * _imu, C["pcb"], mass=3.0, geo="datasheet",
         msrc="estimate", bom="imu", notes="Adafruit BNO085 (4754), Adafruit's STEP, soldered on the bonnet by its pins")
_amp = hw.vendor_model("adafruit/3006-max98357.step")
base.add("amp", Pos(PI_X[0] + 34.0, BON_Y[0] + 5.0, BZ + 1.6 + 1.0) * _amp, C["pcb"], mass=1.2, geo="datasheet",
         msrc="estimate", bom="amp", notes="MAX98357A board (Adafruit 3006 outline), Adafruit's STEP, on the bonnet")
# ---- the boards' mounts (the user, 2026-10-17: every component supported in the body): printed standoffs and bosses
# on the plates, M2 and M2.5 screws tapped into them
_ad_loc = Pos(AD_X[1] + _ad_bb.min.Y, AD_Y[0] - _ad_bb.min.X, ZT + 1.0 - _ad_bb.min.Z) * Rot(0, 0, 90)
AD_HOLES = [((_ad_loc * Pos(hx_, hy_, 0)).position.X, (_ad_loc * Pos(hx_, hy_, 0)).position.Y)
            for hx_, hy_ in ((2.5, 2.5), (2.5, 30.5), (39.5, 2.5), (39.5, 30.5))]     # its four dia 2.5 holes (Waveshare's model)
AD_BOARD_Z = ZT + 1.0 - _ad_bb.min.Z - 1.6       # the adapter's board underside (its pins hang 2 mm below it)
AD_SCREWED = (0, 1, 2)             # the fourth hole's corner rests on its boss unscrewed: a part on the board beside it
                                   # leaves no room for an M2 head (dia 3.8; 5.3 mm3 into it, 2026-10-17)
_top = [it for it in base.items if it.name == "plate_top"][0]
_bot = [it for it in base.items if it.name == "plate_bottom"][0]
mounts_top = None
for (hx_, hy_) in PI_HOLES:                      # 4 mm standoffs under the Pi
    b_ = cyl_z(ZT - 0.01, PZ, hx_, hy_, 3.0)
    mounts_top = b_ if mounts_top is None else mounts_top + b_
for (hx_, hy_) in AD_HOLES:                      # bosses under the adapter's board
    b_ = cyl_z(ZT - 0.01, AD_BOARD_Z, hx_, hy_, 3.0)
    mounts_top = b_ if mounts_top is None else mounts_top + b_
_top.solid = _top.solid + mounts_top
for (hx_, hy_) in PI_HOLES:
    _top.solid = _top.solid - hw.tap_hole((hx_, hy_, PZ), (0, 0, -1), PZ - Z_TOP[0], size="M2.5-0.45")
for k_, (hx_, hy_) in enumerate(AD_HOLES):
    if k_ in AD_SCREWED:
        _top.solid = _top.solid - hw.tap_hole((hx_, hy_, AD_BOARD_Z), (0, 0, -1), AD_BOARD_Z - Z_TOP[0])
_top.solid.color, _top.solid.label = _top.color, _top.name
_hex = Polygon(*[(STANDOFF[2] / math.sqrt(3) * math.cos(math.radians(30 + 60 * k_)),
                   STANDOFF[2] / math.sqrt(3) * math.sin(math.radians(30 + 60 * k_))) for k_ in range(6)], align=None)
from bd_warehouse.fastener import HexNut  # noqa: E402
for k_, (hx_, hy_) in enumerate(HUB_HOLES):      # the hub's standoffs: their studs down through the plate, a nut under it
    _bot.solid = _bot.solid - hw.bore("base_link/plate_bottom", cyl_z(-50, 50, hx_, hy_, 1.45),
                                      "the hub's standoff's M2.5 stud through the plate")
    so_ = (Pos(hx_, hy_, Z_BOT[1]) * extrude(_hex, STANDOFF[0])
           - cyl_z(HZ - STANDOFF[3], HZ + 1, hx_, hy_, 1.0) + cyl_z(Z_BOT[1] - STANDOFF[1], Z_BOT[1] + 0.01, hx_, hy_, 1.25))
    base.add(f"hub_standoff_{k_}", so_, C["horn"], mass=0.9, geo="drawing", msrc="estimate", bom="standoff",
             notes="M2.5 x 5 + 6 mm brass hex standoff, male-female (the GeeekPi kit's): its stud through the bottom plate")
    base.add(f"hub_standoff_nut_{k_}", Pos(hx_, hy_, Z_BOT[0] - 2.0) * HexNut("M2.5-0.45", "iso4032"), C["horn"], mass=0.25,
             geo="datasheet", msrc="estimate", bom="nut M2.5", notes="ISO 4032 M2.5 nut on the standoff's stud under the plate")
_bot.solid.color, _bot.solid.label = _bot.color, _bot.name
for k_, (hx_, hy_) in enumerate(PI_HOLES):
    hw.place_screw(base, f"pi_screw_{k_}", (hx_, hy_, PZ + (1.4 if PI_ZERO else 1.5)), (0, 0, -1), 6, ["pi"], "plate_top",
                   size="M2.5-0.45",
                   min_engagement=3.75, color=C["horn"], note="ISO 14580 M2.5 x 6 through the Pi into its standoff")
for k_, (hx_, hy_) in [(k_, h_) for k_, h_ in enumerate(AD_HOLES) if k_ in AD_SCREWED]:
    hw.place_screw(base, f"adapter_screw_{k_}", (hx_, hy_, AD_BOARD_Z + 1.6), (0, 0, -1), 6, ["bus_adapter"], "plate_top",
                   min_engagement=3.0, color=C["horn"], note="ISO 14580 M2 x 6 through the adapter into its boss")
for k_, (hx_, hy_) in enumerate(HUB_HOLES):
    hw.place_screw(base, f"hub_screw_{k_}", (hx_, hy_, HZ + 1.6), (0, 0, -1), 4, ["hub_board"], f"hub_standoff_{k_}",
                   size="M2.5-0.45", min_engagement=2.0, color=C["horn"],
                   note="ISO 14580 M2.5 x 4 through the hub board into its standoff's 3 mm thread")
log("body: plates, servos, electronics")


# ---- shell: Mini's carapace, a rounded dome from the bottom plate up over the Pi; the face leans back 20 deg
def carapace(x0, x1, hy, z0, zg, z1, rc, face_x, z_face, tilt):
    xc, hl = (x0 + x1) / 2, (x1 - x0) / 2
    zs = sorted({z0, (z0 + zg) / 2, zg, z_face, (z_face + zg) / 2}
                | {zg + f * (z1 - zg) for f in (0.3, 0.55, 0.75, 0.88, 0.96, 1.0)})
    secs = []
    for z in zs:
        if z <= zg:
            sc = 1 - 0.035 * ((zg - z) / (zg - z0)) ** 2
        else:
            sc = (1 - min((z - zg) / (z1 - zg), 0.985) ** 2.4) ** (1 / 2.4)
        back = xc - hl * sc
        front = min(xc + hl * sc, face_x - max(0.0, z - z_face) * math.tan(tilt))
        w, h = front - back, 2 * hy * sc
        secs.append(Pos((back + front) / 2, 0, z) * RectangleRounded(w, h, min(rc * sc, 0.45 * w, 0.45 * h)))
    return loft(secs)


# hanging hips: the shell a crab's outline (the user, 2026-10-20, analysis/crab_body_concept.py): its corners (x, y,
# radius), front to back, the left side; widest at x +25, the front narrowing to the face, the sides straight back to
# the rear corners; the front shoulder clears the arms' yaw servos and their cables by 3 mm or more
CRAB_OUTLINE = [(None, 48.0, 10.0), (60.0, 64.0, 20.0), (25.0, 67.0, 40.0), (-64.0, 50.0, 16.0), (None, 34.0, 10.0)]


def crab_outline_pts(x_front, x_back, step=6.0, inset=0.0):
    """The outline as points round it (anticlockwise): its polygon with each corner an arc, the front and back corners
    at x_front and x_back; `inset` mm in all round (each side moved in, each corner's radius less as much)."""
    half = [(x_front if x is None and i == 0 else x_back if x is None else x, y, r)
            for i, (x, y, r) in enumerate(CRAB_OUTLINE)]
    poly = half + [(x, -y, r) for (x, y, r) in reversed(half)]
    V = np.array([(x, y) for x, y, _ in poly])
    if inset:
        k = len(V)
        area = 0.5 * np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1])
        sg = 1.0 if area > 0 else -1.0                     # inward normals: to the left of each side if anticlockwise
        Vn = []
        for i in range(k):
            a, p_, b = V[i - 1], V[i], V[(i + 1) % k]
            t1, t2 = (p_ - a) / np.linalg.norm(p_ - a), (b - p_) / np.linalg.norm(b - p_)
            n1, n2 = sg * np.array([-t1[1], t1[0]]), sg * np.array([-t2[1], t2[0]])
            Vn.append(p_ + (n1 + n2) / (1 + n1 @ n2) * inset)
        V = np.array(Vn)
        poly = [(x, y, max(0.5, r - inset)) for (x, y), (_, _, r) in zip(V, poly)]
    pts = []
    k = len(V)
    for i in range(k):
        p_, a, b = V[i], V[i - 1], V[(i + 1) % k]
        r = poly[i][2]
        u, w = (a - p_) / np.linalg.norm(a - p_), (b - p_) / np.linalg.norm(b - p_)
        hang_ = math.acos(np.clip(u @ w, -1, 1)) / 2
        t = r / math.tan(hang_)
        c = p_ + (u + w) / np.linalg.norm(u + w) * (r / math.sin(hang_))
        s0, s1 = p_ + u * t, p_ + w * t
        a0, a1 = math.atan2(*(s0 - c)[::-1]), math.atan2(*(s1 - c)[::-1])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        for f in np.linspace(0, 1, max(3, int(abs(da) * r / step) + 2)):
            pts.append(c + r * np.array([math.cos(a0 + f * da), math.sin(a0 + f * da)]))
        nxt = V[(i + 1) % k]                     # points along the straight side to the next corner
        q0 = p_ + w * t
        L_side = np.linalg.norm(nxt - p_) - t
        for f in np.arange(step, L_side - step, step) / max(L_side, 1e-9):
            pts.append(q0 + (nxt - q0) * f)
    pts = np.array(pts)
    keep = [0]
    for i in range(1, len(pts)):                 # no two points closer than 1 mm (the spline would kink)
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1.0:
            keep.append(i)
    pts = pts[keep]
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    return pts if area > 0 else pts[::-1]


def crab_carapace(x0, x1, z0, zg, z1, face_x, z_face, tilt, inset=0.0, below=0.0):
    """carapace() on the crab's outline: the same sections (straight-ish below the top plate, rounding in over the dome),
    each the outline scaled about the body's middle, lofted as smooth splines; the face cut leaning back. inset: the
    inside surface (the outline that much in, the top that much down, the face that much back; OpenCascade's offset of
    these spline faces made solids that cut wrongly), `below` mm of it straight on under its rim."""
    from build123d import Face, Spline, Wire
    xc = (x0 + x1) / 2
    base_pts = crab_outline_pts(x1, x0, inset=inset)
    z1 = z1 - inset
    zs = sorted({z0, (z0 + zg) / 2, zg, z_face, (z_face + zg) / 2}
                | {zg + f * (z1 - zg) for f in (0.3, 0.55, 0.75, 0.88, 0.96, 1.0)})
    secs = []
    for z in zs:
        if z <= zg:
            sc = 1 - 0.035 * ((zg - z) / (zg - z0)) ** 2
        else:
            sc = (1 - min((z - zg) / (z1 - zg), 0.985) ** 2.4) ** (1 / 2.4)
        q = np.c_[xc + (base_pts[:, 0] - xc) * sc, base_pts[:, 1] * sc]
        for zz in ((z - below, z) if (below and z == z0) else (z,)):
            edge = Spline(*[(float(a), float(b), float(zz)) for a, b in q], periodic=True)
            secs.append(Face(Wire([edge])))
    body = loft(secs)
    fn = np.array([math.cos(tilt), 0.0, math.sin(tilt)])
    o = np.array([face_x, 0.0, z_face]) - fn * inset
    cutter = Location(Plane(origin=tuple(o), x_dir=(0, 1, 0), z_dir=tuple(fn))) * Pos(0, 0, 200) * Box(600, 600, 400)
    return body - cutter


def mirrored_whole(half):
    left = half & box(-300, 300, 0, 300, -300, 300)
    return left + mirror(left, about=Plane.XZ)


ST = P["SHELL_T"]
XS0, XS1, HY = X0 - 3.0, X1 + 9.0, YH + 3.0
ZS0, ZG, ZS1 = Z_BOT[0] - 0.5, Z_TOP[0], ZT + P["SHELL_TOP"]
TILT = math.radians(P["FACE_TILT"])
ZF = ZS0 + P["FACE_FOOT"]
FN = np.array([math.cos(TILT), 0.0, math.sin(TILT)])
FV = np.array([-math.sin(TILT), 0.0, math.cos(TILT)])
FU = np.array([0.0, 1.0, 0.0])
FACE0 = np.array([XS1, 0.0, ZF])


def face_pt(u, v, depth=0.0):
    return FACE0 + u * FU + v * FV - depth * FN


def face_frame(u, v, depth=0.0):
    return frame_loc(face_pt(u, v, depth), FU, FN)


def face_cyl(u, v, d0, d1, r):
    return face_frame(u, v, d1) * Pos(0, 0, (d1 - d0) / 2) * Cylinder(r, abs(d1 - d0))


def face_box(u0, u1, v0, v1, d0, d1):
    return face_frame((u0 + u1) / 2, (v0 + v1) / 2, d1) * Pos(0, 0, (d1 - d0) / 2) * Box(abs(u1 - u0), abs(v1 - v0), abs(d1 - d0))


outer_body = (crab_carapace(XS0, XS1, ZS0, ZG, ZS1, XS1, ZF, TILT) if HANG
              else carapace(XS0, XS1, HY, ZS0, ZG, ZS1, 20.0, XS1, ZF, TILT))
if HANG:                                           # the inside lofted as the outside is, inset by the wall
    _inner = crab_carapace(XS0, XS1, ZS0, ZG, ZS1, XS1, ZF, TILT, inset=ST, below=3.0)

    def _face_flat_edges(solid, depth):
        """The edges round a body's flat face cut at `depth` behind the face plane."""
        from build123d import GeomType
        o_ = face_pt(0, 0, depth)
        for f_ in solid.faces():
            if (f_.geom_type == GeomType.PLANE and abs(float(np.dot(tuple(f_.normal_at()), FN)) - 1) < 1e-6
                    and abs(float(np.dot(np.array(tuple(f_.center())) - o_, FN))) < 1e-4):
                return f_.edges()
        raise RuntimeError("the face's flat face not found")

    def _face_outline(solid, depth, n=96):
        """The flat face cut at `depth` behind the face plane: n points round its outline, evenly by length, in face
        coordinates (u, v), counter-clockwise; their outward normals in the face plane; and the interior angle at each
        between the flat and the dome (rad)."""
        from build123d import GeomType
        o_ = face_pt(0, 0, depth)
        flat = next(f_ for f_ in solid.faces() if f_.geom_type == GeomType.PLANE
                    and abs(float(np.dot(tuple(f_.normal_at()), FN)) - 1) < 1e-6
                    and abs(float(np.dot(np.array(tuple(f_.center())) - o_, FN))) < 1e-4)
        wire_ = flat.outer_wire()
        dense = np.array([tuple(wire_.position_at(t_)) for t_ in np.linspace(0, 1, 3000, endpoint=False)])
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.roll(dense, -1, 0) - dense, axis=1))]
        at = np.linspace(0, cum[-1], n, endpoint=False)
        pts = np.array([np.interp(at, cum, np.r_[dense[:, k], dense[0, k]]) for k in range(3)]).T
        uv = np.c_[(pts - o_) @ FU, (pts - o_) @ FV]
        if np.sum(uv[:, 0] * np.roll(uv[:, 1], -1) - np.roll(uv[:, 0], -1) * uv[:, 1]) < 0:
            pts, uv = pts[::-1], uv[::-1]
        tg = np.roll(uv, -1, 0) - np.roll(uv, 1, 0)
        nrm = np.c_[tg[:, 1], -tg[:, 0]] / np.linalg.norm(tg, axis=1)[:, None]
        domes = [f_ for f_ in solid.faces() if not f_.is_same(flat)
                 and any(e_.is_same(x_) for e_ in flat.edges() for x_ in f_.edges())]
        theta = []
        for p_ in pts:
            f_ = domes[0] if len(domes) == 1 else min(domes, key=lambda d_: d_.distance_to(tuple(p_)))
            theta.append(math.pi - math.acos(np.clip(np.dot(tuple(f_.normal_at(tuple(p_))), FN), -1, 1)))
        return uv, nrm, np.array(theta)

    BEVEL_BACK = 1.15                              # the bevel aimed 15 % further back along the dome than on the flat:
    # the dome curves in from its direction at the crease, so a bevel aimed 4 back along that direction met the dome
    # short of where the round touches it and left sliver faces of the round behind it

    def _face_bevel(solid, cut, c, D=7.0):
        """The solid (its face's crease already rounded) with a bevel cut back into the round: at each point of the
        outline (`cut`: the outside's _face_outline, taken before the round) the line from c (per point) inside the
        crease on the flat to BEVEL_BACK c back along the dome, extended both ways, lofted round (ruled: straight)."""
        uv, nrm, theta = cut
        slope = (1 - BEVEL_BACK * np.cos(theta)) / (BEVEL_BACK * np.sin(theta))
        o_ = face_pt(0, 0, 0.0)

        def ring(g_, d_):
            p2 = uv + nrm * g_[:, None]
            p3 = o_ + p2[:, :1] * FU + p2[:, 1:] * FV - d_ * FN
            return Wire([Spline(*[tuple(map(float, q_)) for q_ in p3], periodic=True)])
        keep = Solid.make_loft([ring(-c - 0.3 * slope, -0.3), ring(-c + D * slope, D)], ruled=True)
        if keep.volume < 0:
            keep = Solid(TopoDS.Solid(keep.wrapped.Reversed()))
        back = Face(ring(np.full(len(uv), float(np.max(-c + D * slope)) + 2.0), D - 0.01))
        region = extrude(back, amount=D + 0.99, dir=tuple(map(float, FN)))
        return solid - (region - keep)
    # (2026-10-23, the user: option C of analysis's face concepts, then its top half as C and its bottom half as B) the
    # face's flat meets the dome in a round all round (option B), and over the top half a 4 mm bevel cut back in (option
    # C: at the top the round touches 3.6 mm back on both faces, so the bevel cuts it away whole; it crosses the round's
    # edges at the upper corners); the bevel narrows across the middle of the sides until it no longer reaches the
    # round. The inside's round a wall less (concentric), its bevel the outside's moved a wall in square to itself (each
    # cut in its own frame, the two crossed the rounds' edges apart and left the wall 0.68 mm there), so the wall keeps
    # its 1.2 mm.
    from build123d import Face, Solid, Spline, Wire
    from OCP.TopoDS import TopoDS
    _cut = _face_outline(outer_body, 0.0)
    _v_mid = 0.5 * (_cut[0][:, 1].min() + _cut[0][:, 1].max())
    x_ = np.clip((_cut[0][:, 1] - (_v_mid - 7.0)) / 14.0, 0, 1)
    _c = np.maximum(P["FACE_BEVEL"] * x_ * x_ * (3 - 2 * x_), 0.5)
    _s = (1 - BEVEL_BACK * np.cos(_cut[2])) / (BEVEL_BACK * np.sin(_cut[2]))
    outer_body = outer_body.fillet(P["FACE_ROLL"], _face_flat_edges(outer_body, 0.0))
    _inner = _inner.fillet(P["FACE_ROLL"] - ST, _face_flat_edges(_inner, ST))
    outer_body = _face_bevel(outer_body, _cut, _c)
    _inner = _face_bevel(_inner, _cut, _c + ST * np.sqrt(1 + _s * _s))
    log("body: the face's crease")
    # the shell's boolean takes ~90 s since the crease is cut this way (each of the bevel's aim and its loft's start
    # in front of the face, as they must be to leave no slivers, slows it from ~7): kept by the two bodies' geometry
    from build123d import export_brep, import_brep
    _paths = [cadcache.DIR / "shell.brep", cadcache.DIR / "shell_inner.brep"]
    _k = cadcache.parts_key([outer_body, _inner], "shell", ST, ZS0)
    if all(cadcache.fresh(p_, _k) for p_ in _paths):
        shell, inner_body = (import_brep(str(p_)) for p_ in _paths)
    else:
        shell = mirrored_whole(outer_body - _inner)
        inner_body = mirrored_whole(_inner & box(-300, 300, -300, 300, ZS0 + ST, 300))
        cadcache.DIR.mkdir(parents=True, exist_ok=True)
        for p_, s_ in zip(_paths, (shell, inner_body)):
            export_brep(s_, str(p_))
            cadcache.made(p_, _k)
else:
    _rim = min(outer_body.faces(), key=lambda f: f.center().Z)
    shell = mirrored_whole(offset(outer_body, amount=-ST, openings=_rim, kind=Kind.ARC))
    inner_body = mirrored_whole(offset(outer_body, amount=-ST, kind=Kind.ARC))
log("body: shell")
EP = P["EYE_PITCH"] / 2
EYE_V, LENS_V, MIC_U, MIC_V = P["EYE_V"], P["LENS_V"], P["MIC_U"], P["MIC_V"]
D_DISP = (ST + 0.2, ST + 0.2 + P["EYE_T"])
D_EYEPCB = (D_DISP[1], D_DISP[1] + 0.41)
D_CAM = (P["CAM_LENS"], P["CAM_LENS"] + 0.75)
CAM_BACK = P["CAM_LENS"] + 0.74 + 2.60
D_MIC = (ST + 0.2, ST + 0.2 + 1.6)
D_BRK = (CAM_BACK + 0.3, CAM_BACK + 0.3 + 2.4)
openings = None
for u in (EP, -EP):
    h = face_cyl(u, EYE_V, -2, ST + 0.5, P["EYE_D"] / 2 + 0.3)
    openings = h if openings is None else openings + h
openings += face_cyl(0, LENS_V, -2, ST + 0.5, 3.8)
for u in (MIC_U, -MIC_U):
    openings += face_cyl(u, MIC_V, -2, ST + 0.5, 0.6)
SPK = np.array([P["SPK_X"], 0.0])
SPK_Z = (inner_body & cyl_z(-50, 80, SPK[0], SPK[1], 10.6)).bounding_box().max.Z
while (cyl_z(SPK_Z - P["SPK_T"] - 0.4, SPK_Z, SPK[0], SPK[1], 10.0 + 0.3 + 1.6) - inner_body).volume > 0.01:
    SPK_Z -= 0.2
grille = None
for (gx, gy) in [(0, 0)] + [(4.6 * math.cos(a), 4.6 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]] \
        + [(8.4 * math.cos(a), 8.4 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)[:-1]]:
    g = cyl_z(SPK_Z - 1, SPK_Z + 8, SPK[0] + gx, SPK[1] + gy, 0.75)
    grille = g if grille is None else grille + g
spk_cup = (cyl_z(SPK_Z - P["SPK_T"] - 1.2, SPK_Z + 2, SPK[0], SPK[1], 10.0 + 0.3 + 1.6)
           - cyl_z(SPK_Z - P["SPK_T"] - 2, SPK_Z + 3, SPK[0], SPK[1], 10.0 + 0.3)) & inner_body
posts = None                               # (SHELL_POSTS: with the plates, above)
for (x, y) in SHELL_POSTS:                 # each takes an M2 heat-set insert; a screw up through the top plate holds it
    col = (cyl_z(ZT, ZS1 + 5, x, y, 3.2) & inner_body) - hw.insert_hole((x, y, ZT), (0, 0, 1), "ruthex M2-0.4-4")
    posts = col if posts is None else posts + col
count_screws(4)
shell = shell + spk_cup + posts - openings - grille
hw.reason("base_link/shell_dome", (SPK[0], SPK[1], SPK_Z), "the speaker's cup")
for k_ in ("base_link/shell_dome", "base_link/shell_face"):
    hw.bore(k_, openings, "the face's openings: the eyes' screens, the camera's lens, the microphones' ports")
    hw.bore(k_, grille, "the speaker's grille")
_face_zone = (Location(Plane(origin=tuple(face_pt(0, 0, 3.5)), x_dir=(0, 1, 0), z_dir=tuple(FN)))
              * Pos(0, 0, 50) * Box(200, 200, 100)) & box(-300, 300, -(42.0 if HANG else HY - 9), 42.0 if HANG else HY - 9,
                                                         ZS0 + 14.0, 300)    # (the crab's face: the front edge, 48, less 6)
FACE_WINDOW = (44.0, 19.0, 3.0, 24.0)              # the black part: a superellipse, half-width, half-height, exponent, its
# centre up the face (an 88 x 38 cushion: the user, 2026-10-23, option C; a rectangle |y| < 42 wrapping 3.5 mm over the
# face's top edge before)
if HANG:
    from build123d import Face, Spline, Wire
    _t = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    _a, _b, _n, _vc = FACE_WINDOW
    _win = np.c_[_a * np.sign(np.cos(_t)) * np.abs(np.cos(_t)) ** (2 / _n), _b * np.sign(np.sin(_t)) * np.abs(np.sin(_t)) ** (2 / _n)]
    _wf = Face(Wire([Spline(*[tuple(map(float, face_pt(float(u_), float(v_) + _vc, 3.5))) for u_, v_ in _win], periodic=True)]))
    _face_zone = extrude(_wf, amount=13.5, dir=tuple(map(float, FN)))   # (from 10 in front of the face to 3.5 behind it)
shell_face = shell & _face_zone
shell_body = shell - _face_zone
_z_floor = inner_body.bounding_box().min.Z
_floor = (inner_body & box(-300, 300, -300, 300, _z_floor, _z_floor + 0.3)).faces().sort_by(Axis.Z)[-1]
_cavity = inner_body + extrude(offset(_floor, amount=-0.6), amount=1.6, dir=(0, 0, -1))
def _prism(z0, z1):
    """The cavity's outline over z0..z1 as a vertical prism: a plate cut to it has square edges inside the shell (cut
    to the sloping shell itself, its edge ran out to nothing). Of the sections at three heights, the smallest one
    without edges under 0.3 mm (near its rim the shell's section carries tiny seam edges), scaled about its middle
    until it lies inside the others."""
    from matplotlib.path import Path as MPath
    secs = []
    for z in np.linspace(z0 + 0.01, z1 - 0.01, 3):
        slab = _cavity & box(-300, 300, -300, 300, z - 0.005, z + 0.005)
        sec = min((f for f in slab.faces() if abs(f.normal_at().Z) > 0.999), key=lambda f: f.center().Z)
        secs.append(Pos(0, 0, -sec.center().Z) * sec)

    def ring(f):                                   # its outline sampled every 0.5 mm, the edges chained end to end
        pts = []
        for e_ in f.outer_wire().edges():
            pts += [tuple(e_.position_at(t))[:2] for t in np.linspace(0, 1, max(2, int(e_.length / 0.5)), endpoint=False)]
        return np.array(pts)

    clean = [f for f in secs if min(e_.length for e_ in f.outer_wire().edges()) >= 0.3] or secs
    base_ = min(clean, key=lambda f: f.area)
    others = [ring(f) for f in secs if f is not base_]
    c_ = base_.center()
    for sc in np.arange(1.0, 0.95, -0.0005):
        cand = Pos(c_.X, c_.Y, 0) * (Pos(-c_.X, -c_.Y, 0) * base_).scale(sc)
        pts = ring(cand)
        if all(MPath(_order(o)).contains_points(pts).all() for o in others):
            break
    return Pos(0, 0, z0 - 1) * extrude(cand, amount=z1 - z0 + 2, dir=(0, 0, 1))


def _order(pts):
    """Points of a closed outline in order round it (by angle about their mean: the cavity's sections are star-shaped)."""
    m = pts.mean(axis=0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - m[1], pts[:, 0] - m[0]))]


for it in base.items:                    # trim the plates to the cavity (the shell is open underneath)
    if it.name in ("plate_bottom", "plate_top"):
        bb_ = it.solid.bounding_box()
        z_lo = max(bb_.min.Z, Z_BOT[0]) if it.name == "plate_bottom" else bb_.min.Z
        trimmed = it.solid & _prism(z_lo, bb_.max.Z)
        if z_lo > bb_.min.Z + 1e-6:                  # the hanging hips' bosses under the plate stay as they are
            trimmed = trimmed + (it.solid & box(-300, 300, -300, 300, bb_.min.Z - 1, Z_BOT[0]))
        it.solid = trimmed.clean()                   # (unify: a face split or not varied run to run)
        it.solid.color, it.solid.label = it.color, it.name
        it.mass_g = it.solid.volume * PLA * THIN
# lightening windows in both plates (the user, 2026-10-17: weight back toward 1 kg): dia 9 on a 12 mm hexagonal grid, then
# dia 6 on an 8 mm one where those leave room, each with 2 mm of plate round it clear of every hole, boss, edge and other
# window, none under a part that rests or bears on the plate (the battery is held by its stops and the foam pad)
WIN_SIZES, WIN_WEB = ((4.5, 12.0), (3.0, 8.0)), 2.0
_body_servos = [f"servo_{t}_J0" for t in ("LF", "LM", "LR", "RF", "RM", "RR")
                if any(x.name == f"servo_{t}_J0" for x in base.items)]
_hips = [(x - 12.0, x + 12.0, s_ * y - 12.0, s_ * y + 12.0) for k_, (x, y) in hip_pts.items() if HANG and k_ != "LF"
         for s_ in (1, -1)]                          # the hanging hips' bosses and horn screws
_arm_seats = [(x - ARM_SEAT_R - 1.0, x + ARM_SEAT_R + 1.0, s_ * y - ARM_SEAT_R - 1.0, s_ * y + ARM_SEAT_R + 1.0)
              for k_, (x, y) in body_pts.items() if ARM_BEARINGS and k_ == "LF" for s_ in (1, -1)]   # the arms' yaw seats
_rest = {"plate_top": ["ubec", "battery_pad", *_body_servos],
         "plate_bottom": ["xt30_pair", "battery_stop_rear", "battery_stop_front", *_arm_seats,
                          (XS1 - 18.0, XS1 - 6.0, -21.0, 21.0),           # the face bracket's foot (added further on)
                          *_body_servos, *_hips]}


def plate_windows(it, z_face, rest):
    """The windows (x, y, r) that fit in a plate: its face at z_face sampled to outlines, for each size a hexagonal grid
    of candidates kept where the disk of r + WIN_WEB lies inside the outer outline, clear of every hole and of the
    windows already placed, and outside the boxes of the parts resting on the plate (1 mm round them)."""
    from matplotlib.path import Path as MPath
    from scipy.spatial import cKDTree
    face = max((f for f in it.solid.faces() if abs(f.normal_at().Z) > 0.999 and abs(f.center().Z - z_face) < 1e-3),
               key=lambda f: f.area)

    def poly(w):
        pts = []
        for e in w.edges():
            n = max(2, int(e.length / 0.3))
            pts += [tuple(e.position_at(t))[:2] for t in np.linspace(0, 1, n, endpoint=False)]
        return _order(np.array(pts))                 # in order round it (a wire's edges come in any order)
    outer = poly(face.outer_wire())
    inner = [poly(w) for w in face.inner_wires()]
    edge_pts = np.vstack([outer] + inner)
    boxes = []
    for nm in rest:
        if isinstance(nm, tuple):
            boxes.append(nm)
            continue
        bb = [x for x in base.items if x.name == nm][0].solid.bounding_box()
        boxes.append((bb.min.X - 1.0, bb.max.X + 1.0, bb.min.Y - 1.0, bb.max.Y + 1.0))
    lo, hi = outer.min(axis=0), outer.max(axis=0)
    out = []
    for win_r, pitch in WIN_SIZES:
        placed = [np.c_[x + r * np.cos(a_), y + r * np.sin(a_)] for (x, y, r) in out
                  for a_ in [np.linspace(0, 2 * math.pi, 48, endpoint=False)]]
        tree = cKDTree(np.vstack([edge_pts] + placed))
        rr = win_r + WIN_WEB

        def fits(x, y):
            c_ = np.array([x, y])
            if tree.query(c_)[0] < rr or not MPath(outer).contains_point(c_):
                return False
            if any(MPath(h).contains_point(c_) for h in inner):
                return False
            if any(x + rr > b[0] and x - rr < b[1] and y + rr > b[2] and y - rr < b[3] for b in boxes):
                return False
            return not any(math.hypot(x - q[0], y - q[1]) < q[2] + rr for q in out)
        # rows from the mid-plane outward, each window kept only with its mirror image (the user, 2026-10-21: the
        # pattern was lopsided where a part on one side only took its windows)
        for j, y in enumerate(np.arange(0.0, max(hi[1], -lo[1]), pitch * math.sqrt(3) / 2)):
            for x in np.arange(lo[0] + (pitch / 2 if j % 2 else 0.0), hi[0], pitch):
                pair = [(x, y)] if y < 1e-9 else [(x, y), (x, -y)]
                if all(fits(*c) for c in pair) and (len(pair) == 1 or math.hypot(0, 2 * y) >= 2 * rr):
                    out.extend((float(cx), float(cy), win_r) for cx, cy in pair)
    return out


for it in base.items:
    if it.name in _rest:
        zf = Z_TOP[1] if it.name == "plate_top" else Z_BOT[1]
        cs = plate_windows(it, zf, _rest[it.name])
        if cs:
            tool = None
            for (x, y, wr) in cs:
                t_ = cyl_z(-50, 50, x, y, wr)
                tool = t_ if tool is None else tool + t_
            it.solid = it.solid - hw.bore(f"base_link/{it.name}", tool,
                                          "a window to save weight: no part rests or bears there")
            it.solid.color, it.solid.label = it.color, it.name
            it.mass_g = it.solid.volume * PLA * THIN
        log(f"{it.name}: {len(cs)} windows, {it.mass_g:.1f} g")
base.add("shell_dome", shell_body, C["shell"], density=PLA, printable=True,
         notes="PLA, one part: the dome and the face, the face printed black (AMS); 4 posts screw it to the top plate")
for k_, (x, y) in enumerate(SHELL_POSTS):
    ins = hw.place_insert(base, f"shell_insert_{k_}", (x, y, ZT), (0, 0, 1), "ruthex M2-0.4-4", "shell_dome", color=C["horn"])
    hw.place_screw(base, f"shell_screw_{k_}", (x, y, Z_TOP[0]), (0, 0, 1), 6, ["plate_top"], "shell_dome", kind="insert",
                   insert="ruthex M2-0.4-4", inserted=ins, color=C["horn"],
                   note="ISO 14580 M2 x 6 up through the top plate into the shell post's insert")
base.add("shell_face", shell_face, C["visor"], density=PLA, printable=True, notes="the face: part of the shell, printed black")
# the face: eyes, camera, microphones on a bracket behind them (the Mini's arrangement)
_eye = hw.vendor_model("drawn/waveshare-dualeye-lcd.step")
base.add("eye_module", face_frame(0, EYE_V, D_EYEPCB[0]) * Pos(-101.35, -70.27, 0) * _eye, C["pcb"], mass=9.0,
         geo="datasheet", msrc="datasheet", bom="eyes", notes="Waveshare 0.71in DualEye LCD, Waveshare's STEP")
for i, u in enumerate((EP, -EP)):
    base.add(f"eye_display_{i}", face_cyl(u, EYE_V, *D_DISP, P["EYE_D"] / 2), C["eye"], mass=1.0, geo="drawing",
             msrc="estimate", notes=f"Round 0.71in screen, {P['EYE_T']} mm thick (my estimate)")
_cam = hw.vendor_model("drawn/camera-module-3-wide.step", min_volume=0.2)
_cam_loc = Location(Plane(origin=(12.5, LENS_V + 14.4, -8.81), x_dir=(0, -1, 0), z_dir=(0, 0, -1)))
base.add("camera", face_frame(0, 0, 0) * _cam_loc * _cam, C["pcb"], mass=4.0, geo="datasheet", msrc="datasheet",
         bom="camera", notes="Raspberry Pi Camera Module 3 Wide, Raspberry Pi's STEP; lens flush with the face")
_mic = hw.vendor_model("adafruit/6049-ics43434.step")
_mb = _mic.bounding_box()
for i, u in enumerate((MIC_U, -MIC_U)):
    base.add(f"mic_{i}", face_frame(u, MIC_V, D_MIC[1]) * Pos(-_mb.center().X, -_mb.center().Y, -_mb.max.Z) * _mic,
             C["pcb"], mass=1.0, geo="datasheet", msrc="estimate", bom="mic",
             notes="Adafruit ICS-43434 (6049), Adafruit's STEP; its port against the face's 1.2 mm hole")
brk = face_box(-25.0, 25.0, LENS_V - 11.5, EYE_V + 10.5, *D_BRK)
brk = brk - face_box(-12.0, 12.0, LENS_V - 16.0, LENS_V - 7.8, D_BRK[0] - 0.5, D_BRK[1] + 0.5)   # the camera's ribbon:
# a slot over the foot (its top 0.5 mm over the foot's left a hairline wedge)
brk = (brk & box(-300, 300, -300, 300, Z_BOT[1], 300)) + (box(XS1 - 17, XS1 - 7, -20, 20, Z_BOT[1], Z_BOT[1] + 4) & inner_body)
for sgn in (1, -1):                                  # notches round the front hip servos' inner plugs and their cables
    brk = brk - box(LF_CASE_FRONT - 12.0, LF_CASE_FRONT + 6.0, sgn * 15.5, sgn * 28.0, Z_BOT[1] + 3.0, Z_TOP[0] + 0.5)
_cl = face_frame(0, 0, 0) * _cam_loc
CAM_SCREWS = []
for (hx_, hy_) in ((2.0, 2.0), (14.5, 2.0), (2.0, 23.0), (14.5, 23.0)):     # its four dia 2.2 holes (Raspberry Pi's model)
    front = np.array(tuple((_cl * Pos(hx_, hy_, -0.7)).position))
    back = np.array(tuple((_cl * Pos(hx_, hy_, 0.0)).position))
    ax_ = unit(back - front)
    reach = float(np.dot(face_pt(0, 0, D_BRK[1]) - back, -FN))               # the board's back to the bracket's back face
    brk = brk + hw.cylinder_along(back + ax_ * 0.05, ax_, 2.2, reach - 0.05)
    brk = brk - hw.tap_hole(back, ax_, reach)
    CAM_SCREWS.append((front, ax_))
FB_SCREWS = [(XS1 - 12.0, 12.0), (XS1 - 12.0, -12.0)]   # up through the bottom plate into the bracket's 4 mm foot (2026-10-23:
for (fx_, fy_) in FB_SCREWS:                       # a print of its own, held by nothing before: it was recorded as printed
    brk = brk - hw.tap_hole((fx_, fy_, Z_BOT[1]), (0, 0, 1), 4.2)   # with the plate, which now prints upside down;
    # through the foot: an M2 x 6 reaches its top, the lengths cut to fewer, 2026-10-23)
    _bot.solid = _bot.solid - cyl_z(-50, 50, fx_, fy_, 1.1)
_bot.solid.color, _bot.solid.label = _bot.color, _bot.name
base.add("face_bracket", brk, C["joint"], printable=True,
         notes="PLA: holds the eyes, camera and microphones behind the face; 2 x M2 x 5 up through the bottom plate into "
               "its foot")
for k_, (fx_, fy_) in enumerate(FB_SCREWS):
    hw.place_screw(base, f"face_bracket_screw_{k_}", (fx_, fy_, Z_BOT[0]), (0, 0, 1), 6, ["plate_bottom"], "face_bracket",
                   min_engagement=2.95, color=C["horn"], note="ISO 14580 M2 x 6 up through the bottom plate into the face "
                                                             "bracket's foot")
for k_, (front, ax_) in enumerate(CAM_SCREWS):
    hw.place_screw(base, f"camera_screw_{k_}", front, ax_, 6, ["camera"], "face_bracket", min_engagement=3.0, color=C["horn"],
                   note="ISO 14580 M2 x 6 through the camera board into its boss on the face bracket")
_spk = hw.vendor_model("drawn/pui-as02008mr-ht-wp.step")
base.add("speaker", Pos(SPK[0], SPK[1], SPK_Z - 0.2) * Rot(90, 0, 0) * Pos(0, -3.1, 0) * _spk, C["servo"], mass=2.5,
         geo="datasheet", msrc="datasheet", bom="speaker", notes="20 mm 8 ohm speaker (PUI AS02008MR's outline), under the grille")
log("body: face")


# ============================================================== limbs (built for the left side, mirrored for the right)
def leg(prefix, hip_xy, limits):
    side = 1 if prefix[0] == "L" else -1
    x0, y0 = hip_xy
    hip = link(f"{prefix}_hip_link", "base_link", f"{prefix}_J0_joint", (x0, side * y0, JZ_LEG), (0, 0, 1), limits[0])
    thigh = link(f"{prefix}_thigh_link", hip.name, f"{prefix}_J1_joint", (XOFF_LEG, side * P["COXA_L"], -P["COXA_D"]),
                 (1, 0, 0), limits[1])
    calf = link(f"{prefix}_calf_link", thigh.name, f"{prefix}_J2_joint", (0.0, side * P["THIGH_L"], 0.0), (1, 0, 0),
                limits[2])
    return hip, thigh, calf


Z_PAD = (-G - W, -G)               # plate bolted under a body servo's horn
COXA_ROOF = 19.0                   # holder F: the coxa plate's roof over the cable reaches this far out (y); the raised
                                   # thigh's cover passes 1.2 mm beyond it


HIP_WIRE_END = {}                  # (hip frame, per leg) where the hanging yaw servo's plugs' wires end: the cables
# start there (per leg: the middle and rear hips take their cables on opposite sides)


def build_hang_hip(hip):
    """The hanging hip (the user, 2026-10-20; analysis/hang_hip.py): the yaw servo's case rides in the coxa, its horn
    (and rear disc) on the shaft bolted under the body's bottom plate. The coxa: a tray, its 2 mm plate on the case's
    horn face (4 x M2 into the corner holes), narrow round the case (TRAY_HW) and as wide as the hip-lift yoke only at
    its outer end, where the yoke's two arms run out to the hip-lift servo's horn and disc; the hub's cable comes down
    beside it, outside its edge (2026-10-21: no slot). With HIP_COVER, a flat cover under the case's plugs."""
    L_C, D_C = P["COXA_L"], P["COXA_D"]
    key = hip.name[:2]
    CUR[0] = hip.name
    add_case(hip, "J0_servo", (0, 0, 0), (0, 0, 1), (0, 1, 0))
    add_discs(hip, "J1", (XOFF_LEG, L_C, -D_C), (1, 0, 0), rot=J1_ROT)
    xl, xr_ = XOFF_LEG + XB[0], XOFF_LEG + XA_LEG[1]          # the yoke's arms' outer faces
    y0_, y1_ = -BRG[1] / 2 - 2.2, L_C - POD - 3.2             # the plate: from past the yaw bearing's seat (2.2 mm of
    # wall) to short of the thigh's case as it swings up round the hip-lift axis
    R = slot_r(key)
    lo, hi = YAW_SLOT[key]
    half = (hi - lo) / 2 + 0.05
    y_w = max(S_FAR - 6.0, R * math.sin(half) + CABLE_R + 1.7)   # the narrow part ends past the cable's reach along
    # the tray (R sin(half), over the yaw's range), then flares to the yoke's width
    y_a = y_w + 7.0                                           # the tray full width from here out
    TOP = BRG_Z[1]                                            # the coxa's top face, flush with the bearing's (it prints
    # on it): the plate 2 mm under it, over the case a block down to the case's horn face round the bearing's seat
    plate = xy_plate((TOP - 2.0, TOP), [(-TRAY_HW + 4.0, y0_ + 4.3, 4.0), (TRAY_HW - 4.0, y0_ + 4.3, 4.0),   # (inside the
                              # block's end by 0.3: on its edge they left a sliver face) (round the horn: the
                              # corners cover it; a ring 0.1 mm past the inner end left a sliver)
                              (-TRAY_HW + 4.0, y_w, 4.0), (TRAY_HW - 4.0, y_w, 4.0),
                              (xl + 4.5, y_a, 4.0), (xr_ - 4.5, y_a, 4.0), (xl + 4.5, y1_ - 4.0, 4.0),
                              (xr_ - 4.5, y1_ - 4.0, 4.0)])
    hub = xy_plate((TRAY_Z[0], TOP), [(-TRAY_HW + 4.0, y0_ + 4.0, 4.0), (TRAY_HW - 4.0, y0_ + 4.0, 4.0),
                                      (-TRAY_HW + 4.0, S_FAR + HUB_END - 4.0, 4.0), (TRAY_HW - 4.0, S_FAR + HUB_END - 4.0, 4.0)])
    plate = plate + hub
    plate = cut(plate, cyl_z(BRG_Z[0], TOP + 1, 0, 0, BRG[1] / 2), "the yaw bearing's seat: its outer ring pressed in")
    h_cone = (BRG[1] / 2 - 9.5) / math.tan(math.radians(42.0))   # its floor: a cone 42 deg off vertical (with the
    plate = cut(plate, Pos(0, 0, BRG_Z[0] - h_cone / 2) * Cone(9.5, BRG[1] / 2, h_cone),   # 23 mm seat, 2.2 mm deep)
                "the seat's floor under the bearing's outer ring: a cone, so it prints without support")
    plate = cut(plate, cyl_z(TRAY_Z[0] - 1, BRG_Z[0] - 1.7, 0, 0, 9.5), "the yaw horn turns in it (it is the body's)")
    loc_ = sloc((0, 0, 0), (0, 0, 1), (0, 1, 0))
    corners = [(loc_ * Pos(hx_, hy_, 0)).position for (hx_, hy_) in CASE_HOLES]
    # the case's 2 far-end corner holes only: the two by the shaft lie under the bearing's seat (11 mm out); the
    # bearing carries the leg's bending, the 2 screws the yaw's torque (24 mm out)
    far = [q for q in corners if math.hypot(q.X, q.Y) > 15.0]
    for k_, q in enumerate(far):
        plate = plate - cyl_z(TRAY_Z[0] - 1, TOP + 1, q.X, q.Y, 1.1)
        seat_ = TOP
        if hw.THREE:                                  # a TP 2 x 6: its head sunk TRAY_SINK, 2 mm of coxa under it
            seat_ = TOP - TRAY_SINK
            plate = plate - hw.counterbore((q.X, q.Y, seat_), (0, 0, -1), TRAY_SINK, standard=hw.CASE)
        hw.place_screw(hip, f"tray_screw_{k_}", (q.X, q.Y, seat_), (0, 0, -1), 6 if hw.THREE else 12, ["coxa_bracket"],
                       "J0_servo", min_engagement=2.95, color=C["horn"], standard=hw.CASE,
                       note="ISO 14580 M2 x 12 through the coxa into the yaw servo's far-end horn-face corner hole"
                            + (" (4 mm of its 6)" if hw.THREE else " (4.8 mm of its 6)"))
    count_screws(len(far))
    arms, rings_ = None, {}                                   # the rear-disc boss a ring of its own (the user, 2026-10-22:
    # the only boss left on the coxa, it printed on support; the ring prints flat, the rear arm then has no centre
    # hole, the horn arm straight on the horn keeps its teardrop)
    for xr, n in ((XA_LEG, HORN_N), (XB, DISC_N)):
        xr = (XOFF_LEG + xr[0], XOFF_LEG + xr[1])
        zr = {"proud": TOP - 0.7, "sunk": TOP - 1.9, "flush": TOP - 0.85}[COXA_ROOT]   # its top 0.8 proud of the coxa's
        # top face, 0.4 into it, or flush with it
        rr = 0.95 if COXA_ROOT == "flush" else 1.5      # (flush: the root as deep as the plate, 0.2 inside its underside;
        # r 1.5 left a nub hanging 1 mm under the plate where the arm ends, the user 2026-10-22)
        a = yz_plate(xr, [(L_C, -D_C, POD), (L_C, zr, rr), (y_a + 2.0, zr, rr)])   # its top
        if COXA_ROOT == "flush":                        # its top 0.1 past the top face and cut flat with it: a root
            a = a & box(-100, 100, -100, 200, -100, TOP)   # circle tangent to it left 0.001 mm edges (2026-10-23)
        # straight from its root, out over the hip-lift axis: a root circle ending under a slope to the boss left a
        # 0.13 mm sliver; its root 2 mm past the flare's end, over the plate's straight edge (on the flare's arc it
        # left tiny faces)
        a = arm_on_disc(a, xr, n, L_C, -D_C, XOFF_LEG, rings_, XA_LEG, FORCED_UP_DIR["coxa_bracket"], J1_ROT,
                        arm_centre=False)
        arms = a if arms is None else arms + a
    hip.add("coxa_bracket", plate + arms, C["joint"], printable=True,   # (its bed face left sharp, the user 2026-10-23:
            # the arms stand 0.5 proud of the plate's sides in short edges a chamfer turned into slivers)
            notes="PLA, the hanging hip's coxa: on the yaw servo's horn face (2 x M2 x 12 into its far-end corner holes), "
                  "the yaw bearing's seat round the horn, and a yoke out to both discs of the hip-lift servo; prints on "
                  "its top face")
    hip.add("J0_bearing_outer", cyl_z(BRG_Z[0], BRG_Z[1], 0, 0, BRG[1] / 2) - cyl_z(BRG_Z[0] - 1, BRG_Z[1] + 1, 0, 0,
                                                                                    BRG_RACES_R[1]),
            C["horn"], mass=0.55 * BRG_G, geo="drawing", msrc="estimate", bom=BRG_NAME,
            notes=f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g} bearing's outer ring (with its share of the balls), pressed into "
                  "the coxa's seat")
    add_rings(hip, "J1", rings_)
    joint_screws(hip, "coxa_bracket", "J1", "x", (L_C, -D_C), XOFF_LEG, 1, horn=XA_LEG[1], disc_outer=SPACER + G + W,
                 through={"disc": ("J1_ring_disc",)}, rot=J1_ROT)
    # the yaw servo's plugs (its rear face down): the hub's cable into the horn side's socket, the chain out of the other
    zr = -DH - S_T
    cs = cable_side(key)                                      # the hub's cable into the socket on its side
    for nm, sd, along in (("J0_in", cs, (float(cs), 0.0, 0.0)), ("J0_out", -cs, (-float(cs), 0.0, 0.0))):
        p0 = socket_point((0, 0, 0), (0, 0, 1), (0, 1, 0), sd)
        d = unit(socket_point((0, 0, 0), (0, 0, 1), (0, 1, 0), sd, 1.0) - p0)
        add_plug(hip, nm, p0, d, (0, 1, 0), along, run=3.0)
        HIP_WIRE_END.setdefault(key, {})[nm] = p0 + d * (PLUG[2] + 2.1) + np.array(along) * 3.0
    if not HIP_COVER:
        return
    # the cover: flat, under the plugs' wires and the cables there
    zc1 = min(float(v[2]) for v in HIP_WIRE_END[key].values()) - CABLE_R - 0.4
    zc = (zc1 - 1.2, zc1)
    cover = xy_plate(zc, [(-S_HW - 1.0 + 3, y0_ + 3, 3), (S_HW + 1.0 - 3, y0_ + 3, 3), (-S_HW - 1.0 + 3, S_FAR + 1.0 - 3, 3),
                          (S_HW + 1.0 - 3, S_FAR + 1.0 - 3, 3)])
    for k_, q in enumerate(corners[2:]):                      # the far-end corner holes
        cover = cover + cyl_z(zc[1] - 0.01, zr - 0.05, q.X, q.Y, 2.6) - cyl_z(zc[0] - 1, zr, q.X, q.Y, 1.1)   # (inside
        # the corner's arc: the same radius met it in hairline edges)
        L_ = min(L for L in (12, 14, 16) if L - (zr - zc[0]) >= 2.9)
        hw.place_screw(hip, f"cover_screw_{k_}", (q.X, q.Y, zc[0]), (0, 0, 1), L_, ["hip_cover"], "J0_servo",
                       min_engagement=2.9, color=C["horn"], note=f"ISO 14580 M2 x {L_} through the cover's boss into the "
                                                                 "yaw servo's rear-face corner hole")
    count_screws(2)
    hip.add("hip_cover", cover, C["joint"], printable=True,
            notes="PLA: a flat 1.2 mm cover under the hanging yaw servo, over its plugs and the cables' ends; 2 x M2 "
                  "on bosses into its far-end corner holes")


def build_leg_geometry(hip, thigh, calf):
    L_C, D_C, L_T, L_K, RB = P["COXA_L"], P["COXA_D"], P["THIGH_L"], P["CALF_L"], P["CALF_BAR"]
    if HANG:
        build_hang_hip(hip)
    else:
        CUR[0] = hip.name
        # coxa: a plate under the hip-yaw horn and a yoke down to both discs of the hip-lift servo. The plate stops short of
        # the hip-lift axis so the thigh can swing up past it.
        add_discs(hip, "J0", (0, 0, 0), (0, 0, -1), (1, 0, 0), disc=False)
        add_discs(hip, "J1", (XOFF, L_C, -D_C), (1, 0, 0))
        y_edge = L_C - 16.0
        xl, xr_ = XOFF + XB[0], XOFF + XA[1]
        # the plate's corners stop 0.5 mm inside the arms' outer faces (a corner tangent to a face leaves a face the
        # mesher cannot cut)
        # the plate is a disc round the yaw axis wide enough to keep 2 mm of plate outside the cable's arc slot all round
        plate = xy_plate(Z_PAD, [(0, 0, YAW_DISC_R), (xl + 4.5, y_edge - 4.0, 4.0), (xr_ - 4.5, y_edge - 4.0, 4.0)])
        if P["HOLDER"] == "F":            # a roof over the cable's run along the rear arm, out to where the thigh's top passes
            plate = plate + xy_plate(Z_PAD, [(xl + 4.5, y_edge - 4.0, 4.0), (XOFF + X_C, COXA_ROOF - 4.0, 4.0)])
        plate = disc_holes(plate, "z", (0, 0), Z_PAD, HORN_N)
        lo, hi = hip.limit                                        # the body's cable reaches the coxa through an arc slot
        plate = cut(plate, yaw_slot(YAW_CABLE_R, math.pi / 2 - hi, math.pi / 2 - lo),
                    "arc slot: the body servo's cable down to the leg, over the yaw's range")
        arms = None
        for xr, n in ((XA, HORN_N), (XB, DISC_N)):
            xr = (XOFF + xr[0], XOFF + xr[1])
            a = yz_plate(xr, [(L_C, -D_C, POD), (y_edge - 3.5, -G - 4.0, 3.5), (y_edge - 14.0, -G - 4.0, 3.5)])
            span = xr
            if n == DISC_N:
                a, span = a + rear_boss(L_C, -D_C, XOFF), (xr[0], XOFF - SPAN)
            else:
                a, span = a + horn_ring(L_C, -D_C, XOFF), (XOFF + G, xr[1])
            a = disc_holes(a, "x", (L_C, -D_C), span, n)
            arms = a if arms is None else arms + a
        if P["HOLDER"] == "E":
            R_IN, T_H = 26.0, 1.6                       # the loop passes up to 25 mm from the hip-lift axis
            a0, a1 = math.radians(152.0), math.radians(255.0)
            ring = (cyl_x(XOFF + XB[1] - 0.01, XOFF + XA[0] + 0.01, L_C, -D_C, R_IN + T_H)
                    - cyl_x(XOFF + XB[1] - 1, XOFF + XA[0] + 1, L_C, -D_C, R_IN))
            wedge = yz_plate((XOFF + XB[0] - 1, XOFF + XA[1] + 1), [(L_C, -D_C, 0.5)]
                             + [(L_C + 60 * math.cos(a), -D_C + 60 * math.sin(a), 0.5) for a in np.linspace(a0, a1, 9)])
            hood = ring & wedge
            ends = [(L_C + (R_IN + T_H / 2) * math.cos(a), -D_C + (R_IN + T_H / 2) * math.sin(a), 3.0) for a in (a0, a1)]
            for xr in (XA, XB):                          # the arms grow to carry the hood's ends
                xr = (XOFF + xr[0], XOFF + xr[1])
                arms = arms + yz_plate(xr, [(L_C, -D_C, POD)] + ends) + yz_plate(xr, [(y_edge - 3.5, -G - 3.5, 3.5), ends[0]])
            arms = arms + hood
            for xr, n in ((XA, HORN_N), (XB, DISC_N)):   # the arms' disc holes again (the growth covered them)
                arms = disc_holes(arms, "x", (L_C, -D_C), (XOFF + xr[0], XOFF + xr[1]), n)
        hip.add("coxa_bracket", plate + arms, C["joint"], printable=True,
                notes="PLA: bolts under the hip-yaw horn (4 x M2) and reaches down to both discs of the hip-lift servo")
        joint_screws(hip, "coxa_bracket", "J0", "z", (0, 0), 0.0, -1, horn=G + W)
        joint_screws(hip, "coxa_bracket", "J1", "x", (L_C, -D_C), XOFF, 1, horn=XA[1], disc_outer=SPACER + G + W)
    # thigh: the hip-lift and knee servos end to end in one shell
    CUR[0] = thigh.name
    add_case(thigh, "J1_servo", (0, 0, 0), (1, 0, 0), (0, 1, 0))
    add_case(thigh, "J2_servo", (0, L_T, 0), (1, 0, 0), (0, -1, 0))
    wz, jz = S_HW + 0.8 + PLUG[2] + 2.0 + 0.55, S_HW + 0.8 + PLUG[2] + 2.0 + 1.8 + 1.2     # wires' top, jumper loop's top
    for nm, sol, note in pair_holder(L_T, {"top": (12.0, L_T - 12.0, jz), "bottom": (-S_NEAR - 1.0, L_T - 18.0, wz + 1.2)},
                                     hump=(12.0, L_T - 12.0, jz), hump_bottom=(-S_NEAR - 1.0, L_T - 18.0, wz + 1.2),
                                     swept={0.0: sweep_of((96.0, 104.0), thigh.joint, -1)}, outer=not HANG):
        thigh.add(f"thigh_{nm}", sol, C["side"] if (HANG and nm == "rear") or not nm.startswith(("cover", "rear")) else C["joint"],
                  printable=True, notes=note)          # (the hanging legs' rear cover black like the front plate: the user,
                                                       # 2026-10-22)
    if P["HOLDER"] == "F":
        pair_screws(thigh, L_T, ("J1_servo", "J2_servo"), "thigh_plates", "thigh_rear", outer=not HANG)
    # daisy chain in the thigh: the cable from the body plugs into the hip-lift servo's top socket; a jumper joins
    # the two bottom sockets; the knee's top socket is the chain's end
    # the chain comes in underneath (the raised thigh's top comes near the body's skirt) and a short jumper joins the
    # two top sockets (the hip-lift servo's local y is -z, the knee's +z)
    for nm, (face, lng), s, along in (("J1_in", ((0, 0, 0), (0, 1, 0)), 1, (0, -1, 0)),
                                      ("J1_jump", ((0, 0, 0), (0, 1, 0)), -1, (0, 1, 0)),
                                      ("J2_jump", ((0, L_T, 0), (0, -1, 0)), 1, (0, -1, 0))):
        p0 = socket_point(face, (1, 0, 0), lng, s)
        d = unit(socket_point(face, (1, 0, 0), lng, s, 1.0) - p0)
        add_plug(thigh, nm, p0, d, lng, along, run=3.0)
    # calf: yoke over the knee servo's discs, a bar beyond the shell's end, the blade, the foot
    CUR[0] = calf.name
    add_discs(calf, "J2", (0, 0, 0), (1, 0, 0), rot=J2_ROT)
    toe_y0, tip_y = RB + 32.0, L_K + TOE_REACH        # the toe's shoulder on the blade, its tip
    # a fork: the two arms run out alongside the thigh shell's bottom bay and meet in a bridge 48 mm out, so the knee
    # folds under the thigh without the calf touching the bay
    # the blade full width under the arms' round tails, then narrowing at 45 deg to 20 mm (2026-10-22: it narrowed from
    # 37 to 20 within 10 mm, so the tails' undersides overhung it and printed on support)
    w0 = XA_LEG[1] - XB[0]
    rings_ = {}                                       # the rear-disc boss a ring of its own, the rear arm with no centre
    # hole, the horn arm's a teardrop (the user, 2026-10-22, as on the coxa)
    # (the blade's first sections enclose the arms' tails, 0.3 mm past them every way, their corners r 0.5: the tails
    # (r 6) then meet only its flat start face. Tails of r 6.6 on its r 5.8 corners stood out of them, a faceted bump;
    # tails flush with its faces or crossing its corners' rounding left slivers; the user, 2026-10-22, smooth joints)
    shape = (yoke(0, 0, (RB, 0, 6.0), rings=rings_, xa=XA_LEG, tip=FORCED_UP_DIR["calf_blade"], rot=J2_ROT, arm_centre=False)
             + cyl_x(XB[0] + BAR_IN, XA_LEG[1] - BAR_IN, RB, 0, 5.7)   # the bar's ends inside the arms
             + blade([(RB, 0, w0 + 0.6, 12.6, 0.5), (RB + 6.6, 0, w0 + 0.6, 12.6, 0.5), (RB + 6.6 + (w0 - 20) / 2, 0.5, 20, 11.5, 5.5),
                      (RB + 24, 0.5, 13, 10.0, 4.8), (toe_y0, 0, 11.4, 9.8, 4.0)], XM_LEG))
    # the toe's stub: it narrows 0.2 a side to its end and has one barb (0.3 proud, its ramp toward the tip) the toe's
    # bore grips; every section's straight sides at least 1.4 mm (narrower ones left sliver faces)
    stub = (blade([(toe_y0 - 0.5, 0, 7.6, 6.8, 2.6), (toe_y0 + 9.0, 0, 7.2, 6.4, 2.4)], XM_LEG)
            + blade([(toe_y0 + 4.6, 0, 7.0, 6.2, 2.3), (toe_y0 + 5.4, 0, 8.0, 7.2, 2.8), (toe_y0 + 7.9, 0, 7.0, 6.2, 2.3)], XM_LEG))
    shape = shape + stub
    calf.add("calf_blade", shape, C["joint"], density=PLA * BEAM, printable=True,
             notes="PLA, one piece: yoke over the knee's horn and disc, the bar, the tapered calf and the foot pad's seat")
    add_rings(calf, "J2", rings_)
    joint_screws(calf, "calf_blade", "J2", "x", (0, 0), 0.0, 1, horn=XA_LEG[1], disc_outer=SPACER + G + W,
                 through={"disc": ("J2_ring_disc",)}, rot=J2_ROT)
    # the toe, printed TPU 90A: it carries the blade's taper on and closes in a round end;
    # a press fit over the stub, its bore the stub's own shape (0.2-0.3 mm interference in the print)
    toe = blade([(toe_y0, 0, 11.4, 9.8, 4.0), (toe_y0 + 8.0, 0, 10.6, 9.4, 3.9), (tip_y, 0, 9.6, 8.6, 3.6)], XM_LEG)
    toe = toe.fillet(3.0, [e for e in toe.edges() if abs(e.center().Y - tip_y) < 1e-3])    # its round end
    toe = toe - stub
    calf.add("foot", toe, C["foot"], density=TPU, printable=True,
             notes="Bambu TPU 90A, printed apart (the external spool: the AMS does not take it) on its open end: the toe, "
                   "pressed over the calf's barbed stub")
    hw.bore(f"{calf.name}/foot", stub, "the toe's socket: the calf's barbed stub fits in it")


def arm(prefix, limits):
    side = 1 if prefix[0] == "L" else -1
    x0, y0 = P["LF"]
    sh = link(f"{prefix}_shoulder_link", "base_link", f"{prefix}_J0_joint", (x0, side * y0, JZ), (0, 0, 1), limits[0])
    ua = link(f"{prefix}_upper_arm_link", sh.name, f"{prefix}_J1_joint", (0.0, side * P["SH_OUT"], -P["SH_DROP"]),
              (0, 1, 0), limits[1])
    fa = link(f"{prefix}_forearm_link", ua.name, f"{prefix}_J2_joint", (XOFF_LEG, side * P["UPPER_L"], 0.0), (1, 0, 0),
              limits[2])
    pa = link(f"{prefix}_palm_link", fa.name, f"{prefix}_J3_joint", (0.0, side * P["FORE_L"], 0.0), (1, 0, 0), limits[3])
    # the finger rides above the fixed jaw: it opens turning about -x, which keeps the Mini's sign (open is negative)
    fi = link(f"{prefix}_finger_link", pa.name, f"{prefix}_J4_joint", (0.0, side * P["J4_Y"], 0.0), (-CZ, 0, 0), limits[4])
    # (axis -CZ: the finger opens away from the fixed jaw at negative angles on the left, whichever side it is on)
    return sh, ua, fa, pa, fi


def shoulder_with_bearings(sh, SO, SD_):
    """The shoulder with its yaw bearing (ARM_BEARINGS; the user, 2026-10-23, as the coxa): a hub under the yaw horn
    whose boss carries the bearing's inner ring (its outer ring in the body's seat under the bottom plate), and a U
    round the roll servo's far end: two plates on its large faces, each with two screws into the case's far-end corner
    holes; the horn-face plate carries the roll bearing's seat round the roll horn. (2026-10-23, the user: no empty gap,
    no notch, smooth joints) The hub sits on the roll servo, 0.6 over it; its outline a round end (r 14) and two
    straight sides on the plates' outer faces, the plates running up into it full height, flush. The yaw's cable comes
    down past the hub's near end (ARM_EXIT), into a snap-in slot in its rim."""
    add_discs(sh, "J0", (0, 0, 0), (0, 0, -1), (1, 0, 0), disc=False)
    add_case(sh, "J1_servo", (0, SO, -SD_), (0, 1, 0), (1, 0, 0), disc=True)
    zb, zt = ARM_HUB_Z
    x0, x1 = 14.5, S_FAR + 1.0                                    # the U's plates over the case's far end
    yh = (SO - DH, ARM_HUB_R)                                      # the horn-face plate (11, 14: 3 mm, out to the hub's side)
    yr = (-ARM_HUB_R, SO - SPAN + DH)                              # the rear plate (-14, -12)
    zl = -SD_ - 8.0                                                # their bottom corners' centres, on the lower screws (the
    # plates' bottoms 1 mm over the seat ring's: level with it, the horn plate's edge left the ring's round at a tangent
    # point, a cusp the rounding made a zero-area face of)
    from build123d import Line, ThreePointArc, Wire, Face
    R_ = ARM_HUB_R                                                 # the outline exact: a half circle, two sides, the far
    w_ = Wire([Line((x1, -R_), (x1, R_)), Line((x1, R_), (0, R_)), ThreePointArc((0, R_), (-R_, 0), (0, -R_)),
               Line((0, -R_), (x1, -R_))])                          # end square on the plates' (0.05 mm corner rounds
    hub = Pos(0, 0, zb) * extrude(Face(w_), zt - zb)               # there left zero-area faces)
    boss = cyl_z(zt - 0.01, -G, 0, 0, BRG_PIN / 2)                  # (the inner ring held between the hub, 0.2 under it,
    # and the horn, 0.4 over it: a 0.15 mm shoulder step was a sliver)
    # the plates up into the hub (0.3 into it): the horn-face plate round the roll bearing's seat and out to the far end,
    # the rear plate at the far end only (the plugs stand out of the rear face nearer the axis)
    top_ = zb + 0.5                                                # (their top corners 0.5 inside the hub, r 1)
    horn_pl = (xz_plate(yh, [(0, -SD_, ARM_SEAT_R)])               # its round flush with the seat ring's, one line (0.5
               + xz_plate(yh, [(8.0, zl, 4), (x1 - 4, zl, 4), (5.0, top_, 1.0), (x1 - 1.0, top_, 1.0)]))   # mm proud
    # of it before, the user 2026-10-23); the far end's plate meets the round at an angle, under the hub
    rear_pl = xz_plate(yr, [(x0 + 4, zl, 4), (x1 - 4, zl, 4), (x0 + 1.0, top_, 1.0), (x1 - 1.0, top_, 1.0)])
    seat = cyl_y(yh[1], SO + 4.4, 0, -SD_, ARM_SEAT_R)              # the roll bearing's seat, out from the plate (from its
    # face exactly: its round flush with the plate's, an overlap of the two left a 0.023 mm edge)
    body = hub + boss + horn_pl + rear_pl + seat
    body = cut(body, cyl_y(SO + 0.4, SO + 5.0, 0, -SD_, BRG[1] / 2), "the roll bearing's seat: its outer ring pressed in")
    body = cut(body, cyl_y(yh[0] - 1, SO + 5.0, 0, -SD_, ARM_LIP_R),
               "the roll horn and the bearing's inner ring turn in it (a lip over the outer ring)")
    for hz_ in (8.0, -8.0):                                        # the case's far-end corner holes, both faces
        body = body - cyl_y(yr[0] - 1, yh[1] + 1, 22.5, -SD_ + hz_, 1.1)
    body = disc_holes(body, "z", (0, 0), (zb, -G), HORN_N)          # the yaw horn's 4 screws and its centre screw's head
    for ang in (22.5, 112.5, 202.5, 292.5):                        # their heads sunk (put in before the roll servo)
        hx_, hy_ = DISC_SCREW_R * math.cos(math.radians(ang)), DISC_SCREW_R * math.sin(math.radians(ang))
        body = body - hw.counterbore((hx_, hy_, zb + ARM_HUB_CB), (0, 0, 1), ARM_HUB_CB)
    # the yaw cable's tie point: a notch in the hub's near-end rim it comes in by from its free span under the seat ring,
    # and under it a keyhole whose edge breaks the rim in a 1.66 mm neck (the 2.4 mm cable pressed through), on down past
    # the case's near end
    sr_, sa_ = ARM_SLOT[0], math.radians(ARM_SLOT[1])
    u_ = np.array([math.cos(sa_), math.sin(sa_)])
    body = cut(body, xy_plate((ARM_NOTCH_Z, zt + 1), [(*(u_ * (sr_ + 0.2)), 2.2), (*(u_ * (ARM_HUB_R + 3)), 2.2)]),
               "the yaw cable's notch: it comes in from its free span and turns down")
    body = cut(body, xy_plate((zb - 1, ARM_NOTCH_Z + 0.01), [(*(u_ * sr_), CABLE_R + 0.1)])
               + xy_plate((zb - 1, ARM_NOTCH_Z + 0.01), [(*(u_ * sr_), 1.0), (*(u_ * (ARM_HUB_R + 3)), 1.0)]),
               "the yaw cable's snap-in keyhole: its tie point on the bracket")
    body = bed_chamfer(body, (1.0, 0.0, 0.0), name="shoulder_bracket")   # (it prints standing on its far end)
    sh.add("shoulder_bracket", body, C["joint"], printable=True,
           notes="PLA, one U: a hub under the shoulder-yaw horn (4 x M2 x 10, heads sunk 3 mm, through its boss, which carries "
                 "the yaw bearing's inner ring) sitting on the roll servo, and plates on its two large faces at its far "
                 "end (2 x M2 each); the horn-face plate carries the roll bearing's seat; the yaw cable snaps into the "
                 "slot in the hub's near-end rim")
    joint_screws(sh, "shoulder_bracket", "J0", "z", (0, 0), 0.0, -1, horn=-(zb + ARM_HUB_CB))
    for hz_ in (8.0, -8.0):
        for nm_, y_, d_ in (("horn", yh[1], (0, -1, 0)), ("rear", yr[0], (0, 1, 0))):
            L_ = 6                                                     # 3-4 mm into the corner hole
            hw.place_screw(sh, f"roll_{nm_}_plate_screw_{hz_:+.0f}", (22.5, y_, -SD_ + hz_), d_, L_, ["shoulder_bracket"],
                           "J1_servo", min_engagement=2.95, color=C["horn"], standard=hw.CASE,
                           note=f"ISO 14580 M2 x {L_} into the roll servo's far-end corner hole")
    count_screws(4)
    inner = cyl_z(ARM_BZ[0], ARM_BZ[1], 0, 0, BRG_RACES_R[0]) - cyl_z(ARM_BZ[0] - 1, ARM_BZ[1] + 1, 0, 0, BRG[0] / 2)
    sh.add("J0_bearing_inner", inner, C["horn"], mass=0.45 * BRG_G, geo="drawing", msrc="estimate", bom=BRG_NAME,
           notes=f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g} yaw bearing's inner ring (with its share of the balls), pressed on "
                 "the bracket's boss; its outer ring in the body's seat")
    outer = cyl_y(SO + 0.4, SO + 4.4, 0, -SD_, BRG[1] / 2) - cyl_y(SO, SO + 5, 0, -SD_, BRG_RACES_R[1])
    sh.add("J1_bearing_outer", outer, C["horn"], mass=0.55 * BRG_G, geo="drawing", msrc="estimate", bom=BRG_NAME,
           notes=f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g} roll bearing's outer ring (with its share of the balls), pressed "
                 "into the bracket's seat; its inner ring on the upper arm's boss")
    for nm, side_, along in (("J1_in", 1, (-1, 0, 0)), ("J1_out", -1, (1, 0, 0))):    # in on top, out underneath
        p0 = socket_point((0, SO, -SD_), (0, 1, 0), (1, 0, 0), side_)
        d = unit(socket_point((0, SO, -SD_), (0, 1, 0), (1, 0, 0), side_, 1.0) - p0)
        add_plug(sh, nm, p0, d, (1, 0, 0), along, run=3.0)


def build_arm_geometry(sh, ua, fa, pa, fi):
    SO, SD_, UL, FL, RP, JY = P["SH_OUT"], P["SH_DROP"], P["UPPER_L"], P["FORE_L"], P["PALM_BAR"], P["J4_Y"]
    CUR[0] = sh.name
    if ARM_BEARINGS:
        shoulder_with_bearings(sh, SO, SD_)
    else:
        # shoulder: a plate under the yaw horn; the roll servo hangs below it in a band, its shaft pointing out
        add_discs(sh, "J0", (0, 0, 0), (0, 0, -1), (1, 0, 0), disc=False)
        add_case(sh, "J1_servo", (0, SO, -SD_), (0, 1, 0), (1, 0, 0), disc=True)
        yr = (SO - SPAN + DH - SIDE, SO - DH + SIDE)                     # the band over the case's thickness, plates included
        xc = (S_FAR - S_NEAR) / 2
        ring = (Pos(xc, -SD_) * RectangleRounded(S_NEAR + S_FAR + 2 * (G + BAND), 2 * HW_, 5.0)
                - Pos(xc, -SD_) * RectangleRounded(S_NEAR + S_FAR + 2 * G, 2 * (S_HW + G), 3.2))
        band = Location(Plane(origin=(0, yr[1], 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0))) * extrude(ring, yr[1] - yr[0])
        plates_ = (xz_plate((SO - DH, SO - DH + SIDE), [(-S_NEAR + 5, -SD_ + 5, 5), (S_FAR - 5, -SD_ + 5, 5),
                                                        (-S_NEAR + 5, -SD_ - 5, 5), (S_FAR - 5, -SD_ - 5, 5)])
                   + xz_plate((SO - SPAN + DH, SO - SPAN + DH + SIDE), [(-S_NEAR + 5, -SD_ + 5, 5), (S_FAR - 5, -SD_ + 5, 5),
                                                                        (-S_NEAR + 5, -SD_ - 5, 5), (S_FAR - 5, -SD_ - 5, 5)]))
        if P["HOLDER"] != "A":                         # face plates only, reaching up to the neck
            plates_ = xz_plate((SO - DH, SO - DH + SIDE), [(-S_NEAR + 5, -SD_ + 5, 5), (S_FAR - 5, -SD_ + 5, 5),
                                                           (-S_NEAR + 5, -SD_ - 5, 5), (S_FAR - 5, -SD_ - 5, 5), (4.0, -SD_ + 12, 4),
                                                           (21.5, -SD_ + 7.0, 4.0), (21.5, -SD_ - 7.0, 4.0)])
            if P["HOLDER"] != "F":                     # holder F: the rear shell holds the rear face
                plates_ = plates_ + xz_plate((SO - SPAN + DH - SIDE, SO - SPAN + DH), [(-S_NEAR + 5, -SD_ + 5, 5), (S_FAR - 5, -SD_ + 5, 5),
                                                                                     (-S_NEAR + 5, -SD_ - 5, 5), (S_FAR - 5, -SD_ - 5, 5),
                                                                                     (4.0, -SD_ + 12, 4)])
                for sz in (1, -1):                     # the rear plate opens round the roll servo's two plugs
                    plates_ = plates_ - box(-SOCK_X - PLUG[0] / 2 - 0.5, -SOCK_X + PLUG[0] / 2 + 0.5, SO - SPAN + DH - SIDE - 1,
                                            SO - SPAN + DH + 0.5, -SD_ + sz * SOCK_Y - PLUG[1] / 2 - 0.5, -SD_ + sz * SOCK_Y + PLUG[1] / 2 + 0.5)
            band = None
            count_screws(4)
        yaw_circles = [(0, 0, POD), (-4.0, yr[0] + 4, 4.0), (18.0, yr[0] + 4, 4.0), (18.0, yr[1] - 4, 4.0)]
        if P["HOLDER"] == "F":
            # holder F at the shoulder (the user, 2026-10-19: as simple as it can be): one L, the yaw plate and a plate on the
            # roll servo's horn face, joined by a neck over the case; a flat cover over the plugs on its rear face where
            # SHOULDER_COVER (not in this fork). The elbow's cable runs under the case and crosses the roll joint in a free
            # loop just under the axis.
            yr_ = SO - SPAN + DH                                         # the case's rear face
            x0_, x1_ = -S_NEAR - 1.0, S_FAR + 1.0
            plates_ = xz_plate((SO - DH, SO - DH + SIDE), [(x0_ + 4, Z_PAD[0] - 1.0 - 4, 4), (x1_ - 4, Z_PAD[0] - 1.0 - 4, 4),
                                                           (x0_ + 4, -SD_ - S_HW - 1.0 + 4, 4), (x1_ - 4, -SD_ - S_HW - 1.0 + 4, 4)])
            yaw_circles = [(0, 0, YAW_DISC_R), (x0_ + 4, RC_Y[0] + 4, 4), (x1_ - 4, RC_Y[0] + 4, 4),
                           (x0_ + 4, SO - DH + SIDE + 1.0 - 4, 4), (x1_ - 4, SO - DH + SIDE + 1.0 - 4, 4)]   # (1 mm over
            # the horn-face plate: flush, their corner arcs met in hairline edges)
            if not SHOULDER_COVER:                     # no cover to reach: only the horn's disc and the neck's top (the user,
                n0_, n1_ = SO - SPAN + DH, yr[1] - 1.0   # 2026-10-21: the plate was wider than it needs, in the arms' way)
                yaw_circles = [(0, 0, YAW_DISC_R), (-1.5 + 3.0, n0_ + 3.0, 3.0), (13.0 - 3.0, n0_ + 3.0, 3.0),
                               (-1.5 + 3.0, n1_ - 3.0, 3.0), (13.0 - 3.0, n1_ - 3.0, 3.0)]
        if P["HOLDER"] == "F" and SHOULDER_COVER:
            zt = Z_PAD[0] - 0.2
            zb = -SD_ - SOCK_Y - PLUG[1] / 2 - 2.5                      # past the bottom plug
            xc1 = 22.5 + 3.0 + 1.5                                       # 1.5 past the far bosses
            cov = xz_plate(RC_Y, [(-16.8 + 3, zt - 3, 3), (xc1 - 3, zt - 3, 3), (-16.8 + 3, zb + 3, 3), (xc1 - 3, zb + 3, 3)])
            seat = RC_Y[0] + 1.55 + 0.25                                                          # the heads sunk into the bosses
            y_in = RC_Y[1] - 0.6
            for (xb_, zb_, y_end, rb_) in ((22.5, -SD_ + 8.0, yr_ - 0.05, 3.0), (22.5, -SD_ - 8.0, yr_ - 0.05, 3.0),
                                           NECK_BOSS + (yr_ - 0.05, 3.0)):
                cov = cov + cyl_y(y_in, y_end, xb_, zb_, rb_) - cyl_y(RC_Y[0] - 1, y_end + 1, xb_, zb_, 1.1)
                cov = cov - hw.counterbore((xb_, seat, zb_), (0, 1, 0), seat - RC_Y[0])
            count_screws(3)
            sh.add("shoulder_rear", cov, C["joint"], printable=True,
                   notes="PLA: a flat 1.2 mm cover over the roll servo's plugs and the cables on its rear face; 2 x M2 into the "
                         "case's far-end holes, 1 x M2 into the bracket's neck")
        if P["HOLDER"] != "A":
            for (hx_, hz_) in ROLL_FRONT_HOLES:      # after the drum's disc, which would fill them
                plates_ = plates_ - cyl_y(SO - DH - 1, SO - DH + SIDE + 1, hx_, -SD_ + hz_, 1.1)
        plates_ = cut(plates_, cyl_y(-100, 100, 0, -SD_, DR + 0.6), "the roll servo's horn turns in it")
        if P["HOLDER"] == "F":                          # over the case only (the top plug stands off its rear face), down to
            neck = box(-1.5, 13.0, SO - SPAN + DH, yr[1] - 1.0, -SD_ + S_HW + 1.0, Z_PAD[0] + 0.2)   # 1 mm over it
        else:
            neck = box(-1.5, 13.0, yr[0], yr[1], -SD_ + HW_ - 0.5, Z_PAD[0] + 0.2)    # clear of the roll servo's top plug (x 17-23)
        # and of the body's cable coming down behind it
        plate = disc_holes(xy_plate(Z_PAD, yaw_circles), "z", (0, 0), Z_PAD, HORN_N)
        lo, hi = sh.limit
        plate = cut(plate, yaw_slot(YAW_CABLE_R, math.pi / 2 - hi, math.pi / 2 - lo),
                    "arc slot: the body servo's cable down to the arm, over the yaw's range")
        body = plate + neck + plates_     # (holder F: the horn-face plate stops 1 mm under the yaw plate, joined to it by the
        # neck, so the slot over it cuts the yaw plate alone)
        for ang in (22.5, 112.5, 202.5, 292.5):
            hx_, hy_ = DISC_SCREW_R * math.cos(math.radians(ang)), DISC_SCREW_R * math.sin(math.radians(ang))
            body = cut(body, cyl_z(Z_PAD[0] - 30, Z_PAD[0], hx_, hy_, 2.1),
                       "driver hole to a shoulder-yaw horn screw: they go in before the roll servo")
        if band is not None:
            body = body + band
        if P["HOLDER"] == "F" and SHOULDER_COVER:       # the rear shell's screw threads into the neck
            body = body - hw.tap_hole((NECK_BOSS[0], SO - SPAN + DH, NECK_BOSS[1]), (0, 1, 0), 5.6)
        sh.add("shoulder_bracket", disc_holes(body, "z", (0, 0), Z_PAD, HORN_N), C["joint"], printable=True,
               notes="PLA, one L: the plate under the shoulder-yaw horn (4 x M2), a neck over the roll servo, a plate on its "
                     "horn face (4 x M2)" if P["HOLDER"] == "F" else
                     "PLA: bolts under the shoulder-yaw horn and carries the arm-roll servo between two face plates")
        joint_screws(sh, "shoulder_bracket", "J0", "z", (0, 0), 0.0, -1, horn=G + W)
        for (hx_, hz_) in ROLL_FRONT_HOLES:              # the horn-side plate into the roll servo's horn-face corner holes
            hw.place_screw(sh, f"roll_plate_screw_{hx_:+.0f}_{hz_:+.0f}", (hx_, SO - DH + SIDE, -SD_ + hz_), (0, -1, 0), 5,
                           ["shoulder_bracket"], "J1_servo", min_engagement=2.95, color=C["horn"],
                           note="ISO 14580 M2 x 5 into the roll servo's corner hole")
        if P["HOLDER"] == "F" and SHOULDER_COVER:
            seat = RC_Y[0] + 1.55 + 0.25
            for (xb_, zb_, L_, th_) in ((22.5, -SD_ + 8.0, 12, "J1_servo"), (22.5, -SD_ - 8.0, 12, "J1_servo"),
                                        NECK_BOSS + (12, "shoulder_bracket")):
                hw.place_screw(sh, f"shoulder_rear_screw_{xb_:+.0f}_{zb_:+.0f}", (xb_, seat, zb_), (0, 1, 0), L_, ["shoulder_rear"],
                               th_, min_engagement=3.0, color=C["horn"],
                               note=f"ISO 14580 M2 x {L_} through the rear shell's boss into the {'case' if th_ != 'shoulder_bracket' else 'neck'}")
        # the roll servo's plugs (its local y is +z): the cable from the body comes round the case's far end into the bottom
        # socket; the chain leaves from the top one, over the roll axis
        for nm, side_, along in (("J1_in", 1, (-1, 0, 0)), ("J1_out", -1, (1, 0, 0))):    # in on top, out underneath
            p0 = socket_point((0, SO, -SD_), (0, 1, 0), (1, 0, 0), side_)
            d = unit(socket_point((0, SO, -SD_), (0, 1, 0), (1, 0, 0), side_, 1.0) - p0)
            add_plug(sh, nm, p0, d, (1, 0, 0), along, run=3.0)
        count_screws(4)
    # upper arm: a flange on the roll horn, a yoke out to the elbow's discs
    CUR[0] = ua.name
    add_discs(ua, "J1", (0, 0, 0), (0, 1, 0), (1, 0, 0), disc=False)
    add_discs(ua, "J2", (XOFF_LEG, UL, 0), (1, 0, 0), rot=J2_ROT)
    xl, xr_ = XOFF_LEG + XB[0], XOFF_LEG + XA_LEG[1]
    if P["HOLDER"] == "F":
        # a round flange on the roll horn (the drum's lid), a short neck, and a cross bar UA_ROOT out joining the yoke's
        # two arms: inside UA_ROOT only the 14 mm lid and neck turn, so the roll servo can sit close under the body
        fy = FLANGE_Y
        # (2026-10-22, the user: smooth joints, fewer diameters) the flange and the ring round the horn screws' heads
        # one cylinder (r 11.3) out to the cross bar, a 3.6 x 10 stadium, the arms' tails round its ends (a 3 x 10 box
        # bar stood out of the tails' outline); the 2.4 mm hub under the flange stays while the shoulder's plate has
        # screw heads round the roll horn (0.55 mm proud of its face, 11 mm out). The bar stays within 10.6 of the
        # roll horn, as the box did: the elbow servo's case turns 14.1 round J2 between the arms (a round bar r 4.2
        # at 11.5 stopped the elbow at +-17 deg, 2026-10-22)
        y_t, r_t, z_t = UA_ROOT + 1.8, 1.8, 3.2          # the bar's axis, its ends' radius and their offset: y 7.0..10.6
        hub_ = cyl_y(G, fy[0] + 0.01, 0, 0, BOSS_R) + cyl_y(fy[0], y_t, 0, 0, POD - 0.5)
        hub_ = disc_holes(hub_, "y", (0, 0), (G, fy[1]), HORN_N)
        bore_ = cyl_y(fy[1], y_t + r_t + 1.0, 0, 0, 8.4)
        if ARM_BEARINGS:                              # the roll bearing's inner ring on a 17 mm boss, the hub one
            # cylinder past it (r 11.3) with its floor for the horn's 4 screws (M2 x 10), the driver's bore beyond
            yb_ = BRG[2] + 0.4 + 0.25                              # 4.65: past the bearing's outer face, its shoulder
            hub_ = cyl_y(G, yb_ + 0.01, 0, 0, BRG[0] / 2) + cyl_y(yb_, y_t, 0, 0, POD - 0.5)
            hub_ = disc_holes(hub_, "y", (0, 0), (G, yb_ + 2.5), HORN_N)
            bore_ = cyl_y(yb_ + 2.5, y_t + r_t + 1.0, 0, 0, 8.4)        # (the floor 2.5: the cross bar clears it)
        hub_ = cut(hub_, bore_, "a driver reaches the roll horn's screws along the axis")
        # the cross bar from the hub out to the arms (their ends inside them), open in the middle for the driver
        bar_ = (yz_plate((xl + BAR_IN, -8.4), [(y_t, z_t, r_t - 0.3), (y_t, -z_t, r_t - 0.3)])
                + yz_plate((8.4, xr_ - BAR_IN), [(y_t, z_t, r_t - 0.3), (y_t, -z_t, r_t - 0.3)]))
        # (open between x -8.4 and 8.4 for the driver to the roll horn's screws, its ends flat: the bore's round cut the
        # bar's flat top in a 0.13 mm wedge)
        xb = (XOFF_LEG + XB[0], XOFF_LEG + XB[1])
        grow = yz_plate(xb, [(UA_ROOT + 7.0, -4.5, 6.5), (UL - 6.0, -6.0, 5.0)])     # the rear arm over the cable's run
        ua_rings = {}                                 # as the calf (the user, 2026-10-22): the horn arm straight on the
        # horn with a teardrop centre hole, the rear-disc boss a ring of its own, the rear arm with no centre hole
        arm_ = disc_holes(yoke(UL, 0, [(y_t, z_t, r_t), (y_t, -z_t, r_t)], x_face=XOFF_LEG, rings=ua_rings, xa=XA_LEG,
                               tip=FORCED_UP_DIR["upper_arm_bracket"], rot=J2_ROT, arm_centre=False) + grow,
                          "x", (UL, 0), xb, DISC_N, rot=J2_ROT, centre=False)   # (the growth covered the rear arm's holes)
        SCREWS[CUR[0]] -= DISC_N
        ua.add("upper_arm_bracket", hub_ + bar_ + arm_, C["joint"], printable=True,
               notes="PLA: a round hub on the roll horn (4 x M2), a cross bar and a yoke over the elbow servo's "
                     "horn and disc (its boss a ring of its own)")
    else:
        flange = xz_plate((G, G + W), [(0, 0, POD), (xl + 5, 0, 5.0), (xr_ - 5, 0, 5.0)])
        flange = disc_holes(flange, "y", (0, 0), (G, G + W), HORN_N)
        ua.add("upper_arm_bracket", flange + yoke(UL, 0, (G + 7.0, 0, 6.0), x_face=XOFF), C["joint"], printable=True,
               notes="PLA: a flange on the roll horn (4 x M2), a yoke over the elbow servo's horn and disc")
    joint_screws(ua, "upper_arm_bracket", "J1", "y", (0, 0), 0.0, 1,
                 horn=(BRG[2] + 0.65 + 2.5) if ARM_BEARINGS else FLANGE_Y[1] if P["HOLDER"] == "F" else G + W)
    if ARM_BEARINGS:
        inner = cyl_y(0.4, BRG[2] + 0.4, 0, 0, BRG_RACES_R[0]) - cyl_y(-1, BRG[2] + 1, 0, 0, BRG[0] / 2)
        ua.add("J1_bearing_inner", inner, C["horn"], mass=0.45 * BRG_G, geo="drawing", msrc="estimate", bom=BRG_NAME,
               notes=f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g} roll bearing's inner ring (with its share of the balls), "
                     "pressed on the upper arm's boss; its outer ring in the shoulder's seat")
    if P["HOLDER"] == "F":
        add_rings(ua, "J2", ua_rings)
        joint_screws(ua, "upper_arm_bracket", "J2", "x", (UL, 0), XOFF_LEG, 1, horn=XA_LEG[1], disc_outer=SPACER + G + W,
                     through={"disc": ("J2_ring_disc",)}, rot=J2_ROT)
    else:
        joint_screws(ua, "upper_arm_bracket", "J2", "x", (UL, 0), XOFF, 1, horn=XA[1], disc_outer=SPACER + G + W)
    # forearm: the elbow and wrist servos end to end in one shell
    CUR[0] = fa.name
    add_case(fa, "J2_servo", (0, 0, 0), (1, 0, 0), (0, 1, 0))
    add_case(fa, "J3_servo", (0, FL, 0), (1, 0, 0), (0, -1, 0))
    wz, jz = S_HW + 0.8 + PLUG[2] + 2.0 + 0.55, S_HW + 0.8 + PLUG[2] + 2.0 + 1.8 + 1.2
    for nm, sol, note in pair_holder(FL, {"top": (-S_NEAR - 1.0, FL + S_NEAR + 1.0, wz + 1.2), "bottom": (12.0, FL - 12.0, jz)},
                                     hump=(-S_NEAR - 1.0, FL + S_NEAR + 1.0, wz + 1.2), hump_bottom=(12.0, FL - 12.0, jz),
                                     crossed=(0.0, FL), swept={0.0: sweep_of((194.0, 262.0), fa.joint, -1),
                                                               FL: sweep_of((237.0, 284.0), pa.joint, +1)},
                                     outer=not HANG, used={"top": (True, True), "bottom": (True, True)},
                                     trim={0.0: sweep_of((194.0, 262.0), fa.joint, -1, ELBOW_KEEP)}):
        # (the hanging fork's forearm as its thighs, the user 2026-10-22: the front plate across the far ends, its 4
        # screws sunk; the short rear cover, black, its lips on to all four sockets, every one in use here; 2026-10-23,
        # the user: cut back at the elbow where the chain coming in swings past, which stopped the elbow at -0.65 rad;
        # over ELBOW_KEEP, the elbow's travel the skills use: over the full -2.2 it took every lip at the elbow end)
        fa.add(f"forearm_{nm}", sol, C["side"] if (HANG and nm == "rear") or not nm.startswith(("cover", "rear")) else C["joint"],
               printable=True, notes=note)
    if P["HOLDER"] == "F":
        pair_screws(fa, FL, ("J2_servo", "J3_servo"), "forearm_plates", "forearm_rear", outer=not HANG)
    # the chain comes in on top from the shoulder, a jumper joins the two bottom sockets, and it leaves on top for the
    # claw: over the outside of both bends in the standing pose (the elbow servo's local y is -z, the wrist servo's +z)
    for nm, (face, lng), s, along in (("J2_in", ((0, 0, 0), (0, 1, 0)), 1, (0, -1, 0)),
                                      ("J2_jump", ((0, 0, 0), (0, 1, 0)), -1, (0, 1, 0)),
                                      ("J3_jump", ((0, FL, 0), (0, -1, 0)), 1, (0, -1, 0)),
                                      ("J3_out", ((0, FL, 0), (0, -1, 0)), -1, (0, 1, 0))):
        p0 = socket_point(face, (1, 0, 0), lng, s)
        d = unit(socket_point(face, (1, 0, 0), lng, s, 1.0) - p0)
        add_plug(fa, nm, p0, d, lng, along, run=3.0)
    # palm: a yoke over the wrist's discs, a bar, the claw servo in a band, the fixed jaw
    CUR[0] = pa.name
    add_discs(pa, "J3", (0, 0, 0), (1, 0, 0))
    add_case(pa, "J4_servo", (0, JY, 0), (1, 0, 0), (0, 1, 0))
    yb = RP + 3.0
    bar = cyl_x(XB[0] + BAR_IN, XA[1] - BAR_IN, yb, 0, 2.7) & box(-100, 100, -100, yb + 1.5, -100, 100)
    tail_ = (yb, 0, 3.0)
    if HANG:                                          # (2026-10-22, the user: smooth the palm's joints) a whole round bar
        # and the arms' tails round it, as big as the room between the wrist servo's case corners (13.8 mm from the
        # wrist axis) and the finger's arms (11.8 from the claw axis) allows; the neck a loft flaring from the bar to
        # the claw servo's plate (a 12 mm box on a 5.4 mm bar before)
        yb = RP + 2.4
        tail_ = (yb, 0, 3.6)
        bar = cyl_x(XB[0] + BAR_IN, XA[1] - BAR_IN, yb, 0, 3.3)
    y_s0, y_s1 = JY - S_NEAR - G - BAND, JY + S_FAR + G + BAND
    neck = box(CASE_X[0] + 1, CASE_X[1] - 1, yb - 1.0, y_s0 + 1.0, -6.0, 6.0)
    if P["HOLDER"] == "A":
        sleeve = (yz_plate(SHELL_X, [(y_s0 + 5, HW_ - 5, 5), (y_s1 - 5, HW_ - 5, 5), (y_s0 + 5, -HW_ + 5, 5), (y_s1 - 5, -HW_ + 5, 5)])
                  - box(CASE_X[0], CASE_X[1], JY - S_NEAR - G, JY + S_FAR + G, -S_HW - G, S_HW + G)
                  - cyl_x(SHELL_X[0] - 1, SHELL_X[1] + 1, JY, 0, DR + 0.6))
        count_screws(4)
    else:                                             # two face plates; the neck reaches them, short of the case
        sleeve = face_plates((JY,), JY - S_NEAR - 1.0, JY + S_FAR + (4.0 if P["HOLDER"] == "F" else 1.0),
                             [(JY - 7.5, 8.0), (JY - 7.5, -8.0), (JY + 22.5, 8.0), (JY + 22.5, -8.0)], rear=P["HOLDER"] != "F")
        neck = box(SHELL_X[0], SHELL_X[1], yb - 1.0, JY - S_NEAR - G - 0.2, -6.0, 6.0)
        if HANG:
            y_n = JY - S_NEAR - G - 0.2                  # short of the case's near end
            w_n, x_n = SHELL_X[1] - SHELL_X[0], (SHELL_X[0] + SHELL_X[1]) / 2
            neck = blade([(yb, 0, w_n, 6.2, 3.0), (yb + 0.6 * (y_n - yb), 0, w_n, 10.4, 3.0), (y_n, 0, w_n, 12.0, 3.0)], x_n)
    y_j = JY + S_FAR + 1.0 + 0.3 if P["HOLDER"] == "F" else y_s1 - 3.0   # past the claw servo's far end and its rear shell
    # the fixed jaw: from the front plate it bows down and rises to its tip (its top face the grip face)
    tip_p = JY + CLAW_TIP
    Lp = tip_p - y_j
    # (its underside kept nearly straight, so the claw stands on its tip cap's sole, not on the jaw's belly; CZ < 0: the
    # same jaw mirrored above the finger)
    jaw_p = claw_jaw([(y_j, -6.0 * CZ, SHELL_X[1] - SHELL_X[0], 12.0, 4.5),
                      (y_j + 4.0, -6.0 * CZ, SHELL_X[1] - SHELL_X[0] - 1.0, 12.0, 4.5),
                      (y_j + 0.2 * Lp, -9.83 * CZ, 23.0, 7.15, 2.4), (y_j + 0.5 * Lp, -8.84 * CZ, 21.0, 9.1, 3.2),
                      (y_j + 0.75 * Lp, -7.52 * CZ, 18.0, 9.0, 3.0), (y_j + 0.92 * Lp, -5.92 * CZ, 15.0, 7.8, 2.8),
                      (tip_p, -4.5 * CZ, 12.0, 7.0, 2.4)], CZ, y_j + 10.0, ((y_j + 10.0, -8.5 * CZ), (tip_p, -3.0 * CZ)),
                     **({} if CLAW_FLIP else {"sole": (3.6, 1.2)}))
    jaw = jaw_p["jaw"]
    rings_ = ring_dict()
    shell_ = yoke(0, 0, tail_, rings=rings_) + bar + neck + sleeve + jaw
    if P["HOLDER"] == "F":                          # the jaw's root, on the front plate past the case's far end
        shell_ = shell_ + box(SHELL_X[0] + 0.5, CASE_X[1] + SIDE, JY + S_FAR + 1.0 + 0.3, y_j + 6.0, *sorted((-11.0 * CZ, 4.0 * CZ)))
        # (its floor 1 mm inside the jaw's underside: level with it, it left a sliver)
    if P["HOLDER"] == "F":
        # a flat cover over the claw servo's rear face and its plug (the user, 2026-10-19: as simple as it can be; the
        # cable from the wrist runs open along the palm's rear side)
        y1_ = max(JY + S_FAR + 1.0, JY + 22.5 + 3.3 + 0.4)   # (past its bosses: at 60.5 they stood 0.3 proud of its end)
        pr_ = rear_shell(PALM_COVER_Y0, y1_, (JY,), [], [(JY + 22.5, 8.0), (JY + 22.5, -8.0)],
                         lip_z=PALM_LIP_Z, case_y=(JY - S_NEAR, JY + S_FAR), start_open=True, boss_r=3.3, corner_r=2.5)
        if PALM_COVER_Y0 < yb + 3.3:                 # (a cover starting past the bar needs no notch)
            pr_ = cut(pr_, cyl_x(XB[0] - 1, XA[1] + 1, yb, 0, 3.0 + 0.3)
                      + box(XB[0] - 1, XA[1] + 1, PALM_COVER_Y0 - 1.0, yb, -3.3, 3.3),
                      "a notch: the palm's bar between the wrist arms passes")
        pa.add("palm_rear", pr_,
               C["joint"], printable=True,
               notes="PLA: a flat 1.2 mm cover over the claw servo's rear face and its plug, 2 x M2 into its far-end corner "
                     "holes")
    shell_ = cut(shell_, horn_sinks((0, 0), XA[1] - HORN_SINK), "the wrist horn screws' heads sunk (M2 x 6)")
    pa.add("palm_shell", shell_, C["joint"], density=PLA * 0.8, printable=True,
           notes="PLA, one piece: wrist yoke, a plate on the claw servo's horn face, the fixed jaw" if P["HOLDER"] == "F"
           else "PLA, one piece: wrist yoke, band round the claw servo, the fixed jaw")
    pa.add("grip_strip", jaw_p["strip"], C["foot"], density=TPU, printable=True,
           notes="Bambu TPU 90A, printed flat apart: the fixed jaw's ribbed grip strip, slid into its dovetail channel from "
                 "the tip (it bends into the jaw's curve), held by the tip cap")
    pa.add("claw_pad", jaw_p["cap"], C["foot"], density=TPU, printable=True,
           notes="Bambu TPU 90A, printed apart: the fixed jaw's tip cap, pressed over its barbed stub; it stops the grip "
                 "strip" + ("" if CLAW_FLIP else " and is the claw's walking toe"))
    hw.bore(f"{pa.name}/claw_pad", jaw_p["stub"], "the tip cap's socket: the jaw's barbed stub fits in it")
    add_rings(pa, "J3", rings_)
    joint_screws(pa, "palm_shell", "J3", "x", (0, 0), 0.0, 1, horn=XA[1] - HORN_SINK, disc_outer=SPACER + G + W,
                 through=ring_screws("J3"))
    if P["HOLDER"] == "F":
        for (hy, hz) in [(JY - 7.5, 8.0), (JY - 7.5, -8.0), (JY + 22.5, 8.0), (JY + 22.5, -8.0)]:
            hw.place_screw(pa, f"palm_plate_screw_{hy:+.0f}_{hz:+.0f}", (FRONT_SEAT, hy, hz), (-1, 0, 0), 6, ["palm_shell"],
                           "J4_servo", min_engagement=3.0, color=C["horn"], note="ISO 14580 M2 x 6 into the case's corner hole",
                           standard=hw.CASE)
        for (hy, hz) in [(JY + 22.5, 8.0), (JY + 22.5, -8.0)]:
            hw.place_screw(pa, f"palm_rear_screw_{hy:+.0f}_{hz:+.0f}", (REAR_SEAT, hy, hz), (1, 0, 0),
                           6 if hw.THREE else 12, ["palm_rear"], "J4_servo", min_engagement=3.0, color=C["horn"],
                           standard=hw.CASE,
                           note="ISO 14580 M2 x 12 through the boss into the case's corner hole")
    sk = int(CZ)                                                           # the socket away from the finger (side +1:
    p0 = socket_point((0, JY, 0), (1, 0, 0), (0, 1, 0), sk)                # the bottom one, local y is -z), rear face
    add_plug(pa, "J4_in", p0, unit(socket_point((0, JY, 0), (1, 0, 0), (0, 1, 0), sk, 1.0) - p0), (0, 1, 0), (0, -1, 0),
             run=3.0)
    # finger: a yoke over the claw servo's discs, its arms along the band, a bridge past the claw servo, the moving jaw
    CUR[0] = fi.name
    add_discs(fi, "J4", (0, 0, 0), (1, 0, 0))
    yB, zB = S_FAR + G + BAND + 8.0, 9.0 * CZ     # the bridge's arc clears the claw servo's plug as the finger opens
    arms, rings_ = None, ring_dict()
    for xr, n in ((XA, HORN_N), (XB, DISC_N)):
        a = arm_on_disc(yz_plate(xr, [(0, 0, POD), (yB, zB, 5.3)]), xr, n, 0, 0, 0.0, rings_)   # the bridge's ends inside the arms
        arms = a if arms is None else arms + a
    bridge = cyl_x(XB[0] + BAR_IN, XA[1] - BAR_IN, yB, zB, 5.0)
    # the finger's jaw: from the bridge it bows up and comes down to meet the fixed jaw's tip (its underside the grip face)
    Lf = CLAW_TIP - yB
    jaw_f = claw_jaw([(yB - 2.0, zB, 30.0, 9.0, 4.0), (yB + 2.0, zB, 29.0, 9.0, 4.0), (yB + 0.2 * Lf, 10.59 * CZ, 21.0, 8.8, 3.4),
                      (yB + 0.5 * Lf, 9.12 * CZ, 19.0, 9.8, 3.2), (yB + 0.75 * Lf, 7.31 * CZ, 16.0, 9.4, 3.0),
                      (yB + 0.92 * Lf, 5.36 * CZ, 13.0, 7.7, 2.8), (CLAW_TIP, 4.5 * CZ, 11.0, 7.0, 2.4)], -CZ, yB + 8.0,
                     ((yB + 8.0, 8.5 * CZ), (CLAW_TIP, 3.0 * CZ)), **({"sole": (2.4, 1.2)} if CLAW_FLIP else {}))
    # (the walking toe's sole 2.4 at its back, not the fixed jaw's 3.6: the finger's underside rises 32 deg there, and
    # 3.6 left the cap's back edge a 58 deg wedge, under 0.8 mm for its first 0.5 mm)
    # (each station's inner side 2 mm past the flat grip face, so the face is cut flat its whole length)
    fi.add("finger_jaw", cut(arms + bridge + jaw_f["jaw"], horn_sinks((0, 0), XA[1] - HORN_SINK),
                             "the claw horn screws' heads sunk (M2 x 6)"), C["joint"], density=PLA * 0.8, printable=True,
           notes="PLA, one piece: yoke over the claw servo's horn and disc, the moving jaw on the centre line")
    fi.add("grip_strip", jaw_f["strip"], C["foot"], density=TPU, printable=True,
           notes="Bambu TPU 90A, printed flat apart: the finger's ribbed grip strip, slid into its dovetail channel from "
                 "the tip, held by the tip cap")
    fi.add("finger_cap", jaw_f["cap"], C["foot"], density=TPU, printable=True,
           notes="Bambu TPU 90A, printed apart: the finger's tip cap, pressed over its barbed stub; it stops the grip strip"
                 + (" and is the claw's walking toe" if CLAW_FLIP else ""))
    hw.bore(f"{fi.name}/finger_cap", jaw_f["stub"], "the tip cap's socket: the jaw's barbed stub fits in it")
    add_rings(fi, "J4", rings_)
    joint_screws(fi, "finger_jaw", "J4", "x", (0, 0), 0.0, 1, horn=XA[1] - HORN_SINK, disc_outer=SPACER + G + W,
                 through=ring_screws("J4"))


# joint ranges (rad): what the gym's crab tasks expect; the parts may allow less.
# The arm's roll (J1): -4.75 in the fork (the user, 2026-10-21: the arm rolls on past -180 deg, up over the
# body); -1.5 before (no part stops it: analysis/arm_range.py)
J1_LO = -4.75 if HANG else -1.5
JLIM = {
    "LF_J0_joint": (-2.75, 0.7), "LF_J1_joint": (J1_LO, 1.4), "LF_J2_joint": (-2.2, 1.65), "LF_J3_joint": (-2.1, 1.65),
    "LF_J4_joint": (-1.6, 0.1), "RF_J0_joint": (-0.7, 2.75), "RF_J1_joint": (J1_LO, 1.4), "RF_J2_joint": (-1.65, 2.2),
    "RF_J3_joint": (-1.65, 2.1), "RF_J4_joint": (-0.1, 1.6),
    "LM_J0_joint": (-0.75, 1.0), "LM_J1_joint": (-2.4, 1.5), "LM_J2_joint": (-2.9, 1.8),
    "RM_J0_joint": (-1.0, 0.75), "RM_J1_joint": (-1.5, 2.4), "RM_J2_joint": (-1.8, 2.9),
    "LR_J0_joint": (-0.6, 1.5), "LR_J1_joint": (-2.4, 1.6), "LR_J2_joint": (-2.9, 1.8),     # yaw: 2.75 cut to
    "RR_J0_joint": (-1.5, 0.6), "RR_J1_joint": (-1.6, 2.4), "RR_J2_joint": (-1.8, 2.9),     # 1.5 for the cable's slot;
    # the knees: -2.4 opened to -2.9 (the leg stands at -2.47: its foot halfway between hip lift and knee), the
    # whole-robot sweep sets where the parts let it fold
}
if HANG:                                           # a hanging hip's yaw: as far as the cable's slot reaches
    for key, (lo_, hi_) in YAW_SLOT.items():
        JLIM[f"L{key[1]}_J0_joint"] = (lo_ - 0.05, hi_ + 0.05)
        JLIM[f"R{key[1]}_J0_joint"] = (-hi_ - 0.05, -lo_ + 0.05)

# the standing pose the cables are drawn in (analysis/home.json; solved after the parts are built): the covers' lips
# are cut to the angles the crossing cables sweep from it
_hf = ROOT / "analysis" / "home.json"
_hs = json.loads(_hf.read_text()) if _hf.exists() else {}
HOME_GUESS = dict(_hs.get("legs", {}), **_hs.get("arm_pose", {}).get("arm", {}))
for pre in ("LM", "LR"):
    build_leg_geometry(*leg(pre, P[pre], [JLIM[f"{pre}_J{i}_joint"] for i in range(3)]))
log("legs")
build_arm_geometry(*arm("LF", [JLIM[f"LF_J{i}_joint"] for i in range(5)]))
log("arm")

# right side = mirror of the left (geometry about the XZ plane; joint origins y -> -y)
for lname in [n for n in list(links) if n.startswith("L") and n[1] in "MRF"]:
    L = links[lname]
    rname = "R" + lname[1:]
    parent = L.parent if L.parent == "base_link" else "R" + L.parent[1:]
    ox, oy, oz = L.origin
    R_ = link(rname, parent, "R" + L.joint[1:], (ox, -oy, oz), L.axis, JLIM["R" + L.joint[1:]])
    tag_l, tag_r = lname.removesuffix("_link"), rname.removesuffix("_link")
    for it in L.items:                       # a screw's name carries its link's tag: the mirror's carries its own
        nm_ = tag_r + it.name[len(tag_l):] if it.name.startswith(tag_l + "_") else it.name
        R_.add(nm_, mirror(it.solid, about=Plane.XZ), it.color, mass=it.mass_g, geo=it.geo, msrc=it.msrc,
               printable=it.printable, bom=it.bom, notes=it.notes)
order = ["base_link"] + [n for n in links if n != "base_link"]
# every screw is placed (hw.place_screw); the count made as the holes were cut is a cross-check
placed = sum(1 for n in order for it in links[n].items if it.bom.startswith("screw "))
counted = sum(SCREWS.get(n if n[0] != "R" or n == "base_link" else "L" + n[1:], 0) for n in order)
log("mirrored")


# ============================================================== kinematics, mass properties, standing pose
def joint_T(lk, q):
    T = trimesh.transformations.rotation_matrix(q, lk.axis)
    T[:3, 3] = np.array(lk.origin)
    return T


def world_transforms(qmap):
    Tw = {"base_link": np.eye(4)}
    for n in order[1:]:
        lk = links[n]
        Tw[n] = Tw[lk.parent] @ joint_T(lk, qmap.get(lk.joint, 0.0))
    return Tw


def tess(solid, tol, ang):
    from checks.common import fast_triangles
    return fast_triangles(solid, tol, ang)


_mesh, _item_mesh = {}, {}


def item_mesh(lname, it):
    key = (lname, it.name)
    if key not in _item_mesh:
        vs, tris = tess(it.solid, 0.1, 0.4)
        _item_mesh[key] = trimesh.Trimesh(np.array(vs), np.array(tris), process=False)
    return _item_mesh[key]


LUMPS = ("screws", "wiring_body")      # masses only, spread through a link: no part of their own to clash


def mesh_of(lname):
    if lname not in _mesh:
        _mesh[lname] = trimesh.util.concatenate([item_mesh(lname, it) for it in links[lname].items if it.name not in LUMPS])
    return _mesh[lname]


def link_props(lk):
    M, mc, items = 0.0, np.zeros(3), []
    for it in lk.items:
        m = it.mass_g / 1000
        vol, c, I = cadcache.props(it.solid)          # (one BRepGProp call, kept by the shape: cadcache.py)
        c, vol = c / 1000, vol * 1e-9
        I = I * 1e-15 * (m / vol) if vol > 0 else np.zeros((3, 3))
        items.append((m, c, I)); M += m; mc += m * c
    com = mc / M
    It = np.zeros((3, 3))
    for m, c, I in items:
        d = c - com
        It += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M, com, It


def leg_home(a1, side=1):
    """J1, J2 for a leg whose thigh rises a1 rad and whose foot stands halfway between the hip-lift and knee axes
    (horizontally): that splits the standing load evenly between the two servos and keeps both levers short."""
    L_T = P["THIGH_L"]
    reach = P["CALF_L"] + TOE_REACH
    dy = 0.5 * L_T * math.cos(a1)                     # foot inward of the knee by half the thigh's run
    calf = -math.pi / 2 - math.asin(dy / reach)       # calf angle from +y (outward), leaning in
    return side * a1, side * (calf - a1)


A1 = float(os.environ.get("CRAB_A1", 0.7))
HOME = {}
for pre, yaw in (("LM", -0.10), ("LR", 0.25)):
    j1, j2 = leg_home(A1)
    HOME.update({f"{pre}_J0_joint": yaw, f"{pre}_J1_joint": j1, f"{pre}_J2_joint": j2})
    HOME.update({f"R{pre[1]}_J0_joint": -yaw, f"R{pre[1]}_J1_joint": -j1, f"R{pre[1]}_J2_joint": -j2})


def foot_z():
    Tw = world_transforms(HOME)
    p = Tw["LM_calf_link"] @ np.array([XM_LEG, P["CALF_L"] + TOE_REACH, 0, 1.0])
    return float(p[2])


HOME_FILE = ROOT / "analysis" / "home.json"
ARM_J = ["LF_J0_joint", "LF_J1_joint", "LF_J2_joint", "LF_J3_joint"]


def arm_levers(q, pv):
    """Lowest point of the claw's toe (its contact) and each arm joint's moment arm for a vertical load there."""
    qm = dict(HOME, **dict(zip(ARM_J, q)), LF_J4_joint=0.0)
    Tw = world_transforms(qm)
    w = (Tw[f"LF_{TOE_LINK}_link"] @ pv).T
    c = w[int(w[:, 2].argmin()), :3]
    lev = {}
    for n in ("LF_upper_arm_link", "LF_forearm_link", "LF_palm_link"):
        T = Tw[n]
        lev[n] = abs(np.dot(T[:3, :3] @ np.array(links[n].axis), np.cross(c - T[:3, 3], [0, 0, 1.0])))
    return c, lev, Tw


ARM_STYLE = os.environ.get("CRAB_ARM_STYLE", "target" if HANG else "fold")   # "target": the standing arm as near
# ARM_TARGET as the floor contact allows; "crab": elbows out by ELBOW_OUT; "fold": the original's pose search
ARM_TARGET = (-0.75, -0.96, 0.04, -1.52)   # (J0..J3, rad) the user's left arm posed in Studio, 2026-10-21: J0 -43, J1 -55,
                                   # J2 2.3, J3 -87 deg, "very approximate": elbows out, the claw on the floor
ELBOW_OUT = (15.0, 4.0)            # crab style: the elbow at least this far outside the roll joint (mm, sideways) and
                                   # outside the line from the roll joint to the wrist, seen from above
ARM_COST = (1.0, 0.5, 4.0 if ARM_STYLE == "crab" else 20.0)   # the arm pose's cost: mm of the contact ahead of the body's plates, mm of the longest
                                   # moment arm (roll, elbow, wrist), mm per rad of roll (a rolled yoke stands up under the
                                   # body's edge); the user, 2026-10-19: claws folded in front, not stretched out
MID_CLEAR = float(os.environ.get("CRAB_MID_CLEAR", 10.0))   # the arms' parts keep this far off the mid-plane: the
                                   # claws clear each other as they yaw
CLAW_Y = (20.0, float(os.environ.get("CRAB_CLAW_YMAX", 100.0)))   # the claw's contact this far out from the mid-plane:
                                   # in front of the body (64 mm half-width), not out to the side
WRIST_FOLD = -1.8                  # the standing wrist folds no further (its range: -1.85)
ELBOW_TURN = np.array([XOFF_LEG + X_C, UA_ROOT + W + 5.0, -11.0])   # (upper arm) the elbow cable turns here from its run past
                                   # the cross bar to the rear arm, on to the elbow's loop
ARM_SEEDS = [(-1.4217, 0.6870, 0.6362)]   # yaw, roll, elbow the search starts from besides its random ones: the original
                                   # crab's standing arm (robots/crab-hd1910, 2026-10-19), which this body, 1.5 mm lower
                                   # on its feet, needs only a little changed (the random search alone stood it further out)


def elbow_out(Tw_):
    """Crab style: the left elbow (the forearm's origin, J2) outside the roll joint (the upper arm's, J1) by ELBOW_OUT[0]
    and outside the line from it to the wrist (the palm's, J3) by ELBOW_OUT[1], seen from above."""
    if ARM_STYLE != "crab":
        return True
    p1, p2, p3 = (Tw_[n][:2, 3] for n in ("LF_upper_arm_link", "LF_forearm_link", "LF_palm_link"))
    d, e = p3 - p1, p2 - p1
    return p2[1] - p1[1] >= ELBOW_OUT[0] and (d[0] * e[1] - d[1] * e[0]) / max(np.linalg.norm(d), 1e-6) >= ELBOW_OUT[1]


def arm_cost(c, lev, q):
    if ARM_STYLE == "target":                      # mm-equivalent: 100 per rad^2 away from the user's pose
        return 100.0 * float(sum((a - b) ** 2 for a, b in zip(q, ARM_TARGET)))
    return ARM_COST[0] * (c[0] - X1) + ARM_COST[1] * max(lev.values()) + ARM_COST[2] * abs(q[1])


def solve_arm_home():
    """The claws stand as front feet, folded in front of the body. Search yaw, roll, elbow and wrist for the pose whose
    walking tip cap (CLAW_TOE) meets the floor at the feet's height in front of the body at the least ARM_COST (close in, short
    moment arms, little roll), nothing else of the claw within 1 mm of the floor, MID_CLEAR off the mid-plane, and no
    clash."""
    Z = foot_z()
    # the claw stands on its fixed jaw's TPU tip cap; everything else on the claw keeps 1 mm off the floor
    toe = [it for it in links[f"LF_{TOE_LINK}_link"].items if it.name == CLAW_TOE][0]
    jv = item_mesh(f"LF_{TOE_LINK}_link", toe).vertices
    pv = np.c_[jv, np.ones(len(jv))].T
    rest = {n: np.c_[v, np.ones(len(v))].T[:, ::9] for n, v in (
        (n_, np.vstack([item_mesh(n_, it).vertices for it in links[n_].items if it.name not in (CLAW_TOE, "screws")]))
        for n_ in ("LF_palm_link", "LF_finger_link"))}

    def toe_lowest(Tw_, cz):                        # the toe the claw's lowest point, by 1 mm
        return min(float((Tw_[n] @ v)[2].min()) for n, v in rest.items()) > cz + 1.0
    rng = np.random.default_rng(0)
    cands = []
    w3 = np.linspace(WRIST_FOLD, 1.6, 25)
    seeds = list(ARM_SEEDS) + ([tuple(HOME_GUESS[j] for j in ARM_J[:3])] if all(j in HOME_GUESS for j in ARM_J[:3]) else [])
    starts = [list(s_) for s_ in seeds for _ in range(25)]
    if ARM_STYLE == "target":                      # round the user's pose, wider
        starts = [list(ARM_TARGET[:3])] + [list(np.array(ARM_TARGET[:3]) + rng.normal(0, 0.15, 3)) for _ in range(400)]
    for k_s in range(len(starts) + 8000):           # yaw, roll, elbow near the seeds, then at random; the wrist solved for
        if k_s < len(starts):                       # the floor contact
            q = list(np.array(starts[k_s]) + (rng.normal(0, 0.05, 3) if k_s % 25 and ARM_STYLE != "target" else 0.0)) + [0.0]
        else:
            q = [rng.uniform(-2.0, -0.2), rng.uniform(-1.4, 1.35), rng.uniform(-1.5, 1.6), 0.0]
        hz = [arm_levers(q[:3] + [w], pv)[0][2] - Z for w in w3]
        for k in range(len(w3) - 1):
            if hz[k] * hz[k + 1] > 0:
                continue
            a_, b_, ha = w3[k], w3[k + 1], hz[k]
            for _ in range(12):
                m_ = (a_ + b_) / 2
                hm = arm_levers(q[:3] + [m_], pv)[0][2] - Z
                if ha * hm <= 0:
                    b_ = m_
                else:
                    a_, ha = m_, hm
            q_ = q[:3] + [(a_ + b_) / 2]
            c, lev, Tw_ = arm_levers(q_, pv)
            if abs(c[2] - Z) < 1.0 and c[0] > X1 + 8 and CLAW_Y[0] < c[1] < CLAW_Y[1] and toe_lowest(Tw_, c[2]) \
                    and elbow_out(Tw_):
                cands.append((arm_cost(c, lev, q_), q_))
    cands.sort(key=lambda t: t[0])
    log(f"arm pose: {len(cands)} candidates with the claw on the floor")
    mgr = trimesh.collision.CollisionManager()
    others = [n for n in order if not n.startswith(("LF_", "RF_"))]
    arm_n = ["LF_shoulder_link", "LF_upper_arm_link", "LF_forearm_link", "LF_palm_link", "LF_finger_link"]
    for n in others + arm_n:
        mgr.add_object(n, mesh_of(n))
    arm_v = {n: np.c_[mesh_of(n).vertices, np.ones(len(mesh_of(n).vertices))].T[:, ::7] for n in arm_n}

    def clear_of_middle(q):                         # the left arm keeps MID_CLEAR off the mid-plane
        Tw_ = world_transforms(dict(HOME, **dict(zip(ARM_J, q)), LF_J4_joint=0.0))
        return min(float((Tw_[n] @ v)[1].min()) for n, v in arm_v.items()) > MID_CLEAR
    R_LP = BOSS_R + 0.8 + CABLE_R                   # (R_LOOP, further on: the elbow cable's loop round the forearm's boss)

    def loop_pt(a, r=R_LP):
        return np.array([X_C, r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), 1.0])
    cross_sh = np.array([0.0, P["SH_OUT"] + sum(FLANGE_Y) / 2, -P["SH_DROP"] - R_ROLL_F, 1.0])

    def elbow_cable_clear(Tw_):
        """The elbow cable's run along the upper arm, drawn at the standing angles (cable_LF_roll_elbow_1, further on:
        from the roll crossing, out past the cross bar, to the elbow's loop as the forearm stands), clear of the forearm."""
        if P["HOLDER"] != "F":
            return True
        Tu = Tw_["LF_upper_arm_link"]
        Ti = np.linalg.inv(Tu)
        p1 = (Ti @ Tw_["LF_shoulder_link"] @ cross_sh)[:3]
        pts = [p1, p1 * (1, 0, 1) + (0, UA_ROOT + W + 1.5, 0), ELBOW_TURN,
               (Ti @ Tw_["LF_forearm_link"] @ loop_pt(240.0, R_LP + 1.5))[:3], (Ti @ Tw_["LF_forearm_link"] @ loop_pt(260.0))[:3]]
        saved = list(TUBE_PATH)
        sol, _ = tube(pts)                          # the cable as it will be drawn
        TUBE_PATH[:] = saved
        vs, tris = tess(sol, 0.1, 0.4)
        hit, names = mgr.in_collision_single(trimesh.Trimesh(np.array(vs), np.array(tris), process=False), transform=Tu,
                                             return_names=True)
        return not (hit and "LF_forearm_link" in names)
    leg_n = ["LM_hip_link", "LM_thigh_link", "LM_calf_link"]
    leg_fwd = YAW_SLOT["LM"][0] + 0.1 if HANG else None          # the middle leg turns forward this far past the arm

    def leg_reach(q):
        """How far forward the middle leg turns, from its standing yaw toward leg_fwd in 0.05 rad steps, before it
        meets the standing arm (the user, 2026-10-21: the middle legs turn further forward; an arm pose round the leg's
        front stopped it at -27 deg)."""
        if leg_fwd is None:
            return -9.0
        reach = HOME["LM_J0_joint"]
        for yaw in np.arange(HOME["LM_J0_joint"] - 0.05, leg_fwd - 1e-6, -0.05):
            Tw_ = world_transforms(dict(HOME, **dict(zip(ARM_J, q)), LF_J4_joint=0.0, LM_J0_joint=float(yaw)))
            for n in arm_n + leg_n:
                mgr.set_transform(n, Tw_[n])
            _, pairs = mgr.in_collision_internal(return_names=True)
            if any((a in arm_n) != (b in arm_n) and (a in leg_n or b in leg_n) for a, b in pairs):
                return reach
            reach = float(yaw)
        return reach
    fails = {"middle": 0, "clash": 0, "cable": 0, "leg": 0}
    good = []                                        # (falls short of leg_fwd, the leg's reach, cost, pose)
    for score, q in cands[:300]:
        for step in range(400):                    # refine by small random steps, keeping the floor contact
            q2 = list(np.array(q) + rng.normal(0, 0.04, 4))
            c, lev, Tw_ = arm_levers(q2, pv)
            if abs(c[2] - Z) < 1.0 and c[0] > X1 + 8 and CLAW_Y[0] < c[1] < CLAW_Y[1] and -1.5 <= q2[2] <= 1.6 \
                    and WRIST_FOLD <= q2[3] <= 1.6 and -1.4 <= q2[1] <= 1.35 \
                    and arm_cost(c, lev, q2) < score and toe_lowest(Tw_, c[2]) and clear_of_middle(q2) and elbow_out(Tw_):
                q, score = q2, arm_cost(c, lev, q2)
        if not clear_of_middle(q):
            fails["middle"] += 1
            Tw_ = world_transforms(dict(HOME, **dict(zip(ARM_J, q)), LF_J4_joint=0.0))
            fails["closest"] = max(fails.get("closest", -99.0), min(float((Tw_[n] @ v)[1].min()) for n, v in arm_v.items()))
            continue
        Tw = world_transforms(dict(HOME, **dict(zip(ARM_J, q)), LF_J4_joint=0.0))
        for n in others + arm_n:
            mgr.set_transform(n, Tw[n])
        _, pairs = mgr.in_collision_internal(return_names=True)
        hits = [p for p in pairs if p[0] in arm_n or p[1] in arm_n]
        if hits:
            fails["clash"] += 1
            fails.setdefault("pairs", set()).update(tuple(sorted(p)) for p in hits)
        if not hits and not elbow_cable_clear(Tw):
            fails["cable"] += 1
            continue
        if not hits:
            r_ = leg_reach(q)
            good.append((r_ > leg_fwd + 0.025 if leg_fwd is not None else False, r_, score, q))
            if ARM_STYLE == "target" or leg_fwd is None or r_ <= leg_fwd + 0.025:   # (target: the nearest that passes)
                break
    if good:
        # the cheapest that leaves the middle leg its whole forward turn, else the one that leaves it the most
        short, r_, score, q = min(good, key=(lambda g: g[2]) if ARM_STYLE == "target" else
                                  (lambda g: (g[0], g[1] if g[0] else 0.0, g[2])))   # (target: the nearest the user's)
        c, lev, Tw = arm_levers(q, pv)
        log(f"arm pose: of {len(good)} clear poses, the middle leg turns forward to {r_:.2f} rad past this one (wanted "
            f"{leg_fwd}); refused {fails['middle']} near the mid-plane, {fails['clash']} clashing, {fails['cable']} with "
            f"the elbow cable in the forearm")
        Ti = np.linalg.inv(Tw["LF_palm_link"])
        return {"arm": dict(zip(ARM_J, map(float, q))), "levers_mm": {k: round(float(v), 1) for k, v in lev.items()},
                "contact_world": [round(float(v), 2) for v in c], "leg_reach": round(float(r_), 3),
                "contact_palm": [float(v) for v in (Ti[:3, :3] @ c + Ti[:3, 3])],
                "down_palm": [float(v) for v in (Ti[:3, :3] @ np.array([0, 0, -1.0]))]}
    raise SystemExit(f"no clash-free arm pose puts the claw on the floor ({len(cands)} on the floor; refused: "
                     f"{fails['middle']} near the mid-plane (the best {fails.get('closest', 0):.1f} mm off it), {fails['clash']} clashing, {fails['cable']} with the elbow cable in the forearm, {fails['leg']} in the middle leg's way, pairs {sorted(fails.get('pairs', ()))[:8]})")


_stored = json.loads(HOME_FILE.read_text()) if HOME_FILE.exists() else {}
if os.environ.get("CRAB_GEOMETRY_ONLY"):          # the parts alone (for analysis scripts): arms at zero, no claw pad
    ARM = {"arm": {j: 0.0 for j in ARM_J}, "contact_palm": [XM, 80.0, -12.0], "down_palm": [0, 0, -1.0]}
elif (_stored.get("legs") == {k: v for k, v in HOME.items()} and _stored.get("foot_z") == round(foot_z(), 3)
      and not os.environ.get("CRAB_RESOLVE")):     # (the feet's height too: 2026-10-22, the legs hung lower for the yaw
    ARM = _stored["arm_pose"]                      # bearings and the stored arm stood its claws 4.5 mm off the floor)
else:
    log("searching the arm's standing pose")
    ARM = solve_arm_home()
    HOME_FILE.parent.mkdir(exist_ok=True)
    HOME_FILE.write_text(json.dumps({"legs": dict(HOME), "foot_z": round(foot_z(), 3), "arm_pose": ARM}, indent=1))
def mirror_sign(lname):
    """A right joint's angle for the left's: about x or z the mirror turns the other way; about y (the arm roll) not."""
    return 1 if abs(links[lname].axis[1]) == 1.0 else -1


for pre, sgn in (("LF", 1), ("RF", -1)):
    for j, v in ARM["arm"].items():
        lname = [n for n in order if links[n].joint == pre + j[2:]][0]
        HOME[pre + j[2:]] = (sgn if sgn > 0 else mirror_sign(lname)) * v
    HOME[f"{pre}_J4_joint"] = 0.0
for lk in links.values():
    if lk.joint in HOME:
        HOME[lk.joint] = float(np.clip(HOME[lk.joint], *lk.limit))


# ---- the limbs' cables, drawn at the standing pose. Each crosses a joint just outside the yoke on that joint (a yoke
# covers the axis on both faces), with the slack it needs for the joint's range counted (r x range / 2, my rule).
# Feetech's cable is 150 mm; a jumper between two servos of one part is a cable cut short and spliced (soldered,
# heat-shrunk). Left limbs drawn, the right ones mirrored.
FEETECH_CABLE = 150.0
CABLES: dict[str, dict] = {}
_Tw = world_transforms(HOME)


def conv(p, src, dst):
    """A point from link src's frame (or "world") to link dst's frame, at the standing pose."""
    v = np.append(np.asarray(p, float), 1.0)
    w = v if src == "world" else _Tw[src] @ v
    return (np.linalg.inv(_Tw[dst]) @ w)[:3] if dst != "world" else w[:3]


CABLE_PATHS: list = []             # (link, points): the holders get a notch round every cable in their link


CENTRELINES: list = []             # (link, cable item, sampled centreline): the cable model (check 12)


def draw_cable(lname, name, pts):
    CABLE_PATHS.append((lname, [np.asarray(p_, float) for p_ in pts]))
    sol, L = tube(pts)
    CENTRELINES.append((lname, name, list(TUBE_PATH)))
    links[lname].add(name, sol, C["wire"], mass=L * CABLE_G_PER_MM, geo="design", msrc="estimate", bom="servo_cable",
                     notes="servo cable, drawn at the standing pose")
    return L


def chain_cable(name, parts, crossings, plugs=2, wire_runs=(), slack_extra=None):
    """parts: [(link, [points in that link's frame])]; crossings: [(radius, range)] of the joints it crosses (their
    slack estimated as radius x range / 2); slack_extra: {crossing index: mm} the slack worked out instead, from the
    cable's route at the joint's limits."""
    # drawn whole: the two halves meet at each crossing (the checks know a cable may touch itself there)
    drawn = sum(draw_cable(ln, f"cable_{name}_{k}", pts) for k, (ln, pts) in enumerate(parts))
    slack = sum((slack_extra or {}).get(k, r * (hi - lo) / 2) for k, (r, (lo, hi)) in enumerate(crossings))
    need = drawn + slack + sum(wire_runs) + plugs * PLUG[2]
    CABLES[name] = {"drawn_mm": round(drawn), "slack_mm": round(slack), "needed_mm": round(need),
                    "cable": "spliced short" if not crossings else ("150 mm" if need <= FEETECH_CABLE else "longer: 150 too short")}


def lim(lname):
    return links[lname].limit


R_LOOP = BOSS_R + 0.8 + CABLE_R                    # a cable crossing a two-sided joint loops round its boss this far out
WIRE_END = 3.0                                     # each plug's wires run this far in the cable's plane before the cable
JUMPER_Z = (2.7 if hw.THREE else 3.5) if P["HOLDER"] == "F" else SOCK_Y   # a pair's jumper dips between the rear
# shell's bosses (z 8); with the TP screws (2026-10-26) 0.8 lower, under the upper bosses' TP counterbores, which now run down past it
# to 2 mm off the case (0.15 mm of wall over its groove at 3.5)


def loop_arc(a0, a1, x=X_C, centre=(0.0, 0.0), r=R_LOOP, step=3.0):
    """Points of the loop round a joint's boss (axis +x through centre, angles in degrees from +y toward +z)."""
    n = max(2, int(abs(a1 - a0) / step) + 1)
    return [np.array([x, centre[0] + r * math.cos(math.radians(a)), centre[1] + r * math.sin(math.radians(a))])
            for a in np.linspace(a0, a1, n)]


LOOP_ARCS: list = []               # (link, points): the stretches of cable that bend as a joint turns (check 12)
YAW_CROSSING: dict = {}            # the arm's yaw cable worked out over the yaw's range (route length, slack, clearance)


def arc(lname, pts):
    LOOP_ARCS.append((lname, [np.asarray(p_, float) for p_ in pts]))
    return pts


def wires_end(y_sock, z_sock, along_y, x=X_C):
    return np.array([x, y_sock + along_y * WIRE_END, z_sock])


# the legs: body servo -> down through the yaw slot -> under the coxa plate -> down the inside of the coxa's rear arm ->
# once round the hip-lift servo's boss (the joint's loop, in the arm's shadow) -> its bottom socket; a short jumper
# joins the hip-lift and knee servos' top sockets along the rear face, under the cover
for pre in ("LM", "LR"):
    x, y = P[pre]
    hip, thigh = f"{pre}_hip_link", f"{pre}_thigh_link"
    tag = "L" + pre[1]
    L_T = P["THIGH_L"]
    if HANG:
        # the hub's cable comes down through the bottom plate and the tray's slot beside the case's horn side, down
        # that side and under the case into the horn side's socket; the chain leaves from the other socket, under the
        # case to the yoke's rear arm, out along it and once round the hip-lift servo's boss into its bottom socket
        op = HIP_OPENINGS[tag]
        e0 = conv((op[0], op[1], Z_BOT[0] - 0.6), "world", hip)
        cs = cable_side(pre)
        zt = TRAY_Z[0] - CABLE_R - 0.6
        wi, wo = HIP_WIRE_END[pre]["J0_in"], HIP_WIRE_END[pre]["J0_out"]
        xv = cs * max(S_HW + CABLE_R + 1.2, abs(wi[0]) + 4.0)           # down beside the case, clear of the plug, and
        # far enough out to turn in to the plug's wires on a radius over the cable's diameter
        x2 = xv if cs * xv > cs * e0[0] else e0[0]
        in_pts = [e0, (e0[0], e0[1], zt), (x2, e0[1], zt - 1.5), (xv, wi[1], wi[2] + 5.0), (xv, wi[1], wi[2]), wi]
        chain_cable(f"{tag}_in", [(hip, in_pts)], [(slot_r(pre), lim(hip))], wire_runs=(WIRE_END, LEG_BODY_LEN.get(tag, 0.0)))
        xh = XOFF_LEG + X_C                                              # the cable's plane by the rear arm
        c_t = loop_arc(100.0, 100.0)[0]
        if cs > 0:
            out_pts = [wo, (xh, wo[1], wo[2]), (xh, 20.0, -20.0), conv(c_t, thigh, hip)]
        else:                                                            # out of the +x socket: across under the case
            yc_ = wo[1] + PLUG[0] / 2 + CABLE_R + 2.5                    # past the in-plug's end, to the rear arm
            out_pts = [wo, (wo[0], yc_, wo[2]), (xh, yc_, wo[2]), (xh, 20.0, -20.0), conv(c_t, thigh, hip)]
        thigh_pts = arc(thigh, loop_arc(100.0, 300.0)) + [wires_end(-SOCK_X, -SOCK_Y, -1)]
        chain_cable(f"{tag}_hip", [(hip, out_pts), (thigh, thigh_pts)], [(R_LOOP, lim(thigh))],
                    wire_runs=(WIRE_END, WIRE_END))
        chain_cable(f"{tag}_jumper", [(thigh, [wires_end(-SOCK_X, SOCK_Y, 1), (X_C, 17.0, JUMPER_Z), (X_C, L_T - 17.0, JUMPER_Z),
                                               wires_end(L_T + SOCK_X, SOCK_Y, -1)])], [], wire_runs=(WIRE_END, WIRE_END))
        continue
    e0 = conv((x, y + YAW_CABLE_R, JZ - 0.0), "world", hip)
    xh = XOFF + X_C                                                      # the cable's plane, in the coxa's frame
    c_t = loop_arc(100.0, 100.0)[0]                                      # where the loop crosses into the thigh
    zr = Z_PAD[0] - CABLE_R - 0.5                                        # just under the coxa plate and its roof
    hip_pts = [e0, e0 + (0, 0, zr), (xh, 9.0, zr), (xh, COXA_ROOF - 3.5, zr - 0.7), (xh, COXA_ROOF + 1.5, -8.0),
               conv(c_t, thigh, hip)]
    thigh_pts = arc(thigh, loop_arc(100.0, 300.0)) + [wires_end(-SOCK_X, -SOCK_Y, -1)]
    chain_cable(f"{tag}_in", [(hip, hip_pts), (thigh, thigh_pts)],
                [(YAW_CABLE_R, lim(hip)), (R_LOOP, lim(thigh))], wire_runs=(WIRE_END,))
    chain_cable(f"{tag}_jumper", [(thigh, [wires_end(-SOCK_X, SOCK_Y, 1), (X_C, 17.0, JUMPER_Z), (X_C, L_T - 17.0, JUMPER_Z),
                                           wires_end(L_T + SOCK_X, SOCK_Y, -1)])], [], wire_runs=(WIRE_END, WIRE_END))
# the arm: body servo -> the yaw slot -> behind the roll servo and down its rear face into its bottom socket; its top
# socket -> over the roll servo's far end -> across the roll joint past the flange -> down the inside of the upper
# arm's rear arm -> round the elbow servo's boss -> its bottom socket; a jumper between the elbow and wrist servos' top
# sockets; the wrist servo's bottom socket -> round the wrist's boss -> along the palm's rear side -> the claw servo
x, y = P["LF"]
SO, SD_, FL, JY = P["SH_OUT"], P["SH_DROP"], P["FORE_L"], P["J4_Y"]
sh, ua, fa, pa = "LF_shoulder_link", "LF_upper_arm_link", "LF_forearm_link", "LF_palm_link"
e0 = conv((x, y + ARM_CABLE_R, JZ - 0.0), "world", sh)
y_rc = Y_RC                                                          # the cable's plane behind the roll servo's rear face
behind = -S_NEAR - SIDE - 2.5
roll_in_end = np.array([-SOCK_X - WIRE_END, y_rc, -SD_ + SOCK_Y])
if P["HOLDER"] == "F" and ARM_BEARINGS:
    # in (2026-10-23, the user: no notch in the hub, no gap under it): the body's piece ends under the plate
    # (ARM_DROP); from there a free span round the hub's rim, under the seat ring (ARM_SPAN), to the slot in the hub's
    # near end (ARM_SLOT), down it past the case's near end, behind the rear face to the top socket
    sa_ = math.radians(ARM_SLOT[1])
    u_s = np.array([math.cos(sa_), math.sin(sa_)])
    xs_, ys_ = u_s * ARM_SLOT[0]
    zr_, rb_ = -SD_ + SOCK_Y, 3.0                                       # down past the case's near end, turning (r 3) to
    below = [np.array([xs_, ys_ - rb_ + rb_ * math.cos(t_), zr_ + rb_ - rb_ * math.sin(t_)])   # run behind its rear
             for t_ in np.linspace(0, math.pi / 2, 7)] + [np.array([xs_, Y_RC, zr_]), roll_in_end]   # face to the socket

    rs_, zs_, rho_ = ARM_SPAN[0], ARM_SPAN[1], 2.4
    phi_ = math.asin(rho_ / (rs_ - rho_))
    r_f = (rs_ - rho_) * math.cos(phi_)                                 # where its turn in leaves it radial (14.9)

    def span_(e_):
        """The free span from the body's piece (its end e_, shoulder frame): down and round the hub at ARM_SPAN, a 2.4 mm
        turn in to radial, down and in at 45 deg into the keyhole. Returns (all points, the loop's)."""
        d_ = (sa_ - math.atan2(e_[1], e_[0]) + math.pi) % (2 * math.pi) - math.pi   # the short way round to the slot
        a_e, sg = sa_ - d_, (1.0 if d_ >= 0 else -1.0)                  # (its angle unwrapped next to the slot's)
        pol = lambda r_, a_, z_: np.array([r_ * math.cos(a_), r_ * math.sin(a_), z_])   # noqa
        r_e, rd_ = float(np.hypot(e_[0], e_[1])), float(e_[2]) - zs_     # the drop: a quarter turn of rd_ into the loop
        drop = [pol(r_e + (rs_ - r_e) * t_ / (math.pi / 2), a_e + sg * rd_ * (1 - math.cos(t_)) / rs_, float(e_[2]) - rd_ * math.sin(t_))
                for t_ in np.linspace(0.0, math.pi / 2, 7)[1:]]
        a0, a1 = a_e + sg * rd_ / rs_, sa_ - sg * phi_                  # the loop, after its drop
        loop = [pol(rs_, a_, zs_) for a_ in np.linspace(a0, a1, max(2, int(abs(a1 - a0) * rs_ / 2.5) + 1))] \
            if sg * (a1 - a0) > 0 else [pol(rs_, a1, zs_)]
        cc = pol(rs_ - rho_, a1, zs_)                                    # the turn's centre
        turn = [cc + rho_ * np.array([math.cos(b_), math.sin(b_), 0.0])
                for b_ in np.linspace(a1, sa_ + sg * math.pi / 2, 7)[1:]]   # (from the loop's way to radial, in)
        rv_ = r_f - ARM_SLOT[0]                                          # radial to straight down, ending in the keyhole
        down = [pol(r_f - rv_ * math.sin(t_), sa_, zs_ - rv_ + rv_ * math.cos(t_)) for t_ in np.linspace(0, math.pi / 2, 7)[1:]]
        return [np.asarray(e_, float)] + drop + loop[1:] + turn + down, loop, len(down)
    plen = lambda pts_: float(np.linalg.norm(np.diff(np.asarray(pts_, float), axis=0), axis=1).sum())   # noqa
    e_h = conv((x + ARM_EXIT_D[0], y + ARM_EXIT_D[1], JZ + ARM_DROP), "world", sh)
    span_h, loop_h, _ = span_(e_h)
    arc(sh, loop_h)                                                    # it bends as the arm yaws
    # the yaw's crossing worked out (the user: the slack and the clearance at the limits, not only standing): the body's
    # piece ends where it is in the body, so in this frame it turns by the yaw; at each yaw over the range, the span's
    # length against the standing one, its clearance to the bracket, the roll servo, the plate's yaw seat and the plate
    e_b = np.array([ARM_EXIT_D[0], ARM_EXIT_D[1], ARM_DROP])
    seat_z = (ARM_BZ[0], Z_BOT[0] - JZ)                                # the seat ring under the plate (shoulder frame z)

    def body_clear(pts_):
        """Distance from points (shoulder frame) to the plate's seat ring round the yaw axis (the same at every yaw)
        and to the plate's underside."""
        dr = np.maximum(0.0, np.hypot(pts_[:, 0], pts_[:, 1]) - ARM_SEAT_R)
        dz = np.maximum(0.0, np.maximum(seat_z[0] - pts_[:, 2], pts_[:, 2] - seat_z[1]))
        return float(min(np.hypot(dr, dz).min(), (seat_z[1] - pts_[:, 2]).min()))
    obst = trimesh.util.concatenate([item_mesh(sh, it) for it in links[sh].items
                                     if it.name in ("shoulder_bracket", "J1_servo", "J1_bearing_outer")])
    lens, clear = [], []
    for q_ in np.linspace(*lim(sh), 24):
        c_, s_ = math.cos(-q_), math.sin(-q_)
        R_ = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]])
        sp_, _, nd_ = span_(R_ @ e_b)
        sp_ = np.asarray(sp_, float)
        lens.append(plen(sp_))
        smp = np.concatenate([np.linspace(a_, b_, 6) for a_, b_ in zip(sp_[:-nd_ - 1], sp_[1:-nd_])])   # (to the
        # slot's mouth: down in the notch and the keyhole it lies on the bracket, as it should)
        clear.append(min(float(trimesh.proximity.closest_point(obst, smp)[1].min()), body_clear(smp)) - CABLE_R)
    home_len = plen(span_h)
    YAW_CROSSING["LF"] = {"span_mm": [round(min(lens), 1), round(max(lens), 1)], "standing_mm": round(home_len, 1),
                          "slack_mm": round(max(lens) - min(lens), 1), "clearance_mm": round(min(clear), 2)}
    chain_cable("LF_in", [(sh, span_h + below)], [(ARM_SPAN[0], lim(sh))],
                wire_runs=(WIRE_END, ARM_BODY_LEN.get("LF", 0.0)), slack_extra={0: max(lens) - home_len})
if P["HOLDER"] == "F":
    if not ARM_BEARINGS:
        # in: under the shoulder plate to the back wall, down inside the rear cover to the top socket
        zr = Z_PAD[0] - CABLE_R - 0.5
        # (where the cable comes down through the yaw's slot depends on the standing yaw; its turn toward the back wall keeps
        # a 6 mm leg after it, so the bend there stays wide enough wherever it lands)
        y_turn = min(-4.0, float(e0[1]) - 6.0)
        route_ = lambda e_: [e_, e_ + (0, 0, zr), (-13.0, y_turn, zr), (-13.0, Y_RC, zr), (-13.0, Y_RC, -SD_ + SOCK_Y),   # noqa
                             roll_in_end]
        # the yaw's crossing worked out (2026-10-23, the user: the slack and the clearance at the limits, not only standing):
        # where the cable comes down is the body's, so in this frame it turns by the yaw; at each yaw over the range, the
        # route from there under the hub to the rear face, its length against the standing one, its clearance to the
        # bracket and the roll servo
        q_home = HOME.get("LF_J0_joint", 0.0)
        e_body = np.array([x, y + ARM_CABLE_R, JZ]) - np.array([x, y, JZ])
        lens, clear = [], []
        obst = trimesh.util.concatenate([item_mesh(sh, it) for it in links[sh].items
                                         if it.name in ("shoulder_bracket", "J1_servo", "J1_bearing_outer")])
        for q_ in np.linspace(*lim(sh), 24):
            c_, s_ = math.cos(-q_), math.sin(-q_)
            e_ = np.array([c_ * e_body[0] - s_ * e_body[1], s_ * e_body[0] + c_ * e_body[1], 0.0])
            pts_ = np.asarray(route_(e_)[:3], float)
            lens.append(float(np.linalg.norm(np.diff(pts_, axis=0), axis=1).sum()))
            smp = np.concatenate([np.linspace(a_, b_, 12) for a_, b_ in zip(pts_[:-1], pts_[1:])])
            smp = smp[smp[:, 2] < -0.5]                                   # (under the body: the plate's own slit above)
            clear.append(float(trimesh.proximity.closest_point(obst, smp)[1].min()) - CABLE_R if len(smp) else 99.0)
        home_len = float(np.linalg.norm(np.diff(np.asarray(route_(e0)[:3], float), axis=0), axis=1).sum())
        YAW_CROSSING["LF"] = {"route_mm": [round(min(lens), 1), round(max(lens), 1)], "standing_mm": round(home_len, 1),
                              "slack_mm": round(max(lens) - min(lens), 1), "clearance_mm": round(min(clear), 2)}
        chain_cable("LF_in", [(sh, route_(e0))], [(ARM_CABLE_R, lim(sh))],
                    wire_runs=(WIRE_END, ARM_BODY_LEN.get("LF", 0.0)), slack_extra={0: max(lens) - home_len})
    # out: from the bottom socket down past the cover, under the case to its horn side, across the roll joint in a free
    # loop just under the axis (past the upper arm's flange), under the yoke's cross bar to the elbow's loop
    roll_out_end = np.array([-SOCK_X + WIRE_END, Y_RC, -SD_ - SOCK_Y])
    z_u = -SD_ - R_ROLL_F
    cross_roll = np.array([0.0, SO + (ARM_J1_CROSS if ARM_BEARINGS else sum(FLANGE_Y) / 2), z_u])   # (past the roll
    # bearing's seat with the bearings)
    c_e = loop_arc(260.0, 260.0)[0]
    chain_cable("LF_roll_elbow",
                [(sh, [roll_out_end, (roll_out_end[0], Y_RC, z_u), (0.0, Y_RC, z_u), cross_roll]),
                 (ua, [conv(cross_roll, sh, ua), conv(cross_roll, sh, ua) * (1, 0, 1) + (0, UA_ROOT + W + 1.5, 0),   # (out
                       # past the ring and the cross bar at the crossing's radius before it turns to the rear arm)
                       ELBOW_TURN,
                       conv(loop_arc(240.0, 240.0, r=R_LOOP + 1.5)[0], fa, ua), conv(c_e, fa, ua)]),
                 (fa, arc(fa, loop_arc(260.0, 300.0)) + [wires_end(-SOCK_X, -SOCK_Y, -1)])],
                [(R_ROLL_F, lim(ua)), (R_LOOP, lim(fa))], wire_runs=(WIRE_END, WIRE_END))
else:
    chain_cable("LF_in", [(sh, [e0, e0 + (0, 0, -5.0), (behind, y_rc, -6.0), (behind, y_rc, -SD_ + SOCK_Y), roll_in_end])],
                [(YAW_CABLE_R, lim(sh))], wire_runs=(WIRE_END,))
    R_ROLL = 23.0                                                      # past the flange's lobes (20.7 with the boss's offset)
    roll_out_end = np.array([-SOCK_X + WIRE_END, y_rc, -SD_ - SOCK_Y])
    under_z = -SD_ - S_HW - SIDE - 2.0                                 # under the roll servo, under its plates
    cross_roll = np.array([0.0, SO + 1.7, -SD_ - R_ROLL])
    c_e = loop_arc(260.0, 260.0)[0]
    chain_cable("LF_roll_elbow", [(sh, [roll_out_end, (roll_out_end[0], y_rc, under_z), (0.0, y_rc, -SD_ - R_ROLL),
                                        cross_roll]),                    # under the case to r 23 before the flange's plane
                                  (ua, [conv(cross_roll, sh, ua), (XOFF + X_C, 8.0, -15.0),
                                        conv(loop_arc(240.0, 240.0, r=R_LOOP + 1.5)[0], fa, ua), conv(c_e, fa, ua)]),
                                  (fa, loop_arc(260.0, 300.0) + [wires_end(-SOCK_X, -SOCK_Y, -1)])],
                [(R_ROLL, lim(ua)), (R_LOOP, lim(fa))], wire_runs=(WIRE_END, WIRE_END))
chain_cable("LF_jumper", [(fa, [wires_end(-SOCK_X, SOCK_Y, 1), (X_C, 17.0, JUMPER_Z), (X_C, FL - 17.0, JUMPER_Z),
                                wires_end(FL + SOCK_X, SOCK_Y, -1)])], [], wire_runs=(WIRE_END, WIRE_END))
c_w = loop_arc(240.0, 240.0, centre=(FL, 0.0))[0]
# (the claw flipped, its plug is on the top socket: the cable, crossing the wrist below its axis, rises across the palm's
# mid-plane before the palm's bar, over the bar, then along the old route mirrored, past the finger's boss (the finger's
# rear arm, round the claw servo's disc, leaves no way across further on; round the wrist's boss over the top, it met
# the forearm's cover with the wrist at +77 deg); 2.5 mm higher at its first point in the fork (2026-10-22), over the
# palm's bar, now whole and r 3.3
W_RISE = [np.array([X_C, 13.5, 3.0 if HANG else 0.5]), np.array([X_C, P["PALM_BAR"] + 3.0, 6.0]), np.array([X_C, JY - 7.0, 9.0]),
          np.array([X_C, JY, 9.8])]
chain_cable("LF_wrist_claw", [(fa, [wires_end(FL + SOCK_X, -SOCK_Y, 1), c_w]),
                              (pa, loop_arc(240.0 - math.degrees(HOME.get("LF_J3_joint", 0.0)), 240.0 - math.degrees(HOME.get("LF_J3_joint", 0.0)))
                               + ([np.array([X_C, JY - 2.0, -CZ * (BOSS_R + CABLE_R + 2.5)])] if P["HOLDER"] != "F" else
                                  W_RISE if CZ < 0 else
                                  [np.array([X_C, JY - 7.0, -9.0]), np.array([X_C, JY, -9.8])])     # under the finger's boss
                               + [wires_end(JY - SOCK_X, -CZ * SOCK_Y, -1)])],
            [(R_LOOP, lim(pa))], wire_runs=(WIRE_END, WIRE_END))
HOLDER_PARTS = ("thigh_plates", "thigh_cover", "thigh_cover_under", "forearm_plates", "forearm_cover", "forearm_cover_under",
                "thigh_shell", "forearm_shell", "thigh_rear", "forearm_rear", "shoulder_rear", "palm_rear")
for lname in [n for n in order if n.startswith("L") and n[1] in "MRF"]:
    keep = [it for it in links[lname].items if it.name.startswith("cable_")]
    for it in links[lname].items:
        if it.name in HOLDER_PARTS and keep:
            notch = None
            for ln, pts in CABLE_PATHS:
                if ln == lname:
                    thin = [pts[0]]                       # a dense loop's points thinned to 2 mm or more apart
                    for q in pts[1:-1]:
                        if np.linalg.norm(np.asarray(q) - np.asarray(thin[-1])) >= 2.0:
                            thin.append(q)
                    thin.append(pts[-1])
                    k_, _ = tube(thin, r=CABLE_R + COVER_GAP)
                    notch = k_ if notch is None else notch + k_
            if notch is not None:
                cut_ = it.solid - notch
                if it.solid.volume - cut_.volume < 1e-3:   # the cable only touches it (a rear cover's skin lies
                    continue                               # COVER_GAP off the cable, as far as the notch reaches): no
                    # notch. (Cut, the line where they touch stayed in the skin's face as an open wire, and the mesher
                    # left that face out: palm_rear, 2026-10-23, kind-boyd's palm_rear_notch_fix.patch; applied
                    # 2026-10-27, when the print-file check found the face missing)
                hw.BORES.append(hw.Bore(f"{lname}/{it.name}", notch, "a notch: the servo cable passes here"))
                it.solid = cut_
                it.solid.color, it.solid.label = it.color, it.name
                it.mass_g = it.solid.volume * PLA * THIN
                Rn = "R" + lname[1:]
                for jt in links[Rn].items:
                    if jt.name == it.name:
                        jt.solid = mirror(it.solid, about=Plane.XZ)
                        jt.solid.color, jt.solid.label, jt.mass_g = jt.color, jt.name, it.mass_g
                _item_mesh.pop((lname, it.name), None)
                _item_mesh.pop((Rn, it.name), None)
for lname in [n for n in order if n.startswith("L") and n[1] in "MRF"]:
    R_ = links["R" + lname[1:]]
    for it in links[lname].items:
        if it.name.startswith("cable_"):
            R_.add(it.name.replace("cable_L", "cable_R", 1), mirror(it.solid, about=Plane.XZ), it.color, mass=it.mass_g,
                   geo=it.geo, msrc=it.msrc, printable=False, bom=it.bom, notes=it.notes)
for k in [k for k in CABLES if k[0] == "L"]:
    CABLES["R" + k[1:]] = CABLES[k]
_mesh.clear()
log("cables: " + json.dumps({k: (v["needed_mm"], v["cable"]) for k, v in CABLES.items() if k[0] == "L"}))
if YAW_CROSSING:
    log("arm yaw crossing: " + json.dumps(YAW_CROSSING))

# ---- what touches by design (checks 2 and interference): a cable's pieces where they join across a joint, a plug's
# wires and the cable piece that starts there, a plug and its wires, a plug in its socket
OVERLAP_OK: set = set()
OVERLAP_OK |= {("battery", "battery_pad"), ("battery_pad", "plate_top")}   # (the pad squeezed between them)
OVERLAP_OK |= {tuple(sorted((f"hub_standoff_nut_{k_}", f"hub_standoff_{k_}"))) for k_ in range(len(HUB_HOLES))}   # (on its stud)
_ends = {}                                 # (link, cable item) -> its mesh's points, in that link's frame
for n in order:
    for it in links[n].items:
        if it.name.startswith("cable_"):
            vs = item_mesh(n, it).vertices
            _ends[(n, it.name)] = vs
for (n, nm) in list(_ends):                # the pieces of one cable, in neighbouring links
    base_ = nm.rsplit("_", 1)[0]
    for (n2, nm2) in _ends:
        if nm2 != nm and nm2.rsplit("_", 1)[0] == base_ and (links[n2].parent == n or links[n].parent == n2 or n2 == n):
            OVERLAP_OK.add(tuple(sorted((nm, nm2))))
_Tw0 = world_transforms(HOME)
_cab_world = {}
for (n, nm), vs in _ends.items():
    _cab_world[(n, nm)] = (_Tw0[n] @ np.c_[vs, np.ones(len(vs))].T)[:3].T
for n in order:                            # a plug's wires, its plug and its servo; the cable that starts at the wires
    for it in links[n].items:
        if it.name.startswith(("wires_", "hub_plug_")):
            wv = (_Tw0[n] @ np.c_[item_mesh(n, it).vertices, np.ones(len(item_mesh(n, it).vertices))].T)[:3].T
            lo_, hi_ = wv.min(0) - 0.3, wv.max(0) + 0.3
            for (n2, nm2), cv in _cab_world.items():
                if n2 != n and links[n2].parent != n and links[n].parent != n2:
                    continue
                inside = np.all((cv >= lo_) & (cv <= hi_), axis=1)
                if inside.any():                   # the wires and every piece of the cable they start: one harness
                    base_ = nm2.rsplit("_", 1)[0]
                    for (_, nm3) in _cab_world:
                        if nm3.rsplit("_", 1)[0] == base_:
                            OVERLAP_OK.add(tuple(sorted((it.name, nm3))))
        if it.name.startswith("wires_"):
            OVERLAP_OK.add(tuple(sorted((it.name, "plug_" + it.name[len("wires_"):]))))
        if it.name.startswith("plug_"):
            sv = (f"servo_{it.name.split('_')[1]}_J0" if n == "base_link" else f"{it.name.split('_')[1]}_servo")
            OVERLAP_OK.add(tuple(sorted((it.name, sv))))
        if it.name.startswith("hub_plug_"):
            OVERLAP_OK.add(tuple(sorted((it.name, "hub_socket_" + it.name.rsplit("_", 1)[1]))))
        if it.name.startswith("hub_socket_"):              # its tails pass through the board's holes
            OVERLAP_OK.add(tuple(sorted((it.name, "hub_board"))))
for k_ in [k_ for k_ in CABLES]:           # the body's cable to a limb meets the limb's first piece at the yaw
    if k_.endswith("_in"):
        OVERLAP_OK.add(tuple(sorted((f"cable_{k_[:2]}_in_body", f"cable_{k_}_0"))))

# ---- how each part without a screw is held (check 11): (part a, part b, how), "link/part" keys
BONDS: list = []


def bond(a, b, how):
    BONDS.append((a, b, how))


FITS: list = []                    # checks.fits.Fit: the yaw bearings' printed seat and boss (check 6)
if ARM_BEARINGS:
    from checks.fits import Fit
    for t_ in ("LF", "RF"):
        x_, y_ = P["LF"]
        y_ = y_ if t_[0] == "L" else -y_
        sh_, ua_ = f"{t_}_shoulder_link", f"{t_}_upper_arm_link"
        bond(f"base_link/{t_}_J0_bearing_outer", "base_link/plate_bottom", "the yaw bearing's outer ring pressed into the "
                                                                                 "bottom plate's seat")
        bond(f"{sh_}/J0_bearing_inner", f"{sh_}/shoulder_bracket", "the yaw bearing's inner ring slid on the bracket's boss "
                                                                    "(snug), held between its hub and the horn")
        bond(f"{sh_}/J1_bearing_outer", f"{sh_}/shoulder_bracket", "the roll bearing's outer ring pressed into the bracket's seat")
        bond(f"{ua_}/J1_bearing_inner", f"{ua_}/upper_arm_bracket", "the roll bearing's inner ring pressed on the upper arm's boss")
        for a_, b_ in ((f"{t_}_J0_bearing_outer", "plate_bottom"), ("J0_bearing_inner", "shoulder_bracket"),
                       ("J1_bearing_outer", "shoulder_bracket"), ("J1_bearing_inner", "upper_arm_bracket")):
            OVERLAP_OK.add(tuple(sorted((a_, b_))))
        mz = (ARM_BZ[0] + ARM_BZ[1]) / 2
        FITS.append(Fit(f"{t_} arm yaw bearing in its seat", "base_link/plate_bottom", "hole", BRG[1], (x_, y_, JZ + mz),
                        (0, 0, 1), "press", "base_link", f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g}: its outer ring pressed in"))
        FITS.append(Fit(f"{t_} arm yaw bearing on the bracket's boss", f"{sh_}/shoulder_bracket", "pin", BRG[0], (0.0, 0.0, mz),
                        (0, 0, 1), "snug", sh_, f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g}: its inner ring slid on"))
        sg_ = 1 if t_[0] == "L" else -1
        FITS.append(Fit(f"{t_} arm roll bearing in the bracket's seat", f"{sh_}/shoulder_bracket", "hole", BRG[1],
                        (0.0, sg_ * (P["SH_OUT"] + 2.4), -P["SH_DROP"]), (0, 1, 0), "press", sh_,
                        f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g}: its outer ring pressed in"))
        FITS.append(Fit(f"{t_} arm roll bearing on the upper arm's boss", f"{ua_}/upper_arm_bracket", "pin", BRG[0],
                        (0.0, sg_ * 2.4, 0.0), (0, 1, 0), "press", ua_, f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g}: its inner ring pressed on"))
if HANG:
    from checks.fits import Fit
    for t_ in ("LM", "LR", "RM", "RR"):
        hp_ = f"{t_}_hip_link"
        x_, y_ = P[f"L{t_[1]}"]
        y_ = y_ if t_[0] == "L" else -y_
        bond(f"{hp_}/J0_bearing_outer", f"{hp_}/coxa_bracket", "the yaw bearing's outer ring pressed into the coxa's seat")
        bond(f"base_link/{t_}_J0_bearing_inner", "base_link/plate_bottom",
             "the yaw bearing's inner ring slid on the plate's hip boss (snug), held between its shoulder and the horn")
        OVERLAP_OK.add(tuple(sorted(("J0_bearing_outer", "coxa_bracket"))))
        OVERLAP_OK.add(tuple(sorted((f"{t_}_J0_bearing_inner", "plate_bottom"))))
        mz = (BRG_Z[0] + BRG_Z[1]) / 2
        FITS.append(Fit(f"{t_} yaw bearing in the coxa", f"{hp_}/coxa_bracket", "hole", BRG[1], (0.0, 0.0, mz), (0, 0, 1),
                        "press", hp_, f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g}: its outer ring pressed in"))
        FITS.append(Fit(f"{t_} yaw bearing on the hip boss", "base_link/plate_bottom", "pin", BRG[0],
                        (x_, y_, JZ_LEG + mz), (0, 0, 1), "snug", "base_link", f"{BRG[0]:g} x {BRG[1]:g} x {BRG[2]:g}: its inner ring slid on"))


for n in order:
    if n.startswith("R"):
        continue                           # the right side mirrors the left: checked once
    lk = links[n]
    names = {it.name for it in lk.items}
    main = max((it for it in lk.items if it.printable), key=lambda it: it.solid.volume, default=None)
    for it in lk.items:
        k = f"{n}/{it.name}"
        if it.name.startswith("plug_"):
            sv = (f"servo_{it.name.split('_')[1]}_J0" if n == "base_link" else f"{it.name.split('_')[1]}_servo")
            bond(k, f"{n}/{sv}", "plugged into the servo's socket (its latch)")
        elif it.name.startswith("hub_plug_"):
            bond(k, f"{n}/hub_socket_{it.name.rsplit('_', 1)[1]}", "plugged into the hub's socket (its latch)")
        elif it.name.startswith("wires_"):
            bond(k, f"{n}/plug_{it.name[len('wires_'):]}", "the plug's own wires, crimped into it")
        elif it.name.startswith("cable_") and main is not None:
            bond(k, f"{n}/{main.name}", "laid in its channel under the rear shell, or tied to the plate")
        elif it.name.endswith("_J0_disc") and it.name.replace("_disc", "_horn") in names and not it.printable:
            bond(k, f"{n}/{it.name.replace('_disc', '_horn')}", "the hanging yaw servo's rear disc: on its shaft, which "
                 "runs through the case to the horn the plate holds")
        elif it.name.endswith("_disc") and it.name.replace("_disc", "") in names and not it.printable:
            bond(k, f"{n}/{it.name.replace('_disc', '')}", "the servo's rear disc, fitted on its shaft (it ships so)")
        elif it.name == "foot":
            bond(k, f"{n}/{main.name}", "the TPU toe, pressed over the calf's barbed stub (a drop of CA if it creeps)")
        elif it.name in ("claw_pad", "finger_cap"):
            jaw_n = "palm_shell" if it.name == "claw_pad" else "finger_jaw"
            bond(k, f"{n}/{jaw_n}", "the TPU tip cap, pressed over the jaw's barbed stub (a drop of CA if it creeps)")
        elif it.name == "grip_strip":
            jaw_n = "palm_shell" if n.endswith("palm_link") else "finger_jaw"
            bond(k, f"{n}/{jaw_n}", "slid into the jaw's dovetail channel (closed at the jaw's root), stopped at the tip "
                                    "by the tip cap")
for a, b, how in (
                  ("hub_capacitor", "hub_board", "soldered to the hub board"),
                  *[(f"hub_socket_{k_}", "hub_board", "soldered through the hub board (its three tails in the grid's "
                                                        "holes)") for k_ in range(6)],
                  ("battery", "plate_bottom", "held between the plates: its stops and their side arms, the foam pad over it"),
                  ("battery_pad", "plate_top", "stuck under the top plate (self-adhesive EVA, or a drop of CA)"),
                  *[(f"hub_standoff_{k_}", "plate_bottom", "its stud through the plate, the nut under it")
                    for k_ in range(len(HUB_HOLES))],
                  *[(f"hub_standoff_nut_{k_}", f"hub_standoff_{k_}", "on the standoff's stud") for k_ in range(len(HUB_HOLES))],
                  ("battery_stop_rear", "plate_bottom", "glued to the bottom plate (CA)"),
                  ("battery_stop_front", "plate_bottom", "glued to the bottom plate (CA)"),
                  ("xt30_pair", "plate_bottom", "cable-tied to the bottom plate"),
                  ("ubec", "plate_top", "double-sided foam tape and a cable tie on the top plate"),
                  ("bonnet", "pi", "pressed on the Pi's 40-pin header"),
                  ("imu", "bonnet", "soldered on the bonnet by its pins"),
                  ("amp", "bonnet", "soldered on the bonnet by its pins"),
                  ("shell_face", "shell_dome", "printed with the dome, one part in two colours (AMS)"),
                  ("eye_module", "shell_face", "its screens in the face's openings, the board held by the bracket behind it (clips to be detailed)"),
                  ("eye_display_0", "eye_module", "the screen, part of the eye module"),
                  ("eye_display_1", "eye_module", "the screen, part of the eye module"),
                  ("mic_0", "shell_face", "glued behind its port in the face"),
                  ("mic_1", "shell_face", "glued behind its port in the face"),
                  ("speaker", "shell_dome", "glued in its cup under the grille"),
                  ):
    if any(it.name == a for it in base.items):
        bond(f"base_link/{a}", f"base_link/{b}", how)

# ---- the cable model (check 12): every cable piece as its centreline, split where it bends with a joint (near the joint's
# loop, the yaw's slot or the roll's drum) from where it lies fixed; every plug in its socket. The left side and the body
# (the right side mirrors the left)
from checks.design import Cable as _Cable  # noqa: E402
PLUG_FACE = (PLUG[0], PLUG[1] + 0.6)   # a plug's face, latch included, as it leads the cable through an opening (check 12)
CHECK_CABLES: list = []
SOCKETS: dict = {}


def _harness(name):
    t = name.replace("cable_", "")
    for tag in ("LM", "LR", "LF", "RM", "RR", "RF"):
        if tag in t:
            return f"{tag} bus"
    return "body"


def _flex_axes(n):
    """(point, axis, radius): the joints a cable in link n bends with, in n's frame, and how near their axis it does."""
    lk, out = links[n], []
    reach = lambda j: (R_ROLL_F if j.endswith("J1_joint") and "F" in j[:2] else
                       (ARM_CABLE_R if "F" in j[:2] else YAW_CABLE_R) if j.endswith("J0_joint") else R_LOOP) + 2.5
    if lk.joint:
        out.append((np.zeros(3), np.asarray(lk.axis, float), reach(lk.joint)))
    for c in order:
        if links[c].parent == n:
            out.append((np.asarray(links[c].origin, float), np.asarray(links[c].axis, float), reach(links[c].joint)))
    return out


for n, nm, pts in CENTRELINES + BODY_CENTRELINES:
    if n.startswith("R"):
        continue
    P_ = np.asarray(pts, float)
    flex = np.zeros(len(P_), bool)
    for ln_, arc_pts in LOOP_ARCS:              # on one of the joints' loops (or the roll's drum): it bends as they turn
        if ln_ != n or len(arc_pts) < 2:
            continue
        A = np.asarray(arc_pts, float)[2:-2]           # its two ends turn into the fixed runs
        for a0, a1 in zip(A[:-1], A[1:]):
            seg = a1 - a0
            t = np.clip(((P_ - a0) @ seg) / max(seg @ seg, 1e-9), 0, 1)
            flex |= np.linalg.norm(P_ - (a0 + np.outer(t, seg)), axis=1) <= 0.6
    k0 = 0
    for k in range(1, len(P_) + 1):
        if k == len(P_) or flex[k] != flex[k0]:
            seg = P_[max(0, k0 - 1):min(len(P_), k + 1)]
            if len(seg) >= 2:
                CHECK_CABLES.append(_Cable(f"{n}/{nm}#{len(CHECK_CABLES)}", _harness(nm), n, 2 * CABLE_R, [tuple(q) for q in seg],
                                           flex=bool(flex[k0])))
            k0 = k
for n in order:
    for it in links[n].items:
        if n.startswith("R") and not it.name.startswith("plug_"):
            continue                              # (the mirrored limbs' plugs too: their buses' runs in the body
        if it.name.startswith("plug_"):           # need a plug size)
            sv = (f"servo_{it.name.split('_')[1]}_J0" if n == "base_link" else f"{it.name.split('_')[1]}_servo")
            # (a limb's plugs on its own bus: their names carry no tag, so they had fallen to "body")
            CHECK_CABLES.append(_Cable(f"{n}/{it.name}", _harness(it.name.split("_")[1]) if n == "base_link" else f"{n[:2]} bus",
                                       n, 2 * CABLE_R, kind="plug", plugs=(f"{n}/{sv}",), passes=PLUG_FACE))
        elif it.name.startswith("hub_plug_"):
            CHECK_CABLES.append(_Cable(f"{n}/{it.name}", "body", n, 2 * CABLE_R, kind="plug",
                                       plugs=(f"{n}/hub_socket_{it.name.rsplit('_', 1)[1]}",), passes=PLUG_FACE))
        elif it.bom == "servo" and not it.name.endswith(("_horn", "_disc")):
            SOCKETS[f"{n}/{it.name}"] = "the servo bus (Feetech TTL, daisy-chained)"
        elif it.name.startswith("hub_socket_"):
            SOCKETS[f"{n}/{it.name}"] = "a servo cable from the hub"

# ---- holes their makers put in the bought parts (check 7 is for holes this design cuts): each with its reason
from checks.common import cylinders as _cyls, merge_holes as _merge  # noqa: E402
for n in order:
    if n.startswith("R"):
        continue
    for it in links[n].items:
        if it.printable or it.bom.startswith(("screw ", "insert ")) or it.name.startswith(("cable_", "wires_")):
            continue
        if it.name.endswith("_horn"):
            why = "one of the horn's 8 tapped M2 holes on dia 12 (Feetech's); the joint's screws use 4 of them"
        elif it.name.endswith("_disc"):
            why = "one of the rear disc's 8 tapped M2 holes on dia 12 (Feetech's); the joint's screws use 2, or none"
        elif it.bom == "servo":
            why = "a dia 1.6 corner hole of the servo case (Feetech's); the holder's screws use those it needs"
        else:
            why = f"its maker's hole ({it.bom or it.name}), not cut by this design"
        for h in _merge(_cyls(it.solid)):
            if h.radius <= 15.0 and h.arc >= 170.0:
                hw.reason(f"{n}/{it.name}", tuple(map(float, h.point)), why)
# ---- every printed part's edges rounded (checklist 4), the left side's and the body's; the right side mirrors them
PRINT_UP: dict = {}                # "link/part" -> the side it prints facing up (the edge and printability checks use it)
for n in order:                    # the forced ones (FORCED_UP) whether or not the edges are rounded
    if not n.startswith("R"):
        for it in links[n].items:
            if it.printable and it.name in FORCED_UP:
                PRINT_UP[f"{n}/{it.name}"] = FORCED_UP[it.name]
ROUNDED: dict = {}                 # "link/part" -> (edges rounded, edges left sharp, radii)
if os.environ.get("CRAB_ROUND", "1") != "0":
    import rounding
    from checks.edges import print_orientation
    jobs, owner = {}, {}
    for n in order:
        if n.startswith("R"):
            continue
        lk = links[n]
        b_items = [b for b in lk.items if not b.printable and not b.name.startswith(("cable_", "wires_"))]
        bought_ = [item_mesh(n, b) for b in b_items]
        tags_ = [rounding.tag(b.solid) for b in b_items]
        p_items = [b for b in lk.items if b.printable]
        for it in lk.items:
            if not it.printable:
                continue
            key = f"{n}/{it.name}"
            up = print_orientation(it.solid, FORCED_UP.get(it.name))
            if it.name == "grip_strip":                  # soft TPU, drawn to slide in its channel: left as drawn (its
                PRINT_UP[key] = up                       # inside corner's fillet came into the jaw's lip; the edge
                continue                                 # rule permits its outlines and inside corners)
            if HANG and it.name == "shell_face":         # the face's top edge runs on into the dome's past the colours'
                PRINT_UP[key] = up                       # seam at y = +-42, and the dome's spline edges take no fillet:
                continue                                 # a fillet stopping at the seam left a step (tiny faces) in the print
            thin = any(w in it.name for w in ("rear", "shell", "face", "cover"))
            PRINT_UP[key] = up
            oth = [b for b in p_items if b is not it]       # its printed neighbours (the toe on the calf): kept clear of
            # the other colour of the same print (the dome and the face) counts as a part it seats on: where the two
            # meet is no edge of the print
            mate = [b for b in p_items if {it.name, b.name} == {"shell_dome", "shell_face"}]
            jobs[key] = (it.solid, bought_ + [item_mesh(n, b) for b in mate], up, 0.5 if thin else 0.8,
                         tags_ + [rounding.tag(b.solid) for b in mate],
                         [item_mesh(n, b) for b in oth if b not in mate], [rounding.tag(b.solid) for b in oth if b not in mate],
                         mate[0].solid if mate else None)
            owner[key] = (n, it)
    # every printed part side by side (CRAB_ROUND_JOBS workers, 6 by default), 90 s of fillet work each at most
    for key, (sol, done, left, radii) in rounding.round_parts(jobs, workers=int(os.environ.get("CRAB_ROUND_JOBS", 6)),
                                                              log=log).items():
        n, it = owner[key]
        ROUNDED[key] = (done, left, radii)
        if done:
            it.mass_g *= cadcache.volume(sol) / cadcache.volume(it.solid)
            sol.color, sol.label = it.color, it.name
            it.solid = sol
            _item_mesh.pop((n, it.name), None)
            Rn = "R" + n[1:]
            if n != "base_link" and Rn in links:
                for jt in links[Rn].items:
                    if jt.name == it.name:
                        jt.solid = mirror(sol, about=Plane.XZ)
                        jt.solid.color, jt.solid.label, jt.mass_g = jt.color, jt.name, it.mass_g
                        _item_mesh.pop((Rn, jt.name), None)
    _mesh.clear()
    log("rounded: " + ", ".join(f"{k.split('_link/')[-1]} {v[0]}/{v[0] + max(v[1], 0)}" for k, v in ROUNDED.items()))
props = {n: link_props(links[n]) for n in order}
total_g = sum(p[0] for p in props.values()) * 1000
log(f"standing pose; {total_g:.0f} g")


def main():
    """Clashes, the MJCF, the stance and tripod tests, exports and pictures. Importing this file only builds the parts."""
    cadcache.reuse_bvh()                           # one FCL tree per item mesh for every collision query below
    issues, notes = [], []
    mgr = trimesh.collision.CollisionManager()
    for n in order:
        mgr.add_object(n, mesh_of(n))

    def collisions(qmap):
        Tw = world_transforms(qmap)
        for n in order:
            mgr.set_transform(n, Tw[n])
        _, names = mgr.in_collision_internal(return_names=True)
        return sorted(tuple(sorted(p)) for p in names)

    home_hits = collisions(HOME)
    Tw0 = world_transforms(HOME)

    def same_cable(a_, b_):
        return a_.startswith("cable_") and b_.startswith("cable_") and a_.rsplit("_", 1)[0] == b_.rsplit("_", 1)[0]

    def item_pairs(a_, b_):
        ma, mb = trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()
        for it in links[a_].items:
            if it.name not in LUMPS:
                ma.add_object(it.name, item_mesh(a_, it), transform=Tw0[a_])
        for it in links[b_].items:
            if it.name not in LUMPS:
                mb.add_object(it.name, item_mesh(b_, it), transform=Tw0[b_])
        _, names = ma.in_collision_other(mb, return_names=True)
        return [p_ for p_ in names if not same_cable(*p_) and tuple(sorted(p_)) not in OVERLAP_OK]   # (one harness:
        # a plug's wires and the cable they start, as in the motion check)
    home_hits = [(a_, b_) for a_, b_ in home_hits if not (links[a_].parent == b_ or links[b_].parent == a_) or item_pairs(a_, b_)]
    for a_, b_ in home_hits:
        what = item_pairs(a_, b_) if (links[a_].parent == b_ or links[b_].parent == a_) else []
        issues.append(f"At HOME: {a_} touches {b_}" + (f" ({', '.join(f'{x} / {y}' for x, y in sorted(what)[:3])})" if what else ""))
    log(f"HOME clashes: {home_hits}")
    # (the body's own parts' overlaps were checked here with exact booleans, 234 s when a plate changed: dropped
    # 2026-10-23, the user; the checks' interference stage looks at the same pairs, exactly, cached and in parallel)
    body = [it for it in links["base_link"].items if it.name not in ("wiring_body", "screws")]
    # everything bought must sit inside the shell
    inner = trimesh.Trimesh(*[np.array(a) for a in tess(inner_body, 0.1, 0.3)], process=False)
    inside_ok = {}
    for it in body:
        if it.printable or it.name.startswith(("servo_", "eye_display", "camera")) or it.name.endswith("_in_body") \
                or it.name in ("battery",) or it.bom.startswith(("screw ", "insert ")) \
                or (HANG and it.name.endswith(("_J0_horn", "_J0_disc"))):   # screws sit on the plates' faces; the
            # hanging hips' horns and discs ride on their shafts under the body
            continue
        v = item_mesh("base_link", it).vertices
        v = v[np.linspace(0, len(v) - 1, min(len(v), 4000)).astype(int)]
        inside_ok[it.name] = round(float(inner.contains(v).mean()), 3)
    outside = {k: v for k, v in inside_ok.items() if v < 0.999}
    log(f"parts not wholly inside the shell: {outside}")
    for k, v in outside.items():
        issues.append(f"{k}: {100 * (1 - v):.1f} % of its points outside the shell")

    # bracket-level range: each joint swept over its declared range against its parent link only
    bracket = {}
    for lk in links.values():
        if not lk.joint or lk.name[0] == "R":
            continue
        mp, mc = trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()
        for it in links[lk.parent].items:
            if it.name not in LUMPS:
                mp.add_object(it.name, item_mesh(lk.parent, it))
        for it in links[lk.name].items:
            if it.name not in LUMPS:
                mc.add_object(it.name, item_mesh(lk.name, it))
        same_cable = lambda a_, b_: a_.startswith("cable_") and a_.rsplit("_", 1)[0] == b_.rsplit("_", 1)[0]
        lo, hi = lk.limit
        qs = np.append(np.arange(lo, hi, 0.05), hi)
        free = []
        for q in qs:
            T = joint_T(lk, q)
            for it in links[lk.name].items:
                if it.name not in LUMPS:
                    mc.set_transform(it.name, T)
            _, names = mp.in_collision_other(mc, return_names=True)
            free.append(not [p_ for p_ in names if not same_cable(*p_)])
        i0 = int(np.argmin(np.abs(qs - HOME[lk.joint])))
        a = b = i0
        while free[i0] and a > 0 and free[a - 1]:
            a -= 1
        while free[i0] and b < len(qs) - 1 and free[b + 1]:
            b += 1
        bracket[lk.joint] = (round(float(qs[a]), 2), round(float(qs[b]), 2)) if free[i0] else None
    log(f"bracket ranges: {bracket}")
    # whole-robot range (the checklist's motion check): each joint swept with every other at HOME, against every part
    # outside its own subtree; a cable meeting itself across a joint, a plug in its socket, are not contacts
    ok_pairs = {frozenset(p_) for p_ in OVERLAP_OK}
    every = [(n, it) for n in order for it in links[n].items if it.name not in LUMPS]
    kids = {n: [c for c in order if links[c].parent == n] for n in order}

    def subtree(n):
        out_ = [n]
        for c in kids[n]:
            out_ += subtree(c)
        return out_
    # the moving subtree's parts against the rest only, marching out from HOME each way to the first contact: the same
    # free interval as sampling the whole range, without the standing parts' pairs or the samples past a contact
    whole, step, stops = {}, 0.025, {}
    for lk in links.values():
        if not lk.joint or lk.name[0] == "R":
            continue
        sub = set(subtree(lk.name))
        mov, rest = trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()
        moving = [(n, it) for n, it in every if n in sub]
        for n, it in every:
            (mov if n in sub else rest).add_object(f"{n}/{it.name}", item_mesh(n, it), transform=Tw0[n])
        lo, hi = lk.limit
        qs = np.append(np.arange(lo, hi, step), hi)

        def free_at(q):
            Tq = world_transforms(dict(HOME, **{lk.joint: float(q)}))
            for n, it in moving:
                mov.set_transform(f"{n}/{it.name}", Tq[n])
            _, names = mov.in_collision_other(rest, return_names=True)
            bad = [p_ for p_ in names if frozenset((p_[0].split("/")[1], p_[1].split("/")[1])) not in ok_pairs
                   and not same_cable(p_[0].split("/")[1], p_[1].split("/")[1])]
            if bad:
                stops.setdefault(lk.joint, {})[round(float(q), 3)] = sorted(bad)[:3]
            return not bad
        i0 = int(np.argmin(np.abs(qs - HOME[lk.joint])))
        if not free_at(qs[i0]):
            whole[lk.joint] = None
            continue
        a = b = i0
        while a > 0 and free_at(qs[a - 1]):
            a -= 1
        while b < len(qs) - 1 and free_at(qs[b + 1]):
            b += 1
        # one step in from a touching position: the contact lies between samples
        whole[lk.joint] = (round(float(qs[a] + step), 3), round(float(qs[b] - step), 3))   # (at a limit too: the check's
        # finer meshes found a graze there the sweep's missed)
    log(f"whole-robot ranges: { {j: r for j, r in whole.items() if j[0] != 'R'} }")
    for j, r in whole.items():                          # what each range stops at
        if r and j[0] != "R" and j in stops:
            ends = [stops[j].get(round(r[0] - 2 * step, 3)), stops[j].get(round(r[1] + 2 * step, 3))]   # the first touching samples
            log(f"  {j} stops: low {ends[0]}, high {ends[1]}")
    safe = {}
    for j, r in whole.items():
        if r is None:
            issues.append(f"{j}: parts touch at the standing pose")
        safe[j] = r if r else links[[n for n in order if links[n].joint == j][0]].limit
        rj = "R" + j[1:]
        rn = [n for n in order if links[n].joint == rj][0]
        safe[rj] = safe[j] if mirror_sign(rn) > 0 else (-safe[j][1], -safe[j][0])

    # ------------------------------------------------------------ MJCF (HD-1910 actuators)
    def fine_pieces(n):
        from checks.common import triangles
        ms = []
        for it in links[n].items:
            if it.name in LUMPS:
                continue
            vs, tris = cadcache.triangles(it.solid, 0.05, 0.3, triangles)     # (kept by the part's shape)
            ms.append(trimesh.Trimesh(np.array(vs), np.array(tris), process=False))
        return trimesh.util.concatenate(ms)

    MAX_FACES = 190_000                 # MuJoCo reads at most 200 000 faces from one mesh file
    for old in (OUT / "mesh").glob("*.stl"):
        old.unlink()
    mesh_names = {}
    for n in order:
        m = fine_pieces(n)
        chunks = [trimesh.Trimesh(m.vertices, m.faces[k:k + MAX_FACES], process=False) for k in range(0, len(m.faces), MAX_FACES)]
        mesh_names[n] = [n] + [f"{n}_{k}" for k in range(1, len(chunks))]
        for nm, c in zip(mesh_names[n], chunks):
            c.remove_unreferenced_vertices()
            c.export(OUT / "mesh" / f"{nm}.stl")
        if n == "base_link":
            m.convex_hull.export(OUT / "mesh" / "base_link__hull.stl")
    pads = []
    for n in order:
        for it in links[n].items:
            if it.name in ("foot", CLAW_TOE):          # the legs' TPU toes and the claws' walking tip caps touch the floor
                vs, tris = cadcache.triangles(it.solid, 0.02, 0.1, tess)
                trimesh.Trimesh(np.array(vs), np.array(tris)).export(OUT / "mesh" / f"{n}__{it.name}.stl")
                pads.append((n, it.name))

    def mjcf_body(n, indent):
        lk = links[n]
        m, com, I = props[n]
        pad = " " * indent
        s = ""
        if n != "base_link":
            o = np.array(lk.origin) / 1000
            lo, hi = safe.get(lk.joint, lk.limit)
            s += (f'{pad}<body name="{n}" pos="{o[0]:.5f} {o[1]:.5f} {o[2]:.5f}">\n'
                  f'{pad}  <joint name="{lk.joint}" axis="{lk.axis[0]:g} {lk.axis[1]:g} {lk.axis[2]:g}" '
                  f'range="{lo:.3f} {hi:.3f}" class="hd1910"/>\n')
            inner_ = indent + 2
        else:
            inner_ = indent
        p2 = " " * inner_
        s += (f'{p2}<inertial pos="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" mass="{m:.4f}" '
              f'fullinertia="{I[0,0]:.3e} {I[1,1]:.3e} {I[2,2]:.3e} {I[0,1]:.3e} {I[0,2]:.3e} {I[1,2]:.3e}"/>\n')
        for piece in mesh_names[n]:
            s += f'{p2}<geom type="mesh" mesh="{piece}" class="visual"/>\n'
        for (ln, iname) in pads:
            if ln == n:
                gname = f"{n[:2]}_foot" if iname == "foot" else f"{n[:2]}_claw_pad"
                s += f'{p2}<geom name="{gname}" type="mesh" mesh="{n}__{iname}" class="foot"/>\n'
        if n == "base_link":
            s += f'{p2}<geom name="body_hull" type="mesh" mesh="base_link__hull" class="collision"/>\n'
            imu = [it for it in lk.items if it.name == "imu"][0].solid.center()
            s += f'{p2}<site name="imu" pos="{imu.X / 1000:.4f} {imu.Y / 1000:.4f} {imu.Z / 1000:.4f}"/>\n'
        for c in [k for k in order if links[k].parent == n]:
            s += mjcf_body(c, inner_)
        if n != "base_link":
            s += f"{pad}</body>\n"
        return s

    every = [m for n in order for m in mesh_names[n]] + ["base_link__hull"] + [f"{n}__{i}" for n, i in pads]
    assets = "\n".join(f'    <mesh name="{n}" file="../mesh/{n}.stl" scale="0.001 0.001 0.001"/>' for n in every)
    acts = "\n".join(f'    <position name="{links[n].joint}" joint="{links[n].joint}" class="hd1910"/>' for n in order[1:])
    start_z = (-foot_z() + 2.0) / 1000

    def mjcf(lifted=()):
        txt = f"""<mujoco model="crab_hd1910">
  <!-- Generated by cad/crab_hd1910.py. Actuators are Feetech HD-1910-C001 at
       7.4 V (stall 1.47 N m). Gains, damping and armature are assumed values for the stance test, not measured ones. -->
  <compiler angle="radian" meshdir="."/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <default class="hd1910">
      <joint damping="0.1" armature="0.005" frictionloss="0.01"/>
      <position kp="20" kv="0.3" forcerange="-{STALL_NM:.3f} {STALL_NM:.3f}" inheritrange="1"/>
    </default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1" density="0"/></default>
    <default class="collision"><geom contype="1" conaffinity="1" group="3" density="0"/></default>
    <default class="foot"><geom contype="1" conaffinity="1" condim="3" friction="{FOOT_FRICTION} 0.02 0.001" density="0"/></default>
  </default>
  <asset>
{assets}
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".75 .75 .75" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="3 3 .01" material="grid" contype="1" conaffinity="1"/>
    <body name="base_link" pos="0 0 {start_z:.4f}">
      <freejoint name="root"/>
{mjcf_body("base_link", 6)}    </body>
  </worldbody>
  <actuator>
{acts}
  </actuator>
  <sensor>
    <gyro name="gyro" site="imu"/>
    <accelerometer name="accel" site="imu"/>
  </sensor>
</mujoco>
"""
        for g in lifted:
            txt = txt.replace(f'<geom name="{g}" type="mesh"', f'<geom name="{g}" contype="0" conaffinity="0" type="mesh"')
        return txt

    (OUT / "mjcf" / "crab_hd1910.xml").write_text(mjcf())
    log("MJCF")

    # ------------------------------------------------------------ stance tests in MuJoCo: hold HOME, read the torques
    def stance(lifted=()):
        import mujoco
        path = OUT / "mjcf" / ("crab_hd1910.xml" if not lifted else "_tripod.xml")
        path.write_text(mjcf(lifted))
        mdl = mujoco.MjModel.from_xml_path(str(path))
        dat = mujoco.MjData(mdl)
        for j, q in HOME.items():
            jid = mujoco.mj_name2id(mdl, mujoco.mjtObj.mjOBJ_JOINT, j)
            dat.qpos[mdl.jnt_qposadr[jid]] = q
            dat.ctrl[mujoco.mj_name2id(mdl, mujoco.mjtObj.mjOBJ_ACTUATOR, j)] = q
        for _ in range(3000):
            mujoco.mj_step(mdl, dat)
        tq = {mdl.actuator(i).name: float(dat.actuator_force[i]) for i in range(mdl.nu)}
        contacts = sorted({mdl.geom(g).name for i in range(dat.ncon) for g in (dat.contact[i].geom1, dat.contact[i].geom2)})
        tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (dat.qpos[4] ** 2 + dat.qpos[5] ** 2), -1, 1))))
        worst = max(tq, key=lambda k: abs(tq[k]))
        if lifted:
            path.unlink()
        return {"base_height_mm": round(float(dat.qpos[2]) * 1000, 1), "tilt_deg": round(tilt, 1),
                "worst_joint": worst, "worst_nm": round(abs(tq[worst]), 3),
                "worst_share_of_6v_rating": round(abs(tq[worst]) / RATED_6V_NM, 2),
                "contacts": [c for c in contacts if c and c != "floor"], "torques": {k: round(v, 3) for k, v in tq.items()},
                "total_mass_kg": round(float(sum(mdl.body_mass)), 3)}

    st = {"six": stance()}
    for name, group in (("tripod_A", ("LF_claw_pad", "RM_foot", "LR_foot")), ("tripod_B", ("RF_claw_pad", "LM_foot", "RR_foot"))):
        lifted = [g for g in ("LF_claw_pad", "RF_claw_pad", "LM_foot", "RM_foot", "LR_foot", "RR_foot") if g not in group]
        st[name] = stance(lifted)
    log("stance: " + json.dumps({k: {kk: v[kk] for kk in ("worst_joint", "worst_nm", "worst_share_of_6v_rating", "tilt_deg", "contacts")} for k, v in st.items()}))

    # ------------------------------------------------------------ exports
    def link_compound(n):
        return Compound(children=[it.solid for it in links[n].items], label=n)

    # each file written again only when a part in it changed (cadcache: the parts' shapes, colours and labels)
    for n in order:
        path, k = OUT / "glb" / f"{n}.glb", cadcache.parts_key([it.solid for it in links[n].items], n, 0.1, 0.3)
        if not cadcache.fresh(path, k):
            export_gltf(link_compound(n), str(path), binary=True, linear_deflection=0.1, angular_deflection=0.3)
            cadcache.made(path, k)
    Tw = world_transforms(HOME)

    def to_loc(T):
        return frame_loc(T[:3, 3], T[:3, 0], T[:3, 2])

    path = OUT / "step" / "crab_hd1910_home.step"
    k = cadcache.parts_key([it.solid for n in order for it in links[n].items], order,
                           [np.round(Tw[n], 9).tolist() for n in order])
    if not cadcache.fresh(path, k):
        export_step(Compound(children=[to_loc(Tw[n]) * link_compound(n) for n in order], label="crab_hd1910"), str(path))
        cadcache.made(path, k)
    log("exports")

    ext_lo = np.min([(Tw[n] @ np.c_[mesh_of(n).vertices, np.ones(len(mesh_of(n).vertices))].T)[:3].min(1) for n in order], axis=0)
    ext_hi = np.max([(Tw[n] @ np.c_[mesh_of(n).vertices, np.ones(len(mesh_of(n).vertices))].T)[:3].max(1) for n in order], axis=0)
    low = {n: float((Tw[n] @ np.c_[mesh_of(n).vertices, np.ones(len(mesh_of(n).vertices))].T)[2].min()) for n in order}
    by_kind = {}
    for n in order:
        for it in links[n].items:
            k = "servos" if it.bom == "servo" or it.name.endswith(("_horn", "_disc")) else (
                "printed" if it.printable else ("screws" if it.name == "screws" else "electronics, cables, pads"))
            by_kind[k] = by_kind.get(k, 0) + it.mass_g
    tree = {"links": [{"name": n, "parent": links[n].parent, "joint": links[n].joint,
                       "origin": [v / 1000 for v in links[n].origin], "axis": list(links[n].axis),
                       "limit": list(links[n].limit), "mass_g": round(props[n][0] * 1000, 1)} for n in order],
            "home": HOME,
            "items": [{"link": n, "name": it.name, "mass_g": round(it.mass_g, 1), "geo": it.geo, "msrc": it.msrc,
                       "printable": it.printable, "bom": it.bom, "notes": it.notes} for n in order for it in links[n].items]}
    summary = {
        "draft": 1, "pi": P["PI"], "total_g": round(total_g), "mass_by_kind_g": {k: round(v) for k, v in by_kind.items()},
        "size_mm": {"length": round(ext_hi[0] - ext_lo[0]), "width": round(ext_hi[1] - ext_lo[1]),
                    "height": round(ext_hi[2] - ext_lo[2]), "body": [round(XS1 - XS0), round(2 * HY), round(ZS1 - ZS0)]},
        "ground_clearance_mm": {"body_plate": round(Z_BOT[0] - foot_z(), 1),
                                "lowest_body_or_shoulder": round(min(low["base_link"], low["LF_shoulder_link"]) - foot_z(), 1)},
        "stance": st, "issues": issues, "notes": notes, "bracket_range": bracket,
        "safe_range": {j: {"safe": list(r)} for j, r in safe.items()},
        "servo": {"stall_nm_7v4": round(STALL_NM, 3), "rated_nm_7v4": round(RATED_NM, 3), "rated_nm_6v": round(RATED_6V_NM, 3)},
        "params": {k: v for k, v in P.items() if isinstance(v, (int, float))},
        "screws_lumped": {k: v for k, v in SCREWS.items()},
        "holder": P["HOLDER"], "limb_cables": CABLES, "arm_yaw_crossing": YAW_CROSSING,
    }
    (OUT / "tree.json").write_text(json.dumps(tree, indent=1))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("stance", "params", "bracket_range")}, indent=2))
    try:
        shared_build()
    except Exception as e:                                 # the build's own outputs are written: report, carry on
        log(f"shared_build failed ({e!r}): checks.run and tools.export_parts will build the CAD themselves")
    try:
        restamp()
    except (Exception, SystemExit) as e:                   # (restamp_references stops on a changed joint layout)
        log(f"references not re-stamped ({e}): remake them (their manifest's make), or Studio will refuse them")
    pictures(Tw)
    log("done")


def restamp():
    """The robot's reference motions stamped for the model just written (analysis/restamp_references.py: only while
    its joints, their order and the qpos layout are the bundle's; each keeps the model it was recorded on). Every build
    changes the MJCF's hash, and robogym and Studio refuse a reference stamped for another (2026-10-23: Studio's live
    session stopped after each rebuild until someone re-stamped by hand)."""
    sys.path.insert(0, str(REPO / "gym"))
    sys.path.insert(0, str(ROOT / "analysis"))
    import restamp_references
    restamp_references.main()
    log("references re-stamped")


def shared_build():
    """The build handed on, so nothing builds the CAD again (2026-10-23: checks.run, tools.export_parts and the print
    export each built it afresh, 70-150 s apiece): every printed part's STEP and STL for the slicer
    (analysis/export_print_parts.py), and the checks' DesignInputs in their build cache (checks/cache.py), which
    checks.run and tools.export_parts load while nothing the build read has changed. The CRAB_ variables are stored
    with it: a build made under CRAB_ROUND=0 is never loaded as the rounded one."""
    import importlib.util

    from checks import cache
    me = sys.modules[__name__]
    sys.modules.setdefault("crab_hd1910", me)              # checks_config imports this module: the one built here
    sys.path.insert(0, str(ROOT / "analysis"))
    import export_print_parts
    export_print_parts.main(me)
    log("print parts")
    from OCP.BRepTools import BRepTools
    for lk in links.values():                              # the parts' B-reps without their meshes: build123d's glTF
        for it in lk.items:                                # export strips them (BRepTools.Clean), and with the exports
            BRepTools.Clean_s(it.solid.wrapped)            # skipped when nothing changed they were stored too (99 MB
    spec = importlib.util.spec_from_file_location(         # against 42, twice the time to store and check)
        "checks_config_crab_hd1910_hang", ROOT / "checks_config.py")
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    cache.load_build(ROOT, cfg.inputs, rebuild=True, log=log, env_prefixes=("CRAB_",),
                     env_ignore=("CRAB_ROUND_JOBS", "CRAB_ROUND_TRACE"))   # (workers and a log: the parts are the same)
    log("the checks' build cache")


def pictures(Tw):
    """Draft pictures: the robot standing, the body opened, a leg and an arm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from checks.pictures import _scene, render

    def items(names, skip=()):
        out = []
        for n in names:
            for it in links[n].items:
                if it.name in skip or it.name == "screws":
                    continue
                c = it.color
                rgba = tuple(c)
                out.append((f"{n}/{it.name}", item_mesh(n, it), rgba, n))
        return out

    def sheet(path, title, its, views, size=(900, 680), distance=None, lookat=None, transforms=None):
        imgs = render(_scene(its, transforms if transforms is not None else Tw), views=views, size=size, distance=distance,
                      lookat=lookat)
        fig, axs = plt.subplots(1, len(imgs), figsize=(6.2 * len(imgs), 5.2))
        for ax, (k, im) in zip(np.atleast_1d(axs), imgs.items()):
            ax.imshow(im); ax.set_title(k, fontsize=11); ax.axis("off")
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fig.savefig(path, dpi=80)
        plt.close(fig)

    sheet(OUT / "pictures" / "robot.png", f"Crab HD-1910, draft 1, standing ({total_g:.0f} g, Pi {P['PI']})",
          items(order), {"front-left, above": (215, -22), "from the side": (270, -6), "from above": (90, -89.9)}, distance=0.42)
    body_skip = ("shell_dome", "shell_face")
    sheet(OUT / "pictures" / "body_open.png", "The body without its shell: what sits where",
          items(["base_link"], body_skip), {"front-left, above": (215, -35), "from above": (90, -89.9), "from behind, above": (35, -30)},
          distance=0.26)
    between = ("shell_dome", "shell_face", "plate_top", "pi", "bonnet", "imu", "amp", "ubec", "speaker")
    sheet(OUT / "pictures" / "body_between_plates.png", "Between the plates (23 mm): battery, hub, bus adapter",
          items(["base_link"], between), {"from above": (90, -89.9), "front-left, above": (215, -40)}, distance=0.24)
    leg_names = ["LM_hip_link", "LM_thigh_link", "LM_calf_link"]
    T_leg = {n: np.linalg.inv(Tw["LM_hip_link"]) @ Tw[n] for n in leg_names}
    sheet(OUT / "pictures" / "leg.png", "Left middle leg: coxa yoke, thigh shell (two servos end to end), calf yoke",
          items(leg_names), {"from the front": (180, -5), "front-left, above": (210, -25), "from outside": (270, -8)},
          size=(760, 600), distance=0.21, transforms=T_leg)
    arm_names = ["LF_shoulder_link", "LF_upper_arm_link", "LF_forearm_link", "LF_palm_link", "LF_finger_link"]
    T_arm = {n: np.linalg.inv(Tw["LF_shoulder_link"]) @ Tw[n] for n in arm_names}
    q_str = {j: 0.0 for j in HOME}
    q_str["LF_J4_joint"] = -0.8
    Tz = world_transforms(q_str)
    T_str = {n: np.linalg.inv(Tz["LF_shoulder_link"]) @ Tz[n] for n in arm_names}
    sheet(OUT / "pictures" / "arm_straight.png", "Left arm stretched out, claw open 0.8 rad: every joint past the shoulder a two-sided yoke",
          items(arm_names), {"from outside": (180, -10), "from above": (180, -89.9), "from the front, above": (270, -35)},
          size=(760, 600), distance=0.36, transforms=T_str)
    sheet(OUT / "pictures" / "arm.png", "Left arm: shoulder, upper-arm yoke, forearm shell, palm and finger yokes (centred pincer)",
          items(arm_names), {"front-left, above": (215, -30), "from above": (90, -89.9), "from outside": (270, -8)},
          size=(760, 600), distance=0.30, transforms=T_arm)


if __name__ == "__main__":
    main()
