"""Crab Bot Mini: the 22-joint crab at about 60 % of the full build's size.

Four legs x 3 joints and two claw arms x 5, built around the
Feetech STS3032-C036: a 20.6 g metal micro bus servo with a 360 deg magnetic encoder and an output on both
sides of its case. Because every servo has two coaxial discs, each joint is a yoke over one servo, and the
thigh and the forearm are simply two servos back to back inside a printed sleeve.

The outside: a rounded pebble body with a dark visor, capsule-like limb
segments, tapered calves and curved pincers. Every printed shape is also the part that carries the load.

Frame: x forward, y left, z up, origin at the body centre. Units: mm, g.
Run: python cad/crab_mini.py   -> out_mini/ (STEP, STL, GLB per link, MJCF, summary.json, tree.json)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
import hardware as hw
from build123d import (Axis, Box, CenterOf, Circle, Color, Compound, Cylinder, Kind, Location, Plane, Pos,
                       Rectangle, RectangleRounded, Rot, Sphere, chamfer, export_gltf, export_step, export_stl, extrude, fillet, loft,
                       make_hull, mirror, offset)

T0 = time.time()
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out_mini"
for sub in ("step", "stl", "glb", "mjcf", "mesh"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# ============================================================== parameters
P = dict(
    # Feetech STS3032-C036, from the maker's spec sheet (A/0, 2024-01-12): case 23 x 12 x 27.5, two mounting
    # flanges 19 wide, horn disc and rear idler disc (dia 13) on one axis, 33.15 between the disc faces
    S_L=23.0, S_W=12.0, S_D=27.5, S_SHAFT=5.7,     # shaft centre this far from the near end of the case
    FL_W=19.0, FL_T=1.95, FL_IN=3.0,               # flange width, thickness, distance in from each case end
    HORN_D=13.0, HORN_T=2.0, HORN_GAP=1.15, HUB_D=7.0, HUB_H=2.2,
    IDL_T=1.75, IDL_HUB_D=6.0, IDL_HUB_H=1.85, SPAN=33.15,
    S_MASS=20.6,
    WALL=2.4, EAR=2.0, GAP=0.2,                    # printed wall, flange ear, clearance between moving parts
    # layout: the full build's hip positions x 0.6, then spread until neighbouring legs clear each other
    J0_Z=-12.0,
    LM=(-4.4, 39.9), LR=(-46.0, 33.3), LF=(37.0, 36.6),   # pure 0.6 scale would be LR -39.2, LF 30.4
    COXA_L=34.0, COXA_D=15.0,      # J0 -> J1: out, down (full build 56, 25)
    THIGH_L=36.0,                  # J1 -> J2 (full build 60); also the least two servos back to back allow
    CALF_L=73.0,                   # J2 -> foot tip (full build 121)
    CALF_BAR=22.0,                 # knee axis -> calf cross bar: far enough out to fold 2.4 rad under the thigh
    SH_DROP=18.7, SH_OUT=12.0,     # arm J0 -> J1 (roll): down, out. The drop lets the elbow fork spin under the body
    UPPER_L=22.0, FORE_L=36.0,     # arm J1 -> J2 -> J3
    PALM_BAR=17.5,                 # wrist axis -> palm cross bar
    J4_Y=28.0, J4_Z=-6.9,          # gripper axis in the palm frame
    PALM_L=90.0, FINGER_L=63.0,    # jaw tips: from the wrist axis, from the gripper axis (full build 141, 106)
    PLATE_T=2.0,
    SLEEVE=1.6,                    # wall of the printed band around a servo
    SHELL_T=1.0, SHELL_TOP=23.5,   # body shell: wall, dome height above the top plate
    EYE_PITCH=31.0, EYE_D=18.0,    # Waveshare 0.71in DualEye: 18 mm screens centred in the board's 20 mm lobes, 51 - 20 = 31 apart
    EYE_T=2.8,                     # screen thickness: my estimate, the maker's drawing does not give it
    FACE_TILT=20.0, FACE_FOOT=4.0, # the face leans back 20 deg, from 4 mm above the rim
    EYE_V=28.0, LENS_V=13.0,       # up the face from its foot: eye centres, camera lens centre
    MIC_U=22.0, MIC_V=12.6,        # microphones either side of the camera, 44 mm apart, where the face is still flat
    CAM_LENS=8.07,                 # lens tip to the board's lens-side face, from Raspberry Pi's STEP model (lens flush with the face)
    BRK_T=2.4, BRK_U=26.5,         # face bracket thickness, half width: inside the front hip servos' flanges (27.1)
    SPK_X=-45.0, SPK_T=3.9,        # 20 mm speaker (PUI AS02008MR-HT-WP, 3.9 mm deep) under the dome, toward the back
    SHELL_POST_X=(-22.0, 22.0), SHELL_POST_Y=24.0,   # four columns that bolt the shell to the top plate
    BAND_H=14.0,                   # black band round the bottom of the shell
    TOP_NOTCH_X=45.0,              # top plate stops here in front, between the front servos, to clear the face bracket
)
P.update({k: float(os.environ[k]) for k in ("COXA_L", "CALF_BAR", "PALM_BAR") if k in os.environ})
if "LR_X" in os.environ:                           # layout experiments
    P["LR"] = (float(os.environ["LR_X"]), P["LR"][1])
if "LF_X" in os.environ:
    P["LF"] = (float(os.environ["LF_X"]), P["LF"][1])
S_L, S_W, S_D, S_SH = P["S_L"], P["S_W"], P["S_D"], P["S_SHAFT"]
W, EAR, G = P["WALL"], P["EAR"], P["GAP"]
HT = P["HORN_T"] + P["HORN_GAP"]                   # horn face (the joint plane) -> case front
SPAN = P["SPAN"]
FLH = P["FL_W"] / 2
XA = (G, G + W)                                    # fork arm on the horn; joint axis +x, horn face at x = 0
XB = (-SPAN - G - W, -SPAN - G)                    # fork arm on the idler
XM = -SPAN / 2                                     # mid-plane of a limb
XOFF = SPAN / 2                                    # x of a horn face that centres the limb on its parent joint
FL_F = (-HT - P["FL_IN"] - P["FL_T"], -HT - P["FL_IN"])                  # front flange along the shaft axis
FL_R = (-HT - S_D + P["FL_IN"], -HT - S_D + P["FL_IN"] + P["FL_T"])      # rear flange
EAR_F = (FL_F[1] + G, FL_F[1] + G + EAR)           # bracket ear on the outer face of the front flange
EAR_R = (FL_R[0] - G - EAR, FL_R[0] - G)
X_IN = (EAR_R[0], EAR_F[1])                        # a saddle spans this much of the servo's depth
SAD0, SAD1 = FLH + G, FLH + G + W                  # saddle plate over the flange tips
SW = P["SLEEVE"]
SLV = SAD0 + SW                                    # half-thickness of a sleeved servo: what a neighbouring link must clear
POD = 7.6                                          # radius of the round yoke end that bolts to a disc
# STS3032-C036 at 6 V: 4.5 kg.cm stall, 1.5 kg.cm rated, 0.09 s / 60 deg (111 rpm)
STALL_NM, RATED_NM = 4.5 * 0.0980665, 1.5 * 0.0980665
NOLOAD_RAD_S = (60 / 0.09) * math.pi / 180

# Every printed part is PLA Basic. Density 1.24 g/cm3 (ISO 1183); heat deflection 57 C at 0.45 MPa; tensile about
# 35 MPa in the layer plane and 31 MPa across layers (Bambu's data sheet, as reproduced by resellers). PLA feet and
# claw caps would grip the floor poorly (about 0.4), so the robot stands on bought 3M Bumpon pads instead.
PLA = 1.24e-3
FOOT_FRICTION = 0.8                # 3M Bumpon polyurethane feet on a hard floor: my estimate (3M gives none); measure it
THIN, BEAM = 0.95, 0.60            # effective density: 2.4 mm walls print solid; beams and blocks get 30 % infill
C = {
    "servo": Color(0.13, 0.13, 0.14), "horn": Color(0.78, 0.79, 0.80), "shell": Color(0.86, 0.33, 0.24),
    "joint": Color(0.88, 0.86, 0.82), "plate": Color(0.20, 0.21, 0.23), "visor": Color(0.07, 0.08, 0.10),
    "eye": Color(0.30, 0.90, 1.00), "pcb": Color(0.10, 0.48, 0.26), "cell": Color(0.22, 0.38, 0.82),
    "foot": Color(0.14, 0.14, 0.15), "grip": Color(0.80, 0.79, 0.76), "misc": Color(0.55, 0.30, 0.25),
}


# ============================================================== helpers
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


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


# servo parts in the servo's own frame: shaft along +z, horn face at z = 0, case below, case extends toward -x
FLANGE_HOLES = [(x, y) for x in (3.2, -5.8, -14.8) for y in (8.0, -8.0)]   # servo frame: 6 x M2 tapped per flange
# a body servo takes two screws in each flange, on opposite corners, the two flanges on opposite diagonals
BODY_SCREWS = {"plate_bottom": [(3.2, 8.0), (-14.8, -8.0)], "plate_top": [(3.2, -8.0), (-14.8, 8.0)]}
BODY_FLIP = {"RR"}                 # swaps diagonals: a top screw head met the 5 V board
# the front servos' top screws: away from the dome (outer rear corner) and from the face bracket's notch (inner front)
BODY_TOP = {"LF": [(3.2, 8.0), (-5.8, -8.0)], "RF": [(3.2, -8.0), (-5.8, 8.0)]}
DISC_HOLES = [(5 * math.cos(math.radians(a)), 5 * math.sin(math.radians(a))) for a in range(0, 360, 45)]


def _case():
    out = box(-(S_L - S_SH), S_SH, -S_W / 2, S_W / 2, -HT - S_D, -HT)
    for fz in (FL_F, FL_R):
        fl = box(-(S_L - S_SH), S_SH, -FLH, FLH, *fz)
        fl = chamfer(fl.edges().filter_by(Axis.Z), 2.0)              # the flange corners are clipped on the drawing
        for (hx, hy) in FLANGE_HOLES:
            fl = fl - cyl_z(fz[0] - 0.1, fz[1] + 0.1, hx, hy, 0.8)    # M2 tapped (1.6 mm tap drill)
        out = out + fl
    return out


def _horn():
    disc = cyl_z(-P["HORN_T"], 0, 0, 0, P["HORN_D"] / 2)
    for (u, v) in DISC_HOLES:
        disc = disc - cyl_z(-P["HORN_T"] - 0.1, 0.1, u, v, 0.8)
    return disc + cyl_z(0, P["HUB_H"], 0, 0, P["HUB_D"] / 2)


def _idler():
    disc = cyl_z(-SPAN, -SPAN + P["IDL_T"], 0, 0, P["HORN_D"] / 2)
    for (u, v) in DISC_HOLES:
        disc = disc - cyl_z(-SPAN - 0.1, -SPAN + P["IDL_T"] + 0.1, u, v, 0.8)
    return disc + cyl_z(-SPAN - P["IDL_HUB_H"], -SPAN, 0, 0, P["IDL_HUB_D"] / 2)


def sloc(face, out_dir, long_dir):
    """Servo whose horn face is at `face`, shaft along out_dir, case extending along long_dir from the shaft."""
    return frame_loc(face, -unit(long_dir), unit(out_dir))


@dataclass
class Item:
    name: str
    solid: object
    color: Color
    mass_g: float
    geo: str = "design"            # design | datasheet | placeholder
    msrc: str = "CAD volume"       # CAD volume | datasheet | estimate
    printable: bool = False
    bom: str = ""
    notes: str = ""
    group: str = ""                # items printed as one part (in several colours) share a group


@dataclass
class Link:
    name: str
    parent: str | None
    joint: str | None = None
    origin: tuple = (0, 0, 0)      # joint origin in the parent link frame (mm)
    axis: tuple = (0, 0, 1)
    limit: tuple = (0.0, 0.0)      # rad (JLIM)
    items: list = field(default_factory=list)

    def add(self, name, solid, color, *, mass=None, density=PLA * THIN, geo="design", msrc=None,
            printable=False, bom="", notes="", group=""):
        if mass is None:
            mass = solid.volume * density
            msrc = msrc or "CAD volume"
        solid.color = color
        solid.label = name
        self.items.append(Item(name, solid, color, float(mass), geo, msrc or "datasheet", printable, bom, notes, group))


links: dict[str, Link] = {}


def link(name, parent=None, joint=None, origin=(0, 0, 0), axis=(0, 0, 1), limit=(0, 0)):
    links[name] = Link(name, parent, joint, tuple(map(float, origin)), tuple(map(float, axis)), limit)
    return links[name]


SERVO_NOTE = "Feetech STS3032-C036 bus servo: 6 V, 4.5 kg.cm stall, 1.5 kg.cm rated, 20.6 g, metal case and gears"
M_HORN, M_IDLER = 0.7, 0.5         # my split of the 20.6 g between the case and its two discs


def maker_holes(lk, name, loc, pts, why):
    """The bought part's own holes (pts in its frame, axes along its z) are explained: the maker put them there."""
    for (u, v) in pts:
        q = (loc * Pos(u, v, 0)).position
        hw.reason(f"{lk.name}/{name}", (q.X, q.Y, q.Z), why)


def add_case(lk, name, face, out_dir, long_dir, idler=False):
    """The servo case rides in this link. Its discs are bolted to the neighbouring link (or stay here, unused)."""
    loc = sloc(face, out_dir, long_dir)
    lk.add(name, loc * _case(), C["servo"], mass=P["S_MASS"] - M_HORN - M_IDLER,
           geo="datasheet", msrc="datasheet", bom="servo", notes=SERVO_NOTE)
    maker_holes(lk, name, loc, FLANGE_HOLES, "Feetech's tapped M2 flange hole; this mounting uses 2 of the 6 per flange")
    if idler:
        lk.add(name + "_idler", loc * _idler(), C["horn"], mass=M_IDLER, geo="datasheet",
               msrc="estimate", notes="Rear idler disc of the servo (not used on this joint)")
        maker_holes(lk, name + "_idler", loc, DISC_HOLES, "Feetech's tapped M2 hole in the idler disc, unused here")


def add_discs(lk, joint, face, out_dir, long_dir=(0, 1, 0), idler=True):
    loc = sloc(face, out_dir, long_dir)
    lk.add(f"{joint}_horn", loc * _horn(), C["horn"], mass=M_HORN, geo="datasheet",
           msrc="estimate", notes="Servo horn disc (ships on the servo): dia 13, 8 x M2 on a 10 mm circle")
    maker_holes(lk, f"{joint}_horn", loc, DISC_HOLES, "Feetech's tapped M2 hole in the horn; the unused ones stay empty")
    if idler:
        lk.add(f"{joint}_idler", loc * _idler(), C["horn"], mass=M_IDLER, geo="datasheet",
               msrc="estimate", notes="Rear idler disc (ships on the servo): dia 13, 8 x M2 on a 10 mm circle")
        maker_holes(lk, f"{joint}_idler", loc, DISC_HOLES, "Feetech's tapped M2 hole in the idler; the unused ones stay empty")


HUB_FIT = 0.1                      # radial clearance on a disc's hub: the hub centres the part on the joint axis
SCREW_ANGLES = {4: (45, 135, 225, 315), 2: (45, 225), 1: (45,)}
# M2 screws per disc. A horn on its own (hip yaw, shoulder yaw, arm roll) takes the limb's bending as well as the
# torque: 4. On a yoke the two arms share the bending, so the horn only carries torque: 2 (44 N each at stall).
# The idler disc turns freely on the case and only holds its arm on the axis: 1.
HORN_ALONE, HORN_PAIRED, IDLER_N = 4, 2, 1


def disc_opening(n, hub_d):
    """A keyhole: a hole that fits the disc's hub, with a slot out to each of the n screw holes on the 10 mm circle.
    The hub's 1.5 mm from the screw circle leaves no room for a web between them, so they share the opening."""
    sk = Circle(hub_d / 2 + HUB_FIT)
    for ang in SCREW_ANGLES[n]:
        a = math.radians(ang)
        sk = sk + Rot(0, 0, ang) * Pos(2.5, 0) * Rectangle(5.0, 2.2) + Pos(5 * math.cos(a), 5 * math.sin(a)) * Circle(1.1)
    return sk


def disc_holes(solid, axis, at, span, n=HORN_ALONE, hub_d=None):
    """Cut a disc's keyhole (disc_opening) through a plate across `axis` spanning `span`, centred at `at` (the
    other two coordinates, in x, y, z order)."""
    hub_d = P["HUB_D"] if hub_d is None else hub_d
    a, b = min(span) - 1, max(span) + 1
    pl = {"x": Plane(origin=(a, at[0], at[1]), x_dir=(0, 1, 0), z_dir=(1, 0, 0)),
          "y": Plane(origin=(at[0], b, at[1]), x_dir=(1, 0, 0), z_dir=(0, -1, 0)),
          "z": Plane(origin=(at[0], at[1], a), x_dir=(1, 0, 0), z_dir=(0, 0, 1))}[axis]
    return solid - Location(pl) * extrude(disc_opening(n, hub_d), b - a)


def _uv(axis):
    """The in-plane axes disc_holes uses for a plate across `axis`."""
    k = int(np.argmax(np.abs(axis)))
    return {0: (np.array([0, 1, 0.0]), np.array([0, 0, 1.0])), 1: (np.array([1, 0, 0.0]), np.array([0, 0, 1.0])),
            2: (np.array([1, 0, 0.0]), np.array([0, 1, 0.0]))}[k]


def disc_screws(lk, part, joint, face, out, which=("horn", "idler"), plate=None):
    """Screws through `part` into the tapped holes of `joint`'s discs. face: the joint axis at the horn's outer face;
    out: the shaft direction, out of the servo through the horn. The plate on a disc spans `plate` from its face."""
    plate = plate or (G, G + W)
    o = unit(out)
    U, V = _uv(o)
    face = np.asarray(face, float)
    for side in which:
        if side == "horn":
            n = HORN_PAIRED if "idler" in which else HORN_ALONE
            outer, axis, L, t = face + o * plate[1], -o, 5.0, P["HORN_T"]
        else:
            outer, axis, n, L, t = face - o * (SPAN + plate[1]), o, IDLER_N, 4.0, P["IDL_T"]
        hw.reason(f"{lk.name}/{part}", outer, "fits the servo disc's hub, which centres the part on the joint")
        for ang in SCREW_ANGLES[n]:
            c = outer + 5 * (math.cos(math.radians(ang)) * U + math.sin(math.radians(ang)) * V)
            hw.place_screw(lk, f"{joint}_{side}_screw_{ang}", c, axis, L, [part], f"{joint}_{side}",
                           min_engagement=round(min(t, L - plate[1]) - 0.05, 2), color=C["horn"],
                           note=f"M2 x {L:g} into the {side} disc's tapped hole")


def _hull(circles):
    sk = None
    for (u, v, r) in circles:
        c = Pos(u, v) * Circle(r)
        sk = c if sk is None else sk + c
    return make_hull(sk.edges())


def yz_plate(xr, circles):
    """Plate between the planes x = xr[0] and xr[1]; its outline is the convex hull of circles (y, z, r)."""
    return (Location(Plane(origin=(min(xr), 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)))
            * extrude(_hull(circles), abs(xr[1] - xr[0])))


def xy_plate(zr, circles):
    """Plate between z = zr[0] and zr[1]; its outline is the convex hull of circles (x, y, r)."""
    return Pos(0, 0, min(zr)) * extrude(_hull(circles), abs(zr[1] - zr[0]))


def yoke(yc, zc, tail, x_face=0.0):
    """Two plates that bolt to the horn and the idler of a servo whose shaft is +x through (yc, zc):
    a round pod on each disc, tapering to the circle `tail` = (y, z, r) where the rest of the link starts."""
    out = None
    for xr, n, hub in ((XA, HORN_PAIRED, P["HUB_D"]), (XB, IDLER_N, P["IDL_HUB_D"])):
        xr = (x_face + xr[0], x_face + xr[1])
        arm = disc_holes(yz_plate(xr, [(yc, zc, POD), tail]), "x", (yc, zc), xr, n, hub)
        out = arm if out is None else out + arm
    return out


def blade(sections, xc=None):
    """Smooth tapered limb: a loft through rounded rectangles given as (y, z centre, width along x, height, corner radius)."""
    xc = XM if xc is None else xc
    return loft([Plane(origin=(xc, y, zc), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * RectangleRounded(w, h, r)
                 for (y, zc, w, h, r) in sections])


def sleeve(y0, y1, zc=0.0, x_face=0.0, holes=(), r=4.5):
    """Printed band around the servo case(s) spanning y0..y1 (shafts +x): closed over the four narrow sides, open on
    the two faces where the discs are. Ribs inside sit on the outer face of each front flange and take the M2 screws
    at holes = [(y, side)]; the servos slide in from the idler side."""
    yc, L = (y0 + y1) / 2, y1 - y0
    ring = (Pos(yc, zc) * RectangleRounded(L + 2 * (G + SW), 2 * SLV, r)
            - Pos(yc, zc) * RectangleRounded(L + 2 * G, 2 * SAD0, r - SW))
    s = (Location(Plane(origin=(x_face + X_IN[0], 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)))
         * extrude(ring, X_IN[1] - X_IN[0]))
    for side in (1, -1):
        rib = box(x_face + EAR_F[0], x_face + EAR_F[1], y0 - G, y1 + G, zc + side * (S_W / 2 + G), zc + side * SAD0)
        for hy, hole_side in holes:
            if hole_side != side:
                continue
            rib = rib - cyl_x(x_face + EAR_F[0] - 1, x_face + EAR_F[1] + 1, hy, zc + side * 8.0, 1.1)
            rib = rib - box(x_face + EAR_F[0] - 1, x_face + EAR_F[1] + 1, hy - 1.1, hy + 1.1,      # open toward the case
                            *sorted((zc + side * 8.0, zc + side * (S_W / 2 + G - 1))))
        s = s + rib
    return s


def flange_holes(shaft_y, long_sign):
    """(y, side) of the two flange screws of a servo whose shaft is at shaft_y: the end holes of its front flange, on
    opposite corners (side +1 is +z). The sleeve's walls take the case's torque; the screws keep it from sliding out."""
    return [(shaft_y - long_sign * 3.2, 1), (shaft_y + long_sign * 14.8, -1)]


def flange_screws(lk, part, servo, shaft_y, long_sign, zc=0.0, x_face=0.0, axis_dir=(1, 0, 0), along="y"):
    """Screws through a sleeve's ribs into a servo's front flange (shaft +x through (shaft_y, zc), case along y)."""
    for hy, side in flange_holes(shaft_y, long_sign):
        start = np.array([x_face + EAR_F[1], hy, zc + side * 8.0])
        hw.place_screw(lk, f"{servo}_flange_screw_{hy:.0f}_{'u' if side > 0 else 'd'}", start, (-1, 0, 0), 5.0,
                       [part], servo, min_engagement=1.9, color=C["horn"], note="M2 x 5 into the flange's tapped hole")


# ============================================================== base (body)
base = link("base_link")
JZ = P["J0_Z"]
PT = P["PLATE_T"]
hip_pts = {"LM": P["LM"], "LR": P["LR"], "LF": P["LF"]}
long_body = {"LM": (-1, 0, 0), "LR": (-1, 0, 0), "LF": (1, 0, 0)}
Z_BOT = (JZ - FL_F[1] - PT, JZ - FL_F[1])          # bottom plate under the front flanges of the six body servos
Z_TOP = (JZ - FL_R[0], JZ - FL_R[0] + PT)          # top plate on their rear flanges: the servos space the plates
ZT = Z_TOP[1]
X0, X1, YH = P["LR"][0] - 25.8, P["LF"][0] + 26.1, 50.4                 # plate outline follows the hip positions
XC, HL = (X0 + X1) / 2, (X1 - X0) / 2
outline = box(X0, X1, -YH, YH, 0, PT)
for cx, clip in ((X0, 15.0), (X1, 10.0)):                               # clipped corners, to sit inside the rounded shell
    for cy in (-YH, YH):
        outline = outline - Pos(cx, cy, 0) * Rot(0, 0, 45) * Box(clip * math.sqrt(2), clip * math.sqrt(2), 3 * PT)
bottom = Pos(0, 0, Z_BOT[0]) * outline
top = Pos(0, 0, Z_TOP[0]) * outline
for side in (1, -1):
    for key, (x, y) in hip_pts.items():
        tag = ("L" if side > 0 else "R") + key[1]
        add_case(base, f"servo_{tag}_J0", (x, side * y, JZ), (0, 0, -1), long_body[key], idler=True)
        lx = long_body[key][0]
        xs = sorted((x - lx * S_SH, x + lx * (S_L - S_SH)))
        cut = box(xs[0] - 0.1, xs[1] + 0.1, side * y - S_W / 2 - 0.1, side * y + S_W / 2 + 0.1, -50, 50)
        bottom, top = bottom - cut, top - cut
        # two screws up through the bottom plate into the front flange, two down through the top plate into the rear
        loc = sloc((x, side * y, JZ), (0, 0, -1), long_body[key])
        for plate_name, z0, ax in (("plate_bottom", Z_BOT[0], (0, 0, 1)), ("plate_top", Z_TOP[1], (0, 0, -1))):
            diag = BODY_SCREWS[{"plate_bottom": "plate_top", "plate_top": "plate_bottom"}[plate_name]
                               if tag in BODY_FLIP else plate_name]
            if plate_name == "plate_top" and tag in BODY_TOP:
                diag = BODY_TOP[tag]
            for (hx, hy) in diag:
                pw = (loc * Pos(hx, hy, 0)).position
                hole = cyl_z(Z_BOT[0] - 1, Z_BOT[1] + 1, pw.X, pw.Y, 1.1) if plate_name == "plate_bottom" else \
                    cyl_z(Z_TOP[0] - 1, Z_TOP[1] + 1, pw.X, pw.Y, 1.1)
                if plate_name == "plate_bottom":
                    bottom = bottom - hole
                else:
                    top = top - hole
                hw.place_screw(base, f"servo_{tag}_J0_{plate_name[6:]}_screw_{hx:.0f}_{hy:.0f}", (pw.X, pw.Y, z0), ax, 5.0,
                               [plate_name], f"servo_{tag}_J0", min_engagement=1.9, color=C["horn"],
                               note="M2 x 5 through the plate into the flange's tapped hole")
top = top - box(P["TOP_NOTCH_X"], X1 + 5, -27.5, 27.5, -50, 50)    # the face bracket leans back through the top plate here
CELL_X = XC - 6.0
for cx in (CELL_X - 16, CELL_X + 16):                                                # lightening slots under the cells
    bottom = bottom - box(cx - 9, cx + 9, -14, 14, -50, 50)
plate_note = "2 mm PLA; the six body servos screw to it by their flanges and space the two plates"
base.add("plate_bottom", bottom, C["plate"], printable=True, notes=plate_note)
base.add("plate_top", top, C["plate"], printable=True, notes=plate_note)
gap = (Z_BOT[1], Z_TOP[0])
for i, (sx, sy) in enumerate(()):           # no standoffs: the six body servos, screwed to both plates, are the frame
    base.add(f"standoff_{i}", cyl_z(*gap, sx, sy, 2.25), C["horn"], mass=0.9, geo="datasheet", msrc="estimate",
             bom="standoff", notes="M2.5 standoff, 21.5 mm between the plates (file a 22 mm one, or print it)")
cell_z = gap[0] + 9.3 + 0.6
for i, cy in enumerate((-9.5, 9.5)):
    base.add(f"cell_{i}", Pos(CELL_X, cy, cell_z) * Rot(0, 90, 0) * Cylinder(9.3, 65.0), C["cell"], mass=46.0,
             geo="datasheet", msrc="datasheet", bom="cell", notes="Molicel P28A 18650, 2S1P pack")
base.add("bms", box(X0 + 2, min(X0 + 18, CELL_X - 33.5), -12, 12, gap[0], gap[0] + 3.5), C["pcb"], mass=3.0,
         geo="placeholder", msrc="estimate", bom="bms", notes="2S BMS on the pack")
base.add("bec_6v", box(X1 - 38, X1 - 18, -22.5, 22.5, gap[0], gap[0] + 16.2), C["pcb"], mass=30.0, geo="datasheet",
         msrc="datasheet", bom="buck6",
         notes="Hobbywing BEC 10A V2 (6 V, 10 A continuous, 45 x 20 x 16.2 mm, 34 g with full-length leads) feeds all 22 servos")
base.add("usb_c_charger", box(X0 + 2, X0 + 19.5, -14, 14, ZT + 0.1, ZT + 5.1), C["pcb"], mass=4.0, geo="placeholder",
         msrc="estimate", bom="charger", notes="2S USB-C charging board; port faces the rear")
base.add("sbc_pi_zero", box(XC - 27, XC + 38, -15, 15, ZT + 3, ZT + 8), C["pcb"], mass=11.0, geo="datasheet",
         msrc="estimate", bom="sbc", notes="Raspberry Pi Zero 2 W, 65 x 30 mm, on 3 mm spacers")
base.add("bus_adapter", box(XC - 17, XC + 25, -16.5, 16.5, ZT + 11, ZT + 20), C["pcb"], mass=10.0, geo="placeholder",
         msrc="estimate", bom="bus", notes="Waveshare Bus Servo Adapter (A) stacked over the Pi (size not verified)")
# Pololu's model: a 1.0 mm board with parts to 7.1 mm above and 1.1 mm below it, so it stands on two printed bosses
# (with ruthex inserts) through its two 2.18 mm holes, 13.2 mm apart on each axis
BUCK_O, BUCK_BOSS = (-51.6, -26.5), 2.5
BUCK_HOLES = [(BUCK_O[0] + 2.29, BUCK_O[1] + 15.49), (BUCK_O[0] + 15.49, BUCK_O[1] + 2.29)]
base.add("buck_5v", Pos(*BUCK_O, ZT + BUCK_BOSS) * hw.vendor_model("drawn/pololu-d24v22f5.step"),
         C["pcb"], mass=2.0, geo="datasheet", msrc="estimate", bom="buck",
         notes="Pololu D24V22F5 (5 V, 2.5 A) for the Pi, camera and eyes; Pololu's STEP model")
for k, (hx, hy) in enumerate(BUCK_HOLES):
    hw.place_insert(base, f"buck_insert_{k}", (hx, hy, ZT + BUCK_BOSS - 0.1), (0, 0, -1), "ruthex M2-0.4-4", "plate_top",
                    C["horn"])                                  # pressed 0.1 mm under the boss top, clear of the board
    hw.place_screw(base, f"buck_screw_{k}", (hx, hy, ZT + BUCK_BOSS + 1.02), (0, 0, -1), 5.0, ["buck_5v"], "plate_top",
                   kind="insert", insert="ruthex M2-0.4-4", color=C["horn"], inserted=f"buck_insert_{k}",
                   note="M2 x 5 through the board into the boss's insert")
base.add("imu", box(XC - 7, XC + 14, 17, 31, ZT, ZT + 3), C["pcb"], mass=2.0, geo="datasheet", msrc="estimate",
         bom="imu", notes="MPU-6050 6-axis IMU (DFRobot module, 21 x 14 mm)")
base.add("wiring", box(XC - 35, XC + 35, -20, 20, ZT, ZT + 1), C["misc"], mass=28.0, geo="placeholder", msrc="estimate",
         notes="22 servo leads (15-20 cm, two ship with each servo), six-way bus split, power wiring (lumped)")
# screws are modelled one by one (hardware.py); their mass is in their own parts


def carapace(x0, x1, hy, z0, zg, z1, rc, face_x, z_face, tilt):
    """Smooth body: rounded-rectangle sections lofted from the rim (z0) through the girth (zg) up to a dome (z1),
    slightly tucked in at the rim and a superellipse above the girth. Above z_face the front of every section stops at
    a plane leaning back by `tilt`: the face, which looks a little upward."""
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


def mirrored_whole(half):
    """A part made exactly symmetric about the XZ plane: its left half joined to its own mirror image."""
    left = half & box(-300, 300, 0, 300, -300, 300)
    return left + mirror(left, about=Plane.XZ)


# shell: one cover from the bottom plate up over the electronics, open underneath, a true 1 mm wall everywhere (an
# offset of the outside, not a second loft). Printed in one piece; the face and the band round the bottom are painted
# black in the slicer (multi-colour PLA). The face carries the eyes, the camera and two microphones.
ST = P["SHELL_T"]
XS0, XS1, HY = X0 - 5.0, X1 + 6.0, YH + 4.0
ZS0, ZG, ZS1 = Z_BOT[0] - 0.5, Z_TOP[0], ZT + P["SHELL_TOP"]
RC = 25.0
TILT = math.radians(P["FACE_TILT"])
ZF = ZS0 + P["FACE_FOOT"]                                   # the face leans back from this height up
FN = np.array([math.cos(TILT), 0.0, math.sin(TILT)])        # face normal: forward, tilted up
FV = np.array([-math.sin(TILT), 0.0, math.cos(TILT)])       # up the face
FU = np.array([0.0, 1.0, 0.0])                              # across the face, toward the robot's left
FACE0 = np.array([XS1, 0.0, ZF])                            # bottom centre of the face, on its outer surface


def face_pt(u, v, depth=0.0):
    """Point `depth` mm behind the face's outer plane, u across and v up the face from FACE0."""
    return FACE0 + u * FU + v * FV - depth * FN


def face_frame(u, v, depth=0.0):
    """Location on the face: local z out of the face, local x across it."""
    return frame_loc(face_pt(u, v, depth), FU, FN)


def face_cyl(u, v, d0, d1, r):
    """Cylinder along the face normal, from depth d0 to d1 behind the face's outer plane."""
    return face_frame(u, v, d1) * Pos(0, 0, (d1 - d0) / 2) * Cylinder(r, abs(d1 - d0))


def face_box(u0, u1, v0, v1, d0, d1):
    return face_frame((u0 + u1) / 2, (v0 + v1) / 2, d1) * Pos(0, 0, (d1 - d0) / 2) * Box(abs(u1 - u0), abs(v1 - v0), abs(d1 - d0))


outer_body = carapace(XS0, XS1, HY, ZS0, ZG, ZS1, RC, XS1, ZF, TILT)
_rim = min(outer_body.faces(), key=lambda f: f.center().Z)
shell = mirrored_whole(offset(outer_body, amount=-ST, openings=_rim, kind=Kind.ARC))
inner_body = mirrored_whole(offset(outer_body, amount=-ST, kind=Kind.ARC))      # the cavity: what fits inside

# face layout (u across, v up the slope, depth behind the outer face), from the parts' makers' drawings:
#   Waveshare 0.71in DualEye: 51 x 20 board, two 18 mm round screens 31 mm apart, two M2 holes 41 mm apart behind them;
#   Raspberry Pi Camera Module 3 Wide: 25 x 23.86 x 1.12 board, lens 6.95 mm, 14.4 mm from the board's bottom edge,
#     four 2.2 mm holes 21 x 12.5 mm apart, 12 mm from lens front to connector back.
EYE_V, LENS_V, MIC_U, MIC_V = P["EYE_V"], P["LENS_V"], P["MIC_U"], P["MIC_V"]
EP = P["EYE_PITCH"] / 2
D_DISP = (ST + 0.2, ST + 0.2 + P["EYE_T"])                 # screens just behind the face's inner surface
D_EYEPCB = (D_DISP[1], D_DISP[1] + 0.41)                  # Waveshare's board: 0.41 mm, its parts up to 1.86 mm behind
D_CAM = (P["CAM_LENS"], P["CAM_LENS"] + 0.75)              # camera board (Raspberry Pi's model); its lens front flush with the face
CAM_BACK = P["CAM_LENS"] + 0.74 + 2.60                     # its ribbon connector, the tallest part on its back
D_MIC = (ST + 0.2, ST + 0.2 + 1.6)                          # microphone boards, port side against the face
D_BRK = (CAM_BACK + 0.3, CAM_BACK + 0.3 + P["BRK_T"])     # printed face bracket behind everything, the camera's parts too
face_openings = None
for u in (EP, -EP):
    hole = face_cyl(u, EYE_V, -2, ST + 0.5, P["EYE_D"] / 2 + 0.3)
    face_openings = hole if face_openings is None else face_openings + hole
face_openings += face_cyl(0, LENS_V, -2, ST + 0.5, 3.8)                                   # camera lens
for u in (MIC_U, -MIC_U):
    face_openings += face_cyl(u, MIC_V, -2, ST + 0.5, 0.6)                                 # microphone ports
# speaker grille in the dome, over a 20 mm speaker hung under the shell's top at the back
SPK = np.array([P["SPK_X"], 0.0])
spk_top = max(inner_body.vertices(), key=lambda v: v.Z).Z if False else None
SPK_Z = (inner_body & cyl_z(-50, 80, SPK[0], SPK[1], 10.6)).bounding_box().max.Z
while (cyl_z(SPK_Z - P["SPK_T"] - 0.4, SPK_Z, SPK[0], SPK[1], 10.0 + 0.3 + 1.6) - inner_body).volume > 0.01:
    SPK_Z -= 0.2                                            # lower until the cup and speaker clear the dome everywhere
grille = None
for k, (gx, gy) in enumerate([(0, 0)] + [(4.6 * math.cos(a), 4.6 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
                             + [(8.4 * math.cos(a), 8.4 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)[:-1]]):
    g = cyl_z(SPK_Z - 1, SPK_Z + 6, SPK[0] + gx, SPK[1] + gy, 0.75)
    grille = g if grille is None else grille + g
# inside the shell: a cup that holds the speaker, and four columns that bolt the shell to the top plate
spk_cup = (cyl_z(SPK_Z - P["SPK_T"] - 1.2, SPK_Z + 2, SPK[0], SPK[1], 10.0 + 0.3 + 1.6)
           - cyl_z(SPK_Z - P["SPK_T"] - 2, SPK_Z + 3, SPK[0], SPK[1], 10.0 + 0.3)) & inner_body
SHELL_POSTS = [(x, y) for x in P["SHELL_POST_X"] for y in (P["SHELL_POST_Y"], -P["SHELL_POST_Y"])]
posts = None
for (x, y) in SHELL_POSTS:
    col = (cyl_z(ZT + 0.0, ZS1 + 5, x, y, 3.2) & inner_body) - cyl_z(ZT - 1, ZT + 4.6, x, y, 1.6)   # M2 insert hole
    posts = col if posts is None else posts + col
shell = shell + spk_cup + posts - face_openings - grille
_face_zone = (Location(Plane(origin=tuple(face_pt(0, 0, 3.5)), x_dir=(0, 1, 0), z_dir=tuple(FN)))
              * Pos(0, 0, 50) * Box(200, 200, 100)) & box(-300, 300, -HY + 9, HY - 9, ZS0 + P["BAND_H"], 300)
_band_zone = box(-300, 300, -300, 300, -300, ZS0 + P["BAND_H"])
shell_face = shell & _face_zone
shell_band = (shell - _face_zone) & _band_zone
shell_dome = shell - _face_zone - _band_zone
shell_note = "Printed as one part in PLA: red dome, face and band painted black in the slicer (multi-colour)"
# the plates were drawn as a flat outline; trim them to what fits inside the shell, now that its face leans back.
# The shell is open underneath, so the cavity is carried 1 mm further down: only its sides trim the bottom plate,
# which keeps its full 2 mm.
_z_floor = inner_body.bounding_box().min.Z
_floor = (inner_body & box(-300, 300, -300, 300, _z_floor, _z_floor + 0.3)).faces().sort_by(Axis.Z)[-1]
_cavity = inner_body + extrude(offset(_floor, amount=-0.6), amount=1.6, dir=(0, 0, -1))
for it in base.items:
    if it.name not in ("plate_bottom", "plate_top"):
        continue
    it.solid = it.solid & _cavity
    # where the leaning face trims a plate's front it leaves a knife edge: cut the front square, just behind the face
    z_top = it.solid.bounding_box().max.Z
    x_cut = (inner_body & box(-300, 300, -300, 300, z_top - 0.05, z_top)).bounding_box().max.X - 0.3
    it.solid = it.solid - box(x_cut, 300, -300, 300, -300, 300)
    if it.name == "plate_top":                  # the regulator's bosses, and the holes their inserts melt into
        for (hx, hy) in BUCK_HOLES:
            it.solid = (it.solid + cyl_z(ZT - 0.01, ZT + BUCK_BOSS, hx, hy, 2.9)
                        - hw.insert_hole((hx, hy, ZT + BUCK_BOSS), (0, 0, -1), "ruthex M2-0.4-4"))
    it.solid.color, it.solid.label = it.color, it.name
    it.mass_g = it.solid.volume * PLA * THIN
base.add("shell_dome", shell_dome, C["shell"], density=PLA, printable=True, group="shell", notes=shell_note)
base.add("shell_face", shell_face, C["visor"], density=PLA, printable=True, group="shell", notes=shell_note)
base.add("shell_band", shell_band, C["visor"], density=PLA, printable=True, group="shell", notes=shell_note)

# the boards on the face, and the bracket that carries them
# Waveshare's model of the board: its front (z = 0) faces the screens, its parts are behind; its two 2.24 mm holes,
# 40.93 mm apart, are centred on (101.35, 70.27) in its frame (their axes, measured from the model). The screens are
# not in Waveshare's file: drawn below.
_eye = hw.vendor_model("drawn/waveshare-dualeye-lcd.step")
base.add("eye_module", face_frame(0, EYE_V, D_EYEPCB[0]) * Pos(-101.35, -70.27, 0) * _eye, C["pcb"], mass=9.0,
         geo="datasheet", msrc="datasheet", bom="display",
         notes="Waveshare 0.71in DualEye LCD module, Waveshare's STEP of the board; two 18 mm round screens 31 mm apart, SPI")
for i, u in enumerate((EP, -EP)):
    base.add(f"eye_display_{i}", face_cyl(u, EYE_V, *D_DISP, P["EYE_D"] / 2), C["eye"], mass=1.0, geo="datasheet",
             msrc="estimate", notes=f"Round 0.71in screen, {P['EYE_T']} mm thick (my estimate; not on the maker's drawing)")
# the camera board is mounted connector-up: its lens is then 9.46 mm from the lower edge, which clears the bottom plate
# Raspberry Pi's model (Wide, simplified): board in its xy plane, lens along -z with its tip at z = -8.81, lens axis at
# (14.4, 12.5), holes at x 2.0 / 14.5 and y 2.0 / 23.0, ribbon connector along the x = 23.86 edge. Mounted with that
# edge down: the lens is 9.46 mm above the board's lower edge, which clears the bottom plate.
CAM_V = (LENS_V - (23.86 - 14.4), LENS_V + 14.4)
CAM_SCREWS = [(su * 10.5, LENS_V - 0.1) for su in (1, -1)]     # the lower two holes take screws
CAM_PINS = [(su * 10.5, LENS_V + 12.4) for su in (1, -1)]       # the upper two sit behind the eye board: no room for a head
CAM_HOLES = CAM_SCREWS + CAM_PINS
_cam = hw.vendor_model("drawn/camera-module-3-wide.step", min_volume=0.2)
# (its 587 parts under 0.2 mm3, 0.4 % of its volume, are left out: they made the checks run out of memory)
_cam_loc = Location(Plane(origin=(12.5, LENS_V + 14.4, -8.81), x_dir=(0, -1, 0), z_dir=(0, 0, -1)))
base.add("camera", face_frame(0, 0, 0) * _cam_loc * _cam, C["pcb"], mass=4.0, geo="datasheet", msrc="datasheet",
         bom="camera", notes="Raspberry Pi Camera Module 3 Wide, Raspberry Pi's STEP; lens flush with the face, 102 x 67 deg view")
for i, u in enumerate((MIC_U, -MIC_U)):
    base.add(f"mic_{i}", face_cyl(u, MIC_V, *D_MIC, 7.0), C["pcb"], mass=1.0, geo="datasheet", msrc="estimate", bom="mic",
             notes="INMP441 I2S MEMS microphone, 14 mm round board, bottom port against the face's 1.2 mm hole")
# bracket: a plate parallel to the face, with pads under the eye board, pins through its two holes, holders behind the
# microphones and bosses for the camera's screws; a foot screws it to the bottom plate.
BRK_U = P["BRK_U"]
brk = face_box(-BRK_U, BRK_U, CAM_V[0] - 2.0, EYE_V + 10.5, *D_BRK)
for u in (20.465, -20.465):                       # the board's two 2.24 mm holes, from Waveshare's model
    brk = (brk + face_cyl(u, EYE_V, D_EYEPCB[1] + 0.1, D_BRK[0], 3.0)        # pads 0.1 mm off the board's back
           + face_cyl(u, EYE_V, D_EYEPCB[0] + 0.05, D_EYEPCB[1] + 0.15, 0.95))  # and pins through its holes
for u in (MIC_U, -MIC_U):
    brk = brk + face_cyl(u, MIC_V, D_MIC[1], D_BRK[0], 4.0)
for (cu, cv) in CAM_HOLES:              # spacers from the bracket to the camera board's back, clear of its parts
    brk = brk + face_cyl(cu, cv, D_CAM[1], D_BRK[0] + 0.1, 2.2)
for (cu, cv) in CAM_PINS:               # locating pins through the upper two holes
    brk = brk + face_cyl(cu, cv, D_CAM[0], D_CAM[1], 0.95)
for (cu, cv) in CAM_SCREWS:             # M2 x 10 from the front, through spacer and bracket, into an insert from the back
    brk = (brk + face_cyl(cu, cv, D_BRK[1] - 0.1, D_BRK[1] + 4.6, 2.9) - face_cyl(cu, cv, D_CAM[1] - 0.1, D_BRK[1] + 0.05, 1.1)
           - face_cyl(cu, cv, D_BRK[1], D_BRK[1] + 4.7, 1.6))
brk = brk - face_box(-12.0, 12.0, CAM_V[0] - 0.5, CAM_V[0] + 2.0, D_BRK[0] - 0.5, D_BRK[1] + 0.5)   # ribbon slot, at the connector
brk = brk & box(-300, 300, -300, 300, Z_BOT[1], 300)
# foot: a block on the bottom plate behind the bracket's lowest edge, screwed down through the plate
_v_low = (Z_BOT[1] - ZF + D_BRK[1] * math.sin(TILT)) / math.cos(TILT)
_x_back = face_pt(0, _v_low, D_BRK[1])[0]
_foot_z = (Z_BOT[1], Z_BOT[1] + 5.0)
FOOT_X = (_x_back - 6.0, _x_back + 1.0)
foot = box(FOOT_X[0], FOOT_X[1], -16.0, 16.0, *_foot_z) & inner_body
for fy in (10.0, -10.0):
    foot = foot - cyl_z(_foot_z[0] - 1, _foot_z[0] + 4.6, FOOT_X[0] + 5.0, fy, 1.6)
base.add("speaker", cyl_z(SPK_Z - P["SPK_T"] - 0.2, SPK_Z - 0.2, SPK[0], SPK[1], 10.0), C["servo"], mass=2.5,
         geo="datasheet", msrc="datasheet", bom="speaker",
         notes="PUI Audio AS02008MR-HT-WP: 20 mm, 3.9 mm deep, 8 ohm, 1.2 W; faces up under the grille, held in the shell's cup")
# Adafruit's model of the 3006 board: 17.78 x 19.05 mm, 1.57 mm board, parts to 2.57 mm; turned so 19.05 runs along x
_amp = hw.vendor_model("adafruit/3006-max98357/3006 MAX98357.step")
base.add("audio_amp", Pos(-51.6 + 19.05 + 0.175, 9.01, ZT) * Rot(0, 0, 90) * _amp, C["pcb"], mass=1.2, geo="datasheet",
         msrc="datasheet", bom="amp", notes="MAX98357A I2S amplifier board (Adafruit 3006), Adafruit's STEP model; foam tape on the top plate")
base.add("face_bracket", mirrored_whole(brk + foot), C["joint"], printable=True,
         notes="PLA: holds the eye board on two pins, the camera on four M2 screws, and both microphones against the face")
for k, (cu, cv) in enumerate(CAM_SCREWS):
    hw.place_insert(base, f"camera_insert_{k}", tuple(face_pt(cu, cv, D_BRK[1] + 4.6)), tuple(FN), "ruthex M2-0.4-4",
                    "face_bracket", C["horn"])
    hw.place_screw(base, f"camera_screw_{k}", tuple(face_pt(cu, cv, D_CAM[0])), tuple(-FN), 10.0, ["camera"], "face_bracket",
                   kind="insert", insert="ruthex M2-0.4-4", color=C["horn"], inserted=f"camera_insert_{k}",
                   note="M2 x 10 through the camera board, a spacer and the bracket into an insert at its back")
for (cu, cv) in CAM_PINS:
    hw.reason("base_link/camera", tuple(face_pt(cu, cv, D_CAM[0])), "a locating pin of the face bracket goes through it")
FOOT_SCREWS = [(FOOT_X[0] + 5.0, fy) for fy in (10.0, -10.0)]
for k, (fx, fy) in enumerate(FOOT_SCREWS):      # the bracket's foot, from below through the bottom plate
    hw.place_insert(base, f"bracket_foot_insert_{k}", (fx, fy, Z_BOT[1]), (0, 0, 1), "ruthex M2-0.4-4", "face_bracket", C["horn"])
    hw.place_screw(base, f"bracket_foot_screw_{k}", (fx, fy, Z_BOT[0]), (0, 0, 1), 6.0, ["plate_bottom"], "face_bracket",
                   kind="insert", insert="ruthex M2-0.4-4", color=C["horn"], inserted=f"bracket_foot_insert_{k}",
                   note="M2 x 6 up through the bottom plate into the foot's insert")
for k, (sx, sy) in enumerate(SHELL_POSTS):      # the shell, from inside the body up through the top plate into its posts
    hw.place_insert(base, f"shell_insert_{k}", (sx, sy, ZT), (0, 0, 1), "ruthex M2-0.4-4", "shell_dome", C["horn"])
    hw.place_screw(base, f"shell_screw_{k}", (sx, sy, Z_TOP[0]), (0, 0, 1), 6.0, ["plate_top"], "shell_dome",
                   kind="insert", insert="ruthex M2-0.4-4", color=C["horn"], inserted=f"shell_insert_{k}",
                   note="M2 x 6 up through the top plate into the post's insert")
_plate_holes = {"plate_bottom": FOOT_SCREWS, "plate_top": SHELL_POSTS}
for it in base.items:                           # their clearance holes in the plates
    if it.name in _plate_holes:
        for (hx, hy) in _plate_holes[it.name]:
            it.solid = it.solid - cyl_z(-100, 100, hx, hy, 1.1)
        it.solid.color, it.solid.label = it.color, it.name
        it.mass_g = it.solid.volume * PLA * THIN


# Lumped masses (wiring, the screws counted by weight) stand in for things spread through the body: they may overlap.
for it in base.items:                           # the makers' own holes in the bought parts modelled from their STEP files
    if it.name in ("camera", "audio_amp", "buck_5v", "eye_module"):
        hw.maker_holes("base_link", it.name, it.solid)
OVERLAP_OK = {("wiring", "*"), ("fasteners", "*")} | hw.OVERLAPS
HOLE_REASONS = {
    "base_link/shell_face": [(tuple(face_pt(u, EYE_V)), "opening for an eye screen") for u in (EP, -EP)]
                            + [(tuple(face_pt(0, LENS_V)), "opening for the camera lens")]
                            + [(tuple(face_pt(u, MIC_V)), "microphone port") for u in (MIC_U, -MIC_U)],
    "base_link/shell_dome": [((SPK[0] + gx, SPK[1] + gy, SPK_Z), "speaker grille")
                             for gx, gy in [(0, 0)] + [(r * math.cos(a), r * math.sin(a)) for r, n in ((4.6, 6), (8.4, 12))
                                                        for a in np.linspace(0, 2 * math.pi, n + 1)[:-1]]],
    "base_link/shell_band": [(tuple(face_pt(0, LENS_V)), "the camera lens opening, where the face and band meet")],
    "base_link/eye_module": [(tuple(face_pt(u, EYE_V)), "locating hole: the bracket's pin goes through it") for u in (20.465, -20.465)],
}


# ============================================================== limbs (built for the left side, mirrored for the right)
def leg(prefix, hip_xy, limits):
    side = 1 if prefix[0] == "L" else -1
    x0, y0 = hip_xy
    hip = link(f"{prefix}_hip_link", "base_link", f"{prefix}_J0_joint", (x0, side * y0, JZ), (0, 0, 1), limits[0])
    thigh = link(f"{prefix}_thigh_link", hip.name, f"{prefix}_J1_joint", (XOFF, side * P["COXA_L"], -P["COXA_D"]),
                 (1, 0, 0), limits[1])
    calf = link(f"{prefix}_calf_link", thigh.name, f"{prefix}_J2_joint", (0.0, side * P["THIGH_L"], 0.0),
                (1, 0, 0), limits[2])
    return hip, thigh, calf


Z_PAD = (-G - W, -G)               # plate bolted under a body servo's horn


def block(lk, L, n1, n2, name, note):
    """Two servos back to back, shafts +x at y = 0 and y = L, inside one printed sleeve."""
    add_case(lk, n1, (0, 0, 0), (1, 0, 0), (0, 1, 0))
    add_case(lk, n2, (0, L, 0), (1, 0, 0), (0, -1, 0))
    holes = flange_holes(0, 1) + flange_holes(L, -1)
    lk.add(name, sleeve(-S_SH, L + S_SH, holes=holes), C["joint"], printable=True, notes=note)
    flange_screws(lk, name, n1, 0.0, 1)
    flange_screws(lk, name, n2, L, -1)


def build_leg_geometry(hip, thigh, calf):
    L_C, D_C, L_T, L_K, RB = P["COXA_L"], P["COXA_D"], P["THIGH_L"], P["CALF_L"], P["CALF_BAR"]
    # coxa: fan-shaped plate under the body servo's horn, then a yoke down to the two discs of the thigh's first
    # servo. The plate stops short of the hip-lift axis so the thigh can swing up past it.
    add_discs(hip, "J0", (0, 0, 0), (0, 0, -1), (1, 0, 0), idler=False)
    add_discs(hip, "J1", (XOFF, L_C, -D_C), (1, 0, 0))
    y_edge = L_C - SLV - 0.7
    xl, xr_ = XOFF + XB[0], XOFF + XA[1]
    plate = xy_plate(Z_PAD, [(0, 0, 9.5), (xl + 3.5, y_edge - 3.5, 3.5), (xr_ - 3.5, y_edge - 3.5, 3.5)])
    plate = disc_holes(plate, "z", (0, 0), Z_PAD)
    arms = None
    for xr in (XA, XB):
        xr = (XOFF + xr[0], XOFF + xr[1])
        a = yz_plate(xr, [(L_C, -D_C, POD), (y_edge - 3.0, -G - 3.4, 3.0), (y_edge - 12.0, -G - 3.4, 3.0)])
        horn_side = xr[0] > XOFF + XM
        a = disc_holes(a, "x", (L_C, -D_C), xr, HORN_PAIRED if horn_side else IDLER_N,
                       P["HUB_D"] if horn_side else P["IDL_HUB_D"])
        arms = a if arms is None else arms + a
    hip.add("coxa_bracket", plate + arms, C["joint"], printable=True,
            notes="PLA: bolts under the hip-yaw horn and reaches down to both discs of the hip-lift servo")
    disc_screws(hip, "coxa_bracket", "J0", (0, 0, 0), (0, 0, -1), which=("horn",))
    disc_screws(hip, "coxa_bracket", "J1", (XOFF, L_C, -D_C), (1, 0, 0))
    # thigh: the hip-lift and knee servos back to back in one sleeve
    block(thigh, L_T, "J1_servo", "J2_servo", "thigh_shell",
          "PLA sleeve around both thigh servos; they slide in and screw to its inner ribs by their flanges (4 x M2)")
    # calf: yoke over the knee servo's discs, cross bar, tapered blade, foot
    add_discs(calf, "J2", (0, 0, 0), (1, 0, 0))
    yb = RB + 4.5
    # the foot is a 3M Bumpon SJ5303 (11.2 mm dome) in a printed seat; its tip reaches where the old 10 mm ball's did
    foot_base = np.array([XM, L_K - 0.1, 0.0])
    shape = (yoke(0, 0, (yb, 0, 4.2)) + cyl_x(XB[0], XA[1], yb, 0, 4.5)
             + blade([(yb, 0, XA[1] - XB[0], 9.0, 4.45), (yb + 11, 2.2, 27, 13.4, 6.5), (yb + 27, 2.0, 16, 12.0, 5.8),
                      (L_K - 4.5, 0, 9.5, 8.6, 4.2), (foot_base[1] - 1.4, 0, 9.5, 8.6, 4.2)])
             + hw.bumpon_seat(foot_base, (0, 1, 0), "SJ5303"))
    hw.reason(f"{calf.name}/calf_blade", foot_base, "pocket the Bumpon foot is stuck into")
    calf.add("calf_blade", shape, C["shell"], density=PLA * BEAM, printable=True,
             notes="PLA, one piece: yoke over the knee discs, cross bar, tapered calf and the seat of the foot pad")
    disc_screws(calf, "calf_blade", "J2", (0, 0, 0), (1, 0, 0))
    pad, pad_g = hw.bumpon(foot_base, (0, 1, 0), "SJ5303")
    calf.add("foot", pad, C["foot"], mass=pad_g, geo="datasheet", msrc="estimate", bom="Bumpon SJ5303",
             notes="3M Bumpon SJ5303: 11.2 x 5.1 mm polyurethane dome, 75 Shore A, stuck into the seat's 0.6 mm pocket")


def arm(prefix, limits):
    side = 1 if prefix[0] == "L" else -1
    x0, y0 = P["LF"]
    sh = link(f"{prefix}_shoulder_link", "base_link", f"{prefix}_J0_joint", (x0, side * y0, JZ), (0, 0, 1), limits[0])
    ua = link(f"{prefix}_upper_arm_link", sh.name, f"{prefix}_J1_joint", (0.0, side * P["SH_OUT"], -P["SH_DROP"]),
              (0, 1, 0), limits[1])
    fa = link(f"{prefix}_forearm_link", ua.name, f"{prefix}_J2_joint", (XOFF, side * P["UPPER_L"], 0.0), (1, 0, 0),
              limits[2])
    pa = link(f"{prefix}_palm_link", fa.name, f"{prefix}_J3_joint", (0.0, side * P["FORE_L"], 0.0), (1, 0, 0),
              limits[3])
    fi = link(f"{prefix}_finger_link", pa.name, f"{prefix}_J4_joint", (0.0, side * P["J4_Y"], P["J4_Z"]), (1, 0, 0),
              limits[4])
    return sh, ua, fa, pa, fi


JAW = [(46.3, -0.8, X_IN[1] - X_IN[0], 10.4, 4.5), (58.0, -0.5, 21.0, 9.4, 4.4), (72.0, -1.0, 14.5, 7.6, 3.6),
       (84.0, -2.4, 8.5, 5.4, 2.6), (90.0, -3.4, 5.0, 3.6, 1.7)]              # fixed jaw sections in the palm frame
# the standing pose, needed early: the claw's pad goes where the jaw meets the floor in it
_tune = ROOT / "analysis" / "mini_home.json"
HOME0 = json.loads(_tune.read_text())["home"] if _tune.exists() else {}


SHOULDER_SCREWS = [(-3.2, 1), (14.8, -1)]          # (x, side) of the arm-roll servo's flange screws: opposite corners


def build_arm_geometry(sh, ua, fa, pa, fi):
    SO, SD_, UL, FL, RP = P["SH_OUT"], P["SH_DROP"], P["UPPER_L"], P["FORE_L"], P["PALM_BAR"]
    # shoulder: plate under the yaw horn; the arm-roll servo hangs below it in a sleeve, shaft pointing out along the arm
    add_discs(sh, "J0", (0, 0, 0), (0, 0, -1), (1, 0, 0), idler=False)
    add_case(sh, "J1_servo", (0, SO, -SD_), (0, 1, 0), (1, 0, 0), idler=True)
    xc = S_L / 2 - S_SH
    ring = (Pos(xc, -SD_) * RectangleRounded(S_L + 2 * (G + SW), 2 * SLV, 4.5)
            - Pos(xc, -SD_) * RectangleRounded(S_L + 2 * G, 2 * SAD0, 4.5 - SW))
    band = (Location(Plane(origin=(0, SO + X_IN[1], 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)))
            * extrude(ring, X_IN[1] - X_IN[0]))
    for side in (1, -1):
        rib = box(-S_SH - G, S_L - S_SH + G, SO + EAR_F[0], SO + EAR_F[1], -SD_ + side * (S_W / 2 + G), -SD_ + side * SAD0)
        for hx in [h for h, s in SHOULDER_SCREWS if s == side]:
            rib = rib - cyl_y(SO + EAR_F[0] - 1, SO + EAR_F[1] + 1, hx, -SD_ + side * 8.0, 1.1)
            rib = rib - box(hx - 1.1, hx + 1.1, SO + EAR_F[0] - 1, SO + EAR_F[1] + 1,
                            *sorted((-SD_ + side * 8.0, -SD_ + side * (S_W / 2 + G - 1))))
        band = band + rib
    neck = box(-4.0, 15.6, SO + X_IN[0] + 2, SO + X_IN[1] - 2, -SD_ + SLV - 0.3, Z_PAD[0] + 0.2)
    plate = disc_holes(xy_plate(Z_PAD, [(0, 0, 9.5), (-1.0, -13.0, 3.0), (13.0, -13.0, 3.0), (13.0, 4.0, 3.0)]),
                       "z", (0, 0), Z_PAD)
    # The yaw horn's four screws go in from below, before the arm-roll servo: a driver hole under each runs up
    # through the sleeve and the neck, and the screw's head sits on the plate at its top.
    access = None
    for ang in SCREW_ANGLES[HORN_ALONE]:
        u, v = 5 * math.cos(math.radians(ang)), 5 * math.sin(math.radians(ang))
        c = cyl_z(-SD_ - SLV - 1, Z_PAD[0], u, v, 2.2)
        # open the hole sideways into the servo's pocket, where it would leave a sliver of the sleeve's top wall
        c = c + box(min(u, -S_SH - G + 0.05) - 0.05, max(u, -S_SH - G + 0.05), v - 2.2, v + 2.2, -SD_ - SLV - 1, Z_PAD[0]) \
            if u < 0 else c
        access = c if access is None else access + c
        hw.reason(f"{sh.name}/shoulder_bracket", (u, v, Z_PAD[0]),
                  "driver hole to a shoulder-yaw horn screw: fit those four before the arm-roll servo")
    bracket = disc_holes(plate + neck + band - access, "z", (0, 0), Z_PAD)   # re-cut: the neck had filled the keyhole's floor
    sh.add("shoulder_bracket", bracket, C["joint"], printable=True,
           notes="PLA: bolts under the shoulder-yaw horn and carries the arm-roll servo in a sleeve")
    disc_screws(sh, "shoulder_bracket", "J0", (0, 0, 0), (0, 0, -1), which=("horn",))
    for hx, side in SHOULDER_SCREWS:
        hw.place_screw(sh, f"J1_servo_flange_screw_{hx:.0f}_{'u' if side > 0 else 'd'}",
                       (hx, SO + EAR_F[1], -SD_ + side * 8.0), (0, -1, 0), 5.0, ["shoulder_bracket"], "J1_servo",
                       min_engagement=1.9, color=C["horn"], note="M2 x 5 into the flange's tapped hole")
    # upper arm: flange on the roll horn, yoke out to the elbow discs
    add_discs(ua, "J1", (0, 0, 0), (0, 1, 0), (1, 0, 0), idler=False)
    add_discs(ua, "J2", (XOFF, UL, 0), (1, 0, 0))
    xl, xr_ = XOFF + XB[0], XOFF + XA[1]
    flange = (cyl_y(G, G + W, xl + 6.5, 0, 6.5) + cyl_y(G, G + W, xr_ - 6.5, 0, 6.5)
              + box(xl + 6.5, xr_ - 6.5, G, G + W, -6.5, 6.5))
    flange = disc_holes(flange, "y", (0, 0), (G, G + W))
    ua.add("upper_arm_bracket", flange + yoke(UL, 0, (G + 3.0, 0, 5.5), x_face=XOFF), C["joint"], printable=True,
           notes="PLA: flange on the roll horn, yoke over the elbow servo's discs")
    disc_screws(ua, "upper_arm_bracket", "J1", (0, 0, 0), (0, 1, 0), which=("horn",))
    disc_screws(ua, "upper_arm_bracket", "J2", (XOFF, UL, 0), (1, 0, 0))
    # forearm: elbow and wrist servos back to back in one sleeve
    block(fa, FL, "J2_servo", "J3_servo", "forearm_shell",
          "PLA sleeve around the elbow and wrist servos; they screw to its inner ribs by their flanges (4 x M2)")
    # palm: yoke over the wrist discs, cross bar, the claw servo in its sleeve, curved fixed jaw
    add_discs(pa, "J3", (0, 0, 0), (1, 0, 0))
    jy, jz = P["J4_Y"], P["J4_Z"]
    add_case(pa, "J4_servo", (0, jy, jz), (1, 0, 0), (0, 1, 0))
    yb, zb = RP + 2.6, jz + SLV - 2.8
    bar = cyl_x(XB[0], XA[1], yb, zb, 2.6) & box(-100, 100, -100, yb + 1.0, -100, 100)
    neck = box(*X_IN, yb - 1.0, jy - S_SH - G - SW + 0.5, jz + SLV - 5.4, jz + SLV)
    slv = sleeve(jy - S_SH, jy + S_L - S_SH, zc=jz, holes=flange_holes(jy, 1))
    ribs = None
    for y in (62.0, 68.0, 74.0, 80.0):                              # grip ribs under the fixed jaw
        lo = next(i for i in range(len(JAW) - 1) if JAW[i][0] <= y <= JAW[i + 1][0])
        f = (y - JAW[lo][0]) / (JAW[lo + 1][0] - JAW[lo][0])
        zc, w, h = (JAW[lo][k] + f * (JAW[lo + 1][k] - JAW[lo][k]) for k in (1, 2, 3))
        r = cyl_x(XM - w / 2 + 2.0, XM + w / 2 - 2.0, y, zc - h / 2 - 0.2, 1.0)
        ribs = r if ribs is None else ribs + r
    ribs = ribs + box(XM - 3.0, XM + 3.0, 60.5, 81.5, -5.7, -4.7)       # one strip carries the four ribs
    jaw = blade(JAW)
    # Where the jaw meets the floor standing: its furthest point straight down, in the palm's frame at the home pose.
    # A 3M Bumpon SJ5302 goes there in a printed seat.
    R = np.eye(3)
    for lk in (sh, ua, fa, pa):
        R = R @ trimesh.transformations.rotation_matrix(HOME0.get(lk.joint, 0.0), lk.axis)[:3, :3]
    down = R.T @ np.array([0.0, 0.0, -1.0])
    vs = np.array([[v.X, v.Y, v.Z] for v in jaw.vertices()] + [[v.X, v.Y, v.Z] for v in jaw.tessellate(0.2, 0.3)[0]])
    lowest = vs[np.argmax(vs @ down)]
    PAD_BASE = lowest - down * 0.6
    PAD_AXIS = down
    hw.reason(f"{pa.name}/palm_shell", PAD_BASE, "pocket the claw's Bumpon pad is stuck into")
    pad_room = hw.cylinder_along(PAD_BASE, PAD_AXIS, hw.BUMPON["SJ5302"][0] / 2 + 0.15, 6.0)   # the curved jaw kept rising into the dome
    pa.add("palm_shell", yoke(0, 0, (yb - 0.6, zb, 2.6)) + bar + neck + slv + jaw + ribs
           + hw.bumpon_seat(PAD_BASE, PAD_AXIS, "SJ5302") - pad_room, C["shell"], density=PLA * 0.8, printable=True,
           notes="PLA, one piece: wrist yoke, sleeve around the claw servo, curved fixed jaw with grip ribs and pad seat")
    disc_screws(pa, "palm_shell", "J3", (0, 0, 0), (1, 0, 0))
    flange_screws(pa, "palm_shell", "J4_servo", jy, 1, zc=jz)
    claw_pad, claw_g = hw.bumpon(PAD_BASE, PAD_AXIS, "SJ5302")
    pa.add("claw_pad", claw_pad, C["foot"], mass=claw_g, geo="datasheet", msrc="estimate", bom="Bumpon SJ5302",
           notes="3M Bumpon SJ5302: 7.9 x 2.2 mm polyurethane dome under the jaw; the claw stands on it as a front foot")
    # finger: yoke over the claw servo's discs, bridge behind the servo, curved moving jaw
    add_discs(fi, "J4", (0, 0, 0), (1, 0, 0))
    yB, zB = 24.0, -3.5
    # The jaw is drawn this far open, so that closed (0 rad) leaves about 0.6 mm between the jaw tips and the pad
    # instead of overlapping them. The yoke is not turned, so its screws stay on the horn's holes.
    open_ = -0.05
    ca, sa = math.cos(open_), math.sin(open_)
    yT, zT = yB * ca - zB * sa, yB * sa + zB * ca
    shape = (yoke(0, 0, (yT, zT, 2.7))
             + Rot(math.degrees(open_), 0, 0) * (cyl_x(XB[0], XA[1], yB, zB, 3.0)
             + blade([(yB, zB, XA[1] - XB[0], 6.0, 2.9), (33.0, -4.2, 23.0, 7.4, 3.5), (46.0, -3.6, 14.0, 6.6, 3.2),
                      (57.0, -2.3, 8.5, 4.8, 2.3), (P["FINGER_L"], -1.2, 5.0, 3.4, 1.6)])))
    fi.add("finger_jaw", shape, C["shell"], density=PLA * 0.8, printable=True, notes="PLA moving jaw, one piece")
    disc_screws(fi, "finger_jaw", "J4", (0, 0, 0), (1, 0, 0))


# joint ranges (rad)
JLIM = {
    "LF_J0_joint": (-2.75, 0.7), "LF_J1_joint": (-4.75, 1.4), "LF_J2_joint": (-2.2, 1.65), "LF_J3_joint": (-2.1, 1.65),
    "LF_J4_joint": (-1.6, 0.1), "RF_J0_joint": (-0.7, 2.75), "RF_J1_joint": (-4.75, 1.4), "RF_J2_joint": (-1.65, 2.2),
    "RF_J3_joint": (-1.65, 2.1), "RF_J4_joint": (-0.1, 1.6),
    "LM_J0_joint": (-0.75, 1.0), "LM_J1_joint": (-2.4, 1.5), "LM_J2_joint": (-2.4, 1.8),
    "RM_J0_joint": (-1.0, 0.75), "RM_J1_joint": (-1.5, 2.4), "RM_J2_joint": (-1.8, 2.4),
    "LR_J0_joint": (-0.6, 2.75), "LR_J1_joint": (-2.4, 1.6), "LR_J2_joint": (-2.4, 1.8),
    "RR_J0_joint": (-2.75, 0.6), "RR_J1_joint": (-1.6, 2.4), "RR_J2_joint": (-1.8, 2.4),
}

for pre in ("LM", "LR"):
    build_leg_geometry(*leg(pre, P[pre], [JLIM[f"{pre}_J{i}_joint"] for i in range(3)]))
build_arm_geometry(*arm("LF", [JLIM[f"LF_J{i}_joint"] for i in range(5)]))

# right side = mirror of the left (geometry about the XZ plane; joint origins y -> -y; limits mirrored)
for lname in [n for n in list(links) if n.startswith("L") and n[1] in "MRF"]:
    L = links[lname]
    rname = "R" + lname[1:]
    parent = L.parent if L.parent == "base_link" else "R" + L.parent[1:]
    ox, oy, oz = L.origin
    R = link(rname, parent, "R" + L.joint[1:], (ox, -oy, oz), L.axis, JLIM["R" + L.joint[1:]])
    for it in L.items:
        R.add(it.name, mirror(it.solid, about=Plane.XZ), it.color, mass=it.mass_g, geo=it.geo, msrc=it.msrc,
              printable=it.printable, bom=it.bom, notes=it.notes, group=it.group)

T_build = time.time()
order = ["base_link"] + [n for n in links if n != "base_link"]


# ============================================================== kinematics + mass properties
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
    """Vertices and triangles of a solid (OpenCascade's mesher, read out by its STL writer: build123d's tessellate()
    took 12 minutes a build in its Python loop); a face OpenCascade cannot mesh is skipped, not fatal."""
    from checks.common import fast_triangles

    return fast_triangles(solid, tol, ang)

_mesh = {}


def mesh_of(lname):
    if lname not in _mesh:
        ms = []
        for it in links[lname].items:
            vs, tris = tess(it.solid, 0.1, 0.4)
            ms.append(trimesh.Trimesh(np.array(vs), np.array(tris), process=False))
        _mesh[lname] = trimesh.util.concatenate(ms)
    return _mesh[lname]


def link_props(lk):
    M, mc, items = 0.0, np.zeros(3), []
    for it in lk.items:
        m = it.mass_g / 1000
        cm = it.solid.center(CenterOf.MASS)
        c = np.array([cm.X, cm.Y, cm.Z]) / 1000
        vol = it.solid.volume * 1e-9
        I = np.array(it.solid.matrix_of_inertia) * 1e-15 * (m / vol) if vol > 0 else np.zeros((3, 3))
        items.append((m, c, I)); M += m; mc += m * c
    com = mc / M
    It = np.zeros((3, 3))
    for m, c, I in items:
        d = c - com
        It += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M, com, It


props = {n: link_props(links[n]) for n in order}
total_g = sum(p[0] for p in props.values()) * 1000

# the starting pose (rad); overrides come from analysis/mini_stance.py
HOME = {
    "LF_J0_joint": -0.5507, "LF_J1_joint": -1.0658, "LF_J2_joint": -0.4408, "LF_J3_joint": -1.374, "LF_J4_joint": 0.0,
    "RF_J0_joint": 0.5524, "RF_J1_joint": -1.066, "RF_J2_joint": 0.4414, "RF_J3_joint": 1.4173, "RF_J4_joint": 0.0,
    "LM_J0_joint": 0.0012, "LM_J1_joint": 0.5356, "LM_J2_joint": -1.8271,
    "RM_J0_joint": -0.0012, "RM_J1_joint": -0.5376, "RM_J2_joint": 1.8313,
    "LR_J0_joint": 0.6313, "LR_J1_joint": 0.5534, "LR_J2_joint": -1.8648,
    "RR_J0_joint": -0.6326, "RR_J1_joint": -0.5548, "RR_J2_joint": 1.8678,
}
tune_file = ROOT / "analysis" / "mini_home.json"
if tune_file.exists() and not os.environ.get("START_HOME"):
    HOME.update(json.loads(tune_file.read_text())["home"])
for lk in links.values():
    if lk.joint in HOME:
        HOME[lk.joint] = float(np.clip(HOME[lk.joint], lk.limit[0], lk.limit[1]))


def main():
    """Range checks, MJCF, the MuJoCo stance test and every export. Importing this file only builds the parts."""
    # ============================================================== checks: every pair of links, at HOME and across each joint's range
    # Parts that meet at a joint are drawn 0.2 mm apart, so neighbouring links are checked like any other pair.
    _mgr = trimesh.collision.CollisionManager()
    for n in order:
        _mgr.add_object(n, mesh_of(n))


    def collisions(qmap):
        Tw = world_transforms(qmap)
        for n in order:
            _mgr.set_transform(n, Tw[n])
        _, names = _mgr.in_collision_internal(return_names=True)
        return sorted(tuple(sorted(p)) for p in names)


    issues, notes = [], []
    for n in order:                                             # every printed part must be one solid, or it cannot be printed as drawn
        for it in links[n].items:
            if it.printable and n[0] != "R" and len(it.solid.solids()) != 1:
                issues.append(f"{n}/{it.name} is {len(it.solid.solids())} separate solids")
    home_hits = collisions(HOME)
    for a_, b_ in home_hits:
        issues.append(f"At HOME: {a_} touches {b_}")

    # safe range per joint: walk away from HOME (others held at HOME) until a new contact appears
    safe, first_hit = {}, {}
    STEP = 0.05
    for lk in links.values():
        if not lk.joint:
            continue
        lo, hi = lk.limit
        h = HOME[lk.joint]
        bounds = []
        for direction, end in ((-1, lo), (1, hi)):
            q, last_ok = h, h
            while (q - end) * direction < 0:
                q = min(q + STEP, end) if direction > 0 else max(q - STEP, end)
                qm = dict(HOME); qm[lk.joint] = q
                new = [p for p in collisions(qm) if p not in home_hits]
                if new:
                    first_hit[(lk.joint, direction)] = (round(q, 2), new[0])
                    break
                last_ok = q
            bounds.append(last_ok)
        safe[lk.joint] = (round(bounds[0], 2), round(bounds[1], 2))
    jlimit = {lk.joint: lk.limit for lk in links.values() if lk.joint}

    # bracket-level range: sweep each joint over its whole design range and test only the two links it connects.
    # This is the range the printed parts themselves allow, whatever the other limbs are doing.
    bracket = {}
    for lk in links.values():
        if not lk.joint:
            continue
        pair = trimesh.collision.CollisionManager()
        pair.add_object("p", mesh_of(lk.parent))
        pair.add_object("c", mesh_of(lk.name))
        lo, hi = lk.limit
        qs = np.append(np.arange(lo, hi, 0.05), hi)
        free = []
        for q in qs:
            pair.set_transform("c", joint_T(lk, q))
            free.append(not pair.in_collision_internal())
        i0 = int(np.argmin(np.abs(qs - HOME[lk.joint])))
        a = b = i0
        while free[i0] and a > 0 and free[a - 1]:
            a -= 1
        while free[i0] and b < len(qs) - 1 and free[b + 1]:
            b += 1
        bracket[lk.joint] = (round(float(qs[a]), 2), round(float(qs[b]), 2)) if free[i0] else (round(HOME[lk.joint], 2),) * 2
    bshare = {j: (r[1] - r[0]) / (jlimit[j][1] - jlimit[j][0]) for j, r in bracket.items()}
    bfull = [j for j in bracket if bshare[j] > 0.999]
    share = {j: (r[1] - r[0]) / (jlimit[j][1] - jlimit[j][0]) for j, r in safe.items()}
    full = [j for j in safe if share[j] > 0.999]
    narrow = {j: r for j, r in safe.items() if share[j] < 0.6}
    notes.append(f"{len(bfull)} of {len(bracket)} joints: the two parts at the joint clear each other over the whole design range")
    for j in bracket:
        if j not in bfull:
            notes.append(f"{j}: parts at the joint allow {bracket[j][0]} to {bracket[j][1]} rad of the design's {jlimit[j][0]} to {jlimit[j][1]}")
    notes.append(f"{len(full)} of {len(safe)} joints reach their whole design range from the standing pose; "
                 f"{len(safe) - len(narrow)} keep at least 60 %; {len(narrow)} keep less")
    for (j, d), (q, pair) in sorted(first_hit.items()):
        notes.append(f"{j} {'below' if d < 0 else 'above'} HOME: first contact at {q} rad ({pair[0]} / {pair[1]})")

    # ground clearance at HOME
    Tw = world_transforms(HOME)


    def low_point(n):
        v = mesh_of(n).vertices
        w = (Tw[n] @ np.c_[v, np.ones(len(v))].T).T
        i = int(w[:, 2].argmin())
        return float(w[i, 2]), v[i]


    low = {n: low_point(n)[0] for n in order}
    foot_z = min(low[n] for n in order if n.endswith("calf_link"))
    palm_z = min(low[n] for n in order if n.endswith(("palm_link", "finger_link")))
    arm_z = min(low[n] for n in order if n.endswith(("shoulder_link", "upper_arm_link", "forearm_link")))
    body_z = low["base_link"]
    T_check = time.time()

    # ============================================================== MJCF (STS3032 actuators)


    def mjcf_body(n, indent):
        lk = links[n]
        m, com, I = props[n]
        pad = " " * indent
        s = ""
        if n != "base_link":
            o = np.array(lk.origin) / 1000
            lo, hi = safe.get(lk.joint, lk.limit)
            s += (f'{pad}<body name="{n}" pos="{o[0]:.5f} {o[1]:.5f} {o[2]:.5f}">\n'
                  f'{pad}  <joint name="{lk.joint}" axis="{lk.axis[0]:g} {lk.axis[1]:g} {lk.axis[2]:g}" range="{lo:.3f} {hi:.3f}" class="sts3032"/>\n')
            inner = indent + 2
        else:
            inner = indent
        p2 = " " * inner
        s += (f'{p2}<inertial pos="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" mass="{m:.4f}" '
              f'fullinertia="{I[0,0]:.3e} {I[1,1]:.3e} {I[2,2]:.3e} {I[0,1]:.3e} {I[0,2]:.3e} {I[1,2]:.3e}"/>\n')
        for piece in mesh_names[n]:
            s += f'{p2}<geom type="mesh" mesh="{piece}" class="visual"/>\n'
        for it in lk.items:                                     # feet: the Bumpon pads, colliding as themselves
            if it.bom.startswith("Bumpon"):
                gname = f"{n[:2]}_foot" if it.name == "foot" else f"{n[:2]}_claw_pad"
                s += f'{p2}<geom name="{gname}" type="mesh" mesh="{n}__{it.name}" class="foot"/>\n'
        if n == "base_link":
            s += f'{p2}<geom type="mesh" mesh="{n}__hull" class="collision"/>\n'   # the body collides as its convex hull
            s += f'{p2}<site name="imu" pos="0 0.025 {(ZT + 2) / 1000:.4f}"/>\n'
        for c in [k for k in order if links[k].parent == n]:
            s += mjcf_body(c, inner)
        if n != "base_link":
            s += f"{pad}</body>\n"
        return s


    MAX_FACES = 190_000                 # MuJoCo reads at most 200 000 faces from one mesh file

    def fine_meshes_of(lname):
        """The link's solids, meshed finely enough that the MJCF is the CAD, in pieces MuJoCo can read. OpenCascade does
        not keep to a 0.02 mm tolerance on the shell's offset surfaces (measured 0.39 mm off); at 0.01 mm it does."""
        pieces, cur, nf = [], [], 0
        for it in links[lname].items:
            # printed parts at 0.01 mm (OpenCascade keeps the shell's offset surfaces to tolerance only that fine);
            # bought parts at 0.05 mm, inside the 0.15 mm the MJCF check allows, and a fraction of the size
            vs, tris = tess(it.solid, 0.01, 0.05) if it.printable else tess(it.solid, 0.05, 0.3)
            m = trimesh.Trimesh(np.array(vs), np.array(tris), process=False)
            # a maker's detailed board model can be more than one MuJoCo mesh holds: it goes in as several
            chunks = [m] if len(m.faces) <= MAX_FACES else [
                trimesh.Trimesh(m.vertices, m.faces[k:k + MAX_FACES], process=False).copy()
                for k in range(0, len(m.faces), MAX_FACES)]
            for c in chunks:
                c.remove_unreferenced_vertices()
                if cur and nf + len(c.faces) > MAX_FACES:
                    pieces.append(trimesh.util.concatenate(cur))
                    cur, nf = [], 0
                cur.append(c)
                nf += len(c.faces)
        return pieces + [trimesh.util.concatenate(cur)]

    for old in (OUT / "mesh").glob("*.stl"):
        old.unlink()
    mesh_names = {}
    for n in order:
        pieces = fine_meshes_of(n)
        mesh_names[n] = [n] + [f"{n}_{k}" for k in range(1, len(pieces))]
        for name, m in zip(mesh_names[n], pieces):
            m.export(OUT / "mesh" / f"{name}.stl")
        if n == "base_link":
            trimesh.util.concatenate(pieces).convex_hull.export(OUT / "mesh" / f"{n}__hull.stl")
    pads = []                                                   # each Bumpon foot, as its own mesh for the collider
    for n in order:
        for it in links[n].items:
            if it.bom.startswith("Bumpon"):
                vs, tris = tess(it.solid, 0.01, 0.05)
                trimesh.Trimesh(np.array(vs), np.array(tris)).export(OUT / "mesh" / f"{n}__{it.name}.stl")
                pads.append(f"{n}__{it.name}")
    every = [m for n in order for m in mesh_names[n]] + ["base_link__hull"] + pads
    assets = "\n".join(f'    <mesh name="{n}" file="../mesh/{n}.stl" scale="0.001 0.001 0.001"/>' for n in every)
    acts = "\n".join(f'    <position name="{links[n].joint}" joint="{links[n].joint}" class="sts3032"/>'
                     for n in order[1:])
    start_z = (-min(foot_z, palm_z, arm_z) + 1.0) / 1000
    mjcf = f"""<mujoco model="crab_mini">
      <!-- Generated by cad/crab_mini.py. Actuators are STS3032-C036 at 6 V.
           Servo gains, damping and armature are assumed values, not measured ones. -->
      <compiler angle="radian" meshdir="."/>
      <option timestep="0.002" integrator="implicitfast"/>
      <default>
        <default class="sts3032">
          <joint damping="0.01" armature="0.0008" frictionloss="0.004"/>
          <position kp="4" kv="0.04" forcerange="-{STALL_NM:.3f} {STALL_NM:.3f}" inheritrange="1"/>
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
    (OUT / "mjcf" / "crab_bot.xml").write_text(mjcf)

    # ============================================================== stance test in MuJoCo: hold HOME, measure torques
    stance = {}
    try:
        import mujoco
        mdl = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "crab_bot.xml"))
        dat = mujoco.MjData(mdl)
        for j, q in HOME.items():
            jid = mujoco.mj_name2id(mdl, mujoco.mjtObj.mjOBJ_JOINT, j)
            dat.qpos[mdl.jnt_qposadr[jid]] = q
            dat.ctrl[mujoco.mj_name2id(mdl, mujoco.mjtObj.mjOBJ_ACTUATOR, j)] = q
        for _ in range(2500):
            mujoco.mj_step(mdl, dat)
        torques = {mdl.actuator(i).name: float(dat.actuator_force[i]) for i in range(mdl.nu)}
        contacts = sorted({mdl.geom(g).name for i in range(dat.ncon) for g in (dat.contact[i].geom1, dat.contact[i].geom2)})
        stance = {"base_height_mm": round(float(dat.qpos[2]) * 1000, 1),
                  "tilt_deg": round(float(np.degrees(np.arccos(np.clip(1 - 2 * (dat.qpos[4] ** 2 + dat.qpos[5] ** 2), -1, 1)))), 1),
                  "max_torque_nm": round(max(abs(v) for v in torques.values()), 3),
                  "worst_joint": max(torques, key=lambda k: abs(torques[k])),
                  "torques": {k: round(v, 3) for k, v in torques.items()},
                  "contacts": [c for c in contacts if c and c != "floor"],
                  "total_mass_kg": round(float(sum(mdl.body_mass)), 3)}
    except Exception as e:                                       # keep the CAD outputs even if the sim fails
        stance = {"error": repr(e)}

    # ============================================================== exports
    def link_compound(n):
        return Compound(children=[it.solid for it in links[n].items], label=n)


    for n in order:
        export_gltf(link_compound(n), str(OUT / "glb" / f"{n}.glb"), binary=True, linear_deflection=0.08,
                    angular_deflection=0.15 if n == "base_link" else 0.3)
    Tw_home = world_transforms(HOME)


    def to_loc(T):
        return frame_loc(T[:3, 3], T[:3, 0], T[:3, 2])


    assembly = Compound(children=[to_loc(Tw_home[n]) * link_compound(n) for n in order], label="crab_mini")
    export_step(assembly, str(OUT / "step" / "crab_mini_home.step"))
    for old in (OUT / "stl").glob("*.stl"):
        old.unlink()
    seen = set()
    for n in order:
        for it in links[n].items:
            if it.printable and n[0] != "R":                     # right side = mirror of the left
                key = f"{n}__{it.name}" if n == "base_link" else f"{n[3:] if n[0] == 'L' else n}__{it.name}"
                if key in seen:
                    continue
                seen.add(key)
                export_stl(it.solid, str(OUT / "stl" / f"{key}.stl"), tolerance=0.02, angular_tolerance=0.1)

    ext = np.array([[f(c) for c in range(3)] for f in (
        lambda c: min((Tw[n] @ np.c_[mesh_of(n).vertices, np.ones(len(mesh_of(n).vertices))].T)[c].min() for n in order),
        lambda c: max((Tw[n] @ np.c_[mesh_of(n).vertices, np.ones(len(mesh_of(n).vertices))].T)[c].max() for n in order))])
    tree = {"links": [{"name": n, "parent": links[n].parent, "joint": links[n].joint,
                       "origin": [v / 1000 for v in links[n].origin], "axis": list(links[n].axis),
                       "limit": list(links[n].limit), "mass_g": round(props[n][0] * 1000, 1)} for n in order],
            "home": HOME,
            "items": [{"link": n, "name": it.name, "mass_g": round(it.mass_g, 1), "geo": it.geo, "msrc": it.msrc,
                       "printable": it.printable, "bom": it.bom, "notes": it.notes} for n in order for it in links[n].items]}
    summary = {
        "variant": "mini", "total_g": round(total_g),
        "servos": sum(1 for n in order for it in links[n].items if it.bom == "servo"), "servos_small": 0,
        "printed_g": round(sum(it.mass_g for n in order for it in links[n].items if it.printable)),
        "mass_by_source_g": {}, "ground_clearance_body_mm": round(body_z - min(foot_z, palm_z), 1),
        "size_mm": {"length": round(ext[1, 0] - ext[0, 0]), "width": round(ext[1, 1] - ext[0, 1]),
                    "height": round(ext[1, 2] - ext[0, 2]),
                    "body": [round(XS1 - XS0), round(2 * HY), round(ZS1 - ZS0)],
                    "plate": [round(X1 - X0), round(2 * YH)],
                    "leg_reach": round(P["COXA_L"] + P["THIGH_L"] + P["CALF_L"])},
        "low_points_mm": {"feet": round(foot_z, 1), "claws": round(palm_z, 1), "arms": round(arm_z, 1), "body": round(body_z, 1)},
        "stance": stance, "issues": issues, "notes": notes,
        "safe_range": {j: {"safe": safe[j], "design": jlimit[j], "home": round(HOME[j], 3), "share": round(share[j], 2),
                           "bracket": bracket[j], "bracket_share": round(bshare[j], 2)} for j in safe},
        "range_share": {"full": len(full), "at_least_60": len(safe) - len(narrow), "joints": len(safe),
                        "mean": round(float(np.mean(list(share.values()))), 2), "bracket_full": len(bfull),
                        "bracket_mean": round(float(np.mean(list(bshare.values()))), 2)},
        "servo": {"stall_nm": round(STALL_NM, 3), "rated_nm": round(RATED_NM, 3), "noload_rad_s": round(NOLOAD_RAD_S, 2)},
        "params": {k: v for k, v in P.items() if isinstance(v, (int, float))},
        "timing_s": {"build": round(T_build - T0), "checks": round(T_check - T_build), "total": round(time.time() - T0)},
    }
    for n in order:
        for it in links[n].items:
            summary["mass_by_source_g"][it.msrc] = round(summary["mass_by_source_g"].get(it.msrc, 0) + it.mass_g)
    (OUT / "tree.json").write_text(json.dumps(tree, indent=1))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("stance", "safe_range", "params")}, indent=2))
    print("range share:", {j.replace("_joint", ""): f"{safe[j][0]}..{safe[j][1]} ({share[j]:.0%})" for j in safe})
    print("bracket range:", {j.replace("_joint", ""): f"{bracket[j][0]}..{bracket[j][1]} ({bshare[j]:.0%})" for j in bracket})
    print(json.dumps({k: v for k, v in stance.items() if k != "torques"}, indent=2))
    print({k.replace("_joint", ""): v for k, v in stance.get("torques", {}).items()})



if __name__ == "__main__":
    main()
