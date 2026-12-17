"""Crab bot: a 22-joint crab robot from off-the-shelf parts.

Four legs x 3 joints and two claw arms x 5, built around
parts you can buy: Feetech STS3215 bus servos, an RK3576 single-board computer, a 3S Li-ion pack and a
3D-printed body. Every link is built in its own joint frame, so one tree drives the STEP, the per-link
meshes for the web viewer, the MuJoCo model and the checks.

Frame: x forward, y left, z up, origin at the body centre. Units: mm, g.
Run: python cad/crab_bot.py   -> out/ (STEP, STL, GLB per link, MJCF, report.md, tree.json)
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
from build123d import (Box, CenterOf, Color, Compound, Cylinder, Location, Plane, Pos, Rot, Sphere, export_gltf,
                       export_step, export_stl, import_brep, mirror, scale)

T0 = time.time()
ROOT = Path(__file__).resolve().parent.parent
VARIANT = os.environ.get("VARIANT", "lite")          # lite: 16 x STS3215 + 2 x SCS0009, 3-joint claw arms, 3S1P
LITE = VARIANT == "lite"
OUT = ROOT / ("out_lite" if LITE else "out")
for sub in ("step", "stl", "glb", "mjcf", "mesh"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# ============================================================== parameters
P = dict(
    # STS3215 envelope (datasheet-level until the vendor STEP is in vendor/cache/sts3215.brep)
    S_L=45.2, S_W=24.7, S_H=35.0, S_SHAFT=12.0,   # shaft centre this far from the front end
    S_MASS=55.0,
    HORN_D=20.0, HORN_T=3.0,
    WALL=3.0,                      # printed bracket wall
    # layout (positions in base_link, mm)
    J0_Z=-20.0,                    # horn face of the six body servos
    LM=(-7.3, 66.5), LR=(-65.3, 55.5), LF=(50.7, 61.0),
    COXA_L=56.0, COXA_D=25.0,      # J0 -> J1: out, down
    THIGH_L=60.0,                  # J1 -> J2 (the STS3215 needs room)
    CALF_L=121.0,                  # J2 -> foot tip
    SH_DROP=31.2, SH_OUT=6.4,      # arm J0 -> J1
    UPPER_L=48.0, FORE_L=50.0,     # arm J1 -> J2 -> J3
    J4_Y=37.3, J4_Z=-11.5,         # gripper axis in the palm frame
    PALM_L=141.0, FINGER_L=106.0,  # jaw lengths
    PLATE_T=3.0,
    SHELL_RX=112.0, SHELL_RY=96.0, SHELL_RZ=52.0, SHELL_T=1.6,
    ARM_SH=32.0, ARM_L=95.0,       # lite arm: J0 -> lift axis (out), lift axis -> gripper axis
    CLAW_PRELOAD=float(os.environ.get("CLAW_PRELOAD", 12.0)),  # mm the claw pads are set below the feet at HOME (tuned)
)
if LITE:
    P.update(PLATE_T=2.0, SHELL_T=1.2)
S_L, S_W, S_H, S_SH = P["S_L"], P["S_W"], P["S_H"], P["S_SHAFT"]
HT = P["HORN_T"]
W = P["WALL"]
# STS3215 12 V (C018) on 3S: 30 kg.cm stall (10 kg.cm rated), 0.222 s / 60 deg. The 7.4 V version on 2S was tried
# for the lite build and rejected: standing loaded the middle thighs to ~100% of its continuous rating.
STALL_NM, NOLOAD_RAD_S = 30 * 0.0980665, (60 / 0.222) * math.pi / 180
RATED_NM = 10 * 0.0980665

PETG = 1.27e-3
INFILL = 0.55                      # effective density factor for brackets (4 walls + 30% gyroid)
C = {
    "servo": Color(0.10, 0.10, 0.11), "horn": Color(0.75, 0.76, 0.78), "bracket": Color(0.93, 0.36, 0.22),
    "bracket2": Color(0.97, 0.55, 0.30), "plate": Color(0.20, 0.21, 0.23), "shell": Color(0.95, 0.45, 0.25),
    "pcb": Color(0.10, 0.48, 0.26), "cell": Color(0.22, 0.38, 0.82), "foot": Color(0.12, 0.12, 0.12),
    "glass": Color(0.05, 0.06, 0.08), "eye": Color(0.98, 0.98, 0.98), "misc": Color(0.85, 0.30, 0.25),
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


_servo_shape = None


def servo_shape():
    """STS3215 in its own frame: shaft axis +z through the origin, output face at z=0, body below, extends -x."""
    global _servo_shape
    if _servo_shape is None:
        vend = ROOT / "vendor" / "cache" / "sts3215.brep"
        if vend.exists():
            _servo_shape = import_brep(str(vend))
        else:
            body = box(-(S_L - S_SH), S_SH, -S_W / 2, S_W / 2, -S_H, 0)
            boss = Pos(0, 0, -S_H - 1.0) * Cylinder(4.0, 2.0)          # rear idler boss
            spline = Pos(0, 0, 1.0) * Cylinder(3.0, 2.0)
            _servo_shape = body + boss + spline
    return _servo_shape


def place_servo(face_point, out_dir, long_dir):
    """Servo whose output face is HT behind face_point (the joint plane), shaft along out_dir,
    body extending mostly along long_dir from the shaft."""
    out_dir, long_dir = unit(out_dir), unit(long_dir)
    origin = np.asarray(face_point, float) - out_dir * HT
    return frame_loc(origin, -long_dir, out_dir) * servo_shape()


def horn(face_point, out_dir):
    out_dir = unit(out_dir)
    return Location(Plane(origin=tuple(np.asarray(face_point, float) - out_dir * HT / 2),
                          z_dir=tuple(map(float, out_dir)))) * Cylinder(P["HORN_D"] / 2, HT)


@dataclass
class Item:
    name: str
    solid: object
    color: Color
    mass_g: float
    geo: str = "design"            # design | datasheet | vendor STEP | placeholder
    msrc: str = "CAD volume"       # CAD volume | datasheet | estimate
    printable: bool = False
    bom: str = ""                  # BOM key for bought parts
    notes: str = ""


@dataclass
class Link:
    name: str
    parent: str | None
    joint: str | None = None
    origin: tuple = (0, 0, 0)      # joint origin in the parent link frame (mm)
    axis: tuple = (0, 0, 1)
    limit: tuple = (0.0, 0.0)      # rad (JLIM)
    items: list = field(default_factory=list)

    def add(self, name, solid, color, *, mass=None, density=PETG * INFILL, geo="design", msrc=None,
            printable=False, bom="", notes=""):
        if mass is None:
            mass = solid.volume * density
            msrc = msrc or "CAD volume"
        solid.color = color
        solid.label = name
        self.items.append(Item(name, solid, color, float(mass), geo, msrc or "datasheet", printable, bom, notes))


links: dict[str, Link] = {}


def link(name, parent=None, joint=None, origin=(0, 0, 0), axis=(0, 0, 1), limit=(0, 0)):
    links[name] = Link(name, parent, joint, tuple(map(float, origin)), tuple(map(float, axis)), limit)
    return links[name]


SERVO_NOTE = "Feetech STS3215 12 V bus servo (30 kg.cm stall, 10 kg.cm rated, 55 g)"
SCS_TIP, SCS_OFF = 27.0, -5.7      # SCS0009 vendor model: output axis +y at z=-5.7, spline tip at y=27


def place_scs(tip, out_dir, long_dir):
    out_dir, long_dir = unit(out_dir), unit(long_dir)
    origin = np.asarray(tip, float) - SCS_TIP * out_dir - SCS_OFF * long_dir
    return frame_loc(origin, np.cross(out_dir, long_dir), long_dir) * import_brep(str(ROOT / "vendor" / "cache" / "scs0009.brep"))


def add_servo(lk, name, face_point, out_dir, long_dir):
    geo = "vendor STEP" if (ROOT / "vendor" / "cache" / "sts3215.brep").exists() else "datasheet"
    lk.add(name, place_servo(face_point, out_dir, long_dir), C["servo"], mass=P["S_MASS"], geo=geo,
           msrc="datasheet", bom="servo", notes=SERVO_NOTE)


def add_horn(lk, name, face_point, out_dir):
    lk.add(name, horn(face_point, out_dir), C["horn"], mass=3.0, geo="datasheet", msrc="estimate", bom="horn",
           notes="Aluminium disc horn (25T)")


def u_bracket(y0, y1, half_z, inner_x=(-S_H - HT - 0.3, -0.3)):
    """Two arms either side of a servo whose shaft is along +x at the origin (output face at x=-HT):
    one on the horn (x 0.3..0.3+W), one on the idler boss side. Spans y0..y1, z +-half_z."""
    xa = (0.3, 0.3 + W)
    xb = (inner_x[0] - 2.0 - W, inner_x[0] - 2.0)
    return box(*xa, y0, y1, -half_z, half_z) + box(*xb, y0, y1, -half_z, half_z), xa, xb


def cradle(y0, y1, zc, x_rng=(-S_H - HT + 0.3, -HT - 0.3)):
    """Top and bottom plates holding a servo (shaft +x, body along y) by its narrow faces."""
    zt, zb = zc + S_W / 2, zc - S_W / 2
    return box(*x_rng, y0, y1, zt, zt + W) + box(*x_rng, y0, y1, zb - W, zb)


# ============================================================== base (body)
base = link("base_link")
JZ = P["J0_Z"]
hip_pts = {"LM": P["LM"], "LR": P["LR"], "LF": P["LF"]}
long_body = {"LM": (-1, 0, 0), "LR": (-1, 0, 0), "LF": (1, 0, 0)}
plate_outline = box(-108, 94, -84, 84, 0, P["PLATE_T"])
bottom = Pos(0, 0, JZ + HT - P["PLATE_T"]) * plate_outline
top = Pos(0, 0, JZ + HT + S_H) * plate_outline
for side in (1, -1):
    for key, (x, y) in hip_pts.items():
        fp = (x, side * y, JZ)
        add_servo(base, f"servo_{('L' if side > 0 else 'R') + key[1]}_J0", fp, (0, 0, -1), long_body[key])
        bottom = bottom - Pos(x, side * y, JZ + HT - 1.5) * Cylinder(P["HORN_D"] / 2 + 1.5, 6)
        top = top - Pos(x, side * y, JZ + HT + S_H + 1.5) * Cylinder(5.0, 6)
plate_note = ("2 mm PETG with lightening cut-outs (or 1.5 mm carbon/G10)" if LITE
              else "3 mm PETG (or 2 mm carbon/G10 sheet)") + "; horn holes for the six body servos"
base.add("plate_bottom", bottom, C["plate"], density=PETG * (0.55 if LITE else 0.7), printable=True, notes=plate_note)
base.add("plate_top", top, C["plate"], density=PETG * (0.55 if LITE else 0.7), printable=True, notes=plate_note)
for sx, sy in ((-100, 30), (-100, -30), (85, 30), (85, -30), (-25, 82), (-25, -82), (20, 40), (20, -40)):
    base.add(f"standoff_{sx}_{sy}", Pos(sx, sy, JZ + HT + S_H / 2) * Cylinder(2.75, S_H), C["horn"], mass=1.6,
             geo="datasheet", msrc="estimate", bom="standoff", notes="M3 x 35 aluminium standoff")
z_mid = JZ + HT + S_H / 2
# 18650 pack lying flat between the plates: 3S2P (full) or 2S2P (lite)
cell_z = JZ + HT + 9.3 + 0.5
rows = (-18.6, 0.0, 18.6)
pack = "3S1P" if LITE else "3S2P"
for i, cy in enumerate(rows):
    for j, cx in enumerate((-28.0,) if LITE else (-60.5, 5.0)):
        base.add(f"cell_{i}{j}", Pos(cx, cy, cell_z) * Rot(0, 90, 0) * Cylinder(9.3, 65.0), C["cell"], mass=46.0,
                 geo="datasheet", msrc="datasheet", bom="cell", notes=f"Molicel P28A 18650, {pack} pack")
base.add("bms", box(40, 75, -22, -2, JZ + HT, JZ + HT + 4), C["pcb"], mass=6.0, geo="placeholder",
         msrc="estimate", bom="bms", notes="3S 25 A BMS on the pack")
base.add("usb_pd_charger", box(40, 75, 2, 22, JZ + HT, JZ + HT + 6), C["pcb"], mass=8.0, geo="placeholder",
         msrc="estimate", bom="charger", notes="IP2368 USB-C PD charging board (2S-4S); USB-C port in the rear bumper")
# on top plate, under the shell
ZT = JZ + HT + S_H + P["PLATE_T"]
base.add("sbc_rk3576", box(-62, 25, -29, 29, ZT + 5, ZT + 5 + 20), C["pcb"], mass=55.0, geo="datasheet",
         msrc="estimate", bom="sbc", notes="Radxa ROCK 4D (RK3576) 87 x 58 x 20 mm incl. heatsink, 5 V input only")
base.add("bus_adapter", box(30, 60, -15, 15, ZT, ZT + 10), C["pcb"], mass=10.0, geo="placeholder",
         msrc="estimate", bom="bus", notes="Serial bus servo adapter (USB to half-duplex TTL) for the STS3215 chain")
if LITE:
    base.add("bus_adapter_small", box(30, 52, -40, -18, ZT, ZT + 8), C["pcb"], mass=8.0, geo="placeholder",
             msrc="estimate", bom="bus", notes="Second adapter for the two SCS0009 claw servos (6 V rail)")
    base.add("buck_6v", box(-12, 6, 34, 52, ZT, ZT + 5), C["pcb"], mass=2.0, geo="datasheet", msrc="estimate",
             bom="buck6", notes="Pololu D24V22F6 (6 V, 2.5 A) for the claw servos")
base.add("buck_5v", box(30, 62, 20, 42, ZT, ZT + 6), C["pcb"], mass=6.0, geo="datasheet", msrc="estimate",
         bom="buck", notes=("Pololu D24V50F5 (5 V, 5 A)" if LITE else "Pololu D36V50F5 (5 V, 5.5 A)") + " for the ROCK 4D")
if LITE:
    base.add("imu", box(-10.5, 10.5, -46, -30, ZT, ZT + 3), C["pcb"], mass=2.0, geo="datasheet", msrc="estimate",
             bom="imu", notes="MPU-6050 (GY-521) 6-axis IMU near the body centre")
    base.add("mic_array", box(-40, 10, -25, 25, ZT + 30, ZT + 33), C["pcb"], mass=10.0, geo="placeholder",
             msrc="estimate", bom="mics", notes="Seeed ReSpeaker Lite, 2 mics, USB (size not verified)")
    base.add("speaker_L", box(-40, -8, 42, 62, ZT + 2, ZT + 8.5), C["glass"], mass=5.0, geo="placeholder",
             msrc="estimate", bom="speaker", notes="Mini oval speaker 8 Ohm 1 W (mono)")
else:
    base.add("imu", box(-12.7, 12.7, -48, -30.2, ZT, ZT + 4), C["pcb"], mass=3.0, geo="datasheet", msrc="estimate",
             bom="imu", notes="Adafruit BNO085 (25.4 x 17.8 mm) near the body centre")
    base.add("mic_array", Pos(-15, 0, ZT + 33) * Cylinder(35, 3), C["pcb"], mass=20.0, geo="placeholder",
             msrc="estimate", bom="mics", notes="Seeed reSpeaker XVF3800 4-mic USB array under the shell top (size not verified)")
    for s, tag in ((1, "L"), (-1, "R")):
        base.add(f"speaker_{tag}", box(-40, -8, s * 52 - 10, s * 52 + 10, ZT + 2, ZT + 8.5), C["glass"], mass=5.0,
                 geo="placeholder", msrc="estimate", bom="speaker", notes="Mini oval speaker 8 Ohm 1 W")
base.add("amp", box(-45, -25, -20, 0, ZT, ZT + 3), C["pcb"], mass=3.0, geo="placeholder", msrc="estimate",
         bom="amp", notes="I2S class-D amp")
base.add("wiring", box(-60, 40, -30, 30, ZT, ZT + 1), C["misc"], mass=35.0 if LITE else 45.0, geo="placeholder",
         msrc="estimate", notes="Servo daisy-chain leads, power wiring (lumped)")
base.add("fasteners", box(-10, 10, -10, 10, z_mid - 2, z_mid + 2), C["misc"], mass=35.0 if LITE else 45.0,
         geo="placeholder", msrc="estimate", bom="screws", notes="M2/M3 screws + inserts for the servos and brackets (lumped)")
# shell with an eye panel, camera + ToF on the front bumper
rx, ry, rz, st = P["SHELL_RX"], P["SHELL_RY"], P["SHELL_RZ"], P["SHELL_T"]
dome = scale(Sphere(rx), by=(1, ry / rx, rz / rx))
inner = scale(Sphere(rx - st), by=(1, (ry - st) / (rx - st), (rz - st) / (rx - st)))
shell = (dome - inner) & box(-200, 200, -200, 200, 0, 200)
shell = Pos(-7, 0, ZT) * shell
eye_pts = [(72.0, s * 25.0, ZT + 36.0) for s in (1, -1)]
for e in eye_pts:
    shell = shell - Pos(*e) * Rot(0, 60, 0) * Cylinder(16.5, 30)
base.add("upper_shell", shell, C["shell"], density=PETG, printable=True,
         notes=f"{P['SHELL_T']} mm printed shell; eye openings")
for i, e in enumerate(eye_pts):
    base.add(f"eye_display_{i}", Pos(*e) * Rot(0, 60, 0) * Cylinder(19.5, 5.0), C["glass"], mass=6.0,
             geo="datasheet", msrc="estimate", bom="display", notes="Waveshare 1.28in round GC9A01 240x240 module")
base.add("front_bumper", box(92, 95, -40, 40, JZ, ZT) - Pos(95, 14, 0) * Rot(0, 90, 0) * Cylinder(5, 10)
         - Pos(95, -6.5, 0) * Rot(0, 90, 0) * Cylinder(4, 10), C["plate"], density=PETG * 0.8, printable=True)
base.add("camera", box(84, 92, 2, 27, -12.5, 11.5), C["pcb"], mass=5.0, geo="datasheet", msrc="estimate",
         bom="camera", notes="Waveshare IMX219 160 deg module (25 x 24 mm) on the ROCK 4D 2-lane port")
base.add("tof", box(87, 92, -19.2, 6.2, -6.35, 6.35), C["pcb"], mass=2.0, geo="datasheet", msrc="estimate",
         bom="tof", notes="Pololu 3418 VL53L7CX (8x8 zones, 90 deg) carrier")


# ============================================================== limbs (built for the left side, mirrored for the right)
def leg(prefix, hip_xy, limits):
    side = 1 if prefix[0] == "L" else -1
    x0, y0 = hip_xy
    hip = link(f"{prefix}_hip_link", "base_link", f"{prefix}_J0_joint", (x0, side * y0, JZ), (0, 0, 1), limits[0])
    thigh = link(f"{prefix}_thigh_link", hip.name, f"{prefix}_J1_joint", (19.0, side * P["COXA_L"], -P["COXA_D"]),
                 (1, 0, 0), limits[1])
    calf = link(f"{prefix}_calf_link", thigh.name, f"{prefix}_J2_joint", (0.0, side * P["THIGH_L"], 0.0),
                (1, 0, 0), limits[2])
    return hip, thigh, calf, side


def coxa_bracket(lk, j1, name, note):
    """Horn on the body servo (J0), plate below it, cradle for a servo whose shaft is +x at j1, body inboard."""
    add_horn(lk, "J0_horn", (0, 0, 0), (0, 0, -1))
    add_servo(lk, "J1_servo", j1, (1, 0, 0), (0, -1, 0))
    x_rng = (j1[0] - S_H - HT + 0.3, j1[0] - HT - 0.3)
    y_end = j1[1] - (S_L - S_SH) - 0.5
    coxa = box(-14, 14, -14, 14, -W - 0.3, -0.3)                                 # pad on the horn
    coxa = coxa + box(x_rng[0], 14, -14, max(y_end - W, -13.0), -W - 0.3, -0.3)  # arm out to the cradle
    zc = j1[2]
    coxa = coxa + box(*x_rng, y_end - W, y_end, zc - S_W / 2 - W, -0.3)           # end wall
    coxa = coxa + box(*x_rng, y_end - W, j1[1] + S_SH, zc + S_W / 2, zc + S_W / 2 + W)
    coxa = coxa + box(*x_rng, y_end - W, j1[1] + S_SH, zc - S_W / 2 - W, zc - S_W / 2)
    lk.add(name, coxa, C["bracket"], printable=True, notes=note)


def build_leg_geometry(hip, thigh, calf):
    """Left-side geometry in each link frame; mirrored afterwards for the right."""
    L_C, D_C, L_T, L_K = P["COXA_L"], P["COXA_D"], P["THIGH_L"], P["CALF_L"]
    coxa_bracket(hip, np.array([19.0, L_C, -D_C]), "coxa_bracket", "PETG; holds the thigh servo by its narrow faces")
    # thigh: U around the J1 servo + cradle for the J2 servo
    add_horn(thigh, "J1_horn", (0, 0, 0), (1, 0, 0))
    add_servo(thigh, "J2_servo", (0, L_T, 0), (1, 0, 0), (0, -1, 0))
    arms, xa, xb = u_bracket(-14, L_T - (S_L - S_SH) - 2.5, 12.0)
    endw = box(xb[0], xa[1], L_T - (S_L - S_SH) - 2.5 - W, L_T - (S_L - S_SH) - 2.5, -S_W / 2 - W, S_W / 2 + W)
    cr = cradle(L_T - (S_L - S_SH) - 2.5 - W, L_T + S_SH, 0.0)
    thigh.add("thigh_bracket", arms + endw + cr, C["bracket2"], printable=True, notes="PETG U-bracket + servo cradle")
    # calf: U around the J2 servo, beam to the foot
    add_horn(calf, "J2_horn", (0, 0, 0), (1, 0, 0))
    arms, xa, xb = u_bracket(-14, S_SH + 4, 11.0)
    endw = box(xb[0], xa[1], S_SH + 4, S_SH + 4 + W, -11, 11)
    xm = (xa[1] + xb[0]) / 2
    beam = box(xm - 8, xm + 8, S_SH + 4, L_K - 6, -7, 7)
    calf.add("calf_bracket", arms + endw + beam, C["bracket"], printable=True, notes="PETG U-bracket and calf")
    calf.add("foot", Pos(xm, L_K, 0) * Sphere(8.0), C["foot"], density=1.1e-3, printable=True,
             notes="TPU 95A foot")
    return xm


def arm(prefix, limits):
    side = 1 if prefix[0] == "L" else -1
    x0, y0 = P["LF"]
    sh = link(f"{prefix}_shoulder_link", "base_link", f"{prefix}_J0_joint", (x0, side * y0, JZ), (0, 0, 1), limits[0])
    ua = link(f"{prefix}_upper_arm_link", sh.name, f"{prefix}_J1_joint", (0.0, side * P["SH_OUT"], -P["SH_DROP"]),
              (0, 1, 0), limits[1])
    fa = link(f"{prefix}_forearm_link", ua.name, f"{prefix}_J2_joint", (19.0, side * P["UPPER_L"], 0.0), (1, 0, 0),
              limits[2])
    pa = link(f"{prefix}_palm_link", fa.name, f"{prefix}_J3_joint", (0.0, side * P["FORE_L"], 0.0), (1, 0, 0),
              limits[3])
    fi = link(f"{prefix}_finger_link", pa.name, f"{prefix}_J4_joint", (0.0, side * P["J4_Y"], P["J4_Z"]), (1, 0, 0),
              limits[4])
    return sh, ua, fa, pa, fi, side


def build_arm_geometry(sh, ua, fa, pa, fi):
    j1 = np.array([0.0, P["SH_OUT"], -P["SH_DROP"]])
    # shoulder: horn on J0, bracket hanging down to the arm-roll servo (shaft +y, body along +x)
    add_horn(sh, "J0_horn", (0, 0, 0), (0, 0, -1))
    add_servo(sh, "J1_servo", j1, (0, 1, 0), (1, 0, 0))
    yb = (j1[1] - HT - S_H + 0.3, j1[1] - HT - 0.3)
    zc = j1[2]
    top = box(-S_SH - 2 - W, S_L - S_SH + 2 + W, yb[0] - W, yb[1], -W - 0.3, -0.3)
    endA = box(-S_SH - 2 - W, -S_SH - 2, yb[0] - W, yb[1], zc - S_W / 2 - W, -0.3)
    endB = box(S_L - S_SH + 2, S_L - S_SH + 2 + W, yb[0] - W, yb[1], zc - S_W / 2 - W, -0.3)
    floor = box(-S_SH - 2 - W, S_L - S_SH + 2 + W, yb[0] - W, yb[1], zc - S_W / 2 - W, zc - S_W / 2)
    sh.add("shoulder_bracket", top + endA + endB + floor, C["bracket"], printable=True,
           notes="PETG; holds the arm-roll servo below the body")
    # upper arm: flange on the J1 horn + cradle for the elbow servo (J2, shaft +x at x=19)
    add_horn(ua, "J1_horn", (0, 0, 0), (0, 1, 0))
    j2 = np.array([19.0, P["UPPER_L"], 0.0])
    add_servo(ua, "J2_servo", j2, (1, 0, 0), (0, -1, 0))
    flange = box(-16, 16, 0.3, 0.3 + W, -16, 16)
    x_rng = (j2[0] - S_H - HT + 0.3, j2[0] - HT - 0.3)
    y_s = j2[1] - (S_L - S_SH) - 0.5
    link_beam = box(x_rng[0], x_rng[1], 0.3 + W, y_s, S_W / 2, S_W / 2 + W) + box(x_rng[0], x_rng[1], 0.3 + W, y_s,
                                                                                  -S_W / 2 - W, -S_W / 2)
    cr = box(*x_rng, y_s, j2[1] + S_SH, S_W / 2, S_W / 2 + W) + box(*x_rng, y_s, j2[1] + S_SH, -S_W / 2 - W, -S_W / 2)
    ua.add("upper_arm_bracket", flange + link_beam + cr, C["bracket2"], printable=True)
    # forearm: U around J2, cradle for J3 (shaft +x at the same plane)
    add_horn(fa, "J2_horn", (0, 0, 0), (1, 0, 0))
    L_F = P["FORE_L"]
    add_servo(fa, "J3_servo", (0, L_F, 0), (1, 0, 0), (0, -1, 0))
    arms, xa, xb = u_bracket(-14, L_F - (S_L - S_SH) - 2.5, 11.5)
    endw = box(xb[0], xa[1], L_F - (S_L - S_SH) - 2.5 - W, L_F - (S_L - S_SH) - 2.5, -S_W / 2 - W, S_W / 2 + W)
    fa.add("forearm_bracket", arms + endw + cradle(L_F - (S_L - S_SH) - 2.5 - W, L_F + S_SH, 0.0), C["bracket"],
           printable=True)
    # palm: U around J3, cradle for the gripper servo (body toward the jaw tip), fixed jaw
    add_horn(pa, "J3_horn", (0, 0, 0), (1, 0, 0))
    j4 = np.array([0.0, P["J4_Y"], P["J4_Z"]])
    add_servo(pa, "J4_servo", j4, (1, 0, 0), (0, 1, 0))
    arms, xa, xb = u_bracket(-14, S_SH + 3, 11.5)
    xm = (xa[1] + xb[0]) / 2
    endw = box(xb[0], xa[1], S_SH + 3, S_SH + 3 + W, -S_W / 2 - W, S_W / 2 + W)
    y4 = (j4[1] - S_SH - 0.5, j4[1] + S_L - S_SH + 0.5)
    crz = (j4[2] + S_W / 2, j4[2] - S_W / 2)
    x4 = (-S_H - HT + 0.3, -HT - 0.3)
    cr4 = box(*x4, S_SH + 3, y4[1] + W, crz[0], crz[0] + W) + box(*x4, y4[0] - 2, y4[1] + W, crz[1] - W, crz[1])
    cr4 = cr4 + box(*x4, y4[1], y4[1] + W, crz[1] - W, crz[0] + W)
    jaw = box(xm - 11, xm + 11, y4[1], P["PALM_L"], crz[0] - 2, crz[0] + 10)
    tooth = box(xm - 11, xm + 11, P["PALM_L"] - 10, P["PALM_L"], crz[0] - 14, crz[0])
    pa.add("palm_bracket", arms + endw + cr4 + jaw + tooth, C["bracket2"], printable=True,
           notes="PETG palm with fixed jaw; TPU pads on the jaw")
    # finger: U around the gripper servo, side beam to a tooth
    add_horn(fi, "J4_horn", (0, 0, 0), (1, 0, 0))
    yE = S_L - S_SH + 3
    arms, xa, xb = u_bracket(-14, yE, 10.0)
    beam = box(xa[0], xa[1] + 2, yE, P["FINGER_L"], -6, 6)
    tooth = box(xb[1] + 2, xa[1] + 2, P["FINGER_L"] - 10, P["FINGER_L"], -6, 6)
    bridge = box(xb[0], xa[1], yE - W, yE, -10, -6)
    fi.add("finger_bracket", arms + beam + tooth + bridge, C["bracket"], printable=True, notes="PETG moving jaw")


def arm_lite(prefix, limits):
    side = 1 if prefix[0] == "L" else -1
    x0, y0 = P["LF"]
    sh = link(f"{prefix}_shoulder_link", "base_link", f"{prefix}_J0_joint", (x0, side * y0, JZ), (0, 0, 1), limits[0])
    am = link(f"{prefix}_arm_link", sh.name, f"{prefix}_J1_joint", (19.0, side * P["ARM_SH"], -P["COXA_D"]), (1, 0, 0),
              limits[1])
    tip = (-6.0, side * P["ARM_L"], 0.0)
    fi = link(f"{prefix}_finger_link", am.name, f"{prefix}_J4_joint", tip, (1, 0, 0), limits[2])
    return sh, am, fi


def build_arm_lite_geometry(sh, am, fi):
    """3-joint claw arm: shoulder yaw (J0), arm lift (J1), claw (J4, SCS0009). Left side, zero pose along +y."""
    coxa_bracket(sh, np.array([19.0, P["ARM_SH"], -P["COXA_D"]]), "shoulder_bracket",
                 "PETG; holds the arm-lift servo")
    AL = P["ARM_L"]
    add_horn(am, "J1_horn", (0, 0, 0), (1, 0, 0))
    arms, xa, xb = u_bracket(-14, S_SH + 4, 11.0)
    xm = (xa[1] + xb[0]) / 2
    endw = box(xb[0], xa[1], S_SH + 4, S_SH + 4 + W, -11, 11)
    beam = box(xm - 8, xm + 8, S_SH + 4 + W, AL - 13, -7, 7)
    tip = np.array([-6.0, AL, 0.0])
    am.add("claw_servo", place_scs(tip, (1, 0, 0), (0, 1, 0)), C["servo"], mass=13.2, geo="vendor STEP",
           msrc="datasheet", bom="servo_small", notes="Feetech SCS0009 bus servo (2.3 kg.cm, 13.2 g) drives the claw")
    ys = (AL - 13.0, AL + 23.0)
    cr = (box(-36.0, -7.0, *ys, 6.35, 8.85) + box(-36.0, -7.0, *ys, -8.85, -6.35)
          + box(-38.5, -36.0, *ys, -8.85, 8.85))
    jaw = box(xm - 9, xm + 9, AL + 23.0, AL + 62.0, 6.35, 10.35)
    pad = box(xm - 10, xm + 10, AL - 12.0, AL + 22.0, -13.0, -8.85)
    am.add("arm_bracket", arms + endw + beam + cr + jaw, C["bracket2"], printable=True,
           notes="PETG arm, claw-servo cradle and fixed jaw")
    am.add("palm_pad", pad, C["foot"], density=1.1e-3, printable=True, notes="TPU pad: the claw doubles as a front foot")
    # finger: small horn on the SCS0009 spline, side beam, lower jaw
    fi.add("claw_horn", Pos(1.0, 0, 0) * Rot(0, 90, 0) * Cylinder(6.0, 2.0), C["horn"], mass=0.5, msrc="estimate",
           notes="SCS0009 horn")
    side_beam = box(2.0, 5.0, -6.0, 62.0, -8.0, -4.0)
    lower_jaw = box(-23.0, 5.0, 25.0, 62.0, -10.35, -6.35)
    fi.add("finger_bracket", side_beam + lower_jaw, C["bracket"], printable=True, notes="PETG moving jaw")
    return xm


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

limb_meta = {}
for pre in ("LM", "LR"):
    hip, thigh, calf, _ = leg(pre, P[pre], [JLIM[f"{pre}_J{i}_joint"] for i in range(3)])
    limb_meta[pre] = build_leg_geometry(hip, thigh, calf)
if LITE:
    # lite arm: J1 is a lift (about x) instead of the full build's roll; J2/J3 removed; J4 is the claw
    JLIM.update({"LF_J1_joint": (-1.6, 1.4), "RF_J1_joint": (-1.4, 1.6),
                 "LF_J4_joint": (-1.0, 0.3), "RF_J4_joint": (-0.3, 1.0)})
    sh, am, fi = arm_lite("LF", [JLIM["LF_J0_joint"], JLIM["LF_J1_joint"], JLIM["LF_J4_joint"]])
    limb_meta["arm_xm"] = build_arm_lite_geometry(sh, am, fi)
else:
    sh, ua, fa, pa, fi, _ = arm("LF", [JLIM[f"LF_J{i}_joint"] for i in range(5)])
    build_arm_geometry(sh, ua, fa, pa, fi)

# right side = mirror of the left (geometry about the XZ plane; joint origins y -> -y; limits mirrored)
for lname in [n for n in list(links) if n.startswith("L") and n[1] in "MRF"]:
    L = links[lname]
    rname = "R" + lname[1:]
    parent = L.parent if L.parent == "base_link" else "R" + L.parent[1:]
    ox, oy, oz = L.origin
    R = link(rname, parent, "R" + L.joint[1:], (ox, -oy, oz), L.axis, JLIM["R" + L.joint[1:]])
    for it in L.items:
        R.add(it.name, mirror(it.solid, about=Plane.XZ), it.color, mass=it.mass_g, geo=it.geo, msrc=it.msrc,
              printable=it.printable, bom=it.bom, notes=it.notes)
# the right-side body servos already exist in the base (built for both sides)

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


_mesh = {}


def mesh_of(lname):
    if lname not in _mesh:
        ms = []
        for it in links[lname].items:
            vs, tris = it.solid.tessellate(0.2, 0.5)
            ms.append(trimesh.Trimesh(np.array([[v.X, v.Y, v.Z] for v in vs]), np.array(tris), process=False))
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

# the standing pose (rad)
HOME = {
    "LF_J0_joint": -0.5507, "LF_J1_joint": -1.0658, "LF_J2_joint": -0.4408, "LF_J3_joint": -1.374, "LF_J4_joint": 0.0,
    "RF_J0_joint": 0.5524, "RF_J1_joint": -1.066, "RF_J2_joint": 0.4414, "RF_J3_joint": 1.4173, "RF_J4_joint": 0.0,
    "LM_J0_joint": 0.0012, "LM_J1_joint": 0.5356, "LM_J2_joint": -1.8271,
    "RM_J0_joint": -0.0012, "RM_J1_joint": -0.5376, "RM_J2_joint": 1.8313,
    "LR_J0_joint": 0.6313, "LR_J1_joint": 0.5534, "LR_J2_joint": -1.8648,
    "RR_J0_joint": -0.6326, "RR_J1_joint": -0.5548, "RR_J2_joint": 1.8678,
}
if LITE:
    for j in ("LF_J1_joint", "RF_J1_joint", "LF_J2_joint", "RF_J2_joint", "LF_J3_joint", "RF_J3_joint"):
        HOME.pop(j, None)
    HOME.update({"LF_J1_joint": 0.0, "RF_J1_joint": 0.0, "LF_J4_joint": 0.0, "RF_J4_joint": 0.0})
    # tuned stance (analysis/stance_search.py): thighs +0.30 rad, knees -0.40 rad more bent puts each foot under its
    # knee and cuts the worst holding torque from 0.65 to ~0.2 N.m
    for L in ("LM", "LR", "RM", "RR"):
        sgn = 1 if L[0] == "L" else -1
        HOME[f"{L}_J1_joint"] += sgn * 0.30
        HOME[f"{L}_J2_joint"] += sgn * -0.40
for lk in links.values():                                   # clamp HOME into this design's limits
    if lk.joint in HOME:
        HOME[lk.joint] = float(np.clip(HOME[lk.joint], lk.limit[0], lk.limit[1]))


def link_min_z(qmap, names):
    Tw = world_transforms(qmap)
    return min((Tw[n] @ np.c_[mesh_of(n).vertices, np.ones(len(mesh_of(n).vertices))].T)[2].min() for n in names)


if LITE:                                                     # lower each claw until its pad meets the feet's plane
    foot_plane = link_min_z(HOME, [n for n in links if n.endswith("calf_link")]) - P["CLAW_PRELOAD"]   # claws share load
    for pre, sgn in (("LF", 1), ("RF", -1)):
        lo, hi = 0.0, 1.6
        for _ in range(30):
            mid = (lo + hi) / 2
            qm = dict(HOME); qm[f"{pre}_J1_joint"] = -sgn * mid
            if link_min_z(qm, [f"{pre}_arm_link"]) > foot_plane:
                lo = mid
            else:
                hi = mid
        HOME[f"{pre}_J1_joint"] = round(-sgn * hi, 4)

# ============================================================== checks: self-collision at HOME and across each joint's range
adjacent = {frozenset((n, links[n].parent)) for n in order[1:]}
for n in order[1:]:                                         # grandparent pairs share a servo/horn interface too
    gp = links[links[n].parent].parent
    if gp:
        adjacent.add(frozenset((n, gp)))


_mgr = trimesh.collision.CollisionManager()
for n in order:
    _mgr.add_object(n, mesh_of(n))


def collisions(qmap):
    Tw = world_transforms(qmap)
    for n in order:
        _mgr.set_transform(n, Tw[n])
    _, names = _mgr.in_collision_internal(return_names=True)
    return sorted(tuple(sorted(p)) for p in names if frozenset(p) not in adjacent)


issues, notes = [], []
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
narrow = {j: r for j, r in safe.items() if (r[1] - r[0]) < 0.6 * (links[next(n for n in links if links[n].joint == j)].limit[1]
                                                               - links[next(n for n in links if links[n].joint == j)].limit[0])}
notes.append(f"{len(safe) - len(narrow)} of {len(safe)} joints keep at least 60% of their design range before any self-contact; "
             f"{len(narrow)} need tighter software limits (see the safe-range table)")
for (j, d), (q, pair) in sorted(first_hit.items()):
    notes.append(f"{j} {'below' if d < 0 else 'above'} HOME: first contact at {q} rad ({pair[0]} / {pair[1]})")

# ground clearance at HOME
Tw = world_transforms(HOME)
low = {n: (Tw[n] @ np.c_[mesh_of(n).vertices, np.ones(len(mesh_of(n).vertices))].T)[2].min() for n in order}
foot_links = [n for n in order if n.endswith("calf_link")]
foot_z = min(low[n] for n in foot_links)
palm_z = min(low[n] for n in order if n.endswith(("palm_link", "finger_link")))
body_z = low["base_link"]
T_check = time.time()

# ============================================================== MJCF (STS3215 actuators)
def mjcf_body(n, indent):
    lk = links[n]
    m, com, I = props[n]
    pad = " " * indent
    s = ""
    if n != "base_link":
        o = np.array(lk.origin) / 1000
        lo, hi = safe.get(lk.joint, lk.limit)
        s += (f'{pad}<body name="{n}" pos="{o[0]:.5f} {o[1]:.5f} {o[2]:.5f}">\n'
              f'{pad}  <joint name="{lk.joint}" axis="{lk.axis[0]:g} {lk.axis[1]:g} {lk.axis[2]:g}" range="{lo:.3f} {hi:.3f}" class="sts3215"/>\n')
        inner = indent + 2
    else:
        inner = indent
    p2 = " " * inner
    s += (f'{p2}<inertial pos="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" mass="{m:.4f}" '
          f'fullinertia="{I[0,0]:.3e} {I[1,1]:.3e} {I[2,2]:.3e} {I[0,1]:.3e} {I[0,2]:.3e} {I[1,2]:.3e}"/>\n')
    s += f'{p2}<geom type="mesh" mesh="{n}" class="visual"/>\n'
    if n.endswith("calf_link"):
        xm = limb_meta["L" + n[1]]
        sgn = 1 if n[0] == "L" else -1
        s += f'{p2}<geom name="{n[:2]}_foot" type="sphere" size="0.008" pos="{xm / 1000:.5f} {sgn * P["CALF_L"] / 1000:.5f} 0" class="foot"/>\n'
    if n.endswith("arm_link"):
        sgn = 1 if n[0] == "L" else -1
        xm = limb_meta["arm_xm"]
        s += (f'{p2}<geom name="{n[:2]}_pad" type="capsule" fromto="{xm / 1000:.4f} {sgn * (P["ARM_L"] - 8) / 1000:.4f} -0.0080 '
              f'{xm / 1000:.4f} {sgn * (P["ARM_L"] + 18) / 1000:.4f} -0.0080" size="0.005" class="foot"/>\n')
    if n.endswith("palm_link"):
        sgn = 1 if n[0] == "L" else -1
        s += (f'{p2}<geom name="{n[:2]}_pad" type="capsule" fromto="-0.020 {sgn * 0.105:.4f} 0.004 -0.020 {sgn * 0.139:.4f} 0.004" '
              f'size="0.007" class="foot"/>\n')
    if n == "base_link":
        s += f'{p2}<geom type="box" size="0.10 0.085 0.025" pos="-0.007 0 0.0" class="collision"/>\n'
        s += f'{p2}<site name="imu" pos="0.005 -0.037 {(ZT + 2) / 1000:.4f}"/>\n'
    for c in [k for k in order if links[k].parent == n]:
        s += mjcf_body(c, inner)
    if n != "base_link":
        s += f"{pad}</body>\n"
    return s


for n in order:
    mesh_of(n).export(OUT / "mesh" / f"{n}.stl")
assets = "\n".join(f'    <mesh name="{n}" file="../mesh/{n}.stl" scale="0.001 0.001 0.001"/>' for n in order)
acts = "\n".join(f'    <position name="{links[n].joint}" joint="{links[n].joint}" class="sts3215"/>'
                 for n in order[1:])
start_z = (-min(foot_z, palm_z) + 1.0) / 1000
mjcf = f"""<mujoco model="crab_bot">
  <!-- Generated by cad/crab_bot.py. Actuators are STS3215 (12 V). -->
  <compiler angle="radian" meshdir="."/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <default class="sts3215">
      <joint damping="0.08" armature="0.005" frictionloss="0.03"/>
      <position kp="12" kv="0.3" forcerange="-{STALL_NM:.2f} {STALL_NM:.2f}" inheritrange="1"/>
    </default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1" density="0"/></default>
    <default class="collision"><geom contype="1" conaffinity="1" group="3" density="0"/></default>
    <default class="foot"><geom contype="1" conaffinity="1" condim="3" friction="0.9 0.02 0.001" density="0"/></default>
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
    for _ in range(1500):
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
    kids = [it.solid for it in links[n].items]
    return Compound(children=kids, label=n)


for n in order:
    export_gltf(link_compound(n), str(OUT / "glb" / f"{n}.glb"), binary=True, linear_deflection=0.2,
                angular_deflection=0.4)
Tw_home = world_transforms(HOME)


def to_loc(T):
    R = T[:3, :3]
    x_dir, z_dir = R[:, 0], R[:, 2]
    return frame_loc(T[:3, 3], x_dir, z_dir)


assembly = Compound(children=[to_loc(Tw_home[n]) * link_compound(n) for n in order], label="crab_bot")
export_step(assembly, str(OUT / "step" / "crab_bot_home.step"))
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

tree = {"links": [{"name": n, "parent": links[n].parent, "joint": links[n].joint,
                   "origin": [v / 1000 for v in links[n].origin], "axis": list(links[n].axis),
                   "limit": list(links[n].limit), "mass_g": round(props[n][0] * 1000, 1)} for n in order],
        "home": HOME,
        "items": [{"link": n, "name": it.name, "mass_g": round(it.mass_g, 1), "geo": it.geo, "msrc": it.msrc,
                   "printable": it.printable, "bom": it.bom, "notes": it.notes} for n in order for it in links[n].items]}
summary = {
    "variant": VARIANT, "total_g": round(total_g),
    "servos": sum(1 for n in order for it in links[n].items if it.bom == "servo"),
    "servos_small": sum(1 for n in order for it in links[n].items if it.bom == "servo_small"),
    "printed_g": round(sum(it.mass_g for n in order for it in links[n].items if it.printable)),
    "mass_by_source_g": {}, "ground_clearance_body_mm": round(body_z - min(foot_z, palm_z), 1),
    "stance": stance, "issues": issues, "notes": notes,
    "safe_range": {j: {"safe": safe[j], "design": links[next(n for n in links if links[n].joint == j)].limit,
                       "home": round(HOME[j], 3)} for j in safe},
    "servo": {"stall_nm": round(STALL_NM, 2), "rated_nm": round(RATED_NM, 2), "noload_rad_s": round(NOLOAD_RAD_S, 2)},
    "timing_s": {"build": round(T_build - T0), "checks": round(T_check - T_build), "total": round(time.time() - T0)},
}
for n in order:
    for it in links[n].items:
        summary["mass_by_source_g"][it.msrc] = round(summary["mass_by_source_g"].get(it.msrc, 0) + it.mass_g)
(OUT / "tree.json").write_text(json.dumps(tree, indent=1))
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "stance"}, indent=2))
print(json.dumps({k: v for k, v in stance.items() if k != "torques"}, indent=2))
