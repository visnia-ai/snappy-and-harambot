"""Agent Eyes: the camera glasses built round a bought one-piece shield lens (a clear aftermarket replacement lens for
the Oakley Sutro Lite), the electronics in a block at each hinge corner, behind the lens's tips.

Importing this module builds the parts (links, items, joints, home pose); running it writes out/: STEP, print STLs,
GLB, MuJoCo meshes and MJCF, tree.json and summary.json.

    cd robots/agent-eyes && ../../.venv/bin/python cad/agent_eyes.py

Frame (the repository default): x forward (where the wearer looks), y left, z up. Origin: the lens's front surface
on the centre line, z = 0 at the pupils' height. mm and g.

The layout, wearer's view (robots/agent-eyes-pods keeps the first layout, with pods beside a cut sheet lens):
- front frame (one print): a brow bar whose channel holds the lens's top edge, a nose bridge, and a block at each
  end, behind the lens's tip, which clamps the tip in a slot and carries the hinge. The right block holds the Seeed
  XIAO ESP32-S3 Sense lying flat against the head side, the camera folded forward on its flex and looking past the
  lens's tip, the recording LED beside it and the look button on its outer face; the left block holds the power switch.
  Each block is closed by a snap-in lid.
- two temples on three-knuckle hinges (an M2 screw into a heat-set insert as the pin), behind the blocks. The left one
  holds the LiPo cell, the right one the Wi-Fi antenna. A snap-in cover closes each temple's pocket.
- wires (all 26 AWG): the battery lead crosses the left hinge, runs along the brow bar's rear groove to the right
  block; only the antenna's coax crosses the right hinge. Each hinge is crossed below it, near its axis, with a loop.

The lens's top edge (its wrap, its dip toward the tips, the tips' angle and its channel) and the nose notch are
measured on a printable frame made to fit it, pcrowlz's FBZ Lite (vendor/makerworld/fbz-lite, not redistributed); its
outline below that, its thickness and the camera module are estimates until measured.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from build123d import (Axis, Box, Compound, Cylinder, GeomType, Location, Plane, Polygon, Pos, export_gltf, export_step,
                       export_stl, extrude, fillet, import_step)

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))
from checks.design import Bore, Cable  # noqa: E402
from checks.fasteners import Fastener, insert_data, screw_data  # noqa: E402

OUT = ROOT / "out"
for sub in ("step", "stl", "glb", "mjcf", "mesh", "pictures"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------------------------------- parameters
PLA = 1.24e-3                 # g/mm3 (repository assumption: PLA Basic)
PC = 1.20e-3                  # polycarbonate
BRASS, STEEL, FR4 = 8.5e-3, 7.85e-3, 1.85e-3

# lens: an Oakley Sutro Lite replacement lens (OO9463; aftermarket copies fit), one polycarbonate shield. Measured on
# the FBZ Lite frame made to fit it (vendor/makerworld/fbz-lite, 2026-11-06): its channel is 1.74 mm wide and follows
# R 95.55 mm through the lens's middle; the top edge dips toward the tips (DIP, below); the tips end 46 deg either side
# (139 mm apart, as retailers give); the nose notch's top is 24.5 mm under the top edge. Drawn as a vertical cylinder;
# the thickness and the outline below the top edge, tips and notch are estimates (retailers: 55-58 mm tall)
R_LENS = 96.35                # front surface radius in plan
T_LENS = 1.6                  # (estimate: the FBZ's channel is 1.74 mm)
TIP_DEG = 46.0                # the tips' angle from the centre line
LENS_Z0, LENS_Z1 = -36.0, 20.0    # its lowest point (estimate: 56 mm tall) and its top edge at the centre
TIP_Z0 = -15.0                # the tips' lower corner (the FBZ's end pieces reach 35 mm under the top edge)
NOSE_W0, NOSE_W1, NOSE_TOP = 27.0, 12.0, -4.5    # nose notch: width at the bottom edge, at its top, its top's z
SLOT = 0.15                   # clearance each side of the lens in its channel and slots
NOSE_R_TOP, NOSE_R_FOOT = 5.0, 2.0
R_NEUTRAL = R_LENS - T_LENS / 2
LENS_Y = R_LENS * math.sin(math.radians(TIP_DEG))     # |y| of the tips' front corners (69.3)
# how far the lens's top edge lies under LENS_Z1 at |y| (on the FBZ's channel roof, sections square to the curve)
DIP_Y = (0.0, 13.3, 26.3, 38.9, 50.6, 61.4, 63.9, 65.2, 66.4, 69.5)
DIP_Z = (0.0, 0.4, 1.6, 3.59, 6.35, 10.9, 13.8, 16.0, 17.0, 18.0)
DIP_BAR = 10.9                # the brow bar follows the top edge to this dip, then stays level into the blocks

# wires: all of them 26 AWG silicone (the user's), and the antenna's 1.13 mm coax. Wires lie side by side, not
# sleeved together, so each bends on its own diameter where a temple folds (each wire is a cable run of its own)
WIRE_D = 1.5                  # 26 AWG silicone: 0.5 mm conductor + 2 x 0.5 mm insulation (the listing's figures; measure)
COAX_D = 1.13

# brow bar: an arc band along the lens's top edge
BROW_IN, BROW_OUT = 6.5, 1.2  # inward / outward of the lens's front surface radius
BROW_Z0 = 16.8                # the bar's bottom: the lens's top edge sits 3.2 mm into its channel
GROOVE_TOP = LENS_Z1 + 0.3   # (at the centre: the channel's roof follows the dip)
WIRE_Z0, WIRE_Z1, WIRE_DEPTH = 19.2, 21.0, 3.4   # the battery lead's open groove in the bar's rear face: the two wires
WIRE_ZC = (WIRE_Z0 + WIRE_Z1) / 2                # lie one behind the other in it

# corner blocks (left and right are mirror images in shape): behind the lens's tips, outboard of them
WALL = 1.2
# the blocks, with their hinges and temples, sit BLK_DZ lower than the brow bar's top (the user, 2026-11-06: the
# blocks stood 12 mm above the bar where it meets them, as the bar dips with the lens; now 2 mm), and are BLK_DY wider
# outward, so that the camera sits beside the lens's tip instead of over it (with 0.9 mm of the jaw over the tip's
# slot between them). (Compared on 6 Nov: out/pictures/
# options.png; the other two were the bar's ends raised to the blocks, and a 2 mm drop; the renders had 2.3 mm.)
BLK_DZ = 10.0
BLK_DY = 2.8
BLK_Y0, BLK_Y1 = 64.8, 77.8 + BLK_DY   # |y| inner and outer faces
BLK_Z0, BLK_Z1 = -2.0 - BLK_DZ, 23.5 - BLK_DZ   # bottom, and the lid's top
LID_T = 1.2
BROW_Z1 = 23.5 - LID_T        # the bar's top: the frame prints upside down on it (the blocks' walls 10 mm off the bed)
TIP_WALL = WALL               # the inner wall (the lens's tip sits in the right block's camera base, and low in the
TIP_WALL_X = -41.5            # left block's wall)
BLK_R, BLK_R_OUT = 2.0, 2.4   # rounding of the blocks' vertical outside edges (the outer front one: BLK_R_OUT, small
                              # enough that the camera and the button fit the corner inside)
BLK_R_IN = 0.9                # the inner front edge, where the brow bar meets the block 1.4 mm behind it
# the end piece under each block's inner front corner: it wraps the lens's tip down to its lower corner, as the FBZ
# Lite's end pieces do (the top edge dips 17 mm toward the tips, so the block alone held only 4-6 mm of the tip)
_A_END = math.radians(TIP_DEG + 0.5)                                # the tip slot's end
LEG_X0 = -R_LENS + (R_LENS - T_LENS - SLOT) * math.cos(_A_END) - 2.0 # 2 mm behind the slot's rear corner (-33.2)
LEG_Y1 = (R_LENS + SLOT) * math.sin(_A_END) + 2.0                   # 2 mm past the slot's end (72.0)

# XIAO ESP32-S3 Sense: drawn by tools/drawn_parts.py in the frame of Seeed's model (vendor/drawn/...), read in its own frame (boards in x-z, the expansion board's
# side +y, the USB-C at +x); numbers read off the file 2026-10-29. Here it lies flat against the block's inner wall:
# its boards upright and along x, the XIAO's back (battery pads) toward the head, the USB-C down
XIAO_STEP = "drawn/seeed-xiao-esp32s3-sense.step"
XM_BACK_Y = -0.25                 # the XIAO board's back face (castellations, battery pads)
XM_TOP_X = -8.97                  # the end away from the USB-C (the expansion board's edge)
XM_USB_X, XM_USB_YC = 13.81, 2.11 # the USB-C receptacle's face; its centre above the XIAO's back
XM_MID_Z = -6.11                  # the boards' centre line
XM_CAM_X = 8.75                   # the stock camera's connector, along x
XIAO_W, STACK_T = 17.8, 7.4       # the boards' width; the stack's thickness without the camera (measured on the model)
OUT_GAP = 1.0                     # between the expansion board and the outer wall: printed ribs hold the boards
BLK_X1 = -22.0                    # the blocks' front face: 1.4 mm ahead of the brow bar's front where they meet
CAM_W, CAM_D, CAM_LENS_R, CAM_LENS_L = 8.5, 5.0, 3.0, 1.5   # OV5640 AF module: square, depth, lens barrel (estimates)
CAM_X1 = BLK_X1 - WALL - CAM_LENS_L + 1.0                   # the module's front: its barrel in the front wall's window
CAM_Y = 72.0 + BLK_DY             # |y| of the camera's axis
STACK_X1 = CAM_X1 - CAM_D - 3.7   # the boards' front edge: 3.7 mm behind the camera for its flex's fold (estimate),
                                  # and behind the lens's tip, which sits in the camera's base
STACK_X0 = STACK_X1 - XIAO_W
BTN_X = STACK_X1 + 3.55           # the look button's plunger along x: in front of the boards, behind the front wall
STACK_XC = (STACK_X0 + STACK_X1) / 2
STACK_Y_BACK = BLK_Y1 - WALL - OUT_GAP - STACK_T           # |y| of the XIAO's back
STACK_TOP = BLK_Z1 - LID_T - 0.15 # the expansion board's top edge, just under the lid; the USB-C faces down
STACK_TZ = STACK_TOP + XM_TOP_X   # frame z = STACK_TZ - model x
CAM_Z = 10.0 - BLK_DZ             # the camera's axis, at the pupils' height: beside the lens's tip (outboard of it),
                                  # 5.6 mm over its connector (the flex rises and folds forward: check its length)
BLK_X0 = STACK_X0 - 2.0 - WALL    # the blocks' back face: room for the lid's back tab behind the boards
PLUG_W, PLUG_T = 12.4, 6.6        # a typical USB-C plug's overmould
LED_Y, LED_Z = 69.5, 17.5 - BLK_DZ # the LED's axis (|y|), in the right block's front face, above the camera
BTN_Z = 17.8 - BLK_DZ             # the look button's plunger height, on the right block's outer face, above the camera
SW_X, SW_Z = -37.0, 10.7 - BLK_DZ # the power switch's centre, on the left block's outer wall

# hinge: three knuckles, vertical axis behind the block's back face
AX_X, AX_Y = BLK_X0 - 4.0, 70.1
KN_R = 3.2
# the pin is an M2 x 10 DIN 84 slotted cheese head screw (the user's own, 2026-11-06), put in from below: its head sits in a
# counterbore in the bottom knuckle and it threads 3.3 mm into a ruthex insert (the check wants 0.8 x its 4 mm) that
# fills the top knuckle, melted in from above, the one face an iron reaches. The temple's knuckle is 4.1 mm, with 2 mm
# of the bottom knuckle over the head
PIN = ("iso1207", "M2-0.4", 10)                         # DIN 84 = ISO 1207
PIN_ENGAGE = 3.3
KN_TOP = (16.0 - BLK_DZ, 20.0 - BLK_DZ)                 # the insert's knuckle, 4 mm: the insert flush with its top
KN_MID = (11.6 - BLK_DZ, 15.7 - BLK_DZ)
KN_BOT = (2.0 - BLK_DZ, 11.3 - BLK_DZ)
PIN_SEAT = KN_TOP[1] - 4.0 + PIN_ENGAGE - PIN[2]        # the counterbore's floor, where the head bears (9.3)
FOLD = math.radians(92)

# temples
T_Y_IN, T_Y_OUT = 69.1, 77.8       # |y| faces (open), housing part: the pocket holds a 6 mm cell and 0.7 mm for it to
                                   # swell, taken up by the cover's spring tongue
T_FRONT = AX_X - KN_R - 0.4        # front face of the temple body (clears the frame's knuckles)
T_DZ = 0.0                         # how far the temples sit below the blocks' tops (tried 4 mm on 2026-11-06: not what
                                   # the user meant); the pocket, the antenna and the ear hook go down with them
T_SHIFT = T_DZ + BLK_DZ            # the temples' whole drop
T_Z0, T_Z1 = -0.5 - T_SHIFT, 23.5 - T_SHIFT
T_RIM = 1.3                        # the housing's top and bottom walls (by the pocket)
HOUSING_L = 48.0
EAR_X = -128.6                     # the ear bend (where the straight part ends), as on the first layout
EAR_T = 4.6                        # earpiece thickness
T_WALL = 1.0
COVER_T = 1.0

POCKET_X1 = T_FRONT - 2.5          # the temple pocket's front end: room for the lead's turn down to the hinge loop
CELL_X1 = T_FRONT - 6.5            # the cell's front end
LEAD_X = T_FRONT - 4.9             # where the lead goes down (8.5 mm behind the hinge's axis: the loop's radius)
LOOP_R = AX_X - LEAD_X
LOOP_DY = 2.5                      # the loop's centre sits this far outward of the axis
LOOP_Z = min(BLK_Z0, T_Z0) - 1.0   # under the hinge, the block and the temple

# LiPo: the pocket takes either listed cell, drawn at the larger: a 502035 (amazon.de B0CYT8JSSP, 37 x 20 x 5 +/-0.5
# mm) or a 602035 (B0FBCNWH5N, 37 x 20 x 6 mm, 400 mAh); no drawings. The cover's spring tongue presses it against the
# temple's outer wall: no tape
CELL = (37.5, 20.5, 6.0)
TONGUE = (14.0, 6.0, 0.6, 2.0)    # the cover's spring tongue: length, width, the slot round it, its bump's height
ENTRY_HW = 1.8                     # half-width of the temple's notch and the block's slit where wires go round a hinge
SLIT_Y = (AX_Y + LOOP_DY - 1.4,    # |y| of the block's floor slit; its outer side flush with the USB-C opening's, which
          STACK_Y_BACK - XM_BACK_Y + XM_USB_YC + PLUG_T / 2)  # it meets in the right block

PRINT_UP = {}
HOLE_REASONS: dict = {}
FASTENERS: list = []
BORES: list = []
BONDS: list = []
OVERLAPS: set = set()
CABLES: list = []
SOCKETS: dict = {}


# ---------------------------------------------------------------------------------------------------- helpers
def box(x0, x1, y0, y1, z0, z1):
    """An axis-aligned box between two corners (in either order)."""
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))


def _frame(origin, z):
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.cross(z, [1, 0, 0] if abs(z[0]) < 0.9 else [0, 1, 0])
    return Location(Plane(origin=tuple(map(float, origin)), x_dir=tuple(map(float, x)), z_dir=tuple(map(float, z))))


def cyl(p0, axis, r, length):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return _frame(np.asarray(p0, float) + axis * length / 2, axis) * Cylinder(r, length)


def xz_profile(pts, y_face, thickness, radius=0.0, toward=-1):
    """A profile drawn in the x-z plane, extruded from y = y_face by `thickness` (toward -y, or +y)."""
    face = Polygon(*[(float(x), float(z)) for x, z in pts])
    if radius:
        face = fillet(face.vertices(), radius)
    pl = Plane(origin=(0, y_face, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0))     # local (u, v) -> (x, z)
    # the direction is given explicitly: extrude() otherwise follows the face's normal, which flips with the order
    # the outline's points are listed in
    return extrude(pl * face, amount=thickness, dir=(0, float(toward), 0))


def yz_profile(pts, x0, length, radius=0.0):
    """A profile drawn in the y-z plane (front view), extruded along +x from x0."""
    face = Polygon(*[(float(y), float(z)) for y, z in pts])
    if radius:
        face = fillet(face.vertices(), radius)
    return extrude(Plane(origin=(x0, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * face, amount=length, dir=(1, 0, 0))


def arc_band(r0, r1, z0, z1, y_max):
    """The plan-view band between radii r0 < r1 about the lens's axis (x = -R_LENS, y = 0), z0..z1, |y| <= y_max."""
    h = z1 - z0
    ring = Pos(-R_LENS, 0, z0 + h / 2) * (Cylinder(r1, h) - Cylinder(r0, h))
    return ring & box(-62, 40, -y_max, y_max, z0 - 1, z1 + 1)


def dip(y, cap=None):
    """How far the lens's top edge lies under LENS_Z1 at front-view |y| (capped for the brow bar)."""
    d = float(np.interp(abs(y), DIP_Y, DIP_Z))
    return min(d, cap) if cap is not None else d


def front_prism(lower, upper, y_max, n=81):
    """The region between two curves z = lower(y) and z = upper(y), |y| <= y_max, seen from the front, extruded through
    the whole depth: intersected with a band round the lens's axis it gives a part that follows the lens's top edge.
    Polylines, not splines: they follow the measured dip without overshooting it, and their flat faces' edges are
    permitted by the edge check."""
    ys = np.linspace(-y_max, y_max, n)
    pts = [(float(y), float(upper(y))) for y in ys] + [(float(y), float(lower(y))) for y in ys[::-1]]
    return yz_profile(pts, -60.0, 110.0)


def vedge(solid, x, y):
    """The vertical edge of a solid nearest (x, y)."""
    return min(solid.edges().filter_by(Axis.Z), key=lambda e: math.hypot(e.center().X - x, e.center().Y - y))


def mirror_y(solid):
    return solid.mirror(Plane.XZ)


def reason(key, point, why):
    HOLE_REASONS.setdefault(key, []).append((tuple(map(float, point)), why))


def maker_holes(key, solid, why="the maker's own hole in a bought part"):
    """Every hole of a bought part's model (found by the hole check's own rule) is explained: its maker put it there."""
    from checks.common import cylinders, merge_holes
    for h in merge_holes(cylinders(solid)):
        reason(key, h.point, why)


def bore(key, tool, why):
    BORES.append(Bore(key, tool, why))
    return tool


VENDOR = ROOT / "vendor"
LOADED: set[str] = set()


def vendor_model(rel, keep=None):
    """A vendor STEP file's solids; keep(solid) -> bool picks some of them."""
    src = VENDOR / rel
    LOADED.add(f"vendor/{rel}")
    solids = [so for so in import_step(str(src)).solids() if keep is None or keep(so)]
    return solids[0] if len(solids) == 1 else Compound(children=solids)


def placed_model(rel, origin, x_dir, z_dir, trim_z=None):
    """A vendor model turned into place: its own x and z axes along x_dir and z_dir, its origin at `origin`. trim_z:
    only the part of it above that model z is kept (leads cut short at assembly)."""
    m = vendor_model(rel)
    if trim_z is not None:
        bb = m.bounding_box()
        m = m & box(bb.min.X - 1, bb.max.X + 1, bb.min.Y - 1, bb.max.Y + 1, trim_z, bb.max.Z + 1)
    return Location(Plane(origin=tuple(map(float, origin)), x_dir=x_dir, z_dir=z_dir)) * m


# the power switch: ECE ESP1010 (reichelt SS ESP101), from ECE's ESP-series drawing (reichelt's DS_ESP_SERIE.pdf, a
# scan, read 2026-11-06)
ESP_L, ESP_T, ESP_H = 10.0, 2.5, 4.5   # the housing: length (the slide's direction), thickness, height without its feet
ESP_FOOT = 0.5                          # the two feet under its ends, 1 mm long
ESP_SLIDER = 8.4                        # the slider on its top face; it travels 1.6 mm (10 - 8.4)
ESP_KNOB = (2.3, 1.5)                   # the knob: length along the slide, height over the housing's top face
ESP_PIN = 2.0                           # its pins cut to 2 mm for the wires (5 mm as sold), 2.54 mm apart
SW_SINK = 0.3                           # the housing's top face this far under the wall's outer face: the knob stands
                                        # 1.2 mm out


def esp1010():
    """The power switch, an ECE ESP1010 subminiature slide switch (reichelt SS ESP101), drawn from ECE's drawing: the
    housing and its two feet, the slider at the middle of its travel with its knob, three pins at 2.54 mm cut to 2 mm.
    Its own frame: x along the slide, z out of the face the knob stands on (the pins toward -z), origin on that face."""
    hl, ht = ESP_L / 2, ESP_T / 2
    sw = box(-hl, hl, -ht, ht, -ESP_H, 0.0)
    for x0 in (-hl, hl - 1.0):
        sw = sw + box(x0, x0 + 1.0, -ht, ht, -ESP_H - ESP_FOOT, -ESP_H + 0.01)
    s, (k, kh) = ESP_SLIDER / 2, ESP_KNOB
    sw = sw + xz_profile([(-s, -0.01), (s, -0.01), (s, 0.6), (k / 2, 1.05), (k / 2, kh), (-k / 2, kh), (-k / 2, 1.05),
                          (-s, 0.6)], ht - 0.1, ESP_T - 0.2)
    for x in (-2.54, 0.0, 2.54):
        sw = sw + box(x - 0.3, x + 0.3, -0.25, 0.25, -ESP_H - ESP_FOOT - ESP_PIN, -ESP_H + 0.01)
    return sw


def xiao_model():
    """Seeed's XIAO ESP32-S3 Sense without its stock camera and flex (the OV5640 module takes their place), turned
    into the right block: the boards upright along x, the XIAO's back toward the head (+y here), the expansion board
    outward, the USB-C down. Model x -> frame -z, model z -> frame -x, so model y -> frame -y."""
    def board_part(so):
        b = so.bounding_box()
        return not (b.min.X > -2.3 and b.max.Y > 6.0)          # the camera, its flex plate and stiffener
    m = vendor_model(XIAO_STEP, board_part)
    o = (STACK_XC + XM_MID_Z, -STACK_Y_BACK + XM_BACK_Y, STACK_TZ)
    return Location(Plane(origin=o, x_dir=(0, 0, -1), z_dir=(-1, 0, 0))) * m


# ---------------------------------------------------------------------------------------------------- links and items
@dataclass
class Item:
    name: str
    solid: object
    color: tuple
    printable: bool = False
    mass_g: float = 0.0
    bom: str = ""
    geo: str = "cad"          # cad | datasheet (drawn from a maker's dimensions)
    notes: str = ""


@dataclass
class Link:
    name: str
    parent: str | None
    joint: str | None
    origin: tuple
    axis: tuple
    limit: tuple
    items: list = field(default_factory=list)

    def add(self, name, solid, color, printable=False, mass=None, density=PLA, bom="", geo="cad", notes=""):
        if not getattr(solid, "_wrapped", None) or solid.volume <= 0:
            raise ValueError(f"{self.name}/{name}: the solid came out empty")
        m = mass if mass is not None else solid.volume * density
        self.items.append(Item(name, solid, tuple(color), printable, float(m), bom, geo, notes))
        return name


COL = {"frame": (0.16, 0.17, 0.19, 1), "accent": (0.95, 0.55, 0.12, 1), "lens": (0.55, 0.75, 0.9, 0.35),
       "pcb": (0.1, 0.35, 0.2, 1), "metal": (0.75, 0.75, 0.78, 1), "black": (0.05, 0.05, 0.05, 1),
       "cell": (0.75, 0.7, 0.55, 1), "red": (0.9, 0.1, 0.1, 1), "pad": (0.85, 0.85, 0.8, 1),
       "cable": (0.12, 0.12, 0.12, 1), "camera": (0.08, 0.08, 0.1, 1)}

links: dict[str, Link] = {}
order: list[str] = []


def link(name, parent=None, joint=None, origin=(0, 0, 0), axis=(0, 0, 1), limit=(0, 0)):
    links[name] = Link(name, parent, joint, origin, axis, limit)
    order.append(name)
    return links[name]


# ---------------------------------------------------------------------------------------------------- the front frame
def lens_slot_tool(y_max, z0, z1):
    return arc_band(R_LENS - T_LENS - SLOT, R_LENS + SLOT, z0, z1, y_max)


def lens_outline():
    """The lens seen from the front (y, z): the top edge dipping toward the tips (measured), the tips' lower corners, a
    bottom that sweeps up toward the tips and the nose notch (estimates). The tips themselves are cut radially."""
    y1 = LENS_Y + 2.0
    top = [(float(y), LENS_Z1 - dip(y)) for y in np.linspace(-y1, y1, 81)]
    right = [(y1, TIP_Z0), (LENS_Y - 8, -24.0), (LENS_Y - 22, LENS_Z0 + 2.5), (NOSE_W0 / 2 + 18, LENS_Z0),
             (NOSE_W0 / 2, LENS_Z0), (NOSE_W1 / 2, NOSE_TOP)]
    return top + right + [(-y, z) for y, z in reversed(right)]


def lens_face():
    """The outline as a face, its corners rounded: the bottom's outer ones 6 mm, the nose notch's 3 mm at its top and
    2 mm where it meets the bottom edge."""
    face = Polygon(*[(float(y), float(z)) for y, z in lens_outline()])
    face = fillet([v for v in face.vertices() if 20 < abs(v.X) < LENS_Y and v.Y < LENS_Z0 + 3], 8.0)
    face = fillet([v for v in face.vertices() if abs(abs(v.X) - NOSE_W1 / 2) < 0.01 and abs(v.Y - NOSE_TOP) < 0.01],
                  NOSE_R_TOP)
    return fillet([v for v in face.vertices() if abs(abs(v.X) - NOSE_W0 / 2) < 0.01 and abs(v.Y - LENS_Z0) < 0.01],
                  NOSE_R_FOOT)


def build_lens():
    # the tips are radial, at TIP_DEG either side of the centre line
    a = math.radians(TIP_DEG)
    wedge = extrude(Plane.XY.offset(LENS_Z0 - 1) * Polygon(
        (-R_LENS, 0.0), (-R_LENS + 200 * math.cos(a), 200 * math.sin(a)), (-R_LENS + 200 * math.cos(a), -200 * math.sin(a))),
        amount=LENS_Z1 - LENS_Z0 + 2, dir=(0, 0, 1))
    shell = arc_band(R_LENS - T_LENS, R_LENS, LENS_Z0, LENS_Z1 + 1, LENS_Y + 0.5) & wedge
    prism = extrude(Plane(origin=(-60, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * lens_face(), amount=80, dir=(1, 0, 0))
    return shell & prism


BRIDGE_X = (-9.6, -2.8)            # the nose bridge's back and front faces (1.2 mm behind the lens)
BRIDGE_LEG = ((1.0, -5.6), (4.6, -13.6))     # a leg's inner face, (y, z), from the crotch down (left leg)


def bridge_outline():
    """The nose bridge seen from the front (y, z): a post from the brow bar that splits into two legs (an inverted V
    the nose sits in)."""
    left = [(3.2, BROW_Z0 + 0.5), (3.2, -2.0), (7.6, -12.5), BRIDGE_LEG[1], BRIDGE_LEG[0]]
    return left + [(-y, z) for y, z in reversed(left)]


def nose_pad_outline(t0=1.5, t1=8.0, thick=1.5):
    """A stick-on pad on the left leg's inner face (y, z): from t0 to t1 mm down the face, `thick` mm thick."""
    (y0, z0), (y1, z1) = BRIDGE_LEG
    u = np.array([y1 - y0, z1 - z0]) / math.hypot(y1 - y0, z1 - z0)
    n = np.array([u[1], -u[0]])                                     # toward the nose: -y, and down
    p0, p1 = np.array([y0, z0]) + t0 * u, np.array([y0, z0]) + t1 * u
    return [tuple(p0), tuple(p1), tuple(p1 + thick * n), tuple(p0 + thick * n)]


def slot_lead_in(d=1.0, dy=1.0):
    """A vertical prism that chamfers the left tip slot's rear edge at the block's inner face: from d mm behind the
    edge on the face to the slot's rear wall dy mm in."""
    r = R_LENS - T_LENS - SLOT
    x_r = -R_LENS + math.sqrt(r ** 2 - BLK_Y0 ** 2)
    q1 = np.array([x_r - d, BLK_Y0])
    y2 = BLK_Y0 + dy
    q2 = np.array([-R_LENS + math.sqrt(r ** 2 - y2 ** 2), y2])
    u = (q2 - q1) / np.linalg.norm(q2 - q1)
    pts = [q1 - 0.3 * u, q2 + 0.3 * u, np.array([x_r + 0.5, BLK_Y0 - 0.3])]
    face = Polygon(*[(float(x), float(y)) for x, y in pts])
    # up to the slot's own roof (the same front-view outline the slot is cut with, so their faces match)
    return extrude(Plane(origin=(0, 0, TIP_Z0 - 1)) * face, amount=60, dir=(0, 0, 1)) & slot_roof()


def slot_roof():
    """Below the lens's top edge plus 0.3 mm, seen from the front, as far out as just past the tips: what the lens's
    channel and tip slots are cut within."""
    y_tip = LENS_Y + SLOT + 0.05
    return front_prism(lambda y: -40.0, lambda y: GROOVE_TOP - dip(y), y_tip)


def port_tool():
    """The left block's port for the battery lead: a tunnel through the inner wall at the groove's height, a sector of
    the plan round the lens's axis out to the groove's bottom (short of the lens's tip slot). It starts on the bar, before
    the block, and reaches well inside the block's inner face, so every edge it leaves on that face is blunt (a cut
    whose face meets the block's flat inner face at a slant leaves a knife edge)."""
    r1 = R_LENS - BROW_IN + WIRE_DEPTH
    th0 = math.asin(BLK_Y0 / r1) - math.radians(1.0)
    th1 = math.radians(80.0)                                  # (the box below ends it)
    z0, z1 = WIRE_Z0 - DIP_BAR - 0.3, WIRE_Z1 - DIP_BAR + 0.3   # the groove's height where it meets the block, 0.3
    #                                                           mm larger: no sliver between their faces
    wedge = extrude(Plane.XY.offset(z0) * Polygon(
        (-R_LENS, 0.0), (-R_LENS + 200 * math.cos(th0), 200 * math.sin(th0)),
        (-R_LENS + 200 * math.cos(th1), 200 * math.sin(th1))), amount=z1 - z0, dir=(0, 0, 1))
    # through the inner wall, it ends on a plane square to the wall, where the groove's bottom meets the block's inner
    # face: the arc ran on through the wall and met that face at 45 deg, a knife edge (0.18 mm)
    x_c = -R_LENS + math.sqrt(r1 ** 2 - (BLK_Y0 + WALL) ** 2)
    keep = box(BLK_X1 - 16.0, 0.0, 0.0, BLK_Y0, z0 - 1, z1 + 1) + box(BLK_X1 - 16.0, x_c, BLK_Y0, BLK_Y1 - WALL - 0.6,
                                                                       z0 - 1, z1 + 1)
    return arc_band(65.0, r1, z0, z1, 90.0) & wedge & keep


def block_plan(z0, z1):
    """The left block's outline as a prism z0..z1: the outer front corner rounded BLK_R_OUT, the inner front and the
    outer back ones BLK_R (the inner back one meets the hinge's webs)."""
    b = box(BLK_X0, BLK_X1, BLK_Y0, BLK_Y1, z0, z1)
    b = fillet(vedge(b, BLK_X1, BLK_Y1), BLK_R_OUT)
    b = fillet(vedge(b, BLK_X1, BLK_Y0), BLK_R_IN)
    b = fillet(vedge(b, BLK_X0, BLK_Y1), BLK_R)
    return b


def block_body():
    """One block, built for the left (y > 0) and mirrored for the right. Open at the top, where its lid sits on the
    walls; its inner wall is thicker by the lens's tip, which its slot holds; the hinge's two frame knuckles stand on
    webs from the solid back wall."""
    outer = block_plan(BLK_Z0, BLK_Z1 - LID_T)
    # the bottom's edges, 0.8 mm like the lid's top: a radius over the inner front corner's (BLK_R_IN, 0.9) collapses
    # to a point there and left two zero-area triangles in the print file
    outer = fillet(outer.faces().sort_by(Axis.Z)[0].edges(), 0.8)
    inner = (box(BLK_X0 + WALL, TIP_WALL_X, BLK_Y0 + WALL, BLK_Y1 - WALL, BLK_Z0 + WALL, BLK_Z1 + 1)
             + box(TIP_WALL_X - 0.01, BLK_X1 - WALL, BLK_Y0 + TIP_WALL, BLK_Y1 - WALL, BLK_Z0 + WALL, BLK_Z1 + 1))
    inner = fillet(vedge(inner, BLK_X1, BLK_Y1), BLK_R_OUT - WALL)                      # an even wall round the corner
    body = outer - inner
    # the front corner is solid from the floor up to the camera's height: the lens's tip slots into it (the right
    # block's camera stands on it)
    body = body + box(STACK_X1 + 0.2, BLK_X1 - WALL + 0.01, BLK_Y0 + WALL - 0.6, BLK_Y1 - WALL + 0.01,
                      BLK_Z0 + WALL - 0.6, CAM_Z - CAM_W / 2 - 0.15)
    # beside the camera, inboard of it, the corner goes on up 1 mm over the lens's tip: the jaw its slot's roof is in
    jaw_top = LENS_Z1 - dip(BLK_Y0 + WALL - 0.6) + 0.3 + 1.0       # 1 mm over the slot's roof where the lens is highest
    if jaw_top > CAM_Z - CAM_W / 2 - 0.15:
        body = body + box(STACK_X1 + 0.2, BLK_X1 - WALL + 0.01, BLK_Y0 + WALL - 0.6, CAM_Y - CAM_W / 2 - 0.15,
                          BLK_Z0 + WALL - 0.6, jaw_top)
    for z0, z1 in (KN_BOT, KN_TOP):
        body = body + cyl((AX_X, AX_Y, z0), (0, 0, 1), KN_R, z1 - z0) + box(AX_X, BLK_X0 + WALL, AX_Y - KN_R,
                                                                          AX_Y + KN_R, z0, z1)
    return body + leg_body()


def leg_body():
    """The end piece under the block's inner front corner, round the lens's tip down to its lower corner (the tip slot
    is cut through it, open at its foot). Flush with the block's front and inner faces, its inner front edge rounded as
    the block's; its outer front and inner rear edges are left square, so the block's bottom rounding ends on a flat
    face there (a rounded one tangent to the block's face left a crease). It reaches 1 mm up into the block's floor,
    past that rounding."""
    leg = box(LEG_X0, BLK_X1, BLK_Y0, LEG_Y1, TIP_Z0, BLK_Z0 + 1.0)
    leg = fillet(vedge(leg, BLK_X1, BLK_Y0), BLK_R_IN)
    leg = fillet(vedge(leg, LEG_X0, LEG_Y1), 1.5)
    return fillet(leg.faces().sort_by(Axis.Z)[0].edges(), 0.8)                         # its foot's edges


def build_frame():
    L = link("frame_link")
    # the brow bar follows the lens's top edge down toward the tips (to DIP_BAR), 3.2 mm under it to 2.3 mm over it
    yb = BLK_Y0 + 1.0                                     # into the blocks' inner walls only
    bar = arc_band(R_LENS - BROW_IN, R_LENS + BROW_OUT, -20, 40, yb) & front_prism(
        lambda y: BROW_Z0 - dip(y, DIP_BAR), lambda y: BROW_Z1 - dip(y, DIP_BAR), yb)
    # nose bridge: a post down from the bar, behind the lens, that splits into two legs; the nose pads stick on the
    # legs' inner faces
    face = Polygon(*[(float(y), float(z)) for y, z in bridge_outline()])
    face = fillet([v for v in face.vertices() if v.Y < -5.0], 0.6)      # the crotch and the legs' ends
    bridge = extrude(Plane(origin=(BRIDGE_X[0], 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * face,
                     amount=BRIDGE_X[1] - BRIDGE_X[0], dir=(1, 0, 0))
    blk_l = block_body()
    front = bar + bridge + blk_l + mirror_y(blk_l)
    # the lens's channel along the bar, and the slots its tips sit in, through each block's inner wall and open at the
    # block's bottom: the lens goes in from below, its tips first
    # the lens's channel along the bar and its tips' slots in the blocks are one cut: the lens's sheet, its top edge
    # 0.3 mm higher, swept down through the bottom (the lens goes in from below)
    y_tip = LENS_Y + SLOT + 0.05                    # just past the tip
    a = math.radians(TIP_DEG + 0.5)                 # ended radially, 0.5 deg past the tips, as the lens is
    ends = extrude(Plane.XY.offset(-41) * Polygon((-R_LENS, 0.0), (-R_LENS + 200 * math.cos(a), 200 * math.sin(a)),
                                                  (-R_LENS + 200 * math.cos(a), -200 * math.sin(a))), amount=82, dir=(0, 0, 1))
    tip_slot = lens_slot_tool(y_tip, -40, 40) & slot_roof() & ends
    front = front - bore("frame_link/front_frame", tip_slot, "the lens's channel and its tips' slots")
    # a lead-in at each tip slot's rear edge: the lens meets the block's inner face at 34 deg, which left a knife edge
    for s in (1, -1):
        lead = slot_lead_in()
        front = front - bore("frame_link/front_frame", mirror_y(lead) if s < 0 else lead,
                             "lead-in at the lens slot's mouth")
    # the battery lead's open groove along the bar's rear face, and its ports into both blocks
    wire = arc_band(R_LENS - BROW_IN - 1.0, R_LENS - BROW_IN + WIRE_DEPTH, -20, 40, BLK_Y0) & front_prism(
        lambda y: WIRE_Z0 - dip(y, DIP_BAR), lambda y: WIRE_Z1 - dip(y, DIP_BAR), BLK_Y0)
    front = front - bore("frame_link/front_frame", wire, "cable groove: battery lead (open, pressed in)")
    for s in (1, -1):
        # the groove goes on into the block through a window in its inner wall (about 7 x 2 mm, closed above: the
        # wires are threaded through end first): a sector of the groove's band, so its faces meet the bar square (a
        # flat cut across the bar's slanting faces left slivers)
        port = port_tool()
        front = front - bore("frame_link/front_frame", mirror_y(port) if s < 0 else port,
                             "cable: battery lead into the block (a window through the inner wall: threaded end first)")
        slit = box(BLK_X0 - 1, AX_X + LOOP_R + ENTRY_HW, s * SLIT_Y[0], s * SLIT_Y[1], BLK_Z0 - 1, BLK_Z0 + WALL + 0.5)
        front = front - bore("frame_link/front_frame", slit, "cable: the hinge loop into the block (a slit open to the back)")
        opening = box(BLK_X0 + WALL, BLK_X1 - WALL, s * (BLK_Y0 + WALL), s * (BLK_Y1 - WALL), BLK_Z0 + WALL, BLK_Z1 + 1)
        BORES.append(Bore("frame_link/front_frame", opening, "the block's top opening: the electronics go in, the lid closes it"))
    # right block (y < 0): camera window, LED, look button, USB-C, vents
    cam = cyl((BLK_X1 - WALL - 0.5, -CAM_Y, CAM_Z), (1, 0, 0), 4.0, WALL + 1.0)
    front = front - bore("frame_link/front_frame", cam, "camera window (the OV5640 looks through it, past the lens's tip)")
    front = front - bore("frame_link/front_frame", cyl((BLK_X1 - WALL - 0.5, -LED_Y, LED_Z), (1, 0, 0), 1.55, WALL + 1.0),
                         "recording LED (3 mm), seen from the front")
    front = front - bore("frame_link/front_frame", cyl((BTN_X, -(BLK_Y1 - WALL - 0.5), BTN_Z), (0, -1, 0), 1.9, WALL + 1.0),
                         "the look button's plunger")
    usb_y = STACK_Y_BACK - XM_BACK_Y + XM_USB_YC
    usb = box(STACK_XC - PLUG_W / 2, STACK_XC + PLUG_W / 2, -usb_y - PLUG_T / 2, -usb_y + PLUG_T / 2, BLK_Z0 - 1,
              BLK_Z0 + WALL + 0.5)
    front = front - bore("frame_link/front_frame", usb, "USB-C: charging, flashing and the wired webcam mode")
    for k in range(3):
        v = box(STACK_XC - 6.0 + 4.5 * k, STACK_XC - 4.0 + 4.5 * k, -BLK_Y1 - 1, -BLK_Y1 + WALL + 0.5, 4.0 - BLK_DZ, 10.5 - BLK_DZ)
        front = front - bore("frame_link/front_frame", v, "vent: warm air out of the electronics block, sound in to the mic")
    # printed holders instead of tape: ribs on the inner and outer walls hold the XIAO's boards between them (the lid
    # above, its USB-C in the floor's opening), clear of the vents and of the battery lead's path; a ledge under the
    # camera module
    for x0 in (STACK_X0 + 1.3, STACK_X1 - 2.3):
        front = front + box(x0, x0 + 1.0, -(BLK_Y1 - WALL) - 0.01, -(STACK_Y_BACK + STACK_T + 0.1), 11.0 - BLK_DZ, 21.0 - BLK_DZ)
    rib_z = (WIRE_Z1 - DIP_BAR + 1.0 - BLK_DZ, WIRE_Z0 - 0.4 - BLK_DZ)   # behind the lead's way down from its port
    for x0 in (STACK_X0 + 1.0, STACK_X0 + 8.3):      # clear of the battery lead coming down further forward
        front = front + box(x0, x0 + 1.0, -(BLK_Y0 + WALL) + 0.01, -(STACK_Y_BACK - 0.1), *rib_z)
    # left block (y > 0): the power switch sits in a window through the outer wall, its housing SW_SINK under the
    # wall's face, pushed in from outside until its feet meet two stops. The stops end two plates that stand off the
    # wall either side of it; the plates' tops slope back up to the wall, so they print upside down without support
    y_stop = BLK_Y1 - SW_SINK - ESP_H - ESP_FOOT        # the feet's plane
    yw = BLK_Y1 - WALL + 0.01                           # into the wall
    zb, zt = SW_Z - 3.0, SW_Z + 3.0
    y_in = y_stop - 1.2                                 # the plates' and stops' inner end
    plate = [(yw, zb), (y_in, zb), (y_in, zt), (yw, zt + 1.2 * (yw - y_in))]        # the top's slope: 50 deg
    stop = [(y_stop - 0.05, zb), (y_in, zb), (y_in, zt), (y_stop - 0.05, zt)]     # flat: a slope left a thin edge
    for s in (-1, 1):
        x_end = SW_X + s * ESP_L / 2
        front = front + yz_profile(plate, min(x_end + s * 0.2, x_end + s * 1.2), 1.0)
        front = front + yz_profile(stop, min(x_end + s * 0.3, x_end - s * 1.0), 1.3)
    win = box(SW_X - ESP_L / 2 - 0.2, SW_X + ESP_L / 2 + 0.2, y_stop - 0.05, BLK_Y1 + 1,
              SW_Z - ESP_T / 2 - 0.2, SW_Z + ESP_T / 2 + 0.2)
    front = front - bore("frame_link/front_frame", win, "power switch: its housing in the outer wall, the knob out")
    # hinge pins: inserts in the top knuckles (melted in from above), clearance and a counterbore for the screw's head
    # in the bottom ones (the screw goes in from below)
    ins = insert_data("ruthex M2-0.4-4")
    for s in (1, -1):
        ax = (AX_X, s * AX_Y)
        front = front - cyl((ax[0], ax[1], KN_TOP[1] - ins["length"] - 0.6), (0, 0, 1), ins["hole"] / 2, ins["length"] + 0.7)
        pin = screw_data(*PIN)
        front = front - cyl((ax[0], ax[1], KN_BOT[0] - 0.2), (0, 0, 1), pin["clear"] / 2, KN_BOT[1] - KN_BOT[0] + 0.4)
        front = front - cyl((ax[0], ax[1], KN_BOT[0] - 0.5), (0, 0, 1), pin["head_d"] / 2 + 0.3, PIN_SEAT - KN_BOT[0] + 0.5)
    L.add("front_frame", front, COL["frame"], printable=True)
    PRINT_UP["frame_link/front_frame"] = "-z"       # printed upside down: the brow bar's top on the bed

    lens = build_lens()
    L.add("lens", lens, COL["lens"], density=PC, bom="lens", geo="datasheet",
          notes="Oakley Sutro Lite replacement lens, clear, aftermarket (amazon.de B09MS14T6X), polycarbonate: bought "
                "(top edge, wrap, tips and nose notch from the FBZ Lite frame; its outline below that and its "
                "thickness estimated until one is measured)")
    BONDS.append(("frame_link/lens", "frame_link/front_frame", "slid up into the brow channel and the blocks' tip slots "
                  "from below; held by friction, as in the FBZ Lite"))

    # lids: a cap on the walls' tops, the block's outline, with two tabs that press against the front and back walls
    for s_, nm in ((1, "lid_L"), (-1, "lid_R")):
        lid = block_plan(BLK_Z1 - LID_T, BLK_Z1)
        lid = fillet(lid.faces().sort_by(Axis.Z)[-1].edges(), 0.8)
        # the back tab mid-wall; the front one by the inner wall, clear of the button and the corner's rounding
        for xa, xb, ya, yb_ in ((BLK_X0 + WALL + 0.15, BLK_X0 + WALL + 1.15, BLK_Y0 + TIP_WALL + 1.5, BLK_Y0 + TIP_WALL + 6.5),
                                (BLK_X1 - WALL - 1.15, BLK_X1 - WALL - 0.15, BLK_Y0 + TIP_WALL + 0.2, BLK_Y0 + TIP_WALL + 3.6)):
            lid = lid + box(xa, xb, ya, yb_, BLK_Z1 - LID_T - 2.5, BLK_Z1 - LID_T)
        if s_ < 0:
            lid = mirror_y(lid)
        L.add(nm, lid, COL["accent"], printable=True)
        PRINT_UP[f"frame_link/{nm}"] = "-z"              # its top on the bed
        BONDS.append((f"frame_link/{nm}", "frame_link/front_frame", "press fit: two tabs inside the block's opening"))

    # ------------------------------------------------ bought parts in the frame
    # XIAO ESP32-S3 Sense (Seeed's model: boards, USB-C, connectors), the camera module folded forward on its flex
    xiao = xiao_model()
    maker_holes("frame_link/xiao_stack", xiao, "the maker's own hole: a via, a castellation or a connector's")
    L.add("xiao_stack", xiao, COL["pcb"], mass=5.0, bom="xiao", geo="cad",
          notes="XIAO ESP32-S3 Sense with its expansion board (PDM mic, microSD, camera connector), from Seeed's model; "
                "the stock camera left out")
    camm = box(CAM_X1 - CAM_D, CAM_X1, -CAM_Y - CAM_W / 2, -CAM_Y + CAM_W / 2, CAM_Z - CAM_W / 2, CAM_Z + CAM_W / 2)
    barrel = cyl((CAM_X1, -CAM_Y, CAM_Z), (1, 0, 0), CAM_LENS_R, CAM_LENS_L)
    L.add("camera", camm + barrel, COL["camera"], mass=1.5, bom="camera", geo="datasheet",
          notes="Seeed OV5640 autofocus camera for the XIAO ESP32-S3 Sense, its flex folded 90 deg from the expansion "
                "board's connector so that it looks forward")
    BONDS.append(("frame_link/xiao_stack", "frame_link/front_frame", "between printed ribs on the block's inner and "
                  "outer walls, its USB-C in the floor's opening, the lid 0.15 mm above it"))
    BONDS.append(("frame_link/camera", "frame_link/front_frame", "on a printed ledge, its barrel in the front wall's "
                  "window, the walls either side; a drop of CA glue; its flex in the expansion board's connector"))
    led = placed_model("kicad/packages3D/LED_D3.0mm.step", (BLK_X1 - 8.3, -LED_Y, LED_Z - 1.27), (0, 0, 1), (1, 0, 0),
                       trim_z=0.95)              # its tip flush with the front face; the leads cut to 2 mm
    maker_holes("frame_link/led", led)
    L.add("led", led, COL["red"], mass=0.15, bom="led", geo="cad", notes="3 mm red diffused LED (KiCad's model)")
    BONDS.append(("frame_link/led", "frame_link/front_frame", "pressed into its hole, a drop of CA glue"))
    btn = placed_model("kicad/packages3D/SW_PUSH_6mm_H5mm.step", (BTN_X - 3.15, BLK_Y1 - WALL - 4.1, BTN_Z - 2.25),
                       (1, 0, 0), (0, 1, 0), trim_z=-1.0)     # its cover against the wall, the plunger through
    btn = mirror_y(btn)
    maker_holes("frame_link/button", btn)
    L.add("button", btn, COL["black"], mass=0.3, bom="button", geo="cad",
          notes="6 x 6 mm tactile switch, 5 mm tall, THT (generic, reichelt TASTER 9302; KiCad's model), on the "
                "right block's outer wall")
    BONDS.append(("frame_link/button", "frame_link/front_frame", "a drop of CA glue on the block's outer wall, the "
                  "XIAO's front edge behind it"))
    # in the left block's outer wall, its knob outward; it slides along x
    swb = Location(Plane(origin=(SW_X, BLK_Y1 - SW_SINK, SW_Z), x_dir=(1, 0, 0), z_dir=(0, 1, 0))) * esp1010()
    L.add("switch", swb, COL["black"], mass=0.3, bom="switch", geo="datasheet",
          notes="ECE ESP1010 subminiature slide switch, SPDT (reichelt SS ESP101), in a window through the left block's "
                "outer wall, its knob 1.2 mm out; drawn from ECE's dimensioned drawing")
    BONDS.append(("frame_link/switch", "frame_link/front_frame", "pushed into the outer wall's window from outside (its "
                  "wires soldered first and fed in) until its feet meet the printed stops; a drop of CA glue at the "
                  "window's edge"))
    for s in (1, -1):
        npd = yz_profile([(s * y, z) for y, z in nose_pad_outline()], BRIDGE_X[0] + 0.5, BRIDGE_X[1] - BRIDGE_X[0] - 1.0)
        L.add(f"nose_pad_{'L' if s > 0 else 'R'}", npd, COL["pad"], mass=0.2, bom="nose pads", geo="datasheet",
              notes="stick-on silicone nose pad (1.5 mm), on the bridge leg's inner face")
        BONDS.append((f"frame_link/nose_pad_{'L' if s > 0 else 'R'}", "frame_link/front_frame", "self-adhesive"))
    # hinge-pin screws and inserts (left and right): recorded for the fastener check
    for s, sd in ((1, "L"), (-1, "R")):
        ins_top = (AX_X, s * AX_Y, KN_TOP[1])
        model = _frame(ins_top, (0, 0, 1)) * vendor_model("drawn/ruthex-rx-m2x4.step")   # top face up
        L.add(f"insert_{sd}", model, (0.8, 0.65, 0.2, 1), density=BRASS, bom="insert ruthex M2-0.4-4", geo="cad",
              notes="ruthex RX-M2x4, melted into the top knuckle from above, flush")
        OVERLAPS.add((f"insert_{sd}", "front_frame"))
        sdd = screw_data(*PIN)
        start = (AX_X, s * AX_Y, PIN_SEAT)                        # on the counterbore's floor, pointing up
        head = cyl((start[0], start[1], start[2] - sdd["head_h"]), (0, 0, 1), sdd["head_d"] / 2, sdd["head_h"])
        shank = cyl((start[0], start[1], start[2]), (0, 0, 1), sdd["d"] / 2 * 0.98, PIN[2])
        L.add(f"hinge_screw_{sd}", head + shank, COL["metal"], density=STEEL, bom="screw M2 x 10", geo="cad",
              notes="DIN 84 (ISO 1207) M2 x 10 slotted cheese head (owned): the hinge pin, in from below, its head in the "
                    "bottom knuckle's counterbore")
        FASTENERS.append(Fastener(f"hinge_screw_{sd}", PIN[0], PIN[1], float(PIN[2]), start, (0.0, 0.0, 1.0),
                                  ["frame_link/front_frame"], "frame_link/front_frame",
                                  "insert", "ruthex M2-0.4-4", link="frame_link", inserted=f"frame_link/insert_{sd}"))
        OVERLAPS.add((f"hinge_screw_{sd}", f"insert_{sd}"))
    return L


# ---------------------------------------------------------------------------------------------------- temples


def temple_profile():
    """Side view (x, z) of a temple in frame coordinates (open pose): the housing, then the earpiece. The ear bend is
    where the first layout's is: the hinge sits further back, so the straight part is shorter."""
    x0 = T_FRONT
    xa = x0 - HOUSING_L                 # housing ends
    xb = EAR_X                          # straight earpiece ends: the ear bend
    d = T_SHIFT
    return [(x0, T_Z1), (x0, T_Z0), (xa, T_Z0), (xa - 14, 9.0 - d), (xb, 9.0 - d), (xb - 24, -6.0 - d),
            (xb - 28, -3.5 - d), (xb - 3, 15.5 - d), (xa - 14, 16.0 - d), (xa, T_Z1)]


def build_temple(sd):
    s = 1 if sd == "L" else -1
    origin = (AX_X, s * AX_Y, 0.0)
    lim = (0.0, FOLD) if s > 0 else (-FOLD, 0.0)
    L = link(f"temple_{sd}_link", "frame_link", f"hinge_{sd}", origin, (0, 0, 1), lim)
    key = f"temple_{sd}_link/temple_{sd}"
    T = Location((-AX_X, -AX_Y, 0))

    def place(solid):
        """Built for the left in frame coordinates: into the link frame (origin on the hinge's axis), mirrored for
        the right."""
        solid = T * solid
        return mirror_y(solid) if s < 0 else solid

    def cut(body, tool, why):
        BORES.append(Bore(key, place(tool), why))
        return body - tool

    body = xz_profile(temple_profile(), T_Y_OUT, T_Y_OUT - T_Y_IN, radius=2.0)
    body = fillet(body.faces().sort_by(Axis.Y)[-1].edges(), 1.6)       # the outer face's edges, rounded
    body = body - box(-400, T_FRONT - HOUSING_L - 6, T_Y_IN - 1, T_Y_OUT - EAR_T, -40, 40)     # the earpiece, thinner
    knuckle = cyl((AX_X, AX_Y, KN_MID[0]), (0, 0, 1), KN_R, KN_MID[1] - KN_MID[0]) + box(
        T_FRONT - 0.5, AX_X, AX_Y - KN_R, AX_Y + KN_R, KN_MID[0], KN_MID[1])
    body = body + knuckle
    sdd = screw_data(*PIN)
    body = cut(body, cyl((AX_X, AX_Y, KN_MID[0] - 0.2), (0, 0, 1), sdd["clear"] / 2, KN_MID[1] - KN_MID[0] + 0.4),
               "the hinge pin (the frame's M2 x 10) turns in it")
    pk = box(CELL_X1 - CELL[0] - 0.5, POCKET_X1, T_Y_IN - 1, T_Y_OUT - T_WALL, T_Z0 + T_RIM, T_Z1 - T_RIM)
    body = cut(body, pk, "the pocket: open on the head side, closed by the cover")
    seat = box(CELL_X1 - CELL[0] - 1.1, POCKET_X1 + 0.6, T_Y_IN - 1, T_Y_IN + COVER_T, T_Z0 + T_RIM - 0.4,
               T_Z1 - T_RIM + 0.4)
    body = cut(body, seat, "the cover's seat")
    entry = box(LEAD_X - ENTRY_HW, LEAD_X + ENTRY_HW, T_Y_IN - 1, T_Y_IN + COVER_T + 4.0, T_Z0 - 1, T_Z0 + 1.5)
    body = cut(body, entry, "cable: the hinge loop into the pocket (a notch open below)")
    extra = []
    if sd == "R":
        ax0, ax1, az0, az1 = CELL_X1 - 36.0, CELL_X1 - 14.0, 4.0 - T_SHIFT, 18.0 - T_SHIFT
        ant = box(ax0, ax1, T_Y_OUT - T_WALL - 0.3, T_Y_OUT - T_WALL, az0, az1)
        extra.append(("antenna", ant, (0.8, 0.6, 0.2, 1), 0.4, "xiao",
                      "the XIAO's U.FL 2.4 GHz flex antenna, held against the outer wall by two printed lips"))
        # two lips along the antenna's top and bottom edges: the flex bows to snap in behind them
        yw = T_Y_OUT - T_WALL
        for zs in (1, -1):
            ze = az1 if zs > 0 else az0
            body = body + box(ax0 + 2, ax1 - 2, yw - 1.2, yw + 0.1, ze + zs * 0.4, ze + zs * 1.6) + box(
                ax0 + 2, ax1 - 2, yw - 1.2, yw - 0.4, ze - zs * 1.0, ze + zs * 0.5)
    else:
        cell = box(CELL_X1 - CELL[0], CELL_X1, T_Y_OUT - T_WALL - CELL[2], T_Y_OUT - T_WALL,
                   (T_Z0 + T_Z1) / 2 - CELL[1] / 2, (T_Z0 + T_Z1) / 2 + CELL[1] / 2)
        extra.append(("cell", cell, COL["cell"], 7.0, "battery", "502035 LiPo with protection board (amazon.de "
                      "B0CYT8JSSP, listed 350 mAh), pressed against the outer wall by the cover's spring tongue"))
        OVERLAPS.add(("cover_L", "cell"))        # the tongue's bump is drawn unbent: it bends by up to 1.3 mm
    cover = box(CELL_X1 - CELL[0] - 1.0, POCKET_X1 + 0.5, T_Y_IN, T_Y_IN + COVER_T, T_Z0 + T_RIM - 0.3,
                T_Z1 - T_RIM + 0.3)
    cover = fillet(cover.edges().filter_by(Axis.Y), 1.2)
    # a spring tongue in the cover, over the cell's middle: a U-shaped slot frees it, a bump at its tip presses the
    # cell (2.0 mm high: it bends 1.3 mm on a 6.0 mm cell, about 1.0 % strain in the PLA; on the thinnest 502035,
    # 4.5 mm, it still touches)
    tl, tw, tg, th = TONGUE
    tx1 = CELL_X1 - CELL[0] / 2 + tl / 2                      # the tip; the root is tl behind it
    tz = (T_Z0 + T_Z1) / 2
    slot = (box(tx1 - tl, tx1 + tg, T_Y_IN - 1, T_Y_IN + COVER_T + 1, tz + tw / 2, tz + tw / 2 + tg)
            + box(tx1 - tl, tx1 + tg, T_Y_IN - 1, T_Y_IN + COVER_T + 1, tz - tw / 2 - tg, tz - tw / 2)
            + box(tx1, tx1 + tg, T_Y_IN - 1, T_Y_IN + COVER_T + 1, tz - tw / 2 - tg, tz + tw / 2 + tg))
    cover = cover - slot
    BORES.append(Bore(f"temple_{sd}_link/cover_{sd}", place(slot), "the slot that frees the cover's spring tongue"))
    cover = cover + box(tx1 - 2.5, tx1 - 0.5, T_Y_IN + COVER_T - 0.01, T_Y_IN + COVER_T + th, tz - tw / 2 + 1,
                        tz + tw / 2 - 1)
    L.add(f"temple_{sd}", place(body), COL["frame"], printable=True)
    PRINT_UP[key] = "-y" if s > 0 else "+y"               # outer face on the bed (its side up is the head side)
    L.add(f"cover_{sd}", place(cover), COL["accent"], printable=True)
    PRINT_UP[f"temple_{sd}_link/cover_{sd}"] = "+y" if s > 0 else "-y"   # its head-side face on the bed
    BONDS.append((f"temple_{sd}_link/cover_{sd}", key, "snap fit into the pocket's seat"))
    for nm, solid, col, m, bom, note in extra:
        L.add(nm, place(solid), col, mass=m, bom=bom, geo="datasheet", notes=note)
        BONDS.append((f"temple_{sd}_link/{nm}", key, "behind two printed lips" if nm == "antenna" else
                      "pressed against the outer wall by the cover's spring tongue"))
    return L


# ---------------------------------------------------------------------------------------------------- cables
def hinge_loop(s, p=0.0):
    """A loop round the hinge's axis, under the hinge, from the temple's notch round the outer side to the block's slit
    (frame coordinates, open pose). It crosses the joint close to its axis, as the repository asks. p: a wire's offset
    from the loop's middle, inward (the wires lie side by side in the loop's plane)."""
    cy = AX_Y + LOOP_DY
    ang = np.linspace(math.pi, 0.0, 31)
    return [(AX_X + (LOOP_R - p) * math.cos(a), s * (cy + (LOOP_R - p) * math.sin(a)), LOOP_Z) for a in ang]


def side_by_side(pts, ds, across):
    """Wires laid side by side (not bundled): each wire's centreline, offset across the path along `across` (made
    square to the path at each point). ds: the wires' diameters, in order along `across`. Returns (offset, points)."""
    P = np.asarray(pts, float)
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.asarray(across, float) - (t @ np.asarray(across, float))[:, None] * t
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out, acc = [], -sum(ds) / 2
    for d in ds:
        p = acc + d / 2
        acc += d
        out.append((p, [tuple(map(float, q)) for q in P + p * n]))
    return out


def build_cables():
    """The harnesses as checks.design.Cable pieces (check 12): points in each piece's link frame. Each wire is a run
    of its own: they lie side by side, so each bends on its own diameter."""
    def in_temple(pts, s):
        return [(x - AX_X, y - s * AX_Y, z) for x, y, z in pts]

    def add(name, harness, link_, ds, names, pts, across, flex=False, to_link=None):
        for nm, d, (p, q) in zip(names, ds, side_by_side(pts, ds, across)):
            CABLES.append(Cable(f"{name}_{nm}", harness, link_, d, points=to_link(q) if to_link else q, flex=flex))

    cy = AX_Y + LOOP_DY
    xe = AX_X + LOOP_R
    # battery lead: two 26 AWG wires side by side: cell -> left hinge -> left block (switch) -> brow -> right block.
    # The offsets keep the same wire inward round the loop and at the back in the brow groove
    ds, nms = (WIRE_D, WIRE_D), ("neg", "pos")
    tp = [(CELL_X1 - 0.5, cy, 11.0 - T_SHIFT), (LEAD_X, cy, 9.0 - T_SHIFT), (LEAD_X, cy, 2.5 - T_SHIFT), (LEAD_X, cy, LOOP_Z)]
    add("batt_temple", "battery", "temple_L_link", ds, nms, tp, (1, 0, 0), to_link=lambda q: in_temple(q, 1))
    for nm, d, (p, _) in zip(nms, ds, side_by_side(tp, ds, (1, 0, 0))):
        CABLES.append(Cable(f"batt_hinge_{nm}", "battery", "frame_link", d, points=hinge_loop(1, p), flex=True))
    rw = R_LENS - BROW_IN + WIRE_DEPTH - 0.9 - WIRE_D / 2   # the pair's middle in the bar's groove (0.15 off its bottom)

    def at_port(s):
        y = BLK_Y0 + 1.0
        return (-R_LENS + math.sqrt(rw ** 2 - y ** 2), s * y, WIRE_ZC - DIP_BAR)
    # up through the slit, to the switch on the outer wall, then up to the port into the bar's groove
    xp = at_port(1)[0]
    yg = BLK_Y0 + WALL + (STACK_Y_BACK - BLK_Y0 - WALL) / 2   # behind the thick wall: the gap the right block's XIAO leaves
    y_pins = BLK_Y1 - SW_SINK - ESP_H - ESP_FOOT - ESP_PIN          # the switch's pin ends
    blk = [(xe, cy, LOOP_Z), (xe, cy, 2.0 - BLK_DZ), (SW_X - 1.3, y_pins - 0.6, 4.0 - BLK_DZ), (SW_X - 1.3, y_pins - 0.6, SW_Z),
           (xp, yg + 0.3, WIRE_ZC - DIP_BAR), at_port(1)]
    add("batt_blk_L", "battery", "frame_link", ds, nms, blk, (-1, 0, 0))
    brow = [(-R_LENS + math.sqrt(rw ** 2 - y ** 2), float(y), WIRE_ZC - dip(y, DIP_BAR))
            for y in np.linspace(BLK_Y0 + 1.0, -(BLK_Y0 + 1.0), 61)]
    add("batt_brow", "battery", "frame_link", ds, nms, brow, (-1, 0, 0))
    # into the right block, then down the gap between the inner wall and the XIAO's back to its battery pads
    rp = [at_port(-1), (xp - 2.0, -yg, WIRE_ZC - DIP_BAR), (xp - 2.0, -yg, 3.0 - BLK_DZ)]   # down behind the camera's base
    add("batt_blk_R", "battery", "frame_link", ds, nms, rp, (1, 0, 0))
    # antenna: the 1.13 mm coax alone crosses the right hinge, up through the slit to the U.FL between the boards
    ds2, nms2 = (COAX_D,), ("coax",)
    tp2 = [(CELL_X1 - 10.0, -(T_Y_OUT - T_WALL - 4.5), 11.0 - T_SHIFT), (LEAD_X, -cy, 9.0 - T_SHIFT), (LEAD_X, -cy, 2.5 - T_SHIFT),
           (LEAD_X, -cy, LOOP_Z)]
    add("ant_temple", "antenna", "temple_R_link", ds2, nms2, tp2, (1, 0, 0), to_link=lambda q: in_temple(q, -1))
    CABLES.append(Cable("ant_hinge_coax", "antenna", "frame_link", COAX_D, points=hinge_loop(-1), flex=True))
    # (in the block: an item of its own, wire_ant_blk_coax, in build_right_block_wiring, which the clash check sees)


# ---------------------------------------------------------------------------------------------------- right block wiring
# The XIAO's pins, in the frame (its back toward the inner wall, USB-C down): castellations along its front edge
# (D0-D6) and back edge (VUSB, GND, 3V3, D10-D7), 2.54 mm apart from 2.88 mm off the USB-C end (Seeed's 21 x 17.8 mm
# board, pins centred); the battery pads on its back, BAT- level with D2 and BAT+ with D3, 4.4 mm in from the front
# edge (read off Seeed's back pinout, XIAO_ESP32-S3_Sense_back_pinout.png on its wiki, 2026-11-08: +/-0.5 mm)
XB_BACK = -STACK_Y_BACK                     # the XIAO's back face (y)
XB_USB_Z = STACK_TZ - 12.28                 # the board's USB-C end (model x 12.28)
PIN_Z = [XB_USB_Z + 2.88 + 2.54 * k for k in range(7)]
BAT_X = STACK_X1 - 4.4
BATN_Z, BATP_Z = XB_USB_Z + 8.3, XB_USB_Z + 10.4
EDGE_F, EDGE_B = STACK_X1 - 0.8, STACK_X0 + 0.8     # where a wire or lead meets a castellation, on the back face
# two layers in the 5 mm between the XIAO's back and the inner wall: the parts lie on the board, the wires run along
# the wall in lanes (x), and cross over the parts where they must
LAY_A = XB_BACK + 1.4                       # the parts' middle: a 2.5 mm body clears the board by 0.15 mm
LAY_B = -(BLK_Y0 + WALL) - WIRE_D / 2 - 0.1 # the wires' middle along the wall
LANE = {"red": -33.4, "black": -35.0, "gnd": -36.6, "d1": -38.2, "d0": -39.8}
RES = (6.3, 2.5)                            # metal film 0207: body length, diameter (KiCad's DIN0207 model's body)
RES_MODEL = "kicad/packages3D/R_Axial_DIN0207_L6.3mm_D2.5mm_P10.16mm_Horizontal.step"
RES_BODY = (1.93, 8.23, 1.25)               # in that model: the body's ends along x, its axis's height (measured)
CAP = (4.0, 2.5, 4.0)                       # 100 nF X7R, 2.5 mm pitch (KOME CC4..., no drawing: a typical envelope)
LEAD_D = 0.6
WIRE_G_MM = 0.0031                          # 26 AWG silicone wire: about 3.1 g/m (estimate)
COAX_G_MM = 0.0035                          # the antenna's 1.13 mm coax: about 3.5 g/m (estimate)
# the antenna's coax in the right block (2026-11-14): there is no way out of the board sandwich at the top (the
# board-to-board plug beside the U.FL, the lid 0.15 mm above), none down the block's front (solid ahead of the boards up
# to the camera) and none along the inner gap (the ribs). It runs down the 2.6 mm strip between the boards along their
# D0-D6 edge (clear of the shield and the BOOT/RESET buttons), out under the boards' bottom edge, back along the floor
# on the outer side of the USB-C and down the slit
COAX_X = STACK_X1 - 1.25                    # its run down between the boards: the strip's middle
COAX_Y = -(STACK_Y_BACK - XM_BACK_Y + 2.4)  # the gap's middle (the XIAO's component face 1.25 mm over its back)
COAX_ZF = -10.1                             # along the floor (its top -10.8), under the boards' bottom edges
COAX_YO = -77.6                             # under the expansion board, outboard of the USB-C
WIRING: dict = {}                           # name -> its centreline (frame, mm), for the animation and the docs


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rounded(pts, r):
    """A path through the points: straight runs joined by circular arcs of radius r (smaller where two runs are too
    short for it). Returns (edges, dense points, smallest radius)."""
    from build123d import Line, ThreePointArc
    P = [np.asarray(p, float) for p in pts]
    P = [q for k, q in enumerate(P) if k == 0 or np.linalg.norm(q - P[k - 1]) > 1e-3]
    tup = lambda q: tuple(map(float, q))   # noqa: E731
    edges, dense, last, rmin = [], [P[0]], P[0], math.inf
    for k in range(1, len(P) - 1):
        a, b, c = P[k - 1], P[k], P[k + 1]
        uh, vh = unit(b - a), unit(c - b)
        th = math.acos(float(np.clip(uh @ vh, -1.0, 1.0)))
        if th < 1e-3:
            continue
        fu = 0.95 if k == 1 else 0.49
        fv = 0.95 if k == len(P) - 2 else 0.49
        t_max = min(fu * np.linalg.norm(b - a), fv * np.linalg.norm(c - b))
        R = min(r, t_max / math.tan(th / 2))
        t = R * math.tan(th / 2)
        s0, s1 = b - uh * t, b + vh * t
        ctr = b + unit(vh - uh) * (R / math.cos(th / 2))
        if np.linalg.norm(s0 - last) > 0.05:
            edges.append(Line(tup(last), tup(s0)))
            dense += list(last + (s0 - last) * f for f in np.linspace(0, 1, max(2, int(np.linalg.norm(s0 - last) / 0.8)))[1:])
        else:
            s0 = last                                   # the arc starts where the last one ended
        n = max(4, int(math.degrees(th) / 8))
        e0, e1 = s0 - ctr, s1 - ctr
        arc = [ctr + (math.sin((1 - f) * th) * e0 + math.sin(f * th) * e1) / math.sin(th) for f in np.linspace(0, 1, n + 1)]
        edges.append(ThreePointArc(tup(s0), tup(arc[n // 2]), tup(s1)))
        dense += arc[1:]
        last, rmin = s1, min(rmin, R)
    end = P[-1]
    if np.linalg.norm(end - last) > 1e-3:
        edges.append(Line(tup(last), tup(end)))
        dense += list(last + (end - last) * f for f in np.linspace(0, 1, max(2, int(np.linalg.norm(end - last) / 0.8)))[1:])
    return edges, [tuple(map(float, q)) for q in dense], rmin


def tube(pts, d, r):
    """A round wire or lead of diameter d along the points, its corners bent to radius r. Returns (solid, dense
    centreline, length, smallest bend radius)."""
    from build123d import Circle, Sphere, Wire, sweep
    edges, dense, rmin = rounded(pts, r)
    length = float(sum(np.linalg.norm(np.subtract(b, a)) for a, b in zip(dense, dense[1:])))
    try:
        path = Wire(edges)
        t0 = path.tangent_at(0)
        length = float(path.length)
        solid = sweep(Plane(origin=dense[0], z_dir=(t0.X, t0.Y, t0.Z)) * Circle(d / 2), path)
        if solid.is_valid and 0.9 < solid.volume / (math.pi * d * d / 4 * length) < 1.1:
            return solid, dense, length, rmin
    except Exception:
        pass
    parts = [cyl(a, np.subtract(b, a), d / 2, float(np.linalg.norm(np.subtract(b, a)))) for a, b in zip(dense, dense[1:])
             if np.linalg.norm(np.subtract(b, a)) > 1e-3] + [Pos(*q) * Sphere(d / 2) for q in dense[1:-1]]
    return Compound(children=parts), dense, length, rmin


def build_right_block_wiring():
    """The right block's small parts and short wires, all soldered on the bench before the XIAO goes in: the battery
    divider (two 100 kOhm and 100 nF) and the LED's 1 kOhm on the XIAO's back and above the LED, and the wires to D0,
    D1, the battery pads and GND, along the inner wall. Items (the clash check sees them) and check 12's runs."""
    L = links["frame_link"]
    yA, yB = LAY_A, LAY_B
    on = XB_BACK + WIRE_D / 2 + 0.02          # a wire's end on a pad on the XIAO's back
    on_l = XB_BACK + LEAD_D / 2 + 0.02        # a lead's end there
    led_k = np.array([-29.35, -LED_Y, LED_Z - 1.27])      # the LED's leads' ends (KiCad's LED_D3.0mm: pin 1 the cathode)
    led_a = led_k + [0, 0, 2.54]
    bx0, bx1 = BTN_X - 3.3, BTN_X + 3.3                   # the button's legs (KiCad's 6 x 6 mm: 6.6 x 4.5 mm apart)
    bz0, bz1 = BTN_Z - 2.25, BTN_Z + 2.25
    by = -74.3                                            # their ends, toward the inside (the legs cut to 1 mm)

    def wire(name, harness, pts, joins, why, r=2.0, d=WIRE_D, bond="soldered (heat-shrunk)"):
        """joins: what it is soldered to, first the part it is bonded to (check 11); the others are joints where it
        shares volume with them (a solder joint), all but the XIAO, which it only touches."""
        solid, dense, length, rmin = tube(pts, d, r)
        coax = d == COAX_D
        L.add(name, solid, (0.79, 0.79, 0.77, 1) if coax else (0.9, 0.12, 0.1, 1) if name.endswith("pos") else
              (0.12, 0.12, 0.12, 1) if name.endswith("neg") or "gnd" in name else (0.85, 0.75, 0.2, 1),
              mass=length * (COAX_G_MM if coax else WIRE_G_MM),
              bom="", geo="cad", notes=why)
        CABLES.append(Cable(name.replace("wire_", ""), harness, "frame_link", d, points=dense))
        BONDS.append((f"frame_link/{name}", f"frame_link/{joins[0]}", f"{bond}; {why}"))
        for j in joins:
            if j != "xiao_stack":
                OVERLAPS.add((name, j))
        WIRING[name] = {"points": dense, "length": round(length, 1), "bend_r": round(rmin, 2)}
        return length

    def part(name, bom, body, leads, joins, why, mass):
        sol = [body] + [tube(q, LEAD_D, 0.8)[0] for q in leads]
        L.add(name, Compound(children=sol), (0.35, 0.55, 0.85, 1) if bom != "capacitor" else (0.85, 0.6, 0.25, 1),
              mass=mass, bom=bom, geo="datasheet" if bom == "capacitor" else "cad", notes=why)
        BONDS.append((f"frame_link/{name}", f"frame_link/{joins[0]}", f"soldered by its leads; {why}"))
        for j in joins:
            if j != "xiao_stack":
                OVERLAPS.add((name, j))
        WIRING[name] = {"leads": [rounded(q, 0.8)[1] for q in leads]}

    res_m = vendor_model(RES_MODEL)                       # KiCad's 0207 resistor: its body only (its leads are
    bb = res_m.bounding_box()                             # bent for a 10.16 mm footprint; here they are drawn as soldered)
    res_body = res_m & box(RES_BODY[0], RES_BODY[1], bb.min.Y - 1, bb.max.Y + 1, bb.min.Z - 1, bb.max.Z + 1)

    def res_x(xc, z):                                     # a resistor lying along x on the board's back
        return Pos(xc - (RES_BODY[0] + RES_BODY[1]) / 2, yA, z - RES_BODY[2]) * res_body

    # the battery wires: through the inner wall's port, down their lanes along the wall, onto the pads
    for nm in ("batt_blk_R_pos", "batt_blk_R_neg"):
        CABLES[:] = [c for c in CABLES if c.name != nm]
    zp = WIRE_ZC - DIP_BAR
    xr, xk, xg = LANE["red"], LANE["black"], LANE["gnd"]
    red = [(xr, -(BLK_Y0 + 1.0), zp), (xr, yB, zp - 0.8), (xr, yB, BATP_Z + 1.2), (BAT_X + 2.4, yA + 0.6, BATP_Z),
           (BAT_X + 0.4, on, BATP_Z)]
    blk = [(xk, -(BLK_Y0 + 1.0), zp), (xk, yB, zp - 0.8), (xk, yB, BATN_Z + 1.0), (BAT_X + 0.9, yA + 0.6, BATN_Z),
           (BAT_X + 0.4, on, BATN_Z)]
    WIRING_LEN = {}
    WIRING_LEN["red"] = wire("wire_batt_blk_R_pos", "battery", red, ["xiao_stack", "res_div_top"],
                             "the battery lead's red wire (switched BAT+) on the BAT+ pad")
    WIRING_LEN["black"] = wire("wire_batt_blk_R_neg", "battery", blk, ["xiao_stack", "wire_gnd"],
                               "the battery lead's black wire on the BAT- pad")
    # the divider: 100 kOhm from BAT+ to D2 (along x over the pads, its back lead turned back under it to BAT+),
    # 100 kOhm from D2 to GND (lower, along x, to the back edge's GND) with the 100 nF across it, under it
    zr1, xr1 = BATP_Z + 2.6, BAT_X + 0.35
    r1_front = [(xr1 + RES[0] / 2, yA, zr1), (xr1 + RES[0] / 2 + 0.5, yA, zr1 - 0.5), (EDGE_F + 0.5, yA - 0.3, PIN_Z[2] + 1.4),
                (EDGE_F, on_l, PIN_Z[2])]
    r1_back = [(xr1 - RES[0] / 2, yA, zr1), (xr1 - RES[0] / 2 - 0.5, yA, zr1 - 0.4), (xr1 - RES[0] / 2 - 0.5, yA - 0.4, BATP_Z + 0.3),
               (xr1 - RES[0] / 2 + 0.6, yA - 0.6, BATP_Z), (BAT_X - 0.5, on_l, BATP_Z)]
    part("res_div_top", "divider", res_x(xr1, zr1), [r1_front, r1_back], ["xiao_stack", "res_div_bot"],
         "100 kOhm, BAT+ to D2 (the battery divider's top), lying on the XIAO's back", 0.25)
    zr2, xr2 = PIN_Z[1] + 0.3, STACK_X0 + 7.45
    r2_front = [(xr2 + RES[0] / 2, yA, zr2), (xr2 + RES[0] / 2 + 0.9, yA - 0.2, zr2 + 0.5), (EDGE_F - 1.2, yA - 0.5, PIN_Z[2] - 0.5),
                (EDGE_F, on_l, PIN_Z[2])]
    r2_back = [(xr2 - RES[0] / 2, yA, zr2), (xr2 - RES[0] / 2 - 0.8, yA - 0.2, zr2 - 0.2), (EDGE_B, on_l, PIN_Z[1])]
    part("res_div_bot", "divider", res_x(xr2, zr2), [r2_front, r2_back], ["xiao_stack", "res_div_top", "cap_div"],
         "100 kOhm, D2 to GND (the divider's bottom), lying on the XIAO's back", 0.25)
    zc = zr2 - RES[1] / 2 - 0.25 - CAP[2] / 2
    capb = box(xr2 - CAP[0] / 2, xr2 + CAP[0] / 2, yA - CAP[1] / 2, yA + CAP[1] / 2, zc - CAP[2] / 2, zc + CAP[2] / 2)
    c_leads = [[(xr2 + sx * 1.25, yA, zc + CAP[2] / 2), (xr2 + sx * 1.25, yA - 0.2, zc + CAP[2] / 2 + 0.6),
                (xr2 + sx * (RES[0] / 2 + 0.5), yA - 0.2, zr2 - 0.1)] for sx in (-1, 1)]
    part("cap_div", "capacitor", capb, c_leads, ["res_div_bot"],
         "100 nF across the divider's bottom resistor, its leads soldered onto that resistor's", 0.15)
    # the LED's 1 kOhm, above the LED along x, its front lead down onto the anode's; the D0 wire from its back lead
    zr3, xr3 = LED_Z + 3.25, -29.9 - RES[0] / 2
    r3_front = [(xr3 + RES[0] / 2, yA, zr3), (xr3 + RES[0] / 2 + 0.4, yA, zr3 - 0.4), (led_a[0] - 0.2, yA + 0.1, led_a[2] + 0.5)]
    r3_back = [(xr3 - RES[0] / 2, yA, zr3), (xr3 - RES[0] / 2 - 0.8, yA, zr3)]
    part("res_led", "resistors", res_x(xr3, zr3), [r3_front, r3_back], ["led", "wire_d0"],
         "1 kOhm in series with the LED, above it", 0.25)
    xd0, xd1 = LANE["d0"], LANE["d1"]
    d0 = [(xr3 - RES[0] / 2 - 0.5, yA, zr3), (xr3 - RES[0] / 2 - 1.6, yA, zr3 - 0.1), (xd0, yA + 1.2, zr3 - 0.9),
          (xd0, yB, zr3 - 2.2), (xd0, yB, PIN_Z[0] + 1.0), (xd0 + 1.0, yB, PIN_Z[0]), (EDGE_F - 1.6, yB, PIN_Z[0]),
          (EDGE_F - 0.6, yA + 0.4, PIN_Z[0]), (EDGE_F, on, PIN_Z[0])]
    WIRING_LEN["d0"] = wire("wire_d0", "led", d0, ["res_led", "xiao_stack"], "D0 to the LED's resistor")
    # the look button: its two legs nearest the XIAO, 4.5 mm apart on one short side (the switched pair: check with a
    # meter, open until pressed): the lower one to GND, the upper one to D1. Their wires come in over the camera and
    # under the LED's resistor; the LED's cathode joins the lower leg by a short jumper
    leg_g = (bx0 + 0.55, by + 0.7, bz0)
    leg_d1 = (bx0 + 0.55, by + 0.7, bz1)
    zg, z1 = LED_Z - 1.0, LED_Z + 1.0
    gnd = [leg_g, (bx0 + 0.65, by + 1.8, zg), (bx0 + 0.75, XB_BACK + 0.3, zg), (STACK_X1 - 0.5, yA + 0.5, zg),
           (xg + 1.0, yA + 0.5, zg), (xg, yB, zg - 0.6), (xg, yB, BATN_Z + 1.0), (BAT_X - 0.2, yA + 0.6, BATN_Z),
           (BAT_X - 0.5, on, BATN_Z)]
    WIRING_LEN["gnd"] = wire("wire_gnd", "button", gnd, ["button", "xiao_stack", "wire_batt_blk_R_neg", "wire_gnd_led"],
                             "GND to the look button's lower leg, which the LED's cathode joins")
    d1 = [leg_d1, (bx0 + 0.65, by + 1.8, z1 + 0.3), (bx0 + 0.75, XB_BACK + 0.3, z1), (STACK_X1 - 0.5, yA + 0.5, z1),
          (xd1 + 1.2, yA + 0.5, z1), (xd1, yB, z1 - 0.6), (xd1, yB, PIN_Z[1] + 1.0), (xd1 + 1.0, yB, PIN_Z[1]),
          (EDGE_F - 1.6, yB, PIN_Z[1]), (EDGE_F - 0.6, yA + 0.4, PIN_Z[1]), (EDGE_F, on, PIN_Z[1])]
    WIRING_LEN["d1"] = wire("wire_d1", "button", d1, ["button", "xiao_stack"], "D1 to the look button's upper leg")
    # the LED's cathode to the button's lower leg, nearly straight over the camera
    jg = [(led_k[0] + 0.55, led_k[1] - 0.95, led_k[2]), (led_k[0] - 0.6, -72.0, led_k[2] - 0.3), leg_g]
    WIRING_LEN["gnd_led"] = wire("wire_gnd_led", "led", jg, ["led", "button", "wire_gnd"],
                                 "the LED's cathode to the look button's lower (GND) leg")
    # the antenna's coax, from the hinge loop up the slit to the U.FL plug (COAX_* above)
    xe, cy = AX_X + LOOP_R, AX_Y + LOOP_DY
    zu = STACK_TZ + 6.95                                  # the U.FL's centre (model x -6.95: 10.1 in the frame)
    coax = [(xe, -cy, LOOP_Z), (xe, -cy, COAX_ZF), (xe, COAX_YO, COAX_ZF), (COAX_X, COAX_YO, COAX_ZF),
            (COAX_X, COAX_Y, COAX_ZF), (COAX_X, COAX_Y, zu), (-34.9, COAX_Y, zu)]
    WIRING_LEN["ant_coax"] = wire("wire_ant_blk_coax", "antenna", coax, ["xiao_stack"],
                                  "the antenna's coax, up the slit, along the floor outboard of the USB-C, up between "
                                  "the boards along their D0-D6 edge to the U.FL", r=2.0, d=COAX_D,
                                  bond="plugged into the XIAO's U.FL socket")
    return WIRING_LEN


# ---------------------------------------------------------------------------------------------------- assembly
build_frame()
build_temple("L")
build_temple("R")
build_cables()
WIRING_LEN = build_right_block_wiring()
HOME = {"hinge_L": 0.0, "hinge_R": 0.0}
# Stored: the right temple folds first, flat behind the blocks; the left one rests on it at 78 deg (both flat would
# overlap: each temple is longer than the frame is wide, so one has to lie behind the other)
FOLDED = {"hinge_L": math.radians(78), "hinge_R": -FOLD}

MODEL_ITEMS = [(n, it) for n in order for it in links[n].items]
total_g = sum(it.mass_g for _, it in MODEL_ITEMS) + 1.4       # + the rest of the harness (the battery lead's
#                                                               other wires, solder, heat-shrink): estimate


def joint_T(lk, q):
    T = trimesh.transformations.rotation_matrix(q, lk.axis)
    T[:3, 3] = np.array(lk.origin)
    return T


def world_transforms(qmap):
    Tw = {"frame_link": np.eye(4)}
    for n in order[1:]:
        lk = links[n]
        Tw[n] = Tw[lk.parent] @ joint_T(lk, qmap.get(lk.joint, 0.0))
    return Tw


def link_props(lk):
    from build123d import CenterOf
    M, mc, items = 0.0, np.zeros(3), []
    for it in lk.items:
        m = it.mass_g / 1000
        cm = it.solid.center(CenterOf.MASS)
        c = np.array([cm.X, cm.Y, cm.Z]) / 1000
        vol = it.solid.volume * 1e-9
        I = np.array(it.solid.matrix_of_inertia) * 1e-15 * (m / vol) if vol > 0 else np.zeros((3, 3))
        items.append((m, c, I))
        M += m
        mc += m * c
    com = mc / M
    It = np.zeros((3, 3))
    for m, c, I in items:
        dd = c - com
        It += I + m * (np.dot(dd, dd) * np.eye(3) - np.outer(dd, dd))
    return M, com, It


props = {n: link_props(links[n]) for n in order}


# ---------------------------------------------------------------------------------------------------- outputs
def tess(solid, tol=0.05, ang=0.2):
    """A mesh no more than `tol` mm from the surface (checks.common.triangles: absolute)."""
    from checks.common import triangles
    vs, tris, _ = triangles(solid, tol, ang)
    return trimesh.Trimesh(np.array(vs), np.array(tris), process=False)


def write_outputs():
    Tw = world_transforms(HOME)
    # MuJoCo meshes, one per part (MuJoCo takes at most 200k faces a mesh: Seeed's board model alone comes near)
    for old in (OUT / "mesh").glob("*.stl"):
        old.unlink()
    for n in order:
        for it in links[n].items:
            m = tess(it.solid, *((0.02, 0.05) if it.printable else (0.05, 0.3) if it.name.startswith("insert")
                                 else (0.05, 0.1)))
            m.export(OUT / "mesh" / f"{n}__{it.name}.stl")
    def body(n, ind):
        lk = links[n]
        M, com, I = props[n]
        pad = " " * ind
        s = ""
        if lk.parent:
            o = np.array(lk.origin) / 1000
            s += (f'{pad}<body name="{n}" pos="{o[0]:.5f} {o[1]:.5f} {o[2]:.5f}">\n'
                  f'{pad}  <joint name="{lk.joint}" type="hinge" axis="0 0 1" range="{lk.limit[0]:.4f} {lk.limit[1]:.4f}" '
                  f'damping="0.002" frictionloss="0.001"/>\n')
            inner = ind + 2
        else:                       # a free root, as the repository's tools expect (checks/spec.py reads its pose)
            s += f'{pad}<body name="{n}" pos="0 0 0.25">\n{pad}  <freejoint name="root"/>\n'
            inner = ind + 2
        p2 = " " * inner
        s += (f'{p2}<inertial pos="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" mass="{M:.5f}" '
              f'fullinertia="{I[0,0]:.4e} {I[1,1]:.4e} {I[2,2]:.4e} {I[0,1]:.4e} {I[0,2]:.4e} {I[1,2]:.4e}"/>\n'
              + "".join(f'{p2}<geom type="mesh" mesh="{n}__{it.name}" class="visual"/>\n' for it in lk.items))
        for c in [k for k in order if links[k].parent == n]:
            s += body(c, inner)
        s += f"{pad}</body>\n"
        return s
    assets = "\n".join(f'    <mesh name="{n}__{it.name}" file="../mesh/{n}__{it.name}.stl" scale="0.001 0.001 0.001"/>'
                       for n in order for it in links[n].items)
    xml = f"""<mujoco model="agent_eyes">
  <!-- Generated by cad/agent_eyes.py: the glasses 0.25 m up on a free root, temples on their hinges. Not trained. -->
  <compiler angle="radian" meshdir="."/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1" density="0"/></default>
  </default>
  <asset>
{assets}
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1"/>
{body("frame_link", 4)}  </worldbody>
</mujoco>
"""
    (OUT / "mjcf" / "agent_eyes.xml").write_text(xml)
    # print files, turned the way they print (the side named in PRINT_UP faces down)
    print_files = {}
    for n in order:
        for it in links[n].items:
            if not it.printable:
                continue
            from checks.printability import ORIENT
            m = tess(it.solid, 0.02, 0.1)
            key = f"{n}/{it.name}"
            up = PRINT_UP.get(key, "+z")
            m.vertices = m.vertices @ ORIENT[up].T            # turned the way it prints (checks.printability's turns)
            m.apply_translation(-m.bounds[0])
            path = OUT / "stl" / f"{it.name}.stl"
            m.export(path)
            print_files[key] = (str(path.relative_to(ROOT)), up)
    (OUT / "print_files.json").write_text(json.dumps(print_files, indent=1))
    # GLB per link, STEP of the whole at home
    for n in order:
        export_gltf(Compound(children=[it.solid for it in links[n].items], label=n), str(OUT / "glb" / f"{n}.glb"),
                    binary=True, linear_deflection=0.08, angular_deflection=0.3)
    def loc(T):
        return Location(Plane(origin=tuple(map(float, T[:3, 3])), x_dir=tuple(map(float, T[:3, 0])),
                              z_dir=tuple(map(float, T[:3, 2]))))
    placed = []
    for n in order:
        for it in links[n].items:
            sh = loc(Tw[n]) * it.solid
            sh.label = it.name
            placed.append(sh)
    if not export_step(Compound(children=placed, label="agent_eyes"), str(OUT / "step" / "agent_eyes_home.step")):
        print("STEP export of the assembly failed")
    for n in order:
        for it in links[n].items:
            if it.printable:
                try:
                    export_step(Compound(children=[it.solid], label=it.name), str(OUT / "step" / f"{it.name}.step"))
                except RuntimeError as e:
                    print(f"STEP export of {it.name} failed: {e} ({type(it.solid).__name__})")


def summary():
    Tw = world_transforms(HOME)
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for n in order:
        for it in links[n].items:
            bb = it.solid.bounding_box()
            corners = np.array([[x, y, z] for x in (bb.min.X, bb.max.X) for y in (bb.min.Y, bb.max.Y)
                                for z in (bb.min.Z, bb.max.Z)])
            w = corners @ Tw[n][:3, :3].T + Tw[n][:3, 3]
            lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    by = {}
    for n, it in MODEL_ITEMS:
        k = "printed" if it.printable else ("lens" if it.name == "lens" else "electronics and hardware")
        by[k] = by.get(k, 0) + it.mass_g
    by["harness (estimate)"] = 1.6
    side = {}
    for n in ("temple_L_link", "temple_R_link"):
        side[n] = round(props[n][0] * 1000, 1)
    return {
        "total_g": round(total_g, 1), "mass_by_kind_g": {k: round(v, 1) for k, v in by.items()},
        "size_mm": {"width": round(hi[1] - lo[1], 1), "depth": round(hi[0] - lo[0], 1), "height": round(hi[2] - lo[2], 1)},
        "temple_mass_g": side, "camera_height_above_pupils_mm": round(CAM_Z, 1),
        "camera_offset_from_centre_mm": round(CAM_Y, 1),
        "safe_range": {links[n].joint: {"safe": list(links[n].limit)} for n in order[1:]},
        "params": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))},
    }


if __name__ == "__main__":
    import time
    t0 = time.time()
    write_outputs()
    tree = {"links": [{"name": n, "parent": links[n].parent, "joint": links[n].joint,
                       "origin": [v / 1000 for v in links[n].origin], "axis": list(links[n].axis),
                       "limit": list(links[n].limit), "mass_g": round(props[n][0] * 1000, 1)} for n in order],
            "home": HOME, "folded": FOLDED,
            "items": [{"link": n, "name": it.name, "mass_g": round(it.mass_g, 2), "geo": it.geo,
                       "printable": it.printable, "bom": it.bom, "notes": it.notes} for n, it in MODEL_ITEMS]}
    (OUT / "tree.json").write_text(json.dumps(tree, indent=1))
    sm = summary()
    (OUT / "summary.json").write_text(json.dumps(sm, indent=2))
    print(json.dumps({k: v for k, v in sm.items() if k != "params"}, indent=2))
    print(f"built in {time.time() - t0:.1f} s")
