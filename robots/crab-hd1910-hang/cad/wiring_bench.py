"""The crab's prototype-1 electronics laid out flat on a bench, every wire drawn: a physical picture of the wiring
in docs/bom.md (hub board, Pi bonnet, and what plugs into them). Not the robot's placement.

    .venv/bin/python robots/crab-hd1910-hang/cad/wiring_bench.py   # from the repository root -> out/wiring_bench/

It writes the STEP, the pictures, a light GLB and bench.json, which Robot Studio's Electronics tab shows (Board
assembly).

Boards are drawn as plain dimensioned blocks (sizes from the makers' pages; pin order as each board labels it, pin
positions approximate), not from the makers' STEP files: this is a wiring picture, not part of the robot's CAD.
Wires: tubes from pin to pin, coloured by net, routed square so that no two wires cross in the top view. Power wires
18 AWG (red/black), signals 26 AWG. The bonnet is drawn 8 mm above the Pi to show how it plugs on.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from build123d import Align, Box, Color, Compound, Cylinder, Location, Plane, Pos, Sphere, export_step

HERE = Path(__file__).resolve().parent
ROBOT = HERE.parent
REPO = ROBOT.parents[1]
sys.path.insert(0, str(REPO))
OUT = ROBOT / "out" / "wiring_bench"

PCB, PERF, BLUE_PCB, COPPER = (0.08, 0.38, 0.2, 1), (0.82, 0.72, 0.5, 1), (0.1, 0.22, 0.55, 1), (0.85, 0.55, 0.25, 1)
CONN, BLACK, PLASTIC, GOLD = (0.92, 0.9, 0.85, 1), (0.12, 0.12, 0.12, 1), (0.3, 0.3, 0.32, 1), (0.85, 0.75, 0.3, 1)
NET = {"+": (0.85, 0.12, 0.1, 1), "-": (0.1, 0.1, 0.1, 1), "5v": (0.95, 0.42, 0.0, 1), "3v3": (0.9, 0.35, 0.55, 1),
       "bclk": (0.1, 0.6, 0.45, 1), "lrclk": (0.55, 0.33, 0.12, 1), "mdin": (0.0, 0.72, 0.82, 1),
       "adin": (0.0, 0.42, 0.38, 1), "data": (0.5, 0.42, 0.85, 1), "spi": (0.2, 0.45, 0.9, 1),
       "sda": (0.2, 0.45, 0.9, 1), "scl": (0.95, 0.85, 0.15, 1), "uart": (0.5, 0.42, 0.85, 1),
       "bus": (0.2, 0.2, 0.2, 1), "spk": (0.75, 0.2, 0.2, 1)}
R_PWR, R_SIG = 0.9, 0.45

PARTS: list = []          # (name, solid, rgba, group)
LABELS: list = []         # (text, (x, y, z), (dx, dy) label offset in px, picture)
GROUP = "bench"           # parts made while GROUP == "stack" also go in the Pi-stack picture


def add(name, solid, rgba):
    PARTS.append((name, solid, rgba, GROUP))
    return solid


def box(name, x0, y0, z0, dx, dy, dz, rgba):
    return add(name, Pos(x0 + dx / 2, y0 + dy / 2, z0 + dz / 2) * Box(dx, dy, dz), rgba)


def cyl(name, x, y, z0, r, h, rgba):
    add(name, Pos(x, y, z0) * Cylinder(r, h, align=(Align.CENTER, Align.CENTER, Align.MIN)), rgba)


def wire(name, pts, net, r=R_SIG):
    """A wire through the points: straight runs with balls at the bends."""
    P = [np.array(p, float) for p in pts]
    P = [p for k, p in enumerate(P) if k == 0 or np.linalg.norm(p - P[k - 1]) > 1e-6]
    for a, b in zip(P, P[1:]):
        d = b - a
        L = float(np.linalg.norm(d))
        x = np.cross(d, [0, 0, 1]) if abs(d[2]) < 0.9 * L else np.cross(d, [1, 0, 0])
        loc = Location(Plane(origin=tuple(a), x_dir=tuple(x / np.linalg.norm(x)), z_dir=tuple(d / L)))
        add(name, loc * Cylinder(r, L, align=(Align.CENTER, Align.CENTER, Align.MIN)), NET[net])
    for p in P[1:-1]:
        add(name, Pos(*p) * Sphere(r), NET[net])


def label(text, p, off=(0, -18), pic="top"):
    LABELS.append((text, p, off, pic))


def hop(a, b, h=6.0):
    """A jumper from a to b arched h mm over whatever lies between."""
    a, b = np.array(a, float), np.array(b, float)
    up = np.array([0, 0, h])
    return [a, a + up, b + up, b]


# ======================================================================== battery and hub board (power side)
ZH = 4.0                                     # hub perfboard on 4 mm standoffs, 1.6 mm thick
ZHT = ZH + 1.6
box("battery (AMZZN 2S 3000 mAh Li-ion)", 20, 120, 0, 70, 37, 19, (0.2, 0.5, 0.85, 1))
label("Battery 2S Li-ion 70 x 37 x 19", (55, 138, 19), (0, 0))
box("battery XT30 (female)", 100, 134, 2, 11, 8, 5, (0.95, 0.8, 0.1, 1))
box("hub XT30 (male)", 111, 134, 2, 11, 8, 5, (0.95, 0.8, 0.1, 1))
label("XT30", (111, 138, 7), (0, -20))
wire("battery lead +", [(90, 140, 9), (95, 140, 5), (100, 140, 5)], "+", R_PWR)
wire("battery lead -", [(90, 136, 9), (95, 136, 5), (100, 136, 5)], "-", R_PWR)
box("battery balance plug (JST-XH 3P)", 98, 108, 0, 10, 6, 4, CONN)
wire("balance lead", [(90, 124, 6), (95, 118, 3), (100, 114, 3)], "bus", 0.7)
label("Charge plug (balance lead), off the board", (103, 108, 4), (-90, 34))

box("hub perfboard", 130, 105, ZH, 60, 45, 1.6, PERF)
label("Hub perfboard", (131, 150, ZHT), (-40, -34))
for (x, y) in ((133, 108), (187, 108), (133, 147), (187, 147)):
    cyl("hub standoff", x, y, 0, 1.5, ZH, PLASTIC)
B_PLUS, H_GND, F_PAD = (136, 144, ZHT), (136, 112, ZHT), (170, 144, ZHT)
for p in (B_PLUS, H_GND, F_PAD):
    cyl("pad", p[0], p[1], ZHT, 1.0, 0.15, COPPER)
wire("hub XT30 +  -> B+", [(122, 140, 5), (128, 140, 5), (B_PLUS[0], B_PLUS[1], ZHT + 1)], "+", R_PWR)
wire("hub XT30 -  -> GND pad", [(122, 136, 5), (127, 136, 5), (127, 112, ZHT + 1), (H_GND[0], H_GND[1], ZHT + 1)], "-", R_PWR)
label("B+", B_PLUS, (-14, -8))
# the fuse: an inline mini-blade holder lying on the board, strapped down
box("fuse holder (inline mini blade)", 142, 140, ZHT, 22, 9, 7, BLACK)
box("15 A mini blade fuse", 149, 141.5, ZHT + 7, 8, 6, 3, (0.9, 0.2, 0.2, 1))
wire("fuse lead in", [(B_PLUS[0], B_PLUS[1], ZHT + 1), (142, 144, ZHT + 3)], "+", R_PWR)
wire("fuse lead out", [(164, 144, ZHT + 3), (F_PAD[0], F_PAD[1], ZHT + 1)], "+", R_PWR)
label("15 A fuse in its holder", (153, 144, ZHT + 10), (0, -26))
label("F", F_PAD, (10, -8))
# rails: bare tinned 18 AWG wire on the board
RAIL_P, RAIL_N, RAIL_D = 136.0, 124.0, 118.0
# the + rail runs the board's length and is fed only at F (everything on it is after the fuse)
wire("+ rail", [(133, RAIL_P, ZHT + 0.6), (187, RAIL_P, ZHT + 0.6)], "+", 0.6)
wire("+ rail feed from F", [(F_PAD[0], F_PAD[1], ZHT + 0.6), (170, RAIL_P, ZHT + 0.6)], "+", 0.6)
wire("- rail", [(133, RAIL_N, ZHT + 0.6), (184, RAIL_N, ZHT + 0.6)], "-", 0.6)
wire("- rail feed from the GND pad", [(H_GND[0], H_GND[1], ZHT + 0.6), (136, RAIL_N, ZHT + 0.6)], "-", 0.6)
wire("data line", [(138, RAIL_D, ZHT + 0.4), (189, RAIL_D, ZHT + 0.4)], "data", 0.45)
label("Rails: + (fused), -, data", (186, RAIL_N, ZHT), (80, -4))
# capacitor across the rails, at their west end, clear of the sockets' wires
CAP = (134.5, 130.0)
cyl("1000 uF 16 V capacitor", CAP[0], CAP[1], ZHT, 4.5, 14, (0.15, 0.25, 0.6, 1))
wire("cap +", [(CAP[0], CAP[1] + 3.5, ZHT + 0.5), (CAP[0], RAIL_P, ZHT + 0.6)], "+", 0.35)
wire("cap -", [(CAP[0], CAP[1] - 3.5, ZHT + 0.5), (CAP[0], RAIL_N, ZHT + 0.6)], "-", 0.35)
label("1000 uF", (CAP[0], CAP[1], ZHT + 14), (-40, -60))
# six 2.0 mm servo sockets (TE 292253-3, right angle) on the bottom edge, cables out to the chains
for i, x in enumerate((141, 149, 157, 165, 173, 181)):
    box(f"servo socket {i + 1}", x - 3.3, 105, ZHT, 6.6, 6, 5, CONN)
    p1, p2, p3 = (x - 2, 112.5, ZHT + 0.5), (x, 112.5, ZHT + 0.5), (x + 2, 112.5, ZHT + 0.5)
    wire(f"socket {i + 1} pin 1 (data)", [p1, (x - 2, RAIL_D, ZHT + 0.5)], "data", 0.35)
    wire(f"socket {i + 1} pin 2 (+)", hop(p2, (x, RAIL_P, ZHT + 0.6), 5.0), "+", 0.35)
    wire(f"socket {i + 1} pin 3 (-)", hop(p3, (x + 2, RAIL_N, ZHT + 0.6), 3.0), "-", 0.35)
    wire(f"servo chain {i + 1} cable", [(x, 105, ZHT + 2.5), (x, 100, 3), (x, 78, 2)], "bus", 1.1)
    box(f"chain {i + 1} plug", x - 2.5, 72, 0, 5, 6, 4, CONN)
label("6 servo sockets: pin 1 data, 2 +, 3 -", (161, 108, ZHT + 5), (0, 26))
label("To the 6 servo chains (4 legs, 2 arms)", (161, 74, 4), (0, 22))

# 5 V regulator (Hobbywing UBEC 3A), fed from the rails' right ends
REG = (205.0, 145.0)
box("5 V regulator (Hobbywing UBEC 3A)", REG[0], REG[1], 0, 43, 17, 7, (0.15, 0.15, 0.18, 1))
label("5 V regulator (UBEC, jumper on 5 V)", (226, 162, 7), (0, -22))
wire("regulator in +", [(187, RAIL_P, ZHT + 0.6), (196, RAIL_P, 6), (196, 156, 5), (REG[0], 156, 4)], "+", 0.7)
wire("regulator in -", [(184, RAIL_N, ZHT + 0.6), (199, RAIL_N, 6), (199, 151, 5), (REG[0], 151, 4)], "-", 0.7)

# ======================================================================== Pi Zero 2 WH + proto bonnet
# The bonnet plugs onto the Pi: the Pi Zero 2 WH comes with a 2 x 20 male header; the bonnet has a 2 x 20 female
# socket soldered under it, whose tails come through the bonnet, so each pad in the bonnet's header row is the Pi pin
# right below it. Drawn 8 mm apart; pushed together the socket sits on the header's plastic base.
GROUP = "stack"
PI0 = (262.0, 115.0)                          # the Pi's bottom-left corner
ZPI = 3.0                                     # on 3 mm standoffs
ZPT = ZPI + 1.2                               # the Pi's top face
EXPLODE = 8.0
ZB = ZPT + 2.5 + EXPLODE + 8.5                # the bonnet's bottom face: header base 2.5, gap, socket 8.5
ZBT = ZB + 1.6
STUB = ZBT + 1.5                              # top of the socket tails on the bonnet
box("Raspberry Pi Zero 2 WH", PI0[0], PI0[1], ZPI, 65, 30, 1.2, PCB)
box("Pi micro-SD slot", PI0[0] - 1, PI0[1] + 10, ZPT, 12, 11, 1.4, PLASTIC)
box("Pi camera connector (CSI)", PI0[0] + 61, PI0[1] + 7, ZPT, 4, 17, 1.4, BLACK)
box("Pi header base (2 x 20 male)", PI0[0] + 32.5 - 25.4, PI0[1] + 26.5 - 2.5, ZPT, 50.8, 5, 2.5, BLACK)
box("bonnet socket (2 x 20 female, under the bonnet)", PI0[0] + 32.5 - 25.4, PI0[1] + 26.5 - 2.5, ZB - 8.5, 50.8,
    5, 8.5, BLACK)
box("proto bonnet (Pi Zero size)", PI0[0], PI0[1], ZB, 65, 30, 1.6, PCB)
for (x, y) in ((3.5, 3.5), (61.5, 3.5), (3.5, 26.5), (61.5, 26.5)):
    cyl("Pi standoff", PI0[0] + x, PI0[1] + y, 0, 1.4, ZPI, PLASTIC)
    cyl("M2.5 x 11 standoff (on the Pi)", PI0[0] + x, PI0[1] + y, ZPT, 1.4, 11.0, PLASTIC)


def xk(k):
    return PI0[0] + 32.5 + (k - 9.5) * 2.54


def pin(n, top=True):
    """Header pin n on the bonnet (odd pins on the inner row, pin 1 at the left end): the tail's top."""
    k = (n - 1) // 2
    y = PI0[1] + 26.5 + (1.27 if n % 2 == 0 else -1.27)
    return (xk(k), y, STUB if top else ZBT)


for n in range(1, 41):
    x, y, _ = pin(n)
    add("Pi header pin", Pos(x, y, ZPT + 2.5 + 3.0) * Box(0.64, 0.64, 6.0), GOLD)
    cyl("socket tail (soldered on the bonnet)", x, y, ZBT, 0.4, 1.5, GOLD)
label("Pin 1", pin(1), (-22, 16), "pi")
label("Pin 2", pin(2), (-22, -16), "pi")
label("Pin 39", pin(39), (22, 16), "pi")
label("Pin 40", pin(40), (24, -16), "pi")

# the bonnet's lines: bare tinned wire along the board, one per shared net
LINES = {"5v": 118.0, "-": 121.5, "3v3": 125.0, "bclk": 128.5, "lrclk": 132.0, "mdin": 135.5}
LX0, LX1 = PI0[0] + 2.5, PI0[0] + 62.0
for net, y in LINES.items():
    box(f"bonnet line {net}", LX0, y - 0.55, ZBT, LX1 - LX0, 1.1, 0.25, NET[net])
for (net, txt) in (("5v", "5 V"), ("-", "GND"), ("3v3", "3.3 V"), ("bclk", "BCLK (pin 12)"),
                   ("lrclk", "LRCLK (pin 35)"), ("mdin", "mic data (pin 38)")):
    label(txt, (LX0, LINES[net], ZBT), (-70, 0), "pi")


def on(net, x):
    return (x, LINES[net], ZBT + 0.3)


# jumpers on the bonnet: header pins down to their lines (short, straight, each in its own column)
JUMPERS = ((2, "5v"), (17, "3v3"), (25, "-"), (12, "bclk"), (35, "lrclk"), (38, "mdin"))
for n, net in JUMPERS:
    p = pin(n)
    wire(f"bonnet jumper pin {n} -> {net} line", hop(p, on(net, p[0]), 1.2), net, 0.4)
KEEP = [pin(n)[0] for n, _ in JUMPERS]          # columns the jumpers take
GROUP = "bench"
label("Pi Zero 2 WH, proto bonnet plugged on top", (PI0[0] + 63, PI0[1] + 29, ZBT), (110, -40))

# ======================================================================== wire routing round the bonnet
PITCH, CLEAR = 1.6, 1.6
Z_S = ZBT + 2.6                               # wires crossing the bonnet ride this high


def ordered_columns(starts, fixed, lo, hi, keep):
    """Columns on the bonnet for wires in west-to-east order: fixed ones where given, the others as close to their
    start as possible, in the same order, PITCH apart and CLEAR from the jumpers' columns (dynamic programming)."""
    fx = [f for f in fixed if f is not None]
    cand = np.array([c for c in np.arange(lo, hi, 0.05)
                     if all(abs(c - k) >= CLEAR for k in keep) and all(abs(c - f) >= PITCH for f in fx)])
    n = len(starts)
    opts = [np.array([fixed[i]]) if fixed[i] is not None else cand for i in range(n)]
    cost = [np.abs(opts[0] - starts[0])]
    back = [None]
    for i in range(1, n):
        prev, pc = opts[i - 1], cost[i - 1]
        pref = np.minimum.accumulate(pc)
        parg = np.array([int(np.argmin(pc[:j + 1])) for j in range(len(pc))])
        c, b = np.full(len(opts[i]), np.inf), np.zeros(len(opts[i]), int)
        for j, x in enumerate(opts[i]):
            m = np.searchsorted(prev, x - PITCH + 1e-9, side="right") - 1
            if m >= 0:
                c[j], b[j] = pref[m] + abs(x - starts[i]), parg[m]
        cost.append(c)
        back.append(b)
    j = int(np.argmin(cost[-1]))
    assert np.isfinite(cost[-1][j]), "no room on the bonnet for these wires"
    cols = [0.0] * n
    for i in range(n - 1, -1, -1):
        cols[i] = float(opts[i][j])
        if i:
            j = int(back[i][j])
    return cols


def jog_levels(starts, cols):
    """Where each wire steps sideways, counted from the device side: a wire moving west steps later than the wires
    west of it whose steps overlap it, a wire moving east later than those east of it: then no two wires cross."""
    lv = [0] * len(starts)
    for sign in (-1, 1):
        idx = [i for i in range(len(starts)) if sign * (cols[i] - starts[i]) > 0.05]
        idx.sort(key=lambda i: sign * -starts[i])      # westward: from the west; eastward: from the east
        for a, i in enumerate(idx):
            lo, hi = sorted((starts[i], cols[i]))
            lv[i] = 1 + max([lv[j] for j in idx[:a]
                             if min(hi, max(starts[j], cols[j])) - max(lo, min(starts[j], cols[j])) > -1.0] + [0])
    return lv


SOUTH: list = []          # (name, pin top (x, y, z), target: line net or ("pin", n), net, first point after the pin)


def south(name, p, target, net, via=None):
    SOUTH.append((name, np.array(p, float), target, net, via))


def route_south(y_band=(76.0, 111.0), dy=1.3):
    S = sorted(SOUTH, key=lambda w: (w[4] if w[4] is not None else w[1])[0])
    starts = [(w[4] if w[4] is not None else w[1])[0] for w in S]
    fixed = [pin(w[2][1])[0] if isinstance(w[2], tuple) else None for w in S]
    cols = ordered_columns(starts, fixed, LX0 + 0.6, LX1 - 0.4, KEEP)
    lv = jog_levels(starts, cols)
    assert y_band[0] + max(lv) * dy < y_band[1], "jog band too narrow"
    for (name, p, target, net, via), x0, x1, k in zip(S, starts, cols, lv):
        z0 = p[2] + 2.5
        pts = [p, (p[0], p[1] + 1.2, z0)]
        if via is not None:
            pts += [(via[0], p[1] + 1.2, via[1]), (via[0], via[2], via[1])]
            z0 = via[1]
        yl = y_band[0] + k * dy
        if abs(x1 - x0) > 0.05:
            pts += [(x0, yl, z0), (x1, yl, z0)]
        if isinstance(target, tuple):
            t = pin(target[1])
            pts += [(x1, PI0[1] - 3, Z_S), (x1, t[1], Z_S), (x1, t[1], t[2] + 0.4)]
        else:
            pts += [(x1, PI0[1] - 3, Z_S), (x1, LINES[target], Z_S), on(target, x1)]
        wire(name, pts, net, R_PWR * 0.7 if net in ("+",) else R_SIG)


# ---- devices south of the bonnet, west to east: IMU, bus adapter's serial lead, microphones, amplifier
DZ = 1.0                                       # device boards on 1 mm pads


def module(name, x0, y0, w, h, rgba, pins, pitch=2.54, z0=DZ, t=1.6):
    """A small board with a row of pins along its north edge; returns {pin name: (x, y, z) of its top}."""
    box(name, x0, y0, z0, w, h, t, rgba)
    out = {}
    n = len(pins)
    for i, pn in enumerate(pins):
        x, y = x0 + w / 2 + (i - (n - 1) / 2) * pitch, y0 + h - 1.5
        cyl("pin", x, y, z0 + t, 0.4, 2.0, GOLD)
        out[pn] = (x, y, z0 + t + 2.0)
    return out


# IMU: Adafruit BNO085 on its STEMMA QT cable (GND black, VIN red, SDA blue, SCL yellow)
box("BNO085 IMU (Adafruit 4754)", 238, 52, DZ, 25.6, 17.8, 1.6, BLUE_PCB)
box("IMU STEMMA QT socket", 247, 66, DZ + 1.6, 6, 4, 3, CONN)
qt = {k: (248.5 + i * 1.0, 70.0, DZ + 4.0) for i, k in enumerate(("GND", "VIN", "SDA", "SCL"))}
south("IMU GND -> GND line", qt["GND"], "-", "-")
south("IMU VIN -> 3.3 V line", qt["VIN"], "3v3", "3v3")
south("IMU SDA -> pin 3", qt["SDA"], ("pin", 3), "sda")
south("IMU SCL -> pin 5", qt["SCL"], ("pin", 5), "scl")
label("IMU BNO085 (STEMMA QT cable)", (250, 60, 3), (0, 30))
label("IMU BNO085: SDA pin 3, SCL pin 5", (251, 60, 3), (-60, 40), "pi")

# Waveshare bus servo adapter: its serial lead runs east, under the IMU's cable, then north to pins 8, 10 and 14
AD0 = (190.0, 20.0)
box("Waveshare Bus Servo Adapter (A)", AD0[0], AD0[1], 3, 42, 33, 1.6, BLUE_PCB)
for (x, y) in ((3, 3), (39, 3), (3, 30), (39, 30)):
    cyl("adapter standoff", AD0[0] + x, AD0[1] + y, 0, 1.3, 3, PLASTIC)
box("adapter servo port 1 (5264)", AD0[0] + 6, AD0[1] + 27, 4.6, 8, 6, 5, CONN)
box("adapter servo port 2 (5264)", AD0[0] + 18, AD0[1] + 27, 4.6, 8, 6, 5, CONN)
box("adapter UART header", AD0[0] + 38, AD0[1] + 11, 4.6, 3, 10, 6, BLACK)
box("adapter USB-C", AD0[0] - 1, AD0[1] + 13, 4.6, 7, 9, 3.2, (0.7, 0.7, 0.72, 1))
label("Bus adapter (Waveshare A), jumper on A (serial)", (AD0[0] + 21, AD0[1] + 10, 5), (0, 30))
for nm, dy, n in (("TX", 19, 8), ("RX", 16, 10), ("GND", 13, 14)):
    p = (AD0[0] + 39.5, AD0[1] + dy, 10.6)
    south(f"adapter {nm} -> pin {n}", p, ("pin", n), "uart" if nm != "GND" else "-", via=(pin(n)[0], 9.0, AD0[1] + dy))
label("Serial: TX pin 8, RX pin 10, GND pin 14", (AD0[0] + 41, AD0[1] + 16, 9), (90, 20))
label("Bus adapter serial: TX 8, RX 10, GND 14", (pin(10)[0], 50, 9), (-40, 40), "pi")
# its servo port -> hub: G to the - rail, V to the + rail, D to the data line. The pack feeds the hub, so the servos
# draw from the rails; V only powers the adapter's own serial circuit, which runs off its power input (its schematic)
wire("adapter lead G", [(AD0[0] + 8.5, AD0[1] + 33, 8), (AD0[0] + 8.5, 96, 8), (184, 96, 8), (184, RAIL_N, ZHT + 0.6)],
     "-", 0.5)
wire("adapter lead V", [(AD0[0] + 10, AD0[1] + 33, 8), (AD0[0] + 10, 100, 8), (186.5, 100, 8), (186.5, 120, 8),
                        (186.5, RAIL_N, 11), (186.5, 128, 8), (186.5, RAIL_P, ZHT + 0.6)], "+", 0.5)
wire("adapter lead D", [(AD0[0] + 11.5, AD0[1] + 33, 8), (AD0[0] + 11.5, 102, 8), (189, 102, 8), (189, RAIL_D, ZHT + 0.4)],
     "data", 0.5)
label("Adapter lead: G, V, D (V only powers the adapter)", (AD0[0] + 10, 80, 8), (120, 0))

# microphones (INMP441 modules): L/R strapped on the module itself (A to GND: left; B to VDD: right)
MIC = ["SCK", "WS", "L/R", "GND", "VDD", "SD"]
for nm, x0, tie in (("A", 287.0, "GND"), ("B", 305.0, "VDD")):
    m = module(f"INMP441 microphone {nm}", x0, 52, 16, 12, BLUE_PCB, MIC)
    cyl(f"mic {nm} port", x0 + 8, 57, DZ + 1.6, 2.0, 0.6, (0.7, 0.7, 0.7, 1))
    wire(f"mic {nm} L/R strap -> {tie}", hop(m["L/R"], m[tie], 1.5), "-" if tie == "GND" else "3v3", 0.35)
    south(f"mic {nm} SCK -> BCLK", m["SCK"], "bclk", "bclk")
    south(f"mic {nm} WS -> LRCLK", m["WS"], "lrclk", "lrclk")
    south(f"mic {nm} GND -> GND", m["GND"], "-", "-")
    south(f"mic {nm} VDD -> 3.3 V", m["VDD"], "3v3", "3v3")
    south(f"mic {nm} SD -> mic data", m["SD"], "mdin", "mdin")
label("Mic A (L/R strapped to GND: left)", (295, 57, 3), (-40, 48))
label("Mic B (L/R strapped to VDD: right)", (313, 57, 3), (40, 70))
label("Mic A (L/R to GND)", (295, 57, 3), (-30, 50), "pi")
label("Mic B (L/R to VDD)", (313, 57, 3), (40, 80), "pi")

# amplifier (Adafruit MAX98357, GAIN and SD left open) and its speaker
amp = module("MAX98357 amplifier (Adafruit 3006)", 324, 52, 19, 19, BLUE_PCB,
             ["LRC", "BCLK", "DIN", "GAIN", "SD", "GND", "VIN"])
south("amp LRC -> LRCLK", amp["LRC"], "lrclk", "lrclk")
south("amp BCLK -> BCLK", amp["BCLK"], "bclk", "bclk")
south("amp DIN -> pin 40", amp["DIN"], ("pin", 40), "adin")
south("amp GND -> GND", amp["GND"], "-", "-")
south("amp VIN -> 5 V", amp["VIN"], "5v", "5v")
box("amp speaker terminal", 329.5, 52.5, DZ + 1.6, 8, 4, 5, (0.1, 0.5, 0.2, 1))
cyl("speaker (PUI 20 mm)", 333.5, 33, 0, 10, 3.9, (0.25, 0.25, 0.28, 1))
wire("speaker +", [(331.5, 53, 7), (331.5, 43, 4)], "spk", 0.35)
wire("speaker -", [(335.5, 53, 7), (335.5, 43, 4)], "-", 0.35)
label("Amp (GAIN, SD open): DIN to pin 40", (333, 62, 3), (90, 30))
label("Amp: DIN to pin 40", (333, 62, 3), (60, 40), "pi")
label("Speaker", (333.5, 33, 4), (70, 0))
route_south()

# ---- north of the bonnet: the regulator's 5 V into pins 4 and 6, and the eye LCD
NORTH_Z = STUB + 3.0
wire("regulator out GND -> pin 6", [(REG[0] + 43, 156, 4), (REG[0] + 47, 156, 6), (pin(6)[0], 156, NORTH_Z),
                                    (pin(6)[0], pin(6)[1], NORTH_Z), pin(6)], "-", 0.6)
wire("regulator out 5 V -> pin 4", [(REG[0] + 43, 151, 4), (REG[0] + 47, 151, 6), (pin(4)[0], 151, NORTH_Z),
                                    (pin(4)[0], pin(4)[1], NORTH_Z), pin(4)], "5v", 0.6)
label("Regulator 5 V to pins 4 and 6 (GND)", (pin(4)[0] - 20, 153, NORTH_Z), (-40, -50), "pi")

# Waveshare 0.71in DualEye LCD: its 11-wire cable down to the header, pins in the cable's order
EYE_PINS = (("VCC", 17), ("GND", 20), ("DIN", 19), ("CLK", 23), ("CS1", 24), ("CS2", 26), ("DC", 29),
            ("RST1", 31), ("RST2", 32), ("BL1", 33), ("BL2", 36))
box("Waveshare 0.71in DualEye LCD", 276.5, 166, DZ, 51, 20, 1.6, (0.05, 0.05, 0.08, 1))
for dx in (-15.5, 15.5):
    cyl("eye screen", 302 + dx, 177, DZ + 1.6, 9, 0.8, (0.15, 0.3, 0.5, 1))
box("eye cable connector", 287.5, 166.5, DZ + 1.6, 29, 3, 2.5, CONN)
cols = []
for i, (nm, n) in enumerate(EYE_PINS):
    k = (n - 1) // 2
    pair = sum(1 for _, m in EYE_PINS if (m - 1) // 2 == k)
    first = [(m - 1) // 2 for _, m in EYE_PINS].index(k) == i
    cols.append(xk(k) + (0.0 if pair == 1 else (-0.9 if first else 0.9)))
starts = [302 + (i - 5) * 2.54 for i in range(11)]
lv = jog_levels(starts, cols)
for (nm, n), x0, x1, k in zip(EYE_PINS, starts, cols, lv):
    t = pin(n)
    yl = 160.0 - k * 1.3
    pts = [(x0, 168.0, DZ + 4.1), (x0, 165.0, DZ + 6), (x0, yl, NORTH_Z - 1), (x1, yl, NORTH_Z - 1),
           (x1, 147.0, NORTH_Z)]
    if n % 2 == 0:
        pts += [(x1, 144.6, NORTH_Z), (t[0], 144.6, NORTH_Z), (t[0], t[1], NORTH_Z), t]
    else:
        pts += [(x1, 141.5, NORTH_Z), (t[0], 141.5, NORTH_Z), (t[0], t[1], NORTH_Z), t]
    net = "3v3" if nm == "VCC" else "-" if nm == "GND" else "spi"
    wire(f"eye {nm} -> pin {n}", pts, net)
label("Eye LCD (2 x 18 mm screens), 11-wire cable", (302, 177, 3), (0, -40))
label("Eye LCD: VCC 17, GND 20, DIN 19, CLK 23, CS1 24, CS2 26, DC 29, RST1 31, RST2 32, BL1 33, BL2 36",
      (302, 186, 3), (0, -30), "pi")

# ---- east: the camera on its ribbon (one flat strip into the Pi's CSI connector)
box("Camera Module 3 Wide", 348, 118, DZ, 25, 24, 1.6, PCB)
cyl("camera lens", 360.5, 130, DZ + 1.6, 4, 5, BLACK)
label("Camera (ribbon into the Pi)", (360, 130, 6), (40, 40))
label("Camera ribbon into the Pi", (355, 130, 6), (10, 60), "pi")
_a, _b = np.array([PI0[0] + 64, PI0[1] + 15.5]), np.array([350.0, 130.0])
_d = _b - _a
add("camera ribbon", Location(Plane(origin=(*((_a + _b) / 2), ZPT + 0.9), x_dir=(*_d, 0), z_dir=(0, 0, 1)))
    * Box(float(np.linalg.norm(_d)), 13.0, 0.25), (0.85, 0.7, 0.4, 1))

# the stack, labelled in its own picture (seen from the north-east: the Pi's east end is on the left)
label("Pi Zero 2 WH", (PI0[0] + 45, PI0[1] + 30, ZPI + 0.6), (-230, 60), "stack")
label("Pi's 2 x 20 male header (pre-soldered: the H in WH)", (xk(4), PI0[1] + 27.8, ZPT + 7), (300, 70), "stack")
label("2 x 20 female socket, soldered under the bonnet", (xk(4), PI0[1] + 29, ZB - 3), (300, 0), "stack")
label("Proto bonnet: each header pad is the Pi pin below it", (PI0[0] + 8, PI0[1] + 30, ZBT), (150, -90), "stack")
label("M2.5 x 11 standoffs hold the boards together", (PI0[0] + 61.5, PI0[1] + 26.5, ZPT + 7), (-250, -10), "stack")
label("Drawn 8 mm apart: push down until the socket sits on the header's black base", (PI0[0] + 32, PI0[1] + 30, ZB),
      (-60, -170), "stack")


# the hub side, labelled in its own top view
label("Battery 2S (XT30); balance plug to the charger, off the board", (55, 138, 19), (0, -60), "hub")
label("B+", B_PLUS, (-30, -30), "hub")
label("15 A fuse: B+ to F", (153, 144, ZHT + 10), (0, -50), "hub")
label("+ rail (fused)", (176, RAIL_P, ZHT), (-160, -10), "hub")
label("- rail", (150, RAIL_N, ZHT), (-150, 0), "hub")
label("data line", (150, RAIL_D, ZHT), (-150, 10), "hub")
label("1000 uF across + and -", (CAP[0], CAP[1], ZHT + 14), (-120, -40), "hub")
label("6 servo sockets: pin 1 data, 2 +, 3 -", (161, 108, ZHT + 5), (-150, 60), "hub")
label("Adapter lead V to the + rail: powers the adapter only", (186.5, 112, 8), (240, -40), "hub")
label("G to the - rail", (184, 110, 8), (200, 20), "hub")
label("D to the data line", (189, 106, 8), (210, 60), "hub")
label("Regulator in: + and - from the rails' ends", (199, 140, 6), (150, 30), "hub")
label("Regulator out: 5 V to Pi pin 4, GND to pin 6", (REG[0] + 43, 153, 6), (-80, -90), "hub")
label("Bus adapter: jumper on A; power jack and screw terminal empty (live: tape the terminal)", (AD0[0] + 21, AD0[1] + 16, 5),
      (40, 60), "hub")
label("Serial lead to the Pi: TX 8, RX 10, GND 14", (AD0[0] + 41, AD0[1] + 16, 9), (-20, -70), "hub")


# ======================================================================== export and pictures
def build():
    OUT.mkdir(parents=True, exist_ok=True)
    kids = []
    for name, s, c, _ in PARTS:
        s.label, s.color = name, Color(*c)
        kids.append(s)
    comp = Compound(children=kids)
    comp.label = "crab-hd1910 wiring bench"
    export_step(comp, OUT / "wiring_bench.step")
    return comp


def projector(az, el, lookat, dist, fovy, W, H):
    """Pixel of a point in mm for mujoco's free camera (azimuth, elevation in degrees)."""
    az, el = math.radians(az), math.radians(el)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    up = np.array([-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)])
    right = np.cross(fwd, up)
    cam = np.asarray(lookat) - dist * fwd
    F = (H / 2) / math.tan(math.radians(fovy) / 2)

    def px(p):
        v = np.array(p) / 1000 - cam
        z = v @ fwd
        return W / 2 + F * (v @ right) / z, H / 2 - F * (v @ up) / z
    return px


def labelled(img, px, pic, path, fs=8.5):
    import matplotlib.pyplot as plt
    H, W = img.shape[:2]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    for text, p, (dx, dy), where in LABELS:
        if where != pic:
            continue
        x, y = px(p)
        ax.annotate(text, (x, y), xytext=(x + dx, y + dy), fontsize=fs, ha="center", va="center", color="#222",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#999", lw=0.5, alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color="#666", lw=0.6) if (dx or dy) else None)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def pictures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    from checks.common import fast_triangles
    from checks.pictures import _scene, render

    meshes, named = [], []
    for k, (name, s, c, g) in enumerate(PARTS):
        v, f = fast_triangles(s, 0.05, 0.3)
        if len(f):
            m = trimesh.Trimesh(np.asarray(v), np.asarray(f), process=False)
            meshes.append(((f"p{k}", m, c, None), g))
            named.append((name, m, c))
    web_model(named)
    model = _scene([m for m, _ in meshes])
    # top views, nearly orthographic (narrow field, far camera), labelled by projecting each label point
    model.vis.global_.fovy = 6.0
    for pic, centre, dist, (W, H) in (("top", (0.205, 0.103, 0.0), 2.51, (1600, 900)),
                                      ("pi", (0.300, 0.105, 0.0), 1.725, (1200, 1120)),
                                      ("hub", (0.170, 0.100, 0.0), 1.725, (1200, 1120))):
        img = render(model, views={pic: (90, -89.9)}, size=(W, H), lookat=np.array(centre), distance=dist)[pic]
        labelled(img, projector(90, -89.9, centre, dist, 6.0, W, H), pic,
                 OUT / ("wiring_bench_top.png" if pic == "top" else f"wiring_bench_top_{pic}.png"))
    model.vis.global_.fovy = 45.0
    shots = render(model, views={"overall": (90, -50)}, size=(1400, 850), lookat=np.array([0.215, 0.105, 0.0]),
                   distance=0.42)
    shots.update(render(model, views={"bonnet": (125, -50)}, size=(1200, 800),
                        lookat=np.array([0.30, 0.115, 0.012]), distance=0.2))
    shots.update(render(model, views={"hub": (250, -45)}, size=(1200, 800), lookat=np.array([0.16, 0.125, 0.0]),
                        distance=0.17))
    for k, img in shots.items():
        plt.imsave(OUT / f"wiring_bench_{k}.png", img)
    # the Pi and its bonnet alone, from low down, labelled
    stack = _scene([m for m, g in meshes if g == "stack"])
    stack.vis.global_.fovy = 30.0
    look, view, dist = (0.296, 0.132, 0.013), (250, -12), 0.17
    img = render(stack, views={"stack": view}, size=(1400, 800), lookat=np.array(look), distance=dist)["stack"]
    labelled(img, projector(*view, look, dist, 30.0, 1400, 800), "stack", OUT / "wiring_bench_stack.png", fs=10)
    manifest()


PICTURES = (("wiring_bench_top.png", "The whole bench from above, labelled"),
            ("wiring_bench_top_hub.png", "The hub side from above: battery, fuse, rails, sockets, adapter lead, regulator"),
            ("wiring_bench_top_pi.png", "The Pi side from above: the bonnet's lines and every device's wires"),
            ("wiring_bench_stack.png", "How the bonnet plugs onto the Pi (drawn 8 mm apart)"),
            ("wiring_bench_bonnet.png", "The bonnet and its devices in 3D"),
            ("wiring_bench_hub.png", "The hub in 3D"),
            ("wiring_bench_overall.png", "The whole bench in 3D"))


def web_model(named):
    """The bench for Robot Studio's Electronics tab: one mesh per part name and colour (hovering names it), in metres,
    z up, as a light GLB."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    groups: dict = {}
    for name, m, c in named:
        groups.setdefault((name, tuple(c)), []).append(m)
    scene, seen = trimesh.Scene(), {}
    for (name, c), ms in groups.items():
        seen[name] = seen.get(name, 0) + 1
        key = name if seen[name] == 1 else f"{name} #{seen[name]}"      # the tab drops the " #n"
        mesh = trimesh.util.concatenate(ms)
        mesh.apply_scale(0.001)
        mesh.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(
            name=key, baseColorFactor=[int(round(255 * v)) for v in c], metallicFactor=0.0, roughnessFactor=0.65))
        scene.add_geometry(mesh, geom_name=key, node_name=key)
    scene.export(OUT / "wiring_bench_web.glb")


def manifest():
    """bench.json: what the Electronics tab shows (the model and the pictures), relative to this folder."""
    import datetime
    import json
    pics = [{"file": f, "caption": c} for f, c in PICTURES if (OUT / f).exists()]
    (OUT / "bench.json").write_text(json.dumps({
        "glb": "wiring_bench_web.glb", "pictures": pics, "source": "robots/crab-hd1910-hang/cad/wiring_bench.py",
        "built": datetime.datetime.now().isoformat(timespec="seconds")}, indent=2) + "\n")


if __name__ == "__main__":
    build()
    pictures()
    print("wrote", OUT)
