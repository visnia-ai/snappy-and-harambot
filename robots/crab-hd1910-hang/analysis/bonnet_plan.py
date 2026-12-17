"""The Perma Proto Bonnet Mini's plan (2026-10-29): what plugs or solders where, so nothing is soldered to the Pi's
pins and the bonnet's own rails and 3-hole strips do the wiring. It places the IMU (soldered across the strips), every
header and every link on the bonnet's real holes, checks that the parts and plugs clear each other, counts the links
and draws the plan: out/bonnet_plan.png.

    .venv/bin/python robots/crab-hd1910-hang/analysis/bonnet_plan.py

Sources: the bonnet's holes and copper from Adafruit's board file (github.com/adafruit/Adafruit-Perma-Proto-Bonnet-PCB);
the BNO085 board (4754) and the MAX98357A board (3006) from their STEPs in vendor/adafruit and Adafruit's board file for
the BNO08x (pin names); the Pi's pins from parts/ELECTRONICS.md (Wiring). Heights over the bonnet from the crab's CAD
(the dome leaves 7.5-9 mm over the strips, 6.5-8 over the breakout row, 5.8-7.5 at the header edge): every plug is a
right-angle header with its housing lying on the board.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
P = 2.54
STRIP_X = lambda k: 9.65 + P * (k - 1)          # noqa: E731  strips 1..19
RAIL_X = lambda j: 7.11 + P * (j - 1)           # noqa: E731  rail holes 1..21 (5 V 1..8, 3.3 V 9..21, GND 1..21)
C_X = lambda n: 2.03 + P * (n - 1)              # noqa: E731  breakout pads 1..25
A_Y, B_Y, C_Y, V_Y, G_Y = (18.97, 16.43, 13.89), (6.27, 3.73, 1.19), 22.15, 11.35, 8.81
BREAKOUT = ["SDA", "SCL", "TXD", "RXD", "GPIO4", "GPIO17", "GPIO18", "GPIO27", "GPIO22", "GPIO23", "GPIO24", "GPIO25",
            "MOSI", "MISO", "SCLK", "CE0", "CE1", "GPIO5", "GPIO6", "GPIO12", "GPIO13", "GPIO16", "GPIO19", "GPIO20",
            "GPIO21"]
PI_PIN = {"SDA": 3, "SCL": 5, "TXD": 8, "RXD": 10, "GPIO4": 7, "GPIO17": 11, "GPIO18": 12, "GPIO27": 13, "GPIO22": 15,
          "GPIO23": 16, "GPIO24": 18, "GPIO25": 22, "MOSI": 19, "MISO": 21, "SCLK": 23, "CE0": 24, "CE1": 26, "GPIO5": 29,
          "GPIO6": 31, "GPIO12": 32, "GPIO13": 33, "GPIO16": 36, "GPIO19": 35, "GPIO20": 38, "GPIO21": 40}


def hole(name: str) -> tuple[float, float]:
    """A hole by name, as three/hubAssembly.ts's bonnetHole: C1..C25 or a line's name, A1.1..B19.3 (.1 nearest the
    header), 5V.n, 3V3.n, GND.n, L1..L10 / R1..R10 (the loose holes at the short edges)."""
    if name in BREAKOUT:
        return C_X(BREAKOUT.index(name) + 1), C_Y
    if name[0] == "C" and name[1:].isdigit():
        return C_X(int(name[1:])), C_Y
    if name[0] in "AB" and "." in name:
        k, i = name[1:].split(".")
        return STRIP_X(int(k)), (A_Y if name[0] == "A" else B_Y)[int(i) - 1]
    if name.startswith("5V."):
        return RAIL_X(int(name[3:])), V_Y
    if name.startswith("3V3."):
        return RAIL_X(int(name[4:]) + 8), V_Y
    if name.startswith("GND."):
        return RAIL_X(int(name[4:])), G_Y
    if name[0] in "LR":
        i = int(name[1:]) - 1
        x = (4.57 if i % 2 else 2.03) if name[0] == "L" else (60.45 if i % 2 else 62.99)
        return x, G_Y + P * (i // 2)
    raise KeyError(name)


# ---- the plan: the IMU soldered on, the amplifier off the bonnet (on the audio harness with the microphones). This
# build (2026-10-29, the user) fits the UBEC, the UART, the IMU and both microphones: `now`; the eyes and the amplifier
# come later, their room kept.
IMU = {"name": "BNO085 (soldered)", "pins_top": ["INT", "SDA", "SCL", "GND", "3Vo", "VIN"], "strips": range(3, 9),
       "pins_bottom": ["CS", "DI", "RST", "P1", "P0", "BT"], "height": 2.5 + 1.57 + 2.96}  # on its header's plastic
# its board, 25.4 x 22.86 (Adafruit's STEP: its pins 6.85 to 19.55 from one short edge), turned so its VIN-INT row sits
# in the upper strips' top holes and its other row 7 pitches below in the lower strips' bottom holes (Adafruit's pins:
# VIN 3Vo GND SCL SDA INT / BT P0 P1 RST DI CS), VIN in strip 8
IMU_BOX = (STRIP_X(3) - (25.4 - 19.55), STRIP_X(8) + 6.85, B_Y[2] - 2.54, A_Y[0] + 2.54)
HEADERS = [  # id, what, pins, way the plug lies, wires, in this build
    ("J1", "UBEC 5 V in (JR plug, its signal way empty)", ["5V.1", "GND.1"], "-x", "UBEC out +, -", True),
    ("J2", "UART to the bus adapter", ["TXD", "RXD"], "+y", "TX, RX", True),
    ("J3", "UART ground", ["L10"], "+y", "GND", True),
    ("J4", "Eyes (DualEye): signals (as soldered: a 10-pin on C12-C21 and a 1-pin on C22, C12's pin clipped)",
     [f"C{n}" for n in range(13, 23)], "+y",
     "MOSI, (MISO unused), SCLK, CE0, CE1, DC, RST, RST2, BL, BL2", True),
    ("J5", "Eyes: power", ["3V3.13", "GND.21"], "+x", "3.3 V, GND", True),
    ("J6", "Microphones, and the amplifier later (one 7-way plug)", [f"A{k}.1" for k in range(13, 20)], "-y",
     "BCLK, LRCLK, mic DATA, (amp DIN), (amp 5 V), 3.3 V, GND", True),
]
# header plastic with no pin to plug: C12, where J4's 10-pin went one hole left (2026-11-03, the user), its pin clipped
# flush (pad #25, GPIO25: used by nothing); J4's C22 is a 1-pin header beside it
CLIPPED = {"J4": ["C12"]}
LINKS = [  # insulated wire on the underside (from, to, what, in this build); between neighbouring holes a bare bridge
    ("A4.2", "SDA", "IMU SDA", True), ("A5.2", "SCL", "IMU SCL", True), ("A6.3", "GND.7", "IMU GND", True),
    ("A8.3", "3V3.1", "IMU VIN", True), ("GND.2", "L8", "UART GND", True), ("L8", "L10", "UART GND, to J3's pin", True),
    ("A13.2", "GPIO18", "BCLK (pin 12)", True), ("A14.2", "GPIO19", "LRCLK (pin 35)", True),
    ("A15.2", "GPIO20", "mic DATA (pin 38)", True), ("A16.2", "GPIO21", "amp DIN (pin 40)", True),
    ("A17.3", "5V.8", "amp 5 V", True), ("A18.3", "3V3.11", "mics 3.3 V", True), ("A19.3", "GND.20", "audio GND", True),
]
HOUSING = 2.6   # a Dupont or JR housing's thickness, lying on the board (estimate)
# no 5 V bypass (2026-11-02, the user: dropped): every peripheral at its most draws about 1.7 A at 5 V (the Pi 3 A+
# about 1.0, the camera 0.2, the amp's loudest 0.4, the rest under 0.1; estimates), where the bonnet's 0.4 mm
# trace to pins 2 and 4 warms about 21 C and drops about 0.06 V (IPC-2221, 1 oz copper assumed)
# each header's pins, in order: the signal, what it joins on the bonnet, where its cable goes (the devices' sides from
# hub_assembly.json and parts/ELECTRONICS.md; the eyes' pin names to match on their board)
PIN_INFO = {
    "J1": [("+5 V", "+5V rail: Pi pins 2 and 4", "UBEC output +, red (its JR plug; the plug's third, signal way stays "
                                                  "empty, past pin 1)"),
           ("GND", "GND rail: every Pi GND pin", "UBEC output -, black")],
    "J2": [("TXD", "pad TXD: Pi pin 8 (GPIO14)", "bus adapter's UART TX (Waveshare wires TX to TX; check its print)"),
           ("RXD", "pad RXD: Pi pin 10 (GPIO15)", "bus adapter's UART RX")],
    "J3": [("GND", "GND rail, by W5 and W6", "bus adapter's UART GND (its own 1-way housing)")],
    "J4": [("MOSI", "pad MOSI: Pi pin 19 (GPIO10)", "eyes: data in (DIN) (later)"),
           ("MISO", "pad MISO: Pi pin 21 (GPIO9)", "nothing: the eyes send no data back (later)"),
           ("SCLK", "pad CLK: Pi pin 23 (GPIO11)", "eyes: clock (CLK) (later)"),
           ("CE0", "pad CE0: Pi pin 24 (GPIO8)", "eyes: chip select 1 (later)"),
           ("CE1", "pad CE1: Pi pin 26 (GPIO7)", "eyes: chip select 2 (later)"),
           ("GPIO5", "pad #5: Pi pin 29", "eyes: DC (later)"),
           ("GPIO6", "pad #6: Pi pin 31", "eyes: reset 1 (later)"),
           ("GPIO12", "pad #12: Pi pin 32", "eyes: reset 2 (later)"),
           ("GPIO13", "pad #13: Pi pin 33", "eyes: backlight 1 (later)"),
           ("GPIO16", "pad #16: Pi pin 36", "eyes: backlight 2 (later)")],
    "J5": [("+3.3 V", "+3V rail: Pi pins 1 and 17", "eyes: VCC (later)"),
           ("GND", "GND rail", "eyes: GND (later)")],
    "J6": [("BCLK", "pad #18: Pi pin 12, by W7", "both mics' BCLK; the amplifier's BCLK later"),
           ("LRCLK", "pad #19: Pi pin 35, by W8", "both mics' WS; the amplifier's LRC later"),
           ("mic DATA", "pad #20: Pi pin 38, by W9", "both mics' DATA"),
           ("amp DIN", "pad #21: Pi pin 40, by W10", "the amplifier's DIN (later; way empty now)"),
           ("amp 5 V", "+5V rail, by W11", "the amplifier's Vin (later; way empty now)"),
           ("+3.3 V", "+3V rail, by W12", "both mics' VDD"),
           ("GND", "GND rail, by W13", "both mics' GND; the amplifier's GND later")],
}
TAG_AT = {"J1": (-5.0, 15.5), "J2": (13.5, 32.6), "J3": (0.5, 32.6), "J4": (30.0, 32.6), "J5": (70.0, 15.5), "J6": (35.0, 21.0)}      # each header's tag on the plan (mm), a leader to the header
ROWS = {C_Y: "A", A_Y[0]: "B", A_Y[1]: "C", A_Y[2]: "D", V_Y: "E", G_Y: "F", B_Y[0]: "G", B_Y[1]: "H", B_Y[2]: "I"}
NOTES = ("Soldered on the bonnet:\n"
         "- the kit's 2 x 20 socket: 40 joints (the Pi plugs into it;\n  nothing is soldered to the Pi)\n"
         "- the IMU by its 12 pins: B6-B11 (INT, SDA, SCL, GND, 3Vo,\n  VIN) and I6-I11 (CS, DI, RST, P1, P0, BT, unused)\n"
         "- all six headers now: J1 (2 pins), J2 (2), J3 (1), J4 (10),\n  J5 (2), J6 (7); the eyes and the amp plug in later\n\n"         "The order (everything on top first):\n"         "1. the socket; trim its inner-row joints short for Pi pins\n  1, 3 (under J2's plastic) and 19-39 (under J4's)\n"         "2. the headers J1-J6, then the IMU\n"         "3. the wires, laid flat underneath: each end stripped and\n  tinned about 1.5 mm, laid on its tinned pad, reflowed\n"         "  (use little solder: some holes are under a header's\n  plastic or the IMU on top)\n"         "4. W6 onto J3's pin joint\n\n"
         "Off the bonnet:\n"
         "- the mics: J6's harness to the left mic, on to the right one;\n  the right one's SEL joined to its VDD\n"
         "- the amplifier (later): off the bonnet by the speaker, on J6's\n  harness (its BCLK, LRCLK and GND wires "
         "branch to it)\n"
         "- the camera: its own ribbon to the Pi's camera port\n"
         "- the UBEC: J1 only; the bus adapter: J2 and J3 only (its\n  power and D come from the hub)")


def grid(name: str) -> str:
    """A hole by the grid drawn on the plan: its row letter (A the GPIO pads, B-D the upper strips, E the +5V/+3V rail,
    F the GND rail, G-I the lower strips) and its column, 1-25 from the left edge (the socket at the top)."""
    x, y = hole(name)
    return f"{ROWS[min(ROWS, key=lambda r: abs(r - y))]}{round((x - C_X(1)) / P) + 1}"


def plug_box(pins, way):
    """A right-angle header's plastic and its plug's footprint (x0, x1, y0, y1): the body 1-3.5 mm past the holes, the
    housing 14 mm on from there."""
    xs, ys = zip(*(hole(p) for p in pins))
    d = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}[way]
    lo_x, hi_x, lo_y, hi_y = min(xs) - 1.27, max(xs) + 1.27, min(ys) - 1.27, max(ys) + 1.27
    a0, a1 = 1.0, 3.6 + 14.0
    if d[0]:
        x = xs[0]
        return (x + a0, x + a1, lo_y, hi_y) if d[0] > 0 else (x - a1, x - a0, lo_y, hi_y)
    y = ys[0]
    return (lo_x, hi_x, y + a0, y + a1) if d[1] > 0 else (lo_x, hi_x, y - a1, y - a0)


def overlap(a, b):
    return min(a[1], b[1]) - max(a[0], b[0]) > 1e-6 and min(a[3], b[3]) - max(a[2], b[2]) > 1e-6


def main():
    used = {}
    for jid, _, pins, _, _, _ in HEADERS:
        for p in pins:
            assert p not in used, f"{p} used twice ({used[p]}, {jid})"
            used[p] = jid
    near = lambda a, b: max(abs(hole(a)[0] - hole(b)[0]), abs(hole(a)[1] - hole(b)[1])) <= P + 0.1  # noqa: E731
    for a, b, what, _ in LINKS:
        # an insulated wire needs a hole of its own; a bare bridge between neighbouring pads may meet a pin's pad
        for p in (a, b):
            assert near(a, b) or p not in used, f"link {what}: {p} holds {used[p]}'s pin"
    imu_pins = [f"A{k}.1" for k in IMU["strips"]] + [f"B{k}.3" for k in IMU["strips"]]
    for p in imu_pins:
        assert p not in used, p
    for a, b, what, _ in LINKS:
        assert a not in imu_pins and b not in imu_pins, f"link {what} ends in an IMU pin's hole"
    boxes = {jid: plug_box(pins, way) for jid, _, pins, way, _, _ in HEADERS}
    clash = [(a, b) for a in boxes for b in boxes if a < b and overlap(boxes[a], boxes[b])]
    clash += [(j, "IMU") for j, bx in boxes.items() if overlap(bx, IMU_BOX)]
    long = sum(1 for a, b, _, _ in LINKS if max(abs(hole(a)[0] - hole(b)[0]), abs(hole(a)[1] - hole(b)[1])) > P + 0.1)
    print(f"{len(HEADERS)} headers, {len(LINKS)} links ({len(LINKS) - long} bare bridges between neighbouring holes); "
          f"clashes: {clash or 'none'}; IMU {IMU['height']:.1f} mm over the bonnet, plugs about {1.6 + HOUSING:.1f}")

    now_links = [k for k in LINKS if k[3]]
    now_long = sum(1 for a, b, _, _ in now_links if not near(a, b))
    print(f"this build: {sum(h[5] for h in HEADERS)} headers, {len(now_links)} links ({len(now_links) - now_long} bare "
          f"bridges), the IMU")

    # ---- the picture: the bonnet as Adafruit prints it (socket at the top), a grid to count holes by on the real board
    # (rows A-I from the GPIO pads down, columns 1-25 from the left edge), every plug, part and wire, and legends
    fig = plt.figure(figsize=(16, 21))
    ax = fig.add_axes([0.03, 0.605, 0.94, 0.38])
    W = {"5V": "#e0393e", "3V3": "#f28c28", "GND": "#2a6fd6"}
    ax.add_patch(FancyBboxPatch((0, 0), 65, 30, boxstyle="round,pad=0,rounding_size=3", fc="#f7f6f0", ec="#666", lw=1.5))
    for cx, cy in ((3.5, 3.5), (61.5, 3.5), (3.5, 26.5), (61.5, 26.5)):
        ax.add_patch(Circle((cx, cy), 1.375, fc="white", ec="#999", lw=1, zorder=2))
    # the bonnet's own copper, quiet: the strips (tan) and the rails (red 5 V, orange 3.3 V, blue GND) under the holes
    for k in range(1, 20):
        for ys in (A_Y, B_Y):
            ax.plot([STRIP_X(k)] * 2, [min(ys), max(ys)], color="#d8cba4", lw=3.4, solid_capstyle="round", zorder=1)
    ax.plot([RAIL_X(1), RAIL_X(8)], [V_Y] * 2, color=W["5V"], lw=3.0, alpha=0.55, zorder=1)
    ax.plot([RAIL_X(9), RAIL_X(21)], [V_Y] * 2, color=W["3V3"], lw=3.0, alpha=0.55, zorder=1)
    ax.plot([RAIL_X(1), RAIL_X(21)], [G_Y] * 2, color=W["GND"], lw=3.0, alpha=0.55, zorder=1)
    pts = [hole(f"C{n}") for n in range(1, 26)] + [hole(f"{s}{k}.{i}") for s in "AB" for k in range(1, 20) for i in (1, 2, 3)]
    pts += [hole(f"5V.{j}") for j in range(1, 9)] + [hole(f"3V3.{j}") for j in range(1, 14)]
    pts += [hole(f"GND.{j}") for j in range(1, 22)] + [hole(f"{s}{i}") for s in "LR" for i in range(1, 11)]
    ax.scatter(*zip(*pts), s=20, facecolors="white", edgecolors="#c2a35a", linewidths=0.7, zorder=2)
    POWER = {2: W["5V"], 4: W["5V"], 1: W["3V3"], 17: W["3V3"], **{g: W["GND"] for g in (6, 9, 14, 20, 25, 30, 34, 39)}}
    for n in range(1, 41):                                   # the 2 x 20 socket's joints (from underneath onto the Pi)
        ax.scatter([8.37 + P * ((n - 1) // 2)], [25.24 if n % 2 else 27.78], s=16 if n in POWER else 9,
                   color=POWER.get(n, "#cfcfcf"), zorder=2)
    ax.text(8.37 - 1.0, 25.24, "1", ha="right", va="center", fontsize=6, color="#777")
    ax.text(8.37 - 1.0, 27.78, "2", ha="right", va="center", fontsize=6, color="#777")
    ax.text(57.5, 29.0, "socket joints, Pi pins 1-40", ha="right", va="center", fontsize=6.5, color="#888")
    # the silkscreen, where Adafruit prints it: the pads' names alternately over and under the pad row, +5V, +3V, GND
    PRINTED = {"GPIO17": "#17", "GPIO18": "#18", "GPIO27": "#27", "GPIO22": "#22", "GPIO23": "#23", "GPIO24": "#24",
               "GPIO25": "#25", "GPIO4": "#4", "GPIO5": "#5", "GPIO6": "#6", "GPIO12": "#12", "GPIO13": "#13",
               "GPIO16": "#16", "GPIO19": "#19", "GPIO20": "#20", "GPIO21": "#21", "SCLK": "CLK"}
    UNDER = {"TXD", "GPIO4", "GPIO18", "GPIO22", "GPIO24", "MOSI", "SCLK", "CE1", "GPIO6", "GPIO13", "GPIO19"}
    for n, s in enumerate(BREAKOUT, 1):
        ax.text(C_X(n), C_Y + (-0.95 if s in UNDER else 0.95), PRINTED.get(s, s), ha="center",
                va="top" if s in UNDER else "bottom", fontsize=5.5, color="#666", zorder=3)
    ax.text(RAIL_X(1) - 0.3, V_Y + 0.9, "+5V", ha="center", va="bottom", fontsize=6.5, color=W["5V"])
    ax.text(RAIL_X(21) + 0.4, V_Y + 0.9, "+3V", ha="center", va="bottom", fontsize=6.5, color=W["3V3"])
    ax.text(RAIL_X(1) - 0.3, G_Y - 0.9, "GND", ha="center", va="top", fontsize=6.5, color=W["GND"])
    # the grid (not printed on the board: count the holes)
    for n in range(1, 26):
        ax.text(C_X(n), -1.5, str(n), ha="center", va="top", fontsize=7, color="#888")
    for y, r in ROWS.items():
        ax.text(-0.8, y, r, ha="right", va="center", fontsize=8, color="#888", fontweight="bold", zorder=8)

    def fade(now):
        return 1.0 if now else 0.4

    # the IMU, soldered across the strips: its outline and its 12 pins
    x0, x1, y0, y1 = IMU_BOX
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#285481", alpha=0.08, ec="#285481", lw=1.3, zorder=3))
    ax.text(x1 - 0.5, y0 + 0.4, "IMU (BNO085), soldered 2.5 mm up on its header's plastic", ha="right", va="bottom", fontsize=7,
            color="#1d3d5f", fontweight="bold", zorder=6)
    for k, top, bot in zip(IMU["strips"], IMU["pins_top"], IMU["pins_bottom"]):
        ax.text(STRIP_X(k), A_Y[0] - 0.95, top, ha="center", va="top", fontsize=5.3, color="#1d3d5f", zorder=6)
        ax.text(STRIP_X(k), B_Y[2] + 0.95, bot, ha="center", va="bottom", fontsize=5.3, color="#1d3d5f", zorder=6)
    ax.scatter(*zip(*(hole(p) for p in imu_pins)), s=24, color="#1d3d5f", zorder=5)
    # the headers, bold: the plastic over its pins, its pins numbered, its tag; the plug's footprint, light, beside it
    for jid, what, pins, way, wires, now in HEADERS:
        bx = boxes[jid]
        ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2], fc="#888", alpha=0.13 * fade(now) + 0.02,
                               ec="none", zorder=3.5))
        xs, ys = zip(*(hole(p) for p in pins))
        hx0, hx1, hy0, hy1 = min(xs) - 1.2, max(xs) + 1.2, min(ys) - 1.2, max(ys) + 1.2
        ax.add_patch(FancyBboxPatch((hx0, hy0), hx1 - hx0, hy1 - hy0, boxstyle="round,pad=0,rounding_size=0.4",
                                    fc="#1b1b1b" if now else "white", ec="#1b1b1b" if now else "#888", lw=1.0,
                                    ls="-" if now else "--", zorder=6))
        for i, (x, y) in enumerate(zip(xs, ys), 1):
            ax.scatter([x], [y], s=10, color="white" if now else "#888", zorder=7)
            if len(pins) > 1:
                ox, oy = ((0, 1.55) if way in ("-y",) else (0, -1.55)) if len(set(ys)) == 1 else (1.55, 0)
                if way == "+x":
                    ox = -1.55
                ax.text(x + ox, y + oy, str(i), ha="center", va="center", fontsize=5.5, color="#b00" if now else "#999",
                        fontweight="bold", zorder=8)
        cx, cy = (bx[0] + bx[1]) / 2, (bx[2] + bx[3]) / 2
        ax.text(cx, cy, f"{jid}'s plug lies here", ha="center", va="center", fontsize=6, color="#666",
                style="italic", alpha=fade(now), zorder=4, rotation=90 if way in ("+y", "-y") and len(pins) < 3 else 0)
        tx, ty = TAG_AT[jid]
        qx, qy = min(max(tx, hx0), hx1), min(max(ty, hy0), hy1)       # the leader: tag to the header's nearest edge
        ax.plot([tx, qx], [ty, qy], color="#222" if now else "#aaa", lw=0.8, zorder=8.5)
        ax.text(tx, ty, jid + ("" if now else " later"), ha="center", va="center", fontsize=10, fontweight="bold",
                color="#111" if now else "#777", zorder=9,
                bbox=dict(boxstyle="round,pad=0.25", fc="#ffd84d" if now else "#f4f0dc", ec="#222" if now else "#aaa",
                          lw=0.8))
    # the wires on the underside, each numbered
    for k, (a, b, what, now) in enumerate(LINKS, 1):
        (ax_, ay), (bx_, by) = hole(a), hole(b)
        bare = near(a, b)
        ax.plot([ax_, bx_], [ay, by], color="#14995a", lw=3.0 if bare else 1.6, ls="-" if bare else (0, (3, 1.5)),
                alpha=fade(now), zorder=5, solid_capstyle="round")
        t = 0.5 if bare else 0.38
        mx, my = ax_ + (bx_ - ax_) * t, ay + (by - ay) * t
        ax.text(mx + (0.9 if bare else 0.0), my, f"W{k}", fontsize=6, color="#0d6b38", alpha=fade(now), zorder=8,
                ha="left" if bare else "center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.9))
    ax.set_xlim(-14, 79)
    ax.set_ylim(-4, 41)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Perma Proto Bonnet Mini: every plug, part and wire (the socket onto the Pi at the top, as in Adafruit's "
                 "photo). Everything on the board is soldered now; the eyes and the amp plug in later", fontsize=12, fontweight="bold", loc="left")
    key = [Patch(fc="#1b1b1b", ec="#1b1b1b", label="a header (right-angle), soldered in: white dots its pins, red its pin numbers"),
           Line2D([], [], ls="", marker="o", color="#1d3d5f", label="an IMU pin, soldered in"),
           Patch(fc="#888", alpha=0.15, label="where its plug lies flat, off the header's pins"),
           Line2D([], [], color="#14995a", lw=1.6, ls=(0, (3, 1.5)), label="W: insulated wire on the underside"),
           Line2D([], [], color="#14995a", lw=3.0, label="W: bare bridge between neighbouring holes"),
           Line2D([], [], color=W["5V"], lw=3, alpha=0.55, label="+5V rail (Pi pins 2, 4)"),
           Line2D([], [], color=W["3V3"], lw=3, alpha=0.55, label="+3V rail (Pi pins 1, 17)"),
           Line2D([], [], color=W["GND"], lw=3, alpha=0.55, label="GND rail (every Pi GND pin)"),
           Line2D([], [], color="#d8cba4", lw=3.4, label="3-hole strip: joins its 3 holes only"),
           Line2D([], [], ls="", marker="o", mfc="white", mec="#c2a35a", label="GPIO pad (row A): one Pi pin each, "
                  "as printed")]
    k_ax = fig.add_axes([0.03, 0.56, 0.94, 0.045])
    k_ax.axis("off")
    k_ax.legend(handles=key, loc="upper left", ncol=3, fontsize=8, frameon=False)

    # ---- the legends: each plug's pins, each wire, what else is soldered
    def table(rect, title, cols, rows, widths, now_col=None):
        t_ax = fig.add_axes(rect)
        t_ax.axis("off")
        t_ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
        tb = t_ax.table(cellText=rows, colLabels=cols, colWidths=widths, loc="upper left", cellLoc="left")
        tb.auto_set_font_size(False)
        tb.set_fontsize(7.6)
        tb.scale(1, 1.28)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor("#ccc")
            if r == 0:
                cell.set_facecolor("#eee")
                cell.set_text_props(fontweight="bold")
            elif now_col is not None and rows[r - 1][now_col] == "later":
                cell.set_text_props(color="#888")
        return tb

    plug_rows = []
    for jid, what, pins, way, wires, now in HEADERS:
        for k, (p, (sig, joins, to)) in enumerate(zip(pins, PIN_INFO[jid]), 1):
            plug_rows.append([jid if k == 1 else "", str(k), grid(p), sig, joins, to,
                              "now" if (now and "(later" not in to) else "later"])
    table([0.03, 0.30, 0.94, 0.245], "Plugs: what each header pin carries (holes by the grid above: row letter, "
          "column number)", ["Plug", "Pin", "Hole", "Signal", "Joined on the bonnet to", "Its cable goes to", "Device"],
          plug_rows, [0.04, 0.03, 0.04, 0.08, 0.30, 0.43, 0.05], now_col=6)
    link_rows = [[f"W{k}", grid(a), grid(b), "bare bridge" if near(a, b) else "insulated", what,
                  "now" if now else "later"] for k, (a, b, what, now) in enumerate(LINKS, 1)]
    table([0.03, 0.03, 0.62, 0.245], "Wires on the underside, all 26 AWG (laid flat, ends lap-soldered onto their pads, after the headers and the IMU)",
          ["Wire", "From", "To", "Kind", "What", "When"], link_rows, [0.06, 0.06, 0.12, 0.16, 0.52, 0.08], now_col=5)
    n_ax = fig.add_axes([0.67, 0.03, 0.30, 0.245])
    n_ax.axis("off")
    n_ax.set_title("Also soldered, and off the bonnet", fontsize=10.5, fontweight="bold", loc="left")
    n_ax.text(0, 0.98, NOTES, va="top", ha="left", fontsize=7.8, wrap=True, linespacing=1.45)
    out = HERE / "out" / "bonnet_plan.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=125, bbox_inches="tight", pad_inches=0.3)
    print(out)


def underside():
    """The wires' side: the bonnet turned over left to right (the socket still at the top, column 1 now at the right),
    every hole a wire goes in, every joint already there, and the wires numbered in the order to solder them:
    out/bonnet_underside.png."""
    near = lambda a, b: max(abs(hole(a)[0] - hole(b)[0]), abs(hole(a)[1] - hole(b)[1])) <= P + 0.1  # noqa: E731
    mx = lambda x: 65.0 - x                                                    # noqa: E731  turned over
    fig = plt.figure(figsize=(16, 16))
    ax = fig.add_axes([0.03, 0.545, 0.94, 0.44])
    ax.add_patch(FancyBboxPatch((0, 0), 65, 30, boxstyle="round,pad=0,rounding_size=3", fc="#f2efe6", ec="#666", lw=1.5))
    # the socket's plastic body under the board here, and the two standoffs
    ax.add_patch(Rectangle((mx(57.9), 23.97), 57.9 - 7.1, 29.05 - 23.97, fc="#2b2b2b", ec="none", alpha=0.85, zorder=3))
    ax.text(32.5, 28.3, "the 2 x 20 socket's body (it plugs onto the Pi): nothing is soldered here", ha="center",
            va="center", fontsize=7.5, color="white", zorder=4)
    for x in (3.5, 61.5):
        ax.add_patch(Circle((mx(x), 26.5), 2.5, fc="#b9b9b9", ec="#777", zorder=3.5))
    for x in (3.5, 61.5):
        ax.add_patch(Circle((mx(x), 3.5), 1.375, fc="white", ec="#999", zorder=2))
    # the copper on this side: the strips' links and the rails
    for k in range(1, 20):
        for ys in (A_Y, B_Y):
            ax.plot([mx(STRIP_X(k))] * 2, [min(ys), max(ys)], color="#d8cba4", lw=3.4, solid_capstyle="round", zorder=1)
    ax.plot([mx(RAIL_X(1)), mx(RAIL_X(8))], [V_Y] * 2, color="#e0393e", lw=3.0, alpha=0.5, zorder=1)
    ax.plot([mx(RAIL_X(9)), mx(RAIL_X(21))], [V_Y] * 2, color="#f28c28", lw=3.0, alpha=0.5, zorder=1)
    ax.plot([mx(RAIL_X(1)), mx(RAIL_X(21))], [G_Y] * 2, color="#2a6fd6", lw=3.0, alpha=0.5, zorder=1)
    pts = [hole(f"C{n}") for n in range(1, 26)] + [hole(f"{s}{k}.{i}") for s in "AB" for k in range(1, 20) for i in (1, 2, 3)]
    pts += [hole(f"5V.{j}") for j in range(1, 9)] + [hole(f"3V3.{j}") for j in range(1, 14)]
    pts += [hole(f"GND.{j}") for j in range(1, 22)] + [hole(f"{s}{i}") for s in "LR" for i in range(1, 11)]
    ax.scatter([mx(x) for x, _ in pts], [y for _, y in pts], s=20, facecolors="white", edgecolors="#c2a35a",
               linewidths=0.7, zorder=2)
    # the headers: soldered from this side. Their plastic is on the other side (outlined, seen through the board); here
    # their joints, numbered from pin 1, and each header's tag
    for jid, _, pins, way, _, _ in HEADERS:
        xs, ys = zip(*(hole(p) for p in pins))
        hx0, hx1, hy0, hy1 = min(xs) - 1.2, max(xs) + 1.2, min(ys) - 1.2, max(ys) + 1.2
        ax.add_patch(FancyBboxPatch((mx(hx1), hy0), hx1 - hx0, hy1 - hy0, boxstyle="round,pad=0,rounding_size=0.4",
                                    fc="#ffd84d", alpha=0.28, ec="#222", lw=1.1, ls="--", zorder=3.6))
        ax.scatter([mx(x) for x in xs], ys, s=120, color="#d9d9d9", edgecolors="#111", linewidths=1.6, zorder=4.5)
        for i, (x, y) in enumerate(zip(xs, ys), 1):
            if len(pins) == 1:
                continue
            ox, oy = (0.0, 1.7 if y > 20 else -1.7) if len(set(ys)) == 1 else ((1.75 if jid == "J1" else -1.75), 0.0)
            ax.text(mx(x) + ox, y + oy, str(i), ha="center", va="center", fontsize=6.5, color="#b00", fontweight="bold",
                    zorder=9, bbox=dict(fc="white", ec="none", pad=0.05, alpha=0.85))
        tx, ty = TAG_AT[jid]
        tx = mx(tx)
        qx, qy = min(max(tx, mx(hx1)), mx(hx0)), min(max(ty, hy0), hy1)
        ax.plot([tx, qx], [ty, qy], color="#222", lw=0.8, zorder=8.5)
        ax.text(tx, ty, jid, ha="center", va="center", fontsize=10, fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.25", fc="#ffd84d", ec="#222", lw=0.8))
        # which way its right-angle pins point (and its plug lies), seen through the board: x turned over
        d = {"+x": (-1, 0), "-x": (1, 0), "+y": (0, 1), "-y": (0, -1)}[way]
        if d[1]:                                    # from the outline's edge on that side, a few arrows along it
            ey = (hy1 if d[1] > 0 else hy0) + (d[1] * 1.3 if len(xs) > 1 else 0.0)     # past the pin numbers
            xs_ = [mx(x) for x in xs]
            starts = [(x, ey) for x in ([xs_[0], xs_[-1]] if len(xs_) > 2 else xs_)]
        else:
            ex = mx(hx0) if d[0] > 0 else mx(hx1)
            starts = [(ex, y) for y in ys]
        for sx, sy in starts:
            ax.annotate("", (sx + d[0] * 3.6, sy + d[1] * 3.6), (sx, sy), zorder=9.5,
                        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.6", color="#e8590c", lw=2.2,
                                        shrinkA=0, shrinkB=0))
        lx, ly = ((starts[0][0] + starts[-1][0]) / 2 + d[0] * 4.4, starts[0][1] + d[1] * (4.4 if len(starts) == 1 else 1.8))
        ax.text(lx, ly, "pins point\nthis way" if jid in ("J1", "J5") else f"{jid}'s pins point this way", fontsize=6.5, color="#b8460a",
                ha="left" if d[0] > 0 else "right" if d[0] < 0 else "center", va="center", fontweight="bold",
                zorder=9.6, bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.85))
    imu_pins = [f"A{k}.1" for k in IMU["strips"]] + [f"B{k}.3" for k in IMU["strips"]]
    x0_, x1_, y0_, y1_ = IMU_BOX
    ax.add_patch(Rectangle((mx(x1_), y0_), x1_ - x0_, y1_ - y0_, fc="#285481", alpha=0.07, ec="#285481", lw=1.1,
                           ls="--", zorder=3.4))
    ax.scatter([mx(hole(p)[0]) for p in imu_pins], [hole(p)[1] for p in imu_pins], s=110, color="#9db7d6",
               edgecolors="#1d3d5f", linewidths=1.6, zorder=4.5)
    ax.text(mx((IMU_BOX[0] + IMU_BOX[1]) / 2), B_Y[2] - 1.6, "the IMU on the other side: its 12 joints (rows B and I)", ha="center", va="top",
            fontsize=7, color="#2b4766", zorder=6)
    # the grid, turned over: columns run 25..1 from left to right
    for n in range(1, 26):
        ax.text(mx(C_X(n)), -1.5, str(n), ha="center", va="top", fontsize=7, color="#888")
    for y, r in ROWS.items():
        ax.text(65.8, y, r, ha="left", va="center", fontsize=8, color="#888", fontweight="bold")
    # the wires, in the order to solder them (W6 last: onto J3's pin joint)
    order = [k for k in range(1, len(LINKS) + 1) if k != 6] + [6]
    cols = plt.get_cmap("tab20").colors
    colour = {k: cols[(2 * i) % 20 if i < 10 else (2 * (i - 10) + 1) % 20] for i, k in enumerate(order)}
    rows = []
    for step, k in enumerate(order, 1):
        a, b, what, _ = LINKS[k - 1]
        (x0, y0), (x1, y1) = hole(a), hole(b)
        bare = near(a, b)
        c = colour[k]
        ax.plot([mx(x0), mx(x1)], [y0, y1], color=c, lw=3.6 if bare else 2.4, ls="-", solid_capstyle="round", zorder=6)
        for x, y in ((x0, y0), (x1, y1)):
            ax.scatter([mx(x)], [y], s=55, color=c, edgecolors="#222", linewidths=0.6, zorder=7)
        t = 0.5
        ax.text(mx(x0 + (x1 - x0) * t) + 0.3, y0 + (y1 - y0) * t + 0.25, f"W{k}", fontsize=7.5, fontweight="bold",
                color="#111", zorder=8, bbox=dict(fc="white", ec=c, lw=1.2, pad=0.15))
        length = math.hypot(x1 - x0, y1 - y0)
        rows.append([str(step), f"W{k}", grid(a), grid(b), what,
                     "bare bridge" if bare else "insulated", "bare offcut or a solder blob" if bare else
                     f"about {length + 6:.0f} mm ({length:.0f} between the holes, 2 mm into each, slack)"])
    ax.set_xlim(-8, 74)
    ax.set_ylim(-3.5, 35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Bonnet, underside: the headers' joints and the wires. Turn the board over left to right, the socket still at the top: column 1 "
                 "is now at the right, J1 at the right end", fontsize=12, fontweight="bold", loc="left")
    h_ax = fig.add_axes([0.03, 0.39, 0.94, 0.13])
    h_ax.axis("off")
    h_ax.set_title("First, the headers' joints from this side (grey rings; pin 1 first). Then the IMU's 12 (blue rings), "
                   "then the wires below", fontsize=9.5, fontweight="bold", loc="left")
    h_rows = [[jid, ", ".join(f"{grid(p)} ({k})" for k, p in enumerate(pins, 1)), what]
              for jid, what, pins, way, wires, now in HEADERS]
    hb = h_ax.table(cellText=h_rows, colLabels=["Header", "Its joints: hole (pin)", "For"], loc="upper left",
                    cellLoc="left", colWidths=[0.06, 0.6, 0.34])
    hb.auto_set_font_size(False)
    hb.set_fontsize(8.3)
    hb.scale(1, 1.35)
    for (r, c), cell in hb.get_celld().items():
        cell.set_edgecolor("#ccc")
        if r == 0:
            cell.set_facecolor("#eee")
            cell.set_text_props(fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#ffd84d")
            cell.set_alpha(0.5)
    t_ax = fig.add_axes([0.03, 0.07, 0.94, 0.29])
    t_ax.axis("off")
    t_ax.set_title("Then the wires, in this order. Every wire 26 AWG, laid flat on this side: strip and tin "
                   "each end about 1.5 mm (no longer than its pad), tin the pad, lay the end on it and reflow",
                   fontsize=9.5, fontweight="bold", loc="left")
    tb = t_ax.table(cellText=rows, colLabels=["Step", "Wire", "From", "To", "What", "Kind", "Cut"], loc="upper left",
                    cellLoc="left", colWidths=[0.05, 0.05, 0.06, 0.06, 0.2, 0.1, 0.48])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.45)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#ccc")
        if r == 0:
            cell.set_facecolor("#eee")
            cell.set_text_props(fontweight="bold")
        elif c == 1:
            cell.set_facecolor(colour[order[r - 1]])
            cell.set_alpha(0.55)
    t_ax.text(0, -0.04, "Grey rings: the headers' joints. Orange arrows: the way each right-angle header's pins point on the other side "
              "(its plug lies that way). Blue rings: the IMU's. Dashed outlines: those parts on the other side. Hold each wire "
              "with a dab of hot glue or Kapton so a pull can't lift a pad.\nW6 goes last: a "
              "bare bridge from C2 onto J3's joint at B2.\nNothing goes under the socket's body. Check each wire with the "
              "meter's beep from its two holes before the next.", transform=t_ax.transAxes, fontsize=8.5, va="top")
    out = HERE / "out" / "bonnet_underside.png"
    fig.savefig(out, dpi=125, bbox_inches="tight", pad_inches=0.3)
    print(out)


if __name__ == "__main__":
    main()
    underside()
