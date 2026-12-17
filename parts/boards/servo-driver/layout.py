"""The servo driver board, built from the schematic's netlist (schematic.py) with KiCad's own Python:

    /Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 \\
        parts/boards/servo-driver/layout.py

Writes kicad/servo-driver.kicad_pcb: a 52.8 x 52 mm outline, four layers (In1 ground, In2 the servo rail), every
footprint with its nets, the placement and every trace below (routed by hand in routes(): no autorouter), the copper
zones, then runs KiCad's design rule check with the fab limits and writes the STEP model.

Coordinates here are KiCad's (mm, y down). The board takes the place of Snappy v1's hub (robots/crab-hd1910-hang), so
the crab's frame maps as crab x = X - 99.1 (forward), crab y = 100 - Y (left): the board's left edge on the page is
its rear edge (toward the battery), the six servo sockets and the two rear mounting holes exactly where the hub's are.
"""

import json
import math
import os
import re
import subprocess
import sys

import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kicad_gen as k  # noqa: E402
import schematic as S  # noqa: E402  (the netlist; builds it on import)

KICAD = "/Applications/KiCad/KiCad.app/Contents"
FP_DIR = KICAD + "/SharedSupport/footprints"
TEMPLATE = KICAD + "/SharedSupport/template/RaspberryPi-HAT/RaspberryPi-HAT"    # only for a complete .kicad_pro
OUT = S.OUT
PCB = os.path.join(OUT, S.NAME + ".kicad_pcb")
mm = pcbnew.FromMM
F, B = pcbnew.F_Cu, pcbnew.B_Cu

# ---------------------------------------------------------------- outline, holes (KiCad coordinates)
ORIGIN = (99.1, 100.0)                   # the crab's (0, 0): crab x = X - 99.1, crab y = 100 - Y
X0, X1, Y0, Y1, CH = 99.2, 152.0, 74.0, 126.0, 1.0      # 52.8 x 52.0 mm (the rear edge 0.7 behind the hub's, so the
                                                        # rear right socket's housing stays on the board)
# H1, H2: the hub's two M2.5 standoffs (crab (14.9, +-12)); H3: a third, new one (crab (32.5, 22.6))
HOLES = [(114.0, 88.0), (114.0, 112.0), (131.6, 77.4)]
HOLE_KEEP = 3.3                          # no copper on the outer layers this near a hole's centre: a screw head on
                                         # top (dia 5) and a brass standoff underneath (5.8 across corners)
# Tooling holes for JLCPCB's assembly line (schematic.py: TH1-TH3): 1.152 mm, unplated, the solder mask 0.148 mm back
# from the wall (its Altium recipe; KiCad's footprint has 0.074), "in opposite corners ... and as far apart from one
# another as practical". The corners hold the standoffs and the sockets, and of the board's four quarters the one
# with F1-F3 and the aux pads has no bare place that does not cut a label, so one in each of the other three: beside
# H1 and R9, at the board's edge beside H3 and C6, and between the 5 V converter (U3) and its output capacitors;
# 43.6 mm between the farthest two (the diagonal is 74.2), each 0.77 mm or more from any track, via or pad and
# 0.66 mm or more from a part's outline (verify/assembly_rules.py, verify/spacing.py).
TOOLING = {"TH1": (118.4, 90.2), "TH2": (136.2, 75.8), "TH3": (142.4, 119.0)}
TOOL_MASK = 0.148
TOOL_KEEP = 1.1                          # no copper on any layer this near a tooling hole's centre: 0.52 mm from
                                         # its wall, 0.38 mm outside the opening in the solder mask

# ---------------------------------------------------------------- placement: (x, y, rotation in degrees)
# Rotation is counter-clockwise on the page: a footprint's local +y (down) turns to +x at 90. The TE sockets and the
# JST footprints have pin 1 at their origin. Two-pin parts: pad 1 is on the left at 0, on the right at 180, at the
# bottom at 90, on top at 270.
PLACE = {
    # six servo chains, as the hub's: tails 8 mm in from the side edges, middle pins at crab x 4.9, 14.9, 24.9;
    # right side (crab -y, the page's bottom) facing down, pin 1 (SIGNAL) toward the rear; left side turned round
    "J10": (102.0, 118.0, 0), "J11": (112.0, 118.0, 0), "J12": (122.0, 118.0, 0),
    "J13": (126.0, 82.0, 180), "J14": (116.0, 82.0, 180), "J15": (106.0, 82.0, 180),
    # pack pads at the rear edge (+ toward the robot's left), the two pass FETs in a row behind them: Q1's drains
    # toward the pads, the sources of both facing each other, Q2's drains forward into the servo rail
    "J1": (103.3, 96.0, 270), "Q1": (109.7, 100.0, 180), "Q2": (117.7, 100.0, 0),
    # (the aux pads lie along the board since r3, + toward the rear: standing behind the rear right socket they
    # were where its fuse now is)
    "J2": (104.4, 87.6, 270), "J5": (102.9, 110.7, 0), "D1": (109.6, 106.4, 0),
    # gate network above the FETs (gate side left, source side right, over Q2's sources); the "on" lamp where r2
    # had the I2C socket (beside J2 is the rear left socket's fuse)
    "R1": (113.6, 96.2, 180), "C2": (113.6, 94.5, 180), "R2": (110.5, 94.5, 180), "C1": (110.5, 96.2, 180),
    "R9": (121.2, 89.9, 0), "D4": (124.9, 89.9, 180),
    # servo bus: the two buffers one above the other left of the Pi's plug, the transistor that makes TXEN and its
    # resistors to their left, the series resistor and the TVS toward the sockets (r3: these two and R6 moved up
    # and left, out of the front right socket's fuse's place)
    "U1": (125.2, 106.0, 0), "U2": (125.2, 110.6, 0), "C9": (128.2, 108.85, 90), "R7": (128.2, 111.9, 270),
    "R16": (125.9, 113.6, 0), "Q5": (119.1, 105.05, 0), "R5": (122.6, 103.45, 180), "R4": (115.6, 104.1, 180),
    "R3": (115.6, 106.0, 180), "R6": (120.0, 108.9, 0), "R8": (121.6, 111.3, 270), "D2": (119.9, 111.9, 270),
    # the Pi's plug (pin 1, +5 V, at the bottom; two spare pins at the top)
    "J3": (131.96, 108.75, 90),
    # 3.3 V, beside the plug: the regulator, its input capacitor above, its output capacitor below at U1's supply pin
    "U4": (127.0, 98.95, 0), "C10": (128.0, 95.4, 90), "C11": (128.0, 102.45, 90),
    # test points
    "TP1": (130.2, 81.4, 0), "TP3": (130.2, 84.4, 0), "TP4": (130.2, 87.4, 0), "TP2": (122.9, 92.2, 0),
    # servo rail: bulk capacitors (front left), ceramics
    "C3": (145.9, 78.7, 0), "C4": (145.9, 87.6, 0), "C5": (145.9, 96.5, 0),
    "C6": (138.85, 78.0, 90), "C7": (138.85, 82.0, 90),
    # buck (front right): the regulator with its switch pin toward the inductor, the output down the left
    "U3": (146.5, 116.2, 90), "L1": (141.0, 108.7, 180),
    "C16": (146.3, 110.8, 90), "C15": (148.3, 110.4, 90), "R11": (150.6, 109.5, 270), "R12": (150.6, 112.5, 270),
    "C14": (145.23, 120.8, 180), "C12": (145.23, 122.85, 180), "C13": (150.3, 122.4, 270),
    "C17": (138.6, 114.0, 0), "C18": (138.6, 117.3, 0), "C19": (138.6, 120.6, 0), "C22": (138.6, 123.9, 0),
    "D3": (140.4, 103.2, 180),
    # 5 V ideal diode: Q3 between the buck's output (below) and the plug's 5 V pins (above), the two PNPs under it
    "Q3": (132.6, 116.3, 270), "R14": (128.35, 115.3, 180), "Q6": (130.9, 122.2, 270), "Q4": (134.4, 122.2, 90),
    "R13": (132.9, 124.95, 180),
    # fiducials for the assembly machine (three, not symmetric)
    "FID1": (118.5, 93.5, 0), "FID2": (149.0, 103.0, 0), "FID3": (102.7, 107.77, 0),
    # r3: a resettable fuse inward of each socket, on the top side, fitted by the fab with the other parts (r2 had
    # larger ones on the underside, soldered by hand). Its socket-side pad (2) is 2 to 6 mm of trace from the
    # socket's + pin; F2 and F5 sit beside the standoffs' keep-out, F6 stands beside the switch's header.
    "F1": (102.6, 114.7, 0), "F2": (109.2, 114.7, 0), "F3": (122.1, 114.7, 0),
    "F4": (125.4, 85.3, 180), "F5": (118.9, 85.3, 180), "F6": (109.0, 86.3, 90),
}
FUSES = {"F1": "J10", "F2": "J11", "F3": "J12", "F4": "J13", "F5": "J14", "F6": "J15"}     # each fuse's socket
FUSE_OUT_W, FUSE_STUB = 1.3, 1.4     # mm, the least width of a fuse's trace to its socket and of its stub to its vias
#                                      (IPC-2221, a long outer 35 um trace of 1.3 mm: about 53 K at the fuse's 6 A trip
#                                      current, 41 K at 5.4 A; check_fuses() holds the board to it, verify/pdn.py reports)
# each fuse's rail pad (1) into the rail's plane (In2): two or three 0.8 mm vias beside it. They carry the unfused
# rail through every layer, so on the bottom they keep 0.6 mm and more from the data trace (along each socket row
# and the rear edge) and from the 3.3 V trace under the bus buffers (the r3 review found the first placing 0.25 to
# 0.35 mm from both, where no check looked: verify/spacing.py now measures every layer); F2's keep 1.2 mm from the
# aux output's ground pad, which is soldered by hand
FUSE_VIAS = {"F1": [(101.5, 113.0), (102.6, 113.0)], "F2": [(106.0, 113.5), (106.0, 114.5)],
             "F3": [(119.5, 114.5), (118.5, 114.5)], "F4": [(125.9, 87.4), (127.0, 87.4), (128.1, 87.4)],
             "F5": [(119.2, 87.4), (120.3, 87.4), (121.4, 87.4)], "F6": [(108.45, 89.4), (109.55, 89.4)]}
# the servo current's vias from the top copper into the rail's plane (In2): beside Q2's drains (twelve), between the
# bulk capacitors' + pads (eight)
VSW_ARRAY = ([(121.8 + 1.2 * i, 97.4 + 1.35 * j) for i in range(3) for j in range(4)]
             + [(141.2 + 2.0 * i, y0 + 2.0 * j) for y0 in (82.15, 91.05) for i in range(2) for j in range(2)])
# and their return: eight ground vias between the bulk capacitors' - pads (the layout review: the + side had
# eight, the - side two small ones per pad)
GND_ARRAY = [(148.4 + 2.0 * i, y0 + 2.0 * j) for y0 in (82.15, 91.05) for i in range(2) for j in range(2)]
# Q1's drains and the pack's + pad on a second pour on the bottom (heat: Q1 had only its 60 mm2 on top)
VIN_ARRAY = [(106.3, 94.9), (107.6, 94.9), (106.3, 96.5), (107.6, 96.5)]
# the buck's input copper into the rail's plane
BUCK_ARRAY = [(148.0, 120.9), (148.9, 120.9), (148.0, 122.4), (148.9, 122.4)]
# plane-net pads that need no fanout via of their own
FANOUT_SKIP = ({("Q2", n) for n in "5678"} | {(c, "1") for c in ("C3", "C4", "C5")}       # in a pour with an array
               | {("U3", "1"), ("C14", "2")}                                               # routed onto C12's
               | {("U3", "2"), ("U3", "3"), ("C14", "1"), ("C12", "1"), ("C13", "1")}      # in the buck's input pour
               | {("C1", "2"), ("U1", "3"), ("U2", "3")}                                  # placed by hand in routes()
               | {(f, "1") for f in FUSES} | {("R9", "1"), ("D2", "2")})                  # the fuses' own vias


def fp_path(fpid):
    lib, name = fpid.split(":", 1)
    return (os.path.join(OUT, S.NAME + ".pretty") if lib == S.NAME else os.path.join(FP_DIR, lib + ".pretty")), name


def bbox_mm(fp):
    """The courtyard's box (or the footprint's) in mm: x0, y0, x1, y1."""
    try:
        b = fp.GetCourtyard(pcbnew.F_CrtYd).BBox()
        if b.GetWidth() == 0:
            raise ValueError
    except Exception:
        b = fp.GetBoundingBox(False)
    return (pcbnew.ToMM(b.GetLeft()), pcbnew.ToMM(b.GetTop()), pcbnew.ToMM(b.GetRight()), pcbnew.ToMM(b.GetBottom()))


def check_shorts(board):
    """A via on another net's pad or track is a short that KiCad hides when it saves the board (the via takes that
    net), so the design rule check never sees it: there must be none before the first save."""
    problems = []
    tracks = [t for t in board.GetTracks() if t.GetClass() == "PCB_TRACK"]
    pads = [(fp.GetReference(), pd) for fp in board.GetFootprints() for pd in fp.Pads()]
    for v in board.GetTracks():
        if v.GetClass() != "PCB_VIA":
            continue
        x, y = pcbnew.ToMM(v.GetPosition().x), pcbnew.ToMM(v.GetPosition().y)
        r, net = pcbnew.ToMM(v.GetWidth(pcbnew.F_Cu)) / 2, v.GetNetname()
        for ref, pd in pads:
            if pd.GetNetname() == net or not pd.IsOnCopperLayer():
                continue
            b = pd.GetBoundingBox()
            dx = max(pcbnew.ToMM(b.GetLeft()) - x, 0, x - pcbnew.ToMM(b.GetRight()))
            dy = max(pcbnew.ToMM(b.GetTop()) - y, 0, y - pcbnew.ToMM(b.GetBottom()))
            if dx * dx + dy * dy < r * r:
                problems.append(f"{net} via at ({x:.2f}, {y:.2f}) on {ref} pad {pd.GetNumber()} ({pd.GetNetname()})")
        for t in tracks:
            if t.GetNetname() == net:
                continue
            ax, ay = pcbnew.ToMM(t.GetStart().x), pcbnew.ToMM(t.GetStart().y)
            bx, by = pcbnew.ToMM(t.GetEnd().x), pcbnew.ToMM(t.GetEnd().y)
            L2 = (bx - ax) ** 2 + (by - ay) ** 2
            u = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
            if math.hypot(x - ax - u * (bx - ax), y - ay - u * (by - ay)) < r + pcbnew.ToMM(t.GetWidth()) / 2:
                problems.append(f"{net} via at ({x:.2f}, {y:.2f}) on a {t.GetNetname()} track")
    return problems


def link_schematic(board):
    """Give the board the schematic's own names, as KiCad's Update PCB from Schematic would: each footprint its
    library ID, fields and link to its symbol, each net its netlist name ('/VSW'; one net per unconnected pin)."""
    nl = k.parse(open(os.path.join(OUT, S.NAME + ".net")).read())[0]
    fps = {fp.GetReference(): fp for fp in board.GetFootprints()}
    for c in k.find(k.first(nl, "components"), "comp"):
        fp = fps[k.first(c, "ref")[1]]
        lib_id = pcbnew.LIB_ID()
        lib_id.Parse(pcbnew.UTF8(str(k.first(c, "footprint")[1])))
        fp.SetFPID(lib_id)
        for f in k.find(k.first(c, "fields") or [], "field"):
            name, val = k.first(f, "name")[1], (f[2] if len(f) > 2 else "")
            if name == "Description" or (name not in ("Footprint", "Datasheet") and val):
                fp.SetField(str(name), str(val))
                fp.GetField(str(name)).SetVisible(False)
        props = {k.first(x, "name")[1]: k.first(x, "value")[1] for x in k.find(c, "property") if k.first(x, "value")}
        flags = {k.first(x, "name")[1] for x in k.find(c, "property") if not k.first(x, "value")}
        fp.SetExcludedFromBOM("exclude_from_bom" in flags)
        fp.SetDNP("dnp" in flags)
        if "dnp" in flags:
            fp.SetExcludedFromPosFiles(True)
        fp.SetSheetname(str(props.get("Sheetname", "")))
        fp.SetSheetfile(str(props.get("Sheetfile", "")))
        fp.SetPath(pcbnew.KIID_PATH(str(k.first(k.first(c, "sheetpath"), "tstamps")[1] + k.first(c, "tstamps")[1])))
    problems = []
    on_net = {}
    for fp in board.GetFootprints():
        for pd in fp.Pads():
            on_net[pd.GetNetname()] = on_net.get(pd.GetNetname(), 0) + 1
    for n in k.find(k.first(nl, "nets"), "net"):
        name = str(k.first(n, "name")[1])
        pads = [pd for x in k.find(n, "node") for pd in fps[k.first(x, "ref")[1]].Pads()
                if pd.GetNumber() == k.first(x, "pin")[1]]
        old = {pd.GetNetname() for pd in pads}
        if old == {name}:                          # linked by an earlier run
            continue
        if name.startswith("unconnected-"):
            if old != {""}:
                problems.append(f"{name}: pads on {old}")
                continue
            ni = pcbnew.NETINFO_ITEM(board, name)
            board.Add(ni)
            for pd in pads:
                pd.SetNet(ni)
        elif old != {name.lstrip("/")} and old != {name}:
            problems.append(f"{name}: pads on {old}")
        else:
            board.FindNet(old.pop()).SetNetname(name)
    assert not problems, "\n".join(problems)


# The limits the board is checked against: for each rule the stricter of JLCPCB's and AISLER's published 4-layer
# limits, so the same files can go to either (spec.md, Design rules; both read 2026-11-10):
#   track and gap 0.09 (JLCPCB) / 0.125 (AISLER)          -> drawn and checked at 0.20
#   via 0.25/0.15 (JLCPCB) / drill 0.25, ring 0.10 (AISLER) -> 0.60/0.30 (ring 0.15)
#   ring of plated part holes 0.15, 0.20 recommended (JLCPCB) / 0.30 for drills over 0.45 (AISLER) -> 0.30
#   plated hole to other copper 0.28, 0.35 recommended (JLCPCB) -> 0.35
#   hole to hole 0.45 (JLCPCB) / 0.30 (AISLER)            -> 0.50
#   copper to the routed edge 0.20 (JLCPCB) / 0.30 (AISLER) -> 0.40
#   mask bridge 0.10 (both); silkscreen line 0.15, text 1.0 (JLCPCB) / 0.8 (AISLER), 0.15 from pads
FAB_RULES = dict(min_clearance=0.2, min_track_width=0.2, min_via_diameter=0.6, min_through_hole_diameter=0.3,
                 min_copper_edge_clearance=0.4, min_hole_to_hole=0.5, min_via_annular_width=0.15,
                 min_hole_clearance=0.35, min_resolved_spokes=2, min_text_height=1.0, min_text_thickness=0.15,
                 min_silk_clearance=0.0, solder_mask_to_copper_clearance=0.0, min_connection=0.25)
CLASSES = [("Default", 0.25, 0.2, 0.6, 0.3), ("Power", 0.8, 0.2, 0.8, 0.4), ("Supply", 0.5, 0.2, 0.6, 0.3),
           ("GND", 0.4, 0.2, 0.6, 0.3)]
CLASS_NETS = {"Power": ("VIN_RAW", "FET_S", "VSW", *(f"VS{i}" for i in range(1, 7))), "Supply": ("5V_BUCK", "+5V", "SW", "+3V3"), "GND": ("GND",)}
# parts whose pads carry real current: joined to their pours and planes solidly. Everything else (small passives,
# small-outline parts, through-hole pins that are soldered by hand) gets thermal reliefs: even heating in the oven
# (no tombstoning), and a pin that a hand iron can heat.
SOLID = ["Q1", "Q2", "Q3", "Q4", "U3", "L1", "D1", "C3", "C4", "C5", "C6", "C12", "C13", "C14", "C17", "C18", "C19",
         "C22"]
DRU = """(version 1)
# ---- fab limits beyond the board setup's own
(rule "fab: silkscreen off the pads (JLCPCB 0.15 mm)"
  (constraint silk_clearance (min 0.15mm))
  (condition "A.Type == 'Pad' && !(A.memberOfFootprint('U3') && A.Pad_Number == '9')"))
# (U3's thermal pad is copper to the body's edge but its mask opening is smaller: TI's footprint, KiCad's library)
(rule "fab: annular ring of plated part holes (AISLER 0.30 mm for drills over 0.45 mm)"
  (constraint annular_width (min 0.3mm))
  (condition "A.Type == 'Pad' && A.Pad_Type == 'Through-hole' && A.Hole_Size_X > 0.45mm"))
# ---- the pack's two pads (soldered by hand, 16 AWG, no fuse behind them): 0.8 mm to any other copper, on every layer
(rule "pack pads: 0.8 mm to other nets"
  (constraint clearance (min 0.8mm))
  (condition "A.memberOfFootprint('J1') && A.Net != B.Net"))
# ---- the servo data net (3.3 V logic on every chain) against the pack's voltage where no fuse is before it: 0.6 mm on
# every layer, the planes' fills included (the r3 review: a rail via stood 0.25 mm from the data trace on the bottom)
(rule "data net: 0.6 mm to the unfused rail"
  (constraint clearance (min 0.6mm))
  (condition "A.NetName == '/SERVO_DATA' && (B.NetName == '/VSW' || B.NetName == '/VIN_RAW' || B.NetName == '/FET_S')"))
# ---- how pads join the pours and planes
(rule "thermal reliefs: 0.5 mm spokes, 0.3 mm gap"
  (constraint thermal_relief_gap (min 0.3mm))
  (constraint thermal_spoke_width (opt 0.5mm)))
(rule "servo socket, plug and aux pins: 0.8 mm spokes"
  (constraint thermal_spoke_width (opt 0.8mm))
  (condition "A.memberOfFootprint('J1?') || A.memberOfFootprint('J3') || A.memberOfFootprint('J5')"))
(rule "servo socket pins: solid into the two inner planes (12 A if a chain of six stalls), spokes on the outer layers"
  (constraint zone_connection solid)
  (condition "A.memberOfFootprint('J1?') && (B.Name == 'VSW plane' || B.Name == 'GND plane')"))
(rule "pack ground pad: 1.2 mm spokes"
  (constraint thermal_relief_gap (min 0.4mm))
  (constraint thermal_spoke_width (opt 1.2mm))
  (condition "A.memberOfFootprint('J1')"))
(rule "pack + pad: solid into its pour"
  (constraint zone_connection solid)
  (condition "A.memberOfFootprint('J1') && A.Pad_Number == '1'"))
(rule "power parts: solid"
  (constraint zone_connection solid)
  (condition "%s"))
# ---- the servo current's copper must not neck down
(rule "pack + and the node between the pass FETs: no neck under 0.5 mm"
  (constraint connection_width (min 0.5mm))
  (condition "A.NetName == '/VIN_RAW' || A.NetName == '/FET_S'"))
# (the servo rail's and ground's copper is checked by the voltage-drop analysis, verify/pdn.py)
""" % " || ".join(f"A.memberOfFootprint('{r}')" for r in SOLID)


def write_project():
    """A complete KiCad project file (from KiCad's HAT template, for its structure) with this board's net classes,
    the limits above and the custom rules."""
    pro = json.load(open(TEMPLATE + ".kicad_pro"))
    pro["meta"]["filename"] = S.NAME + ".kicad_pro"
    base = dict(pro["net_settings"]["classes"][0])
    classes = []
    for name, track_w, clear, via_d, drill in CLASSES:
        c = dict(base)
        c.update(name=name, track_width=track_w, clearance=clear, via_diameter=via_d, via_drill=drill,
                 priority=2147483647 if name == "Default" else len(classes))
        classes.append(c)
    pro["net_settings"]["classes"] = classes
    pro["net_settings"]["netclass_patterns"] = [{"netclass": cls, "pattern": p + n}
                                                for cls, names in CLASS_NETS.items() for n in names for p in ("", "/")]
    pro["board"]["design_settings"]["rules"].update(FAB_RULES)
    sev = pro["board"]["design_settings"]["rule_severities"]
    for name in list(sev):                       # everything KiCad checks counts: nothing ignored, nothing a mere
        if sev[name] != "error":                 # warning
            sev[name] = "error"
    # the one signed-off exception: TI's own footprint for U3 (KiCad's library) is a surface-mount part whose eight
    # thermal vias are through-hole pads, which this check calls a mismatch; marking U3 through-hole instead would
    # drop it from the assembly's placement file
    sev["footprint_type_mismatch"] = "warning"
    # KiCad's default for this one is "ignore" and it stays so: the board's own connector footprints (wire pads, the TE
    # socket) cannot match the generic connector symbols' name patterns. Run once as an error on 2026-11-10: it found
    # the two real ones (U4 needed SOT-23-3, J4 the symbol with mounting tabs), both fixed.
    sev["footprint_filters_mismatch"] = "ignore"
    with open(os.path.join(OUT, S.NAME + ".kicad_pro"), "w") as f:
        json.dump(pro, f, indent=2)
    with open(os.path.join(OUT, S.NAME + ".kicad_dru"), "w") as f:
        f.write(DRU)


def text(board, s, x, y, size=1.0, layer=pcbnew.F_SilkS, angle=0, thick=None):
    t = pcbnew.PCB_TEXT(board)
    t.SetText(s)
    t.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y)))
    t.SetLayer(layer)
    t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size)))
    t.SetTextThickness(mm(thick or max(0.15, size * 0.15)))
    t.SetTextAngleDegrees(angle)
    if layer == pcbnew.B_SilkS:
        t.SetMirrored(True)
    board.Add(t)
    return t


def build():
    write_project()
    board = pcbnew.BOARD()
    board.SetCopperLayerCount(4)
    pts = [(X0, Y0 + CH), (X0 + CH, Y0), (X1 - CH, Y0), (X1, Y0 + CH), (X1, Y1 - CH), (X1 - CH, Y1), (X0 + CH, Y1),
           (X0, Y1 - CH)]
    for a, b in zip(pts, pts[1:] + pts[:1]):
        s = pcbnew.PCB_SHAPE(board)
        s.SetShape(pcbnew.SHAPE_T_SEGMENT)
        s.SetStart(pcbnew.VECTOR2I(mm(a[0]), mm(a[1])))
        s.SetEnd(pcbnew.VECTOR2I(mm(b[0]), mm(b[1])))
        s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(mm(0.05))
        board.Add(s)
    nets = {}
    for name in sorted(S.sch.nets):
        ni = pcbnew.NETINFO_ITEM(board, name)
        board.Add(ni)
        nets[name] = ni
    problems, placed = [], {}
    parts = [p for p in S.sch.parts if not p.ref.startswith("#")]
    for p in parts:
        lib, name = fp_path(p.footprint)
        fp = pcbnew.FootprintLoad(lib, name)
        if fp is None:
            problems.append(f"{p.ref}: footprint {p.footprint} not found")
            continue
        fp.SetReference(p.ref)
        fp.SetValue(p.value)
        pins = p.nets
        pad_nums = {pd.GetNumber() for pd in fp.Pads()}
        for num, net in pins.items():
            if net is not None and num not in pad_nums:
                problems.append(f"{p.ref}: pin {num} ({net}) has no pad in {p.footprint}")
        for pd in fp.Pads():
            n = pd.GetNumber()
            if n == "":
                continue
            if n not in pins:
                problems.append(f"{p.ref}: pad {n} has no pin in the symbol")
            elif pins[n] is not None:
                pd.SetNet(nets[pins[n]])
            else:
                pd.SetNetCode(0)
        board.Add(fp)
        placed[p.ref] = fp
    assert not problems, "\n".join(problems)
    for ref, (x, y, rot) in PLACE.items():
        fp = placed[ref]
        fp.SetOrientationDegrees(rot)
        fp.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y)))
    for i, (hx, hy) in enumerate(HOLES):
        placed[f"H{i + 1}"].SetPosition(pcbnew.VECTOR2I(mm(hx), mm(hy)))
    for ref, (tx, ty) in TOOLING.items():
        placed[ref].SetPosition(pcbnew.VECTOR2I(mm(tx), mm(ty)))
        for pd in placed[ref].Pads():
            pd.SetLocalSolderMaskMargin(mm(TOOL_MASK))
    for ref, sock in FUSES.items():              # on top, pad 2 no more than 6 mm from its socket's + pin
        assert placed[ref].GetLayer() == pcbnew.F_Cu, ref
        (fx, fy, _), (px, py, _) = pad_xy(placed[ref], "2"), pad_xy(placed[sock], "2")
        assert math.hypot(fx - px, fy - py) < 6.0, (ref, sock)
    unplaced = [r for r in placed if r not in PLACE and r not in TOOLING and not r.startswith("H")]
    assert not unplaced, f"no place for {unplaced}"
    # the layout must put each FET's pins where the copper below expects them
    q1d, q1s = pad_xy(placed["Q1"], "5")[0], pad_xy(placed["Q1"], "1")[0]
    q2d, q2s = pad_xy(placed["Q2"], "5")[0], pad_xy(placed["Q2"], "1")[0]
    assert q1d < q1s < q2s < q2d, "pass FETs: drains must face outward, sources each other"
    # the sockets mate over the side edges: each housing's mouth 0.9 mm inside its edge, as on the hub
    for ref in ("J10", "J11", "J12"):
        assert abs(bbox_mm(placed[ref])[3] - 0.25 - (Y1 - 0.9)) < 0.06, ref    # (the box includes the line width)
    for ref in ("J13", "J14", "J15"):
        assert abs(bbox_mm(placed[ref])[1] + 0.25 - (Y0 + 0.9)) < 0.06, ref
    for ref, fp in placed.items():               # no reference designators on the silkscreen: the board is too
        fp.Reference().SetVisible(False)         # dense for them (the assembly drawing has them, on F.Fab)
        fp.Value().SetVisible(False)
    return board, nets, placed


def zone(board, net, layer, pts, priority=0, min_width=0.25, clearance=None, name=None):
    """A copper zone. Pads join it through thermal reliefs unless a rule in DRU says solid."""
    z = pcbnew.ZONE(board)
    z.SetLayer(layer)
    z.SetNet(net)
    ol = z.Outline()
    ol.NewOutline()
    for x, y in pts:
        ol.Append(mm(x), mm(y))
    z.SetAssignedPriority(priority)
    z.SetMinThickness(mm(min_width))
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
    z.SetThermalReliefSpokeWidth(mm(0.5))
    z.SetThermalReliefGap(mm(0.3))
    if clearance is not None:
        z.SetLocalClearance(mm(clearance))
    if name:
        z.SetZoneName(name)
    z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    board.Add(z)
    return z


def keepout(board, layers, pts, vias=False, fills=False, tracks=True):
    """A rule area where no track (and, with vias, no via; with fills, no zone copper) may be; pads allowed."""
    z = pcbnew.ZONE(board)
    z.SetIsRuleArea(True)
    ls = pcbnew.LSET()
    for ly in layers:
        ls.AddLayer(ly)
    z.SetLayerSet(ls)
    z.SetDoNotAllowTracks(tracks)
    z.SetDoNotAllowVias(vias)
    z.SetDoNotAllowPads(False)
    z.SetDoNotAllowFootprints(False)
    z.SetDoNotAllowZoneFills(fills)
    ol = z.Outline()
    ol.NewOutline()
    for x, y in pts:
        ol.Append(mm(x), mm(y))
    board.Add(z)
    return z


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def disc(x, y, r, n=24):
    return [(x + r * math.cos(2 * math.pi * i / n), y + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def near_poly(x, y, r, pts):
    """True if (x, y) is inside the polygon or within r of its edge."""
    inside = False
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
        L2 = (bx - ax) ** 2 + (by - ay) ** 2
        u = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
        if math.hypot(x - ax - u * (bx - ax), y - ay - u * (by - ay)) < r:
            return True
    return inside


def via(board, net, x, y, d=0.6, drill=0.3):
    v = pcbnew.PCB_VIA(board)
    v.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y)))
    v.SetDrill(mm(drill))
    v.SetWidth(mm(d))
    v.SetNet(net)
    board.Add(v)


def track(board, net, pts, layer, w):
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        tr = pcbnew.PCB_TRACK(board)
        tr.SetStart(pcbnew.VECTOR2I(mm(x0), mm(y0)))
        tr.SetEnd(pcbnew.VECTOR2I(mm(x1), mm(y1)))
        tr.SetWidth(mm(w))
        tr.SetLayer(layer)
        tr.SetNet(net)
        board.Add(tr)


def pad_xy(fp, num):
    p = [pd for pd in fp.Pads() if pd.GetNumber() == num][0]
    return pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y), p


M = 0.5          # copper stays this far inside the outline (the check's limit is 0.4)


def pours():
    """The top layer's power copper: (net, polygon, priority). The servo rail itself is the plane In2 (every socket's
    fuse and the bulk capacitors join it there); on top it is only the patches that take Q2's drains and the bulk
    capacitors into their vias."""
    return [
        # the pack's + pad to Q1's drains: an L that stays 1.5 mm from the pack's - pad (the first layout came
        # within 0.5 mm of it over half its rim: layout review)
        ("VIN_RAW", VIN_L(X0 + M), 10),
        ("FET_S", rect(111.25, 98.85, 116.15, 101.15), 11),                # between the two pass FETs
        ("VSW", rect(118.9, 96.7, 124.95, 102.45), 5),                     # Q2's drains and twelve vias into In2
        ("VSW", rect(135.5, Y0 + M, 144.7, 101.2), 5),                     # the bulk capacitors' + pads, eight vias
        # the buck's output: the inductor's pad, down past the four output capacitors, across to Q3's drains, and a
        # tab to Q4's emitter
        ("5V_BUCK", [(136.2, 106.8), (139.3, 106.8), (139.3, 110.6), (137.85, 110.6), (137.85, Y1 - M),
                     (136.2, Y1 - M), (136.2, 123.85), (135.0, 123.85), (135.0, 122.45), (136.2, 122.45),
                     (136.2, 119.8), (130.0, 119.8), (130.0, 117.85), (136.2, 117.85)], 8),
        ("+5V", rect(130.75, 104.9, 135.7, 115.0), 9),                     # Q3's sources to the plug's 5 V pins
        # the buck's input: its VIN and EN pins, the three input capacitors and four vias in one piece
        ("VSW", [(145.5, 118.2), (147.45, 118.2), (147.45, 120.2), (151.25, 120.2), (151.25, 121.55), (149.4, 121.55),
                 (149.4, 123.0), (147.35, 123.0), (147.35, 123.8), (145.5, 123.8)], 6),
    ]


def VIN_L(x_left):
    return [(x_left, 93.9), (108.35, 93.9), (108.35, 102.35), (106.2, 102.35), (106.2, 98.6), (x_left, 98.6)]


# no other net's traces across the top copper that carries current (a trace through a pour would split it)
TRACK_KEEPOUTS = [rect(X0 + M + 0.2, 94.1, 108.2, 98.4), rect(106.4, 98.4, 108.2, 102.2), rect(119.0, 96.8, 124.85, 102.35),
                  rect(130.95, 105.1, 135.5, 114.8), rect(136.4, 110.8, 137.7, 122.3),
                  rect(130.2, 118.05, 136.2, 119.6)]


def copper(board, nets):
    """Planes, pours and the servo-current vias. In1: ground. In2: the servo rail (VSW). Outer layers: ground fills,
    and on top the power path: pack pad -> Q1 -> Q2 -> into In2, the buck's output and the Pi's 5 V."""
    outline = [(X0 + M, Y0 + CH), (X0 + CH, Y0 + M), (X1 - CH, Y0 + M), (X1 - M, Y0 + CH), (X1 - M, Y1 - CH),
               (X1 - CH, Y1 - M), (X0 + CH, Y1 - M), (X0 + M, Y1 - CH)]
    zone(board, nets["GND"], pcbnew.In1_Cu, outline, name="GND plane")
    zone(board, nets["VSW"], pcbnew.In2_Cu, outline, name="VSW plane")
    zone(board, nets["GND"], F, outline, priority=0, name="GND top", min_width=0.3)
    zone(board, nets["GND"], B, outline, priority=0, name="GND bottom", min_width=0.3)
    for net, pts, prio in pours():
        zone(board, nets[net], F, pts, priority=prio, name=net + " pour")
    zone(board, nets["VIN_RAW"], B, VIN_L(100.9), priority=10, name="VIN_RAW bottom")
    for hx, hy in HOLES:                         # bare laminate under the screw heads and the standoffs,
        keepout(board, [F, B], disc(hx, hy, HOLE_KEEP), vias=True, fills=True)
        # and the two planes 1.25 mm back from each hole's wall: a screw's thread must not find the servo rail and
        # ground 0.3 mm inside the hole (the layout review's first finding)
        keepout(board, [pcbnew.In1_Cu, pcbnew.In2_Cu], disc(hx, hy, 2.6), vias=True, fills=True)
    for tx, ty in TOOLING.values():              # the planes and the fills stand back from the tooling holes
        keepout(board, [F, pcbnew.In1_Cu, pcbnew.In2_Cu, B], disc(tx, ty, TOOL_KEEP), vias=True, fills=True)
    for pts in TRACK_KEEPOUTS:
        keepout(board, [F], pts)
    for ref in FUSES:                            # no ground fill between a fuse's two pads, under a part that runs to
        fp = board.FindFootprintByReference(ref)  # 125 C when tripped with the pack across it (the r3 review's note)
        (x1, y1), (x2, y2) = (pad_xy(fp, n)[:2] for n in "12")
        if abs(x1 - x2) > abs(y1 - y2):          # the pads are 1.0 mm along the part and 1.8 across, 1.8 mm apart
            pts = rect(min(x1, x2) + 0.6, y1 - 1.0, max(x1, x2) - 0.6, y1 + 1.0)
        else:
            pts = rect(x1 - 1.0, min(y1, y2) + 0.6, x1 + 1.0, max(y1, y2) - 0.6)
        keepout(board, [F], pts, fills=True, tracks=False)     # (the fuse's own traces end in it)
    for x, y in VSW_ARRAY:
        via(board, nets["VSW"], x, y, d=0.8, drill=0.4)
    for x, y in GND_ARRAY:
        via(board, nets["GND"], x, y, d=0.8, drill=0.4)
    for x, y in VIN_ARRAY:
        via(board, nets["VIN_RAW"], x, y, d=0.8, drill=0.4)
    for x, y in BUCK_ARRAY:
        via(board, nets["VSW"], x, y)


def routes(board, nets, placed):
    """Every trace on the board, by hand (ground and the servo rail reach their planes through fanout()'s vias
    afterwards). Top layer for the short hops inside each block, bottom layer for what crosses the board. Points
    are pad names ("U1.2") or coordinates."""
    def P(s):
        ref, pin = s.split(".")
        return pad_xy(placed[ref], pin)[:2]

    def T(net, layer, w, *pts):
        track(board, nets[net], [P(p) if isinstance(p, str) else p for p in pts], layer, w)

    def V(net, x, y):
        via(board, nets[net], x, y)
        return (x, y)

    def V8(net, x, y):
        via(board, nets[net], x, y, d=0.8, drill=0.4)
        return (x, y)

    # ---- power switch: the FETs' source bars, the gate network above them
    s1 = sorted((P(f"Q1.{n}") for n in "123"), key=lambda q: q[1])
    s2 = sorted((P(f"Q2.{n}") for n in "123"), key=lambda q: q[1])
    T("FET_S", F, 0.6, *s1)
    T("FET_S", F, 0.6, *s2)
    for a_ in s1:
        for b_ in s2:
            if abs(a_[1] - b_[1]) < 0.05:
                T("FET_S", F, 0.6, a_, b_)
    T("FET_S", F, 0.5, "C2.1", "R1.1", (115.225, 97.3), "Q2.1")
    T("GATE", F, 0.3, "R2.1", "C1.1", "R1.2", "C2.2")
    T("GATE", F, 0.3, "R1.2", (112.175, 97.3), "Q1.4")
    g1, g2 = V("GATE", 111.275, 93.2), V("GATE", 115.225, 103.1)        # to Q2's gate: under the FETs on the bottom
    T("GATE", F, 0.3, g1, "R2.1")
    T("GATE", F, 0.3, g2, "Q2.4")
    T("GATE", B, 0.3, g1, (111.275, 99.15), g2)
    T("VSW", F, 0.3, "C1.2", V("VSW", 109.725, 97.15))
    # (r3: down the header's right flank, left of the rear left socket's fuse; r2 went above the lamp there)
    T("SW_A", F, 0.3, "J2.1", (106.4, P("J2.1")[1]), (107.1, 88.3), (107.1, 91.7), (108.1, 92.7),
      (P("R2.2")[0], 92.7), "R2.2")
    T("LED_A", F, 0.3, "D4.2", "R9.2")

    # ---- servo bus
    T("TXEN", F, 0.25, "Q5.3", "U1.1")
    va, vb = V("TXEN", 124.5, 103.9), V("TXEN", 122.5, P("U2.1")[1])            # to U2's enable pin on the bottom
    T("TXEN", F, 0.25, "R5.1", va, "U1.1")
    T("TXEN", F, 0.25, vb, "U2.1")
    T("TXEN", B, 0.25, va, (va[0], vb[1] - (va[0] - vb[0])), vb)
    T("GND", F, 0.3, "U1.3", V("GND", 122.7, 107.3))
    T("GND", F, 0.3, "U2.3", V("GND", 122.75, 112.3))
    t1, t2 = V("TX", 113.6, 105.05), V("TX", 121.4, 106.3)
    T("TX", F, 0.25, t2, (121.9, P("U1.2")[1]), "U1.2")
    T("TX", F, 0.25, "R4.2", "R3.2")
    T("TX", F, 0.25, t1, (P("R4.2")[0], t1[1]))
    T("TX", B, 0.25, "J3.5", (130.9, 98.75), (130.3, 98.15), (125.2, 98.15), (125.2, 102.45), (121.4, 102.45), t2,
      (121.2, 106.5), (t1[0] + 1.45, 106.5), t1)
    T("TXEN_B", F, 0.25, "R4.1", "Q5.1")
    vl = V("+3V3", P("Q5.2")[0], 107.5)
    T("+3V3", F, 0.3, "R3.1", "Q5.2", vl, "R6.1")
    bx = 121.6                                                               # the bus's own column
    T("BUS", F, 0.25, "U1.4", (P("U1.4")[0], 108.3), (bx, 108.3), (bx, P("R8.1")[1]))
    T("BUS", F, 0.25, (bx, P("U2.2")[1]), "U2.2")
    T("BUS", F, 0.25, "R6.2", (bx, P("R6.2")[1]))
    # (r3: the bus goes down to the sockets' trace left of the front right socket's fuse and of the 3.3 V trace
    # underneath; r2's via was where that fuse is. The data side of R8 and of the TVS are kept 1.25 mm and more
    # from the fuse's pads: the TVS stands with its ground end toward the fuse.)
    vs = V("SERVO_DATA", 117.3, 113.8)
    yd = P("D2.1")[1]
    T("SERVO_DATA", F, 0.3, "R8.2", (120.7, yd), "D2.1", (118.4, yd), (117.9, yd + 0.5), (117.9, vs[1] - 0.6), vs)
    T("GND", F, 0.3, "D2.2", V("GND", 119.0, P("D2.2")[1] - 0.3))     # (0.4 mm above the 3.3 V trace underneath)
    # along each socket row 2.3 mm inside the tails (1.35 mm from the pads soldered by hand), joined along the rear
    # edge (1.25 mm from the pack's pads): the first layout ran 0.65 mm from both (layout review)
    yb, yt, xv = 115.7, 84.3, 100.0
    vt = V("SERVO_DATA", 128.9, yt)                # to the bus's test pad (1.3 mm from the front left fuse's pad)
    T("SERVO_DATA", B, 0.3, (P("J12.1")[0], yb), (xv, yb), (xv, yt), vt)
    T("SERVO_DATA", B, 0.3, vs, (vs[0], yb))
    for r in SOCKETS:
        p = P(r + ".1")
        T("SERVO_DATA", B, 0.3, p, (p[0], yb if p[1] > 100 else yt))
    T("SERVO_DATA", F, 0.3, vt, (129.2, 85.4), (129.2, 86.6), "TP4.1")
    # ---- each socket's + pin through its fuse (r3: on top). The fuse's socket-side pad (2) to the pin on the top
    # layer, short and as wide as the pins beside it allow: a short on a chain puts 10-20 A through this copper
    # until the fuse opens (spec.md). Three fuses sit straight inward of their pin. F2, F5 (a standoff inward of
    # their pin) and F6 (the switch's header) sit to one side: their traces run 1.95 mm inside the tail row, under
    # the socket's housing, 0.5 mm from the data pin's pad. The rail pad (1) to its vias into the plane (In2).
    T("VS1", F, 1.4, "F1.2", "J10.2")
    T("VS3", F, 1.4, "F3.2", (P("J12.2")[0], P("F3.2")[1] + 1.5), "J12.2")
    T("VS4", F, 1.4, "F4.2", "J13.2")
    for ref in ("F2", "F5", "F6"):
        (fx, fy), (sx, sy) = P(ref + ".2"), P(FUSES[ref] + ".2")
        ym = sy + (-1.95 if sy > 100 else 1.95)
        T("VS" + ref[1:], F, 1.3, (fx, fy), (fx + math.copysign(0.8, sx - fx), ym), (sx, ym), (sx, sy))
    for ref, vv in FUSE_VIAS.items():
        vv = [V8("VSW", x, y) for x, y in vv]
        fx, fy = P(ref + ".1")
        xs, ys = [q[0] for q in vv], [q[1] for q in vv]         # the vias stand in a row: the pad to the row's nearest point
        T("VSW", F, FUSE_STUB, (fx, fy), (min(max(fx, min(xs)), max(xs)), min(max(fy, min(ys)), max(ys))))
        T("VSW", F, 0.8, *vv)
    T("VSW", F, 0.8, FUSE_VIAS["F1"][1], "J5.1")           # the aux + pad beside F1's vias: one more way into the plane
    T("VSW", F, 0.3, "R9.1", (FUSE_VIAS["F5"][1][0], P("R9.1")[1] - 1.2), FUSE_VIAS["F5"][1])    # the lamp's resistor
    # ---- 3.3 V: from the regulator down to the buffers (C11 at U1's pin), on the bottom to the transistor's side,
    # and up under the regulator's body to its test pad
    vr = V("+3V3", P("U1.5")[0], 103.3)
    T("+3V3", F, 0.4, "U4.2", (P("U4.2")[0], 102.3), (vr[0], 102.775), vr, "U1.5")
    xr = 127.3625
    T("+3V3", F, 0.3, (vr[0], P("C11.1")[1]), (xr, P("C11.1")[1]), (xr, P("U2.5")[1]), "U2.5")
    T("+3V3", F, 0.3, (xr, P("U2.5")[1]), "C9.1", "R7.1")
    # (r3: 0.7 mm higher than r2's, to leave the front right fuse's vias 0.65 mm on both sides underneath)
    T("+3V3", B, 0.4, vr, (vr[0], 112.6), (vr[0] - 0.6, 113.2), (vl[0] + 0.6, 113.2), (vl[0], 112.6), vl)
    T("+3V3", F, 0.25, "U4.2", (127.0, P("U4.2")[1]), (127.0, 97.5), (126.8, 97.3), (126.8, 93.9), (126.3, 93.4),
      (125.0, 93.4), (124.5, 92.9), (124.5, P("TP2.1")[1]), "TP2.1")
    # ---- to the Pi: RX on top up the plug's left flank, TX and the regulator's 5 V on the bottom
    T("RX_O", F, 0.25, "U2.4", (P("U2.4")[0], P("R7.2")[1]), "R7.2")
    T("RX_O", F, 0.25, (P("U2.4")[0], P("R7.2")[1]), "R16.1")
    T("RX", F, 0.25, "R16.2", (128.9, 113.6), (130.2, 112.3), (130.2, 97.0), (130.95, 96.25), "J3.6")
    v5 = V("+5V", 129.5, P("U4.3")[1])
    T("+5V", B, 0.5, "J3.2", (130.6, 106.25), (129.5, 105.15), v5)
    T("+5V", F, 0.5, v5, "U4.3", "C10.1")
    # ---- 5 V ideal diode
    T("G5", F, 0.25, "Q3.4", (P("Q3.4")[0], 114.5), (129.9, 115.3), "R14.1")
    T("G5", F, 0.25, (129.3, 115.3), (129.3, 122.6), (129.84, 123.1375), "Q6.3")
    ve = V("+5V", 130.9, 121.2)                                              # under Q6, between its top pads
    T("+5V", F, 0.3, "Q6.2", ve)
    T("+5V", B, 0.4, "J3.1", (P("J3.1")[0], 120.14), ve)
    T("BIAS5", F, 0.25, "Q6.1", "Q4.3", (P("Q4.3")[0], 122.0), "Q4.1", "R13.1")
    # ---- buck: switch node, boot capacitor, the input loop straight onto the capacitors, feedback
    u3, l1 = placed["U3"], placed["L1"]
    sw = P("U3.8")
    lx, ly = P("L1.1")
    T("SW", F, 1.0, sw, (sw[0], ly + 1.2))
    T("SW", F, 0.5, "C16.2", (lx + 0.8, P("C16.2")[1]))
    T("BOOT", F, 0.3, "U3.7", (P("U3.7")[0], P("U3.7")[1] - 0.95), "C16.1")
    T("VSW", F, 0.5, "U3.2", (P("U3.2")[0], P("C14.1")[1] - 0.5), "C14.1", "C12.1")
    T("GND", F, 0.5, "U3.1", (P("U3.1")[0], P("C14.2")[1] - 0.5), "C14.2", "C12.2")
    T("VCC_BUCK", F, 0.3, "U3.6", (P("U3.6")[0], 112.6), "C15.1")
    T("FB", F, 0.25, "U3.5", (149.4, 112.5), (149.4, 111.0), (P("R11.2")[0], 111.0))
    T("FB", F, 0.25, "R11.2", "R12.1")
    d3a = P("D3.2")
    node = (d3a[0], d3a[1] + 1.3)
    lx2, ly2 = P("L1.2")
    T("5V_BUCK", F, 0.5, d3a, node, (lx2 + 0.5, node[1] + (d3a[0] - lx2 - 0.5)), (lx2 + 0.5, ly2 - 1.4))
    T("5V_BUCK", F, 0.3, "R11.1", (P("R11.1")[0], 105.6), (P("R11.1")[0] - 0.7, 104.9), (node[0] + 0.4, 104.9), node)


def fanout(board, nets, plane_nets=("GND", "VSW"), d=0.6, drill=0.3, clear=0.2, width=0.4):
    """A via beside each surface pad of a plane net, joined by a short trace, so the pad reaches its plane (the
    router leaves these nets out). The via goes straight out from the part (away from its centre) or, failing that,
    to a side; both the via and the trace must clear every other net's copper, the outline, the holes, the keep-out
    areas and the other vias. Returns the pads it could not fan out."""
    obst = []          # (x0, y0, x1, y1, net, layer) copper rectangles: pads ("F", "B" or "all") and vias ("all")
    segs = []          # (ax, ay, bx, by, half width, net, layer) traces
    holes = [(hx, hy, HOLE_KEEP) for hx, hy in HOLES] + [(tx, ty, TOOL_KEEP) for tx, ty in TOOLING.values()]
    vias = []
    hand = []          # (x0, y0, x1, y1, net) pads soldered by hand: the unfused rail's vias keep 1.2 mm from them
    for fp in board.GetFootprints():
        for pd in fp.Pads():
            b = pd.GetBoundingBox()
            th = pd.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)
            if th and (fp.GetReference() in ("J1", "J5") or fp.GetReference() in SOCKETS):
                hand.append((pcbnew.ToMM(b.GetLeft()), pcbnew.ToMM(b.GetTop()), pcbnew.ToMM(b.GetRight()),
                             pcbnew.ToMM(b.GetBottom()), pd.GetNetname()))
            lay = "all" if th else ("F" if pd.IsOnLayer(F) else "B")
            extra = 0.3 if pd.GetNetname() == "" and not th else 0.0      # a fiducial's bare ring
            obst.append((pcbnew.ToMM(b.GetLeft()) - extra, pcbnew.ToMM(b.GetTop()) - extra,
                         pcbnew.ToMM(b.GetRight()) + extra, pcbnew.ToMM(b.GetBottom()) + extra,
                         pd.GetNetname() or "(none)", lay))
            if th:
                vias.append((pcbnew.ToMM(pd.GetPosition().x), pcbnew.ToMM(pd.GetPosition().y),
                             pcbnew.ToMM(pd.GetDrillSize().x)))
    for v in board.GetTracks():
        if isinstance(v, pcbnew.PCB_VIA):
            x, y = pcbnew.ToMM(v.GetPosition().x), pcbnew.ToMM(v.GetPosition().y)
            r = pcbnew.ToMM(v.GetWidth(F)) / 2
            obst.append((x - r, y - r, x + r, y + r, v.GetNetname(), "all"))
            vias.append((x, y, pcbnew.ToMM(v.GetDrillValue())))
        else:
            a_, b_ = v.GetStart(), v.GetEnd()
            segs.append((pcbnew.ToMM(a_.x), pcbnew.ToMM(a_.y), pcbnew.ToMM(b_.x), pcbnew.ToMM(b_.y),
                         pcbnew.ToMM(v.GetWidth()) / 2, v.GetNetname(), "F" if v.GetLayer() == F else "B"))
    # other nets' top pours and the keep-out areas: no via of a plane net may land there, no trace cross them
    polys = [(pts, net) for net, pts, _ in pours() if net not in plane_nets] + [(pts, "(keepout)") for pts in TRACK_KEEPOUTS]

    own = None       # the box of the pad being fanned out

    def hits(x, y, r, net, layer):
        if x - r < X0 + 0.5 or x + r > X1 - 0.5 or y - r < Y0 + 0.5 or y + r > Y1 - 0.5:
            return True
        for hx, hy, hr in holes:
            if (x - hx) ** 2 + (y - hy) ** 2 < (hr + r) ** 2:
                return True
        for x0, y0, x1, y1, n, lay in obst:
            if layer != "all" and lay not in (layer, "all"):
                continue
            rr = r - 0.1 if n == net else r          # same net: no clearance needed, but no touching either
            if (x0, y0, x1, y1) == own:
                continue
            if x0 - rr < x < x1 + rr and y0 - rr < y < y1 + rr:
                return True
        if net == "VSW":                             # (r is the via's or trace's half width and the clearance)
            for x0, y0, x1, y1, n in hand:
                if n != net and x0 - r - 1.05 < x < x1 + r + 1.05 and y0 - r - 1.05 < y < y1 + r + 1.05:
                    return True
        for ax, ay, bx, by, hw_, n, lay in segs:
            if layer != "all" and lay != layer:
                continue
            L2 = (bx - ax) ** 2 + (by - ay) ** 2
            u = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
            if math.hypot(x - ax - u * (bx - ax), y - ay - u * (by - ay)) < hw_ + (r - 0.1 if n == net else r):
                return True
        if layer in ("F", "all"):
            for pts, n in polys:
                if n != net and near_poly(x, y, r, pts):
                    return True
        return False

    def path_clear(x0, y0, x1, y1, net, layer, w):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.1))
        return not any(hits(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, w / 2 + clear, net, layer)
                       for i in range(n + 1))

    left = []
    for fp in board.GetFootprints():
        cx, cy = pcbnew.ToMM(fp.GetPosition().x), pcbnew.ToMM(fp.GetPosition().y)
        th_nums = {pd.GetNumber() for pd in fp.Pads() if pd.GetAttribute() == pcbnew.PAD_ATTRIB_PTH}
        for pd in fp.Pads():
            net = pd.GetNetname()
            if net not in plane_nets or pd.GetAttribute() != pcbnew.PAD_ATTRIB_SMD or pd.GetNumber() in th_nums:
                continue
            if (fp.GetReference(), pd.GetNumber()) in FANOUT_SKIP or not pd.IsOnLayer(F):
                continue
            b = pd.GetBoundingBox()
            px, py = pcbnew.ToMM(pd.GetPosition().x), pcbnew.ToMM(pd.GetPosition().y)
            hw, hh = pcbnew.ToMM(b.GetWidth()) / 2, pcbnew.ToMM(b.GetHeight()) / 2
            own = (pcbnew.ToMM(b.GetLeft()), pcbnew.ToMM(b.GetTop()), pcbnew.ToMM(b.GetRight()), pcbnew.ToMM(b.GetBottom()))
            w = min(width, 1.6 * min(hw, hh))
            want, got = (2 if hw * hh > 0.45 else 1), 0      # a 1206's pad and larger: two vias
            ox, oy = px - cx, py - cy
            if abs(ox) < 1e-3 and abs(oy) < 1e-3:
                ox = 1.0
            if abs(ox) >= abs(oy):
                order = [(math.copysign(1, ox), 0), (0, 1), (0, -1), (-math.copysign(1, ox), 0)]
            else:
                order = [(0, math.copysign(1, oy)), (1, 0), (-1, 0), (0, -math.copysign(1, oy))]
            diag = [(a * 0.7071, b2 * 0.7071) for a in (1, -1) for b2 in (1, -1)]
            for ux, uy in order + diag:
                edge = hw * abs(ux) + hh * abs(uy)
                for extra in (0.1, 0.35, 0.7, 1.1, 1.6, 2.2):
                    dist = edge + d / 2 + clear + extra
                    x, y = px + ux * dist, py + uy * dist
                    if hits(x, y, d / 2 + clear, net, "all"):
                        continue
                    if any(math.hypot(x - vx, y - vy) < (drill + vd) / 2 + 0.5 for vx, vy, vd in vias):
                        continue
                    if not path_clear(px + ux * edge, py + uy * edge, x, y, net, "F", w):
                        continue
                    via(board, nets[net], x, y, d=d, drill=drill)
                    track(board, nets[net], [(px, py), (x, y)], F, w)
                    obst.append((x - d / 2, y - d / 2, x + d / 2, y + d / 2, net, "all"))
                    segs.append((px + ux * edge, py + uy * edge, x, y, w / 2, net, "F"))
                    vias.append((x, y, drill))
                    got += 1
                    break
                if got >= want:
                    break
            if not got:
                left.append(f"{fp.GetReference()}.{pd.GetNumber()}")
    return left


def drc(path, name="drc.json", parity=False):
    rep = os.path.join(OUT, name)
    cmd = [k.KICAD_CLI, "pcb", "drc", "--format", "json", "--severity-all", "-o", rep, path]
    if parity:
        cmd.insert(3, "--schematic-parity")
    subprocess.run(cmd, capture_output=True)
    return json.load(open(rep))


def check_fuses(board):
    """Each socket's + only through its fuse, on copper as wide as FUSE_OUT_W and FUSE_STUB say, the rail side on two
    0.4 mm holes or more: what the voltage-drop analysis assumes (the r3 review: nothing held the board to it)."""
    problems = []
    tracks = [t for t in board.GetTracks() if t.GetClass() == "PCB_TRACK"]
    vias = [t for t in board.GetTracks() if t.GetClass() == "PCB_VIA"]
    for ref, sock in FUSES.items():
        fp = board.FindFootprintByReference(ref)
        pads = {pd.GetNumber(): pd for pd in fp.Pads()}
        out = pads["2"].GetNetname()
        mine = [t for t in tracks if t.GetNetname() == out]
        if not mine or any(v.GetNetname() == out for v in vias):
            problems.append(f"{ref}: {out} has {len(mine)} tracks" + (" and a via" if mine else ""))
        for t in mine:
            if pcbnew.ToMM(t.GetWidth()) < FUSE_OUT_W - 1e-6 or t.GetLayer() != pcbnew.F_Cu:
                problems.append(f"{ref}: a {out} track {pcbnew.ToMM(t.GetWidth()):.2f} mm wide on {board.GetLayerName(t.GetLayer())}")
        on_out = sorted(pd.GetParentFootprint().GetReference() + "." + pd.GetNumber() for f2 in board.GetFootprints()
                        for pd in f2.Pads() if pd.GetNetname() == out)
        if on_out != sorted([ref + ".2", sock + ".2"]):
            problems.append(f"{ref}: {out} joins {on_out}")
        p1 = pads["1"].GetPosition()
        stub = [t for t in tracks if t.GetNetname() == "/VSW" and t.GetLayer() == pcbnew.F_Cu
                and (t.GetStart() == p1 or t.GetEnd() == p1)]
        if not stub or any(pcbnew.ToMM(t.GetWidth()) < FUSE_STUB - 1e-6 for t in stub):
            problems.append(f"{ref}: its rail stub is {[round(pcbnew.ToMM(t.GetWidth()), 2) for t in stub]} mm wide")
        near = [v for v in vias if v.GetNetname() == "/VSW" and pcbnew.ToMM(v.GetDrill()) >= 0.4 - 1e-6
                and math.hypot(pcbnew.ToMM(v.GetPosition().x - p1.x), pcbnew.ToMM(v.GetPosition().y - p1.y)) < 3.0]
        if len(near) < 2:
            problems.append(f"{ref}: {len(near)} rail vias of 0.4 mm within 3 mm of its pad")
    return problems


def check_power(board):
    """The design rule check sees connections, not their width: a pour cut in two by another net's trace still counts
    as connected if each piece reaches its net some other way. So each power pour on top must join every pad of its
    net inside it in one filled piece, and the servo rail's piece must hold the via array."""
    problems = []
    for net, pts, _ in pours():
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        inside = pcbnew.VECTOR2I(mm(sum(xs) / len(xs)), mm(sum(ys) / len(ys)))
        zs = [z for z in board.Zones() if not z.GetIsRuleArea() and z.GetNetname().lstrip("/") == net
              and z.GetLayer() == F and z.Outline().BBox().Contains(inside)
              and abs(pcbnew.ToMM(z.Outline().BBox().GetLeft()) - min(xs)) < 0.01
              and abs(pcbnew.ToMM(z.Outline().BBox().GetTop()) - min(ys)) < 0.01]
        if len(zs) != 1:
            problems.append(f"{net}: {len(zs)} pours for {pts[0]}")
            continue
        z = zs[0]
        filled = z.GetFilledPolysList(F)
        pieces = [filled.Outline(i) for i in range(filled.OutlineCount())]

        def piece(p, hw=0.0, hh=0.0):
            """The filled piece at p, or (a pad on thermal spokes) the piece just outside the pad's relief gap."""
            for ang in [None] + [a * math.pi / 8 for a in range(16)]:
                q = p if ang is None else pcbnew.VECTOR2I(p.x + mm((hw + 0.55) * math.cos(ang)),
                                                          p.y + mm((hh + 0.55) * math.sin(ang)))
                i = next((i for i, o in enumerate(pieces) if o.PointInside(q)), None)
                if i is not None:
                    return i
            return None
        pads = [(fp.GetReference() + "." + pd.GetNumber(), pd.GetPosition(), pcbnew.ToMM(pd.GetBoundingBox().GetWidth()) / 2,
                 pcbnew.ToMM(pd.GetBoundingBox().GetHeight()) / 2) for fp in board.GetFootprints()
                for pd in fp.Pads() if pd.GetNetname().lstrip("/") == net and pd.IsOnLayer(F)
                and z.Outline().Contains(pd.GetPosition())]
        if net == "VSW":
            pads += [(f"array via ({x:g}, {y:g})", pcbnew.VECTOR2I(mm(x), mm(y)), 0.0, 0.0) for x, y in VSW_ARRAY
                     if z.Outline().Contains(pcbnew.VECTOR2I(mm(x), mm(y)))]
        where = {}
        for what, p, hw, hh in pads:
            where.setdefault(piece(p, hw, hh), []).append(what)
        if len(where) > 1 or None in where:
            problems.append(f"{net} pour at {pts[0]}: " + "; ".join(f"piece {i}: {', '.join(w)}" for i, w in where.items()))
    return problems


TP_NAMES = {"TP1": ("VSW", 1.0, 0, "L"), "TP3": ("GND", 1.0, 0, "L"), "TP2": ("3V3", 0, 1.5, "C"),
            "TP4": ("BUS", 1.0, 0, "L")}                                   # name, label offset, justification
J3_NAMES = ("5V", "5V", "G", "G", "PTX", "PRX", "", "")       # PTX: to the Pi's TX pin (8); PRX: to its RX (10); 7, 8 spare
S_TOP = {"J10": (104.4, 112.9), "J11": (109.6, 112.9), "J12": (123.4, 113.05), "J13": (123.9, 87.6), "J14": (117.7, 88.1),
         "J15": (109.0, 91.0)}                                # the sockets' numbers on top: inward of each one's fuse
SOCKETS = {"J10": 1, "J11": 2, "J12": 3, "J13": 4, "J14": 5, "J15": 6}     # S1-S3 right side rear to front, S4-S6 left
#                                                                            side front to rear (Snappy: RR RM RA LA LM LR)


def silk(board, placed):
    """What a person wiring the board needs to read on it. Top: what fits between the parts. Bottom (where there are
    only solder joints): every pin's name, beside the joint it belongs to."""
    BS = pcbnew.B_SilkS
    # ---- top
    x1, y1, _ = pad_xy(placed["J1"], "1")
    x2, y2, _ = pad_xy(placed["J1"], "2")
    text(board, "+", X0 + 1.25, y1 - 2.2, size=1.5, thick=0.25)
    text(board, "-", X0 + 1.25, y2 + 2.5, size=1.5, thick=0.25)
    text(board, "BAT", X0 + 1.15, (y1 + y2) / 2, angle=90)
    text(board, "SW", 106.3, 93.95)
    xa, ya, _ = pad_xy(placed["J5"], "1")
    xb = pad_xy(placed["J5"], "2")[0]
    text(board, "+", xa - 2.15, ya, size=1.0)
    text(board, "-", xb + 2.0, ya, size=1.0)
    text(board, "AUX", xb + 3.4, ya - 0.3, angle=90)
    for ref, (sx_, sy_) in S_TOP.items():
        text(board, f"S{SOCKETS[ref]}", sx_, sy_)
    xj = pad_xy(placed["J3"], "1")[0]
    for n, lab in zip("12345678", J3_NAMES):
        if n in "12" or not lab:
            continue
        text(board, lab, xj + 5.9, pad_xy(placed["J3"], n)[1])
    text(board, "5V", xj + 4.6, 105.9)
    text(board, "PI", xj + 5.9, 89.0)
    for ref, (name, dx, dy, just) in TP_NAMES.items():
        x, y, _ = pad_xy(placed[ref], "1")
        text(board, name, x + dx, y + dy).SetHorizJustify({"L": pcbnew.GR_TEXT_H_ALIGN_LEFT, "C": pcbnew.GR_TEXT_H_ALIGN_CENTER,
                                                           "R": pcbnew.GR_TEXT_H_ALIGN_RIGHT}[just])
    # ---- bottom
    for ref, n in SOCKETS.items():               # "S1 + -" beside the three joints
        xm, ym, _ = pad_xy(placed[ref], "2")
        out = 1 if ym > 100 else -1                  # toward the board's edge
        for k, lab in (("1", f"S{n}"), ("2", "+"), ("3", "-")):
            x, y, _ = pad_xy(placed[ref], k)
            text(board, lab, x + (math.copysign(0.75, x - xm) if k == "1" else 0.0), y + out * 2.0, layer=BS, size=1.2,
                 thick=0.2)
    for n, lab in zip("12345678", J3_NAMES):
        x, y, _ = pad_xy(placed["J3"], n)
        if lab:
            text(board, {"G": "GND", "PTX": "PI TX", "PRX": "PI RX"}.get(lab, lab), x + 4.0, y, layer=BS)
    text(board, "TO PI", xj + 3.6, pad_xy(placed["J3"], "8")[1] - 2.3, layer=BS)
    text(board, "BAT +", x1 + 5.2, y1, layer=BS, size=1.2, thick=0.2)
    text(board, "BAT -", x2 + 5.2, y2, layer=BS, size=1.2, thick=0.2)
    text(board, "+", xa, ya + 2.4, layer=BS, size=1.2, thick=0.2)
    text(board, "-", xb, ya + 2.4, layer=BS, size=1.2, thick=0.2)
    text(board, "AUX", (xa + xb) / 2, ya - 2.4, layer=BS)
    xs, ys_, _ = pad_xy(placed["J2"], "1")
    text(board, "SWITCH", xs, ys_ - 2.7, layer=BS)
    text(board, "servo-driver r3", 121.0, 93.0, layer=BS, size=1.5, thick=0.22)
    text(board, "2026-12  Snappy v1", 121.0, 95.6, layer=BS)
    text(board, "2S 6.0-8.4 V  10 A", 146.6, 87.5, layer=BS, angle=90)
    box = pcbnew.PCB_SHAPE(board)                # a place to write a serial number or a test date
    box.SetShape(pcbnew.SHAPE_T_RECT)
    box.SetStart(pcbnew.VECTOR2I(mm(138.0), mm(104.0)))
    box.SetEnd(pcbnew.VECTOR2I(mm(150.0), mm(110.0)))
    box.SetLayer(BS)
    box.SetWidth(mm(0.15))
    board.Add(box)


STEP_ORIGIN = ORIGIN


def export_fit(path):
    """The board's STEP (fitted parts only) in the crab's frame and, as JSON, what a robot's CAD needs beside it."""
    step, fit_json = path[:-10] + ".step", path[:-10] + "_fit.json"
    r = subprocess.run([k.KICAD_CLI, "pcb", "export", "step", "--no-dnp", "--subst-models", "-f", "--user-origin",
                        f"{STEP_ORIGIN[0]:g}x{STEP_ORIGIN[1]:g}mm", "-o", step, path], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit("STEP export failed")
    board = pcbnew.LoadBoard(path)

    def crab(x, y):
        return [round(x - STEP_ORIGIN[0], 3), round(STEP_ORIGIN[1] - y, 3)]

    def pt(p):
        return crab(pcbnew.ToMM(p.x), pcbnew.ToMM(p.y))

    def box(fp):
        x0, y0, x1, y1 = bbox_mm(fp)
        (a0, b1), (a1, b0) = crab(x0, y0), crab(x1, y1)
        return [a0, b0, a1, b1]
    fit = {"board": S.NAME, "step": os.path.basename(step),
           "frame": "x = X - 99.1 (forward), y = 100 - Y (left), z up from the board's underside",
           "thickness": 1.6, "outline": crab(X0, Y1) + crab(X1, Y0), "chamfer": CH,
           "holes": [crab(x, y) for x, y in HOLES], "hole_d": 2.7, "sockets": {}, "plugs": {}, "courtyards": {},
           "mass_g": 21.0,
           "mass_note": "estimate: FR-4 52.8 x 52 x 1.6 mm (8.1 g) and its parts (about 13 g: the inductor 1.2, "
                        "three capacitors 1.0 each, six sockets 0.4 each, the plugs' headers)"}
    snappy = {1: "RR", 2: "RM", 3: "RA", 4: "LA", 5: "LM", 6: "LR"}
    for ref, n in SOCKETS.items():
        fp = board.FindFootprintByReference(ref)
        pins = [pt(fp.FindPadByNumber(k_).GetPosition()) for k_ in ("1", "2", "3")]
        fit["sockets"][ref] = {"label": f"S{n}", "snappy_chain": snappy[n], "pins": pins, "pin_height": 2.1,
                               "front": [0.0, -1.0] if pins[1][1] < 0 else [0.0, 1.0]}
    for ref in ("J1", "J2", "J3", "J5"):
        fp = board.FindFootprintByReference(ref)
        fit["plugs"][ref] = {"value": fp.GetValue(), "pins": {pd.GetNumber(): pt(pd.GetPosition()) + [pd.GetNetname().lstrip("/")]
                                                              for pd in fp.Pads() if pd.GetNumber().isdigit()}}
    for fp in board.GetFootprints():
        fit["courtyards"][fp.GetReference()] = box(fp)
    with open(fit_json, "w") as f:
        json.dump(fit, f, indent=1)
    print("wrote", step, "and", fit_json)


def finish(path):
    """The last step of every run: the schematic's names and links on the board, the zones refilled, the power
    pours checked, the STEP and fit file written."""
    board = pcbnew.LoadBoard(path)
    link_schematic(board)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.Save(path)
    problems = check_power(board)
    print("power pours:", "each joins its pads in one piece" if not problems else "")
    for p in problems:
        print("  POWER PATH:", p)
    fuses = check_fuses(board)
    print("fuses:", "each socket's + through its fuse alone, on copper of the stated widths" if not fuses else "")
    for p in fuses:
        print("  FUSE:", p)
    assert not fuses, "the fuses' copper is not as stated"
    d = drc(path, "drc.json", parity=True)
    kinds = {}
    for v in d.get("violations", []):
        kinds[(v["severity"], v["type"])] = kinds.get((v["severity"], v["type"]), 0) + 1
    print("DRC:", kinds or "no findings", "| unconnected:", len(d.get("unconnected_items", [])),
          "| schematic parity:", len(d.get("schematic_parity", [])))
    if "--no-step" not in sys.argv:
        export_fit(path)


def main():
    if "--check" in sys.argv:
        finish(PCB)
        return
    board, nets, placed = build()
    copper(board, nets)
    routes(board, nets, placed)
    left = fanout(board, nets)
    assert not left, "no room for a plane via at: " + ", ".join(left)
    silk(board, placed)
    shorts = check_shorts(board)
    assert not shorts, "\n".join(shorts)
    os.makedirs(OUT, exist_ok=True)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.Save(PCB)
    print("wrote", PCB, len(placed), "footprints")
    # the checks in a new process: this one built the board without its project, so it has KiCad's default rules
    rerun("--check", *[a for a in sys.argv[1:] if a == "--no-step"])


def rerun(*flags):
    subprocess.run([sys.executable, os.path.abspath(__file__), *flags], check=True)


if __name__ == "__main__":
    main()
