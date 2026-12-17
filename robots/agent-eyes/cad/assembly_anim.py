"""Data for the assembly animation (docs/assembly_animation.html): every part's mesh in the worn pose, the wire runs
from the CAD's cable model, and the build steps in order (the same order as docs/assembly.md). Writes
out/assembly/scene.json and out/assembly/parts.json (the meshes' bytes, base64: the
artifact host serves no .bin files).

    cd robots/agent-eyes && ../../.venv/bin/python cad/assembly_anim.py

Units are mm in the CAD's frame (x forward, y left, z up). Each step lists the parts it brings in (with the offset
they fly in from, and where they rest), the wires it lays (grown along their CAD path), short schematic wires the CAD
does not model (the bench harness, the short wires and the free ends, drawn by hand: "bench"), a camera and the
parts shown faded. Every joint is soldered on the bench, off the frame; the harness is then laid in.
"""

from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent_eyes as cad  # noqa: E402

OUT = cad.OUT / "assembly"
HOVER = 34.0                        # the XIAO, wired, waits this far above its block while its long wires go in

# tessellation: printed parts finer than the bought ones (the XIAO's model is large)
TOL = {"printed": (0.08, 0.35), "bought": (0.15, 0.6)}


def xiao_split():
    """Seeed's model of the XIAO ESP32-S3 Sense in its three pieces, placed as the CAD places the whole (xiao_model):
    the XIAO, the Sense expansion board and the stock camera, for the bring-up steps, where they come apart. Also the
    places the drawn wires meet on them, in the frame: the U.FL socket, the USB-C port, the Sense board's camera
    socket (a 24-pin FPC socket with a hinged lid, JUSHUO AFC01-S24FCA-00 in Seeed's model)."""
    from build123d import Compound, Location, Plane, Pos, import_step
    c = import_step(str(cad.VENDOR / cad.XIAO_STEP))
    o = (cad.STACK_XC + cad.XM_MID_Z, -cad.STACK_Y_BACK + cad.XM_BACK_Y, cad.STACK_TZ)
    T = Location(Plane(origin=o, x_dir=(0, 0, -1), z_dir=(-1, 0, 0)))
    pieces = {}
    for ch in c.children:
        key = ("xiao_board" if ch.label.startswith("Seeed") else "sense_board" if ch.label.startswith("Sense")
               else "stock_camera")
        pieces[key] = T * Compound(ch.solids())

    def at(node, name):
        for ch in node.children or []:
            if ch.label.startswith(name):
                return ch
            hit = at(ch, name)
            if hit is not None:
                return hit

    def world(p):
        q = (T * Pos(*p)).position
        return [float(q.X), float(q.Y), float(q.Z)]
    xiao = next(ch for ch in c.children if ch.label.startswith("Seeed"))
    sense = next(ch for ch in c.children if ch.label.startswith("Sense"))
    ufl = world(tuple(Compound(at(xiao, "U_FL").solids()).bounding_box().center()))
    usb = (T * Compound(at(xiao, "USB_TYPE_C_PORT").solids())).bounding_box()
    g = at(sense, "JUSHUO").global_location.position
    sock = world((g.X, g.Y, g.Z))
    outer = pieces["sense_board"].bounding_box().min.Y           # the Sense board's outer face
    points = {"ufl": ufl, "usb": [usb.center().X, usb.center().Y, usb.min.Z], "socket": [sock[0], outer, sock[2]]}
    return pieces, points


BRINGUP = ("xiao_board", "sense_board", "stock_camera")    # the animation's own parts: Seeed's model in pieces
SPLIT_POINTS: dict = {}


def part_meshes():
    Tw = cad.world_transforms(cad.HOME)
    parts, blobs, off, centre = [], [], 0, {}
    pieces, pts = xiao_split()
    SPLIT_POINTS.update(pts)
    extra = [cad.Item(k, v, (0.12, 0.42, 0.28, 1) if k != "stock_camera" else (0.25, 0.25, 0.27, 1), False, 0.0, "",
                      "cad", "") for k, v in pieces.items()]
    for n in cad.order:
        for it in cad.links[n].items + (extra if n == "frame_link" else []):
            if it.name.startswith("wire_"):        # drawn from the cable model, as the other wires are
                continue
            lin, ang = TOL["printed" if it.printable else "bought"]
            m = cad.tess(it.solid, lin, ang).copy()
            m.apply_transform(Tw[n])
            v = np.asarray(m.vertices, np.float32)
            centre[it.name] = ((v.min(axis=0) + v.max(axis=0)) / 2).tolist()
            f = np.asarray(m.faces, np.uint32)
            vb, fb = v.tobytes(), f.tobytes()
            parts.append({"name": it.name, "link": n, "color": [round(c, 3) for c in it.color[:3]],
                          "opacity": round(float(it.color[3]), 2) if len(it.color) > 3 else 1.0,
                          "printable": bool(it.printable), "voff": off, "nv": len(v), "foff": off + len(vb),
                          "nf": len(f)})
            blobs += [vb, fb]
            off += len(vb) + len(fb)
    return parts, b"".join(blobs), centre


def cable_runs():
    """The CAD's wire runs in world coordinates, each turned to run from the XIAO outward (the order the harness is
    laid in, so a run grows from the end already in place). The red wire in the left block is split at the switch: it
    is two wires there, the one from the XIAO and the one on to the cell."""
    Tw = cad.world_transforms(cad.HOME)
    runs = []
    for cb in cad.CABLES:
        p = np.c_[np.asarray(cb.points, float), np.ones(len(cb.points))] @ Tw[cb.link].T
        pts = p[::-1, :3]
        pieces = [(cb.name, pts)]
        if cb.name == "batt_blk_L_pos":            # port -> past the thick wall -> the switch's pins -> ... -> the slit
            pieces = [("batt_blk_L_top_pos", pts[:3]), ("batt_blk_L_low_pos", pts[2:])]
        for name, q in pieces:
            end = name.rsplit("_", 1)[-1]
            colour = {"pos": "#d63a2f", "neg": "#2b2b2e", "coax": "#c9c9c4"}.get(end, "#2b2b2e" if "gnd" in name
                                                                                   else "#e2b93b")
            runs.append({"name": name, "link": cb.link, "d": cb.diameter, "color": colour,
                         "length": round(float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()), 1),
                         "points": np.round(q, 2).tolist()})
    return runs


def xiao_pins():
    """The XIAO's pins the wires meet (the CAD's places: castellations on its front edge, the battery pads on its
    back, GND on its back edge), for the wires drawn by hand off the frame."""
    yb = cad.XB_BACK + 0.8
    return {"D0": [cad.EDGE_F, yb, cad.PIN_Z[0]], "D1": [cad.EDGE_F, yb, cad.PIN_Z[1]],
            "D2": [cad.EDGE_F, yb, cad.PIN_Z[2]], "GND": [cad.EDGE_B, yb, cad.PIN_Z[1]],
            "BAT": [cad.BAT_X, yb, cad.BATP_Z], "BATN": [cad.BAT_X, yb, cad.BATN_Z]}


def hover_reach():
    """How far above its seat the XIAO can be held while its short wires (to the LED and the button, fixed in the
    block) stay slack: each wire's ends no further apart than 85 % of its length."""
    best = 99.0
    for nm in ("wire_d0", "wire_d1", "wire_gnd"):
        P = np.asarray(cad.WIRING[nm]["points"])
        a, b = (P[0], P[-1])                       # the LED's or the button's end first, the XIAO's last
        L = cad.WIRING[nm]["length"] * 0.85
        lo, hi = 0.0, 60.0
        for _ in range(40):
            h = (lo + hi) / 2
            lo, hi = (h, hi) if np.linalg.norm(b + [0, 0, h] - a) <= L else (lo, h)
        best = min(best, lo)
    return best


def view(target, az, el, dist):
    return {"target": [round(float(t), 1) for t in target], "az": az, "el": el, "dist": dist}


def v3(*a):
    return np.asarray(a[0] if len(a) == 1 else a, float)


def wire(points, colour, label=None, d=cad.WIRE_D, at=None):
    """A wire the CAD does not model (the bench harness, the short wires, the free ends): drawn by hand through
    `points`, labelled near `at` (a point index) if given a label."""
    w = {"points": [[round(float(t), 1) for t in q] for q in points], "color": colour, "d": d}
    if label:
        w["label"] = label
        w["at"] = len(points) // 2 if at is None else at
    return w


RED, BLACK, COAX, SIG = "#d63a2f", "#2b2b2e", "#c9c9c4", "#e2b93b"
FLEX, USB, JUMP = "#c8862a", "#8a9097", "#3a9a4a"      # the camera's flex (polyimide), the USB-C cable, a jumper
DIVIDER = ("res_div_top", "res_div_bot", "cap_div")    # soldered on the XIAO's back: they move with it
SLACK_SWITCH = 30.0      # the XIAO's red wire is pulled this far out of the switch's window to be soldered outside
SLACK_LEFT = 10.0        # the switch's wire to the cell: spare, stowed in the left block
SLACK_BLACK = 20.0
CELL_LEAD = 6.0          # the cell's own leads, cut this far from its protection board: the splices stand in the gap
LAP = 5.0                # in front of the cell (4 mm), above the temple's notch, never in the hinge's loop


def steps(runs, centre):
    L = {r["name"]: r["length"] for r in runs}
    P = {r["name"]: r["points"] for r in runs}
    red_a = L["batt_blk_R_pos"] + L["batt_brow_pos"] + L["batt_blk_L_top_pos"] + SLACK_SWITCH
    red_b = L["batt_blk_L_low_pos"] + L["batt_hinge_pos"] + L["batt_temple_pos"] - CELL_LEAD + LAP + SLACK_LEFT
    black = (L["batt_blk_R_neg"] + L["batt_brow_neg"] + L["batt_blk_L_neg"] + L["batt_hinge_neg"] + L["batt_temple_neg"]
             - CELL_LEAD + LAP + SLACK_BLACK)
    cut = lambda v: int(5 * round(v / 5))           # noqa: E731
    red_a, red_b, black = cut(red_a), cut(red_b), cut(black)
    ax_l, ax_r = (cad.AX_X, cad.AX_Y), (cad.AX_X, -cad.AX_Y)
    rb = (-38.0, -74.0, 0.0)                       # the right block's middle
    lb = (-38.0, 74.0, 0.0)
    pins = {k: v3(v) for k, v in xiao_pins().items()}
    ufl = v3(P["ant_blk_coax"][0])                 # the coax's plug on the XIAO
    W = cad.WIRING
    end_d0 = v3(W["wire_d0"]["points"][0])         # the LED's resistor's back lead
    end_d1 = v3(W["wire_d1"]["points"][0])         # the button's upper leg
    end_g = v3(W["wire_gnd"]["points"][0])         # its lower leg (the LED's cathode joins it)
    short = {k: round(W[f"wire_{k}"]["length"] + 4) for k in ("d0", "d1", "gnd", "gnd_led")}   # + 2 mm stripped each end
    hv = min(14.0, math.floor(hover_reach()))      # how high the XIAO may wait while the LED and button go in

    # the bench: the right block's parts laid out beside the frame, off its right side
    def to(name, target):
        return [round(float(t), 1) for t in v3(target) - v3(centre[name])]
    XB = to("xiao_stack", (-41.0, -128.0, 8.0))
    LB = [XB[0] + 6.0, XB[1], XB[2] + 3.0]         # the LED, its resistor and the button: tied to the XIAO by short
    BB = LB                                        # wires, they lie just in front of it
    AB = to("antenna", (-96.0, -126.0, 4.0))
    CB = [0.0, 20.0, -38.0]                        # the cell, hanging under the left hinge before its temple goes on
    SB = [0.0, 24.0, 0.0]                          # the switch, outside its window
    HV = [0.0, 0.0, hv]
    ant_end = v3(P["ant_temple_coax"][-1])         # where the coax meets the antenna
    cell_end = [v3(P["batt_temple_pos"][-1]), v3(P["batt_temple_neg"][-1])]
    slit_L = [v3(P["batt_blk_L_low_pos"][-1]), v3(P["batt_blk_L_neg"][-1])]
    slit_R = v3(P["ant_blk_coax"][-1])
    port_R = [v3(P["batt_blk_R_pos"][-1]), v3(P["batt_blk_R_neg"][-1])]
    pin_sw = v3(P["batt_blk_L_top_pos"][-1])       # the switch's pins (inside the left block)
    win = v3(cad.SW_X, cad.BLK_Y1 + 1.0, cad.SW_Z)

    def arc(a, b, lift=6.0, n=7):
        """A wire hanging between two points, bowed `lift` mm (up if positive)."""
        a, b = v3(a), v3(b)
        t = np.linspace(0, 1, n)[:, None]
        return a + (b - a) * t + np.array([0, 0, lift]) * np.sin(np.pi * t)

    coax_in = [v3(q) for q in P["ant_blk_coax"]]        # the CAD's route in the block, from the U.FL
    k_out = next(i for i, q in enumerate(coax_in) if q[1] < cad.COAX_Y - 1.5)   # where it leaves the sandwich's bottom

    def coax_out(a, b):
        """The coax from the U.FL plug at `a` as the CAD routes it between the boards (down their D0-D6 edge, out at the
        bottom beside the USB-C), then on to `b`."""
        a, b = v3(a), v3(b)
        q = [a + (p - coax_in[0]) for p in coax_in[:k_out]]
        e = q[-1]
        return q + [e + [2.0, -3.0, -6.0], (e + b) / 2 + [0, 0, -8.0], b]

    def pair(a_sig, b_sig, a_gnd, b_gnd, label, lift=6.0):
        return [wire(arc(a_sig, b_sig, lift), SIG, label), wire(arc(a_gnd, b_gnd, lift + 2.0), BLACK)]

    def tails(origin, out, lab=True):
        """The battery wires' free ends: red and black, coiled away from `origin` along `out`."""
        o, d = v3(origin), v3(out)
        side = np.cross(d / np.linalg.norm(d), [0, 0, 1])
        side = side / (np.linalg.norm(side) or 1)
        w = []
        for k, (col, lab_) in enumerate(((RED, f"red {red_a} mm on BAT+, black {black} mm on BAT−"), (BLACK, None))):
            q = [o + side * 1.6 * k, o + d * 0.35 + side * 1.6 * k + [0, 0, -3], o + d * 0.7 + side * (3 + 1.6 * k) + [0, 0, -9],
                 o + d + side * (1.6 * k - 4) + [0, 0, -16]]
            w.append(wire(q, col, lab_ if lab and lab_ else None, at=3))
        return w

    def bench_xiao(off, lab=True):
        """The bench harness with the XIAO at offset `off`: its battery tails and its coax to the antenna on the
        bench (where the antenna still is)."""
        o = v3(off)
        w = tails(pins["BAT"] + o, (-26.0, -10.0, -6.0), lab)
        w.append(wire(coax_out(ufl + o, ant_end + v3(AB)), COAX, "antenna coax" if lab else None, at=3))
        return w

    def led_btn(off_x, off_led, off_btn, lab=True):
        """The three short wires, the XIAO at offset off_x and the LED and button at theirs (the CAD's ends)."""
        ox, ol, ob = v3(off_x), v3(off_led), v3(off_btn)
        lab_ = (f"D0 {short['d0']} mm, D1 {short['d1']} mm, BAT− {short['gnd']} mm") if lab else None
        return [wire(arc(end_d0 + ol, pins["D0"] + ox, 3.0), SIG, lab_),
                wire(arc(end_d1 + ob, pins["D1"] + ox, -2.0), SIG),
                wire(arc(end_g + ob, pins["BATN"] + ox, -4.0), BLACK)]

    coax_tail = wire(arc(slit_R, ant_end + v3(AB), -8.0, 9), COAX)
    bench_view = view((-50, -122, 4), -38, 20, 150)
    printed = ["front_frame", "lid_L", "lid_R", "temple_L", "temple_R", "cover_L", "cover_R"]

    # the bring-up: the boards on the bench, before anything is printed or soldered
    SP = {k: v3(v) for k, v in SPLIT_POINTS.items()}
    OUT_ = v3(0.0, -24.0, 0.0)                     # the Sense board, slid off, lies this far outboard of the XIAO
    SPARE = OUT_ + v3(32.0, -8.0, -20.0)           # the stock camera, kept as a spare
    CAM = [round(float(t), 1) for t in v3(to("camera", (cad.STACK_X1 + 16.0, -150.0, 14.0)))]
    CAM_OFF = [round(float(t), 1) for t in v3(CAM) + OUT_]
    cam_back = v3(centre["camera"]) - v3(cad.CAM_D / 2, 0, 0)          # the module's back, where its flex leaves

    def flex(cam_off, board_off):
        a, b = cam_back + v3(cam_off), SP["socket"] + v3(board_off)
        return wire([a, a + [-3, 0, -2], (a + b) / 2 + [0, -4, -4], b + [3, -3, 0], b], FLEX,
                    "camera flex (drawn)", d=1.2, at=2)

    def coax(board_off):
        return wire(coax_out(SP["ufl"] + v3(board_off), ant_end + v3(AB)), COAX, "antenna coax", at=3)

    usb = SP["usb"] + v3(XB)
    usb_cable = wire([usb, usb + [0, 0, -6], usb + [2, -8, -22], usb + [4, -26, -34]], USB, "USB-C to the laptop",
                     d=3.6, at=2)
    jumper = wire(arc(pins["D1"] + v3(XB), pins["GND"] + v3(XB), 7.0), JUMP, "jumper D1 to GND: hold while talking",
                  d=0.8)
    bring = view((-38, -136, 6), -42, 24, 190)
    S0 = "Bench bring-up"
    bringup = [
        {"section": S0, "title": "Check what arrived",
         "text": "Bring the electronics up on the bench before anything goes into the frame: a camera, a board or a "
                 "Wi-Fi problem is found here in minutes, not after soldering.",
         "items": ["XIAO ESP32-S3 Sense: the XIAO (the small board with the USB-C port and a metal shield) with the "
                   "Sense expansion board already pressed on (microphone, microSD slot, camera socket), the stock "
                   "camera plugged into it on a short flex (a red cap over its lens), and a flex antenna on a thin coax "
                   "with a tiny round U.FL plug.",
                   "Also in the box: two 7-pin headers and two stick-on heat sinks. Leave all four in the bag: the wires "
                   "solder straight onto the pads, and the right block has no room for headers or heat sinks.",
                   "The OV5640 autofocus camera (OpenELAB) on its own flex.",
                   "Work on a clean, non-metallic surface and touch something grounded first. No battery today: USB-C "
                   "powers everything."],
         "place": [{"name": n, "from": [v + d for v, d in zip(XB, (0, -30, 24))], "to": XB} for n in BRINGUP]
                  + [{"name": "antenna", "from": [v + d for v, d in zip(AB, (0, -30, 20))], "to": AB},
                     {"name": "camera", "from": [v + d for v, d in zip(CAM_OFF, (0, -20, 24))], "to": CAM_OFF}],
         "view": view((-58, -138, 4), -44, 30, 240)},
        {"section": S0, "title": "Slide the Sense board off",
         "text": "The boards come joined. Take them apart: the antenna's socket is on the XIAO, under the Sense "
                 "board, and the camera swap is easier with the board in your hand.",
         "items": ["Hold the XIAO in one hand and the Sense board in the other.",
                   "Push sideways from one end so the Sense board slides off the 30-pin board-to-board connector "
                   "(Hirose DF40), starting at one edge and letting the rest follow.",
                   "Seeed's warning: never pry the boards straight apart, twist or rock them. That bends the pins or "
                   "breaks the socket. If it sticks, change the angle, not the force."],
         "place": [{"name": "sense_board", "from": XB, "to": [round(float(t), 1) for t in v3(XB) + OUT_]},
                   {"name": "stock_camera", "from": XB, "to": [round(float(t), 1) for t in v3(XB) + OUT_]}],
         "view": bring},
        {"section": S0, "title": "Swap in the OV5640",
         "text": "On the Sense board's outer face, the camera's flex sits in a 24-pin FPC socket with a dark hinged lid "
                 "(the end of the board away from the USB-C).",
         "items": ["Take a photo first: which way the stock flex goes in, and which side its gold contacts face.",
                   "Flip the lid up with a fingernail. It swings up about 90° on its hinge; it doesn't come off.",
                   "Slide the stock flex straight out. Keep that camera as a spare.",
                   "Slide the OV5640's flex in the same way round, square to the socket and all the way in, until the "
                   "contacts disappear into it.",
                   "Press the lid down flat. Tug the flex gently: it must not move. A flex that is in at a slant "
                   "gives a black or striped picture."],
         "place": [{"name": "stock_camera", "from": [round(float(t), 1) for t in v3(XB) + OUT_],
                    "to": [round(float(t), 1) for t in v3(XB) + SPARE]}],
         "bench": [flex(CAM_OFF, v3(XB) + OUT_)],
         "view": view((-34, -146, 8), -58, 30, 170)},
        {"section": S0, "title": "Clip the antenna onto the XIAO",
         "text": "The U.FL socket is on the XIAO's shield side, at the end away from the USB-C, beside the "
                 "board-to-board plug. It has to go on now: the Sense board covers it.",
         "items": ["Hold the plug over the socket, hook one side of its rim on, then press the other side down with a "
                   "fingertip or a flat screwdriver until it snaps. It then turns freely without lifting.",
                   "Don't press it straight down hard, and never pull it off by the cable: to take it off, lift one "
                   "side of the plug.",
                   "With the USB-C at the bottom and the shield facing you, the U.FL is at the top right, the "
                   "board-to-board plug to its left. Turn the plug so the coax runs straight down the right edge, "
                   "between the shield and the D0-D6 pads, and out at the bottom right beside the USB-C: its path in "
                   "the frame. Never across the board-to-board plug: the Sense board would pinch it."],
         "bench": [coax(XB), flex(CAM_OFF, v3(XB) + OUT_)],
         "view": view((-50, -126, 8), -66, 28, 190)},
        {"section": S0, "title": "Press the Sense board back on",
         "text": "Line the two boards up outline on outline, the camera socket's end over the antenna's end, the coax "
                 "lying down the D0-D6 edge between them.",
         "items": ["Find the 30-pin socket under the Sense board over the XIAO's plug.",
                   "Press the boards together with both thumbs until you hear and feel a click.",
                   "Look along the edge: the boards are parallel, with no gap at one end, and the coax is not pinched.",
                   "Let the OV5640 lie face up beside the boards; don't let it hang by its flex."],
         "place": [{"name": "sense_board", "from": [round(float(t), 1) for t in v3(XB) + OUT_], "to": XB},
                   {"name": "camera", "from": CAM_OFF, "to": CAM}],
         "bench": [coax(XB), flex(CAM, XB)],
         "view": bring},
        {"section": S0, "title": "Set up the Arduino IDE",
         "text": "Once per computer. The firmware (firmware/agent_eyes/agent_eyes.ino) is a draft that has never been "
                 "compiled: this is its first build, so expect compile errors and send them over.",
         "items": ["Arduino IDE 2, Settings: Additional boards manager URL "
                   "https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json, then "
                   "Boards Manager: install \"esp32\" by Espressif (3.x).",
                   "Library Manager: install the OV5640 autofocus library Seeed recommends (ESP32_OV5640_AF, by 0015 on "
                   "GitHub).",
                   "Tools: Board \"XIAO_ESP32S3\", PSRAM \"OPI PSRAM\", Partition Scheme the default (3MB APP).",
                   "Copy secrets.h.example to secrets.h next to the sketch and fill in your Wi-Fi's name and password. "
                   "The ESP32-S3 only joins 2.4 GHz networks. secrets.h is never committed."],
         "bench": [coax(XB), flex(CAM, XB)],
         "view": bring},
        {"section": S0, "title": "Flash it",
         "items": ["Plug the USB-C cable into the XIAO and the laptop; pick its port (macOS: one with \"usbmodem\").",
                   "Upload. If the port doesn't appear or the upload fails: unplug, hold the tiny BOOT button (B, by "
                   "the USB-C), plug in, release it, upload again, then press RESET (R) once.",
                   "Serial Monitor at 115200: it joins Wi-Fi and announces itself as agent-eyes.local.",
                   "It gets hot while streaming (Seeed warns of burns): put it down on something that doesn't mind, "
                   "and keep fingers off the shield."],
         "text": "",
         "bench": [coax(XB), flex(CAM, XB), usb_cable],
         "view": view((-41, -136, -8), -36, 14, 200)},
        {"section": S0, "title": "First pictures",
         "items": ["From robots/agent-eyes: python3 software/agent_eyes_bridge.py --selftest. Every tool should come "
                   "back \"ok\".",
                   "Point the camera at something with fine print and check a full still: sharp (autofocus) and the "
                   "right way up. Note it if it's upside down or mirrored (the camera driver can flip it in firmware).",
                   "Leave it streaming for 10 minutes and read the chip temperature in status: it tells us early how "
                   "the heat test T3 will go."],
         "text": "",
         "bench": [coax(XB), flex(CAM, XB), usb_cable],
         "view": bring},
        {"section": S0, "title": "Talk to it",
         "text": "The look button and the LED are in the reichelt parcel. Until then a jumper stands in for the button.",
         "items": ["Add the bridge to Claude Code: claude mcp add agent-eyes -- python3 <path>/software/agent_eyes_bridge.py, "
                   "then start a new session and ask it to look and say what it sees.",
                   "Push-to-talk: hold a short wire from D1 to GND while you speak. With the USB-C at the top, D1 is "
                   "the second pad on the D0-D6 side, GND the second on the other side, between 5V and 3V3: touch "
                   "nothing else.",
                   "There's no LED yet, so nothing lights during look(); that's expected."],
         "bench": [coax(XB), flex(CAM, XB), usb_cable, jumper],
         "view": view((-41, -126, 6), 128, 26, 170)},
        {"section": S0, "title": "Measure the drawn parts",
         "text": "Three bought parts are drawn from estimates in the CAD. Measure them with calipers and send the numbers "
                 "(photos with a ruler help) before anything is glued or soldered.",
         "items": ["The lens: its outline (height at the middle and at the tips), its thickness and the shape of its tips.",
                   "The OV5640 module: its square, its depth, the lens barrel's diameter and height, where the flex "
                   "leaves the module, and the flex's length and width.",
                   "The cell: length, width, thickness, its leads' length, and whether it has a plug or a third (thin) "
                   "wire.",
                   "Then unplug the OV5640 again (lid up, slide out): it is glued into the frame on its own and plugged "
                   "in when the XIAO goes in."],
         "place": [{"name": "cell", "from": [0, -60, 30], "to": to("cell", (-70.0, -150.0, 0.0))}],
         "bench": [coax(XB), flex(CAM, XB)],
         "view": view((-55, -142, 2), -40, 28, 240)},
    ]
    put_away = list(BRINGUP) + ["antenna", "camera", "cell"]
    return bringup + [
        {"title": "Print the parts",
         "text": "Print the front frame upside down on the brow bar's top, with tree supports under the blocks' wall "
                 "tops, the hinge knuckles and the floor openings. The lids and covers print flat, the temples on their "
                 "outer faces. PLA Basic, 0.16 mm layers, 3 walls, 25 % gyroid.",
         "place": [{"name": "front_frame", "from": [0, 0, -40]}],
         "hide": put_away,
         "view": view((-25, 0, 0), -38, 22, 340)},
        {"title": "Dry-fit the lens",
         "text": "Push the lens up from below: its tips into the slots at the feet of the blocks, then its top edge into "
                 "the brow bar's channel until it seats. Friction holds it. Take it out again and keep it wrapped: CA "
                 "glue's fumes fog polycarbonate.",
         "place": [{"name": "lens", "from": [0, 0, -45]}],
         "view": view((-15, 0, -5), -30, 12, 320)},
        {"title": "Melt in the inserts",
         "text": "Melt a ruthex M2 x 4 insert into each hinge's top knuckle from above, flush, with the insert tip at "
                 "about 210 °C. Let them cool.",
         "hide": ["lens"],
         "place": [{"name": "insert_L", "from": [0, 0, 22]}, {"name": "insert_R", "from": [0, 0, 22]}],
         "view": view((cad.AX_X, cad.AX_Y, 4), 150, 38, 130)},
        {"title": "Glue in the camera",
         "text": "The camera is the one part with nothing to solder, so it goes in first. Lower the OV5640 module into "
                 "the right block's front bottom corner, onto its printed ledge beside the lens's tip, its barrel in the "
                 "window, and add a drop of CA glue at one edge. Its flex stays free. Let the glue cure while you solder "
                 "the rest on the bench.",
         "place": [{"name": "camera", "from": [0, 0, 30]}],
         "ghost": ["front_frame"],
         "view": view(rb, -48, 26, 135)},
        {"title": "Solder the XIAO on the bench",
         "text": "Every joint is made here, off the frame; nothing is soldered inside a block. The antenna is on "
                 "from the bring-up (its U.FL plug between the two boards). On the XIAO's back, lying flat (the pads: BAT− level with D2, BAT+ with D3, "
                 "4.4 mm in from the D0-D6 edge): one 100 kΩ along the board just above the pads, its front lead down "
                 "to D2 and its back lead turned back under it to BAT+; the other 100 kΩ below the pads, from D2 back "
                 "to the GND pin on the far edge, with the 100 nF under it, its leads soldered onto that resistor's. "
                 f"Sleeve the leads. Then a red wire of {red_a} mm on BAT+ and a black one of {black} mm on BAT−.",
         "place": [{"name": "xiao_stack", "from": [v + d for v, d in zip(XB, (0, -30, 20))], "to": XB},
                   {"name": "antenna", "from": [v + d for v, d in zip(AB, (0, -30, 20))], "to": AB}]
                  + [{"name": n, "from": [v + d for v, d in zip(XB, (0, 20, 0))], "to": XB} for n in DIVIDER],
         "bench": bench_xiao(XB),
         "view": bench_view},
        {"title": "Wire the LED and the button",
         "text": "Still on the bench, the parts held as they sit in the block. LED: cut its leads to 2 mm and solder the "
                 "1 kΩ's lead to the anode (the longer one) so that the resistor lies along the LED's top, pointing "
                 f"back. Button: of its two legs on one short side (4.5 mm apart, open until pressed: check with a "
                 f"meter), the lower one is GND, the upper one D1. A {short['gnd_led']} mm jumper from the LED's "
                 f"cathode to the button's lower leg. Then three wires to the XIAO: D0 to the 1 kΩ ({short['d0']} mm), "
                 f"D1 to the upper leg ({short['d1']} mm), BAT− to the lower leg ({short['gnd']} mm), each lengths "
                 "from the CAD's routes plus 2 mm stripped at each end.",
         "place": [{"name": n, "from": [v + d for v, d in zip(LB, (25, 0, 10))], "to": LB} for n in ("led", "res_led", "button")],
         "bench": bench_xiao(XB, lab=False) + led_btn(XB, LB, BB),
         "view": bench_view},
        {"title": "Test it before it goes in",
         "text": "Flash the firmware (docs/software.md) and run it on USB-C: look() lights the LED, holding the button "
                 "records. A bad joint is easy to fix now, while all of them are in the open.",
         "bench": bench_xiao(XB) + led_btn(XB, LB, BB),
         "view": bench_view},
        {"title": "Fit the LED and the button",
         "text": f"Its short wires let the XIAO wait only about {hv:.0f} mm above its seat, its front edge in the "
                 "block, while the LED and button go down past it into the front of the block. Press the LED into its "
                 "hole in the front wall from inside (a snug fit), its resistor on top, and add a drop of CA glue. Set "
                 "the button against the outer wall above the camera, plunger through its hole, and add a drop of CA glue.",
         "place": [{"name": "xiao_stack", "from": XB, "to": HV}] + [{"name": n, "from": XB, "to": HV} for n in DIVIDER]
                  + [{"name": n, "from": LB} for n in ("led", "res_led", "button")],
         "bench": bench_xiao(HV, lab=False) + led_btn(HV, [0, 0, 0], [0, 0, 0], lab=False),
         "ghost": ["front_frame"],
         "view": view((rb[0], rb[1], 10), -62, 26, 130)},
        {"title": "Lower the XIAO into its block",
         "text": "Thread the red and black wires' ends out through the window in the block's inner wall (the port to "
                 "the brow, about 7 x 2 mm). The coax comes out at the boards' bottom corner beside the USB-C: bend it "
                 "outboard along under the expansion board and down through the floor slit, which is open at the back. "
                 "Lower the boards until the expansion board's connector reaches the camera's flex, fold the flex 90° "
                 "and plug it in, then lower the stack between the printed ribs, USB-C down into the floor's opening, "
                 "pulling the wires through as it goes. The short wires lie in lanes along the inner wall, over the "
                 "divider (front to back: red, black, GND, D1, D0); the red and black go down to the battery pads.",
         "place": [{"name": "xiao_stack", "from": HV}] + [{"name": n, "from": HV} for n in DIVIDER],
         "cables": ["batt_blk_R_pos", "batt_blk_R_neg", "d0", "d1", "gnd", "gnd_led", "ant_blk_coax"],
         "bench": tails(port_R[0], (-24.0, 14.0, 0.0)) + [dict(coax_tail, label="antenna: still loose", at=6)],
         "ghost": ["front_frame"],
         "view": view((rb[0], rb[1] + 4, 2), 125, 38, 125)},
        {"title": "Lay the lead along the brow",
         "text": "Press both wires into the open groove in the brow bar's back face, one behind the other, and thread "
                 "their ends in through the left block's port. Lead the black on down through the floor slit (press it "
                 "in from behind) and leave it hanging. Push the red's end out through the switch's window in the "
                 "outer wall and pull about 30 mm through.",
         "place": [{"name": "switch", "from": [0, 60, 0], "to": SB}],
         "cables": ["batt_brow_pos", "batt_brow_neg", "batt_blk_L_top_pos", "batt_blk_L_neg"],
         "bench": [wire([pin_sw, pin_sw + [1.0, 4.0, 0.0], win, win + [0, 8, 0], v3(pin_sw) + v3(SB)], RED,
                        "red, pulled out to solder", at=3),
                   wire(arc(slit_L[1], slit_L[1] + [-12.0, 8.0, -22.0], -4.0), BLACK, "black, hanging"),
                   coax_tail],
         "ghost": ["front_frame"],
         "view": view((-34, 20, 4), 168, 40, 300)},
        {"title": "Fit the power switch",
         "text": "Outside the frame, solder the red wire's end to one outer pin of the switch and a new red wire of "
                 f"{red_b} mm to its middle pin, and heat-shrink both. Feed the new wire in through the window, push the "
                 "switch in after it, knob outward, until its feet meet the two printed stops, and pull the first wire's "
                 "slack back up into the block. A drop of CA glue at the window's edge. Lead the new wire down through "
                 "the floor slit beside the black.",
         "place": [{"name": "switch", "from": SB}],
         "cables": ["batt_blk_L_low_pos"],
         "bench": [wire(arc(slit_L[1], slit_L[1] + [-12.0, 8.0, -22.0], -4.0), BLACK),
                   wire(arc(slit_L[0], slit_L[0] + [-12.0, 10.0, -22.0], -4.0), RED, "to the cell"), coax_tail],
         "ghost": ["front_frame"],
         "view": view((lb[0], lb[1] + 2, -4), 62, 18, 160)},
        {"title": "Splice the cell",
         "text": "With the switch off, splice the cell to the two wires hanging under the left block, one wire at a "
                 f"time: cut its leads {CELL_LEAD:.0f} mm from its protection board (a third, thin wire is a temperature "
                 "sensor: insulate it), red to red, black to black, each heat-shrunk. Short leads keep both splices in "
                 "the 4 mm gap at the pocket's front, out of the hinge's loop. Check with a multimeter: the cell's "
                 "voltage at the XIAO's BAT pads with the switch on, nothing with it off.",
         "place": [{"name": "cell", "from": [CB[0], CB[1] + 25, CB[2] - 10], "to": CB}],
         "bench": [wire(arc(slit_L[0], cell_end[0] + v3(CB), -3.0), RED, "splices: red to red, black to black", at=5),
                   wire(arc(slit_L[1], cell_end[1] + v3(CB), -5.0), BLACK), coax_tail],
         "view": view((-60, 82, -24), 120, 14, 200)},
        {"title": "Fit the left temple",
         "text": "Lay the cell in the left temple's pocket against the outer wall, label outward, the splices standing in "
                 "front of it and the wires down through the notch, which is open below. Hold the temple's knuckle "
                 "between the frame's two and lay the wires in a loop under the hinge, side by side, each free (never "
                 "sleeved: the loop is 8.5 mm in radius). Push the M2 x 10 cheese-head screw up from below, through the "
                 "middle of the loop, into the insert, and tighten it until the hinge holds without being stiff.",
         "place": [{"name": "temple_L", "from": [-40, 0, 0]}, {"name": "cell", "from": CB},
                   {"name": "hinge_screw_L", "from": [0, 0, -24]}],
         "cables": ["batt_hinge_pos", "batt_hinge_neg", "batt_temple_pos", "batt_temple_neg"],
         "bench": [coax_tail],
         "ghost": ["front_frame", "temple_L", "cell"],
         "view": view((cad.AX_X + 4, cad.AX_Y, -6), 150, -24, 140)},
        {"title": "Fit the antenna and the right temple",
         "text": "Bow the flex antenna slightly and snap it in behind the two lips on the right temple's outer wall, the "
                 "coax down through the notch. Hold the temple's knuckle between the frame's two, loop the coax under "
                 "the hinge like the left wires, and screw it on from below.",
         "place": [{"name": "temple_R", "from": [-40, 0, 0]}, {"name": "antenna", "from": AB},
                   {"name": "hinge_screw_R", "from": [0, 0, -24]}],
         "cables": ["ant_hinge_coax", "ant_temple_coax"],
         "ghost": ["front_frame", "temple_R"],
         "view": view((-70, -72, -2), -118, 14, 240)},
        {"title": "Switch on and test",
         "text": "Before closing anything: switch on. Wi-Fi comes up within 10 s, status reads 3.7-4.2 V, look() "
                 "returns a frame and lights the LED. Fold each temple once and check both still work. Switch off.",
         "view": view((-30, 0, 4), -150, 30, 300)},
        {"title": "Press on the lids",
         "text": "Press a lid onto each block: its two tabs grip the front and back walls. The right one sits just over "
                 "the XIAO.",
         "place": [{"name": "lid_L", "from": [0, 0, 22]}, {"name": "lid_R", "from": [0, 0, 22]}],
         "view": view((-38, 0, 5), -150, 40, 260)},
        {"title": "Snap on the covers",
         "text": "Snap a cover over each temple's pocket from the head side. The left one's spring tongue presses the "
                 "cell against the outer wall.",
         "place": [{"name": "cover_L", "from": [0, -22, 0]}, {"name": "cover_R", "from": [0, 22, 0]}],
         "view": view((-80, 0, 0), 180, 22, 250)},
        {"title": "Stick on the nose pads",
         "text": "Trim the stick-on pads to about 6.5 x 6 mm and press them onto the inner faces of the bridge's legs.",
         "place": [{"name": "nose_pad_L", "from": [0, 14, 0]}, {"name": "nose_pad_R", "from": [0, -14, 0]}],
         "view": view((-6, 0, -9), -150, 12, 115)},
        {"title": "Fit the lens",
         "text": "As in the dry fit: the tips into the slots at the blocks' feet from below, then the top edge up into "
                 "the brow bar's channel.",
         "place": [{"name": "lens", "from": [0, 0, -45]}],
         "view": view((-20, 0, -5), -36, 16, 330)},
        {"title": "Fold the temples",
         "text": "Fold each temple 20 times and watch the loops under the hinges: they should roll without catching, "
                 "their wires side by side. The right temple folds first, the left one on top.",
         "fold": {"hinge_R": cad.FOLDED["hinge_R"], "hinge_L": cad.FOLDED["hinge_L"],
                  "axis_L": list(ax_l), "axis_R": list(ax_r)},
         "view": view((-40, 0, 0), 180, 62, 300)},
    ], {"printed": printed, "cut_red_xiao_switch_mm": red_a, "cut_red_switch_cell_mm": red_b, "cut_black_mm": black,
        "cell_lead_mm": CELL_LEAD}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts, blob, centre = part_meshes()
    runs = cable_runs()
    st, notes = steps(runs, centre)
    start = {"Print the parts": "Frame", "Solder the XIAO on the bench": "Harness on the bench",
             "Fit the LED and the button": "Into the frame", "Press on the lids": "Close"}
    sec = None
    for s in st:                                  # each step's section: the bring-up's own, else carried forward
        sec = s.get("section") or start.get(s["title"], sec)
        s["section"] = sec
    names = {p["name"] for p in parts}
    cab = {r["name"] for r in runs}
    for s in st:                                  # every step names real parts and wires
        for p in s.get("place", []) + [{"name": h} for h in s.get("hide", [])]:
            assert p["name"] in names, p["name"]
        for c in s.get("cables", []):
            assert c in cab, c
    temple = {"L": [p["name"] for p in parts if p["link"] == "temple_L_link"],
              "R": [p["name"] for p in parts if p["link"] == "temple_R_link"]}
    scene = {"title": "Agent Eyes assembly", "units": "mm", "parts": parts, "cables": runs, "steps": st,
             "temples": temple, "notes": notes, "hinge_axes": {"L": [cad.AX_X, cad.AX_Y], "R": [cad.AX_X, -cad.AX_Y]},
             "bin_bytes": len(blob), "mass_g": round(cad.total_g, 1)}
    (OUT / "parts.json").write_text(json.dumps({"bytes": len(blob), "b64": base64.b64encode(blob).decode()}))
    (OUT / "parts.bin").unlink(missing_ok=True)
    (OUT / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    print(f"{len(parts)} parts, {len(runs)} wire runs, {len(st)} steps; meshes {len(blob) / 1e6:.1f} MB -> {OUT}")
    print({k: v for k, v in notes.items() if k != "printed"})


if __name__ == "__main__":
    main()
