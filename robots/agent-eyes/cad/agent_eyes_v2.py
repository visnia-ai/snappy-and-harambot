"""Agent Eyes, second form factor (2026-11-20): the printed parts on the FBZ Lite reference's form factor.

The user, 2026-11-19: the first printed frame does not fit a head (hinges 57 mm behind the lens behind rigid blocks,
straight stiff temples). The reference frame (vendor/makerworld/fbz-lite) had been used for the lens's seat only. Here:

- the joints are in the frame's end pieces, 43 mm behind the lens's front (the reference's hinges: 40), both FIXED for
  the prototype (the user): a tongue on each temple in a socket in the end piece, an M2 x 10 screw from below into a
  ruthex insert in the tongue;
- the temples follow the reference's line (inner face, slope down to the ears), never nearer the head than it is;
  behind the pods they are a 2.8 mm strip, resting TIP_FREE apart at the tips (the pods make the first 40 mm rigid,
  so the strip bends less far than the reference's: flex(), estimates);
- one pod shape on both temples (mirror images): the XIAO at the back of the right one, its USB-C out of the back
  wall over the strip; the cell in the left one with the power switch; the camera alone on the frame, over the lens's
  right tip, its flex back to the XIAO; the recording LED in the left end piece (the same housing, mirrored).

    cd robots/agent-eyes && ../../.venv/bin/python cad/agent_eyes_v2.py
        -> out/v2/stl (each part as it prints), out/v2/step, out/v2/compare.png, out/v2/report.json

The brow bar, the bridge, the lens and its slots come from agent_eyes.py (imported). Wires are not modelled yet: their
paths are open troughs and notches, named below. Not run through checks.run yet: this script's own checks are the
clashes between every pair of parts, the print files' soundness and the form-factor comparison with the reference.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent_eyes as cad  # noqa: E402
from agent_eyes import box, cyl, mirror_y  # noqa: E402
from build123d import (Axis, Location, Plane, Polygon, Pos, Rot, export_step, export_stl, extrude,  # noqa: E402
                       fillet)

OUT = cad.OUT / "v2"

# The reference temple (FBZ_Right_01.stl, the wearer's left), in our frame, its brow's top level with ours (measured
# 2026-11-19 on 1.2 mm slices): x, inner |y|, outer |y|, bottom z, top z
REF_TEMPLE = [(-60, 68.4, 73.1, -15.5, -5.0), (-68, 68.3, 72.6, -16.3, -7.1), (-76, 67.9, 71.9, -17.3, -9.3),
              (-84, 67.3, 71.1, -19.3, -11.5), (-92, 66.4, 70.1, -21.5, -13.7), (-100, 65.4, 68.8, -23.8, -15.9),
              (-108, 64.1, 67.3, -26.0, -18.3), (-116, 62.5, 65.6, -28.4, -20.6), (-124, 60.7, 63.7, -30.7, -22.9),
              (-132, 58.7, 61.4, -33.1, -25.3), (-140, 56.4, 59.0, -35.5, -27.7), (-148, 53.8, 56.3, -37.9, -30.2),
              (-156, 51.0, 53.3, -40.4, -32.7), (-164, 48.8, 50.5, -42.3, -34.8)]
REF = {"joint_x": -40.0, "width": 146.7, "inner_at_joint": 130.4, "inner_mid": 130.8, "inner_tip": 97.6,
       "length": 164.0, "tip_bottom_z": -42.3}

WALL, LIDT, FIT = 1.0, 1.0, 0.15
# end pieces (mirror images): where the reference's are; a housing on top over the lens's tip (camera right, LED left)
# (2026-11-20, the user: the joint was still not at the frame, behind a 25 mm block. Now: the tip's holder 12 mm long,
# the housing over it only as long as the camera, and the joint's lug directly behind the holder: its screw 36 mm
# behind the lens's front, 5 mm behind the lens's own tip; the reference's hinge is at 40)
TIP_X0 = -34.0                              # the tip holder's back face: 2.8 mm behind the lens's slot
END_X0, END_X1 = -40.2, cad.BLK_X1          # the lug's back face; the front face
END_Y0, END_Y1 = cad.BLK_Y0, 73.4
END_Z0 = cad.TIP_Z0
CAM_Y, CAM_Z = 72.0, 8.0                    # the camera's axis: outboard of the tip's top edge, which rises inward
HOUSE_Z0 = 2.6
HOUSE_Y1 = CAM_Y + cad.CAM_W / 2 + 0.2 + 1.2             # 77.65
END_Z1 = CAM_Z + cad.CAM_W / 2 + 0.2 + 1.2               # 13.65: 2.3 mm over the bar's top where it meets them
CAM_CAV = (END_X1 - 1.2 - 5.4, END_X1 - 1.2, CAM_Y - cad.CAM_W / 2 - 0.2, CAM_Y + cad.CAM_W / 2 + 0.2,
           CAM_Z - cad.CAM_W / 2 - 0.2)                  # x0, x1, |y|0, |y|1, floor: open above (dropped in, glued)
TROUGH_Z = 9.0                              # the wires' open trough along each end piece's top: its floor
FLEX_Y = (HOUSE_Y1 - 2.4, HOUSE_Y1 - 1.2)   # the camera flex's open channel, right end piece
GROOVE_DEEPER = 1.3                         # the brow's groove takes three wires now (BAT+, BAT-, the LED's)
# the joint
JOINT_X, JOINT_Y = -36.2, 71.0
TONGUE = (10.5, 68.2, 73.8, 6.0)            # length forward of the pod, |y|0, |y|1, thickness
LUG_Y = (66.4, 76.2)                        # the lug's |y| faces: 1.2 mm and more round the turned tongue
INS_UP = 0.6                                # the insert sits this far in: the tongue's bottom slopes, the insert is upright
SEAT_Z = END_Z0 + 3.2                       # the screw head's seat in the counterbore under the end piece
# temples: built lying on their bottom plane (as printed), then tilted down to the ears about the pod's front
POD_X1, POD_Z0 = -43.2, -9.5                # the pod's front bottom corner, in the frame (before the temple's toe-out)
SLOPE = 16.0                                # deg: its bottom line meets the reference temple's at the pod's back and the tip
POD_L, POD_H = cad.CELL[0] + 2 * WALL + 0.2 + 3.0, cad.CELL[1] + 2 * WALL + 0.6    # 42.7 x 23.1: 3 mm in front of the
#                                              cell for the wires to come in and turn to its outer side
POD_IN = 68.3                               # inner face: the reference temple's
BACK_GAP = 1.5                              # behind the XIAO's back: its battery pads' wires
POD_OUT = POD_IN + WALL + BACK_GAP + cad.STACK_T + 0.6 + LIDT                  # 79.8 with the cover
STRIP_T, STRIP_H = 2.8, 6.5                 # the bending strip: thickness (the reference: 3-4.5), height (under the USB plug)
# The head the temples are sized for (the user, 2026-11-20: option 1, the temples angled outward from the joints so
# that the rigid pods clear the head). ASSUMED until the user measures (out/pictures/head_measure.png): A at the
# temples, 4 cm behind the eyes' outer corners; B just above the ears. Where those are in the frame, and the width at
# the eyes' corners and behind the ears, are estimates too.
HEAD_A, HEAD_B = 145.0, 155.0
HEAD_PROFILE_X = (-37.0, -77.0, -117.0, -164.0)    # the eyes' outer corners, A, B (the ears' tops), the temples' tips
HEAD_E = 118.0                              # width at the eyes' outer corners (estimate)
HEAD_AT_TIPS = HEAD_B - 12.0                # where the tips rest, behind the ears (estimate)
HEAD_GAP = 2.0                              # between the pods and the head
TIP_PUSH = 10.0                             # each tip is pushed out this far when worn
TIP_FREE = HEAD_AT_TIPS - 2 * TIP_PUSH      # inside width at the tips, at rest (the reference: 97.6)
E_PLA = 2750.0
T_L = (-161.0 - POD_X1) / math.cos(math.radians(SLOPE))    # the tip's centre, along the temple: its end 164 mm back
XIAO_W0 = POD_H - WALL - 0.1 - cad.XIAO_W                  # the boards' lower edge in the pod: up against the top wall
USB_W = XIAO_W0 + cad.XIAO_W / 2
USB_Y = POD_IN + WALL + BACK_GAP - cad.XM_BACK_Y + cad.XM_USB_YC



def head_half(x):
    """The assumed head's half width at x (the frame's x, behind the lens's front)."""
    return float(np.interp(x, HEAD_PROFILE_X[::-1], (HEAD_AT_TIPS / 2, HEAD_B / 2, HEAD_A / 2, HEAD_E / 2)))


def toe_out():
    """The smallest angle (deg) the temples turn outward about the joints' screws for the pods' inner faces to clear
    the head by HEAD_GAP along their whole length."""
    c = math.cos(math.radians(SLOPE))
    for t10 in range(0, 300):
        t = math.radians(t10 / 10)
        ok = True
        for xl in np.linspace(0.0, -POD_L, 30):
            dx, dy = POD_X1 + xl * c - JOINT_X, POD_IN - JOINT_Y
            x, y = JOINT_X + dx * math.cos(t) + dy * math.sin(t), JOINT_Y - dx * math.sin(t) + dy * math.cos(t)
            ok = ok and y - head_half(x) >= HEAD_GAP
        if ok:
            return t10 / 10
    return 30.0


TOE = toe_out()
_TILT = Pos(POD_X1, 0, POD_Z0) * Rot(0, -SLOPE, 0)
# the temple's own frame (x forward, z up from its bottom) -> the frame: tilted down to the ears, then turned outward
# about its joint's screw; the right one is the mirror image
PLACE_L = Pos(JOINT_X, JOINT_Y, 0) * Rot(0, 0, -TOE) * Pos(-JOINT_X, -JOINT_Y, 0) * _TILT
PLACE_R = Pos(JOINT_X, -JOINT_Y, 0) * Rot(0, 0, TOE) * Pos(-JOINT_X, JOINT_Y, 0) * _TILT
T_PLACE = PLACE_L
NOTCH_DY = (JOINT_X - POD_X1) * math.sin(math.radians(TOE))   # how far outward the pod's front has swung


def ref_inner(x):
    xs = [r[0] for r in REF_TEMPLE][::-1]
    return float(np.interp(x, xs, [r[1] for r in REF_TEMPLE][::-1]))


def strip_inner(xl):
    """The strip's inner |y| at xl along the temple: the reference's curve from the pod's back, scaled so that the
    tips rest TIP_FREE apart."""
    xw = POD_X1 + xl * math.cos(math.radians(SLOPE))
    x0 = POD_X1 - POD_L * math.cos(math.radians(SLOPE))
    # the tip's place in the temple's own frame, such that it rests TIP_FREE / 2 out once the temple is toed out
    t = math.radians(TOE)
    dx = POD_X1 + T_L * math.cos(math.radians(SLOPE)) - JOINT_X
    y_tip = JOINT_Y + (TIP_FREE / 2 - JOINT_Y + dx * math.sin(t)) / math.cos(t)
    k = (POD_IN - y_tip) / (ref_inner(x0) - ref_inner(-164.0))
    return POD_IN - k * (ref_inner(x0) - ref_inner(xw))


def pod_prism(grow=0.0, y0=POD_IN, y1=POD_OUT - LIDT):
    """The pod's outline seen from the side (its front face upright once the temple is tilted), y0..y1."""
    t = math.tan(math.radians(SLOPE))
    g = grow
    pts = [(-POD_L - g, -g), (-g * t + g, -g), (POD_H * t + g * t + g, POD_H + g), (-POD_L - g, POD_H + g)]
    face = Polygon(*[(x, z) for x, z in pts], align=None)
    return extrude(Plane(origin=(0, y0, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * face, amount=y1 - y0, dir=(0, 1, 0))


def build_temple(side):
    """A temple with its pod, as the left one (y > 0) in its own frame; `side` chooses the right one's features (it is
    mirrored afterwards). Returns (temple, cover, the tongue's socket tool), all in the temple's frame."""
    shell = fillet(pod_prism().edges().filter_by(Axis.Y), 2.5)
    t = math.tan(math.radians(SLOPE))
    cav_pts = [(-POD_L + WALL, WALL), (WALL * t - WALL, WALL), ((POD_H - WALL) * t - WALL, POD_H - WALL), (-POD_L + WALL, POD_H - WALL)]
    cav = extrude(Plane(origin=(0, POD_IN + WALL, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * Polygon(*cav_pts, align=None),
                  amount=POD_OUT, dir=(0, 1, 0))
    body = shell - cav
    # the strip: from inside the pod's back wall to the tip
    xs = np.linspace(-POD_L + 0.6, T_L, 60)
    plan = [(float(x), strip_inner(x) + STRIP_T) for x in xs] + [(float(x), strip_inner(x)) for x in xs[::-1]]
    strip = extrude(Plane.XY * Polygon(*plan, align=None), amount=STRIP_H, dir=(0, 0, 1))
    strip = strip + cyl((T_L, strip_inner(T_L) + STRIP_T / 2, 0), (0, 0, 1), STRIP_T / 2, STRIP_H)     # a round tip
    body = body + strip
    # the tongue into the end piece
    L, y0, y1, th = TONGUE
    body = body + box(-0.5, L, y0 + FIT, y1 - FIT, 0, th)
    socket = box(-1.5, L + 0.4, y0, y1, -FIT, th + FIT)
    cover = fillet(pod_prism(y0=POD_OUT - LIDT, y1=POD_OUT).edges().filter_by(Axis.Y), 2.5)
    # the cover's lip inside the front, bottom and back walls (none under the top wall: the boards reach it), with a
    # detent bump front and back
    c, lw, ld = 0.12, 1.2, 1.8
    ya, yb = POD_OUT - LIDT - ld, POD_OUT - LIDT
    lip = (box(-POD_L + WALL + c, -POD_L + WALL + c + lw, ya, yb, WALL + c, POD_H - WALL - 1.5)
           + box(-POD_L + WALL + c, -WALL - 1.5, ya, yb, WALL + c, WALL + c + lw)
           + box(-WALL - 1.5 - lw, -WALL - 1.5, ya, yb, WALL + c, POD_H - WALL - 6.0))
    bumps = [box(-POD_L + WALL - 0.25, -POD_L + WALL + c + 0.1, ya + 0.3, ya + 1.1, 8.0, 14.0)]
    cover = cover + lip + bumps[0]
    body = body - box(-POD_L + WALL - 0.35, -POD_L + WALL + 0.01, ya + 0.2, ya + 1.2, 7.8, 14.2)       # its dimple
    if side == "R":
        # USB-C through the back wall, over the strip; ribs: behind the boards' back, under their lower edge, a stop
        # in front of them
        body = body - box(-POD_L - 0.1, -POD_L + WALL + 0.1, USB_Y - 2.4, USB_Y + 2.4, USB_W - 4.8, USB_W + 4.8)
        yb_ = POD_IN + WALL
        for x0 in (-POD_L + WALL + 2.5, -POD_L + WALL + 17.5):
            body = body + box(x0, x0 + 1.0, yb_ - 0.01, yb_ + BACK_GAP - 0.1, XIAO_W0 + 1.0, POD_H - WALL + 0.01)
        body = body + box(-POD_L + WALL + 3.0, -POD_L + WALL + 18.0, yb_ - 0.01, yb_ + 2.6, XIAO_W0 - 1.1, XIAO_W0 - 0.1)
        xs_ = -POD_L + WALL + 0.1 + 21.0 + 0.15
        body = body + box(xs_, xs_ + 1.0, yb_ - 0.01, yb_ + 3.0, XIAO_W0 + 2.0, XIAO_W0 + 8.0)
        # the look button under the top wall, in the room in front of the boards: its plunger through the wall
        body = body - cyl((-8.0, 74.0, POD_H - WALL - 0.5), (0, 0, 1), 1.9, WALL + 1.0)
        # sound in to the microphone, warm air out: three slots in the cover over the boards
        for k in range(3):
            cover = cover - box(-POD_L + 6.0 + 4.5 * k, -POD_L + 8.0 + 4.5 * k, POD_OUT - LIDT - 0.1, POD_OUT + 0.1, 9.0, 16.0)
    else:
        # the power switch under the top wall beside the cell, its knob through a window; ribs on the cover press the
        # cell against the inner wall (0.7 mm for it to swell)
        sx = -POD_L / 2
        body = body - box(sx - cad.ESP_SLIDER / 2 - 0.3, sx + cad.ESP_SLIDER / 2 + 0.3, POD_OUT - LIDT - 0.5 - cad.ESP_T - 0.2,
                          POD_OUT - LIDT - 0.5 + 0.2, POD_H - WALL - 0.1, POD_H + 0.1)
        for x0 in (-POD_L + 9.0, -12.0):
            cover = cover + box(x0, x0 + 1.2, POD_IN + WALL + cad.CELL[2] + 0.7, POD_OUT - LIDT + 0.01, 3.0, 13.0)
    return body, cover, socket


GAP_BOXES: list = []      # the frame's pockets, sockets and channels (x0, x1, y0, y1, z0, z1 in the frame), filled by build()


def in_gap(P):
    """For points P (n x 3, the frame's coordinates): True where one lies in a gap of the frame that a support would have
    to be picked out of: the lens's channel and tip slots, the brow's wire groove, a pocket, socket or channel of a
    corner piece."""
    P = np.asarray(P, float)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    r = np.hypot(x + cad.R_LENS, y)
    dipv = np.array([cad.dip(abs(float(v))) for v in y])
    dipb = np.minimum(dipv, cad.DIP_BAR)
    lens = (r > cad.R_LENS - cad.T_LENS - cad.SLOT) & (r < cad.R_LENS + cad.SLOT) & (z < cad.LENS_Z1 - dipv + 0.3) & (
        np.abs(y) < cad.LENS_Y + 1.0) & (z > END_Z0 - 0.5) & ((z > cad.BROW_Z0 - dipb - 0.5) | (np.abs(y) > END_Y0 - 0.5))
    groove = (r > cad.R_LENS - cad.BROW_IN - 0.2) & (r < cad.R_LENS - cad.BROW_IN + cad.WIRE_DEPTH) & (
        z > cad.WIRE_Z0 - GROOVE_DEEPER - dipb) & (z < cad.WIRE_Z1 - dipb) & (np.abs(y) < END_Y0)
    out = lens | groove
    for x0, x1, y0, y1, z0, z1 in GAP_BOXES:
        out |= (x > x0) & (x < x1) & (y > y0) & (y < y1) & (z > z0) & (z < z1)
    return out


def build():
    GAP_BOXES.clear()
    parts, bought, notes = {}, {}, {}
    # ---- the frame: the bar, the bridge and the lens's channel from agent_eyes.py; new end pieces
    old = [i for i in cad.links["frame_link"].items if i.name == "front_frame"][0].solid
    bar = old & box(-40, 5, -(END_Y0 + 1.0), END_Y0 + 1.0, -60, 40)
    # (it keeps 1 mm of the old blocks' inner walls at each end, inside the new end pieces: the bar is fused into them)
    frame = bar
    # where the tongue is at the joint's axis (the temple is tilted), and the lug's top over it: a ceiling with the
    # wires' groove in it
    zi = (T_PLACE * box(-0.5, TONGUE[0], TONGUE[1], TONGUE[2], 0, TONGUE[3]) & cyl((JOINT_X, JOINT_Y, -30), (0, 0, 1), 0.2, 60)).bounding_box()
    lug_top = zi.max.Z + FIT + 3.2
    house_x0 = CAM_CAV[0] - 1.6
    rnd = lambda b: fillet(b.edges().filter_by(Axis.Z), 0.9)   # noqa: E731
    end = (rnd(box(TIP_X0, END_X1, END_Y0, END_Y1, END_Z0, END_Z1))                 # the lens's tip holder
           + rnd(box(house_x0, END_X1, END_Y0, HOUSE_Y1, HOUSE_Z0, END_Z1))         # the housing over it: camera / LED
           + rnd(box(END_X0, TIP_X0 + 1.0, LUG_Y[0], LUG_Y[1], END_Z0, lug_top))    # the joint's lug
           # a thin fin outside, from the housing back over the lug: the camera's flex runs behind it (both sides alike)
           + box(END_X0, house_x0 + 1.0, HOUSE_Y1 - 1.2, HOUSE_Y1, lug_top - 2.0, END_Z1)
           + box(END_X0, TIP_X0 + 0.5, LUG_Y[1] - 1.0, HOUSE_Y1, lug_top - 3.0, lug_top))
    frame = frame + end + mirror_y(end)
    y_tip = cad.LENS_Y + cad.SLOT + 0.05
    a = math.radians(cad.TIP_DEG + 0.5)
    ends = extrude(Plane.XY.offset(-41) * Polygon((-cad.R_LENS, 0.0), (-cad.R_LENS + 200 * math.cos(a), 200 * math.sin(a)),
                                                  (-cad.R_LENS + 200 * math.cos(a), -200 * math.sin(a))), amount=82,
                   dir=(0, 0, 1))
    frame = frame - (cad.lens_slot_tool(y_tip, -40, 40) & cad.slot_roof() & ends)
    roof = cad.LENS_Z1 - cad.dip(CAM_CAV[2]) + 0.3
    notes["floor_under_camera_mm"] = round(CAM_CAV[4] - roof, 2)
    # the brow's groove, deeper: three wires
    g = cad.arc_band(cad.R_LENS - cad.BROW_IN - 1.0, cad.R_LENS - cad.BROW_IN + cad.WIRE_DEPTH, -20, 40, END_Y0) & cad.front_prism(
        lambda y: cad.WIRE_Z0 - GROOVE_DEEPER - cad.dip(y, cad.DIP_BAR), lambda y: cad.WIRE_Z1 - cad.dip(y, cad.DIP_BAR), END_Y0)
    frame = frame - g
    temple_l, cover_l, socket = build_temple("L")
    temple_r, cover_r, _ = build_temple("R")
    sock_w = T_PLACE * socket
    ins = cad.insert_data("ruthex M2-0.4-4")
    pin = cad.screw_data(*cad.PIN)
    for s in (1, -1):
        m = (lambda so: mirror_y(so)) if s < 0 else (lambda so: so)
        x0, x1, y0, y1, zf = CAM_CAV
        zport = cad.WIRE_Z0 - GROOVE_DEEPER - cad.DIP_BAR                          # the brow groove's floor at its end
        cuts = [box(x0, x1, y0, y1, zf, 40),                                           # the housing's pocket, open above
                box(TIP_X0 + 1.5, x0 + 0.1, y0, y0 + 3.3, TROUGH_Z, 40),                # from it back to the channel
                # the wires' channel along the holder's back top edge: from the brow groove's end outward (open above
                # and behind: three wires one over the other), then down behind the holder to the lug's groove
                box(TIP_X0 - 0.1, TIP_X0 + 1.7, END_Y0 - 1.5, 72.6, zport, 40),
                box(END_X0 - 0.1, TIP_X0 + 0.1, 69.6 + NOTCH_DY, 72.9 + NOTCH_DY, lug_top - 1.7, 40),   # the lug's groove
                sock_w,
                cyl((JOINT_X, JOINT_Y, END_Z0 - 1), (0, 0, 1), pin["clear"] / 2, SEAT_Z - END_Z0 + 11.5),
                cyl((JOINT_X, JOINT_Y, END_Z0 - 1), (0, 0, 1), pin["head_d"] / 2 + 0.3, SEAT_Z - END_Z0 + 1)]
        if s < 0:
            cuts.append(cyl((END_X1 - 1.7, CAM_Y, CAM_Z), (1, 0, 0), 4.0, 3.0))                         # the camera's window
            cuts.append(box(house_x0 - 0.1, x0 + 0.1, FLEX_Y[0], FLEX_Y[1], zf + 0.6, 40))            # its flex, out the back
        else:
            cuts.append(cyl((END_X1 - 1.7, CAM_Y, CAM_Z), (1, 0, 0), 1.55, 3.0))                        # the LED's hole
        for c in cuts:
            frame = frame - m(c)
            bb = m(c).bounding_box()
            GAP_BOXES.append((bb.min.X, bb.max.X, bb.min.Y, bb.max.Y, bb.min.Z, min(bb.max.Z, END_Z1)))
    parts["front_frame"] = frame
    # ---- temples into place; the insert's hole and the wires' notches are cut there
    for sd, tl, cv in (("L", temple_l, cover_l), ("R", temple_r, cover_r)):
        t = T_PLACE * tl
        t = t - cyl((JOINT_X, JOINT_Y, -30), (0, 0, 1), pin["clear"] / 2, 60)
        t = t - cyl((JOINT_X, JOINT_Y, zi.min.Z - 1.0), (0, 0, 1), ins["hole"] / 2, 1.0 + INS_UP + ins["length"] + 0.6)   # the insert, from below
        w0 = (lug_top - 1.7 - POD_Z0) / math.cos(math.radians(SLOPE)) - 0.6    # the lug's groove, in the temple's frame
        t = t - T_PLACE * box(-2.5, 9.0, 69.6, 72.9, w0, w0 + 4.2)            # the wires' window (threaded bare end first)
        if sd == "R":                                                              # the flex in, by the outer side
            t = t - T_PLACE * box(-2.5, 9.0, FLEX_Y[0] - NOTCH_DY - 0.4, FLEX_Y[1] - NOTCH_DY + 0.4,
                                  (CAM_CAV[4] + 0.6 - POD_Z0) / math.cos(math.radians(SLOPE)), 40)
        c = T_PLACE * cv
        parts[f"temple_{sd}"] = mirror_y(t) if sd == "R" else t
        parts[f"cover_{sd}"] = mirror_y(c) if sd == "R" else c
    # ---- bought parts
    x0, x1, y0, y1, zf = CAM_CAV
    camx = x1 - 0.2
    bought["camera"] = (box(camx - cad.CAM_D, camx, -CAM_Y - cad.CAM_W / 2, -CAM_Y + cad.CAM_W / 2, CAM_Z - cad.CAM_W / 2,
                            CAM_Z + cad.CAM_W / 2) + cyl((camx, -CAM_Y, CAM_Z), (1, 0, 0), cad.CAM_LENS_R, cad.CAM_LENS_L))
    bought["led"] = cyl((END_X1 - 6.0, CAM_Y, CAM_Z), (1, 0, 0), 1.5, 5.9)
    bought["lens"] = [i for i in cad.links["frame_link"].items if i.name == "lens"][0].solid
    cz0 = WALL + 0.3
    bought["cell"] = T_PLACE * box(-POD_L + WALL + 0.1, -POD_L + WALL + 0.1 + cad.CELL[0], POD_IN + WALL, POD_IN + WALL + cad.CELL[2],
                                   cz0, cz0 + cad.CELL[1])
    sx = -POD_L / 2
    ys = POD_OUT - LIDT - 0.5
    bought["switch"] = T_PLACE * (box(sx - cad.ESP_L / 2, sx + cad.ESP_L / 2, ys - cad.ESP_T, ys, POD_H - WALL - cad.ESP_H, POD_H - WALL)
                                  + box(sx - 1.15, sx + 1.15, ys - cad.ESP_T + 0.4, ys - 0.4, POD_H - WALL, POD_H - WALL + 1.5))
    bought["button"] = mirror_y(T_PLACE * (box(-11.0, -5.0, 71.0, 77.0, POD_H - WALL - 3.5, POD_H - WALL)
                                           + cyl((-8.0, 74.0, POD_H - WALL), (0, 0, 1), 1.7, 1.5)))
    xm = cad.vendor_model(cad.XIAO_STEP, lambda so: not (so.bounding_box().min.X > -2.3 and so.bounding_box().max.Y > 6.0))
    o = (-POD_L + WALL + 0.1 + 12.28, -(POD_IN + WALL + BACK_GAP) + cad.XM_BACK_Y, XIAO_W0 + cad.XIAO_W / 2 - cad.XM_MID_Z)
    bought["xiao_stack"] = PLACE_R * (Location(Plane(origin=o, x_dir=(-1, 0, 0), z_dir=(0, 0, 1))) * xm)
    for s, sd in ((1, "L"), (-1, "R")):
        bought[f"insert_{sd}"] = cyl((JOINT_X, s * JOINT_Y, zi.min.Z + INS_UP), (0, 0, 1), ins["outer"] / 2, ins["length"]) - cyl(
            (JOINT_X, s * JOINT_Y, zi.min.Z - 1), (0, 0, 1), 0.9, 10)
        bought[f"screw_{sd}"] = (cyl((JOINT_X, s * JOINT_Y, SEAT_Z - pin["head_h"]), (0, 0, 1), pin["head_d"] / 2, pin["head_h"])
                                 + cyl((JOINT_X, s * JOINT_Y, SEAT_Z), (0, 0, 1), 1.0, 10.0))
    notes["screw_in_insert_mm"] = round(min(SEAT_Z + 10.0, zi.min.Z + INS_UP + ins["length"]) - zi.min.Z - INS_UP, 2)
    notes["tongue_z_at_joint"] = [round(zi.min.Z, 2), round(zi.max.Z, 2)]
    notes["wall_under_tongue_mm"] = round(zi.min.Z - SEAT_Z, 2)
    return parts, bought, notes


# pairs that touch or share volume on purpose
ALLOWED = {("insert_L", "temple_L"), ("insert_R", "temple_R"), ("insert_L", "screw_L"), ("insert_R", "screw_R"),
           ("screw_L", "temple_L"), ("screw_R", "temple_R"), ("front_frame", "screw_L"), ("front_frame", "screw_R")}


def clashes(parts, bought):
    """Every pair of parts whose bounding boxes meet: the volume they share (mm3), above 0.05."""
    items = {**parts, **bought}
    bb = {k: v.bounding_box() for k, v in items.items()}
    names = sorted(items)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = bb[a], bb[b]
            if (A.min.X > B.max.X or B.min.X > A.max.X or A.min.Y > B.max.Y or B.min.Y > A.max.Y or A.min.Z > B.max.Z
                    or B.min.Z > A.max.Z):
                continue
            v = 0.0                                     # solid by solid: a compound's boolean gave volume outside it
            for sa in items[a].solids():
                for sb in items[b].solids():
                    P, Q = sa.bounding_box(), sb.bounding_box()
                    if (P.min.X > Q.max.X or Q.min.X > P.max.X or P.min.Y > Q.max.Y or Q.min.Y > P.max.Y
                            or P.min.Z > Q.max.Z or Q.min.Z > P.max.Z):
                        continue
                    r = sa & sb                          # None or an empty list when they share nothing
                    for piece in ([] if r is None else r if isinstance(r, (list, tuple)) else [r]):
                        v += piece.volume
            if not v < 0.05:
                out[f"{a} / {b}"] = round(v, 2) if v == v else "failed"
    return {k: v for k, v in out.items() if tuple(k.split(" / ")) not in ALLOWED}


def flex():
    """Estimates: the strip behind the pod as a cantilever of constant section, its tip pushed out to HEAD_AT_TIPS."""
    L = -T_L - POD_L
    d = TIP_PUSH
    I = STRIP_H * STRIP_T ** 3 / 12
    return {"flex_length": round(L, 1), "tip_push": d, "strain_pct": round(100 * 3 * d * STRIP_T / (2 * L ** 2), 2),
            "squeeze_N": round(3 * E_PLA * I * d / L ** 3, 1)}


def tess(solid, tol=0.1):
    return cad.tess(solid, tol, 0.4)


def form(parts):
    t = tess(parts["temple_L"]).sample(150000)
    f = tess(parts["front_frame"]).sample(150000)
    everything = np.vstack([tess(v).sample(30000) for v in parts.values()])

    def inner(x):
        s = t[np.abs(t[:, 0] - x) < 0.8]
        return float(s[:, 1].min())
    tip = t[t[:, 0] < t[:, 0].min() + 1.5]
    return {"joint_x": JOINT_X, "width": round(2 * float(np.abs(everything[:, 1]).max()), 1),
            "inner_at_joint": round(2 * float(f[(f[:, 0] < -36) & (f[:, 1] > 40)][:, 1].min()), 1),
            "inner_mid": round(2 * inner(-100), 1), "inner_tip": round(2 * float(tip[:, 1].min()), 1),
            "length": round(-float(t[:, 0].min()), 1), "tip_bottom_z": round(float(tip[:, 2].min()), 1),
            "toe_out_deg": TOE,
            "head_assumed": {"A": HEAD_A, "B": HEAD_B, "at_eye_corners": HEAD_E, "at_tips": HEAD_AT_TIPS},
            "pod_to_head_min_mm": round(min(inner(x) - head_half(x) for x in range(-52, -86, -2)), 1),
            "end_piece_to_head_mm": round(min(END_Y0 - head_half(TIP_X0), LUG_Y[0] - head_half(END_X0)), 1),
            "end_piece_length_mm": round(END_X1 - END_X0, 1), "rigid_until_x": round(POD_X1 - POD_L * math.cos(math.radians(SLOPE)), 1)}


# how each part lies on the bed: a rotation from the frame, after the temple's tilt is undone
def print_solids(parts):
    inv, inv_r = PLACE_L.inverse(), PLACE_R.inverse()
    # The frame stands on its right corner piece's outer face, the other corner at the top (the user, 2026-11-20:
    # upside down on the bar's top, the supports went into its gaps): the lens's channel, the wires' groove and the
    # sockets are upright or sideways then, and nothing has to be picked out of them
    out = {"front_frame": Rot(90, 0, 0) * parts["front_frame"],
           "temple_L": inv * parts["temple_L"], "temple_R": inv_r * parts["temple_R"],   # on their bottom plane
           "cover_L": Rot(-90, 0, 0) * (inv * parts["cover_L"]),                     # outer face down, lip up
           "cover_R": Rot(90, 0, 0) * (inv_r * parts["cover_R"])}
    return {k: Pos(-v.bounding_box().min.X, -v.bounding_box().min.Y, -v.bounding_box().min.Z) * v for k, v in out.items()}


def write_prints(parts):
    (OUT / "stl").mkdir(parents=True, exist_ok=True)
    (OUT / "step").mkdir(parents=True, exist_ok=True)
    rep = {}
    for k, v in print_solids(parts).items():
        stl = OUT / "stl" / f"{k}.stl"
        export_stl(v, str(stl), tolerance=0.02, angular_tolerance=0.2)
        export_step(v, str(OUT / "step" / f"{k}.step"))
        m = trimesh.load(stl)
        rep[k] = {"closed": bool(m.is_watertight), "bodies": len(v.solids()), "volume_ratio": round(m.volume / v.volume, 4),
                  "size": [round(float(e), 1) for e in m.extents], "grams_solid": round(v.volume * cad.PLA, 1)}
    return rep


def picture(parts, bought):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V = cad.VENDOR / "makerworld" / "fbz-lite"
    ref = []
    if (V / "FBZ_Frame_01.stl").exists():
        old = cad.tess([i for i in cad.links["frame_link"].items if i.name == "front_frame"][0].solid, 0.15, 0.5)
        oz = old.vertices[np.abs(old.vertices[:, 1]) < 5][:, 2].max()
        fr = trimesh.load(V / "FBZ_Frame_01.stl")
        dz = oz - (-fr.vertices[np.abs(fr.vertices[:, 2]) < 5][:, 1]).max()
        for n in ("FBZ_Frame_01", "FBZ_Left_01", "FBZ_Right_01", "FBZ_Nose_01"):
            m = trimesh.load(V / f"{n}.stl")
            v = m.vertices
            ref.append(trimesh.Trimesh(np.c_[-(v[:, 0] + 2.0), v[:, 2], -v[:, 1] + dz], m.faces, process=False))
    new = [tess(v, 0.15) for v in parts.values()]
    extra = [tess(v, 0.2) for k, v in bought.items() if k != "lens"]
    fig, ax = plt.subplots(1, 3, figsize=(27, 10))
    for a, (i, j, ttl) in zip(ax, ((1, 0, "from above (forward is up)"), (0, 2, "from the left side (forward is right)"),
                                   (1, 2, "from the front"))):
        for m in ref:
            a.triplot(m.vertices[:, i], m.vertices[:, j], m.faces, color="#1f77b4", lw=0.15, alpha=0.45)
        for m in new:
            a.triplot(m.vertices[:, i], m.vertices[:, j], m.faces, color="#d6452b", lw=0.15, alpha=0.55)
        for m in extra:
            a.triplot(m.vertices[:, i], m.vertices[:, j], m.faces, color="#2e8b57", lw=0.2, alpha=0.7)
        a.set_aspect("equal")
        a.grid(alpha=0.3)
        a.set_title(f"Agent Eyes v2 (red; bought parts green) on the FBZ Lite reference (blue), {ttl}")
    hx = np.linspace(HEAD_PROFILE_X[0], HEAD_PROFILE_X[-1], 60)                  # the assumed head's sides
    hy = np.array([head_half(x) for x in hx])
    for sgn in (1, -1):
        ax[0].plot(sgn * hy, hx, "k--", lw=1.2)
    ax[0].text(0, -100, f"assumed head\nA {HEAD_A:.0f}, B {HEAD_B:.0f} mm", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "compare.png", dpi=75)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts, bought, notes = build()
    report = {"form": {"reference": REF, "v2": form(parts)}, "flex_estimates": flex(), "notes": notes,
              "clashes_mm3": clashes(parts, bought), "print_files": write_prints(parts)}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    picture(parts, bought)
    print(json.dumps(report, indent=1))


def write_studio():
    """Robot Studio's files for this layout (robot.toml points at them): out/v2/mjcf (one body: the joints are fixed),
    out/v2/studio/parts.json + parts.bin in tools/export_parts.py's format, out/v2/tree.json."""
    parts, bought, _ = build()
    for d in ("mjcf", "mesh", "studio"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    colour = {"front_frame": cad.COL["frame"], "temple_L": cad.COL["frame"], "temple_R": cad.COL["frame"],
              "cover_L": cad.COL["accent"], "cover_R": cad.COL["accent"], "lens": cad.COL["lens"], "xiao_stack": cad.COL["pcb"],
              "camera": cad.COL["camera"], "led": cad.COL["red"], "cell": (0.75, 0.75, 0.78, 1), "switch": cad.COL["black"],
              "button": cad.COL["black"]}
    Z = 250.0                                             # the body's height in the MJCF, mm
    entries, chunks, off, geoms, assets, mass = [], [], 0, [], [], 0.0
    for name, solid in {**parts, **bought}.items():
        m = tess(solid, 0.05)
        key = f"frame_link/{name}"
        stl = f"frame_link__{name}.stl"
        m.export(OUT / "mesh" / stl)
        assets.append(f'    <mesh name="frame_link__{name}" file="../mesh/{stl}" scale="0.001 0.001 0.001"/>')
        c = colour.get(name, (0.8, 0.65, 0.2, 1))
        geoms.append(f'      <geom type="mesh" mesh="frame_link__{name}" class="visual" rgba="{c[0]} {c[1]} {c[2]} {c[3] if len(c) > 3 else 1}"/>')
        V = np.asarray(m.vertices, float) + [0, 0, Z]
        F = np.asarray(m.faces, np.uint32)
        kind = ("printed" if name in parts else "insert" if name.startswith("insert") else "screw" if name.startswith("screw")
                else "component")
        e = {"name": key, "kind": kind, "category": "printed" if name in parts else name, "body": "frame_link",
             "color": [round(float(x), 4) for x in c[:3]], "center": [round(float(x), 4) for x in V.mean(0)], "host": None,
             "dir": [0.0, 0.0, 1.0] if kind in ("insert", "screw") else None,
             "length": round(float(np.ptp(V[:, 2])), 3) if kind in ("insert", "screw") else None,
             "offset": off, "nvert": len(V), "nface": len(F)}
        chunks += [V.astype(np.float32).tobytes(), F.tobytes()]
        off += len(V) * 12 + len(F) * 12
        entries.append(e)
        if name in parts:
            mass += solid.volume * cad.PLA
    (OUT / "studio" / "parts.bin").write_bytes(b"".join(chunks))
    (OUT / "studio" / "parts.json").write_text(json.dumps({"parts": entries, "bytes": off}))
    (OUT / "studio" / "cad_export.json").write_text(json.dumps(
        {"source": str(HERE.parent), "units": "mm", "links": {"frame_link": {"group": "frame_link", "parts": [e["name"] for e in entries]}}}, indent=1))
    (OUT / "tree.json").write_text(json.dumps({"home": {}, "links": ["frame_link"]}))
    xml = ['<mujoco model="agent_eyes_v2">',
           "  <!-- Generated by cad/agent_eyes_v2.py: one body on a free root (the temples' joints are fixed). Not trained. -->",
           '  <compiler angle="radian" meshdir="."/>', '  <option timestep="0.002" gravity="0 0 -9.81"/>',
           '  <default><default class="visual"><geom contype="0" conaffinity="0" group="1" density="0"/></default></default>',
           "  <asset>", *assets, "  </asset>", "  <worldbody>", '    <light pos="0 0 1.5" dir="0 0 -1"/>',
           f'    <body name="frame_link" pos="0 0 {Z / 1000}">', '      <freejoint name="root"/>',
           f'      <inertial pos="-0.04 0 0" mass="{(mass + 30) / 1000:.5f}" diaginertia="1.5e-4 2e-5 1.5e-4"/>', *geoms,
           "    </body>", "  </worldbody>", "</mujoco>"]
    (OUT / "mjcf" / "agent_eyes_v2.xml").write_text("\n".join(xml) + "\n")
    import mujoco
    mm = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "agent_eyes_v2.xml"))
    print(f"studio: {len(entries)} parts, {off / 1e6:.1f} MB; MJCF loads: {mm.nbody - 1} body, {mm.ngeom} geoms")


if __name__ == "__main__":
    if "--studio-only" not in sys.argv:
        main()
    write_studio()
