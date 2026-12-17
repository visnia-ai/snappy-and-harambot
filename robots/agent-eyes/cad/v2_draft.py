"""Agent Eyes, second form factor: a DRAFT for review (2026-11-19), geometry only, not yet the design.

The user, 2026-11-19: the printed frame does not fit a head. Its hinges sit 57 mm behind the lens, behind rigid
electronics blocks; its temples are straight and stiff and never close in on the head. The FBZ Lite reference frame
(vendor/makerworld/fbz-lite) was used for the lens's seat only. This draft takes the reference's form factor:

- the end pieces and the temples' joints 40 mm behind the lens, as the reference's hinges; both joints FIXED for the
  prototype (the user): a tenon on each temple in a socket in the end piece, held by the M2 x 10 screw and the insert;
- the temples on the reference's line (its inner face, its inward curve to the ears, its drop), never further in than
  the reference between the joint and the ears;
- the electronics on the temples, just behind the joints: the XIAO stack on the right, the cell on the left, each in a
  pod whose inner face is the reference temple's inner face; only the camera stays on the frame, over the lens's
  right tip, its flex running back to the XIAO (a fixed joint: nothing folds).

    cd robots/agent-eyes && ../../.venv/bin/python cad/v2_draft.py
        -> out/v2_draft/compare.png (against the reference and the printed version), form.json (the numbers)

It imports agent_eyes.py for the lens, the brow bar, the bridge and the tip slots, which stay as they are.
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
from build123d import Axis, Location, Plane, Polygon, Pos, extrude, fillet  # noqa: E402

OUT = cad.OUT / "v2_draft"

# The reference temple (FBZ_Right_01.stl, the wearer's left), in our frame, its brow's top level with ours (measured
# 2026-11-19 on 1.2 mm slices): x, inner |y|, outer |y|, bottom z, top z
REF_TEMPLE = [(-60, 68.4, 73.1, -15.5, -5.0), (-68, 68.3, 72.6, -16.3, -7.1), (-76, 67.9, 71.9, -17.3, -9.3),
              (-84, 67.3, 71.1, -19.3, -11.5), (-92, 66.4, 70.1, -21.5, -13.7), (-100, 65.4, 68.8, -23.8, -15.9),
              (-108, 64.1, 67.3, -26.0, -18.3), (-116, 62.5, 65.6, -28.4, -20.6), (-124, 60.7, 63.7, -30.7, -22.9),
              (-132, 58.7, 61.4, -33.1, -25.3), (-140, 56.4, 59.0, -35.5, -27.7), (-148, 53.8, 56.3, -37.9, -30.2),
              (-156, 51.0, 53.3, -40.4, -32.7), (-164, 48.8, 50.5, -42.3, -34.8)]
REF = {"hinge_x": -40.0, "width": 146.7, "inner_at_hinge": 130.4, "inner_mid": 2 * 65.4, "inner_tip": 97.6,
       "length": 164.0, "drop": 28.0}

# end pieces: where the reference's are (its frame reaches 47 mm behind the lens's front, 64-73 mm out)
END_X0, END_X1 = -47.0, cad.BLK_X1          # back and front faces
END_Y0, END_Y1 = cad.BLK_Y0, 73.4           # |y| inner and outer faces
END_Z0 = cad.TIP_Z0
END_Z1 = cad.BROW_Z1 - cad.DIP_BAR          # the bar's top where it meets them (11.4)
JOINT_X = -43.0                             # the screw's axis: the joint, 43 mm behind the lens's front
JOINT_Y = 70.0
SOCKET = (END_X0 - 0.01, -38.5, 67.4, 72.6, -13.0, -3.0)   # x0, x1, |y|0, |y|1, z0, z1: the temple's tenon sits in it
FIT = 0.15
# camera: over the lens's right tip (whose top edge is at z 2 there), in the end piece, looking forward
CAM_Y, CAM_Z = 70.2, 7.7
CAM_TOP = CAM_Z + cad.CAM_W / 2 + 0.2 + 1.2                 # the right end piece's top (13.4: 2 mm over the bar's)
CAM_OUT = CAM_Y + cad.CAM_W / 2 + 0.2 + 1.2                 # and its outer face over the camera (75.9)
# pods on the temples: the inner face is the reference temple's (never nearer the head)
POD_IN = 68.3
POD_X1 = -50.0                              # front faces, 3 mm behind the end pieces
WALL, LIDT = 1.0, 1.0
BACK_GAP = 1.5                              # behind the XIAO: its battery pads' wires (the divider moves beside it)
XIAO_L, XIAO_H, XIAO_T = 21.0, 17.8, cad.STACK_T
# one pod shape for both sides (the user, 2026-11-19: symmetry): as long and tall as the cell needs, as thick as the XIAO
POD = dict(x0=POD_X1 - cad.CELL[0] - 2 * WALL - 0.6, x1=POD_X1, y1=POD_IN + WALL + BACK_GAP + XIAO_T + 0.6 + LIDT,
           zc=-11.5, h=cad.CELL[1] + 2 * WALL + 0.6)
POD_R = POD_L = POD
# Flex (estimates, a cantilever from the pod's back to the tip): the pods make the first 40 mm rigid, so the strip that
# bends is 74 mm, not the reference's 125. To keep the PLA's strain and the squeeze near the reference's (0.7 %,
# 2.7 N a side for a 20 mm push), the tips rest further apart (TIP_FREE, the reference: 97.6) and the strip is thinner
TIP_FREE = 120.0                            # inside width at the tips, at rest
TEMPLE_T = 2.8                              # the bending strip's thickness (the reference: 3-4.5 mm)
TEMPLE_T_MIN = TEMPLE_T
HEAD_AT_TIPS = 140.0                        # where the tips rest, behind the ears (estimate until the user measures)
E_PLA = 2750.0


def temple_blank():
    """The left temple (y > 0) without its pod: the reference's line from the joint to the tip, as the intersection of
    its plan outline and its side outline; a tenon in front."""
    xp, xt = POD["x0"], REF_TEMPLE[-1][0]            # opened about the pod's back until the tips rest TIP_FREE apart
    open_ = lambda x: 0.0 if x > xp else (xp - x) / (xp - xt) * (TIP_FREE / 2 - REF_TEMPLE[-1][1])   # noqa: E731
    rows = [(END_X0 + 0.01, 68.4, 73.1, -14.0, -3.0), (-52, 68.4, 73.1, -14.6, -3.8)] + REF_TEMPLE
    rows = [(x, yi + open_(x), yo + open_(x), zb, zt) for x, yi, yo, zb, zt in rows]
    plan = ([(x, yi + (TEMPLE_T if x < xp else max(TEMPLE_T, yo - yi))) for x, yi, yo, _, _ in rows]
            + [(x, yi) for x, yi, _, _, _ in reversed(rows)])
    side = [(x, zt) for x, _, _, _, zt in rows] + [(x, zb) for x, _, _, zb, _ in reversed(rows)]
    p = extrude(Plane.XY.offset(-60) * Polygon(*plan), amount=90, dir=(0, 0, 1))
    s = extrude(Plane(origin=(0, 40, 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * Polygon(*[(x, -z) for x, z in side]),
                amount=50, dir=(0, 1, 0))
    body = p & s
    x0, x1, y0, y1, z0, z1 = SOCKET
    tenon = box(x0 + FIT, x1 - FIT, y0 + FIT, y1 - FIT, z0 + FIT, z1 - FIT) + box(END_X0 - 0.5, END_X0 + 2, y0 + FIT,
                                                                                    y1 - FIT, z0 + FIT, z1 - FIT)
    return body + tenon


def pod(spec):
    """A pod on the left temple's outer side: a box from the reference temple's inner face outward, open on the outer
    side (its cover closes it). Returns (shell, cover, the cavity's box)."""
    z0, z1 = spec["zc"] - spec["h"] / 2, spec["zc"] + spec["h"] / 2
    outer = box(spec["x0"], spec["x1"], POD_IN, spec["y1"] - LIDT, z0, z1)
    outer = fillet(outer.edges().filter_by(Axis.Y), 2.5)
    cav = (spec["x0"] + WALL, spec["x1"] - WALL, POD_IN + WALL, spec["y1"], z0 + WALL, z1 - WALL)
    shell = outer - box(*cav)
    cover = box(spec["x0"], spec["x1"], spec["y1"] - LIDT, spec["y1"], z0, z1)
    cover = fillet(cover.edges().filter_by(Axis.Y), 2.5)
    return shell, cover, cav


def build():
    parts, bought = {}, {}
    # ---- frame: the bar, the bridge and the tip slots as they are; new end pieces
    old = [i for i in cad.links["frame_link"].items if i.name == "front_frame"][0].solid
    keep = box(-40, 5, -(END_Y0 + 1.0), END_Y0 + 1.0, -60, 40)             # the bar and the bridge, between the blocks
    bar = old & keep
    # only the bar and the bridge of it: cut away what the old blocks' legs left inside that box
    bar = bar - box(-60, END_X1 + 0.01, END_Y0 - 0.01, 90, -60, 40) - box(-60, END_X1 + 0.01, -90, -END_Y0 + 0.01, -60, 40)
    frame = bar
    for s in (1, -1):
        top = CAM_TOP                                                        # both alike: the camera right, the LED left
        end = box(END_X0, END_X1, END_Y0, END_Y1, END_Z0, top)
        end = end + box(-34.0, END_X1, END_Y0, CAM_OUT, 2.6, top)            # the housing over the lens's tip
        end = fillet(end.edges().filter_by(Axis.Z), 0.9)
        frame = frame + (mirror_y(end) if s < 0 else end)
    # the lens's tip slots again, through the new end pieces (the lens's sheet, swept down)
    y_tip = cad.LENS_Y + cad.SLOT + 0.05
    a = math.radians(cad.TIP_DEG + 0.5)
    ends = extrude(Plane.XY.offset(-41) * Polygon((-cad.R_LENS, 0.0), (-cad.R_LENS + 200 * math.cos(a), 200 * math.sin(a)),
                                                  (-cad.R_LENS + 200 * math.cos(a), -200 * math.sin(a))), amount=82,
                   dir=(0, 0, 1))
    frame = frame - (cad.lens_slot_tool(y_tip, -40, 40) & cad.slot_roof() & ends)
    for s in (1, -1):
        x0, x1, y0, y1, z0, z1 = SOCKET
        frame = frame - box(x0, x1, min(s * y0, s * y1), max(s * y0, s * y1), z0, z1)                 # the tenon's socket
        frame = frame - cyl((JOINT_X, s * JOINT_Y, END_Z0 - 1), (0, 0, 1), 1.2, 40)                 # the screw
    cam_cav = box(END_X1 - 1.2 - 5.4, END_X1 - 1.2,
                  -CAM_Y - cad.CAM_W / 2 - 0.2, -CAM_Y + cad.CAM_W / 2 + 0.2, CAM_Z - cad.CAM_W / 2 - 0.2, 40)
    frame = frame - cam_cav - cyl((END_X1 - 1.7, -CAM_Y, CAM_Z), (1, 0, 0), 4.0, 3.0)
    frame = frame - box(END_X0 - 1, END_X1 - 6.0, -CAM_OUT + 1.2, -CAM_OUT + 2.4, CAM_Z - 4.0, 40)   # the flex's channel
    frame = frame - cyl((END_X1 - 9.0, CAM_Y, CAM_Z), (1, 0, 0), 1.55, 10.0)                        # the LED's hole, left
    parts["front_frame"] = frame
    bought["led"] = cyl((END_X1 - 6.5, CAM_Y, CAM_Z), (1, 0, 0), 1.5, 5.5)
    camx = END_X1 - 1.2 - 0.2
    bought["camera"] = (box(camx - cad.CAM_D, camx, -CAM_Y - cad.CAM_W / 2, -CAM_Y + cad.CAM_W / 2, CAM_Z - cad.CAM_W / 2,
                            CAM_Z + cad.CAM_W / 2) + cyl((camx, -CAM_Y, CAM_Z), (1, 0, 0), cad.CAM_LENS_R, cad.CAM_LENS_L))
    bought["lens"] = [i for i in cad.links["frame_link"].items if i.name == "lens"][0].solid
    # ---- temples with their pods
    blank = temple_blank()
    shell_l, cover_l, cav_l = pod(POD_L)
    shell_r, cover_r, cav_r = pod(POD_R)
    parts["temple_L"] = blank + shell_l - box(*cav_l)
    parts["cover_L"] = cover_l
    parts["temple_R"] = mirror_y(blank + shell_r - box(*cav_r))
    parts["cover_R"] = mirror_y(cover_r)
    # ---- bought parts in the pods
    zc = POD_L["zc"]
    bought["cell"] = box(cav_l[0] + 0.3, cav_l[0] + 0.3 + cad.CELL[0], cav_l[2], cav_l[2] + cad.CELL[2], zc - cad.CELL[1] / 2,
                         zc + cad.CELL[1] / 2)
    ant = box(POD["x0"] + 1.5, POD["x0"] + 16.0, -(POD["y1"] - LIDT - 0.4), -(POD["y1"] - LIDT - 0.1), zc - 10.0, zc + 10.0)
    bought["antenna (if 14.5 x 20 mm fits: measure it)"] = ant
    xm = cad.vendor_model(cad.XIAO_STEP, lambda so: not (so.bounding_box().min.X > -2.3 and so.bounding_box().max.Y > 6.0))
    o = (POD_X1 - WALL - 0.5 + cad.XM_TOP_X, -(POD_IN + WALL + BACK_GAP) + cad.XM_BACK_Y, POD_R["zc"] - cad.XM_MID_Z)
    bought["xiao_stack"] = Location(Plane(origin=o, x_dir=(-1, 0, 0), z_dir=(0, 0, 1))) * xm
    return parts, bought


def tess(solid, tol=0.12):
    return cad.tess(solid, tol, 0.5)


def reference():
    V = cad.VENDOR / "makerworld" / "fbz-lite"
    out = []
    old = cad.tess([i for i in cad.links["frame_link"].items if i.name == "front_frame"][0].solid, 0.15, 0.5)
    oz = old.vertices[np.abs(old.vertices[:, 1]) < 5][:, 2].max()
    fr = trimesh.load(V / "FBZ_Frame_01.stl")
    dz = oz - (-fr.vertices[np.abs(fr.vertices[:, 2]) < 5][:, 1]).max()
    for n in ("FBZ_Frame_01", "FBZ_Left_01", "FBZ_Right_01", "FBZ_Nose_01"):
        m = trimesh.load(V / f"{n}.stl")
        v = m.vertices
        out.append(trimesh.Trimesh(np.c_[-(v[:, 0] + 2.0), v[:, 2], -v[:, 1] + dz], m.faces, process=False))
    return out


def form(parts):
    """The form-factor numbers of this draft, as the reference's were measured."""
    t = tess(parts["temple_L"]).sample(120000)
    f = tess(parts["front_frame"]).sample(120000)
    allp = np.vstack([t, f] + [tess(parts[k]).sample(20000) for k in ("cover_L", "cover_R", "temple_R")])

    def inner(x):
        s = t[np.abs(t[:, 0] - x) < 0.8]
        return float(s[:, 1].min()) if len(s) else float("nan")
    tip = t[t[:, 0] < t[:, 0].min() + 2.0]
    front = t[np.abs(t[:, 0] + 50) < 2.0]
    return {"hinge_x": JOINT_X, "width": round(2 * float(np.abs(allp[:, 1]).max()), 1),
            "inner_at_hinge": round(2 * float(f[(f[:, 0] < -36) & (f[:, 1] > 40)][:, 1].min()), 1),
            "inner_mid": round(2 * inner(-100), 1), "inner_tip": round(2 * float(tip[:, 1].min()), 1),
            "length": round(-float(t[:, 0].min()), 1),
            "drop": round(float(front[:, 2].mean() - tip[:, 2].mean()), 1), **flex()}


def flex():
    """Estimates: the strip behind the pod as a cantilever of constant section, its tip pushed out to HEAD_AT_TIPS."""
    L = POD["x0"] - REF_TEMPLE[-1][0]
    d = (HEAD_AT_TIPS - TIP_FREE) / 2
    h = 8.5                                             # the strip's height (the reference's: 8-10 mm)
    I = h * TEMPLE_T ** 3 / 12
    return {"flex_length": round(L, 1), "tip_push": d, "strain_pct": round(100 * 3 * d * TEMPLE_T / (2 * L ** 2), 2),
            "squeeze_N": round(3 * E_PLA * I * d / L ** 3, 1)}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    parts, bought = build()
    new = {k: tess(v) for k, v in parts.items()}
    extra = {k: tess(v, 0.2) for k, v in bought.items() if k != "lens"}
    ref = reference()
    Tw = cad.world_transforms(cad.HOME)
    old = []
    for ln in cad.order:
        for it in cad.links[ln].items:
            if it.printable:
                m = cad.tess(it.solid, 0.15, 0.5).copy()
                m.apply_transform(Tw[ln])
                old.append(m)
    fm = form(parts)
    (OUT / "form.json").write_text(json.dumps({"reference": REF, "draft": fm}, indent=1))
    fig, ax = plt.subplots(2, 2, figsize=(18, 17))
    for row, (others, label, colour) in enumerate(((ref, "FBZ Lite reference", "#1f77b4"), (old, "printed version", "#999999"))):
        for a, (i, j, ttl) in zip(ax[row], ((1, 0, "from above (forward is up)"), (0, 2, "from the left side (forward is right)"))):
            for m in others:
                a.triplot(m.vertices[:, i], m.vertices[:, j], m.faces, color=colour, lw=0.15, alpha=0.5)
            for m in new.values():
                a.triplot(m.vertices[:, i], m.vertices[:, j], m.faces, color="#d6452b", lw=0.15, alpha=0.55)
            for k, m in extra.items():
                a.triplot(m.vertices[:, i], m.vertices[:, j], m.faces, color="#2e8b57", lw=0.2, alpha=0.7)
            a.set_aspect("equal")
            a.grid(alpha=0.3)
            a.set_title(f"Draft (red, bought parts green) against the {label}: {ttl}")
            if i == 1:
                t = np.linspace(0, 2 * np.pi, 200)
                a.plot(76 * np.cos(t), -105 + 98 * np.sin(t), "k--", lw=1)
    fig.tight_layout()
    fig.savefig(OUT / "compare.png", dpi=80)
    for k in ("hinge_x", "width", "inner_at_hinge", "inner_mid", "inner_tip", "length", "drop"):
        print(f"{k:16s} reference {REF[k]:7.1f}   draft {fm[k]:7.1f}")
    print({k: fm[k] for k in ("flex_length", "tip_push", "strain_pct", "squeeze_N")})
    for k, v in parts.items():
        print(f"{k:12s} {v.volume * cad.PLA:5.1f} g solid")


if __name__ == "__main__":
    main()
