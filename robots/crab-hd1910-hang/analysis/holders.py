"""Lighter ways to hold a servo pair (thigh, forearm) and the claw servo, drawn beside draft 1's full shell.

    .venv/bin/python robots/crab-hd1910-hang/analysis/holders.py      -> out/pictures/holders_*.png, out/holders.json

A: draft 1's shell: a band round the narrow sides, side plates on both case faces, cable bays top and bottom.
B: two flat plates, one on each case face, with a window between the horns; the cases bare (Microduck's rigidity
   plate on both sides). The plates only meet through the two cases, screwed to their corner holes.
C: B plus a thin rounded cover over the top: it hides the top plugs and the cable coming in, and carries the look;
   the underside stays open (the jumper between the two bottom sockets is clipped to the plates).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["CRAB_GEOMETRY_ONLY"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cad"))
import crab_hd1910 as m  # noqa: E402
from crab_hd1910 import (BAND, CASE_X, DR, G, HW_, PLA, S_FAR, S_HW, S_NEAR, SHELL_X, SIDE, THIN, box, cyl_x,  # noqa: E402
                         yz_plate)

L = m.P["THIGH_L"]
OUT = m.OUT / "pictures"


def face_plates(L, window=True):
    """Two 2 mm plates on the cases' large faces (round the horns and the discs), each screwed into two corner holes
    of each case (diagonal); a rounded window between the horns."""
    y0, y1, zh, r = -S_NEAR - 1.0, L + S_NEAR + 1.0, S_HW + 1.0, 4.0
    out = None
    for xr in ((CASE_X[1], CASE_X[1] + SIDE), (CASE_X[0] - SIDE, CASE_X[0])):
        p = yz_plate(xr, [(y0 + r, zh - r, r), (y1 - r, zh - r, r), (y0 + r, -zh + r, r), (y1 - r, -zh + r, r)])
        for yc in (0.0, L):
            p = p - cyl_x(xr[0] - 1, xr[1] + 1, yc, 0, DR + 0.6)
        if window:
            p = p - yz_plate((xr[0] - 1, xr[1] + 1), [(S_NEAR + 7.0, 0, 4.5), (L - S_NEAR - 7.0, 0, 4.5)])
        for (hy, hz) in ((-7.5, 8.0), (22.5, -8.0), (L + 7.5, -8.0), (L - 22.5, 8.0)):
            p = p - cyl_x(xr[0] - 1, xr[1] + 1, hy, hz, 1.1)
        out = p if out is None else out + p
    return out


def top_cover(L):
    """A 1.6 mm rounded cover over the cases' top face and both ends, down to the axes' height, over the top plugs."""
    y0, y1 = -S_NEAR - G, L + S_NEAR + G
    t, r_out = 1.6, 6.0
    sx0, sx1 = (S_FAR - 4.5) - 6.0, L - (S_FAR - 4.5) + 6.0
    circ = [(y0 - t + r_out, HW_ - r_out, r_out), (y1 + t - r_out, HW_ - r_out, r_out), (y0 - t + 1, -1.0, 1.0), (y1 + t - 1, -1.0, 1.0),
            (sx0 + 5, HW_ + m.P["BAY"] - 5, 5), (sx1 - 5, HW_ + m.P["BAY"] - 5, 5)]
    outer = yz_plate((CASE_X[0] - SIDE, CASE_X[1] + SIDE), circ)
    cavity = (box(CASE_X[0] - SIDE - 1, CASE_X[1] + SIDE + 1, y0, y1, -S_HW - 5, S_HW + G + BAND - t)
              + box(CASE_X[0] - SIDE - 1, CASE_X[1] + SIDE + 1, sx0 + t, sx1 - t, 0, HW_ + m.P["BAY"] - t))
    return (outer - cavity) & box(-100, 100, -100, 200, 0.0, 100)


def palm_plates():
    """The claw servo held by two face plates instead of draft 1's band; the wrist yoke, bar, neck and jaw as before."""
    JY = m.P["J4_Y"]
    y0, y1, zh, r = JY - S_NEAR - 1.0, JY + S_FAR + 1.0, S_HW + 1.0, 4.0
    out = None
    for xr in ((CASE_X[1], CASE_X[1] + SIDE), (CASE_X[0] - SIDE, CASE_X[0])):
        p = yz_plate(xr, [(y0 + r, zh - r, r), (y1 - r, zh - r, r), (y0 + r, -zh + r, r), (y1 - r, -zh + r, r)])
        p = p - cyl_x(xr[0] - 1, xr[1] + 1, JY, 0, DR + 0.6)
        p = p - yz_plate((xr[0] - 1, xr[1] + 1), [(JY + S_NEAR + 2.0, 0, 4.0), (JY + S_FAR - 6.0, 0, 4.0)])
        out = p if out is None else out + p
    return out


def mass(solid):
    return solid.volume * PLA * THIN


def main():
    from build123d import Color
    from checks.pictures import _scene, render
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thigh = m.links["LM_thigh_link"]
    servos = [it for it in thigh.items if it.bom == "servo" or it.name.startswith("plug_")]
    shell_a = [it for it in thigh.items if it.name == "thigh_shell"][0].solid
    variants = {"A: draft 1's full shell": [shell_a], "B: two face plates (Microduck's rigidity plate, both sides)": [face_plates(L)],
                "C: two face plates + a top cover over the plugs": [face_plates(L), top_cover(L)]}
    masses = {k: round(sum(mass(s) for s in v), 1) for k, v in variants.items()}
    views = {"outside (horn side)": (0, -8), "from above": (0, -89.9), "underneath": (0, 89.9), "front, above": (300, -30)}
    rows = []
    for k, solids in variants.items():
        its = [(f"s{i}", m.item_mesh("LM_thigh_link", it), tuple(it.color), None) for i, it in enumerate(servos)]
        for j, s in enumerate(solids):
            from crab_hd1910 import tess
            import trimesh
            vs, tr = tess(s, 0.1, 0.4)
            its.append((f"p{j}", trimesh.Trimesh(np.array(vs), np.array(tr), process=False),
                        (0.93, 0.92, 0.89, 1) if j == 0 else (0.86, 0.36, 0.26, 1), None))
        rows.append((k, render(_scene(its), views=views, size=(560, 440), distance=0.15, lookat=(-0.0145, 0.025, 0.0))))
    fig, axs = plt.subplots(len(rows), len(views), figsize=(4.6 * len(views), 4.0 * len(rows)))
    for r, (k, imgs) in enumerate(rows):
        for c, (vk, im) in enumerate(imgs.items()):
            ax = axs[r, c]
            ax.imshow(im); ax.axis("off")
            ax.set_title(f"{k}, {masses[k]} g" if c == 0 else vk, fontsize=11, loc="left" if c == 0 else "center")
    fig.suptitle("Holding the thigh's two servos (the forearm is the same part): printed mass per pair, PLA", fontsize=13)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "holders_thigh.png", dpi=72)
    plt.close(fig)

    # the whole robot standing, with each holder on the four thighs and the two forearms
    import trimesh
    from crab_hd1910 import tess
    home = json.loads((m.ROOT / "analysis" / "home.json").read_text())
    q = dict(home["legs"])
    for pre, sgn in (("LF", 1), ("RF", -1)):
        for j, v in home["arm_pose"]["arm"].items():
            ln = [n for n in m.order if m.links[n].joint == pre + j[2:]][0]
            q[pre + j[2:]] = (1 if sgn > 0 or abs(m.links[ln].axis[1]) == 1.0 else -1) * v
    Tw = m.world_transforms(q)
    holder_mesh = {}
    for k, solids in variants.items():
        ms = []
        for j, s_ in enumerate(solids):
            vs, tr = tess(s_, 0.1, 0.4)
            ms.append((trimesh.Trimesh(np.array(vs), np.array(tr), process=False), (0.93, 0.92, 0.89, 1) if j == 0 else (0.86, 0.36, 0.26, 1)))
        holder_mesh[k] = ms
    shots = {}
    for k in variants:
        its = []
        for n in m.order:
            for it in m.links[n].items:
                if it.name in m.LUMPS or it.name in ("thigh_shell", "forearm_shell"):
                    continue
                if n == "base_link" and it.name.startswith(("cable_", "hub_", "servo_")) and False:
                    continue
                its.append((f"{n}/{it.name}", m.item_mesh(n, it), tuple(it.color), n))
            if n.endswith(("thigh_link", "forearm_link")):
                for j, (mm, col) in enumerate(holder_mesh[k]):
                    mm2 = mm.copy()
                    if n[0] == "R":
                        mm2.vertices[:, 1] *= -1
                        mm2.invert()
                    its.append((f"{n}/h{j}", mm2, col, n))
        shots[k] = render(_scene(its, Tw), views={"front-left, above": (215, -24), "from the side": (270, -6)}, size=(760, 560), distance=0.40)
    fig, axs = plt.subplots(2, 3, figsize=(21, 10.5))
    for c, (k, imgs) in enumerate(shots.items()):
        for r, (vk, im) in enumerate(imgs.items()):
            axs[r, c].imshow(im); axs[r, c].axis("off")
            axs[r, c].set_title(f"{k}: {masses[k]} g a pair" if r == 0 else vk, fontsize=12)
    fig.suptitle("The robot with each holder on its four thighs and two forearms (everything else as draft 1)", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "holders_robot.png", dpi=66)
    plt.close(fig)

    palm_a = [it for it in m.links["LF_palm_link"].items if it.name == "palm_shell"][0].solid
    band = palm_a & box(-100, 100, m.P["J4_Y"] - S_NEAR - G - BAND - 0.01, m.P["J4_Y"] + S_FAR + G + BAND + 0.01, -HW_ - 0.01, HW_ + 0.01)
    summary = {"pair_g": masses, "palm_band_g": round(mass(band), 1), "palm_plates_g": round(mass(palm_plates()), 1),
               "pairs_on_the_robot": 6}
    (m.OUT / "holders.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
