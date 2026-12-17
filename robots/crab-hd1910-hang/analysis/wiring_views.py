"""Pictures of the wiring as built, for one holder style (CRAB_HOLDER=A..F): each close-up twice, side by side.

    CRAB_HOLDER=D .venv/bin/python robots/crab-hd1910-hang/analysis/wiring_views.py      -> out/pictures/holder_D_wiring.png
    (--leg: one leg from four sides; --arm: the shoulder from four sides)

- as built: every part opaque, the cables black as Feetech's are, so what shows is what would show;
- x-ray: the limb's printed holders and servo cases see-through and the cables amber, so where each cable runs, and
  whether a cover or lip hides it, can be read.
The rest of the robot is faded in both, the body's shell see-through, so a limb's cables can be followed from the body.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
PICS = HERE / "out" / "pictures"
VIEWS = {                                  # (limb, (azimuth, elevation), distance): every view shows the whole robot
    "middle leg, front-left above": ("LM", (215, -30), 0.15),
    "middle leg, from below": ("LM", (215, 35), 0.15),
    "arm, from above": ("LF", (240, -50), 0.22),
    "arm, from below": ("LF", (240, 35), 0.22),
}
LEG_VIEWS = {                              # --leg: one leg from four sides
    "middle leg, from outside, above": ("LM", (270, -25), 0.15),
    "middle leg, from outside, below": ("LM", (270, 30), 0.15),
    "middle leg, from the front": ("LM", (180, -10), 0.15),
    "middle leg, from behind": ("LM", (0, -10), 0.15),
}
ARM_VIEWS = {                              # --arm: the shoulder and the roll joint from four sides
    "shoulder, from below inside": ("LF0", (300, 35), 0.13),
    "shoulder, from the front": ("LF0", (180, 5), 0.13),
    "shoulder, from outside below": ("LF0", (90, 30), 0.13),
    "shoulder, from behind": ("LF0", (20, -5), 0.13),
}
AMBER, BLACK = (0.95, 0.62, 0.10, 1), (0.08, 0.08, 0.08, 1)
NAMES = {"A": "Holder A: full shell", "B": "Holder B: two plates, servos bare",
         "E": "Holder E: a sleeve all round (plates + covers top and bottom) and a hood over the joint's loop",
         "F": "Holder F: a plate on the horn side, one rear shell over the plugs and cables; each joint crossed round its boss",
         "C": "Holder C: two plates + a cover over the top", "D": "Holder D: plates with lips (an open cable channel)"}


def main(views=None, tag=""):
    global VIEWS
    VIEWS = views or VIEWS
    sys.path.insert(0, str(HERE / "cad"))
    import crab_hd1910 as m
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from checks.pictures import _scene, render
    Tw = m.world_transforms(m.HOME)

    def items(focus, xray):
        out = []
        for n in m.order:
            for it in m.links[n].items:
                if it.name in m.LUMPS:
                    continue
                cable = it.name.startswith(("cable_", "wires_"))
                col = (AMBER if xray else BLACK) if cable else tuple(it.color)
                mine = n.startswith(focus) or (n == "base_link" and (f"_{focus}" in it.name or it.name.endswith(focus)))
                if not mine:
                    col = col[:3] + ((0.35,) if it.name.startswith(("shell_", "plate_")) else (0.10,))
                elif xray and not cable and (it.printable or it.bom == "servo"):
                    col = col[:3] + (0.22,)
                out.append((f"{n}/{it.name}", m.item_mesh(n, it), col, n))
        return out

    limb_links = {p: [n for n in m.order if n.startswith(p)] for p in ("LM", "LF")}
    limb_links["LF0"] = limb_links["LF"]
    shots = {}
    for label, (limb, view, dist) in VIEWS.items():
        names = limb_links[limb][:2] if limb in ("LM", "LF0") else limb_links[limb][2:]
        limb = limb[:2]
        pts = np.vstack([(Tw[n] @ np.c_[m.mesh_of(n).vertices, np.ones(len(m.mesh_of(n).vertices))].T)[:3].T for n in names])
        look = tuple((pts.min(0) + pts.max(0)) / 2000)
        for xray in (False, True):
            shots[(label, xray)] = render(_scene(items(limb, xray), Tw), views={label: view}, size=(1200, 920),
                                          distance=dist, lookat=look)[label]
            plt.imsave(PICS / f"holder_{m.P['HOLDER']}_{label.replace(',', '').replace(' ', '_')}_{'xray' if xray else 'built'}.png",
                       shots[(label, xray)])
    mass = sum(it.mass_g for lk in m.links.values() for it in lk.items)
    holder_g = sum(it.mass_g for it in m.links["LM_thigh_link"].items if it.printable)
    fig, axs = plt.subplots(len(VIEWS), 2, figsize=(15, 5.9 * len(VIEWS)))
    for r, label in enumerate(VIEWS):
        for c, xray in enumerate((False, True)):
            axs[r, c].imshow(shots[(label, xray)]); axs[r, c].axis("off")
            axs[r, c].set_title(f"{label}: {'x-ray (holders see-through, cables amber)' if xray else 'as built (cables black)'}",
                                fontsize=13)
    h = m.P["HOLDER"]
    fig.suptitle(f"{NAMES[h]}\nrobot {mass:.0f} g, a thigh's holder {holder_g:.1f} g", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(PICS / f"holder_{h}{tag}_wiring.png", dpi=62)
    print(h, round(mass), "g", PICS / f"holder_{h}{tag}_wiring.png")


if __name__ == "__main__":
    main(LEG_VIEWS, "_leg") if "--leg" in sys.argv else main(ARM_VIEWS, "_arm") if "--arm" in sys.argv else main()
