"""Pictures of the glasses for the README and the study: the assembly worn and folded, the electronics block with its
walls hidden, and an exploded view. Rendered with MuJoCo's offscreen renderer (as checks/pictures.py does).

    cd robots/agent-eyes && ../../.venv/bin/python cad/pictures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent_eyes as cad  # noqa: E402
from checks.pictures import _scene, render  # noqa: E402

OUT = cad.OUT / "pictures"


def items(pose, hide=(), ghost=(), explode=0.0):
    Tw = cad.world_transforms(pose)
    out = []
    for n in cad.order:
        for it in cad.links[n].items:
            if it.name in hide:
                continue
            m = cad.tess(it.solid, 0.05, 0.25)
            rgba = list(it.color)
            if it.name in ghost:
                rgba[3] = 0.18
            T = Tw[n].copy()
            if explode:
                T[:3, 3] += explode * offset(n, it)
            out.append((f"{n}/{it.name}", m, rgba, T))
    return out


def offset(n, it):
    """Where each part moves in the exploded view."""
    nm = it.name
    if nm.startswith("lid"):
        return np.array([-1.6, 0, 0])
    if nm in ("xiao_stack", "camera", "usb_c", "foam_pad"):
        return np.array([-0.9, 0, 0])
    if nm.startswith("cover"):
        return np.array([0, -0.8 if "L" in nm else 0.8, 0])
    if nm in ("cell", "antenna", "button"):
        return np.array([0, -0.4 if n.endswith("L_link") else 0.4, 0])
    if nm.startswith("hinge_screw"):
        return np.array([0, 0, 0.9])
    if nm.startswith("insert"):
        return np.array([0, 0, -0.5])
    if nm == "lens":
        return np.array([0.8, 0, 0])
    if nm.startswith("temple"):
        return np.array([-0.5, 0, 0])
    return np.zeros(3)


def shot(its, views, size=(900, 650), distance=None, lookat=None):
    model = _scene([(name, m, rgba, None) for name, m, rgba, T in
                    [(a, transformed(b, T), c, T) for a, b, c, T in its]], None)
    return render(model, views=views, size=size, distance=distance, lookat=lookat)


def transformed(mesh, T):
    m = mesh.copy()
    m.apply_transform(T)
    return m


def sheet(images, titles, path, cols=2, title=""):
    rows = (len(images) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(6.4 * cols, 4.7 * rows))
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, img, t in zip(np.ravel(axs), images, titles):
        ax.imshow(img)
        ax.set_title(t, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def wiring():
    """The right block's wiring: the divider on the XIAO's back, the LED's resistor above the LED, the short wires
    in lanes along the inner wall (the frame faded, the lids and the lens off)."""
    at = ((cad.STACK_XC + 4.0) / 1000, -(cad.BLK_Y0 + 4.0) / 1000, 0.0)
    its = items(cad.HOME, hide=("lid_R", "lid_L", "lens"), ghost=("front_frame",))
    w = shot(its, {"from the head side (the inner wall faded)": (270, -8), "from above": (180, -89.9),
                   "from behind and above": (330, -40), "from the front, inside": (215, -30)}, distance=0.07, lookat=at)
    sheet(list(w.values()), list(w.keys()), OUT / "wiring.png",
          title="Right block: battery divider and LED resistor on the XIAO's back, the short wires along the inner wall")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    worn = items(cad.HOME)
    v = shot(worn, {"three-quarter": (205, -18), "front": (180, 0), "top": (180, -89.9), "side": (90, 0)})
    sheet(list(v.values()), list(v.keys()), OUT / "assembly.png",
          title=f"Agent Eyes, worn pose: {cad.total_g:.0f} g, camera at the right hinge corner")
    folded = items(cad.FOLDED)
    f = shot(folded, {"folded, from behind": (20, -30), "folded, from above": (180, -89.9)})
    sheet(list(f.values()), list(f.keys()), OUT / "folded.png", title="Temples folded")
    inside = items(cad.HOME, hide=("lid_R", "lid_L"), ghost=("front_frame", "temple_R", "temple_L", "cover_R", "cover_L",
                                                                "lens"))
    c = shot(inside, {"right block, from behind": (35, -20), "right block, from the outside": (90, -10),
                      "left temple: the cell": (270, -10), "right temple: the antenna": (90, 5)},
             lookat=None)
    sheet(list(c.values()), list(c.keys()), OUT / "inside.png", title="Electronics, walls faded")
    # the right lens tip in its end piece: the slot is open at the foot, the lens slides up into it
    at = (-0.028, -0.068, -0.002)                                      # (m: the scene is in metres)
    t = shot(worn, {"right end piece, from the inside": (270, -8), "from below, inside": (240, 40)}, distance=0.11,
             lookat=at)
    t.update(shot(items(cad.HOME, ghost=("front_frame",)), {"frame faded: the tip in its slot": (270, -8),
                                                              "frame faded, from above": (180, -89.9)},
                  distance=0.11, lookat=at))
    sheet(list(t.values()), list(t.keys()), OUT / "tips.png", title="Lens tip in the right end piece")
    # the power switch in the left block's outer wall, its knob out; the plates and stops that hold it, lid off
    at = (cad.SW_X / 1000, (cad.BLK_Y1 - 3.0) / 1000, cad.SW_Z / 1000)
    open_l = items(cad.HOME, hide=("lid_L",))
    s = shot(worn, {"left block, from the outside": (270, -8)}, distance=0.07, lookat=at)
    s.update(shot(items(cad.HOME, ghost=("front_frame", "lens")), {"wall faded": (270, -8)}, distance=0.07, lookat=at))
    s.update(shot(open_l, {"lid off, from above": (180, -89.9), "lid off, from above and inside": (215, -55)},
                  distance=0.07, lookat=at))
    sheet(list(s.values()), list(s.keys()), OUT / "switch.png", title="Power switch (ECE ESP1010) in the left block")
    wiring()
    e = shot(items(cad.HOME, explode=12.0), {"exploded": (215, -22)}, size=(1400, 900))
    plt.imsave(OUT / "exploded.png", e["exploded"])
    hero = shot(worn, {"hero": (215, -14)}, size=(1400, 900))
    plt.imsave(OUT / "hero.png", hero["hero"])
    print("pictures in", OUT)


if __name__ == "__main__":
    main()
