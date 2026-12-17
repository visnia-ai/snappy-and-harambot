"""Pincer concepts for review (2026-10-18; the user: cleaner pincers practical for grabbing policies,
keeping a tip for walking friction). Each keeps the claw's servo, its holder and the finger's yoke as built
and replaces only the jaws beyond them, drawn on the real palm and finger (the old jaws cut away). PLA in the joint
colour, TPU 90A (printed, as the legs' toes) in black.

  A  flat jaws: straight jaws 20 and 16 mm wide whose flat inner faces carry full-length ribbed TPU grip inserts and meet
     face to face when closed; a TPU boot over the fixed jaw's tip is the walking foot.
  B  scoop and thumb: the fixed jaw a flat scoop 30 mm wide that slides under things on the floor, a TPU sole under it
     (the walking foot, a flat one) and a grip insert on top; the finger a 14 mm thumb with a TPU pad at its end.
  C  crab chela: curved jaws with printed teeth toward their tips and TPU caps on both tips; a TPU heel pad under the
     fixed jaw for walking.

    .venv/bin/python robots/crab-hd1910-hang/analysis/pincer_concepts.py
        -> out/pictures/pincer_concepts.png, and each concept's numbers on stdout
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "cad"))
sys.path.insert(0, str(HERE.parents[1]))

TPU_RGBA = (0.10, 0.10, 0.11, 1.0)
TPU = 1.22e-3                       # g/mm3, Bambu TPU 90A (as the toes)


def rounded_box(c, x0, x1, y0, y1, z0, z1, r):
    from build123d import fillet
    b = c.box(x0, x1, y0, y1, z0, z1)
    return fillet(b.edges(), min(r, 0.45 * min(x1 - x0, y1 - y0, z1 - z0)))


def ribbed(c, x0, x1, y0, y1, z0, z1, up, pitch=4.0, depth=0.8):
    """A TPU grip insert: a slab with grooves across it, every `pitch` mm, on its gripping face (up: +1 its top)."""
    s = rounded_box(c, x0, x1, y0, y1, z0, z1, 0.8)
    zf = z1 if up > 0 else z0
    for y in np.arange(y0 + pitch, y1 - pitch / 2, pitch):
        s = s - c.box(x0 - 1, x1 + 1, y - 0.6, y + 0.6, zf - depth if up > 0 else zf - 1, zf + 1 if up > 0 else zf + depth)
    return s


def concept_A(c, xm, y_root, yB):
    J = c.P["J4_Y"]
    palm = rounded_box(c, xm - 10, xm + 10, y_root, J + 76, -10.0, -2.5, 2.5)
    palm_soft = [ribbed(c, xm - 8.5, xm + 8.5, y_root + 6, J + 68, -2.5, -0.4, +1),
                 rounded_box(c, xm - 11.2, xm + 11.2, J + 66, J + 80, -11.4, -1.2, 4.0)      # the toe boot
                 - rounded_box(c, xm - 10.05, xm + 10.05, J + 65, J + 76.1, -10.05, -2.45, 2.5)]
    finger = rounded_box(c, xm - 8, xm + 8, yB - 2, 76.0, 1.7, 8.0, 2.5)
    finger_soft = [ribbed(c, xm - 6.5, xm + 6.5, yB + 4, 74.0, -0.3, 1.7, -1)]
    return palm, palm_soft, finger, finger_soft


def concept_B(c, xm, y_root, yB):
    J = c.P["J4_Y"]
    scoop = rounded_box(c, xm - 15, xm + 15, y_root + 8, J + 80, -6.5, -2.5, 1.8) \
        + rounded_box(c, xm - 10, xm + 10, y_root, y_root + 14, -10.0, -2.5, 2.5) \
        + rounded_box(c, xm - 15, xm + 15, J + 77, J + 80, -6.5, 0.5, 1.2)              # a lip along its front edge
    palm_soft = [rounded_box(c, xm - 13.5, xm + 13.5, J + 36, J + 78, -8.5, -6.5, 1.0),   # the sole: the walking foot
                 ribbed(c, xm - 12, xm + 12, y_root + 12, J + 75, -2.5, -0.6, +1)]
    thumb = rounded_box(c, xm - 7, xm + 7, yB - 2, 72.0, 1.4, 8.5, 3.0)
    finger_soft = [rounded_box(c, xm - 7.5, xm + 7.5, 58.0, 74.0, -0.6, 2.0, 1.5)]
    return scoop, palm_soft, thumb, finger_soft


def concept_C(c, xm, y_root, yB):
    J = c.P["J4_Y"]
    # the fixed finger (propodus): tapering, curving up toward its tip; teeth along its inner edge
    pro = c.blade([(y_root, -6.0, 18.0, 12.0, 5.0), (J + 50, -6.5, 14.0, 9.0, 4.0), (J + 64, -4.5, 10.0, 7.0, 3.0),
                   (J + 74, -1.5, 7.0, 5.5, 2.4)], xc=xm)
    for k, y in enumerate((J + 50, J + 56, J + 62)):
        pro = pro + rounded_box(c, xm - 3.5, xm + 3.5, y - 1.6, y + 1.6, -3.0, -0.2 + 0.2 * k, 0.6)
    palm_soft = [rounded_box(c, xm - 5.5, xm + 5.5, J + 70, J + 80, -5.0, 2.0, 2.4),        # the tip cap
                 rounded_box(c, xm - 7.0, xm + 7.0, J + 40, J + 56, -13.6, -11.2, 1.0)]    # the heel pad: walking foot
    dac = c.blade([(yB - 2, 6.0, 14.0, 9.0, 3.8), (40.0, 4.5, 11.0, 7.5, 3.2), (60.0, 3.0, 8.0, 6.0, 2.6),
                   (72.0, 0.8, 6.0, 4.6, 2.0)], xc=xm)
    for y in (46.0, 52.0, 58.0):
        dac = dac + rounded_box(c, xm - 3.0, xm + 3.0, y - 1.5, y + 1.5, 0.3, 2.5, 0.6)
    finger_soft = [rounded_box(c, xm - 4.5, xm + 4.5, 68.0, 77.0, -1.0, 4.4, 2.0)]
    return pro, palm_soft, dac, finger_soft


CONCEPTS = {"A: flat jaws, full-length TPU grips, a TPU toe": concept_A,
            "B, scoop and thumb: a flat TPU sole to walk on": concept_B,
            "C, crab chela: curved jaws, teeth, TPU tips and heel": concept_C}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import crab_hd1910 as c
    from checks.common import to_mesh
    from checks.pictures import _scene, render
    J = c.P["J4_Y"]
    xm = c.XM
    pa, fi = c.links["LF_palm_link"], c.links["LF_finger_link"]
    y_root = J + c.S_FAR + 1.3                      # the old jaw's root, past the claw servo's far end (palm frame)
    yB = c.S_FAR + c.G + c.BAND + 8.0                # the finger's bridge (finger frame)
    rows = []
    for title, make in CONCEPTS.items():
        jaw, jaw_soft, fjaw, fjaw_soft = make(c, xm, y_root, yB)
        its = []
        for it in pa.items:
            if it.name in ("screws", "claw_pad"):
                continue
            s = it.solid
            if it.name == "palm_shell":              # the old fixed jaw cut away, the new one on its root
                s = (s - c.box(-60, 60, y_root + 2.0, 200, -60, 60)) + jaw
            its.append((f"palm/{it.name}", to_mesh(s, 0.1, 0.4), tuple(it.color), "LF_palm_link"))
        for k, s in enumerate(jaw_soft):
            its.append((f"palm/tpu{k}", to_mesh(s, 0.1, 0.4), TPU_RGBA, "LF_palm_link"))
        for it in fi.items:
            if it.name == "screws":
                continue
            s = it.solid
            if it.name == "finger_jaw":
                s = (s - c.box(-60, 60, yB + 3.0, 200, -60, 60)) + fjaw
            its.append((f"finger/{it.name}", to_mesh(s, 0.1, 0.4), tuple(it.color), "LF_finger_link"))
        for k, s in enumerate(fjaw_soft):
            its.append((f"finger/tpu{k}", to_mesh(s, 0.1, 0.4), TPU_RGBA, "LF_finger_link"))
        g_pla = (jaw.volume + fjaw.volume) * c.PLA * 0.8
        g_tpu = sum(s.volume for s in jaw_soft + fjaw_soft) * TPU
        old = [it for it in pa.items if it.name == "palm_shell"][0].solid
        old_jaw = old & c.box(-60, 60, y_root + 2.0, 200, -60, 60)
        old_f = [it for it in fi.items if it.name == "finger_jaw"][0].solid & c.box(-60, 60, yB + 3.0, 200, -60, 60)
        g_old = (old_jaw.volume + old_f.volume) * c.PLA * 0.8
        print(f"{title}: jaws {g_pla:.0f} g PLA + {g_tpu:.0f} g TPU, against {g_old:.0f} g for today's jaws")
        for q, state in ((0.0, "closed"), (-0.9, "open 0.9 rad")):
            qm = dict(c.HOME)
            qm["LF_J4_joint"] = q
            Tw = c.world_transforms(qm)
            T = {n: np.linalg.inv(Tw["LF_palm_link"]) @ Tw[n] for n in ("LF_palm_link", "LF_finger_link")}
            imgs = render(_scene(its, T), views={"from the side": (0, -2), "from below, front (the walking contact)": (40, 35),
                                                 "from above, front": (55, -40)}, size=(560, 420), distance=0.14,
                          lookat=(xm / 1000, (J + 52) / 1000, -0.002))
            rows.append((f"{title[:1]}, {state}", imgs))
    fig, axs = plt.subplots(len(rows), 3, figsize=(15, 4.1 * len(rows)))
    for r, (lab, imgs) in enumerate(rows):
        for k, (view, im) in enumerate(imgs.items()):
            axs[r, k].imshow(im)
            axs[r, k].set_title(f"{lab}: {view}", fontsize=10)
            axs[r, k].axis("off")
    fig.suptitle("Pincer concepts on the real palm and finger (TPU in black): A flat jaws, B scoop and thumb, C crab chela",
                 fontsize=13)
    fig.tight_layout()
    out = HERE / "out" / "pictures" / "pincer_concepts.png"
    fig.savefig(out, dpi=68)
    print(out)


if __name__ == "__main__":
    main()
