"""The hanging hip in detail, on a middle leg (2026-10-20; the user chose concept D for all four legs: the yaw servo
rides in the coxa, its horn bolted under the body). Real sizes (cad/crab_hd1910.py): the HD-1910 case 34 x 20 x 23, its
shaft 9.5 from one end, horn and rear disc dia 16 x 3, the corner holes 30 x 16 on both faces, the sockets on the rear
face; the thigh's hip-lift servo (J1) as built, 40 mm out from the yaw axis at the case's mid-height.

  - the horn bolted under the bottom plate (4 x M2 from inside the body; a driver hole at the axis for its centre screw);
  - the tray: a 2 mm plate on the case's horn face, between it and the bottom plate (the horn's 3 mm), 4 x M2
    countersunk into the case's corner holes (flush: 1 mm left under the plate), and the yoke's two arms out to J1;
  - a flat cover on the case's rear face over its two plugs (2 x M2 into the far-end corner holes, on bosses);
  - the cable from the hub: down through a plug-sized opening in the bottom plate, through an arc slot in the tray
    beside the case (open at its end: it slides in before the tray goes on), down the case's side between it and the
    yoke's rear arm, into the bottom socket under the cover; the chain leaves from the other socket along the rear arm
    to the hip-lift servo's loop, as now.

    .venv/bin/python robots/crab-hd1910-hang/analysis/hang_hip.py   -> out/pictures/hang_hip.png, numbers on stdout
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE / "analysis"))

import j0_concepts as J  # noqa: E402

S_NEAR, S_FAR, S_HW, S_T, DH, DR = J.S_NEAR, J.S_FAR, J.S_HW, J.S_T, J.DH, J.DR
W, G, POD, CABLE_R = J.W, J.G, J.POD, J.CABLE_R
PLATE_T, TRAY_T = 2.0, 2.0
SOCK = (9.2, 8.2)                 # a socket's centre on the rear face: along the case from the shaft, across
PLUG = (8.0, 4.6, 6.6)            # a plug with its latch: along its row, across, its length out of the socket
J1 = (40.0, -(DH + S_T / 2))      # the hip-lift axis from the yaw axis: out, down (the case's mid-height)
CASE_HOLES = [(-7.5, 8.0), (-7.5, -8.0), (22.5, 8.0), (22.5, -8.0)]   # (along, across) from the shaft
YAW_RANGE = (-0.5, 0.25)          # the middle leg's yaw, rad (summary.json, whole-robot sweep)
SLOT_R = S_HW + CABLE_R + 1.2     # the cable passes the yaw this far out, beside the case


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from build123d import Plane, mirror

    from checks.common import to_mesh
    from checks.pictures import _scene, render
    box, cyl, hull = J.box, J.cyl, J.hull_prism
    # the leg frame: x forward, y outward, z up; the yaw axis at x = y = 0; z = 0 the horn's outer face, against the
    # bottom plate's underside. The case hangs below it, its long side outward (toward J1), centred across on x = 0.
    case, horn, disc = J.servo((0, 0, 0), (0, 0, 1), (0, 1, 0))
    j1case, j1horn, j1disc = J.thigh_j1(J1)
    plate = box(-45, 45, -30, 45, 0.0, PLATE_T)
    plate = plate - cyl("z", (-1, PLATE_T + 1), 0, 0, 1.6)                        # the horn's centre screw
    for a in range(4):
        t = math.radians(22.5 + 90 * a)
        plate = plate - cyl("z", (-1, PLATE_T + 1), 6 * math.cos(t), 6 * math.sin(t), 1.1)
    # the cable's opening in the plate: on the side across from the case, where the slot passes under it
    ang_mid = math.pi                                                              # -x (behind the case)
    op = (SLOT_R * math.cos(ang_mid), SLOT_R * math.sin(ang_mid))
    plate = plate - box(op[0] - 2.75, op[0] + 2.75, op[1] - 4.5, op[1] + 4.5, -1, PLATE_T + 1)   # 5.5 x 9: the plug passes
    # the tray: its plate on the case's horn face, round the horn, out over the case to the arms
    zt = (-DH, -DH + TRAY_T)
    xa, xd = J.ARM_H, J.ARM_D
    tray_plate = hull("z", zt, [(xd[0] + 3, -S_NEAR + 1, 3), (xa[1] - 3, -S_NEAR + 1, 3), (xd[0] + 3, S_FAR + 2, 3),
                                (xa[1] - 3, S_FAR + 2, 3), (0, 0, SLOT_R + CABLE_R + 0.6 + 2.0)])
    tray_plate = tray_plate - cyl("z", (zt[0] - 1, zt[1] + 1), 0, 0, DR + 0.6)
    # the arc slot over the yaw's range, round the axis behind the case, run out to the plate's edge at its end
    a0, a1 = ang_mid + YAW_RANGE[0] - 0.1, ang_mid + YAW_RANGE[1] + 0.1
    slot = None
    for a in np.linspace(a0, a1, 12):
        c = cyl("z", (zt[0] - 1, zt[1] + 1), SLOT_R * math.cos(a), SLOT_R * math.sin(a), CABLE_R + 0.6)
        slot = c if slot is None else slot + c
    slot = slot + box(SLOT_R * math.cos(a0) - 1.8 - 12, SLOT_R * math.cos(a0) + 1.8 - 0.0, SLOT_R * math.sin(a0) - 1.8,
                      SLOT_R * math.sin(a0) + 1.8, zt[0] - 1, zt[1] + 1)            # the way in, from the plate's back
    tray_plate = tray_plate - slot
    for (al, ac) in CASE_HOLES:                                                    # countersunk M2 into the corner holes
        tray_plate = tray_plate - cyl("z", (zt[0] - 1, zt[1] + 1), ac, al, 1.1) - cyl("z", (zt[1] - 1.2, zt[1] + 0.1), ac, al, 2.0)
    zm = (zt[0] + zt[1]) / 2
    arms = J.yoke_arms(J1, [(-S_NEAR + 1, zm, TRAY_T / 2), (S_FAR + 2, zm, TRAY_T / 2)])
    tray = tray_plate + arms
    # the cover under the case's rear face, over its plugs: a flat plate on two bosses at the far-end holes
    zr = -(DH + S_T)
    zc = (zr - PLUG[2] - 3.0 - 1.2, zr - PLUG[2] - 3.0)
    cover = hull("z", zc, [(-S_HW - 1 + 3, -S_NEAR - 1 + 3, 3), (S_HW + 1 - 3, -S_NEAR - 1 + 3, 3), (-S_HW - 1 + 3, S_FAR + 1 - 3, 3),
                           (S_HW + 1 - 3, S_FAR + 1 - 3, 3)])
    for (al, ac) in CASE_HOLES[2:]:
        cover = cover + cyl("z", (zc[1] - 0.01, zr - 0.05), ac, al, 3.0) - cyl("z", (zc[0] - 1, zr), ac, al, 1.1)
    # the plugs and the cable
    plugs = []
    for s in (1, -1):
        p = np.array([s * SOCK[1], SOCK[0], zr])
        plugs.append(box(p[0] - PLUG[1] / 2, p[0] + PLUG[1] / 2, p[1] - PLUG[0] / 2, p[1] + PLUG[0] / 2, zr - PLUG[2], zr))
    cab_in = J.tube([(op[0], op[1], 20.0), (op[0], op[1], zt[0] - 2.5), (-(S_HW + CABLE_R + 0.6), op[1] + 2.0, zt[0] - 4.0),
                     (-(S_HW + CABLE_R + 0.6), SOCK[0], zr - 2.0), (-(S_HW + CABLE_R + 0.6), SOCK[0], zr - PLUG[2] - 1.5),
                     (-SOCK[1], SOCK[0], zr - PLUG[2] - 1.5)])
    cab_out = J.tube([(SOCK[1], SOCK[0], zr - PLUG[2] - 1.5), (S_HW + 1.5, SOCK[0] + 2, zr - PLUG[2] - 1.5),
                      (xd[1] + 2.5, S_FAR + 3, zr + 4.0), (xd[1] + 2.5, J1[0] - 10.0, J1[1] - 3.0)])
    # measures
    rows = {}
    for nm, sol in (("tray", tray), ("cover", cover)):
        (sup, up), _ = J.best_support(sol)
        rows[nm] = (round(sup), up, round(sol.volume / 1000, 1), J.mirror_same(sol))
    print("printed parts (support in their best way up, volume, one print for both sides):", rows)
    print(f"the hip's lowest point (the cover's underside) {zc[0]:.1f} mm under the horn's face; the bottom plate's "
          f"underside at 0; J1 at {J1}")
    # pictures
    items = [("plate", to_mesh(plate, 0.1, 0.4), (0.75, 0.76, 0.78, 0.45), "a")]
    for s_ in (case, j1case):
        items.append(("case", to_mesh(s_, 0.1, 0.4), (0.16, 0.16, 0.18, 1.0), "a"))
    for s_ in (horn, disc, j1horn, j1disc):
        items.append(("horn", to_mesh(s_, 0.1, 0.4), (0.55, 0.57, 0.60, 1.0), "a"))
    items.append(("tray", to_mesh(tray, 0.08, 0.3), (0.88, 0.45, 0.22, 1.0), "a"))
    items.append(("cover", to_mesh(cover, 0.08, 0.3), (0.95, 0.65, 0.35, 1.0), "a"))
    for p_ in plugs:
        items.append(("plug", to_mesh(p_, 0.1, 0.4), (0.93, 0.92, 0.86, 1.0), "a"))
    items.append(("cable", cab_in, (0.05, 0.05, 0.05, 1.0), "a"))
    items.append(("cable", cab_out, (0.05, 0.05, 0.05, 1.0), "a"))
    sc = _scene(items, {"a": np.eye(4)})
    fig, axs = plt.subplots(2, 3, figsize=(18, 10.5))
    views = [("from the front, above", (180, -25)), ("from behind, below", (20, 30)), ("from outside", (90, -5)),
             ("from below", (180, 89)), ("from above, the plate see-through", (180, -88)), ("from the front", (180, 0))]
    for ax, (title, v) in zip(axs.ravel(), views):
        img = render(sc, views={"v": v}, size=(640, 440), distance=0.16, lookat=(0.0, 0.016, -0.014))["v"]
        ax.imshow(img); ax.axis("off"); ax.set_title(title, fontsize=10)
    fig.suptitle("Hanging hip, middle leg: horn bolted under the bottom plate (grey); the tray (orange) on the case's horn "
                 "face carries the hip-lift yoke;\nthe flat cover (light orange) closes the plugs; the hub's cable (black) "
                 "through the plate's opening and the tray's open slot, down the case's side", fontsize=11)
    fig.tight_layout()
    out = HERE / "out" / "pictures" / "hang_hip.png"
    fig.savefig(out, dpi=70)
    print(out)


if __name__ == "__main__":
    main()
