"""How a limb's cable gets from its body servo into the limb, at scale (2026-10-20; the user asked how the daisy-chain
cables pass the coxa's and shoulder's slits). From above, round a middle leg's yaw axis: the cable comes down from the
body servo's outer socket through a round hole in the bottom plate, 12.4 mm off the axis, then through the coxa's arc
slot (the yaw turns the slot under the fixed cable), and runs under the coxa plate to the hip-lift servo. Both openings
are sized to the cable (2.4 mm) with 0.6 mm round it: the cable's plug (TE 179228-3, 8.0 x 4.0, its latch 0.6 more)
passes neither, and the slot is closed all round. Numbers from cad/crab_hd1910.py.

    .venv/bin/python robots/crab-hd1910-hang/analysis/yaw_cable_passage.py   -> out/pictures/yaw_cable_passage.png
"""
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
S_HW, CABLE_R = 10.0, 1.2
YAW_CABLE_R = S_HW + 1.2 + CABLE_R                # 12.4
SLOT_W = 2 * (CABLE_R + 0.6)                      # 3.6
YAW_DISC_R = YAW_CABLE_R + CABLE_R + 0.6 + 2.0    # 16.2
HORN_R, PLUG = 8.0, (8.0, 4.6)
LIMIT = (-0.75, 1.0)                              # LM_J0's link limit: the slot spans it


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Arc, Circle, FancyBboxPatch, Wedge

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.add_patch(Circle((0, 0), YAW_DISC_R, fc="#e8794f", ec="k", lw=1, alpha=0.85))
    a0, a1 = math.degrees(math.pi / 2 - LIMIT[1]), math.degrees(math.pi / 2 - LIMIT[0])
    ax.add_patch(Wedge((0, 0), YAW_CABLE_R + SLOT_W / 2, a0, a1, width=SLOT_W, fc="white", ec="k", lw=0.8))
    for a in (a0, a1):
        p = YAW_CABLE_R * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        ax.add_patch(Circle(p, SLOT_W / 2, fc="white", ec="k", lw=0.8))
    ax.add_patch(Circle((0, 0), HORN_R, fc="#8a8d92", ec="k"))
    ax.text(0, 0, "yaw horn", ha="center", va="center", fontsize=9)
    cab = np.array([0.0, YAW_CABLE_R])
    ax.add_patch(Circle(cab, SLOT_W / 2, fc="none", ec="#1f4e9a", lw=1.5, ls="--"))
    ax.add_patch(Circle(cab, CABLE_R, fc="#222", ec="k"))
    ax.annotate("cable (2.4 mm) through the bottom plate's 3.6 mm hole\n(dashed) and the coxa's 3.6 mm arc slot",
                xy=cab, xytext=(-30, 26), fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.add_patch(FancyBboxPatch((22 - PLUG[0] / 2, 8 - PLUG[1] / 2), PLUG[0], PLUG[1], boxstyle="round,pad=0,rounding_size=0.5",
                                fc="#f2efe6", ec="k"))
    ax.text(22, 3.5, "the cable's plug, to scale:\n8.0 x 4.6 mm with its latch", ha="center", va="top", fontsize=9)
    ax.text(0, -YAW_DISC_R - 3, "the coxa's plate round the yaw axis (from above), its arc slot over the yaw's range,\n"
            "closed all round: 2 mm of plate outside it", ha="center", va="top", fontsize=9)
    ax.set_xlim(-34, 34); ax.set_ylim(-26, 34); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("A limb's cable at its yaw joint, at scale (mm): the openings fit the cable, not its plug", fontsize=11)
    out = HERE / "out" / "pictures" / "yaw_cable_passage.png"
    fig.savefig(out, dpi=90, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
