"""Why the HD-1910 crab doesn't walk on four feet with its claws up, and Sesame does (2026-10-20, the user's question).
Top view, one scale: each robot's feet and centre of mass in its standing pose, as measured in MuJoCo (crab: robogym's
walk-claws-up stance, settled; Sesame: its STEP pose), the four-foot outline, the diagonals a trot stands on, and the
triangle left when a foot is lifted. Numbers from the scratch measurements of that day (claws_up_stance.py, sesame_stance.py).

    .venv/bin/python robots/crab-hd1910-hang/analysis/four_feet_balance.py   -> out/pictures/four_feet_balance.png
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
CRAB = {"feet": {"LM": (10.4, 87.7), "RM": (23.3, -85.2), "RR": (-59.6, -93.0), "LR": (-72.7, 83.1)}, "com": (14.8, 1.0),
        "claws": [(25.9, 125.8), (44.3, -120.6)]}
SESAME = {"feet": {"FL": (49.6, 45.8), "FR": (53.7, -49.8), "RR": (-55.0, -40.8), "RL": (-49.1, 45.4)}, "com": (-0.3, 0.0)}


def panel(ax, r, title, lifted=None, diagonals=True):
    import matplotlib.pyplot as plt
    f = r["feet"]
    order = list(f)
    poly = np.array([f[k] for k in order] + [f[order[0]]])
    ax.fill(poly[:, 1], poly[:, 0], color="#dde6f0", zorder=0)
    ax.plot(poly[:, 1], poly[:, 0], "-", color="#8a9bb0", lw=1.2)
    if diagonals and lifted is None:
        a, b, c, d = (np.array(f[k]) for k in order)
        for p, q in ((a, c), (b, d)):
            ax.plot([p[1], q[1]], [p[0], q[0]], "--", color="#2b6cd2", lw=1.2)
    if lifted:
        tri = np.array([f[k] for k in order if k != lifted] + [f[[k for k in order if k != lifted][0]]])
        ax.fill(tri[:, 1], tri[:, 0], color="#bfe3c9", zorder=0.5)
        ax.plot(tri[:, 1], tri[:, 0], "-", color="#2ba36b", lw=1.6)
    for k, (x, y) in f.items():
        up = k == lifted
        ax.plot(y, x, "o", ms=11, mfc="white" if up else "#333", mec="#333", mew=1.6, zorder=3)
        ax.annotate(k + (" (lifted)" if up else ""), (y, x), xytext=(8, 6), textcoords="offset points", fontsize=9)
    for (x, y) in r.get("claws", []):
        ax.plot(y, x, "^", ms=9, color="#e07a1f", zorder=3)
    cx, cy = r["com"]
    ax.plot(cy, cx, "*", ms=20, color="#d2452b", mec="k", zorder=4)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.set_xlim(140, -140)
    ax.set_ylim(-110, 140)
    ax.set_xlabel("left  <-  y (mm)  ->  right")
    ax.set_ylabel("back  <-  x (mm)  ->  front")
    ax.grid(alpha=0.25)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(18, 7))
    panel(axs[0], SESAME, "Sesame, standing: the centre of mass (red star) is in the middle of its four feet,\n"
                          "on both diagonals (blue): lifting a diagonal pair, the other pair holds it level")
    panel(axs[1], CRAB, "Crab, claws up (orange: claws in the air): the centre of mass is at the front edge\n"
                        "of its four feet, 38 mm in front of both diagonals")
    panel(axs[2], CRAB, "Crab, claws up, one middle foot lifted: the three feet left (green) hold nothing\n"
                        "in front of their front edge; the centre of mass is 35 mm outside: it tips forward",
          lifted="LM")
    fig.suptitle("Top view, front up, one scale. A robot stands on a set of feet only while its centre of mass is above "
                 "the area between them.", fontsize=12)
    fig.tight_layout()
    pic = HERE / "out" / "pictures" / "four_feet_balance.png"
    fig.savefig(pic, dpi=72)
    print(pic)


if __name__ == "__main__":
    main()
