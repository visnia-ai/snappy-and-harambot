"""Where the leg's servos ride, compared (2026-10-20; the user: why not the knee servo in the calf?).

The leg seen from the front, in its own plane (u outward, v up, the hip-lift axis J1 at the origin), with the HD-1910's
case as the CAD draws it (34 mm long, its shaft 9.5 from one end and 24.5 from the other, 20 across in the leg's plane;
the cases sit on the leg's mid-plane, so two cases in one plane cannot pass each other):

  A  as built: the hip-lift and knee servos end to end in the thigh (both shafts at the thigh's ends, the cases toward
     each other); the calf a fork over the knee servo's horn and disc, its arms outside the cases, so the knee folds
     the calf back under the thigh.
  B  the knee servo in the calf (the sketch's first option): the thigh holds the hip-lift case and forks
     over the knee servo's horn and disc; the knee case rides in the calf, along it, toward the foot.
  B2 as B, the knee case pointing the other way, up from the knee (away from the foot): the calf folds back under the
     thigh without its case meeting the thigh's, and the case stands over the knee.

For each, how far the knee folds before the calf's parts meet the thigh's (1 mm apart), and what that does to the
standing pose (the thigh up A1, the toe on the floor) and its static load: each foot's share of the weight (six
supports) times the moment arms at hip lift and knee, against the 6 V rating. Masses from the build (tree.json).

    .venv/bin/python robots/crab-hd1910-hang/analysis/leg_layouts.py   -> out/pictures/leg_layouts.png, a table on stdout
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
S_NEAR, S_FAR, S_HW = 9.5, 24.5, 10.0       # the case along its long axis from the shaft, and half its width (cad P)
CALF_REACH = 92.0 + 5.1                      # knee axis to the toe's tip (CALF_L + TOE_REACH)
CLEAR = 1.0
RATED_6V = 0.294
W_N = 1.152 * 9.81                           # the robot's weight (summary.json, 2026-10-19)


def case(shaft, e):
    """The case's outline in the leg's plane: shaft at `shaft`, long axis toward e (the far end), grown by CLEAR/2."""
    e = np.asarray(e, float) / np.linalg.norm(e)
    n = np.array([-e[1], e[0]])
    a, b, h = -S_NEAR - CLEAR / 2, S_FAR + CLEAR / 2, S_HW + CLEAR / 2
    return np.array([shaft + e * a + n * h, shaft + e * b + n * h, shaft + e * b - n * h, shaft + e * a - n * h])


def overlap(p, q):
    """Two convex polygons overlap (separating axis test)."""
    for poly in (p, q):
        for i in range(len(poly)):
            d = poly[(i + 1) % len(poly)] - poly[i]
            ax = np.array([-d[1], d[0]])
            pa, qa = p @ ax, q @ ax
            if pa.max() < qa.min() or qa.max() < pa.min():
                return False
    return True


def pose(L_T, a1, fold):
    """Hip lift a1 (thigh up from horizontal), knee folded `fold` rad from straight: J2, calf direction, toe."""
    t = np.array([math.cos(a1), math.sin(a1)])
    j2 = L_T * t
    ang = a1 - fold                                  # the calf's direction, from +u
    c = np.array([math.cos(ang), math.sin(ang)])
    return j2, c, j2 + CALF_REACH * c


def max_fold_B(L_T, a1, up=False):
    """The most the knee folds in layout B (B2: up=True, the case pointing away from the foot) before the calf's case
    meets the thigh's (hip-lift) case."""
    best = None
    for fold in np.arange(0.0, math.pi, 0.005):
        j2, c, _ = pose(L_T, a1, fold)
        t = j2 / L_T
        if overlap(case(np.zeros(2), t), case(j2, -c if up else c)):
            return best
        best = fold
    return best


def loads(L_T, a1, fold, F):
    j2, c, toe = pose(L_T, a1, fold)
    return {"toe_u": toe[0], "height": -toe[1], "J1_Nm": F * abs(toe[0]) / 1000, "J2_Nm": F * abs(toe[0] - j2[0]) / 1000}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    F = W_N / 6
    a1 = 0.7
    rows = []
    # A: as built (thigh 50; the knee folds so the toe stands halfway between the axes: 2.47 rad, cad leg_home)
    dy = 0.5 * 50 * math.cos(a1)
    calf = -math.pi / 2 - math.asin(dy / CALF_REACH)
    foldA = a1 - calf
    rows.append(("A as built, thigh 50", 50, foldA, loads(50, a1, foldA, F)))
    for L_T in (40.0, 45.0, 50.0):
        f = max_fold_B(L_T, a1)
        rows.append((f"B knee servo in the calf, thigh {L_T:.0f}", L_T, f, loads(L_T, a1, f, F)))
    for L_T in (40.0, 50.0):                         # B2: its case clears the thigh's only once the knee folds far enough
        folds = np.arange(0.0, math.pi, 0.01)
        ok = [f for f in folds if not overlap(case(np.zeros(2), pose(L_T, a1, f)[0] / L_T), case(pose(L_T, a1, f)[0],
                                                                                              -pose(L_T, a1, f)[1]))]
        f_stand = a1 + math.pi / 2 + math.asin(0.5 * L_T * math.cos(a1) / CALF_REACH)   # the toe halfway, as A
        rows.append((f"B2 knee case up, thigh {L_T:.0f}", L_T, f_stand, loads(L_T, a1, f_stand, F)))
        print(f"  (B2, thigh {L_T:.0f}: the knee's case clears the thigh's from {math.degrees(min(ok)):.0f} to "
              f"{math.degrees(max(ok)):.0f} deg of fold: the leg cannot straighten past that)")
    print(f"{'layout':40s} {'knee fold':>10s} {'toe out':>8s} {'hip height':>10s} {'hip lift':>14s} {'knee':>14s}")
    for name, L_T, f, r in rows:
        print(f"{name:40s} {math.degrees(f):8.0f} deg {r['toe_u']:7.1f} {r['height']:9.1f}  "
              f"{r['J1_Nm']:.3f} N m {100 * r['J1_Nm'] / RATED_6V:3.0f}%  {r['J2_Nm']:.3f} N m {100 * r['J2_Nm'] / RATED_6V:3.0f}%")
    json.dump([{"layout": n, "thigh_mm": L, "knee_fold_deg": round(math.degrees(f), 1),
                **{k: round(v, 3) for k, v in r.items()}} for n, L, f, r in rows],
              open(HERE / "out" / "checks" / "leg_layouts.json", "w"), indent=1)

    fig, axs = plt.subplots(1, 4, figsize=(24, 7.5))
    for ax, (name, L_T, f, r) in zip(axs, [rows[0], rows[3], rows[4], rows[5]]):
        j2, c, toe = pose(L_T, a1, f)
        t = j2 / L_T
        thigh_cases = [case(np.zeros(2), t)] + ([case(j2, -t)] if name.startswith("A") else [])
        calf_cases = [] if name.startswith("A") else [case(j2, -c if name.startswith("B2") else c)]
        for poly in thigh_cases:
            ax.add_patch(Polygon(poly, closed=True, fc="#2b2b2e", ec="k", alpha=0.9))
        for poly in calf_cases:
            ax.add_patch(Polygon(poly, closed=True, fc="#2b2b2e", ec="#d0502a", lw=2, alpha=0.9))
        ax.plot([0, j2[0]], [0, j2[1]], "-", color="#d0502a", lw=6, alpha=0.45, solid_capstyle="round")
        ax.plot([j2[0], toe[0]], [j2[1], toe[1]], "-", color="#d0502a", lw=6, alpha=0.45, solid_capstyle="round")
        for p in (np.zeros(2), j2):
            ax.add_patch(Circle(p, 8.0, fc="#8a8d92", ec="k"))
        ax.plot([-40, 150], [toe[1], toe[1]], "k-", lw=1)
        ax.text(0, -12, "J1", ha="center", va="top", fontsize=10)
        ax.text(j2[0], j2[1] + 11, "J2", ha="center", fontsize=10)
        ax.set_title(f"{name}\nknee folded {math.degrees(f):.0f} deg: toe {r['toe_u']:.0f} mm out from J1; "
                     f"hip lift {100 * r['J1_Nm'] / RATED_6V:.0f}%, knee {100 * r['J2_Nm'] / RATED_6V:.0f}% of rating",
                     fontsize=10)
        ax.set_xlim(-45, 150); ax.set_ylim(-105, 95); ax.set_aspect("equal"); ax.grid(alpha=0.2)
    fig.suptitle("The middle leg from the front, J1 at the origin (mm): dark, the servo cases on the leg's mid-plane; "
                 "red line, the links; red-edged, the knee case riding in the calf", fontsize=11)
    fig.tight_layout()
    out = HERE / "out" / "pictures" / "leg_layouts.png"
    fig.savefig(out, dpi=80)
    print(out)


if __name__ == "__main__":
    main()
