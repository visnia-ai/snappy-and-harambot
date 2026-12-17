"""Concepts for the hip and shoulder: where the yaw servo (J0) rides and how the part from it to the next joint is built,
with its cable (2026-10-20; the user: the parts joining J0 and J1, of the legs and the arms, and their cables, are
still too complex; try J0 under the body, beside it, a Sesame-like top shield...). Concept geometry at the HD-1910's
real size (case 34 x 20 x 23, shaft 9.5 from one end, horn and rear disc dia 16 x 3; cad/crab_hd1910.py), printed parts
as plain plates; for each printed part the support it needs in its best way up (checks/printability.py's measure) and
whether one print serves both sides (the part equal to its mirror image across the limb's plane).

Leg frame: x forward, y outward, z up; J0's axis at x = y = 0, z = 0 its horn's face in the built layout. The middle
leg's hip-lift servo (J1) rides in the thigh, as built (the user, 2026-10-20: J1 and J2 stay a pair in the thigh).

    .venv/bin/python robots/crab-hd1910-hang/analysis/j0_concepts.py   -> out/pictures/j0_concepts_legs.png, a table on stdout
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1]))

S_NEAR, S_FAR, S_HW, S_T, DH, DR = 9.5, 24.5, 10.0, 23.0, 3.0, 8.0
POD, W, G, CABLE_R = 11.8, 3.0, 0.2, 1.2
THIGH_UP = math.radians(40)            # the thigh rises 0.7 rad, as built
WALL_Y = 23.0                          # the body's side wall, outward of a middle leg's yaw axis (shell 128 wide)
PLATES = ((1.0, 3.0), (26.0, 28.0))    # the body's bottom and top plates, z
SHELL_TOP = 58.0
HORN_FACE_X = S_T / 2 + DH             # a servo centred on x = 0: its horn's face at +14.5, its rear disc's at -17.5
ARM_H = (HORN_FACE_X + G + 2.0, HORN_FACE_X + G + 2.0 + W)              # a yoke's horn arm (on a 2 mm ring), x
ARM_D = (-(HORN_FACE_X + 6.0 + G + W), -(HORN_FACE_X + 6.0 + G))       # its rear arm, 6 mm off the disc (plugs, cable)


# ---------------------------------------------------------------- geometry helpers (build123d)
def _plane(axis, a0):
    from build123d import Plane
    if axis == "x":                                    # local (u, v) = (y, z)
        return Plane(origin=(a0, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
    if axis == "y":                                    # local (u, v) = (z, x)
        return Plane(origin=(0, a0, 0), x_dir=(0, 0, 1), z_dir=(0, 1, 0))
    return Plane(origin=(0, 0, a0), x_dir=(1, 0, 0), z_dir=(0, 0, 1))  # local (u, v) = (x, y)


def hull_prism(axis, span, circles):
    """The convex hull of circles (u, v, r) in the plane across `axis`, from span[0] to span[1] along it."""
    from build123d import Polygon, extrude
    from scipy.spatial import ConvexHull
    pts = np.vstack([np.c_[u + r * np.cos(t), v + r * np.sin(t)] for (u, v, r) in circles
                     for t in [np.linspace(0, 2 * np.pi, 40, endpoint=False)]])
    h = pts[ConvexHull(pts).vertices]
    return _plane(axis, span[0]) * extrude(Polygon(*[tuple(p) for p in h]), span[1] - span[0])


def cyl(axis, span, u, v, r):
    return hull_prism(axis, span, [(u, v, r)])


def box(x0, x1, y0, y1, z0, z1):
    from build123d import Box, Pos
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def servo(p, n, l):
    """(case, horn, disc) of a servo whose horn's outer face is at p, its shaft along n out of the horn, its case
    reaching along l to the far end."""
    from build123d import Box, Cylinder, Location, Plane
    p, n, l = (np.asarray(v, float) for v in (p, n, l))
    m = np.cross(n, l)
    c = p - n * (DH + S_T / 2) + l * ((S_FAR - S_NEAR) / 2)
    case = Location(Plane(origin=tuple(c), x_dir=tuple(l), z_dir=tuple(n))) * Box(S_NEAR + S_FAR, 2 * S_HW, S_T)
    horn = Location(Plane(origin=tuple(p - n * DH / 2), x_dir=tuple(l), z_dir=tuple(n))) * Cylinder(DR, DH)
    disc = Location(Plane(origin=tuple(p - n * (DH + S_T + DH / 2)), x_dir=tuple(l), z_dir=tuple(n))) * Cylinder(DR, DH)
    return case, horn, disc


def tube(pts, r=CABLE_R):
    """A cable through points (straight runs, round joints): a trimesh."""
    import trimesh
    parts = []
    pts = [np.asarray(p, float) for p in pts]
    for a, b in zip(pts, pts[1:]):
        if np.linalg.norm(b - a) > 1e-6:
            parts.append(trimesh.creation.cylinder(radius=r, segment=[a, b], sections=12))
    for p in pts[1:-1]:
        parts.append(trimesh.creation.icosphere(subdivisions=1, radius=r).apply_translation(p))
    return trimesh.util.concatenate(parts)


def thigh_j1(j1):
    """The thigh's J1 servo (case along the thigh, rising THIGH_UP outward), its horn facing +x."""
    return servo((HORN_FACE_X, j1[0], j1[1]), (1, 0, 0), (0, math.cos(THIGH_UP), math.sin(THIGH_UP)))


def yoke_arms(j1, root):
    """A yoke's two arms (horn side, disc side) from a root outline (circles (y, z, r)) to pods round J1, with the
    horn arm's ring and the rear arm's boss down to the horn and the disc."""
    y1, z1 = j1
    arms = []
    for span in (ARM_H, ARM_D):
        arms.append(hull_prism("x", span, root + [(y1, z1, POD)]))
    ring = cyl("x", (HORN_FACE_X + G, ARM_H[0] + 0.01), y1, z1, DR)
    boss = cyl("x", (ARM_D[1] - 0.01, -(HORN_FACE_X + G)), y1, z1, DR)
    return arms[0] + arms[1] + ring + boss


# ---------------------------------------------------------------- the concepts
def concept_A():
    """As built: J0 in the body, its horn down under the bottom plate; the coxa a plate under the horn and a yoke's two
    arms down to J1 (30 out, 16.5 down). The cable down through a hole in the bottom plate and the coxa's arc slot."""
    j1 = (30.0, -16.5)
    j0 = servo((0, 0, 0), (0, 0, -1), (-1, 0, 0))
    plate = hull_prism("z", (-G - W, -G), [(0, 0, 16.2), (ARM_D[0] + 3, 4, 3), (ARM_H[1] - 3, 4, 3), (ARM_D[0] + 3, 12, 3),
                                           (ARM_H[1] - 3, 12, 3)])
    from build123d import Box
    coxa = plate + yoke_arms(j1, [(-2.0, -G - W / 2, W / 2), (14.0, -G - W / 2, W / 2)])
    cable = tube([(0, 12.4, 12), (0, 12.4, -5.0), (ARM_D[1] + 2.5, 12.4, -5.0), (ARM_D[1] + 2.5, 22, -12),
                  (ARM_D[1] + 2.5, j1[0] - 10.0, j1[1] - 3.0)])
    return {"servos": [j0, thigh_j1(j1)], "printed": {"coxa": coxa}, "cable": cable, "j1": j1, "body": "inside",
            "note": "the cable through a 3.6 mm hole and a closed arc slot: its plug passes neither"}


def concept_B():
    """A with the cable's way opened: the bottom plate's hole wide enough for the plug, the coxa's slot run out to its
    edge (the cable slides in sideways before the coxa goes on), and a groove under the plate to the rear arm."""
    c = concept_A()
    j1 = c["j1"]
    # the arc slot runs out to the plate's back edge: drawn as the plate with an open notch
    plate = hull_prism("z", (-G - W, -G), [(0, 0, 16.2), (ARM_D[0] + 3, 4, 3), (ARM_H[1] - 3, 4, 3), (ARM_D[0] + 3, 12, 3),
                                           (ARM_H[1] - 3, 12, 3)])
    notch = box(-1.8, 1.8, 10.6, 20.0, -5, 1)
    coxa = (plate - notch) + yoke_arms(j1, [(-2.0, -G - W / 2, W / 2), (14.0, -G - W / 2, W / 2)])
    c.update(printed={"coxa": coxa}, note="the plug passes a 9 x 5.5 opening in the bottom plate; the cable slides into "
                                          "the coxa's open slot before the coxa is screwed on")
    return c


def concept_C():
    """Sesame's top shield: J0's horn up through the top plate; the hip a cap on the horn, over the body's corner,
    with the yoke's two arms down outside the body's side to J1, which rides higher (beside the body's lower third).
    The cable leaves the body under the cap and runs inside it and down the rear arm: covered all the way."""
    j1 = (WALL_Y + 2.0 + POD + 1.0, 6.0)
    j0 = servo((0, 0, PLATES[1][0] + DH), (0, 0, 1), (-1, 0, 0))
    zc = (PLATES[1][0] + DH + G, PLATES[1][0] + DH + G + W)
    cap = hull_prism("z", zc, [(0, 0, 16.2), (ARM_D[0] + 3, j1[0] - 6, 3), (ARM_H[1] - 3, j1[0] - 6, 3)])
    zm = (zc[0] + zc[1]) / 2
    arms = yoke_arms(j1, [(WALL_Y + 2.0, zm, W / 2), (j1[0] - 6.0, zm, W / 2)])
    cable = tube([(0, 12.4, 8), (0, 12.4, zc[0] - 2.0), (ARM_D[1] + 2.5, 18.0, zc[0] - 2.0), (ARM_D[1] + 2.5, WALL_Y + 4.0, zc[0] - 2.0),
                  (ARM_D[1] + 2.5, WALL_Y + 4.0, j1[1] + 12.0), (ARM_D[1] + 2.5, j1[0] - 10.0, j1[1] + 3.0)])
    return {"servos": [j0, thigh_j1(j1)], "printed": {"cap": cap + arms}, "cable": cable, "j1": j1, "body": "inside, horn up",
            "note": "the cap's arms swing round the yaw axis outside the body's wall: the wall needs a recess round each "
                    "hip, or the yaw's range shrinks"}


def concept_D():
    """A hanging hip: J0's case rides in the coxa, its horn up and bolted under the bottom plate (the body holds
    only the horn); the coxa a tray under the case (4 x M2 into its rear-face holes) whose yoke arms rise to J1. J0's
    and J1's cables stay inside the tray; only the hub's cable crosses the yaw, in a loop round the horn."""
    j1 = (S_FAR + 2.0 + POD + 2.0, -14.5)
    j0 = servo((0, 0, 0), (0, 0, 1), (0, 1, 0))
    zf = (-(DH + S_T) - G - 2.0, -(DH + S_T) - G)
    floor = hull_prism("z", zf, [(ARM_D[0] + 3, -S_NEAR + 1, 3), (ARM_H[1] - 3, -S_NEAR + 1, 3), (ARM_D[0] + 3, S_FAR, 3),
                                 (ARM_H[1] - 3, S_FAR, 3)]) - cyl("z", (zf[0] - 1, zf[1] + 1), 0, 0, DR + 0.6)
    zm = (zf[0] + zf[1]) / 2
    arms = yoke_arms(j1, [(-S_NEAR + 1, zm, 1.0), (S_FAR, zm, 1.0)])
    cable = tube([(0, -12.4, 4), (0, -12.4, -10), (-12.4, -6, -14), (-12.4, 6, -22), (ARM_D[1] + 2.5, 12, -24),
                  (ARM_D[1] + 2.5, j1[0] - 10.0, j1[1] - 3.0)])
    return {"servos": [j0, thigh_j1(j1)], "printed": {"tray": floor + arms}, "cable": cable, "j1": j1, "body": "under",
            "note": "the body holds 4 horn plates instead of 4 servos; J0's 21 g turns with the leg"}


def concept_E():
    """J0 beside the body: its case outside the side wall in a pod (horn down), the coxa a short yoke under it. The
    body's middle loses the six servo bays but each hip needs a pod: one more part per leg."""
    j1 = (30.0, -16.5)
    j0 = servo((0, 0, 0), (0, 0, -1), (-1, 0, 0))
    pod = (box(-S_FAR - 2, S_NEAR + 2, -S_HW - 2, S_HW + 2, 0, DH + S_T + 2)
           - box(-S_FAR - G, S_NEAR + G, -S_HW - G, S_HW + G, -1, DH + S_T + G) - cyl("z", (-1, 50), 0, 0, DR + 0.6))
    plate = hull_prism("z", (-G - W, -G), [(0, 0, 16.2), (ARM_D[0] + 3, 4, 3), (ARM_H[1] - 3, 4, 3)])
    coxa = plate + yoke_arms(j1, [(-2.0, -G - W / 2, W / 2), (10.0, -G - W / 2, W / 2)])
    cable = tube([(0, -12.4, 20), (0, -12.4, -5.0), (ARM_D[1] + 2.5, -6, -5.0), (ARM_D[1] + 2.5, j1[0] - 10.0, j1[1] - 3.0)])
    return {"servos": [j0, thigh_j1(j1)], "printed": {"pod": pod, "coxa": coxa}, "cable": cable, "j1": j1, "body": "beside",
            "wall": -(S_HW + 2.0 + 1.0),
            "note": "the body 2 x 24 mm narrower inside, but the Pi 3 A+ (65 x 56), the battery and the hub must still fit"}


CONCEPTS = [("A", "as built", concept_A), ("B", "as built, cable way opened", concept_B),
            ("C", "Sesame top shield (horn up)", concept_C), ("D", "hanging hip (case in the coxa)", concept_D),
            ("E", "J0 in a pod beside the body", concept_E)]


# ---------------------------------------------------------------- measures
def best_support(solid):
    from checks.common import to_mesh
    from checks.printability import ORIENT, support_area
    m = to_mesh(solid, 0.08, 0.3)
    best = min(((support_area(m, R)[0], k) for k, R in ORIENT.items()), key=lambda t: t[0])
    return best, m


def mirror_same(solid):
    """Whether the part equals its mirror image across the plane y-z through its own middle (front/back): one print for
    the left and the right legs (turned round) instead of a mirrored pair."""
    from build123d import Plane, mirror
    bb = solid.bounding_box()
    xm = (bb.min.X + bb.max.X) / 2
    mir = mirror(solid, about=Plane(origin=(xm, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)))
    diff = (solid - mir).volume + (mir - solid).volume
    return diff < 0.02 * solid.volume


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh

    from checks.common import to_mesh
    from checks.pictures import _scene, render
    rows = []
    fig, axs = plt.subplots(len(CONCEPTS), 2, figsize=(13, 5.0 * len(CONCEPTS)))
    for i, (key, title, fn) in enumerate(CONCEPTS):
        c = fn()
        items = []
        body = []
        wall = c.get("wall", WALL_Y)
        for (z0, z1) in PLATES:
            body.append(box(-45, 45, -60, wall, z0, z1))
        shell = box(-45, 45, -60, wall + 2, 0, SHELL_TOP) - box(-46, 46, -61, wall, -1, SHELL_TOP - 2)
        for b in body + [shell]:
            items.append(("body", to_mesh(b, 0.1, 0.4), (0.75, 0.76, 0.78, 0.25), "a"))
        for (case, horn, disc) in c["servos"]:
            items.append(("case", to_mesh(case, 0.1, 0.4), (0.16, 0.16, 0.18, 1.0), "a"))
            for s in (horn, disc):
                items.append(("horn", to_mesh(s, 0.1, 0.4), (0.55, 0.57, 0.60, 1.0), "a"))
        parts = []
        for name, sol in c["printed"].items():
            (sup, up), m = best_support(sol)
            same = mirror_same(sol)
            parts.append({"part": name, "support_mm2": round(sup), "best_up": up, "volume_cm3": round(sol.volume / 1000, 1),
                          "one_print_both_sides": same})
            items.append((name, m, (0.88, 0.45, 0.22, 1.0), "a"))
        items.append(("cable", c["cable"], (0.05, 0.05, 0.05, 1.0), "a"))
        rows.append({"concept": key, "title": title, "j1_yz_mm": c["j1"], "parts": parts, "note": c["note"]})
        sc = _scene(items, {"a": np.eye(4)})
        for j, view in enumerate(((150, -22), (180, -4))):
            img = render(sc, views={"v": view}, size=(640, 420), distance=0.19, lookat=(0.0, 0.012, -0.002))["v"]
            ax = axs[i, j]
            ax.imshow(img); ax.axis("off")
            if j == 0:
                ax.set_title(f"{key}: {title}", fontsize=12, loc="left")
            else:
                ax.set_title("from the front: the body on the left, the leg going off to the right", fontsize=9,
                             loc="left")
    fig.tight_layout()
    out = HERE / "out" / "pictures" / "j0_concepts_legs.png"
    fig.savefig(out, dpi=70)
    (HERE / "out" / "checks" / "j0_concepts.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['concept']} {r['title']:42s} J1 at y {r['j1_yz_mm'][0]:.0f}, z {r['j1_yz_mm'][1]:+.0f}")
        for p in r["parts"]:
            print(f"     {p['part']:6s} {p['volume_cm3']:5.1f} cm3, support {p['support_mm2']:4d} mm2 ({p['best_up']} up), "
                  f"one print both sides: {p['one_print_both_sides']}")
        print(f"     {r['note']}")
    print(out)


if __name__ == "__main__":
    main()
