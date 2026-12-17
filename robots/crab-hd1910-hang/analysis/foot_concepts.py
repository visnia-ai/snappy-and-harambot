"""Three ways to end a calf in a grippy foot, side by side, whole and cut in half (a concept for the user's review,
2026-10-17; the dimensions are first guesses to settle with test prints):

- A, today's: a 3M Bumpon SJ5303 stuck in a printed cup at the blade's end (the cup is wider than the blade);
- B, a TPU toe (printed Bambu TPU 90A, the nearest printable to a moulded silicone tip): the
  PLA blade ends in a stub with a barb, the toe pushes on over it and carries on the blade's taper to a round end;
- C, the Bumpon recessed: the blade swells smoothly to a round end with the Bumpon 3 mm deep in it, 2 mm proud.

All three reach as far as A (the foot's lowest point 97 mm from the knee).

    .venv/bin/python robots/crab-hd1910-hang/analysis/foot_concepts.py      -> out/pictures/foot_concepts.png
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "cad"))
sys.path.insert(0, str(HERE.parents[1]))
PICS = HERE / "out" / "pictures"

PLA_C = (0.93, 0.42, 0.24, 1)          # the limbs' orange
PAD_C = (0.16, 0.16, 0.17, 1)          # the Bumpon, the TPU toe
TIP = 97.0                             # the foot's lowest point from the knee axis (today's: pad base 91.9 + 5.1)


def section(y, w, h, r, zc=0.0):
    from build123d import Plane, RectangleRounded
    return Plane(origin=(0, y, zc), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * RectangleRounded(w, h, r)


def loft_y(secs):
    from build123d import loft
    return loft([section(*s) for s in secs])


def box(x0, x1, y0, y1, z0, z1):
    from build123d import Box, Pos
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def concepts():
    import hardware as hw
    out = {}
    upper = [(72.0, 13.0, 10.0, 4.8), (80.0, 11.4, 9.8, 4.7)]
    # A: today's blade, cup and Bumpon
    base = np.array([0.0, 91.9, 0.0])
    blade = loft_y(upper + [(87.0, 10.5, 9.5, 4.6), (90.5, 10.5, 9.5, 4.6)]) + hw.bumpon_seat(base, (0, 1, 0), "SJ5303")
    pad, _ = hw.bumpon(base, (0, 1, 0), "SJ5303")
    out["A  Bumpon in a cup (today)"] = [(blade, PLA_C), (pad, PAD_C)]
    # B: a stub with a barb; the TPU toe over it, its end a half-ellipsoid
    stub = loft_y([(80.0, 7.6, 6.8, 3.2), (89.0, 7.2, 6.4, 3.0)]) + loft_y([(85.0, 7.4, 6.6, 3.1), (86.2, 8.2, 7.4, 3.5),
                                                                          (86.6, 7.4, 6.6, 3.1)])
    blade_b = loft_y(upper) + stub
    from build123d import Pos, Sphere, scale
    y_cap = 93.0
    body = loft_y([(80.0, 11.4, 9.8, 4.7), (88.0, 10.6, 9.4, 4.6), (y_cap, 9.6, 8.6, 4.25)])
    cap = Pos(0, y_cap, 0) * scale(Sphere(1.0), by=(4.8, TIP - y_cap, 4.3))        # its round end, out to the tip
    toe = (body + (cap & box(-20, 20, y_cap, 120, -20, 20))) - stub
    out["B  printed TPU toe on a barbed stub"] = [(blade_b, PLA_C), (toe, PAD_C)]
    # C: the blade swells to a round end; the Bumpon 3.1 mm deep, 2 mm proud
    face_y = TIP - 2.0
    floor_y = face_y - 3.1
    blade_c = loft_y(upper + [(88.0, 12.4, 11.6, 5.6), (face_y, 13.8, 13.8, 6.85)])
    blade_c = blade_c - hw.cylinder_along((0, floor_y, 0), (0, 1, 0), 5.75, 8.0)
    pad_c, _ = hw.bumpon(np.array([0.0, floor_y, 0.0]), (0, 1, 0), "SJ5303")
    out["C  Bumpon recessed in a swelled end"] = [(blade_c, PLA_C), (pad_c, PAD_C)]
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    from checks.common import to_mesh
    from checks.pictures import _scene

    cs = concepts()
    PICS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(cs), figsize=(4.2 * len(cs), 7.6), facecolor="white")
    for col, (title, parts) in enumerate(cs.items()):
        for row, cut in enumerate((False, True)):
            items, Tw = [], {"tip": np.eye(4)}
            for k, (sol, rgba) in enumerate(parts):
                s = sol & box(0, 40, 0, 200, -40, 40) if cut else sol
                items.append((f"p{k}", to_mesh(s), rgba, "tip"))
            model = _scene(items, Tw)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            ren = mujoco.Renderer(model, 560, 480)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (0.0, 0.0875, 0.0)
            cam.distance, cam.azimuth, cam.elevation = 0.05, 0.0 if cut else 215.0, -5.0 if cut else -25.0
            ren.update_scene(data, camera=cam)
            ax = axes[row, col]
            ax.imshow(ren.render())
            ax.set_axis_off()
            if row == 0:
                ax.set_title(title, fontsize=11)
            else:
                ax.set_title("cut in half", fontsize=9, color="0.4")
    fig.suptitle("Calf tip: three foot concepts (each reaches 97 mm from the knee)", fontsize=12)
    fig.tight_layout()
    fig.savefig(PICS / "foot_concepts.png", dpi=110)
    print(PICS / "foot_concepts.png")


if __name__ == "__main__":
    main()
