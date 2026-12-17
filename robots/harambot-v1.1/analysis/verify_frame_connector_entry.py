"""Focused measurements for the extended hip-yaw connector access recess.

Uses the robot-local CAD Python, without a design-check runner. Only frame material is removed;
the fixed cable routes and all other parts must keep their geometry.
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "analysis"))
import mico_robot as mr
import part_data
import verify_frame_cable_recesses as recess

OUT = BASE / "out_frame_connector_entry"


def same_material(a, b):
    return abs(a.cut(b).Volume) < 1e-3 and abs(b.cut(a).Volume) < 1e-3


def preview(before, robot):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/harambot-connector-entry-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    models = [{p["name"]: p for p in r.parts if not p["body"].deleted} for r in (before, robot)]
    guide = robot.frame_cable_routes[0]
    crop = mr.mk_box(17, 44, 5, 25, 159, 176).shape
    names = [recess.FRAME, recess.CRADLE, next(n for n in models[1] if n.startswith("Servo 14 "))]
    shapes = [m[recess.FRAME]["body"].shape.common(crop) for m in models]
    floor_z = guide["plate_z"] + mr.FRAME_CABLE_DEPTH
    for model in models:
        floors = []
        for face in model[recess.FRAME]["body"].shape.Faces:
            b = face.optimalBoundingBox(False, False)
            if abs(b.ZMin - floor_z) < 1e-6 and abs(b.ZMax - floor_z) < 1e-6:
                face = face.copy(); face.translate(mr.v(0, 0, -.002)); floors.append(face)
        shapes.append(mr.Part.makeCompound(floors).common(crop))
    shapes += [models[1][n]["body"].shape.common(crop) for n in names[1:]]
    shapes += [guide["plug"]]
    meshes = part_data.part_data(shapes, .06)
    fig = plt.figure(figsize=(10, 5.6), facecolor="#f5f6f8")
    light = np.array([.3, .5, -1.0]); light /= np.linalg.norm(light)
    colors = [( .63, .66, .71), (.25, .68, .73), (.31, .33, .36), (.12, .13, .15), (.35, .60, .83)]
    for i, title in enumerate(("Before · narrow entry", "After · recess extended into frame")):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.set(xlim=(17, 44), ylim=(5, 25), zlim=(159, 176))
        ax.set_box_aspect((27, 20, 17))
        ax.set_proj_type("ortho"); ax.view_init(elev=-62, azim=28)
        ax.set_axis_off(); ax.set_facecolor("#f5f6f8")
        faces, shades = [], []
        for mesh, color in zip([meshes[i], meshes[i + 2], *meshes[4:]], colors):
            triangles = mesh["pts"][mesh["tris"]]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
            shade = .5 + .5 * np.abs(normals @ light)
            faces.append(triangles)
            shades.append(np.c_[np.asarray(color)[None] * shade[:, None], np.ones(len(shade))])
        ax.add_collection3d(Poly3DCollection(np.concatenate(faces), facecolors=np.concatenate(shades),
                                            linewidths=0, antialiased=False, rasterized=True))
        fig.text(.25 + i * .5, .80, title, ha="center", fontsize=12)
    fig.suptitle("Harambot v1.1 · connector access at the cable channel", fontsize=16, y=.96)
    fig.text(.5, .10, "Cyan: recessed area   ·   Blue: nominal plug   ·   Cable hidden to show access", ha="center", fontsize=10)
    fig.text(.5, .05, "Both sides retain the 1.5 mm roof and full-thickness screw seats.", ha="center", fontsize=10)
    fig.subplots_adjust(left=.01, right=.99, top=.72, bottom=.14, wspace=.02)
    path = OUT / "connector_entry_before_after.png"
    fig.savefig(path, dpi=170, facecolor=fig.get_facecolor()); plt.close(fig)
    print("PREVIEW", path, flush=True)


def verify(baseline):
    OUT.mkdir(exist_ok=True)
    robot = mr.build()
    with baseline.open("rb") as f:
        before = pickle.load(f)
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    old = {p["name"]: p for p in before.parts if not p["body"].deleted}
    assert set(parts) == set(old)
    rows = []
    for previous, guide in zip(before.frame_cable_routes, robot.frame_cable_routes):
        sign = 1 if guide["side"] == "L" else -1
        lo, hi = recess.bounds(guide["pocket"])
        inboard = lo[0] if sign > 0 else -hi[0]
        assert abs(abs(guide["socket"][0]) - inboard - 8) < 1e-6
        assert abs(hi[1] - lo[1] - 12) < 1e-6
        assert abs(hi[2] - guide["plate_z"] - 1.5) < 1e-6
        assert same_material(guide["cable"].shape, previous["cable"].shape), "cable route changed"
        assert same_material(guide["plug"], previous["plug"]), "nominal plug position changed"
        assert same_material(guide["groove"], previous["groove"]), "narrow track changed"
        connected = guide["pocket"].fuse(guide["groove"])
        assert connected.isValid() and len(connected.Solids) == 1, "entry disconnected from cable channel"
        rows.append(dict(side=guide["side"], inboard_overlap_mm=8, width_mm=12,
                         pocket_length_mm=float(hi[0] - lo[0]), depth_mm=1.5, roof_mm=1.5,
                         channel_connected=True, cable_and_plug_unchanged=True))
    unchanged = 0
    for name, part in parts.items():
        if name == recess.FRAME:
            continue
        a, b = part["body"].shape, old[name]["body"].shape
        if not (np.isclose(a.Volume, b.Volume, atol=1e-3, rtol=1e-8)
                and np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-6, rtol=0)):
            assert same_material(a, b), ("part changed outside the frame", name)
        unchanged += 1
    (OUT / "entry.json").write_text(json.dumps(dict(source_build_key=mr.build_key(), entries=rows,
        unchanged_other_parts=unchanged, motion_regression="no material added; both fixed cable routes unchanged"), indent=2))
    print(f"PASS: two extended, connected entry pockets; {unchanged} other parts and both cable routes unchanged.", flush=True)
    recess.OUT = OUT
    recess.verify(baseline, do_motion=False)
    preview(before, robot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    verify(parser.parse_args().baseline)
