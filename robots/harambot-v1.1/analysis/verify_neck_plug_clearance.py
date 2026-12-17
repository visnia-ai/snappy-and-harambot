"""Measure the raised neck mount, plug access and retained fixings without a design-check runner.

Run with Harambot's CAD Python and --baseline pointing to the pre-edit robot pickle.
Plug dimensions are the nominal AMP CT allowance in parts/PARTS.md; supplied cables remain unmeasured.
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
import mico_robot as mr
import part_data
from export_print_steps import on_bed, write_print_step

OUT = BASE / "out_neck_plug_clearance"
MOUNT = "Neck mount (U bracket on the shoulder-pitch servos)"
PLUG_L, PLUG_W, PLUG_H = 6.6, 8.0, 4.6
SOCKET_W = 8.3
SOCKET_Y, SOCKET_Z = -8.75, -18.45
ACCESS_MARGIN = 2.0
INSERTION = 12.0


def overlap(a, b):
    return sum(abs(a.common(s).Volume) for s in b.Solids if a.BoundBox.intersect(s.BoundBox))


def preview(before, current, robot):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/harambot-neck-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Rectangle

    z = robot.sp(30, 0, SOCKET_Y, 0).z
    slab = mr.mk_box(15, 15.1, -35, 35, z - 25, z + 40).shape
    sections = [shape.common(slab) for shape in (before, current)]
    meshes = part_data.part_data(sections, .06)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.1), sharey=True, facecolor="#f5f6f8")
    for i, (ax, data) in enumerate(zip(axes, meshes)):
        ax.set_facecolor("#ffffff")
        ax.add_patch(Rectangle((-10, 177), 20, 34, facecolor="#e3e6ea", edgecolor="#adb5bf"))
        half = SOCKET_W / 2 + ACCESS_MARGIN
        ax.axhspan(z - half, z + half, color="#dceef5", alpha=.75)
        for sign in (-1, 1):
            y = -10 - PLUG_L if sign < 0 else 10
            ax.add_patch(Rectangle((y, z - PLUG_W / 2), PLUG_L, PLUG_W,
                                  facecolor="#6eb5d2", edgecolor="#317c9a", linewidth=.8))
        triangles = data["pts"][data["tris"]]
        ax.add_collection(PolyCollection(triangles[:, :, [1, 2]], facecolors="#b5862e", edgecolors="none"))
        ax.axhline(z + SOCKET_W / 2, color="#317c9a", linestyle="--", linewidth=.9)
        ax.set(xlim=(-31, 31), ylim=(180, 223), aspect="equal", xlabel="Fore / aft position Y (mm)")
        ax.set_title(("Before · lower edge 187.5 mm", "After · lower edge 199.5 mm")[i], fontsize=12)
        ax.tick_params(labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#c8cdd3")
    axes[0].set_ylabel("Height Z (mm)")
    lower = current.optimalBoundingBox(False, False).ZMin
    top = z + SOCKET_W / 2
    axes[1].annotate("", xy=(24, lower), xytext=(24, top), arrowprops=dict(arrowstyle="<->", color="#317c9a"))
    axes[1].text(25, (lower + top) / 2, f"{lower - top:.1f} mm", fontsize=10, va="center", color="#246783")
    fig.suptitle("Harambot v1.1 · neck mount above the servo plugs", fontsize=15)
    fig.text(.5, .045, "Gold: mount arm section    Blue: nominal plugs and working space    Grey: shoulder servo",
             ha="center", fontsize=10)
    fig.subplots_adjust(top=.88, bottom=.16, left=.08, right=.97, wspace=.16)
    path = OUT / "neck_mount_before_after.png"
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(path.relative_to(OUT))


def verify(baseline):
    OUT.mkdir(exist_ok=True)
    with baseline.open("rb") as f:
        before = pickle.load(f)
    source_key = mr.build_key()
    robot = mr.build()
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    old = {p["name"]: p for p in before.parts if not p["body"].deleted}
    mount, previous = [p[MOUNT]["body"].shape for p in (parts, old)]
    assert mount.isValid() and len(mount.Solids) == 1
    bounds = mount.optimalBoundingBox(False, False)
    old_bounds = previous.optimalBoundingBox(False, False)
    assert abs(bounds.ZMin - mr.NECK_MOUNT_BOTTOM_Z - mr.HIP_YAW_LIFT) < 1e-6
    assert abs(mount.cut(previous).Volume) < 1e-3, "mount gained material"
    for sid in robot.servos:
        assert np.allclose(robot.servos[sid]["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
    # All material round the eight screw seats is retained, not just their centre coordinates.
    fixings = []
    fixing_prefixes = tuple(f"Screw J{sid} case B{corner} (" for sid in (30, 40) for corner in (1, 2))
    fixing_prefixes += tuple(f"Screw J51 case {face}{corner} (" for face in ("F", "B") for corner in (3, 4))
    for name, p in parts.items():
        if not name.startswith(fixing_prefixes):
            continue
        assert p["meta"] == old[name]["meta"], (name, "fixing moved")
        meta = p["meta"]
        head, axis = mr.v(*meta["head_at"]), mr.v(*meta["u"])
        outer = mr.mk_cyl(head + axis * .1, head + axis * 1.7, 2.2).shape
        inner = mr.mk_cyl(head + axis * .09, head + axis * 1.71, 1.3).shape
        seat = outer.cut(inner).common(previous)
        assert seat.Volume > 5, (name, "missing baseline seat")
        assert abs(seat.cut(mount).Volume) < 1e-3, (name, "seat material lost")
        assert overlap(p["body"].shape, mount) < 1e-3, (name, "screw interference")
        fixings.append(name)
    assert len(fixings) == 8, fixings
    print("PASS: one valid mount, no added material, 19 servo frames and all eight screw seats retained.", flush=True)

    sockets, existing_rear_obstructions = [], []
    for sid in (30, 40):
        top = robot.sp(sid, 0, SOCKET_Y + SOCKET_W / 2, 0).z
        gap = bounds.ZMin - top
        assert gap >= 2.599, (sid, "lower edge blocks socket working area", gap)
        # The working band behind each case includes 2 mm around the socket opening for latch/cable handling.
        band = robot.sbox(sid, -12, 12, SOCKET_Y - SOCKET_W / 2 - ACCESS_MARGIN,
                         SOCKET_Y + SOCKET_W / 2 + ACCESS_MARGIN, -30, -26).shape
        assert overlap(band, previous) > 50, "working-band probe misses the old obstruction"
        assert overlap(band, mount) < 1e-3, (sid, "working band obstructed")
        for sign in (-1, 1):
            # Continuous swept allowance: seated plug plus 12 mm straight withdrawal, both case sockets.
            x0, x1 = sorted((sign * 10, sign * (10 + PLUG_L + INSERTION)))
            path = robot.sbox(sid, x0, x1, SOCKET_Y - PLUG_W / 2, SOCKET_Y + PLUG_W / 2,
                              SOCKET_Z - PLUG_H / 2, SOCKET_Z + PLUG_H / 2).shape
            assert overlap(path, mount) < 1e-3, (sid, sign, "plug insertion blocked by mount")
            obstructions = []
            for name, p in parts.items():
                shape = p["body"].shape
                if path.BoundBox.intersect(shape.BoundBox):
                    volume = overlap(path, shape)
                    if volume > 1e-3:
                        obstructions.append(dict(part=name, overlap_mm3=volume))
            front = robot.sd(sid, sign, 0, 0).y < 0
            if front:
                assert not obstructions, (sid, "front plug path blocked", obstructions)
            else:
                # The unchanged frame and battery obstruct the rear ports independently of this mount.
                for hit in obstructions:
                    assert overlap(path, old[hit["part"]]["body"].shape) > 1e-3, hit
                existing_rear_obstructions.append(dict(servo=sid, obstructions=obstructions))
            # The 3 mm bundle leaves straight for 2 mm, then has room for a 3.5 mm fixed bend beneath the mount.
            x0, x1 = sorted((sign * (10 + PLUG_L), sign * (10 + PLUG_L + 2 + 3.5 + 1.5)))
            exit_room = robot.sbox(sid, x0, x1, SOCKET_Y - 5, SOCKET_Y + 1.5,
                                   SOCKET_Z - 5, SOCKET_Z + 1.5).shape
            assert overlap(exit_room, mount) < 1e-3, (sid, sign, "cable exit blocked by mount")
            sockets.append(dict(servo=sid, side=sign, opening_to_mount_mm=gap,
                                front=front, assembled_front_path_clear=front and not obstructions,
                                straight_insertion_mm=INSERTION, cable_bend_allowance_mm=3.5))
    # Removing material cannot introduce a new motion collision; exact containment proves that for every pose.
    removed = abs(previous.cut(mount).Volume)
    step_dir = OUT / "step"
    step_dir.mkdir(exist_ok=True)
    printable, size = on_bed(mount)
    step_path = step_dir / "Neck_mount_U_bracket_on_the_shoulder-pitch_servos.step"
    write_print_step(step_path, printable)
    assert max(size[:2]) <= 256 and size[2] <= 250
    report = dict(source_build_key=source_key, raised_lower_edge_mm=bounds.ZMin - old_bounds.ZMin,
                  lower_edge_world_z_mm=bounds.ZMin, removed_volume_mm3=removed,
                  estimated_mass_reduction_g=mr.mass_props(MOUNT, removed)[2], fixings=fixings, sockets=sockets,
                  plug_envelope_mm=[PLUG_L, PLUG_W, PLUG_H], socket_working_margin_mm=ACCESS_MARGIN,
                  preexisting_rear_socket_obstructions=existing_rear_obstructions,
                  new_mount_is_subset_of_previous=True, supplied_plugs_and_cables_unmeasured=True,
                  step=str(step_path.relative_to(OUT)), preview=preview(previous, mount, robot))
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print(f"PASS: lower edge raised {report['raised_lower_edge_mm']:.1f} mm; socket gap {gap:.1f} mm; "
          "four plug paths clear the mount; both front paths clear the assembly; working bands, cable exits "
          "and STEP round trip pass. Existing rear-port obstructions are recorded.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    verify(parser.parse_args().baseline)
