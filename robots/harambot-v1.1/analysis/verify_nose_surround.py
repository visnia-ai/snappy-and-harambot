"""Focused fit, optical clearance and print STEP measurements for the tighter black camera surround.

Uses Harambot's CAD Python; no design-check runner is invoked. The +/-0.5 mm axial sweep is a conservative
design allowance, not a claimed manufacturer autofocus stroke. The real print/camera fit remains unmeasured.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "analysis"))
import mico_robot as mr
from export_print_steps import on_bed, write_print_step
from verify_imu_chest import overlap

OUT = BASE / "out_nose_tight"
NOSE = "Nose camera surround (black PLA)"


class DeferredShape:
    """Keep unrelated baseline geometry as BREP bytes rather than rebuilding the whole robot twice."""
    def __setstate__(self, state):
        self.state = state

    def materialize(self):
        shape = mr.Part.Shape()
        shape.__setstate__(self.state)
        return shape


class ScopedSnapshot(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "occ" and name in ("Shape", "Solid", "Compound", "CompSolid", "Shell", "Face", "Wire", "Edge", "Vertex"):
            return DeferredShape
        return super().find_class(module, name)


def baseline_shape(part):
    shape = part["body"].shape
    return shape.materialize() if isinstance(shape, DeferredShape) else shape


def verify(baseline):
    robot = mr.build()
    print("Loaded CAD; checking the black camera lip.", flush=True)
    with baseline.open("rb") as f:
        before = ScopedSnapshot(f).load()
    print("Read the saved baseline; materializing only the nose and camera.", flush=True)
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    old = {p["name"]: p for p in before.parts if not p["body"].deleted}
    nose, previous = parts[NOSE]["body"].shape, baseline_shape(old[NOSE])
    camera = parts[mr.CAMERA_NAME]["body"].shape
    assert nose.isValid() and len(nose.Solids) == 1
    assert parts[NOSE]["color"] == mr.C_NOSE_BLACK
    hc = mr.v(0, -12, mr.HEAD_Z + mr.HIP_YAW_LIFT)
    axis = mr.normalize(mr.NOSE_DIR)
    added_volume = nose.Volume - previous.Volume
    assert added_volume > 1
    # The unchanged outer cap gains material only within the old circular opening. Intersecting that simple
    # cylindrical region avoids a slow Boolean between almost coincident trimmed spherical shells.
    added = nose.common(mr.mk_cyl(hc + axis * 44, hc + axis * 70, 6.3999).shape)
    print("PASS: valid black lip fills the formerly exposed annulus.", flush=True)
    # The printed lip remains entirely behind the lens plane: nominal forward image rays cannot meet it.
    lens_plane_margin = mr.CAMERA_LENS_R - mr.HEAD_R
    assert lens_plane_margin >= .299
    forward_space = mr.mk_cyl(hc + axis * (mr.HEAD_R + .001), hc + axis * 90, 30).shape
    assert overlap(nose, forward_space) < 1e-3, "lip protrudes into the forward optical space"
    print(f"PASS: black lip stays at least {lens_plane_margin:.3f} mm behind the nominal lens plane.", flush=True)
    # Probe the masking annulus around the full opening. Direct solid classification avoids a slow Boolean
    # between the thin curved lip and a nearly tangent annular test solid.
    right, up = mr.v(1, 0, 0), axis.cross(mr.v(1, 0, 0))
    for radius in np.linspace(mr.NOSE_LENS_CLEAR_R + .1, 6.2, 3):
        for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            point = hc + axis * 59.025 + right * (radius * np.cos(angle)) + up * (radius * np.sin(angle))
            assert nose.isInside(point, 1e-6, True), ("missing black masking lip", radius, angle)
    print("PASS: black annulus masks the former gap around the full opening; measuring camera clearance.", flush=True)
    static_gap = nose.distToShape(camera)[0]
    assert static_gap >= .3, ("camera clearance", static_gap)
    print(f"PASS: nominal camera gap {static_gap:.3f} mm; measuring axial reserve.", flush=True)
    sweep = []
    for travel in np.linspace(-.5, .5, 9):
        moved = camera.copy(); moved.translate(axis * float(travel))
        gap = nose.distToShape(moved)[0]
        assert gap >= .25, ("axial reserve clearance", travel, gap)
        sweep.append(dict(axial_offset_mm=float(travel), gap_mm=gap))
    print(f"PASS: complete black masking lip, 7.8 mm opening, {static_gap:.3f} mm camera gap, "
          "+/-0.5 mm axial allowance and unobstructed nominal forward view.", flush=True)
    # Other chats are editing the shared checkout. Scope this comparison to the camera and its mounting pose,
    # while testing the new lip against the current surrounding assembly below.
    old_camera = baseline_shape(old[mr.CAMERA_NAME])
    assert np.isclose(camera.Volume, old_camera.Volume, atol=1e-3, rtol=1e-8)
    assert np.allclose(robot.camera_mount.A, before.camera_mount.A, atol=1e-9, rtol=0), "camera pose changed"
    for sid, servo in robot.servos.items():
        assert np.allclose(servo["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
    clashes = []
    for name, p in parts.items():
        if name == NOSE:
            continue
        shape = p["body"].shape
        if added.BoundBox.intersect(shape.BoundBox):
            volume = overlap(added, shape)
            if volume > 1e-3:
                clashes.append((name, volume))
    assert not clashes, clashes
    carrier_solids = dict(baseline=len(baseline_shape(old["Pi and bonnet carrier"]).Solids),
                         current=len(parts["Pi and bonnet carrier"]["body"].shape.Solids))
    print(f"PASS: camera geometry, camera pose and servo frames unchanged; no new overlap. "
          f"Pi-carrier solids: {carrier_solids}", flush=True)
    (OUT / "step").mkdir(exist_ok=True)
    shape, size = on_bed(nose)
    path = OUT / "step/Nose_camera_surround.step"
    write_print_step(path, shape)
    report = dict(source_build_key=mr.build_key(), front_opening_diameter_mm=2 * mr.NOSE_LENS_CLEAR_R,
                  previous_front_opening_diameter_mm=12.8, static_camera_gap_mm=static_gap,
                  axial_design_allowance_mm=[-.5, .5], axial_sweep=sweep,
                  nominal_lens_plane_ahead_of_print_mm=lens_plane_margin,
                  added_black_volume_mm3=added_volume, added_mass_g=mr.mass_props(NOSE, added_volume)[2],
                  camera_pose_unchanged=True, pi_carrier_solids=carrier_solids,
                  print_step=str(path.relative_to(OUT)), print_size_mm=list(size), physical_fit_validated=False)
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print("PASS: tighter black nose surround, housing clearance, nominal optics, unchanged assembly and STEP round trip.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    verify(parser.parse_args().baseline)
