"""Focused measurements and print STEP exports for the front-chest IMU mount.

Uses the robot's CAD Python; does not invoke any design-check runner.
Optional --baseline is the exact robot pickle saved before the IMU relocation.
The cable corridor is an allocation, not a model of the actual mating plug.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr
import part_data
from export_print_steps import on_bed, stem, write_step

OUT = BASE / "out_imu_chest"
FRAME = "Body frame (pelvis, chest)"
CRADLE = "Hip yaw cradle (and battery wall)"
IMU = "IMU Adafruit BNO085 breakout (9-DoF, on-chip fusion, I2C)"
NECK = "Neck mount (U bracket on the shoulder-pitch servos)"


def overlap(a, b):
    """PCB compounds have overlapping copper/mask solids; intersect their solids separately."""
    aa, bb = [(s, s.BoundBox) for s in a.Solids], [(s, s.BoundBox) for s in b.Solids]
    return sum(sa.common(sb).Volume for sa, ba in aa for sb, bc in bb if ba.intersect(bc))


def verify(baseline=None):
    robot = mr.build()
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    frame, cradle, imu = [parts[n]["body"].shape for n in (FRAME, CRADLE, IMU)]
    for name, shape in ((FRAME, frame), (CRADLE, cradle)):
        assert shape.isValid() and len(shape.Solids) == 1, name
    bb = imu.optimalBoundingBox(False, False)
    assert np.allclose((bb.XLength, bb.YLength, bb.ZLength), (22.86, 4.53, 25.4), atol=1e-5)
    assert np.allclose((bb.XMin, bb.XMax, bb.YMax, bb.ZMin),
                       (-11.43, 11.43, 7.5, mr.IMU_CHEST_Z + mr.HIP_YAW_LIFT), atol=1e-5)
    # A solid envelope is conservative for clearance, and avoids hundreds of PCB-solid distance queries.
    envelope = mr.mk_box(bb.XMin, bb.XMax, bb.YMin, bb.YMax, bb.ZMin, bb.ZMax).shape
    new_hardware = tuple(f"{kind} IMU " for kind in ("Screw", "Insert"))
    for name, p in parts.items():
        if name == IMU or name.startswith(new_hardware):
            continue
        shape = p["body"].shape
        if envelope.BoundBox.intersect(shape.BoundBox):
            assert overlap(envelope, shape) < 1e-3, ("IMU interference", name)
    gap = envelope.distToShape(parts[NECK]["body"].shape)[0]
    assert gap >= 2.569, gap

    rows = []
    for k in range(1, 5):
        screw = parts[f"Screw IMU {k} (DIN 84 M2x6)"]
        insert = next(p for n, p in parts.items() if n.startswith(f"Insert IMU {k} ("))
        assert insert["meta"]["host"] == FRAME
        top, axis = mr.v(*insert["meta"]["top_at"]), mr.v(*insert["meta"]["u"])
        head = mr.v(*screw["meta"]["head_at"])
        assert np.allclose(tuple(axis), (0, 1, 0))
        depth = screw["meta"]["L"] - (top - head).dot(axis)
        engagement = min(insert["meta"]["insert_len"], depth)
        tip_room = insert["meta"]["pilot_depth"] - depth
        assert engagement >= 3.999 and tip_room >= .5
        assert overlap(screw["body"].shape, frame) < 1e-3
        assert overlap(screw["body"].shape, imu) < 1e-3
        # Continuous supporting material round the blind pilot, and a 1 mm back wall.
        outer = mr.mk_cyl(top + axis * .1, top + axis * 4.9, 2.9).shape
        inner = mr.mk_cyl(top + axis * .09, top + axis * 4.91, 1.6001).shape
        assert outer.cut(inner).cut(frame).Volume < 1e-3, ("insert wall", k)
        roof = mr.mk_cyl(top + axis * 5.01, top + axis * 5.99, 1.6).shape
        assert roof.cut(frame).Volume < 1e-3, ("pilot roof", k)
        for name, p in parts.items():
            if name in (FRAME, IMU, screw["name"], insert["name"]):
                continue
            shape = p["body"].shape
            for metal in (screw["body"].shape, insert["body"].shape):
                if metal.BoundBox.intersect(shape.BoundBox):
                    assert overlap(metal, shape) < 1e-3, ("IMU hardware interference", k, name)
        rows.append(dict(index=k, engagement_mm=engagement, tip_clearance_mm=tip_room,
                         pilot_back_wall_mm=1.0))

    # Reuse the old cradle's basic battery wall: no mounting bosses or insert pilots remain on its rear face.
    rear_wall = mr.mk_box(-12, 12, 34, 36.29, 170 + mr.HIP_YAW_LIFT, 192 + mr.HIP_YAW_LIFT).shape
    assert rear_wall.cut(cradle).Volume < 1e-3
    for x in (-10.16, 10.16):
        for z in (172.54, 190.32):
            former_post = mr.mk_cyl(mr.v(x, 36.31, z + mr.HIP_YAW_LIFT),
                                   mr.v(x, 39.31, z + mr.HIP_YAW_LIFT), 3.0).shape
            assert overlap(former_post, cradle) < 1e-3
    # Conservative 7 x 7 x 9 mm allocation over the upper socket. Actual cable bend is still unvalidated.
    corridor = mr.mk_box(-3.5, 3.5, 1.5, 8.5, bb.ZMax, bb.ZMax + 9).shape
    for name, p in parts.items():
        if name == IMU or name.startswith(new_hardware):
            continue
        shape = p["body"].shape
        if corridor.BoundBox.intersect(shape.BoundBox):
            assert overlap(corridor, shape) < 1e-3, ("upper socket corridor", name)

    if baseline:
        with Path(baseline).open("rb") as f:
            before = pickle.load(f)
        old = {p["name"]: p for p in before.parts if not p["body"].deleted}
        assert set(old) == set(parts), "part names/count changed"
        assert set(before.servos) == set(robot.servos)
        for sid, servo in robot.servos.items():
            assert np.allclose(servo["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
        # Bodies outside the relocation retain their pose and exact material volume.
        for name in ("Torso shell", "Belly plate", "Power board (28 x 52 mm perf board: 7.4 V to 5 V, TTL bus hub)",
                     "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)", NECK):
            a, b = parts[name]["body"].shape, old[name]["body"].shape
            assert np.isclose(a.Volume, b.Volume, atol=1e-3, rtol=1e-8), name
            assert np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-6), name
        old_hosts = {p["meta"]["host"] for n, p in old.items() if n.startswith("Insert IMU ")}
        assert old_hosts == {CRADLE}

    OUT.mkdir(exist_ok=True)
    (OUT / "step").mkdir(exist_ok=True)
    files = []
    for name, shape in ((FRAME, frame), (CRADLE, cradle)):
        printable, size = on_bed(shape)
        path = OUT / "step" / f"{stem(name)}.step"
        write_step(path, printable)
        roundtrip = mr.Part.Shape()
        roundtrip.read(str(path))
        assert roundtrip.isValid() and len(roundtrip.Solids) == 1
        assert np.isclose(roundtrip.Volume, shape.Volume, atol=1e-3, rtol=1e-7)
        files.append(dict(part=name, step=str(path.relative_to(OUT)), size_mm=list(size)))
    mount = robot.imu_mount.A
    report = dict(source_build_key=mr.build_key(), board_size_mm=[22.86, 25.4],
                  side_clearance_mm=gap, board_standoff_mm=mr.IMU_STANDOFF, mounts=rows,
                  imu_site_world_mm=list(robot.imu_mount.multiply(mr.v(*mr.IMU_CHIP_CENTER))),
                  pcb_to_body=[[mount[i + j] for j in range(3)] for i in (0, 4, 8)],
                  cable_allocation_mm=[7, 7, 9], actual_plug_and_flex_route_validated=False,
                  servo_frames_unchanged=19 if baseline else None, print_files=files)
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    selected = [parts[n] for n in (FRAME, CRADLE, NECK, IMU,
                "Servo 30 HD-1910-C001 (left shoulder pitch)",
                "Servo 40 HD-1910-C001 (right shoulder pitch)")]
    meshes = part_data.part_data([p["body"].shape for p in selected], .15)
    np.savez_compressed(OUT / "preview.npz",
                        **{f"v{i}": d["pts"] for i, d in enumerate(meshes)},
                        **{f"f{i}": d["tris"] for i, d in enumerate(meshes)},
                        colors=np.array([p["color"] for p in selected]),
                        names=np.array([p["name"] for p in selected]))
    print(json.dumps(report, indent=2), flush=True)
    print("PASS: chest IMU fit, four M2 fixing interfaces, cleared former mounts and print STEP round trips.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path)
    verify(ap.parse_args().baseline)
