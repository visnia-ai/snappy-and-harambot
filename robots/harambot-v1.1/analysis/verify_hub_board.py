"""Taller hub's mount, connector and motion fit, using exact CAD solids and the adapted diagram."""
import json

import numpy as np

from verify_hub_diagram import verify as verify_circuits
from verify_waveshare_belly import BASE, FRAME, CRADLE, ADAPTER, IMU, bounds, box, mr, overlap, verify

OUT = BASE / "out_hub_diagram"


def connector_regions(layout):
    """The shared renderer's TE 292253-3 and 8 x 6.6 x 4.6 mm plug boxes, in the current CAD frame."""
    regions = []
    center_z = 163 + mr.PB_PLATE_CLEAR + mr.PB_H / 2 + mr.HIP_YAW_LIFT
    for port in layout["items"]:
        if port["type"] != "part" or port["kind"] != "hdr3ra":
            continue
        a = np.radians(port["rot"])
        rotation = np.rint([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = np.array([[-1.9, -7.1], [-1.9, 1.7], [5.9, -7.1], [5.9, 1.7]]) @ rotation.T
        corners += (np.asarray(port["at"]) - [14, 9]) * 2
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        d = rotation @ [0, -1]
        front = hi[0] if d[0] > 0 else lo[0]
        mid = (lo[1] + hi[1]) / 2
        px = sorted((front + d[0] * (1.5 - 6.6), front + d[0] * 1.5))
        # Looking at the rear component face, diagram -X is the robot's left (+X).
        for name, l, h, bottom, top in (("header", lo, hi, 0, 4),
                                       ("plug", [px[0], mid - 4], [px[1], mid + 4], .5, 5.1)):
            low = (-h[0], mr.PB_Y + mr.PB_T + bottom, center_z + l[1])
            high = (-l[0], mr.PB_Y + mr.PB_T + top, center_z + h[1])
            regions.append((f"{port['label']} {name}", box(low, high)))
    return regions


def main():
    circuits = verify_circuits()
    robot = mr.build()
    shapes = {p["name"]: p["body"].shape for p in robot.parts if not p["body"].deleted}
    power = next(n for n in shapes if n.startswith("Power board"))
    lo, hi = bounds(shapes[power])
    assert np.allclose(hi - lo, (52, 1.6, 32), atol=1e-5)
    assert mr.PB_Y == 45.5 and mr.TORSO_REAR_RY == 51.5
    layout = json.loads((BASE / "docs/hub_layout.perfboard.json").read_text())
    regions = connector_regions(layout)
    gaps = {}
    for name, shape in regions:
        for fixed in ("Torso shell", "Belly plate", FRAME, CRADLE, ADAPTER, IMU,
                      "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)"):
            if shape.BoundBox.intersect(shapes[fixed].BoundBox):
                assert overlap(shape, shapes[fixed]) < 1e-3, (name, fixed)
        gaps[name] = shape.distToShape(shapes["Torso shell"])[0]
        assert gaps[name] >= .5, (name, gaps[name])
    # Four drill positions in the diagram match the four insert seats, at 46 x 26 mm.
    expected = set()
    for d in layout["items"]:
        if d["type"] == "drill":
            expected.add((-2 * (d["at"][0] - 14), 2 * (d["at"][1] - 9) + (lo[2] + hi[2]) / 2))
    inserts = [p for p in robot.parts if p["name"].startswith("Insert power board ")]
    actual = {(p["meta"]["top_at"][0], p["meta"]["top_at"][2]) for p in inserts}
    assert actual == expected, (actual, expected)
    # The powerboard is fitted to the shell while it is removed from the frame.
    driver_paths = []
    for p in robot.parts:
        if not p["name"].startswith("Screw power board "):
            continue
        head, u = mr.v(*p["meta"]["head_at"]), mr.v(*p["meta"]["u"])
        driver = mr.mk_cyl(head - u * 1.31, head - u * 25, 1.5).shape
        for fixed in ("Torso shell", "Belly plate", ADAPTER, power):
            if driver.BoundBox.intersect(shapes[fixed].BoundBox):
                assert overlap(driver, shapes[fixed]) < 1e-3, ("powerboard driver", p["name"], fixed)
        driver_paths.append(p["name"])
    assert len(driver_paths) == 4
    print("PASS: 52 x 32 mm hub, four M2 seats and driver approaches, five headers/plugs clear the shell.", flush=True)
    verify(OUT / "baseline.pkl", output=OUT, compact_rear=True, extra_obstacles=regions)
    report = json.loads((OUT / "measurements.json").read_text())
    report.update(circuits=circuits, powerboard_mm=[52, 32, 1.6], mount_grid_mm=[46, 26],
                  powerboard_driver_paths=driver_paths, nominal_connector_boxes=10,
                  connector_shell_gaps_mm=gaps, source_build_key=mr.build_key(),
                  torso_depth_mm=118, capacitor="on-board in electronics view; installed height, retention and final harness unvalidated")
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print("PASS: adapted hub circuits, mechanical fit, 99 joint poses and STEP round trips.", flush=True)


if __name__ == "__main__":
    main()
