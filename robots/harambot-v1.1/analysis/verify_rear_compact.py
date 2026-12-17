"""Focused rear reduction, powerboard fit, belly access and joint-motion measurements."""
import json
import pickle
from pathlib import Path

import numpy as np

from verify_waveshare_belly import BASE, FRAME, mr, verify

OUT = BASE / "out_rear_compact"


def main():
    verify(OUT / "baseline.pkl", output=OUT, compact_rear=True)
    report = json.loads((OUT / "measurements.json").read_text())
    prior = json.loads((OUT / "baseline.json").read_text())
    assert mr.TORSO_REAR_RY == 51.5 and mr.PB_Y == 45.5
    assert prior["rear_radius_y"] - mr.TORSO_REAR_RY == 15
    assert np.allclose(mr.TORSO_CENTER, prior["torso_center"])
    assert mr.TORSO_R[1] == prior["front_radius_y"]
    # The front section of the structural frame remains geometrically unchanged.
    robot = mr.build()
    with (OUT / "baseline.pkl").open("rb") as stream:
        old = pickle.load(stream)
    front_box = mr.mk_box(-200, 200, -200, mr.TORSO_CENTER[1] - .01, 0, 400).shape
    a = robot.part_body(FRAME).shape.common(front_box)
    b = old.part_body(FRAME).shape.common(front_box)
    assert np.isclose(a.Volume, b.Volume, atol=1e-3, rtol=1e-7)
    # Coincident retained surfaces give small numerical integration drift in COM.
    # Compare the actual material in both directions as well as its volume.
    assert a.cut(b).Volume < 1e-3 and b.cut(a).Volume < 1e-3
    # Existing paired rear shell fixings keep their seats after reducing the pelvis rim.
    for j in (1, 2):
        screw_name = f"Screw shell lug 2.{j} (DIN 84 M2x6)"
        screw = robot.part_body(screw_name).shape
        assert screw.common(robot.part_body(FRAME).shape).Volume < 1e-3
    report.update(rear_radius_y_mm=mr.TORSO_REAR_RY, front_radius_y_mm=mr.TORSO_R[1],
                  total_torso_depth_mm=mr.TORSO_R[1] + mr.TORSO_REAR_RY,
                  rear_reduction_mm=15.0, front_profile_unchanged=True,
                  powerboard_shift_forward_mm=prior["powerboard_y"] - mr.PB_Y,
                  powerboard_to_cradle_mm=mr.PB_Y - (33 + mr.BATT_CLEAR + 3),
                  remaining_with_2mm_solder_mm=mr.PB_Y - 2 - (33 + mr.BATT_CLEAR + 3),
                  front_frame_unchanged=True)
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print("PASS: rear reduced 15 mm; front retained; powerboard moves forward 13.5 mm.", flush=True)


if __name__ == "__main__":
    main()
