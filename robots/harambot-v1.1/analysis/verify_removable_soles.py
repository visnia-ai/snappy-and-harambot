"""Focused measurements of the removable sole mounts; does not invoke the design-check runners.

Run with this robot's CAD Python, from any directory.
"""
from pathlib import Path
import math
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mico_robot as mr


def verify():
    robot = mr.build()
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    volumes = []
    for side, sign, sid in (("L", 1, 13), ("R", -1, 23)):
        foot = parts["Foot " + side]["body"].shape
        sole = parts["Sole %s (TPU 95A)" % side]["body"].shape
        assert foot.isValid() and sole.isValid() and len(foot.Solids) == len(sole.Solids) == 1
        assert foot.common(sole).Volume < 1e-4
        assert not any(a is parts["Sole %s (TPU 95A)" % side]["body"] for a, _, _ in robot.bonds)
        volumes.append((foot.Volume, sole.Volume))
        additions = []
        for k, (x, y) in enumerate(mr.SOLE_MOUNTS, 1):
            x *= sign
            label = "sole %s %d" % (side, k)
            screw = parts["Screw %s (DIN 84 M2x6)" % label]
            washer = parts["Washer %s (ISO 7089 M2)" % label]
            insert = parts["Insert %s (ruthex RX-M2x4)" % label]
            sb, wb, ib = [p["body"].shape.optimalBoundingBox(False, False) for p in (screw, washer, insert)]
            assert sb.ZMin > 0.49, (label, "head protrudes below the floor", sb.ZMin)
            assert abs(wb.ZMin - mr.SOLE_WASHER_SEAT) < 1e-5
            assert abs(wb.ZMin - screw["meta"]["head_at"][2]) < 1e-5
            assert abs(ib.ZMin - mr.SOLE_T) < 1e-4 and abs(ib.ZMax - mr.SOLE_T - 4) < 1e-4
            tip = screw["meta"]["head_at"][2] + screw["meta"]["L"]
            engaged = min(tip, ib.ZMax) - ib.ZMin
            assert engaged > 3.99, (label, "insufficient insert engagement", engaged)
            assert mr.SOLE_T + mr.SOLE_INSERT_DEPTH - tip > 0.6, (label, "screw bottoms in pocket")
            for hw in (screw, washer):
                shape = hw["body"].shape
                assert shape.isValid() and len(shape.Solids) == 1
                assert shape.common(sole).Volume < 1e-4, (label, "hardware overlaps TPU")
                assert shape.common(foot).Volume < 1e-4, (label, "hardware overlaps PLA")
            assert screw["body"].shape.common(washer["body"].shape).Volume < 1e-4
            roof = foot.common(mr.mk_cyl(mr.v(x, y, 8.8), mr.v(x, y, 11), 0.1).shape)
            rb = roof.optimalBoundingBox(False, False)
            assert abs(rb.ZMax - rb.ZMin - 1.0) < 1e-4, (label, "boss roof thickness")
            wall = foot.common(mr.mk_cyl(mr.v(x + 2.5, y, 4), mr.v(x + 2.5, y, 11), 0.1).shape)
            bb = wall.optimalBoundingBox(False, False)
            assert abs(bb.ZMax - bb.ZMin - mr.SOLE_BOSS_T) < 1e-4, (label, "boss thickness")
            assert mr.SOLE_BOSS_R - 1.8 >= 2.2 - 1e-6
            added = foot.common(mr.mk_cyl(mr.v(x, y, mr.SOLE_T + 3.9 + 1e-5),
                                        mr.v(x, y, 11), mr.SOLE_BOSS_R + 0.9).shape)
            additions.append(added)
            print("%s: 6 mm boss, 1 mm roof, %.2f mm engagement, %.2f mm tip clearance, %.2f mm head/floor gap"
                  % (label, engaged, mr.SOLE_T + mr.SOLE_INSERT_DEPTH - tip, sb.ZMin))

        # Sweep only the newly added boss material against the fixed ankle/shin hardware.
        shape = mr.Part.makeCompound(additions)
        fixed = [(p["name"], p["body"].shape, p["body"].shape.BoundBox) for p in robot.parts
                 if p["group"] == "Shin " + side and not p["body"].deleted]
        frame = robot.servos[sid]["frame"]
        anchor = frame.multVec(mr.v(0, 0, 0))
        axis = (frame.multVec(mr.v(0, 0, 1)) - anchor).normalize()
        lo, hi = mr.JOINT_LIMITS["left_ankle" if side == "L" else "right_ankle"]
        for angle in np.linspace(lo, hi, 51):
            moved = shape.copy()
            moved.rotate(anchor, axis, math.degrees(angle))
            bb = moved.BoundBox
            for name, obstacle, ob in fixed:
                if not bb.intersect(ob):
                    continue
                overlap = moved.common(obstacle).Volume
                assert overlap < 1e-3, (side, "boss/ankle collision", float(angle), name, overlap)
        print("%s: new bosses clear fixed ankle/shin parts at 51 samples across the ankle range" % side)
    assert np.allclose(volumes[0], volumes[1], atol=1e-3, rtol=0), "mounts are not mirrored"
    print("PASS: both removable sole assemblies")


if __name__ == "__main__":
    verify()
