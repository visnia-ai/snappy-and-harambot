"""Focused palm mount measurements; never invokes the design-check runners."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mico_robot as mr


def verify():
    r = mr.build()
    parts = {p["name"]: p for p in r.parts if not p["body"].deleted}
    bottom = mr.PALM_BOTTOM - mr.ARM_UPPER_EXT - mr.ARM_FORE_EXT + mr.HIP_YAW_LIFT
    interface = bottom + mr.PALM_PAD_T
    volumes = []
    for side, sign in (("L", 1), ("R", -1)):
        forearm = parts["Forearm " + side]["body"]
        pad = parts["Palm pad %s (TPU 95A)" % side]["body"]
        assert all(b.shape.isValid() and len(b.shape.Solids) == 1 for b in (pad, forearm))
        assert not any(a is pad or b is pad for a, b, _ in r.bonds), "pad still requires adhesive"
        pb = pad.shape.optimalBoundingBox(False, False)
        assert abs(pb.ZMin - bottom) < 1e-6 and abs(pb.ZMax - interface) < 1e-6
        assert pad.shape.common(forearm.shape).Volume < 1e-4
        volumes.append((pad.shape.Volume, forearm.shape.Volume))
        for k, (x, y) in enumerate(mr.PALM_PAD_MOUNTS, 1):
            x *= sign
            label = "palm pad %s %d" % (side, k)
            screw = parts["Screw %s (DIN 84 M2x6)" % label]
            washer = parts["Washer %s (ISO 7089 M2)" % label]
            insert = parts["Insert %s (ruthex RX-M2x4)" % label]
            sh = screw["body"].shape
            sb = sh.optimalBoundingBox(False, False)
            ib = insert["body"].shape.optimalBoundingBox(False, False)
            assert sh.isValid() and insert["body"].shape.isValid()
            assert abs(sb.ZMin - bottom - mr.PALM_PAD_SCREW_SEAT + mr.dh.M2['k']) < 1e-4
            assert abs(sb.ZMax - bottom - mr.PALM_PAD_SCREW_SEAT - 6.0) < 1e-4
            assert abs(ib.ZMin - interface) < 1e-4 and abs(ib.ZMax - interface - 4) < 1e-4
            assert min(sb.ZMax, ib.ZMax) - ib.ZMin > 3.99
            clearance = interface + mr.PALM_PAD_INSERT_DEPTH - sb.ZMax
            assert clearance > 0.59
            assert sh.common(pad.shape).Volume < 1e-4
            assert sh.common(forearm.shape).Volume < 1e-4
            assert sh.common(washer['body'].shape).Volume < 1e-4
            assert sh.distToShape(washer['body'].shape)[0] < 1e-6, "head does not bear on washer"
            assert washer['body'].shape.distToShape(pad.shape)[0] < 1e-6, "washer does not bear on pad"
            # TPU outside the shank clearance hole retains a web above the flat washer seat.
            webs = []
            for dx, dy in ((1.25, 0), (-1.25, 0), (0, 1.25), (0, -1.25)):
                probe = mr.mk_cyl(mr.v(x + dx, y + dy, bottom - 0.1),
                                  mr.v(x + dx, y + dy, interface + 0.1), 0.01).shape
                hit = pad.shape.common(probe).optimalBoundingBox(False, False)
                webs.append(hit.ZMax - hit.ZMin)
            assert min(webs) >= 0.8 - 1e-4, (label, "thin TPU web", webs)
            print("%s: %.2f mm head recess, 4 mm engagement, %.2f mm tip clearance, %.2f mm minimum sampled TPU web"
                  % (label, sb.ZMin - bottom, clearance, min(webs)))
    assert np.allclose(volumes[0], volumes[1], atol=1e-3, rtol=0), "palms are not mirrored"
    print("PASS: removable %g mm TPU palm pads and eight recessed M2 screws" % mr.PALM_PAD_T)


if __name__ == "__main__":
    verify()
