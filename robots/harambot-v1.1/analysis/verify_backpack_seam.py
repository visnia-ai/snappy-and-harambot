"""Measure the closed outer shell next to the backpack and the redirected internal cable openings.

Uses Harambot's CAD Python, without invoking a design-check runner. Baseline: pre-fix robot pickle.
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
import verify_backpack as bp

OUT = BASE / "out_backpack_seam"


def verify(baseline):
    OUT.mkdir(exist_ok=True)
    robot = mr.build()
    with baseline.open("rb") as f:
        before = pickle.load(f)
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    old = {p["name"]: p for p in before.parts if not p["body"].deleted}
    shell = parts["Torso shell"]["body"].shape
    skin = mr.torso_envelope().shape.cut(mr.torso_envelope(-2.5).shape)
    skin.translate(mr.v(0, 0, mr.HIP_YAW_LIFT))
    old_reliefs = [r["tool"] for r in before.reasons if r["reason"].startswith("cable: shell relief to keep the tall backpack slit")]
    assert len(old_reliefs) == 2
    assert not any(r["reason"].startswith("cable: shell relief to keep the tall backpack slit") for r in robot.reasons)
    seals = []
    for tool in old_reliefs:
        lo, hi = bp.bounds(tool)
        core = mr.mk_box(lo[0] + .5, hi[0] - .5, mr.BP_PART_Y - mr.BP_SLIT_APPROACH,
                         mr.BP_PART_Y - .6, lo[2] + .5, hi[2] - .5).shape
        expected = skin.common(tool).common(core)
        old_missing = abs(expected.cut(old["Torso shell"]["body"].shape).Volume)
        missing = abs(expected.cut(shell).Volume)
        assert old_missing > 1, "probe did not cover the old external gap"
        assert missing < 1e-3, ("outer shell still missing", missing)
        seals.append(dict(previous_missing_skin_mm3=old_missing, remaining_missing_skin_mm3=missing))
    # The old and new body frame, cradle and fixed feeds keep exactly the same material.
    for name in (bp.FRAME, bp.CRADLE, *(n for n in parts if n.startswith("Cable hip yaw "))):
        a, b = parts[name]["body"].shape, old[name]["body"].shape
        assert abs(a.cut(b).Volume) < 1e-3 and abs(b.cut(a).Volume) < 1e-3, name
    ctr = np.asarray(mr.TORSO_CENTER) + (0, 0, mr.HIP_YAW_LIFT)
    radii = np.asarray(mr.torso_r(-2.5, rear=True))
    slit_norms = []
    for reason in robot.reasons:
        if not reason["reason"].startswith("cable: slit through the backpack partition"):
            continue
        points = np.array([tuple(v.Point) for v in reason["tool"].Vertexes])
        points[:, 1] = mr.BP_PART_Y
        norm = np.sqrt(np.sum(((points - ctr) / radii) ** 2, axis=1)).max()
        assert norm < 1, ("slit exits the torso cavity", norm)
        slit_norms.append(float(norm))
    assert len(slit_norms) == 2
    print("PASS: both external shell notches are closed; stepped slits remain inside the dome; frame, cradle and feeds unchanged.", flush=True)
    (OUT / "seam.json").write_text(json.dumps(dict(source_build_key=mr.build_key(), seals=seals,
            slit_inner_wall_max_norm=slit_norms, upper_inset_mm=mr.BP_SLIT_INSET), indent=2))
    bp.main(baseline, OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    verify(parser.parse_args().baseline)
