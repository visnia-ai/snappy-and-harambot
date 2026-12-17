"""Static check of the Pi and bonnet carrier (2026-11-04): one valid solid; no overlap with any other part; every
face that looks down (in the board's frame, the carrier printed on its z = PI_T face) is listed with its height and
area, so a support-free flat print can be confirmed; each of its six screws has a clear straight driver approach;
the four tab screws go into inserts held by shell posts. No motion sweep.

    .venv/bin/python analysis/verify_pi_carrier.py

Writes out_pi_carrier/verify.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "out_pi_carrier"
NAME = "Pi and bonnet carrier"


def touch(a, b, pad=0.0):
    return not (a.XMin > b.XMax + pad or a.XMax < b.XMin - pad or a.YMin > b.YMax + pad or a.YMax < b.YMin - pad
                or a.ZMin > b.ZMax + pad or a.ZMax < b.ZMin - pad)


def main():
    import mico_robot as mr
    r = mr.build()
    mr.delete_parts(r, mr.PART_STUDIO_DELETED)
    cs = r.front_pi_mount
    M = np.array([[cs.A[i * 4 + j] for j in range(4)] for i in range(4)])
    inv = np.linalg.inv(M)
    n = M[:3, 2] / np.linalg.norm(M[:3, 2])
    P = {p["name"]: p["body"].shape for p in r.parts if not p["body"].deleted}
    c = P[NAME]
    res = {"valid": c.isValid(), "solids": len(c.Solids), "volume_cm3": round(c.Volume / 1e3, 3)}
    cb = c.optimalBoundingBox(False, False)
    over = {}
    for k, s in P.items():
        if k == NAME or not touch(cb, s.optimalBoundingBox(False, False)):
            continue
        ov = c.common(s).Volume
        if ov > 1e-3:
            over[k] = round(ov, 4)
    res["overlaps_mm3"] = over
    # Downward faces in the board frame, above the bed face (z = PI_T).
    down = []
    for f in c.Faces:
        u0, u1, v0, v1 = f.ParameterRange
        for uu, vv in ((0.5, 0.5), (0.25, 0.25), (0.75, 0.75)):
            pu, pv = u0 + (u1 - u0) * uu, v0 + (v1 - v0) * vv
            pt = f.valueAt(pu, pv)
            nr = f.normalAt(pu, pv)
            nl = inv[:3, :3] @ np.array([nr.x, nr.y, nr.z])
            pl = inv @ np.array([pt.x, pt.y, pt.z, 1.0])
            if nl[2] < -0.70 and pl[2] > mr.PI_T + 0.05:
                down.append(dict(z=round(pl[2] - mr.PI_T, 2), xy=[round(pl[0], 1), round(pl[1], 1)],
                                 area_mm2=round(f.Area, 2), nz=round(nl[2], 2)))
                break
    res["downward_faces_above_bed"] = down
    # Screws in the carrier: straight driver approach (r 2.5, 25 mm) back along each screw from its head.
    drivers, fix = {}, {}
    boxes = {k: s.optimalBoundingBox(False, False) for k, s in P.items()}
    for p in r.parts:
        nm = p["name"]
        if p["body"].deleted or not nm.startswith(("Screw Pi carrier", "Screw Pi 1", "Screw Pi 2")):
            continue
        m = p["meta"]
        seat, u = mr.v(*m["head_at"]), mr.v(*m["u"])
        head = seat - u * m["k"]
        tool = mr.mk_cyl(head - u * 0.2, head - u * 25.0, 2.5).shape
        tb = tool.optimalBoundingBox(False, False)
        hits = [k for k, s in P.items() if k != nm and touch(tb, boxes[k]) and s.distToShape(tool)[0] < 0.05]
        drivers[nm] = hits
    res["driver_25mm_hits"] = drivers
    # Engagement: screw length into its insert/nut, from the meta the CAD records where present.
    for p in r.parts:
        if p["name"].startswith(("Insert Pi carrier",)):
            ins = P[p["name"]]
            fix[p["name"]] = dict(host=p["meta"].get("host"), in_shell=round(ins.distToShape(P["Head shell"])[0], 3))
    res["inserts"] = fix
    OUT.mkdir(exist_ok=True)
    (OUT / "verify.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
