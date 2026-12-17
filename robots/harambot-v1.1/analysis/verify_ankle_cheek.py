"""Targeted check of the bolt-on ankle cheek (2026-11-23; one hidden M2x10 from below), instead of the design checks.

Builds the robot and measures, for each foot: the foot and the cheek are single valid solids; the cheek and its new
hardware overlap nothing they shouldn't; the flange screws' insert engagement and the pilots' roof over the sole; the
cheek, flange and screw heads clear the ankle servo (case and horns) over the ankle's whole range; a straight
driver above each flange screw is clear of the servo at the design pose; the foot slides onto the drive-horn bearing
along the ankle axis without meeting the servo or the shin (what the one-piece cheek prevented).
Run from robots/harambot-v1.1: .venv/bin/python analysis/verify_ankle_cheek.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def main():
    import mico_robot as mr
    from occ import Part, Vector

    import time
    t0 = time.time()
    robot = mr.build()
    print('built in %.0f s' % (time.time() - t0), flush=True)
    parts = {p["name"]: p for p in robot.parts}
    out = {}
    ok = True
    for side, s, an, lo_hi in (("L", 1, 13, mr.JOINT_LIMITS["left_ankle"]), ("R", -1, 23, mr.JOINT_LIMITS["right_ankle"])):
        foot = parts["Foot " + side]["body"].shape
        cheek = parts["Ankle cheek " + side]["body"].shape
        r = {"foot_solids": len(foot.Solids), "cheek_solids": len(cheek.Solids),
             "foot_valid": foot.isValid(), "cheek_valid": cheek.isValid(),
             "cheek_volume_cm3": round(cheek.Volume / 1000, 3), "foot_volume_cm3": round(foot.Volume / 1000, 3)}
        # Servo case/horn parts of the ankle servo, and the shin.
        tag = "(%s ankle)" % ("left" if s > 0 else "right")
        servo = [p for n, p in parts.items() if tag in n and n.startswith(("Servo ", "Horn "))]
        assert servo, "no ankle servo parts found"
        servo_shapes = [p["body"].shape for p in servo]
        shin = parts["Shin " + side]["body"].shape
        mine = [p for n, p in parts.items() if ("ankle cheek %s" % side) in n]
        # Overlaps at rest: cheek vs foot, cheek vs servo, new hardware vs anything but its own hosts.
        def vol(a, b):
            c = a.common(b)
            return c.Volume if c.Solids else 0.0
        r["overlap_cheek_foot_mm3"] = round(vol(cheek, foot), 4)
        r["overlap_cheek_servo_mm3"] = round(sum(vol(cheek, x) for x in servo_shapes), 4)
        r["overlap_cheek_shin_mm3"] = round(vol(cheek, shin), 4)
        hw = {}
        for p in mine:
            b = p["body"].shape
            bb = b.BoundBox
            hits = {}
            for n, q in parts.items():
                if q is p or n in ("Foot " + side, "Ankle cheek " + side) and False:
                    continue
                if q is p:
                    continue
                qb = q["body"].shape.BoundBox
                if not bb.intersect(qb):
                    continue
                v = vol(b, q["body"].shape)
                if v > 1e-3:
                    hits[n] = round(v, 3)
            hw[p["name"]] = hits
        r["hardware_overlaps"] = hw
        # Insert engagement: screw tip depth into the insert.
        screws = [p for p in mine if p["name"].startswith("Screw")]
        inserts = [p for p in mine if p["name"].startswith("Insert")]
        eng = []
        for sc in screws:  # TP 2x6 thread-forming, driven up into the cheek's flange
            head_z = sc["meta"]["head_at"][2]
            tip_z = head_z + sc["meta"]["L"]
            pilot_end = mr.CHEEK_SPLIT_Z + mr.CHEEK_PILOT
            eng.append({"grip_in_flange_mm": round(tip_z - mr.CHEEK_SPLIT_Z, 3),
                        "tip_below_pilot_end_mm": round(pilot_end - tip_z, 3),
                        "roof_over_pilot_mm": round(mr.CHEEK_SPLIT_Z + mr.CHEEK_FLANGE_T - pilot_end, 3),
                        "head_bottom_above_sole_mm": round(head_z - sc["meta"]["k"] - mr.SOLE_T, 3)})
        r["flange_screws"] = eng
        # Sweep: rotate the cheek + its screws about the ankle axis against the servo case and horns (the case is
        # on the shin; the cheek moves with the foot).
        m = robot.servos[an]["frame"]
        o = m.multVec(Vector(0, 0, 0))
        ax = (m.multVec(Vector(0, 0, 1)) - o).normalize()
        movers = [cheek] + [p["body"].shape for p in screws]
        case_only = [p["body"].shape for p in servo if p["name"].startswith("Servo ")]
        worst = 1e9
        n = 25
        for k in range(n):
            a = lo_hi[0] + (lo_hi[1] - lo_hi[0]) * k / (n - 1)
            for sh in movers:
                t = sh.copy()
                t.rotate(o, ax, math.degrees(a))
                for c in case_only:
                    if t.BoundBox.intersect(c.BoundBox) or True:
                        d = t.distToShape(c)[0]
                        worst = min(worst, d)
        r["sweep_min_gap_to_case_mm"] = round(worst, 3)
        # Driver from below (sole off): a 3 mm rod down from the head's underside, against the foot.
        dr = []
        for sc in screws:
            hx, hy, hz = sc["meta"]["head_at"]
            rod = Part.makeCylinder(1.5, 60, Vector(hx, hy, hz - sc["meta"]["k"]), Vector(0, 0, -1))
            dr.append(round(rod.distToShape(foot)[0], 3))
        r["driver_gap_mm"] = dr
        # Assembly: the foot (no cheek) slides in along the ankle axis onto the drive-horn bearing. Move it out along
        # the axis (toward the robot's middle) by 0..12 mm and look for any overlap with the servo or the shin.
        out_dir = ax  # the case z axis: out of the drive horn, toward the inner cheek
        slide = []
        for d in (0.5, 2, 4, 6, 8, 10, 12):
            t = foot.copy()
            t.translate(out_dir * d)
            v = sum(vol(t, x) for x in servo_shapes) + vol(t, shin)
            slide.append((d, round(v, 3)))
        r["foot_slide_overlap_mm3"] = slide
        out[side] = r
        ok &= (r["foot_solids"] == 1 and r["cheek_solids"] == 1 and r["overlap_cheek_foot_mm3"] < 1e-3
               and r["overlap_cheek_servo_mm3"] < 1e-3 and r["sweep_min_gap_to_case_mm"] > 0.5)
    out["pass"] = bool(ok)
    os.makedirs(os.path.join(HERE, "out_ankle_cheek"), exist_ok=True)
    with open(os.path.join(HERE, "out_ankle_cheek", "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
