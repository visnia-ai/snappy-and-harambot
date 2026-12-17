"""Static check of the screwed-on eyes (2026-11-05): each eye, its colour pieces and the head shell are valid single
solids; the two inserts per eye sit in the eye's bosses with skin left under the colour layer; each M2x6 clamps the
shell's pad and engages its insert; the eye goes in straight along its axis (no overlap with the shell over 6 mm of
travel); nothing overlaps the new material except the parts it holds; the pads' clearance to every other part, and
a straight 25 mm driver approach to each screw head (the Pi, its carrier and the camera are fitted afterwards, so
their hits are listed apart). No motion sweep, no design-check runner.

    .venv/bin/python analysis/verify_eye_screws.py

Writes out_eye_screws/verify.json.
"""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "out_eye_screws"
LATER = ("Compute board", "Compute bonnet", "Pi and bonnet carrier", "Camera", "CSI", "Screw Pi", "Insert Pi",
         "Nut Pi", "Screw camera", "Insert camera", "Nose", "Screw nose", "Insert nose")


def touch(a, b, pad=0.0):
    return not (a.XMin > b.XMax + pad or a.XMax < b.XMin - pad or a.YMin > b.YMax + pad or a.YMax < b.YMin - pad
                or a.ZMin > b.ZMax + pad or a.ZMax < b.ZMin - pad)


def main():
    import mico_robot as mr
    r = mr.build()
    mr.delete_parts(r, mr.PART_STUDIO_DELETED)
    parts = {p["name"]: p for p in r.parts if not p["body"].deleted}
    P = {k: p["body"].shape for k, p in parts.items()}
    box = {k: s.optimalBoundingBox(False, False) for k, s in P.items()}
    res = {}
    for k in ("Head shell", "Eye L", "Eye R", "Eye white L", "Eye white R", "Eye pupil L", "Eye pupil R"):
        res.setdefault("solids", {})[k] = dict(valid=P[k].isValid(), n=len(P[k].Solids),
                                               volume_mm3=round(P[k].Volume, 1))
    hole = mr.fl.INSERTS[2.0]["len"] + 1.0
    for side in ("L", "R"):
        eye = "Eye " + side
        colours = [k for k in P if k.endswith(" " + side) and k.startswith(("Eye white", "Eye pupil", "Eye catch"))]
        fix = []
        for k in (1, 2):
            ins_n = next(n for n in P if n.startswith("Insert eye %s %d " % (side, k)))
            scr_n = next(n for n in P if n.startswith("Screw eye %s %d " % (side, k)))
            im, sm = parts[ins_n]["meta"], parts[scr_n]["meta"]
            end, w = mr.v(*im["top_at"]), mr.v(*im["u"])  # w: out of the head
            seat = mr.v(*sm["head_at"])
            tip = seat + w * sm["L"]
            pilot_top = end + w * hole
            pilot = mr.mk_cyl(end, pilot_top, mr.fl.INSERTS[2.0]["hole"] / 2).shape
            skin_to_colour = min(pilot.distToShape(P[c])[0] for c in colours)
            # Driver: straight 25 mm, r 2.5, back along the screw from its head.
            head = seat - w * sm["k"]
            tool = mr.mk_cyl(head - w * 0.2, head - w * 25.0, 2.5).shape
            tb = tool.optimalBoundingBox(False, False)
            hits = [n for n, s in P.items() if n != scr_n and touch(tb, box[n]) and s.distToShape(tool)[0] < 0.05]
            fix.append(dict(
                insert=ins_n, host=im["host"], insert_in_eye_overlap_mm3=round(P[ins_n].common(P[eye]).Volume, 3),
                clamp_mm=round((end - seat).dot(w), 3),
                engagement_mm=round(min(sm["L"] - (end - seat).dot(w), mr.fl.INSERTS[2.0]["len"]), 3),
                tip_to_pilot_floor_mm=round((pilot_top - tip).dot(w), 3),
                pilot_skin_to_colour_mm=round(skin_to_colour, 3),
                driver_hits_now=[n for n in hits if not n.startswith(LATER)],
                driver_hits_fitted_later=[n for n in hits if n.startswith(LATER)]))
        res[eye] = fix
        # Straight fit along the eye's axis: the eye, moved out 0.05 .. 6 mm, must not meet the shell.
        axis = mr.v(*parts[eye]["meta"]["axis"])
        worst = 0.0
        for t in (0.05, 0.5, 1, 2, 3, 4, 5, 6):
            moved = P[eye].copy()
            moved.translate(axis * t)
            worst = max(worst, moved.common(P["Head shell"]).Volume)
        res.setdefault("insertion_overlap_mm3", {})[eye] = round(worst, 4)
    # Overlaps of the eyes, eye inserts and eye screws with everything (expected: insert in eye, screw in insert).
    over = {}
    keys = [k for k in P if k in ("Eye L", "Eye R") or k.startswith(("Insert eye", "Screw eye"))]
    for a in keys:
        for b, s in P.items():
            if b == a or not touch(box[a], box[b]):
                continue
            ov = P[a].common(s).Volume
            if ov > 1e-3:
                over["%s | %s" % (a, b)] = round(ov, 3)
    res["overlaps_mm3"] = over
    # The pads, rebuilt from the insert positions, against every other part (not the shell, eyes or their hardware).
    near = {}
    for side in ("L", "R"):
        for k in (1, 2):
            im = parts[next(n for n in P if n.startswith("Insert eye %s %d " % (side, k)))]["meta"]
            end, w = mr.v(*im["top_at"]), mr.v(*im["u"])
            pad = mr.mk_cyl(end + w * (hole - mr.EYE_BOSS_TOP - 1.5), end - w * mr.EYE_PAD_T, mr.EYE_PAD_R).shape
            pb = pad.optimalBoundingBox(False, False)
            d = sorted((round(pad.distToShape(s)[0], 2), n) for n, s in P.items()
                       if n != "Head shell" and not n.startswith(("Eye", "Insert eye", "Screw eye"))
                       and touch(pb, box[n], 15.0))
            near["pad %s %d" % (side, k)] = d[:4]
    res["pad_nearest_mm"] = near
    OUT.mkdir(exist_ok=True)
    (OUT / "verify.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
