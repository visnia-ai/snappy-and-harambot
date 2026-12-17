"""Every part the fab fits, as JLCPCB's own library draws that exact part number, laid on the board where and how
our placement file says: does each of its pins come down on the pad that carries that pin's function? With KiCad's
Python, from the repository root:

    <KiCad's python3> parts/boards/servo-driver/verify/jlc_footprints.py              (the check; writes out/jlc_footprints.json)
    .venv/bin/python parts/boards/servo-driver/verify/jlc_footprints.py --pictures    (then: the polarised parts drawn)

Why: the placement file gives each part a position and a rotation, and JLCPCB reads the rotation against its own
drawing of the part, which is turned differently from KiCad's for some packages and, as this check found, for some
part numbers within one package. A wrong rotation shows on JLCPCB's placement preview and is meant to be caught by
its engineers, but a reversed capacitor or diode that slips through is a dead board.

The data: for each LCSC number in fab/servo-driver-bom-jlcpcb.csv, EasyEDA's public record of the part (JLCPCB's
library; https://easyeda.com/api/products/<number>/components), kept in verify/out/jlc_parts/ (not committed: it is
theirs) with its SHA-256 in the result. From it: the footprint's pads (number, place, size), its drawn body, leads
and marks, and the symbol's pins (the name each pad number carries).

The check, per fitted part: JLCPCB's footprint is set with its origin at the placement file's point, turned by the
placement file's rotation (counter-clockwise seen from above, as KiCad's), and each of its pads must lie on one of
our pads (within LAND mm of its middle); then
  - a part with pin names (a diode's A and K, a transistor's B, E and C, an IC's pins): each JLCPCB pad must lie on
    our pad of the same function (names compared after NAMES' spellings are made one); where our symbol gives a
    pin no name, on our pad of the same number;
  - a polarised capacitor, whose record names no polarity: the pad on the side of the "+" drawn on the footprint's
    silkscreen must lie on our "+" pad (pad 1, as KiCad's polarised capacitor footprints have it, and the other
    pad must be on ground);
  - a connector: pad n on our pad n, and its body as JLCPCB draws it on our footprint's outline (within BODY mm on
    every side: a JST XH header's housing is 1.05 mm off-centre about its pins, so one turned half round shows
    here even if the pads were renumbered);
  - a part that works either way round (resistors, ceramic capacitors, fuses, the inductor): the pads only.
A part that fails is tried at the other three quarter turns, and the result says which one fits. Also reported:
how far each lead of the part (the record's lead outlines) reaches past our pad's copper.

What it does not show: that JLCPCB's machines use this drawing's zero as their zero (its preview does; its
engineers correct from there), and whether the record itself is right. Its pin names are compared with ours, which
were read from the makers' datasheets (verify/reviews), so an error in the record shows as a difference.

First the check is given known errors (a diode turned half round, a transistor a quarter round, a part pushed 1 mm
aside, a capacitor's "+" on the wrong pad) and must find each. Exits 1 on a failure.
"""
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
CACHE = os.path.join(OUT, "jlc_parts")
URL = "https://easyeda.com/api/products/{}/components?version=6.4.19.5"
UNIT = 0.254                    # EasyEDA's footprint unit (10 mil), mm
LAND = 0.5                      # a JLCPCB pad's middle within this of our pad's middle, mm
REACH = 0.2                     # a lead reaching past our pad by more than this is reported, mm
BODY = 0.3                      # a connector's body, as JLCPCB draws it, within this of our outline on every side, mm

# pin names that mean the same thing, made one (after upper-casing and dropping all but letters, digits, + and -)
NAMES = {"C": "C", "CATHODE": "K", "ANODE": "A", "VSS": "GND", "PGND": "GND", "EP": "GND", "PAD": "GND", "VI": "VIN",
         "IN": "VIN", "VO": "VOUT", "OUT": "VOUT", "CB": "BOOT", "PGOOD": "PG"}
EITHER_WAY = ("R", "F", "L")    # references that work either way round (and capacitors without a "+")


def canon(name):
    n = re.sub(r"[^A-Z0-9+\-]", "", name.upper())
    return NAMES.get(n, n)


# ---------------------------------------------------------------- JLCPCB's record of a part

def fetch(lcsc, refresh=False):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, lcsc + ".json")
    if refresh or not os.path.exists(path):
        r = subprocess.run(["curl", "-sS", "-m", "30", "-o", path, URL.format(lcsc)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"{lcsc}: could not be read from EasyEDA: {r.stderr.strip()}")
        time.sleep(0.5)
    raw = open(path, "rb").read()
    j = json.loads(raw)
    if not j.get("success"):
        raise SystemExit(f"{lcsc}: EasyEDA has no such part ({str(j)[:120]})")
    return j["result"], hashlib.sha256(raw).hexdigest()


def path_points(path):
    """The corner points of an SVG-like path (M, L and the ends of arcs), in EasyEDA's units."""
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", re.sub(r"A[^LMZ]*?(-?[\d.]+)[ ,]+(-?[\d.]+)\s*(?=[LMZ]|$)",
                                                                    r"L \1 \2 ", path))]
    return list(zip(nums[0::2], nums[1::2]))


def record(result):
    """JLCPCB's footprint in mm about its origin (y down, as KiCad's boards), and the name of each pad number."""
    ds = result["packageDetail"]["dataStr"]
    ox, oy = float(ds["head"]["x"]), float(ds["head"]["y"])

    def mm(x, y):
        return ((float(x) - ox) * UNIT, (float(y) - oy) * UNIT)

    pads, shapes = [], []
    for s in ds["shape"]:
        f = s.split("~")
        if f[0] == "PAD":
            rot = float(f[11] or 0)
            assert abs(rot % 90) < 1e-6, f"a pad turned by {rot} degrees: not handled"
            w, h = float(f[4]) * UNIT, float(f[5]) * UNIT
            if round(rot / 90) % 2:
                w, h = h, w
            pads.append(dict(number=f[8], at=mm(f[2], f[3]), size=(w, h), hole=float(f[9] or 0) * 2 * UNIT))
        elif f[0] == "TRACK":
            v = [float(q) for q in f[4].split()]
            shapes.append(dict(layer=int(f[2]), kind="line", pts=[mm(a, b) for a, b in zip(v[0::2], v[1::2])]))
        elif f[0] == "SOLIDREGION" and f[4] == "solid":
            shapes.append(dict(layer=int(f[1]), kind="area", pts=[mm(a, b) for a, b in path_points(f[3])]))
        elif f[0] == "CIRCLE":
            shapes.append(dict(layer=int(f[5]), kind="circle", pts=[mm(f[1], f[2])], r=float(f[3]) * UNIT))
        elif f[0] == "RECT":
            x, y, w, h = (float(q) for q in f[1:5])
            shapes.append(dict(layer=int(f[5]), kind="area", pts=[mm(x, y), mm(x + w, y), mm(x + w, y + h), mm(x, y + h)]))
    names = {}
    for s in result["dataStr"]["shape"]:
        if s.startswith("P~"):
            seg = s.split("^^")
            names[seg[4].split("~")[4]] = seg[3].split("~")[4]       # the number shown on the pin -> its name
    plus = None                                 # where a "+" is drawn on the silkscreen: two bars crossing
    bars = [sh for sh in shapes if sh["layer"] == 3 and sh["kind"] == "area"]
    for a in bars:
        for b in bars:
            ax0, ay0, ax1, ay1 = box(a["pts"])
            bx0, by0, bx1, by1 = box(b["pts"])
            wide, tall = (ax1 - ax0) > 2 * (ay1 - ay0), (by1 - by0) > 2 * (bx1 - bx0)
            if wide and tall and ax0 < bx0 and bx1 < ax1 and by0 < ay0 and ay1 < by1:
                plus = ((bx0 + bx1) / 2, (ay0 + ay1) / 2)
    return dict(title=result["title"], package=result["packageDetail"]["title"],
                updated=result["packageDetail"].get("updateTime"), pads=pads, shapes=shapes, names=names, plus=plus)


def box(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def turn(p, deg):
    """A point of a footprint turned counter-clockwise as seen from above, in coordinates with y down."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (p[0] * c + p[1] * s, -p[0] * s + p[1] * c)


def place(p, at, deg):
    q = turn(p, deg)
    return (at[0] + q[0], at[1] + q[1])


# ---------------------------------------------------------------- our board

def ours():
    """Per fitted reference: the LCSC number, the placement file's point and rotation, our pads with their pin
    names and nets, and the footprint's own drawing (silkscreen and fabrication layers) for the pictures."""
    import pcbnew
    sys.path.insert(0, BOARD)
    import schematic as S
    MM = 1e-6
    lcsc = {}
    for row in csv.DictReader(open(os.path.join(BOARD, "fab", f"{S.NAME}-bom-jlcpcb.csv"))):
        for ref in row["Designator"].split(","):
            lcsc[ref] = row["LCSC Part #"]
    cpl = {r["Designator"]: (float(r["Mid X"][:-2]), -float(r["Mid Y"][:-2]), float(r["Rotation"]))
           for r in csv.DictReader(open(os.path.join(BOARD, "fab", f"{S.NAME}-cpl-jlcpcb.csv")))}
    assert set(cpl) == set(lcsc), f"placement file and parts list differ: {sorted(set(cpl) ^ set(lcsc))}"
    pins = {p.ref: {q.number: q.name for q in p.sym.unit_pins(p.unit)} for p in S.sch.parts}
    b = pcbnew.LoadBoard(os.path.join(BOARD, "kicad", S.NAME + ".kicad_pcb"))
    parts, worst = {}, 0.0
    for f in b.GetFootprints():
        ref = f.GetReference()
        if ref not in cpl:
            continue
        o, deg = f.GetPosition(), f.GetOrientationDegrees()
        pads = []
        for p in f.Pads():
            pos, r = p.GetPosition(), p.GetBoundingBox()
            if p.GetNumber():                    # the turn's direction, tried on KiCad's own pads
                rel = p.GetFPRelativePosition()
                q = place((rel.x * MM, rel.y * MM), (o.x * MM, o.y * MM), deg)
                worst = max(worst, math.hypot(q[0] - pos.x * MM, q[1] - pos.y * MM))
            pads.append(dict(number=p.GetNumber(), name=pins[ref].get(p.GetNumber(), ""), net=p.GetNetname(),
                             at=(pos.x * MM, pos.y * MM),
                             box=(r.GetX() * MM, r.GetY() * MM, r.GetRight() * MM, r.GetBottom() * MM)))
        drawn = []
        for g in f.GraphicalItems():
            if g.GetClass() != "PCB_SHAPE" or g.GetLayer() not in (pcbnew.F_SilkS, pcbnew.F_Fab):
                continue
            layer = "silk" if g.GetLayer() == pcbnew.F_SilkS else "fab"
            sh = g.GetShape()
            if sh == pcbnew.SHAPE_T_CIRCLE:
                c = g.GetCenter()
                drawn.append(dict(layer=layer, kind="circle", pts=[(c.x * MM, c.y * MM)], r=g.GetRadius() * MM))
            elif sh == pcbnew.SHAPE_T_POLY:
                o2 = g.GetPolyShape().Outline(0)
                drawn.append(dict(layer=layer, kind="area", pts=[(o2.CPoint(i).x * MM, o2.CPoint(i).y * MM)
                                                                 for i in range(o2.PointCount())]))
            elif sh == pcbnew.SHAPE_T_RECT:
                s, e = g.GetStart(), g.GetEnd()
                drawn.append(dict(layer=layer, kind="area", pts=[(s.x * MM, s.y * MM), (e.x * MM, s.y * MM),
                                                                 (e.x * MM, e.y * MM), (s.x * MM, e.y * MM)]))
            else:
                s, e = g.GetStart(), g.GetEnd()
                drawn.append(dict(layer=layer, kind="line", pts=[(s.x * MM, s.y * MM), (e.x * MM, e.y * MM)]))
        parts[ref] = dict(lcsc=lcsc[ref], footprint=str(f.GetFPID().GetLibItemName()), value=f.GetValue(),
                          at=cpl[ref][:2], rotation=cpl[ref][2], kicad_rotation=deg, pads=pads, drawn=drawn)
    assert worst < 1e-3, f"the turn's direction is not KiCad's: its own pads come out {worst:.3f} mm off"
    assert set(parts) == set(cpl), f"not on the board: {sorted(set(cpl) - set(parts))}"
    return parts


# ---------------------------------------------------------------- the check

def kind(ref, part, rec):
    named = any(canon(n) != canon(k) for k, n in rec["names"].items())
    if named:
        return "by pin name"
    if ref[0] == "J":
        return "by pad number"
    if rec["plus"] or part["footprint"].startswith("CP_"):
        return "by the + mark"
    assert ref.rstrip("0123456789") in EITHER_WAY + ("C",), f"{ref}: what decides which way round it goes?"
    return "either way round"


def lay(part, rec, extra=0.0, shift=(0.0, 0.0)):
    """JLCPCB's pads on the board, each with our pad it lies on: the problems, and what was found."""
    at = (part["at"][0] + shift[0], part["at"][1] + shift[1])
    deg = part["rotation"] + extra
    how = part["kind"]
    plus_pad = None
    numbered = [p for p in part["pads"] if p["number"]]
    if rec["plus"]:
        plus_pad = min(rec["pads"], key=lambda p: math.hypot(p["at"][0] - rec["plus"][0], p["at"][1] - rec["plus"][1]))["number"]
    bad, rows, hit = [], [], set()
    for jp in rec["pads"]:
        g = place(jp["at"], at, deg)
        op = min(numbered, key=lambda p: math.hypot(p["at"][0] - g[0], p["at"][1] - g[1]))
        d = math.hypot(op["at"][0] - g[0], op["at"][1] - g[1])
        inside = op["box"][0] <= g[0] <= op["box"][2] and op["box"][1] <= g[1] <= op["box"][3]
        jname = rec["names"].get(jp["number"], jp["number"])
        oname = op["name"] if op["name"] not in ("", "~") else None
        if how == "by the + mark":
            jname = "+" if jp["number"] == plus_pad else "-"
            oname = "+" if op["number"] == "1" else "-"
            if oname == "-" and not op["net"].endswith("GND"):
                bad.append(f"our pad {op['number']} should be the negative one but is on {op['net']}")
        row = dict(jlc_pad=jp["number"], jlc_name=jname, our_pad=op["number"], our_name=oname or "", net=op["net"],
                   off_mm=round(d, 3))
        rows.append(row)
        if d > LAND and not inside:
            bad.append(f"JLCPCB's pad {jp['number']} lies {d:.2f} mm from our nearest pad ({op['number']})")
            continue
        hit.add(op["number"])
        if how in ("by pin name", "by the + mark") and oname and canon(jname) != canon(oname):
            bad.append(f"JLCPCB's pad {jp['number']} ({jname}) lies on our pad {op['number']} ({oname}, {op['net']})")
        elif (how == "by pad number" or not oname) and jp["number"] != op["number"]:
            bad.append(f"JLCPCB's pad {jp['number']} lies on our pad {op['number']} ({op['net']})")
    missed = sorted({p["number"] for p in part["pads"] if p["number"]} - hit)
    if missed and not bad:
        bad.append(f"our pads {missed} get no pad of JLCPCB's")
    if how == "by the + mark" and not rec["plus"]:
        bad.append("no + found on JLCPCB's silkscreen: which pad is its positive one?")
    return bad, rows, deg, at


def reach(part, rec, at, deg):
    """How far the part's leads (JLCPCB's lead outlines) reach past the copper of the pad they stand on, mm."""
    worst = 0.0
    for sh in rec["shapes"]:
        if sh["layer"] != 100 or sh["kind"] != "area":
            continue
        x0, y0, x1, y1 = box([place(p, at, deg) for p in sh["pts"]])
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
        op = min(part["pads"], key=lambda p: math.hypot(p["at"][0] - c[0], p["at"][1] - c[1]))
        b = op["box"]
        worst = max(worst, b[0] - x0, b[1] - y0, x1 - b[2], y1 - b[3])
    return round(worst, 3)


def body_off(part, rec, extra=0.0):
    """The most by which the body JLCPCB draws (its component-shape layer) differs from our footprint's outline
    (the fabrication layer), side by side, mm; None if either is not drawn."""
    theirs = [place(q, part["at"], part["rotation"] + extra) for sh in rec["shapes"] if sh["layer"] == 99 and sh["kind"] == "area"
              for q in sh["pts"]]
    mine = [q for sh in part["drawn"] if sh["layer"] == "fab" and sh["kind"] != "circle" for q in sh["pts"]]
    if not theirs or not mine:
        return None
    a, b = box(theirs), box(mine)
    return round(max(abs(a[i] - b[i]) for i in range(4)), 3)


def check(parts, recs):
    res, fails = {}, []
    for ref in sorted(parts, key=lambda r: (r.rstrip("0123456789"), int(re.sub(r"\D", "", r)))):
        part, rec = parts[ref], recs[parts[ref]["lcsc"]]
        part["kind"] = kind(ref, part, rec)
        bad, rows, deg, at = lay(part, rec)
        fits = [extra for extra in (0, 90, 180, 270) if not lay(part, rec, extra)[0]]
        off = body_off(part, rec)
        if ref[0] == "J" and (off is None or off > BODY):
            bad.append(f"JLCPCB's body lies {off} mm off our footprint's outline")
        r = dict(lcsc=part["lcsc"], jlc_part=rec["title"], jlc_footprint=rec["package"], our_footprint=part["footprint"],
                 judged=part["kind"], placement_rotation=part["rotation"], kicad_rotation=part["kicad_rotation"],
                 fits_with_added_turn=fits, pads=rows, leads_past_our_copper_mm=reach(part, rec, at, deg),
                 body_off_our_outline_mm=off,
                 ok=not bad, problems=bad)
        res[ref] = r
        if bad:
            fails.append(f"{ref} ({part['lcsc']}, {rec['package']}): {bad[0]}"
                         + (f"; fits with {fits[0]:g} degrees added" if fits else "; fits at no quarter turn"))
    return res, fails


def selftest(parts, recs):
    """Known errors the check must find, on copies of the real parts."""
    import copy
    found = {}

    def run(ref, **change):
        p = copy.deepcopy(parts[ref])
        p["kind"] = kind(ref, p, recs[p["lcsc"]])
        rec = copy.deepcopy(recs[p["lcsc"]])
        if "plus_to" in change:
            rec["plus"] = (-rec["plus"][0], rec["plus"][1])
            return lay(p, rec)[0]
        return lay(p, rec, change.get("extra", 0.0), change.get("shift", (0.0, 0.0)))[0]

    diode = next(r for r in sorted(parts) if r[0] == "D" and parts[r]["footprint"].startswith("D_"))
    three = next(r for r in sorted(parts) if parts[r]["footprint"] == "SOT-23")
    cap = next(r for r in sorted(parts) if parts[r]["footprint"].startswith("CP_"))
    found[f"{diode} turned half round"] = bool(run(diode, extra=180))
    found[f"{three} turned a quarter round"] = bool(run(three, extra=90))
    found["R1 pushed 1 mm aside"] = bool(run("R1", shift=(0.0, 1.0) if parts["R1"]["rotation"] % 180 == 0 else (1.0, 0.0)))
    found[f"{cap} with JLCPCB's + on the other pad"] = bool(run(cap, plus_to="other"))
    found["J3 turned half round"] = bool(run("J3", extra=180))
    found["J2's body turned half round"] = (body_off(parts["J2"], recs[parts["J2"]["lcsc"]], 180) or 0) > BODY
    return found


def main(refresh=False):
    parts = ours()
    recs, shas = {}, {}
    for c in sorted({p["lcsc"] for p in parts.values()}):
        result, shas[c] = fetch(c, refresh)
        recs[c] = record(result)
    res, fails = check(parts, recs)
    # the known errors are planted on a placement that passes: turn each part to a fitting rotation first
    fitted = {r: dict(p, rotation=p["rotation"] + (res[r]["fits_with_added_turn"] or [0])[0]) for r, p in parts.items()}
    st = selftest(fitted, recs)
    missed = [k for k, v in st.items() if not v]
    out = dict(read=time.strftime("%Y-%m-%d"), source=URL.format("<LCSC number>"),
               records={c: dict(part=recs[c]["title"], footprint=recs[c]["package"], updated=recs[c]["updated"],
                                sha256=shas[c], pin_names=recs[c]["names"]) for c in recs},
               self_tests=st, parts=res, failures=fails,
               drawing={r: dict(at=p["at"], rotation=p["rotation"], pads=p["pads"], drawn=p["drawn"],
                                jlc=dict(pads=recs[p["lcsc"]]["pads"], shapes=recs[p["lcsc"]]["shapes"],
                                         names=recs[p["lcsc"]]["names"], plus=recs[p["lcsc"]]["plus"]))
                        for r, p in parts.items() if res[r]["judged"] != "either way round"})
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "jlc_footprints.json"), "w"), indent=1)
    print("known errors: " + ", ".join(f"{k}: {'found' if v else 'MISSED'}" for k, v in st.items()))
    by = {}
    for r in res.values():
        by.setdefault(r["judged"], []).append(r["ok"])
    print(f"{len(res)} parts, {len(recs)} part numbers: " + "; ".join(f"{k}: {sum(v)} of {len(v)} fit" for k, v in by.items()))
    over = {ref: r["leads_past_our_copper_mm"] for ref, r in res.items() if r["leads_past_our_copper_mm"] > REACH}
    print(f"leads reaching more than {REACH} mm past our copper: {over or 'none'}")
    print(f"{len(fails)} failures")
    for f in fails:
        print("  " + f)
    return 1 if fails or missed else 0


def pictures():
    """The polarised parts, each drawn twice over: our pads with their names and nets (grey), and JLCPCB's part as
    the placement file sets it (its pads in outline with its pin names, body, leads, marks)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    d = json.load(open(os.path.join(OUT, "jlc_footprints.json")))
    refs = list(d["drawing"])
    cols = 6
    rows = -(-len(refs) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.6))
    colour = {3: "#c79a00", 12: "#2a9d8f", 13: "#2a9d8f", 99: "#9aa7b8", 100: "#7a5cc0", 101: "#d62828"}
    for ax, ref in zip(axes.flat, refs):
        g, r = d["drawing"][ref], d["parts"][ref]
        xs, ys = [], []
        for p in g["pads"]:
            b = p["box"]
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fc="#cfcfcf", ec="none", zorder=1))
            ax.text((b[0] + b[2]) / 2, b[3] + 0.05, f"{p['number']} {p['name']}\n{p['net']}"[:26], fontsize=5, ha="center",
                    va="top", color="#444444", zorder=6)
            xs += [b[0], b[2]]
            ys += [b[1], b[3]]
        for s in g["drawn"]:
            c = "#444444" if s["layer"] == "silk" else "#b0b0b0"
            if s["kind"] == "circle":
                ax.add_patch(plt.Circle(s["pts"][0], s["r"], fc="none", ec=c, lw=0.8, zorder=2))
            else:
                pts = s["pts"] + (s["pts"][:1] if s["kind"] == "area" else [])
                ax.plot([q[0] for q in pts], [q[1] for q in pts], color=c, lw=0.9 if s["layer"] == "silk" else 0.5, zorder=2)
            xs += [q[0] for q in s["pts"]]
            ys += [q[1] for q in s["pts"]]
        at, deg = g["at"], g["rotation"]
        for s in g["jlc"]["shapes"]:
            c = colour.get(s["layer"])
            if c is None:
                continue
            pts = [place(q, at, deg) for q in s["pts"]]
            xs += [q[0] for q in pts]
            ys += [q[1] for q in pts]
            if s["kind"] == "circle":
                ax.add_patch(plt.Circle(pts[0], max(s["r"], 0.08), fc=c if s["layer"] == 101 else "none", ec=c, lw=0.8, zorder=5))
            elif s["kind"] == "area":
                ax.add_patch(Polygon(pts, closed=True, fc=c, ec=c, alpha=0.25 if s["layer"] in (99, 100) else 0.9, lw=0.5, zorder=3))
            else:
                ax.plot([q[0] for q in pts], [q[1] for q in pts], color=c, lw=0.8, zorder=4)
        for p in g["jlc"]["pads"]:
            c0 = place(p["at"], at, deg)
            w, h = p["size"] if round(deg / 90) % 2 == 0 else p["size"][::-1]
            ax.add_patch(Rectangle((c0[0] - w / 2, c0[1] - h / 2), w, h, fc="none", ec="#1d5fd1", lw=1.1, zorder=5))
            name = g["jlc"]["names"].get(p["number"], p["number"])
            ax.text(c0[0], c0[1], f"{p['number']} {name}" if name != p["number"] else p["number"], fontsize=6,
                    ha="center", va="center", color="#1d5fd1", weight="bold", zorder=7)
            xs += [c0[0] - w / 2, c0[0] + w / 2]
            ys += [c0[1] - h / 2, c0[1] + h / 2]
        m = 0.9
        ax.set_xlim(min(xs) - m, max(xs) + m)
        ax.set_ylim(max(ys) + m, min(ys) - m)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{ref}  {r['jlc_part']}  ({r['lcsc']})\n{r['jlc_footprint'][:34]}\nrotation {r['placement_rotation']:g}: "
                     + ("fits" if r["ok"] else "DOES NOT FIT"), fontsize=6.5, color="black" if r["ok"] else "#d62828")
    for ax in list(axes.flat)[len(refs):]:
        ax.axis("off")
    fig.suptitle("Grey: our pads (number, pin name, net) and silkscreen.  Blue: JLCPCB's pads for the part number, set by "
                 "our placement file, with its pin names.\nYellow: its silkscreen; red dot: its pin-1 mark; violet: its leads; "
                 "blue-grey: its body.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(OUT, "jlc_footprints.png")
    fig.savefig(path, dpi=130)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(pictures() if "--pictures" in sys.argv else main("--refresh" in sys.argv))
