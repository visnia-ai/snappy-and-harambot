"""The board against JLCPCB's published rules for its Economic assembly line, which KiCad's design rule check (set
to the bare board's limits) does not know. With KiCad's Python, from the repository root:

    <KiCad's python3> parts/boards/servo-driver/verify/assembly_rules.py

The rules, as read on jlcpcb.com on 2026-12-08 (each page says "last updated on Sep 09, 2026"):
  - capabilities/pcb-assembly-capabilities: Economic takes 2, 4 or 6 layers, 0.8 to 1.6 mm, a board of 10 x 10 mm or
    more, parts on one side, no package under 0402, no IC pin pitch under 0.4 mm; edge rails and fiducials "not
    necessary"; unused through-holes are kept free of solder;
  - help/article/how-to-add-tooling-holes-for-pcb-assembly-order: "For Economic PCBA type, tooling holes are a must":
    two or three round unplated holes of 1.152 mm with 0.148 mm of solder mask expansion, in opposite corners, as far
    apart as practical; on a multi-layer board the inner planes keep a ring clear of them. Left out, JLCPCB adds
    its own where it chooses;
  - help/article/minimum-spacing-for-smd-components: the least gap between neighbouring parts by package (SPACING);
  - help/article/how-to-add-edge-rails-fiducials-for-pcb-assembly-order (asked of its Standard line only): a fiducial
    is 1 mm of copper in a mask opening twice as wide, 3.35 mm or more from the board's edge.

Judged: the board's limits, the tooling holes, the spacing. Reported only: the fiducials. First the checks are given
a board with a known error each (a part pushed against its neighbour; the tooling holes taken away) and must find
it. Writes verify/out/assembly_rules.json; exits 1 on a failure.
"""
import csv
import json
import os
import sys

import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = os.path.dirname(HERE)
MM = 1e-6
TOOL_D, TOOL_MASK = 1.152, 0.148
TOOL_APART = 0.5            # of the board's diagonal: "as far apart ... as practical" given a number (ours)
TOOL_COPPER = 0.3           # hole wall to copper of any net on any layer, mm (JLCPCB's bare-board rule is 0.2)

# JLCPCB's table, mm; classes in its order. A package it does not list takes the class nearest in size (CLASS).
ORDER = ["0201", "0402", "0603", "0805", "1206", "QFN", "QFP", "SOP", "SOT", "BGA"]
ROWS = {"0201": [0.15, 0.15, 0.18, 0.18, 0.25, 1, 0.5, 0.4, 0.2, 1.0],
        "0402": [None, 0.15, 0.18, 0.18, 0.25, 1, 0.5, 0.4, 0.2, 1.0],
        "0603": [None, None, 0.18, 0.18, 0.25, 1, 0.5, 0.4, 0.2, 1.0],
        "0805": [None, None, None, 0.18, 0.25, 1, 0.5, 0.4, 0.2, 1.0],
        "1206": [None, None, None, None, 0.35, 1, 0.5, 0.4, 0.2, 1.0],
        "QFN": [None, None, None, None, None, 1, 1.0, 1.0, 1.0, 1.5],
        "QFP": [None, None, None, None, None, None, 1.25, 1.25, 1.0, 1.5],
        "SOP": [None, None, None, None, None, None, None, 0.5, 0.4, 1.0],
        "SOT": [None, None, None, None, None, None, None, None, 0.4, 1.0],
        "BGA": [None, None, None, None, None, None, None, None, None, 2.0]}
CLASS = [("0603", "0603"), ("0805", "0805"), ("1206", "1206"), ("1210", "1206"), ("SOT-23", "SOT"), ("SOIC", "SOP"),
         ("SOP", "SOP"), ("SOD-523", "0603"), ("SOD-323", "0805"), ("D_SMB", "1206"), ("CP_Elec", "1206"),
         ("L_Changjiang", "1206")]


def spacing(a, b):
    i, j = sorted((ORDER.index(a), ORDER.index(b)))
    return ROWS[ORDER[i]][j]


def klass(fp_name):
    for key, c in CLASS:
        if key in fp_name:
            return c
    return None


def rect(r):
    return (r.GetX() * MM, r.GetY() * MM, r.GetRight() * MM, r.GetBottom() * MM)


def gap(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return (dx * dx + dy * dy) ** 0.5


def read(path):
    b = pcbnew.LoadBoard(path)
    fitted = set()
    for row in csv.DictReader(open(os.path.join(BOARD, "fab", "servo-driver-cpl-jlcpcb.csv"))):
        fitted.add(row["Designator"])
    parts, tools, fids = {}, [], []
    for f in b.GetFootprints():
        ref, name = f.GetReference(), str(f.GetFPID().GetLibItemName())
        pads = list(f.Pads())
        if "ToolingHole" in name or (len(pads) == 1 and pads[0].GetAttribute() == pcbnew.PAD_ATTRIB_NPTH
                                     and abs(pads[0].GetDrillSize().x * MM - TOOL_D) < 0.002):
            p = pads[0]
            tools.append(dict(ref=ref, x=p.GetPosition().x * MM, y=p.GetPosition().y * MM, drill=p.GetDrillSize().x * MM,
                              mask=((p.GetLocalSolderMaskMargin() or 0) * MM)))
            continue
        if name.startswith("Fiducial"):
            p = pads[0]
            fids.append(dict(ref=ref, x=p.GetPosition().x * MM, y=p.GetPosition().y * MM, copper=p.GetSize(pcbnew.F_Cu).x * MM,
                             mask_opening=p.GetSize(pcbnew.F_Cu).x * MM + 2 * (p.GetLocalSolderMaskMargin() or 0) * MM))
            continue
        if ref in fitted:
            smd = [p for p in pads if p.GetAttribute() == pcbnew.PAD_ATTRIB_SMD]
            pitch = None
            if len(smd) >= 5:                                # an IC: the least distance between two pins' pads
                c = [(p.GetNumber(), p.GetPosition().x * MM, p.GetPosition().y * MM) for p in smd if p.GetNumber()]
                pitch = min(((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5 for a in c for b in c if a[0] < b[0])
            parts[ref] = dict(name=name, klass=klass(name), side="bottom" if f.IsFlipped() else "top", smd=bool(smd),
                              pads=[rect(p.GetBoundingBox()) for p in pads], pitch=pitch)
    e = b.GetBoardEdgesBoundingBox()
    copper = []                                              # (layer, rect or segment) for the tooling holes' clearance
    for t in b.GetTracks():
        if t.GetClass() == "PCB_VIA":
            p, r = t.GetPosition(), t.GetWidth(pcbnew.F_Cu) * MM / 2
            copper.append((p.x * MM - r, p.y * MM - r, p.x * MM + r, p.y * MM + r))
        else:
            copper.append(rect(t.GetBoundingBox()))
    for f in b.GetFootprints():
        for p in f.Pads():
            if p.GetAttribute() != pcbnew.PAD_ATTRIB_NPTH:
                copper.append(rect(p.GetBoundingBox()))
    return dict(layers=b.GetCopperLayerCount(), thickness=b.GetDesignSettings().GetBoardThickness() * MM, edge=rect(e),
                parts=parts, tools=tools, fids=fids, copper=copper)


def check(d):
    res, fails = {}, []
    x0, y0, x1, y1 = d["edge"]
    w, h = x1 - x0, y1 - y0
    # ---- the line's limits
    lim = {"layers 2, 4 or 6": d["layers"] in (2, 4, 6), "thickness 0.8 to 1.6 mm": 0.8 <= round(d["thickness"], 2) <= 1.6,
           "10 x 10 mm or more": w >= 10 and h >= 10,
           "the fab's parts on one side": len({p["side"] for p in d["parts"].values()}) == 1,
           "IC pin pitch 0.4 mm or more": all(p["pitch"] is None or p["pitch"] >= 0.4 for p in d["parts"].values())}
    res["limits"] = lim
    fails += [f"limit: {k}" for k, ok in lim.items() if not ok]
    res["least IC pin pitch, mm"] = min((p["pitch"] for p in d["parts"].values() if p["pitch"]), default=None)
    # ---- tooling holes
    t = d["tools"]
    tool = {"holes": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for x in t]}
    if not 2 <= len(t) <= 3:
        fails.append(f"tooling holes: {len(t)} on the board, JLCPCB asks for two or three")
    else:
        far = max(((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2) ** 0.5 for a in t for b in t)
        tool["farthest two apart, mm"] = round(far, 2)
        tool["of the board's diagonal"] = round(far / (w * w + h * h) ** 0.5, 2)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        opposite = any((a["x"] - cx) * (b["x"] - cx) < 0 and (a["y"] - cy) * (b["y"] - cy) < 0 for a in t for b in t)
        tool["in opposite corners"] = opposite
        if not opposite or far < TOOL_APART * (w * w + h * h) ** 0.5:
            fails.append("tooling holes: not in opposite corners, or under half the board's diagonal apart")
        for x in t:
            if abs(x["drill"] - TOOL_D) > 0.002 or abs(x["mask"] - TOOL_MASK) > 0.002:
                fails.append(f"tooling hole {x['ref']}: {x['drill']:.3f} mm with {x['mask']:.3f} mm of mask expansion")
            r = TOOL_D / 2
            near = min(gap((x["x"] - r, x["y"] - r, x["x"] + r, x["y"] + r), c) for c in d["copper"])
            x["copper, mm (as squares: no less than this)"] = round(near, 2)
            if near < TOOL_COPPER:
                fails.append(f"tooling hole {x['ref']}: {near:.2f} mm from copper (tracks, vias, pads)")
            body = min(gap((x["x"] - r, x["y"] - r, x["x"] + r, x["y"] + r), pad) for p in d["parts"].values() for pad in p["pads"])
            x["a fitted part's pad, mm"] = round(body, 2)
        tool["holes"] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for x in t]
    res["tooling holes"] = tool
    # ---- spacing between the fab's surface-mount parts
    smd = {r: p for r, p in d["parts"].items() if p["smd"]}
    unknown = sorted({p["name"] for p in smd.values() if p["klass"] is None})
    if unknown:
        fails.append(f"spacing: no class for {unknown}")
    pairs = []
    refs = sorted(smd)
    for i, a in enumerate(refs):
        for b in refs[i + 1:]:
            if smd[a]["klass"] is None or smd[b]["klass"] is None:
                continue
            g = min(gap(pa, pb) for pa in smd[a]["pads"] for pb in smd[b]["pads"])
            need = spacing(smd[a]["klass"], smd[b]["klass"])
            if g < 3.0:
                pairs.append((g - need, a, b, round(g, 3), need))
    pairs.sort()
    res["spacing"] = {"pairs within 3 mm": len(pairs),
                      "closest to its limit": [dict(parts=f"{a} ({smd[a]['klass']}), {b} ({smd[b]['klass']})", gap_mm=g, asked_mm=need,
                                                    margin_mm=round(m, 3)) for m, a, b, g, need in pairs[:8]]}
    fails += [f"spacing: {a} to {b} {g} mm, JLCPCB asks {need}" for m, a, b, g, need in pairs if m < 0]
    # ---- fiducials (not asked of the Economic line): reported
    res["fiducials (not required on this line)"] = [
        dict(ref=f["ref"], copper_mm=round(f["copper"], 2), mask_opening_mm=round(f["mask_opening"], 2),
             from_edge_mm=round(min(f["x"] - x0, x1 - f["x"], f["y"] - y0, y1 - f["y"]), 2)) for f in d["fids"]]
    res["failures"] = fails
    return res


def selftest(d):
    """Known errors: R1 pushed against its neighbour; the tooling holes taken away. Each must be found."""
    import copy
    found = {}
    e = copy.deepcopy(d)
    refs = sorted(r for r, p in e["parts"].items() if p["smd"] and p["klass"] == "0603")
    a, b = refs[0], refs[1]
    ax = e["parts"][a]["pads"][0]
    e["parts"][b]["pads"] = [(ax[2] + 0.05, ax[1], ax[2] + 0.85, ax[3])]          # 0.05 mm beside a's pad
    found["a part 0.05 mm from its neighbour"] = any(f.startswith("spacing") for f in check(e)["failures"])
    e = copy.deepcopy(d)
    e["tools"] = []
    found["no tooling holes"] = any(f.startswith("tooling holes") for f in check(e)["failures"])
    return found


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BOARD, "kicad", "servo-driver.kicad_pcb")
    d = read(path)
    st = selftest(d)
    for k, hit in st.items():
        print(f"known error, {k}: {'found' if hit else 'NOT FOUND'}")
    if not all(st.values()):
        return 1
    res = check(d)
    res["known errors found"] = st
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    if len(sys.argv) <= 1:
        json.dump(res, open(os.path.join(HERE, "out", "assembly_rules.json"), "w"), indent=1)
    print("limits:", res["limits"], "| least IC pin pitch", res["least IC pin pitch, mm"])
    print("tooling holes:", json.dumps(res["tooling holes"]))
    print("spacing:", res["spacing"]["pairs within 3 mm"], "pairs within 3 mm; closest to their limits:")
    for p in res["spacing"]["closest to its limit"][:5]:
        print("   ", p)
    print("fiducials:", res["fiducials (not required on this line)"])
    print(f"{len(res['failures'])} failures", *res["failures"], sep="\n  ")
    return 1 if res["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
