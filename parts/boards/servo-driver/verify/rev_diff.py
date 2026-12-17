"""What changed between two revisions of the board, read from their KiCad boards: parts, the net on every pad, every
track, via and pour. With KiCad's Python:

    <KiCad's python3> parts/boards/servo-driver/verify/rev_diff.py OLD.kicad_pcb NEW.kicad_pcb OUT.json

It answers one question: the full reviews were of r1, so what on r3 have they not seen? An older revision's board is
not kept in git; it is rebuilt from that commit's own scripts in a scratch folder (git archive <commit>
parts/boards/servo-driver, then its schematic.py and layout.py), and the rebuilt board's IPC-D-356 netlist is
compared with the one committed with that revision before the diff is believed.
"""
import json
import sys
from collections import defaultdict

import pcbnew

MM = 1e-6


def r3(v):
    return round(v * MM, 3)


def read(path):
    b = pcbnew.LoadBoard(path)
    fps, pads = {}, {}
    for f in b.GetFootprints():
        ref = f.GetReference()
        p = f.GetPosition()
        fps[ref] = dict(x=r3(p.x), y=r3(p.y), rot=round(f.GetOrientationDegrees(), 1), side="bottom" if f.IsFlipped() else "top",
                        footprint=str(f.GetFPID().GetLibItemName()), value=f.GetValue())
        for pad in f.Pads():
            pads[(ref, pad.GetNumber())] = pad.GetNetname()
    tracks, vias = defaultdict(set), defaultdict(set)
    for t in b.GetTracks():
        net = t.GetNetname()
        if t.GetClass() == "PCB_VIA":
            p = t.GetPosition()
            vias[net].add((r3(p.x), r3(p.y), r3(t.GetDrillValue()), r3(t.GetWidth(pcbnew.F_Cu))))
        else:
            a, e = t.GetStart(), t.GetEnd()
            ends = tuple(sorted(((r3(a.x), r3(a.y)), (r3(e.x), r3(e.y)))))
            tracks[net].add((b.GetLayerName(t.GetLayer()), ends, r3(t.GetWidth())))
    zones = {}
    for z in b.Zones():
        if z.GetIsRuleArea():
            continue
        o = z.Outline()
        pts = tuple((r3(o.CVertex(i).x), r3(o.CVertex(i).y)) for i in range(o.TotalVertices()))
        for layer in z.GetLayerSet().Seq():
            zones[(z.GetNetname(), b.GetLayerName(layer), pts)] = round(z.GetFilledArea() * MM * MM, 1) if False else None
    return dict(fps=fps, pads=pads, tracks=tracks, vias=vias, zones=zones)


def near(fps, x, y, n=2):
    d = sorted(((f["x"] - x) ** 2 + (f["y"] - y) ** 2, ref) for ref, f in fps.items())
    return [ref for _, ref in d[:n]]


def main(old_path, new_path, out_path):
    a, b = read(old_path), read(new_path)
    res = {}
    # ---- parts
    res["parts removed"] = sorted(set(a["fps"]) - set(b["fps"]))
    res["parts added"] = sorted(set(b["fps"]) - set(a["fps"]))
    moved, changed, still = {}, {}, []
    for ref in sorted(set(a["fps"]) & set(b["fps"])):
        fa, fb = a["fps"][ref], b["fps"][ref]
        d = ((fa["x"] - fb["x"]) ** 2 + (fa["y"] - fb["y"]) ** 2) ** 0.5
        if d > 0.005 or fa["rot"] != fb["rot"] or fa["side"] != fb["side"]:
            moved[ref] = dict(by_mm=round(d, 2), rot=[fa["rot"], fb["rot"]], side=[fa["side"], fb["side"]])
        else:
            still.append(ref)
        if fa["footprint"] != fb["footprint"] or fa["value"] != fb["value"]:
            changed[ref] = dict(footprint=[fa["footprint"], fb["footprint"]], value=[fa["value"], fb["value"]])
    res["parts moved or turned"] = moved
    res["parts with another value or footprint"] = changed
    res["parts where they were"] = still
    # ---- the net on each pad
    res["pads on another net"] = {f"{r}.{n}": [a["pads"][(r, n)], b["pads"][(r, n)]] for (r, n) in sorted(set(a["pads"]) & set(b["pads"]))
                                  if a["pads"][(r, n)] != b["pads"][(r, n)]}
    nets_a = {n for n in a["pads"].values() if n}
    nets_b = {n for n in b["pads"].values() if n}
    res["nets removed"] = sorted(nets_a - nets_b)
    res["nets added"] = sorted(nets_b - nets_a)
    # ---- copper, net by net
    same, diff = [], {}
    for net in sorted((set(a["tracks"]) | set(a["vias"]) | set(b["tracks"]) | set(b["vias"])) & nets_a & nets_b):
        t_gone, t_new = a["tracks"][net] - b["tracks"][net], b["tracks"][net] - a["tracks"][net]
        v_gone, v_new = a["vias"][net] - b["vias"][net], b["vias"][net] - a["vias"][net]
        if not (t_gone or t_new or v_gone or v_new):
            same.append(net)
            continue
        pts = [p for t in (t_gone | t_new) for p in t[1]] + [(v[0], v[1]) for v in (v_gone | v_new)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        box = [min(xs), min(ys), max(xs), max(ys)]
        where = sorted({ref for p in pts for ref in near(b["fps"], p[0], p[1], 1)})
        diff[net] = dict(tracks_kept=len(a["tracks"][net] & b["tracks"][net]), tracks_removed=len(t_gone), tracks_added=len(t_new),
                         vias_kept=len(a["vias"][net] & b["vias"][net]), vias_removed=len(v_gone), vias_added=len(v_new),
                         box_mm=box, nearest_parts=where)
    res["nets routed exactly as before"] = same
    res["nets routed differently"] = diff
    za, zb = set(a["zones"]), set(b["zones"])
    res["pours kept (net, layer)"] = sorted({(n, l) for n, l, _ in za & zb})
    res["pours removed or reshaped (net, layer)"] = sorted({(n, l) for n, l, _ in za - zb})
    res["pours added or reshaped (net, layer)"] = sorted({(n, l) for n, l, _ in zb - za})
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"parts: {len(still)} where they were, {len(moved)} moved or turned, {len(res['parts added'])} added, "
          f"{len(res['parts removed'])} removed, {len(changed)} with another value or footprint")
    print(f"pads on another net: {len(res['pads on another net'])}; nets removed {res['nets removed']}, added {res['nets added']}")
    print(f"nets routed exactly as before: {len(same)}; differently: {len(diff)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
