"""Spacings that no design rule here states but a short across an unfused pack depends on, measured on the
manufacturing files (found by the independent layout review, 2026-11-10):

1. the two inner planes (ground, servo rail) keep at least 1.0 mm from the wall of each unplated mounting hole, so
   a screw's thread cannot bridge them inside the hole; and the copper of all four layers keeps at least 0.4 mm
   from the wall of each tooling hole (1.152 mm, for the pins of JLCPCB's assembly line; drawn 0.52 mm back), so
   none is bared by the opening in the solder mask (0.148 mm) or cut by the drill;
2. no other net's copper within 0.75 mm of either pack pad on any layer, and the pack's + pour at least 1.4 mm
   from the pack's - pad on the top layer;
3. on the solder side, the servo data trace at least 1.2 mm from every pad soldered by hand that carries the rail
   or ground (the sockets' + and - pins, the pack's and the aux pads).
4. the fuses (r3: on the top side, fitted by the fab). A bridge from a fuse's pad or its trace to the data net
   would put the pack on the 3.3 V bus. On the top layer: every fuse pad at least 1.2 mm from the data net's
   copper (both bare metal); every piece of copper on a fuse's two nets at least 0.4 mm from it (each fuse's
   trace passes its socket's data pin under the socket's housing, under solder mask; the socket's own + pin, which
   stands 0.4 mm from its data pin whatever the board does, is left out of this measurement); and every fuse pad at least
   1.5 mm from a wire pad of another net that is soldered by hand (the aux and the pack's pads).
   (r2 had the fuses underneath, soldered by hand, 3.1 mm from the data pin: its rule was 2.5 mm.)
5. the pack's voltage against the data net on every layer (the r3 review: the first placing of the fuses' rail vias
   stood 0.25 to 0.35 mm from the data trace on the bottom layer, where check 4 did not look). What the sockets fix
   is 0.4 mm, between a socket's + pad and its data pad. The nets before the fuses (the pack's pad, between the
   FETs, the switched rail), which nothing protects, are drawn 0.6 mm and more from the data net under a design
   rule of their own (layout.py, DRU) and must measure 0.5 mm or more here on every layer, the planes included; the
   nets behind a fuse must measure the pins' 0.4 mm or more (drawn 0.5: a 1.4 mm trace into a + pin passes the
   data pad beside it at that). Each socket's own + pad is left out, as in check 4.

6. the switched rail's copper on the outer layers (its fuse vias and stubs are new in r3) 1.2 mm or more from every
   ground pad that is soldered by hand (the sockets' - pins, the aux - pad): the figure check 3 holds the data
   trace to.

Limits 1-3 came from the first layout review, which named the distances a slip of solder or a screw's thread
bridges. Limits 4 and 5 are set from what the parts fix (0.4 mm at the pins) and from the fab's rule (0.2 mm), not
from an outside standard: they hold the layout to more than both and keep a later change from undoing it.

    .venv/bin/python parts/boards/servo-driver/verify/spacing.py        (after fab.py)
"""
import json
import os
import re
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gerber_netlist as gn  # noqa: E402


def main():
    raw = gn.main("raw")
    lab, find, recs = raw["labels"], raw["find"], raw["recs"]
    res, bad = {}, []

    def at(x, y):
        cx, cy = gn.px(x, y)
        return int(round(cy)), int(round(cx))

    # 1. the unplated holes
    holes, tools, t = [], {}, None
    for line in open(os.path.join(gn.G, "servo-driver-NPTH.drl")):
        line = line.strip()
        m = re.fullmatch(r"T(\d+)C([\d.]+)", line)
        if m:
            tools[int(m.group(1))] = float(m.group(2))
        elif re.fullmatch(r"T(\d+)", line):
            t = int(line[1:])
        else:
            m = re.fullmatch(r"X(-?[\d.]+)Y(-?[\d.]+)", line)
            if m:
                holes.append((float(m.group(1)), float(m.group(2)), tools[t]))
    mount, tooling = [h for h in holes if h[2] > 2.0], [h for h in holes if h[2] <= 2.0]
    assert len(mount) == 3 and all(abs(h[2] - 1.152) < 0.002 for h in tooling), holes
    edt = {L: ndimage.distance_transform_edt(lab[L] == 0) * gn.RES for L in lab}       # mm to the nearest copper
    res["tooling holes: copper to the hole's wall (mm)"] = {}
    for (x, y, d) in tooling:
        row = {L: round(float(edt[L][at(x, y)]) - d / 2, 2) for L in lab}
        res["tooling holes: copper to the hole's wall (mm)"][f"({x:g}, {-y:g})"] = row
        for L in lab:
            if row[L] < 0.4:
                bad.append(f"tooling hole at ({x:g}, {-y:g}): {L} copper {row[L]} mm from its wall")
    res["mounting holes: copper to the hole's wall (mm)"] = {}
    for (x, y, d) in mount:
        row = {L: round(float(edt[L][at(x, y)]) - d / 2, 2) for L in lab}
        res["mounting holes: copper to the hole's wall (mm)"][f"({x:g}, {-y:g})"] = row
        for L in ("in1", "in2"):
            if row[L] < 1.0:
                bad.append(f"hole at ({x:g}, {-y:g}): {L} copper {row[L]} mm from its wall")

    # 2. the pack's pads
    def root_of(r, L):
        v = raw["piece"](L, r["x"], r["y"], r["drill"] / 2)
        return find((L, v)) if v else None
    pads = {r["pin"]: r for r in recs if r["ref"] == "J1"}
    res["pack pads: nearest copper of another net (mm)"] = {}
    for pin, r in pads.items():
        row = {}
        for L in lab:
            own = root_of(r, L)
            ids = np.unique(lab[L])
            other = np.isin(lab[L], [i for i in ids if i and find((L, int(i))) != own])
            dist = ndimage.distance_transform_edt(~other) * gn.RES
            row[L] = round(float(dist[at(r["x"], r["y"])]) - 1.9, 2)             # from the 3.8 mm pad's rim
            if row[L] < 0.75:
                bad.append(f"pack pad {pin}: other copper {row[L]} mm away on {L}")
        res["pack pads: nearest copper of another net (mm)"]["+" if pin == "1" else "-"] = row
    plus_root = root_of(pads["1"], "top")
    ids = np.unique(lab["top"])
    plus = np.isin(lab["top"], [i for i in ids if i and find(("top", int(i))) == plus_root])
    d = float((ndimage.distance_transform_edt(~plus) * gn.RES)[at(pads["2"]["x"], pads["2"]["y"])]) - 1.9
    res["pack + copper to the pack's - pad, top layer (mm)"] = round(d, 2)
    if d < 1.4:
        bad.append(f"pack + copper {d:.2f} mm from the - pad")

    # 3. the data trace on the solder side
    data = next(r for r in recs if r["net"] == "/SERVO_DATA" and r["ref"].startswith("J1") and len(r["ref"]) == 3)
    droot = find(("bottom", raw["piece"]("bottom", data["x"], data["y"], data["drill"] / 2)))
    ids = np.unique(lab["bottom"])
    dmask = np.isin(lab["bottom"], [i for i in ids if i and find(("bottom", int(i))) == droot])
    dd = ndimage.distance_transform_edt(~dmask) * gn.RES
    worst = (9.0, "")
    for r in recs:
        hand = (re.fullmatch(r"J1[0-5]", r["ref"]) and r["pin"] in ("2", "3")) or r["ref"] in ("J1", "J5")
        if hand:
            gap = float(dd[at(r["x"], r["y"])]) - (1.9 if r["ref"] == "J1" else 1.3 if r["ref"] == "J5" else 0.8)
            # (a socket's + pin is 2 mm from its own data pin: only the trace's run counts, so pads of the same
            # socket as the nearest data pin are measured to the run, which the pin's own pad belongs to: skip
            # the 2 mm neighbour)
            if re.fullmatch(r"J1[0-5]", r["ref"]) and r["pin"] == "2":
                continue
            worst = min(worst, (round(gap, 2), f"{r['ref']}-{r['pin']}"))
    res["data trace to the nearest hand-soldered rail or ground pad, solder side (mm)"] = list(worst)
    if worst[0] < 1.2:
        bad.append(f"data trace {worst[0]} mm from {worst[1]}")
    # 4. the fuses, on the top layer
    ids = np.unique(lab["top"])
    roots = {int(i): find(("top", int(i))) for i in ids if i}
    dtop = np.isin(lab["top"], [i for i, r_ in roots.items() if r_ == droot])
    ddt = ndimage.distance_transform_edt(~dtop) * gn.RES
    fuses = {}
    for r in recs:
        if re.fullmatch(r"F\d", r["ref"]):
            fuses.setdefault(r["ref"], {})[r["pin"]] = r
    assert len(fuses) == 6 and all(r["access"] == 1 for f in fuses.values() for r in f.values()), "six fuses, on top"
    hand = [r for r in recs if r["ref"] in ("J1", "J5")]
    w_pad, w_cu, w_hand = (9.0, ""), (9.0, ""), (9.0, "")
    for ref, pads in sorted(fuses.items()):
        along_x = abs(pads["1"]["x"] - pads["2"]["x"]) > abs(pads["1"]["y"] - pads["2"]["y"])
        hx, hy = (0.5, 0.9) if along_x else (0.9, 0.5)                      # the pad is 1.0 along the part, 1.8 across
        for pin, r in sorted(pads.items()):
            (i0, j0), (i1, j1) = at(r["x"] - hx, r["y"] + hy), at(r["x"] + hx, r["y"] - hy)
            box = ddt[min(i0, i1):max(i0, i1) + 1, min(j0, j1):max(j0, j1) + 1]
            w_pad = min(w_pad, (round(float(box.min()), 2), f"{ref}-{pin}"))
            own = roots[int(lab["top"][at(r["x"], r["y"])])]
            cu = np.isin(lab["top"], [i for i, r_ in roots.items() if r_ == own])
            for q in recs:                                  # less the sockets' own + pins (1.6 mm pads)
                if q["net"] == r["net"] and re.fullmatch(r"J1[0-5]", q["ref"]):
                    ci, cj = at(q["x"], q["y"])
                    n_ = int(0.84 / gn.RES)
                    yy, xx = np.ogrid[-n_:n_ + 1, -n_:n_ + 1]
                    cu[ci - n_:ci + n_ + 1, cj - n_:cj + n_ + 1] &= (yy * yy + xx * xx) > n_ * n_
            w_cu = min(w_cu, (round(float(ddt[cu].min()), 2), f"{ref}-{pin} ({r['net'].lstrip('/')})"))
            for h in hand:
                if h["net"] != r["net"]:
                    hh = 1.9 if h["ref"] == "J1" else 1.3
                    gap = max(abs(h["x"] - r["x"]) - hx - hh, abs(h["y"] - r["y"]) - hy - hh)
                    w_hand = min(w_hand, (round(gap, 2), f"{ref}-{pin} to {h['ref']}-{h['pin']}"))
    res["top side: data net's copper to the nearest fuse pad (mm)"] = list(w_pad)
    res["top side: data net's copper to the nearest copper of a fuse's nets (mm)"] = list(w_cu)
    res["top side: fuse pad to the nearest hand-soldered wire pad of another net (mm)"] = list(w_hand)
    if w_pad[0] < 1.2:
        bad.append(f"data copper {w_pad[0]} mm from fuse pad {w_pad[1]}")
    if w_cu[0] < 0.4:
        bad.append(f"data copper {w_cu[0]} mm from the copper of {w_cu[1]}")
    if w_hand[0] < 1.5:
        bad.append(f"fuse pad {w_hand[1]}: {w_hand[0]} mm")
    # 5. the pack's voltage against the data net, on every layer
    def root_at(ref, pin):
        r = next(q for q in recs if q["ref"] == ref and q["pin"] == pin)
        L = "top" if r["access"] in (0, 1) else "bottom"
        v = int(lab[L][at(r["x"], r["y"])]) or raw["piece"](L, r["x"], r["y"], max(r["drill"] / 2, 0.3))
        assert v, (ref, pin)
        return find((L, v))
    unfused = {root_at("J1", "1"): "pack +", root_at("Q1", "1"): "between the FETs", root_at("F1", "1"): "switched rail"}
    fused = {root_at(f, "2"): f"{f}'s socket" for f in sorted(fuses)}
    assert len(unfused) == 3 and len(fused) == 6 and droot not in unfused and droot not in fused, (unfused, fused)
    plus = [q for q in recs if re.fullmatch(r"J1[0-5]", q["ref"]) and q["pin"] == "2"]

    def rail_gaps(labels):
        table, fails = {}, []
        for L in labels:
            ids = np.unique(labels[L])
            rts = {int(i): find((L, int(i))) for i in ids if i}
            dmask = np.isin(labels[L], [i for i, r_ in rts.items() if r_ == droot])
            dist = ndimage.distance_transform_edt(~dmask) * gn.RES
            row = {}
            for name, group, lim in (("before the fuses", unfused, 0.5), ("behind a fuse", fused, 0.4)):
                cu = np.isin(labels[L], [i for i, r_ in rts.items() if r_ in group])
                for q in plus:                              # less the sockets' own + pads
                    ci, cj = at(q["x"], q["y"])
                    n_ = int(0.84 / gn.RES)
                    yy, xx = np.ogrid[-n_:n_ + 1, -n_:n_ + 1]
                    cu[ci - n_:ci + n_ + 1, cj - n_:cj + n_ + 1] &= (yy * yy + xx * xx) > n_ * n_
                if not cu.any() or not dmask.any():
                    row[name] = None
                    continue
                k = np.unravel_index(np.argmin(np.where(cu, dist, 9e9)), dist.shape)
                gap = round(float(dist[k]), 2)
                x_, y_ = (k[1] - at(0, 0)[1]) * gn.RES, (k[0] - at(0, 0)[0]) * gn.RES
                row[name] = [gap, f"at ({x_:.1f}, {y_:.1f})", f"limit {lim}"]
                if gap < lim:
                    fails.append(f"{L}: copper {name} {gap} mm from the data net at ({x_:.1f}, {y_:.1f}) (limit {lim})")
            table[L] = row
        return table, fails

    table, fails = rail_gaps(lab)
    bad += fails
    # its known error, the one the r3 review found: a rail via's pad (0.8 mm) on the bottom layer at (106.3, 114.9),
    # 0.25 mm from the data trace along the socket row (in the ground fill there). The check must report it.
    rail_id = next(int(i) for i in np.unique(lab["bottom"]) if i and find(("bottom", int(i))) in unfused)
    planted = {L: (v.copy() if L == "bottom" else v) for L, v in lab.items()}
    ci, cj = at(106.3, -114.9)
    n_ = int(0.4 / gn.RES)
    yy, xx = np.ogrid[-n_:n_ + 1, -n_:n_ + 1]
    spot = planted["bottom"][ci - n_:ci + n_ + 1, cj - n_:cj + n_ + 1]
    spot[(yy * yy + xx * xx) <= n_ * n_] = rail_id
    t2, f2 = rail_gaps({"bottom": planted["bottom"]})
    found = bool(f2) and t2["bottom"]["before the fuses"][0] < 0.3
    res["self-test: a rail via planted 0.25 mm from the data trace on the bottom layer"] = (
        f"found, {t2['bottom']['before the fuses'][0]} mm" if found else "NOT FOUND")
    if not found:
        bad.append("the every-layer check did not find its planted error")
    res["every layer: copper at the pack's voltage to the data net (mm)"] = table
    # 6. the switched rail's outer copper to the ground pads soldered by hand
    vsw = root_at("F1", "1")
    gpads = [q for q in recs if q["net"] == "/GND" and (re.fullmatch(r"J1[0-5]", q["ref"]) or q["ref"] == "J5")]
    assert len(gpads) == 7, [(q["ref"], q["pin"]) for q in gpads]
    w6 = (9.0, "")
    for L in ("top", "bottom"):
        ids = np.unique(lab[L])
        m6 = np.isin(lab[L], [int(i) for i in ids if i and find((L, int(i))) == vsw])
        d6 = ndimage.distance_transform_edt(~m6) * gn.RES
        for q in gpads:
            gap = float(d6[at(q["x"], q["y"])]) - (1.3 if q["ref"] == "J5" else 0.8)
            w6 = min(w6, (round(gap, 2), f"{q['ref']}-{q['pin']}, {L}"))
    res["switched rail's copper to the nearest hand-soldered ground pad, outer layers (mm)"] = list(w6)
    if w6[0] < 1.2:
        bad.append(f"switched rail copper {w6[0]} mm from {w6[1]}")
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    json.dump(dict(res, failures=bad), open(os.path.join(HERE, "out", "spacing.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("FAILURES:", bad or "none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
