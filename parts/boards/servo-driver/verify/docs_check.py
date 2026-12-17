"""The numbers the board's documents quote, against the files they come from: the last step before a commit,
because the documents are written by hand and the board is not.

    .venv/bin/python parts/boards/servo-driver/verify/docs_check.py      (after layout.py, fab.py and the verify scripts)

Each line: what is claimed, the value in the data, the documents that must say it. Exits 1 if a document does not.
A claim is found wherever its words stand in that order, however the lines are wrapped.
"""
import hashlib
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(BOARD, "..", "..", ".."))
sys.path.insert(0, BOARD)


def load(*p):
    return json.load(open(os.path.join(*p)))


def main():
    import schematic as S

    docs = {n: open(os.path.join(BOARD, n)).read() for n in ("REPORT.md", "VERIFICATION.md", "spec.md", "README.md",
                                                             "docs/build.md", "docs/bom.md")}
    rows, bad = [], 0

    def r0(x):                                   # to the nearest whole number, halves up (63.4999999 is 63.5)
        return int(x + 0.5 + 1e-6)

    def claim(what, value, text, where):
        nonlocal bad
        for n in where:
            if isinstance(text, re.Pattern):
                ok = re.search(text, docs[n]) is not None
            else:                                    # the words in order, across line breaks
                ok = re.search(r"\s+".join(re.escape(w) for w in text.split()), docs[n]) is not None
            rows.append((("ok  " if ok else "MISS"), what, str(value), n, text.pattern if isinstance(text, re.Pattern) else text))
            bad += not ok

    parts = [p for p in S.sch.parts if not p.ref.startswith("#")]
    claim("parts and nets in the schematic", (len(parts), len(S.sch.nets)), f"{len(parts)} parts, {len(S.sch.nets)} nets",
          ["REPORT.md", "VERIFICATION.md"])
    d = load(BOARD, "kicad", "drc.json")
    errs = sum(v["severity"] == "error" for v in d.get("violations", []))
    warns = sum(v["severity"] == "warning" for v in d.get("violations", []))
    assert os.path.getmtime(os.path.join(BOARD, "kicad", "drc.json")) >= os.path.getmtime(
        os.path.join(BOARD, "kicad", S.NAME + ".kicad_pcb")) - 1, "drc.json is older than the board"
    claim("DRC errors, unconnected, parity, warnings",
          (errs, len(d.get("unconnected_items", [])), len(d.get("schematic_parity", [])), warns),
          f"{errs} errors, {len(d.get('unconnected_items', []))} unconnected, {len(d.get('schematic_parity', []))} mismatches; "
          f"{warns} warning signed off", ["REPORT.md"])
    g = load(HERE, "out", "gerber_netlist.json")
    claim("the netlist read back from the Gerbers", (g["netlist_points"], g["nets"], len(g["opens"]), len(g["shorts"])),
          re.compile(rf"{g['netlist_points']} points(,| on) {g['nets']} nets: {len(g['opens'])} opens, {len(g['shorts'])} shorts"),
          ["REPORT.md", "VERIFICATION.md"])
    cpl = list(csv.DictReader(open(os.path.join(BOARD, "fab", S.NAME + "-cpl-jlcpcb.csv"))))
    bom = list(csv.DictReader(open(os.path.join(BOARD, "fab", S.NAME + "-bom-jlcpcb.csv"))))
    allb = list(csv.DictReader(open(os.path.join(BOARD, "fab", S.NAME + "-bom-all.csv"))))
    hand = sum(int(r["Qty"]) for r in allb if r["Fitted by"] == "hand")
    thru = [r for r in allb if "through-hole" in r["Fitted by"]]
    bare = [q.ref for q in parts if q.ref.rstrip("0123456789") in ("TP", "FID", "H", "TH")]     # pads, marks and holes: no part
    assert len(cpl) + hand + len(bare) == len(parts), (len(cpl), hand, bare, len(parts))   # every part is someone's to fit
    claim("parts the fab places, and their kinds", (len(cpl), len(bom)), f"{len(cpl)} parts are placed per board ({len(bom)} kinds)",
          ["docs/build.md"])
    claim("of them by hand at the fab (through-hole)", len(thru), f"{len(cpl) - len(thru)} by machine and the two XH headers by hand at the fab"
          if len(thru) == 2 else "?", ["docs/build.md"])
    claim("parts soldered by hand", hand, f"By hand you solder {hand} parts per board (the fab places the other {len(cpl)})",
          ["REPORT.md"])
    sp = load(HERE, "out", "spacing.json")
    holes = min(v[L] for v in sp["mounting holes: copper to the hole's wall (mm)"].values() for L in ("in1", "in2"))
    pads = min(x for v in sp["pack pads: nearest copper of another net (mm)"].values() for x in v.values())
    fpad = sp["top side: data net's copper to the nearest fuse pad (mm)"][0]
    fcu = sp["top side: data net's copper to the nearest copper of a fuse's nets (mm)"][0]
    fhand = sp["top side: fuse pad to the nearest hand-soldered wire pad of another net (mm)"][0]
    plus = sp["pack + copper to the pack's - pad, top layer (mm)"]
    data = sp["data trace to the nearest hand-soldered rail or ground pad, solder side (mm)"][0]
    assert not sp["failures"], sp["failures"]
    claim("spacings on the Gerbers (mm)", (holes, pads, plus, data, fpad, fcu, fhand),
          f"| {holes:g} mm; {pads:g} mm or more on every layer (the + pour {plus:g} mm from the - pad); {data:g} mm; fuse pads "
          f"{fpad:g} mm from the data net (limit 1.2), their traces {fcu:g} mm (limit 0.4, under mask and under the socket's "
          f"housing), {fhand:g} mm from the nearest wire pad (limit 1.5)", ["VERIFICATION.md"])
    claim("the same in the report and the record", (holes, pads, fpad),
          f"inner planes {holes:g} mm from the screw holes' walls; pack pads {pads:g} mm or more from other copper; fuse pads "
          f"{fpad:g} mm or more from the data net", ["REPORT.md"])
    claim("", fpad, f"pads are {fpad:g} mm or more from the data net's copper", ["spec.md"])
    claim("", fcu, f"data pin at {fcu:g} mm", ["spec.md"])
    ev = sp["every layer: copper at the pack's voltage to the data net (mm)"]
    rail = {L: ev[L]["before the fuses"][0] for L in ("top", "in1", "in2", "bottom")}
    assert sp["self-test: a rail via planted 0.25 mm from the data trace on the bottom layer"].startswith("found")
    claim("the rail before the fuses to the data net, every layer (mm)", rail,
          f"the rail before the fuses {min(rail.values()):g} mm or more from the data net on every layer (limit 0.5; top "
          f"{rail['top']:g}, inner {rail['in1']:g} and {rail['in2']:g}, bottom {rail['bottom']:g};", ["VERIFICATION.md"])
    claim("", "", f"the rail before the fuses {min(rail.values()):g} mm or more from the data net on every layer", ["REPORT.md"])
    claim("", "", f"keeps {min(rail.values()):g} mm or more from the data net on every layer", ["spec.md"])
    gnd = sp["switched rail's copper to the nearest hand-soldered ground pad, outer layers (mm)"][0]
    claim("the switched rail to a hand-soldered ground pad (mm)", gnd,
          f"the switched rail {gnd:g} mm from the nearest hand-soldered ground pad (limit 1.2)", ["VERIFICATION.md"])
    pd = load(HERE, "out", "pdn.json")
    tab = next(v for k_, v in pd.items() if k_.startswith("per socket"))
    lo, hi = min(v["plus_mohm"] for v in tab.values()), max(v["plus_mohm"] for v in tab.values())
    mlo, mhi = min(v["minus_mohm"] for v in tab.values()), max(v["minus_mohm"] for v in tab.values())
    claim("copper per socket, + and - side (mohm)", (lo, hi, mlo, mhi), f"{lo:.1f}-{hi:.1f} mΩ on the + side", ["VERIFICATION.md"])
    claim("", "", f"{mlo:.1f}-{mhi:.1f} mΩ on the - side", ["VERIFICATION.md"])
    claim("", "", f"copper {lo:.1f}-{hi:.1f} mΩ against", ["REPORT.md"])
    flo, fhi = next(v for k_, v in pd.items() if k_.startswith("each socket's fuse (mohm"))
    claim("the fuse's resistance (mohm)", (flo, fhi), f"{flo:g}-{fhi:g} mΩ", ["VERIFICATION.md", "spec.md", "REPORT.md"])
    c3 = next(v for k_, v in pd.items() if "hold current (3 A)" in k_)
    claim("one socket at 3 A, as the record and the report give it",
          (c3["copper drop to the worst socket and back (mV)"], c3["its fuse (mV)"]),
          f"{r0(c3['copper drop to the worst socket and back (mV)'])} mV of copper drop to the socket and back, "
          f"{c3['its fuse (mV)'][0]}-{c3['its fuse (mV)'][1]} mV in its fuse", ["spec.md"])
    claim("", "", f"| 3 A | {r0(c3['copper drop to the worst socket and back (mV)'])} mV | "
          f"{c3['its fuse (mV)'][0]}-{c3['its fuse (mV)'][1]} mV |", ["REPORT.md"])
    c45 = next(v for k_, v in pd.items() if "five at rated torque" in k_)
    claim("five at rated torque, in the report", c45["copper drop to the worst socket and back (mV)"],
          f"| Five at rated torque at once, 4.5 A | {r0(c45['copper drop to the worst socket and back (mV)'])} mV | "
          f"{c45['its fuse (mV)'][0]}-{c45['its fuse (mV)'][1]} mV |", ["REPORT.md"])
    worst = max(v["plus_mohm"] + v["minus_mohm"] for v in tab.values())          # a chain of five walking: 0.6 A (estimate)
    claim("a walking chain (0.6 A) at the worst socket", (round(0.6 * worst, 1), round(0.6 * flo, 1), round(0.6 * fhi, 1)),
          f"{r0(0.6 * worst)} mV of copper, {r0(0.6 * flo)}-{r0(0.6 * fhi)} mV in its fuse", ["spec.md"])
    claim("", "", f"0.6 A (estimate) | {r0(0.6 * worst)} mV | {r0(0.6 * flo)}-{r0(0.6 * fhi)} mV |", ["REPORT.md"])
    c10 = next(v for k_, v in pd.items() if "10 A continuous" in k_)
    c20 = next(v for k_, v in pd.items() if "20 A peak" in k_)
    claim("the board at 10 A and 20 A, in the spec", "",
          f"{r0(c10['copper drop to the worst socket and back (mV)'])} mV of copper drop, {c10['heat in the copper (mW)'] / 1000:.2f} W in the copper",
          ["spec.md"])
    claim("", "", f"{r0(c20['copper drop to the worst socket and back (mV)'])} mV, {c20['heat in the copper (mW)'] / 1000:.1f} W in the copper",
          ["spec.md"])
    rise = next(v for k_, v in pd.items() if k_.startswith("a fuse's copper to its socket"))
    assert not pd["failures"], pd["failures"]
    claim("the fused trace's warming by IPC-2221 (K)", rise,
          f"{rise['3 A']:.0f} K at 3 A, {rise['4.5 A']:.0f} K at 4.5 A, {rise['5.4 A']:.0f} K at 5.4 A and {rise['6 A']:.0f} K at",
          ["VERIFICATION.md"])
    claim("", "", f"{rise['3 A']:.0f} K warmer at 3 A, {rise['4.5 A']:.0f} K at 4.5 A, {rise['5.4 A']:.0f} K at 5.4 A and "
          f"{rise['6 A']:.0f} K at", ["spec.md"])
    c12 = next(v for k_, v in pd.items() if "six stalled" in k_)
    top = "largest current per mm of copper width, + side"
    claim("the most current per mm of width, at a fuse's pad", (c3[top]["top"]["a_per_mm"], c12[top]["top"]["a_per_mm"]),
          f"({c3[top]['top']['a_per_mm']:.1f} A/mm at 3 A, {c12[top]['top']['a_per_mm']:.0f} A/mm at 12 A)", ["VERIFICATION.md"])
    for key, label in (("10 A continuous", "| 10 A, shared by the six sockets |"), ("20 A peak", "| 20 A peak, shared"),
                       ("hold current (3 A)", "| One chain at its fuse's hold current (3 A)"),
                       ("five at rated torque", "| One chain of five at rated torque (4.5 A)"),
                       ("six at rated torque", "| One chain of six at rated torque (5.4 A)"),
                       ("six stalled", "| One chain of six stalled (12 A)"),
                       ("some cables down one chain", "| A short some cables down one chain (18 A")):
        c = next(v for k_, v in pd.items() if key in k_)
        mv = r0(c["copper drop to the worst socket and back (mV)"])
        row = next(line for line in docs["VERIFICATION.md"].splitlines() if line.startswith(label))
        cells = [x.strip() for x in row.strip("|").split("|")]
        ok = cells[1] == f"{mv} mV"
        total = c["pack pad to the worst socket and back, with both FETs hot and the fuse at its most (mV)"] / 1000
        heat = c["heat in the copper (mW)"] / 1000
        if cells[3]:
            ok = ok and cells[3] == f"{total:.2f} V"
        if cells[4]:
            ok = ok and abs(float(cells[4].split()[0]) - heat) <= 0.051
        rows.append((("ok  " if ok else "MISS"), f"voltage drop, {key}", f"{mv} mV, {total:.2f} V, {heat:.2f} W", "VERIFICATION.md", row[:70]))
        bad += not ok
    sim = load(HERE, "out", "sim.json")
    tx = {k_.split()[0]: v for k_, v in sim["txen"].items()}
    claim("bus timing (ns)", tuple(round(tx[k_], 1) for k_ in ("enable_ns", "hold_ns", "release_ns")),
          f"driver on {r0(tx['enable_ns'])} ns after TX falls; holds {tx['hold_ns'] / 1000:.2f} µs after TX rises "
          f"(the bus needs {tx['bus_rise_ns']:.0f} ns to rise); released after {tx['release_ns'] / 1000:.2f} µs", ["VERIFICATION.md"])
    sw = sim["power switch"]["as built (C1 22 nF, C2 220 nF)"]
    st, off, walk = sw["start"], sw["off at 12.6 A (stalled servos)"]["q2"], sw["off at 3.3 A (walking)"]["q2"]
    claim("soft start: slope, inrush, energy", (round(st["slope_v_per_ms"], 2), round(st["inrush_peak_a"], 1), round(st["q2"]["energy_j"], 3)),
          f"rail rises at {st['slope_v_per_ms']:.1f} V/ms; {st['inrush_peak_a']:.0f} A peak for {st['q2']['pulse_s'] * 1e3:.0f} ms; "
          f"Q2 takes {st['q2']['energy_j']:.2f} J (about {st['q2']['dtj_k']:.0f} K)", ["VERIFICATION.md"])
    claim("switch-off under stalled servos", (round(off["energy_j"], 2), round(off["pulse_s"] * 1e3), round(off["dtj_k"])),
          f"Q2 takes {off['energy_j']:.1f} J over {off['pulse_s'] * 1e3:.0f} ms, about {round(off['dtj_k'], -1):.0f} K", ["VERIFICATION.md"])
    claim("switch-off while walking", (round(walk["energy_j"], 3), round(walk["dtj_k"], 1)),
          f"{walk['energy_j']:.2f} J, about {walk['dtj_k']:.0f} K", ["VERIFICATION.md"])
    m = sim["ideal diode"]["matched"]
    claim("ideal diode drop, 0.05 to 3 A (mV)", (round(m["drop_mv_at_0.05A"], 1), round(m["drop_mv_at_3.0A"], 1)),
          f"{r0(m['drop_mv_at_0.05A'])} to {r0(m['drop_mv_at_3.0A'])} mV lost", ["VERIFICATION.md"])
    rep = load(REPO, "robots", "snappy-v1-board", "out", "checks", "report.json")
    res = rep["results"]
    failed = sorted(k_ for k_, v in res.items() if not v.get("passed"))
    claim("the design checks on the model in Snappy's CAD", (rep["time"], len(res) - len(failed), len(res), failed),
          f"rounded build, {rep['time']}", ["REPORT.md", "VERIFICATION.md"])
    claim("", "", f"{len(res) - len(failed)} of {len(res)} checks pass", ["VERIFICATION.md"])
    assert failed == ["print files", "sources"], failed
    warn = {k_: sum(1 for f_ in res[k_]["findings"] if f_["severity"] == "warn") for k_ in ("edges", "printability")}
    claim("warnings on the printed parts (edges, printability)", warn,
          f"the warnings ({warn['edges']} and {warn['printability']}) are on Snappy v1's own printed parts", ["REPORT.md"])
    fn = load(REPO, "robots", "snappy-v1-board", "out", "fuse_neighbours.json")["least (mm)"]
    assert os.path.getmtime(os.path.join(REPO, "robots", "snappy-v1-board", "out", "fuse_neighbours.json")) >= os.path.getmtime(
        os.path.join(REPO, "robots", "snappy-v1-board", "out", "studio", "parts.bin")), "fuse_neighbours.json is older than the model"
    head = fn["standoff screw's head"]
    claim("nearest to a fuse in the model (mm)", fn,
          f"nearest to a fuse: its socket's housing at {fn['socket housing']:g} mm, a standoff screw's head at {head:g} mm, the "
          f"switch plug at {fn['plug on a header']:g} mm, no printed part within {fn['printed part']:g} mm", ["VERIFICATION.md"])
    claim("", "", f"{head:g} mm from a standoff screw's head", ["spec.md"])
    claim("", "", f"nearest neighbour its socket's housing, {fn['socket housing']:g} mm; no printed part within {fn['printed part']:g} mm",
          ["REPORT.md"])
    claim("", "", f"{fn['socket housing']:g} mm from its socket's nylon housing", ["spec.md"])
    a = load(REPO, "robots", "snappy-v1-board", "out", "summary.json")["total_g"]
    b = load(REPO, "robots", "crab-hd1910-hang", "out", "summary.json")["total_g"]
    claim("mass with the board, and Snappy v1's (g)", (a, b), f"{a} g against {b} g", ["REPORT.md"])
    # the fab's reading of the Gerbers is a record of one day: it must be of the holes the drill files hold today
    holes = {n: len(re.findall(r"^X-?[\d.]+Y-?[\d.]+", open(os.path.join(BOARD, "fab", "gerbers", f"{S.NAME}-{n}.drl")).read(),
                               re.M)) for n in ("PTH", "NPTH")}
    ar = load(HERE, "out", "assembly_rules.json")
    tool = ar["tooling holes"]
    assert not ar["failures"], ar["failures"]

    def jlc_read(name):
        j_ = load(HERE, "reviews", name)
        return j_, {f["file_name"].split("-")[-1][:-4]: f["holes_count"] for f in j_["drill_files"]}
    # (the reading of 2026-12-07 was of the files before the three tooling holes; the one of 2026-12-09 is of today's)
    j0, read0 = jlc_read("2026-12-07-jlcpcb-r3-gerbers.json")
    assert read0["PTH"] == holes["PTH"] and holes["NPTH"] - read0["NPTH"] == len(tool["holes"]), (read0, holes)
    claim("holes JLCPCB read on 2026-12-07", read0,
          f"{read0['PTH']} plated and {read0['NPTH']} unplated holes as in the drill files of that day", ["VERIFICATION.md"])
    j, read = jlc_read("2026-12-09-jlcpcb-r3-gerbers.json")
    assert read == holes, f"JLCPCB read {read} holes on {j['read'][:10]}; the drill files now hold {holes}: upload again, or say so"
    assert j["head"] == "ok" and j["dfmResultCode"] == "RES_OK" and j["file_counts"] == 14, j
    same = hashlib.sha256(open(os.path.join(BOARD, "fab", f"{S.NAME}-gerbers.zip"), "rb").read()).hexdigest() == j["sha256"]
    print(f"the Gerber zip in fab/ is {'the very file' if same else 'NOT byte for byte the file (same holes)'} JLCPCB read on {j['read'][:10]}")
    claim("holes JLCPCB read, and the drill files' now", (read, holes),
          f"{read['PTH']} plated and {read['NPTH']} unplated holes as in the drill files", ["REPORT.md", "VERIFICATION.md"])
    claim("", "", f"the drill files now hold {holes['PTH']} plated and {holes['NPTH']} unplated holes", ["VERIFICATION.md"])
    claim("", "", "it gives no smallest ring this time" if j["min_ring_mm"] is None else f"smallest ring {j['min_ring_mm']:.3f} mm",
          ["VERIFICATION.md"])
    claim("", "", f"{j['smd_pads']['top']} surface-mount pads on top", ["VERIFICATION.md"])
    # JLCPCB's parts matching, preview and quote in the user's account (a record of one day, of the files of fab/)
    aq = load(HERE, "reviews", "2026-12-09-jlcpcb-account-quote.json")
    lines = len(list(csv.DictReader(open(os.path.join(BOARD, "fab", f"{S.NAME}-bom-jlcpcb.csv")))))
    assert aq["parts_detected"] == aq["parts_confirmed"] == lines == sum(aq["lib_type"].values()), (aq, lines)
    qu = aq["quote_usd"]
    assert abs(qu["pcb"] + qu["pcba"] - qu["total"]) < 0.005 and abs(sum(qu[k_] for k_ in (
        "setup", "stencil", "components", "extended_components_fee", "smt_assembly", "hand_soldering", "manual_assembly",
        "nitrogen_reflow")) - qu["pcba"]) < 0.005, qu
    claim("JLCPCB's parts matching and quote (lines, USD)", (lines, qu["total"]),
          f"{aq['parts_confirmed']} of {lines} lines", ["REPORT.md", "VERIFICATION.md"])
    claim("", "", f"${qu['total']:.2f} before shipping", ["REPORT.md", "VERIFICATION.md", "docs/build.md"])
    claim("", "", f"each of the {aq['polarised_parts_agreeing_with_silkscreen']} polarised parts", ["REPORT.md", "VERIFICATION.md"])
    # ---- the checks of 2026-12-08
    far = tool["farthest two apart, mm"]
    cu = min(h["copper, mm (as squares: no less than this)"] for h in tool["holes"])
    claim("tooling holes: farthest two apart, nearest copper (mm)", (far, cu),
          f"{far:.1f} mm between the farthest two, {cu:g} mm or more from any track, via or pad", ["VERIFICATION.md"])
    wall = min(x for v in sp["tooling holes: copper to the hole's wall (mm)"].values() for x in v.values())
    claim("tooling holes: copper to the wall on every layer (mm)", wall, f"copper on all four layers {wall:g} mm from each tooling hole's wall",
          ["VERIFICATION.md"])
    spc = ar["spacing"]
    claim("JLCPCB's part spacing: pairs, least margin (mm)", (spc["pairs within 3 mm"], spc["closest to its limit"][0]["margin_mm"]),
          f"{spc['pairs within 3 mm']} pairs of parts within 3 mm, the closest {spc['closest to its limit'][0]['margin_mm']:g} mm above its limit",
          ["VERIFICATION.md"])
    claim("least IC pin pitch (mm)", ar["least IC pin pitch, mm"], f"pin pitch {ar['least IC pin pitch, mm']:.2f} mm against 0.4", ["VERIFICATION.md"])
    jf = load(HERE, "out", "jlc_footprints.json")
    rec = load(HERE, "reviews", "2026-12-08-jlcpcb-footprints.json")
    assert not jf["failures"] and all(jf["self_tests"].values()), jf["failures"]
    now = {r: (p["lcsc"], p["placement_rotation"], p["ok"]) for r, p in jf["parts"].items()}
    then = {r: (p["lcsc"], p["placement_rotation"], p["fits"]) for r, p in rec["parts"].items()}
    assert now == then, "the placement file is not the one in verify/reviews/2026-12-08-jlcpcb-footprints.json: write the record again"
    assert {c: v["sha256"] for c, v in jf["records"].items()} == {c: v["sha256"] for c, v in rec["records"].items()}, \
        "JLCPCB's records are not the ones the committed record names"
    pol = [p for p in jf["parts"].values() if p["judged"] != "either way round"]
    named = [p for p in jf["parts"].values() if p["judged"] == "by pin name"]
    off = max(q["off_mm"] for p in jf["parts"].values() for q in p["pads"])
    lead = max(p["leads_past_our_copper_mm"] for p in jf["parts"].values())
    wrong = len(rec["before_the_fix"][next(iter(rec["before_the_fix"]))])
    claim("JLCPCB's footprints: parts, part numbers, polarised, wrong before", (len(jf["parts"]), len(jf["records"]), len(pol), wrong),
          f"{wrong} of the {len(pol)} polarised parts were turned wrongly", ["VERIFICATION.md", "REPORT.md"])
    claim("", (off, lead, len(named)), f"{sum(p['ok'] for p in jf['parts'].values())} of {len(jf['parts'])} fit, pad centres within {off:.2f} mm of ours, "
          f"no lead more than {lead:g} mm past our copper", ["VERIFICATION.md"])
    claim("", "", f"agree with ours on all {len(named)} parts that have them", ["VERIFICATION.md"])
    claim("", "", f"each of the {len(jf['records'])} part numbers", ["VERIFICATION.md"])
    co = load(HERE, "out", "corners.json")
    assert all(v["found"] for v in co["known errors"].values()), co["known errors"]
    broke = sorted(k for blk in ("power switch", "direction signal", "ideal diode") for k, v in co[blk]["results"].items()
                   if not v["stack passes"])
    assert broke == ["release after nine low bits, ns", "release after one low bit, ns"], broke   # what the documents say
    ps, ds, dd = (co[k_]["results"] for k_ in ("power switch", "direction signal", "ideal diode"))

    def row(name, a_, b_):
        claim(f"corners: {name}", "", f"| {a_} | {b_} |", ["VERIFICATION.md"])
    v = ps["start: inrush, A"]
    row("inrush", f"{v['nominal']:.0f} A", f"{v['stack']:.0f} A")
    v = ps["start: Q2 warms by, K"]
    row("Q2 at the start", f"{v['nominal']:.0f} K", f"{v['stack']:.0f} K")
    v = ps["on: gate drive, V"]
    row("gate drive", f"{v['nominal']:.1f} V", f"{v['stack']:.1f} V")
    v = ps["off under stall: Q2 warms by, K"]
    row("Q2 at switch-off", f"{v['nominal']:.0f} K", f"{v['stack']:.0f} K")
    claim("", "", f"({v['stack']:.0f} K at the worst ends of the parts' tolerances)", ["spec.md"])
    v = ds["enable, ns"]
    row("enable", f"{v['nominal']:.0f} ns", f"{v['stack']:.0f} ns")
    v = ds["hold after one low bit, ns"]
    row("hold", f"{v['nominal']:.0f} ns", f"{v['stack']:.0f} ns")
    v = ds["release after one low bit, ns"]
    v9 = ds["release after nine low bits, ns"]
    worst = max(v["stack"], v9["stack"]) / 1000
    row("release", f"**{v['nominal']:.0f} ns**", f"**{worst:.1f} µs**")
    lo = min(v["random boards"]["least"], v9["random boards"]["least"]) / 1000
    hi = max(v["random boards"]["most"], v9["random boards"]["most"]) / 1000
    claim("release over the random boards (us)", (round(lo, 3), round(hi, 3)), f"{lo:.2f} to {hi:.2f} µs over the 200 random boards",
          ["VERIFICATION.md"])
    claim("", "", f"({lo:.2f}-{hi:.2f} µs over the parts' tolerances, {worst:.1f} µs", ["spec.md"])
    v = dd["lost at 3 A, mV"]
    row("ideal diode", f"{v['nominal']:.0f} mV", f"{v['stack']:.0f} mV")
    v = dd["Pi on USB, board off: Q4 base-emitter in reverse, V"]
    row("Q4 in reverse", f"{v['nominal']:.1f} V", f"{v['stack']:.1f} V")
    st10 = co["switch opened after ten seconds of stall"]
    t0, t1 = st10["junction before, C (typical to worst, estimates)"], st10["junction at the end, C: nominal pulse"]
    claim("the switch after ten seconds of stall (C)", (t0, t1), f"{t0[0]:.0f}-{t0[1]:.0f} °C", ["VERIFICATION.md", "spec.md"])
    claim("", "", f"{t1[0]:.0f}-{t1[1]:.0f} °C", ["VERIFICATION.md", "spec.md", "REPORT.md"])
    for r in rows:
        print("  ".join(str(x) for x in r)[:230])
    print(f"{len(rows)} claims, {bad} not found as written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
