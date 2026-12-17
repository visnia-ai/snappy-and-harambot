"""The manufacturing files of the servo driver board, from the routed board (kicad/servo-driver.kicad_pcb):

    .venv/bin/python parts/boards/servo-driver/fab.py

Writes fab/: the Gerbers and drill files (and a zip of them for the fab's upload form), the IPC-D-356 netlist, the
bill of materials and the placement file in JLCPCB's formats (the parts they fit: every part with an LCSC number,
which since r3 includes the six fuses and the two through-hole plug headers), the complete bill of materials (with
what is soldered by hand), the assembly drawing and the schematic as PDFs, and pictures. It refuses to run if KiCad's design rule check of the board is not clean.
"""
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kicad_gen as k  # noqa: E402
import schematic as S  # noqa: E402

KI = os.path.join(HERE, "kicad")
PCB = os.path.join(KI, S.NAME + ".kicad_pcb")
FAB = os.path.join(HERE, "fab")
GERB = os.path.join(FAB, "gerbers")
LAYERS = "F.Cu,In1.Cu,In2.Cu,B.Cu,F.Paste,F.SilkS,B.SilkS,F.Mask,B.Mask,Edge.Cuts"
# JLCPCB's parts library draws some parts turned against KiCad's footprints: what to add to KiCad's rotation so that
# its drawing of the part comes down on our pads the right way round. By LCSC part number, because its drawings
# differ between part numbers in one package (U1's SOT-23-5 has pin 1 at the bottom right, U2's at the bottom left;
# the polymer capacitors' "+" is where KiCad's is, against the usual rule for electrolytic cans). Every entry, and
# every part without one, is checked by verify/jlc_footprints.py, which lays JLCPCB's own footprint for each part
# number on the board by the placement file written here (2026-12-08: the by-package table used until then, the one
# most KiCad-to-JLCPCB tools carry, had C3-C5, D2, J2, J3, U2 and U3 turned wrongly). JLCPCB's preview at the order
# stays the last word: look at every part in POLARISED there before paying.
TURN = {"C125867": 270,     # AO4447A: SOIC-8 drawn with pin 1 at the bottom left
        "C7420354": 180,    # MMBT3906: SOT-23 with pin 1 at the bottom right
        "C5446": 180,       # XC6206P332MR: the same
        "C7834": 180,       # SN74LVC1G126DBVR: SOT-23-5 with pin 1 at the bottom right
        "C23654": 270,      # SN74LVC1G125DBVR: SOT-23-5 with pin 1 at the bottom left
        "C239590": 180,     # ESD5Z5V-2/TR: SOD-523 with the anode (its pin 1) on the left, where KiCad has the cathode
        "C158012": 180,     # B2B-XH-A: pin 1 on the right
        "C157972": 180}     # B8B-XH-A: the same
POLARISED = "Q1 Q2 Q3 Q4 Q5 Q6 U1 U2 U3 U4 D1 D2 D3 D4 C3 C4 C5, and the two headers J2 J3 (latch wall toward the board's middle)"
# through-hole parts the fab fits (JLCPCB solders them by hand: $3.58 an order and $0.0164 a joint, 2026-12-04): the
# placement file gives the middle of each one's pin row (KiCad's footprints have pin 1 as their origin)
THROUGH = {"J2": 2, "J3": 8}                 # reference: pins, 2.5 mm apart
HAND = {"J1": "wire pads: the pack's XT30 pigtail (16 AWG), + to pad 1 (square)",
        "J5": "wire pads: optional switched-pack output (20-22 AWG)"}


def run(*cmd):
    r = subprocess.run([k.KICAD_CLI, *cmd], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"kicad-cli {' '.join(cmd[:3])} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.stdout


def main():
    d = json.load(open(os.path.join(KI, "drc.json")))
    errs = [v for v in d.get("violations", []) if v["severity"] == "error"]
    assert not errs and not d.get("unconnected_items") and not d.get("schematic_parity"), \
        "the board's DRC is not clean: run layout.py first"
    assert os.path.getmtime(os.path.join(KI, "drc.json")) >= os.path.getmtime(PCB) - 1, "drc.json is older than the board"
    shutil.rmtree(FAB, ignore_errors=True)
    os.makedirs(GERB)
    run("pcb", "export", "gerbers", "-o", GERB + "/", "--layers", LAYERS, "--subtract-soldermask", PCB)
    run("pcb", "export", "drill", "--format", "excellon", "--excellon-separate-th", "--excellon-units", "mm",
        "--generate-map", "--map-format", "gerberx2", "-o", GERB + "/", PCB)
    for f in os.listdir(GERB):                       # KiCad's job file is not part of a fab's upload
        if f.endswith(".gbrjob"):
            os.remove(os.path.join(GERB, f))
    run("pcb", "export", "ipcd356", "-o", os.path.join(FAB, S.NAME + ".d356"), PCB)
    with zipfile.ZipFile(os.path.join(FAB, S.NAME + "-gerbers.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(GERB)):
            z.write(os.path.join(GERB, f), f)

    # ---- placement: KiCad's position file, in JLCPCB's columns
    pos = os.path.join(FAB, "pos.csv")
    run("pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "front", "--exclude-dnp", "-o", pos, PCB)
    parts = {p.ref: p for p in S.sch.parts if not p.ref.startswith("#")}
    placed, rows = set(), []
    for r in csv.DictReader(open(pos)):
        ref = r["Ref"]
        lcsc = parts[ref].fields.get("LCSC") if ref in parts else None
        if not lcsc or parts[ref].dnp:
            continue
        rot = float(r["Rot"])
        if ref in THROUGH:
            half = 2.5 * (THROUGH[ref] - 1) / 2
            r["PosX"] = float(r["PosX"]) + half * math.cos(math.radians(rot))
            r["PosY"] = float(r["PosY"]) + half * math.sin(math.radians(rot))
        rot = (rot + TURN.get(lcsc, 0)) % 360
        rows.append([ref, f"{float(r['PosX']):.4f}mm", f"{float(r['PosY']):.4f}mm", "Top", f"{rot:g}"])
        placed.add(ref)
    os.remove(pos)
    with open(os.path.join(FAB, S.NAME + "-cpl-jlcpcb.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        w.writerows(sorted(rows, key=lambda q: (re.sub(r"\d", "", q[0]), int(re.sub(r"\D", "", q[0])))))

    # ---- bills of materials
    groups = {}
    for ref, p in parts.items():
        if ref.startswith(("H", "FID", "TP", "TH")):
            continue
        key = (p.value, p.footprint.split(":")[1], p.fields.get("LCSC", ""), p.fields.get("MPN", ""))
        groups.setdefault(key, []).append(ref)
    def order(refs):
        return sorted(refs, key=lambda r: (re.sub(r"\d", "", r), int(re.sub(r"\D", "", r))))
    with open(os.path.join(FAB, S.NAME + "-bom-jlcpcb.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
        for (val, fp, lcsc, mpn), refs in sorted(groups.items(), key=lambda kv: order(kv[1])[0]):
            on_line = [r for r in refs if r in placed]
            if on_line:
                w.writerow([f"{val} {mpn}".strip(), ",".join(order(on_line)), fp, lcsc])
    with open(os.path.join(FAB, S.NAME + "-bom-all.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designators", "Qty", "Value", "Maker's part", "Footprint", "LCSC", "Fitted by"])
        for (val, fp, lcsc, mpn), refs in sorted(groups.items(), key=lambda kv: order(kv[1])[0]):
            hand = [r for r in refs if r not in placed and not parts[r].dnp]
            for who, rr in (("the fab's line (top side)", [r for r in refs if r in placed and r not in THROUGH]),
                            ("the fab, by hand (through-hole)", [r for r in refs if r in placed and r in THROUGH]),
                            ("hand", hand),
                            ("not fitted (optional)", [r for r in refs if parts[r].dnp])):
                if rr:
                    w.writerow([" ".join(order(rr)), len(rr), val, mpn or HAND.get(rr[0], ""), fp, lcsc, who])
    n_types = len({q[3] for q in csv.reader(open(os.path.join(FAB, S.NAME + "-bom-jlcpcb.csv")))}) - 1

    # ---- drawings and pictures
    run("pcb", "export", "pdf", "-o", os.path.join(FAB, S.NAME + "-assembly-top.pdf"), "--layers", "F.Fab,F.SilkS,Edge.Cuts",
        "--mode-single", "--black-and-white", PCB)
    run("pcb", "export", "pdf", "-o", os.path.join(FAB, S.NAME + "-assembly-bottom.pdf"), "--layers",
        "B.Fab,B.SilkS,Edge.Cuts", "--mode-single", "--black-and-white", "--mirror", PCB)
    shutil.copy(os.path.join(KI, S.NAME + ".pdf"), os.path.join(FAB, S.NAME + "-schematic.pdf"))
    docs = os.path.join(HERE, "docs")
    os.makedirs(docs, exist_ok=True)
    for side in ("top", "bottom"):
        run("pcb", "render", "--side", side, "--width", "1400", "--height", "1400", "--zoom", "0.95", "-o",
            os.path.join(docs, f"board-{side}.png"), PCB)
    by_hand = [r for r, q in parts.items() if r not in placed and not q.dnp and not r.startswith(("H", "FID", "TP", "TH"))]
    assert set(THROUGH) <= placed, "a through-hole part the fab should fit is not in the placement file"
    joints = sum(THROUGH.values())
    print(f"{len(rows)} parts fitted by the fab ({n_types} part types; {len(THROUGH)} of the parts through-hole, "
          f"{joints} joints), {len(by_hand)} by hand, "
          f"{sum(q.dnp for q in parts.values())} not fitted; "
          f"{len(os.listdir(GERB))} Gerber and drill files -> {FAB}")
    print("check in the fab's placement preview before paying:", POLARISED)


if __name__ == "__main__":
    main()
