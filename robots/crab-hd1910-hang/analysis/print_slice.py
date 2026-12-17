"""Slice crab-hd1910-hang's printed parts in Bambu Studio (the P1S, 0.4 mm nozzle, PLA Basic, "0.20mm Standard")
with its tree supports switched on (auto, its default threshold), each part as the printability check orients it
(out/print_support.json), and report how much support the slicer itself makes: grams and minutes of support per part
(2026-10-22, the user: eliminate as many support requirements as possible). The check counts every face steeper
than 45 deg however short its reach; the slicer is what the printer will actually do.

Bambu Studio is not installed: mount the user's DMG read-only first (memory: bambu-studio-cli) and pass the app.

    .venv/bin/python robots/crab-hd1910-hang/analysis/print_slice.py <BambuStudio.app> [part ...] [--stl-dir DIR]
        -> out/print_slice.json, out/print_slice/<part>/ (the STL, the 3MF, result.json); with --stl-dir, the oriented
        STLs print_support_cad.py wrote there (STL_DIR), results in DIR/slice/
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE / "analysis"))
MACHINE, PROCESS, FILAMENT = "Bambu Lab P1S 0.4 nozzle", "0.20mm Standard @BBL X1C", "Bambu PLA Basic @BBL P1S 0.4 nozzle"


def flatten(root: Path, kind: str, name: str) -> dict:
    """A BBL profile with its "inherits" chain laid in (by "name"), standalone."""
    by_name = {}
    for f in (root / kind).glob("*.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if "name" in d:
            by_name[d["name"]] = d
    chain, d = [], by_name[name]
    while True:
        chain.append(d)
        if not d.get("inherits"):
            break
        d = by_name[d["inherits"]]
    out = {}
    for d in reversed(chain):
        out.update(d)
    out.pop("inherits", None)
    out["from"] = "system"                   # ("User" makes the CLI call the printer and process incompatible)
    return out


def main(app, only=(), stl_dir=None):
    import trimesh
    from checks.printability import ORIENT
    from hang_compare import glb_items
    app = Path(app)
    prof = app / "Contents" / "Resources" / "profiles" / "BBL"
    work = OUT / "print_slice"
    work.mkdir(exist_ok=True)
    machine, process, filament = (flatten(prof, k, n) for k, n in (("machine", MACHINE), ("process", PROCESS), ("filament", FILAMENT)))
    process.update({"enable_support": "1", "support_type": "tree(auto)"})
    if os.environ.get("BRIDGE_NO_SUPPORT"):          # Bambu Studio's "Don't support bridges" (off by default)
        process["bridge_no_support"] = "1"
    for name, d in (("machine", machine), ("process", process), ("filament", filament)):
        (work / f"{name}.json").write_text(json.dumps(d, indent=1))
    found = json.loads((OUT / "print_support.json").read_text())
    if stl_dir:                                       # oriented STLs from print_support_cad.py (a change not yet built)
        work = Path(stl_dir) / "slice"
        work.mkdir(exist_ok=True)
        for name, d in (("machine", machine), ("process", process), ("filament", filament)):
            (work / f"{name}.json").write_text(json.dumps(d, indent=1))
        found = {f.stem.replace("__", "/"): {"best": "as exported", "support_mm2": {"as exported": float("nan")}, "stl": f}
                 for f in sorted(Path(stl_dir).glob("*.stl"))}
    cache, out = {}, {}
    for key in sorted(found):
        if only and not any(o in key for o in only):
            continue
        link, name = key.split("/")
        if "stl" in found[key]:
            m = trimesh.load(found[key]["stl"])
        else:
            if link not in cache:
                cache[link] = glb_items(OUT, link)
            m = trimesh.util.concatenate([cache[link]["shell_dome"], cache[link]["shell_face"]]) if name == "shell" else cache[link][name].copy()
            R = ORIENT[found[key]["best"]]
            T = np.eye(4)
            T[:3, :3] = R
            m.apply_transform(T)
            m.apply_translation([128 - m.bounds[:, 0].mean(), 128 - m.bounds[:, 1].mean(), -m.bounds[0, 2]])
        d = work / key.replace("/", "__")
        d.mkdir(exist_ok=True)
        stl = d / "part.stl"
        m.export(stl)
        cmd = [str(app / "Contents" / "MacOS" / "BambuStudio"), "--slice", "0",
               "--load-settings", f"{work / 'machine.json'};{work / 'process.json'}", "--load-filaments", str(work / "filament.json"),
               "--outputdir", str(d), "--export-3mf", "part.3mf", str(stl)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
        gcode = d / "plate_1.gcode"
        support_g = support_s = total_g = total_s = None
        feats = {}
        if gcode.exists():
            txt = gcode.read_text(errors="ignore")
            # per-feature extrusion from the G-code: the slicer tags each move's feature ("; FEATURE: <feature>")
            cur, e_by = None, {}
            for line in txt.splitlines():
                if line.startswith(("; FEATURE:", ";TYPE:")):
                    cur = line.split(":", 1)[1].strip()
                elif cur and line.startswith(("G1 ", "G2 ", "G3 ")) and " E" in line and (" X" in line or " Y" in line):
                    # (a move with E alone is the de-retraction priming the nozzle where the next feature starts: it
                    # follows the last feature's tag, so counted it put a dotted line of "support" up each seam)
                    for tok in line.split():
                        if tok.startswith("E"):
                            try:
                                v = float(tok[1:])
                            except ValueError:
                                v = 0.0
                            if v > 0:
                                e_by[cur] = e_by.get(cur, 0.0) + v
            area = np.pi * (1.75 / 2) ** 2                              # mm2 of filament
            feats = {k: round(v * area * 1.24 / 1000, 2) for k, v in e_by.items()}   # g of PLA
            support_g = round(sum(v for k, v in feats.items() if "upport" in k), 2)
            total_g = round(sum(feats.values()), 2)
        plate = (res.get("sliced_plates") or [{}])[0]
        times = plate.get("feature_type_times", {})
        out[key] = {"orientation": found[key]["best"], "check_support_mm2": found[key]["support_mm2"][found[key]["best"]],
                    "support_g": support_g, "total_g": total_g, "features_g": feats,
                    "support_min": round(sum(v for k, v in times.items() if "upport" in k) / 60, 1),
                    "print_min": round(plate.get("total_predication", 0) / 60, 1), "error": res.get("error_string"),
                    "returncode": r.returncode}
        print(f"{key:36s} {found[key]['best']:>3s} check {out[key]['check_support_mm2']:6.0f} mm2 -> slicer support "
              f"{support_g} g of {total_g} g, {out[key]['support_min']} of {out[key]['print_min']} min", flush=True)
    (work / "print_slice.json" if stl_dir else OUT / "print_slice.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[2:]
    sd = None
    if "--stl-dir" in a:
        i = a.index("--stl-dir")
        sd, a = a[i + 1], a[:i] + a[i + 2:]
    main(sys.argv[1], tuple(a), sd)
