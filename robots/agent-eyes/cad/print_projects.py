"""Bambu Studio projects for Agent Eyes' printed parts (2026-11-08, the user: "grouped by colour / print settings as we
do for the robot", i.e. robots/crab-hd1910-hang/analysis/print_projects.py): one project per bed, each in one filament
and one set of print settings, the parts as the CAD exports them for printing (out/stl: each turned the way it
prints, standing on the bed; check 13 holds them to that), in rows centred on the bed, as far apart as it allows.

The settings are docs/assembly.md's for every part: PLA Basic, 0.16 mm layers ("0.16mm Optimal @BBL X1C", which Bambu
lists for the P1S), 3 walls, 25 % gyroid, tree supports where the slicer finds them needed (the frame's blocks, hinge
knuckles and floor openings; the temples' middle knuckle). Two colours: the frame and temples in the frame's colour
(black, the CAD's near-black), the lids and covers in the accent (orange in the CAD; any PLA Basic, or the same one).

Bambu Studio is not installed: mount the user's DMG read-only first (memory: bambu-studio-cli) and pass the app.

    .venv/bin/python robots/agent-eyes/cad/print_projects.py <BambuStudio.app> [--deliver <folder>]
        -> out/print/projects/<project>.3mf, <project>.png (the bed), projects.json (time and grams per bed);
           --deliver: those in <folder>, with README.txt and beds_from_above.png

Every printed part the build makes (out/print_files.json) goes into a project, or the script stops: none is dropped.
"""
import datetime
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
STL, STEP = HERE / "out" / "stl", HERE / "out" / "step"
OUT = HERE / "out" / "print" / "projects"
MACHINE, PROCESS = "Bambu Lab P1S 0.4 nozzle", "0.16mm Optimal @BBL X1C"
PLA = "Bambu PLA Basic @BBL P1S 0.4 nozzle"
BLACK, ORANGE = "#000000", "#FF6A13"     # Bambu PLA Basic Black and Orange, for Bambu Studio's view only: the spool you
#                                          load is the colour it prints
SETTINGS = {"wall_loops": "3", "sparse_infill_density": "25%", "sparse_infill_pattern": "gyroid",
            "enable_support": "1", "support_type": "tree(auto)"}
BED, EDGE = 256.0, 5.0                   # the P1S's bed (mm), its edges kept clear
GAPS = (20.0, 16.0, 12.0, 8.0)           # mm between parts: the widest that keeps a project on one bed
NO_GO = (0.0, 18.0, 0.0, 28.0)           # x0, x1, y0, y1: the bed's corner kept clear (the machine's bed_exclude_area)

PROJECTS = {
    # name: (colour, colour's name, [(stl stem, part name)]); one bed each
    "1_black_frame_and_temples": (BLACK, "PLA Basic Black (the frame's colour)",
                                  [("front_frame", "front frame"), ("temple_L", "temple L"), ("temple_R", "temple R")]),
    "2_accent_lids_and_covers": (ORANGE, "PLA Basic, the accent colour (orange in the CAD)",
                                 [("lid_L", "lid L"), ("lid_R", "lid R"), ("cover_L", "cover L"), ("cover_R", "cover R")]),
}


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
    out["from"] = "system"               # ("User" makes the CLI call the printer and process incompatible)
    return out


def profiles(app, work):
    prof = app / "Contents" / "Resources" / "profiles" / "BBL"
    machine = flatten(prof, "machine", MACHINE)
    process = dict(flatten(prof, "process", PROCESS), **SETTINGS)
    fil = flatten(prof, "filament", PLA)
    for name, d in (("process", process), ("filament", fil)):
        if MACHINE not in d.get("compatible_printers", [MACHINE]):
            raise SystemExit(f"{d['name']}: Bambu lists no {MACHINE} for it")
    paths = []
    for name, d in (("machine", machine), ("process", process), ("filament", fil)):
        p = work / f"{name}.json"
        p.write_text(json.dumps(d, indent=1))
        paths.append(p)
    return paths


def cli(app, *args):
    r = subprocess.run([str(app / "Contents" / "MacOS" / "BambuStudio"), *map(str, args)], capture_output=True,
                       text=True, timeout=900)
    return r.returncode, r.stdout + r.stderr


def sound(stem):
    """The print STL against its STEP: refused if its volume differs by over 1 % or it is older than the build."""
    import trimesh
    from build123d import import_step
    stl, step = STL / f"{stem}.stl", STEP / f"{stem}.step"
    m = trimesh.load(stl)
    if not m.is_watertight:
        raise SystemExit(f"{stl.name}: not closed")
    r = m.volume / import_step(str(step)).volume
    if abs(r - 1.0) > 0.01:
        raise SystemExit(f"{stl.name}: {r:.3f} of its STEP's volume")
    tree = HERE / "out" / "tree.json"
    if stl.stat().st_mtime < tree.stat().st_mtime - 60:
        raise SystemExit(f"{stl.name} is older than the last build")
    return m


def pack(meshes):
    """Rows across the bed, deepest footprints first, each row and the rows together centred on the bed, as far apart
    as the bed allows (GAPS, widest first), clear of NO_GO: each mesh moved to its place (in place). Raises if they need
    a second bed."""
    sizes = [tuple(map(float, m.extents[:2])) for m in meshes]
    span = BED - 2 * EDGE
    for gap in GAPS:
        rows, x = [[]], 0.0
        for i in sorted(range(len(sizes)), key=lambda i: -sizes[i][1]):
            if rows[-1] and x + sizes[i][0] > span:
                rows.append([])
                x = 0.0
            rows[-1].append((i, x))
            x += sizes[i][0] + gap
        heights = [max(sizes[i][1] for i, _ in r) for r in rows]
        if max(sizes[i][0] for i, _ in rows[0]) > span or sum(heights) + gap * (len(rows) - 1) > span:
            continue
        place, y = {}, (BED - sum(heights) - gap * (len(rows) - 1)) / 2
        for r, h in zip(rows, heights):
            x0 = (BED - (r[-1][1] + sizes[r[-1][0]][0])) / 2
            for i, x in r:
                place[i] = [x0 + x, y + (h - sizes[i][1]) / 2]
            y += h + gap
        if any(place[i][1] < NO_GO[3] + gap and place[i][0] < NO_GO[1] + gap for i in place):
            dy = NO_GO[3] + gap - min(place[i][1] for i in place)
            place = {i: [v[0], v[1] + dy] for i, v in place.items()}
            if any(place[i][1] + sizes[i][1] > BED - EDGE for i in place):
                continue
        for i, m in enumerate(meshes):
            m.apply_translation([place[i][0] - m.bounds[0, 0], place[i][1] - m.bounds[0, 1], -m.bounds[0, 2]])
        return gap
    raise SystemExit(f"the parts need a second bed ({len(meshes)} parts, {GAPS[-1]} mm apart)")


def reconcile():
    """Every printed part of the build in exactly one project, and every project's part in the build."""
    built = {Path(v[0]).stem for v in json.loads((HERE / "out" / "print_files.json").read_text()).values()}
    taken = [s for v in PROJECTS.values() for s, _ in v[2]]
    if sorted(taken) != sorted(built):
        raise SystemExit(f"projects {sorted(taken)} against the build's printed parts {sorted(built)}")


def make(app, name):
    colour, _, parts = PROJECTS[name]
    work = OUT / "work" / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    m, p, f = profiles(app, work)
    meshes = [sound(stem) for stem, _ in parts]
    gap = pack(meshes)
    stls = []
    for mesh, (_, part) in zip(meshes, parts):
        stls.append(work / (part.replace(" ", "_") + ".stl"))
        mesh.export(stls[-1])
    rc, log = cli(app, "--orient", "0", "--arrange", "0", "--load-settings", f"{m};{p}",   # (in place: as packed)
                  "--load-filaments", f, "--outputdir", work, "--export-3mf", f"{name}.3mf", *stls)
    (work / "export.log").write_text(log)
    if rc:
        raise SystemExit(f"{name}: export failed (rc {rc}), see {work / 'export.log'}")
    final = OUT / f"{name}.3mf"
    finish(work / f"{name}.3mf", final, colour, name, sorted(SETTINGS))
    return final, work, gap


def finish(src, dst, colour, name, process_keys):
    """The project as exported, with the filament's colour, the parts named without ".stl", the bed named, and the
    process settings changed from Bambu's preset listed as changed (different_settings_to_system), or Bambu Studio's
    window shows the plain preset on opening it (memory: bambu-studio-cli)."""
    zin = zipfile.ZipFile(src)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "Metadata/project_settings.config":
                d = json.loads(data)
                d["filament_colour"] = [colour] * len(d.get("filament_colour", [colour]))
                diff = list(d.get("different_settings_to_system") or ["", "", ""])
                diff[0] = ";".join(process_keys)
                d["different_settings_to_system"] = diff
                data = json.dumps(d, indent=4).encode()
            elif info.filename == "Metadata/model_settings.config":
                s = re.sub(r'(key="name" value="[^"]+)\.stl"', r'\1"', data.decode())
                s = s.replace('<metadata key="plater_name" value=""/>', f'<metadata key="plater_name" value="{name}"/>')
                data = s.encode()
            zout.writestr(info, data)


def check(app, path, work):
    """Slice the project as saved (its own settings): its beds, minutes and grams, support grams; a picture of the bed."""
    out = work / "check"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    rc, log = cli(app, "--slice", "0", "--outputdir", out, path)
    (out / "slice.log").write_text(log)
    res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {}
    beds = res.get("sliced_plates", [])
    support = [round(sum(v for k, v in b.get("feature_type_times", {}).items() if "upport" in k) / 60) for b in beds]
    summary = {"rc": rc, "error": res.get("error_string"), "beds": len(beds),
               "minutes": [round(b.get("total_predication", 0) / 60) for b in beds],
               "grams": [round(sum(f.get("total_used_g", 0) for f in b.get("filaments", [])), 1) for b in beds],
               "support_minutes": support}
    pic = work / "png"
    shutil.rmtree(pic, ignore_errors=True)
    pic.mkdir()
    cli(app, "--export-png", "0", "--outputdir", pic, path)
    for old in OUT.glob(f"{path.stem}*.png"):
        old.unlink()
    for i, png in enumerate(sorted(pic.glob("*.png")), 1):
        shutil.copy(png, OUT / f"{path.stem}{'' if i == 1 else f'_bed{i}'}.png")
    return summary


def took(mins):
    return f"{mins // 60} h {mins % 60:02d}" if mins >= 60 else f"{mins} min"


def hand_over(folder, report):
    folder.mkdir(parents=True, exist_ok=True)
    when = datetime.datetime.fromtimestamp((HERE / "out" / "summary.json").stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    lines = [f"Agent Eyes: the printed parts, from the CAD build of {when}.", "",
             'Open a project in Bambu Studio (File > Open Project, or double-click), press "Slice plate", print.',
             "Each project is one bed, one filament, its settings saved in it (changed settings show orange):",
             "0.16 mm layers (0.16mm Optimal), 3 walls, 25 % gyroid infill, tree supports where needed.", ""]
    for n, r in report.items():
        _, fil, parts = PROJECTS[n]
        for ext in (".3mf", ".png"):
            if (OUT / f"{n}{ext}").exists():
                shutil.copy(OUT / f"{n}{ext}", folder / f"{n}{ext}")
        lines.append(f"{n:28s} {fil}")
        lines.append(f"  {took(sum(r['minutes']))}, {sum(r['grams']):.0f} g "
                     f"(supports {took(sum(r['support_minutes']))} of it); {r['gap']:.0f} mm between parts")
        lines.append(f"  {', '.join(nm for _, nm in parts)}")
        lines.append("")
    lines += ["Notes:",
              "- The parts stand as the CAD turned them for printing: don't auto-orient. The frame prints upside down",
              "  on the brow bar's top, the temples on their outer faces, the lids top face down, the covers head side down.",
              "- 2 takes any PLA Basic: load the accent colour you want (or black again) and map the project's",
              "  filament to it when Bambu Studio asks. Orange here is only the CAD's colour.",
              "- The frame's supports sit under the blocks' wall tops, the hinge knuckles and the blocks' floor",
              "  openings; the temples' under the middle knuckle. Take them off gently at the knuckles.",
              "- Times and grams: Bambu Studio's estimate.",
              "- The .png next to each project is its bed; beds_from_above.png shows both."]
    (folder / "README.txt").write_text("\n".join(lines) + "\n")
    shutil.copy(OUT / "projects.json", folder / "projects.json")
    pngs = [OUT / f"{n}.png" for n in report if (OUT / f"{n}.png").exists()]
    if pngs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(pngs), figsize=(5 * len(pngs), 5))
        for ax, png in zip(fig.axes, pngs):
            ax.imshow(plt.imread(png))
            ax.set_title(png.stem, fontsize=10)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(folder / "beds_from_above.png", dpi=80)
        plt.close(fig)
    print(f"delivered to {folder}", flush=True)


def main(app, deliver=None):
    app = Path(app)
    OUT.mkdir(parents=True, exist_ok=True)
    reconcile()
    report = {}
    for n in PROJECTS:
        path, work, gap = make(app, n)
        report[n] = dict(check(app, path, work), gap=gap)
        r = report[n]
        print(f"{n:28s} {r['beds']} bed, {r['minutes']} min, {r['grams']} g, support {r['support_minutes']} min, "
              f"{gap:.0f} mm apart", flush=True)
        if r["beds"] != 1 or r["rc"]:
            raise SystemExit(f"{n}: {r['beds']} beds, rc {r['rc']} ({r['error']}): one bed was meant")
    (OUT / "projects.json").write_text(json.dumps(report, indent=1))
    if deliver:
        hand_over(Path(deliver).expanduser(), report)


if __name__ == "__main__":
    a = sys.argv[1:]
    dest = None
    if "--deliver" in a:
        i = a.index("--deliver")
        dest, a = a[i + 1], a[:i] + a[i + 2:]
    main(a[0], dest)
