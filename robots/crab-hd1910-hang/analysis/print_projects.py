"""Bambu Studio projects for crab-hd1910-hang's printed parts (2026-10-23, the user: the four legs, the two body plates
and what fastens between them first, the electronics not yet; then the arms): one project per bed, each in one filament
and one set of print settings; set A the first leg alone (the user assembles one leg first), set B the body plates, the
other three legs and the battery stops, set C the two arms. Not the shell and the face bracket: the head is still being
designed (the user); the shell prints in one piece in two colours (AMS). The parts as the printability check turned them (out/print/stl, from export_print_parts.py),
in rows centred on the bed, 20 mm apart where the bed has room and down to 8 where it hasn't (Bambu Studio's own
arrange left 25 mm gaps and put a part on a second bed or not, run to run).
Open one, slice, print. Each is sliced here once: on one bed, its time and grams.

The settings, from slicing every part five ways (2026-10-23): the limb brackets 4 walls and 25 % gyroid (their 3 mm
yoke arms print solid; Bambu's default left them a sparse core), the ring spacers with them (4 walls wrap their two
screw holes solid; the gyroid left is 8 % of a ring, under 3-5 MPa of clamp: 100 % gained little, the user agreed); the
bottom plate 4 walls (its hip bosses are clamped and hold the yaw bearings); the rest Bambu's default (2 walls, 15 %
grid), which prints them solid anyway: they are thin.

Bambu Studio is not installed: mount the user's DMG read-only first (memory: bambu-studio-cli) and pass the app.

    .venv/bin/python robots/crab-hd1910-hang/analysis/print_projects.py <BambuStudio.app> [project ...]
        [--deliver <folder>]
        -> out/print/projects/<project>.3mf, <project>.png (the bed), projects.json (time and grams per bed);
           --deliver: the projects in <folder>/A_.../B_.../C_..., with README.txt and beds_from_above.png

The parts are this build's (out/print/parts.json, written by export_print_parts.py with the build; 2026-10-26): a part a
project names that the build no longer makes is left out and reported, and a printed part no project takes is listed
(README), never dropped silently.
"""
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from print_slice import flatten

HERE = Path(__file__).resolve().parents[1]
STL, STEP = HERE / "out" / "print" / "stl", HERE / "out" / "print" / "step"
OUT = HERE / "out" / "print" / "projects"
MACHINE, PROCESS = "Bambu Lab P1S 0.4 nozzle", "0.20mm Standard @BBL X1C"
PLA, TPU = "Bambu PLA Basic @BBL P1S 0.4 nozzle", "Bambu TPU 95A @BBL X1C"   # (TPU 95A: the user's spool,
# 2026-10-23; Bambu lists the P1S for this profile. Not "95A HF": a plain 95A spool under-extrudes at its flow)
RED, BLACK = "#C12E1F", "#000000"           # Bambu PLA Basic Red and Black (README, Colours), for Bambu Studio's view
SUPPORT = {"enable_support": "1", "support_type": "tree(auto)"}       # only where a part needs it
BRACKET = {"wall_loops": "4", "sparse_infill_density": "25%", "sparse_infill_pattern": "gyroid"}
LEGS = ("LM", "LR", "RM", "RR")
FIRST = ("LM",)                             # the leg assembled first (set A); the others in set B
ARMS = ("LF", "RF")
REST = tuple(l for l in LEGS if l not in FIRST)
BED, EDGE = 256.0, 5.0                      # the P1S's bed (mm), its edges kept clear
GAPS = (20.0, 16.0, 12.0, 8.0)              # mm between parts: the widest that keeps a project on one bed
NO_GO = (0.0, 18.0, 0.0, 28.0)              # x0, x1, y0, y1: the bed's corner kept clear (the machine's bed_exclude_area)


def brackets(legs):
    return ([(f"{l}_hip__coxa_bracket", f"{l} coxa bracket") for l in legs]
            + [(f"{l}_calf__calf_blade", f"{l} calf blade") for l in legs])


def spacers(legs):
    return ([(f"{l}_hip__J1_ring_disc", f"{l} J1 ring spacer") for l in legs]
            + [(f"{l}_calf__J2_ring_disc", f"{l} J2 ring spacer") for l in legs])


def thigh(legs):
    return ([(f"{l}_thigh__thigh_plates", f"{l} thigh plate") for l in legs]
            + [(f"{l}_thigh__thigh_rear", f"{l} thigh rear cover") for l in legs])


def arm(parts):
    """[(link, part, name)] -> both arms' (stl stem, part name)."""
    return [(f"{a}_{link}__{part}", f"{a} {name}") for link, part, name in parts for a in ARMS]


A, B = f"A_{'_'.join(FIRST)}", f"B_{'_'.join(REST)}"
PROJECTS = {
    # name: (filament, colour, process changes, [(stl stem, part name)]); one bed each
    f"{A}_1_red_brackets": (PLA, RED, BRACKET, brackets(FIRST) + spacers(FIRST)),
    f"{A}_2_black_thigh": (PLA, BLACK, {}, thigh(FIRST)),
    f"{A}_3_tpu_foot": (TPU, BLACK, {}, [(f"{l}_calf__foot", f"{l} foot") for l in FIRST]),
    "B_body_1_black_bottom_plate": (PLA, BLACK, {"wall_loops": "4"},   # (at 2 walls the hip bosses on it had a sparse
                                    [("base__plate_bottom", "bottom plate")]),   # core under their screws: 0.66 g)
    "B_body_2_black_top_plate": (PLA, BLACK, {},              # (the other legs' thigh plates and rear covers: thin, on
                                 [("base__plate_top", "top plate")] + thigh(REST)),   # its bed with room to spare)
    f"{B}_3_red_brackets": (PLA, RED, BRACKET,
                            brackets(REST) + spacers(REST)
                            + [("base__battery_stop_front", "battery stop front"),
                               ("base__battery_stop_rear", "battery stop rear")]),
    f"{B}_4_tpu_feet": (TPU, BLACK, {}, [(f"{l}_calf__foot", f"{l} foot") for l in REST]),
    "C_arms_1_red_brackets": (PLA, RED, BRACKET,             # (the palm's rear cover here too: a 1.2 mm skin, solid
                              arm([("shoulder", "shoulder_bracket", "shoulder bracket"),   # at any setting)
                                   ("upper_arm", "upper_arm_bracket", "upper arm bracket"),
                                   ("upper_arm", "J2_ring_disc", "J2 ring spacer"),
                                   ("palm", "palm_shell", "palm shell"), ("finger", "finger_jaw", "finger jaw"),
                                   ("palm", "palm_rear", "palm rear cover")])),
    "C_arms_2_black_forearm": (PLA, BLACK, {}, arm([("forearm", "forearm_plates", "forearm plate"),
                                                    ("forearm", "forearm_rear", "forearm rear cover")])),
    "C_arms_3_tpu_claws": (TPU, BLACK, {}, arm([("palm", "grip_strip", "palm grip strip"),
                                                ("finger", "grip_strip", "finger grip strip"),
                                                ("palm", "claw_pad", "claw tip cap"), ("finger", "finger_cap", "finger tip cap")])),
}


def profiles(app, filament, changes, work):
    prof = app / "Contents" / "Resources" / "profiles" / "BBL"
    machine = flatten(prof, "machine", MACHINE)
    process = dict(flatten(prof, "process", PROCESS), **SUPPORT, **changes)
    fil = flatten(prof, "filament", filament)
    if MACHINE not in fil.get("compatible_printers", [MACHINE]):   # (Bambu Studio's window swaps such a filament for
        raise SystemExit(f"{filament}: Bambu lists no {MACHINE} for it")   # the printer's default: TPU 90A for the
        # P1P became PLA Basic, 2026-10-23)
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
    """The part's print STL against its STEP: refused if its volume differs by over 3 % (2026-10-23: the shell's STL,
    meshed at a share of each face's size, held a third of its volume); a warning if older than the build."""
    import trimesh
    from build123d import import_step
    stl, step = STL / f"{stem}.stl", STEP / f"{stem}.step"
    r = trimesh.load(stl).volume / import_step(str(step)).volume
    if abs(r - 1.0) > 0.03:
        raise SystemExit(f"{stl.name}: {r:.3f} of its STEP's volume; re-export it (export_print_parts.py)")
    tree = HERE / "out" / "tree.json"
    if tree.exists() and stl.stat().st_mtime < tree.stat().st_mtime - 60:
        print(f"WARNING: {stl.name} is older than the last build: was it exported?", flush=True)


def pack(meshes):
    """Rows across the bed, tallest footprints first, each row and the rows together centred on the bed, as far apart
    as the bed allows (GAPS, widest first: brims stay apart, a part is easier to take off and one coming loose hits
    less; 2026-10-23, the user), clear of NO_GO: each mesh moved to its place (trimesh, in place). Raises if they need
    a second bed even GAPS[-1] apart."""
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
        near = [i for i in place if place[i][1] < NO_GO[3] + gap and place[i][0] < NO_GO[1] + gap]
        if near:                                                # reaching the corner: its row moved right past it,
            moved = {i: list(v) for i, v in place.items()}       # or else everything moved back past it
            for r in rows:
                if any(i in near for i, _ in r):
                    dx = NO_GO[1] + gap - min(moved[i][0] for i, _ in r if i in near)
                    for i, _ in r:
                        moved[i][0] += dx
            if any(moved[i][0] + sizes[i][0] > BED - EDGE for i in moved):
                dy = NO_GO[3] + gap - min(place[i][1] for i in near)
                moved = {i: [v[0], v[1] + dy] for i, v in place.items()}
                if any(moved[i][1] + sizes[i][1] > BED - EDGE for i in moved):
                    continue
            place = moved
        for i, m in enumerate(meshes):
            m.apply_translation([place[i][0] - m.bounds[0, 0], place[i][1] - m.bounds[0, 1], -m.bounds[0, 2]])
        return gap
    raise SystemExit(f"the parts need a second bed ({len(meshes)} parts, {GAPS[-1]} mm apart)")


def built():
    """This build's printed parts, {stem: entry} (out/print/parts.json)."""
    path = HERE / "out" / "print" / "parts.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: build the CAD (its shared_build writes it) or run export_print_parts.py")
    d = json.loads(path.read_text())
    if not d.get("rounded"):
        raise SystemExit(f"{path}: written by a build with CRAB_ROUND=0, its parts' edges not rounded: build rounded first")
    return {e["stem"]: e for e in d["parts"]}


def reconcile(names):
    """The projects' parts against the build's: (missing {project: [stems]}, unassigned [stems]); the projects' part
    lists keep only what the build makes."""
    have = built()
    missing = {}
    for n in names:
        filament, colour, changes, parts = PROJECTS[n]
        gone = [s for s, _ in parts if s not in have]
        if gone:
            missing[n] = gone
            PROJECTS[n] = (filament, colour, changes, [(s, nm) for s, nm in parts if s in have])
    taken = {s for v in PROJECTS.values() for s, _ in v[3]}
    return missing, sorted(s for s in have if s not in taken)


def make(app, name):
    filament, colour, changes, parts = PROJECTS[name]
    work = OUT / "work" / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    m, p, f = profiles(app, filament, changes, work)
    import trimesh
    meshes = []
    have = built()
    for stem, part in parts:
        if have[stem].get("faults"):                 # (export_print_parts read the STL back: not closed, or worse)
            raise SystemExit(f"{stem}.stl: {have[stem]['faults']}")
        sound(stem)
        meshes.append(trimesh.load(STL / f"{stem}.stl"))
        meshes[-1].metadata["name"] = part
    gap = pack(meshes)
    (work / "gap.txt").write_text(f"{gap}\n")
    stls = []
    for mesh, (_, part) in zip(meshes, parts):
        stls.append(work / (part.replace(" ", "_") + ".stl"))
        mesh.export(stls[-1])
    rc, log = cli(app, "--orient", "0", "--arrange", "0", "--load-settings", f"{m};{p}",   # (in place: as packed)
                  "--load-filaments", f, "--outputdir", work, "--export-3mf", f"{name}.3mf", *stls)  # (the 3MF's name:
    (work / "export.log").write_text(log)                                                  # in the outputdir)
    if rc:
        raise SystemExit(f"{name}: export failed (rc {rc}), see {work / 'export.log'}")
    final = OUT / f"{name}.3mf"
    finish(work / f"{name}.3mf", final, colour, name, sorted({**SUPPORT, **changes}))
    return final, work


def finish(src, dst, colour, name, process_keys):
    """The project as exported, with the filament's colour, the parts named without ".stl", the bed named, and the
    process settings changed from Bambu's preset listed as changed (different_settings_to_system: the process's, then
    each filament's, then the printer's). Unlisted, Bambu Studio's window takes the preset's values on opening the project
    (2026-10-23: 15 % grid and no supports shown; the CLI slices with the values as saved either way)."""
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
                s = s.replace('<metadata key="plater_name" value=""/>',
                              f'<metadata key="plater_name" value="{name}"/>')
                data = s.encode()
            zout.writestr(info, data)


def check(app, path, work):
    """Slice the project as saved (its own settings): its beds, minutes and grams; a picture of the bed."""
    out = work / "check"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    rc, log = cli(app, "--slice", "0", "--outputdir", out, path)
    (out / "slice.log").write_text(log)
    res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {}
    beds = res.get("sliced_plates", [])
    summary = {"rc": rc, "error": res.get("error_string"), "beds": len(beds),
               "minutes": [round(b.get("total_predication", 0) / 60) for b in beds],
               "grams": [round(sum(f.get("total_used_g", 0) for f in b.get("filaments", [])), 1) for b in beds]}
    pic = work / "png"                               # (the picture is an action of its own: not with --slice)
    shutil.rmtree(pic, ignore_errors=True)
    pic.mkdir()
    cli(app, "--export-png", "0", "--outputdir", pic, path)
    for old in OUT.glob(f"{path.stem}*.png"):         # (a run that spilled to a second bed left its picture)
        old.unlink()
    for i, png in enumerate(sorted(pic.glob("*.png")), 1):
        shutil.copy(png, OUT / f"{path.stem}{'' if i == 1 else f'_bed{i}'}.png")
    return summary


def main(app, only=(), deliver=None):
    app = Path(app)
    OUT.mkdir(parents=True, exist_ok=True)
    missing, unassigned = reconcile(only or list(PROJECTS))
    for n, gone in missing.items():
        print(f"{n}: not in this build, left out: {', '.join(gone)}", flush=True)
    if unassigned:
        print(f"printed parts in no project: {', '.join(unassigned)}", flush=True)
    report = {}
    for n in only or PROJECTS:
        if not PROJECTS[n][3]:
            print(f"{n}: no parts left in this build, skipped", flush=True)
            continue
        try:
            path, work = make(app, n)
        except SystemExit as e:                     # (one project's fault: reported, the others still made)
            report[n] = {"rc": 1, "error": str(e), "beds": 0, "minutes": [], "grams": []}
            print(f"{n}: NOT MADE: {e}", flush=True)
            continue
        report[n] = check(app, path, work)
        print(f"{n:28s} {report[n]['beds']} bed, {report[n]['minutes']} min, {report[n]['grams']} g", flush=True)
        if report[n]["beds"] != 1 or report[n]["rc"]:
            print(f"WARNING: {n}: {report[n]['beds']} beds, rc {report[n]['rc']}: one bed each was meant", flush=True)
    (OUT / "projects.json").write_text(json.dumps(report, indent=1))
    if deliver:
        hand_over(Path(deliver).expanduser(), report, missing, unassigned)


SETS = {"A": f"A_first_leg_{'_'.join(FIRST)}", "B": f"B_body_and_legs_{'_'.join(REST)}", "C": f"C_arms_{'_'.join(ARMS)}"}
WHAT = {"A": "the first leg, everything for it", "B": "the body plates and the other three legs", "C": "both arms"}


def hand_over(folder, report, missing, unassigned):
    """The projects for the user (as delivered 2026-10-23 in ~/Downloads/crab_leg_test_prints): a folder per set, each
    project's 3MF and bed picture, projects.json, a README with each bed's parts, settings, time and grams, and
    beds_from_above.png (every bed, from above)."""
    import datetime
    folder.mkdir(parents=True, exist_ok=True)
    tree = json.loads((HERE / "out" / "tree.json").read_text()) if (HERE / "out" / "tree.json").exists() else {}
    when = datetime.datetime.fromtimestamp((HERE / "out" / "summary.json").stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    lines = [f"Crab HD-1910 (hanging hips): printed parts, from the CAD build of {when}.", "",
             'Open a project in Bambu Studio (File > Open Project, or double-click), press "Slice plate", print.',
             "Each project is one bed, one filament, its settings saved in it (changed settings show orange).", ""]
    for key, sub in SETS.items():
        names = [n for n in report if n.startswith(f"{key}_")]
        if not names:
            continue
        (folder / sub).mkdir(exist_ok=True)
        lines.append(f"{sub}: {WHAT[key]}")
        for n in names:
            for ext in (".3mf", ".png"):
                if (OUT / f"{n}{ext}").exists():
                    shutil.copy(OUT / f"{n}{ext}", folder / sub / f"{n}{ext}")
            filament, _, changes, parts = PROJECTS[n]
            if not report[n]["beds"]:
                lines.append(f"  {n:30s} NOT MADE: {report[n]['error']}")
                continue
            fil = "TPU 95A (external spool)" if filament == TPU else ("PLA Basic Red" if PROJECTS[n][1] == RED
                                                                       else "PLA Basic Black")
            how = "4 walls, 25 % gyroid" if changes == BRACKET else ("4 walls" if changes else "default")
            r = report[n]
            mins = sum(r["minutes"])
            took = f"{mins // 60} h {mins % 60:02d}" if mins >= 60 else f"{mins} min"
            lines.append(f"  {n:30s} {fil:26s} {how:22s} {took}, {sum(r['grams']):.0f} g")
            names_ = [nm for _, nm in parts]
            lines += [f"      {', '.join(names_[i:i + 6])}" for i in range(0, len(names_), 6)]
        lines.append("")
    if missing:
        lines.append("Left out, not in this build (merged or removed): "
                     + "; ".join(f"{n}: {', '.join(g)}" for n, g in missing.items()))
    if unassigned:
        lines.append("Printed parts in no project here: " + ", ".join(unassigned))
    lines += ["", "Times and grams: Bambu Studio's estimate; tree supports where needed (threshold 30, the default).",
              "- The parts stand as the printability check chose: don't auto-orient.",
              "- TPU: Bambu's \"TPU 95A\" profile (listed for the P1S). For a 95A HF spool, pick \"Bambu TPU 95A HF\" instead.",
              "- The .png next to each project is its bed; beds_from_above.png shows every bed in one picture."]
    (folder / "README.txt").write_text("\n".join(lines) + "\n")
    shutil.copy(OUT / "projects.json", folder / "projects.json")
    pngs = [OUT / f"{n}.png" for n in report if (OUT / f"{n}.png").exists()]
    if pngs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = 4
        rows_ = -(-len(pngs) // cols)
        fig, axs = plt.subplots(rows_, cols, figsize=(4 * cols, 4 * rows_))
        for ax in fig.axes:
            ax.axis("off")
        for ax, png in zip(fig.axes, pngs):
            ax.imshow(plt.imread(png))
            ax.set_title(png.stem, fontsize=9)
        fig.tight_layout()
        fig.savefig(folder / "beds_from_above.png", dpi=70)
        plt.close(fig)
    print(f"delivered to {folder}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    dest = None
    if "--deliver" in a:
        i = a.index("--deliver")
        dest, a = a[i + 1], a[:i] + a[i + 2:]
    main(a[0], tuple(a[1:]), dest)
