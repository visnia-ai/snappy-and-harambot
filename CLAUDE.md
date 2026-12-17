# robotics: guide for agents (and people)

One repository for designing small printed robots end to end: a written spec, bought parts with sources, parametric
CAD, rule-based design checks and stress tests, a MuJoCo model generated 1:1 from the CAD, training and vetting, and
Robot Studio to look at all of it in the browser. Several sessions may work here at once, each on its own robot.
Read this file, then the `CLAUDE.md` of the robot folder you work in, before changing anything.

If a `CLAUDE.local.md` exists at the root, read it too: it holds this checkout's own working rules (not committed).
Where this guide and a tool disagree, the tool is behind: say so.

## Layout

```
AGENTS.md, CLAUDE.md     this guide (AGENTS.md points here); every robot folder has its own pair
pyproject.toml, uv.lock  one uv workspace for everything (Python 3.12): gym, studio
checks/                  the design checklist, robot-agnostic; known-error tests in checks/tests
gym/                     robogym: training and vetting for any servo robot (robots/ manifests, tasks/, runs/, bundles/)
studio/                  Robot Studio: every robot's assembly, checks, build sheet, training and policies (README.md)
parts/PARTS.md           bought parts the robots share or choose between
parts/boards/            boards of our own (servo-driver: a driver board for Snappy v1, a proof of concept; scripts write its KiCad project)
robots/
  _template/             copy this to start a robot
  crab-bot/              22-joint crab (the Mini, cad/crab_mini.py), kept as a reference, hidden in Studio
  crab-hd1910-hang/      Snappy v1, the crab: Feetech HD-1910 servos, hanging hips
  snappy-v1-board/       Snappy v1 with the servo driver board fitted, a proof of concept beside it (built by Snappy v1's own CAD script)
  agent-eyes/            camera glasses that let an AI agent see and hear what the wearer does (CAD, firmware, software)
  harambot-v1.1/         Harambot v1.1, the printed monkey (own pyproject for its CAD; mico-mujoco/ holds its MuJoCo
                         model, envs, trainers, Studio adapter; Pi runtime and iPhone remote in hardware/, ios/)
tools/                   repository tools
```

Inside a robot folder: `AGENTS.md` + `CLAUDE.md` (what is particular to it), `README.md` (what it is, how to rebuild
it, current state), `robot.toml` (registers it: id, name, frame, its gym manifest, its Robot Studio adapter and port),
`spec.md`, `docs/`, `cad/`, `analysis/`, `checks_config.py` (`inputs()` -> `checks.design.DesignInputs`), and
generated `out*/` (step/, stl/, glb/, mesh/, mjcf/, tree.json, summary.json,
checks/) that is never edited by hand and never committed.

## Setup and commands

Needs uv, Git LFS (part models, `.gitattributes`) and, for Studio's web app, Node 20+. Without the LFS files the
`.step`/`.stl` models are small text pointers and the CAD fails to load them.

```bash
git lfs install && git lfs pull           # once per checkout, before building any CAD
uv sync --group dev                       # once per checkout; .venv at the root
.venv/bin/python -m pytest                # checker, gym and Studio tests
```

| Task | Command (from the repository root) |
|---|---|
| Rebuild a crab | `cd robots/crab-bot && ../../.venv/bin/python cad/crab_mini.py` (each design's README has its own) |
| Check a design | `.venv/bin/python -m checks.run robots/crab-bot` (`--quick` skips pictures, `--full` adds the full-range sweep, `--only`/`--skip` choose checks, `--profile` writes a cProfile; exits 1 on a FAIL; every stage timed in report.json) |
| Test the checkers | `.venv/bin/python -m pytest checks/tests` |
| Check a robot in MuJoCo | `cd gym && ../.venv/bin/robogym check crab-mini` |
| Train a crab | `cd gym && ../.venv/bin/robogym train --robot crab-mini --task walk-v3` |
| Harambot v1.1 (build, checks, training, the robot) | its own commands: `robots/harambot-v1.1/CLAUDE.md` (its checks run only on request, below) |
| Remote GPUs | `.venv/bin/robogym remote status` (see Remote GPUs) |
| Robot Studio | `.venv/bin/python -m studio` (one process for every robot.toml; `--robot crab-hd1910-hang` opens that robot first, on its port; the robot menu switches robots in the page) |
| Parts for Studio's exploded view | `.venv/bin/python -m tools.export_parts robots/crab-bot` (any design with a checks_config; Harambot v1.1: its own `export_parts.py`) |
| robogym dashboard | `cd gym && ../.venv/bin/robogym serve` (http://localhost:8100) |
| Before a push | `.venv/bin/python tools/integration_test.py` (everything, every robot rebuilt; `--no-build`, `--only`, `--robot`, `--fast`) |

Don't use `uv run` inside a subfolder: the environment lives at the root. Studio's web app is built with
`cd studio/web && npm ci && npm run build` (after frontend changes).

## Tools

- **build123d 0.13 on OpenCascade 8.0 (OCP 8.0.1)**: the CAD for the crabs is Python; exports STEP, STL and GLB.
  Harambot v1.1's CAD is written against FreeCAD's `Part` API, which its `occ.py` provides on OCP 7.8, in that
  folder's own environment (`robots/harambot-v1.1/pyproject.toml`; it does not import on the root's OCP 8).
- **bd_warehouse**: standard fasteners: ISO 4762, ISO 14583, ISO 1207 screws; Ruthex, CNC Kitchen, Hilitchi and
  McMaster heat-set inserts; clearance, tap and insert hole sizes. Fasteners in a design come from here.
- **FreeCAD 1.1.4** (`/Applications/FreeCAD.app`), headless only:
  `/Applications/FreeCAD.app/Contents/Resources/bin/freecadcmd script.py`. It has its own Python 3.11, so run it as a
  separate process on STEP files the CAD writes; do not import it from the main environment. It bundles **CalculiX**
  (`ccx`) and **gmsh**: use them, through FreeCAD's FEM workbench, for the stress tests of printed parts. Inspecting
  models is Robot Studio's job (Assembly with section planes, Checks with findings on the model).
- **MuJoCo 3.15**: robogym runs CPU worlds in parallel here and MuJoCo Warp on an NVIDIA GPU (`--extra gpu`).
  Harambot v1.1's own trainers (`robots/harambot-v1.1/mico-mujoco`) use SB3 on the CPU and Brax (JAX) on the GPU;
  JAX is an optional group (`train-jax` at the root, `gpu` in that project), used by nothing else.
- **Robot Studio** (`studio/`): FastAPI and React/three.js; one process, one adapter per robot, loaded when first
  opened (`studio/README.md`). Tabs: Assembly, Build (BOM, docs), Checks (report, findings on the model, re-runs),
  Training (local or on a GPU profile), Policies.
- **trimesh, python-fcl, scipy, matplotlib**: meshes, collision tests, pictures and sections in the checks.

## Assumptions that hold for every robot

- **Printed parts are PLA Basic.** Density 1.24 g/cm3; heat deflection 57 C at 0.45 MPa (glass transition
  about 60 C); tensile about 35 MPa in the layer plane, 31 MPa across layers; bending modulus about 2.75 GPa;
  brittle next to PETG. (Bambu's PLA Basic TDS V3.0, checked 2026-10-15; checks/PRINTER_P1S.md.) Account for it in
  mass (with the infill factors the CAD uses), in loads and creep near warm servos, and in friction: a PLA foot on
  a hard floor grips at about 0.4 (estimate), so say so, or design in a bought rubber pad.
- **The printer is a Bambu Lab P1S** with the stock 0.4 mm nozzle and one AMS, sliced in Bambu Studio's defaults.
  Its limits (256 x 256 x 250 mm, 0.8 mm thinnest wall, 45 deg overhang, 30 mm bridge, 1 mm smallest hole, holes
  printing about 0.1 mm small, press/snug/slip/free fit windows, 4 colours per print) are in `checks/printer.py`
  with their sources in `checks/PRINTER_P1S.md`; the checks read them from there. A design printed differently
  overrides `DesignInputs.printer` in its `checks_config.py`; nobody edits the numbers into a check.
- **Everything else is bought, not made**: servos, boards, cells, screws, inserts, pads, cables. Nothing is machined.
  Parts come with a supplier and a price (EU shops), with the date checked.
- **Part models**: every non-printed item has a model true to the maker's part. Look for a STEP file: the maker's
  official one first, else a reliable third party's (the distributor, a CAD library such as SnapEDA or Adafruit's CAD
  parts, or a well-used Thingiverse/GrabCAD/Printables model by an identifiable author). **Commit a file only if its
  licence allows passing it on** (Adafruit's MIT and KiCad's CC BY-SA do; most makers' downloads state no licence, and
  GrabCAD's terms forbid it). Otherwise draw the part in `tools/drawn_parts.py`, from the maker's published sizes and
  in the frame of the maker's file, writing to the design's `vendor/drawn/`; say which sizes are measured or
  estimated. The same goes for datasheets, drawings and photos: record the URL, not the file. Check any model against
  the maker's drawing, and record where it came from, its licence and the search (the design's MODEL_SOURCES; check
  10). Committed STEP files and other large binaries go in Git LFS (`.gitattributes`).
- **Shared parts sheet**: `parts/PARTS.md` lists the bought parts the robots share or choose between (chosen items,
  numbers, prices to Luxembourg, model files, what each choice means for the CAD). Read it before choosing or
  modelling a bought part; update it, dated, when you choose one.
- **The design accounts for cables.** Every electrical connection is part of the mechanical design: each connector
  has room to plug and unplug with the robot assembled (plug body, latch and the cable's exit bend); any opening a
  cable passes through during assembly passes its largest connector, or the design says how the cable goes in; a
  cable crossing a joint runs close to its axis with a service loop for the joint's whole range and never through a
  gap that closes during motion; bend radius at least 1x the bundle diameter where fixed and 4x where it flexes; a
  tie point near each connector. Model the cables so the clash and motion checks see them (the crab's are declared in
  `robots/crab-hd1910-hang/checks_config.py`) and
  give every hole cut for a cable a reason that names it.
- **Every hole has a reason and every part is held**: a hole holds a fastener or has a written reason (Harambot v1.1:
  `bore(target, tool, reason)`; the crabs: HOLE_REASONS), and a part without a screw is joined by a recorded bond.
- **Units and frames**: CAD in mm and g; MuJoCo in m and kg. New robots face **x forward, y left, z up** (ROS
  REP 103; `robots/_template` starts that way). A robot with another frame says so in its `CLAUDE.md` and tools
  take it from there; nobody re-frames a robot's CAD to fit a tool. Harambot v1.1: +X is its left, -Y forward, z up.
- **Generated outputs are rebuilt, not committed** (`out*/`, Harambot's exports and MJCF, runs, bundles). The MuJoCo
  model is generated from the CAD by the robot's own code and never edited by hand.
- **Honesty**: a number that is an estimate is labelled as one. A failing check is reported, not loosened. A claim
  about training is backed by a run directory and its evaluation.

## Performance

The build, the exports and the checks run after every change, so their time is the design loop's. A plain build
takes minutes: measure one before quoting a time, and give every slow stage a cap. For build123d and for Harambot
v1.1's `occ.py` alike (both on OCP):

- **No Python loops over 3D data.** Vertices, triangles, point clouds and transforms go into numpy arrays once and
  are processed whole: `np.unique` to merge points, fancy indexing for triangle corners, structured dtypes and
  `tobytes()` for binary files. Not a Python loop, `struct.pack` or dict lookup per element: over millions of
  elements those take minutes.
- **Ask OpenCascade once.** Volume, centre of mass, inertia, bounding box and distance are recomputed from the exact
  geometry on every call: keep the value, and rule pairs out with bounding boxes before an exact distance query.
- **Per-part work in processes, cached by geometry.** Work on one part that doesn't depend on the others (meshing,
  rounding, measuring) runs in a `ProcessPoolExecutor` (threads don't help: OCP holds the GIL) and is cached by the
  part's exact geometry, so an unchanged part costs nothing next time. Guard such scripts with
  `if __name__ == "__main__":`, or every worker process re-runs them. Examples: `robots/harambot-v1.1/part_data.py`,
  the HD-1910 crabs' edge rounding (`out/round_cache/`), `checks/cache.py` (`checks/README.md`, "Speed").
- **A quick build for iterating.** A robot whose full build is slow offers a quicker one and names it in its own
  `CLAUDE.md` (the HD-1910 crabs: `CRAB_ROUND=0`).

A robot's `CLAUDE.md` adds only what is its own (its caches, its quick build, its timings), not these rules again.

## Pipeline

1. **Spec** (`spec.md`): what the robot must do; size, mass and cost targets; sensors and behaviours.
2. **Parts** (`docs/`, a BOM generator, `parts/PARTS.md`): servos and boards chosen from datasheets; masses, torques,
   dimensions and prices with sources.
3. **CAD** (`cad/`): parametric, every dimension named; ordered parts modelled from their makers' files or drawings;
   fasteners, inserts and cables placed explicitly; outputs regenerated in `out*/`.
4. **Checks**: the checklist below, every time the CAD changes, then look at the pictures.
5. **Stress tests**: worst load cases (standing, tripod or single support, falls, payload) as static FEM on the
   printed parts (FreeCAD FEM with CalculiX, PLA properties above), and servo torque against rating.
6. **MuJoCo model**: generated from the CAD by the robot's own code, never edited by hand: same bodies, joints,
   masses, inertias and meshes (checked 1:1).
7. **Training**: a manifest in `gym/robots/`, then `robogym check`, training and vetting reports (`gym/README.md`).
   Harambot v1.1 trains with its own scripts (`robots/harambot-v1.1/mico-mujoco/README.md`).
8. **Iterate**: what the checks, the stress tests and the vetting find goes back into the spec, parts or CAD.

## The checklist

Run on every iteration, end to end, from CAD and parts to the MuJoCo model, through `checks/` (`checks.run
robots/<robot>`), for every robot. Every checker has a part with a known error that it must find (checks/selftests.py,
shared with checks/tests): the runner first makes each checker find its error, and a checker that misses it is not run
and the report says FAIL.

**Exception: harambot-v1.1.** Its checks never run automatically: run them (any runner, any section, inside an
export or `tools/integration_test.py` too) only when the user explicitly asks for a check run. Verify a change there
with a targeted script instead (`robots/harambot-v1.1/CLAUDE.md`).

1. **Spec check**: measure the important dimensions of the parts and make sure they reasonably agree with the
   intended spec. The MuJoCo model must be a 1:1 replica of the CAD model at all times.
   *(checks/spec.py: dimensions against the design's spec table; MJCF bodies, joints, ranges, masses, inertias,
   meshes both ways, collision shapes against the CAD parts they stand for, poses.)*
2. **Motion check**: move each joint through its full range in hundreds of positions and make sure no moving part
   (cables included) touches another part. Use simple shapes and skip pairs whose bounding boxes do not touch so the
   check stays fast. Make sure the centre of gravity is optimised.
   *(checks/motion.py: joint sweeps; parts that overlap at rest; centre of mass against the support polygon,
   standing and on each gait group.)*
3. **Geometry check**: find very thin faces, very small faces, very short edges, and walls that are too thin. Make
   sure a symmetric part is really symmetric. Measure wall thickness by casting rays through the part.
   *(checks/geometry.py)*
4. **Edge check**: make sure each edge has a radius. If an edge must stay sharp, flag it, and add it to the permitted
   sharp edge list only after the user approves. *(checks/edges.py; the design's SHARP_OK list records the approval.
   Three categories are approved for every design (the user, 2026-10-15) and counted in the report: hole, counterbore
   and countersink rims; the edges of a flat face where it seats on a bought part of the same link; the outline of the
   face a part is printed standing on. Since 2026-10-18 the check's rule is "reference" (the user: well-built
   reference robots such as Microduck must count as passing): inside corners, edges recessed over 1 mm inside the
   part's envelope and the outlines of flat faces are permitted too, as those robots print them; outside corners between curved faces
   fail only past 1.0 mm per cm2 of printed surface over the whole robot (Microduck 0.54;
   robots/crab-hd1910-hang/analysis/reference_edges.py), and are warnings under it. `DesignInputs.edge_rule = "strict"`
   keeps the old rule, where every other edge gets a radius. A design's own rounding may still aim at the strict one.)*
5. **Manufacturability check**: for printing, measure the minimum wall thickness and the area that needs support.
   *(checks/printability.py, against the printer in checks/printer.py: also the build volume, bridges, the smallest
   hole and the AMS's colours)*
6. **Fastener check**: use standard screws and inserts from a library. Make sure each fastener goes through its hole
   with clearance, aligns with a threaded hole, and engages the thread to the correct depth. *(checks/fasteners.py;
   a printed hole is judged at the size it prints. Fasteners the library lacks are one failure for the whole design,
   counted by type; given their catalogue sizes, each one's fit is still checked. Press, snug, slip and free fits
   between printed and bought round parts: checks/fits.py, from the design's declared fits)*
7. **Hole check**: make sure each hole has a fastener in it. If a hole has no fastener, write the reason for the hole.
   *(checks/holes.py: round holes and openings of any shape; a reason is the design's HOLE_REASONS, or the bore tool
   that cut the hole with its reason, `DesignInputs.bores`. The check is for holes cut into a part: an opening that is
   the part's own inner outline (a ring, band, frame or shell's mouth: its loop goes round the part's centre and spans
   at least 60% of the part both ways) is reported for information and needs no reason.)*
8. **Picture check**: make pictures and sections of the part after each change, and examine the results.
   *(checks/pictures.py writes them to out*/checks/pictures/; open and look at them)*
9. **Test the checkers**: give each checker a part with a known error. Use the checker only after it finds the error.
   *(checks/selftests.py, run by checks.run before each checker and by checks/tests; a new checker comes with its
   known-error case)*
10. **Part model check**: every non-printed item must have its STEP file sought from the official manufacturer or,
    if none is found, from a reliable third-party model; placeholders are not accepted.
    *(checks/sources.py: the design's MODEL_SOURCES register says, per BOM line, maker STEP / third-party STEP /
    standard part / drawn from a drawing after a recorded search (warning) / placeholder (failure), with the URL and
    the file in the repository)*
11. **Attachment check**: every part is held to its link by a fastener or a recorded bond. *(checks/attachment.py;
    the design's `bonds`; a design that records none is skipped with a note.)*
12. **Cable check**: every connector is plugged; bend radii are respected (1x fixed, 4x flexing); every closed
    opening a cable passes through in a printed part lets its plug through (a slit open to an edge passes; else the
    design records how the cable goes in); each harness is reported (length, joint crossings, splices, holes cut for
    it). *(checks/cables.py; the design's `cables`, `sockets` and `cable_entries`, a plug's `passes`; a robot without a
    cable model gets a warning.)*
13. **Print-file check**: the file the slicer gets is the part as designed: every exported STL is closed (each edge
    shared by two triangles, none of zero area), holds the part's volume within 0.5 % of a fine mesh of the part, has
    its size turned the way it prints, stands on the bed and fits the printer. *(checks/printfiles.py; the design's
    `print_files`, part key -> (STL, side up); a design that exports none is not checked. Added 2026-10-27: the
    crab's STLs had gaps, folds and a 3.8 % thin dome while every other check passed, as none looked at the files.)*

## Starting a new robot

1. Copy `robots/_template` to `robots/<name>` and write `spec.md` first.
2. Choose parts and record them with sources (`parts/PARTS.md` if shared, else `docs/parts.md`).
3. Write `cad/<name>.py`: importing it builds the parts (links, items, joints, home pose); running it writes `out/`
   including the MJCF. The crab's `cad/crab_mini.py` is the worked example.
4. Fill in `checks_config.py` and run the checks; fix or report every failure.
5. Add `gym/robots/<name>.toml` and run `robogym check <name>` before training.
6. Fill `robot.toml` (`[gym] manifest`, `[studio] adapter = "robogym"`, a free port, `parts`), export the parts
   (`tools.export_parts`) and open it in Robot Studio.

## Remote GPUs

A remote GPU machine may be shared between people. Each person keeps a profile in `~/.config/robotics/remote.toml` (template:
`remote.example.toml`): the ssh alias, the remote folder, **the GPUs they may use**, and how the remote environment
is managed. `robogym remote` reads it; no host, user, path or GPU number belongs in code or in a robot folder.

- Use only the GPUs in your profile and share their memory; look first (`robogym remote status`).
- Train remotely from a frozen copy (a robogym bundle, or a synced project), not from CAD.
- Every remote run records `remote.json` (host, user, GPU, pid, start time, command) in its run folder;
  `robogym remote stop` acts only on those. Never stop a process you did not start.
- Name runs after the robot, the task and the session or seed. Keep experiments lean: one seed unless the question
  is the spread, the smallest step budget that answers it, a share of one GPU, one run after another, and stop a
  study as soon as its answer is clear.
- Mirror a remote run here with `robogym remote follow <run>` (robogym runs also: `robogym follow host:<run dir>`).

## Working in parallel

- One session, one robot (or one shared tool). Do not edit another robot's folder from a session working on a
  different robot.
- Changes to shared code (`checks/`, `gym/`, `studio/`, `tools/`) keep every test passing, a new check comes with its
  known-error test, and a Studio change works for every robot in its menu.
- Commit a robot whole: CAD, its helpers and its checks_config together, so the build never depends on uncommitted
  files.
- Generated outputs are not committed; rebuild them where you work.
- **Git**: other sessions' uncommitted files may be in your working tree. Stage only your own paths
  (`git add robots/<x>`, `git commit -- <paths>`), never `git add -A`, `git add .` or `git commit -a`, and leave
  changes you didn't make alone. If git says `index.lock` exists, another session is committing: wait and retry.
