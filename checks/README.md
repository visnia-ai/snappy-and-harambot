# checks: the design checklist, for any robot

```bash
.venv/bin/python -m checks.run robots/<robot> [--quick]     # report in the robot's out*/checks/: report.md, report.json
    [--full] [--only a,b] [--skip a,b] [--profile]           # the full-range sweep, a choice of checks, a cProfile
    [--rebuild] [--no-cache] [--jobs N]                      # build afresh; no caches at all; worker processes
.venv/bin/python -m pytest checks/tests                      # every checker against its known errors
```

A robot hands the checks a `checks.design.DesignInputs` from its `checks_config.py` (`inputs()`): links with their
parts in each link's frame, joints, masses, the standing pose, `transforms(pose)` (link to world, mm), the MJCF, and
what the checks cannot find for themselves (spec items, fasteners, hole reasons, bonds, bores, cables, sources).
The checks never import a robot's CAD. `robots/crab-bot/checks_config.py` is the worked example for build123d CAD.
A CAD in another frame and kernel can be mapped too: Mico's `checks_config.py` did (world frame, mate frames,
occ.py; removed 2026-12-14, in git history).

| # | Check | Module | Needs from the design |
|---|---|---|---|
| 1 | Spec: dimensions; the MJCF 1:1 with the CAD | spec.py | `spec_items`, `distances`, `mjcf`, `props`, `collision_parts` |
| 2 | Motion: joint sweeps, contact at rest, centre of mass | motion.py | `declared`, `home`, `feet`, `gait_groups`, `overlap_ok` |
| 3 | Geometry: faces, edges, walls, symmetry, one closed solid per print, L/R twins | geometry.py | `symmetric`, `twins`, `twin_plane`, `twin_ok` |
| 4 | Edges radiused or approved | edges.py | `sharp_ok`, `print_up` |
| 5 | Printability on the printer profile | printability.py, printer.py | `printer`, `print_up` |
| 6 | Fasteners (library screws, inserts, nuts; what the library lacks is one summary) and fits | fasteners.py, fits.py | `fasteners`, `fits` |
| 7 | Holes and openings cut into a part: a fastener, a bore tool or a reason (a part's own outline is info) | holes.py | `bores`, `hole_reasons` |
| 8 | Pictures | pictures.py | (skipped by `--quick`) |
| 9 | Checker tests, and the run-time gate | selftests.py, tests/ | |
| 10 | Part models from STEP files | sources.py | `model_sources`, `models_loaded`, `Part.bom` |
| 11 | Attachment: every part held by a fastener or a bond | attachment.py | `bonds` (none: skipped, INFO) |
| 12 | Cables: plugs, bend radii, openings the plugs pass, harness report | cables.py | `cables`, `sockets`, `cable_entries` (none: WARN) |

**The gate (check 9 at run time).** Before `checks.run` uses a checker it runs that checker's known-error case from
`selftests.py` (the same parts the pytest suite uses). A checker that misses its error is not run, and the report
lists it as a FAIL ("not run: the checker did not find its known error"). A new checker comes with its case in
`selftests.GATES` and a test in `tests/test_checkers.py`.

**Rules that hold for every check:** a finding is `fail`, `warn` or `info`; an estimate is labelled as one; a failing
check is reported, not loosened; numbers about the printer come from `printer.py`, never from a check.

**Where a finding is** (`common.Finding`, and each finding in `report.json`): `part` stays "link/part" (or a fastener's,
fit's, joint's, cable's own name); `link` names the link it is on, `point` is `[x, y, z]` in mm in that link's frame (the
frame the link's parts are given in), and `frame` is `null`, or `"world"` for a point measured on the whole robot at its
standing pose (centre of mass, left/right twins), which then has no link. Filled where the checker knows the place:
hole and opening centres, a fastener's head (its tip when it bottoms out, its head when something reaches into it), a
fit's point, a motion contact (at the standing pose, or at the nearest touching position of a joint's sweep: the middle
of FCL's contact points), the middle of an interference's shared volume, the thinnest wall, the sharp edge reported,
sliver and tiny faces, short edges, an open shell's first free edge, the farthest asymmetric point, a bridge's widest
point, the centre of the area needing support, a cable's tightest bend, the MJCF's worst mesh or collision-shape gap
(in the body's frame), a joint misplaced in the MJCF (its link's origin). A finding with no place has `point: null`.

**Speed: caches and workers.** `checks.run` keeps two caches under the design's `out*/checks/cache/` (`cache.py`), both
keyed by content, never by time:
- *The build*: the design's `DesignInputs`, pickled, and loaded instead of importing the CAD while nothing the last build
  read has changed (every non-system Python module loaded at the end of the build, every file it opened through Python,
  its `models_loaded`, every file git does not ignore in the design's folder, the checks package, the package versions).
  `transforms` is stored as a `cache.LinkChain` only after it reproduces the design's own at the standing pose and 8
  random poses; the read-back build is compared with the build, value for value and shape for shape, before it is kept.
  `--rebuild` (or `CHECKS_REBUILD=1`) builds afresh; `--no-cache` uses no cache at all.
- *Results*: per part (geometry and its wall rays, edges, printability, holes, part pictures, meshes), per link
  (fasteners, fits, interference, the MJCF body's mesh gaps), per robot (motion, motion-full, twins, the assembly
  picture), each under a key made of the content hash of every B-rep it looks at (`cache.shape_hash`), the source of the
  checker's module and of every module of this package it imports, transitively (`cache.source_hash`), and every other
  input by value. A change re-runs exactly what it touches; `checks/tests/test_cache.py` proves it for a part, a
  checker's source, an input and a file the build reads. The self-tests (the gate) are kept by their sources too.
Misses run in worker processes (`--jobs`, default one per core up to 8; `CHECKS_JOBS`). `report.json`'s `cache` says
what came from where (`build`, and hits and misses per kind of result).

**Motion engine.** Per sweep, a broadphase on swept boxes; then, per pair, conservative advancement: FCL's exact
distance d and the fastest point of the moving part (rho mm/rad, its farthest vertex from the axis) prove the pair clear
for d / rho rad, so most positions are never tested, and every position not proven clear is tested with FCL exactly as
before. The touching positions are therefore exactly those of testing every position; the gaps between positions are
searched as well, and a contact that touches between two positions and at neither ("thin contact", known-error test:
a 0.2 mm blade through a 0.2 mm plate) is reported. Where two parts pass within rho x 1/8 of a gap of each other, that
gap is tested at 8 times the positions' density instead of proven (counted as `close` in the summary). Each pair's sweep
is kept in the result cache by both meshes and the moving part's transforms at every position, so a changed part
re-sweeps only the pairs it is in (`pairs_remembered` in the summary).
