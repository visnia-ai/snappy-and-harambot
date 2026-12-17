# Design checks

Run the whole checklist on the robot built by `../mico_robot.py` (about a minute; the three heavy sections
run in parallel):

```bash
uv run python checks/run_checks.py     # from monkey/ (OpenCascade via ../occ.py)
```

`CHECKS_ONLY=motion,holes` runs some sections. Results: `out/report.md` and `out/report.json`.
`CHECKS_OUT=dir` writes the reports elsewhere. `uv run python checks/compare_kernels.py` builds, checks and exports
the robot with both OpenCascade (in use) and FreeCAD (what it replaced; needs FreeCAD 1.1) and compares them part by
part (`out/kernels/report.md`).
Pictures still need the FreeCAD GUI (they render its 3D view): `exec(open("pictures.py").read()); render_all("tag")`
→ `out/pics/`.

Before any checker runs, it must find a known error in a small test part (`selftest.py`); a checker that misses
its error is not run and the report says so.

| # | Check | How | Known error it must find |
|---|---|---|---|
| 1 | Spec | measured dimensions vs datasheets / design intent (`spec_table`); the MuJoCo model vs the CAD is tested in `mico-mujoco/tests/test_freecad.py` | battery 5 mm too long |
| 2 | Motion | each joint alone through its limits in 241 positions; surface voxels (0.5 mm) of the moving parts against the voxel grids of the others, culled by swept bounding boxes. Also: no overlap at rest | an arm that hits a post at +0.17..+0.58 rad; two overlapping blocks |
| 3 | Geometry | small faces, sliver faces, short edges; wall thickness by rays from the surface into the part; mirror symmetry by exact mass properties | 0.5 mm wall, 0.05 mm step, 1 mm asymmetry |
| 4 | Edges | every crease (> 10°) between faces must be rounded unless approved in `permitted_sharp_edges.json`. **Not in the default run**: only the right-angle corners of the printed parts' outlines are rounded (`mico_robot.round_corners`, boolean cuts, since OCC fillets on the complex parts were slow, unstable and could crash), not every crease; `CHECKS_ONLY=edges` lists the unrounded edges | a box with one unrounded edge |
| 5 | Print | best of 10 orientations: support area (overhang > 45°) and minimum wall | a 3D cross (288 mm² support), a 0.5 mm wall |
| 6 | Fasteners | per screw, rays along and around its axis: clearance in clamped parts, aligned threaded hole, engagement depth, no bottoming, head seated and clear; every part attached by a fastener or a recorded bond | no clearance, misaligned, too short, bottoms out, head floating, head clashing, a loose part |
| 7 | Holes | every bore and opening of a printed part holds a fastener or has a recorded reason (`MicoRobot.bore`) | an unexplained hole (and a boss that is not a hole) |
| 8 | Pictures | views and section cuts after each change; a picture must show the model and differ from the reference | a blank view; a part moved by 5 mm |
| 9 | Cables (**not run in v1.1 for now: no cables modelled**) | every bus servo has a bus plug; bend radius >= 1x the cable's diameter (>= 4x where it flexes with a joint); reports each harness (length, joint crossings, plugs, splices) and every hole cut for a cable. The cables' room is checked by Motion (clash at rest, fixed runs over each joint's range) | an unplugged servo, a kinked flex run |

Speed: voxel grids and part meshes are cached in `.cache/` by exact part geometry. Each faster method was checked
to give the same findings as the slower one it replaced.
