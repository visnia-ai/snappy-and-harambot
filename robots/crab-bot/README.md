# Crab Bot

An open, buildable 22-joint crab robot, made from parts you can order in Europe.

```
cad/crab_bot.py     parametric CAD: kinematic tree, brackets, body, electronics,
                    self-collision sweep, MuJoCo standing test
cad/bom.py          bill of materials with EU prices (checked 6 Oct 2026)
docs/feasibility.md the full and Lite builds compared, and what the checks show
out/                generated: STEP (standing pose), STL (printable parts, left side; mirror for the right),
                    per-link GLB, MJCF (out/mjcf/crab_bot.xml), bom.csv, summary.json, tree.json
viewer/             3D build sheet (viewer/build_viewer.py -> viewer/dist)
```

## Crab Bot Mini (60% size, 22 joints)

```
cad/crab_mini.py          the Mini: 22 x Feetech STS3032-C036, rounded shell, sleeves, tapered limbs
analysis/mini_stance.py   searches a standing pose that keeps every servo under its rated torque -> analysis/mini_home.json
analysis/mini_checks.py   standing, crawl and tripod loads, claw payload -> out_mini/mini_checks.json
docs/mini.md              design notes and what the checks show
out_mini/                 generated: step/crab_mini_home.step, stl/, glb/, mjcf/crab_bot.xml, summary.json
viewer/dist_mini/         the Mini's build sheet
```

Regenerate the Mini and check it (from `robots/crab-bot`; the environment is robot-lab's, at the repository root):

```bash
../../.venv/bin/python cad/crab_mini.py
cd ../.. && .venv/bin/python -m checks.run robots/crab-bot
```

The stance search and load checks, after a first build:

```bash
../../.venv/bin/python analysis/mini_stance.py && ../../.venv/bin/python cad/crab_mini.py \
  && (cd analysis && ../../../.venv/bin/python mini_checks.py) && VARIANT=mini ../../.venv/bin/python cad/bom.py
```

`checks_config.py` hands the design to robot-lab's checks; `cad/mini_spec.py` is what the parts are measured against.
The full and Lite builds (`cad/crab_bot.py`) predate the checks and are kept for reference.
