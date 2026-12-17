# Robot Studio

Browser app for every robot of the repository, in one process:

- **Assembly**: the 3D model, joints, CAD parts with a part-aware exploded view, and section planes (a clipping plane
  across x, y or z at any offset, with flip; cut faces show in magenta).
- **Build**: the bill of materials (the priced one when the robot has it, and the bought and printed parts counted from
  the CAD with where each part's model comes from), the link tree, and the robot's documents (README, spec, docs/*.md)
  rendered with their pictures. It replaces crab-bot's static build-sheet page (`robots/crab-bot/viewer/`).
- **Electronics** (Pierre's, 2026-10-16): the wiring as a diagram laid out left to right along the wires (power on the
  left), each block's connections and parts, and the parts list with shop links and totals (optional parts faded and
  kept out of the main total). It reads the robot's `electronics.json` and needs no model, so a robot at the concept
  stage can have one.
- **Camera** (2026-11-20, robots with a `[camera]` in robot.toml: Agent Eyes): the robot's camera live, as 720p
  stills with the chip temperature graphed over the picture. `studio/camera.py` paces the stills by that temperature
  (one a second while cool, slower from `limit_c` - 3, paused at `limit_c` - 1 until `limit_c` - 5), so the feed
  never heats the glasses past the limit (50 °C for Agent Eyes). Needs no model.
- **Checks**: the robot's latest design-check report (`checks.run`'s report.json): each check with its status and
  time, the findings grouped by check or by part and filtered by severity, each shown on the robot in 3D (its parts
  marked, the rest faded, a marker where the check located it), the checks' pictures, and re-run buttons.
- **Training**: start/stop training on this machine or on a remote GPU (your remote profiles), every training env live,
  the run's curves and its vetting report.
- **Policies**: drive a trained policy live with the robot's own keys (e.g. WASD to walk). Keys can be for some tasks'
  policies only: a key goes to the control that suits the policy running, the others are greyed (or hidden when they
  share keys). robogym robots get WASD/QE at each walk task's own trained ranges, 1-9 for a style task's moves
  (expressive: wave, dance) and for a terrain task's bands (walk-terrain, climb-step: start where the evaluation
  does), the terrain drawn under the robot, and a line saying what the policy was trained for. A task with an item
  (robogym's [item]: Snappy v1's grasp K and take L) gets an Item panel: where the hand-over is, I for a new item,
  and for an item held ahead of the crab sliders for where the person holds it (the trained box marked; its outline in
  the view before the hand-over).

The robot menu in the title lists every robot of the repository and switches the page to it, without a reload or
another process. The studio knows nothing about a particular robot: each robot registers with a `robot.toml` and
names an **adapter**, a subclass of `studio.robot.Robot`, that says where its model, runs and training scripts are,
which tasks and command axes it has, and how to build an env for a policy. Adapters load the first time a robot is
opened (Harambot's model and policies are heavy); the Build and Checks tabs need none.

| Robot | robot.toml | Adapter |
|---|---|---|
| Harambot v1.1 | `robots/harambot-v1.1/robot.toml` | `robots/harambot-v1.1/mico-mujoco/mico/studio_adapter.py` (SB3 runs, its own trainers) |
| The crabs with a gym manifest | `robots/<x>/robot.toml` | `robogym` (`gym/robogym/studio_adapter.py`) |
| Crab A4, the C001 crab (no gym manifest yet) | `robots/<x>/robot.toml` | `design` (`studio/design_adapter.py`: model and parts only) |

## Run it

```bash
(cd studio/web && npm ci && npm run build)        # once, and after frontend changes
.venv/bin/python -m studio                        # from the repository root: http://127.0.0.1:8765
.venv/bin/python -m studio --robot crab-hd1910-hang   # the same studio, opening Snappy v1 first (on its port, 8784)
```

`--robot` (a robot.toml id, or `module:Class`) picks the robot the page opens with; the page's URL then says which
robot and tab it shows (`/?robot=mico#checks`). `--port` defaults to that robot's `[studio] port`, else 8765.
`--host 0.0.0.0` serves it to other machines on the network. No `mjpython` needed: MuJoCo's viewer is not used.

Frontend development with hot reload: run the backend as above (add `--reload` to restart it on studio Python
changes), then `cd studio/web && npm run dev` and open http://localhost:5173 (it proxies `/api` and `/ws`).

## Add a robot

1. Give it a `robot.toml` (start from `robots/_template/robot.toml`):
   ```toml
   id = "my-robot"
   name = "My robot"                         # in the robot menu
   frame = { forward = "+x", left = "+y", up = "+z" }
   design = "."                              # its design folder (checks_config.py); default: the nearest one up
   [gym]
   manifest = "gym/robots/my-robot.toml"     # a robot robogym trains
   [studio]
   adapter = "robogym"                       # or "design" (no training: mjcf = "out/mjcf/x.xml"), or module:Class
   port = 8780                               # the port `--robot my-robot` takes by default
   parts = "out/studio"                      # .venv/bin/python -m tools.export_parts robots/my-robot
   checks = "out/checks"                     # where checks.run writes report.json (default: the newest out*/checks)
   joint_groups = { legs = ["*"] }
   # hidden = true                           # off the robot menu; its builds and checks still run
   [[studio.services]]                       # optional: a background program on while Studio runs (studio/services.py)
   name = "AI bridge"
   run = "ios/ai_bridge.py"                  # run with Studio's Python in the robot's folder; stopped when Studio quits
   port = 8771                               # not started if something already listens there (--no-services: none)
   info = ["--studio-info"]                  # optional: prints a panel (lines, a QR code, buttons) as JSON for the
                                             # Hardware tab, shown only to a page opened on this machine
   [build]                                   # all optional
   docs = ["README.md", "spec.md", "docs/*.md"]
   bom = "out/bom.json"                      # a priced BOM in crab-bot's cad/bom.py format
   bom_script = "cad/bom.py"                 # run when the BOM is missing or older than the script
   bom_env = { VARIANT = "mini" }
   ```
   A project's `pyproject.toml` `[tool.studio]` (robot, name, port) still registers a robot too.
2. A robot with its own trainers writes its own adapter (start from Mico's). The minimum is `name`, `root`,
   `scene_xml`, `tasks` and `make_env()`; everything else has a default. See the docstrings in `studio/robot.py`:
   - model: `joint_groups`, `default_keyframe`, optional `body_groups` (Assembly folder labels mapped to root
     body names; descendants inherit their nearest root's folder), optional CAD (`cad_export`, `parts_json`, `parts_bin`) and an
     automatic rebuild (`build_command`, `source_dirs`, `is_source`, `built_file`);
   - training: `targets` (one `TrainTarget` per place to train: script, resume file, env limits; `remote=True`
     for a local script that follows a run on another machine, with `dry_run_flag` and `status` when it can rehearse a
     start and show its server), `obs_dim()` to flag checkpoints of an older env, `follow_command()` and
     `remote_status()` for remote targets;
   - live drive: `make_env()`, `set_command()`, `frame_info()` (measured velocity, contacts), `command` (axes),
     `contacts`, and `controls`: one `Control` per key, either held (adds `value` to a command axis while pressed:
     WASD/QE for Harambot's walk) or pressed (`send`s a message, e.g. sit; handled by a `LiveSession` subclass from
     `live_session()`), with `tasks` when it suits only those tasks' policies (several controls may share a key that
     way) and `current` when, in skills mode, it is for the skill running only (a task's own commands). Push (Space), big push (B) and reset (R) are added for every robot; robogym robots also get topple (T: a
     spin about the forward or left axis, pivoting on the outer feet) and on its back (F), which in skills mode hand
     the robot to the get-up skill and back once it stands. A live frame may carry `status` (a
     line shown under the controls) and, once per env, `terrain` (a height field drawn under the robot);
   - 3D: `forward_axis` (heading of the root body), `label_height`;
   - electronics (optional): `electronics.json` beside the robot.toml (or `[studio] electronics = "<file>"`, or an
     adapter's `electronics` attribute): `components` (blocks: `id`, `label`, `detail`, `where`, `kind` (power /
     control / actuator / sensor / display / audio), `qty`, `parts`, `optional`), `connections` (`from`, `to`,
     `kind`: battery / power5v / charge / bus / data / audio, `label`, `parts`: wires, leads and plugs it needs), `parts` (`id`, `item`, `qty`, `price`,
     `shop`, `url`, `optional`, `delivery`: when it arrives, as the shop quoted it), plus `summary`, `notes` and
     `delivery_checked` (when and for where the dates were read). Every part belongs to a block or a wire (the tab
     flags one that doesn't); `optional: true` fades an item and keeps it out of the main total; `variants` (e.g.
     battery / wired) adds a toggle, and an item with `variants: [...]` only shows in those. An optional `bench` adds a Board assembly view:
     `{"file": "out/wiring_bench/bench.json", "build": "<command>", "note": "..."}`, a bench.json (`glb`, `pictures`:
     `file`, `caption`) that the robot's own script writes (crab-hd1910-hang's `cad/wiring_bench.py`); paths relative to
     electronics.json, served by `/api/r/<robot>/electronics/bench` and `/electronics/file`. Example: `../robots/harambot-v1.1/electronics.json`
     (Pierre's Harambot v1.1 on 20 HD-1910 servos).
3. Have its training scripts follow the run layout in `studio/robot.py` (SB3), or give the adapter a `run_format`
   (robogym's: `history.json`, `report.json`, `policy.onnx`).

## How it works

```
FastAPI (studio/studio/)                                      React + react-three-fiber (studio/web/)
  /api/robots                     ─ every robot (registry.py): loaded or not, why not ─▶ robot menu
  /api/r/<robot>/robot            ─ adapter manifest (tasks, targets, command axes, controls...) ─▶ every tab
  /api/r/<robot>/model, meshes.bin, parts, parts.bin ─ compiled MjModel and CAD parts ─▶ 3D views
  /ws/r/<robot>/model             ─ model rebuilt or failed (model_watch.py) ─▶ reload
  /api/r/<robot>/runs[/<run>/checkpoints|metrics|report], /train, /train/start|stop|follow, /remote/<target>
  /ws/r/<robot>/stream/<run>      ─ runs/<run>/stream.bin (qpos of every training env, 30 Hz) ─▶ Training
  /ws/r/<robot>/live              ─ step one env with a policy in real time ─▶ Policies
  /api/r/<robot>/checks, /checks/run|stop, /checks/pictures/<path>   (checks_view.py) ─▶ Checks
  /api/r/<robot>/build/docs, /build/doc, /build/file, /build/bom     (build_view.py)  ─▶ Build
  /api/r/<robot>/electronics     ─ its electronics.json, read on each request (no model needed) ─▶ Electronics
  /ws/r/<robot>/camera            ─ robot.toml [camera]: JPEG stills + chip temperature, paced by it (camera.py) ─▶ Camera
```

The unscoped routes of the one-robot studio (`/api/robot`, `/api/model`, `/api/meshes.bin`, `/api/parts`,
`/api/runs`) still answer, for the robot the studio opened first.

- **Registry** (`registry.py`): built from the robot.toml files; a robot's adapter, model, runs, trainer (one training
  per robot), policies and model watch are created the first time it is asked for, in a worker thread. A robot whose
  adapter fails (e.g. its MJCF is not built yet) reports why and the others keep working.
- The model reloads itself: when one of the adapter's build sources changes (for Mico, `mico/*.py` or a CAD
  re-export) the studio runs its `build_command`, recompiles the model and every open browser reloads it. A failed
  build is shown in the browser and the last good model stays up.
- The browser does forward kinematics itself (`web/src/kinematics.ts`, same maths as `mj_kinematics`), so
  every stream only carries `qpos`. On load it checks itself against MuJoCo's poses for each keyframe and
  logs the error in the browser console (it should be ~1e-10 m).
- The Assembly tab draws each CAD part separately when the robot has a per-part export (`tools/export_parts.py` for
  any checks_config design; Harambot v1.1's own `robots/harambot-v1.1/export_parts.py`). Its exploded view is part-aware: bodies move
  away from the root body, parts spread from their body's centre of mass, horns stay on their servo,
  screws/inserts/nuts follow the part they seat on and slide out along their axis. Without the export it falls back
  to the MuJoCo meshes (whole bodies only).
- **Checks** (`checks_view.py`, `web/src/checks.ts`): the report is the one in robot.toml's `checks` folder (else the
  newest `out*/checks/report.json` of the design). A finding's part ("link/part", a part name, a print group, a link)
  is matched to the parts export; its location, when the check gives one, is `link` + `point` (mm in that link's
  frame = the MuJoCo body's) or `frame: "world"` + `point` (mm at the home pose; read in MuJoCo's world and on the
  root link, and the reading nearer the finding's part is taken). Re-run buttons start
  `python -m checks.run <design> --quick [--only <check>]` (pictures without `--quick`) in the background, one run
  per robot, with its output live; `--only` rewrites report.json with those checks alone, so each check's latest
  result is kept in `studio-latest.json` beside it and shown as an earlier run.
- **Remote training** (robogym robots): one GPU target per profile of `~/.config/robotics/remote.toml`. Starting a run
  freezes the design into `gym/bundles/<manifest>/<run>/`, syncs the code, copies the bundle and starts
  `robogym train --backend gpu` on the profile's least used GPU (`robogym remote`), then mirrors the run into
  `gym/runs/<run>/` every 15 s and appends the server's log to the local one. Stop & save asks the remote trainer to
  save and stop; Kill kills it. "Dry run" prints that plan and touches nothing; "Show GPUs and runs" asks the server
  (`nvidia-smi` on your GPUs, the runs robogym remote started there) and can follow a run of this robot again.
- Normals are recomputed with a 35° crease angle (`model_info.crease_normals`): MuJoCo's own vertex normals
  average across sharp CAD edges and show dark smears on long thin triangles.
- Meshes are MuJoCo's compiled meshes (`model.mesh_vert/face/normal`), not the STL files, so they match the
  simulation exactly. Each geom is one `InstancedMesh`, so the 16-robot training view is cheap.
- **Real time / slow motion** (Training tab, the default while a run is live): the stream is sampled at 30 Hz,
  so drawing the latest snapshot (*Fast*) skips steps and runs faster than real time. Instead `/ws/.../stream` is
  asked to poll `stream.bin` at 1 kHz (`{type: sample, hz}`; snapshots are batched into one message per 1/30 s),
  a clip of every env step is recorded (10 s by default, on the episode-time axis, resets not interpolated) and
  replayed at 1× (or 0.05×–0.5×) with interpolation while the next clip is recorded.
- Training is started as `python <target script> ...` in the robot's directory, in its own process session; its
  output goes to `runs/<run>/train.log`. **Stop & save** sends Ctrl-C (the trainer saves); **Kill** stops the whole
  process group without saving. Training keeps running if the studio stops; a training the studio didn't start (from
  a terminal, or before a studio restart) is found with `ps` (`Robot.parse_training_command`) and can be stopped the
  same way.
- A remote target (Harambot: *Remote GPU*, `scripts/remote.py train`) mirrors the run into `runs/<name>/`, so the
  curves, checkpoints and log update here; Stop & save / Kill are passed on to the remote run.
- Policies whose observation size doesn't match the current env (`Robot.obs_dim`, e.g. trained before an env
  change) are listed but disabled; old streams with a different `nq` are not drawn.

## Files

| | |
|---|---|
| `studio/robot.py` | the adapter interface (`Robot`, `Task`, `TrainTarget`, `Command`), robot.toml and discovery |
| `studio/registry.py` | every robot in one process: entries, lazy adapters, per-robot model/runs/policies/watch |
| `studio/server.py` | FastAPI app, REST + websockets under `/api/r/<robot>/`, serves `web/dist` |
| `studio/model_info.py`, `model_watch.py` | model JSON, mesh and parts blobs; rebuild and reload on source changes |
| `studio/runs.py`, `run_formats.py`, `policy.py`, `live.py` | runs, the training process, policies, live drive |
| `studio/checks_view.py`, `build_view.py` | the Checks tab's report, pictures and re-runs; the Build tab's BOM and docs |
| `studio/design_adapter.py` | the adapter of a design without training (its MJCF and parts) |
| `web/src/tabs/` | the five tabs |
| `web/src/checks.ts` | a finding's parts and location on the robot |
| `web/src/three/` | `Stage` (Z-up scene, floor, lights, follow and focus camera), `RobotView`, `PartsView`, `section` |
