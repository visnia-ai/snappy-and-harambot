# Harambot v1.1 – MuJoCo model + PPO walking

MuJoCo model of the Harambot monkey robot (19 Feetech HD-1910-C001 servos, ~1.11 kg) and a
Gymnasium environment + Stable-Baselines3 PPO setup to learn velocity-commanded walking.

The CAD lives in Onshape (FeatureScript "MicoRobot", doc `94e6e3d97ebc5a168aa1af26`).
`mico/model_builder.py` rebuilds the MJCF from the same parametric numbers as that
FeatureScript, so CAD changes can be mirrored by editing one file.

## Quick start

```bash
uv sync --group dev
uv run pytest                                   # model + env checks
uv run mjpython -m mujoco.viewer --mjcf mico/assets/scene.xml   # look at the robot (macOS needs mjpython)
uv run python scripts/train.py --total-steps 50_000_000         # ~1 h on a laptop (14k steps/s, 16 envs)
uv run tensorboard --logdir runs                                 # curves at http://localhost:6006
uv run mjpython scripts/watch_training.py runs/<run_name>        # all training envs live in a grid (fast-forward)
uv run mjpython scripts/watch_crowd.py runs/<run_name>           # 16 robots, newest checkpoint, real time (parade)
uv run mjpython scripts/watch.py runs/<run_name>                 # one robot, newest checkpoint, real time
uv run mjpython scripts/play.py runs/<run_name> --vx 0.15        # live viewer for one model
uv run python scripts/play.py runs/<run_name> --vx 0.15 --gif walk.gif --seconds 8
```

Resume a run: `uv run python scripts/train.py --resume runs/<run_name> --total-steps 20_000_000`.
`train.py` steps 4 envs per worker process (`--n-workers`, default 16; `--n-envs`, default 64, see
`mico/vec_env.py`): with one env per process the training process, not the physics, is the bottleneck.

### Training on a remote GPU

The same task runs in MJX (`mico/mjx_env.py`, checked against `mico/env.py` by `tests/test_mjx_env.py`) on
MuJoCo Warp, NVIDIA's GPU physics, with thousands of envs and Brax PPO (`scripts/train_mjx.py`). The code
stays here; `scripts/remote.py` copies it to `$MICO_REMOTE_BASE/mico-mujoco` on the server, runs
the training there and keeps `runs/<name>/` here up to date (log, SB3-format checkpoints, TensorBoard curves,
and a live view of the latest policy), so play.py and Harambot Studio use a GPU run like a local one.

```bash
uv run python scripts/remote.py setup                                # once (and after dependency changes)
uv run python scripts/remote.py train --name walk_gpu_1 --total-steps 150_000_000
uv run python scripts/remote.py follow walk_gpu_1                    # re-attach after closing the above
uv run python scripts/remote.py status                               # runs on the server, GPU use
```

There are no defaults: each person names their own server, GPU and folder, and `remote.py` refuses to run without
all three. You need key-based ssh to the server (`ssh -o BatchMode=yes <user>@<server> true` must work), `uv` on
your PATH there (e.g. `~/.local/bin`), and a server folder of your own, since `sync` deletes whatever it doesn't
find locally. Set these in the shell profile so Harambot Studio sees them too, then run `setup` once:

```bash
export MICO_GPU_HOST=<user>@<server>               # or an ssh alias
export MICO_GPU=0                                  # a GPU nobody else is using
export MICO_REMOTE_BASE=/data/<user>/harambot      # a folder you own, on a disk with room
```

Or in Harambot Studio: Training › *Train on: Remote GPU*. Ctrl-C / *Stop & save* stops the remote run and saves;
*Kill* kills it. `MICO_GPU_HOST` and `MICO_GPU` choose another server or GPU, and `MICO_REMOTE_BASE` the
server folder for the code, runs and caches. Differences from CPU training:
float32 physics, a fixed reward scale (`--reward-scaling`, ~1/return std) instead of VecNormalize's reward
normalisation, an adaptive-KL learning rate, and Brax PPO's batch layout (`--n-envs 8192`, 20-step unrolls,
164k samples per update). Floor contacts come from contact sensors added to the model (Warp keeps one contact
list for all envs); `--impl jax` uses MJX's pure-JAX physics instead (3x slower, needs a capped solver).

Measured on one GPU (Oct 2026), `scripts/bench_mjx.py`: Warp steps 283k envs/s at 8192 envs (369k at 32768)
with the model's own solver settings; MJX-JAX 96k with the solver capped at 4/8 iterations (25k uncapped: in
float32 it never reaches the 1e-8 tolerance). Training runs at ~140-190k steps/s; compilation takes ~2.5 min.
A 50M-step Warp run (10 min including compilation) walks 20 s without falls in the CPU env, reward 2.7k,
velocity tracking 0.92: about what train.py reaches in ~24 min on a laptop (15M steps). PPO with these large
batches needs ~3x more samples than train.py, which the GPU more than makes up for.

### Skills: locomotion, recovery and tricks

One env, eleven tasks (`mico/env.py`, `task_config(task)`), each trained as its own policy (`--task` for
train.py, train_mjx.py and remote.py, or the studio's Task menu; recorded in `runs/<name>/task.json`):

| task | does | starts from | rewards |
|---|---|---|---|
| `walk` | velocity commands; zero = stand still; pushed every 3-6 s (up to 0.3 m/s) | `walk_ready` ± noise | tracking, gait, style (see below) |
| `run` | forward commands 0.25–0.65 m/s; zero = balance; G selects the running policy in combined controls | `walk_ready` ± noise | speed, alternating stance and flight, balance; same BAM servos and collisions |
| `getup` | back to `walk_ready` from lying down, or stay up | `fallen_states` (85%), `walk_ready`, `sit` | upright, height, standing pose, feet down, still |
| `posture` | sit down (`sit` keyframe) / stand up on the goal input, switched every 3-6 s | `walk_ready` or `sit` | goal pose, height, torso tilt |
| `somersault` | forward roll head over heels back onto the feet, tracking a reference (`scripts/somersault_reference.py`) | `walk_ready` ± noise, any point of the reference | reference pose, height, tilt; forward rotation until round once (+ bonus) |
| `knuckle_walk` | velocity commands on all fours, on the knuckles (vx −0.08…0.2, vy ±0.05, wz ±0.6 m/s, rad/s); zero = stand still on all fours; pushed as walk | the stance (80%), `walk_ready` (it goes down onto its hands) | tracking, stance height and tilt, trot (diagonal pairs), air time and slip of hands and feet |
| `pushup` | enter a straight-leg plank, then repeat a 3 s push-up with flat palms and planted toes, lowering the torso 25 mm | all fours (30%), any phase of the reference (70%) | cyclic pose, height and tilt tracking, flat palms, straight legs, four supports, low slip and smooth actions |

New skills (2026-10-22):

| Task | Studio control | Behavior |
|---|---|---|
| `reverse_somersault` | **H** | Backward roll, crouched landing and balanced rise; signed backward-rotation reward |
| `recovery` | **X** from all fours; automatic after push-ups | Retract the plank into all fours, move weight over planted feet, then rise; falls back to `getup` if this policy is omitted |
| `dance` | **T**, then **T** or **X** to finish | Two-second repeating knee bends, arm swings and head movement; finishes at the cycle boundary |
| `chest_beat` | **C** | Raise both hands, perform six alternating strokes toward the outer upper chest, then lower the arms and stand |
| `kick` | **K** | Transfer weight to the left foot, swing the right foot forward, replace it and return to standing |
| salute (scripted, no policy) | **L** | While standing on the walk policy, the right hand rises to the right temple, holds 1.5 s, is thrown out to the side and comes back down (3.45 s); `mico/salute.py` |

Generate these model-stamped targets with `scripts/skills_reference.py --save`. The backward roll's
first 3.6 seconds come from a BAM simulation optimized by `scripts/search_reverse_somersault.py`;
its rise is a kinematic target for learned balance. Dance/kick use inverse kinematics; the recovery
anchors the soles instead of keeping the torso at a fixed horizontal position. Existing reference
files and policies are preserved. All tasks retain the 69-value observation and 19-servo action layout.

`scripts/eval_new_skills.py runs/<name>` evaluates continuous CPU/BAM rollouts, records failures
without resetting, and can render `--gif path.gif`. For kicking, `--ball` adds a physical 70 mm-diameter,
30 g practice ball to the evaluation world; those dimensions and its contact parameters are simulation
assumptions. Studio also places this ball when **K** is pressed, replacing it for the next strike. The ball uses sliding, torsional and rolling friction. This evaluates a pre-positioned forward strike, not ball detection or aiming.
`scripts/eval_skill_transitions.py runs/<name>` checks handovers; `--pushup` runs actual repetitions
before the new recovery. Each training run records its frozen source/reference hashes in `remote.json`.

Validated trained models (2026-10-22; CPU/BAM simulation):

| Run | Training steps | Validation |
|---|---:|---|
| `dance_20261022_a` (original four-second reference) | 20,316,160 | 16/16 continuous trials; 8/8 start/finish handovers |
| `dance_fast_20261022` (two-second reference) | 40,632,320 total (20,316,160 added) | 16/16 continuous trials; 8/8 start/finish handovers |
| `recovery_20261022_b` | 40,632,320 | 8/8 from all fours; 16/16 from plank; 8/8 full push-up sequences and 8/8 all-fours handovers |
| `kick_20261022_b` | 40,632,320 | 16/16 physical-ball kicks ending upright; 8/8 handovers |
| `reverse_somersault_20261022_b` | 40,632,320 | 16/16 backward rotations and standing landings; 8/8 handovers |

Across the same eight all-fours start trials, average peak torso angular speed fell from **5.47 to
0.97 rad/s** (82% lower), with both feet in contact for over 99% of the new recovery rollouts.
The practice ball travelled **0.39–1.54 m** in the 16 kick trials with rolling resistance enabled;
these distances depend on the assumed ball and floor parameters. A 55-second live Studio sequence
completed three physical kicks, all-fours recovery and three push-ups followed by recovery, with
no resets or fallback get-up. Evidence, model/reference checksums and the baseline comparison are in
`runs/skills_20261022_provenance/evaluation_summary.json`; each run also contains its evaluation and GIF.
These are simulation results, not hardware validation.

Running and push-balance policy, validated 2026-10-21: `runs/run_20261021` contains the selected
checkpoint at 364,544,000 cumulative steps, including **141,066,240 additional steps** for endurance and
push recovery. In Harambot Studio (port 8769), choose `run_20261021` in the **run** selector. Hold **G** to
run at a 0.45 m/s command. In combined controls, releasing G first selects forward walking at 0.22 m/s
for at least one second, then stops once upright and below 0.30 m/s for 0.4 seconds. New movement
commands cancel this stopping sequence. This requires both run and walk policies; a run-only selection
retains the running policy's zero-command balance. The walking keys still select the walk policy.

Run → walk → stop validation (2026-10-25): 12 uninterrupted CPU/BAM trials with the reviewed
`walk_rigid_20261023` and `run_20261021` policies, flat/rough ground, 0.45/0.65 m/s run commands,
and three release phases. All finished standing without falls; final horizontal speed was below
0.002 m/s. Report: `runs/run_stop_20261025/verification.json`. This is simulation evidence.

The G-key fall was also a routing bug: combined controls sent 0.45 m/s to the walking policy, which fell
after 4.18–4.52 seconds in four reproductions. The controller now selects run for forward commands above
0.3 m/s, uses the universal walk policy at zero command when standing, and bounds combined keys to the
selected policy's trained range. Without a run policy, forward speed stays within the walking range.

Final CPU validation, without resets hiding falls:
- Eight randomized sequences each ran continuously for **five minutes**, then stopped, walked, ran with
  steering, and stopped again (327 seconds total): **8/8 passed**, no falls.
- Sixteen seeds × standing/running × 0.6/0.75 m/s horizontal velocity kicks, eight directions per trial:
  **64/64 trials and 512/512 pushes passed**, with recovery within three seconds and a stable final stop.
- Sixteen randomized 20-second gait trials at commands 0.45/0.55 m/s: **16/16 running passes**, no falls.
  Mean speeds were 0.478/0.561 m/s, with recurring flight and alternating single-foot support.
- Live Studio: 135 seconds with two minutes of running, four 0.75 m/s pushes and stopping; no falls or
  resets. Mean running speed was 0.495 m/s, and final horizontal speed was below 0.002 m/s.

Training used 120-second episodes and commands held for 20–60 seconds. The first 60,456,960-step stage
used kicks up to ±0.6 m/s per horizontal axis and 20% standing commands; the next 80,609,280 steps used
±0.8 m/s and 35% standing commands. Joint limits, masses, collisions, BAM servos and fall criteria stayed
unchanged. These historical simulation results used instantaneous velocity kicks. Current Studio
pushes apply a finite chest force, so rerun the evaluation before comparing results.

The final model, normalization and matching Brax resume parameters are checksum-verified; the final export
has exactly the same policy tensors as the evaluated checkpoint. `runs/run_20261021/evaluation_summary.json`
records provenance, checksums and results; `evaluation_pushes.json`, `evaluation_skills.json`,
`evaluation_gait.json`, `studio_validation.json` and `push_recovery.gif` contain the evidence. The previous
policy and its reports are preserved under `runs/history/run_20261021_before_endurance`.

`scripts/eval_running.py` measures flight, alternating support and speed;
`scripts/eval_running_robustness.py` measures uninterrupted endurance and eight push directions.
`scripts/render_running.py` renders policy rollouts, optionally with a quantified shove.
To reproduce the five-minute combined-controller test, run the saved `validate_skills.py` with this
folder on `PYTHONPATH`; `validate_live.py` exercises the live Studio websocket.

For transfer to a new gait, `train_mjx.py --resume <run> --resume-std 0.2` explicitly resets exploration while
retaining learned network weights; `--init-std` alone does not override restored parameters.

Push-ups use `scripts/pushup_reference.py --save`, which solves every frame with straight knees/hips, horizontal
palm faces and planted toe edges. A two-second physical entry from all fours plays once; only the three-second
repetition loops. The generator verifies depth, four contacts, palm angle, leg extension and absence of body-floor
contacts through four repetitions with the BAM servos before saving the model-stamped reference. In Studio, **P** enters
all fours, performs three push-ups and returns to standing; **X** finishes the current repetition at the top and
stands up. Skills mode needs the pushup and knuckle_walk policies; recovery returns it to standing, with getup as fallback. Without either
it finishes on all fours. Selecting the pushup policy alone starts on all fours, enters the plank, and repeats continuously.

All of them share the observation layout (with a posture-goal input) and domain randomisation. Getup and
somersault move every servo around `walk_ready` with a larger range (`full_action_scale`), posture around the goal
keyframe (`walk_ready` or `sit`: a zero action holds the goal). The `sit` keyframe comes from `model_builder.py`
(`SIT_*`: torso upright, knees up, feet flat, hands propped lightly behind, settled by simulation); the
fallen poses are made by dropping the robot from random orientations (`make_fallen_states`, cached in
`mico/assets/fallen_states.npz` until the model changes). Knuckle walk acts around its stance (`FOURS_*`,
`make_fours_states`: torso leaning 1.1 rad, crouched legs, straight arms with the knuckles down, settled by
simulation; the centre of mass 8.5 cm inside hands and feet), with walk's action ranges.

`mico/skills.py` runs the three policies on one robot: a state machine (stand / walk / getup / sitting down /
sitting / standing up) that switches to getup when the IMU says the robot is down, sits down with the posture
policy and stands back up with the getup policy (on its feet alone the robot cannot balance with the torso
below ~14 cm, sitting is ~7 cm: rising from the floor needs the hands or momentum, see `make_squat_states`;
getup starts from sitting, all fours and the lowest balanced squats as well as from falls); at a switch the previous action is re-expressed for the new policy so the servo targets
don't jump. With a knuckle-walk policy it also goes on all fours (V) and walks there with the same keys; X stands
back up with the supported recovery policy, or the getup policy if recovery is not selected. `scripts/skills_demo.py` chains everything over several randomised seeds (walk, turn, small push,
big push and get up, sit, stand up, walk) and writes a GIF; in Harambot Studio, Policies ›
*Skills* runs the newest policy of each task live: WASD/QE to walk and turn, Z sit, X stand up, B big push.

```bash
MICO_GPU_MEM=0.3 uv run python scripts/remote.py train --task getup      # three runs can share one GPU
uv run python scripts/skills_demo.py --walk runs/<walk> --getup runs/<getup> --posture runs/<posture> --gif skills.gif
```

### Servo model: BAM

The 19 Feetech HD-1910-C001 servos are simulated with BAM (Better Actuator Models, Rhoban,
[github.com/Rhoban/bam](https://github.com/Rhoban/bam), ICRA 2025) instead of MuJoCo position actuators
(`mico/servo.py`, `TaskConfig.servo = "bam"`, the default): each physics step the firmware's P controller sets
the PWM duty from the position error (Feetech control law), a DC-motor model with back-EMF gives the torque
(7.4 V: the servos run straight off the 2S battery), and the M6 friction model (Coulomb, Stribeck, load-dependent,
directional) sets the joint friction
and damping from the motor torque, the load on the joint and its speed. The package needs Python 3.12 and
MuJoCo 3.7, so its equations and parameters are reproduced here, for the CPU env and for MuJoCo Warp (the
JAX backend keeps position actuators). No HD-1910 has
been identified yet: the parameters are xgoduck_rl's identified Feetech HLS1910 (same 1910 frame and firmware; 0.73
N m stall and 78 rpm at 4.8 V against the HD-1910 datasheet's 0.88 N m and 73 rpm). Identify an HD-1910 on BAM's
bench before sim-to-real.

**The servos run at Feetech's factory P coefficient, 32** (`MICO_KP`, `TaskConfig.servo_kp`): ~6.5 N m/rad
at 7.4 V (full duty past ~8.6° of error, 1.09 N m stall), randomised ±15%. Training at another gain is one config
change and a retrain. Policies trained for the XL330s (before the switch) need retraining.

**Harambot Studio** (browser app: assembly viewer, live training view, driving policies live) is the shared Robot Studio
in `../../studio/` (see its README) with Harambot's adapter `mico/studio_adapter.py` (`[tool.studio]` in pyproject.toml):

```bash
(cd ../../studio/web && npm install && npm run build)   # once, and after frontend changes
uv run --group studio python -m studio                    # http://127.0.0.1:8765
```

## Model (`mico/assets/mico.xml`, generated)

- Frame as the CAD: +X robot's left, −Y forward, +Z up; zero pose = "Standing" in Onshape.
- Kinematic tree mirrors the Onshape assembly links: torso (free joint) → legs
  (hip yaw, hip roll, hip pitch, knee, ankle), arms (shoulder pitch, shoulder roll, elbow),
  neck (yaw, pitch, roll) → head. No tail (removed 2026-10-19).
- Joint angles use servo signs: positive = horn turns positively about the servo horn axis.
- Inertia: per-link `<inertial>` computed from mass elements (18 g servos, 105 g Hiwonder 2S
  battery, printed plates by volume × effective density, head/torso shells).
- Collisions: only feet, shins, thighs, hands, torso and head collide, and only with the
  floor (no self-collision).
- Actuators: MuJoCo position servos. HD-1910-C001: kp 6.5, ±1.09 N·m (7.4 V); armature/damping/friction
  from the 1910 identification above, estimates otherwise. **Identify them on the real servos
  (e.g. a pendulum test) before sim-to-real** – they matter more than anything else.
- Keyframes: `stand` (CAD zero pose) and `walk_ready` (0.35 rad crouch, elbows bent), both
  with the feet on the floor.

Rebuild after editing the builder: `uv run python -m mico.model_builder`.

## CAD -> simulation (the current source)

The model is built 1:1 from the CAD design (`../mico_robot.py`): meshes, link masses / centres of mass /
inertias, joint anchors, axes and limits, and the collision boxes all come from the CAD export.

```bash
(cd .. && uv run python export_mujoco.py)   # -> cad/freecad_export.json + cad/meshes/ (OpenCascade, no FreeCAD needed)
uv run python -m mico.model_builder                                              # rebuild mico.xml from it
uv run --group dev python -m pytest                                              # tests/test_freecad.py: sim == CAD
```

The design checks (spec, motion, geometry, printability, fasteners, holes, pictures) are in `../checks/`.

## Onshape -> simulation (onshape-to-robot, older)

The simulation uses the Onshape design itself: [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot)
exports the assembly, and `mico/onshape_import.py` feeds that export into the builder:

| From Onshape | From `model_builder.py` |
|---|---|
| visual meshes (merged per link and colour) | collision shapes (feet, shins, thighs, hands, torso, head) |
| joint anchors and axes (mates named `dof_<joint>`) | joint ranges, servo sign convention, servo classes/actuators |
| link masses, CoMs, inertias (materials set by the FeatureScript) | IMU site/sensors, keyframes |

```bash
# once: API keys from https://dev-portal.onshape.com/keys in .env (git-ignored):
#   ONSHAPE_API=https://cad.onshape.com  ONSHAPE_ACCESS_KEY=...  ONSHAPE_SECRET_KEY=...
uv run --group cad onshape-to-robot onshape     # assembly -> onshape/robot.xml + onshape/meshes/
uv run python -m mico.model_builder             # rebuild mico.xml (prints CAD vs builder joint check)
uv run pytest                                   # tests/test_onshape.py checks CAD and sim agree
```

Export with the assembly in its zero pose (named position "Standing"); the import refuses
anything else. Each export uses Onshape API calls from your plan's allocation (cached in
`onshape/` afterwards). `--primitives` builds the old primitive-only model.

## Walking environment (`mico/env.py`, id `MicoWalk-v0`)

| | |
|---|---|
| Control | 50 Hz policy, 500 Hz physics |
| Action (18) | leg offsets × 0.3 rad around `walk_ready`; arm and neck offsets around a cute reference motion |
| Observation (65) | IMU gyro, gravity in body frame, command (vx, vy, wz), servo pos/vel, last action, gait clock (sin/cos, 0.5 s period) |
| Commands | vx −0.10…0.25 m/s, vy ±0.08 m/s, wz ±0.6 rad/s, 15 % zero, resampled every 4–8 s |
| Termination | torso below 9 cm, tilt > ~53°, torso/head touching the floor; episodes 20 s |
| Randomisation | floor friction, torso mass, servo kp, joint damping, random pushes, sensor noise |

Observations only use signals the real robot has, so a trained policy can run on hardware
(the base linear velocity is used in the reward only).

Reward terms (weights in `WalkConfig.rewards`): velocity tracking (lin/yaw), gait-clock
contact matching, feet air time, penalties on vertical/roll-pitch motion, tilt, base
height, torque, action rate, joint velocity, foot slip, hip roll, shin/thigh/hand contacts,
plus an alive bonus and a fall penalty. TensorBoard shows each term under `reward_terms/`.

**Jitter.** New body and skate training runs include `target_jitter` (weight −0.10).
It measures changes in the velocity of the final servo targets across three consecutive
writes. A constant-speed sweep is free. At 50 Hz a one-degree stroke followed by its
reverse has a two-degree second difference. The cost is averaged over joints and
bounded per joint so a single emergency correction has limited influence. The history
resets with the episode, and the actor's 69 inputs are unchanged. Explicit legacy
reward maps without this key retain the old objective.

**Learning Stand and Walk corrections in simulation.** The small residual policies
in `scripts/train_balance_residuals.py` run on top of the exported symmetric Walk
actor. They never write the active policy selectors. Run from this directory with
the current generated scene and `../out_robot_walk_lift2m_sym` present. Choose a
new run directory each time.

```bash
python=../../../.venv/bin/python
out=runs/residual_trial
"$python" scripts/train_balance_residuals.py "$out"
"$python" scripts/eval_balance_residuals.py "$out" "$out/stand.jsonl" --task stand
"$python" scripts/eval_balance_residuals.py "$out" "$out/walk.jsonl" --task walk
```

The trainer uses matched seeds with and without the jitter cost and selects weights
on separate development episodes. For a second pass use `--tasks stand --adapt-rocker PATH`
or `--tasks walk --refine-stop PATH`, where PATH is the selected checkpoint. The latter
freezes the leg outputs. Evaluate a single variant with `--variants smooth`. Compare
strict passes, falls, measured joint reversals and command reversals separately.

## Tuning tips

- Robot shuffles instead of stepping → raise `feet_air_time` / `contact_phase`, or shorten
  `gait_period`.
- Jittery gait → raise `action_rate`, lower `action_scale`.
- Falls on pushes → lower `push_velocity` early, then raise it again (curriculum).
- Want arm swing / head stabilisation → add those joints to `LEG_JOINTS`-style action list.

## Visor screen (eyes)

Harambot's face is one curved visor (58 x 30 mm smoked acrylic) over a 2.8" 320 x 240 IPS panel;
both eyes are glowing shapes on that one screen. Design page (expressions, blink/glance timing,
robot-state map, JSON export): https://claude.ai/artifact/RJZhMi3mT4KDGB6c2jN7d9

`mico/eyes.py` renders the same looks for the visible 312 x 160 px window
(`Look.from_json(<copied JSON>)`, `render_visor(look, blink, t)`), and
`uv run python -m mico.eyes --gif eyes_preview.gif` writes a preview of every expression
(~30 ms per frame in pure Python; on the robot, port the same shapes to LVGL or pre-render them).

### Testing policies in Studio (2026-12-12)

In **Policies → Environment**, choose **Flat floor**, **Rough ground**, **Soft mat**, **Tiled floor with rugs**
or **Flat floor with obstacles**. Changing terrain resets the simulation and keeps
the selected policies. The mat uses compliant MuJoCo contact settings without
a measured foam fit. The obstacle course places five solid blocks on a rigid floor.
Combined Walk and Run use a simulated depth scan to steer around those blocks.
Run can slow to a walk for a bend. The scan only sees the course blocks. It does
not use the physical camera. Rollerblades use the flat floor only.

**Tiled floor with rugs** (2026-12-14, `mico/terrain.py`, CPU only) is a fixed 5.1 x 5.1 m patch of
30 cm tiles on the rigid plane. Each tile is a box with its own lippage (up to ±1.5 mm) and tilt.
Grout joints are 3 mm wide and recessed 1.5 mm. 8% of the tiles are cracked in two, with one piece
sunk or raised by 0.7–1.5 mm. Grit domes 1–3 mm high sit on the tiles. The patch ends in a 4 mm step
down to the plane. Each reset lays out these items anew, clear of the start and of each other:
- a 10 mm rug with a 16 mm curled edge;
- a 14 mm doormat and a 6 mm bath mat;
- a slippery magazine (friction 0.35);
- a sheet of cardboard;
- a 5 mm cable and an 8 mm cord.

All sizes, frictions and compliances are estimates, not measurements. Studio draws the same solids
(`description()['shapes']`). The policy observes nothing of the floor. With the Studio policies
(`scripts/eval_stability.py --tasks walk run --terrains flat tiled --seeds 4 --duration 20`, 20 trials each),
walking fell 0/20 on the flat floor, 0/20 on the bare tiles and 8/20 with the rugs. Running fell 0/20 on the
flat floor and 4/20 on the tiled floor with rugs.

**Hardware filters** uses the Pi controller's target smoothing, handoffs,
reversal detection and estimated current limiter in the fitted CPU simulation.
At 50 Hz the policy sees encoder angles and their finite differences. Combined
skills use IMU and encoder criteria for transitions, with torso height inferred
from the same kinematic chains as the Pi. Walk ramps and release blending follow
the Studio joystick. Releasing Run hands off directly to Walk for at least one
second. A reset discards the controller history. The sampled 8–16 ms delay
applies after filtering, while the previous command remains on the servos.

#### Servo current during training and playback

The fitted simulator targets **less than 20 A across all 19 servo motors**.
The CPU and MJX training rewards penalize peaks above 18 A. At each 2 ms
physics step the motor model sums positive supply current using the joint
speeds before integration and the torques for that step. This includes the
previous target while a new write is in flight. A single sample at or above
20 A fails the stability and push evaluations, even on an incomplete motion.

`mico/current_policy.npz` contains learned output layers for the 12 body and
four skating policies. They use encoder and target history to predict motor
motion during the delay and shorten high-load commands. They never change the
applied push, torque law or measured current. The original PPO networks and
their normalization remain frozen. Walk and Stand have extra headroom while
bracing with the hands. Sit and Rise retain the earlier 12 A set point, including
the seated hold and one second after leaving these states.

The Studio simulator reports the last command peak, peak since reset and
whether either controller limited the command in `simulation_timing`. These
are motor estimates at fixed voltage. They exclude the Pi, other electronics,
wiring losses and battery sag. They cannot guarantee the physical current.
The trained layers are local to the simulator. The Pi runtime still accepts
`--sit-current-limit 10` for the older bench supply. The local
`../hardware/harambot_runtime` and `../hardware/export_robot_policies.py` supply
the numerical routines. No device connection or policy export is required.
Skating uses its own actuator settings and the fitted delay.

Collect the unmodified command traces and fit a candidate with the following
commands. Use a fresh destination. Compare the candidate in closed loop before
selecting it. Neither command changes the loaded weights.

```sh
python scripts/collect_current_policy.py runs/current-training
python scripts/fit_current_policy.py runs/current-training --output runs/current-candidate.npz
```

The local simulation reads `runs/studio_policies.json` before the hardware export
defaults. From this directory, run the following with the project's Python.
Choose fresh output paths for each run.

```sh
python scripts/eval_stability.py --output runs/suite.jsonl --workers 4
python scripts/eval_stability.py --tasks stand_push stand_arms stand_swing stand_head stand_combined --output runs/stand.jsonl
python scripts/eval_stability.py --tasks rise --output runs/seated-starts.jsonl
python scripts/eval_stability.py --tasks posture rise --posture-amps 20 --output runs/battery-posture.jsonl
python scripts/eval_stability_cycles.py --output runs/cycles.jsonl
python scripts/eval_stability.py --tasks run --terrains flat rough --duration 30 --run-speed .45 --output runs/stops.jsonl
```

The full suite has 2,340 trials across 8–16 ms servo delays and six starts per
condition. The optional 120 rise trials begin
seated so a failed sit cannot hide a separate problem standing up.
Use `--offset` to change the seeds
and `--no-avoid` for the obstacle control group. Compare two matching suites
with `python scripts/compare_stability.py runs/before.jsonl runs/after.jsonl`.
Falls, block contact, completion, final settling and rapid joint or command
reversals are scored separately. Energy and peak current are motor-model
estimates over paired completions. A failed or shortened action earns no energy gain.

#### Stand balance

The 600 Stand trials use the zero-command Walk policy and the phone's 50 Hz
`StandPose` controls. Each trial starts with a quiet stance and runs without a reset.
`stand_push` applies four separate 0.10 m/s chest impulses per kg, forward,
backward, left and right in the robot's frame. `stand_arms` lifts each arm and
then both. `stand_swing` reaches forward, backward and in opposite directions.
`stand_head` looks left, right, up and down. `stand_combined` moves the head
and arms together. Half the motion trials include a push during movement, with
another push while holding the combined pose. Use `--push 0` for a control run.

For a paired smoothing experiment, give `eval_stability.py` the same Stand tasks,
seeds, terrain and delays twice, once with the defaults and once with
`--stand-balance-direct 1 0`. The two fractions select how much of the pitch
and roll feedback bypasses smoothing. Here pitch corrections act immediately
while roll keeps the normal filter. The fitted CPU option is
`stand_balance_direct=(1., 0.)`. The policy, gesture ramp, step and joint limits,
and catch motion keep their normal behavior. This option leaves the Pi unchanged.
Compare `balance.tilt_rate_rms_rad_s` and `balance.tilt_rate_peak_rad_s` after
warmup alongside falls and completed gestures. A shortened trial can hide motion.

Studio and the Stand evaluators use the same 100 ms half-sine force pulse at
shoulder height, 30 mm above the torso origin. Its integral equals the robot's
mass times the chosen strength. MuJoCo determines the resulting translation,
rotation, foot slip and contact forces. The pulse follows the duration of the
simulated poke test and has no physical force calibration. Training randomization
retains its own velocity perturbations.

Studio **Push** (Space) uses 0.25 m/s and **Big Push** (B) uses 1.5 m/s.
Use `--push 0.25` in either Stand evaluator to reproduce the standard strength.
The live direction is random. The suite uses fixed directions relative to the
robot. A fall ends the trial even if Get Up would recover in live simulation.

The `balance` report checks actual joint angles and recovery in every phase.
Allow one second to recover from a stationary push and two seconds from a pose
command, including the time to move. Hold for the rest of that phase, at least
one second and two seconds after the final change. Both feet must be down,
the torso above 15 cm and within 3 cm horizontally of its start, tilt within
8° of upright and 5° of the starting angle, and motion within the usual quiet
limits. A tilt over 15° during the movement also fails. Requested and released
axes must track within 10° at the shoulders and 6° at the neck. These are
simulation acceptance criteria.

During fitted Studio and phone Stand, torso gravity and angular velocity drive bounded hip and
ankle corrections before filtering. Assistance increases as the head and arms
move away from the policy pose or projected torso lean exceeds about 3.4° on
either axis. A 70 ms projection helps catch a developing tip.
The hip and ankle assistance fades within half a second once the pose and torso
are back in range. After a steady start, faster tipping triggers an arm brace
or a recovery step toward the fall. The controller reads the IMU, with no
access to the push command. Manual shoulder inputs have priority on their axes.
Leaving Stand cancels the response. A big shove can still knock the robot down.

#### Big Push recovery in the fitted simulator

From settled, neutral Stand, a rapid increase in torso rotation over two IMU
samples can trigger a hand-assisted catch. The controller estimates the
direction from pitch and roll rates and chooses a motion from
`mico/stand_catch.json`. These are joint targets in radians, in `ACT_JOINTS`
order. Each target is held for the specified number of 20 ms ticks. The
remaining ticks bring the feet back under the body. Rightward catches mirror
leftward ones. The selected motion runs through the normal command filters,
actuator dynamics and fall detector. Walking, manual posing, leaving Stand or
tipping over cancels it. This experimental motion is local to the fitted
simulator. It is absent from the phone and Pi runtime.

The targets were fitted with repeated MuJoCo simulations of the full 100 ms,
1.5 m/s impulse per kg, varying direction, servo delays and starting conditions.
They assume a clear landing area. Uneven ground can prevent the hand from
finding support.

Use the separate single-push test for this behavior. It allows steps, hand
support and displacement. It fails on any head or torso ground contact, on
leaving Stand, or if the robot cannot return within three seconds to a quiet,
upright stance on both feet and sustain it for two seconds. It reports other
leg contacts separately. The in-place tests above keep their stricter limits.
Repeat with `--baseline` and a different output file for the earlier response.

```sh
python scripts/eval_stand_catch.py --output runs/big-push.jsonl
python scripts/eval_stand_catch.py --terrains flat rough --random --directions 10 \
    --seeds 20 --offset 61700 --output runs/big-push-random.jsonl
```

#### Exported Stand policy

To compare the same exported phone policy with and without the corrections
in MuJoCo, use the local bundle and four starts per floor profile.

```sh
python scripts/eval_hardware_policies.py --compare-stand --bundles out_robot_walk_lift2m_sym \
    --profiles rough fitted nominal --seeds 4 --output runs/stand-export.jsonl
```

#### Walking recovery in the fitted simulator

The local Walk controller keeps the symmetric Walk checkpoint and its observation
normalization frozen. A trained recovery layer in `mico/walk_recovery.py` uses four
50 Hz IMU and encoder samples, tracking error, command and gait phase. It has no
access to the simulated shove, world velocity or foot contacts. The detector was
trained on progressively larger chest impulses up to 1.5 m/s per unit mass.

A developing forward tip lengthens the swing step and moves the arms to
counterbalance. Two selectors rank 118 candidate hand-assisted motions, with
separate weights for intermediate and severe impacts. Intermediate impacts
require an extra IMU sample to confirm direction. The recovery temporarily holds the gait
clock and lets the ordinary servo filters execute the catch. If the walk command
is still held, Walk ramps back up and uses the gyro to correct heading. A turn
command takes priority. Releasing the controls during the catch requests Stand.
When stopping normally, the legs immediately track the standing target through
the walking rate limit while the arms finish their release blend.

Use the following commands from this directory. The first repeats the standard
forward walking sweep. The second also shoves during acceleration and on release.

```sh
python scripts/eval_walk_recovery.py --output runs/walk-push.jsonl
python scripts/eval_walk_recovery.py --random --directions 4 --seeds 10 --offset 191750 \
    --stages start walk release --output runs/walk-push-transitions.jsonl
```

Walk must continue without head or torso contact or Get Up. The default 0.22 m/s
command stays active for three seconds after the push. The final two seconds
must average at least 65% of commanded forward speed. The evaluator reports
speed along the original heading separately, so a change of heading remains
visible. After release it requires a quiet two-foot stand within three seconds,
held for two seconds. A shove applied at release is scored only on stopping.

The layer is experimental and local to fitted simulation. It does not change
the exported phone policy or Pi runtime. Big pushes can still cause falls,
especially on uneven ground or during acceleration and release. To refit the
weights from the saved simulation samples and scored motion catalog, use
`python scripts/fit_walk_recovery.py runs/walk_recovery_20261212 --output runs/refit.npz`.
The trainer always writes a new archive and leaves the active weights in place.
That campaign predates the 20 A refinement of a mirrored forward catch pair.
The later fit and comparison are in `runs/current_20a_20261212_provenance`.

#### Stress tests (2026-12-13)

`scripts/eval_stress.py` runs the Studio controller through random scripts on robots and floors it was not
tuned on, with no reset: after a fall the get-up runs and the script goes on. Details and results:
`runs/stress_20261213/RESULTS.md`.

- **Families:** `stand` (gestures and light to medium pushes), `walk` (changing commands, pushes), `shove`
  (one push of 0.35 to 1.5 m/s while standing, walking, starting or stopping), `sequence` (six skills in a
  row), `run`, `skate`.
- **Floors:** flat, a soft mat of random stiffness, or a procedural field (slope, relief, raised plates).
- **Levels:** `fitted` is the fitted model. `mild` and `stress` draw another robot per trial
  (`mico/plant.py`): motor constants, backlash, sensor noise and bias, write timing and missed cycles, masses
  and friction, and one of the two real supplies. The battery is the 2S Molicel P28A pack behind its HW-391
  BMS (6.6 to 8.4 V, 20 A, trip at about 25 A) and the bench supply is 7.4 V with a 10 A limit. The rail sags
  with the current and the Pi runtime's voltage rule (6.6 V with 80 ms grace, 5.8 V hard) ends the run. Every
  range there is an estimate, not a measurement of this robot.
- **Splits:** `--split dev` is for changing a controller. `--split heldout` judges it: tune nothing on it.
- **Scores:** balance, each push, each skill, command tracking, joint and command jitter, and the supply are
  separate columns (`scripts/report_stress.py`).

```sh
python scripts/eval_stress.py --split dev --output runs/stress-dev.jsonl
python scripts/eval_stress.py --split dev --tuned --output runs/stress-dev-tuned.jsonl
python scripts/report_stress.py runs/stress-dev.jsonl runs/stress-dev-tuned.jsonl --labels before after
```

`--tuned` adds the settings chosen on the dev split, `mico.env.stress_tuned()`. Each is a `TaskConfig` option
that is off by default, so training, the exported policies and the earlier evaluations are unchanged. All of
it is simulation only: nothing is in the phone or Pi runtime.

- `supply_reference`, `low_battery_a` (`mico/supply.py`): every servo's duty is capped so that a full pack
  drives like the 7.4 V the motions were fitted at, the bus current is held to what the supply and the
  runtime's voltage rule allow, and on a battery too low for a move the controller declines it instead of
  running into the voltage stop. A catch keeps its burst through two low readings on a pack with reserve.
  Dance and chest beat take under 2 A and are declined only on a nearly empty pack. On a rail that rests at
  the runtime's 6.6 V minimum the controller declines to walk or get up at all.
- `run_brake`: releasing Run keeps running at its slowest speed until the torso is level at a stride
  boundary, then hands over to Walk.
- `run_yaw_filter`, `run_roll_filter`, `run_arm_filter`, `walk_yaw_filter`: first-order filters on the named
  joints' targets in that state. Filtering Run's hip pitch and ankles too cost completed runs and falls.
- `state_filters`: more of the same, as (state, joint-name ending, seconds). The chosen set is the striking
  ankle in Kick (15 ms), and nothing else: 15 to 40 ms on Walk's ankles or neck, Run's hip pitch and ankles,
  Stand's hip yaw, or the ankles and knees on all fours or rising from it slowed the gait, cost falls or
  added jitter. A catch (Stand's hand catch, Walk's recovery step) is written as it was fitted, whatever the
  state's filters. The kick's ball travels about a tenth less.
- `upper_filter`: the same for shoulder roll, elbows and neck in skating. Filtering shoulder pitch too cost
  falls in fast skating.
- `catch_graded` (`mico/stand_catch.py`, `mico/stand_catch_graded.json`): Stand's hand catch reads a shove's
  strength and bearing from its first three IMU samples and plays a motion chosen for that strength. Shoves
  it reads under 0.38 m/s, and cells where no motion beat it, stay with the ordinary Stand reflex. From about
  1.3 m/s it uses the motions fitted at 1.5 m/s as before.

Studio's fitted simulator uses these settings (`TUNED` in `mico/studio_adapter.py`; `make_sim(tuned=True)`).

### Walking terrain and faster dance (2026-10-22)

Historical setup on 2026-10-23 for Harambot v1.1. Ordinary walking and GPU training default to
rigid **flat floor**. `--terrain flat|rough|mixed` selects flat, rough or an equal
flat/rough mixture. The previous soft mat was removed at that point.
Earlier all-surface results below include that older mat.

`mico/terrain.py` supplies matching collision and rendered geometry to CPU,
MJX/Warp and Studio. Rough ground has **0–9 mm relief** (previously 8 mm), sampled
every 5 cm, with a level starting pad. Both surfaces use rigid contact settings.
Domain randomization may still vary friction, robot properties and heading.

The walking actor has no terrain vision or height-map input. The Studio
controller adjusts the requested motion before calling the actor.

The dance reference now completes in **2 seconds rather than 4**, with the same motion amplitudes.
The updated policy is retrained at that timing rather than speeding up the simulator. Regenerate only
this target with `scripts/skills_reference.py --task dance --save`.

Evaluate walking with `scripts/eval_walk_terrain.py runs/<name> [--randomize]`: each trial runs continuously
without resetting after falls, checks actual forward speed, and reports results separately for all three
surfaces. Task checkpoints, frozen training provenance and evaluation results remain in `runs/`.


Chest beating uses a five-second model-stamped reference from
`scripts/skills_reference.py --task chest_beat --save`. Inverse kinematics respects the existing
shoulder/elbow limits, and planted-foot/centre-of-mass targets retain balance. The hands approach the
outer chest but remain about 4 cm clear because of the existing shoulder/elbow reach limits. This is a
chest-beating gesture; it cannot physically strike the chest without a mechanical reach change.
Evaluation counts three approach/withdrawal strokes per hand in addition to checking upright balance
and return to standing. **C** starts a complete six-stroke sequence.

`chest_beat_20261022` trained for 20,316,160 additional steps (60,948,480 total). It performed six
alternating strokes and returned upright in 16/16 CPU/BAM trials, with 8/8 controller handovers.
The stricter 35 mm reach check failed 16/16: measured hand/chest gaps were about 41 mm. The
evaluation retains that failure rather than treating a gesture as actual chest contact.

One universal walking network handles flat, rough and compliant surfaces. Terrain identity is never
part of its 69-value observation, and the skill controller uses the same walk policy to stand, walk and
stop on every surface. Terrain selection in Studio changes the simulated world only. Training uses
stronger linear-speed and alternating-contact rewards to discourage stationary shuffling on the mat.

Selected walking checkpoint: **`walk_universal_20261022`**, from `walk_terrain_stride_20261022` at
233,635,840 total steps. `selection.json` records the source checkpoint and hash; the final training
checkpoint is preserved separately because its rough-ground speed regressed. All three surfaces use
this same network and observation normalizer, including standing and stopping.

In 72 continuous 12-second CPU/BAM trials (48 nominal, 24 with randomized robot/friction/noise),
there were **zero falls**. The unchanged speed criterion passed 24/24 flat, 23/24 rough, and only
2/24 soft trials. **Soft walking is still below target speed**: nominal means were 0.058 and 0.103 m/s
for 0.12 and 0.22 m/s commands. Stand/walk/stop tests had no fall-recovery activations in 24 trials,
but only 20/24 met the distance and settling criteria. The live Studio websocket also retained one
walking policy on every surface; its soft-mat distance check failed. These failures remain in the reports.

The faster dance, chest gesture, reverse somersault, kick and all-fours recovery each passed 8/8
handovers with this selected walking policy. Evidence, hashes, discarded experiments, CPU/Warp
contact comparisons and screenshots are in `runs/terrain_dance_20261022_provenance/report.json`.

### All-policy terrain training (2026-10-22)

The GPU trainer now defaults every task to the same equal flat/rough/soft mixture.
Each skill remains one policy with the existing 69-element proprioceptive observation;
terrain identity is used only by the simulator. `--terrain flat` explicitly opts out.
Training on rough ground randomizes the start 0.65–1.1 m from the centre, outside the
level entry pad, including for stationary skills. Live starts retain the entry pad.
The campaign uses a 32 m rough field and 20 s episodes for walk/run/knuckle_walk, so
commanded travel stays on the surface; terrain grid spacing and relief remain unchanged.

`train_mjx.py` preserves raw Brax parameters at every evaluation alongside each SB3
checkpoint and its normalizer. `scripts/import_sb3_checkpoint.py` can restore a selected
intermediate SB3 checkpoint for GPU continuation, verifying identical normalized actions.

The corrected frozen `all_terrain_20261022b_provenance/manifest.json` campaign resumes all 12 skills:
walk, run, getup, posture, somersault, knuckle_walk, pushup, reverse_somersault, recovery,
dance, kick and chest_beat. Its first pass allocates 20M added steps per skill and 40M
for getup, with 60% of getup starts drawn from randomized fallen poses. A queued or
finished training run is not proof of successful performance; consult its per-surface
evaluation and selection review. Existing selected policies are retained until review.

`scripts/eval_all_terrain.py runs/<name>` evaluates held-out starts without resetting
failures, uses actual uneven ground, and stratifies getup by front/back/left/right/inverted
poses plus sitting. Chest gesture and strict reach remain separate metrics. The soft
material is a compliant-contact mat approximation, not calibrated deformable soil.

Studio reads reviewed per-task defaults from `runs/default_policies.json`. Its Policies
view verifies that each named run exists and is compatible, falling back to the newest
compatible run only when no valid reviewed choice exists. New experimental checkpoints
therefore do not silently replace reviewed choices on page refresh. This is one static
choice per skill, independent of the selected terrain.

The campaign completed **264,110,080 additional steps** across all 12 policies, including
the initial saved getup stage. Eight fresh seeds per pose/command were compared against
the prior policies on each surface. Reviewed defaults use ten trained candidates and
retain `walk_universal_20261022` and `run_20261021`, whose candidates regressed. Supported
recovery passed 48/48 fresh trials; complete controller sequences improved from 56/66
to 61/66. Back-down/inverted getup, soft-ground locomotion, rough-ground kicking and
physical chest reach remain limitations. Full per-surface results, selected hashes,
training rewards and failures: `runs/all_terrain_20261022b_provenance/report.md`.

### Walking balance refinement (2026-10-22)

`train_mjx.py --task walk --terrain mixed --walk-balance --resume <run>` adds
training-only penalties for excessive rearward COM and backward torso lean during
forward commands. The COM target allows 5 mm behind the two-foot midpoint, with a
25 mm scale and a capped penalty; backward/sideways commands and standing retain
their existing rewards. All surfaces share the same actor and 69 observations.
COM is computed from current robot body masses and inertial positions, excluding
terrain/balls: cached subtree COM can be wrong after mass randomization.

`scripts/eval_walk_balance.py <run> --output <json> [--randomized]` measures torso
pitch, COM, pressure distribution, speed and falls on each surface.
`scripts/eval_walk_commands.py <run> --output <json>` tests forward, reverse,
sideways and turning commands through stand/walk/stop controller transitions.
Frozen inputs, checkpoint comparisons and selection evidence are kept separately
in `runs/walk_balance_20261022_provenance/`.

Reviewed default: **`walk_balanced_20261022`**, selected at 243,793,920 total
steps after a 20.3M-step experiment. The 10.2M-added-step checkpoint preserves
steering better than the final checkpoint. In fresh randomized forward trials,
flat-floor backward torso lean decreased from 8.6° to 4.9° and the pressure centre
moved 8 mm forward. Speed/steering mean errors improved on all three surfaces;
there were no falls in 126 validation trials and all 36 fresh command sequences
stopped stably. Soft speed acceptance improved from 6/16 to 12/16, so it remains
imperfect. Full results and limitations: `runs/walk_balance_20261022_provenance/report.md`.

### Detachable rollerblades (v1.1)

Use **Policies → Equipment → Equip rollerblades** in the main panel; no individual
policy selection is needed. Hold W to skate, W+Q / W+E to turn, and choose
**Skating stance** for either one-leg arc. Starts accelerate straight briefly;
releasing W lowers both skates and stops. Assembly shows the detached pair beside
the robot. See [the accessory and validation notes](../docs/rollerblades.md).

The reviewed faster controller targets **0.35 m/s straight**, **0.30 m/s in turns**,
and **0.14 m/s for one-leg arcs**. W uses that speed automatically when equipped.
For a new faster training run, use `scripts/train_rollerblade.py --fast` in the
isolated workflow; the normal and arc checkpoints remain separately available.
