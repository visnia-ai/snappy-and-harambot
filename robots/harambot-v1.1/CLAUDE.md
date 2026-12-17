# Harambot v1.1 robot monkey (a copy of ../monkey/)

Harambot is a printed monkey robot with 19 Feetech HD-1910-C001 servos and a Raspberry Pi 3 Model A+ (with an Adafruit Perma-Proto Bonnet Mini on it)
in the head (no tail since 2026-10-19). The design is code: `mico_robot.py` builds every part from primitives on OpenCascade (`occ.py`: FreeCAD's
`Part` API on the OCP bindings, so no FreeCAD install is needed), so edit the constants and construction there.
Run everything from this folder with `uv run python ...` (its `pyproject.toml`; Python 3.12). View the robot in
**Harambot Studio** (the shared Robot Studio in `../studio/`, run from `mico-mujoco/` with
`uv run --group studio python -m studio`, http://127.0.0.1:8769; Harambot's adapter is `mico-mujoco/mico/studio_adapter.py`),
which reloads itself when the exports change.

Frame: +X = robot's left, -Y = forward, +Z = up, ground at Z = 0. Units: mm.

## Policies on the robot: hardware/harambot_runtime

The Pi (harambot.local, key-only SSH, passwordless sudo; `hardware/pi_setup.sh`, then `hardware/runtime_setup.sh`)
runs the simulator's policies with numpy alone. `hardware/export_robot_policies.py` (run from mico-mujoco/) writes
`out_robot/` (generated): per skill in runs/default_policies.json an .npz with the actor MLP, the VecNormalize
statistics and every table MicoWalkEnv uses for targets and observations, and `robot.json` (joint order and servo IDs,
limits, IMU frame, leg kinematics for the torso height, skill thresholds). It steps the simulator with SB3 beside the
runtime and stops on any difference: 2026-11-25, all 12 body skills identical (observations, targets; actions within
1.2e-7), torso height within 1.5 mm standing or sitting. Skating is not exported. On the Pi the code is in
~/harambot/hardware and ~/harambot/out_robot: `../.venv/bin/python -m harambot_runtime info | check | run`.

**Servo bus default since 2026-12-04.** All 19 servos use 500 kbaud. Each 50 Hz policy cycle starts the position
reads immediately and schedules the BNO085 read 3.2 ms later. The 19 positions come in groups of 10 and 9 with
a 0.8 ms gap. Startup and the optional lean-trim mode read the sensors sequentially. The installed keyboard and
Studio policy bundles each passed a 3,000-cycle torque-off check with zero UART packet or IMU transfer errors.
The keyboard check had two 20 ms deadline misses, and the Studio check met all 3,000 deadlines.

**Standing backward roll (2026-12-15, Pi phone service at 13:52 CET).** The final 400 ms check now limits
tilt and twist separately at 0.50 rad/s each. The 13:38 recording now enters Stand at 4.98 s in replay.
The squat and Monkey transitions are unchanged. [Validation and backup](mico-mujoco/runs/reverse_review_20261215/monkey/physical_133843/handoff/INSTALL.md).

**Power preflight (2026-12-15, Pi at 13:35 CET).** A past undervoltage warning now requires confirmed
recovery on the same boot and three clear samples before the motion session can start. The earlier
[J13 fault and servo cutoff](mico-mujoco/runs/reverse_review_20261215/monkey/power_1324/REPORT.md) remain
unverified under load. [Installation and backup](mico-mujoco/runs/reverse_review_20261215/monkey/power_1324/preflight/INSTALL.md).

**Backward Somersault Monkey and squat hold (2026-12-15, Pi phone service at 13:07 CET).** From Stand the new
`reverse_somersault_monkey` command uses the same short backward roll, reaches forward and
settles into neutral All Fours. Steering is available there and Stand is explicit. Both finishes adjust
unfolding on an early rotation. The standing version now requires 360 ms of quiet squat before rising.
The [simulation report](mico-mujoco/runs/reverse_review_20261215/monkey/RESULTS.md) covers the phone worker,
its scoped runtime diff and the separate All Fours recovery limitation. [Installation and backup](mico-mujoco/runs/reverse_review_20261215/monkey/install/INSTALL.md).
Only the three Pi phone runtime modules changed. Both choices passed synthetic checks. Physical testing is pending.

**Backward roll landing (2026-12-15, 12:23 CET).** The installed phone controller damps leg reversals, adds
0.20 s to extension and waits for 0.40 s of steady support before handing the short roll to Stand. In fresh
7.85–8.10 V simulations, 256/256 settled, up from 214/256. Only 49/96 reconstructed mid-rise starts settled.
In the [12:24 test](mico-mujoco/runs/reverse_review_20261215/landing/physical_122430/REPORT.md), Harambot
leaned 72° back and rebounded into a forward fall. No servo fault was reported. Torque release was verified.
[Installation and backup](mico-mujoco/runs/reverse_review_20261215/landing/fix/install/INSTALL.md) ·
[Simulation results and limitations](mico-mujoco/runs/reverse_review_20261215/landing/fix/RESULTS.md).

**Backward roll from Stand (2026-12-15, 11:13 CET).** The phone controller now skips most of the preliminary
rocking for `reverse_somersault_clockless_20261212`. It checks the on-back pose before resuming the original
push and landing. [Installation, backup and tests](mico-mujoco/runs/reverse_review_20261215/deploy/INSTALL.md).

**Tiled-floor walk, withdrawn (2026-12-14 21:50 to 2026-12-15).** The user found it walked worse on the robot than `walk_lift2m_sym_20261203`, which is again the walk in Studio and on the Pi (`robot.toml` bundle `../out_robot_walk_lift2m_sym`; the phone service switched back with `hardware/install_bundle.sh`). `../out_robot_walk_tiles_dense_sym` stays on the Pi, unused. **That bundle was built from the Mac's `out_robot_walk_lift2m_sym`, which is older than the Pi's**: the Pi's had newer run (smoothed 2026-12-13), posture, getup, recovery, somersault and other policies and robot.json (2026-12-12 to 12-14), so the tiled bundle also ran older versions of those skills. Switching back, `install_bundle.sh` replaced the Pi's copy with the Mac's; it was restored by hand within minutes (the Mac's copy is `out_robot_walk_lift2m_sym.mac-copy-20261215-105345` on the Pi), and the script now refuses to replace a bundle the Pi already has. What follows is the record of the attempt.
`walk_tiles_dense_sym_20261214` is the walk in Studio (`runs/studio_policies.json`) and in the bundle
`../out_robot_walk_tiles_dense_sym` (`robot.toml`, hardware_status.bundle). That bundle is `out_robot_walk_lift2m_sym`
with only walk.npz replaced (`export_robot_policies.py --base`). The base bundle is stamped fa9640f15a664ae4. Export
allows the swap because the leg kinematics are identical and walk has no reference motion. The walk's runtime check
ran on 4ede75fcca1d73c8: actions within 2.4e-7. In Studio's loop on held-out tiled-floor seeds, it fell 4 times in 40
trials, against 12 for the previous walk. It fell once in 40 on rough ground (the previous walk: 0). See
`mico-mujoco/runs/walk_tiled_20261214/RESULTS.md`. `hardware/install_bundle.sh` copies the bundle to the Pi and
switches only the phone service. It uploads no runtime modules, and it waits if the UART is busy. Run by hand on
2026-12-15 10:49 (the Mac's watcher had died): files identical to the Mac's, `harambot-phone` restarted on it. Keyboard runs of
`harambot_runtime run` still use `../out_robot` unless HARAMBOT_BUNDLE is set.

**Obstacle avoidance on the phone (2026-12-14; Pi side installed 2026-12-15 13:13, never run on the robot).**
**Since 2026-12-15 (the user) it is a view only:** the app outlines people and objects (never walls or the floor)
over the camera picture with Apple Vision's built-in person and foreground instance masks, gives each a distance
from where it meets the floor, and does not steer, slow, stop or gate AI mode's steps (`ios/Harambot/ObjectFinder.swift`;
`ios/README.md`, "Obstacle avoidance"). People are outlined like any object, not marked apart (build 12). What follows is the 2026-12-14 version, whose depth code is
kept in the source but unused; the Pi side below is unchanged and still raises the head while the view is on.
The iOS app read each camera frame with a depth model (Apple's Core ML Depth Anything V2 Small, fetched by
`ios/fetch_depth_model.sh`, not committed), fitted the floor, outlined what stands on it over the feed and steered
a forward-held stick round it (`ios/Harambot/ObstacleAvoidance.swift`).
Two Pi files change for it, `studio_control.py` (`phone_control.py` on the Pi) and `phone_server.py`: a heartbeat
may carry `look` (a fraction of the neck pitch axis; the app sends -0.27, 8° up), which `StandPose` eases onto
the neck in Stand and Walk at 0.5° a step, hidden from the policy like the crouch and counted neither as a phone
pose nor as a held joint; while it is held the session sends `view` events (camera pitch below level from the
mount's 33.4°, the measured neck and the torso's lean, every third step), and `hello` has `look` and the walk
limits' `turn`. Install only those two files: `controller.py` and `robot.py` here carry the somersault
experiment below. The camera on the robot is a Pi Camera Module v1 (OV5647), not the parts sheet's Module 3
Wide. Checked on rendered pictures and simulated floor plans only. **2026-12-15:** the depth model now runs on the phone's CPU; with Core ML's default units it never finished loading on the iPhone 11 Pro Max (the app said "Starting…" and drew nothing). Timed there: CPU 0.74 s to load, 0.165 s a frame; GPU 0.45 s a frame (`ios/Harambot/DepthEstimator.swift`). **Installed on the Pi 2026-12-15 13:13 CET:** `phone_server.py` and `studio_control.py` as `phone_control.py`, which differed from the Pi's only by the obstacle view (the other phone files, installed at 13:07, already matched this folder); the Pi was idle (UART free, no phone connected), `harambot-phone` restarted and listening. Originals in `~/harambot/backups/obstacle-look-20261215-131353/`.

**Backpack and limb contact boxes (2026-12-14): body model 4ede75fcca1d73c8 (was fa9640f15a664ae4).**
- **Backpack.** The torso's only contact shape was the rounded envelope, which stops 5-27 mm short of the backpack
  lid the robot lies on. Replaying the 2026-12-02 supine sysid, the simulated robot rolled 16-19 deg on its back
  during the hip yaw and right hip pitch tests, where the real one stayed within 0.7 deg. `backpack_collision` is now
  a box over the backpack, its lid and the lid's four screw heads (1.3 mm proud): x +-40.6, y 37.9..65.9,
  z 154..223.7 before the lift, and floor contact with it counts as a fall (`env.fatal_geoms`). With it the replay
  tilts 0.01-0.19 deg: the rolling is gone, but the real torso now swings about 5 times more than the simulated one
  (contact and structure softness, not modelled).
- **Limbs** (the user: "arm, knee and hip"). The hip yaw, hip yoke, shoulder and upper arm links had no contact shape;
  the thigh had only its plate (76 % of its CAD more than 3 mm outside, up to 33 mm) and the forearm only the hand
  (39 %, up to 77 mm). Each side now has `hip_yaw`, `hip_yoke`, `thigh_servos` (hip-pitch and knee cases, bearing
  plate), `shoulder`, `upper_arm` and `forearm` (above the hand's box) `_collision` boxes: the design-pose box of the
  link's parts but small hardware (`export_mujoco.LinkParts`). They stand 1-6 mm off the parts' convex hull at the
  90th percentile, 5-13 mm at their worst corners; every point of those links' CAD is now within 1.6 mm of a contact
  shape. Floor contact with the three leg boxes is an undesired contact, like the thigh's and shin's
  (`env.undesired_geoms`, kind 4: walk, run, knuckle walk, push-ups); the three arm boxes count as nothing, so a hand
  catch that brushes the forearm stays a hand catch (`eval_stand_catch` reads kind 4 as leg contact). Still without
  one: the neck-pitch servo and neck mount on the torso (up to 25 mm out), the ankle servo on the shin (19.6 mm), the
  ears (25 mm) and the two neck links. The supine replay is unchanged by the limb boxes (the robot lies on its head
  and backpack). One pinned push case changed: walking on rough ground, shoved at 1.5 m/s from -111 deg (seed
  191754), the robot used to catch itself on its hands (43 deg peak tilt); now its right upper arm strikes the
  ground (33 N) and it falls (`test_current_policy.py`). The policy learned with arms that passed through the floor;
  a box corner standing up to 10 mm proud of the arm may add to it.
- **Build.** The boxes are in `export_mujoco.COLLISION_PARTS` and, until the CAD is next exported, as the same numbers
  in `model_builder` (an export to a scratch folder gave identical boxes, 0.00 mm apart). The CAD export was not
  rerun: it would also bring in the uncommitted 2026-12-13 head yaw bracket. Masses, inertias, joints and keyframes
  are unchanged. Studio's model watcher runs `python -m mico.model_builder` on any edit to `mico/*.py`, which also
  rebuilds the skate and assembly worlds, so they have the boxes too; they have carried the 2026-12-04 skate chassis
  since the first such rebuild after that day (the 2026-12-04 note below says they were not rebuilt).
- **References rebuilt** for 4ede75fcca1d73c8 (`mico-mujoco/runs/references_20261214_limbs/`: scripts, logs, the
  previous files in `previous_live_assets/`, `RESULTS.md`). Chest beat, dance, push-up, recovery and kick are the
  same within 1 deg; getup moved up to 5.5 deg (38 mm in torso height), the forward roll up to 7 deg; the backward
  roll no longer landed (-5.91 rad) and has new `REVERSE_WAYPOINTS` (a warm-started CEM, 25 x 48, as before). The
  pose banks and `run_states.npz` are rebuilt too. Pose banks stepped physics before `reset()` set
  `command_peak_a` and `_push_forces`, so a model change crashed them; `MicoWalkEnv.__init__` now sets both.
- **The policies were not retrained.** On the new model and references (`eval_all_terrain.py`, 4 seeds, as the
  2026-11-25 check): walk, run, posture, recovery, knuckle walk 16/16; push-ups, both rolls, dance 8/8; chest beat
  8/8 gesture, 0/8 contact distance (as before); getup 20/48 (14/48 on 11-25, from a rebuilt fallen bank); kick 4/8
  (5/8: lost rough seed 3). Suite: 7 failed, 394 passed, 6 skipped. Two failed before this change (the mass pin and
  the stand matrix), one is the push case above, and four are the hardware-loop runs of `out_robot_walk_lift2m_sym`:
  every `out_robot*` bundle still says `body_model_hash` fa9640f15a664ae4, and none was re-exported (the bundles
  carry the reference tables the Pi runs). The skating braking starts (025d9e7b78bbdbbb) do not match the skate
  model (192b19564f899455) and need regenerating before braking is trained.
- **Kick fine-tune (same evening): not accepted.** 40.6 M steps from the active kick on a GPU
  (`mico-mujoco/runs/kick_limbs_20261214_4ede75fc/RESULTS.md`). On the rough ground as fixed afterwards (next
  section), no checkpoint beats the active kick: rough 8-9/12 against its 10/12, flat 12/12 for all.
  `default_policies.json` keeps `kick_20261120_54a0c8ba`. The reason first given here, that MuJoCo Warp ignores the
  heightfield's relief, was wrong: neither simulator moved the floors. The first attempt was OOM-killed: the
  machine's memory is shared with other CPU runs, and one pair of them had taken most of it.
- To go back, take the boxes out of `model_builder.py` and `export_mujoco.py`, rebuild, and restore
  `previous_live_assets/` and the old `REVERSE_WAYPOINTS` (git): the model was fa9640f15a664ae4.

**Rough ground is sphere caps, and the floors move (2026-12-14, evening).** See
`mico-mujoco/runs/rough_caps_20261214/RESULTS.md`.
- **Moving floors are mocap bodies.** The floors that change between episodes (rough ground, the tiled patch) are placed
  through `data.mocap_pos` (`terrain.FLOOR_BODIES`). They used to be static geoms moved through `model.geom_pos`, which
  neither simulator followed:
  - on the GPU every episode stood on the floors as compiled, so rough ground was flat and the tiles were always in place;
  - on the CPU the hands, forearms and thighs went through the bumps.
- **Caps instead of the heightfield.** MuJoCo Warp's heightfield collider still gave contacts the CPU does not have,
  one of them 11.6 mm deep with its normal pointing down.
  - Rough ground (`rough`, `mixed`, `all`) is now sphere caps on the plane, 2-9 mm high, about 10 cm apart. They sit in
    one mocap body that follows the robot by whole 0.6 m periods (`terrain.CAP_*`, `_follow_caps` in both envs).
  - CPU and GPU agree: settled heights 0.00 mm apart, the same contacts, the same 2 of 32 closed-loop terminations.
  - Speed on the GPU: 329k env steps/s, against 157k for the heightfield and 470k on flat ground.
  - The stress tests' `field` and the `home` floor are still heightfields.
- **Older rough results.** Every rough result before this was on the heightfield: on the CPU with those links missing it,
  on the GPU on flat ground. None is comparable with results on the caps.
- **The practice ball.**
  - It is set down at rest between the caps. Dropped onto a cap, it rolled away untouched, since the floors' condim 3
    gives no rolling friction.
  - It collides with the caps, tiles and rugs (contype 3).
  - The active kick on the caps (CPU, 4 + 8 seeds): flat 12/12, rough 10/12, no falls.
- **Suite (22:35): 14 failed, 390 passed, 6 skipped.** These are the 7 failures listed under the limb boxes, plus 7
  stand-push and walk-recovery trials on flat ground. Those 7 take Studio's walk. On the same code they pass 7/7 with
  `walk_lift2m_sym_20261203` and 0/7 with `walk_tiles_dense_sym_20261214`, which falls in 6 of them (RESULTS.md, "The
  full suite").

**Forward somersault (2026-12-14, local experiment).** The local controller and fitted simulator
try a short arm correction and a delayed current limit on slow approaches. This is absent from the
14:41 Pi installation. A hand-resistance stress test lost seven completions overall. The operator
reported yaw bracket damage during the afternoon roll. Keep the experiment separate from unrelated
Pi releases. See the [simulation results and limits](mico-mujoco/runs/roll_feedback_20261214/RESULTS.md).

**Direct All Fours (2026-12-16, Pi phone worker at 13:34 CET).** All Fours uses the Push-ups descent,
then stays steerable until an explicit Stand. Both entries release leftover manual shoulder limits
and retain the 180 ms arm lead below 7.5 V. Physical testing is pending.
See the [simulation and installation record](mico-mujoco/runs/fours_descent_20261216/INSTALL.md).

**Previous All Fours entry (2026-12-14, 14:41 CET).** The phone worker used to bring both arms forward, check
both shoulder and elbow readings, then ease the hips and ankles into the descent. A blocked reach
timed out. This was separate from Push-ups and the return to All Fours after a failed recovery.
See the [installation and simulation record](mico-mujoco/runs/transitions_20261214/entry/INSTALL.md).

**Phone recovery update (2026-12-14, 14:27 CET).** After [accelerometer calibration](mico-mujoco/runs/imu_calibration_20261214/RESULTS.md),
the phone worker received the alternating tuck and assisted settling described below. The arm handoff
now returns to powered All Fours above 66° of forward pitch. The walking lift remains local.
See the [installation record](mico-mujoco/runs/rise_20261214/deploy/INSTALL.md). The operator confirmed
a successful rise after push-ups in the 14:33:20 phone run.

**Foot grip and sideways lean (2026-12-14, earlier simulation).** The three phone logs ending at
11:16:05, 11:16:42 and 11:17:14 show an unusual 7–12° sideways reading at rest. The operator saw real
lean. The nominal geometry and IMU disagree even in a symmetric seat. Verify the supported, level
torso reference before attributing the entire offset to grip or changing calibration. Replaying the
last walk on the two preceding versions gave identical targets. It fell before joystick release.

The local `FootPlacement` raises the swinging foot on a turn, after delayed hip rotation or with
sideways loading at launch. A stuck recovery tries one alternating tuck under the existing current cap.
If the torso stays too low it returns to powered All Fours and waits for a new request. Stand limits
sustained hip roll error only after the assisted tuck. Logs add `swing_lift_rad` and `tuck_assist`.
See [contact tests and remaining failures](mico-mujoco/runs/grip_20261214/RESULTS.md).

**Forward release, end of recovery and forward roll (Pi phone control, 2026-12-14).**
The 10:28:15 phone log ends in a backward fall after a forward release. The 10:29:08 log includes a
hand-assisted recovery after push-ups and a forward roll that stalled before the voltage cutoff on servo 32.
The phone service now runs the changes in the [motion report](mico-mujoco/runs/motion_20261214/RESULTS.md).
Studio and keyboard workers on the Pi retain the preceding voltage-aware version.
See the [installation record](mico-mujoco/runs/motion_20261214/deploy_20261214/INSTALL.md).

- Releasing forward walking at 0.06 m/s or more eases the command through the current stride for 180–420 ms,
  then uses the existing Stand handoff. Stop, disconnection, stale steering and timing holds bypass this ramp.
  The phone server starts its existing neutral hold after 0.9 s of silence in a ready session, ahead of the
  worker's unchanged 1.2 s contact watchdog.
- Once the hands clear the floor, `RecoveryFinish` smooths corrections and adds up to 0.04 rad per ankle
  during the squat. `rise_brake_rad` now records the requested ankle offset on either type of rise.
- `ForwardRoll` allows up to 80 ms for the torso to catch up with the tuck. Insufficient forward rotation
  at the end of the wait or a missed inversion ends the hardware session through its existing fault path.
  The reverse roll is unchanged. The phone installer now installs `controller.py` as `phone_controller.py`
  alongside `phone_robot.py` and `phone_control.py`. The updated `phone_server.py` was restarted while idle.

**Voltage-aware push-ups (installed on the Pi 2026-12-14).** The Pi logs ending at
09:39:21 and 09:40:07 both stopped on sustained low servo voltage about 0.88 s into `fours_up`. On the phone,
in Studio and on the keyboard, `PoseHandoff.descent` gives the arms a 180 ms lead below 7.5 V when entering `pushup_down`.
`RecoveryLimit` sets the estimated current budget from the first 280 ms of recovery and tightens it if the
voltage dips to 6.7 V or below. It releases the cap for the final extension at 25° of forward pitch. Logs
include `recovery_budget_a` (0 outside the cap) and `current` (estimated amps before and after limiting).
The independent voltage stop is unchanged. See [simulation results](mico-mujoco/runs/voltage_recovery_20261214/RESULTS.md)
and the [installation record](mico-mujoco/runs/voltage_recovery_20261214/deploy_20261214/INSTALL.md).

**Walk stops and seated rises (installed on the Pi 2026-12-14).** The phone and Studio share
`robot.walk_release_targets`. The legs follow Stand through the gait rate limit immediately while the arms and neck
blend for 0.30 s. The fitted CPU controller also uses the Pi's 0.4 s height and upright handover for a seated rise.
`robot.RiseBrake` uses backward pitch rate to brake through both ankles near the top of that rise. Starting a
correction requires at least 45 ms to projected vertical. The offset is limited to 0.065 rad and fades to zero
within the first 0.4 s of Stand. Logs record the requested offset before filtering and current limiting in
`rise_brake_rad`. It stays off on the rise from all fours. See `mico-mujoco/runs/balance_software_20261213/RESULTS.md`
for the paired simulations. The phone uses the reviewed runtime as `phone_robot.py`. Studio and the keyboard
use the same two fixes on their earlier `robot.py`. The user confirmed the seated rise worked in the
09:39 session. Both originals and the installation manifest are in
`~/harambot/backups/balance-20261214-88b5bf53/` on the Pi. No policy or calibration files changed.

**Pushes in Stand and the rise hold (2026-12-13, installed on the Pi, not yet run with torque).**
`harambot_runtime/shove.py` reads a shove's strength and bearing from its first three IMU samples in a settled
Stand (`shove_templates.json`: simulated samples, unverified on the robot) and, in phone sessions, walks a single
shove of 0.325 m/s or more off the way it sends the torso (a run of 0.6 s for a hard one from behind); pushes
within 1.5 s of each other are left to StandPose, whose arms brace from 0.6 rad/s there (0.34 before). In every
run, leg target reversals under 2 degrees are not written during the rise from all fours. The numbers and their
simulated results: `mico-mujoco/runs/stress_20261213/RESULTS.md`, section 10; the port is held to the simulator by
`mico-mujoco/tests/test_runtime_shove.py`. On the Pi the phone session's files are `phone_control.py` and
`phone_robot.py` (this folder's `studio_control.py` and `robot.py`); the previous ones are
`*.before-push-walk-20261213`. Each run's log has `pushes` (s, m/s, bearing, command). First powered test: hold
the torso.

**Lower Stand (2026-12-13, in Studio and on the Pi; not yet run with torque).** `StandPose.CROUCH`
(`shove.STAND_CROUCH`, 0.3 rad since the user asked for more than the first 0.15; `TaskConfig.stand_crouch`) adds
17 degrees of knee flexion in Stand, half of it on hip pitch and ankle, faded at 0.01 rad per step and hidden from
the policy like a phone pose. Simulated: centre of mass 5 mm lower (177.6 to 172.8 mm), bus current 0.16 to about
0.19 A; falls from single pushes about the same with and without it in Studio's loop and in the Pi loop; 0.6 rad
was worse (RESULTS.md section 10.8). The Pi's previous files are `*.before-crouch-20261213` (no crouch) and
`shove.py.before-crouch30-20261213` (0.15).

**Rise from sitting (2026-12-13).** `controller.py` hands `standing_up` over to Stand once the robot is upright
and at height for 0.4 s, still or not: in the simulated hardware loop the posture policy, once up, stepped backward
without end (0.27 m, never in Stand; with the handover 0.06 m and 24/24 in Stand). A forward tilt during the rise was
tried and made it worse there (RESULTS.md section 10.7 of `mico-mujoco/runs/stress_20261213`).

**A phone that goes away leaves torque on (2026-12-13, on the Pi; not yet run with torque).** Quitting or
leaving the iOS app, or losing its connection, no longer stops the robot. The app sends no stop, and
`hardware/phone_server.py` keeps the motion session of a robot that is up: it feeds the runtime neutral input every
0.3 s (walking ends, the 1.2 s contact watchdog stays quiet) and hands the session to the next connection (`hello`
has `running`, then the current state). Torque is released only by Stop, the runtime's safety stops, or the
`harambot-phone` service ending (restart, install, crash); a session still starting or stopping when the phone goes
ends as before. There is no time limit on the hold: the low-voltage and temperature stops and the physical cutoff
are what end an unattended one. Tests: `ios/Tests/test_phone_server.py`. The Pi's previous file is
`phone_server.py.before-hold-20261213`. An app built before this change still stops the robot on leaving.

**Policy target smoothing.** Arms, neck and legs are covered across the hardware policies. Dance uses a 30 ms
leg filter, and Chest Beat uses a 60 ms leg filter with a step limit. For balance-sensitive leg and neck paths,
additional damping activates when both the commands and the encoders show repeated fast direction reversals.
During Run, rolls and their handoff to Stand, damping requires six faster reversals with the torso upright and
moving slowly. The stricter window stays active for 1.2 s after the last dynamic step and also governs neck
damping during Walk.
Replaying the 2026-12-04 Dance log cut the left-knee target step from 8.45° to 4.04° at p95.
`mico-mujoco/scripts/eval_hardware_policies.py` compares exported policies in matched 50 Hz trials and scores
the intended movement, falls and settling separately.

On 2026-11-29, all arm and leg IDs, zeros, and signs were confirmed with torque off. The physical right limb uses
leg IDs 10–14 and arm IDs 30–32. The left uses 20–24 and 40–42. The sign is −1 for every measured joint except
servo 31 (right shoulder roll), which is +1. The upright, forward and left poses measured BNO085 chip +Y toward
the robot's left, −Z toward its back and −X up. These measurements are in `hardware/calibration.json` and feed the
exported `robot.json`. The first exports listed 16 active limb entries and supplied fixed model defaults for the
three neck slots. The current bundles include all 19 IDs in `servo.active_ids`. `check` shows their live angles.

**Zeros rewritten 2026-12-01 (two were wrong and were corrected on 2026-12-02: see "Sim-to-real on the robot").** After the robot was taken apart and reassembled, all 19 servo
offsets were rewritten, at the user's request, to the pose the robot had been placed in (`servo_bench.py calibrate`,
torque off; every servo read 2048 afterwards). Against the 2026-11-29 zeros the legs moved 0.2-4.4° (left ankle
13.2°), the neck up to 8.6°, and all four shoulder joints about 180° (the arms had been refitted). Signs were not
re-checked: before any torque, confirm by hand that each elbow bends forward and re-run the sign check. The previous
offsets are in `out_bus_tests/2026-12-01/calibration_before_recalibration_20261201.json` and on the Pi in
`hardware/calibration.before-20261201.json`. `servo_bench.py` reads the installed baud from `out_robot/robot.json`
when using the Pi's `/dev/serial0`.

The controller follows mico.skills with the torso height from the legs, "still" (gyro and servo speeds) for the
planar speed, and no foot contacts. In keyboard mode, **Y** brings a steady, supported Stand to the default pose,
plays the checked right-arm wave at 50 Hz, and returns to Stand. Support the torso through the gesture. Safety stops include
low voltage, high temperature (servo 31's sensor
ignored), joint lag, loop overruns, x or Ctrl-C, and either IMU report aging past 100 ms. IMU checks run before
torque is enabled, during the startup ramp, and in the policy loop. The timeout tracks arrival of both reports
even when the values repeat. The 2026-11-25 re-stamp left getup 14/48, kick 5/8 below their 11-20 scores
(mico-mujoco/runs/restamp_20261125_fa9640f1_provenance).

Ten consecutive overruns up to 24 ms cancel locomotion if Harambot is upright with fresh joint positions. The
runtime stays powered through the normal transition to Stand. It accepts new motion commands after ten
on-time cycles in an upright stand. During the hold, a cycle beyond 24 ms, a gap beyond 40 ms between updates, loss
of balance, or a feedback safety stop still releases torque. The run log marks the cycles spent in this hold.

During policies the runtime can ride through a dip to 5.8 V. It rechecks the affected servo each update and
releases torque if the reading remains below 6.6 V after 80 ms or recovery cannot be confirmed. Below 5.8 V
it stops immediately. The startup check requires at least 6.6 V.

**Bus noise and loop time (2026-11-28, measured on the robot, torque off; nothing run with torque).**
- Servo replies arrive with 1-bits read as 0: 2-25 % of replies, varying by the minute. Two sources found: the
  UART wires lying next to the UBEC on the hub (the user's wiggle test: 100 % clean once moved away), and I2C
  traffic to the IMU (2 % bad replies alone, 70 % while another process read the IMU; a busy CPU core did nothing).
  Every corrupted reply failed its checksum (0 undetected in about 450).
- **Fixed in hardware 2026-12-01: R1, 1 kΩ in series with the RX wire at the adapter end** (`docs/hub_wiring.md`).
  The cause was not picked-up noise: once a servo answered, the adapter's RX output carried 60 ns low spikes at
  3-6 MHz that then ran by themselves; CPU load, the open port and the Pi transmitting did not start them. With R1,
  no corrupt reply in about 160,000 on the bench supply, up to the fully reassembled robot, including with the IMU
  polled at 100 Hz; not yet measured on battery power, and 1 Mbaud not retried. Data, the test tools
  (`baseline.sh`, `stress.sh`, `uartwatch.py`, `pinscope`) and a README: `out_bus_tests/2026-12-01/` (not
  committed; the tools are also in the Pi's `~/bus_tests`). Close Studio's Hardware tab before any bus test: its
  probe takes the serial port.
- `servos.py` reads a servo again after a missing or bad reply (3 tries), keeps its last position for a step if
  still unread, and raises after 5 such steps. The sync read of 19 positions takes 10.4 ms at 250 kbaud with every
  reply clean, plus 1.0 ms per servo read again.
- The 1 Mbaud trial returned 1 clean reply in 950 and was reverted to 250 kbaud at the time.
- `imu.py` reads the BNO085 itself (`RawReports`: header, then the packet, straight from /dev/i2c-1) at 20 ms
  reports: 3.5 ms per step, against 6.7 ms through Adafruit's driver. A background-thread mode exists
  (`threaded=True`) but is off: it only pays once I2C no longer disturbs the servo bus.
- That bench session measured 14-20 ms for the servo and IMU reads together, depending on reply errors.
- Tests without hardware: `hardware/harambot_runtime/test_servos.py`, `test_imu.py`. Bus tools on the Pi:
  `~/bus_tests/wiggle.py` (live error rate), `chk.py` (errors with and without the checksum).

**Torque-off Pi test (2026-11-29).** The 16-servo loop held 50 Hz across 2,500 cycles and again for 1,000
cycles after a guarded startup ramp. Both runs recorded zero overruns and zero reused servo positions. With
either gyro or rotation packets disabled, the loop reached the stop after the corresponding report aged out.
Loss of rotation reports also blocked arming and aborted the startup ramp. The bench intercepted motor and
torque commands and verified torque off before and after each run.

## Sim-to-real on the robot (2026-12-02): first unaided stand and walk

The walk policy (`walk_runstop_flat70_20261120_54a0c8ba`, model fa9640f15a664ae4) could not stand on the robot. Three
causes were found in turn, each enough by itself to make it fall; with all three dealt with it stood through the
user's light pokes (all recovered; eight identified in the log) (`harambot_logs/20261202_225540.npz`) and stepped for 46 s without a fall (`20261202_230609.npz`; forward
command 0.05 m/s or more, the keys are not logged, and the distance covered was not measured). Logs and
scripts: `out_bus_tests/2026-12-02/` (not committed), the Pi's `~/harambot_logs` and `~/bus_tests`. Nothing here was
run on the GPU: the remote training folder was found wiped that day, so the new env options are untested
in `mjx_env.py`.

1. **Two zeros were wrong** (hand-placed on 2026-12-01): right knee 14.0 deg, right ankle 21.5 deg. Found by raising
   both legs with the robot on its back and trimming the right leg by eye against the left (`hardware/sysid_trim.py`).
   Servo 12's offset is now -78 (was +81) and servo 13's -29 (was -274), in the servos and in
   `hardware/calibration.json`; the previous file is `calibration.before-trim-20261202.json` on the Pi. The hips and
   the left leg were judged by eye only. Logs from before 19:32 that day carry the old zeros.
2. **Loose screws in the right foot and leg** (the user tightened them; which ones was not recorded). Pinned-feet
   test (fixed stand pose, feet held flat, chest rocked by hand; `hardware/sysid_balance.py` logs it,
   `mico-mujoco/scripts/sysid_foot_tilt.py` compares the IMU's lean with the lean the encoders account for): 66 % of
   the torso's rocking was unseen by any encoder before, 49 % after, and the right leg's joints then carried the same
   share as the left's. Half is still unseen, in proportion to the lean (elastic, not a click): the clamped TPU sole,
   the printed foot and cheek, or lash the servo's sensor misses. Not separated. The soles are flat (the user, by
   ruler). Check the foot and horn screws before blaming the policy.
3. **The policy does not correct a standing lean.** After a poke the robot rests wherever it is left, over about
   6 deg, and the policy's ankle targets stay within 0.1 deg (-21.7 deg while the torso went from +2 to -4.4 deg);
   pokes add up until it falls. In the simulator a 1-4 N push for 0.1 s does not move the torso at all, because the
   rigid flat foot holds it (`scripts/sysid_poke_sim.py`), so the policy never had to. **Patch:**
   `harambot_runtime/lean_trim.py`, `run --lean-trim [DEG]` (off by default): while standing at zero command a slow
   integrator moves both ankles (0.15 deg/s per degree of lean error, at most 0.5 deg/s, +-3 deg, 0.5 deg dead band)
   until the torso leans DEG forward (default 1.0); held while walking or in a skill. It works through
   `Servos.ankle_bias` (`run --ankle-bias DEG`), which shifts both ankles in targets and readings alike, so the
   policy sees nothing; nothing is written to the servos. With it the torso stayed within -2.3..+4.2 deg through the
   pokes and the trim used -0.8..+2.1 deg. **The real fix is retraining** with give below the ankle, +-1 deg zero
   errors and a reward for holding the torso's angle; not started.

Measured and ruled out as the main cause: the servo response (experiment A, robot on its back, one limb at a time,
`hardware/sysid_supine.py`; fit `scripts/sysid_fit.py`: a D term 0.03 and P gain x1.15 cut the angle error by 25 %),
the actuation delay (12-16 ms) and the runtime's target filter. All three are `TaskConfig` options, off by default
(`servo_kd`, `servo_kp`, `action_delay`, `target_filter`; `tests/test_hardware_loop.py`,
`scripts/eval_hardware_loop.py`), and none changed the policy's behaviour in the simulator. All 16 limb joint
directions agree with the model.

**2026-12-03.** A second walk with the lean trim ran 172 s with forward, turn and sidestep commands and no fall
(`out_bus_tests/2026-12-03/harambot_logs/20261203_113323.npz`; the log now has `command` and `ankle_bias`). Forward
walking was rough (lean to +22 deg, sway -9.4..+16.2 deg), the feet dragged, and the robot drifted to one side while
its heading changed only 7 deg in 33 s: sideways drift, not turning.

- **The sit move browned out the Pi on the bench supply** (7.4 V, 10 A limit, the user): the move draws about stall
  current at many servos, the rail fell, the Pi rebooted (`vcgencmd get_throttled` 0x50000), the runtime died and
  **torque stayed on at all 19 servos** with no log. Release with the Pi's `~/bus_tests/torque_off.py`. Until the
  robot runs from its battery, or the move is slowed or torque-capped, do not run sit or the tricks on the bench
  supply. The runtime's voltage check reads one servo per step, too slow to catch this.
- **Current cap for sit and rise (2026-12-11, on the Pi since then; not yet run with torque).**
  `harambot_runtime/current_limit.py` estimates the bus current from the targets with the simulator's servo model and,
  while sitting down, seated, rising and for 1 s after, pulls every target toward its measured angle by one common
  factor until the estimate fits. `robot.py`: `SIT_CURRENT_LIMIT` 10 A (the bench supply), set point 0.6 of it
  (`CURRENT_SET_POINT`), because the draw passes the set point between 50 Hz steps; `run --sit-current-limit A`
  (0: off); Studio sessions use the default. Every step logs `current` (A asked, A after the cap), in all states.
  Simulated hardware loop (`scripts/eval_hardware_policies.py`, which now reports `bus_current_a`; 4 seeds per
  floor profile; estimates, HLS1910 motor on a stiff rail):
  - without the cap, sit peaks at 23 A and rise at 25 A, and on the robot-like profile sit never reaches "sitting"
    and stays above 10 A for up to 4 s;
  - with it, sit peaks at 8.8 A and rise at 9.4 A. Sit: 4/4 on the nominal profile (0.96 s against 0.76 s); on the
    robot-like profile the head touches the floor 0.6 s after the request, 4/4. Rise: 1/8. **Hold the torso for
    both.** A sit and a rise that fit 10 A unsupported need retraining, not this cap.
  - Costs 0.1 ms per step on the Pi, 1.1 ms on a capped step (the loop runs at 12.8 ms of its 20 ms).
  The Pi's previous files: `harambot_runtime/*.before-current-limit-20261211.py`.
- `run --no-getup` stops the runtime instead of starting the get-up when the robot falls (for tests on a stand).
- A run started in a terminal tab the user typed in cannot be stopped from the session: `ssh harambot@harambot.local
  'pkill -INT -f "[p]ython -m harambot_runtime"'`, then `torque_off.py`.

Not to be repeated:
- A fixed ankle bias from the middle of the tipping range (+3.5 deg) leaned the robot 13 deg forward: the torso leans
  2 to 4 deg per degree of ankle. +0.5 deg stood quietly; the lean trim replaces it.
- `scripts/sysid_rocker.py` models the give as a sole of 325 mm radius. It reproduces the narrow balance range
  (8.0 deg against the robot's 8.7; the flat foot gives 23) and the policy's inaction, but the number comes from a
  log in which the robot was partly hand-steadied, and the give is not in the sole's shape. Treat it as a stand-in.
- With the legs raised, knee positive brings the feet against the chest (stall, supply down to 6.4 V): the simulator
  has no foot-torso contact. Bend the knees negative in such poses.

Open: retraining (above; the remote training environment first); the unseen half of the foot's give; the supply dipping to
6.4-6.5 V at servo 11 under load, which stopped three runs (bench supply limit and leads not checked); right hip
pitch slower than the others (chirp lag 74 ms); the walk sways further to the right (6.5 deg) than to the left
(4 deg); the runtime's log does not record the command keys; the soles' friction is not measured.

**Mass weighed 2026-12-14 (the user): 1.200 kg**, taken to be with the battery and soles and without skates. The
model (fa9640f15a664ae4) is 1205.1 g, 0.4 % over. It draws only the two hip-yaw feed cables, so its other
estimates are probably slightly high by about the rest of the harness (not weighed): the printed parts' infill
(`RHO_PLATE` 0.85 and `RHO_BLOCK` 0.45 of solid PLA), the servos (21 g with horns, 399 g in all) and the battery
(105 g). Weighing one servo and the battery would pin down 42 % of the mass. Where the mass sits, which sets how far
a limb's motion swings the body, is not checked.

On the robot, for hand tests: close Studio's Hardware tab first (its probe holds /dev/serial0); start anything with
torque in a terminal the user can see, with the stop key theirs; with torque off the robot cannot stand, so it is
held before every stop.

## Backpack fit to the printed torso (2026-11-25)

The printed backpack would not go onto the printed shell (the user: upper posts did not enter, lower holes 73 mm
apart on the backpack against 70 mm on the torso; the CAD has 71 mm on both). Only the backpack changed; the shell
is as it was. The upper insert posts are **R2.5** (`BP_TOP_POST_R`, was 3.0) and are trimmed where they crossed the
shell's curved skin just in front of the partition (16 mm3 of overlap in the CAD before): shell material near each
post, shifted `BP_POST_CLEAR` (0.5 mm) in 14 directions, is cut from the post, leaving 0.25 mm to the shell; about
80 % of a 0.8 mm ring round each insert remains. The lower screw holes are **x slots 0.5 mm inward**
(`BP_BOTTOM_SLOT`), so the screws fit at 70 or 71 mm. Verified by a targeted build measurement (no box/shell overlap,
no shank clash at either slot end, shell volume unchanged); no check runner was run. `out_print/step/` is rebuilt.
Same day, the user: the trimmed post would snap at its thin neck. Each upper post now has an **inner web** to
|x| 27.3, z +-2.8 (`BP_TOP_WEB_*`, inside the shell root's inward U slot, clear of the upper slit approach at
|x| <= 26.5) and a **1 mm foot** at the partition, x 27.3 to 34.5, flaring the base below and outside the skin; both
are trimmed by the same 0.5 mm shifted shell. Sections: 17 mm2 along the insert, 19 at the root face, 27 at the
partition (`out_print/backpack_post_sections.png`); no box/shell overlap, 0.25 mm gap.

## Bolt-on ankle cheek (2026-11-23)

The user broke a one-piece foot spreading its cheeks over the ankle servo (upright PLA cheeks bend across their
layers). The **outer cheek, on the idler horn, is now its own part, "Ankle cheek L/R"** (`CHEEK_*` constants,
`MicoRobot.leg`); the inner cheek, its 17 mm boss and the bearing are unchanged. The cheek is cut off the finished
foot at z 10.2 (`CHEEK_SPLIT_Z`) and has a flange, 10 mm inward by 24 mm fore and aft (the user resized it from 8 x 36 the same day), over a pad of the foot's floor. It is
held by its four idler-horn screws and **one TP 2x6 thread-forming screw in the middle (y 0), hidden under the
sole** (the user, same day: one screw, centred; then no boss; then a thinner flange, so no insert). It goes up from the
foot's underside, head in a counterbore 1.4 mm above the sole, through 3 mm of pad into a 1.6 mm pilot in the flat
**4.3 mm flange** (3 mm of thread, tip 0.3 mm short of the pilot's end, 1 mm roof). Earlier versions the same day used
two M2x6 into pad inserts, an M2x10, then an M2x6 into an insert in a boss or in a 5.5 mm flange.
**Assembly:** sole off; slide the foot along the ankle axis onto the bearing on the drive horn (nothing to spread); lower the
cheek beside the idler horn; fit the four horn screws, then the TP 2x6 from below; refit the sole. Per robot: +2 TP 2x6
(the servo-case screw). Print the cheek on its outer face (flat). Cheek 4.17 cm3, foot 15.62 cm3; the cheek counts at plate
density, no longer the foot block's. `export_mujoco.COLLISION_PARTS` adds it to the foot box. Robot 1202.7 g:
`test_model.py`'s pin (1.1937 +- 0.002) fails; about 7 g is this change, the rest was there before; the pin was not
moved.

`analysis/verify_ankle_cheek.py` (35 s with a cached build; `out_ankle_cheek/results.json`) passes on both feet: single
valid solids, no overlap between cheek, foot, servo and shin (the inserts' knurl overlaps its pilot by design), 0.92 mm
from cheek to the servo case over the whole ankle range (at the axis, the idler hub's pocket, as before), the foot
slides 12 mm along the axis with no overlap, a 3 mm driver reaches the screw from below. No design-check runner was invoked. Fit and strength of the flange
need a print.

The eye build hang (`removeSplitter` on the rounded eye) was fixed the same way on main on 2026-11-05 (see
"Screwed-on eyes"); a full uncached build is about **47 s**. If a build seems stuck, dump its Python stack
(`faulthandler.dump_traceback_later`) before assuming it is just slow.

## Closed torso front, oval belly, and the 2026-11-20 retraining (complete)

- **Torso:** the two front shin recesses (shell and pelvis plate) are removed, at the user's request. Hip pitch is
  now ±2.2 rad (was ±2.35): the shin comes within 0.5 mm of the closed shell at 2.24 with the knee straight, and the
  thigh bearing plate at 2.30 with it bent. The foot still reaches the shell inside the limits when the knee is bent
  forward (+2 rad knee at −1.22 hip), as before.
- **Belly:** the cream inlay is a plain 60 x 46 mm oval (`BELLY_HALF_W`, `BELLY_HALF_H`, `BELLY_CENTER_Z` 190;
  z 167..213 before the lift). It leaves 7 mm of fur above the rim and 9.5 mm below the neck opening on the centre
  line. Print STEPs re-exported (60 parts, round trips match).
- **Retraining** for body model **54a0c8ba58782242** (skates 8e94055664c198fb) on two GPUs. All 12 body
  policies accepted. The backward roll got new `REVERSE_WAYPOINTS` and went from 2/8 to 8/8. Arc and fast skating
  actors are new, and normal and braking stay at 11-11. The lineup passes 20/20, 16/16 and 4/4. Stopping from a
  run fell 1 in 24 on rough ground with both the old and the new walk policy. Walk was then retrained (flat ground,
  70% running starts) and `walk_runstop_flat70_20261120_54a0c8ba` (447,119,360) is now the default: 0 falls in 96
  trials, walk 16/16, wave and salute 8/8. Training walk on mixed terrain broke the wave (0/8); don't
  (`mico-mujoco/runs/runstop_20261120_54a0c8ba_provenance/RESULTS.md`).
- **Roll endings (same day).** After the backward roll, the skill controller gave a standing robot to the getup
  policy, which pulled it down. The roll policy keeps twitching past its reference, so a still robot was never
  seen. Now upright and high for 0.4 s, counted from the reference's final pose, hands it to "stand"
  (`mico/skills.py`, `tests/test_roll_handover.py`).
  The forward roll fell back face down in 3 of 128 randomised controller runs. It was retrained:
  `somersault_std25_20261120_54a0c8ba` (568,852,480) now fails 0/128 and keeps the strict evaluation at 8/8
  (`mico-mujoco/runs/somersault_20261120_54a0c8ba_provenance/RESULTS.md`). Getup still can't rise from face down.
  Local suite: 116 passed, 6 skipped, the mass pin failing (1.1987 kg). Details:
  `mico-mujoco/runs/retrain_20261120_54a0c8ba_provenance/RESULTS.md`.

## Snap-in skate wheels, no rail (2026-12-04)

The unibody skate has no removable rail, screws, washers or nuts any more (the user, after rejecting the C-hooks and
a saddle-block version: "a clip on for all sides of the wheel", "simple looking and simple to assemble").
`rollerblades.py`: both sides of the boot carry the same fork walls (`fork_wall`, `fork_cuts`, `snap_bump`); each has
a flat-topped axle slot open below and closed at its outer end, a rigid wall toward the toe and a snap finger toward
the heel (`FINGER_*`, `BUMP_*`). A finger toward the toe fuses into the boot's nose at the front wheel: keep it on
the heel side. The axle is unchanged in size but goes in flat up; two loose `collar`s per wheel replace the support
noses. The skirts end at `SKIRT_BOTTOM` beside the wheels on both sides. Foot clip, heel spring, hubs, treads and
604-Z are unchanged. `analysis/verify_rollerblades.py` passes (seat and end capture, bump, bent-finger clearance,
straight drop of each wheel unit, both feet, five print meshes); pictures from `analysis/render_rollerblade_joint.py`
and `render_rollerblade_preview.py`. Estimates only: finger strain 0.65 %, axle bending 25 MPa at 3 x body weight on
one wheel (11 MPa before). Leftovers removed at the user's request ("nothing unnecessary"): the skirt starts on the
deck's lower edge (`SKIRT_TOP`; it used to start at z -1 and cross the deck's bottom fillet, leaving triangular
notches along the seam, and that fillet is gone), no crossbars between the fork walls, no 0.2 mm step behind the
heel spring. The heel is one wedge (`heel_guard`, `HEEL_HALF_WIDTH`, `HEEL_GUARD_TOP`: root block and raked
guard in one, back flush on the rear face at `HEEL_BASE_Z` = the skirt loft's bottom), replacing the lofted fin,
`heel_support` and the rear skirt strip, whose mismatched faces the user saw as dents; the skirt is cut at
`SKIRT_BOTTOM` all round. Its front stays at y 40.6: the rear tread ends at 39.8. `out_rollerblades/unibody/` and `mico-mujoco/cad/rollerblades/` are re-exported (22
parts, 67.2 g/skate; `part_22.stl` and above are leftovers); the skating scenes were not rebuilt
(`python -m mico.rollerblade`) and no skating policy, reference or training file was touched: the actors in
`mico/rollerblade_policy.py` are unverified on this chassis. `joint-sweep.json`, `slicing.json` and `styling.json`
in the kit folder predate this. No design-check runner was run; nothing is printed yet.

## 604-Z rollerblade rebuild (2026-11-11)

The six 4 × 12 × 4 mm bearings use 12 mm hub pockets, 3.9 × 20.4 mm continuous shafts and keyed support
collars. Each skate is 78.8 g by CAD estimate, down from 102.3 g, with 28.4 mm treads and 32.2 mm sole lift.
The STEP/STL kit is in `out_rollerblades/`. The assembly guide is `docs/rollerblades.md`.

Targeted verification passed 46 valid solids, 930 insertion samples, both foot fits, six STEP round trips
and six watertight print meshes. At 90 leg poses the baseline's 18 blocked contacts remained the complete
set. Studio and MuJoCo exports use skate model `c62c66e73b2261c1`, with 384 new braking starts. The existing
controllers scored 20/20 steering and one-leg trials, 15/16 speed and braking trials, and 3/4 sequences.
The simulation suite reported 116 passed, 6 skipped and the existing bare-mass assertion failure.
The CAD reports and policy evaluations are in `out_rollerblade_604z/`.

## Wave, faster salute and push-ups, and the 2026-11-06 retraining (complete)

**Model.** The exports were rerun on the blended head frame: body model **54f23c267af23580** (1196.9 g; the figure
includes other sessions' uncommitted edits), attached-skate model 9862a89800548f9d. Every policy and reference below
is for it. Campaign folder: `mico-mujoco/runs/retrain_20261106_54f23c26_provenance/` (frozen snapshot, references,
queues, selections, `RESULTS.md`).

**Wave** (`mico/wave.py`, skill state `wave`, Studio key **Y** under Tricks). Scripted like the salute, with no policy:
the walk policy (posture without one) stands while the right arm is blended to a raised pose beside the head (shoulder
pitch 2.8, elbow 0.3 rad) and waved side to side on shoulder roll, -0.75 to -0.25 rad, three times. 0.6 s up,
3 x 0.6 s waves, 0.6 s down: 3.0 s. The hand stays over 20 mm off the head. In simulation (CPU skill controller,
8 randomised seeds, new walk policy) it is back to `stand` after 3.0 s every time, worst tilt 6.8°. Tests:
`tests/test_wave.py`.

**Faster salute and push-ups.**
- Salute: 0.5 s up, 1.0 s hold, 0.3 s throw, 0.55 s down, **2.35 s** (was 3.45 s). 8/8 seeds back to `stand`, worst
  tilt 12.5° (11.8° at the old timing).
- Push-ups: **2.2 s** per repetition (was 3.0; `PERIOD_S` in `scripts/pushup_reference.py`, the pushup task's
  `gait_period`). The entry from all fours is unchanged, so the recovery reference is too. Playback depth 24.2 mm,
  30% of stall torque. The retrained push-up policy passes 8/8.

**References.** All rebuilt in the snapshot and copied to `mico/assets/` (previous files in the campaign's
`references/previous_live_assets/`). The backward roll had stopped landing (-5.63 rad); one warm-started CEM search
found new `REVERSE_WAYPOINTS` (-6.283 rad). The forward roll lands 10/10 randomised. The pose banks and
`run_states.npz` were rebuilt in the snapshot before its sources were hashed. On the GPU: Warp parity 8/8, skating parity
0 of 31 steps off.

**Retraining** on two GPUs (the user's choice), 35% memory each, budgets as on 2026-11-04 (20M added steps,
40M get-up, 8M braking; walk keeps 50% running starts):
- **Body**, previous policy on the new model → selected, all twelve accepted and active in `runs/default_policies.json`:
  get-up 16/48 → 16/48; somersault 6/8 → 8/8; kick 7/8 → 7/8; chest beat 8/8 gesture, still 0/8 on hand-to-chest
  distance; the other eight at full marks before and after (recovery, walk, run, posture, knuckle walk 16/16;
  push-ups, reverse somersault, dance 8/8).
- **Stopping from a run:** 0 falls in 48 trials; still within 1.26 s; one 19.1° tilt at 0.35 m/s.
- **Skating:** normal 193003520 (20/20; turns 0.195 rad/s, the previous actor's 0.27, pass band 0.15-0.5), arc
  259031040 (20/20, one-leg 8/8), fast 218398720 (16/16). **Braking was not replaced:** every new checkpoint passes
  speed/braking 16/16 but at best 3/4 continuous sequences, against 4/4 for `rollerblade_brake_neck_20261104_2faa8a9f`,
  which stays in `mico/rollerblade_policy.py`. Combined review: 20/20, 16/16 at 0.35 m/s, sequences 4/4.
- **Live check:** a fresh Studio on port 8781 loaded the 12 defaults, saluted (2.34 s), waved (2.98 s), skated at
  0.35 m/s and stopped at 0.013 m/s without falling. Restart the Studio on 8769 to pick all this up.
- **Local suite:** 116 passed, 6 skipped, 1 failed: `test_model.py`'s mass pin (1.1969 kg against 1.1937 ± 0.002),
  which was failing before this work and was not changed. Nothing is running remotely.

## Head frame hub blended into the ring and bar (2026-11-06)

The two rectangular stems joining the head frame's horn hub to its "D" are replaced by blended webs: to the top of
the ring by two concave R6 arcs (`HF_WEB_R`; each tangent to the r 10.5 hub and the ring's r 37 inside), and down to
the bar by two concave R9 arcs (`HF_STEM_R`; tangent to the hub and the bar's top), leaving a 10.6 mm waist (the old
stem was 10 mm). The hub, its four horn screws, the ring, the bar and the three shell lugs are unchanged. Frame
6.91 cm3 (was 6.46), one valid solid. Over the roll range (+-0.6 rad) the frame keeps 2.40 mm to the neck parts
(closest: a J52 case screw). `out_print/step/Head_frame.step` and its manifest entry are re-exported (round trip
matches); picture and script in `out_head_frame_web/`. Studio and MuJoCo exports were not rerun; no design-check
runner was invoked.

## Screwed-on eyes (2026-11-05)

This replaces the slide-on eyes below (dovetail, 13° slide, 0.4 mm detent bump): the bump was the only thing
keeping an eye from sliding back up and off in a fall. Now each eye (`MicoRobot.eye_ovals`, `EYE_BOSS_*`, `EYE_PAD_*`)
is screwed on from inside the head, like the ears:
- **Bosses:** two Ø5.6 mm bosses on the eye's back, on its vertical centre line, 9 mm above and 7 mm below its centre.
  Both are parallel to the eye's normal at its centre, so the eye goes straight in.
- **Shell:** each boss passes through a Ø6.1 mm socket (0.25 mm radial clearance) and bears on a Ø10 mm pad,
  2 mm thick, inside the shell. The shell keeps its outer face; the sockets are hidden under the eyes.
- **Hardware:** an RX-M2x4 insert in each boss (5 mm pilot, stopping 0.7 mm out from the eye's back, under the
  1.5 mm colour layer). A DIN 84 M2x6 from inside, head 0.4 mm into the pad, clamps 1.6 mm and engages the full
  4 mm insert. Four screws and four inserts in all: 184 M2x6 and 66 inserts on the robot (`docs/fasteners.md`).
- **Continuous oval rim:** the obsolete nose-clearance cylinder is removed. The current camera insert is flush
  with the head, behind the eyes; the old cylinder left a notch in each lower inner rim.
- **Assembly:** fit both eyes **before** the camera and the Pi, which stand in front of the screws.

**Built, not verified.** `export_parts.py`, `export_mujoco.py` and `mico.model_builder` were rerun (867 parts,
66 inserts; the model is 1196.4 g, a figure that includes other sessions' uncommitted edits). The neck-and-head
section builds in 10 s. The boss fuse skips OpenCascade's face merge, which never finished on the rounded eye
(the fuse alone takes 0.06 s). `analysis/verify_eye_screws.py` (written for this change, not run on the user's
request) checks validity, the straight insertion, engagement, skin under the colours, overlaps, the pads'
clearance to the Pi, camera and carrier, and driver approach. Print STEPs are rebuilt (`out_print/step/`: 68 parts, every round trip matches; each eye 1.94 cm3 with its
bosses, the head shell 94.1 cm3). Tests were not rerun; the `test_model.py` mass pin will need updating.

**Later print-export/oval update (2026-11-05):** each eye is one named, colored multipart STEP (four solids,
black/white); each ear is one multipart STEP (two solids, yellow/cream). `analysis/export_print_steps.py` uses
XCAF assembly definitions for colors, preserves individual solids during seam repair, and reads back both
material and colors. `out_eye_ovals/verify.json` records eight valid single eye solids with no shell or camera-insert
overlap; removing the obsolete cut restores about 5.10 mm³ per black rim without removing material.
Studio and MuJoCo exports/model are rebuilt. Simulation tests: 79 passed, 34 failed, 7 skipped (33 obsolete motion
reference/version failures and the mass pin: 1.196372 kg versus 1.1937 ± 0.002 kg). No design-check runner was used.

## Continuous rollerblade axles and underside caps (2026-11-04)

`rollerblades.py` now uses one **solid 7.9 x 20.4 mm axle per wheel**, with flattened ends in downward-open
fork seats. Two removable 10 mm OD / 8.2 mm ID collars locate the 608zz inner race with 0.2 mm total axial
float. Each identical underside cap has a sliding tongue and one DIN 84 M2x10 screw/washer into a
side-loaded captive M2 nut. Turn the detached skate upside down, fit the wheel/axle/collars, slide the
caps 3 mm toward the toe, then fit the screws. The shaft has no bore or centre seam. Per-pair bought
hardware is unchanged; print six shafts and twelve collars/caps instead of twelve sleeve halves.

The foot fit, heel spring, wheels and 32.2 mm sole lift are unchanged. Mass is **102.3 g/skate**, up from
94.1 g with the yellow boot/split axles. Contact proxies include the lower caps and screw heads.
`out_rollerblades/` contains six individual print STEP/STL types and the updated zip kit. Shafts print
horizontally, solid, with support; caps print mating-face down. The STL writer removes triangles that
collapse at float32 precision; each print mesh is placed on the bed using its actual vertices.

`analysis/verify_rollerblade_axle.py --baseline out_rollerblade_axle/baseline.pkl --robot --exports` passes:
46 valid solids with no overlaps, 879 assembly samples, six nut/screw/driver interfaces, 90 leg poses
with no new blocked clearance (18 previously blocked contacts), protected foot/latch geometry, and all
six STEP material round trips. `analysis/verify_rollerblades.py` passes both feet and wheel clearances.
All six print STLs are closed single bodies with consistent winding and nonzero-area faces; maximum
volume error is 0.166%. Report and section/exploded preview: `out_rollerblade_axle/`. The older
`verify_rollerblade_style.py` describes the preceding split-axle revision.
Physical fit, impact strength, tongue retention and PLA creep remain unvalidated; policies were not
retrained. No design-check runner was invoked; optional geometry/fastener/print checks take about 3–5 min.
Studio and MuJoCo are rebuilt; all **16 skating tests pass**. The full simulation suite reports
**76 passed, 34 failed, 7 skipped**: 33 stale body-motion-reference failures and the existing bare-robot
mass assertion (current body 1191.5 g versus 1182.6 ± 2 g). No thresholds or references were changed.
All 68 current individual print STEPs passed re-import; an earlier export hit an invalid eye in a
concurrent body revision, and the complete print folder was regenerated once that source was valid.

## References re-made, salute, and the 2026-11-04 retraining (complete)

**References.** Every model-stamped reference was rebuilt for body model `2faa8a9f342cdaee` (taller neck, Pi STEP,
one-piece shell), inside the campaign's frozen copy, then copied to `mico-mujoco/mico/assets/`. The previous files are
in `runs/retrain_20261104_2faa8a9f_provenance/references/previous_live_assets/`.
- **Rolls:** both stopped landing with the head 15 mm higher. The backward roll now turns -6.283 rad: one CEM search
  (25 x 48, warm-started) found new `REVERSE_WAYPOINTS`. The forward roll needed a wider search on the nominal robot
  (std 0.5 rad / 0.15 s, 64 x 30), then a robust one (8 robots), and now lands 10/10 randomised.
- **Fall-state bank:** `fallen_states.npz` had been left cached for the old model. It was rebuilt during the GPU
  preflight, and that copy is now in the snapshot.
- **Tests:** the local suite passes in the root environment, 113 passed and 6 skipped. `mico-mujoco`'s own uv
  environment lacks scipy, which two tests need. The GPU preflight passed 8/8 strict Warp parity checks, and
  skating parity had 0 of 31 steps off.

**Salute** (`mico/salute.py`, Studio key **L** under Tricks). It is scripted, with no policy and no training:
- **Control:** the skill controller's `salute` state keeps the walk policy at zero command, or the posture policy
  without one. It blends the right arm's three servo targets towards a solved pose and back: 0.8 s up, 1.5 s hold,
  0.8 s down (`MicoWalkEnv.target_override`, None in training).
- **Pose:** a bent-elbow brow salute is out of reach. The right shoulder is 128 mm below the head's centre and the
  arm, shoulder to hand, about 134 mm long. So the hand goes to the right temple instead (`TEMPLE_OFFSET`), with the
  arm raised forward, nearly straight: pitch 2.80, roll 0.12, elbow 0.22 rad, 7.7 mm off the head.
- **Simulated on the CPU env** (Studio's simulator) with the 2026-11-03 walk policy, four seeds:
  - the arm tracks within 0.002 rad;
  - the hand holds 4.8 mm from the target in the torso's frame and comes no closer than 7.5 mm to the head;
  - the robot stays upright and goes back to `stand` after 3.1 s.
- **Thrown end (same day):** after the hold, the hand sweeps out over 0.35 s, by `THROW_OFFSET` (to the robot's right
  and a little forward), to an arm pose solved like the first: pitch 2.72, roll -0.28, elbow 0.00 rad. It ends 56 mm
  further out and 65 mm off the head, then lowers from there. The whole salute takes 3.45 s; in simulation the robot
  is back to `stand` after 3.46 s.
- **Tests:** `tests/test_salute.py`.

**Retraining.** All 16 policies are being fine-tuned from their active selections on two GPUs, with the
2026-11-03 budgets: 20M added steps each, 40M for get-up, 8M for braking.
- **Folder:** `mico-mujoco/runs/retrain_20261104_2faa8a9f_provenance/` (its `prepare.py`, `manifest.json`, queues A
  and B, and `follow.py`, which mirrors the runs every 20 s).
- **Remote:** `harambot_retrain_20261104_2faa8a9f/mico-mujoco` under `MICO_REMOTE_BASE`.
- **Braking** came after the skating actors were selected (`brake_phase.py`: 384 new glide starts, parity 0 of 22 steps
  off, then 8M steps).
- **Body results**, previous policy on the new model → selected, all twelve accepted and active in
  `runs/default_policies.json`:
  - get-up 18/48 → 18/48;
  - recovery 15/16 → 16/16;
  - walk, run and posture 16/16 → 16/16;
  - knuckle walk 8/16 → 16/16;
  - push-ups and dance 8/8 → 8/8;
  - somersault 0/8 → 7/8;
  - reverse somersault 7/8 → 8/8;
  - kick 7/8 → 7/8;
  - chest beat 8/8 gesture, still 0/8 on hand-to-chest distance.
- **Skating** (strict protocols, each actor's chosen checkpoint, not its final weights):
  - normal 187924480 (20/20);
  - arc 238714880 (20/20, one-leg 8/8);
  - fast 198082560 (16/16);
  - braking 193658880. Its final weights regressed to stopping 8/16, and 197918720 failed one continuous sequence,
    stopping at 0.023 m/s against the 0.02 limit.
- **Combined skating review:** steering/one-leg 20/20, speed/braking 16/16 at the approved 0.35 m/s, and continuous
  sequences 4/4. The actors are active in `mico/rollerblade_policy.py`, with `approval.json` in the fast run.
- **Live check:** a fresh Studio on port 8781 loaded the 12 defaults, saluted (back to standing after 3.08 s), skated at
  0.35 m/s and stopped at 0.013 m/s without falling. Restart the Studio on 8769 to pick all this up.
- **Final local suite:** 113 passed, 6 skipped.
- **Stopping from a run (same evening):** the walk policy had never trained on a start faster than 0.1 m/s, yet it takes
  over a running robot when the run key is released. Stopping from 0.65 m/s tilted it 21° and it fell in 2 of 24 trials.
  - **Fix:** `scripts/run_states.py` recorded 1,440 running states from the run policy (`mico/assets/run_states.npz`).
    Walk now draws a share of its training starts from them, with a stop command of 0 or 0.22 m/s (a `run` start in
    both envs; `train_mjx.py --run-starts`).
  - **Training:** 20M steps with 30% running starts, then 40M with 50%, on one GPU.
  - **Result:** 0 falls in 48 trials. The worst tilt is 10.9° up to 0.5 m/s and 16.0° at 0.65 m/s (mean 14.0°), and the
    robot stands still within 1.5 s. The standard walk trials stay 16/16.
  - **Active:** `walk_runstop2_20261104_2faa8a9f` at step 365854720 is the walk default. Details in
    `runs/run_stop_20261104/RESULTS.md`.
- **Records:** details in `runs/retrain_20261104_2faa8a9f_provenance/RESULTS.md`. The mirror is stopped and nothing is
  running remotely.

## Pi and bonnet carrier prints flat, no supports (2026-11-04)

The carrier (`MicoRobot.front_pi`) now stands entirely on the face that lies on the Pi (board z = `PI_T`); print it
flat on that face. Do not add supports: the part is thin, and pulling supports off could break it.
- **Lower tabs in the carrier's plane:** the two lower tabs used to be tilted (screwed along (0, -0.6, -0.8), on a
  2.5 mm round neck, with a 1.8 mm sliver below the bed plane). They now lie in the carrier's plane like the two upper
  tabs: 3.5 mm thick, r 3.4, `PI_LOW_TAB_OUT` 4 mm outboard of each arm at board y 12 (`PI_LOW_TAB_Y`). Each joins its
  arm's foot by a full-thickness pad 6.8 mm wide.
- **Their screws and inserts:** each takes an M2x6 along the board normal, driven from behind the board. The head
  sits in a 1 mm counterbore, and the screw clamps 2.5 mm of tab and goes 3.5 mm into an RX-M2x4 insert in a new
  shell post. The posts are
  about 11.6 mm (right) and 9.6 mm (left) long and stay clear of the eyes; the old angled posts are gone.
- **Feet to the Pi's lower holes:** these are now 4 mm wide (3 before). They are 2.5 mm thick at the ring
  (`PI_LOW_RING_T`, 1.5 before; an M2x6 through ring, PCB and nut still passes the whole nut). They run the arm's full
  3.5 mm up to 3.2 mm from the hole (`PI_LOW_HEAD_R`).

`analysis/verify_pi_carrier.py` checks the static case only (no motion), with results in `out_pi_carrier/`:
- **Solid and fit:** one valid solid, 2.70 cm3. It overlaps nothing except the four post inserts it holds by design,
  and touches only the Pi, the bonnet and its shell posts.
- **Printing flat:** the only downward faces above the bed are the four 1 mm counterbore ceilings (4.4 mm bridges).
- **Screwdrivers:** all four tab screws have a clear 25 mm straight approach.
- **Inserts:** all four tab inserts sit in the shell.

The two ring screws (Pi 1, 2) are driven on the bench: assemble both boards to the carrier first.

**Pi drawn again (2026-12-16).** The GrabCAD STEP described below cannot be redistributed, so it is replaced by
`Raspberry Pi 3 Model A+ (drawn).step`, written by the repository's `tools/drawn_parts.py` from RP-008330 in the
board's own frame (no turn): 12 solids, with the CSI socket's ribbon slot and the radio module's can. With it,
`analysis/verify_pi_carrier.py` gives the same results as before, and the bonnet, carrier, camera and CSI ribbon
overlap the Pi by 0 mm3. No design-check runner was invoked.

**Makers' models drawn again (2026-12-16).** For open-sourcing, the makers' STEP files that carry no licence to pass
them on are replaced by models drawn by `tools/drawn_parts.py` in the same frames: the servo
(`Feetech HD-1910-C001 (drawn).step`, the same fourteen solids; gear teeth, splines and ribs left out) and, in
`../crab-bot/vendor/drawn/`, the bus adapter, the camera (23 solids for 44) and the ruthex insert. `_servo_make`
splits the drawn servo as before (13 case solids, 4 horn solids, no overlap). After `export_parts.py`,
`export_mujoco.py` and `mico.model_builder`: all 81 printed parts identical to the export before, 1211.5 g (was
1211.4), no body's mass moved by more than 0.01 g or its centre of mass by more than 0.22 mm, every joint's anchor
and axis at 0.00. Body model hash `0065cc501f4f847e` (was `5483c6d1aabb4247` after the Pi, `4ede75fcca1d73c8`
before): policy stamps and `out_robot*` bundles still carry the older hash and were not rebuilt. The seven
references that regenerate were rebuilt the same day (`mico-mujoco/runs/references_20261216_drawn/`); the backward
roll's open-loop playback no longer lands (-5.267 rad), so its 2026-12-14 reference was kept and only restamped (the
user: the model changes do not affect the trained policy). The
paths to makers' files named further down this file are of their time. No design-check runner was invoked.

**Pi from a STEP (same day).** The Pi 3 A+ is now a third-party STEP rather than boxes drawn from RP-008330:
`Raspberry_Pi_3_Model_A_plus.stp`, from GrabCAD, by "Brandon", 2021, 54 solids (`PI3A_STEP`, `MODEL_SOURCES`).
The user supplied it as `raspberry-pi-model-3-a-1.snapshot.1.zip`; its STL was not used. GrabCAD's terms on
redistributing the file are not checked, so confirm before committing it (LFS tracks `*.stp`).
- **Frame:** turned into the board frame by (x, y, z) -> (y, 56 - x, z). The holes and connectors agree with RP-008330.
- **Header:** the 2x20 header's pins are cut at its 2.5 mm base, where the bonnet's socket starts. The microSD card
  is still drawn, 2.5 mm past the left edge.
- **Carrier changes:**
  - Its bar joining the two halves moved from board y 43..46 (through a 2.3 mm module at x 6.5..17, y 36..49 the old
    model lacked) to the board's top edge, y 55.4..58.4 (`PI_BAR_Y`), 0.55 mm past the header, between the two posts.
    Each end grows into its post, which it only grazed before. A web as wide as the post runs from the post's
    axis out to the bar's far side, at the post's full 11 mm height. A gusset along the bar slopes from the post's
    top down to the bar's top over 10 mm (`PI_BAR_GUSSET`); being an upward slope, it still prints flat with no
    supports. The carrier is 3.26 cm3, and the check finds no new overlap or downward face.
  - The left foot runs straight out along y 3.5 with its arm down to it: the diagonal crossed two small parts at
    x 0.3..1.4, y 6.9..12.5.
- **CSI ribbon:** its Pi end moved to the STEP socket's slot (mouth at x 44.85, y 11.6, PI_T + 5.7; slot floor z 3.8).
  Its seated 3 mm touches the socket's contacts by 0.41 mm3, where the old solid box took about 14 mm3.
- **Collisions:** none. The carrier overlaps only its own inserts, and the Pi touches only the parts it is
  fastened or plugged to.
- **Known flaw:** one STEP solid, the CSI socket, reports invalid in the built robot, as one of the Waveshare
  adapter's does; both are valid in their own frames.
Pictures: `analysis/render_pi_carrier.py` (`before_*` / `after_*.png`). `out_front_pi/` (`verify_front_pi.py`,
which includes neck sweeps) is stale for the lower tabs and was not re-run.

## Taller neck mount with cable slits and full-height J51 tabs (2026-11-04)

- **15 mm taller U:** `NECK_RAISE` 3 -> 18 mm moves the whole neck and head up 15 mm (`NECK_PITCH_Z` 243.5,
  `NECK_YAW_Z` 290, `HEAD_Z` 318 before `HIP_YAW_LIFT`; `model_builder.py` keeps copies). The arms are 15 mm
  taller, so motion references, keyframes and trained policies are stale until re-made.
- **Cable slits:** one 10 x 6 mm R1 slit through each arm just above the shoulder-pitch case (`NECK_MOUNT_SLIT_*`,
  z 201..207, y -6..4) for the J30/J40 bus lead into the U and up to J51; the nominal 8 x 4.6 mm plug passes end first.
- **Flush sides:** each J51 tab is as thick as the arm reaches (x 11.5..17, 5.5 mm), so each side is one flat face;
  `case_screws` counterbores the four TP 2x6 heads (Ø5.1) so the screws stay 6 mm. Above the chest wall the mount
  runs back to y 12 (`NECK_MOUNT_BACK_*`) so the back counterbores keep a wall.
- **Taller tabs that never limit neck pitch:** full thickness (x +-11.5..17) the tabs reach 13 mm under the pitch
  axis (`NECK_MOUNT_TAB_TOP`; 11.9 mm tall, 5.5 before); inside the neck bracket's arms (x +-11.5..13.5, where only
  the horn turns, r 8.66) a 2 mm skin runs on to 9.5 mm under the axis (`NECK_MOUNT_SKIN_*`; 15.4 mm tall). Mount
  8.80 cm3, one valid solid, no overlap with the J30/J40/J51 cases, horns or screws.
  - Why it is clear: the bracket's arms (x +-14.5..18) are a r 12 foot and a +-12 mm wide strip above the axis, so
    below the axis they never pass 12 mm down within +-90 deg (1 mm over the tab). The only other neck parts within
    the mount's reach (r 30.4 about the axis) are the yoke plate's corners, 17.5..20.5 mm above the axis, which need
    over 100 deg to come down there. Checked statically on the built parts' meshes, without a sweep.
  - An earlier scalloped tab (to 8 mm under the axis, r 13.5 cutout) was the first stop at +-1.04 rad; with it gone,
    the first stops are the head shell on the torso shell at +1.14 and on the backpack at -1.18
    (`analysis/neck_pitch_limits.py`, run on that earlier shape). `JOINT_LIMITS["neck_pitch"]` stays (-0.7, 0.89).

Targeted scripts: `analysis/verify_neck_mount_raise.py` (slits, plug paths, screw seats, joint sweeps; slow, about
1 min per pose; don't run it unasked) and `analysis/neck_pitch_limits.py` (the first stop each way). Results in
`out_neck_mount_raise/`. No design-check runner was invoked. Parts, MJCF, `model_builder` and `out_print/step/`
are rebuilt (mount STEP 34 x 24 x 47.5 mm, round trip passes). 17 of 18 CAD/model tests pass; the torso subtree
mass pin in `test_model.py` fails (1.1937 kg against 1.1826 +- 0.002, partly from concurrent edits) and was not changed.

## One-piece torso shell with a cream belly inlay (2026-11-04)

This supersedes "Snap-in belly" below. The belly is no longer a separate print: **"Torso shell" is one part of two
solids**, the fur shell and the cream belly (`meta["inlay"] = ("belly", C_CREAM, 1)`, the same mechanism
`visual_parts` already handled), joined at the end of `torso()`. The belly is still the outer `BELLY_T` (1.2 mm) of
the wall inside the oval and the tab down to the rim; the two solids share that face exactly (glued, no overlap),
so the print STEP (`out_print/step/Torso_shell.step`) holds both, one per filament. The three snap clips are gone:
teeth, wall slots, spring arms and root blocks (`BELLY_CLIPS`, `CLIP_*`, `belly_clips()`), so the wall is continuous
behind the belly. The adapter posts, tie eyes and front lug are unchanged. "Belly plate" no longer exists as a part,
and its bond is gone.

Print it **belly face up**, on the flat rear plane at y 44 (the backpack seam). The print is 100.5 mm tall, and
the cream is in the top **15.0 mm** of it (about 75 layers at 0.2 mm), not just a few layers: the dome falls away
under the 60 x 48 mm oval, and the tab reaches down to the rim. In that orientation the adapter posts, tie eyes and
lugs hang from the inside of the wall and need support (not measured).
Measured by `out_belly_one_piece/verify_belly_one_piece.py` (`results.json`): fur 44.53 cm3, cream 3.21 cm3,
both valid, shared face 2725 mm2, fused they are one solid. Shell and belly together lose 1.57 cm3 (49.32 to
47.75) with the clips. The print STEP round-trips both solids (47.735 cm3). `export_parts.py`, `export_mujoco.py`,
`mico.model_builder` and the out_print STEPs were rerun; `test_freecad.py` and `test_studio_adapter.py` pass.
`test_model.py`'s mass pin fails: the model is 1188.7 g against 1182.6 ± 2. This change takes mass off, so the rise
comes from other edits made today. The pin was not moved. `analysis/verify_backpack.py` still lists "Belly plate" in
FIXED; it is historical, like the other belly verifiers.
## Neck-yaw plate slits, idler horn off (2026-11-04)

The neck bracket's 3 mm mounting plate now has a **slit on each side, right under J50**
(`NECK_YAW_PLATE_SLIT_*`). Each slit is 10 mm fore/aft, centred on the bus sockets (y -3.25), with R1 corners.
It runs from |x| 5, where it joins the opening round the idler hub, out to |x| 13.5, which is 1 mm short of the side
arm. Stopping there keeps the arm's R3 top edge. **J50's idler horn is left off** (`servo(..., idler=False)`, as on the
hip-yaw and shoulder-pitch servos), so the r 8.95 opening round the hub is free cable space.

With J50 fitted, a 3 mm bundle drops beside the case through each slit with 0.25 mm to spare. Under the plate it
clears the pitch case by at least 1.48 mm over the whole neck-pitch range. A nominal plug (8 x 4.6 mm, end first)
passes a slit with 1 mm clearance only while J50 is off the plate. So thread the lead before screwing the servo
down. All four J50 case-screw seats keep their material; each slit is 6.5 mm from the nearest one. The side-arm
slits below are kept.

`analysis/verify_neck_yaw_plate_slit.py --baseline out_neck_yaw_plate_slit/baseline.pkl` passes:
- one valid solid, with material only removed;
- 12 screw seats and 19 servo frames;
- the STEP round trip.

The preview and measurements are in `out_neck_yaw_plate_slit/`. The Head yaw bracket and Head frame changed in
another session during this run; the verifier reports them separately. Studio, MuJoCo (1181.5 g, a figure that
includes that session's edits) and all 59 print STEPs are rebuilt, and 13/13 CAD/model tests pass. References and
policies were not regenerated (the idler horn is about 0.4 g). No design-check runner was invoked. The real cable
and plug are unmeasured.

## Neck-yaw connector slits (2026-11-04)

The **Neck bracket** has a **10 x 6 mm, R1** through-slit in each side arm, directly below J50's bus sockets.
`NECK_YAW_CABLE_SLIT_*` controls them. The existing 3 mm mounting plate stays continuous, with another 1.5 mm
of arm above each opening; the pitch-horn and yaw-case screw seats retain their material. Thread the complete
plug sideways through the slit before connecting it to the yaw servo. The nominal 8 x 4.6 mm plug cross-section
includes its latch (`parts/PARTS.md`); the supplied plug and flexing neck harness remain unmeasured.

Focused verifier: `analysis/verify_neck_yaw_slit.py --baseline out_neck_yaw_slit/baseline.pkl`.
The before/after preview, measurements and revised bracket STEP are in `out_neck_yaw_slit/`.
It passes: one valid solid, 0.7 mm minimum nominal plug clearance across both arms and the assembled interior,
all 12 screw seats, all 19 servo frames, 450 other parts and the STEP material round trip. Only material is
removed, so the bracket introduces no new solid-motion collision; estimated mass reduction is 0.44 g.
Studio, MuJoCo and all 59 print STEP exports are rebuilt (robot 1182.5 g). All 13 CAD/model tests pass.
The simulation suite has 77 passed, 33 failed and 7 skipped; all failures concern stale motion references,
as before this slit change. References and policies were not regenerated.
No design-check runner is invoked; the optional full checklist takes about 3–5 min.

## Smaller nose, no screws through the face (2026-11-04)

The black nose surround is smaller: `NOSE_R` 10 x 8 x 8.4 -> **8.6 x 7.2 x 7.6** mm (about 1 mm of black rim is left
round the 12.8 mm housing clearance; lens opening, camera and lens plane unchanged). The two lower camera posts had
M2x6 screws and pilots reaching r 59.9-60.3 against the 60 mm outer face, so they showed through the front. The four
camera screws are now **DIN 84 M2x4** (`din84_hardware.LENGTHS` gains 4; only these use it) and their pilots are cut
0.3 mm past the insert (`shell_posts(screw_len=4, slack=0.3)`): inserts now end at r 58.95 and at least 1 mm of shell
skin remains over them (screws 3.2 mm engaged in the 4 mm insert). Verified by a targeted build measurement only (no check
runner). Studio and MuJoCo exports and `model_builder` are rebuilt (1182.6 g); print STEPs are rebuilt (`out_print/step/`: 59 printed parts, each read back without lost material).
`test_model.py`: 5 of 6 pass; `test_structure` fails on its 1.179 kg pin (model 1.1826), a difference from other
sessions' uncommitted edits, as the nose and screws change the mass by about 1 g. `verify_nose_surround.py`
expects the old outline.

## Press-in eyes and wider neck pitch (2026-11-04)

**Eyes (slide-on, same day; replaces the press-in windows; superseded by the screwed-on eyes, 2026-11-05).** Each eye is a separate print
(`MicoRobot.eye_ovals`, `EYE_*`) in black and white filaments: a black body with the outline, a white oval, a black
pupil and a white catch-light, with the colours in the outer 1.5 mm. In Studio the colour pieces are listed under
their eye. Each eye stands **2.5 mm proud**, follows the head's curve and has a 1 mm rounded front edge. Its curved
back means printing on supports.

On its back is a 35° dovetail tongue, 1.5 mm deep; the shell under each eye has a matching curved groove. The groove
is a solid of revolution about the head's left-right axis, so the eye stays on the sphere while it slides.

To fit an eye: drop its tongue into the groove's plain upper end, slide it 13° down to the closed lower end, and a
0.4 mm bump on its back clicks into a dimple in the shell. To remove it: push it up and lift it off. The shell
keeps its full wall; the grooves and dimples are all hidden under the eyes. The eyes are cut clear of the nose over
the whole slide.

Checked on the CAD: along the slide only the detent bump touches the shell (0.33 mm³, by design), nothing touches
the nose or the other eye, and the eye lifts off cleanly at the top. The fit, the click force and the dovetail
clearance (0.15 mm) still need a test print.

**Neck mount (same day).** The thin 2 mm skin that rose 3.5 mm above each side tab, between the neck-pitch servo's
bus socket and its horn, is removed. The tabs now end flat at 13 mm under the pitch axis.

Since the press-in eyes, the Pi's two lower holes take an M2x6 from the carrier's ring through the PCB into a
nut. Two new lower carrier tabs, 4 mm out beside the arms' feet, go onto shell posts that point down and forward
below the eyes; a driver reaches them past the board. The Pi assembly is now on four shell screws again. The model is **1192.4 g**; `test_model.py`'s pin is 1.1937 ± 0.002.

**Neck pitch.** It's now **−0.96 … 1.065 rad**, 55° back and 61° forward (was −0.7 … 0.89), in `JOINT_LIMITS` and
`model_builder.NECK_PITCH_RANGE`. It was swept on the CAD with the head at 13 yaw × 3 roll poses, keeping at least
0.5 mm to everything on the torso: 1.29 mm forward and 0.71 mm back. In both directions the right ear is next: on
the torso shell at about 62°, on the backpack at −56°. Motion references and policies were made for the old range.
The verifier was not run on this last revision (on the user's request); the exports and simulation tests were.

## Front Pi and camera on shell posts (2026-11-04)

This replaces Codex's front carriers. The roll servo stays at the rear, as Codex moved it. The Pi is mounted as the
rear Pi was before that day, now on the front wall (`MicoRobot.front_pi`, `PI_CORNER`, `PI_TILT`):
- its two lower holes go straight onto shell posts;
- the original small carrier (two 11 mm double-insert posts) holds the upper Pi holes and the bonnet, and its two
  side tabs go onto two more shell posts.

The board leans back 25.5° just in front of the roll servo, its parts side toward the face. The CSI socket is low,
right above the camera. The camera keeps Codex's lens position but is turned socket-up, which keeps the image
landscape (upside down: flip it in software). It is screwed straight onto four shell posts round the nose
(`MicoRobot.nose_camera`). A **40 mm** 15-way FFC runs straight between the two sockets: about 36 mm of route, a
10.4 mm minimum bend and a quarter turn (twist or one 45° fold). Details and assembly: `docs/front_head.md`.

`analysis/verify_front_pi.py` passes with no failures; results are in `out_front_pi/` (with a before/after section
picture):
- Neck clearance over 13 roll × 25 yaw poses: carrier 6.6 mm, Pi 6.4 mm, bonnet 10.3 mm, camera 12.6 mm, ribbon
  19.2 mm.
- Fixings: every new fixing engages 3.1–4 mm.
- Drivers: 25 mm of straight approach to every shell screw. A straight driver reaches the Pi's two post screws
  through the neck opening; the carrier-tab and camera screws need a flexible driver.
- Ribbon: clear of the camera, the Pi and the shell by 1.0, 0.5 and 1.2 mm.

**Head frame (same day): a "D"** in the plane of the roll horn. The upper half of a ring (`HF_RING_R` 39–45 mm
round the head centre) is closed by a straight bar through the head's centre. A hub on the horn meets the ring at
the top and the bar by a short stem. This replaces Codex's plate, crossbar and four angled bosses. Three M2x6 along
the roll axis, heads sunk in the frame's front face, go into inserts in short bosses on the shell's back wall: one
at the top and one at each end of the bar (`HF_LUG_DEG` 90/0/180). The side bosses are 14.6° above the neck
opening. Engagement is 3.8 mm. With the head on the neck, each screw has 25 mm of straight approach; drive it with
a flexible driver through the neck opening. The frame and the head yaw bracket are black PLA, so they show less
through the neck opening.

**Head yaw bracket (same day): a U under the roll servo.** It's one rounded side profile: a base under the case
and an arm up each end face, run across the case's width (x −22…17). A column joins it to the plate on the
neck-yaw horn, flush with the plate's back edge. It screws to the case's bottom corners only: both on the idler face,
and on the drive face only the far one, because the near corner is 11 mm from the roll axis, where a head would meet
the turning horn. The **top of the case stays open**, so its upper bus socket (top face, idler end) takes the
daisy-chain lead from the neck-yaw servo. The base covers the lower socket. The drive arm has an 11.7 mm cutout
round the horn. The head frame's hub is now a 10.5 mm disc centred on the roll axis, so it sweeps nothing as the
head rolls; the rest of the "D" sits one plate further back (`HF_RING_R` 37–42.5). Every corner of the bracket is
rounded. The model is 1181.3 g. Picture: `out_front_pi/head_yaw_bracket.png`.

The model is **1182.9 g**; `test_model.py`'s pin is updated and the test passes 6/6. The simulation suite's other
34 failures are stale motion references and one skating test that needs scipy. The verifier counts the J52 horn
screws' 0.5 mm to their own servo's case as by design. Not done: references, policies, the print STEPs. Not
checked: screwing the frame onto the roll horn before the shell goes on, and the shell then passing over the
frame. `analysis/verify_front_head.py` is superseded. No design-check runner was invoked. The camera's posts are
being reworked by another session (M2x4).

## Yellow boot rollerblades (2026-11-04)

The skates now follow Pierre's yellow boot reference: a rounded full-width toe cap,
scooped collar, hollow sloping sides and black wheels tucked beneath the shoe.
Geometry and colours are in `rollerblades.py`; the cradle matches `C_FUR`.
Foot/sole seats, six axle seats, 608zz wheels, spacing, lift and the 23.7 mm effective
heel spring retain their dimensions. Solid-print mass is **94.1 g/skate** (was 82.8).
Two convex side contact proxies cover the lower shell without closing the wheel
channel; shell/floor contact counts as undesired on CPU and through the GPU's CPU-derived masks.

`analysis/verify_rollerblade_style.py --baseline out_rollerblade_style/baseline.pkl`
passes: 37 valid solids, 36 unchanged wheel/axle parts, protected seats, free spring,
driver and wheel clearances, both feet, 90 leg poses with no newly blocked clearance,
and a cradle STEP round trip. Eighteen contacts occur in poses already blocked by
the preceding skate. Four print STLs are closed, consistently wound single volumes.
Studio and MuJoCo exports and the print kit are rebuilt; the individual cradle STEP
has the STL's print orientation. Reports and before/after picture: `out_rollerblade_style/`.
The simulation suite reports **77 passed, 33 failed, 7 skipped**; all 16 skating tests
pass, and the failures concern stale body motion references. Policies were not
retrained or re-evaluated for the heavier shell/current body. No design-check runner
was invoked; optional geometry/edge/printability/attachment checks take about 3–5 min.
See `docs/rollerblades.md`; earlier wheel/controller results below are historical.

## Close-fitting black camera nose (2026-11-04)

The black nose's front opening is now **7.8 mm**, down from 12.8 (`NOSE_LENS_CLEAR_R = 3.9`). The added black lip
covers the formerly visible PCB and inner rim around the roughly 7 mm lens barrel. The larger **12.8 mm clearance
in the head shell remains behind it** for the complete autofocus housing. The camera position and outer nose
outline retain their design. The lip is part of the existing black print, with no extra hardware.

Focused measurements: `analysis/verify_nose_surround.py --baseline out_nose_tight/baseline.pkl`. The nominal camera
gap is **0.378 mm**; a **±0.5 mm axial design allowance** has no contact (an allowance, not a manufacturer autofocus
travel specification). The lip stays behind the nominal lens plane. Files and before/after preview: `out_nose_tight/`.
Real print/camera fit remains unmeasured; no design-check runner is invoked.

## Neck mount above the shoulder plugs (2026-11-04)

The U-shaped neck mount's arms now start **12 mm higher**, at z 188 before `HIP_YAW_LIFT`
(`NECK_MOUNT_BOTTOM_Z`), leaving **2.6 mm above the shoulder servo socket openings**. The neck position,
3 mm arm thickness, bridge, pitch-servo tabs and all eight case screws are retained. The shorter arms leave
the connector working band open below the mount. Plug allowance is the existing nominal AMP CT envelope
(6.6 x 8 x 4.6 mm); actual supplied plugs and cable bends still require physical validation.

Focused script: `analysis/verify_neck_plug_clearance.py --baseline out_neck_plug_clearance/baseline.pkl`.
It measures retained screw seats, servo frames, plug insertion, cable-exit allowances and the STEP round trip.
The unchanged body frame and battery still obstruct the rear-facing shoulder ports; use the front-facing ports.
Results, before/after preview and the revised print STEP are in `out_neck_plug_clearance/`.
Measurements pass: one valid solid, unchanged 19 servo frames and eight fixing seats, both assembled front
plug paths clear over 12 mm of withdrawal, and no added material (so no newly introduced motion collision).
The STEP round trip passes; estimated mass reduction is 1.69 g. Studio, simulation and `out_print/step/`
exports are rebuilt. All 13 CAD/model tests pass; the full simulation suite has 77 passed, 33 failed and
7 skipped, with all failures due to stale motion references. No design-check runner was invoked.

## Flush backpack edge and half-length floor slots (2026-11-04)

The torso's rear side skin now ends on the backpack partition's **y 44 mm front plane**, removing the two
2.29 mm bulges beside the box. The three backpack floor openings now extend **9.5 mm**, halfway across the
19 mm base from the front partition to the lid seat (`BP_FLOOR_OPEN_FRACTION = 0.5`). The rear half is solid.
Their front-face notches retain the original **8 / 10 / 8 mm widths** and **6 mm height above the inner floor**.
This supersedes the 16 mm floor-slot depth below. The frame cable recesses and fixed feed routes retain their geometry.

Focused measurements and before/after preview: `analysis/verify_backpack_finish.py`, `out_backpack_flush/`.
The script compares the affected seam/floor regions to a saved baseline and reports concurrent head/upper-mount
changes separately. Measurements pass: no rear overhang, unchanged front notches and fixed feeds, eight unchanged
fixing interfaces, 171 sampled joint poses with no new overlap, and both changed STEP round trips. All 60 print
STEP exports are rebuilt and pass material round trips in `out_print/step/`. Studio and simulation exports are
rebuilt. The simulation suite has **77 passed, 33 failed, 7 skipped**; its failure set is
identical to the preceding seam revision and concerns stale motion references. No design-check runner is invoked.

## Closed shell seam beside the backpack (2026-11-04)

The tall side-slit reliefs were cutting two visible notches through the curved torso skin. Those cuts are removed:
the outer shell surface is restored on both sides. The backpack slits now have **stepped upper branches 9 mm
inward** (`backpack_cable_slit`, `BP_SLIT_*`), keeping the openings entirely inside the dome. The lower branches
stay 8 mm wide at x ±27.5..35.5; the upper branches are 8 mm wide at x ±18.5..26.5. A 4 mm-high cross-passage
at z 190..194 joins them; both tops remain at z 205, **5 mm above the battery**. Coordinates are before the lift.
The external backpack outline, fixings, floor slots, frame recesses, cradle and fixed cable routes retain their geometry.

`analysis/verify_backpack_seam.py --baseline out_backpack_seam/baseline.pkl` passes: both former skin gaps closed,
slits inside the inner dome with 10 mm of forward approach, 454 other parts and all servo frames unchanged, ten
fixing interfaces and driver paths, 60 mm shell/backpack lift-off, 171 joint poses and four STEP round trips.
Print files, before/after picture and reports: `out_backpack_seam/`; full print STEPs are rebuilt in `out_print/step/`.
Studio and simulation exports are rebuilt. No design-check runner is invoked.
Simulation suite: 76 passed, 33 failed, 7 skipped; every failure is a stale motion reference. CAD/model tests pass.
This supersedes the earlier rectangular side slits and matching outer-shell reliefs below.

## Recessed hip-yaw cable tracks in the body frame (2026-11-04)

**Connector entry extended:** each shallow plug pocket now starts **8 mm inboard of its socket**, rather than
0.5 mm. Its footprint is **22.1 x 12 mm**, up from 14.6 x 9 mm, with 2 mm beside the nominal plug on each side.
The longer entry joins the existing narrow cable channel without changing either cable route, the cradle or the
backpack. It remains 1.5 mm deep, retaining the 1.5 mm roof and all five full-thickness shell screw seats.
`analysis/verify_frame_connector_entry.py --baseline out_frame_connector_entry/baseline.pkl` passes the connected
entry, plug insertion, rectangular sections, retained roof/seats and frame STEP round trip; 465 other parts and
all 19 servo frames are unchanged. Preview, measurements and current frame STEP: `out_frame_connector_entry/`.
Only frame material is removed and both cable routes are unchanged; the earlier combined motion sample below
was not repeated. Real plug and cable dimensions remain unmeasured. No design-check runner is invoked.
Studio, simulation and all 60 print STEP files are rebuilt; all STEP material round trips pass. Simulation tests:
77 passed, 33 failed, 7 skipped, with the same stale-reference failure set as before this entry extension.

The two fixed hip-yaw feeds now use **half-depth recesses in the pelvis plate's underside**
(`MicoRobot.body_frame_cable_recesses`, `FRAME_CABLE_*`), as requested after clarifying the channel design.
There are no added cradle gutters: the hip-yaw cradle retains its original material. Each **22.1 x 12 mm rectangular
plug pocket** leads into a **3.4 mm-wide, 1.5 mm-deep track**, with flat floors and vertical sides. A continuous
**1.5 mm roof** remains in the 3 mm plate. The tracks turn inside the shell fixings and reach the backpack's outer
floor slots. All five existing shell fixing seats keep their original full thickness within a 3 mm radius.

Two black cable sections are modelled from the hip-yaw socket exits to the backpack interior, with **3 mm bundle
diameter**, **3.5 mm minimum bend radius**, and 0.2 mm track clearance. Nominal plug allowance is **6.6 x 8 x 4.6 mm**
from `parts/PARTS.md`; the supplied plug and wire bundle have not been measured. No new connector CAD is downloaded.
Fit the plugs with the shell removed, lay the feeds into the recessed tracks, and dress their free ends through the
backpack floor slots. Retain and leave service slack in the backpack; unplug the feeds at the hub before shell removal.
The rest of the leg wiring, rotating-joint loops and remaining robot harness are not modelled by this change.

`analysis/verify_frame_cable_recesses.py --baseline out_frame_cable_recesses/baseline.pkl` measures the remaining roof,
unchanged cradle, fixing seats, plug insertion, cable fit, motion regression and STEP round trip. The combined-pose
report records cable contacts in folded poses that already put the same rigid leg link through the original body;
these are reported separately from newly lost clearance. The completed 1,112-pose sample finds **no newly lost
clearance**, with 260 contacts recorded in already blocked poses. Both rectangular cross-sections and the frame
STEP round trip pass. Files and preview: `out_frame_cable_recesses/`.
Studio, simulation and `out_print/step/` exports are rebuilt. The simulation suite reports 76 passed, 33 failed,
7 skipped; the failures are stale motion references. References/policies were not regenerated. The full design
checklist remains opt-in (geometry, fasteners, cables and print checks: about 3–5 min); no runner was invoked.

## Shell-mounted backpack and cable access (2026-11-04)

This supersedes the backpack geometry and assembly below. The body frame's rear plate now stops at **y 43.8**,
following the shell's **y 44** rear window with 0.2 mm clearance. Its four backpack screws and their box bosses are
removed. **Two lower corner M2x6 screws** at x ±35.5, z 168 (before HIP_YAW_LIFT), go forward through the partition
into RX-M2x4 inserts in integral shell lugs. Along with the two existing top screws, the box attaches only to the shell.
The lid retains four screws and the board two; the robot has 179 M2x6 screws and 59 inserts.

The lid vents are centered on the lid (x 0, z 188.85 before the lift). Its four screw centers are now **5 mm inside
the adjacent outer edges** (`BP_LID_FIX_INSET`): x ±35.6, z 159 / 218.7. Matching Ø5.2 posts, insert pilots and
RX-M2x4 inserts move with them, keeping the posts and screw heads inside the R10 outline without corner bumps.
Targeted verification in `out_backpack_smooth_corners/` passes: smooth outer profile, 4 mm insert engagement,
0.6 mm pilot room, driver access, cable clearance, 171 joint poses and four STEP round trips.

The box and lid extend **6 mm below the shell rim**, to z 154, with **R10 lower corners matching the top** (inner R8.4).
Outside size: **81.2 x 69.7 x 20.6 mm** (width, height, depth). Three floor slots (8 / 10 / 8 mm wide, 16 mm deep)
open through the partition's bottom edge, leaving a 3 mm strip behind them. Lay the lower harnesses into these slots
before attaching the box; their plugs do not need to pass through a closed hole.
Both side slits are **8 x 26.4 mm**, z 178.6 to 205: **5 mm above the battery**. Matching reliefs in the curved shell
keep the upper ends open, with 10 mm of clear forward approach. Side-slit plugs are still fitted after threading.
Fit the box to the removed shell with the board/lid off; fit the board, harnesses and lid, then lower the combined
shell/backpack onto the frame. Remove the ordinary shell-to-frame screws before lifting that assembly off.

`analysis/verify_backpack.py --baseline out_backpack_shell/baseline.pkl` passes: four valid single solids; 427 other
parts and all servo frames unchanged; no new overlaps; ten fixing interfaces with 4 mm engagement and 0.6 mm pilot
clearance; driver access; side and floor slots; matching corner profiles; 60 mm lift-off; 171 joint poses; four STEP
round trips. Files, preview and logs: `out_backpack_shell/`. Real cable bends and print tolerances remain unvalidated.
Studio, MuJoCo and `out_print/step/` exports were rebuilt (estimated robot mass **1182.1 g**). The simulation suite
reports **76 passed, 33 failed, 7 skipped**; every failure concerns motion references stamped for the preceding model.
References and policies were not regenerated or retrained. No design-check runner was invoked; the optional full
geometry, edge, printability, fastener, hole, attachment and cable checks take about 3–5 min.

## Snap-in belly (2026-11-03, superseded by the one-piece shell above)

The cream belly is now a separate print that is easy to fit. Before, its 1.2 mm skin had the four adapter posts and
both tie eyes on its back, and all six had to go through zero-clearance holes in the shell at once. Those posts and tie
eyes now belong to the **torso shell**: they stand on the wall behind the belly's pocket, the adapter's four inserts
are in the shell, and the belly carries nothing.
The belly pushes straight in (+y) and snaps onto **three clips** (`BELLY_CLIPS`, `MicoRobot.belly_clips`):
one low in the middle at z 185, rising from the front lug, and two high at x ±11, z 203 (all before HIP_YAW_LIFT).
Each clip has three parts:
- an arrow tooth on the belly's back (shaft 2 mm wide, head 4 mm with 45-degree lead-ins);
- a 4.5 x 3.7 mm slot through the shell wall;
- two 1.2 mm spring arms standing 0.4 mm off the wall's inside, on a root block with a 45-degree underside.

The arms are vertical and flex sideways, so the shell still prints upright with them. Each arm deflects 0.95 mm and
catches the head by 0.9 mm. Pulled outward, the arms bear on the wall.
To release a clip, spread its arms from inside with a 2 mm flat blade, with the shell off the frame.

Estimated bending strain is 0.67 % (centre clip) and 0.87 % (upper clips). The push force is an estimate of about
14 N in all (straight beams, PLA's bending modulus).
No hardware is added. The shell gains 3.8 cm3 and the belly loses 2.2 cm3. The model is 1179.9 g (was 1178.2), inside
`test_model.py`'s ±2 g pin.

Print the belly upright like the shell, on its flat bottom edge. Then the catch faces are vertical, and only the
teeth's 3-4 mm undersides overhang.

Verified by `analysis/verify_belly_clips.py --baseline out_belly_clips/baseline.pkl` (about 5 min; results in
`out_belly_clips/`):
- both solids are valid and apart;
- the four adapter fixings are in the shell posts;
- along the push-in path the teeth meet only the arms (caught at the seat, free 6 mm out), and the skin leaves its
  pocket freely;
- the new material clears every nearby part, including the adapter by 2.5 / 3.8 / 12.8 mm per clip;
- 99 hip, shoulder and neck poses show no overlap;
- the STEP round trips pass.

`export_parts.py`, `export_mujoco.py`, `mico.model_builder` and the out_print STEPs were rerun; `test_model.py` and
`test_freecad.py` pass 13/13. The references and policies were already stale from the backpack (below); nothing was
retrained.
The fit of the printed clips (snap force, arm fatigue, slot tolerance) still has to be tried on a real print.
`analysis/verify_waveshare_belly.py` is historical: it expects the posts on the belly.

## Backpack for the power board (2026-11-03)

**Later the same day:** the box is taller (52.7 mm) and wider (81.2 mm). It has 11 mm of cable room above the board,
a 6.5 mm channel under it, and 7 mm of exit room past each servo plug. It has three slits: two 8 x 16.4 mm side
slits and a 32 x 6 mm bottom slit. Two top screws go through the partition into shell bosses, so 10 fixings hold it.
The shell's 91 vents are removed. The robot is 1185.0 g. See `docs/backpack.md`, "Update"; the numbers below are
the first version's.

**Then the bottom was extended (same day):** the box now runs down to the shell's rim (z 160, 63.7 mm tall in all), the
pelvis plate cut out of it, with 10 mm round top corners and square bottom ones. The shell's window is open through the
rim, so the shell lifts off past the box (checked over 60 mm). The rear shell lug and the two floor screws/blocks are gone:
four M2x6 go up through the pelvis plate into inserts in bosses on the partition (3 mm engagement, as the shell lugs'),
and the two top screws tie the shell's back to the box. Slits are now two sides plus a 9 x 6 mm bottom one. Re-exported
(1183.9 g), every reference rebuilt (forward roll still lands with the re-searched waypoints), suite 110 passed, 6 skipped;
`analysis/verify_backpack.py` passes (12 fixings, shell lift-off, flush rim). Policies still not retrained or evaluated.
`logs: mico-mujoco/runs/references_20261103_backpack/pass3/`.

The power perf board now lives in a **black backpack**: a printed box in a window of the torso's back, closed by a
vented lid, with a **1.2 mm partition** toward the body frame and six harness slits (`docs/backpack.md`, `MicoRobot.backpack`,
`BP_*` constants). The board hangs on two partition posts at the user's two Ø2.5 mm holes (the four shell posts are gone);
the box, 76.2 x 37.7 x 20.6 mm, adds 16.5 g printed and four M2x6/insert pairs (179 / 59 in all). The back now reaches
y = 64.6. `analysis/verify_backpack.py` passes (fit, eight fixings, plugs, slits, 171 joint poses, STEP round trips).
`export_parts.py`, `export_mujoco.py` and `mico.model_builder` were run (robot 1178.2 g, was 1166.9; `test_model.py`'s
mass pin is now 1.178 kg). The body hash changed, so the reference motions were rebuilt (logs and `run*.sh` in
`mico-mujoco/runs/references_20261103_backpack/`): get-up, push-up, dance, kick, chest beat, recovery (347 frames) and
reverse somersault (-6.283 rad) rebuilt unchanged; the forward roll no longer landed, so its waypoints were re-searched
(CEM from the old ones, converged in 7 iterations, 20/20 unseen randomised robots land; `WAYPOINTS` in
`scripts/somersault_reference.py` replaced, 10/10 on its own check). The suite is **110 passed, 6 skipped** (two tests
need scipy: run them with the root `.venv`, as the reference scripts). **The policies were not retrained or re-evaluated**
on the new model; they were trained on 22fb42d2e3cec2c4 and the backpack adds 11.3 g. `analysis/verify_hub_board.py` is stale (it expects the four shell mounts).

## Rollerblades on 608zz bearings (2026-11-03)

Each skate wheel now runs on one bought 608zz (8 x 22 x 7 mm; six per pair), replacing the printed plain-bearing
sleeves. Wheels are 28.4 mm across at y = -34.4 / -4.4 / 25.6 mm, the axle 18 mm below the sole, so **sole lift is
32.2 mm** (was 25) and a skate weighs **82.8 g** (was 42.7). Geometry: `rollerblades.py` and
`mico-mujoco/mico/rollerblade_spec.py`, which the simulation reads; details and open points in `docs/rollerblades.md`.
Rebuilt and verified without the design checks: `analysis/verify_rollerblades.py`, the skating world
(`write_worlds`), `export_parts.py` and the simulation suite (110 passed, 6 skipped). The robot's body hash is unchanged;
the skate model changed (hash **e080d36c9bb27c24**), so the four skating actors were retrained and activated
(`runs/rollerblade_*_wheels608_20261103_e080d36c`): steering/one-leg 20/20, speed/braking 16/16, sequences 4/4 in simulation;
see `mico-mujoco/runs/retrain_20261103_wheels608_provenance/RESULTS.md`. Hashes in the sections below are older.

## Screwed ears (2026-11-03)

The ears are no longer glued. Each takes two DIN 84 M2x6 screws from inside the head, square to the shell, into
RX-M2x4 inserts in its seat (10 mm above and below the ear's centre, 1.5 mm forward of it to clear the left ear's
microphone pocket). Engagement 3.4 of 4 mm, tip 1.6 mm above the pilot floor, at least 1 mm of ear round every
pilot, no overlaps; the heads are reached through the neck opening with a flexible driver. Hardware is now 175
M2x6 and 55 inserts. Print STEPs in `out_print/step/` are rebuilt. The MuJoCo model was re-exported (1166.9 g, body
hash **22fb42d2e3cec2c4**, skate hash **d256f55b9bb51bdd**), every reference rebuilt (backward-roll waypoints
re-searched) and all 16 policies retrained and activated: see
`mico-mujoco/runs/retrain_20261103_22fb42d2_provenance/RESULTS.md`. Forward and backward rolls now pass 8/8; get-up
16/48, kick 7/8 and chest-beat contact distance 0/8 remain. Local suite: 110 passed, 6 skipped. The hashes in the
section below are the previous model's.

## Current-model policy retraining (2026-10-29, complete)

The current body model hash is **53012158baed9c33**; the attached-skate model is **9b8fa585164673f5**.
Forward and reverse roll waypoints were re-searched for the changed torso and neck; both references now carry
the current hash. The forward motion landed in 10/10 randomized trials. The local simulation suite now has
**110 passed, 6 skipped**, resolving the historical twelve roll-reference failures reported below.

The campaign covers all twelve body skills and four skating actors. Provenance, frozen sources, dependency
overrides, queue state and evaluations live in `mico-mujoco/runs/retrain_20261029_53012158_provenance/`.
Its isolated GPU runtime backports upstream MuJoCo Warp incident-face mesh contacts, classic box contacts and
explicit pair-margin broad-phase bounds from commit `c9010038161ba173e415466e381c9b7a4b04074d`.
The installed older runtime missed a positive-clearance thigh/forearm guard contact. All eight existing strict
Warp checks and the attached-skate comparison pass with the isolated fix; do not relax their thresholds.
All sixteen policies were retrained, selected and activated: 20M added steps each, 40M for get-up and 8M for
braking, rounded to PPO batches. All twelve body defaults now use the current campaign. Skating uses the four
new actors in `mico/rollerblade_policy.py`; its fast actor is the selected 10M checkpoint, whose later weights
regressed. The combined controller passes 20/20 steering/one-leg trials, 16/16 speed/braking trials and 4/4
continuous 68-second sequences. Its 384 braking starts were physically simulated on the current model.

Walking, running, posture, knuckle walking and recovery pass 16/16 CPU trials each; push-ups, dancing and
backward rolling pass 8/8 each. Remaining failures: get-up 18/48, forward rolling 4/8, kicking 7/8. Chest beating
passes 8/8 alternating-gesture trials but 0/8 strict hand-to-chest distance trials. Thresholds were retained.
The final local suite has 110 passed, 6 skipped. Studio was reloaded and its actual live session loaded all
new body defaults and accelerated/stopped the new skating controller without falling. Old runs and final
weights are preserved. See `mico-mujoco/runs/retrain_20261029_53012158_provenance/RESULTS.md` and the checked
export bundle under `out_policy_retrain_20261029_53012158/`. The GPU jobs and local mirror have finished.

## Hub diagram and 52 x 32 mm board (2026-10-29, current)

The Electronics tab now uses the same planner-driven 3D diagram as **crab-hd1910-hang**, the user's source of
truth. `analysis/hub_diagram.py` derives `docs/hub_layout.perfboard.json` and `docs/hub_assembly.json` from the
crab's corresponding files, recording their hashes. Regenerate after a source plan change. The old hand-drawn
Harambot view is superseded. `electronics.json` points at the derived files, which the server reads fresh.

Harambot has **five TE 292253-3 connectors / 19 servos**: left/right legs 5 each, left/right arms 3 each, neck 3.
The source's two positive rails, two data rails, common ground, insulated jumpers, off-board power splices,
Hobbywing UBEC and bonnet connections are retained. The adapter has **D/V to the hub and TX/RX/GND to the bonnet**
(five conductors); its ground returns through UART as in the crab plan. This supersedes the former D/V/G lead.
Its physical belly mount and the chest IMU retain their positions. The IMU stays external, with four wires to
bonnet header J4: VIN at 3.3 V, GND, SDA, SCL, using four underside links to the bonnet's native copper. Nothing
is soldered to the Pi's header pins. The 3D electronics view now places C1 lying on the hub, + through J16
and striped negative through J14, directly on the positive and ground rails. Its Ø8 mm can sits 1.2 mm above insulated jumpers;
the resulting 9.2 mm height exceeds the shell's 6 mm allowance. Installed clearance, final leads and the
capacitor's retention still need assembly validation; the robot CAD keeps its existing component allowance.
The five servo headers use the third grid slots from their edges (columns 3 / 25), two left and three right;
their housings overhang
outward. Capacitor leads extend 3 mm past the solder face, with an underside `C1 · + J16 · − J14` label.
These are untrimmed identification tails; trim real leads at the solder joint after soldering.
The five bare rails occupy columns 10/12/14/16/18 at 4 mm pitch. Insulated jumper landings are staggered;
the neck positive jumper detours around the right measured drill. UBEC input leads use B14 (GND) / B16 (+).
The capacitor and UBEC ground bridges are removed. The focused diagram verifier measures rail, wire and drill
separation as well as circuits; real solder blobs, restraint and installed fit still need assembly inspection.

The electronics view shows the user's **two Ø2.5 mm drilled holes**, 15–16 mm from the top and nearest side;
15.5 mm is the nominal inset in the view. They replace the four old corner holes in the diagram. The neck
connector is the middle right port, at H25/I25/J25; its ground jumper detours above the capacitor leads, and
the cross-board data jumper is on row H. The measured drills and new components are not yet integrated into
the robot CAD. See `docs/hub_wiring.md` for the current pad assignments and measured hole coordinates.

The CAD retains the **52 x 32 x 1.6 mm perfboard**, 4 mm taller than the preceding design. Its lower edge and
y=45.5 solder face remain fixed. Four 2.2 mm holes, 3 mm from the edges, retain the **46 x 26 mm** pattern;
the two upper M2/RX-M2x4 posts move up 4 mm. Header/plug footprints are inset to clear the four fixing posts.
The 91-hole ventilation panel also moves up 4 mm to z=201 before HIP_YAW_LIFT, retaining clearance to the
upper posts. The compact 118 mm torso depth and 9.2 mm cradle-to-PCB gap remain. Hardware quantities are unchanged.

The bonnet reserves J5 (mics) and J6 (amp) for an optional audio and camera upgrade, drawn at 50% in the diagram;
pin assignments and what is missing from the CAD are in `docs/hub_wiring.md`. Build with J1–J4 only for now.

Focused circuit script: `.venv/bin/python analysis/verify_hub_diagram.py` (repository Python is also sufficient).
`analysis/verify_hub_board.py` compares diagram drills to the shell mounts and will fail until the measured
two-hole board is integrated into CAD; do not treat the preceding four-mount fit result as current diagram fit.
Outputs and new combined shell/belly STEP are in `out_hub_diagram/`. The frame and cradle from the compact-back
revision can be reused. Earlier board heights, fixing grids and wiring descriptions below are historical.

Before the measured two-hole update, verification passed: five common D/V/G chains and the bonnet/IMU circuits, eight fixing interfaces, twelve
driver approaches, ten nominal header/plug envelopes and 99 joint poses. The closest connector/plug envelope
clears the shell/posts by 1.4 mm. All 91 vents remain open. STEP round trips and the combined two-colour STEP
comparison passed. Studio's 27 tests and the frontend typecheck/build pass; both robot diagrams, side changes,
M2 mounting details and the new IMU net filters were exercised in the browser without errors. The rebuilt
simulation has 98 passed, 12 failed, 6 skipped: the failure set is unchanged and limited to the pre-existing
roll-reference problem. Estimated robot mass is 1.1654 kg. See `out_hub_diagram/validation.json`; no design runner
was invoked.

## Compact rear torso (2026-10-29)

The rear half is **15 mm shallower**, with a 51.5 mm rear half-depth and the existing 66.5 mm front
half-depth. Both curves meet tangentially on the original y=10 plane, with common x/z semi-axes 57.5/50 mm.
The envelope before openings is now **115 x 118 x 100 mm**: front y=-56.5, rear y=61.5. The front belly,
adapter, IMU, battery, neck opening and all servo frames/ranges retain the preceding revision's positions.
Only the rear curve, matching pelvis rim and rear powerboard posts change; all shell fixing locations remain.

The powerboard moves **13.5 mm forward, from y=59 to y=45.5**, into the space freed by the adapter.
It clears the cradle's rear face by **9.2 mm**, leaving **7.2 mm after a 2 mm solder allowance**. Its existing
40 x 14 x 6 mm component region retains 0.5 mm to the shell. The 91 rear vents and existing hardware are retained.
IMU-first assembly and the adapter's four direct belly fixings remain as described below. Actual soldered
leads and the flexing neck route still require physical assembly validation.

The simulator uses a convex mesh of the two tangent half-ellipsoids for torso contacts; the front profile is
preserved. Collision mesh vertices/faces enter the reference cache hash. Chest motion targets use the compiled
geometry's bounding box so MuJoCo's mesh recentering does not move the target. Exact masses/inertias and visual
meshes continue to come from CAD.

Focused measurements: `.venv/bin/python analysis/verify_rear_compact.py`. Results and new print files are in
`out_rear_compact/`; use its body-frame and combined shell/belly STEP files. The cradle is unchanged from the
belly-mounted adapter revision. Earlier depth and powerboard coordinates below are historical.

Focused measurements passed: eight board fixing interfaces, eight driver approaches, the 60 mm adapter
installation sweep, and 99 shoulder/neck/hip poses with no overlap against the revised shell, belly, adapter
and rear powerboard allowances. Individual STEP round trips passed. The 13 CAD/model tests passed; estimated
robot mass is 1.1655 kg. The full simulation suite has **98 passed, 12 failed and 6 skipped**. The same 12 tests
fail as before this reduction because the forward/backward roll generators do not land and their old references
are stale. Failed roll candidates were not activated; the other six references regenerated. See
`out_rear_compact/pytest.log` and `reference_regeneration.json`. No design-check runner was invoked.

## Belly-mounted Waveshare and restored neck opening (2026-10-29)

The user requested the original smaller torso neck opening and a Waveshare adapter mounted directly to
its removable front belly. The neck opening returns to **y=-26**; forward neck pitch is now **0.89 rad
(51 degrees)**, retaining at least 0.5 mm nominal head/rim clearance from the earlier focused measurement.
Backward pitch stays -0.7 rad. The original y=10 torso axis and 115 x 133 x 100 mm outer profile are retained.

The adapter mounts **landscape inside the belly**, components inward (+Y), with its PCB underside at y=-35
and its bottom at z=171 before HIP_YAW_LIFT. Four DIN 84 M2x6 screws and RX-M2x4 inserts now enter integral
belly posts. The posts extend through the structural wall into the cream skin, without piercing its outside;
the shell and belly colour solids remain separate and print together. The cream oval's centre moves from
z=184 to z=187 so all four post roots lie within it. The old cradle mounts, upper panel and tie slots are removed.
Two side tie eyes have 1.8 x 5 mm transverse tunnels, entirely inside the body. The adapter's 9 g mass remains
an estimate; the rear powerboard stays at y=59.

Install the harder-to-reach IMU and its upper QT lead on the frame first, with the torso shell removed. Fit
the adapter, its four screws and low-profile UART/D/V/G pigtails to the removed belly/shell. Route UART up
its front/side toward the neck, and D/V/G around the side to the hub; secure both in the side eyes. Keep
service slack for shell removal. Close the torso before installing the head/arm assemblies. The adapter is
absent from the IMU's screwdriver path during assembly. Its DC jack and screw terminal remain unused.
Exact pigtails, solder protrusions and the flexing neck route still require physical assembly validation.

Focused measurements: `.venv/bin/python analysis/verify_waveshare_belly.py`.
The baseline, revised print files, images and results are under `out_waveshare_belly/`.
The direct-solid measurements passed: four adapter fixing interfaces, four adapter and four IMU driver
approaches, a 60 mm installation sweep of the mounted adapter, and 99 neck/shoulder/hip poses with no overlaps
against the current shell/belly and adapter assembly. The restored rim clears the head by 0.57 mm at 0.89 rad;
the adapter's box has at least 25.37 mm separation from the IMU, 1.43 mm from the curved inner wall, and 1.20 mm
above the front shell lug. Individual STEP round trips passed. The frame, IMU, powerboard and all 19 servo
frames are unchanged.

The CAD/model parity tests passed. The full simulation suite has **97 passed, 12 failed and 6 skipped**
(`out_waveshare_belly/pytest.log`): all failures depend on unavailable forward/backward roll references.
Both roll generators fail to land on this layout; failed candidates were not activated, and old references
are rejected as stale. The other six model-stamped references regenerated successfully. The roll motions need
retuning.
The following torso/cradle entries describe preceding revisions and are superseded by this arrangement.

## Torso re-centred on the original body axis (2026-10-29)

The user selected the original **y=10 mm body axis** for front/rear symmetry. The torso now has semi-axes
**57.5 x 66.5 x 50 mm**, giving a **115 x 133 x 100 mm** outer envelope before openings, with equal 66.5 mm
front and rear half-depths. Its extremes are y=-56.5 and y=76.5. This supersedes the y=15, 123 mm-deep revision
below. Compared with the earlier 119 mm-deep cradle revision, the front grows 12 mm and the rear 2 mm.

The Waveshare remains on the hip-yaw cradle, and the powerboard stays at y=59: its PCB remains **7.1 mm** behind
the tallest modelled Waveshare component (5.1 mm after a 2 mm solder allowance). The IMU, battery, Pi, all servo
frames, joint ranges and hardware are unchanged. The pelvis rim and front shell lug follow the larger profile.
The neck opening extends forward to y=-52.5 for full neck pitch. Two round-topped, 18 mm-wide front recesses
in the shell and pelvis plate clear the shins and knee bearings at full hip flexion; they stop at y=-20, ahead of
the shoulder cups.

Focused measurements and print files use `out_belly_recentered/`:
`.venv/bin/python analysis/verify_waveshare_cradle.py --baseline out_belly_recentered/baseline.pkl --output out_belly_recentered --min-gap 7.09 --symmetric --symmetry-plane-y 10 --front-growth 10 --rear-growth 0 --neck-clearance .5 --motion`.
The baseline is the preceding y=15 revision. Exact pigtails, wire bends and solder protrusions still need physical
assembly validation. The full design-check runners remain opt-in.
The static fit, eight fixing interfaces, 81 joint poses (230 exact overlap queries) and four individual STEP
round trips passed, with no new overlaps. At full flexion the head clears the shell/belly by at least 0.83 mm,
and the shin/knee assembly by at least 1.17 mm. All eight model-stamped references were regenerated; the full
simulation suite passed **109 tests, with 6 skipped** (`out_belly_recentered/pytest.log`). The new body-frame and
combined shell/belly print files supersede the preceding package; the cradle can be reused.

## Previous equal front/rear growth, superseded (2026-10-29)

The outer torso profile grows **2 mm equally at the front and rear**, retaining the current **y=15 mm torso
centre**. Both halves extend 61.5 mm from it (semi-axes 57.5 x 61.5 x 50 mm), giving a **115 x 123 x 100 mm**
envelope before openings. The pelvis rim and shell lugs follow the enlarged profile while retaining the existing
fixing positions.
Two small rounded scallops in the lower-front rim keep at least 0.5 mm clearance to the shins at the existing
hip-pitch limits; the shared front/rear ellipsoid proportions are retained.

The powerboard front face moves **2 mm rearward, from y=57 to y=59**, so the gap behind the Waveshare's tallest
modelled component grows **from 5.1 to 7.1 mm**. With a 2 mm allowance for perfboard solder, 5.1 mm remains.
The Waveshare, IMU, battery and all servo/joint frames stay in place. The existing cradle and all hardware are
reused. The outer profile and collision envelope share the CAD parameters.

Focused measurements and revised print files use `out_belly_symmetric/`:
`.venv/bin/python analysis/verify_waveshare_cradle.py --baseline out_belly_symmetric/baseline.pkl --output out_belly_symmetric --min-gap 7.09 --symmetric --symmetry-plane-y 15 --growth-per-half 2 --motion`.
The static fit, eight fixing interfaces, 81 joint poses (235 overlap queries) and individual STEP round trips
passed with no new overlaps. Both shins clear the finished rim by 0.60 mm at full hip flexion. All eight
model-stamped references were regenerated; the simulation suite passed **109 tests, with 6 skipped**. Its final
forward-roll pose assertion now checks height, joints and upright tilt independently of the landing heading,
matching the reference generator's existing heading-free rise. See `out_belly_symmetric/pytest.log`.
The body frame and combined shell/belly STEP files supersede those in the earlier cradle package. Exact pigtails,
wire bends and solder protrusions still need physical validation; use the specified low-profile leads.

## Waveshare on the cradle and deeper belly (2026-10-29)

The **Waveshare Bus Servo Adapter (A)** now mounts upright against the rear face of the hip-yaw cradle's
battery wall, with its 42 mm dimension vertical and components facing rearward. Four 3 mm-high, 6 mm-diameter
bosses use four additional DIN 84 M2x6 screws and RX-M2x4 inserts; 5 mm blind pilots leave 1 mm behind them.
The upper cradle wall has a 35 mm-wide mounting panel, while the existing 30 mm-wide pelvis slot stays fixed.
The board is lifted clear of the rear shell lug beneath its DC jack. Its longest modelled solder pins have
1 mm clearance to the cradle. Two 5 x 1.8 mm tie slots above the board and battery retain the two wire bundles.

The rounded torso is **115 x 119 x 100 mm** before its openings (semi-axes 57.5 x 59.5 x 50, centre y=15).
Compared with the previous torso, the belly grows 3 mm forward and the back 13 mm rearward. The pelvis plate
follows the larger rim. The power perfboard's front face moves rearward by 11.5 mm to **y=57.0**, making a
5.1 mm gap behind the Waveshare's tallest modelled component, or 3.1 mm after allocating 2 mm for perfboard
solder protrusions. The powerboard still has its central 40 x 14 x 6 mm component region and 91 rear vents.
The IMU, battery, Pi, servos and joint frames retain their positions.
The shoulder openings are re-aimed at the unchanged servo shafts from the deeper torso's centre; joint limits
are retained.

Reuse the existing maker STEP from `../crab-bot/vendor/waveshare/bus-servo-adapter-a/extracted/`.
The board's **9 g mass is an estimate** pending weighing. Use low-profile soldered UART (TX/RX/GND) and
servo-bus (D/V/GND) pigtails, directed upward/outward and tied to the upper slots. The hub supplies V for the
adapter's own circuitry; servo current does not flow through the adapter. Its DC jack and screw terminal stay
unused. USB and mode-jumper service is with the shell removed. Attach and secure both pigtails before closing
the shell; exact leads, insulation, solder protrusions and the flexing neck route still need physical validation.

The simulator takes the torso collision envelope from the CAD export so the enlarged belly affects contacts
as well as appearance. Focused measurements (not the design-check runners):
`.venv/bin/python analysis/verify_waveshare_cradle.py --baseline out_waveshare_cradle/baseline.pkl --motion`.
Updated STEP files for the body frame, cradle and shell/belly are in `out_waveshare_cradle/step/`;
`Torso_shell_with_belly.step` keeps the cream inlay aligned with the yellow shell for the slicer.
These supersede the corresponding older print files. The installed hardware totals are now 171 DIN 84 M2x6
screws (120 horn, 51 other), 68 TP 2x6 screws and 51 RX-M2x4 inserts.
Focused measurements passed: eight fixing interfaces, 81 shoulder/neck/hip joint poses with no new overlap,
and four STEP export/import geometry comparisons. The full simulation suite passed **109 tests, with 6 skipped**
(`out_waveshare_cradle/pytest.log`). All eight model-stamped motion references were regenerated. Results and the
print package are under `out_waveshare_cradle/`; the full design-check runners were not invoked.

## IMU on the front chest plate (2026-10-29)

The BNO085 now mounts to the **front face of the body frame's vertical chest plate**, between the shoulder-pitch
servos, with its components toward the belly. The board is turned 90 degrees in its plane: 22.86 mm across and
25.4 mm tall, leaving 2.57 mm per side inside the neck mount. Four 3 mm-high, 6 mm-diameter bosses reuse the four
DIN 84 M2x6 screws and RX-M2x4 inserts. The 5 mm blind pilots leave 1 mm of wall behind them. The old mounting
bosses and holes on the hip-yaw cradle's battery wall are removed. Install the inserts and attach the upper
STEMMA QT cable before fitting the neck mount and torso shell. The harness still carries 3.3 V, GND, SDA and SCL
to the Pi; the actual plug, cable bend and flexing route through the neck need physical validation.

The maker STEP's board axes map to torso axes as `(x, y, z) -> (-y, -z, x)` in the design pose. The export records
that rotation and the nominal chip position; the simulation's IMU outputs remain aligned to the torso for the
policy. Apply the corresponding mounting correction in the real sensor driver. Focused measurements:
`.venv/bin/python analysis/verify_imu_chest.py --baseline out_imu_chest/baseline.pkl`.
Updated STEP files for the body frame and hip-yaw cradle are written to `out_imu_chest/step/`; older print exports
of those two parts predate this relocation.
Focused fit/fastener measurements and both STEP round trips passed; all 19 servo frames match the baseline.
The 11 model/CAD consistency tests passed. The full simulation suite finished with 96 passed, 12 failed and
6 skipped (`out_imu_chest/pytest.log`); all 12 failures also occur in the preceding torso run's failure list.
Six motion references were regenerated; the forward/backward roll generators still did not land. The failed
forward candidate stays outside active assets in `out_imu_chest/`; the backward generator retained the old file.

## Rounded torso and perf board (2026-10-29)

The power perf board is **28 x 52 x 1.6 mm**, mounted 52 mm across and 28 mm tall, with its front face at y=45.5.
The torso is one ellipsoid (semi-axes 57.5 x 51.5 x 50 mm), rounded at the back like the belly; its pelvis plate
follows that curve. The four existing board fixings move to a 46 x 22 mm grid (drill 2.2 mm holes 3 mm from the
board edges). The two lower rear shell fixings move from y=62 to y=51.5, as approved by the user. All retain their
DIN 84 M2x6 screws and RX-M2x4 inserts. That torso revision kept the belly, battery, IMU and servo frames fixed;
the later IMU relocation is described above.

The board's component side faces rearward and its solder side faces the battery wall.
Keep the 6 mm side strips and bottom 7 mm free of components; a central 40 x 14 mm region allows a 6 mm component
height. Actual component layout, solder protrusions and wire routing still need assembly validation. The power
board's existing 25 g assembled-mass estimate is retained pending weighing. All 91 rear ventilation holes remain.
Focused measurements, including comparison against an optional pre-edit robot pickle:
`.venv/bin/python analysis/verify_round_torso.py --baseline out_torso_round/baseline.pkl`.
The forward/backward roll reference generators did not complete their playback on this revised assembly;
motion source was not retuned within the approved CAD scope. The failed forward-roll output is kept outside
active assets in `out_torso_round/`; the backward-roll generator rejected its output without replacing the old reference.
Fit, STEP round-trip and CAD/MuJoCo parity measurements passed. The simulation suite finished with 94 passed,
13 failed (roll/reference and recovery-start tests), and 6 skipped; see `out_torso_round/pytest.log`.

## Fasteners (2026-10-26)

All machine screws, including the horn screws and the detachable skates, are **DIN 84 M2x6, M2x10 or M2x12
only**: M2x6 on the robot (120 in the servo horns, 47 elsewhere), M2x10 on the skates. `din84_hardware.py`
generates slotted cheese heads (3.8 mm maximum diameter, 1.3 mm height) with bd_warehouse, overriding its
different ISO 1207 row. The 68 servo case-corner screws are **TP 2x6** thread-forming screws for plastics
(minischrauben.com tphtx-2-26-50: 4.5 mm lens head, 1.6 mm high, TX6). Do not put machine threads into the
servo's plastic case holes.

Since 2026-10-26 every servo attachment is 6 mm long, like XGO-Duck's on the same servo. The maker's STEP shows
the case corner holes threadable (1.6 mm) only in the end walls, 3.5 mm deep at the front face and 4.5 mm at the
back, with a wider bore between: `case_screws` sizes the grip to those walls, `horn_screws` to the horns' 2.7 mm
holes, and both counterbore thicker plates; the arm, neck and head plates on horns are `HORN_PLATE_T` (3.5 mm),
grown over their whole side so it stays one continuous face (the hand is 36 mm wide). Confirm the end-wall depth
on a real servo before printing. See `docs/fasteners.md` for the hardware list and assembly sequence.

The Pi and plugged-in bonnet keep their positions. A removable printed carrier provides separate opposing M2x6
fixings into double-ended insert posts, replacing the M2x20 through screws. Assemble both boards to the carrier
before installing it in the head. Six former M3 connections use paired M2 fixings in wider mounting regions.

## Foot soles (2026-10-21)

Both black PLA feet have separate black **TPU 95A** soles, 4.2 mm thick, split from the finished foot outline.
The footprint, rounded bottom edges, ankle height and ground plane stay unchanged. Print the soles separately,
flat side on the bed, at 100% infill; the CAD mass uses 1.22 g/cm3 (Bambu TPU 95A HF's density:
https://eu.store.bambulab.com/products/tpu-95a-hf). TPU 95A HF feeds from the P1S's external spool, not its AMS.
Each sole is removable: four DIN 84 M2x6 slotted screws and M2 ISO 7089 washers fit in 5.6 mm underside recesses.
The screws enter ruthex RX-M2x4 inserts from below. Each integral PLA boss is 8 mm in diameter and locally 6 mm
thick above the sole, with a 3.2 mm pilot hole 5 mm deep, a 1 mm roof, rounded roots and rounded top edges.
The washers span z=2.55..2.90 mm, leaving 1.30 mm of TPU to clamp; the model uses the washer's 0.35 mm maximum
thickness. The screw heads remain 1.25 mm above the ground plane. Install the inserts before the soles,
then tighten gently to avoid crushing the TPU. Print the PLA boss regions solid with a slicer modifier; these
are heat-set insert seats. No adhesive is required. Eight screws, eight washers and eight inserts serve both feet.
The inserts reuse the maker STEP already in `../crab-bot/vendor/ruthex/rx-m2x4/`; new screws and washers are
generated by `din84_hardware.py` through the root CAD environment (cached STEP interchange).
Simulation mass and inertia include the hardware and TPU; contacts retain the existing rigid model and friction
assumptions pending floor tests. Screw retention and TPU creep need physical validation.

## Palm pads (2026-10-21)

Both palms have separate black, 3 mm-thick TPU 95A contact pads, using the foot soles' solid material and density.
The pads were increased from 2 to 3 mm by reducing the rigid palm's bottom by 1 mm, preserving the total size.
They are split from the finished forearms, preserving the rounded outer envelope, hand reach and contact plane.
Print separately at 100% infill with the flat top face on the bed. Each pad is removable, retained by four
DIN 84 M2x6 slotted screws and ISO 7089 M2 washers entering ruthex RX-M2x4 heat-set inserts in the rigid palm.
Flat 5.6 mm recesses leave the heads 0.5 mm above the contact plane and 0.85 mm of TPU above the washers.
The 6 mm under-head length gives 4 mm insert engagement and 0.7 mm clearance before the 5.5 mm blind pilot's
bottom. Install the inserts from below before fitting the pads. Print the insert
regions solid, and tighten gently; TPU pull-through, screw retention and creep need physical validation.
No adhesive is required. Both palms together use eight screws, eight washers and eight inserts. Simulation mass,
inertia and hand collision envelopes include both the rigid palm and TPU pad; friction/compliance remain the
existing simulation assumptions pending physical floor tests.

**Checks run only when the user asks for them.** Never run the design checks for Harambot on your own initiative:
not `checks/run_checks.py` (any section, `CHECKS_ONLY=` included), not `python -m checks.run robots/harambot-v1.1`,
not as part of an export, a rebuild or `tools/integration_test.py`, and not to verify a change. Run them only when
the user explicitly asks for a check run in their message; that request covers that one run. To verify a change
without them, measure what it touches with a short targeted script (a distance, an overlap, a bounding box), and
tell the user which checks you would run and how long they take (a full run is 3-5 min).

## Files

- `mico_robot.py`: the full parametric design (`MicoRobot().run()`). Holes without a fastener go through
  `MicoRobot.bore(target, tool, reason)`; parts joined without a screw are recorded with `bond()`.
- `occ.py` / `kernel.py`: the geometry kernel (OpenCascade with FreeCAD's API). `checks/compare_kernels.py` shows it
  builds the same robot as FreeCAD did (needs FreeCAD 1.1; only for that comparison).
- `fasteners.py`: catalogue screws, nuts and inserts.
- `din84_hardware.py`: the shared non-servo screw, washer and nut catalogue; no vendor downloads.
- `checks/`: the design checklist (see `checks/README.md`).
- `export_mujoco.py` → `mico-mujoco/`: the MuJoCo model and walking training are built 1:1 from this CAD.
- Clearance policy: `JOINT_LIMITS` only keep each joint clear of what can't move out of its way; the limbs
  (`CLEARANCE_LIMBS`) are kept `CLEARANCE_MM` apart by guard boxes (`export_mujoco.guard_boxes`), contact pairs in the
  simulation and, on the robot, `mico-mujoco/mico/clearance.py` (`ClearanceGuard.filter` on every target). The motion
  check reports guarded pairs as INFO.
- `export_parts.py` → `mico-mujoco/cad/parts.*`: every part separately, for Harambot Studio's assembly / exploded view.
- `part_data.py`: per-part meshes, exact boxes and mass properties for the two exports, computed in parallel and
  cached in `.cache/part_data/` by each part's exact geometry (an unchanged part costs nothing on the next export).
- Vendor STEP models (HD-1910 servo, IMU, amp, mic, speaker) sit next to the scripts; use them, don't redraw parts.
  The Pi 3 A+ and its bonnet have no maker STEP: `pi3a_bonnet_shapes` draws them from the makers' drawing and board
  file (see the PI_T comment). The head shell is `HEAD_R` (outer) and `HEAD_WALL`; the Pi fits behind the neck
  column only with the 57 mm inside.

## Performance

Print STEP export (2026-10-29): from the repository root, run
`robots/harambot-v1.1/.venv/bin/python robots/harambot-v1.1/analysis/export_print_steps.py`.
Harambot's current `occ.py` still requires its existing OCP 7.8 runtime; the root OCP 8 environment fails its
array-class import. Outputs are in `out_print/step/`. The exporter now reads each STEP back and compares solids
and material. If translation loses a mirrored trimmed surface (observed on Ear R), it splits/rejoins the mid-Z
seam and accepts the result only when bidirectional material differences remain below 0.001 mm³.
The manifest includes both CAD and STEP volume/bounds measurements; trimmed-spline integration can differ
even when the material boundaries agree. This does not modify the CAD or simulation geometry.

The repository's rules hold (root `CLAUDE.md`, Performance: numpy for 3D data, ask OpenCascade once, per-part work in
processes cached by geometry). Here:

- In `occ.py`'s FreeCAD-style API the calls that recompute from the exact geometry are `Volume`, `CenterOfMass`,
  `MatrixOfInertia`, `optimalBoundingBox` and `distToShape`: read each once.
- `part_data.py` is the per-part pattern (meshes, exact boxes and mass properties in a process pool, cached in
  `.cache/part_data/` by each part's exact geometry).

## After a design change

1. Checks: only when the user asks (see the rule at the top). Then run the checklist and read
   `checks/out/report.md`, and report every FAIL:
   ```bash
   uv run python checks/run_checks.py
   ```
2. Export for Harambot Studio and the simulation (after every design change, so Studio shows it):
   ```bash
   uv run python export_parts.py
   uv run python export_mujoco.py
   ```
   then in `mico-mujoco/`: `uv run python -m mico.model_builder` and `uv run pytest`. A running Studio
   (`uv run --group studio python -m studio`) picks the new model up and reloads every open browser.

## The design must account for cables

Only the two fixed hip-yaw-to-backpack feed sections are currently modelled. The rest of the harness remains absent
(removed 2026-10-16 because its routes were inaccurate). The rules below still hold for all routes.

Every electrical connection is part of the mechanical design. A part is not done until its cables have a
route, and a route is not done until it works over the full range of every joint it crosses.

- **Know every cable.** Each servo daisy-chains on the Feetech TTL bus at battery voltage (3-pin, 2.5 mm
  pitch, 5264-class) with two connectors per HD-1910; the battery, power board, Pi, IMU (STEMMA QT / I2C), amp (I2S),
  speaker, microphone, camera and ToF sensor each have their own leads.
- **Connector clearance.** Leave room to plug and unplug every connector with the part assembled: the plug
  body, the latch and the cable's exit bend, not just the wire diameter.
- **Pass-throughs fit the connector.** Any opening a cable goes through during assembly must pass its largest
  connector, or the design must say how the cable is installed. Cut these with `bore()` and a reason that
  names the cable (e.g. `"cable: J5-J6 TTL bus into the thigh"`), so the holes check accepts them.
- **Joints need slack.** Where a cable crosses a joint, route it close to the joint axis with a service loop
  long enough for the full `JOINT_LIMITS` range, and never through a gap that closes during motion (pinch
  points between horn, bracket and frame).
- **Bend radius and strain relief.** Centreline bend radius at least 1x the bundle diameter where the cable
  is fixed (stranded 26-30 AWG wires, bent once at assembly) and 4x where it flexes with a joint (checked by
  `checks/`: cables). Give each cable a tie point near each connector so motion pulls on the printed part,
  not the solder joint or crimp.
- **Keep the neck light.** The camera and microphone wire to the Pi inside the head; only 5 V,
  the TTL bus, the IMU's I2C and the amp's I2S lines run down the neck. Keep it that way.
- **Model it.** Every cable is modelled in `cables.py` as a tube along its route (runs, splices, plugs), so
  the clash and motion checks see it: a run fixed to a link moves with it and must clear everything over
  every joint's range; a run marked `flex` crosses a joint and bends with it (skipped by the motion check,
  so keep it short and near the joint axis). When you move a part, the checks show a cable in the way as a
  clash (run them when the user asks; otherwise test that clearance directly). Harambot Studio's "X-ray: cables" toggle shows the routes.
- **Tidy over clever.** Prefer one trunk per limb with spliced branches over one cable per servo, share
  pass-throughs, and add a hole only when no route around exists. The cables check reports length, joint
  crossings, splices and holes per harness: watch those numbers when changing a route.
