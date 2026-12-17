# Detachable inline skates — Harambot v1.1 only

## Snap-in wheels, no rail and no screws (2026-12-04)

The original PLA toe cap, rounded sole pocket, side walls and heel release
are part of the one-piece boot. Push the heel paddle back to clip onto the
stock foot and TPU sole or to release it. The removable rail, its screws,
washers and nuts are gone (the user, 2026-12-04): both sides of the boot are
the same, and each wheel clicks in from below.

| Part | Quantity per pair |
|---|---:|
| PLA unibody boot | 2 |
| PLA hub and PLA axle with one flat | 6 of each |
| PLA collar | 12 |
| TPU 95A tread | 6 |
| 604-Z bearing, 4 × 12 × 4 mm | 6 |

Hubs, treads, bearings and the axle's size are as before: 28.4 × 8 mm treads,
30 mm apart, 32.2 mm from sole to floor. No fasteners are used on the skate.

**The joint.** Beside each wheel the boot has two plain fork walls, 4.45 mm
thick. Each has one slot, 4.2 mm wide, open at the bottom and closed at its
outer end, so the axle cannot slide out sideways. The axle goes in flat side
up: the wheel load presses the flat against the slot's flat top, which also
stops the axle turning, and the bearing runs on the round side. The toe side
of each slot is a rigid 3.2 mm wall. The heel side is a 1.7 mm snap finger,
freed by a 0.7 mm slit that runs 9.9 mm up, with a 0.55 mm bump just under
the seated axle. Two identical loose collars on the axle space the bearing's
inner ring from the fork walls (0.4 mm total side play). The side skirts end
at z -14.5 beside the wheels, clear of the fingers.

**Leftovers removed (same day, the user: nothing unnecessary).** The skirt
now starts on the deck's lower edge, so skirt and rim meet in one plain seam;
before, it started 2 mm up inside the deck and crossed the deck's rounded
lower edge, which left small triangular notches along the seam. The two
crossbars that joined the old axle lugs are gone: each fork wall hangs from
the deck by itself. A 0.2 mm step on the back of the heel spring is gone.
The heel is one plain wedge, 16 mm wide: the spring's root at the bottom and
a straight raked wall over the pocket the spring bends into. Its back starts
flush on the boot's rear face at the bottom and reaches 5 mm behind it at the
top (0.63 mm clear of the spring at full release travel, as before; the
pocket's rear wall is 0.9 mm at its thinnest). It replaces a curved fin that
started 0.2 mm inside the rear face, a wider block under it and a strip of
skirt at a third height, which met in dents. The skirt now ends at one
height, z -14.5, all round.
Kept because they do a job: the nose and tail openings (tread clearance), the
pocket and relief slots round the heel spring, the finger slits and the closed
slot ends.
Section: `out_rollerblades/unibody/joint-section.png`
(`analysis/render_rollerblade_joint.py`); views: `skate-preview.png`.

### Print and assemble

1. Print the boot on its side so the heel spring and the six snap fingers
   bend in the layer plane. Use removable supports and clear the slots beside
   and behind the spring, and the six finger slits. Print the axles flat-side
   down and solid in PLA, and the collars wide end down. Use solid TPU 95A
   for the treads.
2. Press a 604-Z into each hub from the chamfered side, pushing on the outer
   ring. Stretch a tread into each hub groove. Confirm that a printed axle
   slides through a bearing by hand.
3. Push an axle through the bearing and slide a collar onto each end, narrow
   nose toward the bearing. Turn the axle flat side up and push the wheel
   straight up into the boot until both axle ends click past the bumps.
   Verify that the wheel spins freely.
4. With servo torque off, put the toe under the front pocket. Hold the heel
   paddle back while lowering the heel, then release it. Pull up gently at
   toe and heel to verify capture. To remove the skate, press the paddle
   rearward and lift the heel first.

To remove a wheel, pull it straight down. No other wheel has to come off.

Measured on the CAD by `analysis/verify_rollerblades.py`
(`out_rollerblades/unibody/measurements.json`): 22 valid solids per skate
with no overlaps. Each seated axle is held up, toward the toe, toward the
heel and at both ends, and hangs 0.3 mm before it meets the bumps. With the
fingers bent by the 0.25 mm interference the axle passes, and the bent
fingers touch nothing. Each wheel with its collars drops 34 mm straight down
past the boot and the other wheels. Both feet clip in and release as before.
Skate 67.2 g (CAD estimate).

Estimates, not tests: finger strain 0.65 % and about 3.9 N per finger when
the axle passes (beam formula, 2.75 GPa). The axle now spans between the fork
walls with nothing supporting it next to the bearing: 25 MPa in bending at
the reference load (three times the robot's weight on one wheel), against
11 MPa with the rail's noses; PLA is about 35 MPa along the layers.
Snap force, wear of the bumps, creep of the fingers and the collars staying
put while a wheel is handled need a print. Existing skating checkpoints were
trained on earlier geometry, and their performance on this chassis is
unverified. No design-check runner was run.

## 604-Z bearings and keyed support collars (2026-11-11, previous design)

Each wheel takes one **4 × 12 × 4 mm 604-Z bearing**. The relieved PLA hub has a **12.0 mm nominal press-fit pocket**,
a chamfered lead-in and a 9.8 mm opening through the rear stop. The stop bears on the outer race. The catalogue's
2.1 g bearing mass is assigned to the separate bd_warehouse race models in simulation.
[SKF bearing catalogue](https://cdn.skfmediahub.skf.com/api/public/0901d196802809de/pdf_preview_medium/0901d196802809de_pdf_preview_medium.pdf)

The **3.9 × 20.4 mm continuous printed shaft** slides through the inner race with 0.05 mm nominal radial clearance.
Two identical collars have a 4.0 mm nominal bore and 5.6 mm noses. They support the shaft close to the bearing.
The inner race has 0.2 mm total axial float with the collars centred. Each outer seat allows another 0.2 mm of
collar travel, for up to 0.3 mm of wheel movement toward either fork. Flats key the shaft ends into the collars and the collars
into the forks. The original sliding caps retain the collars from below. The wheel still has a 28.4 mm diameter,
30 mm spacing and 32.2 mm sole lift. The tread, foot pocket, heel latch, cradle and cap files fit the new assemblies.
Estimated solid-print CAD mass is **78.8 g per skate**, down from 102.3 g.

Turn the detached skate upside down to assemble it.

1. Press one 604-Z into each hub from the chamfered opening, applying force to the outer ring. Fit the TPU tread.
2. Slide the shaft through the bearing and a collar over each shaft end. Point both narrow noses toward the bearing
   and align the end flats with the fork seats.
3. Slide the captive M2 nuts into the outer slots, then lower the wheel and axle assembly into the open seats.
4. Place each cap 3 mm toward the heel and slide it toward the toe to engage the tongue. Fit its washer and DIN 84
   M2x10 screw. Check free wheel rotation and cap retention.
5. To service a wheel, remove both screws, slide the caps toward the heel and lift the wheel unit out.

A pair uses **2 cradles, 6 hubs, 6 treads, 6 shafts, 12 collars and 12 caps**, plus **6 bearings,
12 DIN 84 M2x10 screws, 12 ISO 7089 M2 washers and 12 ISO 4032 M2 nuts**. Print the shafts solid and horizontal
with supports. Print each collar axially with the broad keyed end on the bed and keep its bore clear. The hub
prints axially with its chamfered pocket facing up. Confirm the press fit, shaft slip fit, cap retention and
strength on the printed assembly.

The STEP/STL kit is in `out_rollerblades/`. Focused assembly and print verification uses
`analysis/verify_rollerblade_axle.py` and `analysis/verify_rollerblades.py`. The 46 solids, 930 insertion samples,
90 leg poses against the 608zz baseline, both foot fits and six STEP round trips passed. All six STL types are
watertight with maximum volume error 0.127%. Geometry, fit, fastener and printability are the relevant sections
of the full 3–5 minute design checklist.

The Studio and MuJoCo exports use skate model `c62c66e73b2261c1`. The four current policies scored 20/20
on steering and one-leg arcs, 15/16 on speed and braking, and 3/4 on continuous sequences. One fast left
turn fell during acceleration. One sequence exceeded the forward stopping limit at 0.0233 m/s. The results
apply to this simulation and the selected checkpoints from the 608zz campaign. The 384 braking starts were
regenerated for the lighter skate. Reports are in `out_rollerblade_604z/`.

## Yellow boot shape and 608zz wheels (2026-11-04)

The cradle now follows Pierre's yellow-skate reference: a continuous rounded toe cap,
a scooped ankle opening, hollow sloping sides and black TPU wheels tucked below the
shoe. Yellow PLA matches the robot's body. The rim rises to 11.7 mm at the toe/heel
and dips to 6.5 mm beside the ankle. The toe opening clears the existing sole-insert
bosses. The 0.6 mm foot pocket clearance, sole seat, axle seats, bearing fits, wheel
positions and 32.2 mm sole lift retain their dimensions. The heel hook remains on
the full 23.7 mm effective spring; its rounded release paddle stays accessible.

The sloping fairing is integral with the cradle and hollow underneath. The original six side screw
recesses are replaced by the cap seats and underside screw access described above. The yellow-shell
revision weighed **94.1 g per skate**, versus 82.8 g before the boot shell; this predates the continuous axles.
Two convex side contact proxies represent the lower shell, caps and projecting screw heads in simulation,
keep the wheel channel open, and count shell/floor contact as a failed glide.
These contact proxies fill small recesses; visual meshes and inertias use exact CAD.

Print cradles in yellow PLA and hubs/axles/collars/caps in black PLA; print the black TPU 95A
treads separately. The individual cradle STEP now shares its STL's sideways print
orientation. Review support removal around the hollow sides, toe lip and spring
slot in the slicer. Physical fit, retention and strength remain unvalidated.
The earlier policies were trained with the lighter cradle and need re-evaluation
for this shell and the current robot body; they were not retrained by this style change.
Historical policy results below describe their recorded models.

Targeted measurements: `analysis/verify_rollerblades.py` and
`analysis/verify_rollerblade_style.py --baseline out_rollerblade_style/baseline.pkl`.
They measure foot fit, captured seats, wheel/hardware and driver clearances, spring
isolation, sampled leg motion and the individual STEP round trip. No design-check
runner is invoked. Reports and CAD comparison pictures are in `out_rollerblade_style/`.
This revision's print kit specified the yellow cradle and six 608zz bearings.

Assembly parks the two skates beside the robot under **Detached rollerblades**.
In the main **Policies** view, switch on **Equipment → Equip rollerblades**.
The skating controller loads automatically without selecting an individual policy.
Removing the skates restores the selected barefoot skill controllers and terrain.
Changing equipment resets the pose; Assembly continues to display the detached pair.

The PLA Basic cradle follows the existing foot and TPU sole with 0.6 mm pocket
clearance. Slide the toe under the front pocket, hold the heel tab rearward while lowering
the heel, then release the tab so its hook captures the rim. Press the exposed
tab rearward again to release the heel.
The 23.7 mm effective cantilever has an estimated 0.93% outer strain at 3.5 mm deflection.
Retention, fatigue, creep and print orientation need physical validation: this
is a prototype. The focused exact-solid measurement clears both feet and soles.

The 2026-11-04 skate had three black 28.4 × 8 mm TPU 95A treads on PLA hubs, each wheel running on **one bought 608zz ball
bearing** (8 × 22 × 7 mm; six per pair). Since 2026-11-03 these replace the printed plain-bearing sleeves, whose
20 mm wheels were too small for a 22 mm bearing. The hub's 22.0 mm pocket (prints about 0.1 mm small, a press fit)
holds the outer race against a 1.3 mm back wall with a 20 mm opening; it opens toward +x, where the bearing is pressed in.
One continuous axle per wheel carries the inner race on a **7.9 mm journal** (0.05 mm radial play).
Its separate collars sit 0.1 mm clear of the race, so the bearing floats 0.2 mm axially.
Hub end clearance to the forks is 1.2 mm each side. The tread stretches
over the 24.4 mm hub and is held by its 26.4 mm flanges, like the earlier wheel.
The CAD draws each bearing as two race envelopes without balls, cage or shields; together they weigh 12 g, a catalogue-class
estimate pending weighing. Supplier, price and closure (zz or open) are not selected, and no maker file was downloaded.

The wheels are 28.4 mm across, 30 mm apart (treads 1.6 mm apart), and sit 4.4 mm ahead of the ankle: the rear tread
ends at y=39.8 mm, 0.8 mm before the heel crossbar and latch (y=40.6), and the front tread reaches 8 mm past the toe.
The axle is 18 mm below the sole so the tread top clears the 3 mm deck by 0.8 mm; the forks now reach from
y=-38.6 to the crossbar behind the rear wheel, which is shortened to 2 mm. The heel beam is unchanged.

Per-pair print and hardware quantities are listed in the 604-Z section above.
All non-servo screws now share the DIN 84 M2x6/10/12 restriction; see `fasteners.md`.
Standard hardware geometry comes from bd_warehouse, with explicit DIN 84 head
parameters and no downloaded models. Use removable thread retention and inspect axle security.
Mass is generated in `mico-mujoco/cad/rollerblades/parts.json`. The 608zz continuous-axle skate was 102.3 g,
the yellow-shell split-axle skate 94.1 g, the earlier 608zz cradle 82.8 g, and the plain-bearing skate 42.7 g.
**Sole lift is 32.2 mm** (was 25 mm), the wheel
radius 14.2 mm and the wheel positions -34.4 / -4.4 / 25.6 mm.
Print TPU separately at 100% infill and PLA latch/bearing regions solid. Orient
the latch beam in the layer plane; inspect supports and bores in the slicer.

## Rebuild and verify

Run `export_parts.py` in the robot's CAD environment. It exports the Studio
assembly, the separate skate meshes and inertias, and the print kit. From
`mico-mujoco/`, run `python -m mico.rollerblade` to rebuild the detached and
skating scenes against the current bare robot. The model builder also runs
this step after rebuilding the bare scene.

`analysis/verify_rollerblades.py` measures clip engagement on both feet, catch travel, the wheel
installation path and axle capture. Millimetre STL and
STEP are packaged in `out_rollerblades/unibody/`. The full fit, geometry,
fastener and printability checklist is opt-in and takes about 3–5 minutes.

## Train and evaluate

The task keeps 69 observations and 19 actions, using the existing HD-1910 BAM
servos plus six **unactuated** wheel joints. Keyframes map by joint name after
adding wheels. The unused posture-goal input carries measured forward speed;
hardware deployment would need a matching velocity estimator or odometry.
The final training stage uses a symmetric two-second swizzle as a servo-target
prior: toes rotate with outward/inward foot velocity, with learned residuals for
balance, speed and steering. This applies no external force or root trajectory.
CPU and GPU share reward algebra: velocity/yaw tracking, balance,
wheel support, stride tracking, low lateral/tread slip, smooth control and falls. Rolling is
allowed rather than penalized as walking-foot slip. The flat-floor simulation
uses smooth ellipsoid tread collisions, circular in the rolling plane, and
exact CAD visual meshes. Friction, compliance, solid-print mass and sleeve
resistance are estimates; this does not validate hardware performance.

From `mico-mujoco/`, using the repository environment:

```bash
../../../.venv/bin/python scripts/train_rollerblade.py --backend cpu --name rollerblade_local --n-envs 32 --n-workers 8 --total-steps 20000000
../../../.venv/bin/python scripts/eval_rollerblade.py runs/rollerblade_local --seeds 4 --seconds 15
```

Studio's **This machine (CPU, SB3)** target routes this task to that trainer.
For GPU training, copy a frozen source/model into an isolated directory and run
`train_rollerblade.py` there. Record the host, GPU, PID, command and hashes in
`remote.json`. Inspect occupancy before each launch and prefer an unused
permitted GPU; run experiments sequentially. Do not use the shared `remote.py
sync` workflow for this accessory. CPU evaluation records uninterrupted standing,
forward skating and turns, ending trials on falls. A moving pass requires speed
tracking and wheel rotation, not merely survival. Use W for forward motion and
Q/E for steering; releasing keys commands a stop. Rough terrain is unsupported.
**Skating stance** selects both legs, the left leg, or the right leg. The support
command occupies the otherwise-unused lateral-speed input (0 / +1 / -1); it is
not a sideways velocity request. A two-second servo-target transition shifts
weight before folding the free knee, and lowers it before a stop. No wheel motor,
root-force assist or animation drives the robot. The physical support and wheel
clearance must pass the uninterrupted advanced evaluation, rather than merely
rewarding a bent knee while both skates remain on the floor.


## Selected controllers and validation

Equipment automatically routes between two checkpoints from the strict wheel-only
training run `rollerblade_20261022_h`: 121,896,960 steps for two-leg steering, and
172,687,360 steps for startup balance and one-leg arcs. The one-leg controller
remains active while lowering the free skate. Each start first accelerates
straight for 2.5 seconds before steering or lifting a skate, including W+Q/E
from rest. Both models and their matching
normalization/resume files are installed under the two `harambot_v1_1_rollerblade*`
run folders; the main equipment control selects them automatically.

Training used sequential frozen runs on one GPU. Frozen sources,
checkpoint hashes, selected step counts and the completed training log are retained.
Runtime v7 uses the same symmetric two-second servo-target prior with a slightly
higher free-knee fold. It reflects right-leg observations/actions into the learned
left-leg frame and fixes the idle phase input. Native validation always starts
on both legs and transitions physically; curriculum start poses are training-only.

The installed composite controller passed **20/20 uninterrupted 23-second trials**
(straight skating, both turns, both support legs across four starting seeds) and
**4/4 uninterrupted 51-second sequences** (forward, left, right, left-leg arc,
both legs, right-leg arc, stop). Turns in the longer sequences averaged
0.25–0.27 rad/s in either direction. One-leg arcs averaged about 1.4–1.8 rad/s,
with forward speed about 0.13–0.16 m/s. They are tight arcs, as accepted by the user,
rather than straight glides. The free skate averaged about 18 mm clearance;
one-leg wheel-only support occupied roughly 94–97% of the steady samples.
Brief free-wheel taps remain possible. Any palm, knee or skate-chassis ground
contact ends an evaluation as a failure. No root forces, powered wheels or
kinematic animation assist the policies. These are flat-floor simulation results;
physical skating and latch durability remain unvalidated.

Reports: `advanced_evaluation.json` and `advanced_sequence.json` in
`harambot_v1_1_rollerblade_20261022`, with explicit criteria and model/runtime hashes.

In Studio: **Policies → Equipment → Equip rollerblades**. Hold **W** to skate
and **W+Q / W+E** to steer on both legs. **Skating stance** also offers
**Left leg · right arc** and **Right leg · left arc**; hold W for the chosen arc.
One-leg speed is capped at 0.14 m/s, and Q/E do not override its natural direction.
Release W to lower both skates and stop. The Assembly tab continues to show
both skates separately beside the barefoot robot. Removing equipment restores
the barefoot skill selections and terrain.

## Faster skating policy (2026-10-22)

The main equipment control now also loads
`harambot_v1_1_rollerblade_fast_20261022`, selected at **157,450,240 cumulative
steps** after **35,553,280 additional training steps** in two sequential frozen
runs on unused GPU 4. Training covers 0.14–0.36 m/s two-leg skating, with stronger
forward tracking, heading tracking and stopping rewards. The higher-speed servo
stroke extends the swizzle above 0.18 m/s; the reviewed slower and one-leg priors
are numerically unchanged. Wheels remain passive and the BAM servo model remains
in force. Use `train_rollerblade.py --fast` in a frozen copy to continue this profile.

Hold W for a **0.35 m/s straight target**. Q/E automatically reduce the forward
target to **0.30 m/s** while steering. One-leg arcs stay at **0.14 m/s**. The
controller slows on both skates before entering one-leg support, finishes lowering
the free skate before accelerating again, and uses a short 0.14 m/s deceleration
phase before holding still. This changes only velocity commands and learned
servo-policy selection; no root forces or kinematic playback are added.

The selected model achieved **0.345–0.353 m/s** across four straight trials
(mean **0.349 m/s**, about **94% faster** than the old 0.18 m/s target).
It passed **16/16 uninterrupted speed/steering/direct-stop trials** and
**4/4 uninterrupted 61-second sequences** containing fast skating, both turns,
both one-leg arcs and stopping. The actual automatically loaded Studio controller
also completed an **82-second** sequence with a stop/restart and a return from
one-leg skating to full speed, without a fall. Unit/API tests: **102 passed,
6 skipped**; frontend build and CPU/GPU parity passed. These are flat-floor
simulation results, not hardware validation.

The fast run contains matching model/normalization/resume files, `approval.json`,
`speed_evaluation.json`, `fast_sequence.json`, and `studio_validation.json`.
Frozen training sources and completed training logs are retained under
`rollerblade_fast_20261022_provenance`. Rejected earlier checkpoints and evaluations
remain available for comparison.

## Braking on 17 × 23 × 4 mm bearings (2026-10-23)

The main equipment control also loads `harambot_v1_1_rollerblade_brake_20261023`.
It was trained for **8,519,680 additional steps**, resuming the fast actor in a
new frozen run on one GPU. The curriculum starts from 384 physically
simulated standing/gliding states of the new bearing model and learns a zero
velocity command. These poses are reset states for training only. Training is
exclusively on rigid flat floor, with the existing passive wheels and 19 servos.
Use `scripts/braking_starts.py`, then `train_rollerblade.py --brake --terrain flat`
in an isolated frozen copy to reproduce the curriculum.

Releasing W lowers a raised skate while retaining a controlled 0.14 m/s glide,
then selects the trained brake actor once both skates are down. Switching from
high speed to one-leg mode first brakes on both skates, waits for measured
balance, then eases into a two-leg glide before lifting. This handoff uses the
existing speed and IMU observations and learned servo actions; it never changes
root state or adds external forces. Allow a few seconds for a fast-to-one-leg
handoff. Ordinary turning and one-leg actors retain their reviewed checkpoints.

Native validation: **16/16 speed/steering/stopping trials**, **20/20 straight,
turning and one-leg trials**, and **4/4 continuous sequences**. Continuous
sequences include a brake/glide entry before measuring sustained one-leg arcs.
High-speed stopping trials include total planar speed, its 95th percentile,
yaw rate, stopping displacement and fall checks; sideways drift cannot count
as a successful stop. Worst mean residual planar speed after a 0.35 m/s glide
was **0.0077 m/s**, with at most **0.093 m net stopping displacement**.

The actual main equipment adapter separately passed **4/4 uninterrupted
82-second stop/restart/turn/both-leg/one-leg sequences**, including direct
fast-to-one-leg requests. Both support modes exceeded 90% wheel-only single
support after the four-second braking/lifting transition allowance. The adapter
explicitly loads the brake checkpoint; a fast actor without it is rejected.
Reports are in the brake run and `rollerblade_brake_20261023_provenance`.

The same session subsequently fine-tuned `walk_rigid_20261023` on **flat floor
only**, after braking training exited. It passed 12/12 walking command/stop
trials across flat and 9 mm rough ground. Mean absolute backward torso lean in
the matched flat forward trials fell from **5.27° to 1.98°**; speeds and balance
were retained. This is now the reviewed walking default. Soft mat has been
removed from Harambot v1.1 runtime/training choices; mixed terrain means only
flat and rough. Rough relief increased from 8 to **9 mm** on the same 5 cm grid.
Other robot variants are unchanged. All results remain simulation-only.

## 608zz bearing wheels (2026-11-03): skating policies retrained

The wheel radius, spacing, sole lift (+7.2 mm) and skate mass (+40 g) changed, so the four skating actors were fine-tuned
on the new skate model (hash e080d36c9bb27c24) on two GPUs: normal and fast 20M steps, arc 20M, braking 8M
from 384 new glide starts. The old normal actor failed every turning trial on the new wheels (12/20 overall). Selected actors
pass the unchanged strict CPU protocols: steering/one-leg 20/20, speed/braking 16/16 (0.35 m/s), continuous sequences 4/4.
Runs `rollerblade_{normal,arc,fast,brake}_wheels608_20261103_e080d36c` are active in `mico/rollerblade_policy.py`;
details and checkpoints in `mico-mujoco/runs/retrain_20261103_wheels608_provenance/RESULTS.md`.
Wheel drag still uses the plain-bearing damping and friction-loss values, which overstate a ball
bearing's resistance. Press fit, journal play and TPU retention need a printed coupon.
The sleeve's 1 mm shoulder step prints as an overhang with the spigot up; check it in the slicer.
