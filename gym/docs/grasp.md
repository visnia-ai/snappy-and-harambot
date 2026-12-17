# Taking an item handed over, and carrying it: grasp-carry (crab-hd1910-hang)

2026-11-03. The task file is `gym/tasks/grasp-carry.toml`; the machinery is robogym's `[item]` (robogym/scene.py,
`HeldItem`) and `[stages]` (robogym/tasks.py, `Env._init_stages`); the evaluation `evaluate_grasp`
(robogym/evaluate.py). Results are at the end.

## What the crab can sense

From `robots/crab-hd1910-hang/electronics.json`, `spec.md` and `docs/bom.md`:

- **A camera**: a Raspberry Pi Camera Module 3 Wide in the face (CSI to the Pi 3 A+). It could see an item in front of
  the crab. Nothing on the robot turns pictures into an item's position yet: that needs a detector on the Pi (a colour
  blob, an AprilTag on the item, or a small network at a few frames a second on a Pi 3 A+), a camera calibration and
  the head-to-claw transform. None of it exists, so the autonomous version is not done here (below, "Not done").
- **The servos**: every HD-1910 reports its position (and load) on the bus. A finger shut on an item stops short of
  its target: that gap is in the policy's observation already (its joint position and its filtered target). That is
  how the crab "feels" the item here.
- **An IMU** (BNO085), two microphones; no touch or force sensor on the claws.

So the commanded version is the one the robot can run as built: two commands from the operator, and the claw's own
servo for the grip.

## Behaviour, in stages

The operator's commands are the stage input (0 offer, 1 grip) with the time since the last command (over 3 s, capped
at 1): two inputs after walk-claws-up-smooth2's 77, 79 in all.

| Stage | When | The arm's reference (smooth steps between keys) | Commands |
|---|---|---|---|
| offer | first command | right arm from pose B to the offer pose in 1.0 s: the claw 20 cm ahead of the body's centre, 11 cm up, the jaws pointing ahead and closing up and down, the finger open 0.6 rad (37 mm between the grip strips) | zero: stand |
| grip | second command | the finger shut in 0.35 s (it stops on the item), held to 1.3 s, then to the carry pose by 2.4 s: the claw raised ahead of the right of the face, the item pointing up and outward | zero until 2.8 s, then walking |

The left arm stays in pose B throughout; the legs in walk-claws-up-smooth2's wide stance. The policy acts around the
reference (target = reference + 0.3 rad x action, as a style task's), so a zero policy already performs the motion;
what it learns is to stand and balance through it, how hard to squeeze, and to walk with the item.

The poses were found by a search over the right arm's four joints (J0-J3) on this build, with the item placed as
gripped and every contact of the arm and the item with the body, the other arm and the legs counted (none in either
pose):

- offer: J0 1.510, J1 -3.1416 (the task keeps the roll within +-180 deg, as the raised-arm tasks), J2 1.219, J3 -1.200;
  J4 0.6. Within the roll's +-180 deg the jaws can point ahead with their closing plane vertical, the fixed jaw below:
  the person lays the item on it.
- carry: J0 1.088, J1 -2.479, J2 0.811, J3 0.253; the item's long axis (the claw's hinge axis) at (-0.36, -0.70, 0.62)
  in the robot's frame. The wrist, the elbow and the finger all turn about parallel axes, so the item, held across the
  jaws, always lies along the hinge: pointing it up and outward means turning the whole arm (J0, J1), which pose B does
  not do (there the item would point back over the body).

## The item and the person

- **The item**: a toy knife, two boxes on one free body: a handle 84 x 20 x 14 mm (the jaws close across its 14 mm)
  and a blade 96 x 22 x 3 mm along it, 25 g (an estimate for a plastic toy).
- **The claw's collision with it**: one convex hull per link fills the room between a claw's jaws, so nothing could be
  held there. The right claw meets the item only through pieces cut from its own parts, read by name from the design's
  glTF files (`out/glb/RF_palm_link.glb`, `RF_finger_link.glb`): the fixed jaw's shell, both TPU grip strips and tip
  caps, and the claw servo, cut across the jaws into 6 mm slabs (each slab's hull is the part's portion in it;
  `scene.convex_pieces`); 18 pieces on the palm, 15 on the finger. The two links' hulls no longer meet the item (they
  keep the floor and the other limbs). Friction: the strips and caps 0.8 (TPU 90A on a plastic toy: an estimate), the
  PLA 0.35 (an estimate), the item 0.3; a contact takes the larger. Shut, the strips' faces are 7.8 mm apart where they
  grip, 37 mm at 0.6 rad. The item also meets the body, the other limbs and the floor.
- **The person**: a mocap hand the item is welded to, softly (solref 0.02 s: it sags about 3.5 mm under the item's
  weight and gives way to the jaws). The item waits out of reach until the claw is open; then it is put with its 14 mm
  across the jaws, 1.5 mm or more from either, up to 8 mm off the grip point along the hinge, -6..+3 mm along the jaws,
  turned up to 20 deg about the closing direction, the blade outward. The hand lets go 0.5-1.0 s after the grip command.
- **Training's schedule**: the item in 1.4-2.6 s after the offer (once the jaws are open), the grip command 0.4-2.0 s
  after that, walking commands 2.8 s after it (walk-claws-up-smooth2's ranges). An evaluation and Robot Studio give the
  two commands themselves; the person then uses the middle of each range.

## Rewards

walk-claws-up-smooth2's terms and weights (tracking, air time, smoothness, servo heat, the standing terms while the
command is zero, the claws kept up), with the pose and posture terms measured from the stage's reference, and:

| Term | Weight | What |
|---|---|---|
| style | 1.0 | both arms' J0-J3 on the reference, exp(-mean squared error / 0.03 rad^2) |
| grip_open | 0.5 | offering, before the item is in: the finger opened as a share of 0.5 rad |
| grip | 2.0 | from 0.3 s after the grip command: both jaws pressing on the item, over 0.3 N each |
| item_held | 2.0 | once the hand has let go: exp(-d^2 / 2 cm^2), d the item's centre to the claw's grip point |
| finger_load | -0.2 | (finger torque / rating)^2 |
| item_drop | -20 | the item over 5 cm from the grip point after the hand let go; the episode ends (fell, -10, too) |

`still_joints` counts only the legs here, as the arm moves on its reference while the crab stands.

## Taking it itself: grasp-seek

`gym/tasks/grasp-seek.toml`, the same scene with one command ("take", stage 0: the arm out as the offer, the claw
open). As the arm comes out (0.8-1.4 s after the command), a person holds the item still ahead of the crab, anywhere
in a box 18-23 cm ahead of the body's centre, 3-7.5 cm to its right and 9-13 cm up, level and across the robot, turned
up to 20 deg. (Held from 0 s, it was knocked by the arm's sweep to the offer pose in the person's soft grip.)

- **What it sees** (`[camera]`, Env._camera_step): the item's position in the base's frame, as the face's Camera
  Module 3 Wide would report it through a detector on the Pi: 10 times a second, 0.1 s late, with 4 mm of noise on each
  axis plus 3 % of the distance along the line of sight (a monocular depth), 10 % of sightings lost, and nothing outside
  the camera's 102 x 67 deg field of view about its axis (76 mm ahead of the centre, 12 mm up, looking 20 deg up, as
  the face leans back). Five inputs: the last sighting (in standing heights), its age, and whether it is under 0.35 s
  old. Privileged positions with that noise, a first step: no rendering, no detector, and the claw does not hide the
  item from the camera (an assumption: it may well, at the end of the reach).
- **What it does**: the right arm's J0-J3 are free of the style term (the left arm's stay on it). Its reference
  reaches for the item ([stages.reach], robogym/reach.py, added after the runs below without it): a table of the arm's
  joint angles over a grid of points in the base's frame, solved once by inverse kinematics on the robot's model (the
  claw's grip point onto the point, the claw turned as in the offer pose, near that pose, within the roll's +-180 deg)
  and interpolated; once the camera has seen the item twice, the reference goes 3 cm short of the camera's smoothed
  estimate (toward the robot, so the open jaws come round it from behind), then onto it, no joint faster than 1.5
  rad/s. In the item's box the table puts the grip point within 2.3 mm (median), 7 mm (90 %), 14 mm at worst (the
  offer pose sits on the roll's -180 deg bound and the elbow reaches its limit at the box's top). The policy corrects
  it. A reflex shuts the claw's reference once the estimate is within 1.5 cm of the grip point (the claw's place from
  the joints' encoders); it opens again if no grip came within 1 s. Once both jaws have pressed on the item for 0.3 s the
  hand lets go; once 0.6 s, the crab goes on to carry it (stage 1: the finger's reference shut, then the carry pose,
  walking 2.8 s later). On the robot that test would be the finger's own: stalled short of shut, loaded.
- **Rewards**: grasp-carry's, with `reach_item` (2.0: the mean of exp(-d^2 / 3 cm^2) and exp(-d^2 / 1 cm^2), the grip
  point to the item, until the hand lets go), `grip` paid in either stage, `grip_open` off (the reference holds the
  claw open; paid, it kept the claw open: grasp-seek-s0 below).
- **Evaluation**: 9 worlds per walking command, the item at the box's centre and its 8 corners.

## Not done

- Seeing the item for real: a rendered camera image and a detector trained or tuned on it (or a marker on the item),
  the camera's calibration on the robot, and occlusion by the claw.
- The left claw (the task names the right one; a mirrored task would serve), other items (one shape, one mass here),
  an item on the floor.
- A force limit on the finger: the HD-1910's torque-limit register could cap the squeeze on the robot; the simulation
  does not model it.
- grasp-seek: why the box's two near lower corners are never taken; why every fine-tune that acted during the take
  made it worse (the take is scripted for now); a policy for the take that beats the reference; the reach table on the
  Pi (it is 288 points of 4 joint angles, interpolated; or the same solve run there).

## Results

All on the GPU (4,096 worlds, MuJoCo Warp), one seed each, on the bundle cut from this branch's build of
crab-hd1910-hang (design 29af222a86aee6ea, 1.180 kg); run folders under `gym/runs` in the
session's own copy of the repository (the shared one was left alone). Evaluations are `robogym eval`
(evaluate_grasp: 4 worlds per walking command, 20 s each, the item placed 2.0 s after the offer, the grip command at
3.0 s, the hand letting go 0.75 s later, walking from 5.8 s, recorded after 1.5 s more; nominal robot, no noise).
Servo loads are a comparison between runs, not a pass or fail.

**Before any training**, the stage reference alone (a zero policy, quick evaluation, 8 worlds): every hand-over
placed, gripped and held standing, but the finger squeezes at 1.9-2.0 times its rating (0.58 N m: the HD-1910's
firmware gives about 5.9 N m per rad of position error, and the shut target is 0.10 rad past the 14 mm handle) and it
does not walk (0 % tracking).

**crab-hang2-grasp-carry-s0** (stopped at iteration ~90): resumed from the claws-up walk with the observation's joint
positions measured from pose B, the inherited policy pushed the arm back toward pose B (finger action -1.9, roll -1.3
units): the claw never opened, the item was placed in under 1 % of offers. Hence the observation about the stage's
reference (robogym/tasks.py, observe), with which the unchanged walk policy already opened, took and carried the item
(8 of 8 placed and gripped, 2 drops walking, in a local CPU check of the source policy).

**crab-hang2-grasp-carry-v2-s0** (800 iterations, 78.6 M steps, 16.5 min; from crab-hang2-walk-claws-up-smooth2-s0
widened by the two stage inputs). Full evaluation, 32 worlds:

| command | placed | gripped | held at the end | drops | item from grip point | finger RMS / rating | tracking | falls |
|---|---|---|---|---|---|---|---|---|
| stand | 4/4 | 4/4 | 4/4 | 0 | 6.0 mm | 0.58 | 100 % | 0 |
| forward | 4/4 | 4/4 | 4/4 | 0 | 5.1 mm | 0.48 | 97 % | 0 |
| forward, half | 4/4 | 4/4 | 4/4 | 0 | 5.7 mm | 0.51 | 103 % | 0 |
| backward | 4/4 | 4/4 | 4/4 | 0 | 6.8 mm | 0.48 | 99 % | 0 |
| sideways, left | 4/4 | 4/4 | 4/4 | 0 | 6.1 mm | 0.60 | 91 % | 0 |
| sideways, right | 4/4 | 4/4 | 4/4 | 0 | 6.2 mm | 0.66 | 97 % | 0 |
| turn, left | 4/4 | 4/4 | 4/4 | 0 | 7.3 mm | 0.62 | 96 % | 0 |
| turn, right | 4/4 | 4/4 | 4/4 | 0 | 6.4 mm | 0.58 | 80 % | 0 |

Servos (RMS over the rating): walking, LM_J2 86 %, RM_J0 85 %, RM_J2 82 %, RM_J1 79 %; through the hand-over, standing
in the wide stance with the arm out, LM_J0 106 %, LM_J2 99 %, RM_J1 96 %, LM_J1 93 %. The same walk policy without the
item on this build (crab-hang2-walk-claws-up-smooth2-s0, `robogym eval`, 16 worlds a command, 10 s): forward 98 %, half
119 %, backward 104 %, sideways 93 % and 107 %, turning 100 % and 101 %, the worst servo RM_J1 82 %. So it walks with the
item about as it walks without, but for turning right (80 %).

A flaw this run trained with: the right claw's pad (the finger's tip cap, a foot) read as on the ground whenever it
touched the item, so `lifted_contact` (about -1 a step) and `slip` priced holding it, and the evaluation's foot table
shows RF_claw_pad down 100 % of the walk. Fixed (the holding claw's feet count floor contact only: scene.HeldItem,
Env._read) for the runs below.

**crab-hang2-grasp-carry-v3-s0** (400 more iterations from v2 with the fix; the policy to use). Full evaluation, 32
worlds: placed, gripped and held at the end 32 of 32, no drops, no falls; the item 4.7-7.5 mm from the grip point; the
finger at 0.36-0.53 of its rating (RMS; v2 0.48-0.66); tracking forward 89 %, half 113 %, backward 103 %, sideways 83 %
and 92 %, turning 97 % and 84 % (v2: 97, 103, 99, 91, 97, 96, 80; four worlds a command, so differences of this size
are within the spread). Servos walking: RM_J2 88 %, LM_J2 87 %, RM_J0 82 %, RM_J1 77 %; through the hand-over LM_J0
122 %, RM_J1 99 %, LM_J1 98 %, LM_J2 92 % (v2 106 % at most). The right claw's pad now reads 0 % on the ground. Its
policy.json carries the stage keys and poses, for a runtime on the robot to compute the reference.

What works: the hand-over itself (no drop in 64 evaluated hand-overs over the two runs, each followed by 14 s of
walking), the light grip, walking with the item at 83-113 % of each command. What does not, or is not shown:

- The middle legs' hips carry the hand-over: LM_J0 (the left middle leg's yaw) at 106-122 % of its rating, RMS over
  the 5.8 s of offering and gripping, standing in the wide stance with the arm out. A comparison, not a verdict (the
  servo budget is the spec's 6 V rating, and the user distrusts the ratings), but the highest load the crab sees here.
- One item (25 g, 14 mm handle), one way of handing it over (crosswise into the open claw), the right claw only.
- The person's timing is the schedule's; an operator who gives the grip before the item is in gets an empty claw that
  walks.
- Not on hardware: the claw's TPU and PLA frictions, the item's mass and the person's compliance are estimates.

**grasp-seek** (taking it itself). Runs, all one seed:

- crab-hang2-grasp-seek-s0 (from grasp-carry-v2 at iteration 400, widened by the camera's five inputs; no reflex;
  stopped at 375): it learned to bring the open claw near the item (2.6 cm from the grip point on average) but never
  shut it (grip 0.5 % of steps): shutting from the open reference takes -2 units of finger action, eight times its
  exploration noise, and keeping it open was paid (grip_open). Hence the reflex.
- crab-hang2-grasp-seek-reflex-s0 (with the reflex; stopped at 225, before the contact fix, no checkpoint kept: the
  trainer then saved only on Ctrl-C, fixed since): grip in about 55 % of steps.
- crab-hang2-grasp-seek-v2-s0 (with the reflex and the contact fix, from seek-s0's checkpoint; stopped at 600 of 1000
  once it had stopped improving: grip 0.35-0.45 and held 0.2 of steps from iteration 100 on, 16-32 % of episodes ending
  in a drop). Full evaluation at iteration 600, 72 worlds (the item at the box's centre and 8 corners, one walking
  command per 9): it took the item in 15 of 72 (21 %), 2.1-8.9 s after the command (mean per command), and dropped none
  of those; the walk could not be judged (the walking window starts at 7.5 s and most worlds never had the item; 0-20 %
  tracking); through the reach RM_J1 at 162 % and LM_J1 at 120 % of their ratings (RMS), against 96-99 % in grasp-carry.

With the reach left to the policy, then, it takes the item about one time in five.

**The reach as the reference** ([stages.reach]). With no policy at all (a zero action: the reference alone; the full
evaluation, 72 worlds): the crab took the item itself in 50 of 72 worlds (69 %, 3.1-3.9 s after the command, the mean
per command) and still held it at the end in 40 (10 dropped; it squeezes at 2.1-2.5 times the finger's rating, RMS);
no walking, as a zero action does not walk. With the carry stage holding the reach's end first (a "here" key; going
back by the offer pose had moved the arm up to 0.3 rad in 0.35 s with the item gripped anywhere on it): 50 taken, 44
held, 6 dropped. By where the item was held (8 worlds each; x ahead, y left, z up, - and + the box's ends): the centre
8, x- y- z+ 8, x- y+ z+ 8, x+ y- z- 5, x+ y- z+ 7, x+ y+ z- 6, x+ y+ z+ 8, and the two near lower corners (x- z-) 0. Why
those two fail has not been looked into.

**Fine-tunes on top of it** (all from crab-hang2-grasp-carry-v3-s0 widened by the camera's inputs, one seed each):

- crab-hang2-grasp-seek-reach-s0 (stopped at 229): grip and held per step fell from iteration 25 on (grip 0.77 -> 0.65,
  held 0.58 -> 0.34); the quick evaluation at 200 took the item in 3 of 8 worlds.
- crab-hang2-grasp-seek-reach-here-s0 (the "here" key; stopped at 267): the same fall; 4 of 8 at 200.
- crab-hang2-grasp-seek-reach-timed-s0 (and an item not taken within 5 s ends a training episode as failed, since
  standing still paid about as well as taking it and risking a drop; stopped at 373): 5 of 8 at 200, then up to 88 % of
  training episodes ending early. Full evaluation of the policy it stopped with (373; the report's "iteration" says 200,
  its last evaluation's), against the task as it trained (grasp-seek without `scripted`): took 8 of 72 (the centre only),
  held 3.
- crab-hang2-grasp-seek-reach-tracked-s0 (and the right arm held to its reaching reference by the style term; the first
  try crashed at iteration 25 on a NaN world, fixed: Env._track_focus; 600 iterations): style stayed at 0.84, yet grip
  and held fell as before. Full evaluation at 600, against the task as it trained: took 23 of 72 (the centre 8, the upper
  corners 3-4 each, the lower ones none), held 20, 3 dropped.

Every fine-tune that acted during the take took the item less often than the reference alone, and the trend in each was
down. Why was not found: not the right arm leaving the reference (tracked-s0 held it there), not the drops alone (a
local check of timed-s0 at 200: 3 drops in 37 takes, all late in the walk). So the take is now scripted ([stages]
scripted: the policy's actions are zero while taking) and the policy carries.

**crab-hang2-grasp-seek-adopt-v3** (`robogym adopt`: crab-hang2-grasp-carry-v3-s0's network for grasp-seek, widened,
untrained here; the take scripted). Full evaluation, 72 worlds: took the item itself in 50 of 72 (69 %), still held at
the end in 42 (58 %), 8 dropped (3 of the worlds told to walk backward, 3 sideways to the left, 2 to turn right); no falls. Tracking over
all worlds 55-67 % of each command (the third that never took the item stands, its walking commands gated to zero, so a
carrying crab walks at about its full command). By position as the reference alone: the centre 8 of 8, the near lower
corners 0 of 16. The finger at 0.72-1.01 of its rating (RMS) while holding; the worst servo walking LM_J2 76 %,
through the take LM_J1 95 %. In Robot Studio: the take skill (L).

**On our own servo fit** (`hd1910/m5-bench`, 2026-11-27; the frozen design of 2026-10-21, 72 worlds, one seed each;
the first two rows are the hardware session's test, the task as it is today):

| Policy | servo model | took it | held at the end | dropped | worst servo (RMS) |
|---|---|---|---|---|---|
| grasp-seek-adopt-v3 | m6 | 48 of 72 | 35 (48.6 %) | 13 | RM_J1 77 % |
| grasp-seek-adopt-v3 | m5-bench | 48 | 31 (43.1 %) | 18 | RM_J1 78 % |
| grasp-seek-adopt-v3-m5 (grasp-carry-v3 fine-tuned on grasp-carry with m5-bench, 400 iterations, then adopted) | m5-bench | 48 | 31 (43.1 %) | 18 | RM_J1 78 % |
| grasp-seek-carry-m5-s0 (that network fine-tuned on grasp-seek itself, the take scripted, 400 iterations) | m5-bench | 48 | 33 (45.8 %) | 16 | RM_J1 107 % |

Neither fine-tune recovers the five drops, and the second walks worse with the item (told to walk forward it held 1 of
9; its last training evaluation tracked forward, backward and sideways-right commands at 0 %) at a higher servo load,
as every earlier fine-tune of this task did. The carry policy itself is not what the servo model hurt: on grasp-carry
(the item handed over) the fine-tuned network holds 8 of 8 on m5-bench. What is taken is the scripted reach's doing
(48 of 72 in every row), and the drops follow where on the item that reach shut. grasp-seek-adopt-v3 stays the
skill's run.

**Where the drops come from** (2026-12-01; the same design and worlds, every hand-over traced; no training, the take
being scripted). Two things, neither the carry policy:

- *The arm does not reach the whole box.* With the camera exact and the claw kept open, the reach ends 8-24 mm off
  the item at every corner, the joints on their reference and the reference on the table: the reach table's own
  leftover over this box is 2-3 mm only at x 0.20-0.22 m, 8.5 mm at 0.234, 13 mm at 0.187 (6 mm on today's design) and
  about 20 mm in the lowest layer (the note in the task file, 14 mm at worst, no longer holds). At the far side and
  the centre the claw therefore shuts with the item 9-17 mm toward the jaws' tips from the grip point (finger at
  0.157 rad instead of 0.115). Held there it creeps toward the tips at 2-4 mm/s while the crab walks and leaves
  after 8-16 s: all 13 drops on m6, 15 of 18 on m5-bench. Taken within 5 mm of the grip point, it was never dropped
  on either model. The near lower corners are not taken at all (the claw stays 2 cm above the item).
- *The near, left, upper corner starts inside the open finger* (3 of m5-bench's 18): the item appears touching the
  finger of the offer pose (0.8 N on m6); on m5-bench the arm sits a few mm elsewhere, the item starts in the finger
  (a contact of 1460 N), both jaws count as pressing and the hand lets go. An artefact of where the item appears.

The other two of m5-bench's five extra drops are the first kind, finishing before the 20 s ran out. Letting the claw
turn more in the reach (turn_weight 0.005, 0) took fewer (35 of 72). With the box cut to what the arm reaches
(x to 0.215 m, z from 0.105 m, not adopted: the box is the task's statement of where a person may hold it) the take
goes from 48 to 72 of 72 on m6 and 71 on m5-bench, held 62 and 57, dropped 10 and 15 (still the far side), the
finger's servo at 1.4 of its rating.

**Trying them in Robot Studio** (Snappy v1, Policies; 2026-11-04). The knife is drawn in amber; while the person holds
it, a marker shows their fingers on its far end (the simulation's hand is a weld at its centre). K, the grasp
(grasp-carry): 1 offer, and the person puts it between the open jaws; 2 grip; the person lets go 0.5-1 s later. L, the
take (grasp-seek): the person holds it out about a second after the take starts, at the spot the Item panel sets
(ahead, right, up, turn, in the crab's frame where it stands; the outline shows it before the hand-over). The spot starts
at the box's centre; the panel marks the trained box and allows spots outside it (the evaluation's near lower corners,
where the take missed, are ahead 18 cm and up 9 cm, right 3 or 7.5 cm). I hands over a new item from where the robot is, and
the first command starts again.
