# robot-gym

Train and vet reinforcement-learning policies for any servo-driven robot, before it is built.

A robot is a MuJoCo model plus a short manifest. A task is a file of command
ranges and reward weights. Any robot runs with any task:

```bash
uv run robogym train --robot crab-mini --task walk
```

The policy interface follows the Microduck's, for any number of joints: body
sense and a command in, joint position targets out, at 50 Hz, exported as ONNX.

## Quick start

In robot-lab the environment is at the repository root (`uv sync` there); from this folder use
`../.venv/bin/robogym` wherever this page says `uv run robogym`.

```bash
uv sync --extra dev
```

```bash
uv run robogym check crab-mini
```

```bash
uv run robogym train --robot crab-mini --task walk
```

```bash
uv run robogym eval runs/crab-mini-walk --video
```

The simulator is MuJoCo. On a laptop it steps about a thousand worlds in
parallel on the CPU; on an NVIDIA GPU it uses MuJoCo Warp, the engine the
official Microduck trainer is built on. Robots, tasks and policies are the same
on both.

`robogym adopt runs/<a> --task <t> --run runs/<b>` makes a run of task t from run a's network, unchanged: widened with
zero weights if t appends inputs to a's, exported for t and evaluated (grasp-seek's carrying is grasp-carry's policy so).

## Watching a run

```bash
uv run robogym serve
```

Opens a dashboard on http://localhost:8100 with every run in `runs/`: progress,
training curves, each reward term, the latest evaluation, servo loads against
their rating, and a clip from every evaluation. The clip has two views: one
robot with exploration noise off (what the policy really does), and nine of the
training worlds side by side, each with its own command. Runs can be started and
stopped from the page.

## Training on a GPU machine

Freeze the design into a folder that can be copied anywhere, so a remote run
does not depend on the design's own directory:

```bash
uv run robogym bundle crab-mini
```

On the GPU machine, install with the `gpu` extra and train:

```bash
robogym train --robot bundles/crab-mini/crab-mini.toml --task walk --backend gpu --worlds 4096 --no-clips
```

To continue a finished run, pass `--resume runs/<name>/model.pt`: it picks up
the step size and optimiser state the earlier run ended with.

Then mirror it into the dashboard on your own machine, which also films the
clips locally:

```bash
uv run robogym follow gpu-host:/path/to/robot-gym/runs/crab-mini-walk
```

A 22-servo robot runs at about 20,000 control steps a second on a laptop's CPU and
100,000 to 240,000 on one GPU, using about 1.5 GB of GPU memory at 4,096 worlds.

On the GPU the whole environment stays on the device: observations, rewards,
commands and resets are the same code as on the CPU, run over torch tensors that
are views of MuJoCo Warp's state ([`robogym/xp.py`](robogym/xp.py)), so a control
step never copies the batch to the host. `robogym check <robot> --backend gpu`
times it (Mico, 4,096 worlds, one GPU: 138,000 control steps/s with a task's
observations and rewards, 180,000 for the physics alone; 95,000 training, against
72,000-75,000 when every step went through the host). `--mem-fraction` (or the
remote profile's share) caps a run's share of a shared GPU's memory.

Rewards can be scaled before the returns are computed (`--reward-scale`, Brax's
`reward_scaling`; Mico's GPU trainer uses 0.015). Actor and critic share one
gradient-norm clip, and with returns in the hundreds the critic's gradient fills
it: on Mico's walk its norm was 64-650 against the actor's 0.3-0.5, so the clip
scaled the policy's gradient by a factor that changed tenfold from one minibatch
to the next. The history records both norms (`grad_actor`, `grad_critic`).

The default PyTorch and Warp wheels need NVIDIA driver 580 or newer. On an older
driver, install the CUDA 12 builds instead (`torch` from the `cu128` index, and
the `+cu12` Warp wheel from NVIDIA's GitHub releases), then run `robogym` from
the environment directly, not through `uv run`, which would put the default
builds back.

## Adding a robot

1. Have a MuJoCo model (MJCF) of it with a free-floating base and one position
   servo per driven joint. `crab-bot` generates one.
2. Draft a manifest from the model, then correct it:

   ```bash
   uv run robogym init path/to/robot.xml --name my-robot > robots/my-robot.toml
   ```

3. Fill in the servo figures from the datasheet of the part you will order.

The manifest ([`robots/crab-mini.toml`](robots/crab-mini.toml)) says what a model file cannot:

| Field | Meaning |
| --- | --- |
| `mjcf` | Path to the model. Read in place, never edited: regenerate the design and the gym sees the new one. |
| `base_body`, `imu_site` | The body that carries the IMU, and where on it. |
| `feet` | The geoms meant to touch the ground: names, patterns (`*_foot`), or `class:foot` for every geom of that class. |
| `home` | The standing pose: joint angles inline, or a file and key to read them from. |
| `[home_override]` | Optional. Joints whose standing angle should differ from the design's, to try another stance without touching the design's files ([`crab-mini-clawsdown`](robots/crab-mini-clawsdown.toml)). |
| `self_collision` | Optional. Let limbs collide with each other and the floor. Design files made for simulation often collide only their feet; then a policy is free to swing one leg through another, and trained crab-mini policies did so in 37-73% of moments. |
| `visuals` | Optional. A folder of coloured meshes, one `<body>.glb` per body, as most CAD exports produce. Clips are drawn with them; the simulated model is untouched. |
| `[servo]` | Rated torque, stall torque and no-load speed. Used for vetting and to penalise overworking the servos. With `model = "bam"` and `bam = "xl330/m6"` or `"hd1910/m6"`, a measured servo model ([`robogym/bam.py`](robogym/bam.py)) drives the joints. |
| `[mass]` | Optional. `add_g = { body = grams }`: grams added to bodies (a heavier servo than the design's, say), mass and inertia scaled together; the model file is untouched. |
| `[control]` | Physics step, control rate, how far one unit of action moves a joint, and how much each action is smoothed. |
| `[contacts]` | Optional. Named groups of geoms (`head = ["head_collision"]`) whose touching the floor a task can test (`[termination] floor_contact`). |
| `[references.<name>]` | Optional. A reference motion of this robot (`file`: qpos per control step, `make`: the command that makes it) for tasks that track one. The file records the model it was made for and is refused for any other. |

Every run records a fingerprint of the model file. Evaluating an old policy
after the design has changed says so.

## Tasks

A task ([`tasks/walk.toml`](tasks/walk.toml)) picks reward terms by name and weights them.
Speeds and lengths are in units of the robot's standing height, so one task
file fits a crab 8 cm tall and a biped 25 cm tall.

| Task | What it asks |
| --- | --- |
| `walk-biped`, `walk-biped-uniform` | Mico's walk for a biped: gait clock, contact phase and legged_gym's air time; `-uniform` draws commands as Mico's trainer does |
| `getup-biped` | Get up from lying on the floor or sitting by tracking the robot's get-up reference motion (Mico's getup task) |
| `posture-biped` | Sit down or stand up as a goal input says, switched every few seconds (Mico's posture task) |
| `getup` | Get up from lying on the back or a side (or fallen any way), without a reference motion: rewards for the up axis, then height, pose and standing; the crabs |
| `walk-claws-up` | `walk-v4-still` on four legs, the claws held up in the task's own pose (`[home]`); any arm touching the floor ends the episode |
| `walk-terrain` | `walk-v4-still` over a height field of bands: rough ground, steps up and down, 10 and 15 degree ramps |
| `reach-grasp` | Reach a small box with one claw and close on it, standing (`[object]`) |
| `grasp-carry` | Take an item a person hands over in the right claw on two commands (offer, grip), then walk with it raised (`[item]`, `[stages]`; [docs/grasp.md](docs/grasp.md)) |
| `grasp-seek` | The same, but the crab takes the item itself from a person's hand ahead of it, seen by its face camera (`[camera]`: positions with the camera's noise, rate, latency and field of view): the arm reaches by an inverse-kinematics table ([robogym/reach.py](robogym/reach.py), `[stages.reach]`), a reflex shuts the claw, the take is scripted and the policy carries (`robogym adopt` gives it grasp-carry's policy) |
| `follow-target` | Walk forward after a spot on the floor that leads the robot (a laser dot): the policy is shown the spot in place of a command while it is in the camera's view (`[target]`); the rewards track a forward-and-turn command worked out from it; evaluated on led paths (`evaluate_follow`) |
| `pirouette` | Turn on the spot with the claws up, commands up to 2.5 rad/s; a fine-tune of `walk-claws-up-smooth2`. Not in use: it reads as plain rotation |
| `expressive` | Perform style moves standing, chosen by a move input: a claw wave and a dance (`[[style.move]]`) |
| `arms-up-swing` | Stand on four legs with both arms raised (`walk-claws-up`'s pose), swinging them side to side overhead (`[[style.move]]`) |
| `crab-dance` | Sway and bounce side to side on four legs while both claws wave overhead (`[[style.move]]`) |
| `climb-step` | Walk forward up and down 2.5-4 cm steps (`[terrain]`, one band of steps); fine-tuned from `walk-terrain` |
| `walk-v4-still-straight`, `walk-claws-up-straight` | The same walks with `track_turn` five times heavier, to hold heading while walking straight; fine-tunes |
| `climb-step-straight` | `climb-step` with heavier `track_turn` and `heat`; a fine-tune that collapsed on the HD-1910 hanging-hip crab |
| `walk-v4-still` | `walk-v4`, standing still when told to stand |
| `walk-v3` | `walk-v2`, with 40% of commands aimed at whichever direction is currently tracked worst |
| `walk-v2` | Follow a commanded forward, sideways and turning speed, staying near the standing pose and without dragging feet |
| `walk` | The first version of the same. Kept for comparison: it lets a robot scoot (see below) |
| `stand` | Hold the standing pose and take shoves |

Reward terms live in [`robogym/tasks.py`](robogym/tasks.py). A new one is a function
of a few lines; a new task is a new TOML file.

A policy does whatever the rewards leave open. Trained on `walk`, crab-mini
walked forward but moved backward by locking its rear legs against their end
stops and scrubbing its claws along the floor. Tracking looked acceptable (69%);
the clip and the per-foot slip did not. `walk-v2` prices that: a `pose` term
that keeps joints near the standing pose while moving (the Microduck's task has
the same), heavier slip, joint-limit and tilt penalties, and backward commands
as common as forward ones. Read the clips and the servo and foot tables, not
only the tracking figure.

Commands drawn evenly from their ranges leave each run with one direction
behind the rest, a different one each time: whichever it learned last. A task
can set `focus_share` to aim part of its commands straight along one direction,
picked in proportion to how badly training is tracking it at that moment.

Three more things keep a policy from "walking" by shaking, which is what a legged
robot with stiff servos learns first if nothing stops it:

- **Smoothed actions.** Each action is blended into the last (`action_filter`),
  so joint targets cannot jump 50 times a second.
- **A gait clock.** A task can give the policy a steady rhythm to step to
  (`clock_hz`), as the Microduck's does.
- **Fading exploration noise.** Training starts with large random variation in
  the actions and narrows it (`--init-std`, `--final-std`), so the gait has to
  work without the noise by the end. Evaluations always run with noise off.

### Start states, reference motions, goals

A task's `[start]` table says where episodes begin and how often: `home` (the
standing pose), `fallen` (lying on the floor: a bank of poses made by dropping
the robot, kept in `cache/` under the robot's physics hash and made again when
the design or the way it is simulated changes), a pose the model names (a
keyframe, such as Mico's `sit`), or `reference` (a random point of the task's
reference motion). `[reference]` names the robot's motion to follow
(`track_pose`, `track_height`, `track_orientation`; straying from it ends the
episode after a grace time), and its progress is an input. `[goals]` lists poses
the goal input chooses between (`goal_pose`, `goal_height`, `goal_orientation`).
`[action]` gives a task its own action scale, clip and filter (getting up moves
every joint by up to 2 rad around home). See
[`robogym/starts.py`](robogym/starts.py) and [`tasks/getup-biped.toml`](tasks/getup-biped.toml).

### Scenes, a task's own pose, moves

A task can change the world and the pose it works about, never the design's files ([`robogym/scene.py`](robogym/scene.py)):
`[terrain]` lays a height field of bands (flat, rough, steps, ramps) and starts episodes on it, the height terms and the
termination then measuring from the ground under the base; `[object]` puts a box beside the robot at every start, its
position from the base an input, with a grasp point between each claw's jaws and a touch sensor on each finger;
`[contacts]` adds the task's own floor-contact groups (`"subtree:LF_shoulder_link"`: a whole arm). `[item]` puts an
item in a person's hand (a mocap body it is softly welded to) for a claw to take; the claw meets it only through convex
pieces cut from its own parts (read by name from the manifest's glTF `visuals`), since one hull per link fills the jaws;
`[stages]` are an operator's commands (an index input), each moving the joints' reference through its keys, the actions
and the observed joint positions about that reference; `[camera]` reports the item's position as a camera on the base
would. `[home]` holds
joints elsewhere than the robot's standing pose: actions, the observation, the pose terms and the start are then
about that pose. `[[style.move]]` lists motions performed at full amplitude, picked by a move input. The start kinds
`back`, `side_left` and `side_right` lie the robot down that way. Each of these tasks has an evaluation that suits it
(`evaluate_task`: per start pose, per terrain band, per box position, per move), always with the servo loads.

### Skills

[`robogym/skills.py`](robogym/skills.py) runs a walk, a getup and a posture
policy on one robot and switches between them (stand, walk, get up when down,
sit, stand up), each from its `policy.onnx` and `policy.json` alone; at a switch
the new policy takes over the same servo targets. `robogym skills --robot mico
--walk runs/<a> --getup runs/<b> --posture runs/<c>` runs Mico's scenario.

## What the evaluation tells you about the design

`robogym eval` drives the trained policy through fixed commands and reports:

- how closely each command is followed, and how often it falls
- for every servo: average load against its continuous rating, peak against
  stall, share of time over rating, and peak speed against no-load speed
- for every foot: share of time on the ground, and slip while down
- mechanical power and cost of transport

A design that only walks by overloading its servos shows up here, whatever the
policy looks like on video.

For a task with `[evaluate]` cases (getting up, sitting down) the report is
instead, per case, how often the robot reaches the state and holds it 0.4 s
(standing: upright, high, feet down, still; a pose: its height and joints), how
long that takes, and falls, from start poses that are the same for every trainer
(Mico's `scripts/vet.py` runs them in Mico's own env and reports through the
same `summarize_skill`).

## What is assumed, not measured

Nothing in this gym has been checked against hardware, because there is none
yet. Until a servo has been measured on a bench, treat results as a comparison
between designs, not a prediction of the real robot:

- **Servo behaviour.** Stiffness, damping, friction and rotor inertia come from
  the design's own model file, where they are marked as assumed. Servos are
  simulated as position controllers with a torque clamp: no speed-dependent
  torque, no backlash, no delay.
- **Contact.** Foot friction is a guess, and printed parts are rigid here.
- **Mass.** As good as the design's parts list.

To keep a policy from depending on those guesses, training varies foot
friction, servo gain, joint damping and joint friction by 15-40% between worlds
(and mass by 10%, on the CPU backend), and adds sensor noise and shoves.

## Layout

```
robogym/robot.py      manifest + model -> Robot (adds its sensors in memory only)
robogym/sim.py        many worlds in parallel on CPU (BAM's servos: vectorised over worlds, on threads)
robogym/warp_sim.py   the same on a GPU, through MuJoCo Warp, state kept on the device
robogym/xp.py         one array interface over numpy and torch, so the environment is written once
robogym/tasks.py      reward terms and the environment
robogym/starts.py     start states (pose banks) and reference motions
robogym/skills.py     several policies on one robot, with handovers
robogym/ppo.py        trainer, ONNX export
robogym/evaluate.py   vetting report and video
robogym/visuals.py    the design's coloured parts, for clips
robogym/server.py     dashboard
robots/               one manifest per robot
tasks/                one file per task
bundles/              frozen copies of a design, for training elsewhere
runs/                 training output
```

## Limits

- Position servos on hinge or slide joints only. A robot whose actuators pull
  tendons needs its actuator mapping added first.
- Terrain is one height field per task ([terrain]); a policy walks it blind (no height scan). MuJoCo Warp steps the
  HD-1910 crab on it at about a fifth of its rate on the flat.
- Collisions between limbs use each mesh's convex hull, which fills in hollows: a
  claw's open jaws collide as if closed.
- One GPU per run.
