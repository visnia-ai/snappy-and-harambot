# Servo choice for the Mini: STS3032-C036 or XL330-M288-T

Written 2026-10-14, after the user asked to rule out, for whichever servo we land on, (1) a servo that a trained
policy cannot drive because of some inherent limitation, and (2) a servo that cannot carry the robot. Sources are
listed at the end; anything not verified says so.

## The two servos

| | Feetech STS3032-C036 | ROBOTIS Dynamixel XL330-M288-T |
|---|---|---|
| Stall torque | 0.441 N·m at 6 V (1.2 A) | 0.52 N·m at 5 V (1.47 A); 0.60 at 6 V |
| Continuous | **0.147 N·m rated** at 6 V (Feetech) | **0.10 N·m, estimated** at 20 % of stall (ROBOTIS US); no rated figure |
| Motor | 0.343 N·m/A, 2.8 Ω, coreless | 0.35 N·m/A (ROBOTIS); 0.35-0.37 N·m/A, 2.5-3.5 Ω (BAM's fits) |
| No-load speed | 111 rpm at 6 V | 103 rpm at 5 V, 123 at 6 V |
| Gears, case | copper and steel, aluminium; ball bearings; backlash ≤ 0.5° | engineering plastic, plastic; backlash not given |
| Size, mass | 23 × 12 × 27.5 mm case, 19 mm over flanges; 20.6 g | 20 × 34 × 26 mm; 18 g |
| Second side | rear disc on the same axis, built in | idler from the FPX330-H101 hinge-frame set (idler + cap + M2.6 screw) |
| Supply | 4.8-6 V (4-7.4 V protection band) | 3.7-6 V, 5 V recommended |
| Modes | position, speed, open-loop PWM, step; **no current mode** | current, velocity, position, extended position, current-based position, PWM |
| Feedback | position (4096/rev), speed, load (PWM duty), voltage, temperature; a current register in the STS3215 map (not verified for the STS3032) | position (4096/rev), velocity, current (**measured at the supply input**, not the motor), PWM, voltage, temperature |
| Bus | TTL half-duplex, up to 1 Mbps; sync write; sync read "open to some servos" (not verified on the STS3032) | Protocol 2.0, up to 4 Mbps; sync/bulk read and write; fast sync read (one reply for all) |
| Overload | > 80 % of stall for 2 s: torque drops to 20 %; cleared by sending a new goal | torque off until the servo is rebooted (threshold not published) |
| Measured actuator model | **none anywhere** | BAM m1-m6 (Rhoban); Microduck walks on it at 50 Hz |
| Price (EU, 2026-10-14) | €39.25 (Eckstein) | €40.20 (Generation Robots) |

## 1. Can a trained policy drive it?

Nothing found rules out either for a 50 Hz policy that sends joint position targets, the way this gym trains:
both have a position mode with a settable P gain, 12-bit encoders, and a bus that carries 22 position writes and
reads well inside 20 ms on wire time (about 4 ms; my arithmetic, not a measurement).

The difference is how much is known. The XL330 has measured models (BAM) and a robot that walks on them
(Microduck). The STS3032 has none, and three of its details come from the STS3215's documentation instead of its
own: the register map (rustypot's STS3032 support says "Seems to be the same than STS3215. To be verified"), sync
read, and the firmware's rate limit on the goal position (which BAM measured on the STS3215). All three, and the
actuator model, can be settled with one servo on a bench: BAM's Feetech recording and fitting code drives STS servos.

## 2. Can it carry the robot?

The motors are nearly the same (about 0.35 N·m/A and 3 Ω), so at the same torque they heat about the same; the
STS3032's aluminium case sheds that heat better, and its gears are metal. The XL330 has about 20-35 % more stall
torque and, by its maker's own estimate, less continuous torque.

Demand, from the CAD-generated MuJoCo model (0.94 kg, standing pose, flat ground):

- **Standing still on one walking tripod** (gravity only): 0.077 N·m at the worst joint.
- **Walking** (walk-v3: forward, back, sideways, turning, standing; 4096 worlds, 1500 iterations, ~148 M steps
  each), retrained with every servo's torque capped:

| Run (torque cap) | Stand | Forward | Back | Side L/R | Turn L/R | Falls | Worst-joint RMS | Over the torque-speed line | Peak speed / no-load |
|---|---|---|---|---|---|---|---|---|---|
| none (stall 0.441) | 99 % | 103 % | 106 % | 119/120 % | 108/105 % | 0 | 0.126 N·m | 1.2 % of the time | 1.13 |
| STS3032 rated, 0.147 | 87 % | 101 % | 104 % | 104/101 % | 106/104 % | 0 | 0.101 N·m | 0.1 % | 0.81 |
| 20 % of stall, 0.09 | 99 % | 97 % | 95 % | 116/101 % | 92/107 % | 0 | 0.081 N·m | 0.0 % | 0.75 |

"Over the torque-speed line": the share of time the hardest-worked joint asks for more torque than a real servo
gives at that speed and full voltage (stall × (1 - speed / no-load speed), while driving). Tracking is the speed
achieved over the speed commanded. Torque-speed and speed figures are for the STS3032 at 6 V.

So the crab walks on flat ground with every servo held to 0.09 N·m, a fifth of the STS3032's stall torque and
below the XL330's estimated continuous torque, as well as it does with no cap. Its hardest-worked joint then
averages 0.081 N·m RMS: 55 % of the STS3032's rating, 81 % of the XL330's estimate. Torque is enough with either
servo; the STS3032 has the larger continuous margin.

## 3. The XL330 crab, trained the same way

`robots/crab-xl330` (2026-10-14/15) is the crab redesigned round the XL330, so that the comparison does not need a
bench. Its joints follow Pollen's Microduck: the case sits in a printed holder (two screws), a 16 × 22 × 4 bearing
round the horn sits in the holder's collar, and the driven part bolts to the horn (two screws). There is no idler.
The claws stand on their fixed jaws, so the claw servos carry none of the weight.

| | Mini (STS3032) | XL330 crab |
|---|---|---|
| Mass | 947 g | 988 g |
| Standing size | 235 × 236 × 140 mm | 219 × 217 × 155 mm |
| Screws | 140 | 104 |
| Joints keeping ≥ 60 % of their range at the standing pose | 20 of 22 | 16 of 22 |
| Servos (EU, 2026-10-14) | 22 × €39.25 = €864 | 22 × €40.20 = €884 |
| Extra parts | none (the rear disc is built in) | 22 × SMR2216-ZZ: AUD 256.95 per 10 at MBA (stainless; a cheaper bearing of the same size not looked for) |

**One thing had to be settled first: how the motor's back-EMF is simulated.** Pollen's fitted XL330 joint damping
(0.053 N·m·s/rad) is mostly the motor's back-EMF: stall over no-load speed is 0.60 / 12.9 = 0.047. The Mini's
model has only an assumed 0.01, and its back-EMF was checked after training, against the torque-speed line. The XL
crab's first runs used Pollen's value. Its capped run then lost half its forward and backward speed (48 % and 51 %),
because the cap limited the drive before the back-EMF was taken off it. Each pair below is trained on one
convention (`joint_damping` in the gym manifests).

**A. The Mini's convention.** Joint damping is 0.01. The back-EMF is checked afterwards: the share of time the
hardest-worked joint asks for more than stall × (1 − speed / no-load speed) while driving.

| Run (torque cap) | Stand | Fwd | Back | Side L/R | Turn L/R | Falls | Worst-joint RMS | of continuous | Over the line | Peak speed / no-load |
|---|---|---|---|---|---|---|---|---|---|---|
| Mini, none (0.441) | 99 % | 103 % | 106 % | 119/120 % | 108/105 % | 0 | 0.126 N·m | 86 % of 0.147 | 1.2 % | 1.13 |
| Mini, 0.09 | 99 % | 97 % | 95 % | 116/101 % | 92/107 % | 0 | 0.081 N·m | 55 % | 0 % | 0.75 |
| XL330 crab, none (0.60) | 98 % | 100 % | 92 % | 110/114 % | 102/106 % | 0 | 0.114 N·m | 114 % of 0.10 | 0.7 % | 0.79 |
| XL330 crab, 0.09 | 91 % | 81 % | 87 % | 116/97 % | 99/87 % | 0 | 0.083 N·m | 83 % | 0 % | 0.57 |

**B. Back-EMF in the simulator.** Joint damping is stall / no-load speed plus 0.01: 0.048 for the STS3032, and
Pollen's fit of 0.053 for the XL330. The RMS is of the torque that takes current: the drive minus the back-EMF.

| Run | Stand | Fwd | Back | Side L/R | Turn L/R | Falls | Worst-joint RMS | of continuous | Peak speed / no-load |
|---|---|---|---|---|---|---|---|---|---|
| Mini, no cap | 90 % | 108 % | 103 % | 106/108 % | 97/96 % | 0 | 0.119 N·m | 81 % of 0.147 | 0.61 |
| XL330 crab, no cap | 79 % | 99 % | 115 % | 91/111 % | 105/97 % | 0 | 0.116 N·m | 116 % of 0.10 | 0.72 |

So:

- **Neither servo shows a limit that stops a policy driving it.** Both crabs learn every commanded direction with no
  falls, uncapped and capped at 0.09 N·m, on both conventions.
- **They ask about the same torque.** The hardest joint needs 0.11-0.13 N·m RMS uncapped and 0.08 capped. That is
  81-86 % of the STS3032's rated 0.147 N·m, but 114-116 % of the XL330's estimated 0.10. An uncapped policy runs
  the XL330's hardest joint over its continuous estimate. Capped at 0.09, the XL330 crab still walks, a little less
  well than the capped Mini (forward 81 % against 97 %).
- **The STS3032 Mini keeps the larger torque margin.** The XL330 has a measured actuator model, current sensing and
  control, and 36 fewer screws. It also costs more once its bearings are counted.

The XL330 runs used a bundle cut before the last body fixes (electronics moved; 987 → 988 g; same standing pose).
At that pose its wrists sit within 5 % of a joint limit.

On 2026-10-15 the user rejected this XL330 crab's look (bulky limbs beside thin brackets); the servo choice is still
open, and concept sketches of other ways to dress the XL330 are in `robots/crab-xl330/concepts/`.

A third candidate, Feetech's HD-1910-C001 (the XL330's outline, about twice the STS3032's rated torque), is compared
in `servo_hd1910.md` (2026-10-15).

## What this does not cover yet

- The servo model in the simulator is assumed (stiffness, damping, friction), not measured. Retrain on a measured
  model before trusting any of this on hardware.
- Falls, getting up, claw payloads, slopes and rough ground.
- Heat over minutes: RMS torque against a continuous rating is the standard proxy, not a thermal simulation.
- One training seed per run; the differences of a few per cent in tracking are within what another seed could change.

## Sources

- Feetech STS3032-C036 spec, edition A/0, 2024-01-12: https://www.feetechrc.com/568388.html
- ROBOTIS XL330-M288-T: https://docs.robotis.com/docs/dxl/model_reference/x_series/xl_series/xl330-m288/ and
  https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/; rated-torque estimate: https://www.robotis.us/dynamixel-xl330-m288-t/
- FPX330-H101 hinge frame and idler set: https://www.generationrobots.com/en/403860-FPX330-H101-hinge-frame-and-idler-set-dynamixel-xl330.html
- Rhoban BAM (parameters for xl330 and feetech_sts3215_7_4V; no STS3032): https://github.com/Rhoban/bam
- Open Duck Mini (STS3215, BAM): https://github.com/apirrone/Open_Duck_Mini ; Microduck (XL330, BAM, 50 Hz):
  https://github.com/pollen-robotics/microduck
- STS3215 memory table (Waveshare ST3215 V3.7), used for the STS3032's registers: https://files.waveshare.com/upload/2/27/ST3215%20memory%20register%20map-EN.xls
- rustypot STS3032 support: https://github.com/pollen-robotics/rustypot/pull/113
- Training runs: gym/runs/lean-stall-s0, lean-rated-s0, lean-cap090-s0, lean-emf-s0 (manifests in
  gym/bundles/crab-lean/); xl-d010-stall-s0, xl-d010-cap090-s0, xl-stall-s0, xl-cap090-s0 (gym/bundles/crab-xl/)
- Pollen's fitted XL330 joint values: Microduck's robot_allcollisions.xml, class chosen_actuator
- SMR2216-ZZ price: https://minibearings.com.au/products/16x22x4-bearings-smr2216zz (2026-10-15)
