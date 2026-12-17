# Crab Bot Mini: design and checks

**Verdict:** the 22-joint crab holds up on paper at about 60% size. It weighs **0.94 kg**, stands 14 cm tall and costs about **€1,130** in parts, €864 of which is the servos. Standing loads its worst servo to **26%** of its continuous rating, and the worst moments of walking to **45–57%**. Every joint's parts clear each other over its design range, give or take 0.05 rad on the wrist. These are static checks: a walking gait has not been simulated, and it will not jump.

## Three builds compared

| | Crab Bot (full) | Crab Bot Lite | **Crab Bot Mini** |
|---|---|---|---|
| Joints | 22 | 18 | **22** |
| Servos | 22 × STS3215, 55 g | 16 × STS3215 + 2 × SCS0009 | **22 × STS3032, 20.6 g** |
| Servo mass in total | 1,210 g | 906 g | **453 g** |
| Mass | 2.41 kg | 1.74 kg | **0.94 kg** |
| Standing size (L × W × H) | 372 × 431 × 220 mm | 295 × 405 × 227 mm | **235 × 236 × 140 mm** |
| Leg length, hip to toe | 237 mm | 237 mm | **143 mm** |
| Parts cost (EU) | ~€1,050 | ~€810 | **~€1,130** |
| Standing load, worst joint | 0.48 N·m | 0.19 N·m | **0.038 N·m** |
| Joint speed, no load | 4.7 rad/s | 4.7 rad/s | **11.6 rad/s** |

Smaller is not cheaper: a 20 g bus servo with a full-turn encoder costs €39, against €26 for the 55 g one.

## The servo: Feetech STS3032-C036

Figures from the maker's spec sheet (edition A/0, 12 Jan 2024), which I read in full:

- **20.6 g**, aluminium case, steel and copper gears, coreless motor.
- **At 6 V:** 0.44 N·m stall (4.5 kg·cm), **0.147 N·m rated** (1.5 kg·cm), 111 rpm with no load.
- **Full-turn magnetic encoder**, 4,096 steps, no end stops. This is what lets the arm roll through 352°.
- **Output on both sides:** a horn disc and an idler disc on one axis, 33.15 mm apart. Every joint here is a yoke bolted to both.
- **Limits to design around:**
  - Supply 4 to 7.4 V. A full 2S pack is 8.4 V, so the servos need a 6 V regulator.
  - It cuts out after 2 s above 80% of stall.
  - The plug is 1.25 mm pitch, not the 2.54 mm of the larger Feetech servos.

I also looked at the Dynamixel XL330-M288-T (18 g, 0.52 N·m stall, about €40). Its case and gears are plastic and its maker's page gives no rated torque, so the Feetech won. That first comparison weighed only the mechanics; [servo_choice.md](servo_choice.md) (2026-10-14) adds control, measured actuator models, and torque-capped training.

## How it is put together

- **Thigh and forearm are two servos back to back** inside one printed sleeve. The servos slide in and screw to ribs by their flanges. 36 mm between the two axes is the least this allows, and it is exactly 60% of the full build's thigh.
- **Coxa, calf, palm and finger are yokes.** Each bolts to both discs of the servo it turns on, so no joint hangs off one side.
- **The six body servos are the chassis.** Two 2 mm plates screw to their flanges and the servos space them 21.5 mm apart, which is just enough for two 18650 cells.
- **Hip spacing is wider than a straight 60% copy** (41.6 mm instead of 34.8 mm). The servo is 33 mm deep, so a leg is 38 mm wide. At a pure 60% the hip plates overlapped.
- **Pincers:** the claw servo sits in a sleeve in the palm. The fixed jaw grows out of that sleeve, the moving jaw wraps round it. The fixed jaw carries TPU grip ribs and a TPU tip cap.

## Standing and walking loads

Each case is a static hold in MuJoCo at the worst moment: the limbs that would be in the air are raised 6 mm and the model settles on the rest.

| Case | Worst joint | Torque | Share of rated (0.147 N·m) | Share of stall |
|---|---|---|---|---|
| Standing on all six | claw roll | 0.038 N·m | **26%** | 9% |
| Crawl, one leg in the air | claw roll | 0.066 N·m | **45%** | 15% |
| Crawl, one claw in the air | claw roll | 0.057 N·m | **39%** | 13% |
| Both claws in the air, free to grip | middle knee | 0.074 N·m | **50%** | 17% |
| Tripod, three in the air | claw roll | 0.083 N·m | **57%** | 19% |

- **The first draft of this page said 86% of rated just to stand. That number was real, and it came from the pose, not the robot.** The first pose put each foot 5 cm outboard of its hip-lift axis and hung the claws sideways off their roll joints, which is too much for servos of this size.
- **What changed:**
  - Legs stand taller: thigh 0.15 rad above level, knee at −1.95 rad. The foot now sits between the hip-lift axis and the knee, so the two share the load.
  - Middle legs point 0.45 rad forward, so the rear legs take a real share.
  - Claws stand on their capped tips with the palm nearly vertical, so more of the load runs down the claw and less across the roll joint.
- **On a slippery floor** (friction 0.3 instead of 0.9) the numbers move by 3 points at most.
- **What these numbers leave out:** accelerations, foot impacts, and the 142 g of the mass that is estimated. A gait has not been trained or simulated. Treat 57% as the floor for a tripod walk, not the ceiling.
- **Why the pose matters this much.** One newton pushing up on a foot or claw tip costs these joint torques:

  | | First pose | This pose |
  |---|---|---|
  | Leg: hip-lift / knee | 51 / 20 mN·m | 19 / 17 mN·m |
  | Claw: roll / elbow | 89 / 3 mN·m | 38 / 40 mN·m |

- **The claw is still the weak link as a foot,** at about twice a leg's torque per newton. A crawl, which keeps five contacts down, is the safer gait.

## Range of motion

- **At the joint itself:** 18 of 22 joints clear over their whole design range.
  - The wrists stop at 2.05 rad instead of 2.10.
  - The claws close at 0 rad instead of +0.1, because that is where the jaw tips meet.
- **From the standing pose, with every other limb in place:** the joints keep 85% of their design range on average.
  - The tightest is the shoulder yaw at 42%: sweeping back, the arm meets the middle leg.
  - Hip yaw keeps 74% (middle) and 84% (rear) before neighbouring hips touch.
- **This check is stricter than the one behind the full and Lite builds.** It tests every pair of links, including the two that share a joint. The older builds skipped those pairs, so their range figures may be optimistic.

## The look

- **Body:** a domed pebble over a black lower band, 146 × 109 × 50 mm.
- **Face:** a black visor with two round 0.71-inch screens for eyes and the camera lens centred under them. Both eyes are real displays on one board.
- **Limbs:** light inner segments, coral calves and pincers. Calves taper to a TPU foot.
- **Colour is a filament choice.** Nothing in the design depends on it.

## Power

- **Pack:** two Molicel P28A cells in series, 20 Wh, between the body plates.
- **Servo rail:** a Hobbywing 10 A regulator set to 6 V feeds all 22 servos.
- **Standing draw:** about 1.5 A on the servo rail, 12 W in total. That is roughly 1.5 h on a charge. This is my estimate from the servo's torque constant (0.34 N·m per amp), not a measurement.

## What the claws can do

- **Hold:** with the arm straight out and level, the elbow sits at 26% of rated holding the arm alone.
- **Carry:** about 105 g mid-jaw within the continuous rating, about 390 g at stall.
- **Grip:** about 3.3 N at the jaw middle continuously, 9.8 N at stall.

## Known gaps

- **No jumping.** At 11.6 rad/s the legs can manage a hop of a few millimetres at most. That is my estimate from the no-load speed; I did not simulate it.
- **The servo is drawn from the maker's drawing,** not from a vendor 3D model. The eye spacing on the display board (27 mm) is assumed: the maker's page gives the board size but not the pitch.
- **Brackets have holes for the discs and flanges, but no cable routes, no screw bosses for the shell and no print orientation worked out.**
- **Servo stiffness, damping and rotor inertia in the simulation are assumed values.** Static torques do not depend on them; a walking simulation would.
- **Stock:** the servo shop had 6 on order when I checked, and 22 are needed. The Pi Zero 2 W was out of stock at both shops I opened.
- **142 g of the 941 g is estimated** (wiring, screws, small boards).
