# Crab HD-1910: spec

The 22-joint crab rebuilt on the Feetech HD-1910-C001 (2026-10-16), with the electronics set it shares with Mico
(`parts/ELECTRONICS.md`). A4's layout is the starting point; the Mini's limbs are the model for the joints.

- **Purpose**: as the Mini: walk in every direction, turn, use the two claws as front feet and to grip, look at people.
- **Joints**: 22 (four 3-joint legs, two 5-joint claw arms), laid out and named as the Mini's, so the gym's crab tasks
  run unchanged.
- **Actuators**: 22 x HD-1910-C001 straight off the 2S pack (8.4 V full, 7.4 V nominal, 6.6 V software cut-off):
  1.47 N m stall and 0.36 N m rated at 7.4 V, 0.29 N m rated at 6 V. The torque budget, the one hard constraint, uses
  the 6 V rating so that it holds on a tired pack:
  - standing on all six supports: every servo under 35 % of 0.29 N m (draft 1 reached 39 %; the user accepted that on
    2026-10-16, since the tripods, the harder case, stay inside their budget);
  - standing on a tripod (one gait group lifted): every servo under 50 % of 0.29 N m;
  - walking (gym walk-v3 with Feetech's BAM model): worst-joint RMS under 70 % of 0.29 N m.
- **Joints, mechanically**: every joint past the body is a two-sided yoke over a servo's horn and rear disc (no
  bearings), as on the Mini; each limb is centred on the joint above it; the pincer's two jaws are centred on the claw
  servo. Two servos that follow each other (thigh, forearm) ride end to end in one rounded shell. The three yaws and
  the arm roll bolt to their horn alone, as on the Mini.
- **Printed parts**: PLA Basic, minimally complex: a few smooth shells over the servos and simple yokes, after Pollen's
  Microduck; servo cases are the structure. Every printed part fits the P1S and prints without support where it can.
- **Cables**: daisy-chained, one chain per limb from the hub (body servo, then limb servo to limb servo); every plug
  in a cable bay of a shell; each joint crossed close to its axis.
- **Electronics**: the shared set (`parts/ELECTRONICS.md`): Hiwonder 2S 2200 mAh pack (its own protection board, and a
  software cut-off; the user, 2026-10-19), passive hub (six sockets), Waveshare Bus Servo Adapter (A), Hobbywing UBEC 3A for the computer, a
  Raspberry Pi with a proto bonnet carrying the IMU and amplifier, Camera Module 3 Wide, DualEye eyes, two microphones,
  a 20 mm speaker. The computer is a **Pi 3 A+** (65 x 56; the user, 2026-10-19), and the body is drawn round it.
- **Size and mass**: free; the torque budget sets them. Target about 1.2 kg with the electronics.
- **Budget (soft)**: parts at EU prices; the 22 servos about EUR 425 (two Feetech 15-packs on AliExpress, 2026-10-16).
- **Behaviours to train**: as the Mini (gym tasks stand, walk-v3).
- **Decided 2026-10-16 (the user)**: the thigh and forearm carry two servos end to end; the body widened 5 mm a side
  so every plug and cable stays inside the shell; the bus adapter on the top plate, the hub's sockets facing forward.
- **Open**: how the servo pairs are held (full shell, bare plates, plates with a top cover, or plates with lips that make
  an open cable channel: `analysis/holders.py`, `analysis/wiring_views.py`); the rear disc's load rating
  (Feetech publishes none: check one in hand); the corner holes' depth and thread (self-tapping, by their size).
