# The Microduck's walking duty: a proven-safe line for the XL330

Pollen Robotics' Microduck walks on real ROBOTIS XL330s. Its production policy (`velstand.onnx`, v8; see
PROVENANCE.md) run in our simulator the way Pollen's own simulator runs it (`vet_velstand.py`) shows what those
servos sustain when the robot walks, on a 2S battery (6.5-8.2 V, 7.4 V nominal), firmware gain 200.

    cd gym && ../.venv/bin/python references/microduck/vet_velstand.py [--vin 7.4]

Eight worlds x 10 s per command (stand; forward 0.4 and 0.2 m/s; backward 0.4; sideways +-0.3; turn +-1.0 rad/s), the
first 1.5 s ignored, no falls in any run. RMS servo torque over all the walking commands together:

| Supply | Worst servo, walking (N m RMS) | Worst, standing | Tracking fwd / back / turn L / turn R | Falls |
|---|---|---|---|---|
| 6.5 V | 0.135 (right_knee) | 0.095 | 31% / 34% / 117% / 104% | 0 |
| 7.4 V (nominal) | 0.144 (right_knee) | 0.102 | 33% / 41% / 122% / 112% | 0 |
| 8.2 V | 0.153 (right_knee) | 0.107 | 35% / 45% / 124% / 115% | 0 |
| 7.4 V, all-collisions model | 0.134 (right_knee) | 0.103 | 38% / 45% / 88% / 73% | 0 |

## The line robogym uses

**XL330 continuous reference: 0.13 N m** (2026-10-15).
- It is the Microduck's walking duty (the knee, 0.144 N m RMS at 7.4 V; 0.135 at 6.5 V), less a small buffer
  (about 10% under nominal), set on the safe side as the user asked.
- Our replay walks forward at about a third of the commanded speed, so the robot's own duty is probably higher.
  That is a second margin on the safe side.
- It replaces 0.10 N m, ROBOTIS US's estimate of 20% of stall. The XL330 has no published continuous rating, and
  the proven robot runs 35-50% above that estimate.
- **It is a torque.** Heating follows current, and current follows torque at any supply voltage, so the same
  0.13 N m applies to a 5 V robot (Mico) and a 6 V one (the XL330 crab). Only the headroom to stall differs:
  0.13 N m is 17% of stall at 7.4 V, 22% at 6 V and 25% at 5 V.
- `heat_margin` is a share of this line. Mico stands at 0.117 N m (90% of it), so a margin below about 0.9 makes
  standing itself costly. Use about 1.0 on XL330 robots.
