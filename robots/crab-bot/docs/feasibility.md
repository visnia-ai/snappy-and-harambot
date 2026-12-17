# Feasibility: Crab Bot full and Lite

**Verdict:** the Lite build weighs **1.74 kg** and costs about **€810** from EU shops, or about €645 plus import VAT with servos bought direct from China. It keeps the full build's four 3-joint legs, its claws-as-front-feet stance and its RK3576 processor. To get there, the claw arms go from 5 joints to 3, and a few electronics are downgraded.

## The two builds compared

| | Crab Bot (full) | **Crab Bot Lite** |
|---|---|---|
| Servos | 22 × STS3215, 55 g each | **16 × STS3215 + 2 × SCS0009** |
| Servo mass in total | 1,210 g | **906 g** |
| Claw arm joints | 5 | **3 (yaw, lift, claw)** |
| Mass | 2.41 kg | **1.74 kg** |
| Parts cost (EU) | ~€1,050 | **~€810** |
| Standing load, worst joint | 0.48 N·m | **0.19 N·m** (19% of rated) |
| Battery | 62 Wh (3S2P) | **31 Wh (3S1P)** |
| Mics / speakers | 4 / 2 | **2 / 1** |
| IMU | 9-axis BNO085 | **6-axis MPU-6050** |

## What changed, and what it cost

- **Claw arms: 5 joints to 3.** Arm roll and wrist pitch are gone, and the claw now runs on a 13 g SCS0009 instead of a 55 g STS3215.
  - *Saves:* 6 large servos, replaced by 2 small ones. The arms drop from 626 g to 227 g, and €133 comes off the price.
  - *Loses:* the claw can't twist or angle independently of the arm. It still yaws, lifts, opens and closes, waves, and doubles as a front foot.
  - *Bonus:* both claws now keep their full range without touching each other. The 5-joint version lost 65% of shoulder-yaw range.
- **Stance tuned in simulation.** Bending the knees 0.4 rad more puts each foot under its knee, and setting the claw pads 12 mm into the ground makes them carry their share. Together they cut the worst holding torque from 0.65 to **0.19 N·m**, so the servos stay cool while standing.
- **Battery: 3S2P to 3S1P.** That's 138 g lighter and €18 cheaper, but runtime drops to roughly 45–60 min (my estimate). The 3S2P pack still fits if you'd rather have runtime than weight.
- **Electronics:**
  - 2-mic ReSpeaker Lite instead of the 4-mic array: €31 less, gives left/right direction only.
  - Mono speaker.
  - MPU-6050 IMU (6-axis) instead of the BNO085: €22 less.
- **Thinner printed parts:** 2 mm body plates with cut-outs and a 1.2 mm shell. Printed mass drops from 615 g to 430 g.
- **12 V servos kept.** I tried the 7.4 V STS3215 on a 2S pack first. Standing loaded the middle thighs to about 100% of that servo's continuous rating, so the 12 V version (+€2 each) stays.

## What the checks show (Lite)

- **Stands level on all six contacts:** four feet and two claw pads, body at 126 mm, tilt 0.0°.
- **No self-collisions at rest.** Sweeping each joint from the standing pose, all 18 keep at least 60% of their design range before anything touches.
- **Walks, gestures and grasps; can't jump.** Joint speed is 4.7 rad/s, which caps a hop at about 1.6 cm.
- **Claw grip is light.** The SCS0009 gives about 2–4 N at the jaw tip, enough for small light objects only. For stronger grip, put an STS3215 back on the claws: +€27, +84 g.

## Going cheaper still

| Option | Saves | Cost to functionality |
|---|---|---|
| Waveshare ST3215 servos direct from China | ~€165 (before import VAT) | Longer delivery, no EU returns |
| Fix the middle legs' hip yaw (16 servos in total) | ~€53, ~115 g | Sideways crab walking and turning (rear legs and claws) still work; forward walking gets clumsier |
| Generic 5 V buck instead of the Pololu | ~€20 | Supply stability for the ROCK 4D is less certain |

## Known gaps

- **The STS3215 is drawn from its datasheet size.** The SCS0009 uses Feetech's own model.
- **Brackets have no screw holes yet.**
- **268 g of the 1.74 kg is estimated:** wiring, fasteners and small boards.
- **29% of the price total is estimated or comes from search listings** rather than shop pages read today. The parts list marks each line.
