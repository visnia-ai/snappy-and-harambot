# Feetech HD-1910-C001 for the crab, against the STS3032-C036 and the XL330-M288-T

Written 2026-10-15, after the user asked how the HD-1910 compares with the two servos in `servo_choice.md` for the
crab. A desk study: no servo in hand, no training run with it yet. Sources are at the end; anything not verified says so.

## What it is

Feetech's new serial bus servo, made for the open-source duck builds (Pollen's Microduck and its clones): the
XL330's outline, Feetech's STS bus, and about twice the XL330's torque. Feetech's product page went up in September
2026 (assets dated 2026-09-18) and its datasheet is edition A/0 of 2026-09-07. It is sold as HD-1910-C001; the
drawing and the case label say HD-1910M(-C001), the same servo.

| | Feetech STS3032-C036 (the Mini) | ROBOTIS XL330-M288-T | Feetech HD-1910-C001 |
|---|---|---|---|
| Stall torque | 0.441 N·m at 6 V | 0.60 N·m at 6 V | 0.88 at 4.8 V; **1.18 at 6 V, 1.47 at 7.4 V** |
| Continuous | 0.147 N·m rated at 6 V | 0.10 N·m, estimate (20 % of stall) | **0.29 N·m rated at 6 V, 0.36 at 7.4 V** (3.0 and 3.7 kg·cm) |
| No-load speed | 111 rpm (11.6 rad/s) at 6 V | 123 rpm (12.9 rad/s) at 6 V | 73 rpm at 4.8 V; **92 rpm (9.6 rad/s) at 6 V; 113 rpm (11.8 rad/s) at 7.4 V** |
| Stall / rated current | 1.2 A / 0.4 A at 6 V | 1.74 A at 6 V / not given | 1.6 A / 0.69 A at 6 V; 2.0 A / 0.90 A at 7.4 V |
| Torque constant (maker) | 0.343 N·m/A | 0.35 N·m/A | **0.735 N·m/A** (7.5 kg·cm/A) |
| Gear ratio | 1:205 | 288.4:1 | 1:320 |
| Gears, case | copper and steel; aluminium | plastic; plastic | metal; PA66 with 43 % glass fibre; ball bearings; backlash ≤ 0.5° |
| Size | 23 × 12 × 27.5 mm case, 19 mm over flanges | 20 × 34 × 26 mm | 34 × 20 × 23 mm body; 26 mm with the front horn, 29 mm over both discs |
| Mass | 20.6 g | 18 g | 21 ± 2 g |
| Output | integrated Ø13 flanges, front and rear | horn; the far side needs the FPX330-H101 idler or a bearing | 25T spline (Ø4.95, the STS3032-C001's) with a Ø16 horn; **a Ø16 rear disc, 8 × M2 on Ø12** |
| Supply | 4.8-6 V | 3.7-6 V | **4-8.4 V** |
| Modes | position, speed, PWM, step; no current mode | current, velocity, position, extended position, current-based position, PWM | position, constant speed, **constant current**, PWM, and a factory-default "pure position PD" mode for sim-to-real; constant torque via address 44 |
| Feedback | position, speed, load (PWM share), voltage, temperature | position, velocity, input current, PWM, voltage, temperature | position, speed, load, voltage, **current**, temperature |
| Bus | Feetech STS, TTL half duplex, ≤ 1 Mbps | Dynamixel Protocol 2.0, ≤ 4 Mbps | **Feetech STS, the STS3032's protocol family**, 1 Mbps from the factory |
| Connector | 1.25 mm 3-pin sockets | JST EH 2.5 mm, 2 sockets | 2 case sockets, 2.0 mm 3-pin; pin 1 signal, pin 3 ground (the XL330's order reversed) |
| Overload | > 80 % of stall for 2 s: torque drops to 20 % | torque off until reboot | over-current (> 0.5 A for 2 s: output off until the next position command; settable) and voltage (above 10 V or below 4 V; settable), **both off from the factory**; 80 °C cut-out on |
| Measured actuator model | none | Rhoban's BAM m1-m6; Microduck walks on it | **Feetech's own BAM m1-m6 at 7.4 V** (2026-09) and LuwuDynamics' m6; duck builds walking on it (below) |
| 22 servos | €849 (Eckstein, €38.59) | €541 (robotis.cz, €24.61) to €884 | about €690-725 (OpenELAB, €31.45-32.95, ships from China, pre-order) |
| Maker's STEP | none (a reseller's) | ROBOTIS's | none; a dimensioned drawing only |

The HD-1910's figures are from Feetech's datasheet, edition A/0 of 2026-09-07 (read 2026-10-15:
`vendor/feetech/hd1910/HD-1910-C001-datasheet-A0-20260907.pdf`). Its speeds, stall torques and stall currents are
±10 %. Feetech's web page gives only the 4.8 V column. Early shop listings said 10 kg·cm, 22.5 g and 5-8.4 V, which
match neither (the microduck-diy wiki traces those to the HL-2915's sheet).

The datasheet also gives:

- **Nominal voltage 6 V.** Its product name reads "HD1910M, 6V 12kg TTL … dual-shaft … with force control".
- **A life test:** more than 100,000 cycles at 6 V, at 1/5 of stall torque (0.235 N·m) and 1/3 of full speed. Each
  cycle is +60° in 0.25 s, a 0.5 s pause, −60° in 0.25 s and a 0.5 s pause, so about 42 hours. The crab's
  hardest-worked joint walking (0.11-0.13 N·m RMS) carries about half that test load. Neither of the other two
  servos' life figures was looked up here.
- **A 6 V performance curve.** Speed falls in a straight line from 92 rpm to 0 at 12 kg·cm, and current rises from
  0.18 A to 1.6 A. Efficiency peaks at about 66 % near 3 kg·cm (its rated torque) and is about 54 % at the crab's
  1.2 kg·cm (both read off the graph).
- **Other details:**
  - 1 kHz position update;
  - the horn screw is M2.5 × 6;
  - the box holds the servo, one 15 cm cable and eight screws.

## What it means for the crab

**Torque: the question goes away.** The crab's demand, from `servo_choice.md` (0.94-0.99 kg, walk-v3): 0.077 N·m at
the worst joint standing on a tripod; 0.11-0.13 N·m RMS at the hardest-worked joint walking, uncapped. As a share of
each servo's continuous figure:

| | STS3032 at 6 V | XL330 at 6 V | HD-1910 at 6 V | HD-1910 at 7.4 V |
|---|---|---|---|---|
| Standing on a tripod | 52 % | 77 % | 26 % | 21 % |
| Walking, hardest joint RMS | 81-86 % (Mini runs) | 114-116 % (XL330 crab runs) | 39-43 % | 31-35 % |

So the HD-1910 carries the crab at well under half its rating, where the STS3032 sits at 80-90 % and the XL330 above
its estimate. That margin is what the untested cases need: falls, getting up, claw payloads, slopes. It would also
settle the spec's open item about the middle hip-yaw servo at top walking speed (at 7.4 V; see speed below).

**Heat: a fraction of the others' at the same torque** (estimate). With the stall figures as a motor model (R = V /
stall current, Kt = stall torque / stall current), copper loss at 0.12 N·m is about 0.10 W for the HD-1910, 0.42 W
for the XL330 and 0.53 W for the STS3032. BAM's fits put it closer: R / kt² is 9.3 for Feetech's HD-1910 fit against
20.9 for Rhoban's XL330 fit, so about half. Either way it runs cooler at the crab's loads, and so creeps the warm PLA
round it less.

**Speed: feed it 7.4 V, not the Mini's 6 V.** At 6 V its no-load speed is 9.6 rad/s, 17 % below the STS3032's, and
its torque-speed line falls under the STS3032's above 8.7 rad/s. The Mini's runs peaked at 7.1 rad/s with back-EMF in
the simulator (there the HD-1910 still has 0.31 N·m against the STS3032's 0.17) but at 9.4 rad/s in the run capped at
the STS3032's rating (there the HD-1910 at 6 V has almost nothing left, 0.03 N·m). At 7.4 V it has 0.30 N·m at
9.4 rad/s and stays above the STS3032 at every speed.

**Back-EMF damping: 2.5-3 times the others'.** Stall over no-load speed is about 0.12 N·m·s/rad (Feetech's BAM fit:
kt²/R = 0.107), against 0.038 for the STS3032 and 0.047 for the XL330. The joints are much more damped. The XL330
crab showed that this has to be trained with (`joint_damping`, or BAM), not checked afterwards: its capped run lost
half its forward speed once damping was in the simulator. The HD-1910's stall torque leaves room for it, but a policy
trained on the Mini's model would not transfer.

**Mechanics: it does not fit the Mini.** Its case is twice the STS3032-C036's volume (15.6 against 7.6 cm³) and
20 mm thick against 12. Every bracket changes, and the Mini's slim limbs depend on the 12 mm servo. It does fit the
XL330 crab's envelope (`robots/crab-xl330`, `robots/crab-a4`) by outline, with these differences:

- the horn stands 3 mm proud of the case, where the XL330's is recessed (the HD-1910 Microduck clone changed 8 printed
  parts for this alone);
- the rear disc adds 3 mm behind the case, but it gives the far side of a joint without an idler or the
  16 × 22 × 4 bearing round the horn: 22 bearings and their seats could go, as on the Mini;
  - It is an idler, not a second output. The datasheet's accessory drawing gives the front horn a 25T spline and
    the rear disc a plain Ø5.6 bore (Ø16 × 4 mm, 8 × M2 on Ø12), so only the front is driven.
  - For a yoke (a U-bracket bolted to both sides) that is all that is needed: the front horn turns the yoke, and
    the rear disc only locates its far arm on the axis.
  - Not published: how the rear stub runs (the datasheet says "ball bearings" without saying where), its play,
    and its load rating. Check one in hand before letting it carry a leg's bending load.
  - The yoke must span the 29 mm between the two disc faces (±0.2 mm) without squeezing them together. Leave the
    printed arm some axial clearance or flex.
- its case holes are Ø1.6 at the corners, 30 × 16 mm on the two large faces (self-tapping by their size; Feetech
  does not say): check them against the XL330's pattern before reusing any holder;
- the connectors differ (2.0 mm, pin order reversed).

On 2026-10-15 the user rejected the XL330 crab's look (bulky limbs beside thin brackets). The HD-1910 is the same
size, so it does not answer that; only the concepts in `robots/crab-xl330/concepts/` do.

**Power and wiring.**

- Its 4-8.4 V range takes the 2S pack directly, which would drop the 6 V UBEC (34 g, and its 10 A ceiling). But a
  full pack, 8.4 V, is the top of the working range. The over-voltage protection trips at 10 V and is off from the
  factory, so it does not guard that gap unless its range is set lower. Add bulk capacitance as well, or regulate to
  7.4 V. On the 6 V UBEC the servo is slow (above).
- At the same torque it draws about half the STS3032's current.
- It daisy-chains like the XL330: two 3-pin sockets on the case, in parallel (datasheet drawing and photos), on a
  bus of IDs 0-253. Each servo's sockets carry the supply on to the rest of the chain, though. A limb chain of four
  can ask for 8 A at stall (7.4 V) through the first 2.0 mm contact. Contacts of that size are commonly rated about
  2 A (an estimate; the datasheet gives no rating; the XL330's JST EH is rated 3 A). So feed power to each limb's
  chain, keep chains short, or cap torque in firmware. The XL330's cables don't fit (2.5 mm pitch), and its pin
  order is reversed, so crimp new cables carefully.
- The over-current protection's default threshold, 0.5 A for 2 s, is below the rated current (0.69 A at 6 V). Set
  it near the rated current when switching it on. Once tripped, it keeps the output off until the next position
  command.
- The Microduck clone with 15 HD-1910s browned out on an 8.2 V bench supply with thin leads (its bus read 3.9 V at
  the last sample). Twenty-two servos need short, heavy power leads whatever the servo, and the HW-391's trip (about
  25 A) sits under 22 stalls (44 A at 7.4 V). Limit torque in firmware (register 16).

**Software: the Mini's bus, with a better-known actuator.**

- It speaks the STS3032's protocol, so the Waveshare adapter and any STS code carry over.
- **It is the only one of the three Feetech servos here with a maker-published actuator model.** Feetech forked
  Rhoban's BAM (`ftservo/ftservo-bam` on Gitee, Apache-2.0) and fitted m1-m6 at 7.4 V. Its firmware model is a plain
  P law: duty = clip(0.163 × P × error, ±0.97), no D, no rate limit. Adding it to `gym/robogym/bam.py` is one
  `FIRMWARE` entry and one `PARAMS` entry.
- The two published fits disagree, so one servo on the bench is still needed (BAM's Feetech recording code drives
  it). Feetech's m6 gives 1.37 N·m of stall at 7.4 V and R = 2.97 Ω; LuwuDynamics' m6 gives 0.94 N·m and 4.91 Ω,
  with the friction split differently. Several of Feetech's friction terms sit on their fitting bounds.
- What the clone found on firmware 3.46:
  - every servo ships as ID 1, in the position-PD mode, with D = 40;
  - the firmware D is not in either BAM model, and made its walking jitter until it set D = 0 (train with the D the
    servos will run, or set it to 0);
  - centring by writing 128 to address 40 is ignored: use the 0x0B position-calibration instruction;
  - the current register's unit is not yet confirmed.

**Who walks on it.**

- LuwuDynamics' XGO-Duck: they published its 1910 BAM fit. Feetech's news page lists an "XGO-Duck I quick
  replication plan" for the HD-1910, dated 2026-09-28.
- `fanhao375/microduck-replica`, a Microduck clone with 15 HD-1910s: assembled 2026-09-13, standing on 09-18, stepping
  with a community policy on 10-12/13. Its feet lift about half as high as in simulation, and its notes (in Chinese,
  my reading) show no clean continuous gait yet as of 10-14.
- Nobody has reported durability in use: the servo is a month old. Feetech's own figure is the life test above.

**Supply.** Fifteen-servo (Microduck) sets to Luxembourg, checked 2026-10-15. Neither seller has stock today.

| Seller | What | Price | Landed in LU, estimate | Status | Delivery |
|---|---|---|---|---|---|
| [OpenELAB](https://openelab.io/products/feetech-hd1910-microduck-coreless-servo) (Shenzhen, with a Munich warehouse) | 15 × €31.45 single servos, plus the FE-URT2 board at €15.70 | €487.45 for 15 + board | ≈ €490: DDP for the EU (duties covered), VAT taken at checkout by destination; free FedEx over €100 to "selected EU countries" | pre-order, restock estimated 23 Oct 2026; bulk quotes on request | 10-20 working days from China, 3-5 days by FedEx once in Munich |
| [ArmDojo](https://armdojo.com/products/feetech-hd-1910-c001-coreless-servo-microduck) (MARTHA TRADE, Singapore) | "Complete duck set": 15 servos with fitted horns + FE-URT-2; "Microduck set" without the board | SGD 552 / SGD 539 | ≈ €470-490: about €375 for the goods, about SGD 26 shipping, then 2.7 % duty, 17 % import VAT and a clearance fee paid on delivery (not DDP) | every variant marked sold out | 5-22 business days, tracked |

- The landed figures are estimates. OpenELAB's price page shows both "incl. VAT" and "excl. VAT": if €31.45 is net, add 17 %.
- SGD converted at about 0.68 €/SGD, the latest rate found (July 2026). Duty is per `servo_sourcing.md` (TARIC 8501 10 99, Chinese origin).
- ArmDojo says its sets come without cables or screws, and every servo carries the same default ID.
- Other listings could not be read:
  - eBay (HD1910M, $32.29, packs of 1/2/5/15): the browser was refused;
  - AliExpress: behind a login.
- No EU stockist was found (Eckstein, RobotShop).

**Part model (check 10).**

- Feetech publishes no STEP, only the dimensioned drawing on the product page (two images: case, horn and rear disc).
- The clone's CAD release v2.1 has a 343 MB SolidWorks archive, which may hold a servo model (not checked), and
  STEP archives of its changed printed parts.
- Otherwise ask Feetech, search GrabCAD and Printables, or draw it from the drawing after a recorded search.

## Trained in simulation (2026-10-15)

The XL330 crab (`gym/bundles/crab-xl`, the design behind `robots/crab-xl330`) was retrained with HD-1910 joints and
set beside its XL330 runs, all on the same task and budget: walk-v3, 4096 worlds, 1500 iterations (148 M steps), seed
0, on two GPUs. Every servo is Rhoban's BAM model in the simulator: firmware law, motor with back-EMF,
load-dependent gearbox friction. The HD-1910 runs use Feetech's own fit (`gym/robogym/bam.py`, `hd1910/m6`).

- **P = 5:** what the HD-1910 ducks run, and about the XL330's small-error stiffness at ROBOTIS's default gain (1.15
  against 0.95 N·m/rad).
- **P = 32:** BAM's default, added afterwards on a GPU it shared with another session's run.

The HD-1910 crab weighs 3 g more per servo: 1.053 kg against 0.987 kg. The gym's new `[mass] add_g` manifest option
adds the grams to the bodies that hold the servo cases, scaling mass and inertia together. The XL330 joints' bearings
are kept.

Each run was evaluated with `robogym eval`: 10 s per command, 16 worlds each, no falls in any run. Speed is the peak
over all joints.

| Run | Stand | Fwd | Back | Side L/R | Turn L/R | Hardest joint, RMS | Of its rating | Time over rating | Peak joint speed | Forward power |
|---|---|---|---|---|---|---|---|---|---|---|
| XL330, 6 V, gain 400 (`xl-bam-s0`) | 99 % | 107 % | 99 % | 119/105 % | 99/94 % | 0.153 N·m | 153 % of 0.10 | 46 % | 11.4 rad/s | 8.2 W |
| XL330, 7.4 V, gain 200, Microduck's settings (`xl-bam-md-s0`) | 99 % | 77 % | 78 % | 110/114 % | 93/102 % | 0.120 N·m | 120 % of 0.10 | 42 % | 9.7 rad/s | 4.8 W |
| **HD-1910, 7.4 V, P 5** (`xl-hd1910-74-s0`) | 99 % | 86 % | 92 % | 113/119 % | 88/92 % | 0.197 N·m | **54 % of 0.363** | 9 % | 7.5 rad/s | 6.3 W |
| **HD-1910, 6.4 V (low pack), P 5** (`xl-hd1910-64-s0`) | 98 % | 83 % | 67 % | 91/100 % | 96/108 % | 0.166 N·m | **53 % of 0.314** | 8 % | 7.9 rad/s | 4.9 W |
| **HD-1910, 7.4 V, P 32** (`xl-hd1910-74-p32-s0`) | 90 % | 108 % | 101 % | 99/113 % | 96/98 % | 0.287 N·m | **79 % of 0.363** | 19 % | 11.2 rad/s | 17.0 W |

How the runs were set up:

- Supply: 7.0-7.4 V and 6.0-6.4 V for the HD-1910 runs; 5.6-6.0 V for the XL330 at 6 V; 6.5-8.2 V for its 7.4 V run.
  That last run is above ROBOTIS's 6 V rating and is shown only for reference.
- Ratings: the 6.4 V ones are interpolated between the datasheet's 6 V and 7.4 V columns.
- Logs, configs and reports: `gym/runs/xl-hd1910-74-s0`, `xl-hd1910-64-s0` and `xl-hd1910-74-p32-s0`.

So:

- **Torque is no longer the question.**
  - At P = 5 the HD-1910's hardest joint averages 53-54 % of its rating and exceeds it 8-9 % of the time.
  - At P = 32 it averages 79 % and exceeds it 19 % of the time.
  - The XL330's averages 120-153 % and exceeds its estimate 42-46 % of the time.
  - The HD-1910 policies do use more torque in absolute terms (0.17-0.20 against 0.12-0.15 N·m). The robot is 66 g
    heavier, and the reward prices torque as a share of each servo's own stall, so torque is cheaper to an HD-1910
    policy.
  - Even so, on the BAM fits' R/kt² the HD-1910's hardest joint dissipates about 25 % less than the XL330's at 6 V
    (0.197² × 9.3 against 0.153² × 20.9). This is an estimate.
- **At P = 5 speed is what it costs; at P = 32 the speed comes back.** At P = 5 and 7.4 V the HD-1910 crab tracks
  forward at 86 %, against 107 % for the XL330 at its default gain, and its joints peak at 7.5 rad/s against 11.4.
  At P = 32 it tracks forward at 108 % and backward at 101 %, with joints peaking at 11.2 rad/s.
- **P = 32 pays for it.**
  - Its hardest joint carries 0.287 N·m RMS, 79 % of its rating, and dissipates about half again as much as the
    XL330's at 6 V (0.287² × 9.3 against 0.153² × 20.9; an estimate).
  - It walks forward at 17 W of mechanical power, against 6.3 W at P = 5 and 8.2 W for the XL330.
  - It does not stand still: 0.36 W standing against 0.04 W at P = 5, and a standing score of 90 %. Its joints keep
    working in place, as an underdamped servo would (damping ratio 0.46, with 5-15 ms of command delay). That is the
    chatter to expect on hardware.
- **The pack's state shows too.** At 6.4 V backward drops to 67 % and sideways-left to 91 %; turning holds. A
  direct-from-pack HD-1910 crab walks more slowly as the pack empties, unless a regulator holds 7.4 V.
- **Response time explains forward tracking across the runs.** Response time here is back-EMF damping over
  stiffness, from the BAM fits:

  | Run | Response | Forward |
  |---|---|---|
  | XL330, gain 400 | 50 ms | 107 % |
  | XL330, gain 200 | 81 ms | 77 % |
  | HD-1910, P 5 | 94 ms | 86 % |
  | HD-1910, P 32 | 15 ms | 108 % |

  A middle gain should keep most of the speed at far less power and with less overshoot: P 9 matches the XL330's
  50 ms, and P 16 its damping ratio (0.66 against 0.62). Neither has been trained.

What this does not show: one seed per run (a few per cent of tracking is within what another seed could change);
Feetech's fit only, while LuwuDynamics' fit is weaker (0.94 N·m of stall at 7.4 V against 1.37); no firmware D (the
HD-1910 duck clone had to set it to 0); flat ground, no falls or getting up.

## Verdict

- **As an actuator it is the strongest of the three for the crab.** It has twice the STS3032's rated torque and about
  three times the XL330's estimate, at about the same mass. It also has:
  - a fraction of the heat at the crab's loads;
  - metal gears, and a rear output built in;
  - a current mode and current feedback;
  - Feetech's bus, as on the Mini;
  - a maker-published BAM model;
  - a lower price than the STS3032-C036: about €33 each landed in Luxembourg, against €38.59 (see Supply).
- **The costs:**
  - size: the XL330's envelope, not the Mini's;
  - it wants about 7.4 V and a well-chosen gain: in simulation, at P = 5 it walks forward about 20 % slower than the
    XL330 at ROBOTIS's default gain. At P = 32 it matches it, but at twice the power and with signs of chatter
    while standing (above);
  - it is new: a month on sale, firmware quirks, two disagreeing fits, one reseller with stock, no STEP.
- **For the Mini (STS3032-C036): do not swap.** It does not fit, and the STS3032 already carries the crab within its
  rating (81-86 % at the hardest joint).
- **For a crab built in the XL330 envelope** (crab-xl330, crab-a4, the concepts): the HD-1910 is the better servo.
  - Trained with both servos modelled by BAM, the hardest joint's load falls from 120-153 % of the XL330's
    continuous estimate to 53-54 % of the HD-1910's rating.
  - At P = 5 the price is about 20 % less forward speed. At P = 32 it walks as fast as the XL330, at 79 % of its
    rating and twice the power. A gain in between is untested.
  - Its rear disc can replace the bearing at each joint.
  - It does not change the look.
- **If the servo choice is still open,** it is now slim and adequate (STS3032) against bulky and ample (HD-1910). The
  XL330 stays in only for price (€541 at robotis.cz against about €690) or for ROBOTIS's tooling.

## Next steps, cheapest first

1. In simulation:
   - train P = 9 and P = 16, between the soft P = 5 and the stiff P = 32 (above);
   - train once on LuwuDynamics' weaker fit, and with a second seed.
2. Buy one or two (about €32 each) for the bench:
   - run BAM's Feetech recording and see which published fit is closer;
   - read the firmware's D, the torque limit and the current unit;
   - check the case holes against the drawing.
3. Find or make a STEP (check 10), and ask OpenELAB or Feetech for 22-42 pieces with a date.

## Sources (read 2026-10-15)

- Feetech product page, HD-1910-C001 (4.8 V figures, drawing, horn and rear disc): https://www.feetechrc.com/510257
- Feetech datasheet ("产品规格书 / Product Specification"), HD-1910-C001, edition A/0, 2026-09-07, 8 pages:
  `robots/crab-bot/vendor/feetech/hd1910/HD-1910-C001-datasheet-A0-20260907.pdf`, downloaded 2026-10-15 with the
  user's approval from fanhao375/microduck-replica (provenance beside it). Feetech's site links no PDF.
- Community summaries of the same datasheet:
  https://github.com/fanhao375/microduck-replica/blob/master/docs/HD-1910训练前数据清单.md and
  https://github.com/ScrapMeta/microduck-diy/blob/main/wiki/entities/feetech-hd-1910.md
- Feetech's BAM fork: https://gitee.com/ftservo/ftservo-bam (`bam/params/feetech_hd1910_7_4V/m6.json`, read as text)
- LuwuDynamics' 1910 m6: https://github.com/LuwuDynamics/xgoduck_rl (`src/mjlab_microduck/robot/xgoduck/params/1910_m6.json`),
  as copied in fanhao375/microduck-replica `software/training/src/mjlab_microduck/robot/hd1910/1910_m6.json`;
  comparison of the two fits: fanhao375/microduck-replica `docs/HD-1910-M6参数来源.md`
- Clone build and field notes: fanhao375/microduck-replica `构建日志.md` and
  `docs/HD1910-20261013-夜-掉电-舵机D与蹭地.md`; CAD: https://github.com/fanhao375/microduck-replica-cad (release v2.1)
- Shops: https://openelab.io/products/feetech-hd1910-microduck-coreless-servo ,
  https://armdojo.com/products/feetech-hd-1910-c001-coreless-servo-microduck , https://www.ebay.com/itm/178566077139 ,
  https://www.aliexpress.us/item/3256813018618209.html
- STS3032 and XL330 figures and the crab's demand: `servo_choice.md`, `servo_sourcing.md` (the comparison script `analysis/servo_compare.py` and its servo models were removed on 2026-12-16; git history has them)
