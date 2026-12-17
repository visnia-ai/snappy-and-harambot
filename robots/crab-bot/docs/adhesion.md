# Adhesive grippers and climbing

**Verdict:**
- **Grabbing: worth doing.** Gecko-style pads on the claw jaws are light, cheap and unpowered. Their real gain is a new kind of grasp: lifting a flat, smooth object by its top face, such as a phone or a coaster. For ordinary pinching, plain silicone jaw pads get most of the benefit for a few euros.
- **Slopes: no adhesive needed up to about 45°**, as long as the robot walks up sideways, crab-style, on silicone feet. Walking nose-first, it tips over backwards at about 30° however good the grip is.
- **Walls and ceilings with gecko pads: not feasible at 1.74 kg.** The pads would be large, but that isn't the real problem. On a wall, the upper feet are pulled straight off the surface, and gecko pads only hold while they're being dragged. Dragging them hard enough would need 2–6 N·m at each hip; the servo is rated for 0.98 N·m.
- **If wall climbing matters, use suction feet** (smooth surfaces, about +235 g and 3–4 W) or **fish-hook microspines** (rough surfaces). Treat either as a separate "Climber" build, not an add-on.

<div class="env" aria-label="Steepest surface each option can handle">
<div class="env-row"><span class="env-name">Today: TPU feet</span><span class="env-track"><span class="env-bar" style="width:16.7%"></span></span><span class="env-val">~30°</span></div>
<div class="env-row"><span class="env-name">Silicone feet, walking sideways</span><span class="env-track"><span class="env-bar" style="width:25%"></span></span><span class="env-val">~45°</span></div>
<div class="env-row"><span class="env-name">+ gecko pads on claws, nose-first</span><span class="env-track"><span class="env-bar b-warn" style="width:22.2%"></span></span><span class="env-val">~40°?</span></div>
<div class="env-row"><span class="env-name">Gecko feet, DIY pads</span><span class="env-track"><span class="env-bar b-warn" style="width:22.2%"></span></span><span class="env-val">~40°</span></div>
<div class="env-row"><span class="env-name">Microspine feet (rough only)</span><span class="env-track"><span class="env-bar" style="width:30.6%"></span></span><span class="env-val">~55°</span></div>
<div class="env-row"><span class="env-name">Gecko feet, best lab pads (not sold)</span><span class="env-track"><span class="env-bar b-warn" style="width:33.3%"></span></span><span class="env-val">~60°</span></div>
<div class="env-row"><span class="env-name">Suction feet (smooth only)</span><span class="env-track"><span class="env-bar b-warn" style="width:100%"></span></span><span class="env-val">90–180°</span></div>
<div class="env-row"><span class="env-name">Magnet feet (thick steel only)</span><span class="env-track"><span class="env-bar b-warn" style="width:100%"></span></span><span class="env-val">90–180°</span></div>
<div class="env-row env-scale"><span class="env-name"></span><span class="env-ticks"><span style="left:0">flat</span><span style="left:25%">45°</span><span style="left:50%">wall</span><span style="left:100%">ceiling</span></span><span class="env-val"></span></div>
</div>

<p class="note">Steepest surface the robot could walk on. Amber bars are possible in principle but unproven, unavailable to buy, or costly. The values come from the simulation below, combined with published adhesive figures.</p>

## What the robot has to hold

I pinned each foot and claw pad to the surface in MuJoCo, tilted gravity, and read off the force on each pin and the torque on each servo. The table shows the worst foot while walking on a tripod (3 contacts down), with a safety factor of 2.

| Surface | Pull-off per foot | Sideways (shear) per foot | Pull ÷ shear on worst foot | Worst servo |
|---|---|---|---|---|
| 45° slope | 4.2 N | 11.7 N | 0.36 | 0.36 N·m (37% of rated) |
| 60° slope | 8.3 N | 15.4 N | 0.54 | 0.43 N·m (44%) |
| Vertical wall | 14.6 N | 20.3 N | 0.86 | 0.55 N·m (56%) |
| Ceiling | 15.1 N | 8.4 N | 2.40 | 0.32 N·m (33%) |

**The servos are strong enough everywhere; grip is the limit.** On a wall, the uphill feet carry most of the pull-off, because the body's weight levers the robot away from the surface.

**Tipping without any adhesive** (perfect friction, body at its standing height of 110 mm):

| Feet down | Nose-first up a slope | Nose-first down a slope | Sideways |
|---|---|---|---|
| All 6 (standing still) | 47° | 47° | 59° |
| Walking (tripod, or any one foot lifted) | **30°** | 32° | **53°** |
| Both claws lifted (4 legs) | 47° | **4°** | 59° |

- Grip sets a second limit, roughly the slope whose steepness (rise over run) equals the friction coefficient. That's about 45° for silicone (μ ≈ 1) and an assumed 27–38° for today's TPU feet (μ ≈ 0.5–0.8).
- **Sideways is the crab's natural direction, and it's also the stable one:** friction runs out before the robot tips.
- Lowering the body 8 mm gains 2–5° of tipping margin and cuts wall pull-off by about 12%. It's a small win.
- **Side finding for the main design:** with both claws lifted on flat ground, the centre of mass is only about 7 mm inside the front feet. Keep one claw down while grabbing, or shift the body back first.

## Adhesive options compared

| Option | Works on | Hold (shear / pull-off) | Pad per foot for a wall | Release | Get it | Verdict |
|---|---|---|---|---|---|---|
| **Gecko microwedges** (Stanford-type, directional) | Smooth: glass, tile, whiteboard, laminate | Lab: 37 / 13 kPa; best 49 / 38 kPa ([patent](https://patents.google.com/patent/US9908266B2/en)). DIY: assumed ~10 / 3 kPa | 11 cm² (lab) – 49 cm² (DIY) | Stop dragging: almost no force | Make; the mold needs a precise blade-cutting rig ([Hawkes 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4277072)) | **Claws yes, wall feet no** |
| Mushroom gecko tape (Binder Gecko) | Smooth | ~17 kPa pull-off, **unverified** ([review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8514747/)) | ~9 cm² by pull-off alone | Peel | B2B only, no public price ([distributor](https://converting-tasm.pl/en/industry-solutions/gecko-nanoplast/)) | Ask for samples |
| Setex tape | Smooth | 300–400 kPa shear, but needs a 22 N press-on; 1–2 N per cm of width to peel ([datasheet](https://www.setextechnologies.com/wp-content/uploads/2022/10/setextape_tech_sheet_2022.pdf)) | Peel-limited | Peel | Samples on request; price and EU shipping **unverified** | Ask for samples |
| "Nano" gel tape | Smooth, clean | ~1.6 kPa (tesa's hanging rating) ([shop](https://www.bruneau.be/en/product/tesa-nano-double-sided-adhesive-tape-30mmx3m/8456301)) | ≥127 cm² | Peel only; collects dust | €4–10 per 3 m | No |
| Electroadhesion | Most surfaces, even dusty | 2–14 kPa shear ([SRI](https://sri.com/?p=8702)) | ~37 cm² | Switch off | DIY electrodes + kV supply (€392 for a good module, [DigiKey](https://www.digikey.nl/en/products/detail/xp-power/AG60P-5/5873528)) | No: weak, plus shock risk |
| **Suction cups** | Smooth, non-porous | −50 kPa → 35 N on a Ø30 mm cup ([Schmalz](https://www.schmalz.com/en/support/know-how/vacuum-knowledge/the-vacuum-system-and-its-components/vacuum-suction-cups/design-of-the-suction-cup)) | Ø32 mm minimum; use Ø40 mm | Vent valve | Buy: ~€8 pump ([Adafruit](https://www.adafruit.com/product/4699)) | **Best for walls** |
| **Microspines** (fish hooks in printed flexures) | Rough: brick, concrete, cork, fabric | 1–2 N per engaged spine; 30–40% engage ([Asbeck 2006](https://mech.utah.edu/files/2012/01/asbeck2006-IJRR-Scaling_Hard_Vertical_Surfaces_with_Compliant_Microspine_Arrays.pdf)) | ~39 spines (shear only) | Lift the foot | Make: hooks + TPU ([LORIS](https://www.ri.cmu.edu/app/uploads/2024/04/LORIS__A_Lightweight_Free_Climbing_Robot_for_Extreme_Terrain_Exploration.pdf)) | **Best for rough slopes** |
| Electro-permanent magnet (Zubax FluxGrip FG40) | Thick steel | 250 N on 4 mm iron; much less on thin sheet ([Zubax](https://fluxgrip.zubax.com/chapters/hardware/fg40.html)) | 1 unit | Electric pulse | €136 each, 72 g ([DigiKey](https://www.digikey.bg/en/products/detail/zubax-robotics/FG401M/26220359)) | Too heavy and costly |

**Why gecko pads fail on walls even when they're big enough.** Directional gecko adhesives resist pull-off only while being dragged along the surface, and only up to a pull ÷ shear ratio of roughly 0.35 (untreated lab pads) to 0.78 (best lab pads) [(patent)](https://patents.google.com/patent/US9908266B2/en).
- On a wall the worst foot needs 0.86; on a ceiling, 2.4.
- The legs could make up the difference by pulling the feet towards each other, but each foot would then need 19–50 N of extra drag.
- At the hip's ~0.12 m lever that is 2.2–6 N·m. The STS3215's continuous rating of 0.98 N·m allows only about 8 N of drag.
- Slopes are easier: the ratio is 0.36 at 45° and 0.54 at 60°. DIY or untreated pads manage about 40°; the best lab pads about 60°.

**Robots that already do this.**
- The heaviest legged robots that climb vertical glass on dry adhesive alone weigh about 0.4 kg ([Stickybot](https://patents.google.com/patent/US7762362B2/en), 370 g). A 500 g robot reached 70°.
- Crab Bot Lite is about four times heavier.
- Heavier climbers use spines on rough surfaces: [T-RHex](https://arxiv.org/pdf/1906.04811) (2.5 kg) reaches 55°, and LORIS (3.2 kg) climbs vertical rock.

## Claws: grabbing objects

The arm's lift servo can hold **about 9.4 N (0.95 kg)** at the claw pad continuously: a 100 mm lever, less the arm's own weight. The SCS0009 claw squeezes with roughly 2–4 N, which is my estimate.

| Jaw surface | Pinch-and-lift hold | Lift a flat object by its top face |
|---|---|---|
| Bare printed plastic (μ ≈ 0.3, assumed) | 1.2–2.4 N (120–240 g) | — |
| Silicone pads (μ ≈ 1, assumed) | 4–8 N (0.4–0.8 kg) | — |
| Silicone + 20×20 mm DIY gecko tile per jaw | 12–16 N, so the arm (9.4 N) is the limit | 1.2–2.4 N (120–240 g) |
| Silicone + lab-grade tiles | Arm-limited | 1.4–2.8 N; best tiles 3–6 N |

- **Pinching:** silicone pads roughly triple the hold for a few euros. Gecko tiles add margin on smooth, slippery objects. The tiles have to face so that the object's weight drags them in their gripping direction.
- **Top-face grasp:** press both jaw tiles onto a flat object and close the claw. The closing motion drags the tiles inwards, which switches them on; opening releases with almost no force. This is the Stanford surface-grasper idea ([patent](https://patents.google.com/patent/US10220520B2/en)).
  - With the small claw servo, a phone (~200 g) is borderline on DIY tiles.
  - An STS3215 on the claw (+€27, +84 g, see Feasibility) squeezes several times harder. Tile area then becomes the limit: about 2.4 N with DIY tiles and about 10 N with lab-grade ones.
- Gel "nano" tape on the jaws is a bad idea, because light objects stay stuck when the claw opens.

## If you want a wall climber

**Suction feet** are the most practical option for smooth walls:
- **Parts:** a mini diaphragm pump (~60 g, −55 to −58 kPa), one 3-way valve per foot (15 g, 0.6 W), Ø40 mm bellows cups on passive ball-joint ankles, and a pressure sensor to confirm each foot has sealed.
- **Weight and cost:** about +235 g, bringing the robot to roughly 1.98 kg, and about €70–110 (my estimate; only the pump price is checked).
- **Power:** 3–4 W while climbing.
- **Servo load:** about 0.55–0.62 N·m on a wall with the extra weight, under the 0.98 rating. The servos would be loaded continuously, though, so use gaits that keep 4 feet attached.
- **Gait:** slow. Each step has to seal, check and vent, roughly 0.3–0.5 s (estimate).
- **Pump duty:** the cheap pump is rated for about 50% duty, so add a check valve and let it cycle.

**Microspines** suit rough surfaces such as brick, cork board and fabric:
- About 30–40 size-12 hooks per foot in printed flexures, roughly +40 g and ~€15 in total.
- Spines only hold in shear. Pull-off on steep slopes needs opposed grips, which the claws can provide by closing on the surface.

## What to try first

1. **Silicone covers for the feet and claw jaws instead of TPU** (~€15–30). Then test on a tilting board. Prediction: about 30° nose-first, about 45° sideways.
2. **Program a sideways climb**, and keep 4 or more feet down on slopes steeper than about 25°.
3. **Gecko tiles for the claws:**
   - Ask Setex and Binder for samples, and try a DIY microwedge cast in parallel.
   - Before designing around the tiles, measure their shear and pull-off with a luggage scale on glass.
4. **Only if walls matter:**
   - Build one suction foot on a single test leg.
   - Measure seal time, hold and leak on glass, tile and a painted wall.
   - Then decide whether to build a Climber variant.

## Limits of this analysis

- **Statics only.** It doesn't model attaching, detaching, slipping, or peeling under load.
- **Contact model.** Feet are modelled as ideal glue points at the centre of the foot sphere, 8 mm above the surface.
- **Assumed values.**
  - DIY gecko performance is assumed at about a quarter of lab values.
  - The pull ÷ shear limits come from two lab data points.
  - Friction coefficients for TPU and silicone, the claw squeeze, the tile size, and the vacuum parts' cost and timing are also estimates.
- **Unverified figures** come from secondary sources: the Binder pull-off, Setex availability, and FluxGrip force on thin steel.
- **Scripts:** `analysis/wall_statics.py` and `analysis/adhesion_sizing.py`. Outputs are in `out_lite/wall_statics.json` and `out_lite/adhesion_sizing.json`.
