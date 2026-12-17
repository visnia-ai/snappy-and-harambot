# Building the servo hub (crab-hd1910-hang)

The hub joins the battery, the 5 V regulator and the bus adapter to the six servo chains. This guide takes it from the
bare 6 x 8 cm board to a hub tested with the bench supply and the meter, with no servo needed. Every joint is at a
named hole. `analysis/hub_build.py` checks the layout: every pin on its circuit, the three circuits nowhere joined, bare
copper of different circuits at least 0.8 mm apart, and nothing under the two standoffs. The checker passes it, with no
problems. It replaces the hub picture in the calibration guide (step A4, case 1), which was ambiguous.

## What you need

| | |
|---|---|
| Board | one 6 x 8 cm, 2.0 mm pitch, double-sided board (the second one is Harambot's: see the end) |
| Headers | 6 x TE 292253-3 (2.0 mm, 3 pin, right angle) |
| Capacitor | 1000 µF 16 V low-ESR, 8 x 16 mm |
| Wire | 18 AWG silicone, red and black; 26 AWG silicone: purple, red, black |
| Input | one XT30 male pigtail (from the XT30 kit) |
| From the kit | solder 0.8 mm, flux paste, desoldering braid, heat-shrink, the mini heat gun, insulation tape |
| Tools | the 80 W iron, flush cutters, a sharp utility knife and a steel rule, a 3.0 mm drill bit, fine sandpaper, masking tape, the BEVA meter, the bench supply |

Cutting the board makes glass-fibre dust: do it over a damp cloth, wear a mask, and wipe up after.

## How the pictures name things

- **Holes:** *(column, row)*. Columns 1–13 run from the **back** edge (the battery's side) to the **front** edge (the
  face's side). Rows 1–25 run from the robot's **right** edge to its **left** edge.
- **The two sides:** every picture says which side it shows.
  - The **TOP** carries the headers and the capacitor.
  - The **UNDERSIDE** carries the solder and all the wiring. In those pictures the board has been turned over, front
    edge still away from you, so the robot's right edge is on your **left**.
- **Pins:** 1 is data, 2 is + (7.4 V), 3 is - (ground), the same at every port.
- **Colours:** purple data, red +, black -.
- **Wires:** silver is bare solder. A white outline round a wire means it passes **over** the wire below with no
  contact; both are insulated there.

## 1. Drill, then cut the hub out

![cutting](../out/hub_build/01_cutting.png)

Your board (printed **PY-6\*8CM 2.0MM**) has a grid of **33 columns**, printed 1–33 along a long edge, by **26 rows**,
printed A–Z up a short edge. Round the grid is a frame with a row of oval pads along each short edge and a hole in
each corner. The hub doesn't use the frame. Hold the board printed side up, row A toward you, column 1 on your left.

The hub is **28 x 52 mm**: rows **A to O** by columns **1 to 27**. Each of its edges runs through a line of holes, so
it leaves half holes. The 52 mm has to run along the columns, because the 26 rows span only 50 mm.

1. **Drill first,** while the printed letters and numbers are still on: 3.0 mm at **H8** and **H20**, from the printed
   side, with light pressure. Then deburr both sides. The hub sits on two M2.5 standoffs there, and they must line up
   with the studs in the bottom plate.
2. **Count and measure before any cut.** The hub spans **15 rows**, A to O, and **27 columns**, 1 to 27, each counting both edge lines, which the knife cuts through. Centre to centre that is **28 mm** (row A to row O) and **52 mm** (column 1 to column 27). Mark the two cut lines with a fine marker and measure them before scoring.
3. **Cut 1:** along **row O**, the whole width of the board.
4. **Cut 2:** on the lower part, along **column 27**. The narrow strip on its right is the calibration offcut (step 11),
   as it is.
5. **Cut 3:** along **column 1**, which takes off the frame with its oval pads.
6. **Cut 4:** along **row A**, which takes off the frame with the printed numbers.
7. **Each cut:**
   - lay the steel rule just beside the line of holes;
   - score through the holes' centres with the knife, 8–10 light strokes;
   - do the same on the other side;
   - snap it over a table edge;
   - sand the edge square.
8. **Check:** the hub measures 28 x 52 mm, every edge shows half holes, and the two drilled holes sit 14 mm in from
   the long edges and 12 mm either side of the middle.

**Keep the upper part** (rows O to Z): it's spare.

A hub cut one line short (26 x 50 mm, from the first version of this guide, which counted from 0) cannot take three ports a side 10 mm apart: use it as the calibration offcut instead (step 11, one header at any cut edge).

## 2. Mark the hub

![drill](../out/hub_build/02_drill.png)

The pictures from here on number the hub's own holes:
- **columns 1–13** from the back edge, which was row A's side;
- **rows 1–25** from the right edge, which was column 27's side.

So the standoff holes are at **(7, 7)** and **(7, 19)**. For a hole printed with letter and number, the hub's column is
the letter's place counting A as 0, and its row is 27 minus the printed number: H8 is (7, 19), H20 is (7, 7).

The drilled hub is symmetric, so either way round is right. Pick one: on the **top**, write **F** at the front edge
(row O's side) and **R** at the right edge (column 27's side). From here on everything follows those two letters.

## 3. The six headers

![headers top](../out/hub_build/03_headers_top.png)

Each header lies flat on the **top**, its opening facing out over a side edge. Its three tails go down through the
holes of **row 4** (right side) or **row 22** (left side), in **columns 1–3** (rear legs), **6–8** (middle legs) and
**11–13** (arms).

1. **Position them:** fit all six and hold them flat with masking tape.
2. **Tack one tail of each:** turn the board over and solder one tail of each header. Then check that all six still sit
   flat, re-melting and pressing where one doesn't.
3. **Solder the other twelve tails.** Keep the joints small, because the tails are only 2 mm apart.

![tails](../out/hub_build/04_tails.png)

The numbers are the pins. On the right side, pin 1 is toward the **back**; on the left side it is toward the
**front**. That isn't a mistake: the left headers face the other way.

## 4. Bridges: each pin out to its own pad

![bridges](../out/hub_build/05_bridges.png)

Each pin is extended by one or two pads, so the wiring never has to touch the crowded row of tails.

- **Data (pin 1):** one pad **out**, toward its edge.
- **- (pin 3):** two pads **out**.
- **+ (pin 2):** one pad **in**.

| Port | data: pin 1 to | -: pin 3 to | +: pin 2 to |
|---|---|---|---|
| RR right rear leg | (1, 4) → (1, 3) | (3, 4) → (3, 3) → (3, 2) | (2, 4) → (2, 5) |
| RM right middle leg | (6, 4) → (6, 3) | (8, 4) → (8, 3) → (8, 2) | (7, 4) → (7, 5) |
| RF right arm | (11, 4) → (11, 3) | (13, 4) → (13, 3) → (13, 2) | (12, 4) → (12, 5) |
| LR left rear leg | (3, 22) → (3, 23) | (1, 22) → (1, 23) → (1, 24) | (2, 22) → (2, 21) |
| LM left middle leg | (8, 22) → (8, 23) | (6, 22) → (6, 23) → (6, 24) | (7, 22) → (7, 21) |
| LF left arm | (13, 22) → (13, 23) | (11, 22) → (11, 23) → (11, 24) | (12, 22) → (12, 21) |

**How to bridge:** lay a scrap of cut-off capacitor lead or bare wire along the pads and solder it at each pad. A
blob of solder joining two pads works too. Use flux. After each port, look along the row of tails: no solder may join
two tails.

## 5. The outer tracks: data wire and - rail

![outer rails](../out/hub_build/06_outer_rails.png)

These run underneath along each side edge and out past the front edge.

| Wire | Row | From column | Windows (stripped and soldered) at columns |
|---|---|---|---|
| data, right (26 AWG purple) | 1 | 1 | 1, 6, 11 |
| -, right (18 AWG black) | 2 | 3 | 3, 8, 13 (on the - bridges) |
| -, left (18 AWG black) | 24 | 1 | 1, 6, 11 (on the - bridges) |
| data, left (26 AWG purple) | 25 | 3 | 3, 8, 13 |

- **Length:** cut each wire 60 mm, so about 25 mm sticks out past the front edge for the splices.
- **Windows:** strip 2 mm of insulation where the wire meets its pad. Score round the silicone with the knife, slit it
  between the scores, and peel it off. Solder it there and nowhere else; the insulation stays on everywhere between.
- **The data wire's windows** are where the jumpers of step 6 will land. Tin them now.

## 6. Data jumpers

![data jumpers](../out/hub_build/07_data_jumpers.png)

Six purple 26 AWG jumpers, each about 6 mm long, each going from a data pin's pad to the data wire's window. Five of
them pass over the - rail, which is insulated there.

- **Right side:** (1, 3) → (1, 1); (6, 3) → (6, 1); (11, 3) → (11, 1)
- **Left side:** (3, 23) → (3, 25); (8, 23) → (8, 25); (13, 23) → (13, 25)

## 7. The + rails and their jumpers

![plus rails](../out/hub_build/08_plus_rails.png)

- **+ rails:** 18 AWG red, 60 mm each, along **row 10** (right) and **row 16** (left), from column 2 out past the
  front edge.
  - Windows on the right rail at columns **2, 5, 12** and **13** (the capacitor's leg).
  - Windows on the left rail at columns **2, 5, 12**.
- **+ jumpers:** red 26 AWG, from each + pin's pad to its rail:
  - **Rear and arm ports:** straight in, along column 2 or 12.
    - right: (2, 5) → (2, 10) and (12, 5) → (12, 10);
    - left: (2, 21) → (2, 16) and (12, 21) → (12, 16).
  - **Middle ports:** these go round the standoff, along row 5 (or 21) to column 5, then in.
    - right: (7, 5) → (5, 5) → (5, 10);
    - left: (7, 21) → (5, 21) → (5, 16).
    - Press them flat to the board, clear of the dashed hex: the standoff sits there.

## 8. The capacitor, and the three splices

![capacitor top](../out/hub_build/08b_capacitor_top.png)
![capacitor underside](../out/hub_build/08c_capacitor_bottom.png)

**The capacitor:**
- **On top:** it lies flat along the middle, its leads at the front end bent down through **(13, 10)** and
  **(13, 12)**.
- **Polarity:** the **long lead (+) goes in row 10**, and the **striped side (-) toward row 12**. Fitted backwards it
  can burst.
- **Underneath:** solder the + lead onto the right + rail's window at (13, 10). Then give the - lead a black 26 AWG
  jumper, about 30 mm long, off the front edge to the - splice.

![splices](../out/hub_build/09_splices.png)

**The splices**, just in front of the front edge:

| Splice | What goes in it |
|---|---|
| **+** | both + rails, the XT30 pigtail's red, the adapter lead's V; the regulator's red later, in the robot |
| **-** | both - rails, the capacitor's - jumper, the XT30 pigtail's black, the adapter lead's G; the regulator's black later |
| **data** | both data wires, the adapter lead's D |

How to make one:
1. Slide the heat-shrink on first, well back.
2. Strip 8 mm off each wire.
3. Twist the ends together and solder them through.
4. Shrink the tubing over the joint with the heat gun.
5. Once all three are shrunk, tape them together.

The adapter lead's other end is the one from the calibration guide (step A4): three 26 AWG wires soldered to one of
the adapter's ports. In the robot the XT30 pigtail runs up through the top plate's wire slot to the XT30 pair on the
top plate.

## 9. The finished hub

![finished underside](../out/hub_build/10_final_bottom.png)
![finished top](../out/hub_build/10_final_top.png)

## 10. Test it with the meter and the bench supply, before any servo

![tests](../out/hub_build/11_tests.png)

**A. Power off, meter on the beep (•)))):**
1. **Every port:** probe the pin inside the header's opening with one tip.
   - Pin 1 beeps to the data splice, or to the adapter lead's D end.
   - Pin 2 beeps to the XT30's + pin.
   - Pin 3 beeps to its - pin.
2. **Neighbouring pins** of each port (1–2 and 2–3): no beep.
3. **The XT30's + and - pins:** a short chirp, then **0L**. That's the capacitor charging from the meter, and it's
   right. A steady beep means a short somewhere: find it before going on.
4. **The data splice against + and against -:** no beep.

**B. Bench supply, current limited:**
1. Set the supply up as in the calibration guide (A1), but with the **current limit at 0.20 A** for this test, and
   7.40 V.
2. With the supply off, plug the bench lead into the hub's XT30, then switch on.
   - A brief current spike as the capacitor charges, then about 0.00 A: right. A few mA more is the adapter's own
     circuit, if its lead is on.
   - The **C.C lamp stays lit and the voltage drops:** a short. Switch off at once and go back to A.

**C. Supply on, meter on DC volts 20 (V⎓ 20):**
1. **Pins 2 and 3 of every port** (red tip on pin 2, black on pin 3): **+7.40 V**.
   - -7.40 V: that port's pins are on the wrong rails.
   - 0 V: that port's + or - isn't connected.
2. **Pin 1 against pin 3:** never 7.4 V. It reads near 0 V with no adapter on, or the adapter's idle level if it's
   fitted.
3. Switch the supply off. The hub is ready for a servo.

In the robot, before the Pi is plugged in, check the regulator's output with its jumper on 5 V: 5.0–5.3 V.

## 11. The calibration offcut

![offcut](../out/hub_build/12_offcut.png)

For the one-servo bench before the hub is needed. The offcut is the strip that cut 2 left, as it is: columns 27–33,
rows A–O, with its frame. The pads are named with the board's printed labels, read on the printed side.

1. **The header:** fit one header on the printed side at the **row O edge** (the cut), opening facing out, its tails
   in **row K** at columns **28, 29 and 30**. Pin 1 (data) is in column 30, + in 29, - in 28.
2. **The chains** (underneath):
   - data K30 → L30 → M30;
   - + K29 → J29 → I29 → H29;
   - - K28 → L28 → M28 → N28.
3. **The five wires:** each lapped onto its pad, as in the table below. Each circuit leaves by its own side, crossing
   nothing.
4. **Strain relief:** tape the bench wires down to the board, so the joints never carry the cable's pull.
5. **Test:** as in step 10, for its one port.

| Pad | Wire |
|---|---|
| M30 | adapter D |
| I29 | adapter V |
| H29 | bench +: the female XT30 lead's red |
| M28 | adapter G |
| N28 | bench -: the female XT30 lead's black |

The tutorial's "one adapter lead for both" applies: later the adapter lead's far end moves from this offcut to the
hub's three splices.

## 12. Harambot: does the same layout work?

![harambot](../out/hub_build/13_harambot.png)

The **circuit and the joints are the same**: Harambot also has six chains on six headers (two legs, two arms, neck and
tail; `parts/ELECTRONICS.md`). The **cut board doesn't fit it**, though:
- Harambot's CAD holds the **whole 6 x 8 cm board**, upright behind its battery, by its four corner holes, with the 5 V
  regulator on it.
- It keeps components off a 6 mm strip at each end, where the screw heads are.

So **don't cut Harambot's board.** The crab's 52 mm between port edges doesn't fit across the board's 26 rows either.
Instead, put the port edges on the board's two **long** edges:
- headers with their tails in **rows D and W**: arms and neck at the top, legs and tail at the bottom;
- the rest of the layout the same, each track counted in from its own edge, which puts the two sides one pitch further
  apart than on the crab;
- the block about 15 columns wide, leaving room for the regulator;
- no standoff holes.

**This is a proposal only:**
- Harambot's design is another session's, and its checks only run when you ask.
- Its CAD doesn't place the headers yet.
- Its `electronics.json` lists five chains (no tail) where `parts/ELECTRONICS.md` lists six.

Have Harambot's port edges and port count confirmed in its own design before you solder that board.

## In the CAD

The capacitor moved to match this layout (`cad/crab_hd1910.py`, `hub_capacitor`). It now lies along the middle of the
board with its leads at the front end; before, it lay across the back corner, where no rail could reach it. The
headers, the standoffs, the board and the bottom plate are unchanged.
