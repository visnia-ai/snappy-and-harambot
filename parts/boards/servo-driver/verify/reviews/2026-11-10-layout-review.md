<!-- Independent review of the routed board by a separate reviewer agent on 2026-11-10 (the board as of commit dc57f86,
before the changes it led to). Kept as received; what was done about each finding is in ../../VERIFICATION.md. -->

# Servo driver board r1: independent layout review

**Verdict:** the routing is electrically sound and KiCad's DRC is genuinely clean, but I would not release the files yet. Two places put pack-voltage copper too close to where a screw or a soldering iron goes, on a board with no fuse. A further group of cheap fixes covers the socket supply pins, the buck's input feed, test pads and silkscreen. Copper resistance is not what limits 10 A or 20 A; heat from the two pass FETs is.

Nothing in the repository was touched. I worked on a copy of the board; scripts and pictures are in the review session's scratch folder (`rev`, not kept) (pictures in its `img` folder).

**How the numbers were made**
- **Geometry:** read from the board file with pcbnew (pads, tracks, vias, filled zones) and rasterised at 0.02 mm.
- **Resistance:** my own resistive-grid solve, 0.05 mm cells for the rail and 0.1 mm for ground, copper at 20 °C, 20 µm barrel plating, JLCPCB's standard 1.6 mm stackup. Hot copper is about 25 % higher.
- **Inner copper:** the board file states none, so I ran both 17.5 µm (JLCPCB's default) and 35 µm.
- **Temperatures:** a four-layer conduction sketch, still air at 10 W/m²K on each face (15 in brackets). Treat these as estimates, good to perhaps ±30 %.
- **DRC:** my rerun on the copy shows no copper findings, only the known U3 warning plus library-table messages caused by my copy.

## 1. Servo current path

| Segment | Measured | Result |
|---|---|---|
| J1 + pad (103.3, 97.25) to Q1 drains, VIN_RAW pour 59.8 mm² | solid, no neck | 0.18 mΩ; 18 mW at 10 A, 71 mW at 20 A |
| FET_S between Q1 and Q2 | 2.3 mm wide, 1.1 mm long; two of three source rows face each other | 0.26 mΩ; 26 / 105 mW |
| VSW patch, 12 vias 0.8/0.4 at (121.8-124.2, 97.4-101.45) | rings 0.31-0.42 mm from Q2's drain pads | column nearest Q2 takes 10.5-12.1 % per via: 1.2 A at 10 A, 2.4 A at 20 A |
| In2 plane, Q2 drains to socket pin 2, 17.5 µm | includes vias and reliefs | J10 2.34, J11 2.01, J12 1.95, J13 1.83, J14 1.96, J15 2.40 mΩ |
| Same, 35 µm | | 0.99-1.27 mΩ |
| Six sockets sharing equally | | 0.90 mΩ: 74 mW at 10 A, 297 mW at 20 A (0.52 mΩ at 35 µm) |
| Socket pin 3 to J1 - pad, three layers, 17.5 µm inner | 11-12 spokes per pin | 0.59-0.89 mΩ per socket; 47 mW at 10 A, 187 mW at 20 A shared |
| J1 - pad (103.3, 102.75) | 1.2 mm spokes: 2 on F, 4 on In1, 4 on B | 48 mW within 3.5 mm at 20 A |

Whole copper loop for the worst single socket (J15) is about 3.7 mΩ: 45 mV and 0.54 W at 12 A. The two FETs are 12.6 mΩ typical and 16.4 mΩ maximum cold.

**Socket supply pins.** Each socket's pin 2 touches copper on one layer only (In2), through two spokes.
- KiCad draws four 45° spokes. Pin 1's square clearance removes two; pin 3's 2.6 mm clearance circle clips the other two from 0.8 mm to about 0.5-0.6 mm.
- At 12 A on 17.5 µm copper this costs about 0.6 mΩ and 86 mW, with more than 300 A/mm² over about 1 mm².
- The necks are 0.3-0.4 mm long, so I estimate only a few kelvin of rise; this will not burn at 12 A.
- It is still the single connection of a 12 A pin, on a layer nobody can inspect or repair. Pin 3 has six times the spoke width.

**Plane openings.**
- In2: a 4.7 × 20.2 mm slot along J3 (x 128.7-133.4, y 89.9-110.1), and 3.7 × 2.6 mm at every socket.
- In1: 4.2 × 5.8 mm under the via array, 4.7 × 10.9 mm at J3 pins 5-8, 4.6 × 2.6 mm per socket.
- Sockets are 5.4 mm of solid plane apart, so the rows are not continuous slots. None blocks servo current.

**Heat is the real limit.**
- At 10 A the FETs dissipate up to 1.07 W each (8.2 mΩ maximum, 1.3 hot factor); at 20 A, 4.3 W each.
- The board sheds heat at about 18 K/W (12).
- Q1's drain pads sit at 51 K/W for Q1's own loss plus 21 K/W from Q2's. Q2's are 44 + 21, because Q2 has the vias into In2 and Q1 has only its 60 mm² top pour.

| Load | FET pads | Underside at the three standoffs |
|---|---|---|
| 10 A, Pi at 3 A | +92 K (+71) | +53 to +62 K (+33 to +41) |
| 10 A, Pi at 1 A | +81 K (+65) | +40 to +50 K (+25 to +34) |
| 5 A, Pi at 1 A | +22 K (+17) | about +15 K (+10) |
| 2.5 A average walk | +9 K (+6) | about +7 K (+4) |

- Junctions run a further 16-24 K per watt above the pads (my recollection of the AO4447A sheet; check it).
- So 10 A continuous puts junctions near 110-135 °C in a 25 °C room.
- The standoff seats cross PLA's 57 °C somewhere between 8 and 10 A, sooner inside a closed body.
- 20 A is a matter of 1-3 seconds from a cool start, not 10 (same datasheet caveat).
- 35 µm inner copper improves Q1 by only about 5 K/W.

## 2. Buck converter against TI's guidelines

- **Input loop: good.** C14 sits 0.65 mm from pins 1 and 2 (loop about 3 mm²), C12 directly behind it.
- **Input feed: poor.** Pin 2 reaches the rail only through 0.5 mm tracks (4.1 mm, about 4 mΩ) and one 0.6/0.3 via at (146.705, 124.35). That carries up to 2.8 A at a 6 V pack. TI asks for wide VIN paths.
- **C13 is not on that copper.** It has its own via at (150.3, 119.75) and joins C12 only through the plane.
- **Switch node: good.** 13.0 mm² in all, solid In1 beneath.
- **Boot capacitor: acceptable.** 2.0 mm of 0.3 mm trace to pin 7, 1.5 mm of 0.5 mm to the switch node.
- **VCC capacitor: acceptable.** 2.6 mm from pin 6; its ground returns through one via and about 7 mm of In1.
- **Feedback divider: good.** FB node is 5.5 mm of trace, 2.5 mm from the nearest BOOT copper with VCC between.
- **Sense point: minor.** It is taken at the inductor's pad (node at 139.35, 104.5), not at the output capacitors. The 0.3 mm trace runs 10 mm along y = 104.9, 1.9 mm from the switch-node pad.
- **Ground and thermal pad: good.** Output and input capacitor grounds, pin 1 and the pad share one 156 mm² top piece; eight 0.3 mm vias reach In1 and B.Cu.
- **Paste on the pad.** Four of the eight vias sit inside the paste window (TI's own footprint). Inspect that joint.

## 3. Ideal diode and 5 V path

- **L1 to Q3 drains:** 2.8 mΩ (8 mV, 25 mW at 3 A) through a 1.65 mm strip.
- **Q3 sources to J3 pins 1 and 2:** 0.53 mΩ through five 0.8 mm spokes. Both are fine.
- **Bottom +5V traces** carry no load current:
  - J3.1 to Q6's emitter, 12.9 mm at 0.4 mm (sense only).
  - J3.2 to the 3.3 V regulator, 9.1 mm at 0.5 mm (under 60 mA).
- **Sensing error:** Q4's emitter tab joins the strip below the take-off to Q3, so the comparator sees Q3's drop plus about 5 mV of copper at 3 A. That is negligible against the transistor mismatch.
- **Via under Q6** at (130.9, 121.2) sits between its pads with 0.35 mm each side. Fine if vias are tented.

## 4. Bus section

- **Lengths:** TXEN 13.7 mm with two vias, BUS 13.1 mm, TX 33 mm, RX 21 mm, SERVO_DATA 89 mm with 1.6 mm stubs to each pin 1. None matters at 1 Mbit/s.
- **Return path:** every bottom-layer signal runs over In2, the servo rail, not ground. I estimate about 7 pF from the data line and 0.5 pF from TXEN to that plane, coupling 2-3 % of rail noise. Harmless, but there is no rail-to-ground ceramic near the sockets or buffers.
- **D2:** on a 1.6 mm stub off R8's pad, about 7 mm from J12 and up to 57 mm from J15. That is the right place to protect the buffers; it does little for the far sockets.
- **Clearance on the solder side:** the data trace runs 0.65 mm from the hand-soldered rail and ground pads of J10, J11, J13 and J14, and 0.65 mm from the pack + pad.
- **TXEN via** at (124.062, 104.05): its ring is 0.047 mm from R5.1's pad, hole wall 0.20 mm.

## 5. Ground planes and decoupling

- **In1** is one piece. No signal that matters crosses an opening; RX runs along the J3 clearance edge behind its 1 kΩ resistor.
- **Top ground** is nine pieces (770, 447 and 156 mm², six small ones on one or two vias each).
- **Bottom ground** is two pieces: the main one and a 45.7 mm² island under the bus area on two vias.
- **Slivers:** a dead-end 0.28 mm strip at (151.4, 105.3-107.7) on top, and a similar one at (105.2, 108.6) on the bottom.
- **Decoupling:**
  - U3: good.
  - U2: C9 at 1.9 mm.
  - U1: no capacitor of its own; C11 is 2.3 mm away.
  - U4: C10 at 2.6 mm, C11 at 5.2 mm of trace.
- **Bulk capacitors are lopsided.** The + pads have a solid pour and eight 0.4 mm vias. Each - pad has two 0.3 mm vias on 1.55 mm of 0.4 mm track.
- **Single vias:** C6 and C7 have one ground via each; D1's cathode has one via on 2.45 mm of 0.4 mm track.

## 6. Manufacturability and assembly

- **Fab limits:** nothing is at a limit except silkscreen text, which is exactly JLCPCB's minimum (1.0 mm, 0.15 mm line).
- **Thermal reliefs:** every hand-soldered plane pin is relieved; the J1 + pad is solid by design.
- **Tombstoning:** no risk found beyond the R5 via.
- **Board edges:** C22's pads are 0.45 mm from the bottom edge (courtyard 0.20 mm), C3-C5 pads 0.55 mm, C13 0.80 mm.
- **Test pads:** TP1 (rail) and TP3 (ground) are 0.7 mm apart. There is nowhere to hook a scope ground.
- **AUX pads J5:** 0.9 mm apart.
- **Silkscreen errors:**
  - Bottom "SWITCH" ends 0.04 mm from H1's hole and its first letters sit under the standoff.
  - Top "BUS" starts 2.0 mm from H1's centre, under a 5 mm screw head.
- **Silkscreen gaps:** no S1-S6 or AUX polarity on top. TX and RX are named from the Pi's side, which a harness builder can read either way.
- **Silkscreen correct:** socket pin labels, J3 labels and the polarity marks I checked are on the right pins; bottom text is mirrored.
- **Fiducials:** three, asymmetric; the pour stops 0.09 mm outside the mask opening.
- **Mounting holes, outer layers:** fine. Nearest parts to H3 are J13's housing (0.9 mm from a 5 mm head) and TP1 (1.0 mm).
- **Plugs:** socket mouths are 0.9 mm inside the edges with nothing in front. The XH headers clear their neighbours by about 1 mm, which makes C9, C10, C11, R7 and U4 hard to rework once J3 is fitted.
- **Assembly data:** fiducials and test pads are not excluded from the bill of materials, and fiducials not from the position file.

## 7. What the DRC cannot see

- The two blocking items below.
- A rail-to-ground short behind the switch is invisible from the pack pads while the board is off. Check at TP1/TP3 or the AUX pads before first power, and use a current-limited supply.
- The layout relies on tented vias (R5, Q6, vias 0.3 mm from pads). An earlier review quotes AISLER as not supporting tented vias.
- The rules file says rail and ground copper are checked by `verify/pdn.py`. That file does not exist, nor do `spec.md` and `VERIFICATION.md`, which the sources cite.
- The pack lead has no strain relief.

## Checklist (azonenberg layout checklist)

| Section | Pass | Fail or partial | Not applicable |
|---|---|---|---|
| General | DRC clean | Sign-off record (`VERIFICATION.md`) missing | |
| Decoupling | Close to pins | Low-inductance mounting: single dog-bone vias throughout | |
| DFM | Rules within capability; not pushing limits; fiducials present, asymmetric, clearance (marginal) | Stackup and copper weights not specified; finish not specified; no layer markers | Impedance, panel items |
| Footprints | Symbol and pinout (earlier audits; I re-derived socket handedness for both rows); mask apertures | Current capability: socket contact and SO-8 FETs at 10 A. 1:1 print and 3D check not evidenced | FPC |
| Differential pairs | | | All |
| High speed | Aggressor clearance | Reference changes: bottom signals over the rail plane, harmless at this speed | Length match, edge launch, RF items |
| Power | | Slots (J3, sockets); width (socket spokes, buck feed) | |
| Sensitive analog | Feedback divider placement | | Guard rings, microphonics |
| Mechanical | LED on top; plug clearance; outer-layer screw clearance; no collisions | Inner-layer clearance at holes; test-point probe clearance; capacitors at the edge | Heatsinks, shields. Enclosure fit not checked |
| Thermal | Reliefs; solid joints on power parts; balance | Q1's copper is small | |
| Paste | No paste on test pads | Four open vias in U3's pad (accepted footprint) | QFN |
| Mask | Apertures present | Expansion is 0, left to the fab | SMD/NSMD |
| Silkscreen | Size; density; traceability; serial box; mirroring; test labels | Text at a drill ("SWITCH") | |
| CAM | Fills and DRC current in the board file | No Gerbers, drill or placement files exist to check | Flex |

## Ranked list

**Blocking** (neither is a certain failure; both end in a short across an unfused pack and take a line or two in `layout.py`)
1. **Inner planes at the screw holes.** In1 (ground) and In2 (rail) both stop 0.34 mm from the wall of each unplated 2.7 mm hole (H1, H2, H3); the outer layers stop 1.91 mm away. The keep-out in `copper()` covers F and B only. A chafing M2.5 thread can bridge rail to ground inside the hole. Add In1 and In2, at least 1 mm from the wall.
2. **Pack pads J1.** On top, the + pour sits 0.49 mm from the - pad around 192° of its rim (6.4 mm). The two pads are 1.7 mm apart. On the solder side the data trace is 0.65 mm from the + pad. Cut the pour back to 1.5 mm or more from the - pad (Q1's drains start at x = 106.25, so an L shape works), widen the pitch, and move the data trace.

**Should fix**
1. Socket pin 2: make it solid on In2, or use square-on spokes, or add an outer-layer patch with two vias.
2. Write fab notes: stackup, finish, tenting, and 35 µm inner copper (this halves rail resistance to 1.0-1.3 mΩ per socket).
3. Give Q1 more copper (a bottom pour with vias), and state the rating honestly: about 8 A continuous in still air, 20 A for 1-3 s.
4. Buck input: a small pour joining pin 2, C14, C12 and C13, with three or four vias.
5. Move TP1 and TP3 apart, add a ground hook, and widen the AUX pad pitch.
6. Move the data trace at least 1.2 mm from the socket pads on the bottom.
7. Add ground vias at the bulk capacitors' - pads, and second vias at C6, C7 and D1.
8. Silkscreen: move "SWITCH" and "BUS"; add S1-S6 and AUX polarity on top; label "PI TX" and "PI RX".
9. Move the TXEN via 0.3 mm off R5.
10. Move C22 in from the edge.
11. Exclude fiducials and test pads from the bill of materials and placement data.

**Notes**
- Feedback sensed at the inductor pad rather than the output capacitors.
- The 20 mm J3 slot in In2.
- Bottom signals over the rail plane.
- The two slivers.
- A 69° trace junction at R8.2.
- Fiducial margin of 0.09 mm.
- Paste over open vias in U3's pad.
- Mask expansion left at 0.
- Custom footprints (J1, J5, J10-J15, test pads) show no reference on the assembly drawing.
- `audit_input.md` is stale.

## Not checked

- Gerbers, drill, placement and BOM files: none exist yet. That includes part rotations in JLCPCB's preview.
- The STEP model, and fit in the robot (heights above the board, standoffs, harness lengths).
- AISLER's inner copper and its handling of tented vias; JLCPCB Economic assembly limits for the 6.9 mm capacitors and edge-close parts.
- The AO4447A thermal figures quoted from memory, the servo cable's real pin order and gauge, and anything measured on hardware.
- Whether the zone fills are current: I did not refill.
- AC behaviour: buck stability, EMI, ringing.
