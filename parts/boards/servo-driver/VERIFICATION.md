# Servo driver board r3: verification record (2026-11-10, r3 on 2026-12-07, four more checks on 2026-12-08)

KiCad's own checks only show that the drawing agrees with itself. This file lists everything that was done to
show the board is right, what each check found, and what no check before the first power-up can show.

**r2** (the afternoon of 2026-11-10) added a resettable fuse in each socket's + on the underside, took another
maker's MMBT3906 and left the unused I2C socket off. **r3** (2026-12-07) moved the six fuses to the top side in the
1206 case, where the fab fits them; put the two plug headers on the fab's list; removed the never-fitted I2C
socket with its two nets to make the room; and took a lamp and a transistor that JLCPCB loads without a fee. The
four independent reviews (10-12) were of r1 and the fifth of r2's fuses; r3's change was given to a sixth reviewer
(section 5), whose findings changed the board once more the same day (rail vias moved off the data trace, wider
fuse stubs, four new checks). Checks 1-9 and 13-15 below were all run again after that, and their results here are
of the board as it now is. Reviews 10-12 were not repeated: the circuit is r2's but for the lamp, the transistor's
maker and the removed I2C socket, which the sixth reviewer looked at.

**2026-12-08, before an order:** four more checks (17-20 below; `verify/reviews/2026-12-08-pre-order-checks.md`).
Two of them changed what goes to the fab. The placement file had eight polarised parts turned wrongly against
JLCPCB's own drawings of them (check 20): corrected. The board had none of the tooling holes JLCPCB's assembly
line requires (check 19): three were added, with no other part, track or via moved (check 18's script, run before
and after). Checks 1-9, 14 and 15 were run again on that board, and the numbers here are its.

## 1. Checks and results

| # | Check | How | Result |
|---|---|---|---|
| 1 | Electrical rules | KiCad 10.0.7 ERC on the generated schematic (`schematic.py`) | 0 errors, 0 warnings |
| 2 | Netlist as intended | the netlist KiCad reads from the schematic against the one written in `schematic.py` | 0 differences (77 parts, 29 nets) |
| 3 | Design rules | KiCad DRC with the stricter of JLCPCB's and AISLER's published limits (`layout.py`: `FAB_RULES`, `DRU`), every check an error; since r3's review a rule of the board's own: the data net 0.6 mm from the rail before the fuses | 0 errors; 1 warning, signed off (below) |
| 4 | Board against schematic | DRC schematic parity | 0 differences; 0 unconnected |
| 5 | Each power pour in one piece | `layout.py check_power`: the filled copper of each pour joins all its pads | pass |
| 6 | No via on another net's copper; each fuse in series and on copper of the stated width | `layout.py check_shorts`, before KiCad saves the board; `check_fuses` (r3): each socket's + net is its fuse's pad and that socket's pin and nothing else, on top-side tracks of 1.3 mm or more with no via; the rail's stub to each fuse 1.4 mm or more, on two or more 0.4 mm vias within 3 mm | pass (`check_fuses` was tried with its two width limits raised past the drawn widths and with a via planted on one fuse's net: it reports each) |
| 7 | Netlist from the manufacturing files | `verify/gerber_netlist.py`: the four copper Gerbers and the drill file redrawn without KiCad, joined, compared with the IPC-D-356 netlist | 295 points on 32 nets: 0 opens, 0 shorts; its self-test finds an injected short and an injected open |
| 8 | Voltage drop of the servo current | `verify/pdn.py`, from the same files | section 2 |
| 9 | Power switch, ideal diode, bus timing | SPICE (`verify/sim.py`, KiCad's ngspice) | section 3 |
| 10 | Every pin against its datasheet | two independent reviewers, with the netlist and footprints but not the designer's reasoning (`verify/reviews/`) | all pins, polarities and ratings confirmed; findings in section 5 |
| 11 | Against the reference circuits and Snappy's documents | a third reviewer: Waveshare's, XGO-Duck's and Feetech's schematics, the servo's datasheet, the Pi's power rules | one resistor differed from every reference: corrected; section 5 |
| 12 | Layout | a fourth reviewer, with the routed board | two findings it ranked blocking and ten more, all acted on: section 5 |
| 13 | Footprints against the makers' 3D models and drawings | TE's STEP of the socket against the footprint in the exported board (each body 2.2 mm past pin 1 and 1.6 mm past pin 3, mouth 0.9 mm inside the edge); KiCad's library footprints for the rest, land patterns confirmed by reviewer 2; r3's fuse on its maker's land pattern (pads 1.0 x 1.8 mm, 1.8 mm apart: BHFUSE's BSMD1206L datasheet) | pass |
| 14 | In Snappy's CAD | `robots/snappy-v1-board`: Snappy v1's CAD script with the board fitted (its own build), then the repository's design checks (`checks.run --quick`, rounded build, 2026-12-08 17:47, on the board with its tooling holes) | the build's own clash test at the standing pose: none, with each fuse drawn at its maker's largest body (3.5 x 2.0 x 1.3 mm; nearest to a fuse: its socket's housing at 0.6 mm, a standoff screw's head at 1.3 mm, the switch plug at 2.1 mm, no printed part within 6.6 mm); the board's sockets 0.00 mm from the hub's; 13 of 15 checks pass (spec, MuJoCo 1:1, motion, interference, centre of mass, geometry, edges, printability, fasteners, holes, fits, attachment, cables). Two fail: print files (Snappy v1's own `battery_gate` STL, one zero-area triangle, unchanged from its report of 2026-11-08; 69 of the model's 70 print files matched Snappy v1's in shape on 2026-12-04, the bottom plate differing by up to 0.3 mm at some rounded edges because Snappy v1's stored build was not current that day, nor on 2026-12-07 and 2026-12-08; not compared again) and part models (new: the two JST XH plug housings are blocks, a placeholder until JST's own STEP models are downloaded, which its page allows only against the downloader's personal details) |
| 15 | Spacings no rule states | `verify/spacing.py`, on the Gerbers: inner planes to the mounting holes' walls, other copper to the pack's pads, the data trace to hand-soldered pads; r3's top-side fuses: their pads to the data net, their nets' copper to the data net, their pads to the wire pads soldered by hand; since r3's review, on every layer: copper at the pack's voltage to the data net, and the switched rail to the ground pads soldered by hand | 1.2 mm; 0.78 mm or more on every layer (the + pour 1.48 mm from the - pad); 1.26 mm; fuse pads 1.28 mm from the data net (limit 1.2), their traces 0.5 mm (limit 0.4, under mask and under the socket's housing), 1.8 mm from the nearest wire pad (limit 1.5); the rail before the fuses 0.57 mm or more from the data net on every layer (limit 0.5; top 0.68, inner 0.68 and 0.57, bottom 0.64; before the review's fix 0.25 on the bottom, and the check first has to find a via planted there at 0.25); the switched rail 1.24 mm from the nearest hand-soldered ground pad (limit 1.2); since 2026-12-08, copper on all four layers 0.49 mm from each tooling hole's wall (limit 0.4: outside the opening in the solder mask) |
| 16 | Parts can be bought | LCSC stock of every number in the BOM on 2026-11-10; the five lines r3 changed on 2026-12-07 (`docs/bom.md`) | all in stock at JLCPCB; the socket only at DigiKey, Mouser, Farnell (JLCPCB holds one piece) |
| 17 | The simulated circuits at their parts' tolerances | `verify/corners.py`: every value that has a tolerance at each of its ends alone, then all at their worst ends together, then 200 random boards; each result against a limit with its reason. It first has to find three known errors (the first design's gate capacitors, R5 at 200 k, Q6 60 mV low) | section 3: the power switch and the ideal diode inside every limit at every corner; **the bus driver's release time over its limit at the corners; the switch opened after a long stall over the FET's limit** (both stated under Limits in `spec.md`; no change to the board) |
| 18 | What on this board no full review has seen | `verify/rev_diff.py`: r1 as the four reviewers had it (rebuilt from its commit's own scripts; its IPC-D-356 netlist equal to the committed one) against the board now: every part, the net on every pad, every track and via, every pour's outline | 61 parts where they were; **16 nets routed exactly as reviewed, track for track** (the converter, the ideal diode, the power switch, the direction logic); 7 routed differently, all at the fuses, the bus parts, the lamp, the switch lead and the 3.3 V link: seen by the fifth or sixth reviewer, except the sixth review's own fixes and the tooling holes, which scripts alone checked |
| 19 | JLCPCB's rules for its assembly line | `verify/assembly_rules.py`: the Economic line's limits, its minimum spacing between parts by package, its tooling holes (its pages, read 2026-12-08). It first has to find a part pushed against its neighbour and the holes taken away | limits met (pin pitch 0.95 mm against 0.4); 95 pairs of parts within 3 mm, the closest 0.25 mm above its limit; **the board had no tooling holes, which that line requires: three added** (1.152 mm, unplated, 43.6 mm between the farthest two, 0.77 mm or more from any track, via or pad) |
| 20 | Each fitted part against JLCPCB's own footprint for its part number | `verify/jlc_footprints.py`: JLCPCB's drawing of each of the 29 part numbers (its EasyEDA library, read 2026-12-08) laid on the board at the placement file's point and rotation; each of its pads must lie on our pad of the same function (pin names, a capacitor's "+", a connector's pad numbers and body). It first has to find six known errors | **8 of the 19 polarised parts were turned wrongly in the placement file:** C3-C5 and D2 reversed, J2 and J3 half round, U2 and U3 a quarter round. `fab.py` now corrects by part number instead of by package: 56 of 56 fit, pad centres within 0.21 mm of ours, no lead more than 0.1 mm past our copper. JLCPCB's pin names agree with ours on all 14 parts that have them |

**Where check 15's limits come from** (the sixth reviewer's point: a limit set just under what was reached is a
guard against change, not a criterion). 0.4 mm behind a fuse is the gap between the socket's own data and + pins,
which nothing on the board can widen (the traces are drawn at 0.5). 0.5 mm before the fuses is 2.5 times the fab's
0.2 mm gap and more than that pin gap: there a bridge would put the unfused pack on the bus buffers, and the
design rule draws it at 0.6. 1.2 mm to pads soldered by hand is the first layout review's figure for what a slip
of solder bridges. 1.5 mm from a fuse to a hand-soldered pad is the maker's own figure for an iron near the part.
None of these is from an outside standard.

**The one DRC warning** (`footprint_type_mismatch`, U3): KiCad's own footprint for TI's HSOIC-8 is a surface-mount
part whose eight thermal vias are through-hole pads, which this check reports. Marking U3 through-hole instead
would drop it from the placement file. Inspected; not an error.

**One check left at KiCad's default "ignore"** (`footprint_filters_mismatch`): run once as an error, it found two
real mistakes (the 3.3 V regulator needed the SOT-23-3 pattern; the I2C socket needed the symbol with mounting
tabs; that socket is gone since r3), both fixed. What remains are the board's own connector footprints under generic connector symbols.

## 2. Servo current (from the manufacturing files; `verify/out/pdn.json`)

HD-1910: 0.9 A at rated torque, 2.0 A stalled (7.4 V). Copper only unless said; FETs at 10.5 mΩ each (hot, datasheet
maximum).

| Load | Copper drop to the worst socket and back | Its fuse (4-22 mΩ) | From the pack's pad, FETs hot, fuse at its most | Heat in the copper | In the six fuses | In the two FETs |
|---|---|---|---|---|---|---|
| 10 A, shared by the six sockets | 22 mV | 7-37 mV | 0.28 V | 0.31 W | 0.07-0.37 W | 2.1 W |
| 20 A peak, shared (above the fuses' hold current: seconds) | 45 mV | 13-73 mV | 0.56 V | 1.2 W | 0.3-1.5 W | 8.4 W |
| One chain at its fuse's hold current (3 A), farthest socket | 19 mV | 12-66 mV | 0.15 V | 0.07 W | 0.04-0.20 W | 0.19 W |
| One chain of five at rated torque (4.5 A): between its fuse's hold and trip currents | 29 mV | 18-99 mV | 0.23 V | 0.15 W | 0.08-0.45 W | 0.43 W |
| One chain of six at rated torque (5.4 A): between its fuse's hold and trip currents | 35 mV | 22-119 mV | 0.27 V | 0.22 W | 0.12-0.64 W | 0.61 W |
| One chain of six stalled (12 A): its fuse opens within 5 s (datasheet, from 8 A) | 77 mV | | | 1.1 W until it opens | | |
| A short some cables down one chain (18 A, the top of the estimate): the fuse opens, how fast is not published | 116 mV | | | 2.4 W until it opens | | |

Copper resistance per socket: 3.3-5.3 mΩ on the + side (Q2 through twelve vias and the inner plane to the fuse's
two or three vias, a 1.4 mm stub to the fuse's pad, and from its other pad a 1.3-1.4 mm trace 3-7 mm long to the
pin), 0.9-1.3 mΩ on the - side (three ground layers back to the pack's pad); pack pad to Q1 0.5 mΩ; between the
FETs 0.6 mΩ.

**A pass or fail of its own (r3's review):** the trace from a fuse to its socket is 1.3 mm at the least, which by
IPC-2221's formula for a long outer trace of 35 µm copper warms by 11 K at 3 A, 27 K at 4.5 A, 41 K at 5.4 A and
52 K at 6 A, the current from which the fuse must open. `pdn.py` fails above 60 K at 6 A (45 °C inside the body
plus 60 K is the 105 °C TE rates the socket's housing for). The real traces are 3-7 mm long between a pad and a
pin, so they run cooler than the formula's long trace; above 6 A the current lasts only until the fuse opens.
The largest current per millimetre of copper width is at F6's pad (3.2 A/mm at 3 A, 13 A/mm at 12 A). The fuse itself is 4 mΩ as delivered and at most 22 mΩ after a trip (its datasheet), so it and the
copper now weigh about the same in a socket's drop. Inner copper taken as 0.5 oz. The 5 V path loses 12 mV in
copper at 3 A. (r1, without fuses: 1.7-2.3 mΩ on the + side; r2, with 1812 fuses of 10-50 mΩ on the underside:
5.4-5.8 mΩ; the independent reviewer's own solve of r1's first layout gave 1.8-2.4 and 0.6-0.9 mΩ.)

## 3. Simulation (`verify/out/sim.json`; models fitted to the datasheets, loads as stated: estimates)

| Case | Result |
|---|---|
| Switch on into 810 µF + an assumed 2200 µF in the servos | rail rises at 3.0 V/ms; 11 A peak for 3 ms; Q2 takes 0.08 J (about 22 K) |
| The board's own capacitors only | 4 A peak |
| Pack plugged in, switch open | gate moves 0.73 V (threshold 1.2 V minimum); rail stays at 0 |
| Pack plugged in, switch closed (or J2 jumpered) | the same soft start: 11 A |
| Pack reversed | 80 nA; rail within 30 µV of 0 |
| Pack at 6.0 V | gate drive -4.9 V |
| Switch off with 12.6 A of stalled servos | Q2 takes 0.5 J over 88 ms, about 50 K of junction rise (first design: 2.4 J, about 150 K) |
| Switch off while walking (3.3 A) | 0.07 J, about 10 K |
| Ideal diode, 0.05 to 3 A | 49 to 58 mV lost; 28 to 76 mV with 20 mV of mismatch between Q4 and Q6 |
| Pi on USB (5.25 V), board off | no current into the board; Q4's base-emitter sees 3.7 to 4.6 V in reverse (limit 5 V) |
| Board switched off with the Pi on USB | 0.2 A back for under a millisecond, then none |
| Bus direction signal at 1 Mbit/s | driver on 63 ns after TX falls; holds 0.55 µs after TX rises (the bus needs 30 ns to rise); released after 0.89 µs |

**The same circuits at their parts' tolerances (check 17; `verify/out/corners.json`).** Ranges: the FETs' threshold
and gain over their datasheet's range, capacitors ±17 % (tolerance and temperature; less with bias), resistors 1 %,
the pack 6.0-8.4 V and 0.02-0.15 Ω, the servos' own capacitance from none to 4700 µF, the transistors' gain 100-300
and storage time from half to double, the supplies' and the Pi's levels, -10 to 60 °C. "Stack": every value at the
end that pushes that result the wrong way, together.

| Result | Nominal | Worst stack | Limit and why |
|---|---|---|---|
| Switch on: inrush | 11 A | 26 A | 74 A: the FET's pulsed rating |
| Switch on: Q2 warms by | 22 K | 38 K | 105 K |
| On with an empty pack: gate drive | 6.9 V | 4.8 V | 4.5 V: where the FET's resistance is specified |
| Switch off under 12.6 A of stalled servos: Q2 warms by | 48 K | 84 K | 95 K: 150 °C from a board at 55 °C |
| Pack plugged in, switch open: the rail reaches | 0.8 mV | 1.0 mV | 0.5 V |
| Bus driver on after TX falls (the first bit after an idle line; 63 ns within a run of bits) | 77 ns | 95 ns | 200 ns |
| Bus driver holds after TX rises | 554 ns | 297 ns | 60 ns: twice the bus's rise |
| **Bus driver released after TX rises** | **892 ns** | **1.8 µs** | **1.0 µs, one bit: not met** |
| Ideal diode: lost at 3 A | 58 mV | 99 mV | 100 mV |
| Pi on USB, board off: current into the board | none | none | 1 mA |
| The same: Q4's base-emitter in reverse | 4.5 V | 4.6 V | 5 V |

**The release time is over its limit at the corners.** After the last bit it sends, the driver keeps the bus high
for 0.89 µs as designed, 0.67 to 1.45 µs over the 200 random boards (about half of them over 1.0 µs) and 1.8 µs at
the worst stack. The limit is this record's own: the driver off before the stop bit ends. It costs something only
if a servo starts its answer within a microsecond of the stop bit. Feetech publishes no reply delay; the circuit
and its values are Feetech's own, which Snappy runs today on the Waveshare adapter. No value change brings the
worst stack under 1 µs (R5 at 10 k: 0.67 µs nominal, with the hold down to 0.49 µs). Left as it is; `docs/build.md`
has the scope measurement that settles it on the first board.

**The switch after a long stall is outside the sweep and over the FET's limit (estimate).** The 95 K above starts
from a board at 55 °C. After about ten seconds of six stalled servos (12.6 A through Q2: 1.3-1.7 W at the
datasheet's 31-40 K/W) the junction is already at 95-123 °C, and opening the switch then adds its pulse: 143-171 °C
with the nominal pulse, against the maker's 150 °C. A jammed robot is to be stopped by taking the torque off in
software or by pulling the pack's plug (Q2 then carries no current while its gate falls), not by the switch
(`spec.md`, Limits). A faster turn-off of the gate would remove it: a new revision.

**A slip found on the way:** the direction-signal simulation had always stopped at 9 µs of its 12 µs (ngspice's
"timestep too small") without saying so. The numbers quoted until now were measured before that point; with a
largest step of 1 ns the run completes and gives 63, 554 and 892 ns for 63.5, 555.5 and 891.5. `sim.py` and
`corners.py` now refuse a simulation that stops early.

## 4. Sign-off checklists (github.com/azonenberg/pcb-checklist, the items that apply)

**Schematic**

| Item | Status |
|---|---|
| ERC clean, exceptions signed off | yes (section 1) |
| Pin numbers of every symbol against the datasheet | yes (reviewers 1, 2); new since their review: Q4, Q6 (the same MMBT3906 as Q5, confirmed), D2 (SOD-523, pad 1 cathode on the line); since 2026-12-08 also against JLCPCB's own record of each fitted part, pad by pad (check 20) |
| Thermal pad on the right rail | U3's on ground, as TI requires |
| Cable pinning to the other boards | J3 named on both sides of the board; harness in `spec.md` and `docs/build.md`; TX and RX directions confirmed against Waveshare's header |
| Ratings of passives; ceramic capacitors derated | all inside their ratings (reviewer 2); the 22 µF 25 V at 5 V loses an estimated 10-20 % (4 fitted, as TI's table) |
| Reverse-voltage protection at the inlet; fuse | reverse: Q1. A fuse for the whole pack: none, by the user's decision of 2026-10-19 (the pack's own protection board); each socket has its own 3 A resettable fuse (since r2) |
| TVS at the inlet | D1 on the switched rail (on the pack side it would short a reversed pack) |
| Input capacitance and inrush | soft start, simulated |
| Regulator ratings against the load; LDO stable with its capacitor | buck 3 A against the Pi's 2.5 A; LDO under 60 mA of 200 mA, 1 µF ceramic as Torex asks |
| Decoupling at every IC | U1 (C11, 1 µF, 1.5 mm away), U2 (C9), U3 (C14 at the pins, C12, C13), U4 (C10, C11) |
| High-power parts can take the load | FETs: 8 A continuous by heat (reviewer 4's estimate), 20 A for a second or two; inductor 5.04 A saturation against 3.4 A peak |
| Logic levels | 3.3 V throughout; the servo reads 2-5 V as high; the buffers tolerate 5.5 V from the bus |
| Pull-ups on undriven lines | TX, bus, RX 10k; the buck's enable to the rail |
| TX/RX paired correctly | Pi pin 8 (TXD) to the driver's input, pin 10 (RXD) from the receiver, as on Waveshare's header |
| Defined states at boot | TX pulled up: the bus is released until the Pi drives its UART |
| ESD protection on lines leaving the board | servo data: D2 and R8; the switch lead: R2 (47k) into 0.23 µF at the gate (under 10 V for an 8 kV discharge) |
| Power outputs current-limited | the six servo sockets: a 3 A resettable fuse each (r2). The aux pads (J5) and the 5 V output: not fused (the buck limits its own output) |
| Test points on the rails; ground for a probe | VSW, 3V3, GND, BUS pads; 5 V on J3's pins; J5 pad 2 takes a ground loop |
| Power and thermal estimates | FETs 1 W each at 10 A: their pads 65-90 K above still air and the standoff seats 25-60 K (reviewer 4's conduction estimate, ±30 %); at Snappy's 2.5 A walk under 10 K; buck about 1.2 W at 3 A and 6 V in (reviewer 1); LDO 0.1 W |

**Layout**

| Item | Status |
|---|---|
| DRC clean | yes |
| Rules within the fab's capability, nothing at the limit | drawn at about twice JLCPCB's limits; AISLER's 0.30 mm ring for part holes met exactly by the XH footprints (0.35-0.375) and the sockets (0.35) |
| Stackup and finish stated | `spec.md`, `docs/build.md` |
| Fiducials | three, not symmetric, 1 mm copper in a 2 mm opening |
| Tooling holes for the assembly line | three of 1.152 mm, unplated, the mask 0.148 mm back, as JLCPCB asks of its Economic line (check 19) |
| Parts available in the chosen packages; symbol matches package | BOM checked against LCSC (reviewer 2) |
| Pin 1 from the top, not the bottom | footprints from KiCad's library; the sockets' against TE's drawing and model |
| 3D models checked against footprints | yes (check 13) |
| Width of planes and traces for the current | section 2 |
| Clearance for mating plugs, screws, standoffs | fit check 14; 3.3 mm bare laminate round each hole on both sides, the inner planes 1.2 mm from each hole's wall |
| Mounting holes isolated | unplated, no copper within 3.3 mm |
| Parts do not collide | courtyards checked by DRC; the mated plugs by the fit check |
| Thermal reliefs for hand-soldered pins, solid where heat must leave | reliefs on every through-hole pin's outer layers (0.8 mm spokes on the sockets, 1.2 mm on the pack's ground pad); the sockets' power pins solid into the inner planes; power parts solid; U3's pad on eight vias |
| Even heating of small two-pin parts | thermal reliefs on every 0603 and SOT-23 pad in a pour |
| No uncapped vias in pads | only U3's thermal pad (TI's own footprint) |
| No paste on test points | none |
| Silkscreen: size, off the pads, revision and date, a box for a serial number | 1.0 mm text; "servo-driver r3", "2026-12" and a 12 x 6 mm box underneath |
| CAM files: zones refilled and DRC rerun before export, exported together, looked at | `fab.py` refuses to export unless the DRC report is clean and newer than the board; check 7 reads the exported files back |

## 5. Reviewers' findings and what was done

The reports are kept as received in `verify/reviews/`.

| Reviewer | Finding | Its rank | What was done |
|---|---|---|---|
| 1 semiconductors | The first 5 V back-feed block (a FET switched from the servo rail) latches on through D3 once the board has been on, so a USB-powered Pi would feed the servos | blocking | replaced by the ideal diode of Raspberry Pi's HAT guide (Q3, Q4, Q6, R13, R14); simulated (section 3) |
| 1 | Switching off under stalled servos leaves Q2 half on for tens of milliseconds (beyond 150 °C) | should fix | C1 100 nF to 22 nF, C2 1 µF to 220 nF: 2.4 J to 0.5 J (about 50 K). A diode in the soft-start path was tried first and discarded: simulation showed it broke the soft start when the pack is plugged in with the switch closed |
| 1, 3 | D2 (SD05) may be 300 pF on the data line | should fix | ESD5Z5V-2/TR, 60 pF, one-directional, 5 V |
| 1 | Buck one output capacitor short of TI's table; C14 should be 220 nF | should fix | C22 added (4 x 22 µF); C14 220 nF |
| 1 | Notes: inductor's guaranteed saturation current is 5.04 A, not 6.3 A; at a 6.0 V pack the buck has about 0.2 V of headroom at 3 A; U2 can drive the Pi's RX before the Pi's 3.3 V is up; the lamp is very bright; D4's maker numbers the anode 1; a data-to-+ short kills D2 | notes | 5.04 A is enough (3.4 A peak); headroom noted here; R16 1 k added in RX; R9 4.7 k (and the lamp moved to the servo rail); D4 on the preview check list; bridge check before first power (`docs/build.md`) |
| 2 connectors, passives | TE 292253-3 cannot be bought at LCSC or JLCPCB | should fix | hand-soldered from a distributor; no LCSC number in the BOM |
| 2 | A servo chain's current exceeds the contact's rating on thin wire (3 A at 24 AWG, 1 A at 28 AWG) | should fix | r1: stated as a limit only. r2: a 3 A resettable fuse in each socket's + holds a chain to the contact's rating; the advice to feed long chains from both ends is withdrawn (a chain of five on one socket is the normal use; the user, 2026-11-10) |
| 2 | J3 had no LCSC number; three parts thin in stock | should fix | C157972; the thin ones named in `docs/build.md` |
| 2 | Socket holes of 0.85 mm could come out at 0.77 mm for 0.8 mm legs | note | 0.90 mm (TE's other figure), 1.6 mm pads |
| 3 reference circuits | R3 was wired base to emitter; every reference (Feetech, Waveshare, XGO-Duck) has it as a pull-up on TX | should fix | wired as the references; the extra 100 k pull-up dropped |
| 3 | R8 of 33 Ω eats up to 0.4 V of the servo's 0.45 V low level | should fix | 10 Ω |
| 3 | Keep TXEN short, no test pad on it; say where the harness lands and how the Pi's serial port is set; keep one 5 V source at a time; keep the Waveshare adapter for the bench; `spec.md` was missing | should fix | TXEN has no pad; harness and serial set-up in `spec.md` and `docs/build.md`; the ideal diode and the stated limit; `spec.md` written |
| 4 layout | Both inner planes (ground and servo rail) stopped 0.34 mm from the wall of each unplated mounting hole: a screw's thread could bridge them | blocking | planes kept 1.25 mm back from each hole (measured 1.2 mm on the Gerbers, `verify/spacing.py`) |
| 4 | The pack's + pour came within 0.49 mm of the pack's - pad over half its rim; the pads were 1.7 mm apart; the data trace ran 0.65 mm from the + pad on the solder side | blocking | pads 8 mm apart (4.2 mm of bare board between them); the pour an L, 1.48 mm from the - pad; 0.8 mm from either pad to any other copper on every layer; the data trace along the rear edge, 1.26 mm away |
| 4 | Each socket's + pin met the rail on one inner layer through two clipped spokes | should fix | solid into both inner planes (spokes kept on the outer layers for soldering); the + side fell from 2.3-2.8 to 1.7-2.3 mohm |
| 4 | Heat, not copper, is the limit: at 10 A the FETs' pads run 65-90 K above the air and the standoff seats pass PLA's 57 C between 8 and 10 A; 20 A for 1-3 s only; Q1 had little copper | should fix | rating stated as 8 A continuous (`spec.md`, Limits); Q1's drains and the pack's + pad given a second pour on the bottom through four vias |
| 4 | The buck's input reached the rail through 0.5 mm tracks and one small via; C13 was not on that copper | should fix | one pour for the VIN and EN pins and the three input capacitors, four vias into the rail's plane; R10 dropped (EN on VIN, as TI allows) |
| 4 | Test pads for the rail and ground 0.7 mm apart; the aux pads 0.9 mm apart; nowhere to hook a scope's ground | should fix | test pads 3 mm apart; aux pads 1.4 mm apart; the aux - pad is the ground hook (`docs/build.md`) |
| 4 | Data trace 0.65 mm from the sockets' hand-soldered pads on the solder side | should fix | 1.35 mm (checked: nearest hand-soldered rail or ground pad 1.26 mm) |
| 4 | The bulk capacitors' - pads on two small vias each; C6, D1 on one via | should fix | eight 0.8/0.4 mm ground vias between the - pads; two vias for every pad of 1206 size and up |
| 4 | Silkscreen: "SWITCH" at a hole, "BUS" under a screw head, no socket numbers or aux polarity on top, TX and RX readable either way | should fix | moved; S1-S6 and aux + and - on top; "PTX" and "PRX" on top, "PI TX" and "PI RX" underneath (the Pi's own pin names) |
| 4 | The TXEN via 0.05 mm from R5's pad; C22's pads 0.45 mm from the edge | should fix | via 0.4 mm away; the four output capacitors moved up, 0.75 mm from the edge |
| 4 | No fab notes: stackup, finish, tenting, inner copper | should fix | `docs/build.md` section 1: tented vias, 1 oz inner copper where offered (the analysis here assumes 0.5 oz) |
| 4 | Notes: feedback sensed at the inductor's pad; bottom signals over the rail plane with no rail-to-ground ceramic near the sockets; ground slivers; AISLER does not tent vias; no strain relief on the pack lead; J3 hard to rework round once fitted | notes | slivers gone (fills 0.3 mm minimum); AISLER's untented vias and the strain relief noted in `docs/build.md`; the others left as they are (a few millivolts, and a 1 Mbit/s signal) |

The fifth review (2026-11-10, of r2's fuse change; the reviewer read the fuse's and the transistor's datasheets and
JLCPCB's part page, and measured the board file):

| Finding | What was done |
|---|---|
| Each fuse stood across the edge with a pad 0.8 mm from the data pin's, on a land 5.75 mm long against the maker's 7.0 mm. A bridge there puts the pack on the bus buffers | The fuses turned to lie along the edge on the maker's land pattern (pads 1.78 x 3.15 mm, 3.45 apart), 3.1 mm from every pin's pad; measured on the Gerbers (check 15, which now fails under 2.5 mm) |
| The fuse covers shorts, not overload: 14 s at 6 A, 1.2 s at 10 A, 0.23 s at 15 A (typical curve, ±30 %); five servos at rated torque (4.5 A) can run a minute or more, 50-90 K on 28 AWG wire (estimate). The record said "within seconds from 6 A" | The record and the report corrected; bring-up step 11 measures the cable's gauge; sustained chain current is the software's to limit |
| An open fuse leaves its unpowered servos on the shared data line; if their inputs clamp to the dead supply the idle level collapses and every chain may go silent (estimate, untested) | No fix on this board (XGO-Duck's is the same); stated under Limits; bring-up step 12 tests it |
| The tripped state is 1.4 W typical and up to 125 °C (datasheet), not 1 W and 100 °C | Corrected |
| "As on XGO-Duck" was partial: that board also has 220 µF and a TVS per port; here nothing clamps the servo side of an open fuse (risk rated low) | Said so in the record; bring-up step 13 scopes it |
| The MMBT3906 chosen as a "basic" part (C727128) is listed as extended on JLCPCB's own page: no fee saved | The claim removed everywhere; the part stays (the same type, more stock); costs recomputed with eleven extended kinds |

Found fine by the same review: 16 V against the 15.4 V the rail clamps at; hold current 2.28 A at 50 °C and
2.01 A at 60 °C (datasheet) against 0.6 A walking; inrush about 1.5 A for 3 ms a chain (estimate); two vias and
1.0 mm traces at 6 A; the TWGMC transistor's pins and ratings.

The sixth review (2026-12-07, of r3: the fuses on the top side, the fab-fitted headers, the new lamp and transistor;
the reviewer read the fuse's, the transistor's and the lamp's datasheets and measured the board file with scripts of
its own; `verify/reviews/2026-12-07-r3-fuses-review.md`):

| Finding | What was done |
|---|---|
| **Rail vias before the fuses stood 0.25-0.35 mm from the data trace and from the 3.3 V trace on the solder side** (F2's and F3's; F1's 0.65 mm), legal by the fab's 0.2 mm and tented, but the smallest gap between the pack and the bus on an outer layer, and no check measured it | The vias moved, the 3.3 V link and D2's ground via with them: 0.57 mm or more on every layer. A design rule of 0.6 mm between the data net and the rail before the fuses; `spacing.py` measures it on the Gerbers on every layer and first has to find a via planted at 0.25 mm (check 15) |
| The new fuse's trip time is one figure (5 s at most at 8 A), no curve; hold current falls to 2.25 A at 50 °C and 1.74 A at 70 °C and is a one-hour figure | Said so in `spec.md`; bring-up step 9b times it at 6, 8, 10 and 12 A on one board before a robot is fitted. The same body exists with 3.5 and 4 A hold at 12 V (not taken) |
| r2's fuse breaks 40 A, not the 100 A the script's comment and the documents said (that is the series' 8 V and 12 V parts): r3's 50 A is no loss. But the board adds only about 26 mΩ to a short at a socket, so staying under 50 A rests on the pack's protection, whose trip current is not published | The comment and the documents corrected (LCSC's listing of r2's part read: 40 A). The limit stays "protected packs only", now with the arithmetic and the words "not demonstrated" (`spec.md`, Limits) |
| The fuse checks were regression guards: limits set just under what was reached, the top layer only, no pass or fail on the fuse's copper, the hardest single-socket case 12 A; F6's rail stub was 1.0 mm wide | Check 15 on every layer with the reason for each limit (above); `check_fuses` in `layout.py` (check 6); stubs 1.4 mm; an 18 A case and a heating limit in `pdn.py` (section 2) |
| A tripped fuse (125 °C) has close neighbours: the socket housings at 0.6 mm (0.85 mm at F6), J2's body 1.25 mm, D2 0.8 mm and R8 1.2 mm from F3; a 6 mm washer under a standoff screw would come within 0.4 mm of a fuse pad | Measured again in the model with the fuse at its largest body (check 14); the housing's rating read at TE (105 °C); stated under Limits; "no washers" in the build guide |
| Manufacturing: JLCPCB lists the two headers as "wave soldering": ask that the 22 open holes stay free of solder; FID3 3.5 mm and FID2 3.0 mm from an edge (JLCPCB asks 3.35 mm with the clear area, the reviewer's reading); J2, J3 and D4 carry KiCad's rotation uncorrected | The remark and the three parts to look at first are in `docs/build.md` section 1. The fiducials left as they are: JLCPCB adds its own where it needs them (its help page), and FID2 is r1's. (2026-12-08: check 20 settled the rotations: J2 and J3 were half a turn off, D4 was right; JLCPCB's page says it keeps open holes free of solder by default: check 19) |
| Minor: all six fuse traces pass their socket's data pin at 0.5 mm (the documents said three); the "S6" label stands beside J2, 7 mm from its socket; the aux + pad shares copper with F1 1.7 mm away (the maker: iron 1.5 mm off, 350 °C for 3 s at most, no hot air); the ground pour ran under every fuse 0.5 mm from each pad | "Each" in the documents; the soldering limits in the build guide; no ground fill between a fuse's pads now. The label left where it is: no clear place nearer the socket, it stands in line with its fuse as the other five do, and the underside names each socket at its own joints |

Found in order by the same review: each fuse in series with its socket alone; its copper (at most 40 K at 5.4 A by its
own IPC-2221 estimate); the footprint against the maker's land pattern, paste and mask on all 12 pads; all 107 vias
tented and all 74 footprints on top; the BOM and placement files' 56 references against the board; only masked traces
under the housings; the moved parts of the bus; the MMBT3906's pins and ratings (Q5 saturates at any gain in its
range); the lamp's pads and brightness. It could not verify: trip times other than at 8 A, the pack's behaviour into
a short, Q5's real delay, the match of Q4 and Q6, the TE housing's outline against TE's own drawing (taken from the
footprint), JLCPCB's stock and rotations. It did not run the scripts or read the documents.

**The last step for r3 (2026-12-07, after the sixth review's changes):** schematic (ERC 0 findings, 0 netlist
differences), board (DRC 0 errors, 0 unconnected, 0 mismatches, the one signed-off warning; the pours and the fuses'
copper pass) and manufacturing files generated afresh; checks 7, 8 and 15 and the simulations run on those files
(the circuit is unchanged, and so are the simulations' numbers); the model rebuilt on the board's final STEP and its
design checks run (check 14); `verify/docs_check.py` run until every number quoted here agrees with its file.

**JLCPCB's own reading of r3's files (2026-12-07, `verify/reviews/2026-12-07-jlcpcb-r3-gerbers.md`):** the committed
Gerber zip, uploaded to its quote page, was read whole (14 files, 4 layers, 52.8 x 52.0 mm, 147 plated and 3
unplated holes as in the drill files of that day, smallest ring 0.149 mm, smallest track 0.25 mm, smallest gap 0.2 mm, 143
surface-mount pads on top and none underneath) with the result "ok" and no warnings. r3's parts list and placement
file were not uploaded (that step needs an account), and the European makers have not seen r3: the two paragraphs
after the next are of r2's files. **That reading was of the files before the three tooling holes** (2026-12-08):
the drill files now hold 147 plated and 6 unplated holes, and every hole JLCPCB read that day is where it was.

**JLCPCB's reading of the files with the tooling holes (2026-12-09, after the user's OK;
`verify/reviews/2026-12-09-jlcpcb-r3-gerbers.md`):** the Gerber zip as committed in fab7d88, uploaded the same way,
was read whole with the result "ok" and no warnings: 14 files, 4 layers, 52.8 x 52.0 mm, 147 plated and 6 unplated
holes as in the drill files (the unplated ones from 1.152 mm, the tooling holes), smallest track 0.25 mm, smallest
gap 0.2 mm, 143 surface-mount pads on top and none underneath. Two things in its answer are not explained: it gives
no smallest ring this time (the plated holes and their pads are those it read at 0.149 mm), and one of its
internal figures counts the tooling holes' walls with some plated holes'; its automatic answer does not tell
plated holes from unplated ones at all, so the order's remark names the three tooling holes as unplated.

**JLCPCB's parts matching and placement preview (2026-12-09, in the user's own account, as far as the Quote &
Order step; `verify/reviews/2026-12-09-jlcpcb-account-quote.md` and the two pictures beside it):** the parts list
and the placement file of `fab/` uploaded with the Gerber zip: 29 of 29 lines matched JLCPCB's parts by their
numbers, none short; its preview draws all 56 parts on their pads, and each of the 19 polarised parts was compared
there with the board's silkscreen mark (the capacitors' "+", the diodes' closed ends, the pin-1 triangles, the
headers' outlines): all agree. That is the step check 20 could not take: JLCPCB's page puts its drawings on the
board with the zero and the turning sense the check assumed. Its quote: $79.58 before shipping, duty and VAT.
At the user's word it was then saved to the cart to read the parcel's shipping prices ($13.06 by Global Standard
Direct Line, $22.86 by DHL Express); checkout begins with the address, so JLCPCB's duty and VAT figure was not
seen then. With the address, on 2026-12-11, its checkout gave $120.30 by the Direct Line with VAT, duty and
handling fee prepaid, and the user submitted the order for JLCPCB's review (DHL Express, $120.68, duty and fees
at delivery; not yet paid when read). JLCPCB's file review passed it within ten minutes, with no question; the
remark of `docs/build.md`, step 3, went to JLCPCB by chat afterwards.

**The four checks of 2026-12-08 and the last step after them** (`verify/reviews/2026-12-08-pre-order-checks.md`):
the placement file's rotations corrected by part number and the three tooling holes added; the board compared
with the one before (three parts added, every other part where it was, all 29 nets' tracks and vias exactly as
before, the pours' outlines unchanged; copper per layer down by 0.4 % of the board, a socket's rail resistance up
by 0.04 mΩ at the most); schematic, board and manufacturing files generated afresh (ERC 0 findings, DRC 0 errors,
0 unconnected, 0 mismatches, the one signed-off warning); checks 7, 8, 15, 17, 19 and 20 and the simulations run
on those files; the model rebuilt on the new STEP and its design checks run (check 14); `verify/docs_check.py` run
until every number quoted here agrees with its file.

**The last step, after every change above (2026-11-10, evening):** the manufacturing files exported afresh from the
final board and compared with the committed `fab/` (13 files: identical but for their dates); ERC and DRC run once
more on the final files (0 findings; 0 errors, 0 unconnected, 0 mismatches, the one signed-off warning); the
simulations run again (unchanged); and `verify/docs_check.py`, which compares 26 numbers quoted in these documents
with the files they come from. Its first run found three slips in this record and the report (a spacing rounded
from 0.78 to 0.8 mm, 88 ms written as 90, and its own rounding), now corrected: 26 of 26 agree.

**JLCPCB's own reading of r2's files (2026-11-10, `verify/reviews/2026-11-10-quotes-with-uploads.md`):** the Gerber zip
uploaded to its quote page was read whole (14 files, 4 layers, 52.8 x 52.0 mm, 151 plated and 3 unplated holes,
smallest ring 0.149 mm) with the result "ok" and no warnings; PCBWay's parser read the same size and layers. All
26 part types the fab fitted on r2 were in JLCPCB's library, in stock and allowed on its Economic line; r3's five
changed lines were read at LCSC on 2026-12-07 (`docs/bom.md`) and the reviewer found them Economic-capable. The BOM and
placement files could not be uploaded without an account then; r3's were, on 2026-12-09 (above).

**Three European makers' reading of r2's files (2026-11-16, `verify/reviews/2026-11-16-european-quotes.md`):** AISLER
(4 layers, 52.8 x 52 mm, no remarks; ENIG only), Beta Layout (4 layers, no remarks) and Eurocircuits (4 layers,
52.80 x 52.00 mm) all read the Gerbers. Eurocircuits' configurator showed one conflict before its full check, an
inner-layer annular ring of "0.000 mm": measured on the Gerbers, every one of the 151 plated holes has copper all
round it on all four layers (drawn 0.15 mm; JLCPCB read 0.149 mm), so it is an unfilled field, not a bare hole.
Their full design check runs only after sign-in and has not been seen.

## 6. What none of this shows

- **That the first boards work.** Nothing here replaces powering one up; `docs/build.md` has the staged bring-up
  on a current-limited supply.
- **The fab's engineers' review**, which follows an order (JLCPCB's automatic reading of r3's Gerbers is in
  section 5), its check of the parts list against the pads, and the rotation of each polarised part on its line.
  Check 20 laid JLCPCB's own drawing of every fitted part on the board, which is what its preview draws from; that
  its page takes the same zero was seen in its preview on 2026-12-09 (section 5); its engineers' own look at the
  placement follows an order (the list of parts to look at again then is in `docs/build.md`).
- **Whether JLCPCB uses the board's tooling holes** or drills its own: its page says holes that do not meet its
  rule are ignored, and "opposite corners" is met here only as far as the board has room (check 19).
- **How soon a servo answers** against the driver's release time (section 3: up to 1.8 µs at the corners), and
  **Q2's temperature when the switch is opened after a long stall** (section 3: an estimate over its limit).
- **The servo's side of the bus:** its output stage, pull-ups and reply delay are not published; the margins in
  section 3 assume the bus loads stated there.
- **The cable's wire gauge**, which sets how much current one socket may really carry.
- **How fast r3's fuse opens** above 8 A, and what the pack does into a short: neither is published.
- **Measured currents:** Snappy's 2.2-2.6 A walking figure is from simulation.
- **The simulations' models** are fits to datasheet figures, not the makers' models.
