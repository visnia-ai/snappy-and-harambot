# Four more checks before an order (2026-12-08)

Asked by the user on 2026-12-07: what would someone who designs boards for a living still run in software before
paying? Four checks were chosen and run on r3. Two of them changed the files that go to the fab.

| # | Check | Script | Found |
|---|---|---|---|
| A | Each fitted part against JLCPCB's own drawing of that part number | `verify/jlc_footprints.py` | **8 of the 19 polarised parts were turned wrongly in the placement file.** Fixed |
| B | JLCPCB's rules for its Economic assembly line | `verify/assembly_rules.py` | **No tooling holes**, which that line requires. Three added |
| C | What on r3 no full review has seen | `verify/rev_diff.py` | nothing unexpected; the list is below |
| D | The simulated circuits at the ends of their parts' tolerances | `verify/corners.py` | the power switch and the ideal diode pass everywhere; **two limits to know** (bus release time; the switch after a long stall) |

## A. JLCPCB's footprints

The placement file gives each part a rotation, which JLCPCB reads against its own drawing of the part. Until today
`fab.py` corrected KiCad's rotation by package (SOT-23 +180, SO-8 +270, electrolytic cans +180), the table most
KiCad-to-JLCPCB tools carry. JLCPCB's library is public through EasyEDA
(`https://easyeda.com/api/products/<LCSC number>/components`): the 29 part numbers of the parts list were read on
2026-12-08 (each record's SHA-256 and date are in `2026-12-08-jlcpcb-footprints.json`; the records themselves are
JLCPCB's and are not kept in the repository). The check lays each of its footprints on the board at the placement
file's point and rotation and asks that every one of its pads lies on our pad of the same function (its pin names
against ours: a diode's A and K, a transistor's B, E and C, an IC's pin names; a polarised capacitor by the "+" drawn
on its silkscreen; a connector by pad number and by its body's outline).

With the placement file as it stood:

| Part | JLCPCB's drawing | The placement file had | Meaning |
|---|---|---|---|
| C3, C4, C5 (270 µF polymer, C136278) | "+" on the left, as KiCad's | 180° added | **each capacitor reversed across the servo rail** |
| D2 (ESD5Z5V, C239590) | anode (its pin 1) on the left, where KiCad has the cathode | nothing added | **reversed: the bus clamped to a diode drop** |
| J2, J3 (JST XH headers) | pin 1 on the right | nothing added | **each header turned half round**: the plug would go in the other way |
| U2 (SN74LVC1G125, C23654) | SOT-23-5 with pin 1 at the bottom left | 180° added (right for U1's part number, whose drawing has pin 1 at the bottom right) | a quarter turn off |
| U3 (LMR33630, C841384) | pin 1 at the top left, as KiCad's | 270° added | a quarter turn off |

The other eleven polarised parts (Q1-Q6, U1, U4, D1, D3, D4) were right, and the 37 parts that work either way
round all land on their pads. JLCPCB's preview shows this same picture and its engineers look at polarity before a
run, so these may well have been caught at the order, which is nothing to rely on: the capacitors and the diode
are the ones that would have cost a board. `fab.py` now holds the correction by part number, and the check
passes: 56 of 56. Its picture of the 19 polarised parts was looked at (`verify/out/jlc_footprints.png`).
For J2 and J3 the body JLCPCB draws lies 0.00 mm from our footprint's outline as placed, and 1.05 mm off when
turned half round (the housing is that much off-centre about its pins): the latch walls are the right way.

Also from this data: no lead of any part reaches more than 0.2 mm past our pad's copper (worst: U3, 0.1 mm), and
JLCPCB's pad centres are within 0.21 mm of ours on every part.

What it does not show: that JLCPCB's machines take this drawing's zero as theirs (its preview does), and nothing
about the eight parts soldered by hand. JLCPCB's preview at the order stays the last word.

Known errors the check must find first: a diode turned half round, a transistor a quarter round, a resistor pushed
1 mm aside, a capacitor's "+" taken as on the other pad, a header turned half round (by its pads, and by its body).

## B. JLCPCB's assembly rules

Read on jlcpcb.com on 2026-12-08 (each page "last updated on Sep 09, 2026"): the capabilities of its Economic
line, its minimum spacing between parts, its tooling holes, its fiducials (asked of the Standard line only).

- Layers, thickness, size, one side, smallest package, pin pitch (0.95 mm against 0.4): all inside.
- Spacing between neighbouring parts: 95 pairs within 3 mm of each other, the closest to its limit 0.25 mm above
  it (C14 to U3: 0.65 mm against 0.4).
- **Tooling holes: "For Economic PCBA type, tooling holes are a must"**, two or three of 1.152 mm, unplated, in
  opposite corners and as far apart as practical; holes that do not meet this "will not be applied. JLC will help
  to add the tooling holes by default", where it chooses. The board had none. Three were added (TH1-TH3 in
  `schematic.py`, `TOOLING` in `layout.py`; KiCad's coordinates): beside H1 and R9 (118.4, 90.2), at the board's
  edge beside H3 and C6 (136.2, 75.8) and between the 5 V converter and its output capacitors (142.4, 119.0);
  43.6 mm between the farthest two (0.59 of the board's diagonal), two of them in opposite quarters. The corners
  themselves hold the standoffs and the sockets, and of the board's four quarters the one with F1-F3 and the aux
  pads has no bare place that does not cut a label: one hole stands in each of the other three.
  Each stands 0.77 mm or more from any track, via or pad and 0.66 mm or more from a part's outline; copper on all
  four layers keeps 0.49 mm from each wall (`verify/spacing.py`, limit 0.4).
- Its FAQ: unused through-holes "are protected from solder ingress" when the two headers are soldered. The remark
  asked for in the build guide is kept as a belt to that.
- Fiducials and edge rails: "not necessary" on this line.

**What the holes changed, measured:** `verify/rev_diff.py` between the board before and after: three parts added,
every other part where it was, all 29 nets' tracks and vias exactly as before, the pours' outlines unchanged
(their fills open round the holes). Copper per layer fell by 0.4 % of the board. The servo rail's resistance to a
socket rose by at most 0.04 mΩ (J14: 4.40 to 4.44) and the drop at 18 A by 0.2 mV (`verify/pdn.py`). The Gerber
netlist, the spacings and the design-rule check were run again and pass.

**JLCPCB's reading of 2026-12-07 was of the files before these holes** (147 plated and 3 unplated; now 147 and 6;
the zip it read has the SHA-256 in `2026-12-07-jlcpcb-r3-gerbers.json`). The new zip was not uploaded that day.
**Read on 2026-12-09, after the user's OK:** "ok", no warnings, 147 plated and 6 unplated holes as in the drill
files (`2026-12-09-jlcpcb-r3-gerbers.md`, with two things in its answer that are not explained).

## C. r1 against the board as it is

The four full reviews (pins, references, layout) were of r1 as fixed after them (commit 7ff647b); the fifth and
sixth looked at the fuse changes. r1's board was rebuilt from that commit's own scripts in a scratch folder (its
IPC-D-356 netlist equals the committed one line for line) and compared with today's:

- 61 parts where they were. Moved or turned: D2, D4 (now 0805), FID3, J5, R6, R8, R9. Added: F1-F6, TH1-TH3.
  Removed: J4. Pads on another net: each socket's + pin (the rail, now its own fuse's net) and J3's pins 7 and 8
  (spare).
- **16 nets are routed exactly as reviewed, track for track and via for via:** +5V, 5V_BUCK, BIAS5, BOOT, FB,
  FET_S, G5, GATE, RX, RX_O, SW, TX, TXEN, TXEN_B, VCC_BUCK, VIN_RAW: the converter, the ideal diode, the power
  switch and the direction logic.
- 7 nets differ: the switched rail (the fuses' stubs and vias), the data line and the bus near D2 and R8, the
  3.3 V link, the switch lead, the lamp, and ground vias beside the moved parts.
- The ten pours have the outlines they had. Their fills were not compared here; the Gerber netlist, the voltage
  drop and the spacing checks, which read the fills, were run on today's files.

Everything that differs was in front of the fifth or the sixth reviewer, except what was moved after the sixth
review because of it (the rail vias off the data trace, the 3.3 V link, D2's ground via, the wider stubs, the
fill kept from between each fuse's pads) and today's three holes: those were checked by scripts only.

## D. Tolerance corners

`verify/corners.py` reruns the three simulations with every value that has a tolerance at each end alone, then
all at the ends that push a result the wrong way together (a "stack"), then 200 random boards; each result has a
limit and the reason for it. Ranges: the FETs' threshold and gain over the datasheet's range, capacitors ±17 %
(tolerance and temperature) and less with bias, resistors 1 %, the pack 6.0-8.4 V and 0.02-0.15 Ω, the servos'
own capacitance 0 to 4700 µF, the transistors' gain 100-300 and storage time half to double, the supplies' and
the Pi's levels, -10 to 60 °C.

| Result | Nominal | Worst stack | Limit |
|---|---|---|---|
| Switch on: inrush | 11 A | 26 A | 74 A (the FET's pulsed rating) |
| Switch on: Q2 warms by | 22 K | 38 K | 105 K |
| On at an empty pack: gate drive | 6.9 V | 4.8 V | 4.5 V (where its resistance is specified) |
| Switch off under 12.6 A: Q2 warms by | 48 K | 84 K | 95 K (150 °C from 55 °C) |
| Pack plugged in, switch open: the rail | 0.8 mV | 1.0 mV | 0.5 V |
| Bus driver on after TX falls (first bit after an idle line; 63 ns within a run of bits) | 77 ns | 95 ns | 200 ns |
| Bus driver holds after TX rises | 554 ns | 297 ns | 60 ns (the bus needs 30 to rise) |
| **Bus driver released after TX rises** | **892 ns** | **1.8 µs** | **1.0 µs (one bit): not met** |
| Ideal diode: lost at 3 A | 58 mV | 99 mV | 100 mV |
| Pi on USB, board off: current into the board | 0 | 0 | 1 mA |
| The same: Q4's base-emitter in reverse | 4.5 V | 4.6 V | 5 V |

**The release time.** After the last bit sent the driver holds the bus high for 0.9 µs (0.67 to 1.45 µs over the
random boards, 1.8 µs at the worst stack; about half the random boards are over 1.0 µs). The limit of one bit is
mine: it asks that the driver is off before the stop bit ends. It matters only if a servo starts its answer
within a microsecond of the stop bit; Feetech publishes no reply delay, and this is Feetech's own circuit with
its values, which Snappy runs today on the Waveshare adapter. No value change brings the worst stack under 1 µs
(R5 at 10 k: 0.67 µs nominal, hold 0.49 µs). No change made; the build guide has a scope measurement at bring-up.

**The switch after a long stall.** The 95 K limit above starts from a board at 55 °C. If six servos have been
stalled for about ten seconds (12.6 A through Q2: 1.3-1.7 W at 31-40 K/W), its junction is already at an
estimated 95-123 °C, and opening the switch then adds the pulse: 143-171 °C with the nominal pulse, against the
maker's limit of 150 °C. Stop a jammed robot by taking its torque off in software or by pulling the pack's plug
(Q2 then carries no current while its gate falls), not by the switch. No change made; stated under Limits. What
would remove it is a faster turn-off of the gate (a new revision).

Known errors the sweep must find first: the first design's C1 and C2 (147 K), R5 at 200 k (never releases), Q6
60 mV low (113 mV lost).

**A slip found on the way:** the direction-signal simulation had always stopped at 9 µs of its 12 µs (ngspice's
"timestep too small") without saying so. The numbers quoted were measured before that point and stand; with a
largest step of 1 ns it runs to the end (63, 554 and 892 ns against 63.5, 555.5 and 891.5), and both scripts now
refuse a simulation that stops early.

## Not run

The 5 V converter under load (TI's model), and heat by finite elements: both need makers' models or a mesh of the
board, and the bring-up steps measure the same things.
