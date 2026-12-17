# Servo driver board: design record

A proof of concept (2026-11-10) for Snappy v1 (`robots/crab-hd1910-hang`): one board in the place of the hand-wired
hub that also does the jobs of the Waveshare bus adapter, the UBEC and the loose power switch. Snappy v1 itself is
unchanged; the board is shown in a model of its own (`robots/snappy-v1-board`). This record is of **r3**
(2026-12-07): the six fuses on the top side in a smaller case, fitted by the fab, and the two plug headers fitted by
the fab too, so that only the six sockets and the pack's leads are left to solder by hand, with an ordinary iron.

## What it does

| Job | Today in Snappy v1 | On the board |
|---|---|---|
| Six servo chains | perfboard hub, six TE 292253-3 sockets, 1000 µF | six TE 292253-3 sockets in the hub's exact positions, each behind its own 3 A resettable fuse (since r2), 810 µF polymer |
| Servo bus | Waveshare Bus Servo Adapter (A) on the top plate | the same circuit (Feetech's reference: '126 + '125 + PNP), 3.3 V |
| 5 V for the Pi | Hobbywing UBEC 3 A | LMR33630A buck, 5.1 V 3 A, with an ideal diode toward the Pi |
| On/off | unplugging the XT30 | two back-to-back P-FETs: a switch on a lead (or a jumper) on J2; reverse-pack safe; soft start; about 8 A continuous |
| Servo voltage | pack direct | pack direct (switched), 9 V TVS |

Kept as bought, on purpose: the IMU (Adafruit BNO085 on the Pi's bonnet), the Pi's bonnet with its eyes, microphones
and amplifier, the XT30 pair, the pack with its own protection board and charger. r1 and r2 had pads for a STEMMA QT
socket (J4) on the Pi's I2C lines, never fitted; r3 gave its place to the fuses. A robot that wants its IMU beside
the board (Harambot) wires it to the Pi directly.

Left out, with the reason:
- **IMU on the board:** the BNO085 chip is about $19 at JLCPCB, an LGA that cannot be hand-soldered, and the module
  is already owned.
- **USB-C charging:** a 2S pack needs a boost charger and balancing; the pack has its own protected charging socket.
- **A fuse for the whole pack:** dropped by the user on 2026-10-19 for the pack's own protection board
  (`parts/ELECTRONICS.md`). Each socket has its own resettable fuse since r2 (below): r1 left those out too,
  which was a mistake (the user, 2026-11-10).
- **Battery gauge, amplifier, soft-latch, a socket for the Pi:** each adds parts for something the bonnet or the
  Pi already does.

## Connectors

| Ref | Part | Pins |
|---|---|---|
| J1 | two wire pads, 2.0 mm holes, 8 mm apart | 1 (square) pack +, 2 pack -: the XT30 pigtail, 16 AWG |
| J2 | JST XH 2 (B2B-XH-A) | closed = on: a switch on a lead, or a jumper plug (then the XT30 is the switch) |
| J3 | JST XH 8 (B8B-XH-A) | 1, 2: 5 V; 3, 4: GND; 5: to the Pi's TX (pin 8), marked PTX; 6: to the Pi's RX (pin 10), marked PRX; 7, 8: not connected (spare) |
| J5 | two wire pads, 1.3 mm holes | 1 switched pack +, 2 GND (spare output; pad 2 takes a wire loop for a scope's ground clip) |
| J10-J15 | TE 292253-3 (AMP CT 2.0 mm) | 1 data, 2 servo + (through its fuse), 3 GND; silkscreen S1-S6 on both sides, each leg named on the underside |
| F1-F6 | 1206, on the top side, inward of each socket | a 3 A resettable fuse in each socket's + (fitted by the fab) |
| TP1-TP4 | 1 mm pads | VSW (switched pack), 3V3, GND, BUS (the servo data line) |

All six sockets are alike, each behind its own fuse: any chain on any socket. Snappy: S1 RR, S2 RM, S3 RA, S4 LA, S5 LM, S6 LR (the
hub's order, so every cable in the CAD stays as drawn).

**Harness to the Pi's bonnet (Snappy):** J3-1 and -3 to the bonnet's J1 (5 V, GND), J3-5 and -6 to its J2 (the Pi's TX and RX),
J3-4 to its J3 (GND). J3-2 is a second 5 V wire for a robot whose Pi sits further away; J3-7 and -8 are not
connected. Use 22-24 AWG for 5 V and ground (XH: 3 A per contact).

## Circuits and the reasons for their values

- **Power switch (Q1, Q2 AO4447A; R1 220k, R2 47k, C1 22 nF, C2 220 nF).** Sources joined; Q1's body diode blocks a
  reversed pack, Q2's blocks the pack when off. Gate drive is 0.82 of the pack voltage (-4.9 V at 6.0 V, -6.9 V at
  8.4 V). C1 from gate to the rail holds the rail's rise to about 3 V/ms; C2 keeps the gate with the sources when
  the pack is plugged in. Simulated (`verify/sim.py`): start 11 A for 3 ms into 3010 µF; plug-in with the switch
  open 0.7 V of gate kick (threshold 1.2 V minimum); reversed pack 80 nA; switch-off under 12.6 A of stalled servos
  0.5 J in Q2, about 50 K of junction rise (estimate). The first values (100 nF, 1 µF) took 2.4 J there.
- **Bus (U1 SN74LVC1G126, U2 SN74LVC1G125, Q5 MMBT3906; R3, R4, R6, R7 10k; R5 20k).** Feetech's reference
  circuit (HD-1910 datasheet p. 7), as on the Waveshare adapter and XGO-Duck, part for part, at 3.3 V (the servo
  reads 2-5 V as high). Added: R8 10 Ω and D2 (60 pF 5 V TVS) at the sockets, R16 1 k toward the Pi's RX pin.
  Simulated: the driver enables 63 ns after TX falls, holds 0.55 µs after TX rises (the bus needs 30 ns to rise),
  and has let go after 0.89 µs (at the ends of the parts' tolerances: up to 1.8 µs, see Limits).
- **Buck (U3 LMR33630ADDA, 400 kHz; L1 6.8 µH; C17-C19, C22 4 x 22 µF; C12, C13 10 µF; C14 220 nF).** TI's table
  values for 5 V; 82k/20k gives 5.10 V; EN tied to VIN (TI allows it). D3 from the output to the input as TI
  recommends.
- **Ideal diode (Q3 AO4447A, Q4, Q6 MMBT3906, R13 10k, R14 47k).** Raspberry Pi's HAT design guide circuit for
  back-powering: about 50 mV lost (30-75 mV with 20 mV of transistor mismatch, simulated), and Q3 turns off when
  the Pi's 5 V is above the buck's output (Pi on USB with the board off: no current into the board).
- **3.3 V (U4 XC6206P332MR)** from the Pi-side 5 V, for the two buffers.
- **"On" lamp (D4, R9 4.7k)** on the switched pack rail. Since r3 an 0805 emerald green from JLCPCB's basic list (KENTO
  KT-0805G, 2.6-3.1 V: 0.6-1.2 mA over the pack's 6.0-8.4 V). Its datasheet gives 175-430 mcd at 5 mA (the r3
  reviewer's reading), so it should be plainly visible at a fifth of that (estimate; not checked on a board).
- **A fuse per socket (F1-F6, BHFUSE BSMD1206L-300-16V: holds 3 A, trips at 6 A, 16 V, 4-22 mΩ, breaks 50 A; a fuse
  per socket since r2, the user 2026-11-10; this part since r3).** XGO-Duck's board has one per socket too. The pack's
  protection opens only near 20 A (its listing), and a short some cables down a chain is held under that by the thin
  wire's own resistance (15-18 A, my estimate from 28 AWG wire): nothing else on the path would open. The fuse does,
  and closes again once the fault is gone and it has cooled. How fast it opens is not published for this part: its
  datasheet gives one figure, 5 s at most at 8 A, and no curve (r2's larger fuse had one: about 0.2 s at 15 A, 1.2 s
  at 10 A; a smaller body should be no slower, which is an inference: bring-up step 9b times it at 6, 8, 10 and
  12 A). 3 A is the socket contact's rating on 24 AWG wire.
  r3 moved the fuses from the underside (1812, soldered by hand) to the top side in the 1206 case, so the fab fits
  them with everything else: with the unfitted I2C socket gone the top side has room for six. Each stands inward of
  its socket on the maker's land pattern (pads 1.0 x 1.8 mm, 1.8 mm apart): its output pad 3.3-5.8 mm from the
  socket's + pin on a top-side trace of 1.3 mm or more with no via, its rail pad on a 1.4 mm stub to two or three
  0.4 mm vias into the rail's inner plane. `layout.py` (`check_fuses`) refuses a board on which a fuse's trace is
  narrower, changes layer, or joins anything but its fuse and its socket's + pin.
  What the smaller case costs: the published curve (one figure instead). The breaking current did not fall: 50 A
  against 40 A for r2's BSMD1812-300-16V (LCSC's listing; this file said 100 A until r3's review, which is the
  series' 8 V and 12 V parts). A 1210 part listed at 100 A exists (LUTE 1210L300/16WR, LCSC C22379948: 3.5 x 2.8 x
  1.8 mm, 10-60 mΩ; its listing, 2026-12-07) and would need a wider land. For a higher hold current in the same
  body the maker lists BSMD1206L-350-12V and -400-12V (the reviewer's reading of the datasheet; rated 12 V: above
  the pack's 8.4 V, below the 15.4 V the rail's TVS clamps at; not looked up at LCSC).
  What XGO-Duck has that this board has not: 220 µF and a TVS on each port, behind its fuse. Here the bulk
  capacitors and the TVS are once, on the rail side of the fuses.

## Current budget (HD-1910-C001 datasheet A/0: 0.9 A rated, 2.0 A stalled at 7.4 V)

| | Rated torque | Stalled |
|---|---|---|
| One servo | 0.9 A | 2.0 A |
| A chain of five on one socket (Snappy's arms; XGO-Duck's legs) | 4.5 A | 10 A |
| A chain of six on one socket | 5.4 A | 12 A |
| Snappy (22 servos), all at once | 20 A | 44 A |
| Snappy walking (its simulation) | 2.2-2.6 A average, so about 0.6 A in a chain of five (estimate) | |

What carries it (`verify/pdn.py`, from the manufacturing files; copper only unless said):
- one socket at its fuse's 3 A: 19 mV of copper drop to the socket and back, 12-66 mV in its fuse; with both FETs
  hot and the fuse at its most, 0.15 V from the pack pad;
- a chain of five walking (0.6 A, estimate): 4 mV of copper, 2-13 mV in its fuse;
- the board at 10 A shared: 22 mV of copper drop, 0.31 W in the copper, 0.07-0.37 W in the six fuses, 2.1 W in the two
  FETs (0.28 V in all at the worst socket);
- at 20 A shared: 45 mV, 1.2 W in the copper, 8.4 W in the FETs (a second or two only; above the fuses' hold current);
- the trace from a fuse to its socket (1.3 mm at the least): 11 K warmer at 3 A, 27 K at 4.5 A, 41 K at 5.4 A and
  52 K at the 6 A from which the fuse must open, by IPC-2221's formula for a long outer trace (these are 3-7 mm
  long between larger copper, so less in fact). `pdn.py` fails above 60 K at 6 A: with 45 °C inside the body that
  is the 105 °C the socket's housing is rated for.

## Limits (read before building)

- **About 8 A continuous, 20 A for a second or two.** Heat from the two pass FETs sets it: 1 W each at 10 A, which
  the independent layout review's conduction estimate (±30 %) puts at 65-90 K above still air at their pads and
  25-60 K at the standoff seats, past PLA's 57 °C somewhere between 8 and 10 A; inside a closed body sooner. At
  Snappy's 2.5 A walking average the board warms by under 10 K. The pack's protection board (20 A listed) is the
  over-current protection.
- **A chain of five or six on one socket is the normal use** (Snappy's arms, XGO-Duck's legs, Harambot). What it
  may draw for long is set by the socket's contact and Feetech's cable (TE: 3 A on 24 AWG wire, 2 A on 26, 1 A on
  28; the cable's gauge is not published: `docs/build.md` says how to measure it). A walking chain of five draws
  about 0.6 A (estimate).
- **The fuses protect against shorts, not against overload.** A fuse holds 3 A at 25 °C (2.25 A at 50 °C, 2.16 A at
  60 °C, 1.74 A at 70 °C: its datasheet, which calls the hold current a one-hour figure and not one for a load
  that never ends: the r3 reviewer's reading of its warning 4) and must open only from 6 A. A chain held at rated torque on every servo at once (4.5 A for
  five) is between the two: its fuse may hold for minutes or for good, which would warm 28 AWG wire by 50-90 K (the
  r2 reviewer's estimate): keep such loads short in software (the servos' own torque and overload limits). A
  stalled chain (10 A) opens its fuse within 5 s (the datasheet's limit at 8 A); how much sooner is not published.
- **The fuse breaks 50 A at most** (r2's 1812: 40 A). Behind Snappy's pack that should be enough: the pack's own
  protection board cuts a dead short (20 A in its listing; neither that figure nor its delay comes from a
  datasheet, so this is not demonstrated), and a short down a chain stays under 20 A. A pack without a protection
  board could push more than 50 A into a short right at a socket (estimate: 8.4 V into 0.08-0.13 Ω of cells, leads,
  FETs and fuse), more than the fuse is rated to interrupt: staying under 50 A takes 0.17 Ω round the loop, of
  which the board brings about 0.03 Ω (copper, both FETs, the fuse as delivered: the r3 reviewer's sum), so pack,
  leads and fault would have to bring 0.14 Ω. Use protected packs only.
- **When a fuse opens its limb goes limp,** and comes back by itself once the load is gone and the fuse has cooled
  (tens of seconds); its servos start again with their torque off, which the software must expect.
- **While a fuse stays open (a lasting short), its chain's servos hang unpowered on the shared data line.** If
  their data inputs clamp to their dead supply (usual for such inputs; Feetech publishes nothing), the bus's idle
  level may be pulled down and every chain go silent until the fault is cleared. Not tested: a bring-up step.
  Nothing clamps the servo side of an open fuse either (the TVS is on the rail side); the reviewer rates that
  risk low.
- **A tripped fuse stays hot (up to 125 °C at its surface, 1.2 W at most: its datasheet) for as long as the fault
  lasts.** On the top side it stands 0.6 mm from its socket's nylon housing (F6: 1.0 mm), which TE rates for use up
  to 105 °C, 1.3 mm from a standoff screw's head (F2, F5) and 6.6 mm or more from any printed part (the bottom
  plate, behind the board; r2's fuses hung 3.5 mm over it), measured in the model with the fuse at the maker's
  largest body: switch off and find the fault. On the board, F3 has the ESD diode 0.8 mm and R8 1.2 mm away (the
  reviewer's measure). **No washers under the standoff screws:** a 6 mm washer would come within 0.4 mm of an
  exposed fuse pad (F2, F5).
- **Stop a jammed robot in software or by pulling the pack's plug, not by the switch.** Opening the switch under
  12.6 A of stalled servos warms Q2 by about 50 K (84 K at the worst ends of the parts' tolerances), which a board
  at 55 °C takes. After about ten seconds of such a stall Q2 is already at an estimated 95-123 °C (1.3-1.7 W at
  the datasheet's 31-40 K/W), and the switch then takes it to 143-171 °C against the maker's 150 °C
  (`VERIFICATION.md`, section 3; an estimate, not measured). With the torque off, or the pack's plug pulled, Q2
  carries no current while its gate falls.
- **The bus driver lets go 0.9 µs after the last bit it sends** (0.67-1.45 µs over the parts' tolerances, 1.8 µs
  at their worst ends: `verify/corners.py`). A servo that began its answer sooner than that after the stop bit
  would find the line still held high. Feetech publishes no reply delay; this is its own circuit with its own
  values, which Snappy runs today on the Waveshare adapter. Measured on the first board (`docs/build.md`, step 8a).
- **Two 5 V supplies:** the ideal diode stops the Pi's USB supply feeding the board, but the Pi 3 A+ has no such
  diode of its own: with the board on, do not plug a USB supply into the Pi.
- **A short from a socket's data pin to its + pin** (they are neighbours, 0.4 mm apart) puts the pack on D2 and the
  buffers: check each soldered socket for bridges before the first power-up. The fuses are fitted by the fab; their
  pads are 1.28 mm or more from the data net's copper, and each fuse's output trace passes its socket's data pin at 0.5 mm
  (what a 1.3 mm trace into a pin 0.4 mm from its neighbour leaves), under solder mask and under the socket's
  housing. Copper at the pack's voltage before the fuses (the rail and its vias) keeps 0.57 mm or more from the data
  net on every layer: r3's review found rail vias 0.25 mm from the data trace on the solder side, legal by the
  fab's rule and seen by no check. They were moved; it is now a design rule (0.6 mm) and a measurement on the
  Gerbers (`verify/spacing.py`, which first has to find a via planted at 0.25 mm).

## Design rules (for JLCPCB and AISLER alike)

Drawn and checked at the stricter of the two fabs' published 4-layer limits (both read 2026-11-10), with margin:
track and gap 0.20 mm; vias 0.6/0.3 mm (0.8/0.4 for the servo current); plated part holes with a 0.30 mm ring;
hole to other copper 0.35 mm; hole to hole 0.50 mm; copper 0.50 mm from the edge; silkscreen 1.0 mm text, 0.15 mm
lines, 0.15 mm from pads. Beyond the fabs' rules: the two inner planes 1.25 mm from each mounting hole's wall,
0.8 mm from the pack's pads to any other copper on every layer, since r3 the data net 0.6 mm from the rail before
the fuses on every layer, and the rail's copper on the outer layers 1.2 mm from hand-soldered ground pads
(`verify/spacing.py` measures each on the Gerbers). Three tooling holes for JLCPCB's assembly line, which its
Economic line requires (1.152 mm, unplated, the solder mask 0.148 mm back, the copper of every layer 0.5 mm from
their walls; `layout.py`, `TOOLING`). Four layers, 1.6 mm, 1 oz outer copper and 0.5 oz inner (1 oz inner is better where offered: it halves the rail's resistance),
vias tented, lead-free HASL (ENIG at AISLER). Parts on the top side only (since r3 the fuses too). `layout.py` holds the numbers
(`FAB_RULES`, `DRU`).

## Files

| | |
|---|---|
| `schematic.py`, `kicad_gen.py` | the netlist as code; writes the KiCad schematic, runs ERC, compares netlists |
| `layout.py` | placement, pours, every trace (no autorouter), the rules; runs DRC, writes the STEP |
| `fab.py` | Gerbers, drill, IPC-D-356, JLCPCB's BOM and placement files, drawings, pictures |
| `verify/` | simulations, the Gerber netlist check, the voltage-drop analysis, the reviewers' reports |
| `VERIFICATION.md` | every check, its result and what was done about each finding |
| `fab/` | the released manufacturing set (kept in git as the record of what was checked) |
| `kicad/` | generated (not in git): rebuild with the three scripts |
