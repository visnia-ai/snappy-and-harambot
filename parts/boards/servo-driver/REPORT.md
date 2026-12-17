# Driver board for Snappy v1: result (2026-11-10; board r3 of 2026-12-07; four more checks on 2026-12-08)

**A new board, `servo-driver` r3, is designed, checked and ready to order as a proof of concept. It is not built
yet, and Snappy v1 itself is unchanged.** The October servo HAT was reviewed first: it passes KiCad's checks but is
the wrong board for today's Snappy, so the board was redone, smaller and simpler. r2 (the same afternoon) added a
fuse to each servo socket, which r1 lacked. **r3 (2026-12-07) cuts the hand soldering from 16 parts a board to 8:**
the fuses moved to the top side in a smaller case, so the fab fits them, and the fab fits the two plug headers
too. What is left is the six servo sockets and the pack's leads, all through-hole work for an ordinary iron
(section 6 has what it costs and what was given up). **On 2026-12-08 four more software checks were run before an
order (section 3a): two found real faults in what would have gone to the fab, both fixed.**

![The board](docs/board-top.png)

## 1. The old servo HAT

Recovered to `~/Documents/robotics-archive/servo-hat-v1/` and re-checked with KiCad 10.0.7: ERC 1 warning, DRC 3
warnings, nothing unconnected. It was not carried on because:
- it is a 65 x 56 mm Pi HAT drawn for the removed crab-hd1910 body, with plugs that stand up under today's dome;
- it is sized for 15-25 A with a protection chain of scarce, costly chips (LTC4368, LTC2955, INA226), parts on both
  sides (18 underneath) and an amplifier Snappy now has on its bonnet;
- its servo socket footprint had the housing's offset mirrored (found against TE's own 3D model).

## 2. The new board

52.8 x 52 mm, four layers, the fab's parts on top only, on the hub's two standoffs plus one. It replaces the
perfboard hub, the Waveshare bus adapter, the UBEC and the "unplug the XT30" switch:

- six servo sockets in the hub's exact positions (no servo cable moves), 810 µF;
- **a 3 A resettable fuse in each socket's supply** (XGO-Duck's board has them too), on the top side since r3;
- pack switch on a small lead: reverse-pack safe, soft start, for about 8 A continuous and 20 A peaks;
- the servo bus from the Pi's UART: Feetech's reference circuit, as on the Waveshare adapter;
- 5.1 V 3 A for the Pi through an ideal diode (a USB-powered Pi cannot feed the board);
- one 8-way plug to the Pi's bonnet; test pads; an "on" lamp.

Kept as bought: the IMU, the bonnet, the XT30 pair, the pack and its charger. Left out on purpose (`spec.md` says
why): IMU on the board, USB-C charging, a fuse for the whole pack, a battery gauge. r2's unfitted I2C socket is gone
in r3 (Snappy's IMU plugs into the bonnet; the fuses took its place). It suits Harambot electrically (same pack, servos,
Pi); its mount there is its owner's call.

## 3. How it was verified

KiCad's ERC and DRC were treated as the floor. On top of them (`VERIFICATION.md` has each result; all numbers are
r3's):

| Check | Result |
|---|---|
| ERC; netlist against the script | 0 findings; 0 differences (77 parts, 29 nets) |
| DRC under the stricter of JLCPCB's and AISLER's limits; board against schematic | 0 errors, 0 unconnected, 0 mismatches; 1 warning signed off |
| Netlist rebuilt from the Gerbers and drill file, without KiCad | 295 points, 32 nets: 0 opens, 0 shorts (and it finds an injected short and open) |
| Every pin and rating against datasheets, by two independent reviewers (r1) | all confirmed |
| Against Waveshare's, XGO-Duck's and Feetech's circuits, by a third (r1) | one resistor corrected to match |
| Layout, by a fourth (r1) | two findings it ranked blocking and ten smaller ones, all fixed and re-checked |
| The fuse change, by a fifth (r2) | six findings, all acted on: the fuses turned and moved from 0.8 to 3.1 mm from the data pin, on the maker's land pattern; three claims corrected; three bench tests added |
| r3's fuse move, by a sixth (r3) | one real finding, fixed: rail vias before the fuses stood 0.25 mm from the data trace on the solder side, now 0.57 mm or more on every layer under a rule and a measured check; one of my figures corrected (r2's fuse breaks 40 A, not 100 A); the checks given stated limits; five additions to the build guide |
| SPICE: power switch, ideal diode, bus timing | all cases pass; values tuned from it |
| Voltage drop of the servo current, from the Gerbers | section 4 |
| Spacings no rule states, measured on the Gerbers | inner planes 1.2 mm from the screw holes' walls; pack pads 0.78 mm or more from other copper; fuse pads 1.28 mm or more from the data net; the rail before the fuses 0.57 mm or more from the data net on every layer |
| The board in Snappy's CAD: the repository's design checks | section 5 |

The independent reviews changed the design before layout, which is what they are for:
- **A real flaw:** the first 5 V back-feed block could latch on with the Pi on USB. Replaced by the ideal diode from
  Raspberry Pi's own HAT guide.
- The power switch's first values left Q2 half on for too long when switched off under stalled servos (2.4 J).
  Retuned by simulation to 0.5 J.
- One bus resistor was wired unlike every reference; the series resistor was too large; the ESD diode had too much
  capacitance; the buck was one output capacitor short of TI's table. All corrected.
- KiCad's checks run stricter than their defaults caught the 3.3 V regulator on the wrong SOT-23 pattern.
- **The layout review found two ways to short the pack that no rule check sees:** both inner planes came within
  0.34 mm of the mounting holes' walls (a screw's thread), and the pack's + copper within 0.5 mm of the pack's -
  pad. Both fixed, and now measured on the Gerbers by a check of their own (1.2 mm and 1.5 mm).
- **No fuse on the sockets** was listed as a limit in r1 and should have been fixed (the user, 2026-11-10): r2.
- **r3's review found the pack's voltage 0.25 mm from the bus on the solder side:** the vias that feed three of the
  moved fuses stood that close to the data trace, within the fab's rule and unseen by every check, because the
  fuse checks looked at the top side only. The vias were moved and the gap is now a design rule and a measurement
  on every layer.

## 3a. Four more checks before an order (2026-12-08)

Asked for on 2026-12-07: what would someone who designs boards for a living still run in software before paying?
(`verify/reviews/2026-12-08-pre-order-checks.md` has each in full.)

| Check | Result |
|---|---|
| Each fitted part against JLCPCB's own drawing of that part number, laid on the board by the placement file | **8 of the 19 polarised parts were turned wrongly:** the three 270 µF polymer capacitors and the bus's ESD diode reversed, the two plug headers half round, U2 and U3 a quarter round. The usual by-package corrections do not hold for these part numbers. Corrected by part number: 56 of 56 now fit |
| JLCPCB's rules for its Economic assembly line | **the board had no tooling holes, which that line requires** (without them it drills its own where it chooses). Three added, with nothing else moved: all 29 nets are routed exactly as before, a socket's rail resistance rose by 0.04 mΩ at the most. Part spacing and the line's other limits are met |
| r1, which the four full reviews saw, against the board now | no surprise: the converter, the ideal diode, the power switch and the direction logic (16 nets) are routed exactly as reviewed; what differs is at the fuses, the bus parts, the lamp and the 3.3 V link |
| The three simulated circuits at the ends of their parts' tolerances (and 200 random boards) | the power switch and the ideal diode stay inside every limit. **Two limits to know, no change made:** the bus driver lets go 0.9 µs after the last bit and up to 1.8 µs at the corners (it matters only if a servo answers within a microsecond; Feetech's own circuit; a scope measurement at bring-up); and opening the switch after about ten seconds of stalled servos is estimated to take Q2 to 143-171 °C against its 150 °C limit (stop a jammed robot in software or by the pack's plug) |

Neither fault could be seen by KiCad's checks, the Gerber checks or JLCPCB's reading of the Gerbers: the first is
in the placement file, the second is a rule of the assembly line. JLCPCB's preview and its engineers may well have
caught the rotations at the order; the reversed capacitors and diode are the ones that would have cost a board.

**JLCPCB read the new Gerbers on 2026-12-09** (uploaded to its quote page after the user's OK; the reading of
2026-12-07 was of the files before the tooling holes): "ok", no warnings, 147 plated and 6 unplated holes as in
the drill files, the tooling holes at 1.152 mm among them. Its answer gives no smallest ring this time (0.149 mm
before; the plated holes and their pads are unchanged) and does not tell plated holes from unplated ones, so the
order's remark now names the three tooling holes as unplated (`verify/reviews/2026-12-09-jlcpcb-r3-gerbers.md`).

**JLCPCB's parts matching, placement preview and quote, the same day** (the three files of `fab/` in the user's
own JLCPCB account, as far as the Quote & Order step, and at the user's word saved to the cart to read the
parcel's shipping prices; the user submitted the order on 2026-12-11 and JLCPCB's file review passed it within ten minutes; the remark
went by chat afterwards;
`verify/reviews/2026-12-09-jlcpcb-account-quote.md`): 29 of 29 lines of the parts list matched its parts, none
short; its preview draws all 56 parts on their pads and each of the 19 polarised parts the way the board's
silkscreen marks it, so the corrected rotations are right on JLCPCB's own page; and its quote is $79.58 before
shipping, duty and VAT, against the $78-87 estimated in `docs/build.md`.

## 4. Current: chains of five or six HD-1910 on a socket

An HD-1910 draws 0.9 A at rated torque and 2.0 A stalled (its datasheet, 7.4 V). Snappy walking draws 2.2-2.6 A
in all (its simulation), about 0.6 A in a chain of five (estimate).

**A chain of five or six on one socket is the normal use**, as on XGO-Duck and Harambot. What a chain may draw
for long is set by the socket's contact and Feetech's cable (TE: 3 A on 24 AWG wire, 1 A on 28; the cable's gauge
is not published). Each socket's fuse holds 3 A (2.25 A at 50 °C: its datasheet).

| Load on one socket | Copper drop there and back | In its fuse | The fuse (its datasheet) |
|---|---|---|---|
| A chain of five walking, 0.6 A (estimate) | 4 mV | 2-13 mV | holds |
| 3 A | 19 mV | 12-66 mV | holds |
| Five at rated torque at once, 4.5 A | 29 mV | 18-99 mV | between hold (3 A) and trip (6 A): may hold for minutes or for good |
| Five stalled, 10 A | | | opens within 5 s (the one time the datasheet gives, at 8 A) |
| A short down the chain, 15-18 A (estimate) | | | opens; how fast is not published for this part (r2's larger fuse: about 0.2 s) |

**The fuses are there for shorts, not for overload.** The pack's own protection opens only near 20 A, and a short
a few cables down a chain is held under that by the thin wire itself, so without a fuse nothing would open. A
long overload between 3 and 6 A is not covered by the fuse and has to be kept short in software (the servos' own
torque limits). A tripped fuse closes again by itself once the fault is gone and it has cooled; the limb's servos
restart with their torque off. While a fuse stays open, its unpowered servos may pull the shared data line down
and silence the other chains until the fault is cleared (not tested: a bring-up step). The fuse can break 50 A
at most (r2's: 40 A; I wrote 100 A for r2's until r3's review, which was wrong): enough behind Snappy's pack if
its protection board cuts a dead short as its listing says (not demonstrated: no datasheet), and not behind a pack
without one (`spec.md`, Limits).

The board as a whole is limited by the heat of its two pass FETs: about 8 A continuous (1 W each at 10 A; the
independent estimate puts the standoff seats past PLA's 57 °C between 8 and 10 A in still air), 20 A for a second
or two. At Snappy's 2.5 A walking average it warms by under 10 K.

## 5. In Snappy's CAD

![Between the plates](../../../robots/snappy-v1-board/docs/board_in_body.png)

A separate model, **"Snappy v1 + driver board"** (`robots/snappy-v1-board`), with its own CAD build: Snappy v1's
CAD script is run as it stands with the board fitted before anything is derived from the parts, and everything is
written to the new model's own folder. "Snappy v1" is untouched (its outputs were compared before and after the
build: identical).

- Removed: the hub's perfboard and capacitor, the bus adapter with its screws and plug, the UBEC, their three
  cables. Kept: the hub's six sockets and every servo cable (the board's sockets are 0.00 mm from the hub's).
- Added: the board and its parts, a third standoff, two plugs, the Pi harness, the pack's leads.
- **No printed part changes and nothing shows outside.** The third standoff is turned over and stands on the
  bottom plate as a foot, so the plate needs no hole. Its printed parts are Snappy v1's: the build takes them from Snappy v1's own stored build when that
  is current. On 2026-12-04, 2026-12-07 and 2026-12-08 it was not (Snappy's sources had moved on since its last build), so they were
  rounded in this build instead: 69 of the 70 print files matched Snappy v1's in shape (compared on 2026-12-04), and
  the bottom plate differed by up to 0.3 mm at some rounded edges.
- 8 g lighter than Snappy v1 (1230 g against 1238 g on 2026-12-08; estimate).

The repository's design checks on this model (`checks.run --quick` on the rounded build, 2026-12-08 17:47, with r3's board as it is with its tooling holes and against Snappy v1's CAD of that day; the full-range motion sweep of `--full` not run):

| Check | Result |
|---|---|
| Each checker finds its known error first | 15 of 15 |
| Spec; MuJoCo model 1:1 with the CAD | pass |
| Motion (every joint swept), interference at rest, centre of mass | pass (each fuse drawn at its maker's largest body; nearest neighbour its socket's housing, 0.6 mm; no printed part within 6.6 mm) |
| Geometry, edges, printability | pass; the warnings (11 and 13) are on Snappy v1's own printed parts, as many as in its own report of 2026-11-20 |
| Fasteners, holes, fits, attachment | pass |
| Cables (bend radii, plugs, openings) | pass; the first run failed two bends of the new Pi harness, which was re-routed |
| Print files | **1 failure, Snappy v1's own:** `battery_gate`'s STL has one zero-area triangle, as in Snappy v1's report of 2026-11-08. The file is Snappy v1's own, fault included; the fix belongs in Snappy's print export (its session has been told) |
| Part models | **1 failure, new:** the two JST XH plug housings are drawn as blocks (a placeholder). JST's own page has STEP models, but only against a form with the downloader's company, name, address, telephone and e-mail, and under a licence that forbids passing them on: yours to download |

Robot Studio (port 8777) shows the model, its checks and its README under "Snappy v1 + driver board".

Decided by the user on 2026-11-10, when asked about each open point:
- **A separate model is what is wanted** for the brief's "fit it in Snappy's CAD": the board must not overwrite
  the Snappy model.
- **The print-file failure is left to Snappy's own session:** it is Snappy v1's defect (told to that session).
- **The plug housings stay blocks for now:** JST hands its STEP models over only against the downloader's
  personal details. The part-model failure stays recorded as an open item.
- **Snappy's sessions commit their own work:** 12 of the 14 Snappy source files this model's build reads were
  uncommitted or untracked that day, so until then neither Snappy v1's CAD nor this model rebuilds from git
  (`robots/snappy-v1-board/docs/snappy_sources.json` has each file's hash).

## 6. Ordering from Luxembourg (read 2026-11-10; r3's changes 2026-12-07; `docs/build.md` has the steps)

**The figure given earlier (EUR 120-135 for five) was too low and was for five fitted boards by courier.** The
October estimates (USD 13 for five boards) were for bare boards alone: no parts, fitting, shipping or tax.
Estimates, landed, 17 % VAT and the 2026 import fees included (`docs/build.md` has the breakdown). The JLCPCB rows
are r3's, from its fee table and parts prices, not a quote; the other makers' rows are their figures for r2's files:

| Route | Landed cost | In hand after |
|---|---|---|
| **Recommended: JLCPCB, two of the five boards fitted, slow post** | **EUR 97-112** | 17-23 working days |
| The same by DHL | EUR 110-141 | 7-11 working days |
| JLCPCB, five fitted, slow post | EUR 123-132 | 17-23 working days |
| JLCPCB, five fitted, DHL | EUR 136-160 | 7-11 working days |
| PCBWay, five boards (two or five fitted cost the same before parts) | $61 plus parts, shipping and tax: about level with JLCPCB while its $29 fitting promotion lasts (list price $204); parts are quoted only after their manual review | not quoted |
| Elecrow | $130 plus parts, shipping and tax | boards 5-8 working days |
| Seeed Fusion, NextPCB | bare boards $40 and $33; no fitted price without an account | |
| Eurocircuits (Belgium), files uploaded 2026-11-16 | EUR 447 for two fitted, EUR 503 for five, before VAT and shipping, plus EUR 15-35 of parts it could not price | 6 working days |
| Beta Layout (Germany), files uploaded 2026-11-16 | EUR 482 for two fitted, EUR 573 for five, before VAT; parts extra; shipping EUR 15-24 | 6 working days, plus 12 after the parts arrive |
| AISLER (Germany) | three bare boards EUR 25 before VAT, free post; no fitted price: its assembly quote wants the KiCad board file and an account (the earlier EUR 250-350 was an estimate from its 2022 fee model) | boards 10 working days, assembly 18 |
| Other European assemblers | Svensk Elektronikproduktion (Sweden): about EUR 470-540 before parts; Quick-teck (UK): GBP 258-287 of labour, import charges on top | |

Two finished boards, everything counted but the servo sockets (EUR 0.30 each; the hub's six serve one board):

| | r3: JLCPCB fits all but the sockets | r2: JLCPCB fitted the surface-mount top side | We solder everything (r2's estimate) |
|---|---|---|---|
| Boards | in the parcel | in the parcel | about EUR 40 (five from JLCPCB with a stencil) or EUR 38 (three from AISLER) |
| Surface-mount parts for two boards | in the parcel | in the parcel | about EUR 75-95 as an order of their own |
| The parcel | EUR 97-112 | EUR 94-99 | |
| The fuses and plug headers | in the parcel, fitted | about EUR 15 if they travel with the parcel (EUR 27 as their own) | included above |
| Solder paste, if not owned | | | EUR 10-15 |
| **Two finished boards** | **about EUR 97-112** | **about EUR 110-115** | **about EUR 125-150** |
| Soldered by hand, per board | 8 parts: six sockets and the wire pads (20 joints with the pack's leads) | 16 parts: also six fuses and two headers | everything |

**What r3 changes in cost and time (estimates, to be confirmed by JLCPCB's quote at ordering):** the JLCPCB order
rises by EUR 3-13 (3-13 %): one more loading fee for the fuse, $3.58 and a few cents a joint for the two headers
soldered by hand at the fab, about $2 of parts, less the lamp's loading fee and, if JLCPCB's parts data holds, the
transistor's. The separate order of fuses and headers (EUR 15-27) is no longer needed, so two finished boards come
out EUR 2-12 cheaper in all (2-11 %). JLCPCB adds one working day for hand-soldered parts: 17-23 days instead of
16-22 by slow post (about 5 %), 7-11 instead of 6-10 by DHL (10-17 %). If that day matters, untick the two headers
in JLCPCB's parts list and solder them yourself (10 joints, an iron): the fuses still come fitted.
The range comes from two things not yet known: whether the new transistor is really free of the loading fee
(JLCPCB's parts data on 2026-12-04 said so; its page shows only "Extended"), and whether hand-fitted through-hole
parts pay the loading fee at all (JLCPCB's fee page does not say).

- **European assembly costs four to five times JLCPCB's price for this job** (live quotes, 2026-11-16:
  `verify/reviews/2026-11-16-european-quotes.md`). The European route that is close on price is bare boards from
  AISLER and our own soldering.
- **Soldering the surface-mount parts ourselves is dearer, not cheaper:** a loose parts order from China pays
  EUR 5 of duty and handling per kind of part since this year, and from EU distributors it pays their shipping. It
  also needs paste and hot air or a hot plate for three of the parts.
- Most of the cost is fixed: of the EUR 97, about EUR 70 is set-up, part-loading fees, shipping and tax. The
  electronics of one board are about EUR 9, the five bare boards EUR 12.
- "Loading fees": JLCPCB keeps its "basic" parts on its machines and charges $3.07 an order for each other kind.
  r3 has ten that pay for certain (r2: eleven). r3 took the two swaps that keep the footprint or need only a pad
  change: the lamp (a basic 0805 green) and the transistor (the same type from a maker JLCPCB loads free). Nothing
  fee-free exists for the rest (`verify/reviews/2026-12-04-jlcpcb-library-study.md`). The "about EUR 85" given
  earlier assumed more swaps than exist: disregard it.
- **In money the board does not pay for itself on one robot whose parts are already owned.** For future builds
  it does from about five boards (estimates, per robot): standalone parts as today about EUR 60 (hub parts 10,
  Waveshare adapter 7, UBEC 16, Adafruit BNO085 module 27: `parts/ELECTRONICS.md`); this board about EUR 50-58
  each when two are made and about EUR 27 each when five are, the IMU module still to be bought beside it.
- **With an IMU chip on the board** (hypothetical; XGO-Duck's QMI8658A, LCSC C3021082, $0.7-1.4, an extended
  part): about EUR 6 more on a two-board order, EUR 10 on five, no extra hand soldering; a board revision with
  its checks again (r3's fuses took the place r2 kept free for the I2C socket, so room has to be found again). Then per robot about EUR 60 at two boards
  and about EUR 29 at five, against EUR 60 of standalone parts. It is not a drop-in for the BNO085: a raw
  accelerometer and gyro, so the Pi has to compute orientation itself (a new driver and a filter in Snappy's
  software; not tested). It is a 3 x 2.5 mm package with its contacts underneath: placed and soldered by the fab
  with the other parts, not by hand; whether JLCPCB's Economic tier accepts it is to confirm.

By hand you solder 8 parts per board (the fab places the other 56): the six sockets (18 legs) and two pairs of wire
pads (the pack's leads; the aux output only if you use it). All of it is through-hole work for an ordinary iron: no
paste, hot air or hot plate. The servo sockets stay by hand because JLCPCB holds one piece of TE's part; it can
pre-order them into its stock (154 for about $9), which adds two to three weeks before the order, so it was not
taken. To buy beside the order: six TE 292253-3 per board (the hub's own, or DigiKey/Mouser at EUR 0.30 with
EUR 20-25 of shipping on a small order), one M2.5 standoff and nut from the kit the hub's came from, and plugs for
the two headers (an XH kit). The rest is owned. `docs/bom.md` has every line with its link, price and stock.

## 7. Next steps

1. Decide whether to order (the files are in `fab/`); if yes, follow `docs/build.md` section 1 and check the
   polarised parts in JLCPCB's preview (C3-C5 and D2 first).
2. Before plugging a servo in: beep one socket against a real Feetech cable (data, +, - order) and check the
   soldered sockets for bridges.
3. Bring one board up in the steps of `docs/build.md` on a current-limited supply, including the bench tests the
   reviews asked for: one fuse's trip time at 6, 8, 10 and 12 A (its datasheet gives a single figure), the servo
   cable's gauge, the bus with one chain unpowered, the rail behind an open fuse, and since the checks of
   2026-12-08 the servo's reply delay against the driver's release (step 8a).
4. If it works in the robot and is adopted: move the fit from `robots/snappy-v1-board/cad/snappy_board.py` into
   Snappy's own CAD script.

Open: JST's models of the XHP plug housings, left open by the user's decision (when wanted: `XHP-8.zip` and
`XHP-2.zip`, STEP, from https://www.jst-mfg.com/product/index.php?series=277, into
`robots/snappy-v1-board/vendor/jst/`; JST's page asks for the downloader's own details); a fuse of a higher hold current if 3 A trips in normal moves
(the maker lists 3.5 A and 4 A in the same body, rated 12 V: `spec.md`).

What r3 gave up, to say it in one place: the pads for the I2C socket (never fitted; J3's pins 7 and 8 are now
spare); the fuse's published trip curve (one figure: 5 s at most at 8 A, so bring-up measures it); the distance
from a hot, tripped fuse to its socket (0.6 mm from the nylon housing, which is rated to 105 °C, against a fuse
surface of up to 125 °C: `spec.md`, Limits); and the pin-1 dot beside each socket (the fuses stand there; the
outline shows which way the housing goes). What it gained beside the soldering: lower resistance to each socket
(fuse 4-22 mΩ against 10-50, copper 3.3-5.3 mΩ against 5.4-5.8), a little more breaking current (50 A against
40 A), and no hot part on the underside 3.5 mm over the printed bottom plate.

## 8. What is not proven

No first board is proven by software. JLCPCB's automatic analysis of r3's uploaded Gerbers came back "ok" with no
warnings (2026-12-09, the files with the three tooling holes: 4 layers, 52.8 x 52.0 mm, all 14 files read, 147 plated and 6 unplated holes as in the drill
files; the files before the tooling holes the same way on 2026-12-07, r2's on 2026-11-10), and all of r2's 26 part types
were in its library, in stock and allowed on its Economic line. **r3's parts list and placement file were uploaded to JLCPCB on 2026-12-09** (the user's account, section 3a): all 29 lines matched, its preview shows the polarised parts as the silkscreen marks them, and it quotes $79.58 before shipping and tax. Not checked by anything here: JLCPCB's engineers' review (after ordering),
whether it uses the board's tooling holes or drills its own, the servo's side of the bus (not published; its reply
delay against the driver's release time), Q2's temperature if the switch is opened after a long stall (an estimate), the
cable's wire gauge, the fuses' behaviour with real limbs (one trip time is published: 5 s at most at 8 A), what
Snappy's pack does into a dead short (its protection board has no datasheet), whether
an unpowered chain silences the shared bus, and currents measured on the robot (the 2.2-2.6 A walking figure is
simulated).

## 9. Where things are

- Board: `parts/boards/servo-driver` (scripts, `spec.md`, `VERIFICATION.md`, `docs/build.md`, `fab/`).
- Model: `robots/snappy-v1-board` (`cad/snappy_board.py`, `checks_config.py`, `out/checks/report.md` after a run).
- Old board: `~/Documents/robotics-archive/servo-hat-v1/`.
