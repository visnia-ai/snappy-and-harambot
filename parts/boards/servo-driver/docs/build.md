# Servo driver board: ordering, assembly, bring-up

For board r3 (2026-12-07; its placement file corrected and three tooling holes added on 2026-12-08). Prices and stock as read on 2026-11-10 (`verify/reviews/2026-11-10-fab-services-luxembourg.md`
has the sources); what r3 changed was read on 2026-12-04 and 2026-12-07 (`verify/reviews/2026-12-04-jlcpcb-library-study.md`).

## 1. Order the boards with their parts fitted (recommended)

JLCPCB, "Economic" assembly, from `fab/`:

1. jlcpcb.com, upload `servo-driver-gerbers.zip`. Check what it detects: 4 layers, 52.8 x 52 mm. The board has
   the three 1.152 mm tooling holes JLCPCB's Economic assembly asks for (beside the standoff holes H1 and H3,
   and between the 5 V converter and its output capacitors); its page says it drills its own if it does not take
   them: if it asks, let it.
2. Options: quantity 5 (their minimum), thickness 1.6 mm, 1 oz outer copper, inner copper 0.5 oz (1 oz if it is
   offered for little: it halves the servo rail's resistance), lead-free HASL, green, vias "Plugged" (their form offers it in place of tented for this board, at no charge),
   no castellated holes, no gold fingers. Leave "remove order number" as you like.
3. Tick PCB Assembly: Economic, top side, **assemble 2** (their minimum; the other three boards come bare). Upload
   `servo-driver-bom-jlcpcb.csv` and `servo-driver-cpl-jlcpcb.csv`. They list the two JST XH headers (J2, J3) too:
   JLCPCB solders such through-hole parts by hand ("wave soldering" in its parts list) for $3.58 an order and
   $0.0164 a joint, and one more day. To solder the two headers yourself instead, untick their two lines.
   **In the order's remark field write that the holes of J1, J5 and J10-J15 (22 holes) are for parts fitted later
   and must stay free of solder.** (JLCPCB's assembly page says unused through-holes are protected from solder
   by default, read 2026-12-08; the remark costs nothing.) **Add that the three 1.152 mm holes are unplated
   tooling holes for its assembly line** (the drill file says so; JLCPCB's automatic reading of 2026-12-09 does
   not show which holes it takes as unplated).
4. In the parts list every line should match a part in stock. On the day read, the thin ones were the 22 µF
   capacitor C52306 (456 at LCSC, 57,840 in JLCPCB's own stock), the TVS C173542 (910) and the polymer capacitor
   C136278 (975; three per board), and since r3 the fuse C53199079 (12,720 at LCSC on 2026-12-07; six per board).
   If the fuse is out: LUTE 1206L300SL16ARG (C28326707; 39,405 in stock) is listed with the same ratings (hold 3 A,
   trip 6 A, 16 V, 50 A, 5 s at most; 3-30 mΩ; 3.5 x 1.85 x 1.2 mm: LCSC's listing, 2026-12-07). Its datasheet was
   not read here: check its land pattern against the board's pads (1.0 x 1.8 mm, 1.8 mm apart).
5. **In the placement preview check the pin-1 or polarity mark of each of these against the silkscreen and
   `servo-driver-assembly-top.pdf`: Q1 Q2 Q3 Q4 Q5 Q6, U1 U2 U3 U4, D1 D2 D3 D4, C3 C4 C5, and that J2 and J3 sit on
   their holes with the plug's latch wall on the side the silkscreen shows.** Since 2026-12-08 the placement file
   is corrected part number by part number against JLCPCB's own drawing of each part (`verify/jlc_footprints.py`;
   its picture, `verify/out/jlc_footprints.png`, shows what the preview should show: until then eight of these
   were turned wrongly, the three polymer capacitors and D2 reversed). Their preview is still the authority: turn
   a part there if it is wrong, and say so. **Look at C3, C4, C5 and D2 first:** each capacitor's "+" belongs on
   its pad nearer the middle of the board (the one on the servo rail; the silkscreen has the "+" and the outline's
   cut corners there), and D2's cathode on its pad nearer the middle of the board (the one on the data line). Then
   J2 and J3. D4's maker numbers its anode as
   terminal 1, KiCad the cathode: the check compares by anode and cathode, not by number. The six fuses have no
   polarity.
   JLCPCB adds its own fiducial marks where it needs them (its help page). The board's three stand 3.0-3.5 mm from
   an edge; its guide asks 3.35 mm with the clear area round the mark (the r3 reviewer's reading), which FID2, at
   3.0 mm since r1, does not have. Left as it is.
6. Shipping to Luxembourg: Global Standard Direct Line (12-16 working days, cheapest, the EUR 2 customs handling
   fee collected at checkout) or DHL Express DDP (2-4 working days, taxes paid at checkout, DHL's own fee of up to
   EUR 15 on top). JLCPCB's cart on 2026-12-09, for the parcel with two boards fitted (0.38 kg): $13.06 by the
   Direct Line, $22.86 by DHL Express with or without DDP. JLCPCB's checkout on 2026-12-11, to a home address, everything
   prepaid: **$120.30 by the Direct Line** (shipping $13.96, VAT $15.91, duty $6.51, handling fee $4.34), $138.10 by
   FedEx DDP, $142.04 by DHL DDP (with its $8.27 disbursement fee). DHL, UPS and FedEx without DDP show less
   ($120.68 for DHL) but leave duty, handling fee and the carrier's fee to pay at the door.

56 parts are placed per board (29 kinds): 54 by machine and the two XH headers by hand at the fab (10 joints). JLCPCB
keeps its "basic" parts loaded on its machines and charges $3.07 an order for each other ("extended") kind it has to
load: ten kinds here pay it for certain (`docs/bom.md` lists them), the MMBT3906 was fee-free in JLCPCB's parts data
on 2026-12-04 (its page shows only "Extended": the quote will say), and whether the two hand-fitted headers pay it
is not stated on JLCPCB's fee page. r2 had 48 parts in 26 kinds, eleven of them paying.

What it costs, landed in Luxembourg (estimates from JLCPCB's fee table of 2026-10-22 and parts prices of 2026-11-10 and
2026-12-07, EUR 1 = USD 1.12, 17 % VAT, EUR 3 duty and EUR 2 handling per customs line; not a quote: the parts list
can be priced only after signing in. **JLCPCB's own quote on 2026-12-09, in the user's account, for the first
column: $79.58 before shipping, duty and VAT**, against $78-87 in the rows below: boards $13.10, set-up and stencil
$9.79, extended parts fee $30.90, parts $20.23, machine soldering $1.59, the headers by hand $3.97;
`verify/reviews/2026-12-09-jlcpcb-account-quote.md`):

| | Two boards fitted, slow post | Two fitted, DHL | Five fitted, slow post | Five fitted, DHL |
|---|---|---|---|---|
| Five bare boards | $13 | $13 | $13 | $13 |
| Assembly set-up and stencil | $10 | $10 | $10 | $10 |
| Loading ten to thirteen extended part types | $31-40 | $31-40 | $31-40 | $31-40 |
| The parts themselves | $19 | $19 | $42 | $42 |
| Machine soldering (144 joints a board) | $1 | $1 | $2 | $2 |
| The two headers by hand (10 joints a board) | $4 | $4 | $4 | $4 |
| Shipping | $11 | $24 | $11 | $24 |
| Duty, handling, VAT (and DHL's fee) | EUR 18-25 | EUR 20-43 | EUR 23-24 | EUR 25-41 |
| **Landed** | **EUR 97-112** | **EUR 110-141** | **EUR 123-132** | **EUR 136-160** |
| In hand after | 17-23 working days | 7-11 | 17-23 | 7-11 |

**That parcel is now two finished boards but for the servo sockets** (EUR 0.30 each, section 2; the hub's six serve
one board). Against r2: the JLCPCB order itself is EUR 3-13 dearer (3-13 %: the fuse's loading fee, the headers'
hand soldering and the parts, less the lamp's fee and, if JLCPCB's data holds, the transistor's), but r2 needed its
fuses and plug headers as a separate LCSC order of about EUR 15 (if it travelled with the boards, not tried) or
EUR 27 (as a parcel of its own). **In all, two finished boards cost EUR 2-12 less than r2's EUR 110-115 (2-11 %
less), not more.** They take one working day more at the fab (JLCPCB's figure for hand-soldered parts: about 5 % of
the slow route, 10-17 % of the DHL one; none if you untick the two headers and solder them yourself, 10 joints).

Most of it is fixed: set-up, loading fees, shipping and tax are about EUR 70 of the EUR 97 whether two boards are
fitted or five. The electronics of one board are about EUR 9.

Soldering the surface-mount parts yourself does not make it cheaper: **two finished boards come to about
EUR 125-150** (estimate, made for r2; r3's parts differ by about a euro). It saves the set-up, stencil and loading fees (about EUR 55 with VAT) and adds:
- five bare boards and a stencil from JLCPCB, about EUR 40 landed by slow post (or three boards from AISLER, EU,
  no customs, ENIG: EUR 38);
- the parts as an order of their own, about EUR 75-95: from LCSC about EUR 29 of parts (their minimum quantities
  included) and EUR 10 of shipping, then EUR 5 of duty and handling for each kind of part (six to nine kinds
  here) and VAT; from Mouser or DigiKey about EUR 55 of parts and EUR 20-25 of shipping under their EUR 75
  free-delivery threshold;
- solder paste (EUR 10-15 if not owned) and an evening.
It is not iron work either: the regulator's thermal pad, the inductor and the SOD-523 diode need paste and a hot
plate or hot air. AISLER does not cover vias with mask: a few here sit 0.3-0.4 mm from a pad, so watch for solder
drawn into them if you reflow an AISLER board. The fab's own design-rule check runs when the files are uploaded.

## 2. Buy for the hand-soldered parts

| Part | Qty per board | Where |
|---|---|---|
| TE 292253-3 socket (AMP CT 2.0 mm, 3 pins, right angle) | 6 | the hub's own (Amazon.de packs of 5), or DigiKey A98575-ND / Mouser 571-2922533, about EUR 0.30 each. Out of stock at LCSC |
| XHP-8 housing and 6 SXH-001T-P0.6 contacts (or an 8-way XH lead) for J3; the header itself comes fitted | 1 | any XH kit |
| A 2-way XH lead with a small switch (it carries 0.15 mA), or a jumper plug, for J2; the header itself comes fitted | 1 | any XH kit |
| M2.5 hex standoff 5 + 6 mm male-female and an M2.5 nut | 1 (the hub's two stay) | the GeeekPi kit the hub's came from (`robots/crab-hd1910-hang/docs/bom.md`) |
| XT30 pigtail, 16 AWG | 1 | owned (the hub's) |
| 22-24 AWG wire; Dupont housings 2-way x 2 and 1-way x 1 for the bonnet end | | owned |

## 3. Solder

Everything here is through-hole work for an ordinary iron: 18 socket legs, the pack's two leads, and the two aux
pads if you use them. No paste, hot air or hot plate. The fuse's maker asks: no hot air on it, and an iron no
nearer than 1.5 mm, at 350 °C at most, for 3 s at most. Soldered from underneath, every joint here keeps that.

1. Look the board over: no bridges on U3 and the SOT-23s; D4, C3-C5 the right way round; six fuses, each inward of
   a socket's holes; J2 and J3 fitted (if you unticked them: solder them now, as the silkscreen outline shows; pins
   are named on the underside).
2. Six sockets: on the top side, mouth out over the board's edge as the silkscreen outline shows ("S1" to "S6"
   beside each; pin 1's pad is the square one; turned round, a socket would land on its fuse). Solder the three legs underneath (labelled S1 + -, and so on). The S and + legs are 0.4 mm apart: no
   bridge between them. Each socket's fuse is 0.6 mm inward of its housing on the top side: solder from underneath
   and the iron never comes near it.
3. Pack leads into J1 from the top: **red to the square pad (+)**, black to the round one. Solder underneath, and
   tie the lead down near the board (it has no strain relief of its own). A wire loop in J5's - pad gives a scope's
   ground clip somewhere to hold. J5's + pad is on the same copper as fuse F1's rail pad, 1.7 mm away: solder it from
   underneath, 3 s at most.
4. Harness (Snappy): J3-1 (5 V) and J3-3 (GND) to a 2-way Dupont housing for the bonnet's J1; J3-5 (PTX, to the
   Pi's TX) and J3-6 (PRX, to the Pi's RX) to a 2-way for its J2; J3-4 (GND) to a 1-way for its J3. Leave J3-2, -7, -8 empty. About 14 cm.
5. With a multimeter, before any power: on every socket, data to + and data to - are not shorted, + to - is not
   shorted; every socket's + leg to TP VSW reads under 1 Ω (through its fuse: 4-22 mΩ); on J1, + to - is not shorted.

Mounting: **no washers under the standoff screws.** The screw heads clear the nearest fuse by 1.3 mm in the model; a
6 mm washer would come within 0.4 mm of a fuse's bare pad (F2, F5).

## 4. Bring-up, in this order (bench supply with a current limit; nothing plugged in unless said)

| Step | Do | Expect | If not |
|---|---|---|---|
| 0 | No supply: multimeter from TP VSW to TP GND | not a short (it climbs as the capacitors charge from the meter) | stop: a short behind the switch cannot be seen from the pack's pads |
| 1 | 7.4 V, limit 0.2 A, into J1; J2 open | under 1 mA; TP VSW 0 V | stop: a short or a part turned |
| 2 | Reverse the supply's leads, J2 closed (limit 0.05 A) | under 1 mA; nothing warm | stop |
| 3 | Leads right again, close J2 | lamp on; TP VSW = supply; J3 pins 1-2 at 5.0-5.2 V; TP 3V3 at 3.3 V; about 15 mA | 5 V missing: U3, L1, Q3; 3.3 V missing: U4 |
| 4 | 5 Ω, 5 W resistor on J3 pins 1 and 3 (1 A), limit 2 A | 5 V stays above 4.95 V; U3 and L1 warm at most | |
| 5 | Open J2 | lamp off within a second, 5 V gone | |
| 6 | Harness to the Pi (no USB supply on the Pi), close J2 | the Pi boots | |
| 7 | One servo on S1, pack or supply at 2 A limit; ping it at 1 Mbit/s (`robots/crab-hd1910-hang/bench/hd1910.py`) | it answers | no answer: swap nothing yet, check TP BUS idles at 3.3 V and the Pi's serial setup below |
| 8 | All chains; move joints; then walk | answers from all 22; TP BUS low level under 0.3 V if you have a scope | timeouts only with all chains on: lower R8 to 0 Ω |
| 8a | With a scope, if there is one, on TP BUS while one servo is pinged: the time from the end of the Pi's last stop bit to the servo's start bit, and whether the first bit of the answer has a step in it | hundreds of microseconds, a clean first bit. The driver lets go 0.9 µs after the last bit (up to 1.8 µs over the parts' tolerances: `spec.md`, Limits) | an answer within 2 µs, or a stepped first bit: raise the servos' return delay (their register), and say so: the circuit is Feetech's own |
| 9 | After 5 minutes of walking touch Q1, Q2, U3 | warm, not hot (the board is good for about 8 A continuous; walking is about 2.5 A) | |
| 9a | If a limb goes limp and comes back after half a minute | its fuse opened: that chain drew more than 3 A for a while (a jam, a stall held too long, a damaged cable). The 3 A is at 25 °C and for an hour, not for good: 2.25 A at 50 °C, 1.74 A at 70 °C (its datasheet) | happens in normal moves: the same maker's BSMD1206L-350-12V or -400-12V (3.5 or 4 A hold, the same body, rated 12 V; the reviewer's reading of the datasheet, not looked up at LCSC) |
| 9b | One fuse's trip time, which its datasheet gives only as 5 s at most at 8 A, on one board before any robot is fitted: bench supply at 7.4 V with its limit at 6, then 8, 10 and 12 A as far as the supply goes (or a pack through an ammeter), a 0.6-1.2 Ω, 50 W resistor or a clamped servo chain from a socket's + to its -, a stopwatch or scope on the socket's + pin; a minute's rest between runs | at 8 A and above it opens within 5 s, the socket's + falls to under 1 V; closes again within a minute of removing the load; write the four times down (at 6 A it may take much longer: that is the current from which it must open at all) | slower than 5 s at 8 A: the part is out of its datasheet; say so before trusting it with a short |
| 11 | One servo cable alone: 1 A from the bench supply through one of its wires, a multimeter across that wire's two ends | its gauge, which Feetech does not publish: about 32 mV for 150 mm of 28 AWG, 20 mV for 26 AWG, 13 mV for 24 AWG | 28 AWG: keep a chain's sustained current under 1 A in software (the fuse does not: it holds 3 A) |
| 12 | Bus with one chain unpowered (what a tripped fuse leaves): cut that chain's + wire in a spare cable (or trip its fuse as in 9b), plug it in, ping the other five | they answer as before | they fall silent: a lasting short on one limb silences the bus until it is cleared; say so in the robot's fault handling (no fix on this board) |
| 13 | With a scope, if there is one: a socket's + pin while its limb is back-driven by hand with the board off | stays under 8.4 V | above: the servos pump the rail; note it (the TVS is behind the fuse) |
| 10 | Switch off once while it stands | it drops; switching back on works | |

**A jammed robot:** take the torque off in software, or pull the pack's plug. Do not use the switch after a stall
of several seconds: it is estimated to take Q2 past its 150 °C limit (`spec.md`, Limits).

The Pi's serial port (Pi 3 A+): in `/boot/firmware/config.txt` `enable_uart=1` and `dtoverlay=disable-bt` (the
good UART on pins 8 and 10); remove `console=serial0,115200` from `cmdline.txt`; open `/dev/serial0` at 1,000,000.

Keep the Waveshare adapter as the bench tool for setting servo IDs over USB (the board has no USB side).

## 5. If something on the board does not work

Every block can be bypassed with what Snappy already has: the UBEC into the bonnet's J1 as today (leave J3-1 out),
the Waveshare adapter on a socket and the bonnet's UART (leave J3-5 and -6 out), a jumper on J2 and the XT30 as the
switch. The six sockets and the bulk capacitors then still serve as the hub.
