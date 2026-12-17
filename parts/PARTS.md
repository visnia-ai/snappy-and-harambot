# Bought parts shared by the crab designs

One sheet for every bought (non-printed) part that the Crab Bot Mini (`robots/crab-bot`, STS3032) and the Crab XL330
(`robots/crab-xl330`, with its concepts; removed 2026-11-04, in git history) have in common or choose between: what was chosen, its numbers, where its
3D model is, and what it implies for the CAD. Agents working on either design read this before choosing or modelling a
bought part, and update it when they do (date every change). Each design still records its own sources in its
`cad/model_sources.py` (checklist item 10); this sheet is where the choices and the files are found.

Rules that apply (from `AGENTS.md`): the maker's STEP first, else a reliable third party's (identifiable author); ask
the user before downloading; check every model against the maker's drawing; prices from EU shops, delivered to
Luxembourg, with the date checked; an estimate is labelled as one.

**Where the files are.** All models live under `robots/crab-bot/vendor/` (the shared vendor folder). The Mini refers
to them as `vendor/<path>`, the XL330 as `../crab-bot/vendor/<path>`; `hardware.vendor_model("<path>")` imports one
(cached as BREP in `vendor/cache/`). Paths below are relative to `robots/crab-bot/vendor/`.

Last updated 2026-10-16.

2026-10-29 — Harambot v1.1 now also uses the existing maker STEP for the **Waveshare Bus Servo Adapter (A)**:
42 x 33 x 1.6 mm PCB, four 2.5 mm holes on a 37 x 28 mm grid, 14.6 mm overall component/pin envelope in the
model. Mounted horizontally inside the front belly with four DIN 84 M2x6 screws and RX-M2x4 inserts in integral
belly posts; the former cradle mounts are removed. Preassemble it to the removed shell, after fitting the IMU
to the body frame. The 9 g mass is an estimate pending weighing; no extra hardware is added by this relocation.
The model is `robots/crab-bot/vendor/drawn/waveshare-bus-servo-adapter-a.step` (drawn here on 2026-12-16 in the frame of Waveshare's file);
[maker dimensions](https://docs.waveshare.com/Bus_Servo_Adapter_A). No new supplier/price/stock check or download.

2026-10-29 — Harambot's hub diagram now derives from the hanging HD-1910 crab's wiring plan, with five
TE 292253-3 connectors (19 servos) on a **52 x 32 x 1.6 mm, 2 mm-pitch** board. The electronics view uses two
Ø2.5 mm drilled holes, 15–16 mm from the top and each side (15.5 mm nominal); the robot CAD still has four
corner mounts on a 46 x 26 mm pattern. The source plan's Hobbywing UBEC, off-board power splices and D/V plus UART-ground
adapter wiring are retained; Harambot's chest IMU has a separate four-wire bonnet harness. The electronics view
now shows five bare rails at 4 mm pitch and the capacitor on J16 (+) / J14 (−), directly on the rails. Its 9.2 mm height
over the jumpers exceeds the shell's 6 mm allowance; installed fit and retention remain unvalidated. See
`robots/harambot-v1.1/docs/hub_wiring.md`; existing crab part references are reused without new downloads or pricing.

## Downloaded on 2026-10-15 (with the user's approval)

On 2026-12-16 the makers' own STEP files were also replaced by models drawn here (`tools/drawn_parts.py`, in `vendor/drawn/`): the makers publish them without a licence to pass them on. Each drawn model keeps its maker's frame, envelope and hole and pin positions; small detail is simplified. Where a row below still names a maker's file, the model in use is the drawn one.

Five of these were GrabCAD models. GrabCAD's terms do not allow redistributing them, so on 2026-12-16 they were
replaced by models drawn here from the makers' and sellers' sizes (`tools/drawn_parts.py`, files in
`robots/crab-bot/vendor/drawn/`). None of these is imported into either CAD yet: each design still holds a placeholder or a drawn model for these
items, so check 10 still reports them until the CAD uses the file.

| Part | File | Model size (mm) | Source, author | Notes |
|---|---|---|---|---|
| Molicel P28A cell | `drawn/molicel-p28a.step` (2 solids) | Ø18.6 x 65.2 | drawn here from Molicel's datasheet maxima (`tools/drawn_parts.py`, 2026-12-16) | 46 g; Molicel publishes no CAD |
| Raspberry Pi Zero 2 WH | `drawn/raspberry-pi-zero-2-w.step` (9 solids) | 65.8 x 31.0 x 9.9 with the header | drawn here from Raspberry Pi's drawing RP-008358-DS-1 (`tools/drawn_parts.py`, 2026-12-16) | Board, holes and socket centres from the drawing; the parts' footprints and heights are estimates |
| INMP441 I2S microphone | `drawn/inmp441.step` (10 solids) | 13.8 x 11.3 x 10.7 | drawn here from the seller's board size and InvenSense's package (`tools/drawn_parts.py`, 2026-12-16) | **Pin headers fitted** in the model: drop those solids if the board mounts flat against the face |
| Speaker PUI AS02008MR-HT-WP | `drawn/pui-as02008mr-ht-wp.step` (drawn here, 5 solids) | 19.9 x 19.95 x 3.9 | [SnapMagic](https://www.snapeda.com/parts/AS02008MR-HT-WP/PUI%20Audio%2C%20Inc./view-part/), **PUI Audio's own model** | Counts as the maker's STEP |
| BMS HW-391 2S 20A (balance) | `drawn/bms-hw-391.step` (7 solids) | 48.0 x 20.0 x 3.3 | drawn here from the listing's size (`tools/drawn_parts.py`, 2026-12-16) | Model frame: board x 0..48, y 0..20, PCB top face at z = 0 (PCB z -1.0..0), parts up to z 2.3; the parts' places are estimates |
| USB-C charger IP2326 "LX-LISC" | `drawn/charger-ip2326-lx-lisc.step` (4 solids) | 18 x 32 x 4.5 | drawn here from the seller's drawing, 31 x 18 (`tools/drawn_parts.py`, 2026-12-16) | Model frame: long axis y (-16.55..15.45), **USB-C socket on the short edge at -y** (it overhangs the PCB by 1.1 mm), PCB underside at z -1.2, parts to z 3.3; the parts' places are estimates |

Already in the repository from earlier: Waveshare Bus Servo Adapter (A) (the makers' and resellers' servo STEP files, ROBOTIS's XL330
and a reseller's STS3032-C036, were removed on 2026-12-16 with the servo comparison scripts: no licence to pass them on)
(`drawn/waveshare-bus-servo-adapter-a.step`, drawn here; **the XL330 CAD does not use it yet**),
Pololu D24V22F5 5 V buck, Waveshare 0.71" DualEye LCD, Raspberry Pi Camera Module 3 Wide, Adafruit 3006 MAX98357 amp,
3M Bumpons SJ5302/SJ5303, ruthex M2 inserts (all maker's STEP). Drawn from drawings because no STEP exists: the
Hobbywing UBEC 10A V2 (45 x 20 x 16.2 mm), the DFRobot MPU-6050 IMU, the 16 x 22 x 4 bearing (SMR2216-ZZ).

## Power system (both designs)

| Item | Choice | Numbers | Price, where (to LU) | Model |
|---|---|---|---|---|
| Cells | Molicel P28A 18650, 2S1P | 7.4 V nominal, 8.4 V full, 2800 mAh, 35 A continuous; Ø18.6 x 65.2 mm max, 46 g each | — | `drawn/molicel-p28a.step` |
| BMS | **HW-391 "2S 20A" balance version** (chosen 2026-10-15) | 20 A continuous ("may need a heat sink"), overcurrent trip about 25 A; passive balancing (30-100 mA, sources disagree); 4 TO-252 MOSFETs marked D472A (likely AOS AOD472A, 25 V, 5.5 mOhm); protection IC unmarked; 48 x 20 x 3.4 mm; mass not published (estimate 3 g) | €2.04 incl. VAT, free shipping, AliExpress item 1005006995181873 (also 1005008956943154, €2.10), delivery 21-25 Oct; Amazon.de B07T2WKQSQ, 5 for €17.51, by 20 Oct (free shipping only over €39). Checked 2026-10-15 | `drawn/bms-hw-391.step` |
| Charger | **IP2326 "LX-LISC"** (silkscreen LX-USC-V2) (chosen 2026-10-15) | USB-C input, 5 V (accepts 4.5-9.5 V by fast-charge protocols; USB-PD unverified), 15 W, charge current 0.75-1.5 A set by ISET (listing: 1.5 A), **balances 2S** (20-40 mA, BM pad), NTC pad, 24 h timer, **no power path**; about 2-2.5 h from empty at 1.5 A; needs a 5 V 3 A source for full current | €2.55 incl. VAT, free shipping, AliExpress item 1005007893750573 (seller JYJD), delivery 22-27 Oct. Checked 2026-10-15 | `drawn/charger-ip2326-lx-lisc.step` |
| Servo supply | Hobbywing UBEC 10A V2 | 6 V, 10 A continuous; 45 x 20 x 16.2 mm, 34 g with leads | — | drawn (no model exists) |
| Logic supply | Pololu D24V22F5 | 5 V, 2.5 A | — | maker's STEP |

What the choice means for the CAD (both designs share the pack layout: two cells side by side along x, BMS and charger
placeholders behind the pack and at the rear of the top plate):

- **BMS slot.** The HW-391 needs 48 x 20 x 3.4 mm: it does not fit the 16 x 24 x 3.5 mm placeholder on the bottom
  plate behind the cells. It is made to lie on the pack: across the tops of the two cells, centred on the pack, parts
  up, taped down, with short leads to B-, the middle tap and B+. That takes 0.6 (cell seat) + 18.6 (cell) + 3.3 (board)
  = 22.5 mm above the bottom plate's top face. In the XL330 body the plates are 23.2 mm apart there: 0.7 mm to spare
  (worked out 2026-10-15 for the XL330's plate stack: plates 3 + 2 mm, servos' case faces 23 mm apart, 0.2 mm gap).
  The Mini's plate gap is set by the STS3032's flanges: check it gives 22.5 mm.
- **Charger slot.** The socket is on a short edge, so with the socket facing the rear the board lies lengthwise:
  32 mm along x, 18 mm across. The 18 x 28 mm placeholder (18 along x) does not fit. In the XL330 body: socket flush with
  the top plate's rear edge (board x from X0 + 0.5 to X0 + 32.5), centre 2 mm to the left of the midline so it clears
  the 5 V buck (at y -26.5..-8.7) by 1.7 mm. The Mini has the buck at the same place.
- **A USB-C opening in the shell** at the socket (neither shell has one yet), and the socket reachable with a cable.
- **A power switch** (new BOM line, not chosen yet): neither charger can run the robot while charging (the robot's
  load on the pack keeps the charger from terminating, and at 2-5 A it out-draws the 1.5 A charge). The switch cuts the
  UBEC and the 5 V buck from the pack; charge with it off.
- **Heat.** The charger runs warm when boosting from 5 V: keep an air gap to PLA walls (PLA softens near 57 C).
- **After an overcurrent trip** the BMS stays off until the charger is plugged in (one seller says removing the load also
  resets it; unverified). A stall that trips it needs the USB-C cable to wake the robot.

Safety rules for this pack: never pair a non-balancing BMS with a non-balancing charger (the chosen pair both balance);
fit cells matched within 0.05 V; passive balancing only corrects small drift.

### Alternatives considered (2026-10-15)

Prices on AliExpress with Luxembourg as the destination, incl. VAT, free shipping and delivery 21-27 Oct unless noted;
masses of these generic boards are not published. Ratings on generic boards are often overstated: the trip current is
the protection IC's sense voltage over the MOSFETs' resistance, so a board trips earlier hot or near empty.

BMS:

| Option | Rating | Balancing | Size (mm) | Price | Model | Why not |
|---|---|---|---|---|---|---|
| HW-392 (HW-391 without balancing) | 20 A, trip 15 A per one sheet (looks templated) | no | 45 x 15 x 3.4 | about €1.3-2 | none | needs a balancing charger; no model |
| HX-2S-JH20 (considered earlier) | "10 A", trip 15-20 A (sources disagree) | about 40 mA | 46.7 x 23 x 3.15 | €2.02 (AliExpress 1005006150203018) | [GrabCAD](https://grabcad.com/library/18650-lithium-battery-bms-2s-10a-hx-2s-jh20-1) | same size as HW-391, lower rating, trip borderline for 15 A bursts |
| Compact 2S 10A (red, pads B-/B1/B+/C-) | 10 A, trip about 16 A (unverified) | no | 24 x 11 x 2 | €1.60 (AliExpress 1005010273842633) | none | **runner-up**: fits the old slot, but its trip may cut 15 A bursts (bench-test it), and it needs a balancing charger |
| HX-2S-D20 ("2S 13A") | 13 A, trip 20 A | yes | 46 x 20 x 3.6 | €2.89 + shipping (Funduino, DE) | none | same size as HW-391, lower rating |
| HX-2S-A2 round | 5 A, 7 A peak | — | 17.5 x 17.5 x 3.2 | — | GrabCAD | far too weak |
| NKON / Keeppower 2S PCMs | 4 A continuous, trip 7-15 A | — | 55 x 7.5 | — | — | too weak |

Daly makes no 2S board; no branded small 2S board with a 15 A+ trip was found.

USB-C charger:

| Option | Input | Charge | Balancing | Size (mm) | Price | Model | Why not |
|---|---|---|---|---|---|---|---|
| "MINI" IP2326 (pads G/M/V) | 5 V USB-C | not stated ("19 W") | yes | about 15 x 20 (estimate) | €4.04 (AliExpress 1005009026860978) | none | ships set to 3S: one resistor to remove for 2S; numbers unverified |
| LIFC2-N 2S | USB-C, PD (20 V requested) | about 2 A, 18 W cap, about 1.7 h | **no** | 36.1 x 20.1, 3.74 g | €6.76 incl. shipping (AliExpress 1005008515467605), delivery 3-11 Nov | none | **runner-up** (faster, runs cooler on PD) but pair only with the HW-391; can pass 70 C boosting from 5 V |
| IP2369 45 W | PD 9-20 V, bidirectional | 4-5 A, about 1 h | no | about 40 x 50 (estimate) | €6.81 (AliExpress 1005010444822776) | [GrabCAD](https://grabcad.com/library/ip2369-charging-module-1) | too big, 3-4 W of heat in a PLA body; some ship set to 4S |
| TI BQ25887 (MikroE Balancer 5 Click) | 5 V micro-USB | up to 2.2 A (I2C) | yes | 42.9 x 25.4 | about €16 + shipping (DigiKey, out of stock) | none | too big, micro-USB, weeks away |

No combined BMS + charger board suits 15 A bursts ("BMS" in charger listings means charge-side only).

Sources (read 2026-10-15): done.land pages on 2S BMS boards, IP2326, LIFC2-N and IP2369; Voelkner, ShillehTek,
Phipps, Funduino, Voltaat, NKON, Keeppower, EYBMS listings; TI BQ25887 and MikroE MIKROE-3853 datasheets; Molicel P28A
datasheets (imrbatteries.com, rosebatteries.com). Full list in this session's research report; URLs as above.

## Servo bus interface (the XL330 designs; decision pending, researched 2026-10-15)

The Waveshare Bus Servo Adapter (A) both XL330 designs inherited from the Mini is for Feetech servos: 2 ports of 5264
(2.5 mm Mini-SPOX, pin 1 DATA / 2 V / 3 GND, the reverse of Dynamixel's 1 GND / 2 VDD / 3 DATA), and 42 x 33 x 14.6 mm
with its connectors, which does not fit stacked over the Pi under the dome (about 10 mm free there). Electrically it
would drive Protocol 2.0 (3.3 V half-duplex buffers, direction derived from TX: no software change, about 1 Mbps).

| Option | Interface | Baud | Servo ports | Power | Size (mm) | Price to LU (checked 2026-10-15) | Model |
|---|---|---|---|---|---|---|---|
| **Custom board, ROBOTIS's reference circuit** (recommended) | Pi PL011 UART (GPIO14/15, GPIO17 for direction or auto-direction) | 1-2 Mbps (the Pi's PL011 tops at 3 Mbps; 4 Mbps not reachable) | 6-7 x JST EH 3-pin (side-entry S3B-EH keeps it under 8 mm) | 6 V from the BEC on the same board (about 3 A per EH contact, 10 A total) | designed to 40 x 30 x 8 | about €2-4 of parts; 5 PCBs from JLCPCB about €15-35 incl. VAT (estimate) | our own (KiCad has JST EH 3D models) |
| ROBOTIS U2D2 (runner-up) | USB (FTDI; set its latency timer to 1 ms) | to 6 Mbps | 1 x JST EH | none | 48 x 18 x 14.6, 9 g | about €65-75 (Génération Robots, in stock, 3-5 days); robotis.cz about €45 (unverified) | ROBOTIS STEP (download id 2251) |
| U2D2 + Power Hub Board | USB | to 6 Mbps | 2 free JST EH | 10 A | 48 x 57 x about 25-30 | about €95-105 | ROBOTIS STEP (2202) |
| ROBOTIS OpenRB-150 | USB-C (bridge firmware) | 1 Mbps max | 4 x JST EH | 3 A total | 66 x 25 | about €50-58 (mybotshop.de) | ROBOTIS STEP (2121) |

The circuit is ROBOTIS's recommended TTL interface (XL330 page): 74LVC2G241 (or NC7WZ241), 10 k pull-ups on DATA and
RXD, 10 k pull-down on the TX enable, powered from the Pi's 3.3 V. One port per limb: 6 chains of 3-4 servos, IDs 1-22,
at most about 3 A per port (the EH contact; an XL330 stalls at 1.47 A at 5 V). At 1 Mbps a Sync Write plus a Fast Sync
Read of 22 servos takes about 3.5-5 ms (about 200 Hz; walking needs 50-100 Hz). Fast Sync Read needs XL330 firmware
v46 or later. Every XL330 ships as ID 1 at 57.6 kbps: a bench tool is needed to set IDs (the Waveshare (A) with two
adapter cables does it; wire by function, not pin number). Cables: see below.

### HD-1910 bus, cables and power (crab-hd1910, 2026-10-16)

The electronics set both HD-1910 robots share (crab-hd1910, now crab-hd1910-hang; harambot-v1.1): `parts/ELECTRONICS.md`.

Checked for `robots/crab-hd1910` (removed 2026-11-04, the user; its fork's purchase list: `crab-hd1910-hang/docs/bom.md`):
- **Bus and connector:** the HD-1910-C001 speaks Feetech STS (half duplex TTL, 1 Mbps, all ship as ID 1), so not the
  U2D2. Its two case sockets take Feetech's "AMP2.0-3P" cable: 2.0 mm, 150 mm, pins 1 SIGNAL / 2 VCC / 3 GND.
  LuwuDynamics' XGO-Duck board uses TE 292253-3 headers (AMP CT, 2.0 mm, right angle) for it.
- **Adapters:** Feetech's FE-URT-2 (USB, CH343P, auto direction; 55.8 x 36.6 x 11.5 mm, 12.5 g) and the Waveshare
  adapter (A) both have 5264 (2.5 mm) servo ports. A 2.0 mm hub or adapter leads are needed.
- **Power:** the servos run off the 2S pack (4-8.4 V; XGO-Duck does the same), so the 6 V UBEC goes.
- **Waveshare adapter (A), from its schematic** (`Bus Servo Adapter (A)-Sch.pdf`, files.waveshare.com, read
  2026-10-16): the DC jack, the screw terminal (through an AO4407 reverse-polarity FET) and pin 2 of both servo ports
  are one net, marked "MAX:6A". Its serial side (SN74LVC1G125/126 buffers, 3.3 V) is powered from that net through an
  on-board buck and an AMS1117, or from USB; the UART header (GND, RXD, TXD) has no supply pin. So in UART mode the
  adapter only works with its power net live. Feeding it back through its servo lead's V pin from a hub that the pack
  powers directly does that, and keeps the servo current off the adapter. Servo port pins: 1 DATA, 2 V, 3 GND. The
  5264 contacts are rated 3 A each (Molex Mini-SPOX, distributors' figure).
- **Not verified:** the AMP CT mating housing (likely TE 179228-3). The horn's and rear disc's attachment holes take M2
  (the Ø2.6 hole is the M2.5 centre screw's). 2026-10-18: TE's own STEP of 179228-3 (8.0 x 4.0 mm body, 4.6 with its
  latch, 6.6 long) fits the 8.3 x 5.5 socket pocket of Feetech's drawing, so the match is likely; still to confirm on a
  servo in hand. Both the 179228-3 plug and the hub's 292253-3 header are drawn here (`robots/crab-hd1910-hang/vendor/drawn/te-*.step`, 2026-12-16): TE publishes models of them with no licence to pass them on, so those are not kept (their URLs are in that robot's `cad/model_sources.py`).
  Sources: Feetech datasheet A/0; github.com/LuwuDynamics/xgoduck_hardware docs/BOM.md (read 2026-10-16); RobotShop and
  Evelta FE-URT-2 listings.

### Servo cables (XL330 designs; A4's cabling, 2026-10-15)

ROBOTIS sells its X3P TTL cable (JST EH 3-pin both ends) at **180 mm only** (10-packs; robotis.us, robotshop); its 60
and 100 mm "Robot Cable-3P" are the AX/MX Molex type. A design that routes cables inside the limbs needs them made to
length (`robots/crab-a4/cad/cables.py`, in git history: crab-a4 was removed 2026-11-04):

| Use | Wire | Across | Plug |
|---|---|---|---|
| A limb's harness (2-4 servos on it) | 3 x 26 AWG silicone, twisted | about 2.4 mm | JST EHR-03 housing, SEH-001T-P0.6 crimps (22-30 AWG) |
| One servo's lead (A4: the arm-roll and claw servos) | 3 x 28 AWG silicone, twisted | about 2.0 mm | the same |

Pins (Dynamixel TTL): 1 GND, 2 VDD, 3 DATA. A wire is threaded through its printed channel before its plug is crimped
on; a servo fed off the middle of a harness gets its lead spliced in (or two wires crimped in one terminal). The wire
diameters are my estimates (silicone 26 AWG is 1.0-1.2 mm over the insulation): measure the wire bought.

**Voltage:** ROBOTIS rates the XL330-M288 at 3.7-6.0 V, 5.0 V recommended. The 6.0 V BEC sits at the ceiling: check its
overshoot, or set the BEC lower (the gym's BAM runs assume 5.6-6.0 V).

## Bearings

| Use | Bearing | Size (mm) | Mass (estimate) | Model | Notes |
|---|---|---|---|---|---|
| Main joint, round the horn (Microduck's fixture; both XL330 designs) | SMR2216-ZZ, stainless, shielded | 16 x 22 x 4 | 3.0 g | drawn from the catalogue size (`robots/crab-xl330/cad/model_sources.py`, removed 2026-11-04, in git history: no maker CAD found at MBA or MISUMI; GrabCAD not searched) | Microduck's model uses the same size (Seeed's 22 x 16 x 4), 22 of them |
| Hip yaw of a hanging hip (crab-hd1910-hang; 16 x 22 x 4 chosen 2026-10-22 as Harambot's and XGO-Duck's on the HD-1910, 6703 since 2026-10-23: EU stock) | 6703 / 61703, ZZ or 2RS (Amazon.de 2026-10-23: RowGlow 6703-2RS 10 for EUR 9.82; XiKe 6703ZZ 2 for EUR 7.85; the 16 x 22 x 4 cheap only from China, EUR 0.75 each at AliExpress NBZH, EUR 27 each at 123roulement) | 17 x 23 x 4 | 3.2 g (estimate) | drawn from the catalogue size (`robots/crab-hd1910-hang/cad/model_sources.py`: the listings publish no CAD; a makers' 61703 model not yet looked for) | 8 per robot: 4 at the hips (the outer ring pressed into the coxa's seat, the inner ring slid, a snug fit, on the bottom plate's boss over the yaw horn; the legs hang 4.85 mm lower for it) and, since 2026-10-23, 4 at the arms' yaw and roll (the yaw's outer ring pressed into the bottom plate's seat, its inner ring slid on the shoulder bracket's boss; the roll's in the bracket's seat and on the upper arm's boss). The bosses and the arms' yaw seats are part of the bottom plate since 2026-10-23: print `robots/crab-hd1910-hang/analysis/fit_coupon.py`'s test piece first. XGO-Duck's BOM lists 11 x 16 x 22 x 4 and 2 x 10 x 15 x 3 (read 2026-10-22) |
| Harambot v1.1 external leg joints only (2026-10-23) | 6703; NTN open type is the geometry/mass reference | 17 x 23 x 4 | 4.0 g (catalogue reference) | simplified race envelopes in `robots/harambot-v1.1/mico_robot.py`; [maker catalogue](https://bearingfinder.ntnamericas.com/item/deep-groove-ball-bearings/single-row-radial-ball-bearings/6703) offers CAD, not downloaded | 10 complete bearings; 17 mm printed bosses, 23 mm seats, unchanged HD-1910-C001 servos. Supplier/price/closure variant not selected. Replaces v1.1's 16 x 22 x 4; other robots retain their choices. |
| Harambot v1.1 clip-on skates (2026-12-04) | 604-Z, single shield | 4 x 12 x 4 | 2.1 g (catalogue reference) | bd_warehouse 604-2Z race solids exported to STEP by `rollerblade_hardware.py` | Six per pair. The hub pocket captures the outer ring. The inner ring slides over a 3.9 mm printed PLA axle. [SKF bearing catalogue](https://cdn.skfmediahub.skf.com/api/public/0901d196802809de/pdf_preview_medium/0901d196802809de_pdf_preview_medium.pdf) |
| Far side of a two-sided joint on a printed boss (open-leg knee; A4's yoke wrist) | 6700ZZ | 10 x 15 x 4 | 2.2 g | not searched yet | Microduck's ankles use a 10 x 15 x 3; switching costs 1 mm of cheek |

In the models the bearings count as mass only (split 45/55 between inner and outer race, each on the part it turns
with); their friction is not modelled.
Harambot v1.1 instead divides its 4 g catalogue reference equally between the two simplified races.

## Screws, inserts and washers (HD-1910 robots, chosen 2026-10-26)

One order for crab-hd1910-hang and harambot-v1.1 (the user, 2026-10-26), at [minischrauben.com](https://minischrauben.com)
(Germany; to Luxembourg EUR 9.90 under EUR 80 of goods, plus EUR 4 under EUR 25), the inserts at ruthex.de.

| Item | Use | Model in the CAD | Link |
|---|---|---|---|
| TP 2 x 6 thread-forming screw for plastics, TX6, A2 (tphtx-2): thread 2.0, head 4.5 x 1.6 | the crab's 84 servo case corner holes | the checks' library catalogue (`checks/fasteners.py`, `CATALOGUE["tp"]`; pitch not published, 0.9 estimated) | [50 for EUR 3.45](https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50) |
| DIN 84 M2 x 6 slotted cheese head, A4 | the crab's 69 horn, printed-hole and insert screws; Harambot's 167 horn screws | ISO 1207 (bd_warehouse; DIN 84's head is 3.8 x 1.3) | [200 for EUR 6.18](https://minischrauben.com/zylinderschrauben-mit-schlitz-m-2-x-6-ve-200-84-4-26-200) |
| DIN 84 M2 x 10, A4 | the crab's 60 horn and rear-disc screws | ISO 1207 | [200 for EUR 6.26](https://minischrauben.com/zylinderschrauben-mit-schlitz-m-2-x-10-ve-200-84-4-210-200) |
| Schrauben für Kunststoffe 2 x 6, PH, black steel (tpph-vs): head about 3.5 x 1.3 | Harambot's 68 case screws (its CAD models a 3.8 x 1.4 pan head: to confirm there) | | [100 for EUR 12.90](https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-100-stueck-tpph-vs-26) |
| DIN 125-1 A washer 2.2 x 5 x 0.3 (M2), A2 | Harambot's 18 | | [50 for EUR 2.32](https://minischrauben.com/scheiben-innendurchmesser-2-2mm-ve-50-125-2-2-2-50) |
| Ruthex RX-M2x4 heat-set insert | Harambot's 47, the crab's 4 (shell) | bd_warehouse's ruthex M2-0.4-4 / Ruthex's STEP | [ruthex.de, 70 for EUR 8.99](https://www.ruthex.de/products/ruthex-gewindeeinsatz-m2-70-stuck-rx-m2x4-messing-gewindebuchsen) (EUR 9.90 to the EU) |

Harambot's lines are matched to its `fasteners.py` sizes; its CAD is its own session's. The crab's choice and its
redesign: `robots/crab-hd1910-hang/docs/bom.md`, section 2.

## Servos (pointers)

- XL330-M288-T: `robots/crab-xl330/` (README, spec.md; removed 2026-11-04, in git history); sourcing and prices to LU: `robots/crab-bot/docs/servo_sourcing.md`.
  In the gym, use Rhoban's BAM model (`gym/robogym/bam.py`, bundles with `[servo] model = "bam"`), at 6 V and ROBOTIS's
  default firmware gain; the continuous rating used is 0.10 N m (an estimate, about 20 % of stall; ROBOTIS publishes
  none). Pollen's own Microduck walking policy, run in the gym with BAM, loads its knees past that rating
  (121 % and 116 % over all commands, 130-152 % while walking; 2026-10-15): the rating is on the strict side.
- STS3032-C036 (the Mini): `robots/crab-bot/docs/servo_choice.md`; the C001 has a single spline,
  different mounting ears and a captive lead (see the inspected STEP below). Both maker specifications give
  **20.6 g per servo**, or **453.2 g for 22**; differences in complete robot mass come from the structure,
  external bearings/horns, hardware and integration, not a heavier servo generation. Clarified 2026-10-15.
- Feetech **HD-1910-C001** (2026-10-15, desk study, not chosen): XL330 outline (34 x 20 x 23 mm, 21 g) with a rear
  disc, Feetech STS bus, 4-8.4 V, 0.29 N m rated at 6 V (0.36 at 7.4 V), Feetech's own BAM fit; no STEP (drawing only),
  sold from China (OpenELAB about €32, pre-order). Comparison for the crab: `robots/crab-bot/docs/servo_hd1910.md`.
  Feetech's datasheet A/0 (2026-09-07), fetched 2026-10-15 with the user's approval from a third-party mirror
  (fanhao375/microduck-replica; feetechrc.com links no PDF): `feetech/hd1910/HD-1910-C001-datasheet-A0-20260907.pdf`,
  4,888,402 bytes, SHA256 `aafd3b6a03f4902f74164bf49091d88c01418b12ddf7d5f8118cbc763f03f9a9`; provenance beside it.
  The PDF itself is not kept in the repository since 2026-12-16 (no licence to pass it on); the provenance file says where it is from.
- STS3032 **C001** (single shaft, ears). The files described here (datasheet, drawing, photos, STEP) are not kept in the
  repository since 2026-12-16 (no licence to pass them on; nothing loaded them); the URLs, sizes and hashes below and the
  two JSON records in the folder remain. Feetech's own files, fetched 2026-10-15 with the user's approval, in
  `feetech/sts3032-c001/`: `ST-3032-C001-datasheet.pdf` (8 pages, 739 KB, edition A/0 of 2020-06-08, from
  [feetechrc.com](https://www.feetechrc.com/6v-45kg-magnetic-code-360-degree-serial-bus-steering-gear)),
  `ST-3032-C001-drawing.png` and four product photos. **C001 STEP added 2026-10-15 with explicit user approval:**
  `feetech/sts3032-c001/FEETECH-STS-3032-C001.stp`, 2,987,468 bytes, from
  [ZennixTek's C001 product page](https://www.zennixtek.com/products/feetech-sts-3032-c001-servo-motor)
  ([direct file](https://cdn.shopify.com/s/files/1/0696/3832/4277/files/FEETECH-STS-3032-C001.stp?v=1780453992)).
  SHA256 `1fd28b5a9919c31cc7462178d3ac9547fabe73b33a14cbb41d49f5b5a6193949`.
  This is a reseller-supplied AP214 model, header `STS3032_20190118_ASM`, 2020-06-09, author `WUSALT01`;
  manufacturer authorship is unverified. Eight solids: housing pieces 0/1/2, output shaft/gear 3, four case
  screws 4..7. **No disc horn, connector bodies or cable geometry.** Raw output axis is +z through
  `(183.0832498088, 167.7758470386)`; case bottom z=-22.75, main case top z=4.75, raised shoulder z=5.75,
  spline tip z=9.15. Measured case 23 × 12 × 27.5, ear envelope 32 × 12, total 31.9 mm: these match
  Feetech's drawing. Ear holes are Ø2.5 at raw x=163.291249847/191.291249847,
  y=164.2758470386/171.2758470386 (28 × 7 mm centre spacing), ear z=-2.25..-0.75 (1.5 mm thick).
  The spline's model crest diameter is 4.93 mm, 0.02 below the nominal 4.95; use the maker's nominal for
  mating parts. `FEETECH-STS-3032-C001.provenance.json` and `model-solids.json` beside the model record inspection.
  - **Encoder:** the datasheet gives the same angle sensor as the C036's (edition 2024-01-12): 12-bit
    magnetic coding, 360°, no mechanical limit, no wear life, 0.088° per count, 0-4095, neutral 2048. Feetech's web
    page for the C001 lists "potentiometer" in its spec table while its own text says magnetic: the PDF is the
    authority, but check each delivered batch (with torque off, turn the horn by hand through a full turn and read
    the position: a magnetic encoder reads a continuous 0-4095 with no dead band; a potentiometer has a dead zone
    of about 60°).
  - **The rest is the C036's:**
    - feedback: position, speed, load (PWM share; no current reading), voltage, temperature;
    - control and bus: PID with settable gains, half-duplex TTL at 38.4 kbps to 1 Mbps, IDs 0-253, 1 ms position
      update;
    - modes: position, speed (closed loop), PWM (open loop) and step; multi-turn to ±7 turns (lost at power-off);
      one-command centring (address 40 = 128);
    - protection: overload (80 % of stall for 2 s), voltage (above 7.4 V or below 4 V), 70 °C;
    - gearbox and motor: 1:205 copper and steel gears, backlash ≤ 0.5°, coreless motor;
    - electrical: 2.8 Ω terminal resistance, Kt 3.5 kg·cm/A, stall 4.5 kg·cm and 1.2 A at 6 V, 3.5 kg·cm and 1.0 A
      at 4.8 V; rated 1.5 kg·cm and 400 mA at 6 V;
    - temperature: -20…60 °C (the web page says -15…70).
  - **Different from the C036:**
    - output: a 25T spline (4.95 mm OD, M2.3 x 5 screw) carrying a removable horn (some reseller packages list
      an Ø18 aluminium disc with 8 x M2 on Ø12 and POM horns; **verify the purchased package and disc thickness**:
      the maker's eight-page PDF says "No Accessories", and the STEP contains no horn), against the C036's
      integrated Ø13 flanges front and rear;
    - mounting: four ears 32 mm across with Ø2.5 holes, their plate 20.5-22 mm up a 27.5 mm case;
    - output position: the axis 5.71 mm in from one end of the 23 x 12 mm body; the spline stands 3.4 mm above the
      case top (31.9 mm overall);
    - cable: **one captive three-wire pigtail**, terminating in a 5264-3P plug (2.5 mm pitch; pins GND, Vcc,
      signal), 15 cm, against the C036's case sockets/1.25 mm plug. Feetech's local photos `photo-22.jpg`,
      `photo-33.jpg` and `photo-44.jpg` confirm this; `photo-44.jpg` also shows a separate three-socket passive
      splitter PCB and an extension cable. A C001 design therefore needs external bus distribution/splitters;
      do not assume two plugs on each servo case. The pigtail exits the short end nearest the shaft. Its exact
      grommet position, wire diameter, splitter dimensions and connector envelopes are absent from the STEP.
  - **Bus power constraint, verified 2026-10-15, applies to both STS3032 variants:** the
    [Waveshare Bus Servo Adapter (A) FAQ](https://docs.waveshare.com/Bus_Servo_Adapter_A/FAQ)
    specifies **5 A maximum board current** and two equivalent servo outputs. Twenty-two servos at the
    maker's 0.4 A rated current total **8.8 A**, so distribute the regulated 6 V separately; use the adapter
    for TTL and common ground. External branches, connectors and splitters still need current qualification.

## Removable-pack development parts (STS3032 refinement, 2026-10-15)

These entries describe the isolated `crab-mini-sts3032-refine` cassette candidate (removed 2026-11-04, in git history). They are not a release or a change to another design's BOM.

| Part | Candidate dimensions and mass | Source and sourcing status | CAD status |
|---|---|---|---|
| HellermannTyton T18L-PA66W-BK, 111-02160 | 205 × 2.5 × 1.2 mm strap; 4.8 × 4.5 × 3.5 mm head; 0.582 g per complete tie, two used without trim credit | [Maker](https://www.hellermanntyton.com/products/cable-ties-inside-serrated/t18l/111-02160); TME previously checked at €0.07 net each, pack of 100, destination VAT/shipping unverified | Installed flexible band plus head/tail envelopes in `crab-mini-sts3032-refine/cad/pack_restraints.py`. No exact STEP found in the recorded search. Head ports, bends, tightening and crash retention remain unverified. |
| 3M Scotch 27 glass-cloth electrical tape | One lining layer: 0.184 mm nominal, 0.152–0.216 mm per May 2021 Rev C sheet. Eight installed patches total 0.237–0.435 g using an **estimated** 1.2–2.2 g/cm³ density range | [Maker data sheet](https://multimedia.3m.com/mws/media/22851O/3m-glass-cloth-electrical-tape-27-data-sheet-78-8111-0895-6-c.pdf); 12 mm roll at TME, delivered EUR price not verified | Actual curved seat patches are generated from the printed geometry. No overlap or doubled layer beneath a seat. Does not replace cell wrappers, positive rings or terminal/tab insulation. |
| CNC Kitchen TC-M2x3.0, EAN 4262391010013 — **provisional, not selected for release** | M2 thread; 3.0 mm long, 3.6 mm outer diameter; maker 3.2 mm hole and 1.3 mm wall, blind depth at least L+1 | [Maker product](https://cnckitchen.store/products/heat-set-insert-m2-x-3-100-pieces), €9.90 per 100 including displayed tax, Luxembourg shipping unverified. [Official CAD bundle](https://cnckitchen.store/pages/insert-cad-models) is 18,673,015 bytes; separate download approval is pending | `bd_warehouse` proxy only. Source check deliberately fails until the maker STEP is downloaded, compared and imported. Recessed installation, rounded pocket floor and strength remain open. |

The candidate retains the existing maker Ruthex RX-M2×4 models for four deck mounts. The shorter CNC insert is a different physical part, not a reduction of the Ruthex engagement requirement. Local geometry, fastener and sampled rigid service results are recorded in `crab-mini-sts3032-refine/out_probe/pack-cassette/cnckitchen-m2x3-validation/`; complete assembly, wiring and strength acceptance remain pending. No new model file was downloaded for these entries.

**Installed-cassette finding, 2026-10-15:** the lining tolerance matters. In this candidate's 19.25 mm drawn cell seats, the P1S profile predicts 0.118–0.246 mm diametral clearance around an 18.6 mm cell plus one lining layer. The thin-lining end exceeds the 0.20 mm slip-fit ceiling. The keeper's rigid lands also stop closing before cell contact, so tie tension does not by itself establish cell clamping. This is a geometry-specific failure, not a change to the tape specification or printer fit windows. Evidence: `crab-mini-sts3032-refine/out_probe/iteration11-pack-focused/`.

## Harambot v1.1 removable sole hardware (2026-10-21)

Eight of each item, four per foot; the shared ruthex model is reused without a new download.

| Part | Dimensions / application | CAD and source |
|---|---|---|
| ruthex RX-M2x4 | M2, 3.6 mm OD, 4 mm long; 3.2 mm pilot, 5 mm blind depth in an 8 mm boss with a 1 mm roof | Drawn here: `drawn/ruthex-rx-m2x4.step`; [ruthex data sheet](https://www.igo3d.com/mediafiles/Sonstiges/Ruthex/ruthex_Datenblatt_RX-Serie.pdf). [EU supplier Reichelt](https://www.reichelt.com/ie/en/shop/product/3d_printing_threaded_inserts_m2x4_pack_of_70-332211); delivered Luxembourg price not verified. |
| M2x6 ISO 4762 socket screw | 6 mm under-head length; library head envelope 3.98 mm diameter, 2 mm high; 1.5 mm hex drive | `bd_warehouse.fastener.SocketHeadCapScrew`, generated in `harambot-v1.1/.cache/sole_hardware/`. Standard part; no supplier or delivered price selected. |
| M2 ISO 7089 washer | 2.2 mm ID, 5 mm OD, 0.3 mm nominal thickness (library maximum envelope 0.35 mm); spreads load into TPU | `bd_warehouse.fastener.PlainWasher`; [supplier dimensions](https://www.accu.co.uk/metric-flat-washers/415465-HPW-M2-V1-A2). Standard part; delivered price not verified. |

The sole recess is 5.6 mm diameter with the washer underside at z=2.55 mm. This leaves 1.30 mm of TPU above the
washer bearing face and at least 0.5 mm between the screw head and floor. The inserts face downward for assembly
before the sole is installed. Clamp gently; physical pull-through, loosening and creep tests remain necessary.

### Harambot v1.1 thin removable palm pads (2026-10-21)

The 3 mm TPU 95A palm pads use eight additional ruthex RX-M2x4 inserts and eight M2x6 ISO 7046 countersunk
screws (PH0 drive, nominal 3.8 mm head diameter, 1.2 mm head height; length includes the head;
[supplier dimensions](https://www.accu.co.uk/phillips-countersunk-screws/175101-SIK-M2-6-A2-BL)).
Screw CAD is `bd_warehouse.fastener.CounterSunkScrew`, generated by the robot's `sole_hardware.py`; the insert
reuses the maker STEP listed above. Four screws per palm have their faces recessed 1.4 mm from the contact
plane, giving 4 mm engagement in the inserts and 0.6 mm blind-hole tip clearance. The countersinks are cut from
the actual catalogue head model. Supplier and delivered price for these additional screws are not selected.
The rigid palm was reduced by 1 mm to compensate for the thicker pad; the overall hand dimensions stay unchanged.
As with the foot pads, physical pull-through, loosening and TPU creep tests remain necessary.

### Harambot v1.1 DIN 84 shared hardware (2026-10-26)

This supersedes the sole/palm screw choices above for **Harambot v1.1 only**. All non-servo screws, including
the skates, are DIN 84 M2x6/10/12 (M2-0.4). The current robot needs 47 x M2x6, 47 ruthex RX-M2x4 inserts and
18 ISO 7089 M2 washers. A pair of unibody skates (2026-12-04) uses six M2x10 screws,
six ISO 7089 M2 washers and six ISO 4032 M2 nuts. One set per wheel secures
the removable rail. The foot clips and axles are printed. These are parts
from the previous skate BOM.

The catalogue geometry is generated locally by `robots/harambot-v1.1/din84_hardware.py`, using bd_warehouse's
cheese-head builder with DIN 84 M2 dimensions explicitly selected: 3.8 mm head diameter, 1.3 mm head height,
0.5 mm slot, 0.6 mm minimum slot depth. The library's unmodified ISO 1207 row differs.
[Dimensional source](https://www.accu.co.uk/slotted-cheese-head-screws/201953-SFE-M2-6-BR).
Screws are to share the user's other robot's stock; no new supplier, delivered price or order is selected.
The complete installed list, carrier assembly and retention limits are in `robots/harambot-v1.1/docs/fasteners.md`.

**Servo attachments, 2026-10-26:** every servo attachment is now 6 mm, as on XGO-Duck with the same servo:
120 DIN 84 M2x6 in the horns (so 167 x M2x6 in all) and 68 **TP 2x6** thread-forming screws for plastics in the
case corners ([minischrauben.com tphtx-2-26-50](https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50),
€3.45 per 50: 4.5 mm lens head, 1.6 mm high, TX6, A2). The HD-1910 STEP shows its corner holes threadable only in
the case's end walls (1.6 mm, 3.5 mm deep at the front, 4.5 mm at the back); the screws grip those, and the mount
plates are counterbored or thickened to suit (thin horn plates 3.5 mm). Confirm the end-wall depth on a real servo before printing.

## Open items

- Import the files above into each CAD (check 10) and replace the placeholders: cells, Pi Zero 2 W, microphones,
  speaker, BMS, charger; the XL330 also the bus adapter.
- BMS and charger slots, the shell's USB-C opening and the power switch, per "Power system" above, in each design.
- Search for a 6700ZZ (10 x 15 x 4) model; the 16 x 22 x 4 search left GrabCAD and Axis/PARTcommunity unsearched.
- Weigh the bearings and the BMS/charger boards when they arrive (the masses here are estimates).
