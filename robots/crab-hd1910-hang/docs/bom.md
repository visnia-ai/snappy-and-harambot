# Crab HD-1910: parts to buy (2026-10-16)

Electronics and bought parts for the 22-servo crab on the Feetech HD-1910-C001, checked against the new servo. Prices
are the ones already checked (parts/PARTS.md, the servo desk study); "check" means not priced yet.

## What the servo changes

The HD-1910 is not a drop-in for the XL330's electronics.

| | XL330 (A4) | HD-1910-C001 | Effect |
|---|---|---|---|
| Bus | Dynamixel Protocol 2.0 | Feetech STS, half duplex TTL 8N1, 1 Mbps default, IDs 0-253 (all ship as ID 1) | **U2D2 out**, Feetech-native adapter in |
| Connector | JST EH, 2.5 mm, pins GND / VDD / DATA | **"AMP2.0-3P", 2.0 mm** (TE AMP CT family), pins 1 SIGNAL / 2 VCC / 3 GND, 2 sockets per case | new cables; Feetech's boards have 5264 (2.5 mm) ports, so a 2.0 mm hub is needed |
| Supply | 3.7-6 V, 6 V UBEC | 4-8.4 V, straight off the 2S pack (as XGO-Duck does) | **6 V UBEC out**; bulk capacitor in; the main switch carries servo current |
| Current | stall 1.74 A at 6 V | rated 0.9 A, stall 2.0 A at 7.4 V | 22 stalls = 44 A: keep firmware torque limits (the pack's protection board trips at an unpublished current; its listed maximum is 20 A) |
| Far side of a joint | 16 x 22 x 4 / 10 x 15 x 4 bearings | Ø16 rear disc (8 x M2 threaded, idler) | yoke joints need no bearing |
| Hanging hip's yaw (one-sided) | - | horn only, the leg's bending through the output | **4 x 17 x 23 x 4** (6703 / 61703, ZZ or 2RS), 2026-10-23 (16 x 22 x 4 from 2026-10-22) |

Sources: Feetech's datasheet A/0 (`robots/crab-bot/vendor/feetech/hd1910/`); LuwuDynamics' XGO-Duck (15 HD-1910s:
`github.com/LuwuDynamics/xgoduck_hardware`, docs/BOM.md, read 2026-10-16); fanhao375/microduck-replica.

## 1. Order now

The electronics are the set both robots share, `parts/ELECTRONICS.md` (wiring, pins, safety and mounting are there);
this list is the crab's quantities.

| # | Part | Qty | Why / check | Price, where |
|---|---|---|---|---|
| 1 | **Feetech HD-1910-C001** | 22 + 2 spare | The servos. **Confirm that each comes with its 150 mm AMP2.0-3P cable and screws** (Feetech's box has a cable and eight screws; ArmDojo says its sets have neither) | €19.22 + €5.61 shipping, AliExpress (Shenzhen Feixiang Store, variant "HD1910", 9,920 in stock, 24 Oct-3 Nov); OpenELAB €31.45 (pre-order) |
| 2 | Feetech AMP2.0-3P servo cable, 150 mm | 24, if not in the box | The daisy chain (4 legs x 3 + 2 arms x 5 = 22) | check (XGO-Duck: Feetech's "Microduck servo kit", Alibaba) |
| 3 | **Waveshare Bus Servo Adapter (A)** | 1 | The bus adapter: on the Pi's serial pins (jumper A); on a PC by USB (jumper B) to set IDs. Its serial circuit runs off its power net, which the hub feeds through the lead's V (schematic read 2026-10-16) | €7.16, AliExpress (FireChip, 13 left) https://www.aliexpress.com/item/1005012794471621.html; Amazon €20.98 https://www.amazon.fr/dp/B0CJ6TP3TP |
| 4 | Adapter-to-hub lead | 1 | Three wires (D, V, G) soldered to the adapter's servo-port pins on its underside and to the hub: no 5264 cable needed (the adapter never takes an HD-1910 plug) | 26 AWG wire |
| 5 | TE AMP CT 2.0 mm headers, 3 pos, right angle (**TE 292253-3**, XGO-Duck's) | 10 | The hub's six chain ports (and spares) | check (DigiKey, Mouser) |
| 6 | 2.0 mm-pitch prototype board, XT30 pigtails, 1000 µF 16 V low-ESR capacitor, 18 AWG silicone wire | 1 each | The passive hub: pack to the six chains. The board is cut from a 6 x 8 cm one to **28 x 52 mm, 14 x 26 pitches, along hole lines** (its edges through hole centres; sold sizes: no 2.0 mm board this small exists, 2026-10-27). The six headers lie flat facing out over the 28 mm edges, three a side, 10 mm apart, their tails in the 4th whole row in from the edge and their middle pins 4, 14 and 24 mm from the back edge (2026-10-27: 26 x 52 with the headers 8.5 mm apart before, off the grid). The XT30 kit's female pigtail also makes the bench-supply lead | listings below |
| 7 | **Hiwonder 7.4 V 2200 mAh 10C 2S kit** (the user, 2026-10-19): two 18650 cells with a protection board (over-charge, over-current, over-discharge at about 5.8 V, short circuit), SM-2P plug, DC 5.5 x 2.5 mm charging socket, 8.4 V 2 A charger | 1 | About 69.5 x 37 x 19 mm, 105 g. The SM-2P plug is rated 3 A (JST SM family), below walking's estimated 4-8 A: re-terminating its lead with an XT30 is open (`parts/ELECTRONICS.md`, Safety) | €26.25, OpenELAB (checked 2026-10-19) https://openelab.io/products/hiwonder-7-4v-2200mah-10c |
| 8 | *Dropped (the user, 2026-10-19):* the 15 A fuse; the pack's protection board covers short circuits | - | | |
| 9 | **Hobbywing UBEC 3A**, jumper on 5 V | 1 | The Pi's supply, from the hub's rails; 5.5-26 V in | €15.69, https://www.amazon.fr/dp/B0C4PF4RPT |
| 10 | **Raspberry Pi 3 Model A+** + 32 GB microSD | 1 | The computer (the user, 2026-10-19); the body is drawn round it | €26.90, BerryBase, **out of stock** (checked 2026-10-19) https://www.berrybase.de/raspberry-pi-3-modell-a; Kubii €28.50, also out of stock; any 32 GB A1 card |
| 11 | **Adafruit Perma Proto Bonnet Mini** (3203) + 2 x M2.5 x 11 standoffs | 1 | The Pi side's wiring board; the IMU and amplifier solder onto it. Zero-sized: only its 2 header-side holes meet the Pi 3 A+'s | €4.50, BerryBase (1 left) https://www.berrybase.de/adafruit-perma-proto-bonnet-mini-kit; standoffs: BerryBase M2.5 brass kit €12.90 |
| 12 | Raspberry Pi Camera Module 3 Wide | 1 | Its own 200 mm cable fits the Pi 3 A+'s camera port: no adapter cable | €39.90, BerryBase (21 in stock) https://www.berrybase.de/raspberry-pi-camera-module-3-wide-12mp |
| 13 | Waveshare 0.71" DualEye LCD | 1 | | €9.28, AliExpress (SpotPear, variant "WS-0.71inch LCD") https://www.aliexpress.com/item/1005008479724373.html |
| 14 | **Adafruit ICS-43434** I2S microphone (6049) | 2 | Left and right, in the face. Fallback: INMP441, same wiring | €13.07 each, https://www.amazon.fr/dp/B0DYKCZ5J8 |
| 15 | MAX98357A amplifier + 20 mm 8 ohm speaker | 1 each | Adafruit's 3006 is out of stock at BerryBase: a pin-compatible 3-pack | amp €9.86 / 3 https://www.amazon.fr/dp/B0F21T7Q3P; speaker €1.70 (listing below) |
| 16 | **Adafruit BNO085 IMU (4754, STEMMA QT)** | 1 | On-chip orientation, I2C; a STEP is in ~/Documents/robotics/monkey | €27.45, BerryBase (40 in stock) https://www.berrybase.de/adafruit-9-dof-orientation-imu-fusion-breakout-bno085-bno080; Amazon €40.86 |
| 17 | 3M Bumpon SJ5302 claw pads, ruthex RX-M2x4 inserts | 2 / 30 | The legs' SJ5303 feet are replaced by printed TPU toes (item 19, 2026-10-17) | check |
| 18 | *Not needed with the Hiwonder pack:* LiPo cell checker (it reads the cells on a balance plug, which that pack's listing does not show) | - | | €7.99, https://www.amazon.fr/dp/B077Z1N9CS |
| 19 | **Bambu TPU 90A** filament, 1 kg | 1 | The four leg toes (about 5 g in all). The P1S prints it from the external spool with the stock 0.4 mm nozzle; the AMS does not take it, and it is not printed together with PLA (Bambu's store page, checked 2026-10-17). TPU 85A, softer, needs a 0.6 mm nozzle | €43.99, Bambu Lab EU store https://eu.store.bambulab.com/products/tpu-85a-tpu-90a |
| 20 | **Bambu PLA Basic** filament, **Red** and **Black**, 1 kg each | 1 + 1 | The print colours (2026-10-21, the user's pick, `analysis/colour_variants.py` variant 4): Red for the shell, the limb brackets, the claws and the rear covers, about 261 g; Black for the limbs' side plates, the body plates and the visor, about 78 g (the model's printed mass, an estimate; supports and purge come on top). The TPU parts (line 19) are black | check |
| 21 | EVA foam sheet, 5 mm, a 57 x 29 mm piece | 1 | The battery's pad (2026-10-23, the user: no strap; its slots had ended up round the pack's front end only): stuck under the top plate, squeezed to 4 mm on the pack, which its printed stops hold front, back and at the sides | check (any craft-foam sheet; self-adhesive saves the glue) |
| 22 | M2.5 x 5 + 6 mm brass hex standoffs (male-female), M2.5 nuts, M2.5 x 4 screws | 2 / 2 / 2 | The hub board on two standoffs (2026-10-23: printed bosses before, the bottom plate's only features on its top face): each stud through the bottom plate with a nut under it, the board screwed on (holes drilled 2.7 mm, or 3.0, in the perfboard, each on a grid hole 14 mm from the back edge and 12 mm each side of the middle, i.e. 14 mm in from each 28 mm side edge). The standoff's female thread is 3 mm deep on Wuerth's 971050154 of this size: measure the kit's, and use screws that stop short of its bottom | the user's GeeekPi M2.5 kit (https://www.amazon.fr/dp/B07PHBTTGV, 16 of this standoff, 50 nuts; its screws' length is not listed) |
| 23 | Cable ties, 2.5 mm, and double-sided foam tape | about 10 / a strip | The XT30 pair to the bottom plate, the UBEC on the top plate | check |

## What replaces XGO-Duck's driver board

XGO's board ($20, made for an Arduino UNO Q) puts five functions on one PCB.

| Its function | Standard part here |
|---|---|
| UART to the one-wire half-duplex servo bus (2 x 74LVC1G125/126) | **Waveshare Bus Servo Adapter (A)** (item 3), 42 x 33 mm, on the Pi's UART; the same two buffers, powered from the hub through its lead's V |
| Three 2.0 mm servo ports at pack voltage | **Passive hub** (items 4-6): six TE 292253-3 on a 2.0 mm-pitch prototype board, XT30 in, 1000 µF across |
| QMI8658A IMU | **Adafruit BNO085** (item 16), I2C |
| 5 V and 3.3 V regulators | **Hobbywing UBEC 3A** (item 9), 5 V to the Pi's pins 4 and 6; 3.3 V from the Pi |
| Battery connector, DC charge jack, power switch | **Hiwonder pack** (item 7): its own protection board and DC charging socket, charged off the robot; unplugging it is the off switch; a software cut-off at 6.6 V before the pack's own at 5.8 V |

Not usable here: Waveshare's Serial Bus Servo Driver HAT (A) (9-25 V input: the 2S pack gives 6-8.4 V). XGO's own
board could be hand-wired to the Pi's UART and I2C, but it has three servo ports for our six chains, and its early
batches swap GND and SIGNAL on the servo ports.

## 2. Screws (counted from the design, 2026-10-26)

Three types, all from one shop (the user, 2026-10-26): **TP 2 x 6** thread-forming screws for plastics in every servo
case's corner holes, and **DIN 84** slotted cheese heads, **M2 x 6** and **M2 x 10**, into the horns', rear discs' and
printed threads. Every screw the design places, from its parts list (both sides); the fastener check holds each to its
grip and its thread: 2.4-2.95 mm into a horn's or rear disc's tapped M2 holes (Feetech's "8-M2.0", 2.8 mm deep), at
least 2.95-3 mm into a case's corner hole (the CAD assumes those 6 mm deep, `CASE_HOLE_DEPTH`: Feetech gives no depth).

| Into | Screw | Qty | Where (what it passes through) |
|---|---|---|---|
| Servo case, a corner hole (dia 1.6 in the plastic case, no thread in Feetech's drawing) | TP 2 x 6 | 84 | the front plates of the thighs and forearms (heads sunk 0.9 mm in a slot per pair), the palm, the bottom and top plates (the arms' yaw servos), the shoulder's two plates; the rear covers' bosses (thighs, forearms, palms: heads down a counterbore in the boss, 2 mm off the case) and the coxas (2 each, heads sunk 5.2 mm): 3-4.9 mm into the hole |
| Servo horn, its 8 tapped M2 holes on dia 12 (4 used) | DIN 84 M2 x 6 | 56 | the coxas' and calves' horn arms, the upper arm's elbow arm, the palm's and finger's (their heads sunk 1.8 mm) |
| | DIN 84 M2 x 10 | 32 | the hips' yaw horns (through the bottom plate and its boss, heads sunk 0.9), the upper arms' roll horns, the shoulders' yaw horns (through the hub, heads sunk 3 mm) |
| Servo rear disc, its tapped M2 holes (2 used) | DIN 84 M2 x 10 | 28 | every yoke's rear arm and its 6 mm ring, the heads sunk 1.8 mm into the arm (as the palm's horn screws: 1.2 mm of arm under the head) |
| Printed tapped hole | DIN 84 M2 x 6 | 9 | the camera board (4), the face bracket from under the bottom plate (2), the bus adapter (3) |
| Heat-set insert (ruthex RX-M2x4) | DIN 84 M2 x 6 | 4 | the shell to the top plate |
| Printed tapped hole | M2.5 x 6 | 4 | the Pi (from the Pi's kit) |
| Standoff (item 22) | M2.5 x 4 | 2 | the hub board (from the GeeekPi kit) |
| **All** | | **219** | TP 2 x 6: 84; DIN 84 M2 x 6: 69, M2 x 10: 60; M2.5: 6 (kits) |

What changed for it (2026-10-26; three M2 lengths and one head before, x6 117, x10 32, x12 64, all ISO 14580; that set
still builds with `CRAB_SCREWS=old`):
- the rear covers' 12 mm screws became TP 2 x 6: their heads go down a 4.9 mm counterbore in the 6.6 mm boss to 2 mm
  off the case (`REAR_GRIP`), and the thigh's and forearm's jumper, which runs under the upper bosses, dips to z 2.7
  instead of 3.5 (`JUMPER_Z`: at 3.5 the counterbore left 0.15 mm over its groove);
- the coxa's two 12 mm screws became TP 2 x 6, their heads sunk 5.2 mm (`TRAY_SINK`), the coxa's block over the case
  1 mm longer round them (`HUB_END`: 0.45 mm of wall at its end before);
- the rear-disc screws went from x12 to x10, their heads sunk 1.8 mm into the yoke's rear arm (`DISC_SINK`); the rings
  stay printed apart (flat, no support);
- every case seat is 4.9 mm across for the TP's 4.5 mm head (`hw.CB_EXTRA`: 0.4 mm of play; the cheese heads keep 0.6,
  4.4 mm).
Checked 2026-10-26 with every check (the rounded build) and the leg-assembly driver sweep: every leg screw reachable on
the bench, as before. DIN 912 (ISO 4762) machine screws pass too (`CRAB_MACHINE=iso4762`, their knurled 3.98 mm heads
with 0.4 mm of play); not the ones bought.

The TP screw is minischrauben.com's "Schrauben für Kunststoffe" tphtx-2 (thread-forming, for thermoplastics, A2, TX6):
thread 2.0, head 4.5 x 1.6, from its product page and its drawing (Amazon.de B0HBQGPRYS, "Rundkopfschrauben für
Thermoplaste TX"). It is in the checks' library catalogue (`checks/fasteners.py`, `CATALOGUE`), so the fastener check
treats it as a library screw; its pitch is not published (0.9 there, EJOT PT K20's, an estimate; nothing in the CAD
depends on it): count its turns on one when they arrive. The case's 1.6 mm hole is 0.8 x its diameter, the usual pilot
for a screw formed into plastic. Why a thread-forming screw in the case holes: Feetech's drawing calls them dia 1.6,
where it calls the horn's tapped holes "8-M2.0" (plain is my reading, not Feetech's word), and XGO-Duck and Harambot put
thread-forming screws there; a machine screw would have to cut its own thread in them.

Supplied with each servo: its M2.5 x 6 horn screw (Feetech's "rocker screw", used: it holds the horn on its spline,
22, not counted above) and 8 small self-tapping screws (their size not given by Feetech; not used, spares).

**Buy** at [minischrauben.com](https://minischrauben.com) (checked 2026-10-26, all "sofort verfügbar", 1-3 working days;
to Luxembourg EUR 9.90 under EUR 80 of goods, plus EUR 4 under EUR 25; 6-8 days abroad by their terms):

| Screw | Pack | Need | Price |
|---|---|---|---|
| [TP 2 x 6, TX6, A2 (tphtx-2)](https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50) | 2 x 50 | 84 | EUR 6.90 |
| [DIN 84 M2 x 6, A4](https://minischrauben.com/zylinderschrauben-mit-schlitz-m-2-x-6-ve-200-84-4-26-200) | 200 | 69 | EUR 6.18 |
| [DIN 84 M2 x 10, A4](https://minischrauben.com/zylinderschrauben-mit-schlitz-m-2-x-10-ve-200-84-4-210-200) | 200 | 60 | EUR 6.26 |

EUR 19.34, EUR 33.24 delivered on its own; the user orders it with Harambot's screws (2026-10-26: DIN 84 M2 x 6 for
both, 2 x 200). The shell's 4 Ruthex RX-M2x4 inserts come from [ruthex.de](https://www.ruthex.de/products/ruthex-gewindeeinsatz-m2-70-stuck-rx-m2x4-messing-gewindebuchsen)
(70 for EUR 8.99, EUR 9.90 to the EU); minischrauben.com has no Ruthex.

Looked at and not taken (2026-10-26): DIN 7981 / ISO 7049 ST 2.2 x 6.5 tapping screws (fully standard, but not the M2 x
6 form: 2.2 mm thread, 4.2 x 1.8 head, a 2 mm point; 2construct's were out of stock); Amazon.de's "M2 x 6 self-tapping"
listings (no head height given, pointed wood-screw tips, or countersunk heads; XiGood's toleranced pan head ships from
abroad); XGO-Duck's KB screw (countersunk, no reliable sizes, a Taiwanese wholesaler). The DIN 84 shops of the earlier
set (2construct.de, conrad.com, Montage fix, befestigungsfuchs.de) still carry the M2 x 6 and x 10.

## 3. Wait

- **Crimp housings and contacts for custom-length cables (AMP CT 2.0 mm):** the in-limb jumpers are about 30-60 mm, against the stock 150 mm. Confirm the plug family on a delivered cable first. The likely mating housing is TE 179228-3, unverified.
- **Bearings:** none needed at yoke joints. **Buy 8 x 6703 (17 x 23 x 4, ZZ or 2RS), a pack of 10 with 2 spares**: the four hanging hips' yaws and, since 2026-10-23, the arms' yaw and roll (2 a side; the user: stocked in the EU; Amazon.de, checked 2026-10-23: RowGlow 6703-2RS, 10 for EUR 9.82, carbon steel, rubber seals, https://www.amazon.de/dp/B0GL7M4SXW; XiKe 6703ZZ, 2 for EUR 7.85, chrome steel, metal shields, https://www.amazon.de/dp/B09SDBPBTB; both dispatched by Amazon). It replaced the 16 x 22 x 4 of 2026-10-22 (as Harambot and XGO-Duck on the same servo), sold cheap only from China (AliExpress NBZH, 10 for EUR 7.53) and at EUR 27 each from the one EU stockist found (123roulement, EZO ET2216). A bore under 16 mm does not fit: the boss carries the horn's 4 screws, whose holes reach 7.1 mm out. In each hip: the outer ring pressed into the coxa's seat, the inner ring slid (a snug fit) on the bottom plate's boss over the yaw horn, clamped by the horn's screws. At each arm's yaw: the outer ring pressed into the bottom plate's seat round the yaw horn, the inner ring slid on the shoulder bracket's boss under the horn; at its roll: the outer ring pressed into the bracket's seat on the roll servo's horn face, the inner ring pressed on the upper arm's boss on the roll horn. (2026-10-23, the user: the hip bosses and the arms' yaw seats are part of the bottom plate, which prints upside down; print `analysis/fit_coupon.py`'s test piece first to check both fits.)
- **Main power switch:** it must carry the servo current (15-25 A peaks). Unplugging the pack does for prototype 1.

## Listings (looked up 2026-10-16)

Prices incl. VAT as shown that day (AliExpress's French storefront). The pages marked with a stock figure were opened and
their variant checked; the others are from search results, so check the variant and shipping before ordering. AliExpress
shows the price of the selected variant: the HD-1910 listings open on Feetech's FE-URT-2 at €7-15, not the servo.

| Item | AliExpress | Price seen | Notes / authorized source |
|---|---|---|---|
| TE 292253-3 header | **Amazon.de**, 5 per pack, genuine TE (listed under TE's own name, "CT CONN MT HDR ASSY H 3P NAT"): https://www.amazon.de/dp/B0H8W3QH47, €8.65 a pack, sold and shipped by V&U Electronic Components LTD, €2.99 to Luxembourg, 26-28 Oct (checked 2026-10-18); two packs for the six ports and spares. Not the JST-XH 2.54 mm kits the same search shows (another pitch: they do not mate with the servos' 2.0 mm plugs) | — | DigiKey: own stock 0 (1,000 overdue), marketplace 222,562 from a third party (WEC), €0.33 (checked 2026-10-18); Mouser: long lead time (the user, 2026-10-18) |
| 5264 3-pin lead (only if the adapter's lead is to plug in) | https://www.aliexpress.com/item/1005010075380589.html | €14.54 + €20.54 shipping | 20 x 90 cm; Waveshare's Amazon packs are out of stock |
| Prototype board, 2.0 mm pitch | https://www.aliexpress.com/item/1005004758099684.html | €6.11 | variant "6X8CM 2.0MM". On Amazon.de: https://www.amazon.de/dp/B0GHMSZ3Z1 (variant "pitch 2.0mm"), 3 boards 6 x 8 cm, FR4, double-sided, 1.6 mm, 1.0 mm holes, €7.85 + €11.40 to Luxembourg, 6-23 Nov, sold by Augsburger6 (checked 2026-10-27; every 2.0 mm board on Amazon.de is theirs, the smallest 6 x 8 cm). Cut to 28 x 52 mm (item 6) |
| XT30 male-female, 18 AWG silicone | https://www.aliexpress.com/item/1005003922672586.html | €0.63 | an extension lead to cut; or 2 pairs of 16 AWG pigtails: https://www.amazon.fr/dp/B07CZDQT4T (€8.04, 2 left) |
| 1000 µF 16 V low-ESR capacitor | https://www.aliexpress.com/item/1005003012636265.html | €1.38 / 10 | 8 x 16 mm |
| 18 AWG silicone wire, red and black | https://www.aliexpress.com/item/1005008472286088.html | €2.43 | pick 18 AWG |
| **Hobbywing UBEC 3A (2-6S)** | budget copy: https://www.aliexpress.com/item/1005006044090399.html (€1.63, unverified) | €15.69 on amazon.fr | https://www.amazon.fr/dp/B0C4PF4RPT: input 5.5-26 V, 5 V or 6 V at 3 A by jumper, 43 x 17 x 7 mm, 11 g. **Set the jumper to 5 V before connecting the Pi** |
| Waveshare 0.71" DualEye LCD | https://www.aliexpress.com/item/1005008479724373.html | €9.28 | also https://www.aliexpress.com/item/1005007461502607.html; Waveshare: https://www.waveshare.com/0.71inch-dualeye-lcd-module.htm |
| MAX98357 amplifier | https://www.aliexpress.com/item/1005012452360614.html | €1.04 | copy of Adafruit's 3006; genuine: https://www.adafruit.com/product/3006 |
| Speaker, 20 mm 8 ohm | https://www.aliexpress.com/item/1005009203335281.html | €1.70 each | stand-in for PUI AS02008MR-HT-WP (not found on DigiKey by that number); check its depth against the PUI's 3.9 mm |
| BNO085 IMU | https://www.aliexpress.com/item/1005006887153762.html | €21.22 | GY-BNO080/085, not Adafruit's outline; genuine 4754: BerryBase €27.45 (above) |
| 3M Bumpon SJ5302 claw pads | none (3M not sold there) | — | DigiKey (search SJ-5302); the legs' SJ5303 feet are now TPU toes |
| ruthex RX-M2x4 inserts | none (ruthex not sold there) | — | 3DJake box (70 x M2x4): https://3djake.com/ruthex/m2-m3-m4-m5-threaded-insert-assortment-box; generic M2 kit: https://www.aliexpress.com/item/1005005467831636.html (other dimensions: the CAD's holes are for ruthex) |
| Adafruit Perma Proto Bonnet Mini | 10 bare boards: https://www.aliexpress.com/item/1005009412181384.html | €8.09 / 10 | no header: add a 2 x 20 female socket. Kit with socket: The Pi Hut https://thepihut.com/collections/adafruit/products/adafruit-perma-proto-bonnet-mini-kit (£4.40), buyzero.de, Melopero |
| INMP441 microphone (fallback for item 14) | https://www.aliexpress.com/item/1005009800788573.html | €1.14 each | MH-ET LIVE; avoid the "MS3625, INMP441-compatible" listings (another chip) |
| HD-1910-C001 servo | https://www.aliexpress.com/item/1005013204932961.html | €19.22 + €5.61 | Shenzhen Feixiang Store, variant "HD1910" (not "FE-URT2-C001"), 9,920 in stock; its photo shows a cable and screws in the box: confirm with the seller. Harambot's listing (1005013339365496) is €27.85 for the servo, 1 left |
| Servo cables, custom lengths | none | — | no AMP 2.0 mm HD-1910 cables listed on AliExpress or Amazon: use the ones in the servos' boxes; crimp housings later (section 3) |
