# One electronics set for crab-hd1910-hang (Snappy v1) and harambot-v1.1 (2026-10-16)

Both robots run 20-22 Feetech HD-1910-C001 servos from a 2S pack and a Raspberry Pi Zero 2 WH, so they share one
electronics set: the same parts, the same hub, the same Pi pins. What differs is how many servos hang on each chain,
a few form factors (eyes, speaker), and where the parts sit (all in one body on the crab; head and torso on Harambot).
The crab's purchase list is `robots/crab-hd1910-hang/docs/bom.md`; its bench model of this wiring is
`robots/crab-hd1910-hang/cad/wiring_bench.py`. Harambot v1.1's `robots/harambot-v1.1/electronics.json` places this set in its head and torso; it predates this
sheet: see "Changes for Harambot".

## Safety: no protection board

The AMZZN pack states no protection board. Its three hazards are covered in three places:

| Hazard | Covered by |
|---|---|
| Over-charge | the pack's own USB charging lead, on its balance plug, with the robot unplugged. It stops when full (the listing); whether it stops each cell is not stated: check both cells read 4.20 V or less after the first charges (the cell checker, item 19) |
| Deep discharge | software: every servo reports the pack voltage; at 6.6 V (3.3 V per cell) the Pi parks the robot and shuts down. It only works while the Pi runs, so unplug the XT30 after use |
| Short circuit | a 15 A mini blade fuse at the hub's battery input (B+ to F); everything after F is protected, the short battery lead before it is not |

The XT30 is the off switch on both robots for prototype 1. A switch on the shell comes later and must be rated 15 A DC
or more (it carries the servo current).

## The set

Listings checked on 2026-10-16 (prices incl. VAT, stock as shown that day). AliExpress shows the selected variant's
price: both HD-1910 listings open on Feetech's FE-URT-2 adapter (€7-15), not the servo.

| # | Part | Crab | Mico (Harambot) | Where to buy (checked 2026-10-16) |
|---|---|---|---|---|
| 1 | AMZZN 7.4 V 3000 mAh 15C 2S Li-ion, XT30, XH balance plug, USB charging lead included; 70 x 37 x 19 mm, 97 g | 1 | 1 | Amazon €21.99 https://www.amazon.fr/dp/B0DG5HQ1S9; 2-pack €35.99 https://www.amazon.fr/dp/B0DG5FV4X5 |
| 2 | Inline mini blade fuse holder, 16 AWG, with 15 A fuses (+ spare 15 A and 20 A blades) | 1 | 1 | Amazon €6.64 (JatilEr 2-pack) https://www.amazon.fr/dp/B0C4SW2G9R |
| 3 | XT30 pigtails, 2 pairs, 16 AWG: the hub's input, and a female lead for bench power | 1 kit | 1 kit | Amazon €8.04 (2 left) https://www.amazon.fr/dp/B07CZDQT4T |
| 4 | Hub: 2.0 mm-pitch prototype board (6 x 8 cm), **6** TE 292253-3 sockets (AMP CT 2.0 mm, right angle), 1000 µF 16 V low-ESR capacitor, 18 AWG silicone wire | 1 | 1 | board €6.11 https://www.aliexpress.com/item/1005004758099684.html; sockets: Amazon.de, genuine TE, 5 for €8.65, €2.99 to Luxembourg, 26-28 Oct (checked 2026-10-18) https://www.amazon.de/dp/B0H8W3QH47 (two packs), or €0.33 each from DigiKey's marketplace https://www.digikey.fr/fr/products/detail/te-connectivity-amp-connectors/292253-3/1855245 (DigiKey's own stock 0 on 2026-10-18); capacitors €1.38 / 10 https://www.aliexpress.com/item/1005003012636265.html |
| 5 | Feetech HD-1910-C001 | 22 + 2 | 20 + 2 | AliExpress €19.22 + €5.61 shipping, variant "HD1910", 9,920 in stock (Shenzhen Feixiang Store) https://www.aliexpress.com/item/1005013204932961.html; OpenELAB €31.45 (pre-order) |
| 6 | Feetech AMP2.0-3P servo cable, 150 mm | in the box | in the box | none sold separately on AliExpress or Amazon: the listing's photo shows a cable and screws per servo, confirm with the seller |
| 7 | Waveshare Bus Servo Adapter (A): jumper on A (serial) in the robot, on B (USB) on the bench for setting IDs; its lead's three wires soldered to its servo-port pins (no 5264 cable needed) | 1 | 1 | AliExpress €7.16, 13 left (FireChip) https://www.aliexpress.com/item/1005012794471621.html; Amazon €20.98 https://www.amazon.fr/dp/B0CJ6TP3TP |
| 8 | Hobbywing UBEC 3A, **jumper on 5 V** | 1 | 1 | Amazon €15.69 https://www.amazon.fr/dp/B0C4PF4RPT |
| 9 | Raspberry Pi Zero 2 WH + 32 GB microSD (A1) | 1 | 1 | BerryBase €20.90, 100+ in stock https://www.berrybase.de/raspberry-pi-zero-2-wh |
| 10 | Adafruit Perma Proto Bonnet Mini (3203) with its 2 x 20 socket; M2.5 standoffs | 1 | 1 | BerryBase €4.50, 1 left https://www.berrybase.de/adafruit-perma-proto-bonnet-mini-kit (also The Pi Hut £4.40); standoffs: BerryBase M2.5 brass kit €12.90 https://www.berrybase.de/120-teiliges-messing-abstandshalter-sortiment-in-kunststoffbox-groesse-m2-5 |
| 11 | Adafruit BNO085 IMU (4754, STEMMA QT) | 1, on the bonnet | 1, in the chest | BerryBase €27.45, 40 in stock https://www.berrybase.de/adafruit-9-dof-orientation-imu-fusion-breakout-bno085-bno080 (Amazon €40.86) |
| 12 | STEMMA QT cable, 300 mm (Adafruit 5384) | - | 1 (chest to head) | Amazon €3.10 https://www.amazon.fr/dp/B0F4N1QL1S |
| 13 | MAX98357A I2S amplifier (pin-compatible with Adafruit 3006; Adafruit's is out of stock at BerryBase) | 1, on the bonnet | 1 | Amazon 3-pack €9.86 https://www.amazon.fr/dp/B0F21T7Q3P |
| 14 | Adafruit ICS-43434 I2S microphone (6049) | 2 (left, right) | 1 | Amazon €13.07, in stock https://www.amazon.fr/dp/B0DYKCZ5J8 (BerryBase: not deliverable). Fallback: INMP441, same wiring |
| 15 | Speaker, 8 ohm | 20 mm round, in the dome: €1.70 https://www.aliexpress.com/item/1005009203335281.html | Adafruit mini oval 1 W (3923): Amazon €3.95, 2 left https://www.amazon.fr/dp/B07KKP4YP7 | |
| 16 | Eye screens on SPI0 | Waveshare 0.71" DualEye (11 wires): AliExpress €9.28 (SpotPear) https://www.aliexpress.com/item/1005008479724373.html | 2 x GC9A01 1.28" round (9 wires): Amazon €8.49 each https://www.amazon.fr/dp/B0HFZSJSVF | |
| 17 | Raspberry Pi Camera Module 3 Wide (IMX708, 120 deg) + Pi Zero camera cable (15 to 22 pin) | 1 | 1 | BerryBase €39.90, 21 in stock https://www.berrybase.de/raspberry-pi-camera-module-3-wide-12mp; cable 2-pack €8.99 https://www.amazon.fr/dp/B0DQ9KYNB3. Harambot's SainSmart IMX708 (€35.99) needs a manual dtoverlay and is not the maker's outline |
| 18 | VL53L5CX 8x8 ToF on I2C | - | 1 (optional) | Amazon €19.99, 14 left https://www.amazon.fr/dp/B0GFCNC43Z |
| 19 | LiPo cell checker with low-voltage alarm (1-8S) | 1 | 1 | Amazon €7.99 https://www.amazon.fr/dp/B077Z1N9CS |

## Wiring (the same on both)

Power and bus:
- **Battery to hub:** XT30 to pad B+, through the 15 A fuse to pad F, which feeds the + rail; the battery's black wire
  to the - rail. The + rail runs the board's length.
- **Hub to servos:** the rails and the data line feed the six sockets (pin 1 data, 2 +, 3 -), with the 1000 µF across
  the rails.
- **Hub to the 5 V regulator:** + and - from the rails. Its output goes to the Pi's pin 4 (5 V) and pin 6 (GND).
- **Hub to the bus adapter:** three wires soldered to the adapter's servo-port pins (D, V, G) go to the data line,
  the + rail and the - rail. V only powers the
  adapter's own serial circuit (Waveshare's schematic: the circuit runs off the adapter's power net or USB, and the
  serial header has no supply pin). The battery is never wired to the adapter, so no servo current passes through it
  (its power net is marked MAX 6 A). Leave its DC jack and screw terminal empty; they are live, so tape the terminal.
- **Bus adapter to the Pi:** TX to pin 8, RX to pin 10, GND to pin 14 (Waveshare wires RX to RX, TX to TX).

Pi side: the bonnet carries six lines, each fed by one jumper:
- 5 V from pin 2, 3.3 V from pin 17, GND from pin 25;
- BCLK from pin 12, LRCLK from pin 35, mic data from pin 38.

| Device | Its pins to |
|---|---|
| IMU | SDA pin 3, SCL pin 5, VIN 3.3 V, GND |
| Each microphone | BCLK, LRCLK (WS), mic data (SD/DOUT), 3.3 V, GND; L/R (SEL) strapped on the board: the left one to GND, the right one to 3.3 V |
| Amplifier | BCLK, LRC to LRCLK, DIN to pin 40, VIN to 5 V, GND; GAIN and SD left open |
| Eyes | VCC 3.3 V (pin 17), GND pin 20, DIN 19, CLK 23, CS1 24, CS2 26, DC 29, RST 31, BL 33. The DualEye has a second reset and backlight: RST2 32, BL2 36. Two GC9A01 share every pin but CS |
| Camera | CSI ribbon |
| ToF (Harambot) | shares the IMU's I2C pins 3 and 5, 3.3 V, GND |

## Bench power instead of the battery

To run either robot from a lab supply, swap only the battery:

- **Connection:** unplug the battery. Plug the female XT30 lead (from the XT30 kit, item 3) into the hub's XT30, and
  its bare ends into the supply: red to +, black to -. Check the polarity with a multimeter before you plug it in.
- **What stays the same:** everything after the XT30. That includes the 15 A fuse, the rails, the regulator (still
  powering the Pi), and the adapter's lead (still powering the adapter).
- **Voltage:** set 7.4-8.0 V, never above 8.4 V (the servos' limit). Keep it above the software cut-off's 6.6 V, or
  turn the cut-off off on the bench.
- **Current limit** (estimates):
  - about 2 A for the first power-up, with servos idle;
  - 5 A for slow moves;
  - more for walking. A supply that hits its limit drops its voltage, and below about 5.5 V the regulator lets the
    Pi reset.
- **One source at a time:** never connect the battery and the supply together.
- **The Pi on USB:** for software work without servos, the Pi can run from its micro-USB power port. Unplug the
  regulator's lead from pins 4 and 6 first: two 5 V sources on the Pi's 5 V pins fight each other.
- **Charging** is unchanged and happens off the robot.

## Where the robots differ

- **Hub: no difference.** Both have six chains, so both hubs have six sockets. The crab's chains are 3, 3, 3, 3
  (legs) and 5, 5 (arms) = 22 servos. Harambot's are 5, 5 (legs), 3, 3 (arms), 3 (neck) and 1 (tail) = 20.
- **Where the parts sit:**
  - The crab is one body. Every part is within roughly 10 cm of the Pi (estimate), and only the servo chains cross a
    joint.
  - Harambot's Pi is in the head, with the camera, eyes, microphone and ToF. Its battery, hub, adapter, regulator,
    IMU (chest), amplifier and speaker are in the torso.
  - That puts a neck bundle of about 30 cm (estimate) through three neck joints:
    - serial (3 wires), the Pi's 5 V (2), the IMU's I2C (4), the amplifier's I2S and power (5): 14 wires;
    - plus the neck servo chain (3).
- **Form factors:** eyes, speaker, number of microphones, and Harambot's optional ToF.
- **Battery bay:** the AMZZN is 70 x 37 x 19 mm, against Harambot's planned 67 x 37 x 18 LiPo.

## Holding the parts

Neither robot has mounts designed yet. The plan for both:

| Part | Held by |
|---|---|
| Pi + bonnet | 4 x M2.5 x 11 standoffs between them; 4 screws into the robot's printed tray (inserts) |
| Small boards that live next to the Pi | soldered onto the bonnet's prototyping area by their own header pins, a dab of hot glue under; no wires. The amplifier (19.4 x 17.8 mm) fits; the IMU (25.6 x 22.7 mm) is about as deep as the free area below the GPIO pads (to check on the board) |
| Camera, bus adapter, hub perfboard | their mounting holes: M2 screws into inserts or printed bosses |
| Regulator, fuse holder (no holes) | a cable tie through two slots in the print |
| Microphones, eyes | in the shell behind their openings (microphones with a foam gasket), screwed or glued |
| Battery | a printed bay and a hook-and-loop strap |
| Wires | one plug per device on the bonnet (a 2.54 mm header with a Dupont or JST-XH housing), so each device unplugs as one harness; a tie point near every connector |

## Changes for Harambot

These are against its `electronics.json` as of 2026-10-16. That folder belongs to another session, so this sheet does
not edit it.

1. **Battery and protection:**
   - Battery: the AMZZN instead of the YUNIQUE LiPo.
   - Protection: the 15 A fuse and the software cut-off, instead of the JZK protection board. That board's 8 A (10 A
     peak) limit trips on servo peaks.
   - Charging: the pack's own USB balance lead, instead of the Adeept USB-C module. That module charges through the
     main leads, which is only safe behind a protection board.
2. **Servo power to the hub, not the adapter:** the battery to the hub's B+/F, and the adapter's lead D/V/G to the
   hub.
3. **2.0 mm hub and cables:** TE 292253-3 sockets and AMP2.0-3P cables, because the HD-1910's sockets are 2.0 mm.
   The 5264 headers and 5264 cables in its list don't fit them.
4. **Regulator:** the Hobbywing UBEC instead of the 6-24 V USB step-down. The UBEC keeps working down to 5.5 V and has
   no 1.5 A input fuse.
5. **Off switch:** the XT30 for prototype 1. The planned 10 A switch is below the 15 A fuse.
6. **Shorter neck bundle (optional, the owner's call):**
   - Put the amplifier and speaker in the head: 5 fewer wires.
   - Put the regulator in the head, fed by two pack wires: no 5 V drop over 30 cm.
   - Plug the adapter into the last neck servo's spare socket in the head: the bus already passes through the neck,
     so the serial lead goes (3 fewer wires).
   - With all three, the neck carries the IMU's 4 wires, 2 pack wires and the neck servo chain.
7. **Two listing errors in its parts list:**
   - Its servo link (AliExpress 1005013339365496, €14.54) shows the price of the listing's FE-URT-2 option. The servo
     option there is €27.85, with 1 left. Item 5 above is €19.22, with 9,920 in stock.
   - Its camera (SainSmart IMX708) needs a manual dtoverlay and is not the maker's outline. Item 17 is Raspberry Pi's
     own Camera Module 3 Wide.
