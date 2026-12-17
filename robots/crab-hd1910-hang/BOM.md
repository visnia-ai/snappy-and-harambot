# Snappy v1: bill of materials

Everything one robot needs, counted from the CAD (`out/tree.json`, built 2026-12-16; 1180 g in all). Prices include
VAT and are the ones read when each part was chosen (October 2026, shops delivering to Luxembourg); a dash means no
price is recorded. The purchase notes, alternatives and wiring are in [docs/bom.md](docs/bom.md).

## Printed parts

59 parts, 378 g. Masses are CAD estimates with the infill factors the CAD uses.

| Material | Parts | Mass | Used for | Spool |
|---|---:|---:|---|---|
| Bambu PLA Basic, Red | | about 261 g | shell, limb brackets, claws, rear covers | 1 kg, [Bambu Lab EU](https://eu.store.bambulab.com) |
| Bambu PLA Basic, Black | | about 78 g | limb side plates, body plates, visor | 1 kg, [Bambu Lab EU](https://eu.store.bambulab.com) |
| PLA Basic, all | 47 | 362 g | | |
| Bambu TPU 90A, Black | 12 | 15 g | 4 leg toes, 4 grip strips, 2 claw pads, 2 finger caps (printed apart, from the external spool) | 1 kg, €43.99, Bambu Lab EU |

The per-colour figures are from the colour study of 2026-10-21 and sum to less than today's PLA total; the 362 g is
the current build's.

## Servos and bearings

| Part | Qty | Unit price | Source |
|---|---:|---:|---|
| Feetech HD-1910-C001 servo (with its horn, rear disc, 150 mm cable and screws) | 22 | €19.22 | [AliExpress, Shenzhen Feixiang Store](https://www.aliexpress.com/item/1005013204932961.html), variant "HD1910" |
| Ball bearing 6703ZZ, 17 x 23 x 4 mm | 8 | — | — |

## Electronics

| Part | Qty | Unit price | Source |
|---|---:|---:|---|
| Raspberry Pi 3 Model A+, with a 32 GB microSD card | 1 | €26.90 | [BerryBase](https://www.berrybase.de/raspberry-pi-3-modell-a) |
| Adafruit Perma Proto Bonnet Mini (3203) | 1 | €4.50 | BerryBase |
| Waveshare Bus Servo Adapter (A) | 1 | €7.16 | [AliExpress](https://www.aliexpress.com/item/1005012794471621.html) |
| Hiwonder 7.4 V 2200 mAh 10C 2S pack, with charger | 1 | €26.25 | [OpenELAB](https://openelab.io/products/hiwonder-7-4v-2200mah-10c) |
| Hobbywing UBEC 3A, set to 5 V | 1 | €15.69 | [amazon.fr](https://www.amazon.fr/dp/B0C4PF4RPT) |
| Adafruit BNO085 IMU (4754) | 1 | €27.45 | [BerryBase](https://www.berrybase.de/adafruit-9-dof-orientation-imu-fusion-breakout-bno085-bno080) |
| Raspberry Pi Camera Module 3 Wide | 1 | €39.90 | [BerryBase](https://www.berrybase.de/raspberry-pi-camera-module-3-wide-12mp) |
| Waveshare 0.71" DualEye LCD (the two eye screens) | 1 | €9.28 | [AliExpress](https://www.aliexpress.com/item/1005008479724373.html) |
| Adafruit ICS-43434 I2S microphone (6049) | 2 | €13.07 | [amazon.fr](https://www.amazon.fr/dp/B0DYKCZ5J8) |
| MAX98357A I2S amplifier board | 1 | €9.86 for 3 | [amazon.fr](https://www.amazon.fr/dp/B0F21T7Q3P) |
| Speaker, 20 mm, 8 ohm | 1 | €1.70 | [AliExpress](https://www.aliexpress.com/item/1005009203335281.html) |

## Power hub (hand-wired)

| Part | Qty | Unit price | Source |
|---|---:|---:|---|
| Prototype board, 2.0 mm pitch, cut to 28 x 52 mm | 1 | €6.11 (6 x 8 cm) | [AliExpress](https://www.aliexpress.com/item/1005004758099684.html) |
| TE 292253-3 header, AMP CT 2.0 mm, 3-way, right angle | 6 | €8.65 for 5 | [Amazon.de](https://www.amazon.de/dp/B0H8W3QH47) |
| Capacitor 1000 µF 16 V low-ESR, 8 x 16 mm | 1 | €1.38 for 10 | [AliExpress](https://www.aliexpress.com/item/1005003012636265.html) |
| XT30 connector pair with 18 AWG leads | 1 | €0.63 | [AliExpress](https://www.aliexpress.com/item/1005003922672586.html) |
| Silicone wire, 18 AWG (power) and 26 AWG (signal), heat-shrink | — | €2.43 (18 AWG) | [AliExpress](https://www.aliexpress.com/item/1005008472286088.html) |

## Fasteners and small parts

| Part | Qty | Pack price | Source |
|---|---:|---:|---|
| TP 2 x 6 thread-forming screw for plastics, TX6 (servo cases) | 84 | €6.90 for 100 | [minischrauben.com](https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50) |
| DIN 84 M2 x 6 slotted cheese-head screw | 69 | €6.18 for 200 | [minischrauben.com](https://minischrauben.com/zylinderschrauben-mit-schlitz-m-2-x-6-ve-200-84-4-26-200) |
| DIN 84 M2 x 10 slotted cheese-head screw | 60 | €6.26 for 200 | [minischrauben.com](https://minischrauben.com/zylinderschrauben-mit-schlitz-m-2-x-10-ve-200-84-4-210-200) |
| ISO 14580 M2.5 x 6 screw (the Pi) | 4 | — | — |
| ISO 14580 M2.5 x 4 screw (the hub board) | 2 | — | — |
| M2.5 brass hex standoff, 5 + 6 mm, male-female | 2 | — | — |
| ISO 4032 M2.5 nut | 2 | — | — |
| ruthex RX-M2x4 heat-set insert | 4 | — | [3DJake](https://3djake.com/ruthex/m2-m3-m4-m5-threaded-insert-assortment-box) |
| EVA foam, 5 mm, a 57 x 29 mm piece (battery pad) | 1 | — | any craft-foam sheet |
| Cable ties 2.5 mm, double-sided foam tape | about 10, a strip | — | — |
