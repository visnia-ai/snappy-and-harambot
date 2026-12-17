# Harambot v1.1: bill of materials

Everything one robot needs, counted from the CAD (build of 2026-12-16; 1211.5 g in the model, 1.200 kg weighed).
The optional skates are not included ([docs/rollerblades.md](docs/rollerblades.md)). Prices include VAT and are the
ones read in October 2026 for the parts Harambot shares with Snappy v1 (shops delivering to Luxembourg); a dash means
no price is recorded. Fastener positions and the assembly order are in [docs/fasteners.md](docs/fasteners.md), the
wiring in [docs/hub_wiring.md](docs/hub_wiring.md).

## Printed parts

48 parts, 515 g. Masses are CAD estimates (thin walls at 85 % and blocks at 45 % of solid PLA).

| Material | Parts | Mass | Used for |
|---|---:|---:|---|
| Bambu PLA Basic, Yellow | 14 | 285 g | torso and head shells, ears, limb shells |
| Bambu PLA Basic, Black | 24 | 191 g | body frame, brackets, backpack, feet, eye bodies, nose |
| Bambu PLA Basic, White | 4 | 4 g | eye whites and catch-lights |
| Bambu PLA Basic, cream | 2 | 1 g | belly and ear inlays |
| PLA Basic, all | 44 | 482 g | |
| Bambu TPU 95A HF, Black | 4 | 34 g | 2 foot soles, 2 palm pads (printed apart, solid, from the external spool) |

## Servos and bearings

| Part | Qty | Unit price | Source |
|---|---:|---:|---|
| Feetech HD-1910-C001 servo (with its horns, 150 mm cable and screws) | 19 | €19.22 | [AliExpress, Shenzhen Feixiang Store](https://www.aliexpress.com/item/1005013204932961.html), variant "HD1910" |
| Ball bearing 6703, 17 x 23 x 4 mm | 10 | — | [XiKe 6703ZZ, 10 pieces](https://www.amazon.de/dp/B09SD8TKM4) |

## Electronics

| Part | Qty | Unit price | Source |
|---|---:|---:|---|
| Raspberry Pi 3 Model A+, with a microSD card | 1 | €26.90 | [BerryBase](https://www.berrybase.de/raspberry-pi-3-modell-a) |
| Adafruit Perma Proto Bonnet Mini (3203) | 1 | €4.50 | BerryBase |
| Waveshare Bus Servo Adapter (A) | 1 | €7.16 | [AliExpress](https://www.aliexpress.com/item/1005012794471621.html) |
| Hiwonder 7.4 V 2200 mAh 10C 2S pack, with charger | 1 | €26.25 | [OpenELAB](https://openelab.io/products/hiwonder-7-4v-2200mah-10c) |
| Hobbywing UBEC 3A, set to 5 V (on the power board) | 1 | €15.69 | [amazon.fr](https://www.amazon.fr/dp/B0C4PF4RPT) |
| Adafruit BNO085 IMU (4754) | 1 | €27.45 | [BerryBase](https://www.berrybase.de/adafruit-9-dof-orientation-imu-fusion-breakout-bno085-bno080) |
| Raspberry Pi Camera Module 3 Wide (the robot built so far carries a Camera Module v1) | 1 | €39.90 | [BerryBase](https://www.berrybase.de/raspberry-pi-camera-module-3-wide-12mp) |
| CSI ribbon, 15-way, 1 mm pitch, 30 mm, contacts on the same side | 1 | — | — |
| Adafruit ICS-43434 I2S microphone (6049) | 1 | €13.07 | [amazon.fr](https://www.amazon.fr/dp/B0DYKCZ5J8) |

## Power board (hand-wired, in the backpack)

| Part | Qty | Unit price | Source |
|---|---:|---:|---|
| Prototype board, 2.0 mm pitch, cut to 52 x 32 mm | 1 | €6.11 (6 x 8 cm) | [AliExpress](https://www.aliexpress.com/item/1005004758099684.html) |
| TE 292253-3 header, AMP CT 2.0 mm, 3-way, right angle | 5 | €8.65 for 5 | [Amazon.de](https://www.amazon.de/dp/B0H8W3QH47) |
| Capacitor 1000 µF 16 V low-ESR, 8 x 16 mm | 1 | €1.38 for 10 | [AliExpress](https://www.aliexpress.com/item/1005003012636265.html) |
| Resistor 1 kΩ (in series with the adapter's RX wire) | 1 | — | — |
| Silicone wire, 18 AWG (power) and 26 AWG (signal), heat-shrink | — | — | — |

## Fasteners

| Part | Qty | Pack price | Source |
|---|---:|---:|---|
| DIN 84 M2 x 6 slotted cheese-head screw (120 in servo horns, 64 elsewhere) | 184 | €6.18 for 200 | [minischrauben.com](https://minischrauben.com/zylinderschrauben-mit-schlitz-m-2-x-6-ve-200-84-4-26-200) |
| DIN 84 M2 x 4 slotted cheese-head screw (nose camera) | 4 | — | — |
| TP 2 x 6 thread-forming screw for plastics, TX6 (servo cases) | 67 | €3.45 for 50 | [minischrauben.com](https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50) |
| ruthex RX-M2x4 heat-set insert | 66 | — | [70 pieces, Amazon.de](https://www.amazon.de/dp/B088QJG676) |
| ISO 7089 M2 flat washer | 18 | — | [100 pieces, Amazon.de](https://www.amazon.de/dp/B0DH4W16YV) |
| ISO 4032 M2 hex nut (the Pi's lower holes) | 2 | — | — |
