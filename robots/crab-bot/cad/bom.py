"""Bill of materials with EU prices (checked 6 Oct 2026). Writes out/bom.json and out/bom.csv.

availability: ok = in stock at an EU shop | check = EU shop but on order / pre-order / 2-4 weeks |
              ship = non-EU shop that ships to the EU with VAT collected | import = China/AliExpress, unverified
verified: True when the shop page was read on 6 Oct 2026; False = estimate or search snippet.
"""

import csv
import json
import os
from pathlib import Path

VARIANT = os.environ.get("VARIANT", "lite")
OUT = Path(__file__).resolve().parent.parent / {"lite": "out_lite", "mini": "out_mini"}.get(VARIANT, "out")
GBP = 1.17          # GBP -> EUR, approximate

CATS = [
    ("Motion", [
        dict(key="servo", name="Feetech STS3215 12 V bus servo, 30 kg·cm (ST-3215-C018)", qty=22, unit=26.45,
             shop="Eckstein (DE)", url="https://eckstein-shop.de/feetech-st-3215-c018-servo-en", availability="check",
             verified=True, notes="On order, 89 due 10 Oct 2026. OpenELAB €25.25 duty-paid pre-order; Waveshare ST3215 ~€15-19 direct from China"),
        dict(key="bus", name="Waveshare Bus Servo Adapter (A)", qty=1, unit=5.95, shop="Eckstein (DE)",
             url="https://eckstein-shop.de/WaveShare-Serial-Bus-Servo-Driver-Board-for-ST-SC-Serial-Bus-Servos-EN",
             availability="check", verified=True, notes="USB-C to half-duplex TTL. Feed servo power from the pack, not through the board"),
    ]),
    ("Compute and sensing", [
        dict(key="sbc", name="Radxa ROCK 4D 4 GB (RK3576)", qty=1, unit=52.00, shop="TinyTronics (NL)",
             url="https://www.tinytronics.nl/en/development-boards/single-board-computers/radxa-rock-4d-rk3576-4gb",
             availability="check", verified=True, notes="2-4 weeks. 8 GB: €74.50. 5 V input only"),
        dict(key="storage", name="64 GB microSD (A2)", qty=1, unit=10.00, shop="any", url="", availability="ok",
             verified=False, notes="Estimate"),
        dict(key="camera", name="Waveshare IMX219 160° camera", qty=1, unit=13.08, shop="Eckstein (DE)",
             url="https://eckstein-shop.de/WaveShare-IMX219-Camera-Module-160-degree-FoV_1", availability="ok", verified=True,
             notes="IMX219 is Radxa-supported; this lens module's overlay not verified. Official Radxa 8M 219: €17.50"),
        dict(key="tof", name="Pololu 3418 VL53L7CX 8x8 ToF carrier", qty=1, unit=19.90, shop="Botland (PL)",
             url="https://botland.store/time-of-flight-sensor/23800-vl53l7cx-time-of-flight-8x8-i2c-distance-sensor-350cm-pololu-3418-5904422384647.html",
             availability="ok", verified=True, notes="64 zones. VL53L9 eval board €64 at Mouser, out of stock"),
        dict(key="imu", name="Adafruit BNO085 9-DoF IMU (4754)", qty=1, unit=29.90, shop="Botland (PL)",
             url="https://botland.store/9dof-imu-sensors/22113-bno085-9-dof-imu-fusion-breakout-3-axis-accelerometer-magnetometer-and-gyroscope-adafruit-4754.html",
             availability="ok", verified=True, notes=""),
    ]),
    ("Face and audio", [
        dict(key="display", name="Waveshare 1.28in round LCD, GC9A01 240x240", qty=2, unit=12.90, shop="Botland (PL)",
             url="https://botland.store/ips-displays/19040-general-lcd-ips-display-128-240-x-240-px-for-raspberry-pi-and-arduino-round-waveshare-19192-5904422371845.html",
             availability="ok", verified=True, notes="No 0.9in round in EU stock"),
        dict(key="speaker", name="Adafruit 3923 mini oval speaker 8 Ω 1 W", qty=2, unit=round(2.40 * GBP, 2), shop="The Pi Hut (UK)",
             url="https://thepihut.com/products/mini-oval-speaker-8-ohm-1-watt", availability="ship", verified=True,
             notes="£2.40; VAT collected at checkout under €150"),
        dict(key="amp", name="DFRobot MAX98357 I2S amp (DFR0954)", qty=2, unit=6.50, shop="Botland (PL)",
             url="https://botland.store/mp3-wav-ogg-midi-players/21992-amplifier-module-max98357-dfrobot-dfr0954-6959420922703.html",
             availability="ok", verified=True, notes=""),
        dict(key="mics", name="Seeed reSpeaker XVF3800 4-mic array (USB/I2S)", qty=1, unit=57.50, shop="Botland (PL)",
             url="https://botland.store/microphones-and-sound-detection/28171-respeaker-xmos-xvf3800-4-microphone-usbi2s-array-for-ai-voice-recognition-seeedstudio-101991441-5904422352950.html",
             availability="ok", verified=True, notes="USB avoids driver work on RK3576. ReSpeaker Lite (2 mics) €26.50"),
    ]),
    ("Power", [
        dict(key="cell", name="Molicel P28A 18650 (3S2P, 2.8 Ah, 35 A)", qty=6, unit=5.95, shop="akkuteile.de (DE)",
             url="https://www.akkuteile.de", availability="check", verified=True,
             notes="Page shows pre-order; NKON €3.99 (snippet). 62 Wh pack"),
        dict(key="bms", name="3S 25 A BMS (HX-3S-FL25A-A)", qty=1, unit=6.49, shop="AZ-Delivery (DE)", url="https://www.az-delivery.de",
             availability="ok", verified=True, notes=""),
        dict(key="charger", name="IP2368 3S USB-C PD 100 W charging board", qty=1, unit=15.00, shop="AliExpress / eBay.de", url="",
             availability="import", verified=False, notes="Price range $12-16; EU stock not verified"),
        dict(key="buck", name="Pololu D36V50F5 5 V 5.5 A step-down", qty=1, unit=32.90, shop="Botland (PL)",
             url="https://botland.store/converters-step-down/16392-step-down-voltage-regulator-d36v50f5-5v-8a-pololu-4091-5904422372125.html",
             availability="ok", verified=True, notes="Powers the ROCK 4D (5 V only)"),
        dict(key="power_misc", name="Cell holders, nickel strip, XT30, switch, fuse, 16 AWG wire", qty=1, unit=20.00, shop="any", url="",
             availability="ok", verified=False, notes="Estimate"),
    ]),
    ("Mechanical", [
        dict(key="petg", name="PETG filament 2 kg (Sunlu)", qty=1, unit=25.00, shop="eBay.de", url="", availability="ok",
             verified=True, notes="~620 g printed; 2 kg leaves room for reprints"),
        dict(key="tpu", name="TPU 95A filament 250-500 g (feet, claw pads)", qty=1, unit=15.00, shop="any", url="",
             availability="ok", verified=False, notes="Estimate"),
        dict(key="inserts", name="ruthex heat-set insert assortment M2-M5 (270 pcs)", qty=1, unit=29.99, shop="3DJake (AT/DE)",
             url="https://www.3djake.de", availability="ok", verified=True, notes=""),
        dict(key="screws", name="M2/M3 socket screw assortment", qty=1, unit=15.00, shop="any", url="", availability="ok",
             verified=False, notes="Estimate"),
        dict(key="standoff", name="M3 x 35 mm aluminium standoffs", qty=8, unit=0.75, shop="any", url="", availability="ok",
             verified=False, notes="Estimate"),
        dict(key="horn", name="Servo horns", qty=22, unit=0.0, shop="included", url="", availability="ok", verified=False,
             notes="Disc horns ship with the servos; no STS3215-specific aluminium horn found in EU shops"),
    ]),
    ("Shipping", [
        dict(key="shipping", name="Shipping from ~6 shops", qty=1, unit=35.00, shop="—", url="", availability="ok",
             verified=False, notes="Estimate: €4.95-6.95 per DE/PL/NL order, some free over €50"),
    ]),
]

LITE = [
    ("Motion", [
        dict(key="servo", name="Feetech STS3215 12 V bus servo, 30 kg·cm (ST-3215-C018)", qty=16, unit=26.45,
             shop="Eckstein (DE)", url="https://eckstein-shop.de/feetech-st-3215-c018-servo-en", availability="check",
             verified=True, notes="Legs (12) + claw yaw and lift (4). On order, due 10 Oct 2026. Waveshare ST3215 ~€15-19 from China"),
        dict(key="servo_small", name="Feetech SCS0009 bus servo, 2.3 kg·cm, 13 g (claws)", qty=2, unit=12.95,
             shop="Eckstein (DE)", url="https://eckstein-shop.de/Feetech-SCS0009-6V-23kgcm-Serial-Control-BUS-Servo",
             availability="ok", verified=False, notes="Price from search listing; OpenELAB €15.24"),
        dict(key="bus", name="Waveshare Bus Servo Adapter (A)", qty=2, unit=5.95, shop="Eckstein (DE)",
             url="https://eckstein-shop.de/WaveShare-Serial-Bus-Servo-Driver-Board-for-ST-SC-Serial-Bus-Servos-EN",
             availability="check", verified=True, notes="One per bus: STS3215 chain on 12 V, SCS0009 pair on 6 V"),
    ]),
    ("Compute and sensing", [
        dict(key="sbc", name="Radxa ROCK 4D 4 GB (RK3576)", qty=1, unit=52.00, shop="TinyTronics (NL)",
             url="https://www.tinytronics.nl/en/development-boards/single-board-computers/radxa-rock-4d-rk3576-4gb",
             availability="check", verified=True, notes="2-4 weeks. 5 V input only"),
        dict(key="storage", name="64 GB microSD (A2)", qty=1, unit=10.00, shop="any", url="", availability="ok",
             verified=False, notes="Estimate"),
        dict(key="camera", name="Waveshare IMX219 160° camera", qty=1, unit=13.08, shop="Eckstein (DE)",
             url="https://eckstein-shop.de/WaveShare-IMX219-Camera-Module-160-degree-FoV_1", availability="ok", verified=True,
             notes="IMX219 is Radxa-supported; this lens module's overlay not verified"),
        dict(key="tof", name="Pololu 3418 VL53L7CX 8x8 ToF carrier", qty=1, unit=19.90, shop="Botland (PL)",
             url="https://botland.store/time-of-flight-sensor/23800-vl53l7cx-time-of-flight-8x8-i2c-distance-sensor-350cm-pololu-3418-5904422384647.html",
             availability="ok", verified=True, notes="64 zones"),
        dict(key="imu", name="MPU-6050 6-axis IMU breakout", qty=1, unit=8.13, shop="Botland (PL)",
             url="https://botland.store/gyros/3888-mpu-6050-3-axis-accelerometer-and-i2c-gyroscope-.html", availability="ok",
             verified=False, notes="PLN 34.15 from search listing. 6-axis"),
    ]),
    ("Face and audio", [
        dict(key="display", name="Waveshare 1.28in round LCD, GC9A01 240x240", qty=2, unit=12.90, shop="Botland (PL)",
             url="https://botland.store/ips-displays/19040-general-lcd-ips-display-128-240-x-240-px-for-raspberry-pi-and-arduino-round-waveshare-19192-5904422371845.html",
             availability="ok", verified=True, notes=""),
        dict(key="speaker", name="Adafruit 3923 mini oval speaker 8 Ω 1 W", qty=1, unit=round(2.40 * GBP, 2), shop="The Pi Hut (UK)",
             url="https://thepihut.com/products/mini-oval-speaker-8-ohm-1-watt", availability="ship", verified=True,
             notes="Mono"),
        dict(key="amp", name="DFRobot MAX98357 I2S amp (DFR0954)", qty=1, unit=6.50, shop="Botland (PL)",
             url="https://botland.store/mp3-wav-ogg-midi-players/21992-amplifier-module-max98357-dfrobot-dfr0954-6959420922703.html",
             availability="ok", verified=True, notes=""),
        dict(key="mics", name="Seeed ReSpeaker Lite, 2 mics, USB", qty=1, unit=26.50, shop="Botland (PL)", url="https://botland.store",
             availability="ok", verified=False, notes="2 mics instead of 4: left/right direction only. XVF3800 4-mic: €57.50"),
    ]),
    ("Power", [
        dict(key="cell", name="Molicel P28A 18650 (3S1P, 2.8 Ah, 35 A)", qty=3, unit=5.95, shop="akkuteile.de (DE)",
             url="https://www.akkuteile.de", availability="check", verified=True,
             notes="31 Wh pack: roughly 45-60 min of walking (estimate). 3S2P: +3 cells, +138 g, +€18"),
        dict(key="bms", name="3S 25 A BMS (HX-3S-FL25A-A)", qty=1, unit=6.49, shop="AZ-Delivery (DE)", url="https://www.az-delivery.de",
             availability="ok", verified=True, notes=""),
        dict(key="charger", name="IP2368 USB-C PD charging board", qty=1, unit=15.00, shop="AliExpress / eBay.de", url="",
             availability="import", verified=False, notes="Price range $12-16; EU stock not verified"),
        dict(key="buck", name="Pololu D24V50F5 5 V 5 A step-down", qty=1, unit=28.90, shop="Botland (PL)",
             url="https://botland.store/converters-step-down/2754-step-down-voltage-regultor-d24v50f5-5v-5a-pololu-2851-5903351242752.html",
             availability="ok", verified=False, notes="For the ROCK 4D; price from search listing"),
        dict(key="buck6", name="Pololu D24V22F6 6 V 2.5 A step-down", qty=1, unit=15.50, shop="Botland (PL)",
             url="https://botland.store/converters-step-down/4979-step-down-voltage-regulator-d24v22f6-6v-25a-pololu-2859-5904422333218.html",
             availability="ok", verified=False, notes="For the two SCS0009 claw servos; price from search listing"),
        dict(key="power_misc", name="Cell holder, nickel strip, XT30, switch, fuse, wire", qty=1, unit=15.00, shop="any", url="",
             availability="ok", verified=False, notes="Estimate"),
    ]),
    ("Mechanical", [
        dict(key="petg", name="PETG filament 1 kg", qty=1, unit=13.00, shop="any", url="", availability="ok",
             verified=False, notes="~430 g printed. Estimate from Sunlu 2 kg at €25"),
        dict(key="tpu", name="TPU 95A filament 250 g (feet, claw pads)", qty=1, unit=12.00, shop="any", url="",
             availability="ok", verified=False, notes="Estimate"),
        dict(key="inserts", name="M2/M3 heat-set inserts, ~150 pcs", qty=1, unit=12.00, shop="any", url="", availability="ok",
             verified=False, notes="Estimate; ruthex 270-pc assortment €29.99"),
        dict(key="screws", name="M2/M3 socket screw assortment", qty=1, unit=15.00, shop="any", url="", availability="ok",
             verified=False, notes="Estimate"),
        dict(key="standoff", name="M3 x 35 mm aluminium standoffs", qty=8, unit=0.75, shop="any", url="", availability="ok",
             verified=False, notes="Estimate"),
    ]),
    ("Shipping", [
        dict(key="shipping", name="Shipping from ~5 shops", qty=1, unit=30.00, shop="—", url="", availability="ok",
             verified=False, notes="Estimate"),
    ]),
]

# Mini (22 x STS3032-C036): shop pages read on 13 Oct 2026 unless a note says otherwise
MINI = [
    ("Motion", [
        dict(key="servo", name="Feetech STS3032-C036 bus servo, 6 V, 4.5 kg·cm, 20.6 g, two-sided output", qty=22, unit=39.25,
             shop="Eckstein (DE)",
             url="https://eckstein-shop.de/Feetech-STS3032-C036-6V-45kgcm-magnetically-encoded-360-degree-dual-axis-serial-bus-servo",
             availability="check", verified=True,
             notes="On order: 6 due 18 Oct 2026, so 22 means asking the shop. RobotShop EU €43.30, on demand. "
                   "Ships with horn disc, idler disc, two leads and screws"),
        dict(key="bus", name="Waveshare Bus Servo Adapter (A)", qty=1, unit=5.95, shop="Eckstein (DE)",
             url="https://eckstein-shop.de/WaveShare-Serial-Bus-Servo-Driver-Board-for-ST-SC-Serial-Bus-Servos-EN",
             availability="check", verified=True,
             notes="USB or UART to the half-duplex servo bus. The servo plug is 1.25 mm pitch: cut one supplied lead to make the adapter cable"),
        dict(key="split", name="Six-way bus split (strip board + 1.25 mm 3-pin sockets)", qty=1, unit=8.00, shop="any", url="",
             availability="ok", verified=False, notes="Estimate. One branch per limb; each limb is a daisy chain of 3 or 5 servos"),
    ]),
    ("Compute and sensing", [
        dict(key="sbc", name="Raspberry Pi Zero 2 W", qty=1, unit=18.90, shop="BerryBase (DE)",
             url="https://www.berrybase.de/raspberry-pi-zero-2-w", availability="check", verified=True,
             notes="Out of stock on 13 Oct 2026, one per customer. Welectron €19.90, also sold out"),
        dict(key="storage", name="32 GB microSD (A1)", qty=1, unit=8.00, shop="any", url="", availability="ok", verified=False,
             notes="Estimate"),
        dict(key="camera", name="Raspberry Pi Camera Module 3 Wide", qty=1, unit=39.90, shop="BerryBase (DE)",
             url="https://www.berrybase.de/raspberry-pi-camera-module-3-wide-12mp", availability="ok", verified=True,
             notes="28 in stock"),
        dict(key="camcable", name="Pi Zero camera cable adapter", qty=1, unit=1.20, shop="BerryBase (DE)",
             url="https://www.berrybase.de/raspberry-pi-kamera-kabel-adapter-zero-standardkamera", availability="ok",
             verified=True, notes=""),
        dict(key="display", name="Waveshare 0.71in DualEye LCD module (two round 160x160 screens)", qty=1, unit=20.60,
             shop="Voelkner / BerryBase (DE)",
             url="https://www.voelkner.de/products/12319186/Waveshare-0.71-quot-Double-Eye-Round-LCD-Display-Augen-Display-160x160-Pixel-IPS-SPI-GC9D01-3.3-5V.html",
             availability="check", verified=False,
             notes="Sold out when I opened the page on 13 Oct 2026; the €20.60 is from a search listing. Waveshare sells it direct at $15.99"),
        dict(key="imu", name="MPU-6050 6-axis IMU (DFRobot module, 21 x 14 mm)", qty=1, unit=14.90, shop="Botland (PL)",
             url="https://botland.store/gyros/3888-mpu-6050-3-axis-accelerometer-and-i2c-gyroscope-.html", availability="ok",
             verified=True, notes="6-axis"),
    ]),
    ("Power", [
        dict(key="cell", name="Molicel P28A 18650 (2S1P, 2.8 Ah, 20 Wh)", qty=2, unit=5.95, shop="akkuteile.de (DE)",
             url="https://www.akkuteile.de", availability="check", verified=True,
             notes="Page read 6 Oct 2026 (pre-order then). About 1-1.5 h of standing and walking (my estimate from servo current)"),
        dict(key="buck6", name="Hobbywing BEC 10A V2-Car (HW30603003): 6 V, 10 A continuous, 15 A peak", qty=1, unit=27.90,
             shop="Robitronic (AT)", url="https://shop.robitronic.com/en/hobbywing-bec-10a-v2-car-hw30603003",
             availability="ok", verified=True,
             notes="Feeds all 22 servos. The servo's limit is 7.4 V, so a full 2S pack (8.4 V) cannot be wired straight to it"),
        dict(key="buck", name="Pololu D24V22F5 5 V 2.5 A step-down", qty=1, unit=14.90, shop="Botland (PL)",
             url="https://botland.store/converters-step-down/4978-step-down-voltage-converter-d24v22f5-5v-25a-pololu-2858-5904422365769.html",
             availability="ok", verified=True, notes="For the Pi and camera"),
        dict(key="bms", name="2S BMS, 10 A or more", qty=1, unit=5.00, shop="any", url="", availability="ok", verified=False,
             notes="Estimate"),
        dict(key="charger", name="2S USB-C charging board", qty=1, unit=8.00, shop="AliExpress / eBay.de", url="",
             availability="import", verified=False, notes="Estimate; EU stock not verified"),
        dict(key="power_misc", name="2 x 18650 holder, XT30, switch, 10 A fuse, 18 AWG wire", qty=1, unit=12.00, shop="any", url="",
             availability="ok", verified=False, notes="Estimate"),
    ]),
    ("Mechanical", [
        dict(key="petg", name="PETG filament 1 kg", qty=1, unit=13.00, shop="any", url="", availability="ok", verified=False,
             notes="About 250 g printed, in two colours plus black for the visor and lower band. Estimate"),
        dict(key="tpu", name="TPU 95A filament 250 g (feet, jaw caps, grip ribs)", qty=1, unit=12.00, shop="any", url="", availability="ok",
             verified=False, notes="Estimate"),
        dict(key="screws", name="M2 screws, about 300 (4, 6 and 8 mm) + M2.5 screws", qty=1, unit=12.00, shop="any", url="",
             availability="ok", verified=False, notes="Estimate. The servo ships with some M2 screws; lengths not checked against the brackets"),
        dict(key="standoff", name="M2.5 x 22 mm standoffs", qty=6, unit=0.60, shop="any", url="", availability="ok",
             verified=False, notes="Estimate"),
        dict(key="horn", name="Horn and idler discs", qty=22, unit=0.0, shop="included", url="", availability="ok", verified=True,
             notes="On the servo as shipped (maker's spec sheet, pages 6-8)"),
    ]),
    ("Shipping", [
        dict(key="shipping", name="Shipping from ~6 shops", qty=1, unit=32.00, shop="—", url="", availability="ok",
             verified=False, notes="Estimate"),
    ]),
]
if VARIANT == "lite":
    CATS = LITE
if VARIANT == "mini":
    CATS = MINI

rows, cats_out, total, verified_total = [], [], 0.0, 0.0
for cname, items in CATS:
    sub = 0.0
    for it in items:
        it["line_eur"] = round(it["qty"] * it["unit"], 2)
        it["unit_eur"] = it.pop("unit")
        sub += it["line_eur"]
        total += it["line_eur"]
        if it["verified"]:
            verified_total += it["line_eur"]
        rows.append({"category": cname, **it})
    cats_out.append({"name": cname, "subtotal": round(sub, 2), "items": items})
servo_total = next(r["line_eur"] for r in rows if r["key"] == "servo")
n_servo = next(r["qty"] for r in rows if r["key"] == "servo")
low = total - servo_total + n_servo * 16.0     # Waveshare ST3215 direct, before any import charges
READ = "13 Oct 2026" if VARIANT == "mini" else "6 Oct 2026"
bom = {
    "categories": cats_out, "total_eur": round(total, 2), "servo_total": round(servo_total),
    "verified_share": round(verified_total / total * 100),
    "range_note": (f"€{servo_total:.0f} of it is the 22 servos" if VARIANT == "mini"
                   else f"about €{low:.0f} + import VAT with Waveshare servos from China"),
    "total_note": f"{round(verified_total / total * 100)}% of this is from shop pages read on {READ}; the rest are estimates",
    "footnote": "Prices include VAT where the shop shows it. 'Check stock' = EU shop with the item on order, on pre-order or 2-4 weeks out. "
                "Imports from China pay a €3 duty per item type on parcels under €150 (since 1 Jul 2026) plus VAT.",
}
(OUT / "bom.json").write_text(json.dumps(bom, indent=1))
with open(OUT / "bom.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["category", "name", "qty", "unit_eur", "line_eur", "shop", "availability", "verified", "url", "notes", "key"])
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(json.dumps({k: v for k, v in bom.items() if k != "categories"}, indent=1))
for c in cats_out:
    print(f"  {c['name']:20s} €{c['subtotal']:.2f}")
