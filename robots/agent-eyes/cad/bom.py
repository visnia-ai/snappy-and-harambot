"""Bill of materials for one Agent Eyes prototype, with EU prices (read 3-6 Nov 2026: amazon.de, OpenELAB and reichelt), the copy for Studio of the
purchase sheet's "Agent glasses" tab. Writes out/bom.json and out/bom.csv.

    cd robots/agent-eyes && ../../.venv/bin/python cad/bom.py

availability: ok = in stock at an EU shop | check = EU shop, stock or VAT not confirmed | ship = UK shop shipping to the
EU | import = marketplace, unverified
verified: True when the price was read from the shop's own page or listing (1-6 Nov 2026); False = a search result's
figure or an estimate.
Line prices are what the order costs (whole packs); `per_unit_eur` is what one pair of glasses uses, where a pack
leaves spares.
"""

import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "out"
GBP = 1.17          # GBP -> EUR, approximate

CATS = [
    ("Electronics", [
        dict(key="xiao", name="Seeed XIAO ESP32-S3 Sense (113991115): ESP32-S3R8, 8 MB PSRAM, 8 MB flash, expansion "
                              "board with PDM mic and microSD, stock camera, U.FL antenna",
             qty=1, unit=32.35, shop="Amazon.de", url="https://www.amazon.de/dp/B0C69FFVHH",
             availability="ok", verified=True, used=1,
             notes="Read 3 Nov. Digi-Key has it for about EUR 12.74 ex VAT, but charges EUR 25 shipping below EUR 75. Its "
                   "stock camera is a spare"),
        dict(key="camera", name="Seeed OV5640 autofocus camera for XIAO ESP32-S3 Sense (114993115), with heat sink",
             qty=1, unit=13.27, shop="OpenELAB", url="https://openelab.io/products/seeed-studio-ov5640-camera-for",
             availability="ok", verified=True, used=1,
             notes="Read 6 Nov: on sale (regular EUR 17.40), Munich warehouse; shipping on its own line. The amazon.de "
                   "copy (B0H68Z5QZJ, EUR 33.68) stays on the sheet for reference. Generic OV5640 modules with a "
                   "24-pin FPC do not plug in"),
        dict(key="battery", name="LiPo 3.7 V 602035, 400 mAh, protection board, PH2.0 plug (cut off), 37 x 20 x 6 mm",
             qty=1, unit=11.79, shop="Amazon.de", url="https://www.amazon.de/dp/B0FBCNWH5N",
             availability="ok", verified=True, used=1,
             notes="Read 6 Nov: dispatched by Amazon (sold by theStock), no shipping charge, 4 left. The listing's bullets "
                   "say 301535, 37 x 15 x 3 mm: a slip; its title says 602035. No datasheet"),
        dict(key="switch", name="ECE ESP1010 subminiature slide switch, SPDT, 3 pins at 2.54 mm (reichelt SS ESP101)",
             qty=1, unit=0.69, shop="reichelt", url="https://www.reichelt.com/lu/en/shop/product/"
                                                    "slide_switch_1_x_spdt_upright_print_pitch_2_54-112178",
             availability="ok", verified=True, used=1,
             notes="Read 6 Nov (Luxembourg prices, 17 % VAT), in stock. 10 x 2.5 x 4.5 mm, a 1.5 mm knob, 1.6 mm travel: "
                   "the CAD draws it from ECE's drawing. Rated 0.5 A at 12 V DC, above the XIAO's 366 mA peaks (Seeed)"),
        dict(key="button", name="Tactile switch 6 x 6 mm, 5 mm tall, through-hole (reichelt TASTER 9302)",
             qty=1, unit=0.20, shop="reichelt", url="https://www.reichelt.com/lu/en/shop/product/"
                                                    "short-stroke_key_6x6_mm_height_5_0_mm_12_v_vertical-44579",
             availability="ok", verified=True, used=1,
             notes="Read 6 Nov, in stock. The size the CAD's model has"),
        dict(key="led", name="LED 3 mm red diffused, Kingbright L-7104ID", qty=1, unit=0.15, shop="reichelt",
             url="https://www.reichelt.com/lu/en/shop/product/led_3_mm_bedrahtet_rot_20_mcd_40_-230827",
             availability="ok", verified=True, used=1, notes="Read 6 Nov, in stock"),
        dict(key="resistors", name="Resistor 1 kOhm, metal film 0207 (the LED)", qty=1, unit=0.07, shop="reichelt",
             url="https://www.reichelt.com/lu/en/shop/product/widerstand_metallschicht_1_00_kohm_0207_0_6_w_1_-11403",
             availability="ok", verified=True, used=1, notes="Read 6 Nov, in stock"),
        dict(key="divider", name="Resistor 100 kOhm, metal film 0207 (the battery divider)", qty=2, unit=0.09,
             shop="reichelt",
             url="https://www.reichelt.com/lu/en/shop/product/widerstand_metallschicht_100_kohm_0207_0_6_w_1_-11458",
             availability="ok", verified=True, used=2, notes="Read 6 Nov, in stock"),
        dict(key="capacitor", name="Ceramic capacitor 100 nF X7R, 2.5 mm pitch (the divider)", qty=1, unit=0.05,
             shop="reichelt",
             url="https://www.reichelt.com/lu/en/shop/product/vielschicht-kerko_100_nf_100_v_x7r_10_rm_2_5_ammo-329838",
             availability="ok", verified=True, used=1, notes="Read 6 Nov, in stock"),
    ]),
    ("Lens and frame", [
        dict(key="lens", name="Sutro Lite replacement lens, clear, aftermarket (fits the Oakley Sutro Lite, OO9463)",
             qty=1, unit=26.55, shop="Amazon.de", url="https://www.amazon.de/dp/B09MS14T6X",
             availability="ok", verified=True, used=1,
             notes="Read 6 Nov: the clear variant (Cloudy Days), sold by Sunglasses Restorer, dispatched by Amazon. The "
                   "frame is designed round it (its top edge from the FBZ Lite frame); copy lenses run 2-3 % small"),
        dict(key="filament", name="PLA Basic filament (Bambu Lab), about 45 g used of a 1 kg spool",
             qty=1, unit=0.90, shop="Bambu Lab EU", url="https://eu.store.bambulab.com", availability="ok",
             verified=False, used=1, notes="About 36 g of parts + supports, at about EUR 20 / kg. Costed as used: you have "
                                           "a spool (not on the sheet)"),
        dict(key="insert", name="ruthex RX-M2x4 heat-set inserts (M2, 4 mm long) (owned)",
             qty=1, unit=0.0, shop="owned", url="https://www.amazon.de/dp/B088QJG676", availability="ok",
             verified=True, used=1, notes="2 used, one per hinge. Owned (6 Nov); the 70-pack was EUR 8.83"),
        dict(key="screw", name="M2 x 10 slotted cheese head screws, DIN 84 / ISO 1207 (owned)",
             qty=1, unit=0.0, shop="owned", url="", availability="ok",
             verified=True, used=1, notes="2 used (the hinge pins). Owned (6 Nov): the hinge was redrawn for them "
                                           "(in from below, its head sunk in the bottom knuckle); it replaces an M2 x 16 pack (amazon.de "
                                           "B0DHPJYC6L, EUR 5.73)"),
        dict(key="nose_pads", name="Stick-on silicone nose pads, 5 pairs, 1.8 mm, D-shaped",
             qty=1, unit=3.92, shop="Amazon.de", url="https://www.amazon.de/dp/B0H33BXVQP", availability="ok",
             verified=True, used=1 / 5, notes="Trim to the bridge legs (6.5 x 6 mm). Dispatched by Amazon"),
    ]),
    ("Wiring and consumables", [
        dict(key="wire", name="Silicone wire 26 AWG, 7 colours x 10 m (owned): the battery lead and the button",
             qty=1, unit=0.0, shop="owned", url="https://www.amazon.de/dp/B07TV54V2T", availability="ok",
             verified=True, used=1, notes="About 0.5 m used"),
        dict(key="shrink", name="Heat-shrink kit, 900 pieces (owned)", qty=1, unit=0.0, shop="owned",
             url="https://www.amazon.de/dp/B0C143M8ZH", availability="ok", verified=True, used=1,
             notes="The 2.5 and 3 mm tubes"),
        dict(key="glue", name="CA (super) glue gel, 3 g: the camera, LED, button and switch",
             qty=1, unit=4.41, shop="Amazon.de", url="https://www.amazon.de/dp/B004T2M0BC", availability="ok",
             verified=True, used=0.1, notes="Pattex Ultra Gel Matic. Cure it with the lens out: its fumes fog polycarbonate"),
    ]),
    ("Shipping", [
        dict(key="ship_openelab", name="OpenELAB shipping to Luxembourg (FedEx Regional Economy, below EUR 100)",
             qty=1, unit=7.95, shop="OpenELAB", url="https://openelab.io/policies/shipping-policy", availability="ok",
             verified=True, used=1, notes="Read 6 Nov"),
        dict(key="ship_reichelt", name="reichelt shipping to Luxembourg (DPD, up to 10 kg)",
             qty=1, unit=6.95, shop="reichelt", url="https://www.reichelt.com/lu/en/shop/service/-12_28",
             availability="ok", verified=True, used=1, notes="Read 6 Nov. No minimum-order surcharge in its terms"),
    ]),
]

rows, cats_out = [], []
total = per_unit = verified_total = 0.0
for cname, items in CATS:
    sub = sub_unit = 0.0
    for it in items:
        it["line_eur"] = round(it["qty"] * it["unit"], 2)
        it["unit_eur"] = it.pop("unit")
        used = it.pop("used")                       # what one pair uses: a share of the line, or units
        it["per_unit_eur"] = round(it["unit_eur"] * used, 2) if it["qty"] > 1 else round(it["line_eur"] * used, 2)
        sub += it["line_eur"]
        sub_unit += it["per_unit_eur"]
        if it["verified"]:
            verified_total += it["line_eur"]
        rows.append({"category": cname, **it})
    total += sub
    per_unit += sub_unit
    cats_out.append({"name": cname, "subtotal": round(sub, 2), "per_unit_subtotal": round(sub_unit, 2), "items": items})

bom = {
    "categories": cats_out,
    "total_eur": round(total, 2),
    "per_unit_eur": round(per_unit, 2),
    "verified_share": round(verified_total / total * 100),
    "total_note": (f"First order EUR {total:.0f} (whole packs, as sold); one pair of glasses uses EUR {per_unit:.0f} of it. "
                   f"{round(verified_total / total * 100)}% of the order is from a shop page read on 1-6 Nov 2026; the "
                   "rest are search results or estimates"),
    "footnote": "Prices include VAT. Three orders: amazon.de (dispatched by Amazon, free delivery to Luxembourg "
                "over EUR 39), OpenELAB (the camera) and reichelt (the switch, button, LED, resistors and capacitor, "
                "as single pieces); their shipping is on its own lines. The 3D printing is costed as filament only. "
                "The purchase sheet (tab \"Agent glasses\") leaves the filament out and keeps the one-shop amazon.de "
                "listings below its total for reference.",
}
OUT.mkdir(exist_ok=True)
(OUT / "bom.json").write_text(json.dumps(bom, indent=1))
with open(OUT / "bom.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["category", "name", "qty", "unit_eur", "line_eur", "per_unit_eur", "shop",
                                      "availability", "verified", "url", "notes", "key"])
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(json.dumps({k: v for k, v in bom.items() if k != "categories"}, indent=1))
for c in cats_out:
    print(f"  {c['name']:26s} EUR {c['subtotal']:6.2f}   per pair EUR {c['per_unit_subtotal']:6.2f}")
