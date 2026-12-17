"""Where the model of each bought item in Agent Eyes comes from (checklist item 10, checks/sources.py).

Keys are BOM lines (Item.bom in agent_eyes.py). Recorded 2026-10-29; the files were downloaded that day with the
user's approval (vendor/*/SOURCE.md says where from). The camera module is the one bought part still drawn from
estimates: neither Seeed nor a CAD library publishes a model or a dimensioned drawing of it (searched 2026-10-29).
"""

MAKER = ("the maker publishes a STEP file of it (the URL here) with no licence to pass it on, so that file is not kept "
         "in the repository; drawn again in tools/drawn_parts.py from the maker's published sizes and measurements "
         "taken on that file (2026-12-16)")

MODEL_SOURCES = {
    "xiao": {"kind": "drawing", "url": "https://files.seeedstudio.com/wiki/SeeedStudio-XIAO-ESP32S3/res/"
                                          "seeed-studio-xiao-esp32s3-sense-3d_model.zip",
             "searched": MAKER, "file": "vendor/drawn/seeed-xiao-esp32s3-sense.step",
             "note": "Seeed's model of the XIAO ESP32-S3 Sense (both boards, USB-C, connectors and the stock camera); "
                     "the CAD leaves out the stock camera and its flex. The U.FL antenna that comes with the board is "
                     "drawn 22 x 14 mm (estimate)"},
    "camera": {"kind": "placeholder", "url": "https://www.seeedstudio.com/OV5640-Camera-for-XIAO-ESP32S3-Sense-With-Heat-Sink-p-5739.html",
               "note": "Seeed OV5640 autofocus camera for the XIAO ESP32-S3 Sense (114993115): drawn 8.5 mm square, "
                       "5 mm deep with a 3 mm x 1.5 mm lens barrel (estimates). Searched 2026-10-29 (Seeed's pages, "
                       "Digi-Key, Pakronics, KiCad packages3D): no STEP and no dimensioned drawing published. Measure "
                       "the module when it arrives and redraw it. Arrived 2026-11-14: its flex is roughly 60-70 mm long "
                       "(estimate from a photo), far longer than the short fold drawn: measure it"},
    "led": {"kind": "third-party-step", "url": "https://gitlab.com/kicad/libraries/kicad-packages3D",
            "file": "vendor/kicad/packages3D/LED_D3.0mm.step", "author": "KiCad library (LED_THT.3dshapes)",
            "note": "a generic 3 mm round LED; the leads cut to 2 mm in the CAD, as at assembly"},
    "switch": {"kind": "drawing", "url": "https://www.reichelt.com/lu/en/shop/product/"
                                          "slide_switch_1_x_spdt_upright_print_pitch_2_54-112178",
               "searched": "2026-11-06: a web search for the ESP1010 found reichelt, TME, LCSC, Botland and Octopart "
                           "pages with its size only, and no STEP (ECE's own site and KiCad's library not searched). "
                           "Its datasheet (ECE's ESP series, reichelt DS_ESP_SERIE.pdf) is a scan with a dimensioned "
                           "drawing, read in the browser, not stored",
               "note": "ECE ESP1010 (reichelt SS ESP101), drawn from ECE's drawing: housing 10 x 2.5 x 4.5 mm on two "
                       "0.5 mm feet, slider 8.4 mm long (1.6 mm travel) with a 2.3 mm knob 1.5 mm over the housing, "
                       "three 0.6 x 0.5 mm pins at 2.54 mm (cut to 2 mm). The slider's sloped top and the knob's "
                       "width across are read off a scan: measure one when it arrives"},
    "button": {"kind": "third-party-step", "url": "https://gitlab.com/kicad/libraries/kicad-packages3D",
               "file": "vendor/kicad/packages3D/SW_PUSH_6mm_H5mm.step",
               "author": "KiCad library (Button_Switch_THT.3dshapes)",
               "note": "KiCad's 6 x 6 mm THT tactile switch, 5 mm tall: the outline of the generic 6 x 6 x 5 mm switch "
                       "bought (reichelt TASTER 9302) and of the Omron B3F-1020 they copy"},
    "battery": {"kind": "drawing", "url": "https://www.amazon.de/dp/B0FBCNWH5N",
                "searched": "2026-11-01 to 11-04: the listings (unbranded 502035 and 602035 cells: amazon.fr B0CNPYJJBW, "
                            "amazon.de B0CYT8JSSP and B0FBCNWH5N) give dimensions only; no drawing or STEP. Earlier, "
                            "for the PKCELL LP552035: PKCELL, Adafruit (product 2750), KiCad packages3D, no STEP file",
                "note": "drawn at the larger listed envelope, 37.5 x 20.5 x 6.0 mm; measure the cell when it arrives"},
    "nose pads": {"kind": "placeholder", "url": "docs/parts.md",
                  "note": "stick-on silicone nose pads, drawn 6.5 x 1.5 mm in section on the bridge's legs (estimate; "
                          "trim the bought pads to the legs)"},
    "lens": {"kind": "placeholder", "url": "https://makerworld.com/en/models/69627-fbz-lite-oakley-sutro-lite-compatible-sunglasses",
             "note": "Oakley Sutro Lite replacement lens, clear, aftermarket (amazon.de B09MS14T6X): no model or "
                     "drawing published (searched 2026-11-05: GrabCAD, Printables, Thingiverse, MakerWorld, Oakley; "
                     "retailers give 139 x 55-58 mm, base 5). Its top edge (R 95.6 mm through the channel's middle, "
                     "dipping 17 mm toward the tips), the tips (46 deg either side, 139 mm apart) and the nose notch are "
                     "measured on pcrowlz's FBZ Lite frame (vendor/makerworld/fbz-lite; its STLs are not "
                     "redistributed); its outline below that, its thickness (1.6 mm in a 1.74 mm channel) and its "
                     "vertical shape are estimates. Measure a bought lens and redraw it"},
    "resistors": {"kind": "third-party-step", "url": "https://gitlab.com/kicad/libraries/kicad-packages3D",
                  "file": "vendor/kicad/packages3D/R_Axial_DIN0207_L6.3mm_D2.5mm_P10.16mm_Horizontal.step",
                  "author": "KiCad library (Resistor_THT.3dshapes)",
                  "note": "the LED's 1 kOhm, metal film 0207 (reichelt): KiCad's DIN0207 body (6.3 mm long, 2.5 mm "
                          "across its end caps); its leads, bent there for a 10.16 mm footprint, are drawn as soldered "
                          "here (0.6 mm, as the model's)"},
    "divider": {"kind": "third-party-step", "url": "https://gitlab.com/kicad/libraries/kicad-packages3D",
                "file": "vendor/kicad/packages3D/R_Axial_DIN0207_L6.3mm_D2.5mm_P10.16mm_Horizontal.step",
                "author": "KiCad library (Resistor_THT.3dshapes)",
                "note": "the battery divider's two 100 kOhm, metal film 0207 (reichelt): KiCad's DIN0207 body, its leads "
                        "drawn as soldered"},
    "capacitor": {"kind": "placeholder", "url": "https://www.reichelt.com/lu/en/shop/search/X7R-2%2C5%20100N%20KOM",
                  "note": "100 nF X7R, 2.5 mm pitch (reichelt X7R-2,5 100N KOM, KOME CC40805B6104K101PF1C1): reichelt "
                          "gives no size; drawn as a 4.0 x 2.5 x 4.0 mm box (a typical 2.5 mm-pitch body, estimate). "
                          "KiCad's C_Rect_L4.0mm_W2.5mm_P2.50mm (downloaded 2026-11-08 with the user's OK) is a film "
                          "capacitor's box 10 mm tall, not this dipped ceramic part, and would not fit the 5 mm behind "
                          "the XIAO: not used, not stored. Measure the bought part and redraw it"},
    "insert ruthex M2-0.4-4": {"kind": "drawing", "url": "https://www.ruthex.de/pages/cad-daten",
                               "searched": MAKER, "file": "vendor/drawn/ruthex-rx-m2x4.step",
                               "note": "the repository's copy (robots/crab-hd1910's), 1.2 MB"},
    "screw M2 x 10": {"kind": "standard", "standard": "ISO 1207 (DIN 84) slotted cheese head screw, bd_warehouse's library",
                      "url": "https://github.com/gumyr/bd_warehouse"},
}
