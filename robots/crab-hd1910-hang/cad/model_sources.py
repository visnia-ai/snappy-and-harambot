"""Where the model of each bought part in the HD-1910 crab comes from (checklist item 10, checks/sources.py).

Keys are BOM lines (Item.bom in crab_hd1910.py; checks_config.bom_of() names the servo's horns and discs "servo" and the
eye screens "eyes"). The STEP files are copies of the ones the repository already held for robots/crab-bot and
robots/mico, except Nichicon's capacitor model (downloaded 2026-10-17 with the user's approval) and the models the
user downloaded on 2026-10-18 (TE's). The Pi, the UBEC and the XT30 pair are drawn from their makers' sizes by
tools/drawn_parts.py (2026-12-16; GrabCAD's models of them, used before, cannot be redistributed). Recorded 2026-10-17. The parts still drawn as boxes from their listings are placeholders:
check 10 fails them until a maker's or a reliable third party's model is found (with the user's approval to download
it) or a search that found none is recorded.
"""

import os

ADAFRUIT = "https://github.com/adafruit/Adafruit_CAD_Parts"
# why a part is drawn here although someone has modelled it
GRABCAD = "a model is on GrabCAD (grabcad.com/library/{}), whose terms do not allow redistributing it"
MAKER = ("the maker publishes a STEP file of it (the URL here) with no licence to pass it on, so that file is not kept "
         "in the repository; drawn again in tools/drawn_parts.py from the maker's published sizes and measurements "
         "taken on that file (2026-12-16)")

MODEL_SOURCES = {
    "servo": {"kind": "drawing", "url": "https://www.feetechrc.com/510257",
              "searched": "2026-10-16: Feetech's product page and download centre and the sellers' listings: no STEP or "
                          "other CAD for the HD-1910-C001; drawn from Feetech's dimensioned drawing (datasheet A/0)",
              "note": "case, horn, rear disc, sockets in their pockets; the horn and rear disc come fitted to the servo"},
    "bearing 6703ZZ": {"kind": "drawing", "url": "https://www.amazon.de/dp/B0GL7M4SXW",
                       "searched": "2026-10-23: the listings it is bought from (RowGlow 6703-2RS and XiKe 6703ZZ on "
                                   "Amazon.de) publish no CAD; a makers' 61703 model (SKF, Schaeffler) not yet looked "
                                   "for or downloaded (ask first)",
                       "note": "17 x 23 x 4 mm (6703 / 61703), the hips' yaw bearings (2026-10-23, was 16 x 22 x 4): two "
                               "plain rings drawn from its catalogue size, the balls' mass on them"},
    "adapter": {"kind": "drawing", "url": "https://www.waveshare.com/wiki/Bus_Servo_Adapter_(A)",
                "searched": MAKER, "file": "vendor/drawn/waveshare-bus-servo-adapter-a.step",
                "note": "Bus Servo Adapter (A)_3D.zip, 3.9 MB (as robots/crab-bot's)"},
    "eyes": {"kind": "drawing", "url": "https://www.waveshare.com/wiki/0.71inch_DualEye_LCD_Module",
             "searched": MAKER, "file": "vendor/drawn/waveshare-dualeye-lcd.step",
             "note": "the board; its two round screens are drawn from the same page's drawing (the STEP has none)"},
    "camera": {"kind": "drawing", "url": "https://pip.raspberrypi.com/categories/1207-design-files",
               "searched": MAKER, "file": "vendor/drawn/camera-module-3-wide.step",
               "note": "Raspberry Pi's simplified model of the Camera Module 3 Wide"},
    "imu": {"kind": "maker-step", "url": ADAFRUIT, "file": "vendor/adafruit/4754-bno085.step",
            "note": "Adafruit 4754 BNO085 STEMMA QT, Adafruit's CAD parts (the file robots/mico uses)"},
    "amp": {"kind": "maker-step", "url": f"{ADAFRUIT}/tree/main/3006%20MAX98357",
            "file": "vendor/adafruit/3006-max98357.step", "note": "MIT licence (as robots/crab-bot's)"},
    "mic": {"kind": "maker-step", "url": ADAFRUIT, "file": "vendor/adafruit/6049-ics43434.step",
            "note": "Adafruit 6049 ICS-43434, Adafruit's CAD parts (the file robots/mico uses)"},
    "speaker": {"kind": "drawing", "author": "SnapEDA (SnapMagic), from PUI Audio's datasheet",
                "url": "https://www.snapeda.com/parts/AS02008MR-HT-WP/PUI%20Audio%2C%20Inc./view-part/",
                "searched": MAKER, "file": "vendor/drawn/pui-as02008mr-ht-wp.step", "note": "PUI publishes a datasheet only (as robots/crab-bot's)"},
    "pi_zero": {"kind": "drawing", "url": "https://datasheets.raspberrypi.com/rpizero2/raspberry-pi-zero-2-w-mechanical-drawing.pdf",
                "file": "vendor/drawn/raspberry-pi-zero-2-w.step",
                "searched": "2026-10-14 and 2026-12-16: Raspberry Pi publishes a drawing only (RP-008358-DS-1); "
                            + GRABCAD.format("raspberry-pi-zero-2-w-1"),
                "note": "used when CRAB_PI=Zero; drawn by tools/drawn_parts.py from the drawing, footprints and "
                        "heights estimates"},
    **{f"screw M2 x {L}": {"kind": "standard", "standard": "ISO 14580 cheese-head Torx, bd_warehouse's library",
                            "url": "https://github.com/gumyr/bd_warehouse"} for L in (4, 5, 6, 8, 10, 12, 14, 16, 20)},
    # the machine screws DIN 84, the cases' screws minischrauben.com's TP (2026-10-26; CRAB_SCREWS=old: ISO 14580)
    **({f"screw M2 x {L}": ({"kind": "standard", "standard": "DIN 912 / ISO 4762 socket head cap screw, bd_warehouse's",
                             "url": "https://www.amazon.de/dp/B0H3PDBS5P"}
                            if os.environ.get("CRAB_MACHINE", "") == "iso4762" else
                            {"kind": "standard", "standard": "DIN 84 / ISO 1207 slotted cheese head (bd_warehouse's ISO "
                                                             "1207: its 1.4 mm head, DIN 84's is 1.3)",
                             "url": "https://minischrauben.com/zylinderschrauben-mit-schlitz-m-2-x-6-ve-200-84-4-26-200"})
        for L in (6, 10)} if os.environ.get("CRAB_SCREWS", "three") != "old" else {}),
    "screw TP 2 x 6": {"kind": "drawing",
                       "url": "https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50",
                       "searched": "2026-10-26: minischrauben.com's product page (thread 2.0, head 4.5 x 1.6, TX6) and its "
                                   "drawing on Amazon.de B0HBQGPRYS ('Rundkopfschrauben für Thermoplaste TX': d, dk, k, "
                                   "drive); no STEP, no pitch published; a works-standard screw, not in bd_warehouse",
                       "note": "drawn as its head (4.5 x 1.6) and a 2.0 mm shank, as the library's screws are"},
    "screw M2.5 x 6": {"kind": "standard", "standard": "ISO 14580 cheese-head Torx, bd_warehouse's library",
                       "url": "https://github.com/gumyr/bd_warehouse", "note": "the Pi's four screws into the top plate"},
    "screw M2.5 x 4": {"kind": "standard", "standard": "ISO 14580 cheese-head Torx, bd_warehouse's library",
                       "url": "https://github.com/gumyr/bd_warehouse", "note": "the hub board's two screws into its standoffs"},
    "nut M2.5": {"kind": "standard", "standard": "ISO 4032 hex nut, bd_warehouse's library",
                 "url": "https://github.com/gumyr/bd_warehouse", "note": "under the bottom plate on the hub's standoffs' studs"},
    "standoff": {"kind": "drawing", "url": "https://www.amazon.fr/dp/B07PHBTTGV (GeeekPi's M2.5 kit, the user's; its 5 + 6 mm size)",
                 "searched": "2026-10-23: GeeekPi's listing gives no drawing or model; the same size from Wuerth Elektronik "
                             "(971050154, RS 184-2967 and others) has 5 mm across flats and a 3 mm hole on RS's pages, no "
                             "STEP linked there; Wuerth's own CAD download not tried (a download: the user's approval)",
                 "note": "drawn as a 5 mm hex, 5 mm body, a 6 mm M2.5 stud and a 3 mm female thread (Wuerth 971050154's sizes)"},
    "foam": {"kind": "drawing", "url": "a piece cut from a 5 mm EVA foam sheet",
             "searched": "2026-10-23: a cut piece of sheet: no model exists to find",
             "note": "the battery's pad under the top plate, drawn as its block squeezed to 4 mm"},
    "insert ruthex M2-0.4-4": {"kind": "drawing", "url": "https://www.ruthex.de/pages/cad-daten",
                               "searched": MAKER, "file": "vendor/drawn/ruthex-rx-m2x4.step", "note": "1.2 MB (as robots/crab-bot's)"},
    # drawn from the maker's drawing or listing after a search found no STEP (check 10 warns)
    "bonnet": {"kind": "drawing", "url": "https://github.com/adafruit/Adafruit-Perma-Proto-Bonnet-PCB",
               "searched": "2026-10-17: Adafruit's CAD parts repository, the product page (3203), GrabCAD and Printables: "
                           "no STEP; Adafruit publishes the board's EagleCAD files (its outline from them)",
               "note": "Adafruit Perma Proto Bonnet Mini (3203) as a plain 1.6 mm board of its outline (no holes or "
                       "parts drawn yet)"},
    # the bonnet's headers and plugs (2026-11-03): drawn at the sizes the bonnet's plan uses (analysis/bonnet_plan.py)
    "rah": {"kind": "drawing", "url": "https://www.amazon.de/dp/B01MZE0XGZ (sourcingmap 2.54 mm right-angle header, the user's)",
            "searched": "2026-11-03: the listing gives a photo and the pitch only, no drawing or model; a maker's right-angle "
                        "header STEP of the same 2.54 mm series not downloaded (ask first)",
            "note": "drawn as its pins' legs (1.6 mm up) and its 2.5 mm plastic 1.0-3.6 mm past the holes (estimates)"},
    "dupont": {"kind": "drawing", "url": "the female-female jumpers of the user's breadboard set (amazon.fr B0B5TCKTQH)",
               "searched": "2026-11-03: the set's listing gives no drawing; drawn as the common 2.54 mm housing",
               "note": "2.5 mm a way, 2.6 mm thick, 14 mm long, lying on the header's pins (estimates)"},
    "ubec_plug": {"kind": "drawing", "url": "https://www.hobbywing.com/en/products/ubec-3a-2-6s99",
                  "searched": "2026-11-03: Hobbywing gives no plug drawing",
                  "note": "the UBEC's 3-way JR plug, drawn 7.6 x 3.0 x 14 mm (estimate)"},
    "harness": {"kind": "drawing", "url": "docs/hub_assembly.json (the bonnet's cables: the user's jumpers and leads)",
                "searched": "2026-11-03: a cable has no model of its own; drawn as a tube of its bundle's size along its route",
                "note": "the bonnet's harnesses to the UBEC, the adapter, the eyes, the microphones and the amplifier"},
    "camera_ribbon": {"kind": "drawing", "url": "https://www.raspberrypi.com/products/camera-module-3/ (its ribbon, in the box)",
                      "searched": "2026-11-03: Raspberry Pi's camera model has no ribbon; drawn as a 16 x 0.3 mm strip",
                      "note": "15-way 1 mm FFC"},
    "imu_header": {"kind": "drawing", "url": "https://www.adafruit.com/product/4754 (the header in its bag)",
                   "searched": "2026-11-03: a straight 2.54 mm header strip; drawn as its two 6-pin plastic bars",
                   "note": "2.5 mm plastic, 2.5 mm wide (estimates)"},
    "battery": {"kind": "drawing", "url": "https://openelab.io/products/hiwonder-7-4v-2200mah-10c (the user's parts list, 2026-10-21)",
                "searched": "2026-10-21: Hiwonder's and OpenELAB's pages publish the pack's size (69.5 x 37 x 19 mm) and "
                            "mass (105 g) but no model or drawing; drawn as a box of that size",
                "note": "a box of the listing's size, its output (XT30) and DC charging leads out of the front end"},
    "pi": {"kind": "drawing", "url": "https://datasheets.raspberrypi.com/rpi3/raspberry-pi-3-a-plus-mechanical-drawing.pdf",
           "file": "vendor/drawn/raspberry-pi-3-model-a-plus.step",
           "searched": "2026-10-18 and 2026-12-16: Raspberry Pi publishes no 3 A+ model, only its drawing (RP-008330); "
                       + GRABCAD.format("raspberry-pi-3-model-a-1"),
           "note": "drawn by tools/drawn_parts.py: the board, holes, connector centres and heights from the drawing, "
                   "the connectors' footprints estimates"},
    "ubec": {"kind": "drawing", "url": "https://www.hobbywing.com/en/products/ubec-3a-2-6s99",
             "file": "vendor/drawn/hobbywing-ubec-3a.step",
             "searched": "2026-10-18 and 2026-12-16: Hobbywing publishes no model or drawing, only a size; "
                         + GRABCAD.format("hobbywing-ubec-3a-max-5a-1"),
             "note": "drawn by tools/drawn_parts.py as a 24 x 43 x 8 mm body. Hobbywing's page gives 43 x 17 x 7 mm: "
                     "measure the unit before trusting the wider envelope"},
    "hub": {"kind": "drawing", "url": "parts/ELECTRONICS.md (a 2.0 mm-pitch 6 x 8 cm prototype board)",
            "searched": "2026-10-18: a perfboard cut to size has no model of its own; drawn as a 1.6 mm board of its "
                        "size (28 x 52 mm since 2026-10-27, 14 x 26 pitches) with its two mounting holes",
            "note": "the hub's board; its sockets are hub_socket"},
    "hub_socket": {"kind": "drawing", "url": "https://www.te.com/en/product-292253-3.html",
                   "searched": MAKER, "file": "vendor/drawn/te-292253-3.step",
                   "note": "TE 292253-3 right-angle header, ENG_CVM_CVM_292253-3_B1.3d_stp.zip (34 372 bytes, SHA-256 "
                           "5ef7e5451bd3035ff994469a19d47c8b6e65ee8aeb5d3f933704cdc781564899), downloaded by the user 2026-10-18; "
                           "the STEP and zip committed in the repository (2026-12-14)"},
    "cap": {"kind": "drawing", "url": "https://www.nichicon.com/getmedia/3bd54437-5208-4b11-be87-0cf9b9c74128/8X16_Lead.zip",
            "searched": MAKER, "file": "vendor/drawn/nichicon-8x16-lead.step",
            "note": "Nichicon's model of its 8 x 16 mm radial case (the BOM's 1000 uF 16 V listing is 8 x 16), from its 3D "
                    "Model Library; 8X16_Lead.zip, 142 625 bytes, SHA-256 "
                    "4fffa802b42bac1c673ddb75aba5f7c9d6f4bdc64411e946a98591133402224a, downloaded 2026-10-17 (the user's "
                    "approval)"},
    "xt30": {"kind": "drawing", "url": "https://www.rotorama.com/assets/docs/b44c1efac18d74bc06d6cbcc02bbcd47/45426-1/manual-xt30u-en.pdf",
             "file": "vendor/drawn/xt30u-m.step",
             "searched": "2026-10-18 and 2026-12-16: Amass publishes a drawing, no model; "
                         + GRABCAD.format("amass-xt30-connector-family-xt30u-xt30pb-xt30pw-1"),
             "note": "XT30U-M and XT30U-F (vendor/drawn/xt30u-f.step), drawn by tools/drawn_parts.py: the mated pair's "
                     "20.1 x 10.2 mm from Amass's drawing, the rest estimates"},
    "servo_cable": {"kind": "drawing", "url": "https://www.feetechrc.com/510257",
                    "searched": "2026-10-18: a cable has no model of its own; drawn as a 2.4 mm tube (three 26 AWG wires) "
                                "along its route",
                    "note": "the servo cables and the plugs' wires"},
    "servo_plug": {"kind": "drawing", "url": "https://www.te.com/en/product-179228-3.html",
                   "searched": MAKER, "file": "vendor/drawn/te-179228-3.step",
                   "note": "TE 179228-3 AMP CT 2.0 mm 3-way receptacle housing, ENG_CVM_CVM_179228-3_N1.3d_stp.zip (44 627 "
                           "bytes, SHA-256 e493bac6bfbf61f105d1f72dc683fba889de41c7945cd3887aee0ade848bc358), downloaded by the "
                           "user 2026-10-18; my match for Feetech's 'AMP2.0-3P' (it fits the case's 8.3 x 5.5 socket pocket), "
                           "to confirm on a servo; the STEP and zip committed in the repository (2026-12-14)"},
}
