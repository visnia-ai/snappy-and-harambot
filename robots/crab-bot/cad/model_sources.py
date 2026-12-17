"""Where the model of each bought part in the Crab Bot Mini comes from (checklist item 10, checks/sources.py).

Keys are BOM lines (Item.bom in crab_mini.py). A STEP record names the file it will be kept as under vendor/;
until that file is downloaded (with the user's approval) and imported into the CAD, check 10 fails for it, and
the CAD still holds the simplified model drawn from the maker's drawing. Searched on 2026-10-14 (web only).
SnapMagic files need the user's own free account. GrabCAD's terms allow personal, non-commercial use and no
redistribution, so no GrabCAD file is kept here: the cell, the Pi Zero, the microphone and the two candidate power
boards are drawn from their makers' or sellers' sizes by tools/drawn_parts.py (2026-12-16), in vendor/drawn/.
"""

GRABCAD = "a model is on GrabCAD (grabcad.com/library/{}), whose terms do not allow redistributing it"
MAKER = ("the maker publishes a STEP file of it (the URL here) with no licence to pass it on, so that file is not kept "
         "in the repository; drawn again in tools/drawn_parts.py from the maker's published sizes and measurements "
         "taken on that file (2026-12-16)")

SEARCHED = "2026-10-14: maker's site, distributors, GrabCAD, SnapMagic, Thingiverse"

MODEL_SOURCES = {
    "servo": {"kind": "drawing", "url": "https://www.feetechrc.com/568388.html",
              "searched": "Feetech publishes no STEP (spec PDF and drawings only). A reseller's STEP of unknown origin is "
                          "at https://aifitlab.com/products/feetech-sts3032-c036-servo-motor (8.2 MB; its table gives "
                          "A = 32 mm, which Feetech's drawing does not); it carries no licence to pass it on, was never "
                          "used by the CAD and is not kept in the repository (removed 2026-12-16)",
              "note": "drawn in the CAD from Feetech's drawing"},
    "cell": {"kind": "drawing", "url": "Molicel's INR-18650-P28A datasheet (molicel.com)",
             "file": "vendor/drawn/molicel-p28a.step",
             "searched": SEARCHED + ": Molicel publishes no CAD; " + GRABCAD.format("18650-li-ion-battery-4"),
             "note": "drawn at the P28A's datasheet maxima, 18.6 x 65.2 mm; 46 g"},
    "bms": {"kind": "placeholder", "note": "no board chosen; candidates: HX-2S-JH20 10A, HW-391 2S 20A (drawn from its "
                                             "listing's size: vendor/drawn/bms-hw-391.step)"},
    "buck6": {"kind": "drawing", "url": "https://www.hobbywing.com/en/products/ubec-10a-car79 (45 x 20 x 16.2 mm)",
              "searched": SEARCHED + ": no model by Hobbywing or anyone else"},
    "charger": {"kind": "placeholder",
                "note": "no board chosen; candidate: IP2326 2-3S balance charger (LX-LISC), drawn from its listing's "
                        "size: vendor/drawn/charger-ip2326-lx-lisc.step"},
    "sbc": {"kind": "drawing", "url": "https://datasheets.raspberrypi.com/rpizero2/raspberry-pi-zero-2-w-mechanical-drawing.pdf",
            "file": "vendor/drawn/raspberry-pi-zero-2-w.step",
            "searched": SEARCHED + ": Raspberry Pi publishes only a drawing (RP-008358-DS-1); "
                        + GRABCAD.format("raspberry-pi-zero-2-w-1"),
            "note": "drawn from the drawing; the CAD still has the board outline only"},
    "bus": {"kind": "drawing", "url": "https://www.waveshare.com/wiki/Bus_Servo_Adapter_(A)",
            "searched": MAKER, "file": "vendor/drawn/waveshare-bus-servo-adapter-a.step", "note": "Bus Servo Adapter (A)_3D.zip, 3.9 MB"},
    "buck": {"kind": "drawing", "url": "https://www.pololu.com/product/2858/resources",
             "searched": MAKER, "file": "vendor/drawn/pololu-d24v22f5.step", "note": "4 MB"},
    "imu": {"kind": "drawing", "url": "https://wiki.dfrobot.com/sen0142/ (layout PDF)",
            "searched": SEARCHED + ": DFRobot has none; the MPU-6050 models found elsewhere are the GY-521, a different board"},
    "wiring": {"kind": "lumped", "note": "22 servo leads and power wiring as one 28 g mass, not modelled as cables"},
    "display": {"kind": "drawing", "url": "https://www.waveshare.com/wiki/0.71inch_DualEye_LCD_Module",
                "searched": MAKER, "file": "vendor/drawn/waveshare-dualeye-lcd.step", "note": "0.71inch-DualEye-LCD-Module-3D-File.zip, 477 KB"},
    "camera": {"kind": "drawing", "url": "https://pip.raspberrypi.com/categories/1207-design-files",
               "searched": MAKER, "file": "vendor/drawn/camera-module-3-wide.step",
               "note": "RP-008154-DS-1-camera-module-3-step.zip, 9.5 MB: the Wide model, simplified, 23.86 x 25 x 11.4 mm"},
    "mic": {"kind": "drawing", "url": "https://invensense.tdk.com/wp-content/uploads/2015/02/INMP441.pdf",
            "file": "vendor/drawn/inmp441.step",
            "searched": SEARCHED + ": the breakout has no maker or drawing; " + GRABCAD.format("inmp441-i2s-microphone-module-1"),
            "note": "the breakout at its seller's size (13.8 x 11.3 mm), the microphone at InvenSense's package size"},
    "speaker": {"kind": "drawing", "author": "SnapMagic (SnapEDA) library",
                "url": "https://www.snapeda.com/parts/AS02008MR-HT-WP/PUI%20Audio%2C%20Inc./view-part/",
                "searched": MAKER, "file": "vendor/drawn/pui-as02008mr-ht-wp.step", "note": "PUI publishes a datasheet only; format not confirmed"},
    "amp": {"kind": "maker-step", "url": "https://github.com/adafruit/Adafruit_CAD_Parts/tree/main/3006%20MAX98357",
            "file": "vendor/adafruit/3006-max98357/3006 MAX98357.step", "note": "MIT licence, 296 KB"},
    "Bumpon SJ5303": {"kind": "drawing", "url": "https://www.3m.com/3M/en_US/p/d/v000057360/",
                      "searched": MAKER, "file": "vendor/drawn/3m-sj5303.step", "note": "zipped STEP, 3 KB"},
    "Bumpon SJ5302": {"kind": "drawing", "url": "https://www.3m.com/3M/en_US/p/d/b5005035183/",
                      "searched": MAKER, "file": "vendor/drawn/3m-sj5302.step", "note": "zipped STEP, 2 KB (page is the R25-adhesive variant)"},
    "insert ruthex M2-0.4-4": {"kind": "drawing", "url": "https://www.ruthex.de/pages/cad-daten",
                               "searched": MAKER, "file": "vendor/drawn/ruthex-rx-m2x4.step", "note": "1.2 MB"},
    "screw M2-0.4 x 5": {"kind": "standard", "standard": "ISO 14580 M2 x 5, from bd_warehouse"},
    "screw M2-0.4 x 4": {"kind": "standard", "standard": "ISO 14580 M2 x 4, from bd_warehouse"},
    "screw M2-0.4 x 6": {"kind": "standard", "standard": "ISO 14580 M2 x 6, from bd_warehouse"},
    "screw M2-0.4 x 10": {"kind": "standard", "standard": "ISO 14580 M2 x 10, from bd_warehouse"},
}
