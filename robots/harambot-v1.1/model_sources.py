"""Harambot v1.1 bought-part sources and hardware BOM mapping."""

import re

BEARING = "6703 ball bearing — 17 x 23 x 4 mm"
BEARING_URL = "https://bearingfinder.ntnamericas.com/item/deep-groove-ball-bearings/single-row-radial-ball-bearings/6703"
SKATE_BEARING = "604-Z ball bearing — 4 x 12 x 4 mm"
SKATE_BEARING_URL = "https://cdn.skfmediahub.skf.com/api/public/0901d196802809de/pdf_preview_medium/0901d196802809de_pdf_preview_medium.pdf"
BUS_ADAPTER = "Waveshare Bus Servo Adapter (A)"
CAMERA = "Raspberry Pi Camera Module 3 Wide"
PI3A = "Raspberry Pi 3 Model A+"
CSI_CABLE = "15-way 1 mm-pitch 30 mm CSI FFC (same-side contacts)"
HIP_FEED = "Feetech AMP2.0-3P hip-yaw feed (partial installed route)"

MAKER = ("the maker publishes a STEP file of it (the URL here) with no licence to pass it on, so that file is not kept "
         "in the repository; drawn again in tools/drawn_parts.py from the maker's published sizes and measurements "
         "taken on that file (2026-12-16)")

MODEL_SOURCES = {
    PI3A: {
        "kind": "drawing",
        "file": "Raspberry Pi 3 Model A+ (drawn).step",
        "url": "https://datasheets.raspberrypi.com/rpi3/raspberry-pi-3-a-plus-mechanical-drawing.pdf",
        "searched": "2026-10-20: Raspberry Pi publishes no STEP for the 3 A+, only its drawing RP-008330. A model is "
                    "on GrabCAD (grabcad.com/library/raspberry-pi-model-3-a-1, used here from 2026-11-04 to "
                    "2026-12-16), whose terms do not allow redistributing it.",
        "note": "Drawn by tools/drawn_parts.py (2026-12-16): PCB 65 x 56 x 1.4, the four 2.75 mm holes, and each "
                "connector's centre and height from the drawing; footprints, the processor, the radio module's can "
                "and the microSD socket are estimates. The header's pins are cut at its base (the bonnet socket "
                "holds them); the microSD card is drawn. 29 g retail mass.",
    },
    CAMERA: {
        "kind":"maker-step",
        "file":"../crab-bot/vendor/drawn/camera-module-3-wide.step",
        "url":"https://www.raspberrypi.com/products/camera-module-3/",
        "note":"Existing Raspberry Pi maker STEP reused 2026-11-04, no download. Full 25 x 23.862 mm PCB, "
               "FPC connector and autofocus lens; 4 g maker mass. Retains the 44 solids >=0.2 mm3 "
               "(99.57 percent of the STEP's volume). Four M2x6 screws and washers into a removable internal carrier."
    },
    CSI_CABLE: {
        "kind":"drawing","file":"mico_robot.py",
        "url":"https://www.tme.eu/en/details/10-15-a-0030-c/ffc-fpc-ribbon-cables/gct/10-15-a-0030-c-4-08-4-t/",
        "searched":"2026-11-04: GCT FFC10-TIN 10-15-A-0030-C-4-08-4-T, 15 contacts, 1 mm pitch, 30 mm, same-side contacts. No STEP downloaded.",
        "note":"Full-width 16 mm routing envelope, 0.2 mm body and 0.3 mm seated ends; "
               "30 mm centreline including 3 mm in each socket. 0.24 g is a scaled cable-mass estimate. "
               "Actual cable contact orientation, stiffness, bend suitability and installed retention need physical validation; "
               "supplier stock, price and delivery to Luxembourg are not checked."
    },
    HIP_FEED: {
        "kind": "drawing",
        "file": "mico_robot.py",
        "url": "https://github.com/ftservo/ftservo-wiki",
        "searched": "No new cable or connector CAD downloaded for this revision; the installed flexible route is drawn locally.",
        "note": "Two existing hip-yaw leads, modelled only from the socket exit to the backpack interior. "
                "3 mm round bundle is a clearance estimate; 3.5 mm minimum bend radius. "
                "Nominal AMP CT plug allowance 6.6 x 8 x 4.6 mm comes from parts/PARTS.md, not a measured supplied plug. "
                "The rest of each harness, service slack and connectors are not included in these tube solids.",
    },
    BUS_ADAPTER: {
        "kind": "drawing",
        "searched": MAKER, "file": "../crab-bot/vendor/drawn/waveshare-bus-servo-adapter-a.step",
        "url": "https://docs.waveshare.com/Bus_Servo_Adapter_A",
        "note": "Existing maker STEP reused on 2026-10-29, without downloading a new file. "
                "PCB 42 x 33 x 1.6 mm, four 2.5 mm holes on a 37 x 28 mm grid. "
                "Landscape on four integral posts inside the front belly, four DIN 84 M2x6 screws "
                "into RX-M2x4 inserts in the belly. Install with the shell removed, after fitting the IMU to the frame. "
                "9 g board mass is an estimate pending weighing. "
                "Low-profile soldered UART and D/V/G pigtails; exact leads and solder protrusions need physical validation.",
    },
    BEARING: {
        "kind": "drawing",
        "file": "mico_robot.py",
        "url": BEARING_URL,
        "searched": "2026-10-23: NTN maker catalogue has a 3D CAD/TraceParts link; no file downloaded.",
        "note": "Ten complete external joint bearings. CAD uses 17 mm bore, 23 mm OD, "
                "4 mm width on printed bosses; simplified separate inner/outer races. "
                "NTN 6703 open bearing is the dimensional/abutment and 4 g mass reference. "
                "Supplier/price and closure variant are not selected. Internal race profiles are approximate; "
                "this is a catalogue envelope model, not manufacturer STEP geometry.",
    },
    SKATE_BEARING: {
        "kind": "standard",
        "file": "rollerblade_hardware.py",
        "standard": "604-Z, 4 x 12 x 4 mm",
        "url": SKATE_BEARING_URL,
        "note": "Six per pair, one per wheel. Separate bd_warehouse 604-2Z catalogue races use the same "
                "mounting dimensions as 604-Z and export locally to STEP. The 2.1 g catalogue mass is "
                "distributed between the races. The hub has a 12.0 mm nominal pocket, and the inner race "
                "rides on the 3.9 mm continuous printed shaft between two support collars.",
    },
}

DIN84 = {length: f"DIN 84 M2x{length} slotted cheese-head screw" for length in (6, 10, 12)}
WASHER = "ISO 7089 M2 flat washer"
NUT = "ISO 4032 M2 hex nut"
INSERT = "ruthex RX-M2x4 heat-set insert"
CASE_SCREW = "TP 2x6 lens-head thread-forming screw for plastics (servo case corners)"
for _length, _name in DIN84.items():
    MODEL_SOURCES[_name] = {
        "kind": "standard", "file": "din84_hardware.py", "standard": f"DIN 84 M2x{_length}, pitch 0.4 mm",
        "url": "https://www.accu.co.uk/slotted-cheese-head-screws/201953-SFE-M2-6-BR",
        "note": "bd_warehouse cheese-head builder with explicit DIN 84 M2 parameters: "
                "3.8 mm maximum head, 1.3 mm height, 0.5 mm slot. Shared stock; no new purchase.",
    }
for _name, _standard in ((WASHER, "ISO 7089 M2"), (NUT, "ISO 4032 M2")):
    MODEL_SOURCES[_name] = {"kind": "standard", "file": "din84_hardware.py", "standard": _standard,
                            "note": "Generated locally by bd_warehouse; no vendor download."}
MODEL_SOURCES[INSERT] = {
    "kind": "standard", "file": "fasteners.py", "standard": "ruthex RX-M2x4",
    "url": "https://www.igo3d.com/mediafiles/Sonstiges/Ruthex/ruthex_Datenblatt_RX-Serie.pdf",
    "note": "Catalogue envelope in general mounts; existing maker STEP in sole and palm mounts. "
            "4 mm insert, 3.2 mm pilot; shared maker file ../crab-bot/vendor/drawn/ruthex-rx-m2x4.step.",
}
MODEL_SOURCES[CASE_SCREW] = {
    "kind": "standard", "file": "fasteners.py", "standard": "TP 2x6 thread-forming screw for plastics",
    "url": "https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50",
    "note": "minischrauben.com tphtx-2-26-50: 4.5 mm lens head, 1.6 mm high, TX6, A2 (checked 2026-10-26), "
            "modelled as a cylinder head of that envelope. 68 in the servo case corners, gripping the case's "
            "1.6 mm end-wall holes. The 120 horn screws are DIN 84 M2x6. Separate from the servo's internal "
            "and horn-centre screws.",
}


def bom_of(name: str) -> str | None:
    """Count one complete bearing per outer race; use exported CAD dimensions."""
    if name.startswith("Cable hip yaw "):
        return HIP_FEED
    if name == BUS_ADAPTER:
        return BUS_ADAPTER
    if name.startswith("Camera Raspberry Pi Camera Module 3 Wide"):
        return CAMERA
    if name == "Compute board Raspberry Pi 3 Model A+":
        return PI3A
    if name.startswith("Cable CSI ribbon"):
        return CSI_CABLE
    match = re.fullmatch(r"Bearing (\d+(?:\.\d+)?x\d+(?:\.\d+)?x\d+(?:\.\d+)?) (outer|inner) race \(.+\)", name)
    if match:
        if match[2] == "inner":
            return None
        size = tuple(float(value) for value in match[1].split("x"))
        return BEARING if size == (17, 23, 4) else f"Ball bearing — {match[1]} mm (CAD dimensions)"
    if re.match(r"^Screw J\d+ case ", name):
        return CASE_SCREW
    screw = re.search(r"\(DIN 84 M2x(6|10|12)\)$", name)
    if screw:
        return DIN84[int(screw[1])]
    if name.startswith("Insert ") and "ruthex RX-M2x4" in name:
        return INSERT
    if name.startswith("Washer ") and "ISO 7089 M2" in name:
        return WASHER
    if name.startswith("Rollerblade "):
        if re.search(r": Wheel \d+ bearing 604-Z outer race$", name):
            return SKATE_BEARING
        if re.search(r": Axle \d+ bearing 604-Z inner race$", name):
            return None
        if re.search(r": Axle \d+ screw (left|right)$", name):
            return DIN84[10]
        if re.search(r": Axle \d+ nut (left|right)$", name):
            return NUT
        if re.search(r": Axle \d+ washer (left|right)$", name):
            return WASHER
    return "bought"
