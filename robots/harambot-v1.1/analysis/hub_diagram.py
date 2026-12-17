"""Derive Harambot's hub diagram from the crab's source-of-truth planner files.

Run with the repository Python. Only Harambot files are written. The shared renderer reads the resulting
layout/assembly through electronics.json; rerun after changing the crab plan or Harambot's board dimensions.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE.parent / "crab-hd1910-hang/docs"
CHAINS = {
    "h01": ("RL", "Right leg · 5 servos"),
    "h02": ("N", "Neck · 3 servos"),
    "h03": ("RA", "Right arm · 3 servos"),
    "h04": ("LL", "Left leg · 5 servos"),
    "h06": ("LA", "Left arm · 3 servos"),
}
DRILL_INSET_MM = 15.5  # User's measured range is 15–16 mm from the top and the nearest side.
# Reserved upgrade: nothing below is fitted yet. Bonnet strip -> (signal, net, where its underside link goes).
MIC_HEADER = ((9, "3V3", "3V3", "3V3.2"), (10, "GND", "-", "GND.11"), (11, "BCLK", "BCLK", "GPIO18"),
              (12, "LRCLK", "LRCLK", "GPIO19"), (13, "DIN", "DIN", "GPIO20"))
AMP_HEADER = ((15, "5V", "5V", "5V.8"), (16, "GND", "-", "GND.17"), (17, "BCLK", "BCLK", "A11.2"),
              (18, "LRCLK", "LRCLK", "A12.2"), (19, "DOUT", "DOUT", "GPIO21"))
MIC_PORTS = ("3V", "GND", "BCLK", "WS", "DOUT")
AMP_PORTS = ("VIN", "GND", "BCLK", "LRC", "DIN")


def cad_dimensions():
    values = {}
    for node in ast.parse((BASE / "mico_robot.py").read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Tuple) and [x.id for x in target.elts] == ["PB_W", "PB_H", "PB_T"]:
            values.update(zip(("w", "h", "t"), ast.literal_eval(node.value)))
    # PB_MOUNT_EDGE (the four corner mounts) left the CAD with the backpack; the diagram uses the two measured drills.
    assert set(values) == {"w", "h", "t"}
    return values


def documents():
    layout = json.loads((SOURCE / "hub_layout.perfboard.json").read_text())
    assembly = json.loads((SOURCE / "hub_assembly.json").read_text())
    dims = cad_dimensions()
    assert dims == {"w": 52, "h": 32, "t": 1.6}
    assert layout["version"] == 1 and layout["board"]["pitch"] == 2
    provenance = {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
                  for name in ("hub_layout.perfboard.json", "hub_assembly.json")}
    layout["source"] = {"robot": "crab-hd1910-hang", "sha256": provenance}
    layout["name"] = "Harambot hub · 5 ports"
    layout["notes"] = (
        "Derived from crab-hd1910-hang's hub layout of 29 Oct. Same two positive rails, common ground, paired data "
        "rails, insulated top jumpers and off-board power splices. Five chains: legs 5+5, arms 3+3, neck 3. "
        "The board is 52 x 32 x 1.6 mm. Two 2.5 mm drilled holes are 15–16 mm from the top and their nearest "
        "side, shown at 15.5 mm nominal. Two servo headers are on the left and three on the right, all using "
        "the third slots from their edges: columns 3 and 25. "
        "Bare rails use columns 10/12/14/16/18, 4 mm apart, with staggered insulated jumper landings. "
        "The robot CAD still has the preceding four corner mounts. Adapter D/V leave at O10/O12; its ground "
        "returns through the bonnet's UART ground as in the crab source. C1 lies on the board, + at J16 and "
        "striped negative at J14, directly on the power and ground rails. Its untrimmed leads extend 3 mm through the solder "
        "face, with an underside polarity label. Solder the insulated jumpers below it first. "
        "The can and jumpers exceed the shell's "
        "6 mm component allowance; installed clearance and retention still need validation. "
        "The long leads are shown for identification; trim real leads at the solder joint after soldering. "
        "Placement and cable bends are schematic; the diagram is not an installed harness."
    )
    layout["status"] = "5 chains / 19 servos · 52 × 32 mm · 4 mm rail pitch · two Ø2.5 mm drills at 15.5 mm nominal inset"
    layout["sides"] = {"top": "Components · faces the rear shell", "bottom": "Solder · faces the cradle"}
    layout["edges"] = {"r0": "bottom · row A", "r1": "top · row Q"}
    layout["pieces"] = [{"id": "hub", "name": "Harambot power hub", "c0": 1, "c1": 27, "r0": 1, "r1": 17}]
    # Preserve the source's two-left / three-right arrangement, at the third slots from the side edges.
    # Leave an unused column between every bare rail; fan insulated jumpers out from the fixed 2 mm
    # connector pins into separate lanes, avoiding the measured drill regions and the capacitor leads.
    column = {3: 3, 4: 2, 6: 10, 11: 12, 17: 16, 22: 18, 24: 26, 25: 25}
    removed = {"h05", "s07", "s08", "c09", "w12", "w13", "w25", "w35", "w36", "w46", "w51"}
    jumpers = {
        "w11": [[2, 13], [6, 13], [6, 12], [14, 12]],
        "w14": [[2, 4], [6, 4], [6, 7], [12, 7]],
        "w17": [[26, 14], [22, 14], [22, 13], [16, 13]],
        "w18": [[26, 10], [23, 10], [23, 11], [14, 11]],
        "w19": [[26, 9], [22, 9], [22, 7], [16, 7]],
        "w21": [[26, 4], [23, 4], [23, 3], [16, 3]],
        "w50": [[10, 8], [18, 8]],
    }
    items = []
    for original in layout["items"]:
        if original["id"] in removed:
            continue
        item = copy.deepcopy(original)
        if "at" in item:
            c, r = item["at"]
            item["at"] = [column.get(c, c), r + 1]
        if "pts" in item:
            item["pts"] = [[column.get(c, c), r + 1] for c, r in item["pts"]]
        if item["id"] in CHAINS:
            item["label"], item["name"] = CHAINS[item["id"]]
        if item["id"] in jumpers:
            item["pts"] = jumpers[item["id"]]
        elif item["id"] in {"w30", "w31", "w32"}:
            item["pts"][-1][1] = 2  # dedicated UBEC input pads on row B, clear of jumper solder joints
        elif item["id"] == "l52":
            item["at"] = [14, 2]
        elif item["id"] == "l53":
            item["at"] = [16, 2]
        items.append(item)
    for n, x in enumerate((-dims["w"] / 2 + DRILL_INSET_MM, dims["w"] / 2 - DRILL_INSET_MM), 1):
        y = dims["h"] / 2 - DRILL_INSET_MM
        items.append({"id": f"mount-{n}", "type": "drill", "at": [14 + x / 2, 9 + y / 2],
                      "dia": 2.5, "label": f"Ø2.5 · {'left' if n == 1 else 'right'}"})
    items.extend([
        {"id": "c09", "type": "part", "kind": "cap_lying", "side": "top", "at": [16, 10], "rot": 180,
         "label": "C1", "name": "1000 µF 16 V, lying", "pinNets": ["+", "-"], "leadTail": 3},
    ])
    layout["items"] = items
    # Retain the source's three power-rail tails and its two off-board splices.
    assembly["note"] = (
        "Derived from the crab's hub_assembly.json. Same Pi/bonnet, UART, UBEC and XT30 wiring. Harambot uses an "
        "external chest-mounted BNO085, a four-way I2C header and four added underside links on the bonnet. "
        "The adapter stays on the front belly, the hub on the rear shell; scene placement is schematic. "
        "No extra hub-to-adapter ground is added: use the source plan's UART ground."
    )
    assembly["nets"].extend([
        {"id": "3V3", "name": "3.3 V (Pi pins 1, 17)", "color": "#c6a042"},
        {"id": "SDA", "name": "I2C SDA (Pi pin 3)", "color": "#429bc1"},
        {"id": "SCL", "name": "I2C SCL (Pi pin 5)", "color": "#d4ae49"},
        {"id": "BCLK", "name": "I2S BCLK (GPIO18, Pi pin 12)", "color": "#d46a9f"},
        {"id": "LRCLK", "name": "I2S LRCLK (GPIO19, Pi pin 35)", "color": "#8fb84e"},
        {"id": "DIN", "name": "I2S data from the mics (GPIO20, Pi pin 38)", "color": "#5d7fd6"},
        {"id": "DOUT", "name": "I2S data to the amp (GPIO21, Pi pin 40)", "color": "#c75f4a"},
        {"id": "SPK+", "name": "Speaker +", "color": "#b5546a"},
        {"id": "SPK-", "name": "Speaker −", "color": "#6b6f78"},
    ])
    bonnet = next(p for p in assembly["parts"] if p["id"] == "bonnet")
    bonnet["support"] = "harambot-carrier"
    bonnet["detail"] = (
        "Adafruit 3203, 65 × 30 mm, plugged onto the head Pi's 40-pin header, 11 mm above it. "
        "The existing Harambot M2 carrier retains both boards. J1 is UBEC 5 V, J2/J3 the adapter UART, "
        "J4 the external chest IMU. Strips A9–A13 and A15–A19 and the plug area below them stay empty for the optional "
        "J5 (mics) and J6 (amp); the camera uses the Pi's CSI connector and nothing here. The bonnet's own rails and "
        "isolated three-hole strips are used; nothing is soldered to the Pi's header pins."
    )
    bonnet["headers"].append({"id": "J4", "name": "Chest IMU · 3.3 V / GND / SDA / SCL",
                              "pins": ["A3.1", "A4.1", "A5.1", "A6.1"], "toward": "-y", "plug": "dupont",
                              "note": "Four-way harness to the upper STEMMA QT socket on the chest IMU. VIN uses 3.3 V. "
                                      "Installed, this plug points up the head: the harness turns back round the board to the neck."})
    bonnet["links"].extend([
        # The header body and plug lie over these holes: solder on the underside so the top stays flat.
        {"id": "imu-vin", "name": "IMU VIN to 3.3 V rail", "from": "A3.3", "to": "3V3.1", "net": "3V3", "under": True},
        {"id": "imu-gnd", "name": "IMU ground to GND rail", "from": "A4.3", "to": "GND.7", "net": "-", "under": True},
        {"id": "imu-sda", "name": "IMU SDA to Pi pin 3", "from": "A5.2", "to": "SDA", "net": "SDA", "under": True},
        {"id": "imu-scl", "name": "IMU SCL to Pi pin 5", "from": "A6.2", "to": "SCL", "net": "SCL", "under": True},
    ])
    for header, name, rows, note in (
            ("J5", "Optional · mics · 3.3 V / GND / BCLK / LRCLK / DIN", MIC_HEADER,
             "Not fitted. One five-way plug, its harness forking to both ears. Mics share the clocks and data line."),
            ("J6", "Optional · amp · 5 V / GND / BCLK / LRCLK / DOUT", AMP_HEADER,
             "Not fitted. 5 V comes straight off the rail, not through the Pi's 0.4 mm trace.")):
        bonnet["headers"].append({"id": header, "name": name, "pins": [f"A{strip}.1" for strip, *_ in rows],
                                  "toward": "-y", "plug": "dupont", "note": note, "optional": True})
        bonnet["links"].extend({"id": f"{header.lower()}-{signal.lower()}", "name": f"{header} {signal}",
                                "from": f"A{strip}.3", "to": to, "net": net, "under": True, "optional": True}
                               for strip, signal, net, to in rows)
    for part in assembly["parts"]:
        if part["id"] == "adapter":
            part["detail"] = (
                "Waveshare Bus Servo Adapter (A), landscape on four posts inside the front belly. "
                "D/V connect to the hub; TX/RX/GND to bonnet J2/J3 (five conductors total). "
                "The source plan returns ground through UART. Jumper A, DC jack, power terminal and USB unused. "
                "Fit low-profile leads to the removed shell after fastening the IMU to the chest; verify the "
                "adapter's labelled pin order on the actual board."
            )
        elif part["id"] == "ubec":
            part["detail"] = (
                "Hobbywing UBEC 3A, set to 5 V. Input leads solder to the hub's B14 (−) and B16 (+), "
                "following the crab plan. Output passes through its ferrite ring to bonnet J1's 5 V/GND rails."
            )
    assembly["parts"].extend([
        {"id": "imu", "kind": "bno085", "name": "BNO085 · chest IMU", "at": [-88, 53, 0],
         "detail": "Adafruit BNO085, 22.86 × 25.4 mm in its chest orientation. Four M2 fixings between the shoulder-pitch servos. Upper STEMMA QT: 3.3 V, GND, SDA, SCL to bonnet J4. Fit before the neck mount and shell; the second QT socket is unused."},
        {"id": "micl", "kind": "ics43434", "name": "Mic L · optional", "at": [-178, -82, 0], "optional": True,
         "detail": "Optional. Adafruit 6049 ICS-43434 in the left ear (the CAD has this one). SEL to GND on the board: left channel. Check the pad order on the board."},
        {"id": "micr", "kind": "ics43434", "name": "Mic R · optional", "at": [-152, -82, 0], "optional": True,
         "detail": "Optional. Adafruit 6049 ICS-43434 in the right ear. SEL to 3.3 V on the board: right channel. The CAD's right ear has no pocket yet. Check the pad order on the board."},
        {"id": "amp", "kind": "max98357", "name": "Amp · optional", "at": [-122, -86, 0], "optional": True,
         "detail": "Optional. Adafruit 3006 MAX98357, 5 V. GAIN and SD unconnected. In the head, so no I2S crosses the neck; no seat in the CAD yet. Needed to drive the speaker."},
        {"id": "speaker", "kind": "oval_speaker", "name": "Speaker · optional", "at": [-94, -92, 0], "optional": True,
         "detail": "Optional. Adafruit 3923, 8 ohm 1 W, 30 × 20 × 5 mm, on the amp's screw terminal. Limit the volume in software: the amp can exceed 1 W at 5 V. No seat in the CAD yet."},
        {"id": "camera", "kind": "imx708", "name": "Camera · optional", "at": [-78, -28, -12], "optional": True,
         "detail": "Optional. IMX708 120 degrees on the Pi's CSI connector, nothing on the bonnet. The CAD has only a lens stand-in in the nose: check the real module against the nose."},
    ])
    # R1: a series resistor in the adapter's RX output, at the adapter end of the wire to the Pi.
    assembly["parts"].append(
        {"id": "r1", "kind": "resistor_axial", "name": "R1 · 1 kΩ in RX", "at": [-58, 46, 8], "rot": 180,
         "detail": "1 kΩ, 1/4 W axial, in series with the wire from the adapter's RX pin to the Pi's RXD (bonnet J2), "
                   "soldered in at the adapter end and sleeved. It limits the current the adapter drives into the "
                   "wire on each edge. Added 2026-12-01 against the spike train that corrupted servo replies. "
                   "Measured that evening, on the bench supply, at three stages up to the fully reassembled robot: "
                   "every reply corrupt before it; with it, no corrupt reply in about 160,000 (pings flat out, CPU "
                   "load, IMU polled at 100 Hz, each servo alone, cables moved by hand) and no spikes on the line. "
                   "Not yet measured on battery power. No pull-up on the Pi side of it (with 1 kΩ in series a "
                   "2.2 kΩ pull-up would lift a low to about 1 V); the Pi's internal pull-up is fine. If spikes "
                   "ever return, the next step is 220 pF from RXD to ground at the Pi. Scene placement is schematic."})
    rx = next(c for c in assembly["cables"] if c["id"] == "c-uart-rx")
    rx["from"] = "r1:b"
    rx["name"] = "UART RXD · R1 to the Pi"
    rx["detail"] = "From R1 to Pi pin 10 (RXD) at bonnet J2: the long part of the RX wire, after the resistor."
    assembly["cables"].append(
        {"id": "c-uart-rx-r1", "name": "UART RXD · adapter to R1", "from": "adapter:uart.2", "to": "r1:a",
         "net": "RXD", "awg": 26,
         "detail": "The adapter's RX pin to R1, as short as it can be made: the resistor belongs at the adapter end."})
    for cable in assembly["cables"]:
        cable["detail"] = (cable.get("detail", "").replace("N6", "O10").replace("N11", "O12")
                           .replace("B17", "B16").replace("B15 (joined to the - rail at B14)", "B14 (the ground rail)"))
    for pin, (net, port, pin_no) in enumerate((("3V3", "VIN", 1), ("-", "GND", 6), ("SDA", "SDA", 3), ("SCL", "SCL", 5)), 1):
        assembly["cables"].append({"id": f"c-imu-{port.lower()}", "name": f"Chest IMU · {port}",
                                   "from": f"bonnet:J4.{pin}", "to": f"imu:{port}", "net": net,
                                   "detail": f"One conductor of the four-wire STEMMA QT harness. Bonnet to Pi physical pin {pin_no}; {port}. Service loop through the neck; shown route is schematic."})
    def spare(id, name, a, b, net, detail="Optional, not fitted. Stays in the head; route schematic."):
        return {"id": id, "name": name, "from": a, "to": b, "net": net, "awg": 26, "optional": True, "detail": detail}
    for mic in ("micl", "micr"):
        assembly["cables"].extend(spare(f"c-{mic}-{port.lower()}", f"{mic[-1].upper()} ear · {port}", f"bonnet:J5.{pin}",
                                        f"{mic}:{port}", net)
                                  for pin, (port, (_, _, net, _)) in enumerate(zip(MIC_PORTS, MIC_HEADER), 1))
    assembly["cables"].extend([
        spare("c-micl-sel", "Left ear · SEL to GND", "micl:SEL", "micl:GND", "-", "On the mic board: selects the left channel."),
        spare("c-micr-sel", "Right ear · SEL to 3.3 V", "micr:SEL", "micr:3V", "3V3", "On the mic board: selects the right channel."),
    ])
    assembly["cables"].extend(spare(f"c-amp-{port.lower()}", f"Amp · {port}", f"bonnet:J6.{pin}", f"amp:{port}", net)
                              for pin, (port, (_, _, net, _)) in enumerate(zip(AMP_PORTS, AMP_HEADER), 1))
    assembly["cables"].extend([
        spare("c-spk-p", "Speaker +", "amp:OUT+", "speaker:+", "SPK+"),
        spare("c-spk-m", "Speaker −", "amp:OUT-", "speaker:-", "SPK-"),
    ])
    return layout, assembly


def main():
    layout, assembly = documents()
    for name, doc in (("hub_layout.perfboard.json", layout), ("hub_assembly.json", assembly)):
        path = BASE / "docs" / name
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        print(path.relative_to(BASE))


if __name__ == "__main__":
    main()
