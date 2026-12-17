"""Verify the adapted diagram's circuits, bonnet copper groups and source provenance, without a design runner."""
from __future__ import annotations

import json
import math

from hub_diagram import BASE, CHAINS, DRILL_INSET_MM, documents


class Circuit:
    def __init__(self):
        self.parent = {}
        self.labels = []

    def root(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.root(self.parent[x])
        return self.parent[x]

    def join(self, *points):
        for point in points[1:]:
            self.parent[self.root(point)] = self.root(points[0])

    def label(self, point, net):
        self.labels.append((point, net))

    def check(self):
        roots = {}
        for point, net in self.labels:
            root = self.root(point)
            assert root not in roots or roots[root] == net, (point, net, roots.get(root))
            roots[root] = net
        return roots


def along(points):
    yield tuple(points[0])
    for (c0, r0), (c1, r1) in zip(points, points[1:]):
        count = math.gcd(abs(c1 - c0), abs(r1 - r0))
        for k in range(1, count + 1):
            yield (c0 + (c1 - c0) * k // count, r0 + (r1 - r0) * k // count)


def turn(x, y, angle):
    return {0: (x, y), 90: (-y, x), 180: (-x, -y), 270: (y, -x)}[angle]


def point_segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = max(0, min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2)) if length2 else 0
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def segment_distance(a, b, c, d):
    cross = lambda u, v: u[0] * v[1] - u[1] * v[0]
    ab, cd, ac = (b[0] - a[0], b[1] - a[1]), (d[0] - c[0], d[1] - c[1]), (c[0] - a[0], c[1] - a[1])
    denominator = cross(ab, cd)
    if denominator and 0 <= cross(ac, cd) / denominator <= 1 and 0 <= cross(ac, ab) / denominator <= 1:
        return 0
    return min(point_segment_distance(a, c, d), point_segment_distance(b, c, d),
               point_segment_distance(c, a, b), point_segment_distance(d, a, b))


def verify_spacing(layout):
    """Nominal straight board routes only; solder blobs, flex and off-board tails need assembly inspection."""
    pitch = layout["board"]["pitch"]
    xy = lambda p: (p[0] * pitch, p[1] * pitch)
    wires = [w for w in layout["items"] if w["type"] == "wire"]
    columns = sorted(w["pts"][0][0] for w in wires if w["bare"] and len(w["pts"]) == 2
                     and w["pts"][0][0] == w["pts"][1][0] and abs(w["pts"][0][1] - w["pts"][1][1]) >= 10)
    assert len(columns) == 5
    rail_pitch = min((b - a) * pitch for a, b in zip(columns, columns[1:]))
    assert rail_pitch >= 4, ("bare rails need an unused column between them", columns)
    segments = []
    for w in wires:
        diameter = .127 * 92 ** ((36 - w["awg"]) / 39) if "awg" in w else (.6 if w["bare"] else .5)
        radius = diameter / 2 + (0 if w["bare"] else .35)
        segments.extend((w, xy(a), xy(b), radius) for a, b in zip(w["pts"], w["pts"][1:]))
    wire_gap, drill_gap = math.inf, math.inf
    for index, (w, a, b, radius) in enumerate(segments):
        for other, c, d, other_radius in segments[index + 1:]:
            if w["net"] == other["net"] or w["side"] != other["side"]:
                continue
            gap = segment_distance(a, b, c, d) - radius - other_radius
            assert gap > 0, ("different-net board routes overlap", w["id"], other["id"], gap)
            wire_gap = min(wire_gap, gap)
        for drill in (d for d in layout["items"] if d["type"] == "drill"):
            # A 0.5 mm uncertainty in both axes contains the full measured 15–16 mm inset range.
            gap = point_segment_distance(xy(drill["at"]), a, b) - radius - drill["dia"] / 2 - math.hypot(.5, .5)
            assert gap > 0, ("board route enters measured drill region", w["id"], drill["id"], gap)
            drill_gap = min(drill_gap, gap)
    return {"rail_columns": columns, "minimum_rail_centre_spacing_mm": rail_pitch,
            "minimum_nominal_same_face_different_net_wire_gap_mm": round(wire_gap, 3),
            "conservative_wire_to_drill_gap_with_measurement_range_mm": round(drill_gap, 3)}


def verify():
    layout, assembly = documents()
    assert layout == json.loads((BASE / "docs/hub_layout.perfboard.json").read_text()), "regenerate the hub layout"
    assert assembly == json.loads((BASE / "docs/hub_assembly.json").read_text()), "regenerate the hub assembly"
    ports = [i for i in layout["items"] if i["type"] == "part" and i["kind"] == "hdr3ra"]
    assert {p["id"] for p in ports} == set(CHAINS)
    assert sum(int(p["name"].split(" · ")[1].split()[0]) for p in ports) == 19
    side_columns = {"h01": 25, "h02": 25, "h03": 25, "h04": 3, "h06": 3}
    assert all(p["at"][0] == side_columns[p["id"]] for p in ports)
    c = Circuit()
    hole = lambda p: ("hub", *p)
    for p in ports:
        for k, net in enumerate(p["pinNets"]):
            dx, dy = turn(k, 0, p["rot"])
            h = hole((p["at"][0] + dx, p["at"][1] + dy))
            c.join(h, f"{p['id']}.{k + 1}")
            c.label(h, net)
    capacitor = next(i for i in layout["items"] if i["type"] == "part" and i["kind"] == "cap_lying")
    capacitor_pads = []
    for k, net in enumerate(capacitor["pinNets"]):
        dx, dy = turn(2 * k, 0, capacitor["rot"])
        pad = (capacitor["at"][0] + dx, capacitor["at"][1] + dy)
        capacitor_pads.append(f"{chr(64 + pad[1])}{pad[0]}")
        h = hole(pad)
        c.join(h, f"{capacitor['id']}.{k + 1}")
        c.label(h, net)
    for w in layout["items"]:
        if w["type"] != "wire":
            continue
        hs = [hole(p) for p in (along(w["pts"]) if w["bare"] else (w["pts"][0], w["pts"][-1]))]
        c.join(*hs)
        c.label(hs[0], w["net"])
        if w.get("tail", {}).get("to"):
            c.join(hs[-1], "splice:" + w["tail"]["to"])
    for l in layout["items"]:
        if l["type"] == "lead":
            c.join(hole(l["at"]), "lead:" + l["name"])
            c.label(hole(l["at"]), l["net"])
    for s in layout["splices"]:
        c.label("splice:" + s["id"], s["net"])
    c.check()
    # Every limb's D/V/G must reach the correct shared net, including both positive rails' splice.
    for index, expected in ((1, "lead:Bus adapter D"), (2, "splice:splice-plus"), (3, "splice:splice-minus")):
        assert len({c.root(f"{p['id']}.{index}") for p in ports} | {c.root(expected)}) == 1

    bonnet = next(p for p in assembly["parts"] if p["id"] == "bonnet")
    def copper(name):
        if name.startswith(("A", "B")) and "." in name:
            return "bonnet:" + name.split(".")[0]
        if name.startswith(("5V.", "3V3.", "GND.")):
            return "bonnet:" + name.split(".")[0]
        return "bonnet:" + {"C1": "SDA", "C2": "SCL", "C3": "TXD", "C4": "RXD"}.get(name, name)
    for name, net in (("5V.1", "5V"), ("3V3.1", "3V3"), ("GND.1", "-"),
                      ("SDA", "SDA"), ("SCL", "SCL"), ("TXD", "TXD"), ("RXD", "RXD")):
        c.label(copper(name), net)
    for link in bonnet["links"]:
        c.join(copper(link["from"]), copper(link["to"]))
        c.label(copper(link["from"]), link["net"])
    for h in bonnet["headers"]:
        for n, pin in enumerate(h["pins"], 1):
            c.join(f"bonnet:{h['id']}.{n}", copper(pin))
    known = {"ubec:in+": "+", "ubec:in-": "-", "ubec:out+": "5V", "ubec:out-": "-",
             "adapter:servo1.1": "D", "adapter:servo1.2": "+",
             "adapter:uart.1": "TXD", "adapter:uart.2": "RXD", "adapter:uart.3": "-",
             "imu:VIN": "3V3", "imu:GND": "-",
             "imu:SDA": "SDA", "imu:SCL": "SCL", "xt30:+": "+", "xt30:-": "-",
             "xt30:pack+": "+", "xt30:pack-": "-",
             "amp:VIN": "5V", "amp:GND": "-", "amp:BCLK": "BCLK", "amp:LRC": "LRCLK", "amp:DIN": "DOUT",
             "amp:OUT+": "SPK+", "amp:OUT-": "SPK-", "speaker:+": "SPK+", "speaker:-": "SPK-",
             "micl:SEL": "-", "micr:SEL": "3V3"}
    for mic in ("micl", "micr"):
        known.update({f"{mic}:3V": "3V3", f"{mic}:GND": "-", f"{mic}:BCLK": "BCLK", f"{mic}:WS": "LRCLK", f"{mic}:DOUT": "DIN"})
    for pad, net in (("GPIO18", "BCLK"), ("GPIO19", "LRCLK"), ("GPIO20", "DIN"), ("GPIO21", "DOUT")):
        c.label(copper(pad), net)
    for endpoint, net in known.items():
        c.label(endpoint, net)
    c.join("ubec:in-", "ubec:out-")  # common-ground UBEC, as in the source plan
    known.update({"r1:a": "RXD", "r1:b": "RXD"})  # R1, the series resistor in the adapter's RX output
    for endpoint in ("r1:a", "r1:b"):
        c.label(endpoint, known[endpoint])
    c.join("r1:a", "r1:b")  # a series resistor carries its net through
    taken = {pin for h in bonnet["headers"] for pin in h["pins"]} | {
        l[k] for l in bonnet["links"] for k in ("from", "to")}
    def node(end):
        """A cable soldered straight into a bonnet rail hole joins that rail's copper; the hole must be free."""
        if end.startswith("bonnet:") and not end.startswith("bonnet:J"):
            hole = end.split(":", 1)[1]
            assert hole.startswith(("5V.", "3V3.", "GND.")), end
            assert hole not in taken, end
            taken.add(hole)
            return copper(hole)
        return end
    for wire in assembly["cables"]:
        for end in (wire["from"], wire["to"]):
            assert end.startswith(("free:", "bonnet:", "lead:", "splice:")) or end in known, end
        if not wire["to"].startswith("free:"):
            c.join(node(wire["from"]), node(wire["to"]))
        c.label(node(wire["from"]), wire["net"])
    c.check()
    for pin, expected in (("VIN", "3V3.1"), ("GND", "GND.1"), ("SDA", "SDA"), ("SCL", "SCL")):
        assert c.root("imu:" + pin) == c.root(copper(expected)), pin
    assert c.root("adapter:uart.3") == c.root("splice:splice-minus")
    assert c.root(copper("5V.1")) != c.root(copper("3V3.1"))
    assert c.root(f"{capacitor['id']}.1") == c.root("splice:splice-plus")
    assert c.root(f"{capacitor['id']}.2") == c.root("splice:splice-minus")
    # The hub's C1 is on its board: no capacitor on leads anywhere.
    assert not any(p["kind"] == "capacitor_1000uf" for p in assembly["parts"])
    # R1 is in series with RX at the adapter end: the adapter's RX pin reaches the Pi only through it.
    assert [p["id"] for p in assembly["parts"] if p["kind"] == "resistor_axial"] == ["r1"]
    ends = {(w["from"], w["to"]) for w in assembly["cables"]}
    assert ("adapter:uart.2", "r1:a") in ends and ("r1:b", "bonnet:J2.2") in ends
    assert not any({a, b} == {"adapter:uart.2", "bonnet:J2.2"} for a, b in ends)
    assert sum("adapter:uart.2" in pair for pair in ends) == 1 and sum("bonnet:J2.2" in pair for pair in ends) == 1
    adapter_wires = [w for w in assembly["cables"] if any(w[k].startswith("adapter:") for k in ("from", "to"))]
    assert len(adapter_wires) == 5
    assert len([w for w in assembly["cables"] if w["to"].startswith("imu:")]) == 4
    # The upgrade is reserved, not fitted: it reaches the right pads and nothing fitted depends on it.
    for pad, end in (("GPIO18", "micr:BCLK"), ("GPIO18", "amp:BCLK"), ("GPIO19", "micl:WS"), ("GPIO19", "amp:LRC"),
                     ("GPIO20", "micl:DOUT"), ("GPIO20", "micr:DOUT"), ("GPIO21", "amp:DIN"),
                     ("5V.1", "amp:VIN"), ("3V3.1", "micl:3V"), ("GND.1", "amp:GND")):
        assert c.root(copper(pad)) == c.root(end), (pad, end)
    spare_ends = ("micl:", "micr:", "amp:", "speaker:", "bonnet:J5.", "bonnet:J6.")
    for wire in assembly["cables"]:
        assert wire.get("optional", False) == any(wire[k].startswith(spare_ends) for k in ("from", "to")), wire["id"]
    fitted = [h for h in bonnet["headers"] if not h.get("optional")]
    reserved = [h for h in bonnet["headers"] if h.get("optional")]
    assert not {p for h in fitted for p in h["pins"]} & {p for h in reserved for p in h["pins"]}
    strips = [int(p[1:].split(".")[0]) for h in bonnet["headers"] if h["id"] in ("J4", "J5", "J6") for p in h["pins"]]
    assert all(b - a >= 1 for a, b in zip(strips, strips[1:]))
    assert all(l.get("under") for l in bonnet["links"] if l["id"].startswith(("imu-", "j5-", "j6-")))
    return {"source_provenance": "matches crab files", "servo_connectors": 5, "servos": 19,
            "board_mm": [52, 32, 1.6], "drill_diameter_mm": 2.5, "drill_inset_mm": DRILL_INSET_MM,
            "side_header_columns": sorted(set(side_columns.values())),
            "connectors_per_side": {"left": 2, "right": 3},
            "adapter_conductors": 5,
            "imu_conductors": 4, "accidental_net_joins": 0, "all_chains_reach_common_D_V_G": True,
            "reserved_upgrade": {"headers": [h["id"] for h in reserved],
                                 "cables": sum(1 for w in assembly["cables"] if w.get("optional"))},
            "spacing": verify_spacing(layout),
            "capacitor": {"mount": "on-board, lying", "positive_pad": capacitor_pads[0], "negative_pad": capacitor_pads[1],
                          "solder_face_lead_tail_mm": capacitor["leadTail"]},
            "rx_series_resistor": {"id": "r1", "between": ["adapter:uart.2", "bonnet:J2.2"], "at": "adapter end"}}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
