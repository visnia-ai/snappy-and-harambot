"""Standard fastener library: screws, nuts and heat-set inserts with their catalogue dimensions.

Every fastener is a real catalogue part (ISO / DIN number or the vendor part), modelled as simple solids:
the screw as its nominal-diameter shank plus head, the nut / insert with its thread minor diameter as the bore
(where the screw thread engages). Dimensions in mm.
"""
import math

from kernel import Part, Vector

# Thread-forming screws for plastics: they cut their own thread in a 1.6 mm pilot hole. d = nominal diameter.
# The servo cases take minischrauben.com's TP 2x6 lens-head screw for plastics (tphtx-2-26-50: 4.5 mm head,
# 1.6 mm high, TX6, A2; checked 2026-10-26), modelled as a cylinder head of that envelope.
THREAD_FORMING = {
    # d: head diameter dk, head height k, pilot hole, clearance hole (printed)
    2.0: {"dk": 4.5, "k": 1.6, "pilot": 1.6, "clear": 2.4, "std": "TP 2.0 mm thread-forming for plastics, lens head"},
}
THREAD_FORMING_LENGTHS = [4, 5, 6, 8, 10, 12, 14, 16, 20]

# ISO 7380-1 button-head hex-socket machine screws.
ISO7380 = {
    2.0: {"dk": 3.5, "k": 1.3, "clear": 2.4},
    2.5: {"dk": 4.7, "k": 1.5, "clear": 2.9},
    3.0: {"dk": 5.7, "k": 1.65, "clear": 3.4},
}
ISO7380_LENGTHS = [4, 5, 6, 8, 10, 12, 14, 16, 20, 25]

# ISO 4032 hex nuts: width across flats s, thickness m, thread minor diameter.
ISO4032 = {2.0: {"s": 4.0, "m": 1.6, "minor": 1.57}, 2.5: {"s": 5.0, "m": 2.0, "minor": 2.01}, 3.0: {"s": 5.5, "m": 2.4, "minor": 2.46}}

# Heat-set threaded inserts for plastics (ruthex RX-M2x4 / RX-M3x5.7 class, brass, knurled):
# OD, length, recommended hole diameter in the printed part, thread minor diameter.
INSERTS = {
    2.0: {"od": 3.6, "len": 4.0, "hole": 3.2, "minor": 1.57, "std": "ruthex RX-M2x4 heat-set insert"},
    3.0: {"od": 4.6, "len": 5.7, "hole": 4.0, "minor": 2.46, "std": "ruthex RX-M3x5.7 heat-set insert"},
}


def screw_shape(d, L, dk, k, head_at, u):
    """Shank (nominal diameter) from the head underside `head_at` along unit `u`, head on the other side."""
    u = Vector(u).normalize()
    shank = Part.makeCylinder(d / 2, L, head_at, u)
    head = Part.makeCylinder(dk / 2, k, head_at - u * k, u)
    return shank.fuse(head).removeSplitter()


def nut_shape(d, at, u):
    """Hex nut whose bearing face is at `at`, body along +u."""
    n = ISO4032[d]
    u = Vector(u).normalize()
    r = n["s"] / math.sqrt(3)  # circumradius of the hexagon
    a = Vector(1, 0, 0) if abs(u.x) < 0.9 else Vector(0, 1, 0)
    e1 = u.cross(a).normalize()
    e2 = u.cross(e1)
    pts = [at + e1 * (r * math.cos(math.pi / 3 * i)) + e2 * (r * math.sin(math.pi / 3 * i)) for i in range(6)]
    face = Part.Face(Part.makePolygon(pts + [pts[0]]))
    body = face.extrude(u * n["m"])
    return body.cut(Part.makeCylinder(n["minor"] / 2, n["m"] + 0.2, at - u * 0.1, u))


def insert_shape(d, top_at, u):
    """Heat-set insert seated with its top face at `top_at`, body along +u (into the part)."""
    i = INSERTS[d]
    u = Vector(u).normalize()
    body = Part.makeCylinder(i["od"] / 2, i["len"], top_at, u)
    return body.cut(Part.makeCylinder(i["minor"] / 2, i["len"] + 0.2, top_at - u * 0.1, u))


def pick_length(lengths, need_min, need_max):
    """Shortest catalogue length in [need_min, need_max], or None."""
    for L in lengths:
        if need_min - 1e-6 <= L <= need_max + 1e-6:
            return L
    return None
