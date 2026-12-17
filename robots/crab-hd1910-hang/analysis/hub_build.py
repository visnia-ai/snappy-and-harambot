"""The hub's build: its layout on the 2.0 mm perfboard joint by joint, a check of that layout, the build guide's figures
and the guide as one page (docs/hub_build.md -> out/hub_build/hub_build.html).

    .venv/bin/python robots/crab-hd1910-hang/analysis/hub_build.py

The board is 28 x 52 mm (14 x 26 pitches), cut along hole lines from the 6 x 8 cm board (cad/crab_hd1910.py: HUB,
HUB_HOLES, HUB_SOCK). Holes are named (c, r): c 0..14 from the BACK edge (the battery's side) to the FRONT, r 0..26 from
the robot's RIGHT edge to its LEFT; the cut edges run through the holes of c 0 and 14, r 0 and 26, so the holes used are
c 1..13, r 1..25. Hole (c, r) is at x = 2c mm from the back edge, y = 2r mm from the right edge.

Underneath (the solder side, facing the bottom plate) each side has its own three tracks: the data wire along the
outermost row (26 AWG), the - rail next to it (18 AWG), the + rail further in (18 AWG, clear of the standoff), each
pin joined to its track by a solder bridge or a short 26 AWG jumper. The three nets meet the inputs (XT30, regulator,
bus adapter) in three splices just in front of the front edge. On top: the six headers and the capacitor.

The check: every pin on its net and the nets apart (connectivity); bare copper of different nets at least BARE_GAP mm
apart (a header's own neighbouring pins aside: they are 2 mm apart by design); no wire lying on bare copper of another
net; nothing under the board within the standoffs' hex bodies; nothing over the screws' heads or the headers on top.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "out" / "hub_build"
P = 2.0                                         # mm, the grid
NC, NR = 14, 26                                 # pitches: the board's length (back to front) and width (right to left)
PORTS = {"right": [("RR", 2), ("RM", 7), ("RF", 12)], "left": [("LR", 2), ("LM", 7), ("LF", 12)]}
TAIL_ROW = {"right": 4, "left": 22}
NAMES = {"RR": "right rear leg", "RM": "right middle leg", "RF": "right arm",
         "LR": "left rear leg", "LM": "left middle leg", "LF": "left arm"}
STANDOFFS = [(7, 7), (7, 19)]                   # drilled 3.0 mm (M2.5 clearance)
HEX_R = 2.9                                     # the M2.5 hex standoff's corners (5 mm across flats), under the board
HEAD_R = 2.25                                   # the M2.5 x 4 screw's head on top (ISO 14580: 4.5 mm)
R18, R26 = 1.0, 0.65                            # silicone wire: half its outside diameter (18 AWG, 26 AWG), mm
JOINT = 0.75                                    # a soldered pad's radius
BRIDGE = 0.6                                    # a solder bridge's half width
WIN = 1.0                                       # a stripped window: its half length along the wire
BARE_GAP = 0.8                                  # the least gap between bare copper of different nets, mm
HEADER_GAP = 0.6                                # ... where a bridge leaves a header's tail past its 2 mm neighbours
NETS = {"D": "data", "P": "+ 7.4 V", "G": "- (ground)"}
COL = {"D": "#7d3cc8", "P": "#d42a2a", "G": "#1e1e1e"}


def pins(side, c):
    """A header's three tails: [(net, pin number, (c, r))]. Looking into a port with its key slot toward the board,
    pin 1 (data) is on the left: on the right-hand edge that is toward the back, on the left-hand edge toward the front."""
    r = TAIL_ROW[side]
    order = [c - 1, c, c + 1] if side == "right" else [c + 1, c, c - 1]
    return [(n, k + 1, (cc, r)) for k, (n, cc) in enumerate(zip("DPG", order))]


def mirror(r):
    return NR - r


# ---------------------------------------------------------------------------------------------------- the layout
def layout():
    """Everything on the board: tails, bridges, rails, jumpers, the capacitor's legs, the splices, the steps."""
    L = dict(tails=[], bridges=[], rails=[], jumpers=[], legs=[], splices={})
    for side, ports in PORTS.items():
        s = 1 if side == "right" else -1                       # rows count inward from the right edge, or the left's
        row = (lambda k: k) if side == "right" else mirror      # k rows in from this side's edge
        for name, c in ports:
            for net, pin, (cc, rr) in pins(side, c):
                L["tails"].append(dict(net=net, pad=(cc, rr), port=name, pin=pin, step=2))
            d, p_, g = [q for _, _, q in pins(side, c)]
            # data: out one row to the edge side, then a jumper over the - rail to the data wire
            L["bridges"].append(dict(net="D", pads=[d, (d[0], row(3))], step=3))
            # -: out two rows to the edge side, onto the - rail
            L["bridges"].append(dict(net="G", pads=[g, (g[0], row(3)), (g[0], row(2))], step=3))
            # +: in one row
            L["bridges"].append(dict(net="P", pads=[p_, (p_[0], row(5))], step=3))
            L["jumpers"].append(dict(net="D", path=[(d[0], row(3)), (d[0], row(1))], step=5,
                                     note=f"{name} data: over the - rail to the data wire"))
            if c == 7:                                         # round the standoff: along row 5 to column 5, then in
                path = [(c, row(5)), (5, row(5)), (5, row(10))]
            else:
                path = [(c, row(5)), (c, row(10))]
            L["jumpers"].append(dict(net="P", path=path, step=6, note=f"{name} +: in to the + rail"))
        dcols = [pins(side, c)[0][2][0] for _, c in ports]
        gcols = [pins(side, c)[2][2][0] for _, c in ports]
        pcols = [c for _, c in ports] + [5]
        tag = "R" if side == "right" else "L"
        L["rails"] += [
            dict(id=f"D_{tag}", net="D", gauge=26, row=row(1), c0=min(dcols), windows=sorted(dcols), step=4),
            dict(id=f"G_{tag}", net="G", gauge=18, row=row(2), c0=min(gcols), windows=sorted(gcols), step=4),
            dict(id=f"P_{tag}", net="P", gauge=18, row=row(10), c0=2,
                 windows=sorted(set(pcols) - {7}) + ([13] if side == "right" else []), step=6),
        ]
    # the capacitor: lying on top along the board's middle, its leads through (13, 10) and (13, 12) at the front end
    L["legs"] = [dict(net="P", pad=(13, 10), step=7), dict(net="G", pad=(13, 12), step=7)]
    L["jumpers"].append(dict(net="G", path=[(13, 12), (14.6, 12)], step=7, off=True,
                             note="capacitor -: off the front edge to the - splice"))
    L["splices"] = {
        "P": ["P_R", "P_L", "XT30 red", "regulator red (in the robot)", "adapter V"],
        "G": ["G_R", "G_L", "XT30 black", "regulator black (in the robot)", "adapter G", "capacitor -"],
        "D": ["D_R", "D_L", "adapter D"],
    }
    return L


def rail_path(rl):
    """A rail's centre line on the board: from its back end along its row out over the front edge."""
    return [(rl["c0"], rl["row"]), (NC + 0.6, rl["row"])]


# ---------------------------------------------------------------------------------------------------- the check
def _seg_dist(p, a, b):
    p, a, b = map(np.asarray, (p, a, b))
    ab = b - a
    t = 0.0 if not ab.any() else float(np.clip((p - a) @ ab / (ab @ ab), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def _segseg(a, b, c, d):
    """Least distance between segments ab and cd (2D)."""
    a, b, c, d = map(np.asarray, (a, b, c, d))

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    if (cross(a, b, c) * cross(a, b, d) < 0) and (cross(c, d, a) * cross(c, d, b) < 0):
        return 0.0
    return min(_seg_dist(a, c, d), _seg_dist(b, c, d), _seg_dist(c, a, b), _seg_dist(d, a, b))


def mm(q):
    return (q[0] * P, q[1] * P)


def bare_items(L):
    """Bare copper underneath: [(net, kind, segment (a, b) in mm, radius, owner)]."""
    out = []
    for t in L["tails"]:
        out.append((t["net"], "tail", (mm(t["pad"]), mm(t["pad"])), JOINT, ("tail", t["port"], t["pad"])))
    tails = {t["pad"]: t["port"] for t in L["tails"]}
    for k, b in enumerate(L["bridges"]):
        port = tails.get(b["pads"][0])                       # a bridge starts on its tail: that pad is the tail's joint
        for q in b["pads"][1:]:
            out.append((b["net"], "pad", (mm(q), mm(q)), JOINT, ("bridge", port, k)))
        for i, (a, q) in enumerate(zip(b["pads"], b["pads"][1:])):
            a_, q_ = np.array(mm(a)), np.array(mm(q))
            if i == 0 and port:                              # from the edge of the tail's joint
                a_ = a_ + (q_ - a_) / np.linalg.norm(q_ - a_) * JOINT
            out.append((b["net"], "bridge", (tuple(a_), tuple(q_)), BRIDGE, ("bridge", port, k)))
    for rl in L["rails"]:
        for w in rl["windows"]:
            a, q = (w - WIN / P, rl["row"]), (w + WIN / P, rl["row"])
            out.append((rl["net"], "window", (mm(a), mm(q)), JOINT, ("rail", rl["id"])))
    for k, j in enumerate(L["jumpers"]):
        for q in (j["path"][0], j["path"][-1]):
            if 0 < q[0] < NC:
                out.append((j["net"], "jumper end", (mm(q), mm(q)), JOINT, ("jumper", k)))
    for lg in L["legs"]:
        out.append((lg["net"], "leg", (mm(lg["pad"]), mm(lg["pad"])), JOINT, ("leg", lg["pad"])))
    return out


def wires(L):
    """Insulated wire underneath: [(net, polyline in mm, radius, owner)]."""
    out = []
    for rl in L["rails"]:
        out.append((rl["net"], [mm(q) for q in rail_path(rl)], R18 if rl["gauge"] == 18 else R26, ("rail", rl["id"])))
    for k, j in enumerate(L["jumpers"]):
        out.append((j["net"], [mm(q) for q in j["path"]], R26, ("jumper", k)))
    return out


def connectivity(L):
    """Union-find over pads, rails and splices: each net one group holding all its tails, no group holding two nets."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        parent[find(a)] = find(b)
    for b in L["bridges"]:
        for a, q in zip(b["pads"], b["pads"][1:]):
            join(("pad", a), ("pad", q))
    rails = {rl["id"]: rl for rl in L["rails"]}
    on_rail = {}
    for rl in L["rails"]:
        for w in rl["windows"]:
            on_rail[(w, rl["row"])] = rl["id"]
    for k, j in enumerate(L["jumpers"]):
        a, q = j["path"][0], j["path"][-1]
        join(("pad", a), ("jumper", k))
        join(("jumper", k), ("pad", q) if not j.get("off") else ("splice", j["net"]))
    for pad, rid in on_rail.items():
        join(("pad", pad), ("rail", rid))
    for net, members in L["splices"].items():
        for m in members:
            if m in rails:
                join(("rail", m), ("splice", net))
    for lg in L["legs"]:
        if tuple(lg["pad"]) in on_rail:
            join(("pad", tuple(lg["pad"])), ("rail", on_rail[tuple(lg["pad"])]))
    groups = {}
    for t in L["tails"]:
        groups.setdefault(find(("pad", t["pad"])), set()).add(t["net"])
    problems = []
    for net in NETS:
        g = {find(("pad", t["pad"])) for t in L["tails"] if t["net"] == net}
        if len(g) != 1:
            problems.append(f"net {net}: its pins fall in {len(g)} separate groups")
        if find(("splice", net)) not in g:
            problems.append(f"net {net}: its pins do not reach the {net} splice")
    for root, nets in groups.items():
        if len(nets) > 1:
            problems.append(f"nets {sorted(nets)} are joined")
    for lg in L["legs"]:
        if lg["net"] == "G":
            continue
        if find(("pad", tuple(lg["pad"]))) != find(("splice", lg["net"])):
            problems.append(f"capacitor {lg['net']} leg not on its net")
    return problems


def clearances(L):
    """Bare copper of different nets apart, wires off other nets' bare copper, all clear of the standoffs underneath."""
    problems, crossings = [], 0
    bare, wr = bare_items(L), wires(L)
    def header(o):                                           # the header a tail or a tail's bridge belongs to
        return o[1] if o[0] in ("tail", "bridge") else None
    for i, (n1, k1, s1, r1, o1) in enumerate(bare):
        for n2, k2, s2, r2, o2 in bare[i + 1:]:
            if n1 == n2:
                continue
            gap = _segseg(*s1, *s2) - r1 - r2
            if o1[0] == o2[0] == "tail" and header(o1) == header(o2):
                continue                                     # a header's own pins: 2 mm apart by design
            if header(o1) and header(o1) == header(o2) and gap >= HEADER_GAP:
                continue                                     # a bridge leaving its header between its neighbours
            if gap < BARE_GAP:
                problems.append(f"bare {NETS[n1]} {k1} {o1} and {NETS[n2]} {k2} {o2}: {gap:.2f} mm apart")
    for n, pl, r, o in wr:
        for nb, kb, sb, rb, ob in bare:
            if nb == n:
                continue
            gap = min(_segseg(a, b, *sb) for a, b in zip(pl, pl[1:])) - r - rb
            if gap < 0.05:
                problems.append(f"{NETS[n]} wire {o} lies on bare {NETS[nb]} {kb} {ob} ({gap:.2f} mm)")
    for i, (n1, p1, r1, o1) in enumerate(wr):
        for n2, p2, r2, o2 in wr[i + 1:]:
            if o1 == o2:
                continue
            if min(_segseg(a, b, c, d) for a, b in zip(p1, p1[1:]) for c, d in zip(p2, p2[1:])) < 1e-6:
                crossings += 1
    for sx, sy in STANDOFFS:
        cen = mm((sx, sy))
        for n, k, s, r, o in bare:
            gap = _seg_dist(cen, *s) - r - HEX_R
            if gap < 0.2:
                problems.append(f"bare {k} {o} within the standoff at {(sx, sy)}'s hex ({gap:.2f} mm)")
        for n, pl, r, o in wr:
            gap = min(_seg_dist(cen, a, b) for a, b in zip(pl, pl[1:])) - r - HEX_R
            if gap < 0.2:
                problems.append(f"wire {o} within the standoff at {(sx, sy)}'s hex ({gap:.2f} mm)")
    for n, pl, r, o in wr:                                   # on the board, off its side edges
        for x, y in pl:
            if not (r <= y <= NR * P - r):
                problems.append(f"wire {o} over the side edge")
    return problems, crossings


def cap_top():
    """The capacitor's can on top: its footprint (x0, x1, y0, y1) in mm, lying along the board, leads at the front."""
    lead_end = 13 * P - 1.5                                  # the can's end face, its leads bending down 1.5 mm on
    return (lead_end - 16.6, lead_end, 11 * P - 4.0, 11 * P + 4.0)


def header_body(side, c):
    """A header's body on top, (x0, x1, y0, y1) in mm: 7.8 wide along the edge, from 0.9 inside the edge to 1.7 behind
    its tails (TE's model: tails 2.0 behind its back, its front 7.1 ahead of them)."""
    x0, x1 = c * P - 3.9, c * P + 3.9
    t = TAIL_ROW[side] * P
    return (x0, x1, 0.9, t + 1.7) if side == "right" else (x0, x1, t - 1.7, NR * P - 0.9)


def top_checks():
    problems = []
    x0, x1, y0, y1 = cap_top()
    for sx, sy in STANDOFFS:
        cx, cy = mm((sx, sy))
        dx = max(x0 - cx, 0, cx - x1)
        dy = max(y0 - cy, 0, cy - y1)
        if math.hypot(dx, dy) < HEAD_R + 0.5:
            problems.append(f"capacitor within 0.5 mm of the screw head at {(sx, sy)}")
    for side, ports in PORTS.items():
        for _, c in ports:
            hx0, hx1, hy0, hy1 = header_body(side, c)
            if x0 < hx1 and x1 > hx0 and y0 < hy1 and y1 > hy0:
                problems.append(f"capacitor over the {side} header at c {c}")
    return problems


def check(L=None):
    L = L or layout()
    probs = connectivity(L) + top_checks()
    p2, crossings = clearances(L)
    probs += p2
    return probs, crossings


# ---------------------------------------------------------------------------------------------------- the figures
BOARD, PAD, CU, SOLDER, BODY = "#3d7a4d", "#d8b25e", "#b87333", "#c9c9c9", "#efe9da"
INK, MUTED = "#1f2328", "#59636e"
BOX = dict(boxstyle="round,pad=0.45", fc="#fff8dc", ec="#c9a227", lw=1)


class View:
    """One side of the hub in the picture, front edge up: "top" (as it sits, the robot's left on your left) or
    "bottom" (turned over about the front-back line: the robot's right on your left). Picture units are mm."""

    def __init__(self, ax, side, margin=(9, 9, 7, 7)):
        self.ax, self.side = ax, side
        l, r, b, t = margin
        ax.set_xlim(-l, NR * P + r)
        ax.set_ylim(-b, NC * P + t)
        ax.set_aspect("equal")
        ax.axis("off")

    def xy(self, q):
        c, r = q
        return ((NR - r) * P if self.side == "top" else r * P, c * P)

    def ptmm(self):
        """Points per mm at the axes' current size."""
        fig = self.ax.figure
        bb = self.ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        x0, x1 = self.ax.get_xlim()
        return bb.width * 72 / (x1 - x0)

    def board(self, faded=False):
        ax = self.ax
        from matplotlib.patches import Rectangle, Circle
        ax.add_patch(Rectangle((0, 0), NR * P, NC * P, fc=BOARD, ec="#20402a", lw=1.2, zorder=1))
        for c in range(NC + 1):
            for r in range(NR + 1):
                X, Y = self.xy((c, r))
                edge = c in (0, NC) or r in (0, NR)
                ax.add_patch(Circle((X, Y), 0.55, fc="#1b3524" if not edge else BOARD, ec=PAD, lw=0.9 if not edge else 0.6,
                                    zorder=2, alpha=0.5 if edge else 1.0))
        for c in range(1, NC):
            Y = c * P
            ax.text(-1.6, Y, str(c), ha="right", va="center", fontsize=6.5, color=MUTED)
            ax.text(NR * P + 1.6, Y, str(c), ha="left", va="center", fontsize=6.5, color=MUTED)
        for r in range(1, NR):
            X, _ = self.xy((0, r))
            ax.text(X, -1.6, str(r), ha="center", va="top", fontsize=6.5, color=MUTED)
            if self.side == "top":                              # (underneath, the wires to the splices pass there)
                ax.text(X, NC * P + 1.4, str(r), ha="center", va="bottom", fontsize=6.5, color=MUTED)
        ax.text(-6.5, NC * P / 2, "column (from the back)", rotation=90, ha="center", va="center", fontsize=7.5,
                color=MUTED)
        ax.text(NR * P / 2, -5.2, "row (from the robot's right edge)", ha="center", va="center", fontsize=7.5,
                color=MUTED)
        lx, rx = (0, NR * P) if self.side == "bottom" else (NR * P, 0)
        ax.text(lx, -3.6, "robot's RIGHT edge", ha="left" if self.side == "bottom" else "right", fontsize=7.5,
                color=INK, weight="bold")
        ax.text(rx, -3.6, "LEFT edge", ha="right" if self.side == "bottom" else "left", fontsize=7.5, color=INK,
                weight="bold")

    def standoffs(self):
        from matplotlib.patches import Circle, RegularPolygon
        for q in STANDOFFS:
            X, Y = self.xy(q)
            self.ax.add_patch(Circle((X, Y), 1.5, fc="white", ec="#555", lw=1, zorder=6))
            if self.side == "bottom":
                self.ax.add_patch(RegularPolygon((X, Y), 6, radius=HEX_R, fc="none", ec="#8a6d1f", lw=1.2, ls="--",
                                                 zorder=6))
            else:
                self.ax.add_patch(Circle((X, Y), HEAD_R, fc="none", ec="#8a6d1f", lw=1.2, ls="--", zorder=6))

    def wire(self, path, net, r, z=8, alpha=1.0, halo=False, bare=False):
        pts = [self.xy(q) for q in path]
        xs, ys = zip(*pts)
        w = 2 * r * self.ptmm()
        if halo:
            self.ax.plot(xs, ys, color="white", lw=w + 3.0, solid_capstyle="round", zorder=z - 0.5, alpha=alpha)
        self.ax.plot(xs, ys, color=SOLDER if bare else COL[net], lw=w, solid_capstyle="round", zorder=z, alpha=alpha)
        if net == "G" and not bare:                          # a black wire: a grey edge so it shows on the dark board
            self.ax.plot(xs, ys, color="#8c8c8c", lw=w, solid_capstyle="round", zorder=z - 0.1, alpha=0.35 * alpha)

    def joint(self, q, z=9, alpha=1.0, r=JOINT):
        from matplotlib.patches import Circle
        X, Y = self.xy(q)
        self.ax.add_patch(Circle((X, Y), r, fc=SOLDER, ec="#5a5a5a", lw=0.7, zorder=z, alpha=alpha))

    def bridge(self, pads, z=9, alpha=1.0):
        xs, ys = zip(*[self.xy(q) for q in pads])
        self.ax.plot(xs, ys, color=SOLDER, lw=2 * BRIDGE * self.ptmm(), solid_capstyle="round", zorder=z,
                     alpha=alpha)
        for q in pads:
            self.joint(q, z=z + 0.1, alpha=alpha)

    def window(self, rl, w, z=9.5, alpha=1.0):
        from matplotlib.patches import FancyBboxPatch
        X, Y = self.xy((w, rl["row"]))
        self.ax.add_patch(FancyBboxPatch((X - JOINT, Y - WIN), 2 * JOINT, 2 * WIN, boxstyle="round,pad=0,rounding_size=0.6",
                                         fc=SOLDER, ec="#5a5a5a", lw=0.7, zorder=z, alpha=alpha))

    def headers(self, label=True, alpha=1.0):
        from matplotlib.patches import Rectangle, FancyArrowPatch
        for side, ports in PORTS.items():
            for name, c in ports:
                x0, x1, y0, y1 = header_body(side, c)        # x along the board's length, y across (mm)
                q0, q1 = self.xy((x0 / P, y0 / P)), self.xy((x1 / P, y1 / P))
                if self.side == "top":
                    X0, X1 = sorted((q0[0], q1[0]))
                    Y0, Y1 = sorted((q0[1], q1[1]))
                    self.ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc=BODY, ec="#6b6250", lw=1, zorder=7,
                                                alpha=alpha))
                    out = 1 if (side == "right") == (self.side == "top") else -1
                    Xe = X1 if out > 0 else X0
                    edgeX = NR * P if out > 0 else 0
                    self.ax.add_patch(FancyArrowPatch((Xe - out * 1.2, (Y0 + Y1) / 2), (edgeX + out * 3.6, (Y0 + Y1) / 2),
                                                      arrowstyle="-|>", mutation_scale=9, color="#6b6250", lw=1,
                                                      zorder=7.5, alpha=alpha))
                if label:
                    self.port_label(side, name, c, alpha)

    def port_label(self, side, name, c, alpha=1.0):
        _, Yc = self.xy((c, 0))
        lx = (NR * P + 9.5) if (side == "right") == (self.side == "top") else -9.5
        self.ax.text(lx, Yc, f"{name}\n{NAMES[name]}", ha="center", va="center", fontsize=6.6, color=INK, alpha=alpha)

    def tails(self, L, pins_label=True, alpha=1.0):
        from matplotlib.patches import Circle
        for t in L["tails"]:
            self.joint(t["pad"], alpha=alpha)
            X, Y = self.xy(t["pad"])
            self.ax.add_patch(Circle((X, Y), JOINT + 0.3, fc="none", ec=COL[t["net"]], lw=1.8, zorder=10.8,
                                     alpha=alpha))
            if pins_label:
                X, Y = self.xy(t["pad"])
                inward = 1 if (t["pad"][1] < NR / 2) == (self.side == "bottom") else -1
                self.ax.text(X - inward * 1.55, Y + 0.0, str(t["pin"]), ha="center", va="center", fontsize=5.6,
                             color=COL[t["net"]], weight="bold", zorder=11, alpha=alpha,
                             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85 * alpha))


def draw_bottom(v, L, upto, new, offboard=True):
    """The solder side up to step `upto`, the elements of step `new` bright, the earlier ones faded."""
    a = lambda st: 1.0 if new is None or st == new else 0.45            # noqa: E731
    v.board()
    v.standoffs()
    for side, ports in PORTS.items():
        for name, c in ports:
            v.port_label(side, name, c)
    rail_ids = {}
    for rl in L["rails"]:
        if rl["step"] <= upto:
            r = R18 if rl["gauge"] == 18 else R26
            path = rail_path(rl)
            v.wire(path, rl["net"], r, z=8, alpha=a(rl["step"]))
            for w in rl["windows"]:
                v.window(rl, w, alpha=a(rl["step"]))
            rail_ids[rl["id"]] = rl
    for b in L["bridges"]:
        if b["step"] <= upto:
            v.bridge(b["pads"], alpha=a(b["step"]))
    for t in L["tails"]:
        if t["step"] <= upto:
            v.joint(t["pad"], alpha=a(t["step"]))
    v.tails(L, alpha=1.0 if upto >= 2 else 0.3)
    for j in L["jumpers"]:
        if j["step"] <= upto:
            crosses = j["net"] == "D" and any(rl["net"] == "G" for rl in L["rails"] if rl["step"] <= upto)
            v.wire(j["path"], j["net"], R26, z=10, alpha=a(j["step"]), halo=crosses)
            for q in (j["path"][0], j["path"][-1]):
                if 0 < q[0] < NC:
                    v.joint(q, z=10.5, alpha=a(j["step"]))
    for lg in L["legs"]:
        if lg["step"] <= upto:
            v.joint(lg["pad"], z=10.5, alpha=a(lg["step"]))
            X, Y = v.xy(lg["pad"])
            v.ax.text(X + (1.6 if lg["net"] == "G" else -1.6), Y - 1.25, "cap " + ("+" if lg["net"] == "P" else "-"),
                      fontsize=6, va="top", ha="left" if lg["net"] == "G" else "right", color=INK, zorder=12,
                      bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9))
    if offboard and upto >= 4:
        splices(v, L, upto, a)
    if upto >= 7:
        X, Y = v.xy((13, 12))
        Xs = NR * P / 2 - 4.6
        pts = [(X, Y), (X, NC * P + 1.6), (X - 8.5, NC * P + 2.6), (X - 8.5, SPLICE_Y["G"]), (Xs, SPLICE_Y["G"])]
        v.ax.plot(*zip(*pts), color="white", lw=2 * R26 * v.ptmm() + 3, solid_capstyle="round", zorder=12.4,
                  alpha=a(7))
        v.ax.plot(*zip(*pts), color=COL["G"], lw=2 * R26 * v.ptmm(), solid_capstyle="round", zorder=12.5, alpha=a(7))


SPLICE_Y = {"P": NC * P + 4.5, "G": NC * P + 8.0, "D": NC * P + 11.5}


def splices(v, L, upto, a):
    """The rails' ends past the front edge, into the three splices (bottom view)."""
    from matplotlib.patches import FancyBboxPatch
    xs = {}
    for rl in L["rails"]:
        if rl["step"] > upto:
            continue
        X, Y = v.xy((NC, rl["row"]))
        Ys = SPLICE_Y[rl["net"]]
        Xs = NR * P / 2 + (-2.5 if rl["row"] < NR / 2 else 2.5)
        r = R18 if rl["gauge"] == 18 else R26
        pts = [(X, Y + 0.6), (X, Ys - 1.0), (Xs, Ys)]
        w = 2 * r * v.ptmm()
        v.ax.plot(*zip(*pts), color=COL[rl["net"]], lw=w, solid_capstyle="round", zorder=7.8, alpha=a(rl["step"]))
        xs.setdefault(rl["net"], []).append(rl["step"])
    for net, steps in xs.items():
        Ys = SPLICE_Y[net]
        v.ax.add_patch(FancyBboxPatch((NR * P / 2 - 4.0, Ys - 1.1), 8.0, 2.2, boxstyle="round,pad=0,rounding_size=1.0",
                                      fc=SOLDER, ec="#444", lw=0.8, zorder=12, alpha=a(min(steps))))
        v.ax.text(NR * P + 2.5, Ys, {"P": "+ splice", "G": "- splice", "D": "data splice"}[net], va="center",
                  fontsize=7, color=COL[net], weight="bold", zorder=12,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
        v.ax.plot([NR * P / 2 + 4.0, NR * P + 2.2], [Ys, Ys], color="#9a9a9a", lw=0.6, ls=":", zorder=11.5)


def draw_top(v, L, upto, new):
    from matplotlib.patches import Rectangle
    v.board()
    v.standoffs()
    if upto >= 2:
        v.headers(alpha=1.0 if new in (2, None) else 0.6)
    if upto >= 7:
        x0, x1, y0, y1 = cap_top()
        (X0, Y0), (X1, Y1) = v.xy((x0 / P, y0 / P)), v.xy((x1 / P, y1 / P))
        X0, X1 = sorted((X0, X1))
        Y0, Y1 = sorted((Y0, Y1))
        v.ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc="#20304a", ec="#0d1626", lw=1, zorder=8))
        stripe = v.xy((11, 12.6))
        v.ax.add_patch(Rectangle((X0, stripe[1] - 0.9), X1 - X0, 1.8, fc="#8fa3c4", ec="none", zorder=8.2)) if False else None
        Xg, _ = v.xy((0, 12.6))
        v.ax.add_patch(Rectangle((min(X0, X1), Y0), 0, 0))
        v.ax.text((X0 + X1) / 2, (Y0 + Y1) / 2, "1000 uF", color="white", ha="center", va="center", fontsize=6.5,
                  rotation=90, zorder=9)
        for lg in L["legs"]:
            X, Y = v.xy(lg["pad"])
            v.ax.plot([X, X], [Y, Y1], color="#9a9a9a", lw=1.2, zorder=8.5)
            v.ax.text(X, Y - 1.4, "+" if lg["net"] == "P" else "- (stripe)", ha="center", va="top", fontsize=6.5,
                      color=INK, weight="bold", zorder=12,
                      bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))


def legend(ax, items, x, y, dy=3.2):
    """Small legend: (kind, net, text): kind 'rail18', 'wire26', 'bridge', 'joint', 'halo'."""
    v = ax._hub_view
    for k, (kind, net, text) in enumerate(items):
        Y = y - k * dy
        if kind in ("rail18", "wire26", "halo"):
            r = R18 if kind == "rail18" else R26
            w = 2 * r * v.ptmm()
            if kind == "halo":
                ax.plot([x, x + 5], [Y, Y], color=COL["G"], lw=2 * R18 * v.ptmm(), solid_capstyle="butt", zorder=20)
                ax.plot([x + 2.5, x + 2.5], [Y - 2, Y + 2], color="white", lw=w + 3, zorder=20.5)
                ax.plot([x + 2.5, x + 2.5], [Y - 2, Y + 2], color=COL["D"], lw=w, zorder=21)
            else:
                ax.plot([x, x + 5], [Y, Y], color=COL[net], lw=w, solid_capstyle="round", zorder=20)
        elif kind == "bridge":
            ax.plot([x, x + 5], [Y, Y], color=SOLDER, lw=2 * BRIDGE * v.ptmm(), solid_capstyle="round", zorder=20)
        elif kind == "joint":
            ax.plot([x + 2.5], [Y], "o", ms=2 * JOINT * v.ptmm(), mfc=SOLDER, mec="#5a5a5a", zorder=20)
        ax.text(x + 6.5, Y, text, va="center", fontsize=7, color=INK, zorder=20)


def fig_side(L, side, upto, new, title, name, notes=None, legend_items=None, size=(9.6, 7.0)):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=size)
    ax = fig.add_axes([0.02, 0.10, 0.96, 0.80])
    v = View(ax, side, margin=(15, 52 if legend_items else 15, 8, 16 if side == "bottom" else 8))
    ax._hub_view = v
    if side == "bottom":
        draw_bottom(v, L, upto, new)
    else:
        draw_top(v, L, upto, new)
    fig.suptitle(title, fontsize=11.5, weight="bold", y=0.975)
    sub = ("UNDERSIDE (solder side): board turned over, FRONT edge still away from you"
           if side == "bottom" else "TOP (parts side): as it sits in the robot, FRONT edge away from you")
    fig.text(0.5, 0.925, sub, ha="center", fontsize=8.5, color=MUTED)
    ax.text(NR * P / 2, NC * P + (13.8 if side == "bottom" else 4.2), "FRONT edge (toward the face)", ha="center",
            fontsize=8, color=INK, weight="bold")
    ax.text(NR * P / 2, -7.4, "BACK edge (toward the battery)", ha="center", fontsize=8, color=INK, weight="bold")
    if legend_items:
        legend(ax, legend_items, NR * P + 18, NC * P - 1)
    if notes:
        fig.text(0.5, 0.025, notes, ha="center", va="bottom", fontsize=8.2, bbox=BOX)
    save(fig, name)


def save(fig, name):
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT / name, flush=True)


# The board as bought (the user's photo, 2026-10-28; printed "PY-6*8CM 2.0MM"): 80 x 60 mm, a grid of 33 columns
# (printed 1-33 along a long edge) by 26 rows (printed A-Z up a short edge), a row of large oval pads along each short
# edge and a hole in each corner (the frame: not used). The grid's place on the board is measured from the photo
# (about: column 1 8 mm from the left edge, row A 6 mm from the bottom).
GRID_X0, GRID_Y0, BW, BH = 8.0, 6.0, 80.0, 60.0
COLS, ROWS = 33, 26
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# the hub on it: rows A-O (its 28 mm, back to front) by columns 1-27 (its 52 mm); with the printed side up and row A
# toward you, hub hole (c, r) is board row LETTERS[c], column 27 - r
HUB_ROWS, HUB_COLS = (0, 14), (1, 27)


def board_label(c, r):
    return f"{LETTERS[c]}{27 - r}"


def draw_real_board(ax, faded=()):
    from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
    ax.add_patch(Rectangle((0, 0), BW, BH, fc=BOARD, ec="#20402a", lw=1.2))
    for i in range(COLS):
        for j in range(ROWS):
            ax.add_patch(Circle((GRID_X0 + i * P, GRID_Y0 + j * P), 0.5, fc="#1b3524", ec=PAD, lw=0.5))
    for x in (3.4, BW - 3.4):
        for k in range(13):
            ax.add_patch(FancyBboxPatch((x - 2.0, 8.0 + k * 3.55 - 1.0), 4.0, 2.0, boxstyle="round,pad=0,rounding_size=1.0",
                                        fc=SOLDER, ec="#8a8a8a", lw=0.5))
        for y in (3.0, BH - 3.0):
            ax.add_patch(Circle((x, y), 1.1, fc="white", ec="#555", lw=0.8))
    for j in range(ROWS):
        ax.text(GRID_X0 - 1.7, GRID_Y0 + j * P, LETTERS[j], ha="center", va="center", fontsize=4.6, color="#bfe3c8")
    for i in range(COLS):
        ax.text(GRID_X0 + i * P, GRID_Y0 - 2.2, str(i + 1), ha="center", va="center", fontsize=4.0, color="#bfe3c8",
                rotation=90)
    ax.text(BW / 2, BH - 1.8, "PY-6*8CM 2.0MM", ha="center", va="center", fontsize=6.5, color="#bfe3c8")


def gx(col):
    return GRID_X0 + (col - 1) * P


def gy(row):
    return GRID_Y0 + (row if isinstance(row, (int, float)) else LETTERS.index(row)) * P


def fig_cutting():
    """The board as bought, the standoff holes drilled first, the four cuts, the three pieces."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    fig, ax = plt.subplots(figsize=(11, 8.2))
    draw_real_board(ax)
    x0, x1, y0, y1 = gx(1), gx(27), gy("A"), gy("O")
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#ffd54a", ec="#a07800", lw=2, alpha=0.42, zorder=5))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 3.5, "HUB  28 x 52 mm\nrows A-O, columns 1-27", ha="center", va="center",
            fontsize=10, weight="bold", zorder=8)
    sx0, sx1 = gx(27), BW
    ax.add_patch(Rectangle((sx0, 0), sx1 - sx0, y1, fc="#8fd0ff", ec="#1f6fa8", lw=2, alpha=0.40, zorder=5))
    ax.text((gx(27) + gx(33)) / 2, (y0 + y1) / 2, "OFFCUT\n(this strip\nas it is)", ha="center", va="center", fontsize=8.5,
            weight="bold", zorder=8)
    ax.text(BW / 2, (y1 + BH) / 2 + 1, "SPARE (keep it)", ha="center", va="center", fontsize=10, color="white",
            weight="bold", zorder=8)
    for col in (8, 20):                                     # the standoff holes, drilled first
        ax.add_patch(Circle((gx(col), gy("H")), 1.5, fc="white", ec="#d42a2a", lw=2, zorder=9))
        ax.text(gx(col), gy("H") - 2.6, f"H{col}", ha="center", va="top", fontsize=8, color="#d42a2a", weight="bold",
                zorder=9, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    red = dict(color="#d42a2a", lw=2.0, ls=(0, (5, 3)), zorder=10)
    ax.plot([-3, BW + 3], [y1, y1], **red)
    ax.plot([x1, x1], [-3, y1], **red)
    ax.plot([x0, x0], [-3, y1], **red)
    ax.plot([-3, x1], [y0, y0], **red)
    lab = dict(fontsize=8.8, color="#d42a2a", weight="bold")
    ax.text(BW + 4, y1, "cut 1: along row O\n(the whole width)", va="center", **lab)
    ax.text(x1, -4.5, "cut 2: along column 27\n(the lower part only)", ha="center", va="top", **lab)
    ax.text(x0 - 2, -4.5, "cut 3: along column 1\n(the frame off)", ha="right", va="top", **lab)
    ax.text(-4, y0, "cut 4: along row A\n(the frame off)", ha="right", va="center", **lab)
    ax.set_xlim(-30, BW + 30)
    ax.set_ylim(-14, BH + 3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("1. Drill, then cut: the hub from your board (printed side up, row A toward you)", fontsize=12,
                 weight="bold")
    fig.text(0.5, 0.015, "First drill the two standoff holes, 3.0 mm, at H8 and H20, while the printed letters and "
                         "numbers are still on.\nEach cut runs THROUGH a line of holes (score along their centres, both "
                         "sides, snap over a table edge), so the hub's edges are half holes.\nThe frame, with the oval "
                         "pads and corner holes, is not used.", ha="center", fontsize=8.8, bbox=BOX)
    save(fig, "01_cutting.png")


def fig_splices(L):
    """The three splices: what goes in each, and how one is made."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_axes([0.02, 0.18, 0.96, 0.72])
    groups = [("P", "+ splice", ["+ rail, right side (row 10)", "+ rail, left side (row 16)", "XT30 pigtail: red",
                                 "adapter lead: V", "regulator: red (robot only)"]),
              ("G", "- splice", ["- rail, right side (row 2)", "- rail, left side (row 24)", "capacitor's - jumper",
                                 "XT30 pigtail: black", "adapter lead: G", "regulator: black (robot only)"]),
              ("D", "data splice", ["data wire, right side (row 1)", "data wire, left side (row 25)",
                                    "adapter lead: D"])]
    for k, (net, title, items) in enumerate(groups):
        X = 2 + k * 36
        ax.add_patch(FancyBboxPatch((X, 40), 30, 6, boxstyle="round,pad=0.5", fc=SOLDER, ec="#444"))
        ax.text(X + 15, 43, title, ha="center", va="center", fontsize=11.5, weight="bold", color=COL[net])
        for i, w in enumerate(items):
            Y = 35 - i * 4.6
            thick = "rail" in w or "XT30" in w
            ax.add_patch(Rectangle((X + 1, Y - 0.9 if thick else Y - 0.5), 4, 1.8 if thick else 1.0, fc=COL[net],
                                   ec="none"))
            ax.text(X + 6.5, Y, w, va="center", fontsize=9, color=INK)
    ax.text(2, 6.5, "thick: 18 AWG (or the XT30 pigtail's own wire)      thin: 26 AWG, or the regulator's own lead",
            fontsize=8.5, color=MUTED)
    ax.set_xlim(0, 110)
    ax.set_ylim(4, 48)
    ax.axis("off")
    ax2 = fig.add_axes([0.06, 0.02, 0.88, 0.14])           # how one is made
    steps = ["1. heat-shrink on first,\nslid well back", "2. strip 8 mm, lay the\nends side by side",
             "3. twist them together", "4. solder through\n(the iron under it)", "5. heat-shrink over it,\nshrink it down"]
    for k, t in enumerate(steps):
        x = k * 22
        ax2.text(x + 9, 0.2, t, ha="center", va="top", fontsize=8.2)
        for j in range(3):
            y = 2.2 + j * 0.9
            ax2.plot([x, x + 8], [y, y], color=["#d42a2a", "#d42a2a", "#d42a2a"][j], lw=2.5 - j * 0.6)
            if k >= 1:
                ax2.plot([x + 8, x + 13], [y, y], color="#b87333", lw=1.2)
        if k >= 2:
            ax2.plot([x + 8, x + 13], [2.6, 3.6], color="#b87333", lw=1.2)
            ax2.plot([x + 8, x + 13], [3.6, 2.6], color="#b87333", lw=1.2)
        if k >= 3:
            ax2.add_patch(Rectangle((x + 8, 1.9), 5, 2.4, fc=SOLDER, ec="#555"))
        if k in (0, 4):
            sx = x + 1 if k == 0 else x + 6.5
            ax2.add_patch(Rectangle((sx, 1.6), 8, 3.0, fc="#222", ec="#000", alpha=0.55))
    ax2.set_xlim(-2, 110)
    ax2.set_ylim(-2.4, 5.2)
    ax2.axis("off")
    fig.suptitle("8. The three splices, just in front of the hub's front edge", fontsize=12.5, weight="bold", y=0.985)
    fig.text(0.5, 0.925, "Every splice shrunk on its own before they touch; then tie or tape the three together. On the "
                         "bench the regulator is not fitted yet.", ha="center", fontsize=9, color=MUTED)
    save(fig, "09_splices.png")


def fig_tests():
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.4))
    texts = [
        ("A. Power OFF: meter on the beep (continuity)",
         "Each port, pin by pin (probe into the header's opening):\n"
         "  pin 1 -> data splice (or the adapter's D): BEEP\n  pin 2 -> XT30 + pin: BEEP\n  pin 3 -> XT30 - pin: BEEP\n"
         "Between neighbouring pins of every port\n  (1-2, 2-3): NO beep\n"
         "Between the XT30's + and - pins:\n  a short chirp, then 0L (the capacitor\n  charging from the meter): right.\n"
         "  A steady beep: a short. Find it first.\n"
         "Data splice -> XT30 + and -: NO beep"),
        ("B. Bench supply, current limited",
         "Supply set up as in the calibration guide (A1):\n  7.40 V, current limit low (0.20 A) for this test.\n"
         "Supply OFF, plug the bench lead into the hub's XT30.\nSupply ON:\n"
         "  a brief current spike (the capacitor), then the\n  current falls to about 0.00 A.\n"
         "  C.C lamp stays lit, voltage falls: a short.\n  Switch OFF at once and go back to A.\n"
         "With the adapter's lead on the hub, a few mA\n  flow: the adapter's own circuit."),
        ("C. Bench supply ON: meter on DC volts 20",
         "At every port (probes into the opening):\n  red on pin 2, black on pin 3: +7.40 V\n"
         "  -7.40: + and - swapped at that port's rails\n  0: that port's + or - is not connected\n"
         "  red on pin 1, black on pin 3: not 7.4 V\n  (the adapter's idle level if it is fitted,\n  near 0 if not)\n"
         "Then supply OFF. The hub is ready for a servo.\nIn the robot, before the Pi: the regulator's\n"
         "  output with its jumper on 5 V: 5.0-5.3 V."),
    ]
    for ax, (t, body) in zip(axs, texts):
        ax.axis("off")
        ax.set_title(t, fontsize=10.5, weight="bold", loc="left")
        ax.text(0.0, 0.95, body, va="top", fontsize=8.8, family="DejaVu Sans", transform=ax.transAxes)
    fig.suptitle("10. Testing the hub before any servo: the meter, then the bench supply", fontsize=12, weight="bold")
    save(fig, "11_tests.png")


def fig_offcut():
    """The strip left by cut 2 (columns 27-33, rows A-O, with its frame) as the bench's single port: the header on
    its row-O edge."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    # in board labels (printed side up, row A toward you): the header's tails in row K, pin 1 column 30, 2 at 29, 3 at 28
    chains = {"D": ["K30", "L30", "M30"], "P": ["K29", "J29", "I29", "H29"], "G": ["K28", "L28", "M28", "N28"]}
    leads = [("D", "M30", "adapter lead: D (26 AWG)", 26, (1, 0)), ("P", "I29", "adapter lead: V (26 AWG)", 26, (0, -1)),
             ("P", "H29", "bench lead: red (XT30)", 18, (0, -1)), ("G", "M28", "adapter lead: G (26 AWG)", 26, (-1, 0)),
             ("G", "N28", "bench lead: black (XT30)", 18, (-1, 0))]

    def pos(lab, side):
        col, row = int(lab[1:]), lab[0]
        x = gx(col) - gx(27)
        if side == "bottom":                                  # turned over about the strip's long axis
            x = (BW - gx(27)) - x
        return x, gy(row)
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.2), gridspec_kw=dict(width_ratios=[56, 88]))
    W = BW - gx(27)
    for ax, side in zip(axs, ("top", "bottom")):
        ax.add_patch(Rectangle((0, 0), W, gy("O"), fc=BOARD, ec="#20402a", lw=1.2))
        for col in range(27, 34):
            for j in range(15):
                x, y = pos(f"{LETTERS[j]}{col}", side)
                edge = col == 27 or j == 14
                ax.add_patch(Circle((x, y), 0.55, fc=BOARD if edge else "#1b3524", ec=PAD, lw=0.8, alpha=0.5 if edge else 1))
        for j in range(14):
            x, y = pos(f"{LETTERS[j]}27", side)
            ax.text(x + (-1.6 if side == "top" else 1.6), y, LETTERS[j], ha="center", va="center", fontsize=6.5, color=MUTED)
        for col in range(28, 34):
            x, y = pos(f"A{col}", side)
            ax.text(x, -1.2, str(col), ha="center", va="top", fontsize=6.5, color=MUTED)
        ax.text(W / 2, gy("O") + 1.0, "row O: the cut edge (the header's)", ha="center", va="bottom", fontsize=8,
                weight="bold")
        if side == "top":
            xa, _ = pos("K28", side)
            xb, _ = pos("K30", side)
            ax.add_patch(Rectangle((xa - 1.9, gy("O") - 4.0 * P + 1.7 - 4.4 - 0.0 + 4.4 - 1.7 - (4.85 - 4.0) * P + 0.0),
                                   0, 0))
            y_back, y_front = gy("K") - 1.7, gy("O") - 0.9
            ax.add_patch(Rectangle((xa - 1.9, y_back), (xb - xa) + 3.8, y_front - y_back, fc=BODY, ec="#6b6250", lw=1,
                                   zorder=5))
            ax.annotate("", ((xa + xb) / 2, gy("O") + 4.5), ((xa + xb) / 2, y_front - 0.6),
                        arrowprops=dict(arrowstyle="-|>", color="#6b6250", lw=1.2))
            ax.text((xa + xb) / 2, (y_back + y_front) / 2, "header", ha="center", va="center", fontsize=8, zorder=6)
            ax.set_title("top (printed side): the header lies at the\nrow-O edge, its tails in row K, columns 28-30",
                         fontsize=10, weight="bold")
        else:
            for net, ch in chains.items():
                pts = [pos(q, side) for q in ch]
                ax.plot(*zip(*pts), color=SOLDER, lw=8, solid_capstyle="round", zorder=4)
                for x, y in pts:
                    ax.add_patch(Circle((x, y), JOINT, fc=SOLDER, ec="#5a5a5a", lw=0.7, zorder=5))
            # each number beside its pin where no chain runs (underneath, column 30 is left of 28)
            for pin, q, (dx, dy) in ((1, "K30", (-1.9, 0)), (2, "K29", (0, 1.55)), (3, "K28", (1.9, 0))):
                x, y = pos(q, side)
                net = "DPG"[pin - 1]
                ax.add_patch(Circle((x, y), JOINT + 0.35, fc="none", ec=COL[net], lw=2.2, zorder=6.5))
                ax.text(x + dx, y + dy, str(pin), fontsize=7.5, color=COL[net], weight="bold", ha="center",
                        va="center", zorder=7, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec=COL[net], lw=0.6))
            W_ = BW - gx(27)
            routes = {"M30": ([(-7.0, None)], "right", 0.0), "M28": ([(W_ + 7.0, None)], "left", -1.6),
                      "N28": ([(W_ + 7.0, None)], "left", 1.6), "I29": ([(-7.0, None)], "right", 0.0),
                      "H29": ([(None, -9.0)], "center", 0.0)}
            for net, q, lab, g, _ in leads:
                x, y = pos(q, side)
                pts = [(x, y)]
                for px, py in routes[q][0]:
                    pts.append((pts[-1][0] if px is None else px, pts[-1][1] if py is None else py))
                ax.plot(*zip(*pts), color=COL[net], lw=3.2 if g == 18 else 1.6, zorder=6, solid_capstyle="round")
                ex, ey = pts[-1]
                ha, off = routes[q][1], routes[q][2]
                tx = ex - 0.6 if ha == "right" else ex + 0.6 if ha == "left" else ex
                ax.text(tx, ey + off - (1.0 if ha == "center" else 0), f"{lab} (on {q})", ha=ha,
                        va="top" if ha == "center" else "center", fontsize=7.6, color=COL[net] if net != "G" else INK)
            ax.set_title("underside: three solder chains, five wires\n(turned over: column 33 is now on the left)",
                         fontsize=10, weight="bold")
        ax.set_xlim(-34 if side == "bottom" else -18, W + (34 if side == "bottom" else 18))
        ax.set_ylim(-14 if side == "bottom" else -4, gy("O") + 7)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("11. The calibration offcut: the strip left by cut 2, as it is", fontsize=12, weight="bold")
    fig.text(0.5, 0.015, "Pin 1 data, 2 +, 3 -, as on the hub (looking into the opening from outside, key slot down, "
                         "pin 1 on your left). Data and - go out toward the edge, + goes in.\nLap each wire onto its pad, "
                         "then tape the two bench wires to the board so the joints never carry the cable's pull. Test "
                         "as in step 10, for its one port.", ha="center", fontsize=8.5, bbox=BOX)
    save(fig, "12_offcut.png")


def fig_harambot():
    """Harambot's board uncut: the hub's layout with its two port edges along the long edges (a proposal)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(11, 7.4))
    draw_real_board(ax)
    c0 = 4                                                  # the block: columns 4-18 (its 28 mm), all 26 rows
    ax.add_patch(Rectangle((gx(c0), gy("A")), 14 * P, 25 * P, fc="#ffd54a", ec="#a07800", lw=2, alpha=0.4, zorder=5))
    for k in range(3):
        xc = gx(c0 + 2 + 5 * k)
        ax.add_patch(Rectangle((xc - 3.9, gy("W") - 1.7), 7.8, gy("Z") + 2.0 - gy("W") + 1.7 - 0.9 + 0.9, fc=BODY,
                               ec="#6b6250", zorder=6))
        ax.text(xc, BH + 1.5, f"port {k + 1}", ha="center", fontsize=8)
        ax.add_patch(Rectangle((xc - 3.9, gy("A") - 2.0), 7.8, gy("D") + 1.7 - gy("A") + 2.0, fc=BODY, ec="#6b6250",
                               zorder=6))
        ax.text(xc, -2.6, f"port {k + 4}", ha="center", va="top", fontsize=8)
    ax.text(gx(c0) + 7 * P, BH / 2, "the hub's layout,\nuncut: tails in rows\nD and W, one pitch\nfurther apart than\n"
                                    "on the crab", ha="center", va="center", fontsize=8.5, weight="bold", zorder=8)
    ax.add_patch(Rectangle((gx(22), 18), 22, 24, fc="#2b2b2b", ec="#111", zorder=6))
    ax.text(gx(22) + 11, 30, "5 V\nregulator", color="white", ha="center", va="center", fontsize=8.5, zorder=7)
    ax.text(BW / 2, BH + 6, "TOP edge (up, in the torso): arms and neck", ha="center", fontsize=9, weight="bold")
    ax.text(BW / 2, -8, "BOTTOM edge: legs and tail", ha="center", fontsize=9, weight="bold")
    ax.set_xlim(-6, BW + 6)
    ax.set_ylim(-11, BH + 9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("13. Harambot (a proposal, not checked against its CAD): its board uncut", fontsize=11.5,
                 weight="bold", pad=22)
    fig.text(0.5, 0.01, "Harambot's CAD holds the whole board upright by its four corner holes, the regulator on it: do "
                         "not cut it. The 52 mm the crab's hub spans does not fit across the board's\n26 rows, so here "
                         "the port edges are the board's two long edges, the tails in rows D and W; the rest of the "
                         "layout is the same, each track counted from its own edge. No standoff holes.",
             ha="center", fontsize=8.3, bbox=BOX)
    save(fig, "13_harambot.png")


def figures():
    L = layout()
    leg_all = [("rail18", "P", "+ rail, 18 AWG red"), ("rail18", "G", "- rail, 18 AWG black"),
               ("wire26", "D", "data wire, 26 AWG purple"), ("wire26", "P", "+ jumper, 26 AWG red"),
               ("bridge", None, "solder bridge (pad to pad)"), ("joint", None, "solder joint"),
               ("halo", None, "white outline: passes OVER\nthe wire below, no contact")]
    fig_cutting()
    fig_side(L, "top", 0, 0, "2. The cut hub, its two holes drilled (H8 and H20): mark F and R", "02_drill.png",
             notes="The holes are at column 7, rows 7 and 19 in the hub's numbering (the dashed rings: the screw heads on "
                   "top, the hex standoffs underneath).\nThe hub is symmetric, so either way round works: write F at the "
                   "front edge (row O's side) and R at the right edge (column 27's side), on the TOP side.")
    fig_side(L, "top", 2, 2, "3. Fit the six headers on top, openings facing out", "03_headers_top.png",
             notes="Each header lies flat, its opening over the side edge, its three tails down through the holes of "
                   "row 4 (right side) or row 22 (left side),\ncolumns 1-3, 6-8 and 11-13. Hold them flat with tape, "
                   "turn the board over and solder one tail of each, check they sit flat, then the rest.")
    fig_side(L, "bottom", 2, 2, "3. (underside) Solder the 18 tails", "04_tails.png", legend_items=leg_all[4:6],
             notes="Small joints: the tails are only 2 mm apart. The numbers are the pins: 1 data, 2 +, 3 -. "
                   "On the right side pin 1 is toward the back; on the left side, toward the front.")
    fig_side(L, "bottom", 3, 3, "4. Solder bridges: each pin out to its own pad", "05_bridges.png",
             legend_items=leg_all[4:6],
             notes="Data (pin 1): one pad outward.  - (pin 3): two pads outward.  + (pin 2): one pad inward.\n"
                   "A bridge is a blob of solder joining two neighbouring pads, or better a scrap of cut-off lead laid "
                   "along them and soldered.")
    fig_side(L, "bottom", 4, 4, "5. The outer tracks: data wire and - rail on each side", "06_outer_rails.png",
             legend_items=leg_all[:3] + leg_all[4:6],
             notes="Lay each wire along its row, strip a 2 mm window where it meets a bridge (the silver marks), "
                   "solder it there and nowhere else.\nLeave 25 mm of every wire past the front edge for the splices.")
    fig_side(L, "bottom", 5, 5, "6. Data jumpers: over the - rail to the data wire", "07_data_jumpers.png",
             legend_items=[leg_all[2], leg_all[6]],
             notes="Six short purple jumpers (26 AWG), each from a data pin's pad, over the - rail (insulated there), "
                   "to a window in the data wire.")
    fig_side(L, "bottom", 6, 6, "7. The + rails and their jumpers", "08_plus_rails.png",
             legend_items=[leg_all[0], leg_all[3], leg_all[5]],
             notes="The + rails run along rows 10 and 16, clear of the standoffs. Each + pin's pad gets a red 26 AWG "
                   "jumper in to its rail;\nthe middle ports' jumpers go round the standoff (along row 5 or 21 to "
                   "column 5, then in).")
    fig_side(L, "top", 7, 7, "8. The capacitor on top, along the middle", "08b_capacitor_top.png",
             notes="Lying flat, its leads at the front end bent down through holes (13, 10) and (13, 12): the + lead "
                   "(the long one) in row 10,\nthe - lead (the striped side) in row 12. Backwards it can burst.")
    fig_side(L, "bottom", 7, 7, "8. (underside) The capacitor's legs", "08c_capacitor_bottom.png",
             notes="The + leg solders onto the right + rail's window at (13, 10). The - leg gets a black 26 AWG jumper "
                   "off the front edge to the - splice.")
    fig_splices(L)
    fig_side(L, "bottom", 7, None, "9. The finished underside", "10_final_bottom.png", legend_items=leg_all)
    fig_side(L, "top", 7, None, "9. The finished top", "10_final_top.png")
    fig_tests()
    fig_offcut()
    fig_harambot()


def write_html():
    import base64
    import io
    import re

    import markdown
    from PIL import Image
    md = (HERE / "docs" / "hub_build.md").read_text()
    remap = {2: 4, 3: 4, 4: 4, 5: 8, 6: 8, 7: 8, 8: 8}       # GitHub's list indents (2-3 a level) to Python-Markdown's 4
    lines = [" " * remap.get(len(ln) - len(ln.lstrip(" ")), len(ln) - len(ln.lstrip(" "))) + ln.lstrip(" ")
             for ln in md.split("\n")]
    item = re.compile(r"^ *(\d+\.|-) ")
    out = []
    for ln in lines:                                         # a list needs a blank line before it in Python-Markdown
        if item.match(ln) and out and out[-1].strip() and not item.match(out[-1]) and not out[-1].startswith(" "):
            out.append("")
        out.append(ln)
    body = markdown.markdown("\n".join(out), extensions=["tables"])

    def embed(m):
        im = Image.open(OUT / m.group(1)).convert("RGB")
        if im.width > 1500:
            im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.quantize(colors=96, method=Image.Quantize.MEDIANCUT).save(buf, "PNG", optimize=True)
        return f'src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"'
    body = re.sub(r'src="\.\./out/hub_build/([^"]+)"', embed, body)
    css = ("body{font:16px/1.5 -apple-system,Helvetica,Arial,sans-serif;max-width:1050px;margin:24px auto;padding:0 "
           "16px;color:#222;background:#fff}img{width:100%;border:1px solid #ddd;border-radius:6px;margin:8px 0}"
           "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px;vertical-align:top}"
           "code{background:#f3f3f3;padding:1px 4px;border-radius:3px}h2{border-bottom:2px solid #eee;"
           "padding-bottom:4px;margin-top:40px}")
    page = (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
            f"initial-scale=1'><title>Hub build</title><style>{css}</style></head><body>{body}</body></html>")
    (OUT / "hub_build.html").write_text(page)
    print(OUT / "hub_build.html", flush=True)


if __name__ == "__main__":
    probs, crossings = check()
    print(f"hub layout: {len(probs)} problems, {crossings} insulated crossings")
    for p in probs:
        print("  ", p)
    if probs:
        sys.exit(1)
    import matplotlib
    matplotlib.use("Agg")
    figures()
    if (HERE / "docs" / "hub_build.md").exists():
        write_html()
