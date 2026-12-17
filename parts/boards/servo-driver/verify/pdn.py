"""Voltage drop and heating in the board's copper for the servo current, worked out from the manufacturing files:
the copper of each power net as the Gerbers draw it (verify/gerber_netlist.py's pictures, here at 0.2 mm a cell),
every plated hole as the resistor its barrel is, the pads as the terminals.

    .venv/bin/python parts/boards/servo-driver/verify/pdn.py

Loads: an HD-1910 draws 0.9 A at its rated torque and 2.0 A stalled (7.4 V, its datasheet), so a chain of six on one
socket is 5.4 A rated and 12 A stalled; the board as a whole is checked at 10 A (continuous) and 20 A (peaks), shared
by the six sockets. Copper: 35 um outer layers (0.49 mohm per square), 17.5 um inner (0.98), 18 um in the holes
(JLCPCB's 1.6 mm four-layer stackup: 0.21 mm from each outer layer to the next, 1.07 mm between the inner two).
Writes verify/out/pdn.json and pdn.png. The MOSFETs' own resistance is added from the datasheet, as stated.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gerber_netlist as gn  # noqa: E402

K = 10                                  # 0.02 mm pixels per 0.2 mm cell (light enough to factorise in memory)
CELL = gn.RES * K
RHO = 1.72e-8                           # ohm m
SHEET = {"top": RHO / 35e-6, "in1": RHO / 17.5e-6, "in2": RHO / 17.5e-6, "bottom": RHO / 35e-6}     # ohm per square
Z = {"top": 0.0, "in1": 0.21, "in2": 1.28, "bottom": 1.49}       # mm below the top copper
PLATING = 18e-6
ORDER = ["top", "in1", "in2", "bottom"]
RDS_HOT = 0.0105                        # ohm: AO4447A at Vgs -4.5 V, 8.2 mohm max at 25 C, x 1.28 at 100 C
FUSE_R = (0.004, 0.022)                 # ohm: BSMD1206L-300-16V, least as delivered and most after a trip (datasheet;
#                                         r2's BSMD1812-300-16V: 0.010 to 0.050)
FUSE_HOLD, FUSE_TRIP = 3.0, 6.0         # A at 25 C (holds 2.25 A at 50 C and 2.16 A at 60 C: the datasheet's table)
FUSE_FAST = 8.0                         # A: opens within 5 s (the datasheet's one time-to-trip figure)
FUSED_W = 1.3                           # mm: the least width of a fuse's copper to its socket (layout.py: FUSE_OUT_W,
#                                         held by its check_fuses(); the stub on the rail side is 1.4 mm)
RISE_MAX = 60.0                         # K at the fuse's trip current: with 45 C inside the body the copper then stays
#                                         at the 105 C the socket's housing is rated for (TE), under the laminate's 130 C


def ipc2221_rise(amps, width_mm, um=35.0):
    """IPC-2221's chart formula for an outer trace in still air, I = 0.048 dT^0.44 A^0.725 (A in square mils), solved
    for the rise. It is for a long trace: the pieces here are 2 to 7 mm between pads and vias, so they run cooler."""
    a = (width_mm / 0.0254) * (um / 25.4)
    return (amps / (0.048 * a ** 0.725)) ** (1 / 0.44)


class Net:
    def __init__(self, raw, net):
        """The copper of one net on the 0.1 mm grid: a cell is copper if half of it is."""
        self.raw, self.net = raw, net
        recs = [r for r in raw["recs"] if r["net"] == net]
        assert recs, net
        self.recs = {(r["ref"], r["pin"]): r for r in recs}
        root = None
        for r in recs:                  # the net's set of copper pieces
            node = self._node(r)
            root = raw["find"](node)
            break
        self.mask, self.index, n = {}, {}, 0
        for L in ORDER:
            lab = raw["labels"][L]
            ids = [i for i in range(1, int(lab.max()) + 1) if raw["find"]((L, i)) == root]
            m = np.isin(lab, ids)
            h, w = (m.shape[0] // K) * K, (m.shape[1] // K) * K
            c = m[:h, :w].reshape(h // K, K, w // K, K).mean((1, 3)) >= 0.5
            self.mask[L] = c
            idx = -np.ones(c.shape, int)
            idx[c] = np.arange(n, n + c.sum())
            n += int(c.sum())
            self.index[L] = idx
        self.n = n
        rows, cols, vals = [], [], []
        for L in ORDER:                 # each cell to its right and lower neighbour: one square of the layer's sheet
            idx, g = self.index[L], 1.0 / SHEET[L]
            for a, b in ((idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :])):
                ok = (a >= 0) & (b >= 0)
                rows += [a[ok], b[ok]]
                cols += [b[ok], a[ok]]
                vals += [np.full(ok.sum(), g)] * 2
        self.barrels = 0
        for (x, y, d) in raw["holes"]:  # a plated hole: a resistor between the layers it joins on this net
            cx, cy = gn.px(x, y)
            here = []
            for L in ORDER:
                i = self._near(L, cx / K, cy / K, d / 2 / CELL + 2.5)
                if i is not None:
                    here.append((L, i))
            for (La, a), (Lb, b) in zip(here, here[1:]):
                r = RHO * (Z[Lb] - Z[La]) * 1e-3 / (math.pi * d * 1e-3 * PLATING)
                rows += [np.array([a, b])]
                cols += [np.array([b, a])]
                vals += [np.full(2, 1.0 / r)]
                self.barrels += 1
        rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        A = sparse.coo_matrix((-vals, (rows, cols)), shape=(n, n)).tocsr()
        self.A = A - sparse.diags(np.asarray(A.sum(1)).ravel())

    def _node(self, r):
        if r["kind"] == "327":
            cx, cy = gn.px(r["x"], r["y"])
            L = "top" if r["access"] == 1 else "bottom"
            return (L, int(self.raw["labels"][L][int(round(cy)), int(round(cx))]))
        return ("top", self.raw["piece"]("top", r["x"], r["y"], r["drill"] / 2))

    def _near(self, L, cx, cy, rad):
        """A copper cell of this net on layer L within rad cells of (cx, cy), nearest first."""
        idx = self.index[L]
        y0, y1 = max(int(cy - rad), 0), min(int(cy + rad) + 1, idx.shape[0])
        x0, x1 = max(int(cx - rad), 0), min(int(cx + rad) + 1, idx.shape[1])
        sub = idx[y0:y1, x0:x1]
        ys, xs = np.nonzero(sub >= 0)
        if not len(ys):
            return None
        d2 = (ys + y0 - cy) ** 2 + (xs + x0 - cx) ** 2
        k_ = int(np.argmin(d2))
        return int(sub[ys[k_], xs[k_]]) if d2[k_] <= rad * rad else None

    def pad_cells(self, ref, pin):
        """The cells a pad touches: on every layer for a through-hole pad (the hole is filled with solder and the
        pin), on top for a surface pad."""
        r = self.recs[(ref, pin)]
        cx, cy = gn.px(r["x"], r["y"])
        cx, cy = cx / K, cy / K
        rad = (r["drill"] / 2 + 0.35) / CELL if r["kind"] == "317" else 0.3 / CELL
        cells = set()
        for L in (ORDER if r["kind"] == "317" else ["top" if r["access"] == 1 else "bottom"]):
            idx = self.index[L]
            y0, y1 = max(int(cy - rad), 0), int(cy + rad) + 2
            x0, x1 = max(int(cx - rad), 0), int(cx + rad) + 2
            sub = idx[y0:y1, x0:x1]
            ys, xs = np.nonzero(sub >= 0)
            for yy, xx in zip(ys, xs):
                if (yy + y0 - cy) ** 2 + (xx + x0 - cx) ** 2 <= rad * rad:
                    cells.add(int(sub[yy, xx]))
        assert cells, (ref, pin)
        return sorted(cells)

    def prepare(self, reference, terminals):
        """reference: the pads held at 0 V together; terminals: {name: pads}. Factorises once; afterwards
        self.green[name] is the voltage everywhere for 1 A pushed in at that terminal and taken out at the reference."""
        n = self.n
        names = list(terminals)
        groups = [list(reference)] + [list(terminals[k_]) for k_ in names]
        big = 1e4                                                # siemens: a pad is one piece of metal
        rows, cols, vals = [], [], []
        for gi, pads in enumerate(groups):
            node = n + gi
            for pad in pads:
                for c in self.pad_cells(*pad):
                    rows += [c, node, c, node]
                    cols += [c, node, node, c]
                    vals += [big, big, -big, -big]
        m = n + len(groups)
        A = sparse.bmat([[self.A, None], [None, sparse.csr_matrix((len(groups), len(groups)))]]).tocsr()
        A = (A + sparse.coo_matrix((vals, (rows, cols)), shape=(m, m)).tocsr()).tocsc()
        keep = np.arange(m) != n                                 # the reference's node is 0 V
        lu = splu(A[keep][:, keep])
        self.green, self.term = {}, {}
        for gi, k_ in enumerate(names):
            b = np.zeros(m)
            b[n + 1 + gi] = 1.0
            v = np.zeros(m)
            v[keep] = lu.solve(b[keep])
            self.green[k_] = v
            self.term[k_] = n + 1 + gi

    def load(self, amps):
        """amps: {terminal: current in}. Returns each terminal's voltage, the power lost in the copper, the map."""
        v = sum(a * self.green[k_] for k_, a in amps.items())
        volts = {k_: float(v[self.term[k_]]) for k_ in amps}
        return volts, float(sum(a * volts[k_] for k_, a in amps.items())), v[:self.n]

    def density(self, v):
        """The largest current per mm of copper width on each layer (A/mm) and where, away from the pads."""
        out = {}
        for L in ORDER:
            idx = self.index[L]
            V = np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)
            gx = np.abs(np.diff(V, axis=1))[:-1, :] / SHEET[L]       # amps through a cell edge
            gy = np.abs(np.diff(V, axis=0))[:, :-1] / SHEET[L]
            j = np.sqrt(np.nan_to_num(gx) ** 2 + np.nan_to_num(gy) ** 2) / CELL      # A per mm of width
            if j.size and j.max() > 0:
                iy, ix = np.unravel_index(int(np.argmax(j)), j.shape)
                out[L] = dict(a_per_mm=round(float(j.max()), 2),
                              at=[round(gn.X0 + ix * CELL, 1), round(gn.Y0 + iy * CELL, 1)])
        return out


def main():
    raw = gn.main("raw")
    res = {"cell_mm": CELL}
    socks = [f"J{n}" for n in range(10, 16)]
    vsw, gnd = Net(raw, "/VSW"), Net(raw, "/GND")
    fuse = {j: f"F{i + 1}" for i, j in enumerate(socks)}                 # each socket's + pin is behind its fuse
    vsw.prepare([("Q2", p) for p in "5678"], {j: [(fuse[j], "1")] for j in socks})
    gnd.prepare([("J1", "2")], {j: [(j, "3")] for j in socks})
    stub = {}                                                            # the fuse's other pad to the + pin
    for i, j in enumerate(socks):
        vs = Net(raw, f"/VS{i + 1}")
        vs.prepare([(fuse[j], "2")], {"pin": [(j, "2")]})
        stub[j] = vs.load({"pin": 1.0})[0]["pin"]
    res["cells"] = {"/VSW": vsw.n, "/GND": gnd.n, "plated-hole links on VSW": vsw.barrels, "on GND": gnd.barrels}
    # ---- each socket alone: resistance from Q2's drains to its + pin, and from its - pin to the pack's - pad
    table = {j: dict(plus_mohm=round((vsw.load({j: 1.0})[0][j] + stub[j]) * 1e3, 2),
                     minus_mohm=round(gnd.load({j: 1.0})[0][j] * 1e3, 2)) for j in socks}
    res["per socket, copper only (Q2 to its fuse and on to its + pin; its - pin to the pack's - pad)"] = table
    res["each socket's fuse (mohm, datasheet: as delivered to after a trip)"] = [round(r * 1e3) for r in FUSE_R]
    res["each socket's fuse: holds / trips (A, 25 C)"] = [FUSE_HOLD, FUSE_TRIP]
    worst = max(table, key=lambda j: table[j]["plus_mohm"] + table[j]["minus_mohm"])
    # ---- the other legs of the path
    vin, fs = Net(raw, "/VIN_RAW"), Net(raw, "/FET_S")
    vin.prepare([("Q1", p) for p in "5678"], {"pad": [("J1", "1")]})
    fs.prepare([("Q2", p) for p in "123"], {"q1": [("Q1", p) for p in "123"]})
    u_in, u_fs = vin.load({"pad": 1.0})[0]["pad"], fs.load({"q1": 1.0})[0]["q1"]
    res["pack + pad to Q1 (mohm)"] = round(u_in * 1e3, 2)
    res["Q1 to Q2, the sources' copper (mohm)"] = round(u_fs * 1e3, 2)
    res["both FETs, hot (mohm, datasheet)"] = round(2 * RDS_HOT * 1e3, 1)
    fixed = u_in + u_fs + 2 * RDS_HOT
    # ---- load cases
    cases = {"10 A continuous, shared by the six sockets": {j: 10 / 6 for j in socks},
             "20 A peak, shared by the six sockets": {j: 20 / 6 for j in socks},
             f"one chain at its fuse's hold current (3 A) on {worst}": {worst: 3.0},
             f"one chain of five at rated torque (4.5 A) on {worst}": {worst: 4.5},
             f"one chain of six at rated torque (5.4 A) on {worst}": {worst: 5.4},
             f"one chain of six stalled (12 A) on {worst}": {worst: 12.0},
             f"a short some cables down one chain (18 A, the estimate's top) on {worst}": {worst: 18.0}}
    maps = {}
    for name, load in cases.items():
        total = sum(load.values())
        vp, p_plus, vm = vsw.load({j: -a for j, a in load.items()})      # out at the sockets' + pins
        vg, p_minus, vgm = gnd.load(load)                                # back in at their - pins
        wj = max(load, key=lambda j: vg[j] - vp[j] + stub[j] * load[j])
        maps[name] = (-vm, vgm)
        copper = vg[wj] - vp[wj] + stub[wj] * load[wj]
        res[name] = {
            "copper drop to the worst socket and back (mV)": round(copper * 1e3, 1),
            "its fuse (mV)": [round(r * load[wj] * 1e3) for r in FUSE_R],
            "pack pad to the worst socket and back, with both FETs hot and the fuse at its most (mV)":
                round((copper + fixed * total + FUSE_R[1] * load[wj]) * 1e3, 0),
            "heat in the copper (mW)": round((p_plus + p_minus + (u_in + u_fs) * total ** 2
                                              + sum(stub[j] * a * a for j, a in load.items())) * 1e3, 0),
            "heat in the fuses (mW)": [round(sum(r * a * a for a in load.values()) * 1e3) for r in FUSE_R],
            "the fuse": ("holds" if load[wj] <= FUSE_HOLD else "trips within 5 s (datasheet, from 8 A)" if load[wj] >= FUSE_FAST
                         else "above its trip current: opens, in a time the datasheet does not give" if load[wj] >= FUSE_TRIP
                         else "between holding and tripping: opens if this lasts"),
            "heat in the two FETs, hot (mW)": round(2 * RDS_HOT * total ** 2 * 1e3, 0),
            "largest current per mm of copper width, + side": vsw.density(-vm), "- side": gnd.density(vgm)}
    # ---- the 5 V path at 3 A
    buck, five = Net(raw, "/5V_BUCK"), Net(raw, "/+5V")
    buck.prepare([("Q3", p) for p in "5678"], {"l1": [("L1", "2")]})
    five.prepare([("J3", "1"), ("J3", "2")], {"q3": [("Q3", p) for p in "123"]})
    res["5 V path at 3 A"] = {"inductor to Q3 (mV)": round(buck.load({"l1": 3.0})[0]["l1"] * 1e3, 1),
                              "Q3 to the plug's pins (mV)": round(five.load({"q3": 3.0})[0]["q3"] * 1e3, 1)}
    # ---- the fused copper's heating (the r3 review: nothing passed or failed it)
    rise = {f"{a:g} A": round(ipc2221_rise(a, FUSED_W), 0) for a in (FUSE_HOLD, 4.5, 5.4, FUSE_TRIP)}
    res[f"a fuse's copper to its socket, {FUSED_W:g} mm at the least: IPC-2221's rise for a long outer trace (K)"] = rise
    bad = []
    if rise[f"{FUSE_TRIP:g} A"] > RISE_MAX:
        bad.append(f"the fused copper warms by {rise[f'{FUSE_TRIP:g} A']:.0f} K at the fuse's trip current (limit {RISE_MAX:g})")
    res["failures"] = bad
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "out", "pdn.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("FAILURES:", bad or "none")
    # ---- a picture: the servo rail's plane and the ground plane at 20 A
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vm, vg = maps["20 A peak, shared by the six sockets"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    for a, net, v, L, title in ((ax[0], vsw, vm, "in2", "servo rail (inner layer 2): drop from Q2, mV"),
                                (ax[1], gnd, vg, "in1", "ground (inner layer 1): rise above the pack's - pad, mV")):
        idx = net.index[L]
        img = np.where(idx >= 0, v[np.clip(idx, 0, None)] * 1e3, np.nan)
        im = a.imshow(img, extent=[gn.X0, gn.X0 + img.shape[1] * CELL, gn.Y0 + img.shape[0] * CELL, gn.Y0], cmap="viridis")
        a.set_title(title + " at 20 A shared by six sockets", fontsize=9)
        a.set_xlabel("mm (the board as KiCad draws it, from the top)")
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "out", "pdn.png"), dpi=110)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
