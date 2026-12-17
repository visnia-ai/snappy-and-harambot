"""The netlist read back from the manufacturing files themselves, compared with the design's: the check a board
house's CAM department runs, done here first. It does not use KiCad: it draws the four copper Gerbers (fab/gerbers)
as pictures at 20 um a pixel, joins what touches, joins the layers where the drill file has a plated hole, and then
asks of every pad and via in the IPC-D-356 netlist (fab/servo-driver.d356): is it joined to every other point of its
net (no open), and to no point of another net (no short)?

    .venv/bin/python parts/boards/servo-driver/verify/gerber_netlist.py

Writes verify/out/gerber_netlist.json. Exit code 1 on any open or short.
"""
import json
import math
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
FAB = os.path.join(os.path.dirname(HERE), "fab")
G = os.path.join(FAB, "gerbers")
LAYERS = [("top", "servo-driver-F_Cu.gtl"), ("in1", "servo-driver-In1_Cu.g1"), ("in2", "servo-driver-In2_Cu.g2"),
          ("bottom", "servo-driver-B_Cu.gbl")]
RES = 0.02                 # mm per pixel
X0, Y0, W, H = 98.2, 73.0, 54.8, 54.0     # the picture's window in KiCad's coordinates (the board with 1 mm around)


def px(x, y):              # Gerber mm (y up, negative) -> pixel
    return ((x - X0) / RES, (-y - Y0) / RES)


class Canvas:
    def __init__(self):
        self.im = Image.new("1", (int(W / RES), int(H / RES)), 0)
        self.d = ImageDraw.Draw(self.im)

    def circle(self, x, y, dia):
        cx, cy = px(x, y)
        r = dia / 2 / RES
        self.d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=1)

    def poly(self, pts):
        if len(pts) >= 3:
            self.d.polygon([px(*p) for p in pts], fill=1)

    def line(self, a, b, w):
        if w <= 0:
            return
        (ax, ay), (bx, by) = a, b
        L = math.hypot(bx - ax, by - ay)
        if L > 1e-9:
            nx, ny = -(by - ay) / L * w / 2, (bx - ax) / L * w / 2
            self.poly([(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)])
        self.circle(ax, ay, w)
        self.circle(bx, by, w)


def macro_shapes(body, params):
    """An aperture macro's primitives as shapes about the flash point: ('c', x, y, d), ('p', [pts]), ('l', a, b, w)."""
    def val(expr):
        expr = re.sub(r"\$(\d+)", lambda m: repr(params[int(m.group(1)) - 1]), expr).replace("x", "*").replace("X", "*")
        assert re.fullmatch(r"[0-9eE+\-*/(). ]+", expr), expr
        return float(eval(expr))               # arithmetic on numbers only (checked just above)

    def rot(p, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return (p[0] * c - p[1] * s, p[0] * s + p[1] * c)
    out = []
    for prim in body:
        if prim.startswith("0 "):                # a comment
            continue
        f = [t.strip() for t in prim.split(",")]
        code = int(f[0])
        v = [val(t) for t in f[1:]]
        if code == 1:
            assert v[0] == 1
            c = (v[2], v[3]) if len(v) < 5 else rot((v[2], v[3]), v[4])
            out.append(("c", c[0], c[1], v[1]))
        elif code == 4:
            n = int(v[1])
            pts = [(v[2 + 2 * i], v[3 + 2 * i]) for i in range(n + 1)]
            out.append(("p", [rot(p, v[2 + 2 * (n + 1)]) for p in pts]))
        elif code == 20:
            out.append(("l", rot((v[2], v[3]), v[6]), rot((v[4], v[5]), v[6]), v[1], "butt"))
        elif code == 21:
            w, h, cx, cy, a = v[1], v[2], v[3], v[4], v[5]
            pts = [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
            out.append(("p", [rot(p, a) for p in pts]))
        elif code == 5:
            n, cx, cy, dia, a = int(v[1]), v[2], v[3], v[4], v[5]
            out.append(("p", [rot((cx + dia / 2 * math.cos(2 * math.pi * i / n), cy + dia / 2 * math.sin(2 * math.pi * i / n)), a)
                              for i in range(n)]))
        else:
            raise ValueError(f"aperture macro primitive {code} is not handled")
    return out


def draw_gerber(path):
    txt = open(path).read()
    c = Canvas()
    macros, aps = {}, {}
    for m in re.finditer(r"%AM([^*]+)\*(.*?)%", txt, re.S):
        macros[m.group(1)] = [p.strip() for p in m.group(2).split("*") if p.strip()]
    for m in re.finditer(r"%ADD(\d+)([^,*]+),?([^*]*)\*%", txt):
        n, kind, par = int(m.group(1)), m.group(2), [float(t) for t in m.group(3).split("X") if t]
        aps[n] = (kind, par)
    assert "%FSLAX46Y46*%" in txt and "%MOMM*%" in txt, "unexpected Gerber format"
    assert "%LPC" not in txt, "clear polarity in a copper layer is not handled"
    body = re.sub(r"%[^%]*%", "", txt)
    x = y = 0.0
    ap, region, contour, interp = None, False, [], 1
    n_flash = n_draw = n_region = 0

    def flash(x, y):
        kind, par = aps[ap]
        if kind == "C":
            c.circle(x, y, par[0])
        elif kind == "R":
            w, h = par[0], par[1]
            c.poly([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)])
        elif kind == "O":
            w, h = par[0], par[1]
            if w >= h:
                c.line((x - (w - h) / 2, y), (x + (w - h) / 2, y), h)
            else:
                c.line((x, y - (h - w) / 2), (x, y + (h - w) / 2), w)
        else:
            for s in macro_shapes(macros[kind], par):
                if s[0] == "c":
                    c.circle(x + s[1], y + s[2], s[3])
                elif s[0] == "p":
                    c.poly([(x + p[0], y + p[1]) for p in s[1]])
                else:
                    (ax, ay), (bx, by), w = s[1], s[2], s[3]
                    L = math.hypot(bx - ax, by - ay)
                    nx, ny = (-(by - ay) / L * w / 2, (bx - ax) / L * w / 2) if L else (0, 0)
                    c.poly([(x + ax + nx, y + ay + ny), (x + bx + nx, y + by + ny), (x + bx - nx, y + by - ny),
                            (x + ax - nx, y + ay - ny)])
    for cmd in body.replace("\n", "").split("*"):
        cmd = cmd.strip()
        if not cmd or cmd.startswith("G04"):
            continue
        if cmd in ("G01", "G02", "G03", "G75", "G74", "M02"):
            interp = {"G01": 1, "G02": 2, "G03": 3}.get(cmd, interp)
            continue
        if cmd == "G36":
            region, contour = True, []
            continue
        if cmd == "G37":
            c.poly(contour)
            n_region += 1
            region, contour = False, []
            continue
        m = re.fullmatch(r"(?:G54)?D(\d+)", cmd)
        if m and int(m.group(1)) >= 10:
            ap = int(m.group(1))
            continue
        m = re.fullmatch(r"(G0[123])?(?:X(-?\d+))?(?:Y(-?\d+))?(?:I(-?\d+))?(?:J(-?\d+))?(?:D0?([123]))?", cmd)
        assert m, f"unhandled Gerber command {cmd!r} in {os.path.basename(path)}"
        if m.group(1):
            interp = int(m.group(1)[2])
        nx_ = float(m.group(2)) / 1e6 if m.group(2) is not None else x
        ny_ = float(m.group(3)) / 1e6 if m.group(3) is not None else y
        op = int(m.group(6)) if m.group(6) else 1
        assert interp == 1 or op != 1, "arcs are not handled (none expected in these files)"
        if region:
            if op == 2:
                c.poly(contour)
                contour = [(nx_, ny_)]
            else:
                if not contour:
                    contour = [(x, y)]
                contour.append((nx_, ny_))
        elif op == 1:
            kind, par = aps[ap]
            assert kind == "C", "a trace drawn with a non-round aperture"
            c.line((x, y), (nx_, ny_), par[0])
            n_draw += 1
        elif op == 3:
            flash(nx_, ny_)
            n_flash += 1
        x, y = nx_, ny_
    return np.array(c.im, dtype=bool), dict(flashes=n_flash, draws=n_draw, regions=n_region)


def drills():
    hits, tools, t = [], {}, None
    for line in open(os.path.join(G, "servo-driver-PTH.drl")):
        line = line.strip()
        m = re.fullmatch(r"T(\d+)C([\d.]+)", line)
        if m:
            tools[int(m.group(1))] = float(m.group(2))
            continue
        m = re.fullmatch(r"T(\d+)", line)
        if m:
            t = int(m.group(1))
            continue
        m = re.fullmatch(r"X(-?[\d.]+)Y(-?[\d.]+)", line)
        if m:
            hits.append((float(m.group(1)), float(m.group(2)), tools[t]))
    return hits


def netlist():
    recs = []
    for line in open(os.path.join(FAB, "servo-driver.d356")):
        m = re.match(r"^(317|327)(.{14})\s+(\S+)\s+(?:-(\S+)\s+)?(?:M\s*)?(?:D(\d{4})[PU])?A(\d\d)X([+-]\d+)Y([+-]\d+)", line)
        if not m:
            assert not line.startswith(("317", "327")), "unread netlist record: " + line
            continue
        net = m.group(2).strip()
        if net == "N/C":                         # a pad on no net (the fiducials)
            continue
        recs.append(dict(kind=m.group(1), net=net, ref=m.group(3), pin=m.group(4) or "", access=int(m.group(6)),
                         drill=int(m.group(5)) * 0.00254 if m.group(5) else 0.0,
                         x=int(m.group(7)) * 0.00254, y=int(m.group(8)) * 0.00254))     # 0.0001 inch
    return recs


def main(fault=None):
    """fault: None, or a deliberate error to prove the check finds one: "short" (a solder-bridge-like strip of copper
    between a socket's + and - pins on the top layer) or "open" (the plated hole of the via that takes the gate
    signal to the bottom layer left out)."""
    labels, stats = {}, {}
    for name, f in LAYERS:
        img, st = draw_gerber(os.path.join(G, f))
        if fault == "short" and name == "top":
            (ax, ay), (bx, by) = px(104.0, -118.0), px(106.0, -118.0)
            img[int(ay) - 5:int(ay) + 5, int(ax):int(bx)] = True
        lab, n = ndimage.label(img)                # 4-connected: copper that only meets at a pixel's corner is apart
        labels[name], stats[name] = lab, dict(st, pieces=int(n), copper_percent=round(100 * img.mean() * W * H / (52.8 * 52.0), 1))
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def piece(layer, x, y, r):
        """The copper piece on a layer round a hole of radius r at (x, y) (Gerber mm), or None."""
        best = {}
        for i in range(16):
            cx, cy = px(x + (r + 0.07) * math.cos(i * math.pi / 8), y + (r + 0.07) * math.sin(i * math.pi / 8))
            v = int(labels[layer][int(round(cy)), int(round(cx))])
            if v:
                best[v] = best.get(v, 0) + 1
        return max(best, key=best.get) if best else None

    holes = drills()
    if fault == "open":
        holes = [h for h in holes if math.hypot(h[0] - 111.275, h[1] + 93.2) > 0.01]
    bare = 0
    for (x, y, d) in holes:                      # a plated hole joins the copper it passes through
        nodes = [(L, piece(L, x, y, d / 2)) for L, _ in LAYERS]
        nodes = [n for n in nodes if n[1]]
        bare += not nodes
        for n in nodes[1:]:
            parent[find(n)] = find(nodes[0])
    recs = netlist()
    by_net, by_root, lost = {}, {}, []
    for r in recs:
        if r["kind"] == "327":
            cx, cy = px(r["x"], r["y"])
            layer = "top" if r["access"] == 1 else "bottom"
            v = int(labels[layer][int(round(cy)), int(round(cx))])
            node = (layer, v) if v else None
        else:
            v = piece("top", r["x"], r["y"], r["drill"] / 2)
            node = ("top", v) if v else None
        if node is None:
            lost.append(f"{r['ref']}-{r['pin']} ({r['net']})")
            continue
        root = find(node)
        by_net.setdefault(r["net"], set()).add(root)
        by_root.setdefault(root, set()).add(r["net"])
    opens = {n: len(s) for n, s in by_net.items() if len(s) > 1}
    shorts = [sorted(s) for s in by_root.values() if len(s) > 1]
    res = dict(layers=stats, plated_holes=len(holes), holes_without_copper=bare, netlist_points=len(recs),
               nets=len(by_net), points_without_copper=lost, opens=opens, shorts=shorts)
    if fault == "raw":
        return dict(labels=labels, find=find, recs=recs, holes=holes, piece=piece)
    if fault:
        return res
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    for name, st in stats.items():
        print(f"{name:7s} {st['flashes']:4d} pads and vias, {st['draws']:4d} trace segments, {st['regions']:3d} filled regions "
              f"-> {st['pieces']:3d} separate pieces of copper, {st['copper_percent']} % of the board")
    print(f"{len(holes)} plated holes; {len(recs)} netlist points on {len(by_net)} nets")
    print("points with no copper under them:", lost or "none")
    print("OPENS (a net in more than one piece):", opens or "none")
    print("SHORTS (two nets in one piece):", shorts or "none")
    # the check must find a fault when there is one
    a, b = main("short"), main("open")
    found = bool(a["shorts"]) and bool(b["opens"])
    res["self_test"] = {"injected short found": a["shorts"], "injected open found": b["opens"], "passed": found}
    print("self-test: a strip between S1's + and - pins ->", a["shorts"] or "NOT FOUND",
          "| the gate via's hole left out ->", b["opens"] or "NOT FOUND")
    json.dump(res, open(os.path.join(HERE, "out", "gerber_netlist.json"), "w"), indent=1)
    return 1 if (opens or shorts or lost or not found) else 0


if __name__ == "__main__":
    sys.exit(main())
