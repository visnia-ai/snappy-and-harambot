"""Write a KiCad schematic from a netlist written in Python.

Symbols come from KiCad's own libraries (or are drawn here, for parts the libraries lack); each part is placed at a
given point, and every pin gets a short wire and a net label, so the drawing is a labelled netlist: connections are
by name, not by drawn wires. Every pin must be given a net or marked not connected, so nothing is left floating by
accident. KiCad itself then checks the result (`kicad-cli sch erc`) and exports the netlist, which `check_netlist`
compares with the one written here.
"""

import json
import os
import re
import subprocess
import uuid as _uuid
from dataclasses import dataclass, field

KICAD = "/Applications/KiCad/KiCad.app/Contents"
KICAD_CLI = KICAD + "/MacOS/kicad-cli"
SYMBOLS = KICAD + "/SharedSupport/symbols"
GRID = 1.27
STUB = 2.54


# ---------------------------------------------------------------- s-expressions

_TOKEN = re.compile(r'\s*(?:(\()|(\))|"((?:[^"\\]|\\.)*)"|([^\s()"]+))', re.S)


class Q(str):
    """A quoted string atom (kept apart from bare atoms so it is written back with quotes)."""


def parse(text):
    """Parse s-expressions into nested lists of str (bare atoms) and Q (quoted strings)."""
    stack, cur, pos = [], [], 0
    while True:
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            break
        pos = m.end()
        if m.group(1):
            stack.append(cur)
            cur = []
        elif m.group(2):
            done, cur = cur, stack.pop()
            cur.append(done)
        elif m.group(3) is not None:
            cur.append(Q(re.sub(r'\\(.)', lambda e: {"n": "\n"}.get(e.group(1), e.group(1)), m.group(3))))
        else:
            cur.append(m.group(4))
    return cur


def dump(node, ind=0):
    """Write a node back as text, one list per line."""
    if isinstance(node, Q):
        return '"' + node.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    if isinstance(node, str):
        return node
    if all(not isinstance(x, list) for x in node):
        return "(" + " ".join(dump(x) for x in node) + ")"
    pad = "\t" * (ind + 1)
    head = [dump(x) for x in node if not isinstance(x, list)]
    out = "(" + " ".join(head)
    for x in node:
        if isinstance(x, list):
            out += "\n" + pad + dump(x, ind + 1)
    return out + "\n" + "\t" * ind + ")"


def find(node, key):
    return [x for x in node if isinstance(x, list) and x and x[0] == key]


def first(node, key):
    r = find(node, key)
    return r[0] if r else None


def uid():
    return str(_uuid.uuid4())


def snap(v):
    return round(round(v / GRID) * GRID, 4)


# ---------------------------------------------------------------- symbols

@dataclass
class Pin:
    number: str
    name: str
    etype: str
    x: float
    y: float
    angle: int
    unit: int
    hidden: bool = False


@dataclass
class Symbol:
    lib_id: str
    tree: list          # the lib_symbols entry, flattened, named lib_id
    pins: list
    units: int
    box: tuple          # x0, y0, x1, y1 in symbol coordinates (y up), per whole symbol
    body: tuple = None  # the same for the graphics alone (no pins)

    def unit_pins(self, unit):
        return [p for p in self.pins if p.unit in (0, unit)]


_LIBS = {}


def _lib(name, path=None):
    if name not in _LIBS:
        path = path or os.path.join(SYMBOLS, name + ".kicad_sym")
        tree = parse(open(path).read())[0]
        _LIBS[name] = {x[1]: x for x in find(tree, "symbol")}
    return _LIBS[name]


def _flatten(libname, name):
    lib = _lib(libname)
    node = [list(x) if isinstance(x, list) else x for x in lib[name]]
    ext = first(node, "extends")
    if ext is None:
        return node
    parent = _flatten(libname, ext[1])
    props = {p[1]: p for p in find(node, "property")}
    out = [parent[0], Q(name)]
    for x in parent[2:]:
        if isinstance(x, list) and x and x[0] == "property" and x[1] in props:
            out.append(props.pop(x[1]))
        elif isinstance(x, list) and x and x[0] == "symbol":
            out.append(["symbol", Q(x[1].replace(ext[1], name, 1))] + x[2:])
        else:
            out.append(x)
    out[2:2] = list(props.values())
    return out


def _pins_and_box(tree):
    pins, xs, ys, units, gx, gy = [], [], [], set(), [], []
    for sub in find(tree, "symbol"):
        m = re.match(r".*_(\d+)_(\d+)$", sub[1])
        unit, style = int(m.group(1)), int(m.group(2))
        if style not in (0, 1):
            continue
        if unit:
            units.add(unit)
        for item in sub:
            if not isinstance(item, list):
                continue
            if item[0] == "pin":
                at = first(item, "at")
                num = first(item, "number")[1]
                nm = first(item, "name")[1]
                hid = any(x == "hide" or (isinstance(x, list) and x[:2] == ["hide", "yes"]) for x in item)
                x, y, a = float(at[1]), float(at[2]), int(float(at[3]))
                length = float(first(item, "length")[1])
                pins.append(Pin(str(num), str(nm), item[1], x, y, a, unit, hid))
                dx, dy = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[a]
                xs += [x, x + dx * length]
                ys += [y, y + dy * length]
            if item[0] in ("rectangle", "polyline", "circle", "arc"):
                for key in ("start", "end", "xy", "center", "mid"):
                    for pt in _walk(item, key):
                        xs.append(float(pt[1]))
                        ys.append(float(pt[2]))
                        gx.append(float(pt[1]))
                        gy.append(float(pt[2]))
                if item[0] == "circle":
                    c, r = first(item, "center"), float(first(item, "radius")[1])
                    gx += [float(c[1]) - r, float(c[1]) + r]
                    gy += [float(c[2]) - r, float(c[2]) + r]
    box = (min(xs), min(ys), max(xs), max(ys)) if xs else (0, 0, 0, 0)
    body = (min(gx), min(gy), max(gx), max(gy)) if gx else box
    return pins, max(units) if units else 1, box, body


def _walk(node, key):
    for x in node:
        if isinstance(x, list):
            if x and x[0] == key and len(x) >= 3:
                yield x
            yield from _walk(x, key)


def library_symbol(lib_id):
    libname, name = lib_id.split(":", 1)
    tree = _flatten(libname, name)
    tree = [tree[0], Q(lib_id)] + tree[2:]
    pins, units, box, body = _pins_and_box(tree)
    return Symbol(lib_id, tree, pins, units, box, body)


def drawn_symbol(lib_id, pins_left, pins_right, ref="U", value="", footprint="", datasheet="", description="",
                 width=20.32, pins_top=(), pins_bottom=()):
    """A box symbol for a part KiCad's libraries lack. Each pin list holds (number, name, electrical type) from the
    top down (or left to right for top and bottom); None leaves a gap."""
    name = lib_id.split(":", 1)[1]
    rows = max(len(pins_left), len(pins_right))
    h = (rows + 1) * 2.54
    w = width
    top = round(round(h / 2 / 2.54 + 0.4999) * 2.54, 4)
    bot = -top
    body = ["symbol", Q(name + "_0_1"),
            ["rectangle", ["start", f"{-w / 2:g}", f"{top:g}"], ["end", f"{w / 2:g}", f"{bot:g}"],
             ["stroke", ["width", "0.254"], ["type", "default"]], ["fill", ["type", "background"]]]]
    pinnode = ["symbol", Q(name + "_1_1")]

    def pin(num, nm, et, x, y, a):
        pinnode.append(["pin", et, "line", ["at", f"{x:g}", f"{y:g}", str(a)], ["length", "2.54"],
                        ["name", Q(nm), ["effects", ["font", ["size", "1.27", "1.27"]]]],
                        ["number", Q(num), ["effects", ["font", ["size", "1.27", "1.27"]]]]])

    for i, p in enumerate(pins_left):
        if p:
            pin(p[0], p[1], p[2], -w / 2 - 2.54, top - 2.54 * (i + 1), 0)
    for i, p in enumerate(pins_right):
        if p:
            pin(p[0], p[1], p[2], w / 2 + 2.54, top - 2.54 * (i + 1), 180)
    for i, p in enumerate(pins_top):
        if p:
            pin(p[0], p[1], p[2], -w / 2 + 2.54 * (i + 1), top + 2.54, 270)
    for i, p in enumerate(pins_bottom):
        if p:
            pin(p[0], p[1], p[2], -w / 2 + 2.54 * (i + 1), bot - 2.54, 90)

    def prop(k, v, y, hide=False):
        eff = ["effects", ["font", ["size", "1.27", "1.27"]]]
        if hide:
            eff.append(["hide", "yes"])
        return ["property", Q(k), Q(v), ["at", "0", f"{y:g}", "0"], eff]

    tree = ["symbol", Q(lib_id), ["pin_names", ["offset", "1.016"]], ["exclude_from_sim", "no"],
            ["in_bom", "yes"], ["on_board", "yes"],
            prop("Reference", ref, top + 1.27), prop("Value", value or name, bot - 1.27),
            prop("Footprint", footprint, 0, True), prop("Datasheet", datasheet, 0, True),
            prop("Description", description, 0, True), body, pinnode]
    pins, units, box, body = _pins_and_box(tree)
    return Symbol(lib_id, tree, pins, units, box, body)


# ---------------------------------------------------------------- the schematic

@dataclass
class Part:
    ref: str
    sym: Symbol
    value: str
    at: tuple
    unit: int
    nets: dict                      # pin number -> net name, or None for not connected
    footprint: str = ""
    fields: dict = field(default_factory=dict)
    dnp: bool = False


class Schematic:
    def __init__(self, project, title, paper="A2", date="", rev="", comments=()):
        self.project, self.title, self.paper, self.date, self.rev = project, title, paper, date, rev
        self.comments = list(comments)
        self.root = str(_uuid.uuid5(_uuid.NAMESPACE_URL, "kicad_gen/" + project))   # stable: the board links by it
        self.parts, self.texts, self.drawn = [], [], {}
        self.nets = {}              # net -> set of (ref, pin)

    def symbol(self, lib_id):
        if lib_id in self.drawn:
            return self.drawn[lib_id]
        return library_symbol(lib_id)

    def draw(self, lib_id, *args, **kw):
        """Register a drawn symbol (see drawn_symbol) under lib_id."""
        self.drawn[lib_id] = drawn_symbol(lib_id, *args, **kw)
        return self.drawn[lib_id]

    def add(self, ref, lib_id, value, at, nets, footprint=None, unit=1, dnp=False, **fields):
        """Place one unit of a part. nets maps pin numbers to net names (None: not connected); every pin of the
        unit must appear, except hidden pins stacked on a listed one."""
        sym = self.symbol(lib_id)
        pins = sym.unit_pins(unit)
        nums = {p.number for p in pins}
        unknown = set(nets) - nums
        assert not unknown, f"{ref}: no such pins {sorted(unknown)} on {lib_id}"
        nets = dict(nets)
        at_xy = {(q.x, q.y): nets[q.number] for q in pins if q.number in nets}
        for q in pins:              # hidden pins: no-connect ones need nothing, stacked ones share the visible pin's net
            if q.number not in nets and q.hidden:
                if q.etype == "no_connect":
                    nets[q.number] = None
                elif (q.x, q.y) in at_xy:
                    nets[q.number] = at_xy[(q.x, q.y)]
        missing = [p.number for p in pins if p.number not in nets]
        assert not missing, f"{ref} ({lib_id}): pins without a net or NC: {missing}"
        if footprint is None:
            footprint = next((str(p[2]) for p in find(sym.tree, "property") if p[1] == "Footprint"), "")
        part = Part(ref, sym, value, (snap(at[0]), snap(at[1])), unit, dict(nets), footprint, fields, dnp)
        self.parts.append(part)
        for num, net in nets.items():
            if net is not None:
                self.nets.setdefault(net, set()).add((ref, num))
        return part

    def text(self, s, at, size=1.9, width=None):
        """A note; wrapped to about `width` mm (default: 70 characters' worth of the font size)."""
        import textwrap
        chars = int((width or 70 * size * 0.84) / (size * 0.84))
        s = "\n".join(textwrap.wrap(s, chars)) if len(s) > chars else s
        self.texts.append((s, (snap(at[0]), snap(at[1])), size))

    # -------------------------------------------------------- writing

    def _prop(self, k, v, at, hide=False, angle=0, justify=None):
        eff = ["effects", ["font", ["size", "1.27", "1.27"]]]
        if justify:
            eff.append(["justify"] + justify)
        if hide:
            eff.append(["hide", "yes"])
        return ["property", Q(k), Q(v), ["at", f"{at[0]:g}", f"{at[1]:g}", str(angle)], eff]

    @staticmethod
    def bought(p):
        """In the bill of materials: a fitted part, not a feature of the board (a mounting hole, a test point, a
        solder jumper)."""
        fp = p.footprint or ""
        return not p.dnp and not fp.startswith(("MountingHole:", "TestPoint:")) and ":SolderJumper" not in fp

    def symbol_uuid(self, ref, unit=1):
        """The symbol's UUID, the same on every run, so the board's footprints stay linked to their symbols."""
        return str(_uuid.uuid5(_uuid.UUID(self.root), f"{ref}/{unit}"))

    def write(self, path):
        items = []
        libs = {}
        for p in self.parts:
            libs.setdefault(p.sym.lib_id, p.sym.tree)
        wires, labels, ncs = [], [], []
        for p in self.parts:
            X, Y = p.at
            seen = {}
            for pin in p.sym.unit_pins(p.unit):
                cx, cy = round(X + pin.x, 4), round(Y - pin.y, 4)
                net = p.nets[pin.number]
                key = (cx, cy)
                if key in seen:
                    assert seen[key] == net, f"{p.ref}: stacked pins at {key} on different nets"
                    continue
                seen[key] = net
                if net is None and pin.hidden and pin.etype == "no_connect":
                    continue
                if net is None:
                    ncs.append(["no_connect", ["at", f"{cx:g}", f"{cy:g}"], ["uuid", Q(uid())]])
                    continue
                dx, dy, la, just = {0: (-1, 0, 180, ["right", "bottom"]), 180: (1, 0, 0, ["left", "bottom"]),
                                    90: (0, 1, 270, ["right", "bottom"]), 270: (0, -1, 90, ["left", "bottom"])}[pin.angle]
                ex, ey = round(cx + dx * STUB, 4), round(cy + dy * STUB, 4)
                wires.append(["wire", ["pts", ["xy", f"{cx:g}", f"{cy:g}"], ["xy", f"{ex:g}", f"{ey:g}"]],
                              ["stroke", ["width", "0"], ["type", "default"]], ["uuid", Q(uid())]])
                labels.append(["label", Q(net), ["at", f"{ex:g}", f"{ey:g}", str(la)],
                               ["effects", ["font", ["size", "1.27", "1.27"]], ["justify"] + just],
                               ["uuid", Q(uid())]])
        self._check_geometry(wires, labels, ncs)
        syms = []
        for p in self.parts:
            X, Y = p.at
            x0, y0, x1, y1 = p.sym.box
            ups = [q for q in p.sym.unit_pins(p.unit)]
            bx0, by0, bx1, by1 = p.sym.body
            just = ["left"]
            if ups and all(q.angle in (90, 270) for q in ups):     # pins only above and below: name and value right
                rx = round(X + max(x1, bx1) + 1.27, 4)
                ra, va = (rx, round(Y - y1 + 2.54, 4)), (rx, round(Y - y1 + 5.08, 4))
            elif ups and all(q.angle in (0, 180) for q in ups) and len(ups) <= 2:    # two pins side by side
                ra, va, just = (X, round(Y - by1 - 1.27, 4)), (X, round(Y - by0 + 2.54, 4)), None
            else:            # pins on several sides: name above the body's right corner, value below it
                rx = round(X + bx1 + 0.635, 4)
                ra, va = (rx, round(Y - by1 - 1.27, 4)), (rx, round(Y - by0 + 2.54, 4))
            props = [self._prop("Reference", p.ref, ra, justify=just),
                     self._prop("Value", p.value, va, justify=just),
                     self._prop("Footprint", p.footprint, (X, Y), hide=True),
                     self._prop("Datasheet", p.fields.get("Datasheet", "~"), (X, Y), hide=True)]
            for k, v in p.fields.items():
                if k != "Datasheet":
                    props.append(self._prop(k, v, (X, Y), hide=True))
            node = ["symbol", ["lib_id", Q(p.sym.lib_id)], ["at", f"{X:g}", f"{Y:g}", "0"], ["unit", str(p.unit)],
                    ["exclude_from_sim", "no"], ["in_bom", "yes" if self.bought(p) else "no"], ["on_board", "yes"],
                    ["dnp", "yes" if p.dnp else "no"], ["uuid", Q(self.symbol_uuid(p.ref, p.unit))]] + props
            for pin in p.sym.unit_pins(p.unit):
                node.append(["pin", Q(pin.number), ["uuid", Q(uid())]])
            node.append(["instances", ["project", Q(self.project),
                                       ["path", Q("/" + self.root), ["reference", Q(p.ref)], ["unit", str(p.unit)]]]])
            syms.append(node)
        texts = [["text", Q(s), ["exclude_from_sim", "no"], ["at", f"{a[0]:g}", f"{a[1]:g}", "0"],
                  ["effects", ["font", ["size", f"{z:g}", f"{z:g}"]], ["justify", "left", "bottom"]],
                  ["uuid", Q(uid())]] for s, a, z in self.texts]
        tb = ["title_block", ["title", Q(self.title)], ["date", Q(self.date)], ["rev", Q(self.rev)]]
        for i, c in enumerate(self.comments[:9]):
            tb.append(["comment", str(i + 1), Q(c)])
        doc = ["kicad_sch", ["version", "20250114"], ["generator", Q("eeschema")], ["generator_version", Q("9.0")],
               ["uuid", Q(self.root)], ["paper", Q(self.paper)], tb, ["lib_symbols"] + list(libs.values())]
        doc += ncs + wires + labels + texts + syms
        doc += [["sheet_instances", ["path", Q("/"), ["page", Q("1")]]], ["embedded_fonts", "no"]]
        with open(path, "w") as f:
            f.write(dump(doc) + "\n")

    def _check_geometry(self, wires, labels, ncs):
        """Labels connect to any wire they touch and pins to any wire end or wire they touch, so two parts placed too
        close can join nets on the page. Fail with the parts' names if a point of one net lies on another net's wire,
        or on another part's pin."""
        segs = []
        for w, l in zip(wires, labels):
            (_, a, b), net = w[1], str(l[1])
            segs.append(((float(a[1]), float(a[2])), (float(b[1]), float(b[2])), net))
        pins = []
        for p in self.parts:
            X, Y = p.at
            for q in p.sym.unit_pins(p.unit):
                pins.append(((round(X + q.x, 4), round(Y - q.y, 4)), p.nets.get(q.number), p.ref, q.number))

        def on(pt, s):
            (x0, y0), (x1, y1), _ = s
            x, y = pt
            if min(x0, x1) - 1e-6 <= x <= max(x0, x1) + 1e-6 and min(y0, y1) - 1e-6 <= y <= max(y0, y1) + 1e-6:
                return abs((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) < 1e-6
            return False

        bad = []
        for pt, net, ref, num in pins:
            for s in segs:
                if on(pt, s) and s[2] != net:
                    bad.append(f"{ref} pin {num} ({net}) touches a wire of {s[2]} at {pt}")
        for i, s in enumerate(segs):
            for j, u in enumerate(segs):
                if i != j and s[2] != u[2] and (on(u[0], s) or on(u[1], s)):
                    bad.append(f"wires of {s[2]} and {u[2]} touch at {u[0] if on(u[0], s) else u[1]}")
        seen = {}
        for pt, net, ref, num in pins:
            if pt in seen and seen[pt][0] != net:
                bad.append(f"{ref} pin {num} ({net}) sits on {seen[pt][1]} ({seen[pt][0]}) at {pt}")
            seen.setdefault(pt, (net, f"{ref} pin {num}"))
        assert not bad, "parts too close on the page:\n  " + "\n  ".join(sorted(set(bad))[:30])

    def write_library(self, path):
        """The drawn symbols as a project library, so KiCad's editor can find them."""
        lib = ["kicad_symbol_lib", ["version", "20241209"], ["generator", Q("servo_driver_gen")],
               ["generator_version", Q("1")]]
        for s in self.drawn.values():
            t = [s.tree[0], Q(s.lib_id.split(":", 1)[1])] + s.tree[2:]
            lib.append(t)
        with open(path, "w") as f:
            f.write(dump(lib) + "\n")


# ---------------------------------------------------------------- checks with KiCad

def erc(sch_path, out_json):
    subprocess.run([KICAD_CLI, "sch", "erc", "--format", "json", "--severity-all", "-o", out_json, sch_path],
                   check=True, capture_output=True)
    rep = json.load(open(out_json))
    viol = [v for s in rep.get("sheets", []) for v in s.get("violations", [])]
    return viol


def export_netlist(sch_path, out):
    subprocess.run([KICAD_CLI, "sch", "export", "netlist", "--format", "kicadsexpr", "-o", out, sch_path],
                   check=True, capture_output=True)
    tree = parse(open(out).read())[0]
    nets = {}
    for n in find(first(tree, "nets"), "net"):
        name = str(first(n, "name")[1]).lstrip("/")
        nodes = {(str(first(x, "ref")[1]), str(first(x, "pin")[1])) for x in find(n, "node")}
        nets[name] = nodes
    return nets


def check_netlist(intended, exported):
    """Every intended net is exactly one KiCad net with the same pins; returns a list of differences."""
    diffs = []
    by_pin = {pin: name for name, pins in exported.items() for pin in pins}
    for net, pins in intended.items():
        pins = {p for p in pins if not p[0].startswith("#")}     # power flags are not in KiCad's netlist
        if not pins:
            continue
        got = {by_pin.get(p) for p in pins}
        if len(got) != 1 or None in got:
            diffs.append(f"{net}: split or missing in KiCad's netlist: {sorted(got, key=str)}")
            continue
        kn = got.pop()
        extra = exported[kn] - pins
        if extra:
            diffs.append(f"{net}: KiCad's net {kn} also has {sorted(extra)}")
    return diffs


def write_project(folder, name, symbol_libs, footprint_libs, own_symbols=None, own_footprints=None):
    """A minimal KiCad project (KiCad fills in its defaults) and project-level library tables that point at KiCad's
    own libraries, so the project needs no global set-up."""
    pro = os.path.join(folder, name + ".kicad_pro")
    if not os.path.exists(pro):          # the layout writes the full project (net classes, rules): keep it
        with open(pro, "w") as f:
            json.dump({"meta": {"filename": name + ".kicad_pro", "version": 3}}, f, indent=2)
    rows = [f'  (lib (name "{n}")(type "KiCad")(uri "${{KICAD10_SYMBOL_DIR}}/{n}.kicad_sym")(options "")(descr ""))'
            for n in sorted(symbol_libs)]
    if own_symbols:
        rows.append(f'  (lib (name "{name}")(type "KiCad")(uri "${{KIPRJMOD}}/{own_symbols}")(options "")(descr ""))')
    with open(os.path.join(folder, "sym-lib-table"), "w") as f:
        f.write("(sym_lib_table\n  (version 7)\n" + "\n".join(rows) + "\n)\n")
    rows = [f'  (lib (name "{n}")(type "KiCad")(uri "${{KICAD10_FOOTPRINT_DIR}}/{n}.pretty")(options "")(descr ""))'
            for n in sorted(footprint_libs)]
    if own_footprints:
        rows.append(f'  (lib (name "{name}")(type "KiCad")(uri "${{KIPRJMOD}}/{own_footprints}")(options "")(descr ""))')
    with open(os.path.join(folder, "fp-lib-table"), "w") as f:
        f.write("(fp_lib_table\n  (version 7)\n" + "\n".join(rows) + "\n)\n")


def export_pdf(sch_path, out):
    subprocess.run([KICAD_CLI, "sch", "export", "pdf", "-o", out, sch_path], check=True, capture_output=True)
