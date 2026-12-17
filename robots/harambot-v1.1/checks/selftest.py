"""Item 9: give every checker a part with a known error; a checker is used only after it finds it.

Each test builds a small part with one deliberate defect (and, where it matters, the same part without the
defect) and asserts the checker reports exactly that. run_checks.py refuses to run a checker whose test fails.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernel import Part, Vector  # noqa: E402  (FreeCAD or OpenCascade: ../kernel.py)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import checks as C  # noqa: E402
import fasteners as fl  # noqa: E402
import geom  # noqa: E402
from robot_model import Joint_, category  # noqa: E402


class FP:
    def __init__(self, name, shape, group="G", meta=None, cat=None):
        self.name, self.shape, self.group = name, shape, group
        self.meta = meta or {}
        self.cat = cat or category(name)


class FakeRobot:
    def __init__(self, parts, joints=(), child=None, tree=None):
        self.parts = list(parts)
        self.joints = list(joints)
        self.child_of_joint = child or {}
        self._tree = tree or {}

    def printed(self):
        return [p for p in self.parts if p.cat == "printed"]

    def part(self, name):
        return next(p for p in self.parts if p.name == name)

    def subtree(self, link):
        out = [link]
        for c in self._tree.get(link, []):
            out += self.subtree(c)
        return out


def box(x1, x2, y1, y2, z1, z2):
    return Part.makeBox(x2 - x1, y2 - y1, z2 - z1, Vector(x1, y1, z1))


def statuses(rep, check):
    return [f["status"] for f in rep.of(check)]


# 1 -------------------------------------------------------------------------------------------
def test_spec():
    good = box(0, 70.6, 0, 38.2, 0, 20.5)
    bad = box(0, 75.6, 0, 38.2, 0, 20.5)  # known error: 5 mm too long
    out = []
    for shape, expect in ((good, C.INFO), (bad, C.FAIL)):
        r = FakeRobot([FP("Battery NP-F550 (7.4 V, 2600 mAh)", shape)])
        rep = C.Report()
        tbl = [("battery", lambda r=r: sorted([round(v, 2) for v in (r.parts[0].shape.BoundBox.XLength, r.parts[0].shape.BoundBox.YLength,
                                                                       r.parts[0].shape.BoundBox.ZLength)], reverse=True),
                [70.6, 38.2, 20.5], 0.3, "datasheet")]
        C.check_spec(r, rep, tbl)
        out.append(statuses(rep, "spec") == [expect])
    return all(out), "battery 5 mm too long must FAIL, the datasheet size must pass"


# 2 -------------------------------------------------------------------------------------------
def test_motion():
    # Static post at x = 30..40; an arm on a z hinge at the origin reaches x = 0..35 at y = -2..2.
    # Exact: the arm corner (35, 2) enters the post when 35 sin q + 2 cos q = 8 (q = 0.17); the arm
    # leaves it when its corner (35, -2) passes y = 18 (q = 0.58).
    post = box(30, 40, 8, 18, 0, 10)
    arm = box(0, 35, -2, 2, 2, 8)
    j = Joint_("J99", (0, 0, 0), (0, 0, 1), "A", "B")
    j.mj, j.mj_axis, j.range = "test_hinge", np.array([0, 0, 1.0]), (-1.0, 1.0)
    r = FakeRobot([FP("Post (static)", post, "A"), FP("Arm (moving)", arm, "B")], [j], {"J99": "B"}, {})
    rep = C.Report()
    C.check_motion(r, rep, steps=201, log=lambda *a: None)
    f = rep.of("motion", C.FAIL)
    ok = len(f) == 1 and 0.15 < f[0]["q"][0] < 0.22 and 0.54 < f[0]["q"][1] < 0.62 and f[0]["safe"][1] < 0.22 and f[0]["safe"][0] == -1.0
    # Same arm, shorter: never reaches the post.
    r2 = FakeRobot([FP("Post (static)", post, "A"), FP("Arm (moving)", box(0, 25, -2, 2, 2, 8), "B")], [j], {"J99": "B"}, {})
    rep2 = C.Report()
    C.check_motion(r2, rep2, steps=201, log=lambda *a: None)
    # The post on a link the clearance policy keeps apart from the arm's: reported as guarded, not failed; and only
    # that pair (an unguarded post behind it still fails).
    r3 = FakeRobot([FP("Post (static)", post, "A"), FP("Arm (moving)", arm, "B")], [j], {"J99": "B"}, {})
    r3.clearance_pairs = [("B", "A")]
    rep3 = C.Report()
    C.check_motion(r3, rep3, steps=201, log=lambda *a: None)
    guarded = [x for x in rep3.of("motion", C.INFO) if x.get("guarded")]
    ok3 = not rep3.of("motion", C.FAIL) and len(guarded) == 1
    r4 = FakeRobot([FP("Post (static)", post, "A"), FP("Post 2 (static)", box(30, 40, 8, 18, 0, 10), "C"),
                    FP("Arm (moving)", arm, "B")], [j], {"J99": "B"}, {})
    r4.clearance_pairs = [("B", "A")]
    rep4 = C.Report()
    C.check_motion(r4, rep4, steps=201, log=lambda *a: None)
    ok4 = len(rep4.of("motion", C.FAIL)) == 1
    return ok and not rep2.of("motion", C.FAIL) and ok3 and ok4, \
        f"arm must hit the post at +0.17..+0.58 rad, guarded pairs reported not failed: {[x['msg'] for x in f]}"


# 3 -------------------------------------------------------------------------------------------
def test_geometry():
    res = []
    rep = C.Report()  # thin wall
    C.check_geometry_part("thin plate", box(0, 20, 0, 20, 0, 0.5), rep)
    res.append(any("too thin" in x["msg"] for x in rep.of("geometry", C.FAIL)))
    rep = C.Report()  # small face / thin face / short edge: a 0.05 mm step between two blocks
    s = box(0, 10, 0, 10, 0, 5).fuse(box(0, 10, 0, 10.05, 5, 10)).removeSplitter()
    C.check_geometry_part("stepped block", s, rep)
    msgs = " ".join(x["msg"] for x in rep.of("geometry", C.FAIL))
    res.append("thin face" in msgs or "small face" in msgs)
    res.append("short edge" in msgs)
    rep = C.Report()  # clean block: nothing
    C.check_geometry_part("clean block", box(0, 10, 0, 10, 0, 10), rep)
    res.append(not rep.of("geometry", C.FAIL))
    rep = C.Report()  # a strap that only touches its bar along an edge: two solids after the fuse
    loose = box(-12, 12, 0, 40, 28, 31).fuse(box(12, 22, 5, 10, 0, 28)).removeSplitter()
    C.check_geometry_part("loose strap", loose, rep)
    res.append(any("separate solids" in x["msg"] for x in rep.of("geometry", C.FAIL)))
    rep = C.Report()  # ... allowed for an imported multi-solid compound
    C.check_geometry_part("bought compound", loose, rep, multi=True)
    res.append(not any("separate solids" in x["msg"] for x in rep.of("geometry", C.FAIL)))
    rep = C.Report()  # symmetry: right part 1 mm longer than the left one
    a = box(10, 30, 0, 5, 0, 5)
    C.check_symmetry([("bad pair", a, C.mirror_x(box(-31, -10, 0, 5, 0, 5))),
                      ("good pair", a, C.mirror_x(box(-30, -10, 0, 5, 0, 5)))], rep)
    st = {x["item"]: x["status"] for x in rep.of("geometry")}
    res.append(st == {"bad pair": C.FAIL, "good pair": C.INFO})
    return all(res), f"thin wall, thin/small face, short edge, loose solid, multi ok, asymmetry: {res}"


# 4 -------------------------------------------------------------------------------------------
def test_edges():
    b = box(0, 20, 0, 20, 0, 10)
    left = b.Edges[0]
    one_sharp = b.makeFillet(1.0, b.Edges[1:])
    rounded = b.makeFillet(1.0, b.Edges)
    rep = C.Report()
    bad = C.check_edges_part("one sharp edge", one_sharp, rep)
    rep2 = C.Report()
    bad2 = C.check_edges_part("all rounded", rounded, rep2)
    # the sharp edge, once approved, is accepted
    perm = [{"part": "one sharp edge", "key": C.edge_key(e), "approved": True} for e, _ in bad]
    rep3 = C.Report()
    bad3 = C.check_edges_part("one sharp edge", one_sharp, rep3, perm)
    # the crease where two fillets meet a corner also counts: expect the unfilleted edge plus its two corner creases
    ok = len(bad) >= 1 and any(abs(e.Length - left.Length) < 2.5 for e, _ in bad) and not bad2 and not bad3
    return ok, f"edges without a radius: {len(bad)} found on the part with one unrounded edge, {len(bad2)} on the rounded one"


# 5 -------------------------------------------------------------------------------------------
def test_print():
    # 3D cross of 6 x 6 bars, 30 long: in every orientation the two horizontal bars need support under
    # 2 x 30 x 6 - 6 x 6 (where they cross) - 6 x 6 (vertical bar below) = 288 mm2.
    bars = [box(-15, 15, -3, 3, -3, 3), box(-3, 3, -15, 15, -3, 3), box(-3, 3, -3, 3, -15, 15)]
    cross = bars[0].fuse(bars[1:]).removeSplitter()
    rep = C.Report()
    sup = C.check_print_part("cross", cross, rep)
    rep2 = C.Report()
    C.check_print_part("thin wall", box(0, 20, 0, 20, 0, 0.5), rep2, wall_min=0.5)
    ok = abs(sup - 288) < 2 and statuses(rep2, "print") == [C.FAIL]
    return ok, f"support under the cross: {sup:.1f} mm2 (expected 288), 0.5 mm wall must FAIL"


# 6 -------------------------------------------------------------------------------------------
def _screw_fixture(clear=2.4, pilot_off=0.0, L=8, pilot_depth=8.0, head_gap=0.0):
    tf = fl.THREAD_FORMING[2.0]
    plate = box(-6, 6, -6, 6, 6, 9).cut(Part.makeCylinder(clear / 2, 3, Vector(0, 0, 6)))
    block = box(-6, 6, -6, 6, -4, 6).cut(Part.makeCylinder(tf["pilot"] / 2, pilot_depth, Vector(pilot_off, 0, 6 - pilot_depth)))
    H = Vector(0, 0, 9 + head_gap)
    u = Vector(0, 0, -1)
    screw = fl.screw_shape(2.0, L, tf["dk"], tf["k"], H, u)
    meta = {"d": 2.0, "L": L, "dk": tf["dk"], "k": tf["k"], "u": [0, 0, -1], "head_at": [H.x, H.y, H.z]}
    return FakeRobot([FP("Clamp plate", plate), FP("Base block", block), FP("Screw test", screw, meta=meta)])


def _head_fixtures():
    """(name, screw part, obstacle shape): heads with and without something in them."""
    tf = fl.THREAD_FORMING[2.0]
    H, u = Vector(0, 0, 9), Vector(0, 0, -1)  # head sits above z = 9 (z 9 .. 10.4)
    out = []
    for name, obst in (("clear above", box(-5, 5, -5, 5, 10.45, 12)),
                       ("touching top", box(-5, 5, -5, 5, 10.4, 12)),
                       ("seated on plate", box(-6, 6, -6, 6, 6, 9)),
                       ("wall into the rim", box(1.55, 6, -6, 6, 8, 12)),
                       ("corner through the head", box(1.0, 6, 1.0, 6, 9.5, 12)),
                       ("thin plate through the head", box(-6, 6, -6, 6, 9.6, 9.8)),
                       ("head buried", box(-6, 6, -6, 6, 8.5, 12)),
                       ("wall just clear", box(1.95, 6, -6, 6, 8, 12))):
        out.append((name, fl.screw_shape(2.0, 8, tf["dk"], tf["k"], H, u), obst,
                    {"d": 2.0, "L": 8, "dk": tf["dk"], "k": tf["k"], "u": [0, 0, -1], "head_at": [0, 0, 9]}))
    return out


def test_head_collisions():
    """Head-collision rays must agree with the exact boolean (overlap > 0.01 mm3) on every fixture."""
    res, agree = {}, True
    for name, screw, obst, meta in _head_fixtures():
        tf = meta
        head = Part.makeCylinder(tf["dk"] / 2 - 0.01, tf["k"] - 0.02, Vector(0, 0, 9 + 0.01), Vector(0, 0, 1))
        exact = head.common(obst).Volume > 0.01
        fast = C.head_intrusion(C._PartRays(obst), np.array([0, 0, 9.0]), np.array([0, 0, -1.0]), tf["dk"], tf["k"]) is not None
        res[name] = (exact, fast)
        agree &= exact == fast
    known = res["corner through the head"][1] and res["head buried"][1] and not res["seated on plate"][1]
    return agree and known, str(res)


def test_fasteners():
    cases = {
        "good": (_screw_fixture(), None),
        "no clearance": (_screw_fixture(clear=2.0), "no clearance"),
        "misaligned": (_screw_fixture(pilot_off=0.5), ("misaligned", "solid")),
        "too short": (_screw_fixture(L=5), "engages"),
        "bottoms out": (_screw_fixture(pilot_depth=4.0), ("bottoms out", "solid")),
        "head not seated": (_screw_fixture(head_gap=0.6), "not seated"),
    }
    res = {}
    for name, (r, expect) in cases.items():
        rep = C.Report()
        C.check_fasteners(r, rep)
        fails = " | ".join(f["msg"] for f in rep.of("fasteners", C.FAIL))
        if expect is None:
            res[name] = not fails
        else:
            ex = expect if isinstance(expect, tuple) else (expect,)
            res[name] = any(e in fails for e in ex)
        if not res[name]:
            res[name + " msg"] = fails or "(no failure reported)"
    return all(v for k, v in res.items() if not k.endswith("msg")), str(res)


# 7 -------------------------------------------------------------------------------------------
def test_holes():
    tf = fl.THREAD_FORMING[2.0]
    plate = box(-10, 10, -6, 6, 0, 3)
    plate = plate.cut(Part.makeCylinder(1.2, 3, Vector(-5, 0, 0))).cut(Part.makeCylinder(1.2, 3, Vector(5, 0, 0)))
    H = Vector(-5, 0, 3)
    screw = fl.screw_shape(2.0, 6, tf["dk"], tf["k"], H, Vector(0, 0, -1))
    meta = {"d": 2.0, "L": 6, "dk": tf["dk"], "k": tf["k"], "u": [0, 0, -1], "head_at": [-5, 0, 3]}
    r = FakeRobot([FP("Holed plate", plate), FP("Screw a", screw, meta=meta)])
    rep = C.Report()
    C.check_holes(r, rep)  # the hole at x = +5 has no screw and no reason: known error
    f1 = rep.of("holes", C.FAIL)
    rep2 = C.Report()
    C.check_holes(r, rep2, [{"part": "Holed plate", "tool": Part.makeCylinder(1.2, 3, Vector(5, 0, 0)), "reason": "cable"}])
    # a boss on a plate leaves an inner loop on the plate's face: not a hole
    rep3 = C.Report()
    C.check_holes(FakeRobot([FP("Plate with boss", box(-10, 10, -10, 10, 0, 3).fuse(box(-3, 3, -3, 3, 3, 8)).removeSplitter())]), rep3)
    # a spherical dimple (a cap closing its loop, like a mating face) is no hole either
    rep4 = C.Report()
    C.check_holes(FakeRobot([FP("Block with dimple", box(-10, 10, -10, 10, 0, 6).cut(Part.makeSphere(4, Vector(0, 0, 8))))]), rep4)
    ok = len(f1) == 1 and "(5.0, 0.0" in f1[0]["msg"] and not rep2.of("holes", C.FAIL) and not rep3.of("holes", C.FAIL) \
        and not rep4.of("holes", C.FAIL)
    return ok, f"unexplained hole at x = +5 must be the only failure (a boss is no hole): {[x['msg'] for x in f1 + rep3.of('holes', C.FAIL)]}"


def test_clash():
    a = box(0, 10, 0, 10, 0, 10)
    r = FakeRobot([FP("Block A", a), FP("Block B", box(9, 19, 0, 10, 0, 10)), FP("Block C", box(30, 40, 0, 10, 0, 10)),
                   FP("Block D", box(40, 50, 0, 10, 0, 10))])  # A/B overlap 1 mm (known error); C/D only touch
    rep = C.Report()
    C.check_clash(r, rep)
    f = rep.of("motion", C.FAIL)
    return len(f) == 1 and f[0]["pair"] == ["Block A", "Block B"] and abs(float(f[0]["msg"].split()[3]) - 100) < 0.5, \
        f"A/B overlap 100 mm3 must be the only clash: {[x['msg'] for x in f]}"


def test_attachment():
    plate = box(-6, 6, -6, 6, 6, 9)
    block = box(-6, 6, -6, 6, -4, 6)
    loose = box(20, 30, 0, 10, 0, 10)  # known error: nothing holds it
    r = FakeRobot([FP("Clamp plate", plate), FP("Base block", block), FP("Loose cover", loose), FP("Screw x", box(0, 1, 0, 1, 0, 1))])
    rep = C.Report()
    C.check_attachment(r, rep, {"Screw x": {"Clamp plate", "Base block"}})
    f = rep.of("fasteners", C.FAIL)
    rep2 = C.Report()
    C.check_attachment(r, rep2, {"Screw x": {"Clamp plate", "Base block"}}, [("Loose cover", "Base block", "glue")])
    return len(f) == 1 and f[0]["item"] == "Loose cover" and not rep2.of("fasteners", C.FAIL), \
        f"the unheld cover must be the only loose part: {[x['item'] for x in f]}"


def test_cables():
    run = FP("Cable bus 1", box(0, 1, 0, 1, 0, 1), meta={"harness": "bus", "d": 2.6, "bend_r": 6.0, "length": 50.0})
    kink = FP("Cable bus 2 (flex)", box(0, 1, 0, 1, 2, 3), meta={"harness": "bus", "d": 2.6, "bend_r": 6.0, "flex": True,
                                                              "length": 30.0})  # known error: 6 < 4 x 2.6
    plugged = [FP("Servo 7 XL330 (a)", box(0, 1, 0, 1, 0, 1)), FP("Plug bus J7 (JST EHR-03)", box(0, 1, 0, 1, 0, 1), meta={"harness": "bus"})]
    loose = FP("Servo 8 XL330 (b)", box(0, 1, 0, 1, 0, 1))  # known error: nothing plugged in
    r = FakeRobot([run, kink] + plugged + [loose])
    r.reasons = [{"part": "Plate", "tool": None, "reason": "cable: the bus passes"}]
    rep = C.Report()
    C.check_cables(r, rep)
    f = sorted(x["item"] for x in rep.of("cables", C.FAIL))
    holes = [x for x in rep.of("cables", C.INFO) if x["item"] == "holes in Plate"]
    return f == ["Cable bus 2 (flex)", "Servo 8 XL330 (b)"] and len(holes) == 1, \
        f"the kinked flex run and the unplugged servo must be the only failures: {f}"


TESTS = {"spec": test_spec, "cables": test_cables, "clash": test_clash, "attachment": test_attachment, "head": test_head_collisions, "motion": test_motion, "geometry": test_geometry, "edges": test_edges,
         "print": test_print, "fasteners": test_fasteners, "holes": test_holes}


def run(only=None):
    out = {}
    for k, fn in TESTS.items():
        if only and k not in only:
            continue
        try:
            ok, why = fn()
        except Exception as e:
            import traceback
            ok, why = False, f"crashed: {e}\n{traceback.format_exc()}"
        out[k] = (bool(ok), why)
    return out


if __name__ == "__main__":
    for k, (ok, why) in run().items():
        print(f"{'PASS' if ok else 'FAIL'} {k:10s} {why}")
