"""Check 9 at run time: before checks.run uses a checker on a design, the checker must find a known error in a small
part made for it (and pass the same part without the error). A checker that misses its error is not run, and the
report says FAIL. The parts with known errors live here, so pytest (checks/tests) and the runner use the same ones.

    from checks import selftests
    ok, why = selftests.run_one("holes")            # (True, "...") when the checker found its known error
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ fixtures (shared with checks/tests)
def joint(plate_hole=2.2, insert_offset=0.0, insert_depth=5.0):
    """A 2.4 mm plate screwed to a block through an M2 heat-set insert hole."""
    from build123d import Box, Cylinder, Pos

    plate = Pos(0, 0, 1.2) * (Box(12, 12, 2.4) - Cylinder(plate_hole / 2, 3))
    block = Pos(0, 0, -5) * Box(12, 12, 10) - Pos(insert_offset, 0, -insert_depth / 2) * Cylinder(1.6, insert_depth)
    return {"plate": plate, "block": block}


def screw(length=6.0, **kw):
    from .fasteners import Fastener

    return Fastener("s", "iso4762", "M2-0.4", length, (0, 0, 2.4), (0, 0, -1), ["plate"], "block", "insert",
                    "ruthex M2-0.4-4", **kw)


# Mico's head-intrusion cases (robots/mico/checks/selftest.py, _head_fixtures), on screw()'s ISO 4762 M2 head: it
# bears on the plate at z = 2.4 and fills z 2.4..4.4 out to r = 1.9 mm. name -> (obstacle, does it reach into the head)
HEAD_SEAT, HEAD_TOP, HEAD_R = 2.4, 4.4, 1.9


def head_cases() -> dict:
    from build123d import Box, Pos

    def box(x0, x1, y0, y1, z0, z1):
        return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)

    s, t, r = HEAD_SEAT, HEAD_TOP, HEAD_R
    return {"clear above": (box(-5, 5, -5, 5, t + 0.05, t + 2), False),
            "touching its top": (box(-5, 5, -5, 5, t, t + 2), False),
            "a wall into its rim": (box(r - 0.35, 6, -6, 6, s - 1, t + 2), True),
            "a corner through it": (box(1.0, 6, 1.0, 6, s + 0.5, t + 2), True),
            "a thin plate through it": (box(-6, 6, -6, 6, s + 0.6, s + 0.8), True),
            "buried": (box(-6, 6, -6, 6, s - 0.5, t + 2), True),
            "a wall just clear": (box(r + 0.05, 6, -6, 6, s - 1, t + 2), False)}


def tapped_joint(depth=8.0):
    """The plate on a block with a blind 1.6 mm tap hole `depth` deep for an M2 x 8 screw (Mico's "bottoms out" case:
    a 4 mm hole stops the screw 1.6 mm short)."""
    from build123d import Box, Cylinder, Pos

    from .fasteners import Fastener

    plate = Pos(0, 0, 1.2) * (Box(12, 12, 2.4) - Cylinder(1.1, 3))
    block = Pos(0, 0, -5) * Box(12, 12, 10) - Pos(0, 0, -depth / 2) * Cylinder(0.8, depth)
    return {"plate": plate, "block": block}, Fastener("s", "iso4762", "M2-0.4", 8.0, (0, 0, 2.4), (0, 0, -1),
                                                      ["plate"], "block", "tapped")


def toy_robot(post_at=6.0, post_y=3.0):
    """An arm on a z hinge at a block's corner, and a post it swings into."""
    from build123d import Box, Pos

    from . import motion
    from .common import to_mesh

    base = Box(4, 4, 4)
    post = Pos(post_at, post_y, 0) * Box(1, 1, 6)
    arm = Pos(5, 0, 0) * Box(8, 2, 2)                     # swings about z, at the base's corner
    parts = {"base": [("body", to_mesh(base)), ("post", to_mesh(post))], "arm": [("bar", to_mesh(arm))]}
    j = motion.Joint("J", "base", "arm", (2.5, 0, 0), (0, 0, 1), (-1.5, 1.5))
    return motion.Robot("base", [j], parts), j


def blade_robot(plate=True, at=0.2727):
    """A 0.2 mm blade on a z hinge and a 0.2 mm plate standing in its way at `at` rad: they touch only over about
    0.06 rad, so 12 positions over the blade's range (-1.5..1.5, 0.27 rad apart) all miss them (`at` lies halfway
    between two of them): a thin contact."""
    import math

    from build123d import Box, Pos, Rot

    from . import motion
    from .common import to_mesh

    base = [("body", to_mesh(Box(4, 4, 4)))]
    if plate:                                            # in the base's frame, radial from the hinge at (2.5, 0, 0)
        r = 6.5
        base.append(("plate", to_mesh(Pos(2.5 + r * math.cos(at), r * math.sin(at), 0) * Rot(0, 0, math.degrees(at))
                                      * Box(3, 0.2, 6))))
    parts = {"base": base, "arm": [("blade", to_mesh(Pos(5, 0, 0) * Box(8, 0.2, 2)))]}
    j = motion.Joint("J", "base", "arm", (2.5, 0, 0), (0, 0, 1), (-1.5, 1.5))
    return motion.Robot("base", [j], parts), j


def toy_mjcf(tmp_path, mass=0.010, joint_y=20.0, foot_x=0.0, scale=1.0, pad_x=0.0):
    """A two-body CAD (a block and a link with a ball foot) and an MJCF written from it, with optional errors."""
    import trimesh
    from build123d import Box, Cylinder, Pos, Rot, Sphere

    from .common import to_mesh

    tmp_path = Path(tmp_path)
    body = to_mesh(Box(30, 20, 10))
    leg = to_mesh(Pos(0, 10, 0) * Box(6, 20, 6))
    foot = to_mesh(Pos(0, 20, 0) * Rot(0, 0, 0) * Sphere(3))
    (tmp_path / "body.stl").write_bytes(trimesh.exchange.stl.export_stl(body))
    (tmp_path / "leg.stl").write_bytes(trimesh.exchange.stl.export_stl(leg))
    xml = f"""<mujoco><compiler angle="radian" meshdir="{tmp_path}"/>
  <asset><mesh name="body" file="body.stl" scale=".001 .001 .001"/><mesh name="leg" file="leg.stl" scale="{.001 * scale} {.001 * scale} {.001 * scale}"/></asset>
  <worldbody><body name="base"><freejoint/><inertial pos="0 0 0" mass="0.05" diaginertia="2e-6 4e-6 5e-6"/>
    <geom type="mesh" mesh="body" contype="0" conaffinity="0"/>
    <body name="leg" pos="0 {joint_y / 1000} 0"><joint name="J" axis="1 0 0" range="-1 1"/>
      <inertial pos="0 0.01 0" mass="{mass}" diaginertia="1e-6 1e-7 1e-6"/>
      <geom type="mesh" mesh="leg" contype="0" conaffinity="0"/>
      <geom name="foot" type="sphere" size="0.003" pos="{foot_x / 1000} 0.02 0"/>
      <geom name="pad" type="capsule" size="0.002" fromto="{pad_x / 1000} 0.005 0 {pad_x / 1000} 0.015 0"/>
    </body></body></worldbody></mujoco>"""
    path = tmp_path / "toy.xml"
    path.write_text(xml)
    links = [dict(name="base", parent=None, joint=None, origin=(0, 0, 0), axis=(0, 0, 1), range=(0, 0), mass=0.05,
                  com=(0, 0, 0), inertia=np.diag([2e-6, 4e-6, 5e-6])),
             dict(name="leg", parent="base", joint="J", origin=(0, 20, 0), axis=(1, 0, 0), range=(-1, 1), mass=0.010,
                  com=(0, 0.01, 0), inertia=np.diag([1e-6, 1e-7, 1e-6]))]
    pad = to_mesh(Pos(0, 10, 0) * Rot(90, 0, 0) * Cylinder(2, 10) + Pos(0, 5, 0) * Sphere(2) + Pos(0, 15, 0) * Sphere(2))
    return str(path), links, {"base": body, "leg": leg}, {"foot": ("leg", foot), "pad": ("leg", pad)}


def collar(seat_d):
    from build123d import Cylinder

    return Cylinder(13, 4) - Cylinder(seat_d / 2, 5)                          # a printed seat for a 22 mm bearing


def boss(d):
    from build123d import Cylinder, Pos

    return Cylinder(d / 2, 4) + Pos(0, 0, 3) * Cylinder(12, 2)               # a printed boss in a 16 mm bore


def table(span):
    from build123d import Box, Pos

    legs = Pos(-(span + 4) / 2, 0, 5) * Box(4, 10, 10) + Pos((span + 4) / 2, 0, 5) * Box(4, 10, 10)
    return legs + Pos(0, 0, 11) * Box(span + 8, 10, 2)


def loose_strap():
    """A strap fused to a bar it touches only along an edge: two solids, which would print as two pieces."""
    from build123d import Box, Pos

    return Pos(0, 0, 1.5) * Box(24, 40, 3) + Pos(17, 0, -14) * Box(10, 5, 28)


def open_box():
    """A box with its top face missing: a shell, not a closed solid."""
    from build123d import Box, Shell, Solid

    return Solid(Shell(Box(10, 10, 10).faces()[1:]))


def windowed_plate():
    """A plate with a 6 x 4 mm window cut through it (an opening that is no round hole)."""
    from build123d import Box

    return Box(20, 12, 3) - Box(6, 4, 5), Box(6, 4, 5)


def harness(kink=True, plug=True):
    """A bus harness: a fixed run, a flex run (kinked to a 6 mm bend on a 2.6 mm cable unless kink is False), and a
    plug in one of two servos."""
    import math

    from .design import Cable

    def arc(r, n=40):
        return [(r * math.cos(a), r * math.sin(a), 0.0) for a in np.linspace(0, math.pi / 2, n)]

    out = [Cable("bus 1", "bus", "torso", 2.6, points=[(0, 0, 0), (50, 0, 0)]),
           Cable("bus 2 (flex)", "bus", "arm", 2.6, points=arc(6.0 if kink else 12.0), flex=True),
           Cable("plug bus J7", "bus", "torso", 2.6, kind="plug", plugs=("torso/servo 7",))]
    if plug:
        out.append(Cable("plug bus J8", "bus", "arm", 2.6, kind="plug", plugs=("arm/servo 8",)))
    return out


def cable_plate(opening="hole"):
    """A 30 x 30 x 2 mm plate (z -1..1) a cable passes through at the origin: a 3.6 mm hole ("hole"), the same hole
    opened to the plate's edge ("slit"), joined by a channel to a 12 mm opening beside it ("channel"), or a 12 mm
    hole ("wide")."""
    from build123d import Box, Cylinder, Pos

    plate = Box(30, 30, 2)
    if opening == "wide":
        return plate - Cylinder(6.0, 4)
    plate = plate - Cylinder(1.8, 4)
    if opening == "slit":
        plate = plate - Pos(8, 0, 0) * Box(16, 3.6, 4)
    if opening == "channel":
        plate = plate - Pos(-3, 0, 0) * Box(6, 3.6, 4) - Pos(-11, 0, 0) * Cylinder(6.0, 4)
    return plate


def plugged_run(**kw):
    """A cable straight through the origin along z, with an 8 x 4.6 mm plug (a servo bus plug's face) on its end."""
    from .design import Cable

    return [Cable("bus through", "bus", "torso", 2.4, points=[(0, 0, -10), (0, 0, 10)]),
            Cable("plug bus", "bus", "torso", 2.4, kind="plug", plugs=("torso/servo 7",), passes=(8.0, 4.6), **kw)]


# ------------------------------------------------------------------ the known errors, per checker
def _spec():
    from build123d import Box

    from . import spec

    items = [spec.SpecItem("case", "box", (23, 12, 27.5), 0.1, "datasheet")]
    found = bool(spec.check_dimensions({"case": Box(23, 12, 28)}, items).failures)
    clean = spec.check_dimensions({"case": Box(23, 12, 27.5)}, items).passed
    return found and clean, "a 28 mm case where the datasheet says 27.5 mm must fail; 27.5 mm must pass"


def _spec_mjcf():
    from . import spec

    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for error, expect in (({}, None), ({"mass": 0.012}, "mass"), ({"joint_y": 21.0}, "from where")):
            path, links, meshes, feet = toy_mjcf(tmp, **error)
            res = spec.check_mjcf(path, links, meshes, feet, poses=[{"J": 0.4}])
            out.append(res.passed if expect is None else any(expect in f.message for f in res.failures))
    return all(out), f"MJCF 2 g heavier and a joint 1 mm off must be found, the replica must pass: {out}"


def _motion():
    from . import motion

    robot, _ = toy_robot()
    res = motion.check(robot, {"J": 0.0}, steps=120)
    found = bool(res.failures) and res.summary["J"]["clear"][1] < 1.0
    robot.joints["J"].range = (-0.2, 0.2)
    clean = motion.check(robot, {"J": 0.0}, steps=60).passed
    blade = motion.check(blade_robot()[0], {"J": 0.0}, steps=12)       # touches between two positions, at neither
    thin = blade.summary["J"]["touching_positions"] == 0 and blade.summary["J"]["thin_contacts"] >= 1 \
        and bool(blade.failures)
    clear = motion.check(blade_robot(plate=False)[0], {"J": 0.0}, steps=12).passed
    return found and clean and thin and clear, ("the arm must hit the post inside its range, and clear it in a narrower "
                                                "one; a blade must be found touching a plate between two positions: "
                                                f"{found, clean, thin, clear}")


def _interference():
    from build123d import Box, Pos

    from . import motion
    from .common import to_mesh

    a, b, c = Box(10, 10, 10), Pos(9, 0, 0) * Box(10, 10, 10), Pos(10, 0, 0) * Box(10, 10, 10)
    res = motion.interference({"L": [("a", to_mesh(a), a), ("b", to_mesh(b), b)]})
    found = bool(res.failures) and abs(res.failures[0].value - 100) < 1
    clean = motion.interference({"L": [("a", to_mesh(a), a), ("c", to_mesh(c), c)]}).passed
    return found and clean, "two blocks sharing 100 mm3 must be found; two that only touch must pass"


def _centre_of_mass():
    from . import motion

    feet = {k: ("base", p) for k, p in {"a": (50, 50, 0), "b": (-50, 50, 0), "c": (-50, -50, 0), "d": (50, -50, 0)}.items()}
    T = {"base": np.eye(4), "load": np.eye(4)}
    clean = motion.centre_of_mass({"base": (1.0, (0, 0, 20))}, T, feet).passed
    found = bool(motion.centre_of_mass({"base": (1.0, (0, 0, 20)), "load": (1.0, (90, 0, 20))}, T, feet).failures)
    return found and clean, "a centre of mass 5 mm from the edge of the feet must fail; one in the middle must pass"


def _geometry():
    from build123d import Box, Cylinder, Pos

    from . import geometry
    from .common import to_mesh

    r = {}
    r["thin wall"] = bool(geometry.thin_walls("cup", to_mesh(Box(20, 20, 10) - Pos(0, 0, 0.5) * Box(16, 16, 10)))[0])
    r["thick wall passes"] = not geometry.thin_walls("cup", to_mesh(Box(20, 20, 10) - Pos(0, 0, 2.0) * Box(16, 16, 10)))[0]
    msgs = [f.message for f in geometry.face_and_edge_issues("step", Box(10, 10, 10) + Pos(0.05, 0, 2.5) * Box(10, 10, 5))]
    r["sliver"] = any("sliver" in m or "tiny" in m for m in msgs)
    r["short edge"] = any("short edge" in m for m in msgs)
    r["asymmetric"] = bool(geometry.symmetry("plate", Box(20, 10, 4) - Pos(3, 0, 0) * Cylinder(1.5, 10), (0, 0, 0), (1, 0, 0)))
    r["loose solid"] = any("separate solids" in f.message for f in geometry.solids_and_shells("strap", loose_strap()))
    r["multi ok"] = not geometry.solids_and_shells("strap", loose_strap(), multi=True)
    r["open shell"] = any("open shell" in f.message for f in geometry.solids_and_shells("box", open_box()))
    r["closed passes"] = not geometry.solids_and_shells("box", Box(10, 10, 10) - Cylinder(2, 20))
    a, good, bad = Pos(20, 0, 0) * Box(20, 5, 5), Pos(-20, 0, 0) * Box(20, 5, 5), Pos(-20.5, 0, 0) * Box(21, 5, 5)
    I = np.eye(4)
    for name, b, want in (("twin 1 mm long", bad, "fail"), ("twins equal", good, "info")):
        parts = {"l/arm L": a, "r/arm R": b}
        fs = geometry.twins(parts, {k: I for k in parts}, [(" L", " R")], (0, 0, 0), (1, 0, 0))
        r[name] = [f.severity for f in fs] == [want]
    return all(r.values()), f"thin wall, sliver, short edge, asymmetry, loose solid, open shell, unequal twins: {r}"


def _edges():
    from build123d import Box, fillet

    from . import edges

    cube = Box(10, 10, 10)
    found = len(edges.sharp_edges(cube)) == 12 and bool(edges.check({"cube": cube}).failures)
    clean = edges.sharp_edges(fillet(cube.edges(), 1.0)) == []
    # the "reference" rule: a cube's edges are flat outlines (permitted); a lens's rim, a crease between two curved
    # faces on its outside, is not, and fails; rounded, it passes
    lens = _lens()
    rounded = lens.fillet(1.0, lens.edges())
    ref = (not edges.check({"cube": cube}, rule="reference").failures
           and bool(edges.check({"lens": lens}, rule="reference").failures)
           and not edges.check({"lens": rounded}, rule="reference").failures)
    return found and clean and ref, ("a cube's 12 sharp edges must be found and the filleted cube must pass; under the "
                                     "reference rule the cube passes, a lens's sharp rim fails, the rounded lens passes")


def _lens():
    """Two spherical caps back to back (r 20, 10 mm across): one sharp edge, its rim, between two curved faces."""
    from build123d import Pos, Sphere
    return (Pos(0, 0, -17.32) * Sphere(20)) & (Pos(0, 0, 17.32) * Sphere(20))


def _printability():
    from build123d import Box, Pos

    from . import printability
    from .common import to_mesh

    mushroom = Pos(0, 0, 5) * Box(5, 5, 10) + Pos(0, 0, 11) * Box(20, 20, 2)
    sup, _ = printability.support_area(to_mesh(mushroom), printability.ORIENT["+z"])
    r = {"support": abs(sup - (20 * 20 - 5 * 5)) < 0.05 * 375,
         "thin sheet": any("thinnest wall" in f.message for f in printability.check({"s": Box(30, 30, 0.5)}).failures),
         "too big": any("does not fit" in f.message for f in printability.check({"rail": Box(300, 20, 20)}).failures),
         "long bridge": any("bridge" in f.message for f in printability.check({"t": table(40)}, {"t": "+z"}).findings)}
    return all(r.values()), f"support under a mushroom, a 0.5 mm sheet, a 300 mm rail, a 40 mm bridge: {r}"


def _fasteners():
    from build123d import Box, Pos

    from . import fasteners

    r = {"correct joint passes": fasteners.check(joint(), [screw()]).passed}
    for name, parts, sc, expect in (("hole too small", dict(plate_hole=1.8), {}, "clearance"),
                                    ("insert hole off axis", dict(insert_offset=0.6), {}, "not aligned"),
                                    ("too short", {}, dict(length=3.0), "engages"),
                                    ("no such length", {}, dict(length=7.0), "not a standard"),
                                    ("bottoms out", dict(insert_depth=4.2), dict(length=8.0), "too long")):
        res = fasteners.check(joint(**parts), [screw(**sc)])
        r[name] = any(expect in f.message for f in res.failures)
    res = fasteners.check({**joint(), "cap": Pos(0, 0, 3.4) * Box(6, 6, 2)}, [screw()])
    r["head buried"] = any("head sinks into cap" in f.message for f in res.failures)
    cases = head_cases()
    for name in ("a wall into its rim", "a wall just clear"):           # Mico's: 0.35 mm into the head, 0.05 clear
        obstacle, into = cases[name]
        res = fasteners.check({**joint(), "obstacle": obstacle}, [screw()])
        r[f"head: {name}"] = any("head sinks into obstacle" in f.message for f in res.failures) == into
    for depth, ok in ((8.0, True), (4.0, False)):                       # Mico's: bottoming out in a blind tap hole
        parts, f = tapped_joint(depth)
        res = fasteners.check(parts, [f])
        r[f"tapped {depth:g} mm deep"] = res.passed == ok and (ok or any("too long" in x.message for x in res.failures))
    from build123d import Cylinder

    from .fasteners import Fastener

    plate = Pos(0, 0, 1.5) * (Box(12, 12, 3) - Cylinder(1.2, 4))
    nut = Pos(0, 0, -0.8) * (Cylinder(2.0, 1.6) - Cylinder(0.785, 2))
    for length, ok in ((6.0, True), (4.0, False)):                      # a screw that does not pass the whole nut
        f = Fastener("s", "iso4762", "M2-0.4", length, (0, 0, 3), (0, 0, -1), ["plate"], "nut", "nut", "iso4032 M2-0.4")
        r[f"nut, {length:g} mm screw"] = fasteners.check({"plate": plate, "nut": nut}, [f]).passed == ok
    return all(r.values()), str(r)


def _holes():
    from build123d import Cylinder, Pos

    from . import holes
    from .design import Bore

    parts = joint()
    parts["plate"] = parts["plate"] - Pos(4, 4, 1.2) * Cylinder(1.0, 3)        # a second, unused hole
    r = {"unused hole": [f.part for f in holes.check(parts, [screw()]).failures] == ["plate"],
         "reason explains it": holes.check(parts, [screw()], {"plate": [((4, 4, 0), "cable tie")]}).passed,
         "bore tool explains it": holes.check(parts, [screw()], bores=[Bore("plate", Pos(4, 4, 1.2) * Cylinder(1.0, 3),
                                                                            "cable tie")]).passed}
    plate, tool = windowed_plate()
    r["opening"] = len(holes.check({"p": plate}, [], printed={"p"}).failures) == 1
    r["opening's tool explains it"] = holes.check({"p": plate}, [], printed={"p"}, bores=[Bore("p", tool, "camera")]).passed
    from build123d import Box, Sphere
    r["boss is no opening"] = holes.check({"p": Box(20, 20, 3) + Pos(0, 0, 3) * Box(6, 6, 5)}, [], printed={"p"}).passed
    r["dimple is no opening"] = holes.check({"p": Box(20, 20, 6) - Pos(0, 0, 4) * Sphere(4)}, [], printed={"p"}).passed
    band = Box(40, 30, 8) - Box(34, 24, 10)                                  # a ring part: its inside is its outline
    r["ring's inside is its outline"] = holes.check({"p": band}, [], printed={"p"}).passed
    r["window in a ring's wall still counts"] = len(holes.check({"p": band - Pos(18.5, 0, 0) * Box(5, 6, 4)}, [],
                                                               printed={"p"}).failures) == 1
    return all(r.values()), str(r)


def _fits():
    from . import fits

    r = []
    for part, kw, ok in ((collar(22.10), dict(feature="hole", mate=22.0, kind="press"), True),
                         (collar(22.30), dict(feature="hole", mate=22.0, kind="press"), False),
                         (boss(16.00), dict(feature="pin", mate=16.0, kind="slip"), False)):
        r.append(fits.check({"p": part}, [fits.Fit("brg", "p", point=(0, 0, 0), axis=(0, 0, 1), **kw)]).passed == ok)
    return all(r), f"a loose bearing seat and a line-on-line slip pin must fail, a press seat pass: {r}"


def _sources():
    from . import sources

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "vendor").mkdir()
        (root / "vendor" / "servo.step").write_text("ISO-10303-21;")
        reg = {"servo": {"kind": "maker-step", "url": "https://maker", "file": "vendor/servo.step"},
               "charger": {"kind": "placeholder", "note": "size guessed"}}
        res = sources.check({"a/servo": "servo", "a/charger": "charger", "a/pad": "pad"}, reg, root)
        found = {f.part for f in res.failures} == {"a/charger", "a/pad"}
        clean = sources.check({"a/servo": "servo"}, reg, root).passed
    return found and clean, "a placeholder and an unrecorded part must fail, a maker's STEP in the repository pass"


def _pictures():
    from build123d import Box

    from . import pictures
    from .common import to_mesh

    ok = len(pictures.section_loops(to_mesh(Box(20, 20, 20) - Box(8, 8, 8)), 2)) == 2 and \
        len(pictures.section_loops(to_mesh(Box(20, 20, 20)), 2)) == 1
    return ok, "a section must show the sealed cavity inside a hollow block"


def _attachment():
    from . import attachment

    parts = {"L/plate": 400.0, "L/block": 1000.0, "L/cover": 300.0, "L/screw": 1.0}
    joins = {"L/screw": {"L/plate", "L/block", "L/screw"}}
    res = attachment.check(parts, joins, [], skip={"L/screw"})
    found = [f.part for f in res.failures] == ["L/cover"]
    clean = attachment.check(parts, joins, [("L/cover", "L/block", "glue")], skip={"L/screw"}).passed
    return found and clean, "a cover nothing holds must be the only loose part; glued, it must pass"


def _cables():
    from . import cables

    sockets = {"torso/servo 7": "TTL bus", "arm/servo 8": "TTL bus"}
    res = cables.check(harness(kink=True, plug=False), sockets)
    found = sorted(f.part for f in res.failures) == ["arm/servo 8", "bus 2 (flex)"]
    clean = cables.check(harness(kink=False, plug=True), sockets).passed
    none = [f.severity for f in cables.check(None).findings] == ["warn"]
    from .common import to_mesh

    mesh = {k: {"torso/plate": to_mesh(cable_plate(k), 0.05, 0.2)} for k in ("hole", "slit", "wide")}
    shut = cables.check(plugged_run(), {}, meshes=mesh["hole"])
    blocked = [f.part for f in shut.failures] == ["torso/plate"]
    through = cables.check(plugged_run(), {}, meshes=mesh["slit"]).passed and \
        cables.check(plugged_run(), {}, meshes=mesh["wide"]).passed
    noted = cables.check(plugged_run(), {}, meshes=mesh["hole"], entries={"torso/plate": "threaded first"}).passed
    return found and clean and none and blocked and through and noted, (
        "a flex run bent to 6 mm on a 2.6 mm cable and an unplugged servo must be the only failures; no cable model "
        "must warn; a plugged cable through a 3.6 mm hole must fail, through the same hole opened to the edge or a 12 mm "
        f"hole pass, and with an assembly note pass: {found, clean, none, blocked, through, noted}")


def print_file_cases(folder) -> dict:
    """A 20 x 10 x 5 block (a 4 mm hole through it) and its print files, written to `folder`, turned +z and on the bed:
    name -> (the STL's path, the failure it must give, or None)."""
    import trimesh
    from build123d import Box, Cylinder, Pos

    from .common import triangles
    block = Pos(10, 5, 2.5) * (Box(20, 10, 5) - Cylinder(2, 6))
    v, f, _ = triangles(block, 0.01, 0.1)
    good = trimesh.Trimesh(v, f, process=True)
    good.vertices -= good.bounds[0]
    cases = {"good": (good, None)}
    gap = good.copy()
    gap.update_faces(np.arange(len(gap.faces)) != 0)              # one triangle gone: a hole in the mesh
    cases["gap"] = (gap, "not closed")
    small = good.copy()
    small.apply_scale(0.99)                                       # a mesh that sags 1 % in, as a coarse one does
    cases["coarse"] = (small, "volume")
    lifted = good.copy()
    lifted.apply_translation((0, 0, 0.5))                         # not on the bed
    cases["lifted"] = (lifted, "stand on the bed")
    turned = good.copy()
    turned.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    turned.vertices -= turned.bounds[0]                           # turned another way than named
    cases["turned"] = (turned, "turned")
    out = {}
    for name, (m, why) in cases.items():
        path = Path(folder) / f"{name}.stl"
        m.export(path)
        out[name] = (path, why)
    return block, out


def _print_files():
    from . import printfiles

    with tempfile.TemporaryDirectory() as tmp:
        block, cases = print_file_cases(tmp)
        r = {}
        for name, (path, why) in cases.items():
            got = printfiles.check_file("t/block", block, path, "+z")
            r[name] = (not got) if why is None else any(why in f.message for f in got)
    return all(r.values()), f"a block's print file good, with a gap, 1 % small, lifted off the bed, turned: {r}"


GATES = {"spec": _spec, "spec-mjcf": _spec_mjcf, "motion": _motion, "interference": _interference,
         "centre of mass": _centre_of_mass, "geometry": _geometry, "edges": _edges, "printability": _printability,
         "fasteners": _fasteners, "holes": _holes, "fits": _fits, "part models": _sources, "pictures": _pictures,
         "attachment": _attachment, "cables": _cables, "print files": _print_files}


def run_one(name: str) -> tuple[bool, str]:
    """(found its known error, what was tested). A checker with no self-test here is not proven."""
    fn = GATES.get(name)
    if fn is None:
        return False, "no known-error test for this checker"
    try:
        ok, why = fn()
    except Exception as e:  # a checker that crashes on its test part has not found its error
        import traceback

        return False, f"crashed: {e!r}\n{traceback.format_exc()}"
    return bool(ok), why
