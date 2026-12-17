"""Each checker is given parts with a known error and must find it, and a correct part it must pass.
A checker is used on the design only after these pass (python -m pytest checks/tests)."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from build123d import Box, Compound, Cylinder, Pos, Rot, Solid, fillet

from checks import (attachment, cables, edges, fasteners, fits, geometry, holes, motion, pictures, printability,
                    selftests, sources, spec)
from checks.common import to_mesh
from checks.design import Bore, Cable
from checks.fasteners import Fastener
from checks.printer import P1S

# the parts with known errors are shared with the runner's own gate (checks/selftests.py)
_joint, _screw, _toy, _toy_mjcf = selftests.joint, selftests.screw, selftests.toy_robot, selftests.toy_mjcf
_collar, _boss, _table = selftests.collar, selftests.boss, selftests.table


# ------------------------------------------------------------------ meshes, which most checks look at
def _rim_sag(mesh, radius):
    """How far the mesh of a drum on the z axis falls inside its round side: the deepest edge of the side's facets."""
    side = mesh.faces[np.abs(mesh.face_normals[:, 2]) < 0.5]
    mid = (mesh.vertices[side] + mesh.vertices[np.roll(side, 1, axis=1)]) / 2
    return float(radius - np.hypot(mid[..., 0], mid[..., 1]).min())


def test_meshes_keep_to_a_tolerance_in_mm_whatever_was_meshed_before():
    from OCP.BRepTools import BRepTools

    from checks.common import MESH_LOG, fast_triangles

    drum = Cylinder(80, 40)                     # 160 mm across: a tolerance read as a share of that is 0.39 mm off
    fine = to_mesh(drum, 0.01, 0.4)
    coarse = to_mesh(drum, 0.1, 0.4)            # asked for after the fine one: a mesh kept on the shape came back
    assert _rim_sag(fine, 80) <= 0.01 and _rim_sag(coarse, 80) <= 0.1
    assert len(coarse.faces) < len(fine.faces) / 2 and fine.is_watertight and coarse.is_watertight
    assert not BRepTools.Triangulation_s(drum.wrapped, 1.0)          # the shape itself is left unmeshed
    assert MESH_LOG["0.1/0.4"]["meshes"] >= 1 and MESH_LOG["0.1/0.4"]["faces_left_out"] == 0
    # the known error: the relative, reused mesh (build123d's tessellate(), which the designs' exports still use)
    old = trimesh.Trimesh(*fast_triangles(Cylinder(80, 40), 0.01, 0.4))
    assert _rim_sag(old, 80) > 0.3


# ------------------------------------------------------------------ 3 geometry
def test_geometry_finds_a_thin_wall():
    floor_05 = Box(20, 20, 10) - Pos(0, 0, 0.5) * Box(16, 16, 10)            # a cup with a 0.5 mm floor
    good = Box(20, 20, 10) - Pos(0, 0, 2.0) * Box(16, 16, 10)
    found, _ = geometry.thin_walls("cup", to_mesh(floor_05))
    assert found and found[0].value == pytest.approx(0.5, abs=0.1)
    assert not geometry.thin_walls("cup", to_mesh(good))[0]


def test_geometry_finds_slivers_and_short_edges():
    stepped = Box(10, 10, 10) + Pos(0.05, 0, 2.5) * Box(10, 10, 5)            # a 0.05 mm step
    msgs = [f.message for f in geometry.face_and_edge_issues("step", stepped)]
    assert any("sliver" in m or "tiny" in m for m in msgs)
    assert any("short edge" in m for m in msgs)
    assert not geometry.face_and_edge_issues("box", Box(10, 10, 10))


def test_geometry_finds_a_part_that_is_not_symmetric():
    off = Box(20, 10, 4) - Pos(3, 0, 0) * Cylinder(1.5, 10)
    centred = Box(20, 10, 4) - Cylinder(1.5, 10)
    assert geometry.symmetry("plate", off, (0, 0, 0), (1, 0, 0))
    assert not geometry.symmetry("plate", centred, (0, 0, 0), (1, 0, 0))


# ------------------------------------------------------------------ 4 edges
def test_edges_finds_sharp_edges_and_respects_the_permitted_list():
    cube = Box(10, 10, 10)
    assert len(edges.sharp_edges(cube)) == 12
    rounded = fillet(cube.edges(), 1.0)
    assert edges.sharp_edges(rounded) == []
    allowed = {"cube": [(tuple(e.center()), 0.1, "test") for e in cube.edges()]}
    assert not edges.check({"cube": cube}, allowed).failures
    assert edges.check({"cube": cube}).failures


def test_edges_reference_rule_permits_what_reference_robots_keep_sharp():
    # a plate's outline, an inside corner and a recessed edge pass; a crease between curved faces on the outside fails
    # past the allowance, and is a warning under it
    from checks.selftests import _lens
    cube = Box(10, 10, 10)
    assert not edges.check({"cube": cube}, rule="reference").failures
    step = Box(20, 20, 4) + Pos(0, 0, 4) * Box(10, 10, 4)        # an inside corner where the step meets the plate
    res = edges.check({"s": step}, rule="reference")
    assert not res.failures and res.summary["permitted_by_category"]["s"].get("inside corner") == 4
    lens = _lens()
    res = edges.check({"lens": lens}, rule="reference")
    assert res.failures and res.summary["left_mm_per_cm2"] > edges.ALLOWANCE
    assert not edges.check({"lens": lens.fillet(1.0, lens.edges())}, rule="reference").failures
    big = fillet(Box(200, 200, 40).edges(), 5.0)                 # plenty of smooth surface: the lens's rim is within
    res = edges.check({"lens": lens, "big": big}, rule="reference")   # the allowance, a warning
    assert not res.failures and any(f.part == "lens" and f.severity == "warn" for f in res.findings)
    assert edges.check({"lens": lens}).failures                  # and the strict rule still fails it


def test_edges_permits_hole_rims_but_not_boss_rims():
    plate = Box(20, 20, 5) - Cylinder(3, 10)                     # a through hole: its two rims are permitted
    res = edges.check({"p": plate}, print_up={"p": "+x"})
    assert res.summary["permitted_by_category"]["p"].get("hole rim") == 2
    assert res.failures and res.summary["sharp_edges"]["p"] == 12 - 4     # the box's 12, less the bed face's 4
    boss = Box(20, 20, 5) + Pos(0, 0, 4) * Cylinder(3, 3)        # a boss: its rims are outside edges, not permitted
    res = edges.check({"b": boss}, print_up={"b": "+x"})
    assert "hole rim" not in res.summary["permitted_by_category"]["b"]
    assert res.summary["sharp_edges"]["b"] == 12 - 4 + 2         # the boss's top rim and its foot


def test_edges_permits_faces_seated_on_bought_parts_and_the_bed_face():
    plate = Pos(0, 0, 1.5) * Box(20, 20, 3)                      # z 0 .. 3
    servo = to_mesh(Pos(0, 0, 3 + 5) * Box(20, 20, 10))          # a bought box of the same footprint on its top face
    res = edges.check({"p": plate}, bought={"p": [servo]}, print_up={"p": "+z"})
    cats = res.summary["permitted_by_category"]["p"]
    assert cats.get("seat") == 4 and cats.get("bed") == 4        # top face's outline seats; bottom face's is the bed
    assert res.summary["sharp_edges"]["p"] == 4                   # the four vertical edges still need a radius
    small = to_mesh(Pos(0, 0, 3 + 5) * Box(12, 12, 10))          # a smaller part: the plate's outline is 4 mm beyond it
    res = edges.check({"p": plate}, bought={"p": [small]}, print_up={"p": "+z"})
    assert "seat" not in res.summary["permitted_by_category"]["p"] and res.summary["sharp_edges"]["p"] == 8
    far = to_mesh(Pos(0, 0, 3 + 0.6 + 5) * Box(20, 20, 10))      # 0.6 mm away: not seated
    res = edges.check({"p": plate}, bought={"p": [far]}, print_up={"p": "+z"})
    assert "seat" not in res.summary["permitted_by_category"]["p"]
    rounded = fillet(plate.edges(), 1.0)
    assert not edges.check({"r": rounded}).failures


# ------------------------------------------------------------------ 5 printability
def test_printability_measures_support_and_thin_walls():
    mushroom = Pos(0, 0, 5) * Box(5, 5, 10) + Pos(0, 0, 11) * Box(20, 20, 2)
    sup, _ = printability.support_area(to_mesh(mushroom), printability.ORIENT["+z"])
    assert sup == pytest.approx(20 * 20 - 5 * 5, rel=0.05)
    res = printability.check({"m": mushroom}, {"m": "+z"})
    assert any(f.severity == "warn" and "support" in f.message for f in res.findings)
    sheet = Box(30, 30, 0.5)
    assert any("thinnest wall" in f.message for f in printability.check({"s": sheet}).failures)


# ------------------------------------------------------------------ 6 fasteners
def test_fasteners_pass_a_correct_joint():
    res = fasteners.check(_joint(), [_screw()])
    assert res.passed, [str(f) for f in res.findings]


@pytest.mark.parametrize("parts, screw, expect", [
    (dict(plate_hole=1.8), {}, "clearance"),                      # hole too small for the shank
    (dict(insert_offset=0.6), {}, "not aligned"),                 # insert hole off the axis
    ({}, dict(length=3.0), "engages"),                            # too short to bite the insert
    ({}, dict(length=7.0), "not a standard"),                     # no such length
    (dict(insert_depth=3.0), dict(length=8.0), "deep"),           # insert hole shallower than the insert
])
def test_fasteners_find_known_errors(parts, screw, expect):
    res = fasteners.check(_joint(**parts), [_screw(**screw)])
    assert any(expect in f.message for f in res.failures), [str(f) for f in res.findings]


def test_fasteners_find_a_screw_that_bottoms_out():
    res = fasteners.check(_joint(insert_depth=4.2), [_screw(length=8.0)])
    assert any("too long" in f.message for f in res.failures), [str(f) for f in res.findings]


def test_fasteners_find_a_head_buried_in_another_part():
    parts = {**_joint(), "cap": Pos(0, 0, 3.4) * Box(6, 6, 2)}          # sits right where the head goes
    res = fasteners.check(parts, [_screw()])
    assert any("head sinks into cap" in f.message for f in res.failures), [str(f) for f in res.findings]


@pytest.mark.parametrize("name", list(selftests.head_cases()))
def test_fasteners_find_whatever_reaches_into_a_screw_head(name):
    """Mico's head-intrusion cases (its checks/selftest.py): a part reaching into the head, from any side, by 0.2 mm or
    more, fails; one touching it or clear of it does not. The checker intersects the head's exact cylinder (Mico's rays
    were checked against the same boolean)."""
    obstacle, into = selftests.head_cases()[name]
    res = fasteners.check({**_joint(), "obstacle": obstacle}, [_screw()])
    assert any("head sinks into obstacle" in f.message for f in res.failures) == into, [str(f) for f in res.findings]


def test_fasteners_find_a_screw_bottoming_out_in_a_blind_tapped_hole():
    """Mico's "bottoms out": an M2 x 8 screw in a 4 mm deep tap hole hits the bottom 1.6 mm short of its length."""
    parts, f = selftests.tapped_joint(8.0)
    assert fasteners.check(parts, [f]).passed
    parts, f = selftests.tapped_joint(4.0)
    res = fasteners.check(parts, [f])
    hit = [x for x in res.failures if "too long" in x.message]
    assert hit and "1.60 mm past the end of the hole in block" in hit[0].message, [str(x) for x in res.findings]
    assert hit[0].point == pytest.approx((0, 0, 2.4 - 8.0))                       # at the tip


def test_fasteners_look_inside_a_part_made_of_several_solids():
    # a bought part modelled as several solids (as makers' STEP files are): the shank runs through the second one
    board = Compound(children=[Pos(20, 0, -3) * Box(4, 4, 4), Pos(0, 0, -6) * Box(4, 4, 1)])
    parts = {**_joint(insert_depth=8.0), "board": board}
    res = fasteners.check(parts, [_screw(length=10.0)])
    assert any("shank cuts into board" in f.message for f in res.failures), [str(f) for f in res.findings]


# ------------------------------------------------------------------ 7 holes
def test_holes_need_a_fastener_or_a_reason():
    parts = _joint()
    parts["plate"] = parts["plate"] - Pos(4, 4, 1.2) * Cylinder(1.0, 3)        # a second, unused hole
    res = holes.check(parts, [_screw()])
    assert [f.part for f in res.failures] == ["plate"]
    res = holes.check(parts, [_screw()], {"plate": [((4, 4, 0), "cable tie")]})
    assert res.passed


# ------------------------------------------------------------------ 2 motion
def test_motion_finds_parts_that_collide_inside_the_range():
    robot, _ = _toy()
    res = motion.check(robot, {"J": 0.0}, steps=120)
    assert res.failures and res.summary["J"]["clear"][1] < 1.0
    robot.joints["J"].range = (-0.2, 0.2)
    assert motion.check(robot, {"J": 0.0}, steps=60).passed


def test_motion_finds_a_thin_contact_between_two_positions():
    """A 0.2 mm blade swept through a 0.2 mm plate touches it over about 0.06 rad, between two of 12 positions (0.27 rad
    apart): every position is clear, so sampling them alone passes. Conservative advancement proves each gap clear or
    finds the contact in it."""
    robot, _ = selftests.blade_robot()
    res = motion.check(robot, {"J": 0.0}, steps=12)
    row = res.summary["J"]
    assert row["touching_positions"] == 0 and row["thin_contacts"] == 1, row
    assert [f.part for f in res.failures] == ["J"] and "thin contacts between positions" in res.failures[0].message
    assert row["clear"][1] < 0.27                                     # the clear range stops before the plate
    f = res.failures[0]
    assert f.link == "arm" and f.point is not None and 5.0 <= f.point[0] <= 8.0   # on the blade, where the plate is
    assert motion.check(selftests.blade_robot(plate=False)[0], {"J": 0.0}, steps=12).passed
    # densely sampled, the same contact shows at positions too: the same answer as sampling every position
    dense = motion.check(robot, {"J": 0.0}, steps=240)
    assert dense.summary["J"]["touching_positions"] > 0 and dense.summary["J"]["thin_contacts"] == 0


def test_motion_tests_exactly_the_positions_sampling_tests():
    """Positions the advancement skips are proven clear, so the touching positions are those testing every position
    finds (here the toy arm against its post, every position tested apart for the comparison)."""
    robot, j = _toy()
    qs = np.linspace(*j.range, 60)
    res = motion.check(robot, {"J": 0.0}, steps=60)
    touching = [q for q in qs if robot.contacts({"J": float(q)}, robot.subtree("arm"))]
    assert res.summary["J"]["touching_positions"] == len(touching) > 0


def test_motion_remembers_each_pair_and_sweeps_again_only_what_changed():
    memo = {}

    def robot(post_y=3.0):
        r, _ = _toy(post_y=post_y)
        r.memo = (memo.get, memo.__setitem__)             # checks.run keeps these in its result cache
        return r

    first = motion.check(robot(), {"J": 0.0}, steps=120)
    assert memo and first.summary["J"]["pairs_remembered"] == 0
    again = motion.check(robot(), {"J": 0.0}, steps=120)
    assert again.summary["J"]["pairs_remembered"] == again.summary["J"]["pairs"] > 0
    assert [str(f) for f in again.findings] == [str(f) for f in first.findings]
    moved = motion.check(robot(post_y=3.5), {"J": 0.0}, steps=120)             # the post moved: its pair is swept again
    assert moved.summary["J"]["pairs_remembered"] == moved.summary["J"]["pairs"] - 1
    fresh, _ = _toy(post_y=3.5)
    assert [str(f) for f in moved.findings] == [str(f) for f in motion.check(fresh, {"J": 0.0}, steps=120).findings]


def test_motion_reports_contact_at_the_standing_pose():
    robot, _ = _toy(post_y=0.0)
    res = motion.check(robot, {"J": 0.0}, steps=10)
    assert any("standing pose" in f.message for f in res.failures)


# ------------------------------------------------------------------ 1 spec
def test_spec_finds_a_part_of_the_wrong_size():
    case = Box(23, 12, 28)
    items = [spec.SpecItem("case", "box", (23, 12, 27.5), 0.1, "datasheet")]
    assert spec.check_dimensions({"case": case}, items).failures
    assert spec.check_dimensions({"case": Box(23, 12, 27.5)}, items).passed


@pytest.mark.parametrize("error, expect", [({}, None), ({"mass": 0.012}, "mass"), ({"joint_y": 21.0}, "from where"),
                                           ({"foot_x": 1.0}, "collision shape foot"), ({"pad_x": 0.8}, "collision shape pad"),
                                           ({"scale": 1.03}, "mesh")])
def test_spec_compares_the_mjcf_with_the_cad(tmp_path, error, expect):
    path, links, meshes, feet = _toy_mjcf(tmp_path, **error)
    res = spec.check_mjcf(path, links, meshes, feet, poses=[{"J": 0.4}])
    if expect is None:
        assert res.passed, [str(f) for f in res.findings]
    else:
        assert any(expect in f.message for f in res.failures), [str(f) for f in res.findings]


# ------------------------------------------------------------------ 8 pictures
def test_a_section_shows_an_internal_void(tmp_path):
    hollow = Box(20, 20, 20) - Box(8, 8, 8)                 # sealed cavity: invisible from outside
    solid = Box(20, 20, 20)
    assert len(pictures.section_loops(to_mesh(hollow), 2)) == 2
    assert len(pictures.section_loops(to_mesh(solid), 2)) == 1
    loops = pictures.part_sheet("hollow", to_mesh(hollow), (0.8, 0.4, 0.3, 1), tmp_path / "hollow.png")
    assert (tmp_path / "hollow.png").stat().st_size > 10_000 and max(loops.values()) == 2


def test_interference_finds_overlapping_parts_but_not_touching_ones():
    a, b, c = Box(10, 10, 10), Pos(9, 0, 0) * Box(10, 10, 10), Pos(10, 0, 0) * Box(10, 10, 10)
    parts = {"L": [("a", to_mesh(a), a), ("b", to_mesh(b), b)]}
    res = motion.interference(parts)
    assert res.failures and res.failures[0].value == pytest.approx(100, rel=0.01)
    assert motion.interference({"L": [("a", to_mesh(a), a), ("c", to_mesh(c), c)]}).passed
    assert motion.interference(parts, allowed={("a", "b")}).passed


def test_interference_counts_an_empty_intersection_of_solids_as_no_overlap():
    # two single Solids that only touch: build123d's intersection is None, not an empty shape
    a, c = Solid.make_box(10, 10, 10), Pos(10, 0, 0) * Solid.make_box(10, 10, 10)
    assert a & c is None
    assert motion.interference({"L": [("a", to_mesh(a), a), ("c", to_mesh(c), c)]}).passed


def test_centre_of_mass_finds_weight_too_close_to_the_edge_of_the_feet():
    feet = {k: ("base", p) for k, p in {"a": (50, 50, 0), "b": (-50, 50, 0), "c": (-50, -50, 0), "d": (50, -50, 0)}.items()}
    T = {"base": np.eye(4), "load": np.eye(4)}
    centred = motion.centre_of_mass({"base": (1.0, (0, 0, 20))}, T, feet)
    assert centred.passed and centred.summary["support"]["standing"]["margin_share"] == pytest.approx(1.0)
    leaning = motion.centre_of_mass({"base": (1.0, (0, 0, 20)), "load": (1.0, (90, 0, 20))}, T, feet)
    assert leaning.failures                                   # centre of mass 45 mm forward: 5 mm from the edge
    tripod = motion.centre_of_mass({"base": (1.0, (0, 0, 20))}, T, feet, [["a", "b", "c"]])
    assert any("walking" in f.part for f in tripod.failures)  # on three feet the centre lies on the triangle's edge


# ------------------------------------------------------------------ 10 part models
def test_part_models_find_placeholders_missing_files_and_unrecorded_parts(tmp_path):
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "servo.step").write_text("ISO-10303-21;")
    parts = {"a/servo_0": "servo", "a/servo_1": "servo", "a/board": "sbc", "a/charger": "charger",
             "a/cam": "camera", "a/imu": "imu", "a/screw": "screw M2 x 5", "a/pad": "pad"}
    reg = {"servo": {"kind": "maker-step", "url": "https://maker", "file": "vendor/servo.step"},
           "sbc": {"kind": "maker-step", "url": "https://maker", "file": "vendor/missing.step"},     # not downloaded
           "charger": {"kind": "placeholder", "note": "size guessed"},
           "camera": {"kind": "drawing", "url": "https://drawing.pdf"},                             # no search recorded
           "imu": {"kind": "drawing", "url": "https://drawing.pdf", "searched": "maker, GrabCAD"},
           "screw M2 x 5": {"kind": "standard", "standard": "ISO 14580"}}
    r = sources.check(parts, reg, tmp_path)
    failed = {f.part for f in r.failures}
    assert failed == {"a/board", "a/charger", "a/cam", "a/pad"}                # pad: no record at all
    assert {f.part for f in r.findings if f.severity == "warn"} == {"a/imu"}
    assert sources.check({"a/servo_0": "servo"}, reg, tmp_path).passed


def test_holes_ignores_rounded_inside_corners_but_not_holes():
    from build123d import RectangleRounded, extrude

    tray = Box(30, 20, 6) - Pos(0, 0, 1) * extrude(RectangleRounded(24, 14, 3.0), 6)   # pocket with 3 mm inside corners
    assert holes.check({"tray": tray}, []).passed
    drilled = tray - Pos(8, 0, 0) * Cylinder(1.1, 20)
    r = holes.check({"tray": drilled}, [])
    assert len(r.failures) == 1 and r.failures[0].value == pytest.approx(2.2, abs=0.01)


def test_part_models_fail_a_step_file_the_cad_does_not_load(tmp_path):
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "servo.step").write_text("ISO-10303-21;")
    reg = {"servo": {"kind": "maker-step", "url": "https://maker", "file": "vendor/servo.step"}}
    assert not sources.check({"a/servo": "servo"}, reg, tmp_path, loaded=set()).passed
    assert sources.check({"a/servo": "servo"}, reg, tmp_path, loaded={"vendor/servo.step"}).passed


@pytest.mark.parametrize("hole_d, verdict", [(2.05, "fail"), (2.18, "warn"), (2.2, "pass")])
def test_fasteners_grade_a_clearance_hole(hole_d, verdict):
    plate = Box(10, 10, 2) - Cylinder(hole_d / 2, 4)                         # clamped board, z -1..1
    block = Pos(0, 0, -6) * (Box(10, 10, 10) - Pos(0, 0, 1) * Cylinder(0.8, 9))   # tapped M2 below it
    f = Fastener("s", "iso14580", "M2-0.4", 6.0, (0, 0, 1), (0, 0, -1), ["plate"], "block", kind="tapped")
    r = fasteners.check({"plate": plate, "block": block}, [f])
    sev = {x.severity for x in r.findings if "hole in plate" in x.message}
    assert sev == ({"fail"} if verdict == "fail" else {"warn"} if verdict == "warn" else set())


# ------------------------------------------------------------------ the printer (checks/printer.py)
def test_the_p1s_profile_gives_the_slicers_numbers():
    assert P1S.min_wall_mm == pytest.approx(0.80)                 # 0.42 mm line + 0.38 mm spacing at 0.2 mm layers
    assert P1S.build_volume_mm == (256.0, 256.0, 250.0)          # the slicer's default printable height
    assert P1S.colours == 4
    big = P1S.with_nozzle(0.8)
    assert big.min_wall_mm > 1.5 and big.layer_range_mm == (0.16, 0.56)
    with pytest.raises(ValueError):
        P1S.with_nozzle(0.5)


def test_geometry_holds_walls_to_the_printers_nozzle():
    cup = Box(20, 20, 10) - Pos(0, 0, 1.0) * Box(16, 16, 10)                 # 1 mm floor
    assert not geometry.check({"cup": cup}).failures                         # two 0.42 mm lines fit in it
    assert geometry.check({"cup": cup}, printer=P1S.with_nozzle(0.6)).failures   # two 0.62 mm lines do not


def test_printability_finds_a_part_too_big_for_the_printer():
    res = printability.check({"rail": Box(300, 20, 20)})
    assert any("does not fit" in f.message for f in res.failures), [str(f) for f in res.findings]
    tall = printability.check({"mast": Box(20, 20, 253)}, {"mast": "+z"})    # 256 mm machine, 250 mm in the slicer
    assert any("fits with" in f.message for f in tall.failures), [str(f) for f in tall.findings]
    assert not any("fit" in f.message for f in printability.check({"rail": Box(240, 20, 20)}).findings)
    wide = printability.check({"plate": Box(245, 240, 3)}, {"plate": "+z"})   # no side fits beside the cutter's corner
    assert any("cutter" in f.message and f.severity == "warn" for f in wide.findings)


def test_printability_finds_a_bridge_longer_than_pla_spans():
    long = printability.check({"t": _table(40)}, {"t": "+z"})
    found = [f for f in long.findings if "bridge" in f.message]
    assert found and found[0].value == pytest.approx(40, abs=1.5)            # 40 mm from leg to leg
    wide = Pos(-22, 0, 5) * Box(4, 50, 10) + Pos(22, 0, 5) * Box(4, 50, 10) + Pos(0, 0, 11) * Box(48, 50, 2)
    found = [f for f in printability.check({"t": wide}, {"t": "+z"}).findings if "bridge" in f.message]
    assert found and found[0].value == pytest.approx(40, abs=1.5)            # 40 mm between the walls
    assert not [f for f in printability.check({"t": _table(20)}, {"t": "+z"}).findings if "bridge" in f.message]


def test_printability_finds_a_hole_too_small_to_print():
    plate = Box(20, 20, 3)
    res = printability.check({"p": plate - Cylinder(0.4, 5)}, {"p": "+z"})   # 0.8 mm
    assert any("0.80 mm hole" in f.message for f in res.failures), [str(f) for f in res.findings]
    assert not printability.check({"p": plate - Cylinder(0.6, 5)}, {"p": "+z"}).failures


def test_printability_counts_colours_against_the_ams():
    five = {"base/shell": [(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 0, 1), (0, 1, 1, 1)]}
    assert printability.colours(five)
    assert not printability.colours({"base/shell": [(1, 0, 0, 1), (0, 1, 0, 1), (1, 0, 0, 1)]})
    import dataclasses
    assert not printability.colours(five, dataclasses.replace(P1S, ams_units=2))


@pytest.mark.parametrize("hole_d, printed, verdict", [(2.15, False, "warn"), (2.15, True, "fail"), (2.2, True, "pass")])
def test_fasteners_judge_a_printed_hole_at_the_size_it_prints(hole_d, printed, verdict):
    plate = Box(10, 10, 2) - Cylinder(hole_d / 2, 4)
    block = Pos(0, 0, -6) * (Box(10, 10, 10) - Pos(0, 0, 1) * Cylinder(0.8, 9))
    f = Fastener("s", "iso14580", "M2-0.4", 6.0, (0, 0, 1), (0, 0, -1), ["plate"], "block", kind="tapped")
    r = fasteners.check({"plate": plate, "block": block}, [f], printed={"plate"} if printed else set())
    sev = {x.severity for x in r.findings if "hole in plate" in x.message}
    assert sev == ({"fail"} if verdict == "fail" else {"warn"} if verdict == "warn" else set()), [str(x) for x in r.findings]


# ------------------------------------------------------------------ fits
@pytest.mark.parametrize("part, fit, ok", [
    (_collar(22.10), dict(feature="hole", mate=22.0, kind="press"), True),   # prints about 22.00: lightest press
    (_collar(22.00), dict(feature="hole", mate=22.0, kind="press"), True),   # prints about 21.90
    (_collar(22.30), dict(feature="hole", mate=22.0, kind="press"), False),  # prints about 22.20: loose
    (_collar(21.80), dict(feature="hole", mate=22.0, kind="press"), False),  # 0.3 mm interference: cracks the collar
    (_collar(22.25), dict(feature="hole", mate=22.0, kind="slip"), True),    # prints about 22.15
    (_boss(15.90), dict(feature="pin", mate=16.0, kind="slip"), True),
    (_boss(15.90), dict(feature="pin", mate=16.0, kind="press"), False),
    (_boss(16.00), dict(feature="pin", mate=16.0, kind="slip"), False),     # line-on-line: no slip
    (_boss(15.90), dict(feature="hole", mate=16.0, kind="slip"), False),    # no hole there at all
])
def test_fits_hold_printed_seats_to_the_printer(part, fit, ok):
    f = fits.Fit("brg", "p", point=(0, 0, 0), axis=(0, 0, 1), **fit)
    res = fits.check({"p": part}, [f])
    assert res.passed == ok, [str(x) for x in res.findings]


# ------------------------------------------------------------------ 9 the run-time gate (checks/selftests.py)
@pytest.mark.parametrize("name", sorted(selftests.GATES))
def test_every_checker_finds_its_known_error_before_the_runner_uses_it(name):
    ok, why = selftests.run_one(name)
    assert ok, why


def test_the_runner_does_not_run_a_checker_that_misses_its_known_error(monkeypatch):
    from checks import run

    monkeypatch.setitem(selftests.GATES, "holes", lambda: (False, "missed the unused hole"))
    ran = []
    r = run.gated("holes", lambda: ran.append(1) or holes.check({}, []))
    assert not ran and not r.passed and "not run" in r.failures[0].message
    assert run.gated("cables", lambda: cables.check(None)).passed           # a proven checker runs
    assert selftests.run_one("no such checker")[0] is False


# ------------------------------------------------------------------ 3 geometry: loose pieces, open shells, twins
def test_geometry_finds_loose_pieces_and_open_shells():
    loose = selftests.loose_strap()
    assert any("2 separate solids" in f.message for f in geometry.solids_and_shells("strap", loose))
    assert not geometry.solids_and_shells("strap", loose, multi=True)          # a maker's multi-solid STEP may
    assert any("open shell" in f.message for f in geometry.solids_and_shells("box", selftests.open_box()))
    assert not geometry.solids_and_shells("plate", Box(20, 20, 3) - Cylinder(2, 5))
    res = geometry.check({"strap": loose, "box": selftests.open_box()})
    assert {f.part for f in res.failures if "solid" in f.message or "shell" in f.message} == {"strap", "box"}


def test_geometry_pairs_left_and_right_twins_by_name():
    a = Pos(20, 0, 0) * Box(20, 5, 5)
    parts = {"l/Arm L": a, "r/Arm R": Pos(-20.5, 0, 0) * Box(21, 5, 5),          # the right one 1 mm longer
             "l/Hand L": Pos(30, 0, 0) * Box(4, 4, 4), "r/Hand R": Pos(-30, 0, 0) * Box(4, 4, 4),
             "t/Head": Box(10, 10, 10) - Pos(3, 0, 0) * Cylinder(1, 20),         # centred, but its hole is not
             "t/Ear inner L": Pos(5, 0, 0) * Box(2, 2, 2)}                        # no twin: not compared
    T = {k: np.eye(4) for k in parts}
    fs = geometry.twins(parts, T, [(" L", " R")], (0, 0, 0), (1, 0, 0), ok={"t/Head": "follows an off-centre servo"})
    fails = {f.part for f in fs if f.severity == "fail"}
    assert fails == {"l/Arm L <-> r/Arm R"}, [str(f) for f in fs]
    assert any(f.part == "t/Head" and f.severity == "info" for f in fs)        # approved as asymmetric, reported
    fs = geometry.twins(parts, T, [(" L", " R")], (0, 0, 0), (1, 0, 0))
    assert any(f.part.startswith("t/Head") and f.severity == "fail" for f in fs)
    T["r/Hand R"] = np.eye(4)                                                  # links move the parts into the world:
    T["r/Hand R"][0, 3] = -1.0                                                 # the right hand 1 mm further out
    assert any("Hand" in f.part and f.severity == "fail" for f in geometry.twins(parts, T, [(" L", " R")], (0, 0, 0), (1, 0, 0)))


# ------------------------------------------------------------------ 7 holes: openings of any shape, bore tools
def test_holes_find_openings_of_any_shape_but_not_bosses_dimples_or_pockets():
    from build123d import SlotOverall, Sphere, extrude

    plate = Box(20, 12, 3)
    found = {"window": plate - Box(6, 4, 5), "slot": plate - extrude(SlotOverall(10, 3), 5, both=True)}
    none = {"boss": plate + Pos(0, 0, 3) * Box(6, 6, 5), "dimple": Box(20, 20, 6) - Pos(0, 0, 4) * Sphere(4),
            "pocket": plate - Pos(0, 0, 1) * Box(6, 4, 3), "round hole": plate - Cylinder(1.2, 5),
            "big round opening": Box(60, 60, 3) - Cylinder(20, 5)}
    for k, s in found.items():
        assert len(holes.openings(s)) == 1, k                                  # one finding for both ends
    for k, s in none.items():
        assert not holes.openings(s), k
    r = holes.check({"p": found["window"]}, [], printed={"p"})
    assert len(r.failures) == 1 and "opening" in r.failures[0].message
    assert holes.check({"p": found["window"]}, []).passed                      # openings only in printed parts


def test_holes_accept_a_hole_that_lies_in_the_tool_that_cut_it():
    plate = Box(30, 20, 4)
    groove_tool = Pos(0, 0, 1.5) * (Cylinder(8.6, 1) - Cylinder(3.4, 1))       # a ring groove: its wall is on the tool
    part = plate - groove_tool - Pos(10, 5, 0) * Cylinder(1.1, 10)
    r = holes.check({"p": part}, [])
    assert len(r.failures) == 2                                                # the groove's outer wall and the drilled hole
    r = holes.check({"p": part}, [], bores=[Bore("p", groove_tool, "relief groove for the horn screws")])
    assert len(r.failures) == 1 and r.failures[0].value == pytest.approx(2.2, abs=0.01)
    r = holes.check({"p": part}, [], bores=[("p", groove_tool, "groove"), ("p", Pos(10, 5, 0) * Cylinder(1.1, 10), "vent")])
    assert r.passed and r.summary["p"]["by_bore"] == 2
    other = Pos(-10, -5, 0) * Cylinder(1.1, 10)                                # a tool somewhere else explains nothing
    assert not holes.check({"p": part}, [], bores=[Bore("p", other, "vent")]).passed


# ------------------------------------------------------------------ 11 attachment
def test_attachment_finds_a_part_nothing_holds():
    parts = {"L/frame": 5000.0, "L/plate": 400.0, "L/cover": 300.0, "L/pad": 50.0, "L/screw": 1.0, "L/screen": 0.0}
    joins = {"L/screw": {"L/plate", "L/frame", "L/screw"}}
    skip = {"L/screw", "L/screen"}
    r = attachment.check(parts, joins, [("L/pad", "L/frame", "adhesive film")], skip=skip)
    assert [f.part for f in r.failures] == ["L/cover"] and r.summary["main"] == "L/frame"
    r = attachment.check(parts, joins, [("L/pad", "L/frame", "adhesive"), ("L/cover", "L/pad", "clip")], skip=skip)
    assert r.passed                                                            # held through the pad
    r = attachment.check(parts, {}, [("L/pad", "L/frame", "adhesive")], main="L/frame", skip=skip)
    assert {f.part for f in r.failures} == {"L/plate", "L/cover"}              # without its screw the plate is loose
    fs = [_screw()]
    assert attachment.joins_of(fs) == {"s": {"plate", "block"}}


# ------------------------------------------------------------------ 12 cables
def test_cables_measure_bends_on_the_centreline():
    import math

    arc = [(5 * math.cos(a), 5 * math.sin(a), 0) for a in np.linspace(0, math.pi, 50)]
    assert cables.bend_radius(arc) == pytest.approx(5.0, rel=1e-6)
    assert cables.bend_radius([(0, 0, 0), (10, 0, 0), (20, 0, 0)]) == float("inf")
    assert cables.bend_radius([(0, 0, 0), (10, 0, 0), (10, 10, 0)]) < 8       # a sharp corner of a polyline
    assert cables.path_length(arc) == pytest.approx(5 * math.pi, rel=1e-3)


def test_cables_find_unplugged_sockets_and_kinked_runs():
    sockets = {"torso/servo 7": "TTL bus", "arm/servo 8": "TTL bus"}
    res = cables.check(selftests.harness(kink=True, plug=False), sockets)
    assert sorted(f.part for f in res.failures) == ["arm/servo 8", "bus 2 (flex)"]
    good = selftests.harness(kink=False, plug=True)
    res = cables.check(good, sockets, parent={"arm": ("torso", "shoulder")})
    assert res.passed
    h = res.summary["harnesses"]["bus"]
    assert h["plugs"] == 2 and h["runs"] == 2 and h["flex_runs"] == 1 and h["joints_crossed"] == ["shoulder"]
    fixed = [Cable("r", "h", "torso", 2.6, bend_r=2.0)]                       # recorded by the CAD: 2 mm < 1 x 2.6 mm
    assert not cables.check(fixed).passed
    assert cables.check([Cable("r", "h", "torso", 2.6, bend_r=2.6)]).passed
    res = cables.check([], {}, bores=[Bore("torso/shell", None, "cable: h through the shell")])
    assert not res.passed                                                      # a cable model with no cables
    none = cables.check(None)
    assert [f.severity for f in none.findings] == ["warn"] and "no cable model" in none.findings[0].message


@pytest.mark.parametrize("opening, ok", [("hole", False), ("slit", True), ("channel", True), ("wide", True)])
def test_cables_find_openings_the_plug_cannot_pass(opening, ok):
    from checks.common import to_mesh

    mesh = {"torso/plate": to_mesh(selftests.cable_plate(opening), 0.05, 0.2)}
    res = cables.check(selftests.plugged_run(), {}, meshes=mesh)
    assert res.passed == ok, [str(f) for f in res.findings]
    if not ok:
        f = res.failures[0]
        assert f.part == "torso/plate" and "8 x 4.6 mm plug cannot pass" in f.message and f.value == pytest.approx(3.6, abs=0.3)
        noted = cables.check(selftests.plugged_run(), {}, meshes=mesh, entries={"torso/plate": "threaded first"})
        assert noted.passed and any("threaded first" in x.message for x in noted.findings)
    plain = cables.check(selftests.plugged_run(), {})                              # no meshes: not looked at
    assert plain.passed


def test_cables_take_a_plug_size_from_its_part():
    import trimesh

    box = trimesh.creation.box((8.0, 4.6, 6.6))
    assert cables.plug_size(Cable("p", "h", "l", 2.4, kind="plug"), box) == pytest.approx((4.6, 6.6))
    assert cables.plug_size(Cable("p", "h", "l", 2.4, kind="plug", passes=(8, 4.6))) == (8.0, 4.6)


def test_cables_report_holes_cut_for_each_harness():
    bores = [Bore("torso/shell", None, "cable: bus into the thigh"), Bore("torso/shell", None, "speaker grille")]
    res = cables.check(selftests.harness(kink=False), {}, bores=bores)
    assert res.summary["holes_for_cables"] == {"torso/shell": 1}
    assert res.summary["harnesses"]["bus"]["holes_naming_it"] == 1


# ------------------------------------------------------------------ 6 fasteners: nuts, screws the library lacks
@pytest.mark.parametrize("length, ok", [(6.0, True), (4.0, False)])
def test_fasteners_need_a_screw_through_the_whole_nut(length, ok):
    plate = Pos(0, 0, 1.5) * (Box(12, 12, 3) - Cylinder(1.2, 4))              # z 0..3, a 2.4 mm clearance hole
    nut = Pos(0, 0, -0.8) * (Cylinder(2.0, 1.6) - Cylinder(0.785, 2))         # ISO 4032 M2 under it: 1.6 mm, 1.57 bore
    f = Fastener("s", "iso4762", "M2-0.4", length, (0, 0, 3), (0, 0, -1), ["plate"], "nut", "nut", "iso4032 M2-0.4")
    r = fasteners.check({"plate": plate, "nut": nut}, [f])
    assert r.passed == ok, [str(x) for x in r.findings]
    if not ok:
        assert any("engages 1.00 mm" in x.message for x in r.failures)


def test_fasteners_check_a_screw_the_library_lacks_on_its_catalogue_sizes():
    data = {"d": 2.0, "pitch": 0.0, "head_d": 3.8, "head_h": 1.4, "lengths": [4, 5, 6, 8], "clear": 2.4, "tap": 1.6,
            "tap_hard": 1.6, "source": "ROBOTIS S2 thread-forming screw"}
    block = Pos(0, 0, -6) * (Box(10, 10, 10) - Pos(0, 0, 1) * Cylinder(0.8, 9))      # 1.6 mm pilot
    for hole_d, extra in ((2.4, set()), (2.0, {"does not pass"})):
        plate = Box(10, 10, 2) - Cylinder(hole_d / 2, 4)
        f = Fastener("s", "pt", "PT2.0", 6.0, (0, 0, 1), (0, 0, -1), ["plate"], "block", kind="tapped", data=data)
        g = Fastener("t", "pt", "PT2.0", 6.0, (0, 0, 1), (0, 0, -1), ["plate"], "block", kind="tapped", data=data)
        r = fasteners.check({"plate": plate, "block": block}, [f, g])
        summary = [x for x in r.failures if x.part == "library"]
        # one finding for the whole design, counting both screws; each screw's own fit is still checked and reported
        assert len(summary) == 1 and "2 x pt PT2.0" in summary[0].message and "unchecked" not in summary[0].message
        own = [x.message for x in r.failures if x.part != "library"]
        assert len(own) == 2 * len(extra) and all(any(e in m for m in own) for e in extra), own
    f = Fastener("s", "pt", "PT2.0", 6.0, (0, 0, 1), (0, 0, -1), ["plate"], "block", kind="tapped")
    r = fasteners.check({"plate": plate, "block": block}, [f])
    assert [x.part for x in r.failures] == ["library"] and "1 unchecked" in r.failures[0].message


@pytest.mark.parametrize("length, plate_hole, fails", [(6.0, 2.4, []), (4.0, 2.4, ["engages"]), (7.0, 2.4, ["standard"]),
                                                       (6.0, 2.0, ["does not pass"])])
def test_fasteners_check_a_catalogue_screw_as_a_library_one(length, plate_hole, fails):
    """A screw added to the library's CATALOGUE (the TP 2.0 for plastics) is no "not in the library" failure, and its
    fit is checked on the catalogue's sizes: a short one, a length the catalogue lacks, a hole it does not pass."""
    sd = fasteners.screw_data("tp", "2.0", length)
    assert sd["head_d"] == 4.5 and "source" in sd and "pitch" in sd["estimated"]
    block = Pos(0, 0, -6) * (Box(10, 10, 10) - Pos(0, 0, 1) * Cylinder(0.8, 9))      # its 1.6 mm pilot, 9 deep
    plate = Box(10, 10, 2) - Cylinder(plate_hole / 2, 4)
    f = Fastener("s", "tp", "2.0", length, (0, 0, 1), (0, 0, -1), ["plate"], "block", kind="tapped", min_engagement=3.0)
    r = fasteners.check({"plate": plate, "block": block}, [f])
    assert not any(x.part == "library" for x in r.findings) and r.summary["not_in_library"] == 0
    assert len(r.failures) == len(fails) and all(any(w in x.message for x in r.failures) for w in fails), \
        [str(x) for x in r.findings]


@pytest.mark.parametrize("name, part, fails", [
    ("a ring's inside", Box(40, 30, 8) - Box(34, 24, 10), 0),
    ("a frame round a screen", Box(50, 32, 3) - Box(44, 26, 5), 0),
    ("a centred window in a plate", Box(20, 12, 3) - Box(6, 4, 5), 1),
    ("a big window off centre", Box(60, 40, 3) - Pos(12, 0, 0) * Box(30, 28, 5), 1),
    ("a window in a ring's wall", Box(40, 30, 8) - Box(34, 24, 10) - Pos(18.5, 0, 0) * Box(5, 6, 4), 1),
])
def test_holes_tell_a_part_s_outline_from_a_cut(name, part, fails):
    """Check 7 is for holes cut into a part; the space a ring or frame goes round is its shape (info, not a failure)."""
    r = holes.check({"p": part}, [], printed={"p"})
    assert len(r.failures) == fails, (name, [str(x) for x in r.findings])
    if not fails:
        assert any("own outline" in x.message and x.severity == "info" for x in r.findings), name


def test_motion_leaves_alone_pairs_meant_to_touch():
    robot, _ = _toy(post_y=0.0)                                                 # the post sits in the arm at rest
    assert any("standing pose" in f.message for f in motion.check(robot, {"J": 0.0}, steps=10).failures)
    robot.allowed = {frozenset(("bar", "post"))}                               # e.g. a servo case and its own horn
    assert not any("standing pose" in f.message for f in motion.check(robot, {"J": 0.0}, steps=10).failures)
