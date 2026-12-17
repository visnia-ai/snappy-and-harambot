"""The caches (checks/cache.py): a second run gives the same report from them, and whatever changed is checked again:
a part, a checker's source, an input, a file the build reads. Run on the runner's toy design (test_run.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from build123d import Box, Color, Compound, Cylinder, Pos, Rot

from checks import cache, run
from checks.tests.test_run import report

# a design whose build reads a file outside its folder (as a design reads a table or a summary its CAD wrote)
CONFIG = """import json
from pathlib import Path

from checks.tests.test_run import toy_design


def inputs():
    s = json.loads(Path({settings!r}).read_text())
    return toy_design(Path(__file__).resolve().parent, (30, 20, 10), arm=s["arm"], arm_z=s["arm_z"],
                      sharp_r=s["sharp_r"]{extra})
"""


@pytest.fixture
def design(tmp_path):
    folder, settings = tmp_path / "toy", tmp_path / "elsewhere" / "settings.json"
    folder.mkdir()
    settings.parent.mkdir()

    def make(arm=20.0, arm_z=17.0, sharp_r=50.0, extra=""):
        settings.write_text(json.dumps({"arm": arm, "arm_z": arm_z, "sharp_r": sharp_r}))
        (folder / "checks_config.py").write_text(CONFIG.format(settings=str(settings), extra=extra))
        return folder
    return make


def findings(rep: dict) -> list:
    return sorted((c, f["part"], f["severity"], f["message"], f["link"], json.dumps(f["point"]))
                  for c, r in rep["results"].items() for f in r["findings"])


def misses(rep: dict) -> dict:
    return {k: v["misses"] for k, v in rep["cache"]["results"].items()}


def hits(rep: dict) -> dict:
    return {k: v["hits"] for k, v in rep["cache"]["results"].items()}


def test_a_second_run_gives_the_same_report_from_the_caches(design):
    folder = design()
    run.main([str(folder), "--quick", "--jobs", "1"])
    first = report(folder)
    assert not first["cache"]["build"]["cached"] and first["cache"]["build"]["stored"]
    assert "shapes the same" in first["cache"]["build"]["verified"]  # the pickled build is the build, value for value
    assert misses(first)["geometry"] == 2 and misses(first)["motion"] == 1
    run.main([str(folder), "--quick", "--jobs", "1"])
    second = report(folder)
    assert second["cache"]["build"]["cached"]
    assert not any(misses(second).values()), misses(second)          # every result came from the cache
    assert hits(second)["geometry"] == 2 and hits(second)["edges"] == 2 and hits(second)["motion"] == 1
    assert "mesh-coarse" not in second["timing_s"]                   # nothing meshed for a cached sweep
    assert findings(first) == findings(second)
    assert {k: r["summary"] for k, r in first["results"].items()} == {k: r["summary"] for k, r in second["results"].items()}
    # and the same report with no caches at all
    run.main([str(folder), "--quick", "--no-cache", "--jobs", "1"])
    fresh = report(folder)
    assert fresh["cache"]["results"] == {} or not any(hits(fresh).values())
    assert findings(fresh) == findings(first)


def test_a_changed_part_is_checked_again_and_the_rest_comes_from_the_cache(design):
    folder = design()
    run.main([str(folder), "--quick", "--jobs", "1"])
    design(arm=24.0)                                                 # the arm grows 4 mm; the base stays as it was
    run.main([str(folder), "--quick", "--jobs", "1"])
    rep = report(folder)
    assert not rep["cache"]["build"]["cached"] and "settings.json" in rep["cache"]["build"]["why_rebuilt"]
    for kind in ("geometry", "edges", "printability", "holes"):
        assert (hits(rep)[kind], misses(rep)[kind]) == (1, 1), (kind, rep["cache"]["results"])
    assert misses(rep)["motion"] == 1                                # the robot changed: swept again
    assert misses(rep)["interference"] == 1 and hits(rep)["interference"] == 1
    assert rep["results"]["printability"]["summary"]["arm/bar"]["size_mm"] in ([6.0, 24.0, 6.0], [24.0, 6.0, 6.0],
                                                                               [6.0, 6.0, 24.0])


def test_a_changed_input_is_checked_again(design):
    folder = design()
    run.main([str(folder), "--quick", "--jobs", "1"])
    design(sharp_r=0.01)                                             # the permitted sharp edges no longer reach
    run.main([str(folder), "--quick", "--jobs", "1"])
    rep = report(folder)
    assert misses(rep)["edges"] == 2 and hits(rep)["geometry"] == 2 and not misses(rep)["geometry"]
    assert not rep["results"]["edges"]["passed"]                     # the edges are sharp, and now not permitted


def test_a_changed_checker_is_run_again(design, monkeypatch):
    folder = design()
    run.main([str(folder), "--quick", "--jobs", "1"])
    cache.source_hash("geometry")
    monkeypatch.setitem(cache._SOURCES, "geometry", "an edited geometry.py")   # as if its source (or common.py) changed
    run.main([str(folder), "--quick", "--jobs", "1"])
    rep = report(folder)
    assert misses(rep)["geometry"] == 2 and not misses(rep)["edges"] and not misses(rep)["motion"]


def test_a_checker_s_key_follows_every_module_it_imports(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "a.py").write_text("from .b import f\n")
    (pkg / "b.py").write_text("def f():\n    from . import c\n")    # imported inside a function, still a dependency
    (pkg / "c.py").write_text("X = 1\n")
    (pkg / "d.py").write_text("Y = 1\n")
    monkeypatch.setattr(cache, "PACKAGE", pkg)
    monkeypatch.setattr(cache, "_SOURCES", {})
    before = cache.source_hash("a")
    cache._SOURCES.clear()
    (pkg / "d.py").write_text("Y = 2\n")                             # not imported by a: same key
    assert cache.source_hash("a") == before
    cache._SOURCES.clear()
    (pkg / "c.py").write_text("X = 2\n")                             # imported by b, which a imports: a new key
    assert cache.source_hash("a") != before


def test_the_build_cache_watches_files_and_can_be_bypassed(design, monkeypatch):
    folder = design()
    run.main([str(folder), "--only", "spec"])
    run.main([str(folder), "--only", "spec"])
    assert report(folder)["cache"]["build"]["cached"]
    (folder / "notes.txt").write_text("a new file in the design's folder")      # any file of the design's
    run.main([str(folder), "--only", "spec"])
    assert not report(folder)["cache"]["build"]["cached"]
    run.main([str(folder), "--only", "spec"])
    assert report(folder)["cache"]["build"]["cached"]
    monkeypatch.setenv("CHECKS_REBUILD", "1")
    run.main([str(folder), "--only", "spec"])
    assert report(folder)["cache"]["build"]["why_rebuilt"].startswith("asked for")


def test_a_build_stored_with_its_environment_is_loaded_only_under_it(design, monkeypatch):
    """A design's own build stores itself (crab-hd1910-hang's CAD, 2026-10-23), naming the environment variables that
    shape it by prefix: checks.run loads it while they are the same, and builds afresh when one differs."""
    import importlib.util

    folder = design()
    spec = importlib.util.spec_from_file_location("toy_checks_config", folder / "checks_config.py")
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    monkeypatch.delenv("TOY_ROUND", raising=False)
    monkeypatch.setenv("TOY_JOBS", "24")                                       # a worker count: shapes nothing
    cache.load_build(folder, cfg.inputs, rebuild=True, env_prefixes=("TOY_",), env_ignore=("TOY_JOBS",))
    monkeypatch.delenv("TOY_JOBS")
    run.main([str(folder), "--only", "spec"])
    assert report(folder)["cache"]["build"]["cached"]
    monkeypatch.setenv("TOY_ROUND", "0")                                       # e.g. CRAB_ROUND=0: no edge rounding
    run.main([str(folder), "--only", "spec"])
    built = report(folder)["cache"]["build"]
    assert not built["cached"] and built["why_rebuilt"].startswith("the environment differs")


def test_a_design_whose_transforms_are_not_its_link_chain_is_not_cached(design):
    # transforms that lift the arm 1 mm above where its joint puts it: a LinkChain cannot stand in for them
    folder = design(extra=", transforms=lambda q: {'base_link': __import__('numpy').eye(4), "
                          "'arm': __import__('numpy').array([[1., 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 18], [0, 0, 0, 1]])}")
    run.main([str(folder), "--only", "spec"])
    rep = report(folder)
    assert "not the link chain" in rep["cache"]["build"]["not_stored"]
    run.main([str(folder), "--only", "spec"])
    assert not report(folder)["cache"]["build"]["cached"]


def test_shapes_pickle_exactly_with_their_colour_and_label():
    import pickle

    s = Pos(1.234567891, 2, 3) * Rot(10, 20, 30.123456789) * (Box(10, 10, 10) - Cylinder(2, 20))   # boolean: history
    s.color = Color(0.1, 0.2, 0.3, 0.5)
    s.label = "a part"
    t = pickle.loads(cache.dumps(s))
    assert cache.same_shape(s, t) and type(t) is type(s)
    assert tuple(t.color) == pytest.approx((0.1, 0.2, 0.3, 0.5)) and t.label == "a part"
    assert t.volume == pytest.approx(s.volume, rel=1e-12)
    assert not cache.same_shape(s, Pos(0, 0, 1e-6) * s) and not cache.same_shape(s, Box(10, 10, 10))
    # a maker's assembly: solids placed inside a compound, each by its own location (compared by topology, volume, box)
    asm = Compound(children=[Pos(1.1, 2.2, 3.3) * Rot(5, 6, 7.7) * Box(2, 3, 4), Rot(0, 0, 33.3) * Cylinder(1, 5)])
    back = pickle.loads(cache.dumps(asm))
    assert cache.same_shape(asm, back)
    assert not cache.same_shape(asm, Compound(children=[Pos(1.1, 2.2, 3.3) * Rot(5, 6, 7.7) * Box(2, 3, 4.01),
                                                        Rot(0, 0, 33.3) * Cylinder(1, 5)]))
    u = pickle.loads(cache.dumps(t))                                # read back again: the same bytes give the same shape
    assert cache.shape_hash(pickle.loads(cache.dumps(t))) == cache.shape_hash(pickle.loads(cache.dumps(t)))
    assert cache.same_shape(t, u)


def test_a_shape_s_hash_is_its_geometry_not_its_mesh():
    from checks.common import fast_triangles

    a, b = Box(10, 10, 10), Box(10, 10, 10)
    h = cache.shape_hash(a)
    fast_triangles(b, 0.01, 0.1)                                     # b now holds a mesh
    assert cache.shape_hash(b) == h
    assert cache.shape_hash(Box(10, 10, 10.001)) != h
    assert cache.shape_hash(Pos(0, 0, 1e-9) * Box(10, 10, 10)) != h  # placed elsewhere


def test_the_report_says_where_each_finding_is(design):
    folder = design(arm_z=7.0)                                       # the arm sits 6 mm into the base
    run.main([str(folder), "--only", "spec,motion,geometry"])
    rep = report(folder)
    touch = [f for f in rep["results"]["motion"]["findings"] if "standing pose" in f["message"]]
    assert touch and touch[0]["part"] == "base_link/body" and touch[0]["link"] == "base_link" and touch[0]["frame"] is None
    p = touch[0]["point"]
    assert isinstance(p, list) and len(p) == 3 and all(isinstance(v, float) for v in p)
    assert -3.5 <= p[0] <= 3.5 and -0.5 <= p[1] <= 10.5 and 3.5 <= p[2] <= 5.5    # in the base's frame, in the arm
    spec_ = rep["results"]["spec"]["findings"]
    assert all(f["link"] == "base_link" for f in spec_)              # a part's link from its key, "base_link/body"
    for r in rep["results"].values():                                # every finding has the three fields, as JSON
        for f in r["findings"]:
            assert {"link", "point", "frame"} <= set(f)
