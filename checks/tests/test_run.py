"""The runner (checks/run.py) on a toy design: which checks it makes, what it times, and its exit code.

The toy is a base block with an arm on a vertical hinge above it, written out the way a design's CAD
writes itself (meshes and an MJCF), with a `checks_config.py` that hands it to the checks."""

from __future__ import annotations

import json
import os
import pstats
from pathlib import Path

import numpy as np
import pytest

from checks import run, selftests
from checks.common import to_mesh

CONFIG = """from pathlib import Path

from checks.tests.test_run import toy_design


def inputs():
    return toy_design(Path(__file__).resolve().parent, {box!r})
"""


def toy_design(folder: Path, box: tuple, arm: float = 20.0, arm_z: float = 17.0, sharp_r: float = 50.0,
               transforms=None):
    """DesignInputs for the toy, its MJCF written to folder/out/. `box` is what the spec says the base measures; `arm`
    the arm's length, `arm_z` the height of its hinge (below 13 mm the arm sits in the base), `sharp_r` the reach of
    the permitted sharp edges; `transforms` replaces the toy's own (for a design whose transforms are not its chain)."""
    import trimesh
    from build123d import Box, Pos

    from checks.design import DesignInputs, Link, Part
    from checks.spec import SpecItem

    out = folder / "out"
    (out / "mesh").mkdir(parents=True, exist_ok=True)
    base = Box(30, 20, 10)
    bar = Pos(0, arm / 2, 0) * Box(6, arm, 6)           # 9 mm above the base's top, swinging about z
    links = {"base_link": Link("base_link", None, None, (0, 0, 0), (0, 0, 1), (0, 0), [Part("body", base, printable=True)]),
             "arm": Link("arm", "base_link", "J", (0, 0, arm_z), (0, 0, 1), (-3.0, 3.0), [Part("bar", bar, printable=True)])}
    props = {"base_link": (0.05, (0, 0, 0), np.diag([2e-6, 4e-6, 5e-6])),
             "arm": (0.01, (0, 0.01, 0), np.diag([1e-6, 1e-7, 1e-6]))}
    for n, lk in links.items():
        (out / "mesh" / f"{n}.stl").write_bytes(trimesh.exchange.stl.export_stl(to_mesh(lk.parts[0].solid, 0.01, 0.05)))
    (out / "toy.xml").write_text(f"""<mujoco><compiler angle="radian" meshdir="{out / 'mesh'}"/>
  <asset><mesh name="base_link" file="base_link.stl" scale=".001 .001 .001"/>
    <mesh name="arm" file="arm.stl" scale=".001 .001 .001"/></asset>
  <worldbody><body name="base_link"><freejoint/><inertial pos="0 0 0" mass="0.05" diaginertia="2e-6 4e-6 5e-6"/>
    <geom type="mesh" mesh="base_link" contype="0" conaffinity="0"/>
    <body name="arm" pos="0 0 {arm_z / 1000}"><joint name="J" axis="0 0 1" range="-1 1"/>
      <inertial pos="0 0.01 0" mass="0.01" diaginertia="1e-6 1e-7 1e-6"/>
      <geom type="mesh" mesh="arm" contype="0" conaffinity="0"/>
    </body></body></worldbody></mujoco>""")

    def chain(q):
        T = np.eye(4)
        c, s = np.cos(q.get("J", 0.0)), np.sin(q.get("J", 0.0))
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T[:3, 3] = (0, 0, arm_z)
        return {"base_link": np.eye(4), "arm": T}

    return DesignInputs(name="toy", title="toy", links=links, order=["base_link", "arm"], props=props, home={"J": 0.0},
                        transforms=transforms or chain, declared={"J": (-1.0, 1.0)}, mjcf=out / "toy.xml",
                        out_dir=out / "checks", spec_items=[SpecItem("base_link/body", "box", box, 0.1, "toy")],
                        sharp_ok={"base_link/body": [((0, 0, 0), sharp_r, "a toy", "test")],
                                  "arm/bar": [((0, 10, 0), sharp_r, "a toy", "test")]},
                        edge_rule="strict")                 # boxes: under "reference" their edges are flat outlines


@pytest.fixture
def toy(tmp_path):
    def make(box=(30, 20, 10)):
        (tmp_path / "checks_config.py").write_text(CONFIG.format(box=box))
        return tmp_path
    return make


def report(folder: Path) -> dict:
    return json.loads((folder / "out" / "checks" / "report.json").read_text())


def test_motion_full_is_opt_in_and_only_and_skip_choose_the_checks():
    default = run.selected()
    assert "motion-full" not in default and "pictures" in default and "motion" in default
    assert {"fits", "attachment", "cables", "part-models"} <= set(default)
    assert "motion-full" in run.selected(full=True)
    assert "pictures" not in run.selected(quick=True)
    assert run.selected(only=["motion", "spec"]) == ["spec", "motion"]
    assert run.selected(only=["cables", "holes", "attachment"]) == ["holes", "attachment", "cables"]
    assert run.selected(only=["motion-full"]) == ["motion-full"]
    assert "edges" not in run.selected(skip=["edges"]) and "geometry" in run.selected(skip=["edges"])
    with pytest.raises(ValueError, match="no check named moton"):
        run.selected(only=["moton"])
    # every check but motion-full (proven by the motion checker's case) has its own known error at run time
    assert all(run.GATE.get(c, c) in selftests.GATES for c in run.CHECKS)


def test_a_run_times_every_stage_and_exits_1_when_a_check_fails(toy):
    folder = toy()
    assert run.main([str(folder), "--quick"]) == 0
    rep = report(folder)
    assert all(r["passed"] for r in rep["results"].values()), rep["results"]
    assert {"fits", "attachment", "cables", "sources"} <= set(rep["results"])        # part-models reports as sources
    stages = {"selftests", "build", "fuse-groups", "mesh-reference", "mesh-coarse", "fcl-robot", "spec", "spec-mjcf",
              "motion", "interference", "geometry", "edges", "printability", "fasteners", "holes", "fits", "attachment",
              "cables", "part models", "total"}
    assert stages <= set(rep["timing_s"]), sorted(stages - set(rep["timing_s"]))
    assert "motion-full" not in rep["timing_s"] and "full_range" not in rep        # informational: only with --full
    assert rep["not_run"] == {"motion-full": "only with --full", "centre-of-mass": "the design names no feet",
                              "pictures": "--quick"}
    assert all(v["ok"] for v in rep["selftest"].values()) and "pictures" not in rep["selftest"]
    assert rep["meshes"]["0.01/0.05"]["triangles"] > 0 and rep["meshes"]["0.1/0.4"]["meshes"] == 2
    assert rep["timing_s"]["total"] >= sum(v for k, v in rep["timing_s"].items() if k != "total") - 1.0
    md = (folder / "out" / "checks" / "report.md").read_text()
    assert "Every checker first found its known error" in md and "## Time" in md and "Not run: motion-full (only with --full); " in md

    toy(box=(30, 20, 11))                                                            # the spec says 11 mm: spec fails
    assert run.main([str(folder), "--quick"]) == 1
    assert not report(folder)["results"]["spec"]["passed"]


def test_a_config_changed_within_a_second_to_the_same_length_is_read_again(toy):
    """Python reuses a .pyc whose source kept its size and whole-second mtime; the runner must not (2026-12-17: the
    test above failed now and then because of it)."""
    cfg = toy() / "checks_config.py"
    os.utime(cfg, ns=(1_700_000_000_100_000_000,) * 2)
    assert run.load(cfg.parent, cached=False).spec_items[0].expected[2] == 10
    toy(box=(30, 20, 11))
    os.utime(cfg, ns=(1_700_000_000_200_000_000,) * 2)
    assert run.load(cfg.parent, cached=False).spec_items[0].expected[2] == 11


def test_only_skip_full_and_profile(toy):
    folder = toy()
    assert run.main([str(folder), "--only", "spec,motion", "--full", "--profile"]) == 0
    rep = report(folder)
    assert set(rep["results"]) == {"spec", "motion"} and rep["checks"] == ["spec", "motion", "motion-full"]
    assert rep["full_range"]["J"]["range"] == [-3.0, 3.0]
    assert "mesh-reference" not in rep["timing_s"] and "fuse-groups" not in rep["timing_s"]   # nothing needs them
    assert set(rep["selftest"]) == {"spec", "motion"}                               # only the checkers it used
    stats = pstats.Stats(str(folder / "out" / "checks" / "report.prof"))
    assert {"load", "toy_design", "check_dimensions"} <= {fn[2] for fn in stats.stats}         # the whole call stack

    run.main([str(folder), "--quick", "--skip", "spec-mjcf", "--skip", "geometry,edges"])
    rep = report(folder)
    assert not {"spec-mjcf", "geometry", "edges"} & set(rep["results"]) and "printability" in rep["results"]
    assert rep["not_run"]["edges"] == "--skip"

    assert run.main([str(folder), "--only", "holes,attachment,cables"]) == 0    # no meshing for checks that need none
    rep = report(folder)
    assert set(rep["results"]) == {"holes", "attachment", "cables"}
    assert not {"fuse-groups", "mesh-reference", "mesh-coarse", "fcl-robot", "mesh-pictures"} & set(rep["timing_s"])
    with pytest.raises(SystemExit):
        run.main([str(folder), "--only", "nonsense"])


def test_a_checker_that_misses_its_known_error_fails_the_run_and_nothing_is_meshed_for_it(toy, monkeypatch):
    folder = toy()
    monkeypatch.setitem(selftests.GATES, "spec-mjcf", lambda: (False, "missed the heavy MJCF"))
    assert run.main([str(folder), "--only", "spec,spec-mjcf"]) == 1
    rep = report(folder)
    assert rep["results"]["spec"]["passed"] and not rep["results"]["spec-mjcf"]["passed"]
    assert "not run" in rep["results"]["spec-mjcf"]["findings"][0]["message"]
    assert rep["selftest"]["spec-mjcf"] == {"ok": False, "why": "missed the heavy MJCF"}
    assert "mesh-reference" not in rep["timing_s"]                     # its meshes are made only for a proven checker
    assert "**Not run: spec-mjcf**" in (folder / "out" / "checks" / "report.md").read_text()


def test_report_json_is_strict_json():
    """NaN and infinity (a part with no hole has no smallest hole) are written as null: Studio's API, like any strict
    JSON reader, refuses NaN."""
    import json

    import numpy as np

    from checks.run import _plain

    plain = _plain({"a": float("nan"), "b": [np.float64("inf"), 1.5, np.int64(2)], "c": {"d": -float("inf")}})
    assert plain == {"a": None, "b": [None, 1.5, 2], "c": {"d": None}}
    json.dumps(plain, allow_nan=False)
