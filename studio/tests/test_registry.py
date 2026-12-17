"""One studio process for every robot: the registry (discovery, lazy loading, failures kept per robot)."""

from __future__ import annotations

import pytest

from studio.registry import Registry, RobotUnavailable, UnknownRobot
from studio.robot import discover_robots, robot_toml


def test_discovery_reads_the_design_folder_and_views(tiny_repo):
    found = {r["id"]: r for r in discover_robots(tiny_repo)}
    assert set(found) == {"tiny", "other"}
    t = found["tiny"]
    assert t["design"] == "robots/tiny" and t["checks"] == "robots/tiny/out/checks" and t["adapter"] == "design"
    assert t["toml"] == "robots/tiny/robot.toml" and t["build"]["docs"] == ["README.md", "docs/*.md"]


def test_design_folder_is_found_above_the_robot_toml(tmp_path):
    (tmp_path / "robots" / "m" / "rg").mkdir(parents=True)
    (tmp_path / "robots" / "m" / "checks_config.py").write_text("")
    p = tmp_path / "robots" / "m" / "rg" / "robot.toml"
    p.write_text('id = "m-rg"\n[studio]\nadapter = "robogym"\nchecks = "out/checks"\n')
    r = robot_toml(p, tmp_path)
    assert r["design"] == (tmp_path / "robots" / "m").resolve()
    assert r["checks"] == (tmp_path / "robots" / "m" / "out" / "checks").resolve()   # relative to the design


def test_registry_loads_adapters_lazily(tiny_repo):
    reg = Registry(root=tiny_repo)
    assert [e["id"] for e in reg.entries()] == ["other", "tiny"]    # by name: Another, Tiny
    assert not reg.loaded("tiny")
    ctx = reg.get("tiny")
    assert reg.loaded("tiny") and reg.get("tiny") is ctx           # loaded once, then kept
    assert ctx.manifest()["id"] == "tiny" and ctx.manifest()["name"] == "Tiny"
    assert ctx.model.model_json()["nbody"] == 3
    assert ctx.robot.joint_groups == {"legs": ["leg_joint"]}
    assert not reg.loaded("other")


def test_a_robot_that_cannot_load_does_not_stop_the_others(tiny_repo):
    reg = Registry(root=tiny_repo)
    with pytest.raises(RobotUnavailable, match="not built yet"):
        reg.get("other")
    assert "not built yet" in reg.error("other")
    assert reg.get("tiny").id == "tiny"
    with pytest.raises(UnknownRobot):
        reg.get("nope")
    # its checks and build views need no adapter
    assert reg.checks("other").design.name == "other" and reg.build("other").docs() == []


def test_design_adapter_shows_the_designs_standing_pose(tmp_path, tiny_mjcf):
    from studio.design_adapter import DesignRobot

    (tmp_path / "out" / "mjcf").mkdir(parents=True)
    (tmp_path / "out" / "mjcf" / "d.xml").write_text(tiny_mjcf.split("  <keyframe>")[0] + "</mujoco>\n")
    (tmp_path / "out" / "tree.json").write_text('{"home": {"leg_joint": 0.4, "no_such_joint": 1.0}}')
    (tmp_path / "robot.toml").write_text('id = "d"\n[studio]\nadapter = "design"\nmjcf = "out/mjcf/d.xml"\n'
                                         'home = { file = "out/tree.json", key = "home" }\n')
    robot = DesignRobot(tmp_path / "robot.toml")
    m = robot.load_model()
    assert robot.default_keyframe == "home" and m.key("home").qpos[7] == 0.4 and m.key("home").qpos[2] == 0.1
    assert robot.manifest()["tasks"] == [] and robot.manifest()["targets"] == []


def test_initial_robot(tiny_repo):
    assert Registry(root=tiny_repo, initial="tiny").initial == "tiny"
    assert Registry(root=tiny_repo).initial == "other"              # the first by name when nothing is asked
    assert Registry(root=tiny_repo, initial="gone").initial == "other"
