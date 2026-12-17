"""Robot Studio's robot registry and adapter defaults (no robot is loaded)."""

from __future__ import annotations

from pathlib import Path

from studio.robot import Robot, TrainTarget, discover_robots, robot_toml
from studio.run_formats import Sb3Runs


def test_discovers_robot_tomls_and_pyprojects(tmp_path):
    (tmp_path / "robots" / "crab").mkdir(parents=True)
    (tmp_path / "robots" / "crab" / "robot.toml").write_text(
        'id = "crab-x"\nname = "Crab X"\n[studio]\nadapter = "robogym"\nport = 8790\n')
    (tmp_path / "robots" / "mico" / "sim").mkdir(parents=True)
    (tmp_path / "robots" / "mico" / "robot.toml").write_text(
        'id = "mico"\nname = "Mico"\n[studio]\nadapter = "m:M"\nproject = "sim"\nport = 8765\n')
    (tmp_path / "robots" / "mico" / "sim" / "pyproject.toml").write_text(   # the same robot, the older way: once
        '[tool.studio]\nrobot = "m:M"\nname = "Mico"\nport = 8765\n')
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "pyproject.toml").write_text('[tool.studio]\nrobot = "o:O"\nname = "Other"\nport = 8799\n')
    (tmp_path / "robots" / "plain").mkdir()
    (tmp_path / "robots" / "plain" / "robot.toml").write_text('id = "plain"\n')        # no studio: not listed
    found = discover_robots(tmp_path)
    assert [(r["id"], r["project"], r["port"], r["spec"]) for r in found] == [
        ("crab-x", "robots/crab", 8790, "crab-x"), ("mico", "robots/mico/sim", 8765, "mico"),
        ("other", "other", 8799, "o:O")]


def test_hidden_robots_stay_out_of_the_menu(tmp_path):
    (tmp_path / "robots" / "old").mkdir(parents=True)
    (tmp_path / "robots" / "old" / "robot.toml").write_text(
        'id = "old"\n[studio]\nadapter = "design"\nhidden = true\n')
    (tmp_path / "robots" / "old" / "pyproject.toml").write_text(   # nor through its project's older entry
        '[tool.studio]\nrobot = "o:O"\nname = "Old"\n')
    (tmp_path / "robots" / "new").mkdir()
    (tmp_path / "robots" / "new" / "robot.toml").write_text('id = "new"\n[studio]\nadapter = "design"\n')
    assert [r["id"] for r in discover_robots(tmp_path)] == ["new"]
    assert robot_toml(tmp_path / "robots" / "old" / "robot.toml")["hidden"] is True


def test_robot_toml_defaults(tmp_path):
    p = tmp_path / "robot.toml"
    p.write_text('[studio]\nadapter = "robogym"\n')
    r = robot_toml(p)
    assert r["id"] == tmp_path.name and r["project"] == tmp_path and r["port"] == 8765


def test_default_train_command(tmp_path):
    class R(Robot):
        root = tmp_path

    t = TrainTarget("cpu", "CPU", Path("scripts/train.py"))
    cmd = R().train_command(t, "run1", "walk", 2e6, 16, 3, resume=True)
    assert cmd == ["scripts/train.py", "--name", "run1", "--task", "walk", "--total-steps", "2000000", "--n-envs", "16",
                   "--seed", "3", "--resume", str(tmp_path / "runs" / "run1")]


def test_sb3_runs_on_an_empty_run(tmp_path):
    class R(Robot):
        root = tmp_path

    fmt = Sb3Runs(R())
    d = tmp_path / "runs" / "x"
    d.mkdir(parents=True)
    assert fmt.checkpoints(d) == [] and not fmt.has_metrics(d) and fmt.report(d) is None and fmt.task(d) == "default"
