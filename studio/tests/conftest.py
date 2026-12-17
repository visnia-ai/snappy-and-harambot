"""A tiny repository for the studio's tests: robots registered by robot.toml, one with a two-body MJCF, a design
folder with checks_config.py, docs, a report and pictures. Nothing in the real repository is read or written."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

TINY_MJCF = """<mujoco model="tiny">
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="base_link" pos="0 0 0.1">
      <freejoint name="root"/>
      <geom name="chassis" type="box" size="0.05 0.03 0.01" mass="0.2"/>
      <body name="leg_link" pos="0.05 0 0">
        <joint name="leg_joint" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom name="foot" type="capsule" fromto="0 0 0 0 0 -0.08" size="0.005" mass="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator><position name="leg" joint="leg_joint" kp="5"/></actuator>
  <keyframe><key name="home" qpos="0 0 0.1 1 0 0 0 0.3"/></keyframe>
</mujoco>
"""

REPORT = {
    "design": "tiny", "time": "2026-10-16 10:00", "printer": "P1S", "checks": ["fasteners", "holes"],
    "not_run": {"spec": "not in --only", "pictures": "--quick"},
    "timing_s": {"build": 1.0, "fasteners": 2.5, "holes": 0.5, "total": 4.0},
    "selftest": {"fasteners": {"ok": True, "why": ""}, "holes": {"ok": True, "why": ""}},
    "results": {
        "fasteners": {"passed": False, "failures": 1, "summary": {}, "findings": [
            {"check": "fasteners", "part": "screw_1", "message": "too short", "severity": "fail", "value": 1.2,
             "link": "base_link", "point": [10.0, -5.0, 2.0]},
            {"check": "fasteners", "part": "base_link/chassis", "message": "tight", "severity": "warn",
             "value": None}]},
        "holes": {"passed": True, "failures": 0, "summary": {}, "findings": [
            {"check": "holes", "part": "leg_link/foot", "message": "opening", "severity": "info", "value": None,
             "frame": "world", "point": [50.0, 0.0, 20.0]}]},
    },
}

# A stand-in for `python -m checks.run <design> [--quick] [--only a,b]`: writes a report with the checks asked for.
FAKE_CHECKS = '''
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
design = Path(args[0])
only = args[args.index("--only") + 1].split(",") if "--only" in args else ["fasteners", "holes"]
print("checking", design, "only", only, "quick" if "--quick" in args else "full", flush=True)
time.sleep(0.2)
out = design / "out" / "checks"
out.mkdir(parents=True, exist_ok=True)
results = {c: {"passed": True, "failures": 0, "summary": {}, "findings": []} for c in only}
(out / "report.json").write_text(json.dumps({"design": "tiny", "time": "2026-10-16 11:%02d" % len(only),
    "checks": only, "not_run": {}, "timing_s": {c: 0.1 for c in only}, "results": results}))
print("done", flush=True)
sys.exit(0)
'''


@pytest.fixture
def tiny_mjcf() -> str:
    return TINY_MJCF


@pytest.fixture
def tiny_repo(tmp_path: Path) -> Path:
    """robots/tiny (adapter "design", built: MJCF, parts-less, a report and pictures), robots/other (design, not
    built), and a fake checks/run.py whose CHECKS the Checks tab reads."""
    root = tmp_path / "repo"
    tiny = root / "robots" / "tiny"
    (tiny / "out" / "mjcf").mkdir(parents=True)
    (tiny / "out" / "mjcf" / "tiny.xml").write_text(TINY_MJCF)
    (tiny / "checks_config.py").write_text("def inputs():\n    raise NotImplementedError\n")
    (tiny / "robot.toml").write_text(
        'id = "tiny"\nname = "Tiny"\n[studio]\nadapter = "design"\nmjcf = "out/mjcf/tiny.xml"\n'
        'checks = "out/checks"\njoint_groups = { legs = ["leg_*"] }\n'
        '[build]\ndocs = ["README.md", "docs/*.md"]\n')
    (tiny / "README.md").write_text("# Tiny robot\n\nSee [the notes](docs/notes.md) and ![a picture](docs/pic.png).\n")
    (tiny / "docs").mkdir()
    (tiny / "docs" / "notes.md").write_text("# Notes\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    (tiny / "docs" / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    (tiny / "secret.txt").write_text("not served")
    checks = tiny / "out" / "checks"
    (checks / "pictures" / "parts").mkdir(parents=True)
    (checks / "report.json").write_text(json.dumps(REPORT))
    (checks / "pictures" / "assembly.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"1" * 32)
    (checks / "pictures" / "parts" / "base_link__chassis.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"2" * 32)
    other = root / "robots" / "other"
    other.mkdir(parents=True)
    (other / "checks_config.py").write_text("")
    (other / "robot.toml").write_text('id = "other"\nname = "Another"\n[studio]\nadapter = "design"\n'
                                      'mjcf = "out/mjcf/missing.xml"\n')
    (root / "checks").mkdir()
    (root / "checks" / "run.py").write_text('CHECKS = ("spec", "fasteners", "holes", "pictures")\n')
    (root / "fake_checks.py").write_text(FAKE_CHECKS)
    return root
