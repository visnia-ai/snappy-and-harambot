"""The live camera's pacing by chip temperature (studio/camera.py) and its robot.toml section."""

from __future__ import annotations

import json

from studio.camera import Pacer, camera_config
from studio.robot import discover_robots


def test_pacer_slows_pauses_and_resumes_under_the_limit():
    p = Pacer(limit_c=50.0, min_interval_s=1.0)
    assert p.interval_s == 1.0 and not p.cooling
    p.update(40.0)                       # cool: stays at the fastest
    assert p.interval_s == 1.0
    p.update(47.0)                       # 3 °C under the limit: one rung slower per reading
    p.update(47.5)
    assert p.interval_s == 2.0 and not p.cooling
    p.update(49.0)                       # 1 °C under: paused at the slowest rung
    assert p.cooling and p.interval_s == 10.0
    p.update(46.0)                       # still above the resume point
    assert p.cooling
    p.update(45.0)                       # resumes slow, then speeds up only once well under the limit
    assert not p.cooling and p.interval_s == 10.0
    p.update(45.5)
    assert p.interval_s == 10.0
    for _ in range(10):
        p.update(42.0)
    assert p.interval_s == 1.0
    p.update(None)                       # no reading: unchanged
    assert p.interval_s == 1.0


def test_pacer_never_goes_faster_than_its_minimum():
    p = Pacer(limit_c=50.0, min_interval_s=2.0)
    assert p.rungs[0] == 2.0
    for _ in range(5):
        p.update(30.0)
    assert p.interval_s == 2.0


def test_camera_section_reads_orient_from_settings(tmp_path):
    d = tmp_path / "robots" / "eyes"
    (d / "software").mkdir(parents=True)
    (d / "software" / "glasses.json").write_text(json.dumps({"orient": "vflip"}))
    (d / "robot.toml").write_text('id = "eyes"\n[studio]\nadapter = "design"\n'
                                  '[camera]\nurl = "http://eyes.local/"\nsettings = "software/glasses.json"\n')
    (tmp_path / "robots" / "plain").mkdir()
    (tmp_path / "robots" / "plain" / "robot.toml").write_text('id = "plain"\n[studio]\nadapter = "design"\n')
    cams = {r["id"]: r["camera"] for r in discover_robots(tmp_path)}
    assert cams["plain"] is None
    assert cams["eyes"] == {"url": "http://eyes.local", "orient": "vflip", "limit_c": 50.0, "min_interval_s": 1.0}
    assert camera_config(d, {"url": "http://x", "orient": "sideways"})["orient"] == "none"
