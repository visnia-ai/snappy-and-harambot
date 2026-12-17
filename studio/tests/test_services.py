"""Background programs from robot.toml's [[studio.services]] (studio/services.py)."""

from __future__ import annotations

import socket
import time

import pytest

from studio import services as svc
from studio.robot import discover_robots, robot_toml
from studio.services import Services

# A service with a panel: --info prints it (and counts the runs), --hello is its action, --broken fails.
PROGRAM = """import json, pathlib, sys
if "--info" in sys.argv:
    runs = pathlib.Path("runs")
    runs.write_text(str(int(runs.read_text()) + 1 if runs.exists() else 1))
    print(json.dumps({"title": "Pairing", "lines": ["Scan this"], "qr": {"modules": ["101", "010", "101"]},
                      "copy": {"label": "Copy code", "text": "secret"},
                      "actions": [{"id": "hello", "label": "Say hello", "args": ["--hello", "there"]}]}))
elif "--hello" in sys.argv:
    print("open https://example.invalid/" + sys.argv[-1])
elif "--broken" in sys.argv:
    sys.exit("no pairing secret")
"""


def _robot(tmp_path, services: str):
    (tmp_path / "robots" / "bot").mkdir(parents=True)
    (tmp_path / "robots" / "bot" / "robot.toml").write_text(
        f'id = "bot"\nname = "Bot"\n[studio]\nadapter = "design"\n{services}')
    return tmp_path / "robots" / "bot"


def test_services_are_read_with_paths_from_the_robot_folder(tmp_path):
    here = _robot(tmp_path, '[[studio.services]]\nname = "Bridge"\nrun = "ios/bridge.py"\nport = 8771\n'
                            '[[studio.services]]\nname = "no run"\n')
    r = robot_toml(here / "robot.toml")
    assert r["services"] == [{"name": "Bridge", "run": str((here / "ios" / "bridge.py").resolve()), "args": [],
                              "cwd": str(here.resolve()), "port": 8771, "info": None}]
    assert discover_robots(tmp_path)[0]["services"] == r["services"]
    assert robot_toml(tmp_path / "robots" / "bot" / "missing.toml") == {}


def test_robots_without_services_have_none(tmp_path):
    here = _robot(tmp_path, "")
    assert robot_toml(here / "robot.toml")["services"] == []


def test_started_with_studio_and_stopped_with_it(tmp_path):
    here = _robot(tmp_path, '[[studio.services]]\nrun = "loop.py"\nargs = ["started"]\n')
    (here / "loop.py").write_text("import pathlib, sys, time\npathlib.Path(sys.argv[1]).touch()\ntime.sleep(60)\n")
    services = Services()
    services.start(discover_robots(tmp_path))
    try:
        assert len(services.running) == 1
        proc = services.running[0][1]
        deadline = time.monotonic() + 10
        while not (here / "started").exists() and time.monotonic() < deadline:  # ran in the robot's folder
            time.sleep(0.05)
        assert (here / "started").exists()
    finally:
        services.stop()
    assert proc.poll() is not None and services.running == []


def test_a_port_already_in_use_means_it_runs_already(tmp_path):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        here = _robot(tmp_path, f'[[studio.services]]\nrun = "loop.py"\nport = {port}\n')
        (here / "loop.py").write_text("raise SystemExit('should not start')\n")
        services = Services()
        services.start(discover_robots(tmp_path))
        assert services.running == []


def test_a_missing_program_is_skipped(tmp_path):
    _robot(tmp_path, '[[studio.services]]\nrun = "gone.py"\n')
    services = Services()
    services.start(discover_robots(tmp_path))
    assert services.running == []


def _panel_service(tmp_path, info=("--info",)):
    here = _robot(tmp_path, '[[studio.services]]\nname = "Bridge"\nrun = "svc.py"\n'
                            f'info = {list(info)!r}\n'.replace("'", '"'))
    (here / "svc.py").write_text(PROGRAM)
    return here, robot_toml(here / "robot.toml")["services"][0]


@pytest.fixture(autouse=True)
def _fresh_panels():
    svc._panels.clear()
    yield
    svc._panels.clear()


def test_a_panel_is_the_program_s_json_and_is_reused_briefly(tmp_path, monkeypatch):
    here, service = _panel_service(tmp_path)
    assert service["info"] == ["--info"]
    first = svc.panel(service)
    assert first["title"] == "Pairing" and first["qr"]["modules"] == ["101", "010", "101"]
    assert svc.panel(service) == first and (here / "runs").read_text() == "1"  # polling pages share one run
    monkeypatch.setattr(svc, "INFO_TTL", 0)
    svc.panel(service)
    assert (here / "runs").read_text() == "2"


def test_a_failing_panel_says_why(tmp_path):
    _, service = _panel_service(tmp_path, info=("--broken",))
    assert svc.panel(service) == {"error": "Bridge: no pairing secret"}


def test_an_action_runs_the_program_with_its_args_and_returns_what_it_printed(tmp_path):
    _, service = _panel_service(tmp_path)
    result = svc.run_action(service, "hello")
    assert result == {"running": False, "exit": 0, "output": "open https://example.invalid/there"}
    with pytest.raises(KeyError):
        svc.run_action(service, "rm-rf")  # only what the panel offers


def test_panel_and_actions_only_for_the_page_on_this_machine(tiny_repo, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import studio.server as server
    from studio.registry import Registry

    other = tiny_repo / "robots" / "other"
    with (other / "robot.toml").open("a") as settings:
        settings.write('\n[[studio.services]]\nname = "Bridge"\nrun = "svc.py"\ninfo = ["--info"]\n')
    (other / "svc.py").write_text(PROGRAM)
    monkeypatch.setattr(server, "REGISTRY", Registry(root=tiny_repo, initial="tiny"))
    origin = "http://127.0.0.1:8769"
    local = TestClient(server.app, base_url=origin, client=("127.0.0.1", 50000))
    remote = TestClient(server.app, base_url=origin, client=("192.0.2.4", 50000))

    [mine] = local.get("/api/r/other/services").json()
    assert mine["name"] == "Bridge" and mine["local"] is True and mine["panel"]["copy"]["text"] == "secret"
    [theirs] = remote.get("/api/r/other/services").json()
    assert theirs["local"] is False and "panel" not in theirs  # the pairing code stays on this machine
    assert local.get("/api/r/tiny/services").json() == []

    action = "/api/r/other/services/0/actions/hello"
    assert local.post(action).status_code == 403  # no Origin: not from the Studio page
    assert local.post(action, headers={"Origin": "http://elsewhere.example"}).status_code == 403
    assert remote.post(action, headers={"Origin": origin}).status_code == 403
    assert local.post("/api/r/other/services/1/actions/hello", headers={"Origin": origin}).status_code == 404
    assert local.post("/api/r/other/services/0/actions/nope", headers={"Origin": origin}).status_code == 409
    done = local.post(action, headers={"Origin": origin})
    assert done.status_code == 200 and done.json()["output"] == "open https://example.invalid/there"
