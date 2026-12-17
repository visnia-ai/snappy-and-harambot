"""The robot-scoped routes of the one studio process, against the tiny repository (conftest.py): robots, model,
checks (the report, pictures, a re-run with a stand-in for checks.run) and build (docs, files, BOM)."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import studio.server as server  # noqa: E402
from studio import hardware_status  # noqa: E402
from studio.checks_view import ChecksStore  # noqa: E402
from studio.registry import Registry  # noqa: E402


@pytest.fixture
def client(tiny_repo, monkeypatch):
    reg = Registry(root=tiny_repo, initial="tiny")
    monkeypatch.setattr(server, "REGISTRY", reg)
    with TestClient(server.app) as c:
        c.registry = reg
        yield c


def test_robots_and_model(client):
    robots = client.get("/api/robots").json()
    assert [(r["id"], r["initial"]) for r in robots] == [("other", False), ("tiny", True)]
    m = client.get("/api/r/tiny/robot").json()
    assert m["id"] == "tiny" and m["targets"] == [] and m["tasks"] == []
    model = client.get("/api/r/tiny/model").json()
    assert model["nbody"] == 3 and [k["name"] for k in model["keyframes"]] == ["home"]
    assert len(client.get("/api/r/tiny/meshes.bin").content) == model["meshes_bytes"]
    assert client.get("/api/r/tiny/parts").status_code == 404           # no parts export: MuJoCo meshes instead
    assert client.get("/api/r/tiny/runs").json() == []
    assert client.get("/api/r/tiny/train").json()["running"] is False
    assert client.get("/api/robot").json()["id"] == "tiny"               # the old route: the first robot
    assert client.get("/api/r/nope/robot").status_code == 404
    r = client.get("/api/r/other/model")
    assert r.status_code == 503 and "not built yet" in r.json()["detail"]
    assert [x["error"] is not None for x in client.get("/api/robots").json()] == [True, False]


def test_model_websocket(client):
    with client.websocket_connect("/ws/r/tiny/model") as ws:
        msg = json.loads(ws.receive_text())
        assert msg["type"] == "model" and msg["error"] is None and msg["version"]
    with client.websocket_connect("/ws/r/other/model") as ws:
        assert json.loads(ws.receive_text())["type"] == "error"


def test_hardware_disconnect_clears_readings(client, tiny_repo, monkeypatch):
    design = tiny_repo / "robots" / "other"  # the model is deliberately unavailable
    with (design / "robot.toml").open("a") as settings:
        settings.write('\n[hardware_status]\nssh = "robot@other.local"\nprobe = "probe.py"\n')
    (design / "probe.py").write_text("# test probe")
    client.registry.refresh()
    assert [x["id"] for x in client.get("/api/robots").json() if x["hardware_status"]] == ["other"]
    assert client.get("/api/r/tiny/hardware").status_code == 404

    online = b'{"pi":{"state":"online"},"imu":{"state":"online","gyro_rad_s":[0,0,0]},"servos":{"10":{"state":"online"}}}\n'
    outcomes = iter([
        subprocess.CompletedProcess("ssh", 0, online, b""),
        subprocess.CompletedProcess("ssh", 255, b"", b"ssh: Connection timed out"),
        subprocess.CompletedProcess("ssh", 124, b'{"pi":{"state":"online"}}\n', b""),
    ])
    monkeypatch.setattr(hardware_status, "CACHE_SECONDS", 0)
    monkeypatch.setattr(hardware_status.subprocess, "run", lambda *a, **kw: next(outcomes))

    url = "/api/r/other/hardware"
    first = client.get(url)
    assert first.headers["cache-control"] == "no-store"
    assert first.json()["servos"]["10"]["state"] == "online"
    disconnected = client.get(url).json()
    assert disconnected["pi"]["state"] == "disconnected"
    assert disconnected["last_seen_at"] == first.json()["checked_at"]
    assert disconnected["imu"] == {"state": "unavailable"}
    assert disconnected["servos"] == {}
    recovering = client.get(url).json()
    assert recovering["pi"]["state"] == "online"
    assert recovering["imu"] == {"state": "unavailable"}
    assert not client.registry.loaded("other")


def test_pi_shutdown_from_local_studio(client, tiny_repo, monkeypatch):
    design = tiny_repo / "robots" / "other"
    with (design / "robot.toml").open("a") as settings:
        settings.write(
            '\n[hardware_status]\nssh = "robot@other.local"\nprobe = "probe.py"\nshutdown = true\n'
        )
    (design / "probe.py").write_text("# test probe")
    client.registry.refresh()

    calls = []
    shutdown_results = iter([0, 255])

    def fake_ssh(argv, **_options):
        if argv[-1] == hardware_status.SHUTDOWN_COMMAND:
            calls.append(argv)
            return subprocess.CompletedProcess(argv, next(shutdown_results), b"", b"")
        return subprocess.CompletedProcess(argv, 0, b'{"pi":{"state":"online"}}\n', b"")

    monkeypatch.setattr(hardware_status.subprocess, "run", fake_ssh)
    origin = "http://127.0.0.1:8769"
    local = TestClient(server.app, base_url=origin, client=("127.0.0.1", 50000))
    remote = TestClient(server.app, base_url=origin, client=("192.0.2.4", 50000))
    nonlocal_host = TestClient(server.app, base_url="http://studio.example", client=("127.0.0.1", 50000))
    hardware = "/api/r/other/hardware"
    url = f"{hardware}/shutdown"
    assert local.get(hardware).json()["can_shutdown"] is True
    assert remote.get(hardware).json()["can_shutdown"] is False
    assert local.get(url).status_code in (404, 405)  # the built web app has a static catch-all
    assert local.post(url).status_code == 403
    assert local.post(url, headers={"Origin": "http://elsewhere.example"}).status_code == 403
    assert remote.post(url, headers={"Origin": origin}).status_code == 403
    assert nonlocal_host.post(url, headers={"Origin": "http://studio.example"}).status_code == 403
    assert local.post("/api/r/tiny/hardware/shutdown", headers={"Origin": origin}).status_code == 404
    assert not calls

    response = local.post(url, headers={"Origin": origin})
    assert response.status_code == 202
    assert response.json() == {"state": "scheduled"}
    assert calls[0][-2] == "robot@other.local"
    assert "/usr/sbin/shutdown -h now" in calls[0][-1]
    assert local.post(url, headers={"Origin": origin}).status_code == 502


def test_checks_report(client):
    s = client.get("/api/r/tiny/checks").json()
    assert s["available"] and s["dir"] == "robots/tiny/out/checks"
    assert s["names"] == ["spec", "fasteners", "holes", "pictures"]
    res = s["report"]["results"]
    assert res["fasteners"]["counts"] == {"fail": 1, "warn": 1, "info": 0}
    f = res["fasteners"]["findings"][0]
    assert f["id"] == "fasteners:0" and f["link"] == "base_link" and f["point"] == [10.0, -5.0, 2.0]   # passed on
    assert res["holes"]["findings"][0]["frame"] == "world"
    assert [p["path"] for p in s["pictures"]] == ["assembly.png", "parts/base_link__chassis.png"]
    assert client.get("/api/r/tiny/checks/pictures/parts/base_link__chassis.png").content.startswith(b"\x89PNG")
    assert client.get("/api/r/tiny/checks/pictures/../report.json").status_code in (400, 404)
    assert client.get("/api/r/tiny/checks/pictures/nothing.png").status_code == 404
    assert client.get("/api/r/other/checks").json()["report"] is None


def _wait(client, seconds=20):
    t = time.time()
    while time.time() - t < seconds:
        s = client.get("/api/r/tiny/checks").json()
        if s["job"] and not s["job"]["running"]:
            return s
        time.sleep(0.1)
    raise AssertionError("the checks run did not end")


def test_rerun_one_check_keeps_the_others_as_earlier(client, tiny_repo):
    client.registry._checks["tiny"] = ChecksStore(client.registry.entry("tiny"), tiny_repo,
                                                  runner=[sys.executable, "-u", str(tiny_repo / "fake_checks.py")])
    client.get("/api/r/tiny/checks")                                     # the first report goes into the archive
    job = client.post("/api/r/tiny/checks/run", json={"only": ["holes"]}).json()
    assert job["running"] and job["command"].endswith("fake_checks.py robots/tiny --quick --only holes")
    assert job["command"].startswith("python ")
    assert client.post("/api/r/tiny/checks/run", json={"only": None}).status_code == 409   # one run at a time
    s = _wait(client)
    assert s["job"]["outcome"] == "passed" and "done" in s["job"]["log"]
    assert list(s["report"]["results"]) == ["holes"]                    # checks.run rewrote the report...
    assert set(s["earlier"]) == {"fasteners"}                           # ...and the other check is kept, dated
    assert s["earlier"]["fasteners"]["time"] == "2026-10-16 10:00"
    assert client.post("/api/r/tiny/checks/run", json={"only": ["nonsense"]}).status_code == 422
    job = client.post("/api/r/tiny/checks/run", json={"only": ["pictures"]}).json()
    assert "--quick" not in job["command"]                              # --quick would leave the pictures out
    _wait(client)


def test_build_docs_files_and_bom(client):
    docs = client.get("/api/r/tiny/build/docs").json()
    assert [(d["path"], d["title"]) for d in docs] == [("README.md", "Tiny robot"), ("docs/notes.md", "Notes")]
    assert "| 1 | 2 |" in client.get("/api/r/tiny/build/doc", params={"path": "docs/notes.md"}).json()["text"]
    assert client.get("/api/r/tiny/build/file", params={"path": "docs/pic.png"}).status_code == 200
    assert client.get("/api/r/tiny/build/file", params={"path": "secret.txt"}).status_code == 400
    assert client.get("/api/r/tiny/build/file", params={"path": "../../../etc/passwd"}).status_code == 400
    assert client.get("/api/r/tiny/build/doc", params={"path": "../other/robot.toml"}).status_code == 400
    bom = client.get("/api/r/tiny/build/bom").json()
    assert bom["priced"] is None and bom["lines"] == [] and not bom["has_parts"]


def test_electronics_from_the_robot_folder_without_loading_its_model(client, tiny_repo):
    """The Electronics tab reads electronics.json beside robot.toml, fresh on each request; a robot whose model is not
    built (`other`) has one too, a robot without one gets a 404 that says what to write, bad JSON a 422."""
    doc = {"summary": "one cell", "components": [{"id": "bat", "label": "Battery", "kind": "power"}],
           "connections": [], "parts": [{"id": "cell", "item": "18650", "qty": 1, "price": 4.5, "shop": "x", "url": ""}]}
    assert client.get("/api/r/other/electronics").status_code == 404
    assert "electronics.json" in client.get("/api/r/tiny/electronics").json()["detail"]
    (tiny_repo / "robots" / "other" / "electronics.json").write_text(json.dumps(doc))
    client.registry.refresh()
    assert client.get("/api/r/other/electronics").json() == doc
    assert not client.registry.loaded("other")                          # its MJCF is missing: never loaded for this
    doc["summary"] = "two cells"                                         # edited: the next request shows it
    (tiny_repo / "robots" / "other" / "electronics.json").write_text(json.dumps(doc))
    assert client.get("/api/r/other/electronics").json()["summary"] == "two cells"
    (tiny_repo / "robots" / "other" / "electronics.json").write_text("{ not json")
    assert client.get("/api/r/other/electronics").status_code == 422
    assert client.get("/api/r/nobody/electronics").status_code == 404


def test_checks_report_with_nan_is_served(client, tiny_repo):
    """A report written before checks.run wrote strict JSON (NaN for a part with no hole) is still served, as null."""
    p = tiny_repo / "robots" / "tiny" / "out" / "checks" / "report.json"
    p.write_text(p.read_text().replace('"summary": {}', '"summary": {"smallest_hole_mm": NaN}', 1))
    r = client.get("/api/r/tiny/checks")
    assert r.status_code == 200
    assert r.json()["report"]["results"]["fasteners"]["summary"] == {"smallest_hole_mm": None}


def test_board_assembly_from_the_bench_electronics_json_names(client, tiny_repo):
    """electronics.json's `bench` names a bench.json (a GLB and pictures, written by the robot's script); the route
    gives its files relative to electronics.json, and the file route serves them, nothing outside the repository."""
    folder = tiny_repo / "robots" / "other"
    doc = {"components": [], "connections": [], "parts": [],
           "bench": {"file": "out/bench/bench.json", "build": "python cad/bench.py", "note": "the crab's bench"}}
    (folder / "electronics.json").write_text(json.dumps(doc))
    client.registry.refresh()
    r = client.get("/api/r/other/electronics/bench")
    assert r.status_code == 404 and "python cad/bench.py" in r.json()["detail"]      # not built yet: says how
    (folder / "out" / "bench").mkdir(parents=True)
    (folder / "out" / "bench" / "bench.json").write_text(json.dumps(
        {"glb": "bench.glb", "pictures": [{"file": "top.png", "caption": "from above"}], "built": "today"}))
    (folder / "out" / "bench" / "bench.glb").write_bytes(b"glTF")
    (folder / "out" / "bench" / "top.png").write_bytes(b"\x89PNG")
    b = client.get("/api/r/other/electronics/bench").json()
    assert b["glb"] == "out/bench/bench.glb" and b["pictures"] == [{"path": "out/bench/top.png", "caption": "from above"}]
    assert b["note"] == "the crab's bench"
    f = client.get("/api/r/other/electronics/file", params={"path": b["glb"]})
    assert f.status_code == 200 and f.content == b"glTF" and f.headers["content-type"] == "model/gltf-binary"
    assert client.get("/api/r/other/electronics/file", params={"path": "electronics.json"}).status_code == 400
    assert client.get("/api/r/other/electronics/file", params={"path": "../../../../etc/x.png"}).status_code == 400
    assert client.get("/api/r/other/electronics/file", params={"path": "out/none.png"}).status_code == 404
    doc.pop("bench")
    (folder / "electronics.json").write_text(json.dumps(doc))
    assert client.get("/api/r/other/electronics/bench").status_code == 404


def test_perfboard_layout_from_the_perfboard_electronics_json_names(client, tiny_repo):
    """electronics.json's `perfboard` names a Perfboard Planner layout (tools/perfboard.html's JSON), served fresh for
    the hub view and listed, with the layout's name, for its board menu; nothing outside the repository."""
    folder = tiny_repo / "robots" / "other"
    doc = {"components": [], "connections": [], "parts": [], "perfboard": "docs/hub.perfboard.json"}
    (folder / "electronics.json").write_text(json.dumps(doc))
    client.registry.refresh()
    r = client.get("/api/r/other/electronics/perfboard")
    assert r.status_code == 404 and "tools/perfboard.html" in r.json()["detail"]      # not saved yet: says how
    assert client.get("/api/perfboards").json() == []
    (folder / "docs").mkdir()
    layout = {"version": 1, "name": "other hub", "board": {"cols": 33, "rows": 26, "pitch": 2.0}, "items": []}
    (folder / "docs" / "hub.perfboard.json").write_text(json.dumps(layout))
    assert client.get("/api/r/other/electronics/perfboard").json() == layout
    assert client.get("/api/perfboards").json() == [{"rid": "other", "robot": "Another", "label": "other hub"}]
    (folder / "docs" / "hub.assembly.json").write_text(json.dumps({"parts": [], "cables": []}))
    doc["perfboard"] = {"layout": "docs/hub.perfboard.json", "assembly": "docs/hub.assembly.json"}
    (folder / "electronics.json").write_text(json.dumps(doc))
    assert client.get("/api/r/other/electronics/perfboard").json() == {**layout, "assembly": {"parts": [], "cables": []}}
    assert client.get("/api/perfboards").json()[0]["label"] == "other hub"
    doc["perfboard"] = "../../../outside.json"
    (folder / "electronics.json").write_text(json.dumps(doc))
    assert client.get("/api/r/other/electronics/perfboard").status_code == 404
    assert client.get("/api/perfboards").json() == []


def test_hardware_address_from_personal_settings(client, tiny_repo, monkeypatch, tmp_path):
    """A robot whose robot.toml names no SSH address takes it from ~/.config/robotics/hardware.toml (the person's,
    hardware_status.PERSONAL); without one the tab is told where to put it, and shutdown is refused."""
    design = tiny_repo / "robots" / "other"
    with (design / "robot.toml").open("a") as settings:
        settings.write('\n[hardware_status]\nprobe = "probe.py"\nshutdown = true\n')
    (design / "probe.py").write_text("# test probe")
    client.registry.refresh()
    personal = tmp_path / "hardware.toml"
    monkeypatch.setattr(hardware_status, "PERSONAL", personal)
    got = client.get("/api/r/other/hardware").json()
    assert got["pi"]["state"] == "unavailable" and str(personal) in got["pi"]["detail"] and got["can_shutdown"] is False
    origin = "http://testserver"
    assert client.post("/api/r/other/hardware/shutdown", headers={"Origin": origin}).status_code == 404
    personal.write_text('[other]\nssh = "me@pi.example"\n')
    seen = []
    monkeypatch.setattr(hardware_status, "CACHE_SECONDS", 0)
    monkeypatch.setattr(hardware_status.subprocess, "run",
                        lambda argv, **kw: seen.append(argv) or subprocess.CompletedProcess(argv, 0, b"", b""))
    client.get("/api/r/other/hardware")
    assert seen and "me@pi.example" in seen[-1]
