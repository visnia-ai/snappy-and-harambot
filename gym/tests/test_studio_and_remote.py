"""robogym's pieces for Robot Studio (live stream, run metrics) and GPU profiles: no robot, no network needed."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robogym.remote import Profile, Remote, load_profile
from robogym.stream import Stream, row_size


def test_stream_layout(tmp_path):
    """stream.json + stream.bin as Robot Studio reads them: qpos, command (3), episode time, last fall."""
    s = Stream(tmp_path, n_envs=3, nq=4)
    meta = json.loads((tmp_path / "stream.json").read_text())
    assert meta == {"n_envs": 3, "nq": 4, "row_size": row_size(4)} and row_size(4) == 9
    qpos = np.arange(5 * 4, dtype=float).reshape(5, 4)       # a batch of 5 worlds: only the first 3 are streamed
    command = np.tile([0.1, -0.2, 0.3], (5, 1))
    s.write(qpos, command, np.full(5, 1.5), np.array([False, True, False, False, False]))
    rows = np.fromfile(tmp_path / "stream.bin", dtype=np.float64).reshape(3, 9)
    assert np.array_equal(rows[:, :4], qpos[:3])
    assert np.allclose(rows[:, 4:7], [0.1, -0.2, 0.3]) and np.allclose(rows[:, 7], 1.5)
    assert rows[1, 8] > 0 and rows[0, 8] == 0 and rows[2, 8] == 0   # only world 1 fell


def test_profiles(tmp_path, monkeypatch):
    cfg = tmp_path / "remote.toml"
    cfg.write_text('default = "a"\n[profiles.a]\nhost = "h"\nroot = "/r"\ngpus = [4, 5]\n'
                   '[profiles.b]\nhost = "h2"\nroot = "/r2"\ngpus = [3]\nenv = "prebuilt"\nlayout = "gym"\n')
    monkeypatch.delenv("ROBOTICS_REMOTE", raising=False)
    a = load_profile(config=cfg)
    assert (a.name, a.host, a.gpus, a.env, a.layout, a.python) == ("a", "h", [4, 5], "uv-sync", "workspace", "/r/.venv/bin/python")
    monkeypatch.setenv("ROBOTICS_REMOTE", "b")
    assert load_profile(config=cfg).name == "b"
    with pytest.raises(SystemExit):
        load_profile("missing", config=cfg)
    with pytest.raises(SystemExit):
        load_profile(config=tmp_path / "none.toml")
    with pytest.raises(ValueError):
        Profile("x", "h", "/r", gpus=[])                     # a profile must say which GPUs are yours
    with pytest.raises(ValueError):
        Profile("x", "h", "/r", gpus=[0], env="conda")


def test_pick_gpu_refuses_others(monkeypatch):
    """A GPU outside your profile is refused before anything touches the server."""
    rem = Remote(Profile("a", "h", "/r", gpus=[4, 5]))
    monkeypatch.setattr(rem, "gpus", lambda: [{"index": 4, "used": 9000, "util": 50}, {"index": 5, "used": 100, "util": 0}])
    assert rem.pick_gpu("auto") == 5                        # the least used of yours
    assert rem.pick_gpu("4") == 4
    with pytest.raises(SystemExit):
        rem.pick_gpu("3")


def test_a_run_is_pinned_to_its_gpu_by_uuid(monkeypatch):
    """CUDA numbers only the GPUs it can open: with one faulted (GPU 3, seen 2026-11-03), CUDA_VISIBLE_DEVICES=5
    was nvidia-smi's GPU 6, someone else's. A run gets its GPU's UUID instead."""
    rem = Remote(Profile("a", "h", "/r", gpus=[4, 5]))
    sent = []

    def ssh(cmd, **kw):
        sent.append(cmd)
        if "--query-gpu=uuid" in cmd:
            return "Unable to determine the device handle for GPU3: 0000:5D:00.0: Unknown Error\nGPU-45f0-5\n"
        if cmd.startswith("mkdir -p"):
            return "4242\n"
        return ""
    monkeypatch.setattr(rem, "ssh", ssh)
    monkeypatch.setattr(rem, "whoami", lambda: "me")
    rec = rem.launch("x", "gym", "{python} -m robogym.cli check", gpu=5)
    assert rec["gpu"] == 5 and rec["pid"] == 4242
    start = next(c for c in sent if c.startswith("mkdir -p"))
    assert "CUDA_VISIBLE_DEVICES=GPU-45f0-5" in start and "CUDA_VISIBLE_DEVICES=5 " not in start
    assert any("nvidia-smi -i 5 --query-gpu=uuid" in c for c in sent)


def test_run_metrics_for_studio(tmp_path):
    """history.json becomes the Training tab's series (SB3-style tags), keyed by environment steps."""
    pytest.importorskip("studio")
    from robogym.studio_adapter import RobogymRuns

    run = tmp_path / "r"
    run.mkdir()
    history = [{"it": 1, "steps": 1000, "sps": 5000, "ret": 1.5, "length_s": 2.0, "fall_rate": 0.5, "kl": 0.01,
                "std": 0.7, "term/track_velocity": 0.3},
               {"it": 2, "steps": 2000, "sps": 5100, "ret": 2.5, "length_s": 4.0, "fall_rate": 0.25, "kl": 0.02,
                "std": 0.6, "term/track_velocity": 0.5, "eval": {"forward": 0.9}, "eval_falls": 0}]
    (run / "history.json").write_text(json.dumps(history))
    robot = SimpleNamespace(rg=SimpleNamespace(dt=0.02), manifest_path=tmp_path / "m.toml", also=set())
    m = RobogymRuns(robot).metrics(run)
    assert m["rollout/ep_rew_mean"] == [[1000, 2000], [1.5, 2.5]]
    assert m["rollout/ep_len_mean"] == [[1000, 2000], [100.0, 200.0]]           # in control steps
    assert m["reward_terms/track_velocity"][1] == [0.3, 0.5]
    assert m["train/approx_kl"][1] == [0.01, 0.02] and m["eval/tracking forward"] == [[2000], [0.9]]


def test_tasks_a_robot_cannot_run_are_left_out():
    """A task needs what it tracks or poses in (robogym.tasks.unmet_needs): a crab has no get-up reference or sit pose,
    so Studio must not offer it Mico's get-up or posture tasks."""
    from robogym.tasks import load_task, unmet_needs

    getup, posture, walk = load_task("getup-biped"), load_task("posture-biped"), load_task("walk-v3")
    assert unmet_needs(walk, {}, set()) == []
    assert unmet_needs(getup, {}, set()) == ["reference motion 'getup' ([references.getup] in the manifest)",
                                             "keyframe 'sit'"]                 # it also starts some episodes sitting
    assert unmet_needs(getup, {"getup": {}}, {"sit"}) == []
    assert unmet_needs(posture, {}, set()) == ["keyframe 'sit'"]
    assert unmet_needs(posture, {}, {"sit"}) == []


def test_live_session_starts_for_a_robot_without_mico_s_references(tmp_path, monkeypatch):
    """The broken Policies tab (2026-10-19): the live session built its first env from the alphabetically first task in
    gym/tasks, getup-biped since Phase 4, and every robot without a get-up reference failed before its own policy
    loaded. The first task must be one the robot runs, its own trained task first."""
    import shutil

    import robogym.studio_adapter as sa
    from studio.live import LiveSession

    fixtures = Path(__file__).parent / "fixtures"
    for f in ("tiny_biped.toml", "tiny_biped.xml"):
        shutil.copy(fixtures / f, tmp_path / f)
    (tmp_path / "robot.toml").write_text('id = "tiny"\n[gym]\nmanifest = "tiny_biped.toml"\n[studio]\nadapter = "robogym"\n')
    runs = tmp_path / "runs"
    (runs / "tiny-walk").mkdir(parents=True)
    (runs / "tiny-walk" / "config.json").write_text(json.dumps({"task": "walk-v4", "robot": str(tmp_path / "tiny_biped.toml")}))
    monkeypatch.setattr(sa, "REPO", tmp_path)                                 # the manifest path is relative to it
    robot = sa.RobogymRobot(tmp_path / "robot.toml")
    monkeypatch.setattr(type(robot), "runs_dir", property(lambda self: runs))  # its runs, not gym/runs
    monkeypatch.setattr(robot.run_format, "ours", lambda d: d.parent == runs)
    ids = [t.id for t in robot.tasks]
    assert "getup-biped" not in ids                                            # no [references.getup]
    assert "posture-biped" in ids                                              # its model has a sit keyframe
    assert ids[0] == "walk-v4"                                                 # its own run's task first
    session = LiveSession(robot, store=SimpleNamespace())
    assert session.task == "walk-v4" and session.obs is not None


def _tiny_robot(tmp_path, monkeypatch, task="walk-v4"):
    """The tiny biped as Studio's robogym adapter loads it, with one run of `task` (the live drive starts in it)."""
    import shutil

    import robogym.studio_adapter as sa

    fixtures = Path(__file__).parent / "fixtures"
    for f in ("tiny_biped.toml", "tiny_biped.xml"):
        shutil.copy(fixtures / f, tmp_path / f)
    (tmp_path / "robot.toml").write_text('id = "tiny"\n[gym]\nmanifest = "tiny_biped.toml"\n[studio]\nadapter = "robogym"\n')
    runs = tmp_path / "runs"
    (runs / f"tiny-{task}").mkdir(parents=True)
    (runs / f"tiny-{task}" / "config.json").write_text(json.dumps({"task": task, "robot": str(tmp_path / "tiny_biped.toml")}))
    monkeypatch.setattr(sa, "REPO", tmp_path)
    robot = sa.RobogymRobot(tmp_path / "robot.toml")
    monkeypatch.setattr(type(robot), "runs_dir", property(lambda self: runs))
    monkeypatch.setattr(robot.run_format, "ours", lambda d: d.parent == runs)
    return robot


def test_studio_sees_a_reference_added_while_it_runs(tmp_path, monkeypatch):
    """2026-10-22: a reference motion added to the manifest while Studio ran (barrel_roll2, for a run training on the
    server) was unknown to it until a restart, so the run's policy would not load. The robot is loaded again when its
    manifest changes, and robot.toml's skills are read again when it changes."""
    import os

    robot = _tiny_robot(tmp_path, monkeypatch)
    first = robot.rg
    assert robot.rg is first                                                 # not loaded again on every use
    assert "late" not in first.manifest.get("references", {})
    m = tmp_path / "tiny_biped.toml"
    m.write_text(m.read_text() + '\n[references.late]\nfile = "late_reference.npz"\n')
    os.utime(m, ns=(later := m.stat().st_mtime_ns + 10**9, later))   # (a coarse clock may not tick)
    assert "late" in robot.rg.manifest["references"]
    toml = tmp_path / "robot.toml"                                           # robot.toml's skills too
    assert robot._skills == {}
    toml.write_text(toml.read_text() + 'skills = { walk = "walk-v4" }\n')
    os.utime(toml, ns=(later := toml.stat().st_mtime_ns + 10**9, later))
    assert robot._skills == {"walk": "walk-v4"} and robot.skill_tasks == ["walk-v4"]
    assert robot.skills_sig == "walk=walk-v4"                                # (each live frame carries it: a page with
                                                                             # an older one fetches the manifest again)


def test_live_keys_suit_each_task(tmp_path, monkeypatch):
    """Studio's walk keys ask for the ends of each task's own command ranges (2026-10-21: they took the newest run's
    task's for every policy, so a climb-step run would have set walk-v4's backward key to 0.5 heights/s forward), a
    direction a task never trains has no key, and terrain tasks get a key per band."""
    robot = _tiny_robot(tmp_path, monkeypatch)
    h = robot.rg.home_height
    keys = {(c.label, tuple(c.tasks)): c for c in robot.controls}
    walk = next(c for (label, tasks), c in keys.items() if label == "forward" and "walk-v4" in tasks)
    assert walk.value == round(2.0 * h, 3) and "climb-step" not in walk.tasks
    climb = [c for c in robot.controls if "climb-step" in c.tasks]   # (with any task of the same ranges)
    assert [(c.group, c.label) for c in climb] == [("Walk", "forward"), ("Start on", "steps")]   # no back, side, turn
    assert climb[0].value == round(2.0 * h, 3) and climb[1].send == {"type": "band", "band": 0}
    bands = [c.label for c in robot.controls if c.tasks == ["walk-terrain"] and c.send]
    assert bands == ["flat", "rough", "steps", "ramp 10", "ramp 15"]


def test_live_session_starts_on_a_band_and_holds_a_move(tmp_path, monkeypatch):
    """The terrain keys start the robot where evaluate_terrain does and every reset goes back there; the first frame
    carries the height field; a command outside the task's trained ranges is held to them; the move keys hold a style
    task's move input."""
    import base64

    from robogym.studio_adapter import LiveEnv, RobogymLiveSession
    from robogym.tasks import load_task

    robot = _tiny_robot(tmp_path, monkeypatch, task="climb-step")
    session = RobogymLiveSession(robot, store=SimpleNamespace())
    assert session.task == "climb-step"
    f = session.step()
    t = f["terrain"]
    assert len(base64.b64decode(t["heights"])) == 2 * t["nrow"] * t["ncol"] and "terrain" not in session.step()
    session.set_command([0.0, 0.3, 1.0])                # climb-step trains forward only, 0.5-2 heights/s
    h = robot.rg.home_height
    assert np.allclose(session.env.env.command[0], [0.5 * h, 0.0, 0.0])
    assert session.handle({"type": "band", "band": 0})
    band, b = session.env.env.terrain.bands[0], session.env.env.robot.base_qpos
    assert abs(robot.qpos(session.env)[b] - (band.start_x - 0.15)) < 1e-6
    session.step()
    session.reset()                                     # R, or a fall: back to the band's start
    assert abs(robot.qpos(session.env)[b] - (band.start_x - 0.15)) < 1e-6
    assert "on steps" in session.step()["status"]

    moves = tmp_path / "tiny-moves.toml"
    moves.write_text('name = "tiny-moves"\n[style]\nswitch_s = [4.0, 8.0]\n'
                     '[[style.move]]\nname = "a"\njoint = [{ joints = ["left_hip"], sin1 = 0.2 }]\n'
                     '[[style.move]]\nname = "b"\njoint = [{ joints = ["right_hip"], sin1 = 0.2 }]\n'
                     '[rewards]\nstyle = 1.0\nalive = 0.1\n[params]\nclock_hz = 1.0\nstyle_sigma = 0.05\n')
    session.env = LiveEnv(robot.rg, load_task(str(moves)), False)
    session.handle({"type": "move", "move": 1})
    session.reset()
    assert int(session.env.env.move[0]) == 1 and "move: b" in session.step()["status"]


def test_skills_mode_hands_the_robot_between_policies(tmp_path, monkeypatch):
    """Studio's skills mode for robogym robots: [studio] skills in robot.toml gives the Policies tab one policy per
    skill and a key each; a switch hands the robot from one skill's world to the next where it stands (pose kept), and
    the keys and the frame say which skill is driving."""
    import robogym.studio_adapter as sa
    from robogym.studio_adapter import RobogymLiveSession

    robot = _tiny_robot(tmp_path, monkeypatch)
    robot._skills = {"walk": "walk-v4", "walk too": "walk-v3"}
    assert robot.skill_tasks == ["walk-v4", "walk-v3"]
    keys = {c.label: c for c in robot.controls if c.group == "Skill"}
    assert keys["walk"].keys == [sa.SKILL_KEYS[0]] and keys["walk too"].send == {"type": "skill", "task": "walk-v3"}
    zero = SimpleNamespace(act=lambda obs: np.zeros(robot.rg.n))
    store = SimpleNamespace(task=lambda run: {"r4": "walk-v4", "r3": "walk-v3"}[run],
                            best=lambda run: {"file": "policy.onnx", "label": "it 1"}, load=lambda run, f: zero)
    session = RobogymLiveSession(robot, store)
    assert session.handle({"type": "skills", "runs": {"walk-v4": "r4", "walk-v3": "r3"}})
    for _ in range(10):
        f = session.step()
    assert f["skill"] == "walk" and set(f["skill_runs"]) == {"walk-v4", "walk-v3"}
    before = np.array(f["qpos"])
    assert session.handle({"type": "skill", "task": "walk-v3"})
    after = np.array(session.frame()["qpos"])
    assert np.allclose(before, after)                                  # handed over where it stood
    assert session.step()["skill"] == "walk too" and session.task == "walk-v3"
    session.handle({"type": "skills", "enabled": False})
    assert session.skills is None


def test_skill_switch_a_policy_learned_needs_no_bridge(tmp_path, monkeypatch):
    """A skill whose task trained starts in the posture the robot stands in ([start] states robot_home, or
    pose_of:<task>) takes over at once, as training starts it (the action at zero, its own filter), with no scripted
    bridge; from a walk it stops first. A switch no policy learned still plays the bridge (2026-10-21: the crab's -tr
    fine-tunes)."""
    import robogym.studio_adapter as sa
    from robogym.studio_adapter import RobogymLiveSession

    robot = _tiny_robot(tmp_path, monkeypatch)
    text = (sa.GYM / "tasks" / "walk-v4.toml").read_text().replace('name = "walk-v4"', 'name = "sway"')
    raised = tmp_path / "sway.toml"
    raised.write_text(text + '\n[home]\ntail_sway = 0.6\n[start]\nstates = { home = 0.5, robot_home = 0.5 }\n')
    untrained = tmp_path / "sway-only.toml"
    untrained.write_text(text.replace('name = "sway"', 'name = "sway-only"') + '\n[home]\ntail_sway = 0.6\n')
    robot._skills = {"walk": "walk-v4", "sway": str(raised), "sway only": str(untrained)}
    monkeypatch.setattr(type(robot), "skill_tasks", property(lambda self: list(self._skills.values())))
    robot._bridge = {"first": ["tail_*"]}
    zero = SimpleNamespace(act=lambda obs: np.zeros(robot.rg.n))
    store = SimpleNamespace(task=lambda run: {"w": "walk-v4", "s": str(raised), "o": str(untrained)}[run],
                            best=lambda run: {"file": "policy.onnx", "label": "it 1"}, load=lambda run, f: zero)
    session = RobogymLiveSession(robot, store)
    session.handle({"type": "skills", "runs": {"walk-v4": "w", str(raised): "s", str(untrained): "o"}})
    session.step()
    assert session._trained_from(str(raised), np.asarray(robot.rg.home, float))
    assert not session._trained_from(str(untrained), np.asarray(robot.rg.home, float))
    session.switch(str(raised))                                        # standing: at once
    assert session._bridge is None and session.task == str(raised)
    assert np.allclose(np.asarray(session.env.env.action), 0.0) and session.env._blend == 0
    session.switch("walk-v4")                                          # (back down: walk-v4 never trained it)
    assert session._bridge is not None and session._bridge["label"] == "lowering"
    for _ in range(200):
        session.step()
    assert session.task == "walk-v4"
    session.set_command(np.array([0.2, 0.0, 0.0]))                     # walking: it stops first, then hands over
    session.switch(str(raised))
    assert session._bridge["trained"] and session._bridge["label"] == "stopping"
    for _ in range(int((sa.BRIDGE_SETTLE_S + sa.STANCE_S + sa.BRIDGE_HOLD_S) / robot.rg.dt) + 2):
        session.step()
    assert session._bridge is None and session.task == str(raised)
    assert not np.abs(np.asarray(session.env.env.command)).any()       # it stands a moment, then walks as asked
    for _ in range(int(sa.STILL_S / robot.rg.dt) + 1):
        session.step()
    assert np.asarray(session.env.env.command)[0, 0] > 0 and session._still == 0
    session.switch(str(untrained))                                     # same posture: no bridge either way
    assert session._bridge is None and session.task == str(untrained)


def test_live_topple_and_on_its_back(tmp_path, monkeypatch):
    """Studio's T knocks the robot over (a spin about its forward or left axis and a lift; the B push is sideways only)
    and F lays it on its back where it stands, upside down and still (2026-10-21: to try the get-up in skills mode)."""
    from robogym.studio_adapter import RobogymLiveSession

    robot = _tiny_robot(tmp_path, monkeypatch)
    keys = {c.label: c for c in robot.controls if c.group == "Robot"}
    assert keys["topple"].keys == ["t"] and keys["on its back"].send == {"type": "on_back"}
    zero = SimpleNamespace(act=lambda obs: np.zeros(robot.rg.n))
    store = SimpleNamespace(task=lambda run: "walk-v4", best=lambda run: {"file": "policy.onnx", "label": "it 1"},
                            load=lambda run, f: zero)
    session = RobogymLiveSession(robot, store)
    session.set_policy("tiny-walk-v4", "policy.onnx")
    session.step()
    b = robot.rg.base_dof
    before = np.abs(np.asarray(session.env.env.sim.qvel)[0, b + 3:b + 5]).max()
    assert session.handle({"type": "topple"})
    after = np.abs(np.asarray(session.env.env.sim.qvel)[0, b + 3:b + 5]).max()
    assert after > before + 4.0
    session.reset()
    assert session.handle({"type": "on_back"})
    assert np.asarray(session.env.env.gravity)[0, 2] > 0.9                # upside down
    assert np.abs(np.asarray(session.env.env.sim.qvel)[0]).max() == 0.0


def test_stream_keeps_a_clip_for_remote_replay(tmp_path, monkeypatch):
    """Every step goes into a ring of the last CLIP_S seconds, written whole as stream_clip.bin every CLIP_EVERY_S, so
    Studio can replay a run training on another machine (whose stream.bin it only sees every few seconds)."""
    import robogym.stream as st

    monkeypatch.setattr(st, "CLIP_S", 0.1)
    monkeypatch.setattr(st, "CLIP_EVERY_S", 0.0)
    s = st.Stream(tmp_path, 2, 3, dt=0.02)                    # a ring of 5 steps
    for k in range(7):
        s.write(np.full((2, 3), float(k)), np.zeros((2, 3)), np.full(2, k * 0.02), np.zeros(2, bool))
    meta = json.loads((tmp_path / "stream_clip.json").read_text())
    clip = np.fromfile(tmp_path / "stream_clip.bin", dtype=np.float32).reshape(meta["steps"], 2, meta["row_size"])
    assert meta["steps"] == 5 and meta["dt"] == 0.02
    assert clip[:, 0, 0].tolist() == [2.0, 3.0, 4.0, 5.0, 6.0]          # the last five steps, oldest first


def test_training_env_writes_the_clip(tmp_path, monkeypatch):
    """The path training takes (Env.attach_stream, then steps) writes the stream and its clip (2026-10-21: a NameError
    there crashed every GPU run at its first step; the Stream test alone did not see it)."""
    import robogym.stream as st
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task

    monkeypatch.setattr(st, "CLIP_S", 0.1)
    monkeypatch.setattr(st, "CLIP_EVERY_S", 0.0)
    r = load_robot(str(Path(__file__).parent / "fixtures" / "tiny_biped.toml"), n_variants=1)
    env = Env(r, load_task("walk-biped"), 4)
    env.attach_stream(tmp_path, 2)
    env.reset()
    for _ in range(8):
        env.step(np.zeros((4, r.n)))
    meta = json.loads((tmp_path / "stream_clip.json").read_text())
    assert meta["n_envs"] == 2 and meta["steps"] == round(0.1 / r.dt) and meta["dt"] == r.dt


def test_snappys_skills_have_policies_in_git():
    """Snappy's skills as Studio reads them (2026-12-15: a table added above `skills` took them out of [studio], and
    the December runs, trained from a dated bundle, were hidden: Studio went on playing October's walk): each names a
    task that exists, and a run of it, listed as Snappy's, is let into git."""
    import tomllib

    from robogym.studio_adapter import GYM, REPO, RobogymRuns

    cfg = tomllib.loads((REPO / "robots/crab-hd1910-hang/robot.toml").read_text())
    skills = cfg["studio"]["skills"]
    assert "walk" in skills and "bridge" in cfg["studio"]
    kept = [ln[len("!runs/"):].rstrip("/") for ln in (GYM / ".gitignore").read_text().splitlines()
            if ln.startswith("!runs/") and not ln.startswith("!runs/*")]
    robot = SimpleNamespace(manifest_path=(REPO / cfg["gym"]["manifest"]).resolve(), also=set())
    runs = RobogymRuns(robot)
    assert all((GYM / "tasks" / f"{t}.toml").exists() for t in skills.values())
    have = {runs.task(GYM / "runs" / r) for r in kept if runs.ours(GYM / "runs" / r)}
    assert set(skills.values()) <= have


def test_a_dated_copy_of_the_design_is_the_robots(tmp_path):
    """Runs trained from gym/bundles/<manifest>-<yyyymmdd>/ are listed; another robot's, or a longer name's, are not."""
    from robogym.studio_adapter import GYM, RobogymRuns

    runs = RobogymRuns(SimpleNamespace(manifest_path=(GYM / "robots/crab.toml").resolve(), also=set()))
    for k, (path, ours) in enumerate({"bundles/crab-20261210/crab-7v4.toml": True, "bundles/crab/r1/crab.toml": True,
                                      "bundles/crab-xl-20261210/crab.toml": False, "bundles/mico/r/m.toml": False}.items()):
        d = tmp_path / str(k)
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"robot": path}))
        assert runs.ours(d) is ours, path
