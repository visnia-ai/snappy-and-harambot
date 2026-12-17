"""The studio adapter (mico/studio_adapter.py) against Robot Studio's interface. Needs `uv run --group studio`."""

import numpy as np
import pytest

pytest.importorskip("studio.robot")

from studio.robot import Robot  # noqa: E402

from mico.env import MicoWalkEnv  # noqa: E402
from mico.studio_adapter import MicoRobot  # noqa: E402


@pytest.fixture(scope="module")
def robot():
    return MicoRobot()


def test_manifest(robot):
    assert isinstance(robot, Robot)
    m = robot.manifest()
    assert [t["id"] for t in m["tasks"]] == ["walk", "run", "getup", "posture", "somersault", "knuckle_walk", "reverse_somersault", "recovery", "dance", "chest_beat", "kick", "pushup", "rollerblade"]
    assert m["default_target"] in {t["id"] for t in m["targets"]}
    assert len(m["command"]["labels"]) == len(m["command"]["units"]) == 3
    keys = [k for c in m["controls"] for k in c["keys"]]
    assert len(keys) == len(set(keys)), "a key is bound twice"
    for c in m["controls"]:
        assert (c["axis"] is None) != (c["send"] is None), c
        assert c["axis"] is None or 0 <= c["axis"] < 3
    assert robot.scene_xml.exists()


def test_env_hooks(robot):
    env = robot.make_env("walk", 1.0, False, [0.1, 0.0, 0.0])
    assert isinstance(env, MicoWalkEnv)
    env.reset(seed=0)
    robot.set_command(env, [0.2, 0.0, 0.3])
    assert np.allclose(env.command, [0.2, 0.0, 0.3])
    env.step(np.zeros(env.action_space.shape))
    info = robot.frame_info(env)
    assert len(info["velocity"]) == 3 and len(info["contact"]) == len(robot.contacts)
    assert robot.spaces_env().observation_space.shape == (robot.obs_dim(),)


def test_training_commands(robot):
    remote = str(robot.root / "scripts" / "remote.py")
    assert robot.parse_training_command(["python", "-u", remote, "train", "--name", "a"])[::2] == ("a", "gpu")
    assert robot.parse_training_command(["python", "scripts/remote.py", "follow", "b"])[::2] == ("b", "gpu")
    assert robot.parse_training_command(["python3", "scripts/train.py", "--name", "c"])[::2] == ("c", "cpu")
    assert robot.parse_training_command(["uv", "run", "scripts/train.py", "--name", "d"]) is None


def test_reviewed_policy_defaults_are_optional_and_tolerate_incomplete_files(robot, tmp_path, monkeypatch):
    monkeypatch.setattr(robot, "root", tmp_path)
    robot.runs_dir.mkdir()
    assert robot.manifest()["default_skill_runs"] == {}
    choices = robot.runs_dir / "default_policies.json"
    for text in ('{', '[]', 'null'):
        choices.write_text(text)
        assert robot.manifest()["default_skill_runs"] == {}
    choices.write_text('{"walk":"reviewed_walk","run":null,"unknown":"experiment"}')
    assert robot.manifest()["default_skill_runs"] == {"walk": "reviewed_walk"}


def test_live_terrain_changes_physics_and_survives_reset(robot):
    from mico.studio_adapter import MicoLiveSession
    session=MicoLiveSession(robot,None)
    assert [t['id'] for t in robot.manifest()['terrains']]==['flat','rough','soft','obstacles','tiled']
    from mico.skills import SkillController
    class Zero:
        def act(self, obs): return np.zeros(19)
    session.skills=SkillController(session.env,{"walk":Zero()})
    for terrain in ('rough','soft','obstacles','flat'):
        session.handle({'type':'terrain','terrain':terrain})
        f=session.frame()
        assert f['terrain']['kind']==terrain
        assert f['terrain']['soft'] == (terrain=='soft')
        assert bool(f['terrain'].get('blocks')) == (terrain=='obstacles')
        assert session.env.terrain_kind==terrain
        assert len(f['qpos'])==26
        assert 'terrain' not in session.frame()  # geometry only transmitted once per new scene
        session.reset()
        surface = session.frame()['terrain']
        assert surface['kind']==terrain
        if terrain=='obstacles':
            assert surface['blocks'] != f['terrain']['blocks']
    with pytest.raises(ValueError):session.handle({'type':'terrain','terrain':'typo'})
