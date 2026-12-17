"""Getup and posture in robogym on the tiny fixture robot: start-state banks cached by physics hash, a reference motion
checked against its model, goal inputs, the tracking terms and terminations, the skill evaluation, the device path
against the CPU one (reward terms and observations), BAM vectorised on the CPU against the per-world reference, and
what policy.json records."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from robogym import starts
from robogym.evaluate import _held, evaluate_skill, summarize_skill
from robogym.robot import load_robot
from robogym.sim import BatchSim
from robogym.starts import load_reference, make_fallen, mjcf_hash, pose_bank
from robogym.tasks import TERMS, Env, load_task

FIXTURES = Path(__file__).parent / "fixtures"
TINY = str(FIXTURES / "tiny_biped.toml")


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    """Pose banks go to a folder of the test's own."""
    monkeypatch.setattr(starts, "CACHE", tmp_path / "cache")


def reference_qpos(robot, steps: int = 50) -> np.ndarray:
    """Lying on its back to standing at home, in `steps` control steps (a made-up get-up motion)."""
    b = robot.base_qpos
    lying = robot.settled_qpos.copy()
    lying[b + 2] = 0.04
    lying[b + 3:b + 7] = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0]
    out = []
    for k in range(steps):
        a = 0.5 - 0.5 * math.cos(math.pi * k / (steps - 1))
        q = lying + a * (robot.settled_qpos - lying)
        q[b + 3:b + 7] /= np.linalg.norm(q[b + 3:b + 7])
        out.append(q)
    return np.array(out)


def tiny_with_reference(tmp_path, made_for: str | None = "auto", dt: float | None = None, n_variants: int = 2):
    """The fixture robot with a [references.getup] of its own (written to tmp_path)."""
    plain = load_robot(TINY, n_variants=1)
    tmp_path.mkdir(parents=True, exist_ok=True)
    ref = tmp_path / "getup.npz"
    fields = dict(qpos=reference_qpos(plain), dt=dt or plain.dt)
    if made_for is not None:
        fields["mjcf_sha256"] = mjcf_hash(plain.extras["mjcf"]) if made_for == "auto" else made_for
    np.savez(ref, **fields)
    text = Path(TINY).read_text().replace('mjcf = "tiny_biped.xml"', f'mjcf = "{FIXTURES / "tiny_biped.xml"}"')
    text += f'\n[references.getup]\nfile = "{ref}"\nmake = "the test makes it"\n'
    path = tmp_path / "tiny.toml"
    path.write_text(text)
    return load_robot(str(path), n_variants=n_variants)


def small(task_name: str, worlds: int = 2) -> dict:
    """A task with a small fallen bank and evaluation, for tests."""
    task = load_task(task_name)
    task.setdefault("start", {})["bank_size"] = 16
    for case in task.get("evaluate", {}).get("case", []):
        case["worlds"] = worlds
    return task


# ---------------------------------------------------------------------------------------------- BAM on the CPU
def test_vectorised_bam_matches_the_per_world_reference():
    """Worlds stepped together (BAM's arithmetic over a group, groups on threads) end exactly where stepping them one
    at a time through bam_step_cpu does."""
    robot = load_robot(TINY, n_variants=2)
    rng = np.random.default_rng(1)
    targets = robot.home + 0.4 * rng.normal(size=(15, 6, robot.n))
    fast, slow = BatchSim(robot, 6, nthread=2, seed=4), BatchSim(robot, 6, nthread=2, seed=4)
    assert fast._bam_exec is not None and len(fast._groups) == 2           # two model copies, on two threads
    slow._advance = slow._advance_bam_per_world
    for t in targets:
        fast.step(t)
        slow.step(t)
    assert np.array_equal(fast.state, slow.state) and np.array_equal(fast.touch_peak, slow.touch_peak)
    assert np.array_equal(fast.sens, slow.sens)
    assert np.abs(fast.joint_pos - robot.home).max() > 0.05                # it moved
    fast.close()
    slow.close()


# ---------------------------------------------------------------------------------------------- start states
def test_fallen_bank_is_made_once_per_physics(tmp_path):
    robot = load_robot(TINY, n_variants=1)
    bank = pose_bank(robot, "fallen", make_fallen, n=12, batch=16)
    b, h = robot.base_qpos, robot.home_height
    assert bank.shape == (12, robot.model.nq) and np.isfinite(bank).all()
    assert np.allclose(bank[:, b:b + 2], 0.0)
    up = 1 - 2 * (bank[:, b + 4] ** 2 + bank[:, b + 5] ** 2)
    assert ((up < 0.7) | (bank[:, b + 2] < 0.53 * h)).all()                 # every one of them is down
    files = list((tmp_path / "cache").glob("*.npz"))
    assert len(files) == 1

    def never(*a, **k):
        raise AssertionError("the bank should have come from the cache")

    assert np.array_equal(pose_bank(robot, "fallen", never, n=12, batch=16), bank)
    # the same model simulated another way (a finer time step): another bank
    text = Path(TINY).read_text().replace('mjcf = "tiny_biped.xml"', f'mjcf = "{FIXTURES / "tiny_biped.xml"}"')
    fine = tmp_path / "fine.toml"
    fine.write_text(text.replace("sim_dt = 0.002\ndecimation = 10", "sim_dt = 0.001\ndecimation = 20"))
    other = load_robot(str(fine), n_variants=1)
    assert other.physics_hash != robot.physics_hash and other.model_hash == robot.model_hash
    pose_bank(other, "fallen", make_fallen, n=4, batch=8)
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2


def test_reference_motion_is_checked_against_its_model(tmp_path):
    robot = tiny_with_reference(tmp_path / "ok")
    assert load_reference(robot, "getup").shape == (50, robot.model.nq)
    with pytest.raises(ValueError, match="made for model 0123456789abcdef"):
        load_reference(tiny_with_reference(tmp_path / "other", made_for="0123456789abcdef"), "getup")
    with pytest.raises(ValueError, match="no mjcf_sha256 recorded"):
        load_reference(tiny_with_reference(tmp_path / "unstamped", made_for=None), "getup")
    with pytest.raises(ValueError, match="s per step"):
        load_reference(tiny_with_reference(tmp_path / "rate", dt=0.01), "getup")
    with pytest.raises(ValueError, match="no reference motion 'sit'"):
        load_reference(robot, "sit")


def test_actions_can_move_around_the_reference(tmp_path):
    """[reference] act_on_reference: the joint targets are the reference's angles lead_s ahead plus the scaled action,
    so a policy that outputs nothing plays the reference open-loop (2026-10-21: the crab's scripted backflip)."""
    robot = tiny_with_reference(tmp_path)
    task = small("getup-biped")
    task["reference"] = dict(task["reference"], act_on_reference=True, lead_s=0.04)
    task["action"] = {"scale": 1.0, "clip": 4.0, "filter": 1.0}
    env = Env(robot, task, 4, seed=1, evaluate=True)
    ref = load_reference(robot, "getup")
    k = 10
    env.reset_to(np.tile(ref[k], (4, 1)), ref_t=k * robot.dt)
    sent = []
    env.sim.step = lambda target: sent.append(np.asarray(target).copy())   # (the targets the servos get)
    env.step(np.zeros((4, robot.n)))
    lead = int(round(0.04 / robot.dt))
    assert np.allclose(sent[0], ref[k + lead][robot.qpos_adr])                  # the reference, 0.04 s ahead

    # a standing start is where a get-up's reference ends, or with home_at_start where a flip's begins
    assert np.allclose(Env(robot, small("getup-biped"), 4, evaluate=True).starts.sample(np.ones(4, bool))[3], env.ref_duration)
    task["reference"]["home_at_start"] = True
    assert np.allclose(Env(robot, task, 4, evaluate=True).starts.sample(np.ones(4, bool))[3], 0.0)


def test_getup_starts_tracks_and_strays(tmp_path):
    robot = tiny_with_reference(tmp_path)
    task = small("getup-biped")
    task["reference"]["grace_s"] = 0.1                                       # the made-up reference lasts 1 s
    env = Env(robot, task, 32, seed=2)
    n = robot.n
    assert env.obs_dim == 9 + 3 * n + 2 + 1 and env.obs_layout[-1] == ["reference_progress", 1]
    obs = env.reset()
    duration = (50 - 1) * robot.dt
    assert np.isclose(env.ref_duration, duration)
    assert ((env.ref_t >= 0) & (env.ref_t <= duration + 1e-9)).all()
    assert np.allclose(obs[:, -1], np.minimum(env.ref_t / duration, 1.0), atol=1e-6)
    assert len(set(np.round(env.ref_t, 3))) > 3                               # from the start, the end and between
    assert np.allclose(env.action_scale, 2.0) and env.action_clip == 1.0

    ref = load_reference(robot, "getup")
    k = 20
    env.reset_to(np.tile(ref[k], (32, 1)), ref_t=k * robot.dt)
    for name in ("track_pose", "track_height", "track_orientation"):
        assert np.allclose(TERMS[name](env), 1.0, atol=1e-6), name
    env.sim.set_state(None, np.tile(ref[-1], (32, 1)))                        # standing, where it should lie
    env._read()
    assert TERMS["track_height"](env).max() < 0.5
    env.ref_t[:] = 0.05                                                       # inside the grace time: carry on
    assert not env._terminated().any()
    env.ref_t[:] = 0.3                                                        # past it, still lying: strayed
    assert env._terminated().all()
    env.ref_t[:] = 0.98                                                       # the reference's end: standing
    assert not env._terminated().any()
    for _ in range(5):
        obs, reward, terminated, truncated = env.step(np.zeros((32, n)))
    assert np.isfinite(obs).all() and np.isfinite(reward).all()


def test_posture_goal_input_switches_holds_and_the_head_ends_it(tmp_path):
    robot = load_robot(TINY, n_variants=1)
    task = small("posture-biped")
    task["goals"]["switch_s"] = [0.1, 0.2]
    env = Env(robot, task, 8, seed=3)
    assert env.obs_layout[-1] == ["goal_index", 1] and env.goal_names == ["home", "sit"]
    obs = env.reset()
    assert np.array_equal(obs[:, -1], env.goal)
    before = env.goal.copy()
    switched = np.zeros(8, bool)
    for _ in range(15):
        obs, *_ = env.step(np.zeros((8, robot.n)))
        switched |= env.goal != before
    assert switched.any() and np.array_equal(obs[:, -1], env.goal)
    env.set_goal(1)
    for _ in range(15):
        obs, *_ = env.step(np.zeros((8, robot.n)))
    assert (env.goal == 1).all() and (obs[:, -1] == 1).all()
    sit = robot.poses["sit"]
    env.reset_to(np.tile(sit, (8, 1)), goal=1)
    for name in ("goal_pose", "goal_height", "goal_orientation"):
        assert np.allclose(TERMS[name](env), 1.0, atol=1e-6), name
    # face down on the floor: the head touches it, and that ends a posture episode
    b = robot.base_qpos
    down = robot.settled_qpos.copy()
    down[b + 2] = 0.03
    down[b + 3:b + 7] = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0]   # face (-y) turned to the floor
    env.reset_to(np.tile(down, (8, 1)), goal=0)
    env.sim.step(np.tile(robot.home, (8, 1)))
    env._read()
    assert env.sim.floor_contact("head").all()
    env.term_cfg["max_tilt_deg"] = 180.0                                      # not the tilt: the head alone
    assert env._terminated().all()
    env.reset_to(np.tile(robot.settled_qpos, (8, 1)), goal=0)
    env.sim.step(np.tile(robot.home, (8, 1)))
    env._read()
    assert not env.sim.floor_contact("head").any() and not env._terminated().any()


# ---------------------------------------------------------------------------------------------- evaluation
def test_success_is_a_state_held_and_a_relapse_is_a_fall():
    cond = np.zeros((10, 3), bool)
    cond[2:6, 0] = True                     # held 4 steps from step 2
    cond[1:3, 1] = cond[5:9, 1] = True      # too short, then held from step 5
    assert _held(cond, 3).tolist() == [4, 7, -1]

    class R:
        home_height, base_qpos, robot = 0.2, 0, None
        joints, feet = ["a"], ["f"]
        rated_nm, stall_nm, noload_rad_s = np.array([0.1]), np.array([0.5]), np.array([10.0])
        poses, model_hash, name, mass = {}, "x", "r", 1.0

    T, dt = 40, 0.02
    up = np.ones((T, 2))
    height = np.full((T, 2), 0.2)
    up[:10] = 0.0                           # both start lying down, get up at step 10
    height[:10] = 0.05
    up[30:, 1] = 0.0                        # the second goes down again
    feet, speed = np.ones((T, 2), bool), np.zeros((T, 2))
    tq = np.full((T, 2, 1), 0.05)
    case = [dict(label="up", start="fallen", success="standing", worlds=2, goal_name=None)]
    task = {"name": "t", "evaluate": {"hold_s": 0.1, "falls": "relapse"}}
    rep = summarize_skill(R, task, case, T * dt, dt, up, height, speed, feet, np.zeros((T, 2)),
                          np.zeros((T, 2), bool), tq, np.zeros((T, 2, 1)), np.ones((T, 2, 1), bool),
                          np.zeros((T, 2, 1)), np.zeros((T, 2)))
    c = rep["cases"][0]
    assert c["success_rate"] == 1.0 and c["falls"] == 1 and c["at_end"] == 0.5
    assert c["time_to_success_s"] == pytest.approx(15 * dt)                  # standing from step 10, held 5 steps
    assert rep["worst_rms_over_rated"] == pytest.approx(0.5) and rep["commands"][0]["tracking"] == 1.0


def test_skill_evaluation_runs_its_cases(tmp_path):
    robot = load_robot(TINY, n_variants=1)
    task = small("posture-biped", worlds=2)
    report = evaluate_skill(robot, task, lambda obs: np.zeros((len(obs), robot.n), np.float32), seconds=1.0)
    assert [c["label"] for c in report["cases"]] == ["sit down", "stand up"]
    assert report["kind"] == "skill" and report["worlds"] == 4 and len(report["joints"]) == robot.n
    assert all(0.0 <= c["success_rate"] <= 1.0 for c in report["cases"])
    # holding home: it never sits; standing up from the splayed crouch is a matter of the servos
    assert report["cases"][0]["success_rate"] == 0.0


def test_policy_json_records_the_task_interface(tmp_path):
    import torch

    from robogym.ppo import ActorCritic, export

    robot = load_robot(TINY, n_variants=1)
    task = small("posture-biped")
    env = Env(robot, task, 2)
    model = ActorCritic(env.obs_dim, env.act_dim)
    export(model, robot, task, tmp_path, env.obs_dim, env)
    meta = json.loads((tmp_path / "policy.json").read_text())
    assert sum(k for _, k in meta["observation"]) == env.obs_dim
    assert meta["observation"][-1] == ["goal_index", 1] and meta["goals"] == ["home", "sit"]
    assert meta["action_scale"] == 1.5 and meta["network_output_clip"] == 1.0 and meta["action_filter"] == 1.0
    import onnxruntime as ort

    out = ort.InferenceSession(str(tmp_path / "policy.onnx")).run(None, {"obs": np.zeros((3, env.obs_dim), np.float32)})[0]
    assert out.shape == (3, robot.n)
    with torch.no_grad():
        assert np.allclose(out[0], model.act_mean(torch.zeros(1, env.obs_dim))[0].numpy(), atol=1e-6)


# ---------------------------------------------------------------------------------------------- the device path
def every_term_task(robot) -> dict:
    """A task that uses every reward term, a reference, goals, pushes off: for comparing the two backends."""
    task = load_task("walk-biped")
    task["name"] = "every-term"
    task["rewards"] = {name: 1.0 for name in TERMS}
    task["reference"] = {"name": "getup", "grace_s": 0.5, "max_height_error": 0.4, "max_gravity_error": 1.2}
    task["goals"] = {"poses": ["home", "sit"], "switch_s": [3.0, 6.0]}
    task["termination"] = {"max_tilt_deg": 180.0, "min_height": 0.0, "floor_contact": ["head"]}
    task["action"] = {"scale": 0.5, "clip": 1.0, "filter": 0.6}
    return task


def test_device_path_matches_the_cpu_one(tmp_path):
    """The GPU backend's environment (torch on MuJoCo Warp's arrays, here on the CPU device) against the CPU backend's
    (numpy on MuJoCo): the same observations and every reward term, step for step, from the same start, with noise and
    randomisation off. MuJoCo Warp runs in float32, so they agree to a tolerance, not bit for bit."""
    pytest.importorskip("mujoco_warp")
    robot = tiny_with_reference(tmp_path, n_variants=1)
    task = every_term_task(robot)
    B = 3
    cpu = Env(robot, task, B, evaluate=True)
    dev = Env(robot, task, B, evaluate=True, backend="gpu", device="cpu")
    assert dev.xp.name == "torch" and cpu.obs_dim == dev.obs_dim
    qpos = np.tile(robot.settled_qpos, (B, 1))
    qpos[1, robot.qpos_adr] += 0.05
    qpos[2, robot.qpos_adr] -= 0.05                                           # (the sit goal: goal terms are off target)
    o_cpu, o_dev = cpu.reset_to(qpos, goal=[0, 1, 1], ref_t=0.3), dev.reset_to(qpos, goal=[0, 1, 1], ref_t=0.3)
    assert np.allclose(o_cpu, dev.xp.host(o_dev), atol=1e-5)
    cmd = [[0, 0, 0], [0.5, 0, 0], [0, 0, 0.3]]
    cpu.set_commands(cmd)
    dev.set_commands(cmd)
    rng = np.random.default_rng(0)
    for _ in range(25):
        a = rng.normal(0, 0.05, (B, robot.n))
        o_cpu, r_cpu, t_cpu, _ = cpu.step(a)
        o_dev, r_dev, t_dev, _ = dev.step(dev.xp.asarray(a))
        assert np.allclose(o_cpu, dev.xp.host(o_dev), atol=3e-3, rtol=1e-3)
        assert np.allclose(r_cpu, dev.xp.host(r_dev), atol=2e-2, rtol=1e-3)
        assert np.array_equal(t_cpu, dev.xp.host(t_dev))
    s_cpu, s_dev = cpu.pop_stats(), dev.pop_stats()
    for name in TERMS:
        assert s_dev[f"term/{name}"] == pytest.approx(s_cpu[f"term/{name}"], rel=2e-3, abs=2e-3), name


def test_training_runs_through_the_device_path(tmp_path):
    """The trainer with the GPU backend (here MuJoCo Warp on the CPU device): rollouts stay torch tensors, the live
    stream takes them, and the run exports and evaluates like a CPU one."""
    pytest.importorskip("mujoco_warp")
    from robogym.ppo import TrainConfig, train

    run = tmp_path / "dev"
    onnx = train(TrainConfig(robot=TINY, task="walk-biped", run=str(run), n_worlds=8, iterations=2, horizon=6,
                             eval_every=2, backend="gpu", device="cpu", clips=False, stream_worlds=4))
    assert onnx.exists() and (run / "model.pt").exists()
    history = json.loads((run / "history.json").read_text())
    assert len(history) == 2 and "eval" in history[-1]
    rows = np.fromfile(run / "stream.bin", dtype=np.float64).reshape(4, -1)
    assert np.isfinite(rows).all() and np.abs(rows[:, :7]).sum() > 0      # poses arrived from the device


def test_device_path_trains_from_start_states(tmp_path):
    """The GPU backend's environment in training: start states (banks, poses, the reference), goals, commands and
    resets, all on the device, without a host copy of the batch."""
    pytest.importorskip("mujoco_warp")
    import torch

    robot = tiny_with_reference(tmp_path, n_variants=1)
    for name in ("getup-biped", "posture-biped", "walk-biped"):
        env = Env(robot, small(name), 6, seed=1, backend="gpu", device="cpu")
        obs = env.reset()
        assert isinstance(obs, torch.Tensor) and obs.shape == (6, env.obs_dim)
        for _ in range(10):
            obs, reward, terminated, truncated = env.step(torch.zeros(6, robot.n))
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        stats = env.pop_stats()
        assert all(np.isfinite(v) for v in stats.values())
        env.close()


def test_style_reference_moves_the_style_joints():
    """[style]: the style joints act around a reference timed by the clock and scaled by the commanded speed; the
    style term pays for staying on it."""
    robot = load_robot(TINY, n_variants=1)
    task = load_task("walk-biped-uniform")
    task["style"] = {"full_speed": 1.0, "joint": [{"joints": ["tail_*"], "offset": 0.1, "cos1": 0.2}]}
    task["rewards"].update(style=1.0, style_residual=-1.0)
    env = Env(robot, task, 2, evaluate=True)
    env.reset()
    env.set_commands([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])          # full speed, and standing
    env.step(np.zeros((2, robot.n)))
    assert env.style_ref[:, :2] == pytest.approx(np.tile(robot.home[:2], (2, 1)))   # the legs: home
    assert env.style_ref[:, 2] == pytest.approx([0.1 + 0.2, 0.1])                  # phase 0: cos = 1; standing: offset
    want = np.exp(-((env.sim.joint_pos[:, 2] - env.style_ref[:, 2]) ** 2) / env.p["style_sigma"])
    assert TERMS["style"](env) == pytest.approx(want)
    assert TERMS["style_residual"](env) == pytest.approx([0.0, 0.0])
