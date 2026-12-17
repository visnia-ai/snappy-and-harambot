"""The gym's promises: any model loads from a manifest, tasks are interchangeable, worlds are independent."""

import numpy as np
import pytest

from robogym.robot import draft_manifest, load_robot
from robogym.sim import BatchSim
from robogym.tasks import TERMS, Env, load_task


@pytest.fixture(scope="module")
def robot(crab_mini):
    return load_robot(crab_mini, n_variants=4)


def test_robot_loads_and_stands_on_its_feet(robot):
    assert robot.n == len(robot.joints) == robot.model.nu
    assert 0.03 < robot.home_height < 0.5
    sim = BatchSim(robot, 4)
    for _ in range(50):
        sim.step(np.tile(robot.home, (4, 1)))
    assert (sim.foot_contact.sum(1) >= 3).all()                 # it stands on feet (not every foot need be down)
    weight = robot.mass * 9.81
    assert sim.reading("touch").sum(1) == pytest.approx(weight, rel=0.25)   # variants differ in mass by up to 10%
    assert np.allclose(sim.gravity, [0, 0, -1], atol=0.05)
    sim.close()


def test_loading_never_touches_the_design_files(crab_mini, robot, tmp_path):
    from pathlib import Path
    mjcf = Path(robot.extras["mjcf"])
    before = mjcf.read_bytes()
    load_robot(crab_mini, n_variants=1)
    assert mjcf.read_bytes() == before
    assert "rg_" not in before.decode()                         # the gym's sensors live only in memory


def test_draft_manifest_finds_base_and_feet(robot):
    draft = draft_manifest(robot.extras["mjcf"], "x")
    assert f'base_body = "{robot.manifest["base_body"]}"' in draft
    import tomllib
    found = tomllib.loads(draft)["feet"]
    assert len(found) >= 3 and set(found) <= set(robot.feet)    # whatever rests on the floor in the default pose


def test_observation_layout_follows_joint_count(robot):
    for task, clock in (("stand", 0), ("walk", 2)):             # walk adds a two-value gait clock
        env = Env(robot, load_task(task), 8)
        obs = env.reset()
        assert obs.shape == (8, 9 + 3 * robot.n + clock) and obs.dtype == np.float32
        assert env.act_dim == robot.n
        env.close()


@pytest.mark.parametrize("task", ["walk", "stand", "walk-v4-still"])
def test_any_task_runs_on_the_robot(robot, task):
    env = Env(robot, load_task(task), 16, seed=1)
    env.reset()
    total = np.zeros(16)
    for _ in range(40):
        obs, reward, terminated, truncated = env.step(np.zeros((16, robot.n)))
        total += reward
    assert np.isfinite(obs).all() and not terminated.any()      # holding the home pose, it does not fall
    assert (total > 0).all()                                    # and standing still is not punished overall
    stats = env.pop_stats()
    assert set(k.removeprefix("term/") for k in stats if k.startswith("term/")) <= set(TERMS)
    env.close()


def test_unknown_reward_term_is_refused(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "bad"\n[rewards]\nnot_a_term = 1.0\n')
    with pytest.raises(ValueError, match="not_a_term"):
        load_task(str(bad))


def test_worlds_do_not_affect_each_other(robot):
    """A world's trajectory must not depend on how many others run beside it."""
    rng = np.random.default_rng(0)
    actions = rng.normal(0, 0.3, (30, robot.n))
    solo, crowd = BatchSim(robot, 1, nthread=1, seed=3), BatchSim(robot, 9, nthread=3, seed=3)
    crowd.state[0] = solo.state[0]                              # world 0 uses the same model variant in both
    for a in actions:
        solo.step(robot.home + 0.3 * a[None])
        crowd.step(robot.home + 0.3 * np.tile(a, (9, 1)))
    assert np.array_equal(solo.state[0], crowd.state[0])
    solo.close()
    crowd.close()


def test_a_pose_override_moves_only_the_joints_it_names(crab_mini):
    plain, low = load_robot(crab_mini, n_variants=1), load_robot("crab-mini-clawsdown", n_variants=1)
    changed = set(low.manifest["home_override"])
    assert plain.model_hash == low.model_hash                  # same design, different stance
    for joint, a, b in zip(plain.joints, plain.home, low.home):
        assert (abs(a - b) > 1e-6) == (joint in changed), joint
    assert abs(low.home_height - plain.home_height) < 0.005     # still standing level on its feet


def test_clips_use_the_designs_colours_without_touching_the_physics(crab_mini):
    from pathlib import Path

    from robogym.visuals import visual_model

    robot = load_robot(crab_mini, n_variants=1)
    if not robot.extras["visuals"] or not Path(robot.extras["visuals"]).is_dir():
        pytest.skip("this design exports no coloured meshes")
    drawn = visual_model(robot)
    assert (drawn.nq, drawn.nv, drawn.nu) == (robot.model.nq, robot.model.nv, robot.model.nu)
    assert drawn.ngeom > robot.model.ngeom
    colours = {tuple(np.round(c[:3], 2)) for c in drawn.geom_rgba}
    assert len(colours) > 3                                     # more than one grey
    # the plain meshes are hidden, colliding or not: drawn in the same place as the coloured
    # parts they flicker through them
    import mujoco
    plain = [g for g in range(drawn.ngeom) if drawn.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and drawn.geom_group[g] < 3
             and not (mujoco.mj_id2name(drawn, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("rg_skin")]
    assert not plain


def test_with_self_collision_limbs_cannot_pass_through_each_other(crab_mini):
    import mujoco

    from robogym.sim import STATE

    robot = load_robot(crab_mini, n_variants=1)
    assert robot.manifest.get("self_collision")
    m = robot.model
    d = mujoco.MjData(m)
    d.qpos[:] = robot.settled_qpos
    mujoco.mj_forward(m, d)
    names = lambda c: {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in (c.geom1, c.geom2)}  # noqa: E731
    assert all(names(c) & set(robot.feet) for c in d.contact[:d.ncon])      # at rest only the feet touch anything
    # swing the right arm to its stop, which in a design without collisions sweeps it through the middle leg
    j = robot.joints.index("RF_J0_joint")
    target = robot.home.copy()
    target[j] = robot.limits[j, 0] + 0.02
    sim = BatchSim(robot, 2)
    for _ in range(100):
        sim.step(np.tile(target, (2, 1)))
    mujoco.mj_setState(m, d, sim.state[0], STATE)
    mujoco.mj_forward(m, d)
    limb_contacts = [c.dist for c in d.contact[:d.ncon] if m.geom_bodyid[c.geom1] and m.geom_bodyid[c.geom2]]
    assert min(limb_contacts, default=0.0) > -0.002
    sim.close()


def test_a_mass_experiment_adds_grams_to_the_named_bodies_only(crab_mini, tmp_path):
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "robots" / "crab-mini.toml"
    root = src.parents[2]
    text = src.read_text().replace('"../../', f'"{root}/')
    heavy_path = tmp_path / "heavy.toml"
    heavy_path.write_text(text + "\n[mass]\nadd_g = { base_link = 30.0, LM_thigh_link = 3.0 }\n")
    plain, heavy = load_robot(crab_mini, n_variants=1), load_robot(str(heavy_path), n_variants=1)
    for name, grams in (("base_link", 30.0), ("LM_thigh_link", 3.0), ("LM_calf_link", 0.0)):
        a, b = plain.model.body(name), heavy.model.body(name)
        assert b.mass[0] == pytest.approx(a.mass[0] + grams / 1000)
        assert b.inertia == pytest.approx(a.inertia * b.mass[0] / a.mass[0])      # spread like the body's own mass
        assert b.ipos == pytest.approx(a.ipos)
    assert heavy.mass == pytest.approx(plain.mass + 0.033)
    bad = tmp_path / "bad.toml"
    bad.write_text(text + "\n[mass]\nadd_g = { no_such_link = 3.0 }\n")
    with pytest.raises(ValueError, match="no_such_link"):
        load_robot(str(bad), n_variants=1)
