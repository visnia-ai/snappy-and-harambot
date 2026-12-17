import numpy as np
import mujoco
import pytest
from mico.env import MicoWalkEnv, task_config, SCENE_XML
from mico.terrain import CAP_PERIOD, RELIEF, cap_heights, description, floor_geoms
from mico.skills import make_sim


def test_mixed_training_samples_rigid_surfaces_only():
    e=MicoWalkEnv(config=task_config('walk', terrain='mixed'))
    seen=set()
    for seed in range(20):
        obs,_=e.reset(seed=seed);seen.add(e.terrain_kind)
        assert obs.shape == (69,) and np.isfinite(obs).all()
    assert seen=={'flat','rough'}


def test_flat_walking_is_default_and_surfaces_require_the_right_model():
    from mico.terrain import LABELS, SOLREF_HARD, SOLIMP_HARD, apply
    e=make_sim(terrain='flat')
    assert task_config('walk').terrain == 'flat'
    assert set(LABELS) == {'flat','rough','soft','obstacles','tiled'}
    np.testing.assert_allclose(e.model.geom_solref[e.floor_id],SOLREF_HARD)
    np.testing.assert_allclose(e.model.geom_solimp[e.floor_id],SOLIMP_HARD)
    with pytest.raises(ValueError): apply(e,'soft')
    with pytest.raises(ValueError): apply(e,'obstacles')
    with pytest.raises(ValueError): apply(e,'tiled')
    assert e.terrain_kind == 'flat'
    assert RELIEF == .009


def caps_of(m):
    return [g for g in floor_geoms(m) if m.geom(g).name.startswith('cap_')]


def ground_under(e, torso_xy, points=300, reach=.3, seed=0):
    """Ground height by rays straight down at random points within `reach` of a torso placed at torso_xy (the robot
    lifted clear of the rays, the caps moved under it), with the geoms hit; and the points."""
    m, d = e.model, e.data
    d.qpos[:2], d.qpos[2] = torso_xy, 2.
    e._follow_caps()
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(seed)
    a, r = rng.uniform(0, 2*np.pi, points), reach*np.sqrt(rng.uniform(size=points))
    xy = np.asarray(torso_xy) + np.stack([r*np.cos(a), r*np.sin(a)], 1)
    z, hit = [], []
    for x, y in xy:
        gid = np.zeros(1, dtype=np.int32)
        z.append(.02 - mujoco.mj_ray(m, d, np.array([x, y, .02]), np.array([0., 0., -1.]), None, 1, -1, gid))
        hit.append(int(gid[0]))
    return np.array(z), hit, xy


def test_rough_visual_and_collision_heights_are_identical():
    """Rough ground is sphere caps on the plane (terrain.CAP_*, since 2026-12-14): Studio's picture of it
    (description) is the surface the simulator collides with, wherever the robot goes."""
    from mico.terrain import CAP_VIEW
    e=make_sim(terrain='rough')
    assert e.model.nq==26 and not e.reference_problems and not e.model.nhfield and len(caps_of(e.model))
    view=description(e)
    half, cell = CAP_VIEW
    n = round(2*half/cell) + 1
    assert view['rows'] == view['cols'] == n and view['size'] == [2*half, 2*half]
    x, y = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
    h = np.array(view['heights']).reshape(n, n)
    np.testing.assert_allclose(h, cap_heights(x, y), atol=6e-6)  # sent to 0.01 mm
    assert 0 < h.max() <= RELIEF and .2 < (h > 0).mean() < .5
    # The torso at the corners of the square it keeps to round the caps' body (half a period), and far away.
    for torso in ((0., 0.), (.2999, -.2999), (-.2999, .2999), (4.1, -2.9), (-13., 11.)):
        z, hit, xy = ground_under(e, torso)
        assert set(hit) <= set(e.floor_ids.tolist())
        assert any(e.model.geom(g).name.startswith('cap_') for g in hit)
        np.testing.assert_allclose(z, cap_heights(xy[:, 0], xy[:, 1]), atol=1e-12)


def test_rough_ground_moves_under_the_robot_by_whole_periods():
    """The caps' body jumps a whole period when the torso crosses half of one (terrain.cap_origin): the ground near the
    robot is the same before and after, in the CPU env's physics steps as in the GPU env's control steps."""
    from mico.terrain import cap_origin
    e=make_sim(terrain='rough')
    m, d = e.model, e.data
    caps = caps_of(m)
    def near(point):
        mujoco.mj_kinematics(m, d)
        p = d.geom_xpos[caps]
        keep = np.linalg.norm(p[:, :2] - point, axis=1) < .3
        return {(*np.round(q, 9), round(float(r), 9)) for q, r in zip(p[keep], m.geom_size[caps][keep, 0])}
    seam = np.array([CAP_PERIOD/2, -CAP_PERIOD/2])
    d.qpos[:2] = seam - [1e-4, -1e-4]
    e._follow_caps(); body, before = d.mocap_pos[e.cap_mocap].copy(), near(seam)
    d.qpos[:2] = seam + [1e-4, -1e-4]
    e._follow_caps(); after = near(seam)
    np.testing.assert_allclose(d.mocap_pos[e.cap_mocap, :2] - body[:2], [CAP_PERIOD, -CAP_PERIOD])
    assert len(before) > 5 and before == after
    e.reset(seed=1)
    d.qvel[:2] = .4, -.3
    for _ in range(5):
        e.step(np.zeros(19))
        np.testing.assert_allclose(d.mocap_pos[e.cap_mocap, :2], cap_origin(d.qpos[:2]))


def test_terrain_keeps_ball_and_skill_indices():
    from mico.football import place_ball
    e=make_sim(terrain='rough');floor=e.model.geom_solref[e.floor_id].copy()
    caps=caps_of(e.model)
    place_ball(e)
    assert e.model.nq==33 and caps_of(e.model)==caps
    np.testing.assert_array_equal(e.model.geom_solref[e.floor_id],floor)
    ball=e.model.geom('ball').id  # the ball rests on the caps, as on the plane
    assert e.model.geom_contype[ball] & e.model.geom_conaffinity[caps[0]]
    assert e.model.geom_contype[ball] & e.model.geom_conaffinity[e.floor_id]
    e.step(np.zeros(19))


def test_invalid_terrain_rejected():
    with pytest.raises(ValueError): make_sim(terrain='unknown')


def test_every_surface_uses_the_same_walk_policy_for_standing():
    from mico.skills import SkillController
    class Zero:
        def act(self,obs): return np.zeros(19)
    for terrain in ("flat","rough","soft","obstacles","tiled"):
        e=make_sim(terrain=terrain)
        ctl=SkillController(e,{"walk":Zero(),"run":Zero()})
        assert ctl.task_of("stand")=="walk"
        ctl.set_command([.2,0,0]);ctl.set_command([0,0,0])
        assert e.cfg.task=="walk"


def test_terrain_identity_is_not_observed_by_the_policy():
    from mico.terrain import apply
    e=make_sim(terrain='mixed')
    observations=[]
    for kind in ('flat','rough'):
        apply(e,kind)
        mujoco.mj_forward(e.model,e.data)
        observations.append(e._obs().copy())
    assert observations[0].shape==(69,)
    for obs in observations[1:]: np.testing.assert_array_equal(obs,observations[0])


@pytest.mark.parametrize('task', ('walk', 'run', 'getup', 'posture', 'somersault', 'knuckle_walk',
                                'pushup', 'reverse_somersault', 'recovery', 'dance', 'kick', 'chest_beat'))
def test_all_skills_start_on_actual_rough_ground(task):
    e = MicoWalkEnv(config=task_config(task, terrain='rough', terrain_random_starts=True,
                                     init_states=(('walk_ready', 1.),), randomize=False))
    for seed in (0, 1, 2):
        obs, _ = e.reset(seed=seed)
        assert .65 <= np.linalg.norm(e.data.qpos[:2]) <= 1.1
        assert obs.shape == (69,) and np.isfinite(obs).all()
        # The caps are up and under the robot.
        caps = e.data.mocap_pos[e.cap_mocap]
        assert caps[2] == 0. and np.abs(e.data.qpos[:2] - caps[:2]).max() <= CAP_PERIOD/2
        obs, _, _, _, _ = e.step(np.zeros(19))
        assert np.isfinite(obs).all()
    e.close()


def test_large_training_field_preserves_roughness_resolution_and_runway():
    """Runs train with terrain_extent 16 (the heightfield's size until 2026-12-14): the caps are wherever a run goes."""
    e=MicoWalkEnv(config=task_config('run', terrain='rough', terrain_extent=16.,
                                   terrain_random_starts=True, randomize=False))
    e.reset(seed=7)
    for x,y in ((13.,0.),(0.,-13.),(-13.,0.),(0.,13.)):
        z, hit, xy = ground_under(e, (x, y), points=60)
        np.testing.assert_allclose(z, cap_heights(xy[:, 0], xy[:, 1]), atol=1e-12)
        assert 0 < z.max() <= RELIEF
    e.close()


def test_adding_ball_after_policy_handover_preserves_large_terrain():
    from mico.football import place_ball
    from mico.skills import SkillController
    class Zero:
        def act(self, obs): return np.zeros(19)
    e=MicoWalkEnv(config=task_config('walk', terrain='rough', terrain_extent=16., randomize=False))
    e.reset(seed=0)
    caps=caps_of(e.model)
    size, pos, mocap = e.model.geom_size[caps].copy(), e.model.geom_pos[caps].copy(), e.data.mocap_pos.copy()
    SkillController(e,{'walk':Zero()})
    assert e.cfg.terrain_extent==3.  # task configs must not shrink the existing world
    place_ball(e)
    np.testing.assert_array_equal(e.model.geom_size[caps],size)
    np.testing.assert_array_equal(e.model.geom_pos[caps],pos)
    np.testing.assert_array_equal(e.data.mocap_pos,mocap)
    e.step(np.zeros(19))
    e.close()


def test_moving_floors_follow_each_episode_and_every_link_meets_the_bumps():
    """The floors that move between episodes are mocap bodies (terrain.FLOOR_BODIES); the plane stays at z 0 under
    the bumps. Before 2026-12-14 they were static geoms moved through geom_pos: MuJoCo ignored the plane's drop and
    kept the heightfield's bounding volume where it was compiled, 1 m down, so its mid-phase never paired the bumps
    with a link of two collision geoms (a forearm: hand and forearm boxes), and the hands went through them onto the
    plane; MuJoCo Warp moved none of them. Since then rough ground is caps (one mocap body of many geoms): each hand,
    lowered 1 mm into the tallest cap near it, meets that cap."""
    from mico.terrain import apply, tile_geoms
    e = MicoWalkEnv(config=task_config('knuckle_walk', terrain='all', randomize=False))
    e.reset(seed=0)
    m, d = e.model, e.data
    caps, tiles = caps_of(m), tile_geoms(m)
    for kind, caps_down, tiles_down in (('rough', 0., 1.), ('flat', 1., 1.), ('tiled', 1., 0.)):
        apply(e, kind)
        mujoco.mj_forward(m, d)
        assert d.geom_xpos[e.floor_id, 2] == 0.
        np.testing.assert_allclose(d.geom_xpos[caps, 2], m.geom_pos[caps, 2] - caps_down, atol=1e-12)
        np.testing.assert_allclose(d.geom_xpos[tiles, 2], m.geom_pos[tiles, 2] - tiles_down, atol=1e-12)
    apply(e, 'rough')
    for g in e.hand_geoms:
        d.qpos[:] = e.fours[0]
        d.qpos[:2] = .8, -.5
        e._follow_caps()
        mujoco.mj_kinematics(m, d)
        top = d.geom_xpos[caps] + np.outer(m.geom_size[caps, 0], [0., 0., 1.])
        near = np.flatnonzero(np.linalg.norm(top[:, :2] - d.geom_xpos[g, :2], axis=1) < .2)
        k = near[np.argmax(top[near, 2])]
        d.qpos[:2] += top[k, :2] - d.geom_xpos[g, :2]  # the hand over the cap's top
        mujoco.mj_kinematics(m, d)
        gap = mujoco.mj_geomDistance(m, d, int(g), int(caps[k]), 1., None)
        d.qpos[2] -= gap + .001
        mujoco.mj_forward(m, d)
        pairs = {frozenset((c.geom1, c.geom2)) for c in d.contact[:d.ncon]}
        assert frozenset((int(g), int(caps[k]))) in pairs, m.geom(g).name
