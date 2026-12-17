"""The tiled floor with rugs: what Studio draws is what the feet touch, the rugs move between resets and stay clear
of the start, and every surface counts as floor for contacts."""
import mujoco
import numpy as np

from mico.skills import make_sim
from mico.terrain import (RUG_CLEAR, RUGS, TILE_COUNT, TILE_PITCH, TILE_TOP, LIPPAGE, description, place_rugs,
                          tile_layout)


def test_layout_is_fixed_and_drawn_one_to_one():
    a, b = tile_layout(), tile_layout()
    assert a == b
    e = make_sim(terrain='tiled')
    view = description(e)
    assert view['kind'] == 'tiled' and not e.model.nhfield
    named = [g for g in range(e.model.ngeom) if e.model.geom(g).name.startswith(('tile_', 'rug_'))]
    assert len(view['shapes']) == len(named) == len(a[0]) + len(a[1]) + sum(
        1 + (n == 'rug') if kind == 'box' else len(size) - 1 for n, kind, size, *_ in RUGS)
    for shape, g in zip(view['shapes'], named):
        np.testing.assert_allclose(shape['position'], e.data.geom_xpos[g], atol=1e-6)
    e.close()


def test_surface_heights_rays_hit_tiles_grout_and_rugs():
    e = make_sim(terrain='tiled')
    m, d = e.model, e.data
    gid = np.zeros(1, dtype=np.int32)
    half = TILE_PITCH * TILE_COUNT / 2
    hits = []
    for x, y in np.random.default_rng(1).uniform(-half + .01, half - .01, (300, 2)):
        if np.hypot(x, y) < .4:
            continue  # the robot stands there
        dist = mujoco.mj_ray(m, d, np.array([x, y, 1.]), np.array([0., 0., -1.]), None, 1, -1, gid)
        assert gid[0] in e.floor_ids
        hits.append(1 - dist)
    hits = np.array(hits)
    assert np.median(hits) > TILE_TOP - LIPPAGE[1] and hits.max() < .03  # tiles, and nothing above 3 cm
    e.close()


def test_rugs_move_between_resets_and_keep_the_start_clear():
    e = make_sim(terrain='tiled')
    m = e.model
    layouts = []
    for seed in (0, 1):
        e.reset(seed=seed)
        mujoco.mj_forward(m, e.data)
        ids = [m.body_mocapid[m.body(f'rug_{n}').id] for n, *_ in RUGS]
        layouts.append(e.data.mocap_pos[ids].copy())
        rugs = [g for g in range(m.ngeom) if m.geom(g).name.startswith('rug_')]
        corners = np.linalg.norm(e.data.geom_xpos[rugs][:, :2], axis=1)
        assert corners.min() > RUG_CLEAR - .05  # geom centres; the bounding circles keep the footprints out
        friction = {m.geom(g).name: m.geom_friction[g, 0] for g in rugs}
        assert friction['rug_magazine'] == dict((n, f) for n, _, _, f, _ in RUGS)['magazine']
    assert not np.allclose(*layouts)
    e.close()


def test_feet_stand_on_the_tiles():
    e = make_sim(terrain='tiled', hardware_fitted=True)
    for _ in range(100):
        e.step(np.zeros(19))
    feet, torso, *_ = e._contacts()
    assert feet.all() and not torso and not e._fallen()
    assert e.data.geom_xpos[e.foot_geoms][:, 2].min() > TILE_TOP - LIPPAGE[1]
    e.close()
