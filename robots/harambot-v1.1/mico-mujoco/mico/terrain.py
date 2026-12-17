"""Harambot v1.1 simulation surfaces and corresponding Studio geometry.

Everything is appended after the robot, which keeps robot and geom indices. Rough ground (since 2026-12-14) is a field
of sphere caps 2-9 mm high on the plane, about 10 cm apart, in one mocap body that follows the robot by whole periods
(CAP_*). The stress tests' field is still a heightfield (add_to_spec): its left half is flat and its right half
uneven, and moving it selects a 6 x 6 m patch.
"""
import mujoco
import numpy as np

LABELS = {'flat': 'Flat floor', 'rough': 'Rough ground', 'soft': 'Soft mat',
          'obstacles': 'Flat floor with obstacles', 'tiled': 'Tiled floor with rugs'}
TERRAINS = (*LABELS, 'mixed', 'field', 'tiled_dense', 'home', 'all')
# 'all' (training): each episode on one of these floors, with these shares.
ALL_FLOORS = (('flat', .3), ('rough', .2), ('tiled', .5))
EXTENT = (6., 3.)
RELIEF = .009  # m: the highest bump (a cap; the heightfield's relief)
# Rough ground: sphere caps standing on the plane (spheres sunk below it, so only a cap shows). MuJoCo and MuJoCo
# Warp both collide a sphere with a box (feet, hands, limbs) and with a sphere (the head) in closed form, and give the
# same contacts. The heightfield used before gave MuJoCo Warp contacts up to 12 mm deep with their normals pointing
# down under a foot that was above the bumps (runs/kick_limbs_20261214_4ede75fc/RESULTS.md). The field repeats every
# CAP_PERIOD, and its body is moved under the robot by whole periods (cap_origin), so the ground never changes where
# the robot is: an endless field from CAP_CELLS^2 copies of one period. Sizes are a choice, like the heightfield's.
CAP_PERIOD = .6          # m
CAP_GRID = 6             # caps per period along x and along y: 10 cm apart
CAP_JITTER = .03         # m: each cap moved up to this along x and y from its grid point
CAP_HEIGHT = .002, RELIEF
CAP_BASE = .025, .04     # m: radius of the cap's footprint on the plane
CAP_CELLS = 3            # periods along x and y in the body: the robot's torso stays within half a period of its centre
# m: only caps within this of the square the torso stays in (half a period round the body's centre) are in the body.
# The robot's collision shapes reach 0.263 m from the torso's origin in any pose (20,000 random poses, model
# 4ede75fcca1d73c8); add a cap's footprint (0.04) and the torso's travel in a control step. Each cap costs MuJoCo
# Warp's broad phase a pair per robot collision shape in every env: 324 caps ran at 311k env steps/s, flat 470k.
CAP_REACH = .4
CAP_SEED = 20261214
CAP_RGBA = (.65, .55, .41, 1.)
CAP_VIEW = 3., .02       # m: Studio's picture of the field, half its width and its cell
# Ceiling of the stress tests' heightfield: built level, its heights are written per trial (mico/stress.py).
FIELD_ELEVATION = 1.5
START_RADIUS = (.65, 1.1)  # the robot's entire support footprint lies outside the .33 m entry pad
SOLREF_HARD = (.02, 1.)
SOLIMP_HARD = (.9, .95, .001, .5, 2.)
# A compliant mat assumption, independent of the randomized soles. No measured foam fit.
SOLREF_SOFT = (.055, 1.)
SOLIMP_SOFT = (.75, .95, .008, .5, 2.)
BLOCK_GROUP = 5
# Forward and lateral offsets in metres, then half sizes in local xyz.
BLOCKS = ((1.55, 0., (.10, .09, .12)), (2.65, .95, (.13, .14, .14)),
          (2.92, -.96, (.14, .10, .11)), (.65, -1.05, (.16, .11, .13)),
          (-1.25, .80, (.12, .17, .11)))


# Tiled floor with rugs (CPU only). A 5.1 x 5.1 m patch of 30 cm tiles laid on the rigid plane: every tile a box
# with its own lippage and tilt, recessed grout strips between them, a few cracked tiles (two pieces, one sunk or
# raised) and small domes (grit, dried grout, a pebble). On it lie thin things a foot catches on: a rug with a
# curled edge, a doormat, a bath mat, a magazine, a sheet of cardboard and two cables, placed anew at each reset.
# All sizes, frictions and compliances are estimates of a home floor, not measurements.
TILE_PITCH = .30        # tile centre to centre, m
TILE_COUNT = 17         # tiles per side (centred on the start)
TILE_GAP = .003         # grout joint width
TILE_TOP = .004         # nominal tile top above the plane: the patch's edge is a 4 mm step down
GROUT_RECESS = .0015    # grout surface below the nominal tile top
LIPPAGE = .0006, .0015  # sd and limit of a tile's height offset
TILT_SD = np.radians(.15)
CRACKED = .08           # share of tiles broken in two
BUMPS_PER_M2 = 2.5
BUMP_RADIUS = .006, .015
BUMP_HEIGHT = .001, .003
START_CLEAR = .25       # no bump within this radius of the start
TILE_GROUP = 4          # geom group of the patch (shown with the floor in MuJoCo's viewer)
TILE_SEED = 20261214    # the patch is fixed; only the rugs move between resets
TILE_RGBA = (.86, .84, .80, 1.)
GROUT_RGBA = (.55, .54, .52, 1.)
# Thin things on the floor: name, kind, half sizes (box: x, y, z; cable: radius, half lengths of its segments),
# friction (estimate), rgba. A rug's curled edge is a capsule along one short side.
SOLREF_RUG = (.03, 1.)
SOLIMP_RUG = (.85, .95, .004, .5, 2.)
RUGS = (('rug', 'box', (.70, .45, .005), 1.0, (.55, .18, .16, 1.)),
        ('doormat', 'box', (.30, .20, .007), 1.1, (.45, .33, .20, 1.)),
        ('bathmat', 'box', (.25, .16, .003), .8, (.36, .55, .66, 1.)),
        ('magazine', 'box', (.105, .14, .0015), .35, (.90, .85, .30, 1.)),
        ('cardboard', 'box', (.25, .18, .002), .5, (.71, .56, .38, 1.)),
        ('cable', 'cable', (.0025, .35, .25, .30), .6, (.12, .12, .13, 1.)),
        ('cord', 'cable', (.004, .45, .40), .6, (.92, .92, .90, 1.)))
CURL_RADIUS = .008      # the rug's rolled-up short edge, 16 mm high
RUG_CLEAR = .40         # nothing within this radius of the start
RUG_MARGIN = .15        # nothing within this of the patch's edge
# Training only ('tiled_dense', not in Studio's menu): the same patch with DENSE_COPIES of every item and rigid boards
# 5-15 mm thick as raised steps, so a training episode meets many more edges (Studio's floor: one to three per 20 s).
DENSE_COPIES = 3
BOARDS = tuple((f'board{k}', 'box', (.26 - .02 * k, .17 + .01 * k, t), .8, (.62, .50, .36, 1.))
               for k, t in enumerate((.0025, .0035, .0045, .0055, .0065, .0075)))


def rug_items(dense=False):
    """The thin items as (body name, kind, half sizes, friction, rgba, curled edge); bodies are 'rug_<name>'."""
    items = [(name, kind, size, friction, rgba, name == 'rug') for name, kind, size, friction, rgba in RUGS]
    if dense:
        items += [(f'{name}{k}', kind, size, friction, rgba, curl) for k in range(1, DENSE_COPIES)
                  for name, kind, size, friction, rgba, curl in items[:len(RUGS)]]
        items += [(name, kind, size, friction, rgba, False) for name, kind, size, friction, rgba in BOARDS]
    return items


# Home floor for GPU training ('home', 'all'): the tiled floor with rugs as one heightfield, so MuJoCo Warp trains on
# it (it needs one floor geom and a contact sensor per robot geom touching it; Studio's floor has hundreds of geoms).
# A HOME_EXTENT-half-width square of the same tiles (lippage, tilt, recessed grout, cracked tiles, grit domes) with
# HOME_ITEMS_PER_M2 items laid at random, overlapping where they fall: the rugs, mats, magazine, cardboard and boards
# of the tiled floor as flat-topped blocks, the rug's curled edge and the cables as half-buried capsules. Cells are
# 20 mm: at 10 mm a foot box meets over 50 cells and MuJoCo Warp drops contacts (and steps 26k worlds/s against 155k
# at 20 mm, 2026-12-14). So an item's edge is a slope over one cell (10-16 mm up in 20 mm), not a
# vertical face; grout lines (3 mm) are left out and thin cables are coarsely sampled; each item has the floor's
# friction. The exact floor (boxes) is the CPU 'tiled' one. Fixed (HOME_SEED); starts are spread over it instead.
HOME_EXTENT = 12.
HOME_CELL = .02
HOME_ITEMS_PER_M2 = .8
HOME_SEED = 20261215
HOME_START_RADIUS = 6.5  # starts spread over this disc; a 20 s walk at 0.25 m/s stays on the field
HOME_START_LIFT = .022   # m: above the highest item, then the robot settles


def home_heights(extent=HOME_EXTENT, cell=HOME_CELL, seed=HOME_SEED):
    """(heights in m, float32, rows along y from -extent, columns along x), the field's tiles and items."""
    rng = np.random.default_rng(seed)
    n = int(round(2 * extent / cell)) + 1
    axis = np.linspace(-extent, extent, n)
    x, y = np.meshgrid(axis, axis)
    nt = int(np.ceil(2 * extent / TILE_PITCH))
    i = np.clip(((x + extent) // TILE_PITCH).astype(np.int32), 0, nt - 1)
    j = np.clip(((y + extent) // TILE_PITCH).astype(np.int32), 0, nt - 1)
    u = x + extent - (i + .5) * TILE_PITCH  # in-tile coordinates
    v = y + extent - (j + .5) * TILE_PITCH
    lip = np.clip(rng.normal(0., LIPPAGE[0], (nt, nt)), -LIPPAGE[1], LIPPAGE[1])
    slope = np.tan(rng.normal(0., TILT_SD, (2, nt, nt)))
    h = TILE_TOP + lip[i, j] + slope[0][i, j] * u + slope[1][i, j] * v
    # Cracked tiles: across one axis at a random place, the far piece sunk or lifted by 0.7-1.5 mm.
    cracked = rng.uniform(size=(nt, nt)) < CRACKED
    along_x = rng.uniform(size=(nt, nt)) < .5
    cut = (rng.uniform(.3, .7, (nt, nt)) - .5) * TILE_PITCH
    step = rng.choice((-1., 1.), (nt, nt)) * rng.uniform(.0007, .0015, (nt, nt))
    beyond = np.where(along_x[i, j], u, v) > cut[i, j]
    h += np.where(cracked[i, j] & beyond, step[i, j], 0.)
    crack = cracked[i, j] & (np.abs(np.where(along_x[i, j], u, v) - cut[i, j]) < cell / 2)
    edge = (np.abs(np.abs(u) - TILE_PITCH / 2) < cell / 2) | (np.abs(np.abs(v) - TILE_PITCH / 2) < cell / 2)
    if cell <= 2 * TILE_GAP:  # grout and crack lines only where a cell is narrow enough to hold them
        h = np.where(edge | crack, TILE_TOP - GROUT_RECESS, h)
    del x, y, u, v, i, j

    def window(cx, cy, reach):
        """Index slices of the cells within `reach` of (cx, cy), and their coordinates."""
        lo = np.clip(np.floor((np.array([cx, cy]) - reach + extent) / cell).astype(int), 0, n - 1)
        hi = np.clip(np.ceil((np.array([cx, cy]) + reach + extent) / cell).astype(int) + 1, 0, n)
        ys, xs = slice(lo[1], hi[1]), slice(lo[0], hi[0])
        gx, gy = np.meshgrid(axis[xs], axis[ys])
        return (ys, xs), gx, gy

    def capsule(a, b, r, base):
        """Raise the field to a capsule of radius r lying on `base`, axis from a to b (x, y)."""
        a, b = np.asarray(a), np.asarray(b)
        idx, gx, gy = window(*(a + b) / 2, np.linalg.norm(b - a) / 2 + r)
        d = b - a
        t = np.clip(((gx - a[0]) * d[0] + (gy - a[1]) * d[1]) / max(d @ d, 1e-12), 0, 1)
        dist2 = (gx - a[0] - t * d[0]) ** 2 + (gy - a[1] - t * d[1]) ** 2
        top = np.where(dist2 < r * r, base + r + np.sqrt(np.maximum(r * r - dist2, 0)), -1.)
        h[idx] = np.maximum(h[idx], top)

    for _ in range(int(BUMPS_PER_M2 * (2 * extent) ** 2)):
        cx, cy = rng.uniform(-extent, extent, 2)
        r, rise = rng.uniform(*BUMP_RADIUS), rng.uniform(*BUMP_HEIGHT)
        idx, gx, gy = window(cx, cy, r)
        d2 = (gx - cx) ** 2 + (gy - cy) ** 2
        base = h[idx].max() if h[idx].size else TILE_TOP
        h[idx] = np.maximum(h[idx], np.where(d2 < r * r, base - r + rise + np.sqrt(np.maximum(r * r - d2, 0)), -1.))
    kinds = RUGS + BOARDS
    for _ in range(int(HOME_ITEMS_PER_M2 * (2 * extent) ** 2)):
        name, kind, size, _friction, _rgba = kinds[rng.integers(len(kinds))]
        cx, cy = rng.uniform(-extent + .5, extent - .5, 2)
        yaw = rng.uniform(-np.pi, np.pi)
        c, s = np.cos(yaw), np.sin(yaw)
        if kind == 'box':
            hx, hy, hz = size
            idx, gx, gy = window(cx, cy, np.hypot(hx, hy))
            lx, ly = c * (gx - cx) + s * (gy - cy), -s * (gx - cx) + c * (gy - cy)
            inside = (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
            h[idx] = np.where(inside, np.maximum(h[idx], TILE_TOP + 2 * hz), h[idx])
            if name == 'rug':  # its curled short edge
                ex = np.array([c, s]) * (hx - CURL_RADIUS) + (cx, cy)
                along = np.array([-s, c]) * (hy - CURL_RADIUS)
                capsule(ex - along, ex + along, CURL_RADIUS, TILE_TOP)
        else:
            radius, *halves = size
            start, heading = np.array([cx, cy]), yaw
            for k, half in enumerate(halves):
                end = start + 2 * half * np.array([np.cos(heading), np.sin(heading)])
                capsule(start, end, radius, TILE_TOP)
                start, heading = end, heading + (.7 if k % 2 == 0 else -.9)
    return np.maximum(h, 0.).astype(np.float32)  # the plane at z 0 stays under it (off the field: a 4 mm step)


def add_home_to_spec(spec, extent=HOME_EXTENT):
    """The home field as heightfield geom 'home_floor' at z 0 (apply() lowers it 1 m when another floor is chosen)."""
    h = home_heights(extent, HOME_CELL)
    top = float(h.max())
    spec.add_hfield(name='home_terrain', nrow=h.shape[0], ncol=h.shape[1], size=[extent, extent, top, .1],
                    userdata=(h / top).ravel())
    body = spec.worldbody.add_body(name='home_ground')
    floor = body.add_geom(name='home_floor', type=mujoco.mjtGeom.mjGEOM_HFIELD, contype=1, conaffinity=1, condim=3)
    floor.hfieldname = 'home_terrain'
    floor.pos = [0., 0., 0.]
    floor.priority = 1
    floor.solref = SOLREF_HARD
    floor.solimp = SOLIMP_HARD
    plane = spec.geom('floor')
    plane.priority = 1
    plane.solref = SOLREF_HARD
    plane.solimp = SOLIMP_HARD


def _tilted(roll, pitch):
    """Quaternion (w, x, y, z) of a small roll about x then pitch about y."""
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, 0.]), 'xyz')
    return q


def tile_layout():
    """The fixed patch: (boxes, bumps). A box is (name, centre, half size, quat, rgba); a bump (centre, radius)."""
    rng = np.random.default_rng(TILE_SEED)
    half_patch = TILE_PITCH * TILE_COUNT / 2
    boxes, tops = [], {}
    # Grout: one strip per joint line and direction, its top GROUT_RECESS below the tiles.
    grout_top = TILE_TOP - GROUT_RECESS
    for k in range(TILE_COUNT + 1):
        c = -half_patch + k * TILE_PITCH
        for axis, (cx, cy, hx, hy) in enumerate(((c, 0., TILE_GAP / 2, half_patch), (0., c, half_patch, TILE_GAP / 2))):
            boxes.append((f'tile_grout_{axis}_{k}', (cx, cy, grout_top / 2), (hx, hy, grout_top / 2),
                          (1., 0., 0., 0.), GROUT_RGBA))
    for i in range(TILE_COUNT):
        for j in range(TILE_COUNT):
            x, y = -half_patch + (i + .5) * TILE_PITCH, -half_patch + (j + .5) * TILE_PITCH
            lip = float(np.clip(rng.normal(0., LIPPAGE[0]), -LIPPAGE[1], LIPPAGE[1]))
            quat = _tilted(*rng.normal(0., TILT_SD, 2))
            tone = rng.uniform(-.03, .03)
            rgba = (*np.clip(np.array(TILE_RGBA[:3]) + tone, 0, 1), 1.)
            half = (TILE_PITCH - TILE_GAP) / 2
            pieces = [(x, y, half, half, lip)]
            if rng.uniform() < CRACKED:  # broken across, the second piece sunk or lifted by up to 1.5 mm
                cut, along_x = rng.uniform(.3, .7), rng.uniform() < .5
                a, b = 2 * half * cut - TILE_GAP / 4, 2 * half * (1 - cut) - TILE_GAP / 4
                step = lip + rng.choice((-1, 1)) * rng.uniform(.0007, .0015)
                if along_x:
                    pieces = [(x - half + a / 2, y, a / 2, half, lip), (x + half - b / 2, y, b / 2, half, step)]
                else:
                    pieces = [(x, y - half + a / 2, half, a / 2, lip), (x, y + half - b / 2, half, b / 2, step)]
            for p, (px, py, hx, hy, dz) in enumerate(pieces):
                hz = (TILE_TOP + dz) / 2
                boxes.append((f'tile_{i}_{j}_{p}', (px, py, hz), (hx, hy, hz), tuple(quat), rgba))
            tops[i, j] = pieces, quat
    bumps = []
    for _ in range(int(BUMPS_PER_M2 * (2 * half_patch) ** 2)):
        x, y = rng.uniform(-half_patch + .02, half_patch - .02, 2)
        if np.hypot(x, y) < START_CLEAR:
            continue
        pieces, quat = tops[int((x + half_patch) // TILE_PITCH), int((y + half_patch) // TILE_PITCH)]
        px, py, hx, hy, dz = min(pieces, key=lambda p: max(abs(x - p[0]) - p[2], abs(y - p[1]) - p[3]))
        r, height = rng.uniform(*BUMP_RADIUS), rng.uniform(*BUMP_HEIGHT)
        bumps.append(((x, y, _top(px, py, (TILE_TOP + dz) / 2, quat, x, y) - r + height), r))
    return boxes, bumps


def _top(cx, cy, hz, quat, x, y):
    """Height at (x, y) of the top face of a box centred at (cx, cy, hz) and turned by quat."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    R = R.reshape(3, 3)
    n, p0 = R[:, 2], np.array([cx, cy, hz]) + R[:, 2] * hz
    return float(p0[2] - (n[0] * (x - p0[0]) + n[1] * (y - p0[1])) / n[2])


def _add_tiles(spec, dense=False):
    boxes, bumps = tile_layout()
    world = spec.worldbody
    ground = world.add_body(name='tile_ground', mocap=True)  # lowered 1 m when 'all' picks another floor
    for name, pos, half, quat, rgba in boxes:
        ground.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=half, quat=quat, rgba=rgba,
                       contype=0, conaffinity=2, condim=3, group=TILE_GROUP, priority=1,
                       solref=SOLREF_HARD, solimp=SOLIMP_HARD)
    for k, (pos, r) in enumerate(bumps):
        ground.add_geom(name=f'tile_bump_{k}', type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=pos, size=[r, 0, 0],
                       rgba=(.62, .60, .56, 1.), contype=0, conaffinity=2, condim=3, group=TILE_GROUP, priority=1,
                       solref=SOLREF_HARD, solimp=SOLIMP_HARD)
    for name, kind, size, friction, rgba, curl in rug_items(dense):
        body = world.add_body(name=f'rug_{name}', mocap=True, pos=[0., 0., -1.])
        common = dict(contype=0, conaffinity=2, condim=3, group=TILE_GROUP, priority=1, rgba=rgba,
                      friction=[friction, .005, .0001])
        if kind == 'box':
            soft = dict(solref=SOLREF_RUG, solimp=SOLIMP_RUG) if size[2] >= .003 else dict(solref=SOLREF_HARD,
                                                                                         solimp=SOLIMP_HARD)
            body.add_geom(name=f'rug_{name}', type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=[0., 0., size[2]],
                          **common, **soft)
            if curl:
                body.add_geom(name=f'rug_{name}_curl', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                              size=[CURL_RADIUS, size[1] - CURL_RADIUS, 0.], pos=[size[0] - CURL_RADIUS, 0., CURL_RADIUS],
                              quat=_tilted(np.pi / 2, 0.), **common, **soft)
        else:  # a cable: capsules end to end, each turned a little from the last
            radius, *halves = size
            start, heading = np.zeros(2), 0.
            for k, h in enumerate(halves):
                d = np.array([np.cos(heading), np.sin(heading)])
                mid = start + d * h
                q = np.zeros(4)
                mujoco.mju_euler2Quat(q, np.array([0., np.pi / 2, heading]), 'XYZ')
                body.add_geom(name=f'rug_{name}_{k}', type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[radius, h, 0.],
                              pos=[mid[0], mid[1], radius], quat=q, solref=SOLREF_HARD, solimp=SOLIMP_HARD, **common)
                start, heading = start + 2 * d * h, heading + (.7 if k % 2 == 0 else -.9)


def floor_geoms(m):
    """The terrain's ground geoms besides the plane and the heightfields: the rough ground's caps, and the tiled
    floor's tiles, grout, bumps and rugs."""
    return [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith(('tile_', 'rug_', 'cap_'))]


def _rug_reach(body_name, m):
    """Radius in the floor plane of a rug body's geoms around its origin, and their centre's offset."""
    b = m.body(body_name).id
    geoms = np.flatnonzero(m.geom_bodyid == b)
    pts = []
    for g in geoms:
        s, p = m.geom_size[g], m.geom_pos[g][:2]
        r = np.hypot(s[0], s[1]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else s[1] + s[0]
        pts.append((p, r))
    centre = np.mean([p for p, _ in pts], axis=0)
    return max(np.linalg.norm(p - centre) + r for p, r in pts), centre


def place_rugs(env):
    """A new layout at each reset: each thin item somewhere on the patch, turned at random, clear of the start and
    of the others (by bounding circles; after 200 tries it may overlap one)."""
    pos, quat = rug_layout(env.model, env.np_random, env.terrain_model == 'tiled_dense')
    env.data.mocap_pos[:], env.data.mocap_quat[:] = pos, quat


def rug_layout_bank(m, n, seed=TILE_SEED, dense=False):
    """n layouts drawn as place_rugs draws them, for the GPU env to pick from at each reset: mocap_pos (n, nmocap, 3)
    and mocap_quat (n, nmocap, 4)."""
    rng = np.random.default_rng(seed)
    layouts = [rug_layout(m, rng, dense) for _ in range(n)]
    return np.stack([p for p, _ in layouts]), np.stack([q for _, q in layouts])


def rug_layout(m, rng, dense=False):
    """Every mocap body's pose for one layout (see place_rugs); bodies other than the rugs stay where the model has
    them."""
    pos = m.body_pos[m.body_mocapid >= 0][np.argsort(m.body_mocapid[m.body_mocapid >= 0])].copy()
    quat = m.body_quat[m.body_mocapid >= 0][np.argsort(m.body_mocapid[m.body_mocapid >= 0])].copy()
    room = TILE_PITCH * TILE_COUNT / 2 - RUG_MARGIN
    placed = []
    items = rug_items(dense)
    tries = 200 if len(items) == len(RUGS) else 40  # dense: crowded, so items may overlap (lie on each other)
    for name, *_ in items:
        reach, offset = _rug_reach(f'rug_{name}', m)
        for attempt in range(tries):
            yaw = rng.uniform(-np.pi, np.pi)
            centre = rng.uniform(-room + reach, room - reach, 2)
            if np.linalg.norm(centre) < reach + RUG_CLEAR:
                continue
            if attempt < tries - 1 and any(np.linalg.norm(centre - c) < reach + r for c, r in placed):
                continue
            break
        placed.append((centre, reach))
        c, s = np.cos(yaw), np.sin(yaw)
        origin = centre - np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
        idx = m.body_mocapid[m.body(f'rug_{name}').id]
        pos[idx] = [origin[0], origin[1], TILE_TOP]
        quat[idx] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
    return pos, quat


def tile_geoms(m):
    """The geoms of the fixed tiled floor (tiles, grout, cracks, bumps): its 'tile_ground' body's."""
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'tile_ground') < 0:
        return np.zeros(0, int)
    return np.flatnonzero(m.geom_bodyid == m.body('tile_ground').id)


def rug_frictions(env):
    """Each rug's own friction, after the reset's floor-friction randomisation set every ground geom alike."""
    m = env.model
    for name, kind, size, friction, rgba, curl in rug_items(env.terrain_model == 'tiled_dense'):
        for g in np.flatnonzero(m.geom_bodyid == m.body(f'rug_{name}').id):
            m.geom_friction[g, 0] = friction


def shapes(env, prefix=('tile_', 'rug_')):
    """The terrain's geoms for Studio, in world coordinates: type, position, quaternion (w, x, y, z), size (box: full
    sizes; sphere: radius; capsule: radius and length between the caps' centres), colour."""
    m, d = env.model, env.data
    out = []
    types = {int(mujoco.mjtGeom.mjGEOM_BOX): 'box', int(mujoco.mjtGeom.mjGEOM_SPHERE): 'sphere',
             int(mujoco.mjtGeom.mjGEOM_CAPSULE): 'capsule'}
    for g in range(m.ngeom):
        if not (m.geom(g).name or '').startswith(prefix) or int(m.geom_type[g]) not in types:
            continue
        kind, s = types[int(m.geom_type[g])], m.geom_size[g]
        size = (2 * s).tolist() if kind == 'box' else [float(s[0])] if kind == 'sphere' else [float(s[0]), 2 * float(s[1])]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        rgba = m.geom_rgba[g]
        out.append(dict(type=kind, position=[round(float(v), 6) for v in d.geom_xpos[g]],
                        quat=[round(float(v), 6) for v in q], size=[round(float(v), 6) for v in size],
                        color='#%02x%02x%02x' % tuple(int(round(255 * float(c))) for c in rgba[:3])))
    return out


def place_blocks(env, yaw):
    """Keep the course fixed during an episode, with a different approach at each reset."""
    c, s = np.cos(yaw), np.sin(yaw)
    for i, (forward, lateral, half) in enumerate(BLOCKS):
        body = env.model.body(f'block_{i}').id
        idx = env.model.body_mocapid[body]
        forward += env.np_random.uniform(-.12, .12)
        lateral += env.np_random.uniform(-.10, .10)
        env.data.mocap_pos[idx] = [c*lateral+s*forward, s*lateral-c*forward, half[2]]
        env.data.mocap_quat[idx] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]


def heights(extent=3.):
    x, y = np.meshgrid(np.linspace(-2*extent, 2*extent, round(80*extent)+1),
                       np.linspace(-extent, extent, round(40*extent)+1))
    wave = .5 + .22*np.sin(51*x+17*y)*np.cos(37*y) + .18*np.sin(73*y-29*x) + .1*np.cos(83*x+53*y)
    pad = np.clip((np.hypot(x-extent, y)-.18)/.15, 0, 1)
    h = (np.clip(wave, 0, 1)*pad*np.clip(x/.2, 0, 1)).astype(np.float32)
    return h / h.max()


def add_to_spec(spec, extent=3., relief=RELIEF, level=False):
    h = heights(extent)
    if level:
        h = np.zeros_like(h)
    spec.add_hfield(name='walk_terrain', nrow=h.shape[0], ncol=h.shape[1],
                    size=[2*extent, extent, relief, .1], userdata=h.ravel().tolist())
    # Retain the rigid plane for flat episodes, with matching CPU/GPU contacts. The heightfield hangs from a mocap
    # body 1 m down, and apply() raises it for rough episodes (FLOOR_BODIES).
    body = spec.worldbody.add_body(name='terrain_ground', mocap=True, pos=[-extent, 0., -1.])
    floor = body.add_geom(name='rough_floor', type=mujoco.mjtGeom.mjGEOM_HFIELD,
                          contype=1, conaffinity=1, condim=3)
    floor.hfieldname = 'walk_terrain'
    floor.priority = 1  # use the material's compliance rather than mixing with rigid feet
    floor.solref = SOLREF_HARD
    floor.solimp = SOLIMP_HARD
    _hard_plane(spec)


def _hard_plane(spec):
    plane = spec.geom('floor')
    plane.priority = 1
    plane.solref = SOLREF_HARD
    plane.solimp = SOLIMP_HARD


def cap_layout(seed=CAP_SEED):
    """One period of the rough ground: each cap's centre (x, y), within half a period of the body's origin, and its
    sphere's radius and centre height (below the plane; the cap is the part above z 0)."""
    rng = np.random.default_rng(seed)
    grid = (np.arange(CAP_GRID) + .5) * CAP_PERIOD / CAP_GRID - CAP_PERIOD / 2
    xy = np.stack(np.meshgrid(grid, grid, indexing='ij'), -1).reshape(-1, 2)
    xy = xy + rng.uniform(-CAP_JITTER, CAP_JITTER, xy.shape)
    height, base = rng.uniform(*CAP_HEIGHT, len(xy)), rng.uniform(*CAP_BASE, len(xy))
    radius = (base**2 + height**2) / (2 * height)
    return xy, radius, height - radius


def add_caps_to_spec(spec):
    """Rough ground: CAP_CELLS^2 copies of one period of caps, those within CAP_REACH of the square the torso stays
    in, in the mocap body 'cap_ground', compiled 1 m down like the other moving floors; apply() raises it for rough
    episodes and cap_origin() keeps it under the robot. The caps collide with the robot (contype 2) and the ball, not
    with the plane, the tiles or each other, and weigh nothing (a mocap body is not moved by forces)."""
    xy, radius, z = cap_layout()
    shifts = (np.arange(CAP_CELLS) - (CAP_CELLS - 1) / 2) * CAP_PERIOD
    body = spec.worldbody.add_body(name='cap_ground', mocap=True, pos=[0., 0., -1.])
    k = 0
    for sx in shifts:
        for sy in shifts:
            for (x, y), r, zc in zip(xy, radius, z):
                out = np.maximum(np.abs([x + sx, y + sy]) - CAP_PERIOD / 2, 0.)
                if np.hypot(*out) > CAP_REACH:
                    continue
                body.add_geom(name=f'cap_{k}', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0., 0.],
                              pos=[x + sx, y + sy, zc], contype=0, conaffinity=2, condim=3, priority=1,
                              solref=SOLREF_HARD, solimp=SOLIMP_HARD, density=0., rgba=CAP_RGBA)
                k += 1
    _hard_plane(spec)


def cap_origin(xy, xp=np):
    """Where the rough ground's body goes for a torso at xy (numpy or jax.numpy, xp): the nearest whole period from
    the world's origin, where the field looks the same as anywhere else; the torso is then within half a period of
    the body's centre, and its limbs well inside the field."""
    return CAP_PERIOD * xp.round(xy / CAP_PERIOD)


def cap_heights(x, y):
    """Height of the rough ground above the plane at world (x, y) (arrays of one shape), wherever the robot is."""
    xy, radius, z = cap_layout()
    du = (np.asarray(x)[..., None] - xy[:, 0] + CAP_PERIOD / 2) % CAP_PERIOD - CAP_PERIOD / 2
    dv = (np.asarray(y)[..., None] - xy[:, 1] + CAP_PERIOD / 2) % CAP_PERIOD - CAP_PERIOD / 2
    top = np.sqrt(np.maximum(radius**2 - du**2 - dv**2, 0.)) + z
    return np.maximum(top.max(-1), 0.)


def spec_for(xml_path, terrain, extent=3.):
    if terrain not in TERRAINS:
        raise ValueError(f'Unknown terrain {terrain!r}')
    spec = mujoco.MjSpec.from_file(str(xml_path))
    if terrain in ('mixed', 'rough', 'all'):
        add_caps_to_spec(spec)
    if terrain == 'home':  # CPU only: MuJoCo Warp drops contacts on so fine a heightfield (2026-12-14)
        add_home_to_spec(spec)
    elif terrain == 'field':
        add_to_spec(spec, extent, FIELD_ELEVATION, level=True)
    elif terrain == 'soft':
        plane = spec.geom('floor')
        plane.priority = 1
        plane.solref = SOLREF_SOFT
        plane.solimp = SOLIMP_SOFT
    elif terrain in ('tiled', 'tiled_dense', 'all'):
        _add_tiles(spec, dense=terrain == 'tiled_dense')
    elif terrain == 'obstacles':
        for i, (forward, lateral, half) in enumerate(BLOCKS):
            body = spec.worldbody.add_body(name=f'block_{i}', mocap=True, pos=[lateral, -forward, half[2]])
            body.add_geom(name=f'block_{i}', type=mujoco.mjtGeom.mjGEOM_BOX, size=half,
                          contype=1, conaffinity=2, group=BLOCK_GROUP, rgba=[.95, .45, .11, 1.])
    return spec


def apply(env, kind):
    """Choose a terrain at reset; its geometry is the same as rendered in Studio."""
    if kind == 'mixed':
        kind = str(env.np_random.choice(('flat', 'rough')))
    if kind == 'all':
        names, shares = zip(*ALL_FLOORS)
        kind = str(env.np_random.choice(names, p=shares))
    if kind == 'tiled_dense' and env.terrain_model == 'tiled_dense':
        kind = 'tiled'  # the same floor, with more on it
    if kind == 'field' and env.terrain_model == 'field':
        kind = 'rough'  # the same heightfield geom and random starts; only the heights differ
    elif kind not in LABELS and kind != 'home':
        raise ValueError(f'Unknown terrain {kind!r}')
    m, g = env.model, env.floor_id
    if (kind != env.terrain_model and not (env.terrain_model == 'mixed' and kind in ('flat', 'rough'))
            and not (env.terrain_model == 'field' and kind == 'rough')
            and not (env.terrain_model == 'tiled_dense' and kind == 'tiled')
            and not (env.terrain_model == 'all' and kind in ('flat', 'rough', 'tiled'))):
        raise ValueError(f'Environment was not constructed for {kind!r}')
    env.terrain_kind = kind
    if kind == 'tiled':
        rug_frictions(env)
    # The floors that move (FLOOR_BODIES) are mocap bodies, placed through data at each reset. Until 2026-12-14 they
    # were static geoms moved through model.geom_pos, which neither simulator follows: MuJoCo ignored the plane's
    # 1 m drop on rough ground (a geom compiled at its body's origin is posed with the body, geom_sameframe) and kept
    # the heightfield's bounding volume 1 m down (its mid-phase then never paired it with a link of two collision
    # geoms: the hands, forearms and thighs went through the bumps onto the plane under them), and MuJoCo Warp poses
    # a static geom once, in make_data. The plane stays at z 0, the ground between the bumps.
    for body, z in floor_heights(m, kind).items():
        env.data.mocap_pos[m.body_mocapid[m.body(body).id], 2] = z
    if m.nhfield:
        if has_geom(m, 'home_floor'):
            m.geom_pos[m.geom('home_floor').id, 2] = 0. if kind == 'home' else -1.
        m.geom_solref[g] = SOLREF_HARD
        m.geom_solimp[g] = SOLIMP_HARD


def has_geom(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0


def has_body(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) >= 0


# The floors that move between episodes, as mocap bodies: each is at z 0 on its own kind of terrain, else 1 m down.
FLOOR_BODIES = {'cap_ground': 'rough', 'terrain_ground': 'rough', 'tile_ground': 'tiled'}


def floor_heights(m, kind):
    """z of each moving floor's mocap body in model m for an episode on `kind` (apply; the GPU env's reset)."""
    return {body: 0. if kind == raised else -1. for body, raised in FLOOR_BODIES.items()
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body) >= 0}


def description(env):
    kind = getattr(env, 'terrain_kind', 'flat')
    result = dict(kind=kind, label=LABELS[kind], soft=kind == 'soft')
    if kind == 'soft':
        result['infinite'] = True
    if kind == 'obstacles':
        result['blocks'] = []
        for i in range(len(BLOCKS)):
            gid = env.model.geom(f'block_{i}').id
            rot = env.data.geom_xmat[gid].reshape(3, 3)
            result['blocks'].append(dict(position=env.data.geom_xpos[gid].tolist(),
                                         size=(2*env.model.geom_size[gid]).tolist(),
                                         yaw=float(np.arctan2(rot[1, 0], rot[0, 0]))))
    if kind == 'tiled':
        result['shapes'] = shapes(env)
    if kind == 'rough' and has_body(env.model, 'cap_ground'):
        # The caps round the start, sampled on a grid in world coordinates (the field is the same wherever it is).
        half, cell = CAP_VIEW
        n = round(2 * half / cell) + 1
        x, y = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
        h = cap_heights(x, y)
        result.update(heights=np.round(h, 5).ravel().tolist(), rows=n, cols=n, size=[2 * half, 2 * half])
    elif kind == 'rough':
        # The stress tests' heightfield: only transmit the selected 6m patch, already in world coordinates.
        extent = float(env.model.hfield_size[0, 1])
        full = heights(extent)
        h = full[:, full.shape[1]//2:]*RELIEF
        result.update(heights=h.ravel().tolist(), rows=h.shape[0], cols=h.shape[1], size=[2*extent, 2*extent])
    return result
