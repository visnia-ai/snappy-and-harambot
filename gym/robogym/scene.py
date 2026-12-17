"""What a task puts in the world beside the robot: terrain, and an object to reach for.

A task with a ``[terrain]`` or an ``[object]`` table runs its robot in a scene of its own (`scene_robot`): the robot's
model is built again (robot.extras["build_spec"]) with the scene added to the world after it, so every address the
robot's code uses (joints, sensors, feet) stays where it was; an object's free joint comes after the robot's in qpos.
The design's files are never touched, and a task without either gets the robot itself.

Terrain is one height field across bands laid side by side along y, each a kind of ground running along x:

    [terrain]
    length = 16.0             # m along x (the field is centred on the origin)
    cell = 0.02               # m, the grid
    seed = 0
    [[terrain.band]]
    name = "rough"            # a band: its kind, its width (m along y), its share of training starts, and the kind's
    kind = "rough"            # sizes: rough (amplitude m: peak-to-peak, wavelength m), steps (risers [lo, hi] m, tread
    width = 2.5               # m: up, up, down, down, repeated), ramp (slope_deg, rise m, flat m: a trapezoid
    share = 0.3               # wave, flat - up - top - down), flat
    amplitude = 0.02
    wavelength = 0.08

Episodes start at a random point of a band (by share, away from its edges), dropped onto the ground there. The
height under the base (`Terrain.height_at`) is what the height terms and the termination measure against.

An object is a box on the ground near the robot, placed at the start of every episode, for a claw to reach and grasp:

    [object]
    half = [0.01, 0.01, 0.01]  # m: a 2 cm cube
    mass = 0.01                # kg
    friction = 1.0
    x = [0.13, 0.19]           # m ahead of the base, robot frame, at the start
    y = [0.05, 0.12]           # m to one side (left or right, drawn per episode)
    palms = ["LF_palm_link", "RF_palm_link"]     # the claws: the body carrying each one's fixed jaw,
    fingers = ["LF_finger_link", "RF_finger_link"]  # the moving jaw's body,
    grasp = [[-0.0165, 0.095, 0.009], [-0.0165, -0.095, 0.009]]  # the point between the jaws, in each palm's frame

The scene adds a site at each grasp point and a touch sensor on each finger and on the object (robot.sensor:
"finger_touch", "object_touch").
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .robot import PREFIX, Robot, _variants, physics_hash


# ---------------------------------------------------------------------------------------------- terrain
@dataclass
class Band:
    name: str
    kind: str
    y0: float               # m, the band's edges
    y1: float
    share: float
    start_x: float          # m: where an evaluation walking +x starts (just before the band's first feature)


class Terrain:
    """A height field of bands (module docstring): heights (nrow, ncol) in m, row i at y = y0 + i cell, column j at
    x = x0 + j cell."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cell = float(cfg.get("cell", 0.02))
        length = float(cfg.get("length", 16.0))
        rng = np.random.default_rng(int(cfg.get("seed", 0)))
        bands = cfg["band"]
        width = sum(float(b["width"]) for b in bands)
        self.ncol = int(round(length / self.cell)) + 1
        self.nrow = int(round(width / self.cell)) + 1
        self.x0, self.y0 = -length / 2, -width / 2
        x = self.x0 + self.cell * np.arange(self.ncol)
        y = self.y0 + self.cell * np.arange(self.nrow)
        H = np.zeros((self.nrow, self.ncol))
        self.bands: list[Band] = []
        edge = self.y0
        taper = float(cfg.get("taper", 0.3))          # m: each band's ground fades to flat over this at its sides
        for b in bands:
            y0, y1 = edge, edge + float(b["width"])
            edge = y1
            rows = (y >= y0 - 1e-9) & (y < y1 - 1e-9) if y1 < self.y0 + width - 1e-9 else (y >= y0 - 1e-9)
            profile, start = self._profile(b, x, rng)
            fade = np.clip(np.minimum(y[rows] - y0, y1 - y[rows]) / max(taper, 1e-9), 0.0, 1.0)
            fade = 0.5 - 0.5 * np.cos(np.pi * fade)
            if profile.ndim == 1:
                H[rows] = fade[:, None] * profile[None, :]
            else:
                H[rows] = fade[:, None] * profile[: rows.sum()]
            self.bands.append(Band(b.get("name", b["kind"]), b["kind"], y0, y1, float(b.get("share", 1.0)), start))
        H = np.maximum(H, 0.0)                         # nothing below the floor's level: flat ground is at 0
        self.heights = H
        self.top = float(max(H.max(), 1e-4))

    def _profile(self, b: dict, x: np.ndarray, rng) -> tuple[np.ndarray, float]:
        """Heights along x (ncol,) for one band, or (rows, ncol) for one that varies across too; and where an
        evaluation walking +x starts."""
        kind = b["kind"]
        if kind == "flat":
            return np.zeros_like(x), -1.0
        if kind == "rough":
            # smoothed noise: a grid of random heights every wavelength / 2, interpolated (cosine), scaled to amplitude
            amp, wave = float(b.get("amplitude", 0.02)), float(b.get("wavelength", 0.08))
            step = max(wave / 2, self.cell)
            ny = int(np.ceil(float(b["width"]) / step)) + 2
            nx = int(np.ceil((x[-1] - x[0]) / step)) + 2
            knots = rng.uniform(0.0, 1.0, (ny, nx)) * amp
            yy = np.arange(int(round(float(b["width"]) / self.cell)) + 2) * self.cell / step
            xx = (x - x[0]) / step

            def smooth(t):
                i = np.floor(t).astype(int)
                f = t - i
                return i, 0.5 - 0.5 * np.cos(np.pi * f)
            iy, fy = smooth(yy)
            ix, fx = smooth(xx)
            a = knots[iy][:, ix] * (1 - fx) + knots[iy][:, ix + 1] * fx
            c = knots[iy + 1][:, ix] * (1 - fx) + knots[iy + 1][:, ix + 1] * fx
            return a * (1 - fy[:, None]) + c * fy[:, None], -1.0
        if kind == "steps":
            # up, up, down, down: treads of `tread` m, risers drawn from [lo, hi] m; the first riser at x = 0
            lo, hi = b.get("risers", [0.015, 0.015])
            tread = float(b.get("tread", 0.5))
            k = np.floor(x / tread).astype(int)                 # tread index (negative before the first riser)
            period, phase = np.clip(k // 4, 0, None), np.mod(k, 4)
            n = int(period.max()) + 1
            ra, rb = rng.uniform(lo, hi, n), rng.uniform(lo, hi, n)
            out = np.select([phase == 0, phase == 1, phase == 2], [ra[period], ra[period] + rb[period], ra[period]], 0.0)
            out[x < 0] = 0.0                            # flat before the first riser, so an evaluation starts level
            return out, -0.25
        if kind == "ramp":
            # flat, up at slope_deg to rise, top flat, down: the first slope starts at x = 0
            slope = np.radians(float(b.get("slope_deg", 10.0)))
            rise = float(b.get("rise", 0.06))
            flat = float(b.get("flat", 0.6))
            run = rise / np.tan(slope)
            period = 2 * (run + flat)
            t = np.mod(x, period)
            out = np.where(t < run, t * np.tan(slope), np.where(t < run + flat, rise,
                           np.where(t < 2 * run + flat, rise - (t - run - flat) * np.tan(slope), 0.0)))
            out[x < 0] = 0.0
            return out, -0.25
        raise ValueError(f"terrain band kind {kind!r}: want flat, rough, steps or ramp")

    # ---- the model
    def add_to(self, spec: mujoco.MjSpec, floor: mujoco.MjsGeom) -> None:
        """The height field as a geom of the world, with the floor's friction; the floor plane goes 2 mm under it."""
        rx = (self.ncol - 1) * self.cell / 2
        ry = (self.nrow - 1) * self.cell / 2
        spec.add_hfield(name=PREFIX + "terrain", size=[rx, ry, self.top, 0.05], nrow=self.nrow, ncol=self.ncol,
                        userdata=(self.heights / self.top).ravel().astype(np.float32).tolist())
        spec.worldbody.add_geom(name=PREFIX + "terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=PREFIX + "terrain",
                                pos=[self.x0 + rx, self.y0 + ry, 0.0], friction=floor.friction, contype=1,
                                conaffinity=1, rgba=[0.62, 0.6, 0.55, 1.0])
        floor.pos = [floor.pos[0], floor.pos[1], floor.pos[2] - 0.002]
        light = spec.worldbody.add_light(name=PREFIX + "terrain_sun", pos=[0, 0, 3], dir=[0.3, 0.2, -1.0],
                                         diffuse=[0.6, 0.6, 0.6], castshadow=False)   # the field is wide: light all
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL                          # of it (pictures only)

    # ---- heights
    def height_at(self, X, xy):
        """The ground's height (m) under world points xy (B, 2), bilinear in the grid; X: the array interface."""
        if not hasattr(self, "_h"):
            self._h = {}
        key = X.name + str(getattr(X, "device", ""))
        if key not in self._h:
            self._h[key] = X.asarray(self.heights)
        H = self._h[key]
        fx = X.clip((xy[:, 0] - self.x0) / self.cell, 0.0, self.ncol - 1.001)
        fy = X.clip((xy[:, 1] - self.y0) / self.cell, 0.0, self.nrow - 1.001)
        ix, iy = X.to_int(fx), X.to_int(fy)
        ax, ay = fx - X.float_(ix), fy - X.float_(iy)
        h00, h01 = H[iy, ix], H[iy, ix + 1]
        h10, h11 = H[iy + 1, ix], H[iy + 1, ix + 1]
        return (h00 * (1 - ax) + h01 * ax) * (1 - ay) + (h10 * (1 - ax) + h11 * ax) * ay

    def footprint_height(self, X, xy, radius: float):
        """The highest ground within `radius` of xy (a 5 x 5 sample): where a robot set down there first touches."""
        best = None
        for dx in np.linspace(-radius, radius, 5):
            for dy in np.linspace(-radius, radius, 5):
                h = self.height_at(X, xy + X.asarray(np.array([dx, dy])))
                best = h if best is None else X.maximum(best, h)
        return best

    def band_index(self, name: str) -> int:
        for k, b in enumerate(self.bands):
            if b.name == name:
                return k
        raise ValueError(f"no terrain band {name!r} (have {[b.name for b in self.bands]})")


# ---------------------------------------------------------------------------------------------- the object
class SceneObject:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.half = np.asarray(cfg.get("half", [0.01, 0.01, 0.01]), float)
        self.mass = float(cfg.get("mass", 0.01))
        self.x = [float(v) for v in cfg.get("x", [0.13, 0.19])]
        self.y = [float(v) for v in cfg.get("y", [0.05, 0.12])]
        self.palms, self.fingers = list(cfg["palms"]), list(cfg["fingers"])
        self.grasp = np.asarray(cfg["grasp"], float)
        if not (len(self.palms) == len(self.fingers) == len(self.grasp)):
            raise ValueError("[object]: palms, fingers and grasp must list the claws in the same order")

    def add_to(self, spec: mujoco.MjSpec, n_limbs: int) -> None:
        """A free box after the robot, colliding with the floor and with every limb (whose geoms carry one collision
        bit each, robot._limb_collisions), with friction; a grasp site on each palm; touch sensors on each finger and
        on the object."""
        S, O, G = mujoco.mjtSensor, mujoco.mjtObj, mujoco.mjtGeom
        every = 1 | sum(1 << (i + 1) for i in range(max(n_limbs, 30)))
        body = spec.worldbody.add_body(name=PREFIX + "object", pos=[0.3, 0.0, self.half[2]])
        body.add_freejoint(name=PREFIX + "object")
        body.add_geom(name=PREFIX + "object", type=G.mjGEOM_BOX, size=self.half.tolist(), mass=self.mass,
                      friction=[float(self.cfg.get("friction", 1.0)), 0.005, 0.0001], condim=4, contype=1,
                      conaffinity=every, rgba=[0.95, 0.75, 0.1, 1.0])
        body.add_site(name=PREFIX + "object_touch", type=G.mjGEOM_BOX, size=(self.half * 1.3 + 0.001).tolist(), group=4)
        for k, (palm, finger) in enumerate(zip(self.palms, self.fingers)):
            p, f = spec.body(palm), spec.body(finger)
            if p is None or f is None:
                raise ValueError(f"[object]: no body {palm!r} or {finger!r} in the model")
            p.add_site(name=f"{PREFIX}grasp_{k}", pos=self.grasp[k].tolist(), size=[0.004, 0, 0], group=4)
            # the finger's touch: a box around the whole finger (its geoms meet nothing but limbs and the object)
            f.add_site(name=f"{PREFIX}finger_{k}", type=G.mjGEOM_BOX, pos=[0, 0, 0], size=[0.08, 0.08, 0.08], group=4)
        for k in range(len(self.palms)):
            spec.add_sensor(name=f"{PREFIX}fingertouch_{k}", type=S.mjSENS_TOUCH, objtype=O.mjOBJ_SITE,
                            objname=f"{PREFIX}finger_{k}")
        for k in range(len(self.palms)):
            spec.add_sensor(name=f"{PREFIX}grasppos_{k}", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_SITE,
                            objname=f"{PREFIX}grasp_{k}")
        spec.add_sensor(name=f"{PREFIX}objecttouch", type=S.mjSENS_TOUCH, objtype=O.mjOBJ_SITE,
                        objname=PREFIX + "object_touch")


# ---------------------------------------------------------------------------------------------- a held item
ITEM_BIT = 1 << 30          # the collision bit of the claw's own pieces, which meet the item and nothing else
BODY_BIT = 1 << 29          # ... and of the robot's body, for the item alone (the body meets only the floor otherwise)
PARK = (0.0, 0.0, 2.0)      # m, world: where the person keeps the item until it is handed over (nothing reaches it)


def convex_pieces(verts: np.ndarray, faces: np.ndarray, axis: int, sign: float, start: float, slab: float,
                  min_extent: float = 2e-4) -> list[np.ndarray]:
    """A part's mesh cut across `axis` into convex pieces, as point sets whose hulls MuJoCo collides with: everything
    with sign * coordinate under `start` as one piece, then a slab every `slab` m. Each slab's points are the mesh's
    vertices inside it and the points where its edges cross the slab's two planes, so its hull is exactly the hull of
    the part's portion in that slab. A slender, curved part (a claw's jaw) comes out close to its own shape, where one
    hull of the whole link fills the room between the jaws."""
    s = sign * verts[:, axis]
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    e0, e1 = s[edges[:, 0]], s[edges[:, 1]]
    hi = float(s.max())
    planes = [-np.inf, start] + list(np.arange(start + slab, hi, slab)) + [np.inf] if hi > start else [-np.inf, np.inf]

    def crossing(c: float) -> np.ndarray:
        hit = (e0 - c) * (e1 - c) < 0
        t = (c - e0[hit]) / (e1[hit] - e0[hit])
        a, b = verts[edges[hit, 0]], verts[edges[hit, 1]]
        return a + t[:, None] * (b - a)

    cuts = {c: crossing(c) for c in planes if np.isfinite(c)}
    out = []
    for a, b in zip(planes[:-1], planes[1:]):
        pts = [verts[(s >= a) & (s <= b)]] + [cuts[c] for c in (a, b) if np.isfinite(c)]
        pts = np.concatenate(pts)
        if len(pts) >= 4 and (np.ptp(pts, 0) > min_extent).all():
            out.append(pts)
    return out


class HeldItem:
    """An item a person holds between a claw's open jaws until the claw has it ([item]; tasks/grasp-carry.toml):

        [item]
        palm = "RF_palm_link"              # the body carrying the claw's fixed jaw, and the finger (the moving jaw)
        finger = "RF_finger_link"
        mass = 0.025                       # kg
        friction = 0.3                     # the item's own (a contact takes the larger of its two geoms')
        boxes = [{ half = [0.042, 0.010, 0.007], pos = [0, 0, 0] }, ...]   # m, the item's frame: x along it, z the
                                                                            # way the jaws close on it, pos the centre
        hand_solref = [0.02, 1.0]          # the person's hold: a soft weld to their hand
        [item.jaws]                        # the claw's collision with the item, from the design's part meshes
        palm_parts = ["palm_shell", "grip_strip", "claw_pad", "J4_servo"]
        finger_parts = ["finger_jaw", "grip_strip", "finger_cap"]
        strip = "grip_strip"               # the part each jaw grips with (both bodies have one)
        start = { palm = 0.058, finger = 0.023 }   # m along the jaws: past this, each part is cut into slabs
        slab = 0.006
        friction = { grip_strip = 0.8, claw_pad = 0.8, finger_cap = 0.8 }   # the others: default_friction
        default_friction = 0.35

    One convex hull per link fills the room between a claw's jaws (robot._limb_collisions), so nothing could be held
    there: the claw's two bodies meet the item only through pieces cut from their own parts (convex_pieces, the parts
    read from the manifest's coloured glTF files, which carry every part by name), and their hulls no longer meet it.
    The person's hand is a mocap body the item is welded to (soft, hand_solref): the item waits at PARK until it is
    placed between the jaws (Env), and the hand lets go when told (the weld switched off). Sites mark the two grip
    faces (each strip's face nearest the other, midway along where they overlap with the claw shut) and the grip point
    between them; touch sensors cover each jaw's pieces."""

    def __init__(self, cfg: dict, visuals: str | None):
        self.cfg = cfg
        self.palm, self.finger = cfg["palm"], cfg["finger"]
        self.mass = float(cfg.get("mass", 0.025))
        self.boxes = [dict(half=np.asarray(b["half"], float), pos=np.asarray(b.get("pos", [0, 0, 0]), float))
                      for b in cfg["boxes"]]
        self.thickness = 2.0 * float(self.boxes[0]["half"][2])        # across the jaws, where they grip (box 0)
        if not visuals:
            raise ValueError("[item]: the claw's pieces are cut from the design's part meshes; the manifest has no "
                             "visuals folder")
        self.visuals = Path(visuals)

    def _parts(self, body: str, names: list[str]) -> dict:
        from .visuals import read_glb_parts

        path = self.visuals / f"{body}.glb"
        if not path.is_file():
            raise ValueError(f"[item]: no {path}")
        parts = read_glb_parts(path)
        missing = [n for n in names if n not in parts]
        if missing:
            raise ValueError(f"[item]: {path.name} has no parts {missing} (it has {sorted(parts)})")
        return {n: parts[n] for n in names}

    def add_to(self, spec: mujoco.MjSpec, base: str, feet: list[str] = ()) -> None:
        S, O, G = mujoco.mjtSensor, mujoco.mjtObj, mujoco.mjtGeom
        for geom in spec.body(base).geoms:                  # the body: the floor, and now the item too
            if geom.contype:
                geom.contype = geom.contype | BODY_BIT
        jaws = self.cfg.get("jaws", {})
        strip = jaws.get("strip", "grip_strip")
        fric, default = dict(jaws.get("friction", {})), float(jaws.get("default_friction", 0.35))
        start = dict(jaws.get("start", {"palm": 0.058, "finger": 0.023}))
        slab = float(jaws.get("slab", 0.006))
        palm, finger = spec.body(self.palm), spec.body(self.finger)
        if palm is None or finger is None:
            raise ValueError(f"[item]: no body {self.palm!r} or {self.finger!r} in the model")
        f_pos = np.asarray(finger.pos, float)                          # the finger's frame in the palm's (shut: J4 = 0)
        parts = {"palm": self._parts(self.palm, list(jaws.get("palm_parts", ["palm_shell", strip]))),
                 "finger": self._parts(self.finger, list(jaws.get("finger_parts", ["finger_jaw", strip])))}
        if strip not in parts["palm"] or strip not in parts["finger"]:
            raise ValueError(f"[item]: both jaws' parts must include their grip part {strip!r}")
        # Which way the jaws run (+-y of the palm: the right claw is the left one mirrored) and where they grip.
        fixed = parts["palm"][strip][0]
        moving = parts["finger"][strip][0] + f_pos
        sign = 1.0 if fixed[:, 1].mean() > 0 else -1.0
        lo = max((sign * fixed[:, 1]).min(), (sign * moving[:, 1]).min())
        hi = min((sign * fixed[:, 1]).max(), (sign * moving[:, 1]).max())
        if hi <= lo:
            raise ValueError("[item]: the two grip strips do not overlap along the jaws")
        s_g = 0.5 * (lo + hi)
        near_f = np.abs(sign * fixed[:, 1] - s_g) < 0.003
        near_m = np.abs(sign * moving[:, 1] - s_g) < 0.003
        up = 1.0 if fixed[:, 2].mean() > moving[:, 2].mean() else -1.0     # the fixed jaw's side of the mid-plane
        z_f = (fixed[near_f, 2] * up).min() * up                            # each strip's face toward the other
        z_m = (moving[near_m, 2] * up).max() * up
        x_g = float(fixed[:, 0].mean())
        self.grip_palm = np.array([x_g, sign * s_g, 0.5 * (z_f + z_m)])     # palm frame
        self.closed_gap = float(abs(z_f - z_m))
        self.jaw_axis = np.array([0.0, sign, 0.0])                          # palm frame: from the claw toward its tips
        palm.add_site(name=PREFIX + "item_fixed_face", pos=[x_g, sign * s_g, z_f], size=[0.002, 0, 0], group=4)
        finger.add_site(name=PREFIX + "item_finger_face", pos=[x_g, sign * s_g - f_pos[1], z_m], size=[0.002, 0, 0],
                        group=4)
        palm.add_site(name=PREFIX + "item_grip", pos=self.grip_palm.tolist(), size=[0.003, 0, 0], group=4)

        # The claw's pieces, and its two links' hulls taken off the item's collision bit (they keep the floor's and
        # the other limbs').
        self.n_pieces = {}
        for key, body in (("palm", palm), ("finger", finger)):
            for geom in body.geoms:
                if geom.contype & ~1:
                    geom.contype = geom.contype & 1
            pieces = []
            for name, (v, f) in parts[key].items():
                for k, pts in enumerate(convex_pieces(v, f, 1, sign, float(start[key]), slab)):   # (each in its frame)
                    mesh = f"{PREFIX}item_{key}_{name}_{k}"
                    spec.add_mesh(name=mesh, uservert=pts.ravel().tolist(), maxhullvert=32)
                    body.add_geom(name=mesh, type=G.mjGEOM_MESH, meshname=mesh, contype=ITEM_BIT, conaffinity=0,
                                  condim=4, friction=[float(fric.get(name, default)), 0.005, 0.0001], density=0.0,
                                  group=3, rgba=[0.9, 0.3, 0.3, 0.5])
                    pieces.append(pts)
            self.n_pieces[key] = len(pieces)
            allp = np.concatenate(pieces)
            jaw = allp[sign * allp[:, 1] >= float(start[key])]                 # the jaw's own pieces: the touch box
            c, half = 0.5 * (jaw.min(0) + jaw.max(0)), 0.5 * np.ptp(jaw, 0) + 0.002
            body.add_site(name=f"{PREFIX}item_{key}_touch", type=G.mjGEOM_BOX, pos=c.tolist(), size=half.tolist(),
                          group=4)

        # The item, the person's hand (a mocap body) and the weld between them, both at PARK.
        item = spec.worldbody.add_body(name=PREFIX + "item", pos=list(PARK))
        item.add_freejoint(name=PREFIX + "item")
        # the floor (the item's contype 1 meets its conaffinity 1), every limb, the claw's pieces and the body; not the
        # claw's two hulls, which now carry only bit 0 (and so meet the floor through the floor's own conaffinity)
        every = sum(1 << (i + 1) for i in range(28)) | ITEM_BIT | BODY_BIT
        friction = float(self.cfg.get("friction", 0.3))
        total = sum(float(np.prod(b["half"])) for b in self.boxes)
        for k, b in enumerate(self.boxes):
            item.add_geom(name=f"{PREFIX}item_{k}", type=G.mjGEOM_BOX, size=b["half"].tolist(), pos=b["pos"].tolist(),
                          mass=self.mass * float(np.prod(b["half"])) / total, friction=[friction, 0.005, 0.0001],
                          condim=4, contype=1, conaffinity=every, rgba=[0.85, 0.85, 0.9, 1.0])
        hand = spec.worldbody.add_body(name=PREFIX + "hand", pos=list(PARK), mocap=True)
        hand.add_site(name=PREFIX + "hand", size=[0.006, 0, 0], group=4)
        weld = spec.add_equality(name=PREFIX + "hand", type=mujoco.mjtEq.mjEQ_WELD, objtype=O.mjOBJ_BODY,
                                 name1=PREFIX + "item", name2=PREFIX + "hand")
        weld.data = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]                    # held where the hand is, as it is
        weld.solref = [float(v) for v in self.cfg.get("hand_solref", [0.02, 1.0])]
        for key in ("palm", "finger"):
            spec.add_sensor(name=f"{PREFIX}itemtouch_{key}", type=S.mjSENS_TOUCH, objtype=O.mjOBJ_SITE,
                            objname=f"{PREFIX}item_{key}_touch")
        for site in ("item_fixed_face", "item_finger_face", "item_grip"):
            spec.add_sensor(name=f"{PREFIX}pos_{site}", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_SITE,
                            objname=PREFIX + site)
        spec.add_sensor(name=f"{PREFIX}quat_item_grip", type=S.mjSENS_FRAMEQUAT, objtype=O.mjOBJ_SITE,
                        objname=PREFIX + "item_grip")
        # A foot on the claw's two bodies (the finger's tip cap, a claw pad) touches the item as it holds it, and its
        # touch sensor counts that too: its floor contacts alone, for the Env to read it down only on the floor.
        floor = next(g for g in spec.worldbody.geoms if g.type == G.mjGEOM_PLANE)
        self.claw_feet = []
        for name in feet:
            g = spec.geom(name)
            if g is not None and g.parent.name in (self.palm, self.finger):
                sensor = spec.add_sensor(name=f"{PREFIX}itemfootfloor_{name}", type=S.mjSENS_CONTACT,
                                         objtype=O.mjOBJ_GEOM, objname=name, reftype=O.mjOBJ_GEOM, refname=floor.name)
                sensor.intprm[0] = 1 << int(mujoco.mjtConDataField.mjCONDATA_FOUND)
                sensor.intprm[1], sensor.intprm[2] = 0, 1
                self.claw_feet.append(name)


# ---------------------------------------------------------------------------------------------- contact groups
def add_contact_group(spec: mujoco.MjSpec, floor, group: str, members: list[str]) -> None:
    """A task's own [contacts] group, as a manifest's (a task can test it: [termination] floor_contact): one contact
    sensor per member against the floor, reading how many contacts it has. A member is a geom name, or
    "subtree:<body>" for every geom of that body and the bodies below it (a whole arm: its geoms are unnamed)."""
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    for k, member in enumerate(members):
        if member.startswith("subtree:"):
            name = member[8:]
            if spec.body(name) is None:
                raise ValueError(f"task [contacts] {group!r}: no body {name!r}")
            objtype = O.mjOBJ_XBODY
        else:
            name = member
            if spec.geom(name) is None:
                raise ValueError(f"task [contacts] {group!r}: no geom {name!r}")
            objtype = O.mjOBJ_GEOM
        sensor = spec.add_sensor(name=f"{PREFIX}taskcontact_{group}_{k}", type=S.mjSENS_CONTACT, objtype=objtype,
                                 objname=name, reftype=O.mjOBJ_GEOM, refname=floor.name)
        sensor.intprm[0] = 1 << int(mujoco.mjtConDataField.mjCONDATA_FOUND)        # data: the number of contacts
        sensor.intprm[1], sensor.intprm[2] = 0, 1


# ---------------------------------------------------------------------------------------------- the robot in it
def scene_robot(robot: Robot, task: dict) -> Robot:
    """The robot in the task's scene ([terrain], [object]), or the robot itself when the task has neither. Cached on
    the robot, per scene."""
    t_cfg, o_cfg, c_cfg, i_cfg = task.get("terrain"), task.get("object"), task.get("contacts"), task.get("item")
    if not t_cfg and not o_cfg and not c_cfg and not i_cfg:
        return robot
    if o_cfg and i_cfg:
        raise ValueError(f"task {task['name']!r}: an [object] or an [item], not both")
    key = json.dumps([t_cfg, o_cfg, c_cfg, i_cfg], sort_keys=True)
    cache = robot.extras.setdefault("scenes", {})
    if key in cache:
        return cache[key]
    terrain = Terrain(t_cfg) if t_cfg else None
    obj = SceneObject(o_cfg) if o_cfg else None
    item = HeldItem(i_cfg, robot.extras.get("visuals")) if i_cfg else None
    base_build = robot.extras["build_spec"]

    def build_spec() -> mujoco.MjSpec:
        spec = base_build()
        floor = next(g for g in spec.worldbody.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE)
        if terrain is not None:
            terrain.add_to(spec, floor)
        if obj is not None:
            obj.add_to(spec, len(spec.body(robot.manifest["base_body"]).bodies))
        if item is not None:
            item.add_to(spec, robot.manifest["base_body"], robot.feet)
        for group, members in (c_cfg or {}).items():
            add_contact_group(spec, floor, group, members)
        return spec

    model = build_spec().compile()
    servo = robot.manifest.get("servo", {})
    if "force_limit_nm" in servo:                       # load_robot's experiments on the compiled model, again
        lim = float(servo["force_limit_nm"])
        model.actuator_forcelimited[:] = 1
        model.actuator_forcerange[:] = [-lim, lim]
    if "joint_damping" in servo:
        for a in range(model.nu):
            model.dof_damping[model.jnt_dofadr[model.actuator_trnid[a, 0]]] = float(servo["joint_damping"])
    nq0, nv0 = robot.model.nq, robot.model.nv
    settled = np.zeros(model.nq)
    settled[:nq0] = robot.settled_qpos
    sensor = dict(robot.sensor)
    if obj is not None:
        settled[nq0:nq0 + 7] = [0.3, 0.0, obj.half[2], 1.0, 0.0, 0.0, 0.0]
        O = mujoco.mjtObj

        def block(names):
            ids = [mujoco.mj_name2id(model, O.mjOBJ_SENSOR, n) for n in names]
            return slice(int(model.sensor_adr[ids[0]]), int(model.sensor_adr[ids[-1]] + model.sensor_dim[ids[-1]]))
        k = range(len(obj.palms))
        sensor.update(finger_touch=block([f"{PREFIX}fingertouch_{i}" for i in k]),
                      grasp_pos=block([f"{PREFIX}grasppos_{i}" for i in k]),
                      object_touch=block([f"{PREFIX}objecttouch"]))
    if item is not None:
        settled[nq0:nq0 + 7] = [*PARK, 1.0, 0.0, 0.0, 0.0]
        O = mujoco.mjtObj

        def one(name):
            k = mujoco.mj_name2id(model, O.mjOBJ_SENSOR, name)
            return slice(int(model.sensor_adr[k]), int(model.sensor_adr[k] + model.sensor_dim[k]))
        sensor.update(item_palm_touch=one(f"{PREFIX}itemtouch_palm"), item_finger_touch=one(f"{PREFIX}itemtouch_finger"),
                      item_fixed_face=one(f"{PREFIX}pos_item_fixed_face"),
                      item_finger_face=one(f"{PREFIX}pos_item_finger_face"),
                      item_grip=one(f"{PREFIX}pos_item_grip"), item_grip_quat=one(f"{PREFIX}quat_item_grip"))
        if item.claw_feet:                              # (the claw's foot on the floor, not on the item)
            k = [mujoco.mj_name2id(model, O.mjOBJ_SENSOR, f"{PREFIX}itemfootfloor_{f}") for f in item.claw_feet]
            sensor.update(item_claw_feet=slice(int(model.sensor_adr[k[0]]), int(model.sensor_adr[k[-1]] + 1)))
    contacts = dict(robot.contacts)
    for group in (c_cfg or {}):
        if group in contacts:
            raise ValueError(f"task [contacts] {group!r}: the manifest has a group of that name already")
        names = [model.sensor(k).name for k in range(model.nsensor)
                 if model.sensor(k).name.startswith(f"{PREFIX}taskcontact_{group}_")]
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, n) for n in names]
        contacts[group] = slice(int(model.sensor_adr[ids[0]]), int(model.sensor_adr[ids[-1]] + model.sensor_dim[ids[-1]]))
    feet_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f) for f in robot.feet]
    gain = True if robot.bam is None else ~np.isin(np.arange(robot.n), robot.bam_joints)
    extras = {k: v for k, v in robot.extras.items() if k not in ("visual_model", "scenes")}
    extras.update(build_spec=build_spec, terrain=terrain, object=obj, item=item, base_robot=robot, base_nq=nq0, base_nv=nv0,
                  contact_spare=3 if terrain is not None else 1)
    if item is not None:                                # where the item and the hand are in the model's arrays
        O = mujoco.mjtObj
        j = mujoco.mj_name2id(model, O.mjOBJ_JOINT, PREFIX + "item")
        extras.update(item_qadr=int(model.jnt_qposadr[j]), item_dadr=int(model.jnt_dofadr[j]),
                      item_eq=mujoco.mj_name2id(model, O.mjOBJ_EQUALITY, PREFIX + "hand"),
                      item_mocap=int(model.body_mocapid[mujoco.mj_name2id(model, O.mjOBJ_BODY, PREFIX + "hand")]))
    out = dataclasses.replace(
        robot, model=model,
        variants=_variants(model, feet_ids, len(robot.variants), int(robot.extras.get("variant_seed", 0)), servo_gain=gain),
        settled_qpos=settled, sensor=sensor, contacts=contacts, physics_hash=physics_hash(model, robot.bam, robot.home),
        poses={k: np.concatenate([v, settled[nq0:]]) for k, v in robot.poses.items()}, extras=extras)
    cache[key] = out
    return out
