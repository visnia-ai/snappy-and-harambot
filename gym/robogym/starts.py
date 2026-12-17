"""Where episodes begin, and the reference motions a task can track.

A task's ``[start]`` table names the kinds of start and their shares:

    [start]
    states = { fallen = 0.35, sit = 0.1, reference = 0.45, home = 0.1 }
    joint_noise = 0.1        # rad, on home and named poses
    reference_noise = 0.05   # rad, on points of the reference motion
    base_speed = 0.53        # heights/s, a random horizontal push at the start (home and named poses)
    base_spin = 0.3          # rad/s, about each axis

- ``home``: the robot's standing pose, settled (what every task without a [start] table uses).
- ``fallen``: lying on the floor. A bank of poses made by dropping the robot from 1.6 standing heights in a random
  orientation with its servos holding random angles, until it comes to rest (`make_fallen`); landings propped up on
  the limbs, not really down, are left out. Banks are cached under gym/cache/, keyed by the robot's physics hash
  (robot.physics_hash): a changed design, or a manifest that simulates it differently, makes them again.
- ``back``, ``side_left``, ``side_right``: lying on its back or on that side (`make_lying`: dropped that way up with
  its servos holding about the standing pose), banked and cached as ``fallen`` is; for getting up (tasks/getup.toml).
- ``reference``: a random point of the task's reference motion, the time along it set to match.
- any other name: a whole-robot pose the model names (a keyframe: Mico's ``sit``).

Every start is turned to a random heading. A reference motion is a robot's own data, named in its manifest:

    [references.getup]
    file = "../../robots/mico/mico-mujoco/mico/assets/getup_reference.npz"   # qpos (T, nq) at the control rate
    make = "cd robots/mico/mico-mujoco && ../../../.venv/bin/python scripts/getup_reference.py --save"

The file records the model it was made for (``mjcf_sha256``: the first 16 hex digits of the SHA-256 of the model
file, robot.model_hash) and its time step (``dt``); a reference made for another model, or at another rate, is
refused, with the command that remakes it.

A task's ``[reference] in_place = true`` says the reference was recorded where it happens (a climb onto a step of the
task's terrain): its starts keep the reference's base position and heading (a point of it as recorded; a standing
start at its first frame with home_at_start, else its last), are neither turned nor moved onto the terrain, and may be
shifted by up to ``in_place_noise`` m in x and y in training; tasks.py's ``track_position`` and ``max_position_error``
then hold the robot to where the reference is.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .robot import ROOT, Robot, _resolve

CACHE = ROOT / "cache"


def cache_dir() -> Path:
    """gym/cache/: pose banks, rebuilt when missing (ignored by git)."""
    CACHE.mkdir(exist_ok=True)
    ignore = CACHE / ".gitignore"
    if not ignore.exists():
        ignore.write_text("# pose banks made by robogym/starts.py: rebuilt when missing\n*\n")
    return CACHE


def pose_bank(robot: Robot, name: str, make, **params) -> np.ndarray:
    """make(robot, **params) -> (n, nq) poses, cached by the robot's physics hash and the parameters."""
    key = hashlib.md5(json.dumps([robot.physics_hash, name, params], sort_keys=True).encode()).hexdigest()[:12]
    path = cache_dir() / f"{robot.name}-{name}-{key}.npz"
    if path.exists():
        with np.load(path) as z:
            if str(z["physics_hash"]) == robot.physics_hash:
                return z["qpos"]
    qpos = make(robot, **params)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, qpos=qpos, physics_hash=robot.physics_hash, params=json.dumps(params))
    tmp.replace(path)
    return qpos


def make_fallen(robot: Robot, n: int = 1024, seed: int = 0, drop: float = 1.6, settle_s: float = 2.0,
                batch: int = 256) -> np.ndarray:
    """Poses of the robot lying on the floor, (n, nq) at x = y = 0 (Mico's make_fallen_states, for any robot):
    dropped from `drop` standing heights in a random orientation with its servos (its own servo model) holding
    random angles within the middle 70% of their range, kept once at rest if tilted past ~45 degrees or low."""
    from .sim import BatchSim

    rng = np.random.default_rng(seed)
    sim = BatchSim(robot, batch, seed=seed, variants=False)
    r, b, h = robot, robot.base_qpos, robot.home_height
    lo, hi = r.limits[:, 0], r.limits[:, 1]
    out: list[np.ndarray] = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 50:
            raise RuntimeError(f"{robot.name}: only {len(out)} of {n} fallen poses after {tries - 1} batches")
        qpos = np.tile(r.settled_qpos, (batch, 1))
        quat = rng.normal(size=(batch, 4))
        qpos[:, b:b + 2] = 0.0
        qpos[:, b + 2] = drop * h
        qpos[:, b + 3:b + 7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        targets = rng.uniform(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo), (batch, r.n))
        qpos[:, r.qpos_adr] = targets
        sim.set_state(None, qpos, np.zeros((batch, r.model.nv)))
        for _ in range(int(round(settle_s / r.dt))):
            sim.step(targets)
        q, v = sim.qpos.copy(), sim.qvel
        x, y = q[:, b + 4], q[:, b + 5]
        up = 1.0 - 2.0 * (x * x + y * y)
        keep = np.isfinite(q).all(1) & (np.abs(v).max(1) < 0.05) & ((up < 0.7) | (q[:, b + 2] < 0.53 * h))
        q[:, b:b + 2] = 0.0
        out.extend(q[keep])
    sim.close()
    return np.array(out[:n])


# Lying a given way up, for getting up from it: the roll about the forward axis the robot is dropped at, how long it
# is left to settle, and the test its pose must then pass (the base's axes in the world: "up" its z axis, "left" its
# y axis, z components). A crab does not rest on its side: dropped that way, four in five roll onto their back within
# 1.5 s (crab-hd1910). A side start is the moment after landing on it, then (still on that side, at rest or not; an
# episode starts it at rest); a back start is at rest.
LYING = {"back": (180.0, 2.5, lambda up, left: up < -0.6),
         "side_left": (-90.0, 0.4, lambda up, left: left < -0.6),         # its left side down
         "side_right": (90.0, 0.4, lambda up, left: left > 0.6)}


def make_lying(robot: Robot, way: str, n: int = 256, seed: int = 0, tilt_deg: float = 15.0, joint_noise: float = 0.3,
               drop: float = 1.2, batch: int = 128) -> np.ndarray:
    """Poses of the robot lying on its back or on one side ((n, nq) at x = y = 0), for getting up: dropped from `drop`
    standing heights rolled about its forward axis (LYING: 180 degrees on its back, -90 on its left side, 90 on its
    right), tipped up to `tilt_deg` about each axis more and turned to a random heading, its servos holding the
    standing pose disturbed by up to `joint_noise` rad; kept if, after LYING's settling time, it lies that way up (and
    on its back, has come to rest)."""
    from .sim import BatchSim

    roll, settle_s, keep_if = LYING[way]
    rng = np.random.default_rng(seed)
    sim = BatchSim(robot, batch, seed=seed, variants=False)
    r, b, h = robot, robot.base_qpos, robot.home_height
    lo, hi = r.limits[:, 0], r.limits[:, 1]
    out: list[np.ndarray] = []
    for tries in range(1, 51):
        qpos = np.tile(r.settled_qpos, (batch, 1))
        rx = np.radians(roll + rng.uniform(-tilt_deg, tilt_deg, batch))
        ry = np.radians(rng.uniform(-tilt_deg, tilt_deg, batch))
        yaw = rng.uniform(-np.pi, np.pi, batch)
        # world <- yaw about z, then pitch about y, then roll about x (the robot's own axes)
        cr, sr, cp, sp, cy, sy = np.cos(rx / 2), np.sin(rx / 2), np.cos(ry / 2), np.sin(ry / 2), np.cos(yaw / 2), np.sin(yaw / 2)
        quat = np.stack([cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
                         cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr], 1)
        qpos[:, b:b + 2] = 0.0
        qpos[:, b + 2] = drop * h
        qpos[:, b + 3:b + 7] = quat
        targets = np.clip(r.home + rng.uniform(-joint_noise, joint_noise, (batch, r.n)), lo, hi)
        qpos[:, r.qpos_adr] = targets
        sim.set_state(None, qpos, np.zeros((batch, r.model.nv)))
        for _ in range(int(round(settle_s / r.dt))):
            sim.step(targets)
        q, v = sim.qpos.copy(), sim.qvel
        w, x, y, z = (q[:, b + k] for k in range(3, 7))
        up, left = 1.0 - 2.0 * (x * x + y * y), 2.0 * (y * z + w * x)
        d = r.base_dof
        rest = (np.abs(v[:, d:d + 6]).max(1) < 0.1) if way == "back" else True
        keep = np.isfinite(q).all(1) & rest & keep_if(up, left)
        q[:, b:b + 2] = 0.0
        out.extend(q[keep])
        if len(out) >= n:
            break
    else:
        raise RuntimeError(f"{robot.name}: only {len(out)} of {n} poses lying on its {way} after 50 batches")
    sim.close()
    return np.array(out[:n])


def make_posed(robot: Robot, home: list[float], settle_s: float = 2.0) -> np.ndarray:
    """The robot standing in another pose than its own (a task's [home]: claws held up), (1, nq) at x = y = 0: the
    joints set to it, the base lowered until the lowest foot is 2 mm above the ground, held there by its servos until
    it settles."""
    import mujoco

    from .sim import BatchSim

    r, b = robot, robot.base_qpos
    q = r.settled_qpos.copy()
    q[r.qpos_adr] = np.clip(np.asarray(home, float), r.limits[:, 0], r.limits[:, 1])
    d = mujoco.MjData(r.model)
    d.qpos[:] = q
    mujoco.mj_forward(r.model, d)
    feet_z = d.sensordata[r.sensor["foot_pos"]].reshape(-1, 3)[:, 2]
    d.qpos[:] = r.settled_qpos
    mujoco.mj_forward(r.model, d)
    rest = d.sensordata[r.sensor["foot_pos"]].reshape(-1, 3)[:, 2].min()      # where the lowest foot site rests
    q[b + 2] += rest - feet_z.min() + 0.002
    sim = BatchSim(r, 1, seed=0, variants=False)
    sim.set_state(None, q[None])
    target = q[None, r.qpos_adr]
    for _ in range(int(round(settle_s / r.dt))):
        sim.step(target)
    out = sim.qpos.copy()
    sim.close()
    out[:, b:b + 2] = 0.0
    if not np.isfinite(out).all():
        raise RuntimeError(f"{robot.name} does not settle in the task's pose")
    return out


def mjcf_hash(path: str | Path) -> str:
    """The hash robogym keys a model file by (robot.model_hash): the first 16 hex digits of its SHA-256."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_reference(robot: Robot, name: str) -> np.ndarray:
    """The robot's reference motion `name` ([references.<name>] in its manifest): qpos (T, nq) at the control rate,
    checked against the model it was made for."""
    spec = robot.manifest.get("references", {}).get(name)
    if spec is None:
        raise ValueError(f"{robot.name} has no reference motion {name!r} (a [references.{name}] table in its manifest)")
    path = _resolve(spec["file"], Path(robot.extras["manifest_path"]).parent)
    remake = f" (make it: {spec['make']})" if spec.get("make") else ""
    if not path.exists():
        raise FileNotFoundError(f"{robot.name}: reference motion {name!r} not found at {path}{remake}")
    with np.load(path) as z:
        made_for = str(z["mjcf_sha256"]) if "mjcf_sha256" in z else None
        qpos = np.asarray(z["qpos"], float)
        dt = float(z["dt"]) if "dt" in z else None
    if made_for != robot.model_hash:
        raise ValueError(f"{robot.name}: reference motion {name!r} ({path}) was made for model "
                         f"{made_for or 'unknown (no mjcf_sha256 recorded)'}, not this one ({robot.model_hash}){remake}")
    if dt is not None and abs(dt - robot.dt) > 1e-9:
        raise ValueError(f"{robot.name}: reference motion {name!r} runs at {dt} s per step, the robot's control step "
                         f"is {robot.dt} s")
    if qpos.ndim != 2 or qpos.shape[1] != robot.model.nq:
        raise ValueError(f"{robot.name}: reference motion {name!r} has shape {qpos.shape}, expected (T, {robot.model.nq})")
    return qpos


class StartStates:
    """Draws start states for an environment's worlds, on its own arrays (numpy or torch): `sample(mask)`."""

    def __init__(self, env):
        r, X, task = env.robot, env.xp, env.task
        self.env, self.robot, self.xp = env, r, X
        cfg = dict(task.get("start", {}))
        shares = dict(cfg.get("states", {"home": 1.0}))
        if env.evaluate:                        # evaluation starts standing, still (or where reset_to puts it)
            shares = {"home": 1.0}
        self.kinds = [k for k, v in shares.items() if v > 0]
        if not self.kinds:
            raise ValueError(f"task {task['name']!r}: [start] states gives no start a share")
        p = np.array([shares[k] for k in self.kinds], float)
        self.p = X.asarray(p / p.sum())
        self.joint_noise = 0.0 if env.evaluate else float(cfg.get("joint_noise", 0.08))
        self.ref_noise = 0.0 if env.evaluate else float(cfg.get("reference_noise", 0.05))
        self.base_speed = 0.0 if env.evaluate else float(cfg.get("base_speed", 0.0)) * r.home_height
        self.base_spin = 0.0 if env.evaluate else float(cfg.get("base_spin", 0.0))
        self.poses, self.banks = {}, {}
        self.other_homes = {}                   # "pose_of:<task>": that task's [home], settled, and its joint angles
        # A task holding the robot in another pose ([home]) starts it there: that pose, settled (a bank of one).
        self.task_home = None
        if "home" in self.kinds and not np.allclose(env.home_np, r.home):
            self.task_home = X.asarray(pose_bank(r, "task-home", make_posed, home=[round(float(v), 6) for v in env.home_np])[0])
            self.home_t = X.asarray(env.home_np)
        for kind in self.kinds:
            if kind == "fallen":
                bank = pose_bank(r, "fallen", make_fallen, n=int(cfg.get("bank_size", 1024)))
                self.banks[kind] = X.asarray(bank)
            elif kind in LYING:
                bank = pose_bank(r, kind, make_lying, way=kind, n=int(cfg.get("bank_size", 256)))
                self.banks[kind] = X.asarray(bank)
            elif kind == "reference":
                if env.ref_qpos is None:
                    raise ValueError(f"task {task['name']!r}: a 'reference' start needs a [reference] to track")
            elif kind.startswith("pose_of:"):
                # another task's standing pose (its [home]): where a skill switch hands the robot over from, so a
                # policy can learn the transition (2026-10-21: claws down from a walk, up from pose B)
                from .tasks import load_task
                other = load_task(kind.split(":", 1)[1])
                home = np.array(r.home, float)
                for j, v in other.get("home", {}).items():
                    if j in r.joints:
                        home[r.joints.index(j)] = float(v)
                bank = pose_bank(r, f"pose-of-{other['name']}", make_posed, home=[round(float(v), 6) for v in home])
                self.other_homes[kind] = (X.asarray(bank[0]), X.asarray(home))
            elif kind not in ("home", "robot_home"):
                if kind not in r.poses:
                    raise ValueError(f"task {task['name']!r}: start {kind!r} is neither home, fallen, reference nor "
                                     f"a pose of {r.name} (its keyframes: {sorted(r.poses)})")
                q = r.poses[kind].copy()
                q[r.base_qpos:r.base_qpos + 2] = 0.0
                self.poses[kind] = X.asarray(q)
        self.qadr = X.index(r.qpos_adr)
        self.lo, self.hi = X.asarray(r.limits[:, 0]), X.asarray(r.limits[:, 1])
        # [reference] in_place: the reference was recorded where it happens (a climb on the task's terrain, 2026-10-22),
        # so its starts keep its base position and heading: a point of it as it is, and a standing start its first frame
        # (its last without home_at_start); nothing is turned to a random heading or moved onto the terrain (Env._reset).
        # in_place_noise: m of random shift in x and y, in training only.
        rc = env.ref_cfg or {}
        self.in_place = bool(rc.get("in_place")) and env.ref_qpos is not None
        self.place_noise = 0.0 if env.evaluate else float(rc.get("in_place_noise", 0.0))

    def sample(self, mask):
        """(qpos (B, nq), qvel (B, nv), kind index (B,), reference time (B,)) for every world; the caller applies
        them under `mask`."""
        from .sim import quat_mul

        X, r, env = self.xp, self.robot, self.env
        B, b = env.B, r.base_qpos
        which = X.categorical(self.p, B) if len(self.kinds) > 1 else X.ints(B, 0)
        qpos = None
        ref_t = X.zeros(B)
        moving = X.zeros(B)                     # 1 where the start gets a random base velocity (home and poses)
        for k, kind in enumerate(self.kinds):
            if kind == "home" and self.in_place:    # standing where the reference begins (or ends), as recorded
                first = bool((env.ref_cfg or {}).get("home_at_start"))
                q = X.tile(env.ref_qpos[0 if first else env.ref_qpos.shape[0] - 1], B)
                if self.joint_noise:
                    q[:, self.qadr] = q[:, self.qadr] + X.uniform(-self.joint_noise, self.joint_noise, (B, r.n))
                kick, t = 1.0, (0.0 if first else env.ref_duration)
            elif kind == "home" and self.task_home is not None:
                q = X.tile(self.task_home, B)
                noisy = X.tile(self.home_t, B)
                if self.joint_noise:
                    noisy = noisy + X.uniform(-self.joint_noise, self.joint_noise, (B, r.n))
                q[:, self.qadr] = noisy
                q[:, b + 2] = q[:, b + 2] + 0.004                       # dropped from a hair above the ground
                kick, t = 1.0, 0.0
            elif kind == "home":                # (with a reference: standing is where it ends, as a get-up's, unless
                q, _ = env.sim.home_state(mask, self.joint_noise)     # [reference] home_at_start: a flip's begins there)
                at_end = env.ref_qpos is not None and not (env.ref_cfg or {}).get("home_at_start")
                kick, t = 1.0, (env.ref_duration if at_end else 0.0)
            elif kind == "robot_home":         # the robot's own standing pose, though the task stands in another
                q, _ = env.sim.home_state(mask, self.joint_noise)
                kick, t = 1.0, 0.0
            elif kind in self.other_homes:
                pose, home = self.other_homes[kind]
                q = X.tile(pose, B)
                noisy = X.tile(home, B)
                if self.joint_noise:
                    noisy = noisy + X.uniform(-self.joint_noise, self.joint_noise, (B, r.n))
                q[:, self.qadr] = noisy
                q[:, b + 2] = q[:, b + 2] + 0.004
                kick, t = 1.0, 0.0
            elif kind in self.banks:            # fallen, or lying on its back or a side
                bank = self.banks[kind]
                q = X.copy(bank[X.integers(bank.shape[0], B)])
                kick, t = 0.0, 0.0
            elif kind == "reference":
                i = X.integers(env.ref_qpos.shape[0], B)
                q = X.copy(env.ref_qpos[i])
                if not self.in_place:
                    q[:, b:b + 2] = 0.0
                if self.ref_noise:
                    q[:, self.qadr] = q[:, self.qadr] + X.uniform(-self.ref_noise, self.ref_noise, (B, r.n))
                kick, t = 0.0, X.float_(i) * r.dt
            else:
                q = X.tile(self.poses[kind], B)
                if self.joint_noise:
                    q[:, self.qadr] = q[:, self.qadr] + X.uniform(-self.joint_noise, self.joint_noise, (B, r.n))
                kick, t = 1.0, 0.0
            placed = self.in_place and kind in ("home", "reference")
            if placed:
                if self.place_noise:
                    q[:, b:b + 2] = q[:, b:b + 2] + X.uniform(-self.place_noise, self.place_noise, (B, 2))
            elif kind not in ("home", "robot_home") or (kind == "home" and self.task_home is not None):
                # (home_state turns its own; the others turn here)
                yaw = X.uniform(-np.pi, np.pi, B)
                zero = X.zeros(B)
                turn = X.stack([X.cos(yaw / 2), zero, zero, X.sin(yaw / 2)], 1)
                q[:, b + 3:b + 7] = quat_mul(X, turn, q[:, b + 3:b + 7])
            q[:, self.qadr] = X.clip(q[:, self.qadr], self.lo, self.hi)
            sel = which == k
            if qpos is None:
                qpos = q
            else:
                qpos = X.where(sel[:, None], q, qpos)
            ref_t = X.where(sel, t, ref_t)
            if kick:
                moving = X.where(sel, 1.0, moving)
        qvel = X.zeros((B, r.model.nv))
        if self.base_speed or self.base_spin:
            d = r.base_dof
            qvel[:, d:d + 2] = X.uniform(-self.base_speed, self.base_speed, (B, 2)) * moving[:, None]
            qvel[:, d + 3:d + 6] = X.uniform(-self.base_spin, self.base_spin, (B, 3)) * moving[:, None]
        return qpos, qvel, which, ref_t
