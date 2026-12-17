"""A robot, as the gym sees it: a MuJoCo model plus a short manifest.

The model comes from wherever the design lives (a generated MJCF, read in
place, so regenerating the design changes what gets trained). The manifest says
the few things a model file cannot: which body is the base, where the IMU is,
which geoms are feet, what pose "standing" is, and what the servos are rated for.

Nothing here knows about any particular robot. Loading a robot never edits its
files: the sensors the gym needs are added to an in-memory copy.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import os
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PREFIX = "rg_"      # every sensor and site the gym adds carries this, to stay clear of the design's names


@dataclass
class Robot:
    name: str
    manifest: dict
    model: mujoco.MjModel               # nominal
    variants: list[mujoco.MjModel]      # nominal first, then randomised copies of it
    model_hash: str                     # of the design's model file, so a stale policy can be spotted
    joints: list[str]                   # actuated joints, in action order (the model's actuator order)
    qpos_adr: np.ndarray                # (n,) address of each actuated joint in qpos
    dof_adr: np.ndarray                 # (n,)
    limits: np.ndarray                  # (n, 2) rad
    home: np.ndarray                    # (n,) standing pose
    feet: list[str]
    base_qpos: int                      # address of the free joint in qpos (7 values)
    base_dof: int                       # ... and in qvel (6 values)
    sensor: dict[str, slice]            # gyro, accel, linvel, torque, touch, foot_vel, foot_pos
    settled_qpos: np.ndarray            # standing at home, servos holding
    home_height: float                  # base height in that pose, m
    stand_torque: np.ndarray            # (n,) servo torque while standing, N m
    rated_nm: np.ndarray                # (n,) continuous torque rating
    stall_nm: np.ndarray                # (n,)
    noload_rad_s: np.ndarray            # (n,)
    sim_dt: float
    decimation: int
    action_scale: float
    action_filter: float                # share of each new action applied per control step; 1 = unfiltered
    mass: float
    extras: dict = field(default_factory=dict)
    bam: object = None                  # a robogym.bam.BamServo when the manifest asks for BAM's servo model
    bam_joints: np.ndarray | None = None  # indices (in action order) of the joints BAM drives; the rest are position servos
    contacts: dict[str, slice] = field(default_factory=dict)  # manifest [contacts]: group -> its contact sensors
    poses: dict[str, np.ndarray] = field(default_factory=dict)  # named whole-robot poses (qpos): the model's keyframes
    physics_hash: str = ""              # of the compiled model as simulated (geometry, masses, servos): keys pose banks

    @property
    def mixed_servos(self) -> bool:
        return self.bam is not None and len(self.bam_joints) < len(self.joints)

    @property
    def n(self) -> int:
        return len(self.joints)

    @property
    def dt(self) -> float:
        return self.sim_dt * self.decimation


def _resolve(path: str, base: Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _home_pose(spec_home, base: Path) -> dict[str, float]:
    """``home`` is an inline table of joint angles, or {file, key} pointing into a JSON file."""
    if spec_home is None:
        return {}
    if "file" in spec_home:
        data = json.loads(_resolve(spec_home["file"], base).read_text())
        for part in str(spec_home.get("key", "")).split("."):
            if part:
                data = data[part]
        return {k: float(v) for k, v in data.items()}
    return {k: float(v) for k, v in spec_home.items()}


def _manifest_home(manifest: dict, base: Path) -> dict[str, float]:
    """The design's standing pose, with the manifest's own changes to it laid on top.

    ``[home_override]`` lets the gym try a different stance (claws laid down, a wider
    track) without touching the design's files: only the joints it names change.
    """
    pose = _home_pose(manifest.get("home"), base)
    pose.update({k: float(v) for k, v in manifest.get("home_override", {}).items()})
    return pose


def _find_feet(spec: mujoco.MjSpec, wanted: list[str], what: str = "foot") -> list[str]:
    """Resolve the manifest's ``feet`` to geom names.

    An entry is a geom name, a shell-style pattern (``*_foot``), or ``class:foot`` for
    every named geom of that default class. Patterns and classes survive a design that
    is still being reshaped, where a foot gets renamed or split in two between builds.
    """
    names: list[str] = []
    for entry in wanted:
        if entry.startswith("class:"):
            hits = [g.name for g in spec.geoms if g.name and g.classname.name == entry[6:]]
        else:
            hits = [g.name for g in spec.geoms if g.name and fnmatch.fnmatchcase(g.name, entry)]
        if not hits:
            raise ValueError(f"manifest {what} {entry!r} matches no geom in the model")
        names += [h for h in hits if h not in names]
    return names


def _limb_collisions(spec: mujoco.MjSpec, manifest: dict) -> None:
    """Let limbs touch each other and the floor, as the parts they model would.

    Design files made for simulation often collide nothing but their feet, so a policy is
    free to pass one leg through another, which no printed part can. With
    ``self_collision = true`` every limb's meshes collide, as convex hulls, with the
    floor and with every *other* limb. A limb is everything hanging off one child body
    of the base. Links of the same limb never test against each other: neighbouring
    hulls overlap by construction. The base keeps its own collision shape against the
    floor but not against the legs, whose roots sit inside it. A link that carries a foot
    meets the floor only through that foot, so the stance the design was solved for
    stays the same.
    """
    G = mujoco.mjtGeom
    base = spec.body(manifest["base_body"])
    feet = set(_find_feet(spec, manifest.get("feet", [])))
    limbs = [b for b in base.bodies]
    if len(limbs) > 30:
        raise ValueError("too many limbs for one collision bit each")
    every = sum(1 << (i + 1) for i in range(len(limbs)))
    for geom in base.geoms:                                     # body: floor only
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 1, 0
    def visit(body, bit: int, beyond_foot: bool) -> None:
        at_foot = beyond_foot or any(g.name in feet for g in body.geoms)
        for geom in body.geoms:
            if geom.name in feet:
                geom.contype, geom.conaffinity = 1 | bit, every & ~bit
            elif geom.type == G.mjGEOM_MESH or geom.contype or geom.conaffinity:
                geom.contype = bit if at_foot else 1 | bit      # from the foot outward, only the foot meets the floor
                geom.conaffinity = every & ~bit
                geom.condim = 1                                 # frictionless: it only stops parts passing through
                if geom.type == G.mjGEOM_MESH:
                    spec.mesh(geom.meshname).maxhullvert = 64   # a light hull: what collides is the hull anyway
        for child in body.bodies:
            visit(child, bit, at_foot)

    for i, limb in enumerate(limbs):
        visit(limb, 1 << (i + 1), False)


def _add_instruments(spec: mujoco.MjSpec, manifest: dict) -> None:
    """Sensors for observation, reward and vetting, added to the in-memory model only."""
    S, O, G = mujoco.mjtSensor, mujoco.mjtObj, mujoco.mjtGeom
    if not any(g.type == G.mjGEOM_PLANE for g in spec.worldbody.geoms):
        spec.worldbody.add_geom(name=PREFIX + "floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05])
    floor = next(g for g in spec.worldbody.geoms if g.type == G.mjGEOM_PLANE)
    if not floor.name:
        floor.name = PREFIX + "floor"

    base = spec.body(manifest["base_body"])
    imu = manifest.get("imu_site") or PREFIX + "imu"
    if spec.site(imu) is None:
        base.add_site(name=imu)                      # no IMU drawn: assume it sits at the base origin
        manifest["imu_site"] = imu
    forward = manifest.get("forward", "+x")          # the robot's forward axis in its base (and IMU) frame
    if forward != "+x":
        # The instruments ride a copy of the IMU site turned about z so that its x points forward: commands,
        # tracking and the observation then mean the same for every robot, whatever frame its CAD was drawn in.
        turn = {"+y": np.pi / 2, "-x": np.pi, "-y": -np.pi / 2}[forward]
        src = spec.site(imu)
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.asarray(src.quat, float), np.array([np.cos(turn / 2), 0.0, 0.0, np.sin(turn / 2)]))
        src.parent.add_site(name=PREFIX + "imu_fwd", pos=src.pos, quat=q, size=[0.002, 0, 0], group=4)
        imu = PREFIX + "imu_fwd"
    for kind, tag in ((S.mjSENS_GYRO, "gyro"), (S.mjSENS_ACCELEROMETER, "accel"), (S.mjSENS_VELOCIMETER, "linvel")):
        spec.add_sensor(name=PREFIX + tag, type=kind, objtype=O.mjOBJ_SITE, objname=imu)
    for act in spec.actuators:
        spec.add_sensor(name=f"{PREFIX}torque_{act.name}", type=S.mjSENS_ACTUATORFRC,
                        objtype=O.mjOBJ_ACTUATOR, objname=act.name)

    manifest["feet"] = _find_feet(spec, manifest["feet"])
    # One site per foot, the foot geom's shape a little enlarged: a touch sensor
    # reports the normal force of contacts on that body which fall inside it.
    # A mesh foot (a pad modelled as itself) gets a box site around its mesh, which only a compiled model knows.
    meshy = any(spec.geom(f) is not None and spec.geom(f).type == mujoco.mjtGeom.mjGEOM_MESH for f in manifest["feet"])
    pre = spec.compile() if meshy else None
    for foot in manifest["feet"]:
        geom = spec.geom(foot)
        if geom is None:
            raise ValueError(f"manifest names a foot geom the model does not have: {foot!r}")
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            g = mujoco.mj_name2id(pre, mujoco.mjtObj.mjOBJ_GEOM, foot)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, pre.geom_quat[g])
            centre, half = pre.geom_aabb[g, :3], pre.geom_aabb[g, 3:]
            geom.parent.add_site(name=PREFIX + foot, type=mujoco.mjtGeom.mjGEOM_BOX,
                                 pos=pre.geom_pos[g] + R.reshape(3, 3) @ centre, quat=pre.geom_quat[g],
                                 size=half * 1.3 + 0.001, group=4)
            continue
        site = geom.parent.add_site(name=PREFIX + foot, type=geom.type, pos=geom.pos, quat=geom.quat,
                                    size=[s * 1.3 for s in geom.size], group=4)
        if not np.isnan(geom.fromto[0]):
            site.fromto = geom.fromto
    for kind, tag in ((S.mjSENS_TOUCH, "touch"), (S.mjSENS_FRAMELINVEL, "footvel"), (S.mjSENS_FRAMEPOS, "footpos")):
        for foot in manifest["feet"]:
            spec.add_sensor(name=f"{PREFIX}{tag}_{foot}", type=kind, objtype=O.mjOBJ_SITE, objname=PREFIX + foot)
    # Named groups of geoms whose touching the floor a task can test (`[contacts]`: Mico's head, say, which ends a
    # posture episode): one contact sensor per geom, reading how many contacts it has with the floor.
    for group, geoms in manifest.get("contacts", {}).items():
        for name in _find_feet(spec, list(geoms), f"contact group {group!r} geom"):
            sensor = spec.add_sensor(name=f"{PREFIX}contact_{group}_{name}", type=S.mjSENS_CONTACT,
                                     objtype=O.mjOBJ_GEOM, objname=name, reftype=O.mjOBJ_GEOM, refname=floor.name)
            sensor.intprm[0] = 1 << int(mujoco.mjtConDataField.mjCONDATA_FOUND)   # data: the number of contacts
            sensor.intprm[1], sensor.intprm[2] = 0, 1                               # no reduction, one value


def _variants(model: mujoco.MjModel, feet_geoms: list[int], count: int, seed: int,
              servo_gain=True) -> list[mujoco.MjModel]:
    """Copies of the model with the things nobody has measured yet nudged about.

    A policy that only works at the exact assumed friction, mass and servo gain
    says little about a robot that does not exist yet. Worlds are spread across
    these copies during training.
    """
    rng = np.random.default_rng(seed)
    out = [model]
    for _ in range(max(0, count - 1)):
        m = copy.copy(model)
        m.geom_friction[feet_geoms, 0] *= rng.uniform(0.6, 1.25)
        scale = rng.uniform(0.9, 1.1, m.nbody)
        m.body_mass[:] *= scale
        m.body_inertia[:] *= scale[:, None]
        gain = rng.uniform(0.85, 1.15, m.nu)
        if servo_gain is not False:                 # BAM's servos draw their own firmware gain (robogym/bam.py)
            if servo_gain is not True:              # a mask: only the position servos among them
                gain = np.where(servo_gain, gain, 1.0)
            m.actuator_gainprm[:, 0] *= gain
            m.actuator_biasprm[:, 1] *= gain        # position servo: bias = -kp * q
        m.dof_damping[:] *= rng.uniform(0.7, 1.3, m.nv)
        m.dof_frictionloss[:] *= rng.uniform(0.7, 1.3, m.nv)
        out.append(m)
    return out


def load_robot(name_or_path: str, n_variants: int = 8, seed: int = 0) -> Robot:
    path = Path(name_or_path)
    if not path.suffix:
        path = ROOT / "robots" / f"{name_or_path}.toml"
    manifest = tomllib.loads(path.read_text())
    base_dir = path.parent
    mjcf = _resolve(manifest["mjcf"], base_dir)
    control = manifest.get("control", {})
    servo = manifest.get("servo", {})
    groups = servo.get("group", [])

    def servo_for(joint: str) -> dict:
        """The servo a joint has: [servo], overridden by every [[servo.group]] whose `joints` patterns match it."""
        spec = {k: v for k, v in servo.items() if k != "group"}
        for g in groups:
            if any(fnmatch.fnmatch(joint, p) for p in g["joints"]):
                spec.update({k: v for k, v in g.items() if k != "joints"})
        return spec

    bam_specs = [s for s in [servo, *groups] if s.get("model") == "bam"]
    bam = None
    if bam_specs:
        from .bam import BamServo, SOLREF_FRICTION, SOLIMP_FRICTION
        keys = ("bam", "kp_fw", "vin", "vin_range", "kp_scale_range", "friction_scale_range", "delay_steps_range")
        if any(any(s.get(k) != bam_specs[0].get(k) for k in keys) for s in bam_specs[1:]):
            raise ValueError("one BAM servo type per robot so far: the [servo] groups using BAM must agree")
        bam = BamServo.from_manifest(bam_specs[0])

    def build_spec() -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(str(mjcf))
        if "sim_dt" in control:
            spec.option.timestep = control["sim_dt"]
        for name, grams in manifest.get("mass", {}).get("add_g", {}).items():
            # An experiment: grams added to these bodies (a heavier servo than the design's, say), spread like each
            # body's own mass: mass and inertia scale together and the centre of mass stays where it is.
            body = spec.body(name)
            if body is None or not body.mass > 0:
                raise ValueError(f"[mass] add_g names a body the model does not have, or one without mass: {name!r}")
            scale = 1.0 + grams / 1000.0 / body.mass
            body.mass *= scale
            body.inertia = np.asarray(body.inertia) * scale
            body.fullinertia = np.asarray(body.fullinertia) * scale     # [nan, 0, ...] when unset: stays unset
        _add_instruments(spec, manifest)
        if manifest.get("self_collision"):
            _limb_collisions(spec, manifest)
        if bam is not None:
            # BAM computes each servo's torque itself (firmware law, motor, back-EMF): the actuators become plain
            # torque motors, and the joints get BAM's rotor inertia; friction and damping it writes every step.
            for act in spec.actuators:
                if servo_for(act.target).get("model") != "bam":
                    continue                        # another group's servo: the design's own actuator
                act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_NONE
                act.gainprm = [1.0] + [0.0] * 9
                act.biasprm = [0.0] * 10
                act.ctrllimited = act.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE
                joint = spec.joint(act.target)
                joint.armature = bam.p["armature"]
                joint.damping = np.array([[bam.p["friction_viscous"]], [0.0], [0.0]])   # MuJoCo 3.4+: a polynomial
                joint.frictionloss = bam.p["friction_base"]
                # BAM's stiff joint-friction constraint (bam/mjlab.py: MuJoCo Warp has no noslip solver, so a soft one
                # lets a held joint creep); used on both backends so they agree.
                joint.solref_friction, joint.solimp_friction = SOLREF_FRICTION, SOLIMP_FRICTION
        return spec

    model = build_spec().compile()
    if bam is not None and ("force_limit_nm" in servo or "joint_damping" in servo):
        raise ValueError("force_limit_nm and joint_damping are experiments on MuJoCo's own servo; BAM's has its own")
    if "force_limit_nm" in servo:
        # An experiment: hold every servo to this torque (its rated torque, say) instead of the design's stall clamp.
        lim = float(servo["force_limit_nm"])
        model.actuator_forcelimited[:] = 1
        model.actuator_forcerange[:] = [-lim, lim]
    if "joint_damping" in servo:
        # An experiment: every servo joint's damping set to this (N m s/rad), so that two servos are compared on one
        # convention. A fitted value (Pollen's 0.053 for the XL330) is mostly the motor's back-EMF; a design whose
        # value is only its gearbox's (the Mini's assumed 0.01) leaves the back-EMF to the torque-speed check after
        # training. Setting both to the same value puts them on the same footing.
        damp = float(servo["joint_damping"])
        for a in range(model.nu):
            model.dof_damping[model.jnt_dofadr[model.actuator_trnid[a, 0]]] = damp
    O = mujoco.mjtObj

    joints, qpos_adr, dof_adr, limits = [], [], [], []
    for a in range(model.nu):
        if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError(f"actuator {model.actuator(a).name!r} does not drive a joint; "
                             "only joint servos are supported so far")
        j = model.actuator_trnid[a, 0]
        joints.append(model.joint(j).name)
        qpos_adr.append(model.jnt_qposadr[j])
        dof_adr.append(model.jnt_dofadr[j])
        limits.append(model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi))
    qpos_adr, dof_adr, limits = np.array(qpos_adr), np.array(dof_adr), np.array(limits, float)
    specs = [servo_for(j) for j in joints]
    bam_joints = np.array([k for k, sp in enumerate(specs) if sp.get("model") == "bam"], int) if bam else None

    pose = _manifest_home(manifest, base_dir)
    unknown = set(pose) - set(joints)
    if unknown:
        raise ValueError(f"home pose names joints the model does not actuate: {sorted(unknown)}")
    home = np.clip(np.array([pose.get(j, 0.0) for j in joints]), limits[:, 0], limits[:, 1])

    base_id = mujoco.mj_name2id(model, O.mjOBJ_BODY, manifest["base_body"])
    free = [j for j in range(model.njnt) if model.jnt_bodyid[j] == base_id
            and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if not free:
        raise ValueError(f"base body {manifest['base_body']!r} has no free joint")
    base_qpos, base_dof = int(model.jnt_qposadr[free[0]]), int(model.jnt_dofadr[free[0]])

    def block(names: list[str]) -> slice:
        ids = [mujoco.mj_name2id(model, O.mjOBJ_SENSOR, n) for n in names]
        start = model.sensor_adr[ids[0]]
        stop = model.sensor_adr[ids[-1]] + model.sensor_dim[ids[-1]]
        return slice(int(start), int(stop))

    feet = list(manifest["feet"])
    sensor = dict(
        gyro=block([PREFIX + "gyro"]), accel=block([PREFIX + "accel"]), linvel=block([PREFIX + "linvel"]),
        torque=block([f"{PREFIX}torque_{model.actuator(a).name}" for a in range(model.nu)]),
        touch=block([f"{PREFIX}touch_{f}" for f in feet]),
        foot_vel=block([f"{PREFIX}footvel_{f}" for f in feet]),
        foot_pos=block([f"{PREFIX}footpos_{f}" for f in feet]),
    )
    contacts = {}
    for group in manifest.get("contacts", {}):
        names = [model.sensor(k).name for k in range(model.nsensor)
                 if model.sensor(k).name.startswith(f"{PREFIX}contact_{group}_")]
        contacts[group] = block(names)

    # Stand it up: joints at home, servos holding, and let it settle on its feet.
    data = mujoco.MjData(model)
    data.qpos[qpos_adr] = home
    data.qpos[base_qpos + 2] += 0.01
    if bam is None:
        data.ctrl[:] = home
        for _ in range(int(2.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
    else:
        from .bam import bam_step_cpu
        b = bam_joints
        data.ctrl[:] = home                         # the other groups' position servos hold home
        for _ in range(int(2.0 / model.opt.timestep)):
            bam_step_cpu(bam, model, data, home[b], qpos_adr[b], dof_adr[b], bam.vin, bam.kp_fw, 1.0, act=b)
    if not np.isfinite(data.qpos).all() or np.abs(data.qvel).max() > 0.5:
        raise RuntimeError(f"{manifest['name']} does not settle in its home pose; check the pose and the time step")
    settled = data.qpos.copy()
    settled[base_qpos:base_qpos + 2] = 0.0
    stand_torque = data.sensordata[sensor["torque"]].copy()

    per_joint = lambda key, default: np.array([float(sp.get(key, default)) for sp in specs])  # noqa: E731
    stall = per_joint("stall_nm", np.nan)
    unset = np.isnan(stall)
    stall[unset] = np.abs(model.actuator_forcerange).max(1)[unset]   # fall back to the model's own clamp
    if bam is not None:
        # BAM's motor at the design's supply, before its gearbox's friction (which takes about a quarter when driving);
        # a stall_nm in the manifest, the output-side figure, wins, so the torque penalty compares across servo models.
        stall[bam_joints] = np.where(unset[bam_joints], bam.stall(), stall[bam_joints])
    feet_ids = [mujoco.mj_name2id(model, O.mjOBJ_GEOM, f) for f in feet]

    return Robot(
        name=manifest["name"], manifest=manifest, model=model,
        variants=_variants(model, feet_ids, n_variants, seed,
                           servo_gain=True if bam is None else ~np.isin(np.arange(len(joints)), bam_joints)),
        model_hash=manifest.get("model_hash") or hashlib.sha256(mjcf.read_bytes()).hexdigest()[:16],
        joints=joints, qpos_adr=qpos_adr, dof_adr=dof_adr, limits=limits, home=home, feet=feet,
        base_qpos=base_qpos, base_dof=base_dof, sensor=sensor, settled_qpos=settled,
        home_height=float(settled[base_qpos + 2]), stand_torque=stand_torque,
        rated_nm=per_joint("rated_nm", np.nan), stall_nm=stall,
        noload_rad_s=per_joint("noload_rad_s", np.nan),
        sim_dt=float(model.opt.timestep), decimation=int(control.get("decimation", 4)),
        action_scale=float(control.get("action_scale", 0.3)),
        action_filter=float(control.get("action_filter", 0.3)),
        mass=float(model.body_subtreemass[base_id]),
        extras=dict(mjcf=str(mjcf), manifest_path=str(path), build_spec=build_spec, variant_seed=seed,
                    visuals=str(_resolve(manifest["visuals"], base_dir)) if manifest.get("visuals") else None),
        bam=bam, bam_joints=bam_joints, contacts=contacts,
        poses={model.key(k).name: model.key_qpos[k].copy() for k in range(model.nkey) if model.key(k).name},
        physics_hash=physics_hash(model, bam, home),
    )


def physics_hash(model: mujoco.MjModel, bam=None, home=None) -> str:
    """Identifies the robot as simulated: geometry, masses, joints, collisions, servos and keyframes. Pose banks made by
    simulating the robot (robogym/starts.py) are kept under it, so a changed design, or a manifest that changes how it
    is simulated (self-collision, BAM, the time step), makes them again."""
    parts = [model.body_mass, model.body_pos, model.body_quat, model.body_inertia, model.body_ipos, model.jnt_range,
             model.jnt_axis, model.geom_size, model.geom_pos, model.geom_quat, model.geom_type, model.geom_contype,
             model.geom_conaffinity, model.geom_friction, model.mesh_vert, model.key_qpos, model.actuator_gainprm,
             model.actuator_biasprm, model.actuator_forcerange, model.dof_damping, model.dof_armature,
             model.dof_frictionloss, np.array([model.opt.timestep])]
    if home is not None:
        parts.append(np.asarray(home, float))
    digest = hashlib.md5(b"".join(np.ascontiguousarray(p).tobytes() for p in parts))
    if bam is not None:
        digest.update(repr((bam.name, bam.kp_fw, bam.vin)).encode())
    return digest.hexdigest()[:16]


def draft_manifest(mjcf: str, name: str) -> str:
    """Guess a manifest from a model file: the base, the IMU, the feet and a home pose.

    A starting point to read and correct, not an answer. Feet are whichever named
    geoms rest on the floor once the model has settled in its default pose.
    """
    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if not free:
        raise ValueError("no free joint: a fixed-base model needs a different kind of task")
    base = model.body(model.jnt_bodyid[free[0]]).name
    key = next((k for k in range(model.nkey) if model.key(k).name.lower() in ("home", "stand", "standing")), None)
    if key is not None:
        mujoco.mj_resetDataKeyframe(model, data, key)
    data.ctrl[:] = [data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]] for a in range(model.nu)]
    for _ in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    floor = {g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE}
    feet = sorted({model.geom(c.geom2 if c.geom1 in floor else c.geom1).name
                   for c in data.contact[:data.ncon] if (c.geom1 in floor) != (c.geom2 in floor)} - {""})
    imu = next((model.site(s).name for s in range(model.nsite) if "imu" in model.site(s).name.lower()), "")
    home = {model.joint(model.actuator_trnid[a, 0]).name: round(float(data.ctrl[a]), 4) for a in range(model.nu)}
    lines = [f'name = "{name}"', f'mjcf = "{Path(mjcf).resolve()}"', f'base_body = "{base}"',
             f'imu_site = "{imu}"', f"feet = {json.dumps(feet)}", "",
             "[home]   # joint angles, rad" + ("" if key is not None else "  (no home keyframe found: these are the model's defaults)"),
             *[f'"{j}" = {v}' for j, v in home.items()], "",
             "[servo]  # from the datasheet of the part you will order", 'rated_nm = 0.0', 'stall_nm = 0.0',
             'noload_rad_s = 0.0', "", "[control]", "sim_dt = 0.005", "decimation = 4", "action_scale = 0.3",
             "action_filter = 0.3"]
    return "\n".join(lines) + "\n"


def bundle(name_or_path: str, out_dir: str | Path) -> Path:
    """Freeze a robot as it is right now into a self-contained folder: a manifest with the
    standing pose written out, beside a copy of the model file and its meshes.

    A design that is still changing is read in place for local work. A run on another
    machine, or one that must stay comparable, trains on a bundle instead: it carries the
    fingerprint of the design it was cut from.
    """
    path = Path(name_or_path)
    if not path.suffix:
        path = ROOT / "robots" / f"{name_or_path}.toml"
    manifest = tomllib.loads(path.read_text())
    mjcf = _resolve(manifest["mjcf"], path.parent)
    home = _manifest_home(manifest, path.parent)
    out = Path(out_dir)
    name = manifest["name"]
    # Copy the model file and every mesh or texture it names, keeping their layout
    # relative to the folder they share, so the model's own paths still resolve.
    spec = mujoco.MjSpec.from_file(str(mjcf))
    files = [mjcf.resolve()]
    for kind, sub in ((spec.meshes, spec.meshdir), (spec.textures, spec.texturedir), (spec.hfields, spec.meshdir)):
        for asset in kind:
            if asset.file:
                files.append((mjcf.parent / sub / asset.file).resolve())
    common = Path(os.path.commonpath([f.parent for f in files]))
    for f in files:
        target = out / f.relative_to(common)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
    digest = hashlib.sha256(mjcf.read_bytes()).hexdigest()[:16]
    model_path = mjcf.resolve().relative_to(common).as_posix()
    lines = [f'# Snapshot of {name}, cut from {mjcf}', f'name = "{name}"', f'mjcf = "{model_path}"',
             f'model_hash = "{digest}"', f'base_body = "{manifest["base_body"]}"',
             f'imu_site = "{manifest.get("imu_site", "")}"', f"feet = {json.dumps(manifest['feet'])}", "", "[home]",
             *[f'"{j}" = {v}' for j, v in home.items()]]
    if "self_collision" in manifest:
        lines.insert(lines.index(""), f"self_collision = {json.dumps(manifest['self_collision'])}")
    if manifest.get("visuals"):                 # the coloured parts clips are drawn with
        shutil.copytree(_resolve(manifest["visuals"], path.parent), out / "visuals", dirs_exist_ok=True)
        lines.insert(lines.index(""), 'visuals = "visuals"')
    for table in ("servo", "control"):
        lines += ["", f"[{table}]", *[f"{k} = {json.dumps(v)}" for k, v in manifest.get(table, {}).items()]]
    (out / f"{name}.toml").write_text("\n".join(lines) + "\n")
    return out / f"{name}.toml"
