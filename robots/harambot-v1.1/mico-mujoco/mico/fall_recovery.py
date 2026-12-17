"""Simulation plant and load-bearing handoff for Harambot's fall-to-all-fours training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from mico.env import ACT_JOINTS, SCENE_XML, MicoWalkEnv, robot_like, task_config
from mico.mirror import mirror_action

ORIENTATIONS = ("front", "back", "left", "right", "inverted")
PROFILES = ("nominal", "fitted")
SUPPORT_DWELL = 0.30  # seconds of continuous load-bearing contact before Recovery
STAND_DWELL = 2.0
RECOVERY_TIMEOUT = 10.0
MIN_LIMB_LOAD = 0.25  # N on each foot and each hand
MAX_OTHER_LOAD = 0.15  # N total on other geoms (head, torso, knees, etc.)
MAX_RECOVERY_ERROR = 0.24  # rad RMS to the Recovery entry selected by its runtime


def orientation(up: np.ndarray) -> str:
    left, forward, vertical = up
    if vertical < -0.5:
        return "inverted"
    if abs(forward) >= abs(left):
        return "front" if forward > 0 else "back"
    return "left" if left < 0 else "right"  # same labels as eval_hardware_policies.py


def split_falls(model_id: str, seed: int) -> tuple[dict, dict]:
    """Disjoint stratified partition of the settled-fall bank. Never fit a policy on the holdout poses."""
    with np.load(SCENE_XML.parent / "fallen_states.npz") as bank:
        if str(bank["model_hash"]) != model_id:
            raise ValueError("fallen pose bank does not match the scene")
        groups = {name: [] for name in ORIENTATIONS}
        matrix = np.empty(9)
        for index, qpos in enumerate(bank["qpos"]):
            mujoco.mju_quat2Mat(matrix, qpos[3:7])
            groups[orientation(matrix[6:])].append(index)
        rng = np.random.default_rng(seed)
        fit, holdout = {}, {}
        for name, indices in groups.items():
            indices = rng.permutation(indices)
            count = max(1, len(indices) // 4)
            fit[name], holdout[name] = indices[count:].tolist(), indices[:count].tolist()
    return fit, holdout


@dataclass(frozen=True)
class Feedback:
    q: np.ndarray
    dq: np.ndarray
    gyro: np.ndarray
    gravity: np.ndarray


class SupportMonitor:
    def _setup_loads(self, env):
        self.env, self.data = env, env.data
        self.limbs = np.r_[env.foot_geoms, env.hand_geoms]
        self.load_indices = {geom: i for i, geom in enumerate(self.limbs)}
        self.floor = set(env.floor_ids)
        self.force = np.zeros(6)

    def loads(self) -> tuple[np.ndarray, float, float]:
        """Normal forces at each foot/hand, total other floor load, largest head/torso load."""
        limbs = np.zeros(4)
        other = {}
        for index, contact in enumerate(self.data.contact):
            a, b = contact.geom
            if a in self.floor:
                geom = b
            elif b in self.floor:
                geom = a
            else:
                continue
            mujoco.mj_contactForce(self.env.model, self.data, index, self.force)
            if geom in self.load_indices:
                limbs[self.load_indices[geom]] += self.force[0]
            else:
                other[geom] = other.get(geom, 0.) + self.force[0]
        return limbs, sum(other.values()), max(other.get(g, 0.) for g in self.env.fatal_geoms)

    @staticmethod
    def loaded_support(loads: np.ndarray, other_load: float) -> bool:
        return bool(np.all(np.isfinite(loads) & (loads >= MIN_LIMB_LOAD)) and other_load < MAX_OTHER_LOAD)


class SupportedEntry(SupportMonitor):
    """Run the fitted, mirrored entry in the existing Studio world without resetting it."""

    def __init__(self, env, plan):
        if plan["model"] != env.model_id or plan["dt"] != env.dt:
            raise ValueError("Get-up entry requires a matching model and control rate")
        for stage in ("prepare", "roll", "push"):
            for q, seconds in plan[stage]:
                if (np.shape(q) != env.ctrl_lo.shape or not np.isfinite(q).all()
                        or not env.dt <= seconds <= 5.):
                    raise ValueError("Invalid Get-up entry waypoint")
        self._setup_loads(env)
        self.held = 0
        self.steps = self._sequence(plan)

    def _play(self, points, reflect=False):
        e = self.env
        for q, seconds in points:
            start = e.targets.copy()
            goal = mirror_action(np.asarray(q)) if reflect else np.asarray(q)
            delta = np.clip(goal, e.ctrl_lo, e.ctrl_hi) - start
            n = round(seconds/e.dt)
            for i in range(1, n+1):
                yield start + (.5 - .5*np.cos(np.pi*i/n))*delta

    def _sequence(self, plan):
        yield from self._play(plan["prepare"])
        prone = np.asarray(plan["prepare"][0][0])
        e = self.env
        for attempt in range(4):
            up = e._base_rotation()[2]
            angle = up - [0., .995, .10]
            q = e.data.qpos[e.act_qpos] + e.zero_offset
            if angle @ angle + .3*np.mean((q-prone)**2) < .24 and np.linalg.norm(e.data.qvel[3:6]) < 1:
                yield from self._play(plan["push"])
                return
            if attempt < 3:
                reflect = up[0] < -.035 if attempt == 0 else not reflect
                yield from self._play(plan["roll"], reflect)

    def next_target(self):
        return next(self.steps, None)

    def check_substep(self):
        if self.held and not self.loaded_support(*self.loads()[:2]):
            self.held = 0

    def ready(self):
        """Check posture at 50 Hz with uninterrupted load-bearing support at 500 Hz."""
        e, d = self.env, self.data
        up = e._base_rotation()[2]
        if (d.qpos[2] < .087 or not .1 < up[2] < .7 or up[1] < .6 or abs(up[0]) > .23
                or np.linalg.norm(d.qvel[3:6]) >= .5 or np.abs(d.qvel[e.act_qvel]).mean() >= .6
                or np.linalg.norm(d.qvel[:3]) > .04 or not self.loaded_support(*self.loads()[:2])):
            self.held = 0
            return False
        reference = e.references["recovery"]["act"][:round(2.4/e.dt)+1]
        error = reference - (d.qpos[e.act_qpos] + e.zero_offset)
        close = np.min(np.mean(error**2, axis=1)) <= MAX_RECOVERY_ERROR**2
        self.held = self.held+1 if close else 0
        return self.held > round(SUPPORT_DWELL/e.dt)


class FallPlant(SupportMonitor):
    """Same 50 Hz sensor quantization, BAM motors, target limits and setpoint delay as the hardware eval."""

    def __init__(self, bundle: Path, profile: str):
        from harambot_runtime import robot
        from harambot_runtime.controller import Controller

        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile}")
        config, files = robot.load(bundle)
        self.robot, self.config, self.files = robot, config, files
        self.controller_type = Controller
        options = robot_like() if profile == "fitted" else {}
        self.env = env = MicoWalkEnv(config=task_config(
            "walk", randomize=True, push_velocity=0., obs_noise=0., init_states=(("walk_ready", 1.),),
            init_joint_noise=0., init_base_velocity=0., init_base_angvel=0., **options))
        self.data, self.dt = env.data, env.dt
        self.recovery = self.new_controller().tasks["recovery"]
        if (env.model_id != config["body_model_hash"] or self.dt != config["dt"]
                or [joint["name"] for joint in config["joints"]] != ACT_JOINTS):
            raise ValueError("policy bundle does not match the 50 Hz Harambot scene")
        self.lo, self.hi = (np.array([j[key] for j in config["joints"]]) for key in ("lo", "hi"))
        servo = config["servo"]
        self.sign = np.array([j.get("sign", servo["sign"]) for j in config["joints"]])
        self.ticks_per_rad, self.center = servo["ticks_per_rad"], servo["center"]
        self._setup_loads(env)
        self.held = 0
        self.seconds = 0.

    def new_controller(self):
        return self.controller_type(self.config, self.files)

    def quantize(self, q: np.ndarray) -> np.ndarray:
        ticks = np.clip(np.round(self.center + self.sign * q * self.ticks_per_rad), 0, 4095)
        return self.sign * (ticks - self.center) / self.ticks_per_rad

    def reset(self, qpos: np.ndarray, seed: int) -> Feedback:
        env, data = self.env, self.data
        env.reset(seed=seed)
        yaw = data.qpos[3:7].copy()
        data.qpos[:] = qpos
        mujoco.mju_mulQuat(data.qpos[3:7], yaw, qpos[3:7])
        data.qvel[:] = 0.
        q = self.quantize(data.qpos[env.act_qpos] + env.zero_offset)
        self.target = np.clip(q, self.lo, self.hi)
        self.smoothing = self.robot.TargetSmoothing(self.target, q)
        env.targets = self.quantize(self.target)
        env._set_ctrl()
        mujoco.mj_forward(env.model, data)
        self.feedback = Feedback(q, np.zeros_like(q), np.zeros(3), -env._base_rotation()[2].copy())
        self.held = 0
        self.seconds = 0.
        self.peak_body_load = 0.
        return self.feedback

    def step(self, desired: np.ndarray, *, state: str = "getup", verify: bool = False,
             record_impact: bool = False) -> Feedback:
        env, data, f = self.env, self.data, self.feedback
        self.seconds += self.dt
        reversals = self.smoothing.update(desired, f.q, f.gyro, f.gravity, state=state,
                                          run_stopping=False, elapsed=self.seconds)
        target = self.robot.limit_targets(self.target, desired, policy_state=state, reversals=reversals)
        self.target = np.clip(target, self.lo, self.hi)
        delivered = self.quantize(self.target)
        if not verify:
            self.held = 0
        check_support = verify and self.held > 0
        for substep in range(env.n_substeps):
            if substep == env.delay_substeps:
                env.targets = delivered
                env._set_ctrl()
            env._physics_step()
            if check_support or record_impact:
                loads, other_load, body_load = self.loads()
                if check_support and not self.loaded_support(loads, other_load):
                    self.held = 0
                    check_support = False
                if record_impact:
                    self.peak_body_load = max(self.peak_body_load, body_load)
        if env.delay_substeps == env.n_substeps:
            env.targets = delivered
            env._set_ctrl()
        q = self.quantize(data.qpos[env.act_qpos] + env.zero_offset)
        gyro = data.sensordata[env.gyro_adr:env.gyro_adr + 3].copy()
        self.feedback = Feedback(q, (q - f.q) / self.dt, gyro, -env._base_rotation()[2].copy())
        return self.feedback

    def handoff_ready(self, loads: np.ndarray, other_load: float) -> bool:
        """Require loaded contacts on all four limbs and proximity to the actual Recovery start."""
        f = self.feedback
        up = -f.gravity
        if (self.data.qpos[2] < .087 or not .1 < up[2] < .7 or up[1] < .6 or abs(up[0]) > .23
                or np.linalg.norm(f.gyro) >= .5 or np.abs(f.dq).mean() >= .6
                or np.linalg.norm(self.data.qvel[:3]) > .04 or not self.loaded_support(loads, other_load)):
            self.held = 0
            return False
        phase = self.recovery.nearest_reference_time(f.q, f.gravity)
        index = min(round(phase / self.dt), len(self.recovery.ref_act) - 1)
        active = phase <= 2.4 and np.sqrt(np.mean((self.recovery.ref_act[index] - f.q) ** 2)) <= MAX_RECOVERY_ERROR
        self.held = self.held + 1 if active else 0
        return self.held > round(SUPPORT_DWELL / self.dt)


def move(plant: FallPlant, goal: np.ndarray, seconds: float, *, reflect: bool = False):
    """Cosine interpolation to a trained joint target, with the same limits as hardware."""
    start = plant.target.copy()
    goal = np.clip(mirror_action(goal) if reflect else goal, plant.lo, plant.hi)
    for frame in range(1, round(seconds / plant.dt) + 1):
        fraction = min(frame * plant.dt / seconds, 1.)
        yield start + (.5 - .5 * np.cos(np.pi * fraction)) * (goal - start)


def prone_error(plant: FallPlant, pose: np.ndarray) -> float:
    f = plant.feedback
    error = f.gravity + np.array([0., .995, .10])
    return float(error @ error + .3 * np.mean((f.q - pose) ** 2))


def is_prone(plant: FallPlant, pose: np.ndarray) -> bool:
    return prone_error(plant, pose) < .24 and np.linalg.norm(plant.feedback.gyro) < 1.0


def play(plant: FallPlant, points, *, reflect: bool = False, verify: bool = False,
         record_impact: bool = False, deadline: float = np.inf) -> bool:
    """Run joint waypoints at 50 Hz, or stop as soon as the contact dwell allows a handoff."""
    for goal, seconds in points:
        for desired in move(plant, goal, seconds, reflect=reflect):
            if plant.seconds + plant.dt > deadline + 1e-9:
                return False
            plant.step(desired, verify=verify, record_impact=record_impact)
            if verify:
                loads, other_load, _ = plant.loads()
                if plant.handoff_ready(loads, other_load):
                    return True
    return False


def wait_for_rest(plant: FallPlant, *, impact: bool) -> bool:
    """After a failed Recovery, hold the last bounded target until the robot has settled on the floor."""
    target = plant.target.copy()
    held = 0
    for _ in range(round(1.5 / plant.dt)):
        f = plant.step(target, record_impact=impact)
        loads, other, _ = plant.loads()
        still = (sum(loads) + other >= MIN_LIMB_LOAD and np.linalg.norm(f.gyro) < .5
                 and np.abs(f.dq).mean() < .6 and np.linalg.norm(plant.data.qvel[:3]) < .05)
        held = held + 1 if still else 0
        if held > round(.2 / plant.dt):
            return True
    return False


def stand_tail(plant: FallPlant, initial: str, seconds: float, *, impact: bool) -> tuple[bool, str, float, list]:
    """Run the existing controller on the same simulated state and verify its eventual quiet Stand."""
    if initial == "fours" and plant.held <= round(SUPPORT_DWELL / plant.dt):
        raise RuntimeError("Recovery requires verified four-point support")
    ctl = plant.new_controller()
    ctl.start(initial, plant.target)
    if initial == "fours":
        f = plant.feedback
        ctl.stand(f.q, f.gravity)
        if ctl.state != "fours_up" or ctl.task != "recovery":
            raise RuntimeError("all-fours handoff did not enter the Recovery policy")
    phase = ctl.current.ref_t
    dwell = 0
    for _ in range(round(seconds / plant.dt)):
        f = plant.feedback
        desired = ctl.step(f.gyro, f.gravity, f.q, f.dq)
        if initial == "fours" and ctl.state == "getup":
            return False, "recovery_fell", phase, ctl.log
        f = plant.step(desired, state=ctl.state, record_impact=impact)
        loads, other, _ = plant.loads()
        foot_clear = (np.all(loads[:2] >= MIN_LIMB_LOAD) and np.all(loads[2:] < MAX_OTHER_LOAD)
                      and other < MAX_OTHER_LOAD)
        standing = (ctl.state == "stand" and foot_clear and -f.gravity[2] > .93
                    and plant.data.qpos[2] > .15 and np.linalg.norm(plant.data.qvel[:3]) < .05
                    and np.linalg.norm(f.gyro) < .5 and np.abs(f.dq).mean() < .6)
        dwell = dwell + 1 if standing else 0
    success = dwell > round(STAND_DWELL / plant.dt)
    return success, "stood" if success else "stand_did_not_settle", phase, ctl.log
