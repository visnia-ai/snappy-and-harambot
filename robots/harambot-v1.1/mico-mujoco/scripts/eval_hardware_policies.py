"""Compare exported Pi policies with paired MuJoCo starts and hardware-style feedback.

Use --baseline-runtime for an earlier copy of robot.py, including versions before whole-body smoothing,
or --compare-stand to isolate Stand feedback with the same runtime on both sides.
Reports movement, balance, and settling separately for the exported NumPy policies.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

ROBOT_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROBOT_ROOT / "mico-mujoco"), str(ROBOT_ROOT / "hardware")]

from harambot_runtime import robot, studio_control  # noqa: E402
from harambot_runtime.controller import Controller, RollStalled  # noqa: E402
from mico.env import ACT_JOINTS, MicoWalkEnv, SCENE_XML, heading_yaw, robot_like, task_config  # noqa: E402
from mico.stability import within_budget  # noqa: E402
from mico.stand_balance import STAND, StandTrial, stand_seconds  # noqa: E402

STAND_TAIL = 2.
SETTLE_SPEED = .05
STOP_TILT_DEG = 30.
TRACKING_FRACTION = .65
FLOOR_PROFILES = ("nominal", "fitted", "rough")
BUNDLES = ("out_robot", "out_robot_walk_lift2m_sym", "out_robot_walk_lift_sym", "out_robot_walk_lift10m_sym")
ROLLS = ("somersault", "reverse_somersault")


@dataclass(frozen=True)
class Case:
    policy: str
    seconds: float
    start: str = "stand"
    command: tuple[float, float, float] | None = None
    drive_seconds: float = 0.
    reference_fraction: float = 0.
    stand_test: str | None = None


CASES = {
    "stand": Case("walk", 8.),
    **{task: Case("walk", 1. + stand_seconds(task), stand_test=task) for task in STAND},
    "walk_forward": Case("walk", 19., command=(.18, 0., 0.), drive_seconds=12.),
    "walk_stop": Case("walk", 37., command=(.24, 0., 0.), drive_seconds=30.),
    "walk_backward": Case("walk", 15., command=(-.10, 0., 0.), drive_seconds=8.),
    "walk_left": Case("walk", 15., command=(0., .08, 0.), drive_seconds=8.),
    "walk_right": Case("walk", 15., command=(0., -.08, 0.), drive_seconds=8.),
    "turn": Case("walk", 15., command=(0., 0., .55), drive_seconds=8.),
    "run_stop": Case("run", 37., command=(.55, 0., 0.), drive_seconds=30.),
    "knuckle_walk": Case("knuckle_walk", 15., "fours", (.10, 0., 0.), 8.),
    "sit": Case("posture", 14.),
    "rise": Case("posture", 16., "sit"),
    "pushup": Case("pushup", 22., "fours"),
    "pushup_from_stand": Case("pushup", 22.),
    "recovery": Case("recovery", 18., "fours"),
    "recovery_reference": Case("recovery", 18., "recovery_reference"),
    "chest_beat": Case("chest_beat", 11.),
    "kick": Case("kick", 11.),
    "somersault": Case("somersault", 12.),
    "reverse_somersault": Case("reverse_somersault", 13.),
    **{pose if pose == "getup_reference" else f"getup_{pose}": Case("getup", 22., pose)
       for pose in ("getup_reference", "front", "back", "left", "right", "inverted", "sit")},
    "getup_mid_reference": Case("getup", 14., "getup_reference", reference_fraction=.58),
    "getup_finish_reference": Case("getup", 10., "getup_reference", reference_fraction=.83),
}


@lru_cache(maxsize=None)
def runtime_at(path):
    if path is None:
        return robot
    spec = spec_from_file_location(f"harambot_runtime.eval_{Path(path).stem}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    # A saved robot.py normally imports today's Controller. Keep a frozen sibling
    # controller with it when present, including its original reference timing.
    controller_path = Path(path).with_name("phone_controller.py" if Path(path).name == "phone_robot.py" else "controller.py")
    if (Path(path).name in ("robot.py", "phone_robot.py") and controller_path.is_file()
            and controller_path.resolve() != Path(robot.__file__).with_name("controller.py")):
        controller_spec = spec_from_file_location("harambot_runtime.eval_controller", controller_path)
        controller = module_from_spec(controller_spec)
        controller_spec.loader.exec_module(controller)
        module.Controller = controller.Controller
        module.RollStalled = getattr(controller, "RollStalled", RollStalled)
    return module


@lru_cache(maxsize=None)
def bundle_at(bundle):
    return robot.load(ROBOT_ROOT / bundle)


@lru_cache(maxsize=None)
def environment(profile):
    options = robot_like() if profile != "nominal" else {}
    options["target_filter"] = False  # Step the actual runtime's filter below.
    return MicoWalkEnv(config=task_config(
        "walk", terrain="rough" if profile == "rough" else "flat", terrain_extent=24.,
        terrain_random_starts=True, randomize=True, push_velocity=0., episode_seconds=1e9,
        init_states=(("walk_ready", 1.),), init_joint_noise=0., init_base_velocity=0.,
        init_base_angvel=0., **options))


@lru_cache(maxsize=None)
def pose_bank(name, model_id):
    with np.load(SCENE_XML.parent / f"{name}.npz") as data:
        if str(data["model_hash"]) != model_id:
            raise ValueError(f"{name} has a different model stamp")
        return data["qpos"].copy()


@lru_cache(maxsize=None)
def fallen_groups(model_id):
    groups = {name: [] for name in ("front", "back", "left", "right", "inverted")}
    mat = np.empty(9)
    for index, qpos in enumerate(pose_bank("fallen_states", model_id)):
        mujoco.mju_quat2Mat(mat, qpos[3:7])
        x, y, up = mat.reshape(3, 3)[2]
        if up < -.5:
            name = "inverted"
        elif abs(y) >= abs(x):
            name = "front" if y > 0 else "back"
        else:
            name = "left" if x < 0 else "right"
        groups[name].append(index)
    return groups


def starting_pose(env, case, seed):
    data = env.data
    if case.start == "stand":
        return "stand", 0.
    velocity = np.zeros(env.model.nv)
    phase = 0.
    if case.start in ("fours", "sit"):
        pose = env.keyframes["all_fours" if case.start == "fours" else "sit"].copy()
    elif case.start in ("getup_reference", "recovery_reference"):
        bank = pose_bank(case.start, env.model_id)
        index = round((len(bank) - 1) * case.reference_fraction)
        phase = index * env.dt
        pose = bank[index].copy()
        if index:
            mujoco.mj_differentiatePos(env.model, velocity, 2 * env.dt, bank[index - 1], bank[index + 1])
            rotated = np.zeros(3)
            mujoco.mju_rotVecQuat(rotated, velocity[:3], data.qpos[3:7])
            velocity[:3] = rotated
    else:
        indices = fallen_groups(env.model_id)[case.start]
        index = np.random.default_rng(seed).choice(indices)
        pose = pose_bank("fallen_states", env.model_id)[index].copy()
    pose[:2] = data.qpos[:2]
    pose[2] += data.qpos[2] - env.init_qpos[2]
    orientation = np.empty(4)
    mujoco.mju_mulQuat(orientation, data.qpos[3:7], pose[3:7])
    pose[3:7] = orientation
    data.qpos[:] = pose
    data.qvel[:] = velocity
    mujoco.mj_forward(env.model, data)
    if case.policy == "getup":
        return "getup", phase
    return ("sitting" if case.start == "sit" else "fours"), phase


@dataclass
class Sample:
    state: str
    applied_state: str
    terrain_edge: bool
    floor_hit: bool
    up: float
    height: float
    speed: float
    tilt: float
    xy: tuple[float, float]
    feet: bool
    support: bool
    metric: float | list[float] | None
    pitch: float


def speed_in_command_frame(rotation, qvel, direction):
    """Project onto forward/left axes in the robot's yaw frame, or world yaw rate."""
    if direction[2]:
        return float(np.sign(direction[2]) * (rotation @ qvel[3:6])[2])
    yaw = heading_yaw(rotation)
    xy = np.array([math.cos(yaw), math.sin(yaw)])
    axis = direction[0] * xy + direction[1] * np.array([-xy[1], xy[0]])
    return float(qvel[:2] @ (axis / np.linalg.norm(axis)))


def sample(env, case, state, applied_state, seat_targets):
    data, model = env.data, env.model
    rotation = env._base_rotation()
    up = float(rotation[2, 2])
    supports, body_hit, _, head_hit = env._contacts(hands=True)
    speed = float(np.linalg.norm(data.qvel[:2]))
    metric = None
    if case.command is not None:
        metric = speed_in_command_frame(rotation, data.qvel, case.command)
    elif applied_state == "kick":
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, int(env.foot_sites[1]), velocity, 0)
        yaw = heading_yaw(rotation)
        metric = float(velocity[3:5] @ [math.cos(yaw), math.sin(yaw)])
    elif applied_state == "chest_beat":
        torso = model.geom("torso_collision").id
        metric = [float(mujoco.mj_geomDistance(model, data, int(hand), torso, 1., None)) for hand in env.hand_geoms]
    elif state in ("sitting", "sitting_down"):
        error = data.qpos[env.act_qpos] - seat_targets
        metric = float(error @ error)
    floor_hit = (body_hit and state in ("stand", "walk", "run", "fours", "pushup", "pushup_down")
                 or head_hit and state in ("sitting_down", "sitting", "standing_up"))
    xy = float(data.qpos[0]), float(data.qpos[1])
    return Sample(state, applied_state, bool(np.max(np.abs(data.qpos[:2])) >= 23.7), bool(floor_hit), up,
                  float(data.qpos[2]), speed, math.degrees(math.acos(np.clip(up, -1., 1.))), xy,
                  bool(supports[:2].all()), bool(supports.all()), metric, env._pitch())


def request(case, ctl, q, gravity):
    if case.command is not None:
        ctl.set_command(case.command)
    elif case.policy == "posture":
        if case.start == "sit":
            ctl.stand(q, gravity)
        else:
            ctl.sit()
    elif case.policy == "pushup":
        ctl.pushup()
    elif case.policy == "recovery":
        ctl.stand(q, gravity)
    elif case.policy not in ("walk", "getup"):
        ctl.trick(case.policy)


def trailing_time(flags, period):
    first_false = next((index for index, good in enumerate(reversed(flags)) if not good), len(flags))
    return first_false * period


def score(case, ctl, samples, visited, begin, release, target_speed, failure, balance=None):
    period = ctl.dt
    count = lambda seconds: round(seconds / period)
    tail = samples[-count(STAND_TAIL):]
    policy_seen = case.policy in visited
    quiet_stand = [s.up > .95 and s.height > .15 and s.speed < SETTLE_SPEED
                   and s.state == "stand" and s.feet for s in samples]
    return_time = trailing_time(quiet_stand, period)
    settled = len(tail) == count(STAND_TAIL) and return_time >= STAND_TAIL
    execution = policy_seen
    detail = {}
    if balance is not None:
        detail["balance"] = balance
        execution &= balance["executed"]
        settled &= balance["recovered"]
    elif case.command is not None:
        steady = [s.metric for s in samples[begin + count(2.):release]]
        windows = [float(np.mean(steady[i:i+count(5.)])) for i in range(0, len(steady), count(5.))]
        result = len(samples) >= release and bool(windows) and min(windows) >= TRACKING_FRACTION * target_speed
        detail.update(commanded_speed=target_speed, projected_mean=float(np.mean(steady)) if steady else None,
                      projected_windows=windows, units="rad/s" if case.command[2] else "m/s")
        if case.policy == "knuckle_walk":
            settled = len(tail) == count(STAND_TAIL) and all(
                s.state == "fours" and s.support and s.speed < SETTLE_SPEED for s in tail)
            detail["four_support_fraction"] = float(np.mean([s.support for s in samples[begin:release]])) \
                if len(samples) > begin else 0.
        else:
            ready_after = max(0., case.seconds - release * period - return_time)
            drift = math.dist(samples[-1].xy, samples[-1-count(STAND_TAIL)].xy) if len(samples) > count(STAND_TAIL) else None
            max_tilt = max((s.tilt for s in samples[release:]), default=None)
            settled &= (ready_after <= 3. and drift is not None and drift <= .08
                        and max_tilt is not None and max_tilt <= STOP_TILT_DEG)
            detail.update(settle_after_release_s=ready_after if return_time >= STAND_TAIL else None,
                          quiet_tail_drift_m=drift, peak_stop_tilt_deg=max_tilt)
        execution &= result
    elif case.policy == "posture" and case.start == "stand":
        def seated(s):
            return (s.metric is not None and abs(s.height - ctl.goal_height[1]) < ctl.th["sit_height"]
                    and s.metric < ctl.th["sit_pose"] and s.speed < SETTLE_SPEED)
        settled = len(tail) == count(STAND_TAIL) and all(seated(s) for s in tail)
        detail["sitting_state_seen"] = "sitting" in {s.state for s in samples}
        execution &= settled
    elif case.policy == "posture":
        execution &= "standing_up" in {s.state for s in samples}
    elif case.policy == "pushup":
        motion = ctl.tasks["pushup"]
        reps = [s for s in samples if s.applied_state == "pushup"]
        intro, cycle = motion.ref_intro_steps, count(motion.ref_cycle_duration)
        depths, supports = [], []
        for i in range(3):
            rep = reps[intro + i * cycle:intro + (i + 1) * cycle]
            if len(rep) != cycle:
                break
            depths.append(float(np.ptp([s.height for s in rep])))
            supports.append(float(np.mean([s.support for s in rep])))
        execution &= len(depths) == 3 and min(depths) >= .018 and min(supports) >= .75
        detail.update(repetition_depth_m=depths, repetition_four_support_fraction=supports)
    elif case.policy in ROLLS:
        samples_in_roll = [samples[max(0, begin-1)].pitch] + [s.pitch for s in samples[begin:] if s.applied_state == case.policy] \
            if len(samples) > begin else []
        rotation = 0.
        if len(samples_in_roll) > 1:
            pitch = np.unwrap(samples_in_roll)
            rotation = float(pitch[-1] - pitch[0])
        cfg = task_config(case.policy)
        execution &= rotation * cfg.rotation_direction >= cfg.somersault_turn
        detail["pitch_rotation_rad"] = rotation
    elif case.policy == "chest_beat":
        from scipy.signal import find_peaks

        motion = [s.metric for s in samples if s.applied_state == "chest_beat"]
        window = np.asarray(motion[count(.7):count(3.85)])
        strokes, reaches = [], []
        if len(window) > 1:
            peaks = [find_peaks(-window[:, side], prominence=.012, distance=count(.35))[0] for side in range(2)]
            strokes = [side for _, side in sorted((int(k), side) for side, points in enumerate(peaks) for k in points)]
            reaches = window.min(axis=0).tolist()
        execution &= strokes == [0, 1, 0, 1, 0, 1]
        detail.update(stroke_order=strokes, minimum_hand_gap_m=reaches, reached_chest=bool(reaches and max(reaches) < .035))
    elif case.policy == "kick":
        swing = [s.metric for s in samples if s.applied_state == "kick"]
        detail["peak_right_foot_forward_mps"] = max(swing, default=0.)
        execution &= detail["peak_right_foot_forward_mps"] > .3
    elif case.policy in ("getup", "recovery"):
        upright = any(s.state == "stand" and s.feet and s.up > .93 and s.height > .15 for s in samples)
        detail["reached_upright"] = upright
        execution &= upright

    return {"safe": failure is None, "execution": bool(execution), "settled": bool(settled),
            "passed": bool(failure is None and execution and settled),
            "unexpected_contact_or_fall": failure, "policy_reached": policy_seen,
            "quiet_stand_tail_s": return_time, "detail": detail, "final_state": ctl.state,
            "transitions": ctl.log, "states_sampled": sorted({s.state for s in samples})}


def rollout(case, bundle, profile, seed, runtime, *, baseline, stand_feedback=True, push=.10):
    env = environment(profile)
    env.reset(seed=seed)
    data = env.data
    config, files = bundle_at(bundle)
    assert env.model_id == config["body_model_hash"] and [j["name"] for j in config["joints"]] == ACT_JOINTS
    ctl = runtime.Controller(config, files)
    initial_state, initial_phase = starting_pose(env, case, seed)
    dt = config["dt"]
    lo, hi, default = (np.array([j[key] for j in config["joints"]]) for key in ("lo", "hi", "default"))
    sign = np.array([j.get("sign", config["servo"]["sign"]) for j in config["joints"]])
    center, tpr = (config["servo"][key] for key in ("center", "ticks_per_rad"))
    def quantized(angles):
        ticks = np.clip(np.round(center + sign * angles * tpr), 0, 4095)
        return sign * (ticks - center) / tpr
    def feedback():
        return quantized(data.qpos[env.act_qpos] + env.zero_offset)
    q = feedback()
    prev_q = q
    target = default.copy() if initial_state == "stand" else q.copy()
    ctl.start(initial_state, target)
    if initial_phase:
        ctl.current.ref_t = initial_phase
        ctl.current.last_action[:] = 0.
    env.targets = quantized(np.clip(target, lo, hi))
    env._set_ctrl()
    smoothing = None
    handoff = runtime.PoseHandoff() if not baseline and hasattr(runtime, "PoseHandoff") else None
    if not baseline:
        if hasattr(runtime, "TargetSmoothing"):
            smoothing = runtime.TargetSmoothing(target, q)
        else:
            detector, measured = runtime.RapidReversals(target), runtime.RapidReversals(q)
    last_delivered = env.targets.copy()
    release_pose = None
    walk_release = getattr(runtime, "walk_release_targets", None)
    rise_brake = runtime.RiseBrake(config["joints"]) if hasattr(runtime, "RiseBrake") else None
    finish = runtime.RecoveryFinish(config["joints"]) if hasattr(runtime, "RecoveryFinish") else None
    feet = runtime.FootPlacement(config["joints"]) if hasattr(runtime, "FootPlacement") else None
    recovery_limit = runtime.RecoveryLimit() if hasattr(runtime, "RecoveryLimit") else None
    # The runtime's cap on the estimated bus current (current_limit.py), and the current the simulated motors
    # draw from the supply at every physics step: sum of duty * motor current, returned current not counted.
    limiter = runtime.sit_current_limiter() if not baseline and hasattr(runtime, "sit_current_limiter") else None
    capped_until, bus_current, bus_states = 0, [], []
    begin = 0 if case.policy == "getup" else round(1. / dt)
    stand = None
    if case.stand_test:
        impulse = push if case.stand_test == "stand_push" else (0., push, 0., -push)[seed % 4]
        stand = StandTrial(case.stand_test, env, impulse)
    release = begin + round(case.drive_seconds / dt)
    command_size = 0.
    visited, samples, steps = set(), [], []
    damped_samples = np.zeros(3, dtype=int)
    failure = None
    seat_targets = ctl.tasks["posture"].goal_act[1]
    ever_stood = False
    for frame in range(round(case.seconds / dt)):
        if stand:
            stand.drive(env, frame - begin)
        rotation = env._base_rotation()
        gyro = data.sensordata[env.gyro_adr:env.gyro_adr+3].copy()
        gravity = -rotation[2].copy()
        q, prev_q = feedback(), q
        dq = (q - prev_q) / dt
        if frame == begin:
            request(case, ctl, q, gravity)
            command_size = float(np.linalg.norm(ctl.current.command))
        if case.command is not None and frame == release:
            if bundle != "out_robot" and ctl.state == "walk":
                release_pose = target.copy()
            ctl.set_command(np.zeros(3))
        applied_state = ctl.state
        phase, ref_t = ctl.current.phase, ctl.current.ref_t
        visited.add(ctl.task)
        try:
            new_target = ctl.step(gyro, gravity, *((q, dq) if stand is None else stand.pose.observed(q, dq)))
        except getattr(runtime, "RollStalled", RollStalled):
            failure = {"kind": "forward_roll_stalled", "seconds": ctl.time}
            break
        if ctl.state == "getup" and (case.policy != "getup" or ever_stood):
            failure = {"kind": "unexpected_getup", "seconds": ctl.time}
            break
        ever_stood |= ctl.state == "stand"
        if feet is not None:
            if applied_state == ctl.state == "walk" and bundle != "out_robot" and not ctl.run_stopping:
                new_target = feet.walk(new_target, phase, ctl.command, target, q, gravity, gyro)
            else:
                feet.reset_walk()
            if applied_state == ctl.state == "fours_up" and ctl.task == "recovery":
                new_target = feet.recover(new_target, ref_t, q, gravity)
            feet.handover(applied_state, ctl.state)
        step_limit = {}
        if handoff is not None:
            new_target, upper_step = handoff.apply(applied_state, target, new_target)
            step_limit["upper_step"] = upper_step
            if hasattr(handoff, "body_step"):
                step_limit["body_step"] = handoff.body_step
        if release_pose is not None:
            age = frame - release + 1
            if ctl.state != "stand" or age > runtime.WALK_RELEASE_STEPS:
                release_pose = None
            elif walk_release is not None:
                new_target = walk_release(release_pose, new_target, age)
            else:
                new_target = runtime.blend_targets(release_pose, new_target, age / runtime.WALK_RELEASE_STEPS)
        if stand:
            sensors = dict(gyro=gyro, gravity=gravity) if stand_feedback else {}
            new_target = stand.pose.apply(ctl.state, target, new_target, **sensors)
        if finish is not None:
            if feet is not None and feet.planted:
                new_target = feet.settle(new_target, q, dq, gyro, busy=stand is not None)
            if applied_state == ctl.state == "fours_up" and ctl.task == "recovery":
                new_target = finish.apply(new_target, q, gravity, ctl.last_measure["height"])
            else:
                finish.reset()
        if rise_brake is not None and rise_brake.active(ctl.state):
            new_target = rise_brake.apply(ctl.state, new_target, gyro, gravity, ctl.last_measure["height"])
        gait = ctl.task == "walk" and (release_pose is None or walk_release is not None)
        command = ctl.command if gait else None
        if baseline:
            target = runtime.limit_targets(target, new_target, walk_command=command,
                                           smooth_legs=ctl.state == "chest_beat", smooth_upper=command is None)
        else:
            if smoothing is None:
                rapid = detector.update(new_target) & measured.update(q)
            else:
                rapid = smoothing.update(new_target, q, gyro, gravity, state=ctl.state,
                                         run_stopping=ctl.run_stopping, elapsed=(frame + 1) * dt)
            previous = target
            target = runtime.limit_targets(previous, new_target, walk_command=command, policy_state=ctl.state,
                                           reversals=rapid if release_pose is None else None, **step_limit)
            if hasattr(handoff, "descent"):
                target = handoff.descent(previous, target, env.cfg.supply_voltage)
            if stand and hasattr(stand.pose, "wrote"):
                stand.pose.wrote(target, ctl.targets, dt)
            if rapid is not None:
                damped_samples += [int(np.count_nonzero(m)) for m in
                                   np.split(rapid, (runtime.N_LEG, runtime.N_LEG + runtime.N_ARM))]
            if limiter is not None and ctl.state in runtime.CURRENT_LIMITED_STATES:
                capped_until = frame + 1 + runtime.CURRENT_LIMIT_SETTLE_STEPS
            step_limiter, limited = limiter, frame < capped_until
            if recovery_limit is not None:
                step_limiter, limited = recovery_limit.select(
                    ctl.state if applied_state == ctl.state else None, gravity, env.cfg.supply_voltage, limiter, limited)
                if feet is not None and applied_state == "fours_up" and ctl.state == "fours":
                    recovery_limit.returning_to_fours()
            if step_limiter is not None:
                target, *_ = step_limiter.apply(target, q, dq, slice(None), env.cfg.supply_voltage, limit=limited)
        delivered = quantized(np.clip(target, lo, hi))
        for substep in range(env.n_substeps):
            if substep == env.delay_substeps:
                env.targets = delivered
                env._set_ctrl()
            env._physics_step()
            if env.servo == "bam":
                bus_current.append(env.bus_current_a)
        bus_states.append(ctl.state)
        if env.delay_substeps == env.n_substeps:
            env.targets = delivered
            env._set_ctrl()
        steps.append(np.abs(delivered - last_delivered))
        last_delivered = delivered
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            failure = {"kind": "non_finite", "seconds": ctl.time}
            break
        state = sample(env, case, ctl.state, applied_state, seat_targets)
        if stand:
            stand.record(env, state.state, state.feet)
        samples.append(state)
        if state.floor_hit or (profile == "rough" and state.terrain_edge):
            failure = {"kind": "body_floor_contact" if state.floor_hit else "terrain_edge", "seconds": ctl.time}
            break
    row = score(case, ctl, samples, visited, begin, release, command_size, failure,
                stand.score(begin) if stand else None)
    row["actuator_delay_ms"] = env.delay_substeps * env.model.opt.timestep * 1000
    row["possible_reversal_samples"] = damped_samples.tolist()
    row["peak_stop_tilt_deg"] = max((s.tilt for s in samples[release:]), default=None) if case.command else None
    if bus_current:
        # Estimates (the HLS1910's identified motor on a stiff rail): the peak of a physics step, of a 10 ms
        # average and of a 50 Hz period, the last one also by controller state.
        amps = np.array(bus_current).reshape(len(bus_states), env.n_substeps)
        window = max(1, round(.010 / env.model.opt.timestep))
        smooth = np.convolve(amps.ravel(), np.ones(window) / window, "valid")
        per_step, states = amps.mean(axis=1), np.array(bus_states)
        row["current_ok"] = within_budget(amps.max())
        row["passed"] = row["passed"] and row["current_ok"]
        row["bus_current_a"] = {
            "set_point": limiter.amps if limiter is not None else None,
            "peak": float(amps.max()), "peak_10ms": float(smooth.max()), "peak_20ms": float(per_step.max()),
            "seconds_over_10a": float((amps > 10.).sum() * env.model.opt.timestep),
            "peak_20ms_by_state": {name: float(per_step[states == name].max()) for name in dict.fromkeys(bus_states)}}
    if steps:
        p95 = np.degrees(np.percentile(steps, 95, axis=0))
        row["worst_joint_step_p95_deg_by_region"] = [
            float(part.max()) for part in np.split(p95, (runtime.N_LEG, runtime.N_LEG + runtime.N_ARM))]
    return row


def paired_trial(job, *, push=.10):
    name, bundle, profile, seed, baseline, candidate = job
    case = CASES[name]
    if baseline is None:
        # Isolate the balance correction. The pose, filters and policy stay identical.
        original = rollout(case, bundle, profile, seed, runtime_at(candidate), baseline=False,
                           stand_feedback=False, push=push)
    else:
        previous = runtime_at(baseline)
        # A recent baseline needs its own filters and current cap, just like the candidate.
        original = rollout(case, bundle, profile, seed, previous,
                           baseline=not hasattr(previous, "TargetSmoothing"), push=push)
    return {"case": name, "policy": case.policy, "bundle": bundle, "profile": profile, "seed": seed,
            "baseline": original,
            "candidate": rollout(case, bundle, profile, seed, runtime_at(candidate), baseline=False, push=push)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline-runtime", type=Path)
    mode.add_argument("--compare-stand", action="store_true", help="Compare Stand with and without IMU corrections")
    parser.add_argument("--candidate-runtime", type=Path)
    parser.add_argument("--push", type=float, default=.10, help="Stand chest impulse per kg (m/s), .25 for Studio Push")
    parser.add_argument("--bundles", nargs="+", choices=BUNDLES, default=BUNDLES[:2])
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--profiles", nargs="+", choices=FLOOR_PROFILES, default=FLOOR_PROFILES[:2])
    parser.add_argument("--seed", type=int, default=62100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.push) or args.push < 0:
        parser.error("--push requires a nonnegative finite speed")
    if args.seed < 0 or args.seeds < 1 or args.workers < 1:
        parser.error("The seed must be nonnegative and seeds and workers must be positive")
    cases = args.cases or (STAND if args.compare_stand else CASES)
    if args.compare_stand and set(cases) - STAND.keys():
        parser.error("--compare-stand requires Stand balance cases")
    baseline = str(args.baseline_runtime.resolve(strict=True)) if args.baseline_runtime else None
    candidate = str(args.candidate_runtime.resolve(strict=True)) if args.candidate_runtime else None
    jobs = [(name, bundle, profile, seed, baseline, candidate)
            for name, bundle, profile, seed in product(
                cases, args.bundles, args.profiles, range(args.seed, args.seed + args.seeds))]
    print(f"{len(jobs)} baseline/candidate pairs", flush=True)
    with ProcessPoolExecutor(args.workers) as workers, args.output.open("w") as out:
        sources = {"baseline": hashlib.sha256(Path(baseline or candidate or robot.__file__).read_bytes()).hexdigest(),
                   "candidate": hashlib.sha256(Path(candidate or robot.__file__).read_bytes()).hexdigest()}
        out.write(json.dumps({"runtime_sha256": sources,
                              "compare_stand_feedback": args.compare_stand,
                              "stand_push_mps": args.push,
                              "studio_control_sha256": hashlib.sha256(Path(studio_control.__file__).read_bytes()).hexdigest(),
                              "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              "period_s": robot.PERIOD, "pair_count": len(jobs)}) + "\n")
        for i, row in enumerate(workers.map(partial(paired_trial, push=args.push), jobs), 1):
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            if i % 16 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} pairs", flush=True)


if __name__ == "__main__":
    main()

