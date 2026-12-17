"""Tasks: what a robot is asked to do, written without reference to any one robot.

A task is a TOML file: command ranges, reward weights, disturbances, and where episodes start. A reward
term is a small function of the current step; a task picks terms by name and weights them. Lengths and
speeds are in units of the robot's standing height, so one task file suits a 8 cm crab and a 25 cm biped alike.

The observation follows the Microduck's layout, for any number of joints:
gyro (3), gravity (3), joint positions relative to the standing pose (n),
joint velocities (n), the previous action (n), and the command (3). A task may
add a two-value gait clock (``clock_hz`` in its params), then a goal input (a task with
``[goals]``: which pose to go to, 0 = the first) and the progress through its reference
motion (a task with ``[reference]``: 0 at its start, 1 at its end), in that order.
The action is n joint targets: ``target = home + action_scale * action``, where
``action`` is the policy's output, clipped to +-``clip`` and passed through a first-order
low-pass filter (the "previous action" in the observation is that filtered value).
A task's ``[action]`` table may set its own ``scale`` (Mico's getup moves every joint by
2 rad per unit), per-joint ``groups``, ``clip`` and ``filter``.

Start states (``[start]``) and reference motions are in robogym/starts.py. Getting up tracks a
reference motion (``[reference]``: the robot's motion to follow, terms ``track_*``; straying from
it ends an episode once its grace time is over); a posture task has ``[goals]``: poses the goal
input names, switched every few seconds (terms ``goal_*``).

The same code runs on numpy arrays (the CPU backend) and torch tensors on the device (the GPU backend,
robogym/xp.py): reward terms use ``e.xp`` for anything beyond arithmetic.
"""

from __future__ import annotations

import fnmatch
import tomllib
from pathlib import Path
from typing import Callable

import numpy as np

from .robot import PREFIX, ROOT, Robot
from .sim import BatchSim, gravity_in_frame
from .xp import NumpyXP

TERMS: dict[str, Callable[["Env"], np.ndarray]] = {}
_NP = NumpyXP()
STANDING_UP = 0.93            # standing: the base's up axis, z component, above this (Mico's skill controller's test)
STANDING_HEIGHT = 0.874       # ... and the base above this share of the standing height (Mico: 0.165 m of 0.189)


def term(fn):
    TERMS[fn.__name__] = fn
    return fn


def _x(e):
    return getattr(e, "xp", _NP)


# ------------------------------------------------------------------ reward terms
# Each returns one number per world. Whether it is a reward or a cost is the
# sign of its weight in the task file.

@term
def track_velocity(e: "Env"):
    """1 when the base moves at the commanded forward/sideways speed, falling off smoothly."""
    err = ((e.vel_avg[:, :2] - e.command[:, :2]) ** 2).sum(1)
    return _x(e).exp(-err / e.sigma_v ** 2)


@term
def progress(e: "Env"):
    """Speed along the commanded direction, as a share of the commanded speed (capped at 1).

    The tracking terms above only pay near the target, which gives a robot that is
    standing still almost nothing to climb. This one pays for every bit of motion
    the right way, so a first shuffle is already worth something.
    """
    X = _x(e)
    speed = X.norm(e.command[:, :2], 1)
    along = (e.vel_avg[:, :2] * e.command[:, :2]).sum(1) / X.maximum(speed, 1e-6) ** 2
    turn = e.turn_avg * e.command[:, 2] / X.maximum(e.command[:, 2] ** 2, 1e-6)
    return X.where(speed > 0, X.clip(along, -1, 1), 0.0) + 0.5 * X.where(e.command[:, 2] != 0, X.clip(turn, -1, 1), 0.0)


@term
def track_turn(e: "Env"):
    return _x(e).exp(-((e.turn_avg - e.command[:, 2]) ** 2) / e.sigma_w ** 2)


@term
def tilt(e: "Env"):
    """0 when level, 1 on its side."""
    return (e.gravity[:, :2] ** 2).sum(1)


@term
def bounce(e: "Env"):
    return (e.lin_vel[:, 2] / e.h) ** 2


@term
def vertical_speed(e: "Env"):
    """The base's vertical speed in the world frame, in standing heights per second, squared (Mico's posture term
    lin_vel_z: sit down gently instead of dropping onto the bottom)."""
    return (e.sim.base_vel[:, 2] / e.h) ** 2


@term
def wobble(e: "Env"):
    return (e.gyro[:, :2] ** 2).sum(1)


@term
def height(e: "Env"):
    """Squared deviation from standing height (above the ground under the base), as a share of that height."""
    return ((e.base_z - e.h) / e.h) ** 2


@term
def torque(e: "Env"):
    """Mean squared servo torque, as a share of stall."""
    return ((e.torque / e.stall) ** 2).mean(1)


@term
def over_rated(e: "Env"):
    """How far servos are past their continuous rating, averaged over joints. A design that
    can only walk by overheating its servos should score badly here."""
    return _x(e).maximum(_x(e).abs(e.torque) / e.rated - 1.0, 0.0).mean(1)


@term
def heat(e: "Env"):
    """Servos running hot. Each servo's torque RMS over the last few seconds (a running average of its square: the
    current squared, which is what warms the motor) past ``heat_margin`` of its continuous rating, squared and summed
    over servos. Unlike over_rated, a short peak costs little and a servo held hard for long costs a lot, as on the
    real thing; the evaluation's verdict is the same RMS taken over the whole run."""
    X = _x(e)
    return (X.maximum(X.sqrt(e.heat) / e.rated - e.p["heat_margin"], 0.0) ** 2).sum(1)


@term
def joint_speed(e: "Env"):
    """Speed demanded beyond 80% of what the servo can do unloaded."""
    X = _x(e)
    return X.maximum(X.abs(e.sim.joint_vel) / e.noload - 0.8, 0.0).mean(1)


@term
def action_rate(e: "Env"):
    return ((e.action - e.prev_action) ** 2).mean(1)


@term
def joint_limit(e: "Env"):
    """Time spent in the last tenth of a joint's range."""
    X = _x(e)
    return X.maximum(X.abs(e.sim.joint_pos - e.mid) / e.half - 0.9, 0.0).mean(1)


@term
def air_time(e: "Env"):
    """Paid when a foot lands, for how long it was in the air beyond a minimum: the term
    that turns a shuffle into steps. Short hops earn nothing but are not punished, or a
    robot learns to keep every foot planted. Only while a movement is commanded."""
    X = _x(e)
    reward = (e.first_contact * X.clip(e.landed_after - e.p["air_time_s"], 0.0, 0.2)).sum(1)
    return reward * e.moving / 0.2


@term
def step_count(e: "Env"):
    """Touchdowns this control step, over the gait's feet (params.gait_feet; every foot without it), while a movement
    is commanded: priced, a shuffle of many short steps costs more than the same walk in fewer, longer ones
    (walk-stride, 2026-12-10: crab-hd1910-hang's walk put each leg down 3 times a second, 4-6 cm apart)."""
    X = _x(e)
    gait = getattr(e, "gait_feet", None)
    first = e.first_contact if gait is None else e.first_contact[:, gait]
    return X.float_(first).sum(1) * e.moving


@term
def side_balance(e: "Env"):
    """Left and right doing the same over a couple of seconds (params.balance_joints: joint patterns naming the left
    ones, e.g. ["LF_*"]; each one's partner is the same name starting with R): the squared difference, mirrored, of
    their running mean angle from home (rad), of their running mean speed (rad/s, a tenth of the weight) and of the
    running share of time the matching feet (params.balance_feet) are down. A running mean, so the two sides may
    step in turn; what costs is one arm held bent and still while the other strokes."""
    dq = e.bal_q[:, e.bal_left] - e.bal_sign * e.bal_q[:, e.bal_right]
    dv = e.bal_v[:, e.bal_left] - e.bal_v[:, e.bal_right]
    out = (dq ** 2).mean(1) + 0.1 * (dv ** 2).mean(1)
    if e.bal_feet_left is not None:
        out = out + ((e.bal_c[:, e.bal_feet_left] - e.bal_c[:, e.bal_feet_right]) ** 2).mean(1)
    return out


@term
def slip(e: "Env"):
    """Feet sliding while on the ground."""
    speed2 = (e.foot_vel[:, :, :2] ** 2).sum(2) / e.h ** 2
    return (speed2 * e.contact).mean(1)


@term
def posture(e: "Env"):
    """Distance from the standing pose; counted only when told to stand still. A task that names its posture joints
    (params.posture_joints: the legs, while a claw reaches) counts only those."""
    mask = getattr(e, "posture_mask", None)
    home = e.style_ref if getattr(e, "stages", None) else e.home      # a task with [stages]: its stage's reference
    if mask is None:
        return _x(e).abs(e.sim.joint_pos - home).mean(1) * ~e.moving
    return (_x(e).abs(e.sim.joint_pos - home) * mask).sum(1) / float(e.posture_count) * ~e.moving


# Standing still, counted only while told to stand (a zero command). Trained on walk-v4, the HD-1910 crab "stood" by
# stepping in place: 8.6 touchdowns a second, joints at 0.63 rad/s RMS (a third of its walk's) and the body turning
# 0.44 rad in 18 s (robogym still; walk-v4-still.toml). Nothing in walk-v4 priced it: track_velocity's tolerance is a
# standing height per second, joint_speed counts only past 80% of the servo's no-load speed, posture and pose only
# the distance from the standing pose.

@term
def still_joints(e: "Env"):
    """Mean squared joint speed (rad/s)^2 while told to stand; over the joints params.still_joints names, if it does
    (the legs, while an arm moves on its own reference)."""
    mask = getattr(e, "still_mask", None)
    if mask is None:
        return (e.sim.joint_vel ** 2).mean(1) * ~e.moving
    return ((e.sim.joint_vel ** 2) * mask).sum(1) / float(e.still_count) * ~e.moving


@term
def still_base(e: "Env"):
    """The base moving while told to stand: horizontal speed in standing heights per second and angular speed in rad/s
    (turning, rocking), squared and summed."""
    return (((e.sim.base_vel[:, :2] / e.h) ** 2).sum(1) + (e.gyro ** 2).sum(1)) * ~e.moving


@term
def still_feet(e: "Env"):
    """Share of feet off the ground while told to stand (every foot is down in the standing pose). A task that names
    its gait feet (params.gait_feet: claws held up are not among them) counts only those."""
    gait = getattr(e, "gait_feet", None)
    if gait is None:
        return (1.0 - _x(e).float_(e.contact).mean(1)) * ~e.moving
    return (1.0 - _x(e).float_(e.contact[:, gait]).mean(1)) * ~e.moving


@term
def still_action(e: "Env"):
    """Mean squared change of the (filtered) action per control step while told to stand."""
    return ((e.action - e.prev_action) ** 2).mean(1) * ~e.moving


@term
def pose(e: "Env"):
    """1 with every joint at its standing angle, falling off as they move away, at all times.

    The tolerance is wide while a movement is commanded (``pose_moving_rad``): room for a
    stride, but a leg parked against its end stop, or a limb dragged instead of stepped,
    scores badly. It is tight when told to stand. The Microduck's task has the same term;
    without it a policy is free to move by any contortion that happens to track the command.
    """
    X = _x(e)
    tol = X.where(e.moving, e.p["pose_moving_rad"], e.p["pose_standing_rad"])[:, None]
    home = e.style_ref if getattr(e, "stages", None) else e.home      # a task with [stages]: its stage's reference
    return X.exp(-(((e.sim.joint_pos - home) / tol) ** 2).mean(1))


@term
def feet_air_time(e: "Env"):
    """legged_gym's air time: at each touchdown, how long the foot was up beyond ``target_air_time_s`` (short
    steps cost, long ones pay); only while a movement is commanded. The biped walk's step-shaping term (Mico's)."""
    return (e.first_contact * (e.landed_after - e.p["target_air_time_s"])).sum(1) * e.moving


@term
def contact_phase(e: "Env"):
    """Share of feet whose ground contact matches the gait clock: the feet listed in ``phase_first`` stand during
    the first half of each clock cycle, the others during the second; standing still, every foot is down. Needs
    ``clock_hz``. Mico's alternating-gait term, generalised to any foot grouping."""
    X = _x(e)
    first = getattr(e, "first_feet", None)
    if first is None:                         # a bare namespace (tests): build it here
        first = np.zeros(e.contact.shape[1], bool)
        first[list(e.p.get("phase_first", [0]))] = True
    early = (e.phase < np.pi)[:, None]
    expected = X.where(e.moving[:, None], X.where(first[None], early, ~early), True)
    return X.float_(e.contact == expected).mean(1)


@term
def joint_vel(e: "Env"):
    """Mean squared joint speed (rad/s)^2."""
    return (e.sim.joint_vel ** 2).mean(1)


@term
def joint_acc(e: "Env"):
    """Mean squared joint acceleration over the last control step, (rad/s^2)^2: the change of each joint's speed since
    the step began, over the step's length (legged_gym's dof_acc, averaged over the joints instead of summed). The Env
    keeps the speeds the step starts from (joint_vel_before) when a task weights this term. Prices the jolts that
    joint_vel and action_rate let through: a walk's joints at 36-83 rad/s^2 RMS, crab-hd1910-hang 2026-10-21."""
    return (((e.sim.joint_vel - e.joint_vel_before) / e.robot.dt) ** 2).mean(1)


@term
def alive(e: "Env"):
    return _x(e).ones(e.B)


@term
def fell(e: "Env"):
    return _x(e).float_(e.terminated)


@term
def style(e: "Env"):
    """1 with the style joints (arms, neck, tail: [style]) on their reference motion, falling off with the mean squared
    error (``style_sigma``, rad^2). Mico's walk keeps its arms, head and tail moving with the gait this way."""
    err = (((e.sim.joint_pos - e.style_ref) ** 2) * e.style_mask).sum(1) / max(e.style_count, 1)
    return _x(e).exp(-err / e.p["style_sigma"])


@term
def style_residual(e: "Env"):
    """Mean squared action of the style joints: how far the policy moves them off their reference."""
    return ((e.action ** 2) * e.style_mask).sum(1) / max(e.style_count, 1)


# Getting up without a reference motion (tasks/getup.toml): from lying on the back or a side to the standing pose.
# Each counts how far along the robot is, so a first roll is already worth something: the base's up axis, its height
# once upright, the joints' distance from the standing pose once upright, and standing itself.

def _up(e):
    """The base's up axis, z component (world): 1 level, 0 on its side, -1 on its back."""
    return -e.gravity[:, 2]


@term
def upright(e: "Env"):
    """The base's up axis's z component: 1 level, 0 on its side, -1 on its back."""
    return _up(e)


@term
def rise(e: "Env"):
    """Base height above the ground as a share of the standing height (capped at 1), as far as the base is upright
    (times its up axis's z component, from 0): lying on its back high on its legs earns nothing."""
    X = _x(e)
    return X.clip(e.base_z / e.h, 0.0, 1.0) * X.clip(_up(e), 0.0, 1.0)


@term
def home_pose(e: "Env"):
    """exp(-mean squared distance of the joints from the standing pose / home_pose_sigma (rad^2)), as far as the base
    is upright (from 0): fold the legs back under once the right way up."""
    X = _x(e)
    err = ((e.sim.joint_pos - e.home) ** 2).mean(1)
    return X.exp(-err / e.p["home_pose_sigma"]) * X.clip(_up(e), 0.0, 1.0)


@term
def stood(e: "Env"):
    """1 while standing as the skill evaluation tests it (evaluate.py): up axis above 0.93, base above 0.874 standing
    heights, every foot of the gait down (params.gait_feet; all feet without it). The evaluation also asks for still."""
    X = _x(e)
    gait = getattr(e, "gait_feet", None)
    feet = (e.contact if gait is None else e.contact[:, gait]).all(1)
    return X.float_((_up(e) > STANDING_UP) & (e.base_z > STANDING_HEIGHT * e.h) & feet)


# Claws held up (tasks/walk-claws-up.toml): the feet a task lifts (params.lifted_feet: the claw pads) off the floor.

@term
def lifted_contact(e: "Env"):
    """Share of the lifted feet (params.lifted_feet) touching the ground."""
    return _x(e).float_(e.contact[:, e.lifted_feet]).mean(1)


@term
def lifted_height(e: "Env"):
    """Height of the lifted feet above the ground, each as a share of params.lift_height (standing heights) and capped
    at 1, averaged: 1 with every lifted foot at least that high."""
    X = _x(e)
    z = e.foot_pos[:, e.lifted_feet, 2] - e.ground[:, None]
    return X.clip(z / (e.p["lift_height"] * e.h), 0.0, 1.0).mean(1)


# Reaching for an object and grasping it with a claw ([object], robogym/scene.py; tasks/reach-grasp.toml): the
# distance from the object to the nearest claw's grasp point (between its jaws), a pinch (that claw's finger touching
# something with the object between the jaws) and a lift (pinched, the object off the floor).

def _claw_distance(e):
    """(B, claws): each claw's grasp point to the object's centre, m."""
    return _x(e).norm(e.grasp_pos - e.object_pos[:, None, :], 2)


def _pinch(e):
    X = _x(e)
    d = _claw_distance(e)
    return ((e.finger_touch > e.p["pinch_force"]) & (d < e.p["pinch_distance"])).any(1)


@term
def reach(e: "Env"):
    """The nearest claw's grasp point to the object: exp(-d^2 / reach_far^2) and exp(-d^2 / reach_near^2), averaged
    (the wide one pulls from afar, the narrow one sets the jaws around it)."""
    X = _x(e)
    d2 = X.amax(-(_claw_distance(e) ** 2), 1) * -1.0
    return 0.5 * X.exp(-d2 / e.p["reach_far"] ** 2) + 0.5 * X.exp(-d2 / e.p["reach_near"] ** 2)


@term
def pinch(e: "Env"):
    """1 while a claw's finger presses on something (touch above pinch_force, N) with the object's centre within
    pinch_distance (m) of that claw's grasp point."""
    return _x(e).float_(_pinch(e))


@term
def claw_open(e: "Env"):
    """The nearest claw's finger opened (its angle from closed over open_rad, capped at 1), as far as that claw is near
    the object (exp(-d^2 / open_near^2)) and not yet pinching it: open the jaws on the way in, so the object can get
    between them. params.finger_joints names each claw's finger joint, in [object] claws order; closed is 0."""
    X = _x(e)
    d = _claw_distance(e)
    near = X.exp(-(d ** 2) / e.p["open_near"] ** 2)                      # (B, claws)
    opened = X.clip(X.abs(e.sim.joint_pos[:, e.finger_idx]) / e.p["open_rad"], 0.0, 1.0)
    nearest = X.float_(d <= X.amax(-d, 1)[:, None] * -1.0 + 1e-9)       # 1 for the nearest claw
    return (near * opened * nearest).sum(1) * (1.0 - X.float_(_pinch(e)))


@term
def lift_object(e: "Env"):
    """While pinched: the object's lift off the floor as a share of lift_target (m), capped at 1."""
    X = _x(e)
    lift = e.object_pos[:, 2] - e.object_rest_z
    return X.float_(_pinch(e)) * X.clip(lift / e.p["lift_target"], 0.0, 1.0)


# Holding an item a person hands over ([item], robogym/scene.py, and [stages]; tasks/grasp-carry.toml): told to offer
# (stage 0), the claw opens; the person puts the item between its jaws; told to grip (stage 1), it closes on it, the
# person lets go, and it carries the item. Each jaw's touch is the normal force on that jaw's pieces.

def _gripping(e):
    """Both jaws pressing on something (each jaw's touch over grip_force, N) with the item in the claw."""
    return (e.item_palm_touch > e.p["grip_force"]) & (e.item_finger_touch > e.p["grip_force"]) & e.item_placed & \
        ~e.item_dropped


@term
def grip_open(e: "Env"):
    """Told to offer, once its reference has had time to open the claw (past the stage's first key): the finger opened
    as a share of open_rad (from shut, either sign), capped at 1; before the item is in, the room for it."""
    X = _x(e)
    opened = X.clip(X.abs(e.sim.joint_pos[:, e.finger_index]) / e.p["open_rad"], 0.0, 1.0)
    waiting = ~e.item_placed
    if e.item_mode == "in_front":       # (taking it itself: open until it has it)
        waiting = ~_gripping(e) & ~e.item_released
    return opened * X.float_((e.stage == 0) & (e.stage_t >= e.stage_first_key[0]) & waiting)


@term
def grip(e: "Env"):
    """1 while told to grip (and after) with both jaws pressing on the item, from grip_after_s past the command; an
    item held in front ([item.hand] mode "in_front": the crab takes it itself) counts in any stage."""
    told = (e.stage == 1) & (e.stage_t >= e.p["grip_after_s"])
    return _x(e).float_(_gripping(e) & (told | (e.item_mode == "in_front")))


@term
def reach_item(e: "Env"):
    """Until the hand lets go of it: the claw's grip point to the item's centre, exp(-d^2 / reach_sigma^2) (m), averaged
    with exp(-d^2 / reach_near_sigma^2) if the task gives one."""
    X = _x(e)
    d2 = ((e.item_pos - e.grip_pos) ** 2).sum(1)
    near = e.p.get("reach_near_sigma")                 # (and a narrower one, averaged with it, if given)
    r = X.exp(-d2 / e.p["reach_sigma"] ** 2)
    if near:
        r = 0.5 * r + 0.5 * X.exp(-d2 / float(near) ** 2)
    return r * X.float_(e.item_placed & ~e.item_released)


@term
def item_held(e: "Env"):
    """Once the person has let go: exp(-d^2 / hold_sigma^2), d the item's centre to the claw's grip point (m)."""
    X = _x(e)
    d2 = ((e.item_pos - e.grip_pos) ** 2).sum(1)
    return X.exp(-d2 / e.p["hold_sigma"] ** 2) * X.float_(e.item_released & ~e.item_dropped)


@term
def finger_load(e: "Env"):
    """The gripping finger's torque over its continuous rating, squared: squeeze no harder than holding needs."""
    return (e.torque[:, e.finger_index] / e.rated[e.finger_index]) ** 2


@term
def item_drop(e: "Env"):
    """1 at the step the item falls out of the claw (past drop_distance from its grip point, after the hand let go):
    the episode ends there."""
    return _x(e).float_(e.item_dropped_now)


# Following a reference motion (getup) and reaching a goal pose (posture): Mico's tracking terms, each 1 on target
# and falling off with the squared error. Pose errors are means over the joints (Mico sums them over its 20 servos:
# its sigma / 20); heights are in standing heights (Mico's sigma in m^2 / h^2); gravity is the unit vector in the
# base frame, as Mico's.

@term
def track_pose(e: "Env"):
    """Joint angles against the reference's at the current time: exp(-mean squared error / track_pose_sigma)."""
    err = ((e.sim.joint_pos - e.ref_now("joints")) ** 2).mean(1)
    return _x(e).exp(-err / e.p["track_pose_sigma"])


@term
def track_height(e: "Env"):
    """Base height against the reference's: exp(-(error / h)^2 / track_height_sigma)."""
    err = ((e.sim.base_pos[:, 2] - e.ref_now("height")) / e.h) ** 2
    return _x(e).exp(-err / e.p["track_height_sigma"])


@term
def track_orientation(e: "Env"):
    """Base tilt against the reference's (heading free): exp(-|gravity - reference gravity|^2 / track_gravity_sigma)."""
    err = ((e.gravity_base - e.ref_now("gravity")) ** 2).sum(1)
    return _x(e).exp(-err / e.p["track_gravity_sigma"])


@term
def track_position(e: "Env"):
    """Base position (x, y, in the world) against the reference's, for a reference recorded where it happens ([reference]
    in_place: a climb, its step at a fixed place): exp(-(distance / h)^2 / track_position_sigma)."""
    err = ((e.sim.base_pos[:, :2] - e.ref_now("xy")) ** 2).sum(1) / e.h ** 2
    return _x(e).exp(-err / e.p["track_position_sigma"])


def _yaw(X, q):
    """Heading (rad) of unit quaternions q (B, 4), wxyz: the angle of the body's x axis about the world's z."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return X.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@term
def track_heading(e: "Env"):
    """Heading against the reference's, for a reference recorded where it happens ([reference] in_place: a climb keeps
    facing its step): exp(-(angle wrapped to +-pi)^2 / track_heading_sigma)."""
    X = _x(e)
    d = _yaw(X, e.sim.base_quat) - e.ref_now("yaw")
    d = X.arctan2(X.sin(d), X.cos(d))
    return X.exp(-d * d / e.p["track_heading_sigma"])


@term
def goal_pose(e: "Env"):
    """Joint angles against the goal pose's: exp(-mean squared error / goal_pose_sigma)."""
    err = ((e.sim.joint_pos - e.goal_now("joints")) ** 2).mean(1)
    return _x(e).exp(-err / e.p["goal_pose_sigma"])


@term
def goal_height(e: "Env"):
    err = ((e.sim.base_pos[:, 2] - e.goal_now("height")) / e.h) ** 2
    return _x(e).exp(-err / e.p["goal_height_sigma"])


@term
def goal_orientation(e: "Env"):
    err = ((e.gravity_base - e.goal_now("gravity")) ** 2).sum(1)
    return _x(e).exp(-err / e.p["goal_gravity_sigma"])


# ------------------------------------------------------------------ environment

def load_task(name_or_path: str) -> dict:
    path = Path(name_or_path)
    if not path.suffix:
        path = ROOT / "tasks" / f"{name_or_path}.toml"
    task = tomllib.loads(path.read_text())
    unknown = set(task["rewards"]) - set(TERMS)
    if unknown:
        raise ValueError(f"task {task['name']!r} uses reward terms that do not exist: {sorted(unknown)}")
    return task


def unmet_needs(task: dict, references: set[str] | dict, keyframes: set[str] | dict,
                names: dict[str, set[str]] | None = None) -> list[str]:
    """What a robot lacks to run `task`, without building its Env (Env raises the same, one at a time): a reference
    motion it tracks or starts from ([reference] name, against the manifest's [references.*]), and poses it starts in
    or aims for ([start] states, [goals] poses, against the model's keyframes; home, fallen and reference are always
    there). Empty: the robot can run it. Robot Studio lists only those (a crab is not offered Mico's get-up)."""
    out = []
    ref = (task.get("reference") or {}).get("name")
    if ref and ref not in references:
        out.append(f"reference motion {ref!r} ([references.{ref}] in the manifest)")
    starts = [k for k, v in (task.get("start") or {}).get("states", {}).items() if v > 0]
    goals = (task.get("goals") or {}).get("poses", [])
    from .starts import LYING

    for pose in dict.fromkeys([*starts, *goals]):
        if pose not in ("home", "robot_home", "fallen", "reference", *LYING) and not pose.startswith("pose_of:") \
                and pose not in keyframes:
            out.append(f"keyframe {pose!r}")
    if names is not None:       # the joints and bodies the task names ({"joints": .., "bodies": ..} of the model)
        joints, bodies = names.get("joints", set()), names.get("bodies", set())
        style = task.get("style") or {}
        patterns = [*task.get("home", {}), *(p for g in task.get("action", {}).get("groups", []) for p in g["joints"]),
                    *task.get("action", {}).get("bounds", {}),
                    *(p for e in style.get("joint", []) for p in e["joints"]),
                    *(p for m in style.get("move", []) for e in m.get("joint", []) for p in e["joints"])]
        for pat in dict.fromkeys(patterns):
            if not any(fnmatch.fnmatch(j, pat) for j in joints):
                out.append(f"joint {pat!r}")
        wanted = [*(task.get("object") or {}).get("palms", []), *(task.get("object") or {}).get("fingers", []),
                  *(m[8:] for group in (task.get("contacts") or {}).values() for m in group if m.startswith("subtree:"))]
        out += [f"body {b!r}" for b in dict.fromkeys(wanted) if b not in bodies]
    return out


def action_scales(robot: Robot, task: dict) -> np.ndarray:
    """Radians per unit of action, per joint: the robot's action_scale, or the task's [action] scale, then its
    groups ({joints = [patterns], scale = ...}) in order."""
    act = task.get("action", {})
    scale = np.full(robot.n, float(act.get("scale", robot.action_scale)))
    for group in act.get("groups", []):
        hit = [k for k, j in enumerate(robot.joints) if any(fnmatch.fnmatch(j, p) for p in group["joints"])]
        if not hit:
            raise ValueError(f"task {task['name']!r}: action group {group['joints']} matches no joint of {robot.name}")
        scale[hit] = float(group["scale"])
    return scale


def action_bounds(robot: Robot, task: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """The joint targets a task allows (rad, per joint), or None: the model's ranges narrowed by its [action.bounds]
    ({pattern = [lo, hi]}), the targets clipped to them every step. A joint the model lets turn further than the task
    wants: the crabs' raised-arm tasks keep the arm roll (?F_J1, -272..+80 deg on crab-hd1910-hang) within +-180 deg,
    so a policy cannot hold the claws back over the body (the user, 2026-10-21)."""
    b = task.get("action", {}).get("bounds")
    if not b:
        return None
    lo, hi = robot.limits[:, 0].copy(), robot.limits[:, 1].copy()
    for pattern, (a, z) in b.items():
        hit = [k for k, j in enumerate(robot.joints) if fnmatch.fnmatch(j, pattern)]
        if not hit:
            raise ValueError(f"task {task['name']!r}: action bounds {pattern!r} match no joint of {robot.name}")
        lo[hit], hi[hit] = np.maximum(lo[hit], float(a)), np.minimum(hi[hit], float(z))
    return lo, hi


STYLE_KEYS = ("offset", "sin1", "sin2", "cos1", "rise2", "turn", "turn_clip")


def style_table(robot: Robot, task: dict) -> dict | None:
    """The task's [style] as per-joint coefficient arrays (robot.joints order), or None.

    A style is a reference motion for joints that don't walk (arms, neck, tail), timed by the gait clock and scaled
    by how fast the command asks to go: for each joint, home + offset + speed * (sin1 sin(phase) + sin2 sin(2 phase)
    + cos1 cos(phase) + rise2 (1 + sin(2 phase)) / 2) + clip(turn * turn command, +-turn_clip), where speed is the
    commanded speed over ``full_speed`` (heights/s), capped at 1, and at least half the turn rate over ``turn_speed``.
    Mico's walk (mico/env.py, StyleConfig.style_reference) is one: arms swing against the legs, the head bobs and
    nods and looks into turns, the tail wags."""
    st = task.get("style")
    if not st or st.get("move"):            # moves (style_moves) instead of one style
        return None
    return _style_entries(robot, task, st, st.get("joint", []))


def _style_entries(robot: Robot, task: dict, st: dict, entries: list[dict]) -> dict:
    table = {k: np.zeros(robot.n) for k in STYLE_KEYS}
    table["turn_clip"][:] = np.inf
    mask = np.zeros(robot.n, bool)
    for entry in entries:
        hit = [k for k, j in enumerate(robot.joints) if any(fnmatch.fnmatch(j, p) for p in entry["joints"])]
        if not hit:
            raise ValueError(f"task {task['name']!r}: style joints {entry['joints']} match no joint of {robot.name}")
        mask[hit] = True
        for key in STYLE_KEYS:
            if key in entry:
                table[key][hit] = float(entry[key])
    table["mask"] = mask
    table["full_speed"] = float(st.get("full_speed", 1.0)) * robot.home_height      # m/s
    table["turn_speed"] = float(st.get("turn_speed", 0.6))
    return table


def style_moves(robot: Robot, task: dict) -> dict | None:
    """The task's [[style.move]] list, or None: motions to perform standing, chosen by a move input (0 = the first)
    and switched every few seconds in training ([style] switch_s). Each move is a style (style_table: per-joint
    offset and waves on the clock) at full amplitude whatever the command, named by its `name`; a joint no move lists
    holds home. Expressive moves (tasks/expressive.toml): a claw wave, a dance."""
    st = task.get("style") or {}
    moves = st.get("move")
    if not moves:
        return None
    tables = [_style_entries(robot, task, st, m.get("joint", [])) for m in moves]
    mask = np.any([t["mask"] for t in tables], 0)
    for t in tables:
        t["always"] = True
    return dict(names=[m.get("name", f"move {k}") for k, m in enumerate(moves)], tables=tables, mask=mask,
                switch_s=list(st.get("switch_s", [4.0, 8.0])))


def style_reference(xp, table: dict, home, phase, command):
    """The style joints' targets (B, n) for gait phase (B,) and command (B, 3) in m/s, m/s, rad/s; other joints at
    home. `table` holds the coefficients as arrays of `xp` (Env) or numpy (the skill controller). A move's table
    (style_moves: "always") is at full amplitude whatever the command."""
    if table.get("always"):
        speed = 1.0
    else:
        speed = xp.minimum(xp.sqrt(command[:, 0] ** 2 + command[:, 1] ** 2) / table["full_speed"], 1.0)
        speed = xp.maximum(speed, 0.5 * xp.minimum(xp.abs(command[:, 2]) / table["turn_speed"], 1.0))[:, None]
    s1, s2, c1 = xp.sin(phase)[:, None], xp.sin(2 * phase)[:, None], xp.cos(phase)[:, None]
    wave = table["sin1"] * s1 + table["sin2"] * s2 + table["cos1"] * c1 + table["rise2"] * 0.5 * (1 + s2)
    turn = xp.clip(table["turn"] * command[:, 2:3], -table["turn_clip"], table["turn_clip"])
    return home + table["offset"] + speed * wave + turn


def task_home(robot: Robot, task: dict) -> np.ndarray:
    """The pose the task's actions, observation and pose terms are about: the robot's standing pose, with the task's
    [home] table laid on top ({joint name or pattern = angle}, clipped to the joint's range)."""
    home = robot.home.copy()
    for pattern, angle in task.get("home", {}).items():
        hit = [k for k, j in enumerate(robot.joints) if fnmatch.fnmatch(j, pattern)]
        if not hit:
            raise ValueError(f"task {task['name']!r}: [home] {pattern!r} matches no joint of {robot.name}")
        home[hit] = float(angle)
    return np.clip(home, robot.limits[:, 0], robot.limits[:, 1])


def feet_matching(robot: Robot, patterns, task: dict) -> list[int]:
    """Indices into robot.feet of the feet whose names match any of `patterns`."""
    out = [k for k, f in enumerate(robot.feet) if any(fnmatch.fnmatch(f, p) for p in patterns)]
    for p in patterns:
        if not any(fnmatch.fnmatch(f, p) for f in robot.feet):
            raise ValueError(f"task {task['name']!r}: feet {p!r} match none of {robot.name}'s ({robot.feet})")
    return out


def observation_layout(robot: Robot, task: dict) -> list[list]:
    """[name, size] of each block of the observation, in order (policy.json records it)."""
    n = robot.n
    # (a task with [stages]: the joints from the stage's reference, which the actions move them around; it is home
    # whenever no stage moves it)
    out = [["gyro", 3], ["gravity", 3], ["joint_pos_minus_reference" if task.get("stages") else "joint_pos_minus_home", n],
           ["joint_vel", n], ["last_action", n], ["command_fwd_side_turn_normalised", 3]]
    if task.get("params", {}).get("clock_hz"):
        out.append(["gait_clock_sin_cos", 2])
    if task.get("goals"):
        out.append(["goal_index", 1])
    if task.get("reference"):
        out.append(["reference_progress", 1])
    if task.get("object"):
        out.append(["object_in_base_frame_heights", 3])
    if (task.get("style") or {}).get("move"):
        out.append(["move_index", 1])
    if task.get("stages"):
        out.append(["stage_index_and_time", 2])
    if task.get("camera"):
        out.append(["item_seen_base_heights_age_seen", 5])
    if task.get("target"):
        out.append(["target_in_heading_frame_heights", 2])
    return out


def to_frame(xp, q, v):
    """World vectors v (B, 3) in the frames of unit quaternions q (B, 4), wxyz: R(q)^T v, elementwise."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    r00, r01, r02 = 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)
    r10, r11, r12 = 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)
    r20, r21, r22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return xp.stack([r00 * vx + r10 * vy + r20 * vz, r01 * vx + r11 * vy + r21 * vz, r02 * vx + r12 * vy + r22 * vz], 1)


class Env:
    def __init__(self, robot: Robot, task: dict, n_worlds: int, seed: int = 0,
                 nthread: int | None = None, evaluate: bool = False, backend: str = "cpu",
                 device: str | None = None, auto_reset: bool = True):
        """auto_reset=False: an episode that ends (a fall, a stray from the reference, the time limit) is reported
        but the world carries on where it is (for evaluations that watch a robot try for a fixed time)."""
        # A task with terrain or an object runs the robot in a scene of its own (robogym/scene.py); else the robot.
        from .scene import scene_robot

        self.base_robot = robot
        robot = scene_robot(robot, task)
        self.robot, self.task, self.B, self.evaluate, self.auto_reset = robot, task, n_worlds, evaluate, auto_reset
        self.terrain, self.object = robot.extras.get("terrain"), robot.extras.get("object")
        if backend == "gpu":
            from .warp_sim import WarpSim       # imported on demand: needs mujoco-warp
            self.sim = WarpSim(robot, n_worlds, seed, device=device, randomise=not evaluate)
            from .xp import TorchXP
            self.xp = TorchXP(self.sim.xp.device, seed + 1)
        else:
            self.sim = BatchSim(robot, n_worlds, nthread, seed, variants=not evaluate)
            self.xp = NumpyXP(seed + 1)
        X = self.xp
        self.rng = getattr(X, "rng", None)
        self.h = h = robot.home_height
        self.p = {"air_time_s": 0.12, "pose_moving_rad": 0.5, "pose_standing_rad": 0.15, "heat_s": 3.0,
                  "heat_margin": 0.8, "target_air_time_s": 0.2, "track_pose_sigma": 0.05,
                  "track_height_sigma": 0.056, "track_gravity_sigma": 0.2, "goal_pose_sigma": 0.025,
                  "goal_height_sigma": 0.056, "goal_gravity_sigma": 0.1, "track_position_sigma": 0.5,
                  "track_heading_sigma": 0.05,
                  **task.get("params", {})}
        if "contact_phase" in task["rewards"] and not task.get("params", {}).get("clock_hz"):
            raise ValueError(f"task {task['name']!r}: contact_phase needs a gait clock (params.clock_hz)")
        self.weights = {k: float(v) for k, v in task["rewards"].items() if v != 0}
        # Weights that grow through training ([curriculum] term = [start, end] or [start, end, floor]: the share of the
        # run over which the weight ramps from floor (default 0) times its value to all of it). The trainer sets
        # `training_progress` (0 at the first iteration, 1 at the last); anywhere else (evaluations, Studio) it stays
        # 1: full weights.
        self.curriculum = {}
        for name, ramp in task.get("curriculum", {}).items():
            if name not in self.weights:
                raise ValueError(f"task {task['name']!r}: [curriculum] {name!r} is not one of its reward terms")
            start, end, floor = (list(ramp) + [0.0])[:3]
            if not 0.0 <= start <= end <= 1.0 or not 0.0 <= floor <= 1.0:
                raise ValueError(f"task {task['name']!r}: [curriculum] {name} = {ramp}: want 0 <= start <= end <= 1 "
                                 "and 0 <= floor <= 1")
            self.curriculum[name] = (float(start), float(end), float(floor))
        self.training_progress = 1.0
        self.disturb = {} if evaluate else task.get("disturb", {})
        # [sensing]: the robot's readings as its controller gets them. delay_steps = [lo, hi]: the gyro, gravity and
        # joint readings that many control steps late, one figure per world (crab-hd1910-hang, 2026-12-11: a swing
        # trained on the instant's readings held still in simulation and shook on the robot; one step of delay made
        # the same shake in simulation, analysis/policy_shake_sim.py). counts_per_turn: the joint positions in encoder
        # counts and the speeds from two successive readings, as a controller without a speed sensor works them out.
        # Unlike [disturb] this stays on in evaluation: it is how the robot is.
        self.sensing = task.get("sensing", {})
        self._sense_hist, self._sense_n, self._sense_seen = None, 0, -1
        if self.sensing:
            lo, hi = self.sensing.get("delay_steps", [0, 0])
            if not 0 <= lo <= hi <= 8:
                raise ValueError(f"task {task['name']!r}: [sensing] delay_steps = [{lo}, {hi}]: want 0 <= lo <= hi <= 8")
            ilo, ihi = self.sensing.get("imu_delay_steps", [lo, hi])
            hlo, hhi = self.sensing.get("imu_hold_steps", [1, 1])
            if not (0 <= ilo <= ihi <= 8 and 1 <= hlo <= hhi <= 8):
                raise ValueError(f"task {task['name']!r}: [sensing] imu_delay_steps = [{ilo}, {ihi}], imu_hold_steps = "
                                 f"[{hlo}, {hhi}]: want 0 <= lo <= hi <= 8 and holds from 1")
            # (imu_delay_steps: the gyro and gravity late by their own figure; imu_hold_steps: a new IMU reading only
            # every so many control steps, the last one held between. Snappy's BNO085, 2026-12-10: a new gyro value
            # every 40-60 ms against the 20 ms step, so 0-3 steps old, held 2-3; the joints 0-1.)
            self._sense_max = int(max(hi, ihi))
            self._sense_rng = ((int(lo), int(hi)), (int(ilo), int(ihi)), (int(hlo), int(hhi)))
        self.term_cfg = {"max_tilt_deg": 60.0, "min_height": 0.4, **task.get("termination", {})}
        for group in self.term_cfg.get("floor_contact", []):
            if group not in robot.contacts:
                raise ValueError(f"task {task['name']!r} ends an episode when {group!r} touches the floor, but "
                                 f"{robot.name}'s manifest has no such [contacts] group (it has {sorted(robot.contacts)})")

        # The robot's constants, on this environment's arrays. The task may hold some joints elsewhere than the
        # robot's standing pose ([home]: claws held up): actions, the observation and the pose terms are then about
        # its pose; episodes still start from the robot's own.
        rated = np.where(np.isnan(robot.rated_nm), robot.stall_nm, robot.rated_nm)
        self.home_np = task_home(robot, task)
        self.home, self.stall, self.rated = X.asarray(self.home_np), X.asarray(robot.stall_nm), X.asarray(rated)
        self.noload = X.asarray(np.where(np.isnan(robot.noload_rad_s), np.inf, robot.noload_rad_s))
        lo, hi = robot.limits[:, 0], robot.limits[:, 1]
        self.mid, self.half = X.asarray((lo + hi) / 2), X.asarray((hi - lo) / 2)
        first = np.zeros(len(robot.feet), bool)
        first[list(self.p.get("phase_first", [0]))] = True
        self.first_feet = X.asarray(first)
        # Feet by role (patterns over robot.feet): those the gait stands on (still_feet, stood), those held up.
        self.gait_feet = X.index(feet_matching(robot, self.p["gait_feet"], task)) if "gait_feet" in self.p else None
        self.lifted_feet = X.index(feet_matching(robot, self.p.get("lifted_feet", []), task))
        if "side_balance" in self.weights:              # left joints (and feet), their right partners, the mirror's sign
            left = [j for j in robot.joints if any(fnmatch.fnmatch(j, q) for q in self.p["balance_joints"])]
            li, ri = [robot.joints.index(j) for j in left], [robot.joints.index("R" + j[1:]) for j in left]
            same = np.all(np.abs(robot.limits[li] - robot.limits[ri]) < 1e-6, axis=1)
            self.bal_left, self.bal_right = X.index(li), X.index(ri)
            self.bal_sign = X.asarray(np.where(same, 1.0, -1.0))[None]
            fl = feet_matching(robot, self.p.get("balance_feet", []), task)
            self.bal_feet_left = X.index(fl) if fl else None
            self.bal_feet_right = X.index([robot.feet.index("R" + robot.feet[k][1:]) for k in fl]) if fl else None
            self.bal_q, self.bal_v = X.zeros((n_worlds, len(robot.joints))), X.zeros((n_worlds, len(robot.joints)))
            self.bal_c = X.zeros((n_worlds, len(robot.feet))) + 0.5
        if any(k.startswith("lifted_") for k in self.weights) and not len(self.p.get("lifted_feet", [])):
            raise ValueError(f"task {task['name']!r}: lifted_* terms need params.lifted_feet")
        self.p.setdefault("home_pose_sigma", 0.1)
        for k, v in (("reach_far", 0.1), ("reach_near", 0.02), ("pinch_force", 0.05), ("pinch_distance", 0.025),
                     ("lift_target", 0.03)):
            self.p.setdefault(k, v)
        self.still_mask = None
        if "still_joints" in self.p:
            hit = [any(fnmatch.fnmatch(j, pat) for pat in self.p["still_joints"]) for j in robot.joints]
            if not any(hit):
                raise ValueError(f"task {task['name']!r}: params.still_joints match no joint of {robot.name}")
            self.still_mask, self.still_count = X.asarray(np.array(hit, float)), int(sum(hit))
        self.posture_mask = None
        if "posture_joints" in self.p:
            hit = [any(fnmatch.fnmatch(j, pat) for pat in self.p["posture_joints"]) for j in robot.joints]
            if not any(hit):
                raise ValueError(f"task {task['name']!r}: posture_joints match no joint of {robot.name}")
            self.posture_mask, self.posture_count = X.asarray(np.array(hit, float)), int(sum(hit))
        if any(k in self.weights for k in ("reach", "pinch", "lift_object", "claw_open")) and not task.get("object"):
            raise ValueError(f"task {task['name']!r}: reach, pinch, claw_open and lift_object need an [object]")
        self.p.setdefault("open_near", 0.05)
        self.p.setdefault("open_rad", 0.5)
        if "claw_open" in self.weights:
            self.finger_idx = X.index([robot.joints.index(j) for j in self.p["finger_joints"]])
        self.p.setdefault("lift_height", 0.3)

        # A style reference for the joints that don't walk ([style]): the action moves them around it, not home.
        table = style_table(robot, task)
        self.style = None if table is None else {k: (X.asarray(v) if isinstance(v, np.ndarray) else v)
                                                 for k, v in table.items() if k != "mask"}
        self.style_mask = X.asarray(table["mask"] if table else np.zeros(robot.n, bool))
        self.style_count = int(table["mask"].sum()) if table else 0
        self.p.setdefault("style_sigma", 0.015)
        # Moves ([[style.move]]): one style each, picked by the move input, switched every few seconds in training.
        moves = style_moves(robot, task)
        self.moves, self.move_names, self.fixed_move = None, [], None
        if moves is not None:
            self.moves = [{k: (X.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in t.items() if k != "mask"}
                          for t in moves["tables"]]
            self.move_names, self.move_switch_s = moves["names"], moves["switch_s"]
            self.style_mask = X.asarray(moves["mask"])
            self.style_count = int(moves["mask"].sum())
        self.move = X.ints(n_worlds, 0)
        self.move_timer = X.full(n_worlds, np.inf)
        # Stages ([stages]: the operator's commands, an index input, each moving the joints' reference through its
        # keys) and an item a person hands over ([item], robogym/scene.py).
        self.stages, self.item = None, robot.extras.get("item")
        if task.get("stages"):
            self._init_stages(robot, task, task["stages"])
        elif self.item is not None:
            raise ValueError(f"task {task['name']!r}: an [item] is handed over in [stages] (offer, then grip)")

        # The action: scale per joint, clip, low-pass filter.
        act = task.get("action", {})
        self.action_scale_np = action_scales(robot, task)
        self.action_scale = X.asarray(self.action_scale_np)
        bounds = action_bounds(robot, task)
        self.target_bounds = None if bounds is None else (X.asarray(bounds[0]), X.asarray(bounds[1]))
        self.action_clip = float(act.get("clip", 4.0))
        self.action_filter = float(act.get("filter", robot.action_filter))

        c = task.get("commands", {})
        # Command ranges: forward and sideways in standing heights per second, turn in rad/s.
        lo3 = np.array([c.get("forward", [0, 0])[0] * h, c.get("sideways", [0, 0])[0] * h, c.get("turn", [0, 0])[0]])
        hi3 = np.array([c.get("forward", [0, 0])[1] * h, c.get("sideways", [0, 0])[1] * h, c.get("turn", [0, 0])[1]])
        self.cmd_lo_np, self.cmd_hi_np = lo3, hi3
        self.cmd_scale_np = np.maximum(np.maximum(np.abs(lo3), np.abs(hi3)), 1e-6)
        self.cmd_lo, self.cmd_hi, self.cmd_scale = X.asarray(lo3), X.asarray(hi3), X.asarray(self.cmd_scale_np)
        self.sigma_v = 0.5 * max(self.cmd_scale_np[0], self.cmd_scale_np[1], 0.25 * h)
        self.sigma_w = 0.5 * max(self.cmd_scale_np[2], 0.25)
        # A task may set its tracking tolerances itself (walk-stride, 2026-12-10): half the top command lets a walk
        # drift sideways at a tenth of its speed and turn at 0.06 rad/s for 1-6% of the term.
        if "velocity_sigma" in self.p:
            self.sigma_v = float(self.p["velocity_sigma"]) * h       # standing heights per second
        if "turn_sigma" in self.p:
            self.sigma_w = float(self.p["turn_sigma"])               # rad/s
        self.standing_share = float(c.get("standing_share", 0.0))
        self.resample_s = c.get("resample_s", [4.0, 8.0])
        # [target]: a spot on the floor that leads the robot (a laser dot, a ball), which the policy sees in place of
        # a command: its place from the base in the heading's frame while the face camera has it in view
        # (_spot_command). The command the reward terms track is worked out from it every step and kept from the
        # observation. The spot travels (_spot_move): its place, its course, its speed and its turn rate.
        self.spot_cfg = task.get("target")
        if self.spot_cfg is not None:
            self.spot_xy = X.zeros((n_worlds, 2))
            self.spot_timer = X.zeros(n_worlds)
            self.spot_seen = X.zeros((n_worlds, 2))
            self.spot_course = X.zeros(n_worlds)
            self.spot_speed = X.zeros(n_worlds)
            self.spot_turn = X.zeros(n_worlds)
        # Practise where it is weakest. A share of commands (``focus_share``) go straight
        # along one direction - forward, backward, left, right, or turning either way - and
        # the direction is drawn in proportion to how badly the training worlds are tracking
        # it right now. Commands drawn evenly leave every run with one direction behind,
        # whichever it happened to learn last, still improving when the run ends.
        self.focus_share = float(c.get("focus_share", 0.0))
        self.directions = [(axis, sign) for axis in range(3) for sign in (1, -1)
                           if (hi3[axis] if sign > 0 else -lo3[axis]) > 0]
        nd = max(1, len(self.directions))
        self.dir_axis = X.index([a for a, _ in self.directions] or [0])
        self.dir_value = X.asarray([s * (hi3[a] if s > 0 else -lo3[a]) for a, s in self.directions] or [0.0])
        self.focus_error = X.ones(nd)                       # running tracking error per direction
        self.focus_dir = X.ints(n_worlds, -1)               # the direction each world is practising, or -1
        self.cmd_age = X.zeros(n_worlds)

        n, F = robot.n, len(robot.feet)
        # An optional clock: sine and cosine of a phase ticking at a fixed rate. A policy
        # with no sense of time has to invent a rhythm out of its own joint readings,
        # and on a small budget it finds a cheaper trick instead: lean, and let the
        # exploration noise shake it along. The clock hands it the rhythm.
        self.clock_hz = float(self.p.get("clock_hz", 0.0))
        self.phase = X.zeros(n_worlds)

        # A reference motion to follow (getup): per step the joints, base height and base-frame gravity.
        self.ref_cfg = task.get("reference")
        self.ref_qpos = None
        self.ref_duration = 0.0
        if self.ref_cfg:
            from .starts import load_reference
            ref = load_reference(robot, self.ref_cfg["name"])
            self.ref_qpos = X.asarray(ref)
            self.ref_duration = (len(ref) - 1) * robot.dt
            q = ref[:, robot.base_qpos + 3:robot.base_qpos + 7]
            self.ref = dict(joints=X.asarray(ref[:, robot.qpos_adr]), height=X.asarray(ref[:, robot.base_qpos + 2]),
                            gravity=X.asarray(gravity_in_frame(_NP, q)),
                            xy=X.asarray(ref[:, robot.base_qpos:robot.base_qpos + 2]),
                            yaw=X.asarray(_yaw(_NP, q)))
        self.ref_t = X.zeros(n_worlds)

        # Goal poses (posture): the goal input says which; it switches every few seconds.
        g = task.get("goals")
        self.goal_names = list(g["poses"]) if g else []
        self.goal = X.ints(n_worlds, 0)
        self.goal_timer = X.full(n_worlds, np.inf)
        self.fixed_goal: int | None = None
        if g:
            qs = [robot.settled_qpos if p == "home" else robot.poses[p] for p in self.goal_names]
            missing = [p for p in self.goal_names if p != "home" and p not in robot.poses]
            if missing:
                raise ValueError(f"task {task['name']!r}: goal poses {missing} are not poses of {robot.name}")
            qs = np.array([np.asarray(q, float) for q in qs])
            self.goals = dict(joints=X.asarray(qs[:, robot.qpos_adr]), height=X.asarray(qs[:, robot.base_qpos + 2]),
                              gravity=X.asarray(gravity_in_frame(_NP, qs[:, robot.base_qpos + 3:robot.base_qpos + 7])))
            self.goal_switch_s = g.get("switch_s", [3.0, 6.0])

        self.style_ref = X.tile(self.home_np, n_worlds)
        self.obs_layout = observation_layout(robot, task)
        self.obs_dim, self.act_dim = sum(k for _, k in self.obs_layout), n
        self.max_steps = int(task.get("episode_s", 20.0) / robot.dt)
        self.command = X.zeros((n_worlds, 3))
        self.action = X.zeros((n_worlds, n))
        self.prev_action = X.zeros((n_worlds, n))
        self.steps = X.ints(n_worlds, 0)
        self.cmd_timer = X.zeros(n_worlds)
        self.push_timer = X.full(n_worlds, np.inf)
        self.tumble_timer = X.full(n_worlds, np.inf)      # [disturb] tumble_every_s: knocked over now and then
        self.airborne = X.zeros((n_worlds, F))             # seconds each foot has been off the ground
        self.first_contact = X.bools((n_worlds, F))
        self.landed_after = X.zeros((n_worlds, F))
        # Body velocity averaged over about a stride: a walking body surges and sways
        # within each step, and tracking is judged on where it is going, not on that.
        self.vel_avg = X.zeros((n_worlds, 3))
        self.turn_avg = X.zeros(n_worlds)
        self.vel_blend = robot.dt / 0.3
        self.terminated = X.bools(n_worlds)
        self.stand_heat = X.asarray(robot.stand_torque ** 2)
        self.heat = X.tile(robot.stand_torque ** 2, n_worlds)  # running mean square torque per servo (N m)^2
        self.term_sums = {k: X.scalar() for k in self.weights}
        self.term_count = 0
        self.ep_return = X.zeros(n_worlds)
        # completed episodes since the last pop_stats: count, summed return, summed length (steps), falls
        self.ep_stats = X.zeros(4)
        self.stream = None                                    # robogym.stream.Stream: Robot Studio's live view

        self.zero_ground = X.zeros(n_worlds)
        from .starts import StartStates
        self.starts = StartStates(self)
        self._read()

    def attach_stream(self, run_dir, n_worlds: int = 64) -> None:
        """Publish the first `n_worlds` worlds' poses for Robot Studio's live training view (robogym/stream.py)."""
        from .stream import Stream

        self.stream = Stream(run_dir, min(n_worlds, self.B), self.base_robot.model.nq, dt=self.robot.dt)  # its qpos

    # ---- stages and a held item

    def _init_stages(self, robot: Robot, task: dict, st: dict) -> None:
        """[stages] names the operator's commands in order; [stages.keys] gives each a list of {at = s after the
        command, pose = a [poses] name, "home", or "here" (where the reference was at the command)}, which the joints'
        reference passes through (smoothly, from where it
        was when the command came); [poses.<name>] holds joint angles laid over the task's [home]. `track` names the
        joints the `style` term holds to the reference. Training gives the commands itself on a schedule (and the
        person's part: placing the item place_s after the offer, once the jaws are open; the grip command grip_s after
        that; letting go release_s after it, walking commands from walk_s after the last command); an evaluation or
        Robot Studio gives them (set_stage) and the person does the rest on the schedule's middle values."""
        X, n = self.xp, robot.n
        names = list(st["names"])
        poses = {"home": self.home_np}
        for name, table in task.get("poses", {}).items():
            q = self.home_np.copy()
            for pattern, angle in table.items():
                hit = [k for k, j in enumerate(robot.joints) if fnmatch.fnmatch(j, pattern)]
                if not hit:
                    raise ValueError(f"task {task['name']!r}: [poses.{name}] {pattern!r} matches no joint of {robot.name}")
                q[hit] = float(angle)
            poses[name] = np.clip(q, robot.limits[:, 0], robot.limits[:, 1])
        self.stage_keys, self.stage_first_key = [], []
        for name in names:
            row, last = [], 0.0
            for k in st.get("keys", {}).get(name, []):
                if k["pose"] not in poses and k["pose"] != "here":
                    raise ValueError(f"task {task['name']!r}: stage {name!r} goes to pose {k['pose']!r}, not in [poses]")
                if float(k["at"]) <= last:
                    raise ValueError(f"task {task['name']!r}: stage {name!r}'s keys must come one after another")
                last = float(k["at"])
                # "here": where the reference was when the command came (a reach's end, say), held
                row.append((last, None if k["pose"] == "here" else X.asarray(poses[k["pose"]])))
            self.stage_keys.append(row)
            self.stage_first_key.append(row[0][0] if row else 0.0)
        self.stages, self.stage_poses = names, poses
        # stages played by the reference alone, the policy's actions set to zero (grasp-seek's take: the reach and the
        # reflex; a trained policy did worse there than none, gym/docs/grasp.md)
        self.scripted_stages = [names.index(n) if isinstance(n, str) else int(n) for n in st.get("scripted", [])]
        track = [any(fnmatch.fnmatch(j, pat) for pat in st.get("track", [])) for j in robot.joints]
        if st.get("track") and not any(track):
            raise ValueError(f"task {task['name']!r}: [stages] track matches no joint of {robot.name}")
        self.style_mask, self.style_count = X.asarray(np.array(track, bool)), int(sum(track))
        self.stage_sched = {"place_s": [1.4, 2.6], "grip_s": [0.4, 2.0], "release_s": [0.5, 1.0], "walk_s": 2.6,
                            "max_wait_s": 3.0, **{k: v for k, v in st.items() if k not in ("names", "keys", "track")}}
        self.stage_manual = self.evaluate                 # evaluations and Robot Studio give the commands themselves
        B = self.B
        self.stage, self.stage_t = X.ints(B, 0), X.zeros(B)
        self.stage_from = X.tile(self.home_np, B)
        self.style_ref = X.tile(self.home_np, B)
        if self.item is None:
            return
        r = robot.extras
        self.item_qadr, self.item_dadr, self.item_eq, self.item_mocap = (r["item_qadr"], r["item_dadr"], r["item_eq"],
                                                                          r["item_mocap"])
        icfg = task["item"]
        self.finger_index = robot.joints.index(icfg["finger_joint"])
        self.item_hand = {"margin": 0.0015, "along": 0.008, "depth": [-0.006, 0.003], "yaw_deg": 20.0,
                          "blade_toward": [0.0, 0.0, 1.0], **icfg.get("hand", {})}
        for k, v in (("grip_force", 0.3), ("grip_after_s", 0.3), ("hold_sigma", 0.02), ("drop_distance", 0.05),
                     ("open_rad", 0.5)):
            self.p.setdefault(k, v)
        from .scene import PARK

        self.item_park = X.asarray(np.array([*PARK, 1.0, 0.0, 0.0, 0.0]))
        self.item_jaw_axis = X.asarray(self.item.jaw_axis)
        self.item_placed, self.item_released = X.bools(B), X.bools(B)
        self.item_dropped, self.item_dropped_now = X.bools(B), X.bools(B)
        self.item_placed_at, self.place_at = X.zeros(B), X.zeros(B)
        self.grip_after, self.release_at = X.zeros(B), X.zeros(B)
        # how the person hands it over: "between_jaws" (into the open claw, then told to grip) or "in_front" (held
        # still ahead of the crab, which takes it itself: the hand lets go once the claw has gripped it grip_hold_s)
        self.item_mode = self.item_hand.get("mode", "between_jaws")
        if self.item_mode not in ("between_jaws", "in_front"):
            raise ValueError(f"task {task['name']!r}: [item.hand] mode {self.item_mode!r}: between_jaws or in_front")
        self.item_spot = None       # "in_front": (x, y, z, yaw rad) for every world instead of [item.hand] front's
        self.grip_timer = X.zeros(B)
        self.after_grip = st.get("after_grip")          # {stage, s}: the stage the crab goes on to once it has it
        self.p.setdefault("reach_sigma", 0.03)
        self.camera = task.get("camera")
        if self.camera:
            self._init_camera(self.camera)
        # a grasp reflex ([stages.reflex]; with a camera): while taking it, the finger's reference shuts once the
        # camera puts the item within close_within (m) of the claw's grip point (the claw's place from the joints, as on
        # the robot), over close_s; it opens again if no grip has come retry_s later
        self.reach_cfg = st.get("reach")
        if self.reach_cfg:
            if not self.camera:
                raise ValueError(f"task {task['name']!r}: [stages.reach] goes where the [camera] sees the item")
            self._init_reach(robot, task, self.reach_cfg)
        self.reflex = st.get("reflex")
        if self.reflex:
            if not self.camera:
                raise ValueError(f"task {task['name']!r}: [stages.reflex] closes on what the [camera] sees")
            self.reflex_t = X.full(B, -1.0)           # seconds since it shut (-1: open)
            self.finger_mask = X.asarray(np.arange(robot.n) == self.finger_index)

    def _draw(self, lo_hi) -> "np.ndarray":
        """One value per world from a [lo, hi] range: uniform in training, its middle in an evaluation."""
        lo, hi = (float(v) for v in lo_hi)
        return self.xp.full(self.B, 0.5 * (lo + hi)) if self.evaluate else self.xp.uniform(lo, hi, self.B)

    def _stage_start(self, mask) -> None:
        X = self.xp
        X.put(self.stage, mask, 0)
        X.put(self.stage_t, mask, 0.0)
        X.put(self.stage_from, mask, X.asarray(self.home_np))
        X.put(self.style_ref, mask, X.asarray(self.home_np))
        if self.item is not None:
            self._item_start(mask)

    def _item_start(self, mask) -> None:
        """The item back in the person's hand, parked, and the hand-over's draws, timers and sightings afresh."""
        X = self.xp
        for flag in (self.item_placed, self.item_released, self.item_dropped, self.item_dropped_now):
            X.put(flag, mask, False)
        sc = self.stage_sched
        X.put(self.place_at, mask, self._draw(sc["place_s"]))
        X.put(self.grip_after, mask, self._draw(sc["grip_s"]))
        X.put(self.release_at, mask, self._draw(sc["release_s"]))
        X.put(self.grip_timer, mask, 0.0)
        if self.reflex:
            X.put(self.reflex_t, mask, -1.0)
        if self.reach_cfg:
            X.put(self.reach_n, mask, 0.0)
            X.put(self.reach_t, mask, -1.0)
            X.put(self.reach_est, mask, 0.0)
        if self.camera:
            X.put(self.cam_pos, mask, 0.0)
            X.put(self.cam_age, mask, 1.0)
            for k in range(self.cam_hist.shape[0]):
                X.put(self.cam_hist[k], mask, 0.0)
        park = X.tile(self.item_park, self.B)
        self.sim.set_free_body(mask, self.item_qadr, self.item_dadr, park)
        self.sim.set_mocap(mask, self.item_mocap, park[:, :3], park[:, 3:])
        self.sim.set_equality(mask, self.item_eq, X.bools(self.B, True))

    def set_stage(self, stage: int, mask=None) -> None:
        """Give the operator's command `stage` (an index into [stages] names) in the chosen worlds (all: None): the
        reference sets off from where it is now through that stage's keys."""
        X = self.xp
        mask = X.bools(self.B, True) if mask is None else mask
        X.put(self.stage_from, mask, self.style_ref)
        X.put(self.stage, mask, int(stage))
        X.put(self.stage_t, mask, 0.0)

    def _stage_reference(self):
        """Every world's joint reference (B, n): its stage's keys, each reached by a smoothstep from the one before
        (the first from where the reference was at the command)."""
        X, ref = self.xp, None
        for k, keys in enumerate(self.stage_keys):
            r, prev_t, prev = self.stage_from, 0.0, self.stage_from
            for at, pose in keys:
                pose = self.stage_from if pose is None else pose
                u = X.clip((self.stage_t - prev_t) / max(at - prev_t, 1e-6), 0.0, 1.0)
                u = (u * u * (3.0 - 2.0 * u))[:, None]
                r = X.where((self.stage_t >= prev_t)[:, None], prev + u * (pose - prev), r)
                prev_t, prev = at, pose
            ref = r if ref is None else X.where((self.stage == k)[:, None], r, ref)
        return ref

    def walking(self):
        """Worlds whose walking commands count: in the last stage, walk_s after it began."""
        return (self.stage == len(self.stages) - 1) & (self.stage_t >= float(self.stage_sched["walk_s"]))

    def _gate_commands(self) -> None:
        if self.stages is not None:
            self.command = self.xp.where(self.walking()[:, None], self.command, 0.0)
        if self.spot_cfg is not None:
            self._spot_command()

    # ---- [target]: a spot on the floor that leads the robot
    def _spot_from_base(self):
        """The spot from the base in the heading's frame (ahead, left; m), its distance and its bearing (rad, + left)."""
        X = self.xp
        d = self.spot_xy - self.sim.base_pos[:, :2]
        yaw = _yaw(X, self.sim.base_quat)
        cy, sy = X.cos(yaw), X.sin(yaw)
        ahead, left = cy * d[:, 0] + sy * d[:, 1], -sy * d[:, 0] + cy * d[:, 1]
        return ahead, left, X.sqrt(ahead * ahead + left * left), X.arctan2(left, ahead), yaw

    def _spot_place(self, mask) -> None:
        """A new spot for the worlds in `mask`: `start` standing heights ahead of the base, within `cone_deg` of dead
        ahead, setting off on a course within `cone_deg` of the robot's heading."""
        X, c = self.xp, self.spot_cfg
        lo, hi = c.get("start", [1.5, 4.0])
        cone = np.radians(float(c.get("cone_deg", 30.0)))
        yaw = _yaw(X, self.sim.base_quat)
        r = X.uniform(lo * self.h, hi * self.h, self.B)
        a = yaw + X.uniform(-cone, cone, self.B)
        X.put(self.spot_xy, mask, self.sim.base_pos[:, :2] + X.stack([r * X.cos(a), r * X.sin(a)], 1))
        X.put(self.spot_course, mask, yaw + X.uniform(-cone, cone, self.B))
        X.put(self.spot_timer, mask, 0.0)
        self._spot_pace(mask)

    def _spot_pace(self, mask) -> None:
        """A new pace for the worlds in `mask`: a speed in `speed` (heights/s; standing for `pause_share` of the
        draws), a turn rate within `wander` (rad/s), kept for `resample_s`."""
        X, c = self.xp, self.spot_cfg
        lo, hi = c.get("speed", [0.4, 1.4])
        v = X.uniform(lo * self.h, hi * self.h, self.B)
        v = X.where(X.random(self.B) < float(c.get("pause_share", 0.15)), 0.0 * v, v)
        w = float(c.get("wander", 0.5))
        X.put(self.spot_speed, mask, v)
        X.put(self.spot_turn, mask, X.uniform(-w, w, self.B))
        lo, hi = c.get("resample_s", [2.0, 4.0])
        X.put(self.spot_timer, mask, X.uniform(lo, hi, self.B))

    def _spot_move(self, dt: float) -> None:
        """The spot travels along its course at its pace, as whoever holds the laser would lead the robot: it waits
        while the robot is more than `far` heights behind, and once it is more than `cone_deg` off the robot's
        heading it goes straight away from the robot until the robot has turned to it."""
        X, c = self.xp, self.spot_cfg
        self.spot_timer = self.spot_timer - dt
        self._spot_pace(self.spot_timer <= 0)
        _, _, r, bearing, yaw = self._spot_from_base()
        self.spot_course = self.spot_course + self.spot_turn * dt
        wide = X.abs(bearing) > np.radians(float(c.get("cone_deg", 30.0)))
        self.spot_course = X.where(wide, yaw + bearing, self.spot_course)
        v = X.where(r > float(c.get("far", 5.0)) * self.h, 0.0 * self.spot_speed, self.spot_speed)
        self.spot_xy = self.spot_xy + (v * dt)[:, None] * X.stack([X.cos(self.spot_course), X.sin(self.spot_course)], 1)

    def set_target(self, xy) -> None:
        """Put the spot at world xy (m; one place, or one per world) and keep it there until the next call: an
        evaluation and the live drive move the spot themselves."""
        self.spot_xy[:] = self.xp.asarray(np.array(np.broadcast_to(np.asarray(xy, float), (self.B, 2))))
        self.spot_speed[:] = 0.0
        self.spot_turn[:] = 0.0
        self.spot_timer[:] = 1e9
        self._spot_command()

    def _spot_command(self) -> None:
        """Where the spot is from the base, in the heading's frame (x ahead, y left; m), as the face camera has it:
        zero when it is more than half `fov_deg` off dead ahead (out of view). And the walking command that follows
        it: forward only, `gain` heights/s per height beyond `keep` heights (the distance it follows at) up to the
        task's forward range, less by the cosine of the bearing; turning to face it at `turn_gain` rad/s per rad up
        to the turn range; standing within `keep` heights, and when the spot is out of view. The reward terms track
        this command; the policy is shown the spot, not the command."""
        X, c, h = self.xp, self.spot_cfg, self.h
        ahead, left, r, bearing, _ = self._spot_from_base()
        seen = X.abs(bearing) <= np.radians(0.5 * float(c.get("fov_deg", 102.0)))
        self.spot_seen = X.where(seen[:, None], X.stack([ahead, left], 1), 0.0)
        v = float(c.get("gain", 1.5)) * (r - float(c.get("keep", 1.0)) * h) * X.clip(X.cos(bearing), 0.0, 1.0)
        cmd = X.stack([v, 0.0 * v, float(c.get("turn_gain", 2.0)) * bearing], 1)
        cmd = X.clip(cmd, self.cmd_lo, self.cmd_hi)
        self.command = X.where((seen & (r > float(c.get("keep", 1.0)) * h))[:, None], cmd, 0.0)

    def _rotate(self, q, v):
        """R(q) v for unit quaternions q (B, 4) and vectors v (B, 3)."""
        return to_frame(self.xp, q * self.xp.asarray(np.array([1.0, -1.0, -1.0, -1.0])), v)

    def _place_item(self, mask) -> None:
        """The person puts the item between the open jaws and holds it there: its thickness across the jaws (from the
        fixed jaw's face toward the finger's), somewhere between them with `margin` to spare, its length along the
        claw's axis (the finger's hinge) turned up to yaw_deg about the closing direction, up to `along` m off the
        grip point along it and depth m along the jaws; its blade end toward blade_toward (the robot's frame)."""
        from .sim import quat_mul

        X, c, B = self.xp, self.item_hand, self.B
        a, b, q = self.fixed_face, self.finger_face, self.grip_quat
        gap = X.norm(b - a, 1)
        nh = (b - a) / X.maximum(gap, 1e-6)[:, None]
        half = 0.5 * self.item.thickness + float(c["margin"])
        u = half + X.maximum(gap - 2 * half, 0.0) * (X.full(B, 0.5) if self.evaluate else X.random(B))
        ex = X.asarray(np.tile([1.0, 0.0, 0.0], (B, 1)))
        sym = lambda w: X.zeros(B) if self.evaluate else X.uniform(-w, w, B)          # noqa: E731
        depth = X.full(B, 0.5 * sum(c["depth"])) if self.evaluate else X.uniform(c["depth"][0], c["depth"][1], B)
        centre = a + nh * u[:, None] + self._rotate(q, ex) * sym(float(c["along"]))[:, None] + \
            self._rotate(q, X.tile(self.item_jaw_axis, B)) * depth[:, None]
        n_palm = to_frame(X, q, nh)
        alpha = X.arctan2(-n_palm[:, 1], n_palm[:, 2])          # the palm's z turned onto the closing direction
        psi = sym(np.radians(float(c["yaw_deg"])))
        qx = X.stack([X.cos(alpha / 2), X.sin(alpha / 2), X.zeros(B), X.zeros(B)], 1)
        qz = X.stack([X.cos(psi / 2), X.zeros(B), X.zeros(B), X.sin(psi / 2)], 1)
        q1 = quat_mul(X, quat_mul(X, q, qx), qz)
        toward = self._rotate(self.sim.base_quat, X.tile(X.asarray(np.asarray(c["blade_toward"], float)), B))
        flip = (self._rotate(q1, ex) * toward).sum(1) < 0
        half_turn = X.tile(X.asarray(np.array([0.0, 0.0, 0.0, 1.0])), B)
        quat = X.where(flip[:, None], quat_mul(X, q1, half_turn), q1)
        pose = X.concatenate([centre, quat], 1)
        self.sim.set_free_body(mask, self.item_qadr, self.item_dadr, pose)
        self.sim.set_mocap(mask, self.item_mocap, centre, quat)
        self.sim.set_equality(mask, self.item_eq, X.bools(B, True))
        X.put(self.item_placed, mask, True)
        X.put(self.item_placed_at, mask, self.stage_t)

    def _place_in_front(self, mask) -> None:
        """The person holds the item still ahead of the crab ([item.hand] front: x, y in the robot's frame at the
        start, z above the floor, m; yaw_deg), level, its length across the robot (the blade to its right, outward)
        and its thickness up and down: as the offer pose's claw, closing up and down, takes it. With item_spot set
        (Robot Studio's item panel), there in every world."""
        X, c, B = self.xp, self.item_hand, self.B
        f = c["front"]
        if self.item_spot is not None:
            x, y, z, psi = (X.full(B, float(v)) for v in self.item_spot)
        elif self.evaluate:                   # an evaluation: world w at the w-th of the box's centre and 8 corners
            pts = np.array([[0.5, 0.5, 0.5]] + [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
            pts = pts[np.arange(B) % len(pts)]
            lo, hi = (np.array([f[a][e] for a in ("x", "y", "z")], float) for e in (0, 1))
            xyz = X.asarray(lo + pts * (hi - lo))
            x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        else:
            x, y, z = X.uniform(*f["x"], B), X.uniform(*f["y"], B), X.uniform(*f["z"], B)
        yaw = _yaw(X, self.sim.base_quat)
        b = self.sim.base_pos
        centre = X.stack([b[:, 0] + x * X.cos(yaw) - y * X.sin(yaw), b[:, 1] + x * X.sin(yaw) + y * X.cos(yaw), z], 1)
        if self.item_spot is None:
            psi = X.zeros(B) if self.evaluate else X.uniform(-1.0, 1.0, B) * np.radians(float(f.get("yaw_deg", 20.0)))
        th = yaw - np.pi / 2 + psi                                     # the item's x (the blade) to the robot's right
        quat = X.stack([X.cos(th / 2), X.zeros(B), X.zeros(B), X.sin(th / 2)], 1)
        pose = X.concatenate([centre, quat], 1)
        self.sim.set_free_body(mask, self.item_qadr, self.item_dadr, pose)
        self.sim.set_mocap(mask, self.item_mocap, centre, quat)
        self.sim.set_equality(mask, self.item_eq, X.bools(B, True))
        X.put(self.item_placed, mask, True)
        X.put(self.item_placed_at, mask, self.stage_t)

    def _init_reach(self, robot: Robot, task: dict, c: dict) -> None:
        """[stages.reach]: in its stage, once the camera has seen the item `sightings` times, the reference of the
        arm's `joints` goes where the reach table (robogym/reach.py, solved from the `from_pose` pose over `grid`, the
        base's frame) puts the claw's grip point on the camera's estimate of the item (each sighting moving it `filter`
        of the way): first `approach` (m, base frame) short of it for approach_s + hold_s, then onto it over in_s, no
        joint faster than `speed` (rad/s)."""
        from .reach import ReachTable, make_reach_table
        from .starts import pose_bank

        X, B = self.xp, self.B
        self.reach_cfg = {"stage": 0, "approach": [-0.03, 0.0, 0.0], "approach_s": 0.6, "hold_s": 0.2, "in_s": 0.6,
                          "speed": 1.5, "filter": 0.3, "sightings": 2, "turn_weight": 0.02, **c}
        g = c["grid"]
        joints = list(c["joints"])
        ref = self.stage_poses[c.get("from_pose", "home")]
        lo, hi = action_bounds(robot, task) or (robot.limits[:, 0], robot.limits[:, 1])   # (the task's own bounds)
        table = pose_bank(robot, "reach", make_reach_table, joints=joints, site=f"{PREFIX}item_grip",
                          ref=[round(float(v), 6) for v in ref], axis=self.item.jaw_axis.tolist(),
                          lo=list(g["lo"]), hi=list(g["hi"]), shape=list(g["shape"]),
                          turn_weight=float(self.reach_cfg["turn_weight"]),
                          bounds_lo=[float(v) for v in lo], bounds_hi=[float(v) for v in hi])
        self.reach_error_m = table[:, -1]                    # what each grid point is left short (m)
        self.reach_table = ReachTable(X, table[:, :-1], g["lo"], g["hi"], g["shape"])
        self.reach_idx = X.index([robot.joints.index(j) for j in joints])
        self.reach_est, self.reach_q = X.zeros((B, 3)), X.zeros((B, len(joints)))
        self.reach_n, self.reach_t = X.zeros(B), X.full(B, -1.0)
        self.reach_approach = X.asarray(np.asarray(self.reach_cfg["approach"], float))

    def _reach_step(self) -> None:
        X, c, dt = self.xp, self.reach_cfg, self.robot.dt
        new = self.cam_new
        first = new & (self.reach_n == 0)
        est = X.where(first[:, None], self.cam_pos,
                      self.reach_est + float(c["filter"]) * (self.cam_pos - self.reach_est))
        self.reach_est = X.where(new[:, None], est, self.reach_est)
        self.reach_n = self.reach_n + X.float_(new)
        taking = (self.stage == int(c["stage"])) & self.item_placed & (self.reach_n >= float(c["sightings"]))
        start = taking & (self.reach_t < 0)
        self.reach_t = X.where(start, 0.0, X.where(self.reach_t >= 0, self.reach_t + dt, self.reach_t))
        self.reach_t = X.where(taking, self.reach_t, -1.0)
        w = 1.0 - X.clip((self.reach_t - float(c["approach_s"]) - float(c["hold_s"])) / float(c["in_s"]), 0.0, 1.0)
        want = self.reach_table(self.reach_est + self.reach_approach * w[:, None])
        cur = self.style_ref[:, self.reach_idx]
        self.reach_q = X.where(start[:, None], cur, self.reach_q)
        v = float(c["speed"]) * dt
        self.reach_q = self.reach_q + X.clip(want - self.reach_q, -v, v)
        ref = X.copy(self.style_ref)
        ref[:, self.reach_idx] = X.where(taking[:, None], self.reach_q, cur)
        self.style_ref = ref

    def _init_camera(self, cam: dict) -> None:
        """[camera]: what a camera on the base reports of the item: its position in the base's frame, as measured
        rate_hz times a second, latency_s late, with noise (noise_m, plus noise_share of the distance along the line
        of sight: a monocular depth), lost with probability `dropout`, and only inside the field of view (fov_deg,
        horizontal and vertical, about an axis pitch_deg up from the base's x, from `pos`). Occlusion is not
        modelled. The observation: the last measurement (in standing heights), its age (over 0.5 s, capped at 1) and
        whether it is under 0.35 s old."""
        X, B = self.xp, self.B
        self.cam_cfg = {"pos": [0.076, 0.0, 0.012], "pitch_deg": 20.0, "fov_deg": [102.0, 67.0], "rate_hz": 10.0,
                        "latency_s": 0.1, "noise_m": 0.004, "noise_share": 0.03, "dropout": 0.1, **cam}
        k = max(0, int(round(float(self.cam_cfg["latency_s"]) / self.robot.dt)))
        self.cam_hist = X.zeros((k + 1, B, 3))        # the item in the base's frame, now and the steps before
        self.cam_pos, self.cam_age, self.cam_timer = X.zeros((B, 3)), X.ones(B), X.zeros(B)
        self.cam_new = X.bools(B)
        self.cam_origin = X.asarray(np.asarray(self.cam_cfg["pos"], float))
        pitch = np.radians(float(self.cam_cfg["pitch_deg"]))
        self.cam_axis = X.asarray(np.array([[np.cos(pitch), 0.0, np.sin(pitch)], [0.0, 1.0, 0.0],
                                            [-np.sin(pitch), 0.0, np.cos(pitch)]]))   # rows: forward, left, up
        self.cam_half = np.radians(np.asarray(self.cam_cfg["fov_deg"], float)) / 2

    def _camera_step(self) -> None:
        X, c, dt = self.xp, self.cam_cfg, self.robot.dt
        rel = to_frame(X, self.sim.base_quat, self.item_pos - self.sim.base_pos)
        self.cam_hist = X.concatenate([self.cam_hist[1:], rel[None]], 0)
        self.cam_timer = self.cam_timer + dt
        due = self.cam_timer >= 1.0 / float(c["rate_hz"]) - 1e-6
        self.cam_timer = X.where(due, 0.0, self.cam_timer)
        seen = self.cam_hist[0]                                     # latency_s ago
        v = seen - self.cam_origin
        f, l, u = (v * self.cam_axis[0]).sum(1), (v * self.cam_axis[1]).sum(1), (v * self.cam_axis[2]).sum(1)
        inside = (f > 0.02) & (X.abs(X.arctan2(l, f)) < self.cam_half[0]) & (X.abs(X.arctan2(u, f)) < self.cam_half[1])
        dist = X.norm(v, 1)
        sight = v / X.maximum(dist, 1e-6)[:, None]
        noise = X.normal((self.B, 3)) * float(c["noise_m"]) + \
            sight * (X.normal((self.B, 1)) * float(c["noise_share"]) * dist[:, None])
        got = due & inside & self.item_placed & (X.random(self.B) >= float(c["dropout"]))
        self.cam_new = got
        self.cam_pos = X.where(got[:, None], seen + noise, self.cam_pos)
        self.cam_age = X.where(got, float(c["latency_s"]), self.cam_age + dt)

    def _stage_step(self) -> None:
        """Before a step: the person's part (placing the item, letting it go), training's own commands, the reference
        and the walking commands' gate."""
        X, sc = self.xp, self.stage_sched
        if self.item is not None:
            s0 = self.stage == 0
            want = s0 & ~self.item_placed & (self.stage_t >= self.place_at)
            self.grip_timer = X.where(_gripping(self), self.grip_timer + self.robot.dt, 0.0)
            if self.item_mode == "in_front":            # held ahead of the crab from the start; it takes it itself
                if X.any_host(want):
                    self._place_in_front(want)
                let_go = self.item_placed & ~self.item_released & \
                    (self.grip_timer >= float(self.item_hand.get("grip_hold_s", 0.3)))
                if self.after_grip:                      # (on the robot: the finger stalled on it, loaded, this long)
                    got = (self.stage == int(self.after_grip.get("from", 0))) & \
                        (self.grip_timer >= float(self.after_grip["s"]))
                    self.set_stage(int(self.after_grip["stage"]), got)
            else:
                ok = X.norm(self.finger_face - self.fixed_face, 1) >= \
                    self.item.thickness + 2 * float(self.item_hand["margin"])
                if X.any_host(want & ok):
                    self._place_item(want & ok)
                if not self.stage_manual:
                    gave_up = want & ~ok & (self.stage_t >= self.place_at + float(sc["max_wait_s"]))
                    grip = (s0 & self.item_placed & (self.stage_t >= self.item_placed_at + self.grip_after)) | gave_up
                    self.set_stage(1, grip)
                let_go = (self.stage == 1) & self.item_placed & ~self.item_released & (self.stage_t >= self.release_at)
            self.sim.set_equality(let_go, self.item_eq, X.bools(self.B, False))
            self.item_released = self.item_released | let_go
        self.style_ref = self._stage_reference()
        if self.item is not None and self.reach_cfg:
            self._reach_step()
        if self.item is not None and self.reflex:
            self._reflex_step()
        self._gate_commands()

    def _reflex_step(self) -> None:
        X, c, dt = self.xp, self.reflex, self.robot.dt
        grip_b = to_frame(X, self.sim.base_quat, self.grip_pos - self.sim.base_pos)
        seen = self.reach_est if self.reach_cfg else self.cam_pos        # (the reach's smoothed estimate, if any)
        near = X.norm(seen - grip_b, 1) < float(c.get("close_within", 0.015))
        taking = (self.stage == int(c.get("stage", 0))) & self.item_placed & (self.cam_age < 0.35)
        start = taking & near & (self.reflex_t < 0)
        self.reflex_t = X.where(start, 0.0, X.where(self.reflex_t >= 0, self.reflex_t + dt, self.reflex_t))
        retry = (self.reflex_t > float(c.get("retry_s", 1.0))) & (self.grip_timer <= 0)
        self.reflex_t = X.where(retry | (self.stage != int(c.get("stage", 0))), -1.0, self.reflex_t)
        u = X.clip(self.reflex_t / float(c.get("close_s", 0.25)), 0.0, 1.0) * X.float_(self.reflex_t >= 0)
        u = u * u * (3.0 - 2.0 * u)
        shut = self.style_ref * (1.0 - u[:, None] * self.finger_mask)          # the finger's shut angle is 0
        self.style_ref = shut

    # ---- commands and resets

    def _sample_commands(self, mask) -> None:
        if self.evaluate or self.spot_cfg is not None or not self.xp.any_host(mask):
            return
        X, B = self.xp, self.B
        cmd = X.uniform(self.cmd_lo, self.cmd_hi, (B, 3))
        standing = X.random(B) < self.standing_share
        cmd = X.where(standing[:, None], 0.0, cmd)
        # Tiny commands are indistinguishable from "stand": snap them to zero.
        tiny = X.amax(X.abs(cmd / self.cmd_scale), 1) < 0.1
        cmd = X.where(tiny[:, None], 0.0, cmd)
        focus = X.ints(B, -1)
        if self.focus_share and self.directions:
            pick = ~standing & (X.random(B) < self.focus_share)
            which = X.categorical(0.1 + self.focus_error, B)
            aimed = X.one_hot(self.dir_axis[which], 3) * (self.dir_value[which] * X.uniform(0.4, 1.0, B))[:, None]
            cmd = X.where(pick[:, None], aimed, cmd)
            focus = X.where(pick, which, -1)
        X.put(self.focus_dir, mask, focus)
        X.put(self.cmd_age, mask, 0.0)
        X.put(self.command, mask, cmd)
        X.put(self.cmd_timer, mask, X.uniform(self.resample_s[0], self.resample_s[1], B))

    def _track_focus(self) -> None:
        """Update each direction's tracking error from the worlds practising it."""
        X = self.xp
        live = (self.focus_dir >= 0) & (self.cmd_age > 1.0)        # give it a second to get going
        got = X.concatenate([self.vel_avg[:, :2], self.turn_avg[:, None]], 1)
        # a world whose simulation went non-finite this step (it ends and restarts) must not count: one NaN here made
        # every later command draw fail (a CUDA assertion in multinomial, crab-hang2-grasp-seek-reach-tracked-s0)
        live = live & X.isfinite(got).all(1)
        got = X.nan_to_num(got)
        for k, (axis, _) in enumerate(self.directions):
            w = X.float_(live & (self.focus_dir == k))
            count = w.sum()
            want = X.where(w > 0, self.command[:, axis], 1.0)
            error = X.clip(X.abs(1.0 - got[:, axis] / want), 0.0, 1.0)
            mean = (error * w).sum() / X.maximum(count, 1.0)
            self.focus_error[k] = self.focus_error[k] + X.where(count > 0, 0.002 * (mean - self.focus_error[k]), 0.0)

    DIRECTION_NAMES = {(0, 1): "forward", (0, -1): "backward", (1, 1): "left", (1, -1): "right",
                       (2, 1): "turn left", (2, -1): "turn right"}

    def set_commands(self, command) -> None:
        """Fix the command, in the task's own units (heights per second, rad/s). For evaluation."""
        X = self.xp
        self.command[:] = X.asarray(np.asarray(command, float) * np.array([self.h, self.h, 1.0]))

    def set_move(self, move) -> None:
        """Hold the move input at `move` (an index into [[style.move]], one per world, or None to let it switch)."""
        if move is None:
            self.fixed_move = None
            return
        self.fixed_move = self.xp.asarray(np.array(np.broadcast_to(np.asarray(move, np.int64), (self.B,))))
        self.move[:] = self.fixed_move

    def set_goal(self, goal) -> None:
        """Hold the goal input at `goal` (an index into [goals] poses, or None to let it switch again)."""
        self.fixed_goal = None if goal is None else int(goal)
        if goal is not None:
            self.goal[:] = int(goal)

    def _reset(self, mask) -> None:
        X = self.xp
        if not X.any_host(mask):
            return
        qpos, qvel, _, ref_t = self.starts.sample(mask)
        if self.terrain is not None and not self.starts.in_place:   # (in place: where the reference is, on the terrain)
            qpos = self._on_terrain(qpos)
        if self.object is not None:
            qpos = self._place_object(qpos)
        self._start(mask, qpos, qvel, ref_t)

    def _on_terrain(self, qpos):
        """Move each world's start to a random point of a terrain band (by share, away from the band's sides and the
        field's ends), set down on the highest ground under its footprint."""
        X, T, b = self.xp, self.terrain, self.robot.base_qpos
        if not hasattr(self, "_band_p"):
            p = np.array([band.share for band in T.bands], float)
            self._band_p = X.asarray(p / p.sum())
            self._band_y = X.asarray(np.array([[band.y0, band.y1] for band in T.bands]))
        which = X.categorical(self._band_p, self.B)
        y0, y1 = self._band_y[which, 0], self._band_y[which, 1]
        margin = float(self.task["terrain"].get("start_margin", 0.5))
        y = y0 + margin + X.random(self.B) * X.maximum(y1 - y0 - 2 * margin, 0.0)
        reach = -T.x0 - float(self.task["terrain"].get("start_end_margin", 3.0))
        x = X.uniform(-reach, reach, self.B)
        xy = X.stack([x, y], 1)
        qpos = X.copy(qpos)
        qpos[:, b] = x
        qpos[:, b + 1] = y
        qpos[:, b + 2] = qpos[:, b + 2] + T.footprint_height(X, xy, 1.6 * self.h) + 0.003
        return qpos

    def _place_object(self, qpos):
        """Put the object on the ground beside the robot: x ahead, y to the left or right (drawn per world) of the
        base, in the robot's frame (its heading), at rest."""
        X, o, b, n0 = self.xp, self.object, self.robot.base_qpos, self.base_robot.model.nq
        w, qx, qy, qz = qpos[:, b + 3], qpos[:, b + 4], qpos[:, b + 5], qpos[:, b + 6]
        fx, fy = 1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + w * qz)       # the base's x axis, in the world
        norm = X.maximum(X.sqrt(fx * fx + fy * fy), 1e-6)
        fx, fy = fx / norm, fy / norm
        ahead = X.uniform(o.x[0], o.x[1], self.B)
        side = X.uniform(o.y[0], o.y[1], self.B) * X.where(X.random(self.B) < 0.5, 1.0, -1.0)
        qpos = X.copy(qpos)
        qpos[:, n0] = qpos[:, b] + ahead * fx - side * fy
        qpos[:, n0 + 1] = qpos[:, b + 1] + ahead * fy + side * fx
        qpos[:, n0 + 2] = float(o.half[2]) + 0.0005
        qpos[:, n0 + 3] = 1.0
        qpos[:, n0 + 4] = 0.0
        qpos[:, n0 + 5] = 0.0
        qpos[:, n0 + 6] = 0.0
        return qpos

    def _start(self, mask, qpos, qvel, ref_t) -> None:
        X, r = self.xp, self.robot
        self.sim.set_state(mask, qpos, qvel)
        X.put(self.action, mask, 0.0)
        X.put(self.prev_action, mask, 0.0)
        X.put(self.steps, mask, 0)
        X.put(self.airborne, mask, 0.0)
        X.put(self.heat, mask, self.stand_heat)              # a fresh world starts as warm as standing makes it
        if "side_balance" in self.weights:
            X.put(self.bal_q, mask, 0.0)
            X.put(self.bal_v, mask, 0.0)
            X.put(self.bal_c, mask, 0.5)
        X.put(self.vel_avg, mask, 0.0)
        X.put(self.turn_avg, mask, 0.0)
        X.put(self.phase, mask, 0.0 if self.evaluate else X.uniform(0.0, 2 * np.pi, self.B))
        X.put(self.ep_return, mask, 0.0)
        X.put(self.ref_t, mask, ref_t)
        if self.moves is not None:
            move = X.integers(len(self.moves), self.B) if self.fixed_move is None else self.fixed_move
            X.put(self.move, mask, move)
            X.put(self.move_timer, mask, X.uniform(self.move_switch_s[0], self.move_switch_s[1], self.B))
        if self.stages is not None:
            self._stage_start(mask)
        if self.goal_names:
            goal = X.integers(len(self.goal_names), self.B) if self.fixed_goal is None else X.ints(self.B, self.fixed_goal)
            X.put(self.goal, mask, goal)
            X.put(self.goal_timer, mask, X.uniform(self.goal_switch_s[0], self.goal_switch_s[1], self.B))
        self._sample_commands(mask)
        if self.spot_cfg is not None:
            self._spot_place(mask)
        if "push_every_s" in self.disturb:
            lo, hi = self.disturb["push_every_s"]
            X.put(self.push_timer, mask, X.uniform(lo, hi, self.B))
        if "tumble_every_s" in self.disturb:
            lo, hi = self.disturb["tumble_every_s"]
            X.put(self.tumble_timer, mask, X.uniform(lo, hi, self.B))

    def reset(self):
        X = self.xp
        everyone = X.bools(self.B, True)
        self._reset(everyone)
        if not self.evaluate:
            # Start every world at a different point in its episode. Otherwise they all
            # time out on the same step, forever, and the statistics arrive in lumps.
            self.steps[:] = X.integers(self.max_steps, self.B)
        self._gate_commands()
        self._read()
        return self.observe()

    def reset_to(self, qpos, goal=None, ref_t=0.0):
        """Start every world in a given state (evaluations: the same start poses for every trainer): qpos (B, nq)
        with zero velocity, the goal input `goal` (an index, or one per world), the reference from `ref_t`."""
        X = self.xp
        everyone = X.bools(self.B, True)
        self._start(everyone, X.asarray(qpos), None, X.full(self.B, float(ref_t)))
        if goal is not None:
            self.goal[:] = X.asarray(np.array(np.broadcast_to(np.asarray(goal, np.int64), (self.B,))))
        self._read()
        return self.observe()

    # ---- one step

    def _read(self) -> None:
        s, X = self.sim, self.xp
        self.gyro, self.lin_vel, self.gravity = s.reading("gyro"), s.reading("linvel"), s.gravity
        self.gravity_base = self.gravity                    # gravity in the base body's frame (what Mico's tracks)
        self.torque = s.reading("torque")
        self.contact = s.foot_contact
        self.foot_vel = s.reading("foot_vel").reshape(self.B, -1, 3)
        self.foot_pos = s.reading("foot_pos").reshape(self.B, -1, 3)
        self.moving = X.abs(self.command).sum(1) > 0
        if self.terrain is None:
            self.ground = self.zero_ground                  # the ground's height under the base (flat: 0)
            self.base_z = s.base_pos[:, 2]                  # the base's height above it
        else:
            self.ground = self.terrain.height_at(X, s.base_pos[:, :2])
            self.base_z = s.base_pos[:, 2] - self.ground
        if self.item is not None:
            if self.item.claw_feet:     # the holding claw's foot counts as down on the floor only, not on the item
                if not hasattr(self, "_claw_feet"):
                    self._claw_feet = X.index([self.robot.feet.index(f) for f in self.item.claw_feet])
                floor = s.reading("item_claw_feet") > 0.5
                self.contact = X.copy(self.contact)
                self.contact[:, self._claw_feet] = self.contact[:, self._claw_feet] & floor
            a = self.item_qadr
            self.item_pos = s.qpos[:, a:a + 3]
            self.grip_pos, self.grip_quat = s.reading("item_grip"), s.reading("item_grip_quat")
            self.fixed_face, self.finger_face = s.reading("item_fixed_face"), s.reading("item_finger_face")
            self.item_palm_touch = s.reading("item_palm_touch")[:, 0]
            self.item_finger_touch = s.reading("item_finger_touch")[:, 0]
        if self.object is not None:
            n0 = self.base_robot.model.nq
            self.object_pos = s.qpos[:, n0:n0 + 3]
            self.grasp_pos = s.reading("grasp_pos").reshape(self.B, -1, 3)
            self.finger_touch = s.reading("finger_touch")
            self.object_rest_z = float(self.object.half[2])

    def ref_now(self, key: str, ahead_s: float = 0.0):
        """The reference's joints, height or gravity at each world's current time along it (or `ahead_s` later)."""
        X = self.xp
        k = X.clip((X.float_(self.ref_t) + ahead_s) / self.robot.dt + 0.5, 0, self.ref_qpos.shape[0] - 1)
        return self.ref[key][X.to_int(k)]

    def goal_now(self, key: str):
        return self.goals[key][self.goal]

    def _sensed(self, *now):
        """The gyro, gravity, joint positions and speeds as [sensing] hands them to the policy."""
        c = self.sensing
        if not c:
            return now
        X = self.xp
        K = self._sense_max
        fresh = self._sense_hist is None or self._sense_seen != self._sense_n
        if self._sense_hist is None:
            self._sense_hist = [tuple(X.copy(x) for x in now)] * (K + 2)
            draw = lambda r: r[0] + X.integers(r[1] - r[0] + 1, self.B)        # noqa: E731
            self._sense_k, self._sense_ki, self._sense_hold = (draw(r) for r in self._sense_rng)
            self._sense_off = X.integers(8, self.B)
            self._sense_imu = None
        elif fresh:                                     # once a control step, however often observe() is called
            self._sense_hist = [tuple(X.copy(x) for x in now)] + self._sense_hist[:-1]
        self._sense_seen = self._sense_n
        h = self._sense_hist
        out, imu, before = list(h[0]), list(h[0][:2]), h[1][2]
        for k in range(1, K + 1):
            m = (self._sense_k == k)[:, None]
            out = [X.where(m, a, o) for a, o in zip(h[k], out)]
            before = X.where(m, h[k + 1][2], before)
            mi = (self._sense_ki == k)[:, None]
            imu = [X.where(mi, a, o) for a, o in zip(h[k][:2], imu)]
        if self._sense_imu is None:
            self._sense_imu = imu
        elif fresh:                                     # a new IMU reading every _sense_hold steps, held between
            new = (((self._sense_n + self._sense_off) % self._sense_hold) == 0)[:, None]
            self._sense_imu = [X.where(new, a, o) for a, o in zip(imu, self._sense_imu)]
        out[0], out[1] = self._sense_imu
        cpt = float(c.get("counts_per_turn", 0))
        if cpt:
            u = 2 * np.pi / cpt
            q, q0 = (X.float_(X.to_int(x / u + 1e4 + 0.5)) - 1e4 for x in (out[2], before))     # rounded to a count
            out[2], out[3] = q * u, (q - q0) * u / self.robot.dt
        return out

    def observe(self):
        X, s = self.xp, self.sim
        # a task with [stages]: the joints from the stage's reference (as the actions are about it), so a policy
        # resumed from one about home holds them on the reference as it held them at home
        ref = self.style_ref if self.stages is not None else self.home
        # (a task with a [target]: the command is the reward's, worked out from the spot; the policy sees the spot,
        # and the command too only with `show_command`: then it is a walk led by a law the robot can work out itself)
        hide = self.spot_cfg is not None and not self.spot_cfg.get("show_command", False)
        shown = self.command * 0.0 if hide else self.command
        gyro, grav, jpos, jvel = self._sensed(self.gyro, self.gravity, s.joint_pos, s.joint_vel)
        parts = [gyro, grav, jpos - ref, jvel, self.action, shown / self.cmd_scale]
        if self.clock_hz:
            parts.append(X.stack([X.sin(self.phase), X.cos(self.phase)], 1))
        if self.goal_names:
            parts.append(X.float_(self.goal)[:, None])
        if self.ref_cfg:
            parts.append(X.minimum(self.ref_t / max(self.ref_duration, 1e-9), 1.0)[:, None])
        if self.object is not None:     # where the object is, from the base, in the base's frame, in standing heights
            parts.append(to_frame(X, s.base_quat, self.object_pos - s.base_pos) / self.h)
        if self.moves is not None:
            parts.append(X.float_(self.move)[:, None])
        if self.stages is not None:     # the operator's last command, and how long ago (over 3 s, capped at 1)
            parts.append(X.stack([X.float_(self.stage), X.minimum(self.stage_t / 3.0, 1.0)], 1))
        if self.item is not None and self.camera:     # the camera's last sight of the item (_camera_step)
            parts.append(X.concatenate([self.cam_pos / self.h, X.minimum(self.cam_age / 0.5, 1.0)[:, None],
                                        X.float_(self.cam_age < 0.35)[:, None]], 1))
        if self.spot_cfg is not None:   # the spot from the base, heading frame, standing heights (capped: far is far)
            far = float(self.spot_cfg.get("see", 12.0))
            parts.append(X.clip(self.spot_seen / self.h, -far, far))
        obs = X.concatenate(parts, 1)
        if not self.evaluate and self.disturb.get("sensor_noise", True):
            if not hasattr(self, "_noise_scale"):
                n = self.robot.n
                self._noise_scale = X.asarray(np.concatenate([np.full(3, 0.05), np.full(3, 0.02), np.full(n, 0.01),
                                                              np.full(n, 0.3), np.zeros(self.obs_dim - 6 - 2 * n)]))
            obs = obs + X.normal(obs.shape) * self._noise_scale
        return obs.astype(np.float32) if X.name == "numpy" else obs

    def step(self, action):
        X, r, dt = self.xp, self.robot, self.robot.dt
        self.prev_action = self.action
        # The controller low-passes what the policy asks for. Without this, the cheapest
        # way to "walk" a light robot with stiff servos is to jitter every joint and
        # ratchet along on the vibration: it scores in training, where exploration noise
        # supplies the jitter, and stands stock still when the noise is turned off.
        raw = X.clip(X.asarray(action), -self.action_clip, self.action_clip)
        if self.stages is not None and self.scripted_stages:   # [stages] scripted: the reference alone, no policy
            off = X.bools(self.B)
            for k in self.scripted_stages:
                off = off | (self.stage == k)
            raw = X.where(off[:, None], 0.0, raw)
        self.action = self.action + self.action_filter * (raw - self.action)
        if self.stages is not None:     # the joints move around their stage's reference (and the item is handed over)
            self._stage_step()
        elif self.style is not None:    # the style joints move around their reference at this phase and command
            self.style_ref = style_reference(X, self.style, self.home, self.phase, self.command)
        elif self.moves is not None:    # ... or around the move each world is asked for
            ref = style_reference(X, self.moves[0], self.home, self.phase, self.command)
            for k in range(1, len(self.moves)):
                ref = X.where((self.move == k)[:, None], style_reference(X, self.moves[k], self.home, self.phase,
                                                                         self.command), ref)
            self.style_ref = ref
        target = self.style_ref + self.action_scale * self.action
        if self.ref_cfg and self.ref_cfg.get("act_on_reference"):
            # [reference] act_on_reference: the actions move each joint around the reference's own angle, lead_s ahead
            # (the servos lag their targets), not around [home]: a policy that outputs nothing plays it open-loop
            target = self.ref_now("joints", float(self.ref_cfg.get("lead_s", 0.0))) + self.action_scale * self.action
        if self.target_bounds is not None:      # the task's [action.bounds]: no target past them
            target = X.clip(target, *self.target_bounds)
        if "joint_acc" in self.weights:         # (joint_acc: the joint speeds this step starts from)
            self.joint_vel_before = X.copy(self.sim.joint_vel)
        self.sim.step(target)
        self._read()
        self._sense_n += 1
        self.phase = (self.phase + 2 * np.pi * self.clock_hz * dt) % (2 * np.pi)
        self.vel_avg = self.vel_avg + self.vel_blend * (self.lin_vel - self.vel_avg)
        self.turn_avg = self.turn_avg + self.vel_blend * (self.gyro[:, 2] - self.turn_avg)
        self.heat = self.heat + min(1.0, dt / self.p["heat_s"]) * (self.torque ** 2 - self.heat)
        if "side_balance" in self.weights:
            k = min(1.0, dt / self.p.get("balance_s", 2.0))
            self.bal_q = self.bal_q + k * (self.sim.joint_pos - self.home - self.bal_q)
            self.bal_v = self.bal_v + k * (X.abs(self.sim.joint_vel) - self.bal_v)
            self.bal_c = self.bal_c + k * (X.float_(self.contact) - self.bal_c)
        self.cmd_age = self.cmd_age + dt
        if self.spot_cfg is not None:                   # the spot travels (not in an evaluation, which moves it
            if not self.evaluate:                       # itself), and the command that follows it is this step's
                self._spot_move(dt)
            self._spot_command()
        if self.ref_cfg:
            self.ref_t = self.ref_t + dt
        if self.stages is not None:
            was = self.walking()
            self.stage_t = self.stage_t + dt
            if not self.evaluate:                       # walking commands from walk_s into the last stage
                self._sample_commands(self.walking() & ~was)
            if self.item is not None and self.camera:   # what the camera reports of it
                self._camera_step()
            if self.item is not None:                   # out of the claw once the hand has let go
                far = X.norm(self.item_pos - self.grip_pos, 1) > float(self.p["drop_distance"])
                self.item_dropped_now = self.item_released & ~self.item_dropped & far
                self.item_dropped = self.item_dropped | self.item_dropped_now
        if self.focus_share:
            self._track_focus()

        # Feet: note the moment each one lands and how long it had been up.
        self.first_contact = self.contact & (self.airborne > 0)
        self.landed_after = X.copy(self.airborne)
        self.airborne = X.where(self.contact, 0.0, self.airborne + dt)

        self.terminated = self._terminated()

        reward = X.zeros(self.B)
        for name, weight in self.weights.items():
            value = TERMS[name](self)
            reward = reward + weight * self.weight_share(name) * value
            self.term_sums[name] = self.term_sums[name] + value.mean()
        self.term_count += 1
        reward = X.nan_to_num(reward)

        self.steps = self.steps + 1
        self.ep_return = self.ep_return + reward
        truncated = (self.steps >= self.max_steps) & ~self.terminated
        done = self.terminated | truncated
        terminated = X.copy(self.terminated)
        fd = X.float_(done)
        self.ep_stats = self.ep_stats + X.stack([fd.sum(), (self.ep_return * fd).sum(),
                                                 (X.float_(self.steps) * fd).sum(), X.float_(terminated).sum()])
        if self.stream is not None:    # the pose that ended the episode, before the world restarts
            self.stream.write(self.sim.qpos[:, :self.base_robot.model.nq], self.command, X.float_(self.steps) * dt,
                              terminated)

        self.cmd_timer = self.cmd_timer - dt
        self._sample_commands((self.cmd_timer <= 0) & ~done)
        if self.goal_names and self.fixed_goal is None and not self.evaluate:   # evaluations hold their goal
            self.goal_timer = self.goal_timer - dt
            switch = (self.goal_timer <= 0) & ~done
            # the next goal in the list (two goals: the other one)
            X.put(self.goal, switch, (self.goal + 1) % len(self.goal_names))
            X.put(self.goal_timer, switch, X.uniform(self.goal_switch_s[0], self.goal_switch_s[1], self.B))
        if self.moves is not None and self.fixed_move is None and not self.evaluate:
            self.move_timer = self.move_timer - dt
            switch = (self.move_timer <= 0) & ~done
            X.put(self.move, switch, (self.move + 1) % len(self.moves))
            X.put(self.move_timer, switch, X.uniform(self.move_switch_s[0], self.move_switch_s[1], self.B))
        if "push_every_s" in self.disturb:
            self.push_timer = self.push_timer - dt
            due = (self.push_timer <= 0) & ~done
            self.sim.push(due, self.disturb.get("push_speed", 1.0) * self.h)
            lo, hi = self.disturb["push_every_s"]
            X.put(self.push_timer, due, X.uniform(lo, hi, self.B))
        if "tumble_every_s" in self.disturb:            # knocked over: a spin of tumble_spin rad/s about its forward
            self.tumble_timer = self.tumble_timer - dt  # or left axis, tumble_lift heights/s up (sim.tumble)
            due = (self.tumble_timer <= 0) & ~done
            spin = self.disturb.get("tumble_spin", 6.0)
            if isinstance(spin, (list, tuple)):         # [lo, hi]: each step's knocks at a spin drawn from that range
                if not hasattr(self, "_tumble_rng"):    # (on the host: no device round trip)
                    self._tumble_rng = np.random.default_rng(self.B)
                spin = self._tumble_rng.uniform(float(spin[0]), float(spin[1]))
            self.sim.tumble(due, float(spin), float(self.disturb.get("tumble_lift", 0.0)) * self.h,
                            feet=self.foot_pos)
            lo, hi = self.disturb["tumble_every_s"]
            X.put(self.tumble_timer, due, X.uniform(lo, hi, self.B))

        if self.auto_reset:
            self._reset(done)
        else:
            X.put(self.steps, done, 0)
            X.put(self.ep_return, done, 0.0)
        self._gate_commands()
        self._read()
        return self.observe(), reward, terminated, truncated

    def weight_share(self, name: str) -> float:
        """The share of a reward term's weight in use at this point of training ([curriculum]; 1 without one)."""
        if name not in self.curriculum:
            return 1.0
        start, end, floor = self.curriculum[name]
        done = 1.0 if self.training_progress >= end else 0.0 if self.training_progress <= start else \
            (self.training_progress - start) / max(end - start, 1e-9)
        return floor + (1.0 - floor) * done

    def _terminated(self):
        X, cfg, s = self.xp, self.term_cfg, self.sim
        out = self.base_z < cfg["min_height"] * self.h
        if cfg["max_tilt_deg"] < 180.0:   # 180 is no limit: lying flat on its back, float32 gravity z reads just over
            out = out | (self.gravity[:, 2] > -np.cos(np.radians(cfg["max_tilt_deg"])))   # 1.0 (Warp, 2026-10-21)
        out = out | ~X.isfinite(s.qpos).all(1) | ~X.isfinite(s.qvel).all(1)
        if self.item is not None:
            out = out | self.item_dropped
            # (training, a crab that takes the item itself: not taken within take_within_s of its placing is a failed
            # episode, or standing about would pay as well as taking it and risking a drop; crab-hang2-grasp-seek-reach-s0)
            limit = self.stage_sched.get("take_within_s")
            if limit is not None and not self.evaluate and self.item_mode == "in_front":
                out = out | ((self.stage == 0) & self.item_placed & (self.stage_t - self.item_placed_at > float(limit)))
        grace = float(cfg.get("floor_contact_grace_s", 0.0))   # (a start with a part on the floor, as a skill
        for group in cfg.get("floor_contact", []):               # switch hands it over, gets this long to lift it)
            touch = s.floor_contact(group)
            out = out | (touch & (X.float_(self.steps) * self.robot.dt >= grace) if grace else touch)
        if self.ref_cfg:
            # Strayed from the reference motion, once past its grace time (Mico: time to roll face down first).
            dz = (s.base_pos[:, 2] - self.ref_now("height")) / self.h
            g2 = ((self.gravity_base - self.ref_now("gravity")) ** 2).sum(1)
            strayed = (X.abs(dz) > self.ref_cfg.get("max_height_error", np.inf)) | \
                (g2 > self.ref_cfg.get("max_gravity_error", np.inf))
            if "max_position_error" in self.ref_cfg:            # (in heights; for a reference recorded in place)
                dxy = X.sqrt(((s.base_pos[:, :2] - self.ref_now("xy")) ** 2).sum(1)) / self.h
                strayed = strayed | (dxy > float(self.ref_cfg["max_position_error"]))
            out = out | (strayed & (self.ref_t > self.ref_cfg.get("grace_s", 0.0)))
        return out

    def pop_stats(self) -> dict:
        """Averages since the last call: episode outcomes and each reward term's raw value."""
        X = self.xp
        out = {f"term/{k}": float(X.host(v)) / max(1, self.term_count) for k, v in self.term_sums.items()}
        count, ret, length, falls = (float(v) for v in X.host(self.ep_stats))
        if count:
            out.update(episodes=int(count), ret=ret / count, length_s=length / count * self.robot.dt,
                       fall_rate=falls / count)
        out.update({f"curriculum/{k}": self.weight_share(k) for k in self.curriculum})
        if self.focus_share:
            err = X.host(self.focus_error)
            out.update({f"focus/{self.DIRECTION_NAMES[d]}": float(1.0 - e) for d, e in zip(self.directions, err)})
        self.term_sums = {k: X.scalar() for k in self.weights}
        self.term_count = 0
        self.ep_stats = X.zeros(4)
        return out

    def close(self) -> None:
        self.sim.close()
