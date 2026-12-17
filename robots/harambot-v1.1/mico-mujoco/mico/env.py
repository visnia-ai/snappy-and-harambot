"""Environments for the Harambot monkey robot (Gymnasium + MuJoCo): task-specific position targets and rewards.

- "walk": follow velocity commands (forward, lateral, yaw rate); a zero command means stand still. The robot is
  pushed every few seconds and starts from poses around `walk_ready`, so it also learns to keep its balance and
  to take over from the other policies.
- "run": faster forward commands with alternating stance and brief flight phases; the same physical robot and
  servo model as walking, with a faster gait clock and larger leg action range.
- "getup": get back up to `walk_ready` by tracking a reference motion (mico/assets/getup_reference.npz, made by
  scripts/getup_reference.py: roll face down, push up, all fours, onto the feet, stand), from lying on the floor
  (start poses from `fallen_states`, a bank made by dropping the robot), sitting, or any point of the reference.
- "posture": sit down (the `sit` keyframe) or stand up (`walk_ready`) on command; the goal input switches
  every few seconds.
- "somersault": from standing, a forward roll head over heels back onto the feet at `walk_ready`, by tracking a
  reference motion (mico/assets/somersault_reference.npz, made by scripts/somersault_reference.py: lean, hands
  down, push off over the head, onto the back, come up through squats), from standing or any point of the
  reference; the torso's pitch rotation, measured from its orientation every step, is rewarded as well.
- "knuckle_walk": follow velocity commands on all fours, on the knuckles (the hands are the front feet), from the
  knuckle-walking stance (`make_fours_states`) or from standing (it goes down onto its hands); a zero command means
  stand still on all fours. Pushed as in walk; the gait clock asks for a trot (diagonal pairs).
- "pushup": repeat a planted-hand-and-foot push-up every 2.2 s (3 s until 2026-11-06), tracking a cyclic reference.

The policy drives all 19 servos with position targets. For walk: legs (10) as offsets around the crouched
`walk_ready` pose, arms and neck (9) as offsets around a "cute" reference motion timed by the gait clock
(contralateral arm swing, head bob/nod and looking into turns), kept close by a style reward. For
getup and somersault: every joint as an offset around `walk_ready` with a larger range (`full_action_scale`); for
posture, around the goal keyframe (`walk_ready` or `sit`), so a zero action holds the goal pose; for knuckle_walk,
around the stance, with walk's ranges (legs, arms, neck).

Observations only use signals the real robot has (IMU gyro + gravity from the IMU attitude, servo
positions/velocities), plus the command, the previous action, a gait clock for locomotion and a posture goal
or motion progress. All tasks share the layout. The base linear velocity and the contacts are
used only inside the rewards.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from mico.clearance import ClearanceGuard
from mico.servo import (MICO_KP, SUPPLY_VOLTAGE, HD1910_M6, current_reward, friction, motor_torque,
                        stall_torque, supply_current)

SCENE_XML = Path(__file__).parent / "assets" / "scene.xml"
TASKS = ("walk", "run", "getup", "posture", "somersault", "knuckle_walk", "pushup", "reverse_somersault", "recovery", "dance", "kick", "chest_beat")
GAIT_TASKS = ("walk", "run", "knuckle_walk")
ROLL_TASKS = ("somersault", "reverse_somersault")
MOTION_TASKS = ("recovery", "dance", "kick", "chest_beat")
CYCLIC_TASKS = ("pushup", "dance")
REFERENCE_TASKS = ("getup", "pushup", *ROLL_TASKS, *MOTION_TASKS)
RESIDUAL_TASKS = ("pushup", *ROLL_TASKS, *MOTION_TASKS)


# Stateless limiter for training and isolated filter experiments. Fitted CPU
# rollouts run the full controller in mico.hardware_control instead.
ROBOT_FOOT_SOLREF = (0.02, 0.12)  # s; torso lean per ankle degree 1.4 to 1.9 (robot: 2 to 4, model: 1.4); see robot_like()
RUNTIME_MAX_STEP = 0.3  # rad per policy step, every task
RUNTIME_WALK_LEG_TAU, RUNTIME_WALK_ARM_TAU, RUNTIME_SIDE_STEP_ARM_TAU = 0.024, 0.040, 0.015  # s
RUNTIME_WALK_LEG_RATE = 4.0  # rad/s


def runtime_limit_targets(xp, previous, desired, command, dt: float, walk: bool):
    """Stateless part of the target limiter (numpy or JAX, in ACT_JOINTS order)."""
    n_leg, n_arm = len(LEG_JOINTS), len(ARM_JOINTS)
    delta = desired - previous
    if walk:
        blend = lambda tau: -math.expm1(-dt / tau)  # noqa: E731
        side = xp.abs(command[1]) > xp.abs(command[0])  # side steps keep the full leg targets
        leg = xp.where(side, delta[:n_leg], xp.clip(delta[:n_leg] * blend(RUNTIME_WALK_LEG_TAU),
                                                    -RUNTIME_WALK_LEG_RATE * dt, RUNTIME_WALK_LEG_RATE * dt))
        arm = delta[n_leg:n_leg + n_arm] * xp.where(side, blend(RUNTIME_SIDE_STEP_ARM_TAU), blend(RUNTIME_WALK_ARM_TAU))
        delta = xp.concatenate([leg, arm, delta[n_leg + n_arm:]])
    return previous + xp.clip(delta, -RUNTIME_MAX_STEP, RUNTIME_MAX_STEP)


def heading_yaw(R: np.ndarray) -> float:
    """Yaw of the robot's forward direction (body -Y) in the world frame."""
    return float(np.arctan2(-R[1, 1], -R[0, 1]))


# The 100 ms torso contact used in sysid_poke_sim. Live shoves rise and fall
# smoothly. Strength is impulse per kg, not a velocity imposed on the base.
PUSH_SECONDS = .10
PUSH_HEIGHT = .030  # shoulder height above the torso frame origin, in metres


def stream_row_size(nq: int) -> int:
    """Stream row layout: qpos (nq), command (3), episode time, wall-clock time of the last fall."""
    return nq + 5


LEG_JOINTS = [f"{side}_{j}" for side in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
ARM_JOINTS = [f"{side}_{j}" for side in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "elbow")]
NECK_JOINTS = ["neck_yaw", "neck_pitch", "neck_roll"]
STYLE_JOINTS = ARM_JOINTS + NECK_JOINTS
ACT_JOINTS = LEG_JOINTS + STYLE_JOINTS
UPPER_FILTERED = [i for i, name in enumerate(ACT_JOINTS)  # TaskConfig.upper_filter
                  if name.endswith(("shoulder_roll", "elbow")) or name in NECK_JOINTS]
# gyro, gravity, command, joint positions, joint velocities, previous action, gait clock (sin, cos), posture goal
# (getup, somersault: progress through the reference, 0 to 1)
OBS_DIM = 3 + 3 + 3 + 3 * len(ACT_JOINTS) + 2 + 1


@dataclass
class StyleConfig:
    """Cute motion layered on the walk (radians). Timed by the gait clock and scaled by speed: standing still
    (zero command) it is a still pose (arms slightly out, head up a little), with no swing, nod, or bob."""

    full_speed: float = 0.2  # m/s at which the walking amplitudes are reached
    arm_swing_idle: float = 0.0  # shoulder pitch swing while standing
    arm_swing_walk: float = 0.45  # shoulder pitch swing at full speed (opposite to the legs)
    arm_out: float = 0.2  # shoulder roll outward
    arm_flap: float = 0.06  # shoulder roll flap at step frequency
    elbow_bounce: float = 0.15
    head_look_up: float = 0.12  # nose up a little
    head_nod: float = 0.06  # nod at step frequency
    head_bob: float = 0.10  # side-to-side tilt once per stride
    head_turn: float = 0.5  # look into turns: neck yaw per rad/s of yaw command
    # Policy action scale (rad per unit action) around the reference for each group.
    scale_arms: float = 0.4
    scale_neck: float = 0.25
    tracking_sigma: float = 0.15  # rad^2, summed over the 9 style joints


JITTER_WEIGHT = -0.10


def target_jitter(xp, delta, previous_delta, dt):
    """Cost of changes in servo target velocity, averaged over joints.

    At 50 Hz a one-degree stroke immediately reversed gives a two-degree
    second difference. Constant-speed strokes are free. Bound each joint's
    contribution so a single urgent catch cannot dominate the task reward.
    """
    scale = math.radians(2.) * (dt / .02) ** 2
    squared = ((delta - previous_delta) / scale) ** 2
    return xp.mean(squared / (1. + squared / 9.), axis=-1)


WALK_REWARDS = {
    "target_jitter": JITTER_WEIGHT,
    "tracking_lin_vel": 1.5,
    "tracking_ang_vel": 0.75,
    "lin_vel_z": -5.0,
    "ang_vel_xy": -0.05,
    "orientation": -2.0,
    "base_height": -20.0,
    "torques": -0.01,
    "action_rate": -0.02,
    "joint_vel": -1e-4,
    "feet_air_time": 2.0,
    "contact_phase": 0.25,
    "feet_slip": -5.0,
    "hip_roll": -0.5,
    "stand_still": -0.2,
    "undesired_contacts": -1.0,
    "style": 0.5,
    "style_residual": -0.05,
    "alive": 0.25,
    "termination": -10.0,
}
GETUP_REWARDS = {
    "target_jitter": JITTER_WEIGHT,
    # Tracking the get-up reference at the current time (heading free): servo angles, torso height, torso tilt.
    "track_pose": 1.0,
    "track_height": 1.0,
    "track_orientation": 1.0,
    "torques": -0.002,
    "action_rate": -0.004,
    "joint_vel": -2e-5,
    "termination": -5.0,  # strayed too far from the reference (after the time given to roll face down)
}
POSTURE_REWARDS = {
    "target_jitter": JITTER_WEIGHT,
    "goal_pose": 1.0,  # joints at the goal keyframe (sit or walk_ready)
    "goal_height": 1.0,  # torso height of the goal keyframe
    "goal_orientation": 1.0,  # torso tilt of the goal keyframe
    "lin_vel_z": -2.0,  # vertical speed: sit down gently instead of dropping onto the bottom
    "torques": -0.005,
    # Strong: at -0.01 the policy held both poses while switching every servo target by ~0.4 rad each step (2026-10-20).
    # A zero action holds the goal pose and a goal switch moves the action base, so smooth transitions cost nothing.
    "action_rate": -0.3,
    "joint_vel": -1e-4,
    "termination": -10.0,
}
SOMERSAULT_REWARDS = {
    "target_jitter": JITTER_WEIGHT,
    # Tracking the somersault reference at the current time (heading free), as in GETUP_REWARDS.
    "track_pose": 1.0,
    "track_height": 1.0,
    "track_orientation": 1.0,
    "rotation": 2.0,  # pitch rotation forward until round once (rad per step; going back costs as much)
    "completed": 10.0,  # once, on going round
    "track_feet": 1.0,  # soles oriented as the reference's (so they come down flat, ready to push up)
    "feet_flat": 0.5,  # per foot on the floor: +1 sole flat, 0 at 60 deg, -1 on its edge (90 deg)
    "side_tilt": -1.0,  # torso's left-right axis off horizontal: over the head, not over a shoulder
    "yaw_rate": -0.05,  # spinning about the torso's long axis
    "torques": -0.002,
    "action_rate": -0.004,
    "joint_vel": -2e-5,
    "termination": -5.0,  # strayed too far from the reference
}
KNUCKLE_REWARDS = {
    "target_jitter": JITTER_WEIGHT,
    # As WALK_REWARDS, with the hands as the front feet and the knuckle-walking stance in place of walk_ready.
    "tracking_lin_vel": 1.5,
    "tracking_ang_vel": 0.75,
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.05,
    "orientation": -2.0,  # torso tilt off the stance's
    "base_height": -20.0,  # torso height off the stance's
    "torques": -0.01,
    "action_rate": -0.02,
    "joint_vel": -1e-4,  # every joint
    "feet_air_time": 2.0,  # hands and feet
    "contact_phase": 0.25,  # trot: left foot with right hand, then right foot with left hand
    "feet_slip": -5.0,  # hands and feet
    "stand_still": -0.2,  # every joint off the stance, with a zero command
    "undesired_contacts": -1.0,  # shins, thighs
    "alive": 0.25,
    "termination": -10.0,
}
PUSHUP_REWARDS = {
    "target_jitter": JITTER_WEIGHT,
    "track_pose": 2.0, "track_height": 3.0, "track_orientation": 1.0,
    "support": 1.0, "flat_hands": 1.0, "straight_legs": 1.0, "horizontal_motion": -2.0, "feet_slip": -5.0,
    "undesired_contacts": -2.0, "torques": -0.005, "action_rate": -0.02,
    "joint_vel": -1e-4, "termination": -5.0,
}


@dataclass
class TaskConfig:
    task: str = "walk"
    ctrl_dt: float = 0.02  # policy at 50 Hz
    episode_seconds: float = 20.0
    action_scale: float = 0.3  # walk: leg rad per unit action around the default pose
    full_action_scale: float | None = None  # getup/posture: every joint, rad per unit action around walk_ready
    gait_period: float = 0.5  # s, one left + right step

    # Commands (body frame): forward m/s, lateral m/s, yaw rad/s. Resampled every few seconds.
    vx_range: tuple[float, float] = (-0.1, 0.25)
    vy_range: tuple[float, float] = (-0.08, 0.08)
    wz_range: tuple[float, float] = (-0.6, 0.6)
    zero_command_prob: float = 0.3  # standing still is a skill too
    resample_seconds: tuple[float, float] = (4.0, 8.0)

    # Start states: (keyframe name, "fallen", "squat", "reference", "roll" or "fours", probability), then noise on
    # every servo and the base velocity (keyframes and "fours").
    init_states: tuple[tuple[str, float], ...] = (("walk_ready", 1.0),)
    init_joint_noise: float = 0.1  # rad
    init_base_velocity: float = 0.1  # m/s (horizontal)
    # forward commands of a "run" start (a running state from mico/assets/run_states.npz, scripts/run_states.py): what the
    # skill controller sends when running is released (walk on at 0.22 m/s, then stand), so the policy learns the stop
    run_stop_commands: tuple[float, ...] = (0.0, 0.22)
    init_base_angvel: float = 0.3  # rad/s

    # Posture goal (0: stand at walk_ready, 1: sit), switched every few seconds.
    goal_seconds: tuple[float, float] = (3.0, 6.0)

    # Get-up reference tracking ("reference" start state: a random point of it; "roll": a random point of its simulated
    # part, the somersault's roll itself, not the kinematic rise to walk_ready after it).
    track_pose_sigma: float = 1.0  # rad^2, summed over the 19 servos
    track_height_sigma: float = 0.002  # m^2
    track_gravity_sigma: float = 0.2
    track_max_height_error: float = 0.08  # m: further off ends the episode...
    track_max_gravity_error: float = 1.2  # (squared distance of the unit gravity vectors)
    track_feet_sigma: float = 0.5  # somersault: squared distance of the soles' up axes to the reference's, summed
    track_grace: float = 2.5  # s: ...but not before this point of the reference (rolling face down first)

    # Somersault: forward pitch that counts as round once (coming up past ~35 deg from upright).
    rotation_direction: float = 1.0  # +1 forward, -1 backward; rotation itself remains signed
    somersault_turn: float = 2 * math.pi - 0.6

    # Termination (walk: torso/head on the floor, or fallen; posture: head on the floor or tipped over; knuckle_walk:
    # torso/head on the floor, or the torso below min_base_height).
    min_base_height: float = 0.09  # m (torso origin, ~0.19 at walk_ready)
    max_tilt_cos: float = 0.6  # walk: terminate when the torso up-axis z drops below this (~53 deg)
    posture_tilt_cos: float = 0.3  # posture: below this the robot has tipped over

    # Servos: "bam" models the 19 HD-1910s with BAM (firmware P control, DC motor, identified friction; see
    # mico/servo.py); "position" uses MuJoCo position actuators for all (kp and torque limit from model_builder.py). Fixed when the env is created.
    servo: str = "bam"
    supply_voltage: float = SUPPLY_VOLTAGE  # V
    # V: cap every servo's duty at this over the measured supply, so that a saturated servo sees this voltage on
    # any battery above it (mico/supply.py). 0: off, the servos follow the battery.
    supply_reference: float = 0.0
    # A: with supply_reference, decline moves while the supply could not carry this much above the runtime's
    # voltage floor (mico/supply.py, mico/skills.py). 0: never decline.
    low_battery_a: float = 0.0
    # Fitted loop: when the run key is released, keep running at Run's slowest speed until the torso is level at a
    # half-stride boundary (at most RUN_BRAKE_S, mico/skills.py), then hand over to Walk. Off: hand over at once.
    run_brake: bool = False
    # Fitted loop: Stand's hand catch tells a shove's strength from its first three IMU samples and answers one under
    # about 1.3 m/s with a motion fitted to that strength (mico/stand_catch_graded.json). Off: one motion per bearing,
    # fitted at 1.5 m/s, for shoves that reach its thresholds.
    catch_graded: bool = False
    # Stand, fitted controller: m/s. With catch_graded, the weakest shove the hand catch answers (StandCatch.WEAKEST,
    # 0.38); a weaker one is left to the standing reflex and to stand_push_walk. A pair: the second is for a shove
    # from the front (bearing past 135 degrees), which walking backward at 0.1 m/s cannot follow. 0: as fitted.
    catch_weakest: float | tuple = 0.0
    # Stand, fitted controller: rad/s. The torso rate from which the standing reflex swings the arms against a tip
    # (StandPose.BRACE_RATE, 0.34: a push of 0.2 m/s, which tips the torso 3 degrees, swings them 20). 0: the
    # runtime's own rate.
    stand_brace_rate: float = 0.0
    # Stand, fitted controller: rad of extra knee flexion (StandPose.CROUCH; hip pitch and ankle take half each, the
    # policy sees the legs without it). 0: the policy's own stance.
    stand_crouch: float = 0.0
    # Stand, fitted controller, with catch_graded: (m/s, gain, s, rest s, sideways gain, max s, calm rad/s, m/s, m/s, s). A shove
    # the hand catch reads as at least this strong and leaves alone (under catch_weakest) starts the walk gait the
    # way the shove sends the torso, forward or backward and sideways at once, at the shove's strength times the
    # gain within Walk's speed range, with no ramp and the falling side's foot first. After the given time it stands
    # again, or walks on while the torso still turns faster than `calm` or leans, up to the maximum. The next such
    # walk waits out the rest. A shove straight to a side also walks forward at the eighth entry; one from behind that
    # asks for more than the ninth runs instead, at up to 0.45 m/s (0: never). A shove read within the tenth entry of
    # the one before is one of a series and is left to the reflex (mico/skills.py, _push_walk). Empty: off.
    stand_push_walk: tuple = ()
    # s: first-order time constants on written targets (CPU env only; 0: off). run_yaw_filter, run_roll_filter and
    # run_arm_filter: hip yaw, hip roll and the arms in Run, in the fitted loop, ahead of its usual filters (Run's
    # leg targets are otherwise written as the policy gives them); walk_yaw_filter: hip yaw in Walk, likewise.
    # upper_filter: shoulder roll, elbows and neck where no body control runs (skating). Shoulder pitch is left as the
    # policy writes it: filtering it too cost falls in fast skating (runs/stress_20261213/dev/skate_parts.log).
    run_yaw_filter: float = 0.0
    run_roll_filter: float = 0.0
    run_arm_filter: float = 0.0
    walk_yaw_filter: float = 0.0
    upper_filter: float = 0.0
    # (state, joint-name ending, s): more filters of the same kind, by controller state (Kick's striking ankle).
    state_filters: tuple = ()
    # (state, joint-name ending, rad): a dead band on the written target in that state. The target moves only
    # when the wanted one is more than half the band away, so a reversal smaller than the band is not written.
    state_play: tuple = ()
    # (state, joint-name ending, rad): a reversal of the written target in that state waits until it is larger
    # than this; a move in the direction of the last one is written at once (no lag, unlike state_play).
    state_hold: tuple = ()
    # (state, cosine): state_hold acts in that state only while the torso's up axis is within this of vertical
    # (0.966: 15 deg). Past it every reversal is written, so a robot that is tipping keeps the policy's corrections.
    hold_upright: tuple = ()
    # Stand, fitted controller: (lean, forward m/s, backward m/s, s, steps, rest s). When the torso stays over
    # forward or backward past this lean [rad, with 0.08 s of its rate] for that many control steps, with no hand
    # catch reading or answering the shove, the skill controller walks that way for the given time and stands
    # again; the next such walk waits out the rest (mico/skills.py, _lean_step). The lean may be a pair, forward
    # and backward: the walk goes back at half the speed, so a backward lean has to be answered sooner. Empty: off.
    stand_step: tuple = ()
    # Stand, fitted controller: (rad/s, forward m/s, backward m/s, s, rest s, recent s). A torso still turning this
    # fast while the standing reflex is spent (its arm brace past the point where it can become a step, or not
    # armed again within `recent` of one) starts a walk the way it is going over for the given time; the next
    # waits out the rest (mico/skills.py, _lean_step). The reflex answers one tip from a still stance, so a quick
    # series of small pushes finds it spent. The walk has a fixed length because the gait itself turns the torso
    # at 1 to 2 rad/s: further pushes cannot be told from steps by the gyro. Empty: off.
    stand_burst: tuple = ()
    # Run: the forward speed the Run actor is shown is this times the one asked for, up to the top of its range.
    # The actor distilled for smooth targets (scripts/distill_smooth.py) runs slower than its teacher at the same
    # command. 1: as asked.
    run_command_gain: float = 1.0
    # Stand, fitted controller: rad/s. While a gesture holds the arms or the head, the standing reflex has no arm
    # brace, and a forward or backward tip slower than its step rate (0.95 rad/s) gets no answer until the torso
    # is already over. With this, the reflex's step starts at this pitch rate while posing
    # (mico/hardware_control.py, make_stand_pose). 0: the runtime's own rate.
    pose_step_rate: float = 0.0
    # Stand, fitted controller: (rad/s, release). While a gesture holds the arms or head, a tip faster than this
    # rate ends the gesture, and the reflex answers as it does with free arms (the brace, the hand catch). With
    # release 0 the gesture's joints go back at the gesture's own speed and the brace uses the other shoulder
    # joints meanwhile; with 1 they are let go at once. The gesture stays ended until the next one is asked for.
    # Empty: a gesture holds through a push, as in the runtime.
    pose_yield: tuple = ()
    # Stand, fitted controller: (gain, ankle rad, hip rad). The standing reflex's lean feedback on ankles and hip
    # pitch (StandPose._balance: gain 1, bounds 0.08 and 0.06 rad) with this gain and these bounds. Empty: as is.
    stand_balance: tuple = ()
    # Fitted CPU Stand only. Fractions (pitch, roll) of IMU corrections that
    # bypass target smoothing. Empty keeps the normal hardware filter.
    stand_balance_direct: tuple = ()
    servo_kp: float = MICO_KP  # Feetech P coefficient (firmware units); the real servos must be set to this
    servo_kd: float = 0.0  # the firmware's D term as duty per rad/s of joint speed (mico/servo.py); 0: P only
    # Clearance policy (mico/clearance.py): hold back targets that would bring the limbs closer than the clearance, as
    # the robot does. Off for training: there the guard boxes' contacts keep the limbs apart (in MJX as well).
    clearance_guard: bool = False

    # Domain randomisation.
    terrain: str = "flat"  # flat, rough, mixed (flat/rough), or CPU-only soft, obstacles and tiled (rugs)
    terrain_random_starts: bool = False  # train/evaluate away from the rough terrain's level entry pad
    terrain_extent: float = 3.0  # half-width of rough patch; larger training fields preserve 5 cm grid spacing
    randomize: bool = True
    friction_range: tuple[float, float] = (0.5, 1.2)
    torso_mass_scale: tuple[float, float] = (0.9, 1.15)
    kp_scale: tuple[float, float] = (0.85, 1.15)  # servo P gain (BAM: firmware gain)
    damping_scale: tuple[float, float] = (0.8, 1.2)
    friction_scale: tuple[float, float] = (0.8, 1.2)  # BAM friction budget, per servo
    push_interval: tuple[float, float] = (3.0, 6.0)  # s
    push_velocity: float = 0.3  # m/s random base velocity kick (per horizontal axis); 0: no pushes
    obs_noise: float = 1.0  # multiplier on the per-signal noise levels below
    # The robot's control loop, off by default (measured 2026-12-02 from the robot's logs: its targets take effect
    # 10-20 ms after the joint positions they answer were read; the simulator's, at once).
    action_delay: tuple[float, float] = (0.0, 0.0)  # s, drawn per episode; at most one policy step
    target_filter: bool = False  # the robot's limiter on written targets (runtime_limit_targets)
    hardware_control: bool = False  # stateful 50 Hz controller for fitted CPU simulations
    # What the robot's standing and walking tests showed (2026-12-02/03), CPU env only, off by default (robot_like()):
    zero_error: float = 0.0  # rad: every servo's zero is off by up to this, drawn per episode
    foot_solref: tuple[float, float] = (0.0, 0.0)  # s: time constant of the feet's floor contact, drawn per episode
    # (softer than the model's: the give under the feet that no encoder sees); 0: the model's

    style: StyleConfig = field(default_factory=StyleConfig)

    # Reward weights (per policy step); the keys say which terms the task uses.
    rewards: dict[str, float] = field(default_factory=lambda: dict(WALK_REWARDS))
    tracking_sigma_lin: float = 0.02  # (m/s)^2
    tracking_sigma_ang: float = 0.1  # (rad/s)^2
    target_air_time: float = 0.2  # s
    foot_clearance: float = 0.015  # m: "foot_clearance" asks a swinging foot for this height at mid swing
    pose_sigma: float = 0.5  # rad^2, summed over the 19 servos
    height_sigma: float = 0.002  # m^2
    gravity_sigma: float = 0.1  # squared distance between unit gravity vectors in the body frame


WalkConfig = TaskConfig  # the name before there were several tasks


def task_config(task: str = "walk", **overrides) -> TaskConfig:
    """Default configuration of a task, with overrides."""
    if task == "walk":
        cfg = TaskConfig(terrain="flat")  # ordinary walking starts with a rigid-floor gait
    elif task == "run":
        # Biped running: alternating 40%-stride stance leaves two short flight phases.
        # Same measured servo model, contacts and termination limits as walking.
        rewards = dict(WALK_REWARDS)
        rewards.update(tracking_lin_vel=3.0, lin_vel_z=-0.5, base_height=-10.0,
                       contact_phase=3.0, flight=2.0, style=0.15, feet_air_time=1.0)
        cfg = TaskConfig(task="run", action_scale=0.45, gait_period=0.4,
                         episode_seconds=120.0, resample_seconds=(20.0, 60.0),
                         vx_range=(0.25, 0.65), vy_range=(-0.03, 0.03), wz_range=(-0.3, 0.3),
                         zero_command_prob=0.2, push_velocity=0.6, push_interval=(3.0, 8.0),
                         tracking_sigma_lin=0.06, target_air_time=0.18, rewards=rewards)
    elif task == "getup":
        # Starts: lying down or sitting (the reference from its start), any point of the reference (as in
        # DeepMimic: every stage gets practised from the start of training), on all fours (the knuckle-walking
        # stance with noise, from the reference's nearest point: standing up from knuckle walking), and standing (its
        # end: stay up).
        cfg = TaskConfig(task="getup", episode_seconds=18.0, full_action_scale=2.0, zero_command_prob=1.0,
                         init_states=(("fallen", 0.3), ("sit", 0.1), ("reference", 0.4), ("fours", 0.1),
                                      ("walk_ready", 0.1)),
                         push_velocity=0.0, rewards=dict(GETUP_REWARDS))
    elif task == "posture":
        cfg = TaskConfig(task="posture", episode_seconds=12.0, full_action_scale=1.5, zero_command_prob=1.0,
                         init_states=(("walk_ready", 0.5), ("sit", 0.5)), push_velocity=0.0,
                         rewards=dict(POSTURE_REWARDS))
    elif task in ROLL_TASKS:
        # Starts: standing (the reference from its start), mostly a point of the roll itself, and some of any point of
        # the reference. Drawn evenly over the whole reference, over half the starts fell in the easy rise to
        # walk_ready after the roll, and a policy trained so never learned to roll; with only 10 % of them, one rolled
        # but never learned the rise (2026-10-19). The roll is fast
        # (~6 rad/s), so the torso may lag the reference by more than in getup before the episode ends. Actions
        # are offsets of up to 1 rad around the reference's servo angles (MicoWalkEnv._action_base).
        cfg = TaskConfig(task=task, rotation_direction=-1.0 if task == "reverse_somersault" else 1.0, episode_seconds=9.0, full_action_scale=1.0, zero_command_prob=1.0,
                         init_states=(("walk_ready", 0.3), ("roll", 0.45), ("reference", 0.25)), push_velocity=0.0,
                         track_max_height_error=0.1, track_max_gravity_error=2.0, rewards=dict(SOMERSAULT_REWARDS))
    elif task in MOTION_TASKS:
        rewards = dict(GETUP_REWARDS)
        rewards.update(track_pose=5.0, track_height=3.0, track_orientation=3.0,
                       track_limbs=3.0, feet_slip=-2.0, horizontal_motion=-1.0,
                       action_rate=-0.05, joint_vel=-0.001)
        cfg = TaskConfig(task=task, episode_seconds=12.0 if task == "dance" else 8.0,
                         full_action_scale=0.5, zero_command_prob=1.0,
                         init_states=(("fours", 0.4), ("reference", 0.6)) if task == "recovery" else
                                     (("walk_ready", 0.4), ("reference", 0.6)),
                         init_joint_noise=0.03, init_base_velocity=0.02, init_base_angvel=0.05,
                         push_velocity=0.0, track_grace=0.4, track_pose_sigma=0.5,
                         track_height_sigma=0.0005, track_gravity_sigma=0.15,
                         track_max_height_error=0.06, track_max_gravity_error=0.8,
                         rewards=rewards)
    elif task == "pushup":
        cfg = TaskConfig(task="pushup", episode_seconds=14.0, gait_period=2.2, full_action_scale=0.3,
                         zero_command_prob=1.0, init_states=(("fours", 0.3), ("reference", 0.7)),
                         init_joint_noise=0.03, init_base_velocity=0.02, init_base_angvel=0.05,
                         push_velocity=0.0, track_grace=0.6, min_base_height=0.07,
                         track_pose_sigma=0.5, track_height_sigma=1e-4, track_gravity_sigma=0.1,
                         track_max_height_error=0.04, track_max_gravity_error=0.5,
                         rewards=dict(PUSHUP_REWARDS))
    elif task == "knuckle_walk":
        # Starts: mostly on all fours; some standing, so it learns to go down onto its hands (the skill controller
        # switches to it from standing). Commands slower than walk's (an estimate of what a trot on all fours
        # reaches at this size, not measured).
        cfg = TaskConfig(task="knuckle_walk", gait_period=0.6, vx_range=(-0.08, 0.2), vy_range=(-0.05, 0.05),
                         init_states=(("fours", 0.8), ("walk_ready", 0.2)), rewards=dict(KNUCKLE_REWARDS))
    else:
        raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
    cfg = dataclasses.replace(cfg, **overrides)
    if task == "walk" and cfg.terrain != "flat" and "rewards" not in overrides:
        # A stable shuffle on compliant ground must not outscore commanded walking.
        cfg.rewards = {**cfg.rewards, "tracking_lin_vel": 5.0, "contact_phase": 1.0}
    return cfg


# ---------------------------------------------------------------------------------------------- fallen poses
def robot_like() -> dict:
    """TaskConfig overrides that make the CPU env behave like the robot as measured (2026-12-02/03): the servo fit and
    control loop of the standing tests, zeros off by up to 1 deg, and softer ground under the feet."""
    return dict(servo_kd=0.03, servo_kp=36.8, action_delay=(0.008, 0.016), target_filter=True, hardware_control=True,
                zero_error=math.radians(1.0), foot_solref=ROBOT_FOOT_SOLREF)


def stress_tuned() -> dict:
    """TaskConfig overrides chosen on the stress tests' development seeds (runs/stress_20261213/RESULTS.md), on top of
    robot_like() or the skating config. Simulation only: none of this is in the Pi runtime or the exported policies.
    The supply options act on the voltage read: on the fitted model's stiff 7.4 V rail they change nothing, and a rail
    that rests near the runtime's 6.6 V minimum is a low battery whatever holds it there.
    Run: runs/studio_policies.json has the actor distilled for smooth targets (run_smooth_20261213, RESULTS.md
    section 9.3) since 2026-12-13. It needs no Run target filters and is shown 1.1 times the speed asked for; the
    exported run_resilient_20261212 was tuned with run_yaw_filter .05, run_roll_filter .02, run_arm_filter .04.
    Pushes in Stand (RESULTS.md section 10): the arms brace from a tip rate of 0.6 rad/s (0.34 fitted), a single
    shove read at 0.325 m/s or more is walked or run off, and the hands catch from 0.56 m/s (0.43 from the front).
    The rise from all fours writes leg target reversals only past 2 degrees."""
    return dict(supply_reference=7.4, low_battery_a=5.5, run_brake=True, run_command_gain=1.1,
                walk_yaw_filter=.03, catch_graded=True, upper_filter=.04,
                state_filters=(("kick", "right_ankle", .015),), pose_yield=(.5, 0),
                stand_brace_rate=.6, stand_crouch=.3, catch_weakest=(.56, .43),
                stand_push_walk=(.325, .6, .6, .6, 1., 2., .3, .1, .26, 1.5),
                state_hold=tuple(("fours_up", part, .035) for part in ("ankle", "knee", "hip_pitch")))


def model_hash(m: mujoco.MjModel) -> str:
    """Identifies the robot model (geometry, masses, joints, keyframes) for caches. Rounded to 1e-9 first: the mesh-
    derived geom sizes and positions differ in their last bits between machines (~2e-15 between an Arm and an
    x86 one), which must not make a reference made on one refused on the other (+ 0.0: -0.0 becomes 0.0)."""
    parts = [m.body_mass, m.body_pos, m.body_quat, m.jnt_range, m.geom_type, m.geom_size, m.geom_pos,
             m.geom_quat, m.key_qpos, m.actuator_gainprm]
    collision_mesh = ((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    for mid in np.unique(m.geom_dataid[collision_mesh]):
        va, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        parts.extend((m.mesh_vert[va:va + nv], m.mesh_face[fa:fa + nf]))
    return hashlib.md5(b"".join(np.ascontiguousarray(np.round(p, 9) + 0.0).tobytes() for p in parts)).hexdigest()[:16]


def make_fallen_states(m: mujoco.MjModel, n: int = 2048, seed: int = 0) -> np.ndarray:
    """Poses of the robot lying on the floor: dropped from 30 cm in a random orientation with its servos holding
    random angles, until it comes to rest (landings propped up on its limbs, not really down, are left out).
    Returns (n, nq) qpos at x = y = 0."""
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    act_qpos = np.array([m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    walk_ready = m.key_qpos[m.key("walk_ready").id]
    out = []
    while len(out) < n:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = walk_ready
        quat = rng.normal(size=4)
        d.qpos[3:7] = quat / np.linalg.norm(quat)
        d.qpos[2] = 0.3
        targets = rng.uniform(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo))
        d.qpos[act_qpos] = targets
        d.ctrl[:] = targets
        for _ in range(int(2.0 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        w, x, y, z = d.qpos[3:7]
        down = 1 - 2 * (x * x + y * y) < 0.7 or d.qpos[2] < 0.10  # torso tilted past ~45 deg, or low
        if np.abs(d.qvel).max() < 0.05 and down:
            q = d.qpos.copy()
            q[0:2] = 0.0
            out.append(q)
    return np.array(out)


def fallen_states(m: mujoco.MjModel, cache_dir: Path) -> np.ndarray:
    """make_fallen_states, cached in cache_dir/fallen_states.npz until the model or this code changes (~30 s to make)."""
    return pose_bank(m, cache_dir, "fallen_states", make_fallen_states)


def make_squat_states(m: mujoco.MjModel) -> np.ndarray:
    """Squats the robot can hold on its feet alone: symmetric legs with the feet flat on the floor, the torso
    leaning forward 0-1.4 rad, every other part off the floor, the centre of mass inside the feet's footprint,
    and the pose held for 0.5 s by the servos (BAM model, kp as in TaskConfig) without moving. On its feet alone
    the robot cannot balance much lower than these (~14 cm torso height; sitting is ~7 cm), so getting up from
    the floor needs the hands or momentum to reach one; from there, standing is easy. Returns (n, nq) qpos."""
    import itertools

    d = mujoco.MjData(m)
    jq = lambda n: m.joint(n).qposadr[0]  # noqa: E731
    feet = [m.geom(f"{s}_foot_collision").id for s in ("left", "right")]
    others = [g for g in range(m.ngeom) if m.geom_contype[g] and g not in feet and m.geom(g).name != "floor"]
    ankle_lo, ankle_hi = m.jnt_range[m.joint("left_ankle").id]
    base = m.key_qpos[m.key("walk_ready").id]

    def corners(g):
        R, c, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
        return np.array([c + R @ (h * np.array(sg)) for sg in itertools.product((-1, 1), repeat=3)])

    def lowest(g):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            return corners(g)[:, 2].min()
        return d.geom_xpos[g][2] - m.geom_size[g][0]

    def inside_hull(p, pts, margin=0.005):
        """p inside the convex hull of pts (2D), at least `margin` from its edges."""
        pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
        cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])  # noqa: E731
        hull = []
        for seq in (pts, pts[::-1]):  # monotone chain: lower then upper hull
            half = []
            for q in seq:
                while len(half) >= 2 and cross(half[-2], half[-1], q) <= 0:
                    half.pop()
                half.append(q)
            hull += half[:-1]
        for a, b in zip(hull, hull[1:] + hull[:1]):
            edge = b - a
            if cross(a, b, p) / (np.linalg.norm(edge) + 1e-12) < margin:
                return False
        return True

    candidates = []
    # (hips and knees from the straight-leg zero pose since 2026-10-21: the grid was -1.5..0 and -1.8..0 when the
    # zero pose had the hip at -0.4 and the knee at -0.62 of today's; it now also reaches the knees-back stance)
    for pitch, hip, knee, arms in itertools.product(np.linspace(0, 1.4, 15), np.linspace(-1.9, 0.3, 23),
                                                    np.linspace(-2.0, 0.8, 29), (0.0, -1.2)):
        ankle = hip + pitch - knee  # foot level (model_builder convention, left-side signs)
        if not ankle_lo <= ankle <= ankle_hi:
            continue
        d.qpos[:] = base
        d.qpos[3:7] = [math.cos(pitch / 2), math.sin(pitch / 2), 0, 0]
        for sg, side in ((1, "left"), (-1, "right")):
            d.qpos[jq(f"{side}_hip_pitch")], d.qpos[jq(f"{side}_knee")] = sg * hip, sg * knee
            d.qpos[jq(f"{side}_ankle")], d.qpos[jq(f"{side}_shoulder_pitch")] = sg * ankle, sg * arms
        d.qpos[jq("neck_pitch")] = -min(pitch, 0.75)
        mujoco.mj_kinematics(m, d)
        d.qpos[2] -= min(lowest(g) for g in feet)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        if min(lowest(g) for g in others) < 0.0:
            continue
        sole = np.concatenate([corners(g) for g in feet])
        sole = sole[sole[:, 2] < sole[:, 2].min() + 1e-3][:, :2]  # the corners on the floor
        if len(sole) >= 3 and inside_hull(d.subtree_com[m.body("torso").id][:2], sole):
            candidates.append(d.qpos.copy())

    # Keep the poses the servos actually hold (BAM model at Harambot's gain, nominal robot).
    env = MicoWalkEnv(config=TaskConfig(randomize=False, obs_noise=0.0, push_velocity=0.0), _model=m)
    out = []
    for q in candidates:
        env.data.qpos[:], env.data.qvel[:] = q, 0.0
        env.targets = q[env.act_qpos].copy()
        env._set_ctrl()
        mujoco.mj_forward(env.model, env.data)
        for _ in range(int(0.5 / env.model.opt.timestep)):
            env._physics_step()
        R22 = env.data.xmat[env.torso_id][8]
        if abs(env.data.qpos[2] - q[2]) < 0.01 and R22 > math.cos(math.atan2(q[4], q[3]) * 2) - 0.1:
            out.append(q)
    return np.array(out)


# Knuckle-walking stance (task "knuckle_walk"), left-side signs as in scripts/getup_reference.py: torso leaning
# forward, legs crouched with the soles flat, arms nearly straight with the knuckles on the floor (make_fours_states
# solves for the shoulder angle that puts them there), head up as far as the neck goes. Picked from a search over
# leans of 0.5-1.4 rad, hips, knees and elbows, with the hands ahead of the feet, for the centre of mass furthest
# inside the footprint of hands and feet: 8.5 cm at a lean of 1.1 rad, as much as any lean up to 1.4 rad gives and
# more than a more upright one (6.7 cm at 0.9; 2026-10-20). Hip and knee from the straight-leg zero pose since
# 2026-10-21, the thigh and shin as searched (they were -1.8 and -1.2 when the zero pose had the thigh 22.8 deg forward
# and the knee bent 35.3 deg).
FOURS_LEAN, FOURS_HIP, FOURS_KNEE, FOURS_ELBOW, FOURS_NECK = 1.1, -2.2, -1.82, -0.1, -0.7


def make_fours_states(m: mujoco.MjModel) -> np.ndarray:
    """The knuckle-walking stance (FOURS_*): the soles flat on the floor, the shoulders turned until the knuckles
    touch it too, then held by the servos (BAM model at Harambot's gain, nominal robot) for 1.5 s to settle.
    Returns (1, nq) qpos at x = y = 0."""
    import itertools

    d = mujoco.MjData(m)
    jq = lambda n: m.joint(n).qposadr[0]  # noqa: E731
    feet = [m.geom(f"{s}_foot_collision").id for s in ("left", "right")]
    hands = [m.geom(f"{s}_hand_collision").id for s in ("left", "right")]
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))

    def lowest(geoms) -> float:  # boxes
        return min(float((d.geom_xmat[g].reshape(3, 3) @ (m.geom_size[g] * corners).T)[2].min() + d.geom_xpos[g][2])
                   for g in geoms)

    def place(shoulder: float) -> tuple[np.ndarray, float]:
        """The stance with this shoulder pitch, soles on the floor; and the height of the knuckles."""
        q = m.key_qpos[m.key("walk_ready").id].copy()
        q[0:2] = 0.0
        q[3:7] = [math.cos(FOURS_LEAN / 2), math.sin(FOURS_LEAN / 2), 0.0, 0.0]
        ankle = FOURS_HIP + FOURS_LEAN - FOURS_KNEE  # soles level (as in make_squat_states)
        for sg, side in ((1, "left"), (-1, "right")):
            for j, v in (("hip_pitch", FOURS_HIP), ("knee", FOURS_KNEE), ("ankle", ankle),
                         ("shoulder_pitch", shoulder), ("elbow", FOURS_ELBOW)):
                q[jq(f"{side}_{j}")] = sg * v
        q[jq("neck_pitch")] = FOURS_NECK
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        q[2] -= lowest(feet)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        return q, lowest(hands)

    # Bisection on the shoulder pitch: arms forward (-2.5) the knuckles are above the floor, back (-0.5) below it.
    lo, hi = -2.5, -0.5
    if not place(lo)[1] > 0 > place(hi)[1]:
        raise RuntimeError("knuckle-walking stance: no shoulder angle in [-2.5, -0.5] rad puts the hands on the floor")
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if place(mid)[1] > 0 else (lo, mid)
    q, _ = place(hi)

    env = MicoWalkEnv(config=TaskConfig(randomize=False, obs_noise=0.0, push_velocity=0.0), _model=m)
    env.data.qpos[:], env.data.qvel[:] = q, 0.0
    env.targets = q[env.act_qpos].copy()
    env._set_ctrl()
    mujoco.mj_forward(env.model, env.data)
    for _ in range(int(1.5 / env.model.opt.timestep)):
        env._physics_step()
    q = env.data.qpos.copy()
    q[0:2] = 0.0
    return q[None]


REFERENCE_SCRIPTS = {name: (f"scripts/skills_reference.py --task {name} --save" if name in (*MOTION_TASKS, "reverse_somersault") else f"scripts/{name}_reference.py --save") for name in REFERENCE_TASKS}


def load_reference(path: Path, m: mujoco.MjModel, model_id: str) -> tuple[np.ndarray, np.ndarray, str | None]:
    """A reference motion file (qpos per step, optional forward pitch turned): (qpos, turned, problem). `problem`
    says why it can't be used with this model (missing, made for another model: its `model_hash` differs, or,
    for files without one, its qpos size); then qpos is empty."""
    remake = f"run `uv run python {REFERENCE_SCRIPTS[path.stem.removesuffix('_reference')]}`"
    if not path.exists():
        return np.zeros((0, m.nq)), np.zeros(0), f"{path.name} is missing: {remake}"
    with np.load(path) as z:
        qpos = z["qpos"]
        turned = z["turned"] if "turned" in z else np.zeros(len(qpos))
        made_for = str(z["model_hash"]) if "model_hash" in z else None
    if made_for is not None and made_for != model_id:
        return np.zeros((0, m.nq)), np.zeros(0), f"{path.name} was made for another version of the robot: {remake}"
    if qpos.shape[1] != m.nq:
        return np.zeros((0, m.nq)), np.zeros(0), f"{path.name} has {qpos.shape[1]} qpos, the model {m.nq}: {remake}"
    return qpos, turned, None


def pose_bank(m: mujoco.MjModel, cache_dir: Path, name: str, make, key: str = "") -> np.ndarray:
    """make(m), cached in cache_dir/<name>.npz until the model (or `key`: the constants make depends on) changes."""
    path, h = cache_dir / f"{name}.npz", model_hash(m) + (f"-{hashlib.md5(key.encode()).hexdigest()[:8]}" if key else "")
    if path.exists():
        with np.load(path) as z:
            if str(z["model_hash"]) == h:
                return z["qpos"]
    qpos = make(m)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, qpos=qpos, model_hash=h)
    tmp.replace(path)
    return qpos


def collision_options(m: mujoco.MjModel) -> None:
    """Box-box contacts on MuJoCo's classic box-box collider (MULTICCD and NATIVECCD off), in both envs. The clearance
    policy's guard pairs (model_builder._add_guard_boxes) are box-box with the clearance as their margin, which MuJoCo
    Warp supports only so (with its defaults it refuses them), and the CPU env does the same, so both simulate the guard
    boxes alike. Nothing else of the robot collides box-to-box (its collision geoms touch only the floor)."""
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD | mujoco.mjtDisableBit.mjDSBL_NATIVECCD


def use_bam_servos(m: mujoco.MjModel, actuators) -> None:
    """Turn these position actuators into torque actuators driven by the BAM servo model (MicoWalkEnv sets their
    torque every physics step) and give their joints the motor's armature."""
    actuators = np.asarray(actuators)
    m.actuator_gaintype[actuators] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_gainprm[actuators] = 0.0
    m.actuator_gainprm[actuators, 0] = 1.0
    m.actuator_biastype[actuators] = mujoco.mjtBias.mjBIAS_NONE
    m.actuator_biasprm[actuators] = 0.0
    m.actuator_ctrllimited[actuators] = 0
    m.actuator_forcelimited[actuators] = 0
    m.dof_armature[m.jnt_dofadr[m.actuator_trnid[actuators, 0]]] = HD1910_M6["armature"]
    mujoco.mj_setConst(m, mujoco.MjData(m))


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


# ---------------------------------------------------------------------------------------------- environment
class MicoWalkEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    @property
    def fallen(self) -> np.ndarray:
        """Fallen poses (make_fallen_states), loaded or made on first use."""
        return self._bank("fallen_states", make_fallen_states)

    @property
    def squats(self) -> np.ndarray:
        """Squats the robot holds on its feet (make_squat_states), loaded or made on first use."""
        return self._bank("squat_states", make_squat_states)

    @property
    def run_states(self) -> tuple[np.ndarray, np.ndarray]:
        """(qpos, qvel) of running states recorded from the run policy (scripts/run_states.py), for "run" starts."""
        if "run_states" not in self._banks:
            m = mujoco.MjModel.from_xml_path(str(self._xml_path))
            collision_options(m)
            path = self._xml_path.parent / "run_states.npz"
            if not path.exists():
                raise RuntimeError(f"{path.name} is missing: python scripts/run_states.py --save")
            with np.load(path) as z:
                if str(z["model_hash"]) != model_hash(m):
                    raise RuntimeError(f"{path.name} was recorded on another model: python scripts/run_states.py --save")
                self._banks["run_states"] = (z["qpos"].copy(), z["qvel"].copy())
        return self._banks["run_states"]

    @property
    def fours(self) -> np.ndarray:
        """The knuckle-walking stance (make_fours_states, one pose), loaded or made on first use."""
        return self._bank("fours_states", make_fours_states,
                          key=repr((FOURS_LEAN, FOURS_HIP, FOURS_KNEE, FOURS_ELBOW, FOURS_NECK)))

    def _bank(self, name: str, make, key: str = "") -> np.ndarray:
        if name not in self._banks:
            # From the model as built, read again: self.model's actuators change after __init__ (use_bam_servos).
            m = mujoco.MjModel.from_xml_path(str(self._xml_path))
            collision_options(m)
            self._banks[name] = pose_bank(m, self._xml_path.parent, name, make, key)
        bank = self._banks[name]
        if hasattr(self, "ball_info") and bank.shape[1] == self.ball_info[1]:
            tail = self.data.qpos[self.ball_info[1]:]
            bank = self._banks[name] = np.column_stack([bank, np.tile(tail, (len(bank), 1))])
        return bank

    def __init__(
        self,
        render_mode: str | None = None,
        config: TaskConfig | None = None,
        xml_path: str | Path = SCENE_XML,
        stream_path: str | Path | None = None,
        stream_index: int = 0,
        _model: mujoco.MjModel | None = None,
    ):
        """stream_path/stream_index: publish this env's pose into a shared memory-mapped file so
        scripts/watch_training.py can draw every training env live (see `stream_row_size`)."""
        self.stream_path, self.stream_index, self._stream = stream_path, stream_index, None
        self.last_fall_time = 0.0
        # (reset() sets these again; set here too, as the pose banks step physics without a reset: make_fours_states)
        self.bus_current_a = self.command_peak_a = self.peak_a = 0.
        self._push_forces = np.empty((0, 2))
        self.render_mode = render_mode
        self.model = mujoco.MjModel.from_xml_path(str(xml_path)) if _model is None else copy.deepcopy(_model)
        collision_options(self.model)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.model_id = model_hash(m)  # of the model as built (before use_bam_servos changes its actuators)

        if (config or TaskConfig()).terrain != "flat":
            from mico.terrain import spec_for
            cfg = config or TaskConfig()
            self.model = m = spec_for(xml_path, cfg.terrain, cfg.terrain_extent).compile()
            collision_options(m)
            self.data = mujoco.MjData(m)
        self.terrain_kind = "flat"
        self.terrain_model = (config or TaskConfig()).terrain

        # Start poses and indices.
        self.keyframes = {m.key(i).name: m.key_qpos[i].copy() for i in range(m.nkey)}
        self.init_qpos = self.keyframes["walk_ready"]
        # The pose banks load (or are made) when first used (`fallen`, `squats`): most tasks start from neither.
        self._xml_path = Path(xml_path)
        self._banks = {} if _model is None else {n: np.zeros((1, m.nq)) for n in ("fallen_states", "squat_states",
                                                                                     "fours_states")}
        self.leg_qpos = np.array([m.joint(j).qposadr[0] for j in LEG_JOINTS])
        self.leg_qvel = np.array([m.joint(j).dofadr[0] for j in LEG_JOINTS])
        self.leg_act = np.array([m.actuator(j).id for j in LEG_JOINTS])
        self.act_ids = np.array([m.actuator(j).id for j in ACT_JOINTS])
        self.act_qpos = np.array([m.joint(j).qposadr[0] for j in ACT_JOINTS])
        self.act_qvel = np.array([m.joint(j).dofadr[0] for j in ACT_JOINTS])
        self.default_ctrl = np.array([self.init_qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] for a in range(m.nu)])
        self.default_leg = self.default_ctrl[self.leg_act].copy()
        self.default_act = self.default_ctrl[self.act_ids].copy()
        self.default_style = self.default_act[len(LEG_JOINTS) :].copy()
        self.ctrl_lo = m.actuator_ctrlrange[self.act_ids, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[self.act_ids, 1].copy()
        self.force_max = m.actuator_forcerange[self.act_ids, 1].copy()
        # Servo model (TaskConfig.servo): which of the actuated joints BAM drives (all of them).
        cfg0 = config or TaskConfig()
        self.servo = cfg0.servo
        self.bam_pos = np.arange(len(self.act_ids))  # in ACT_JOINTS order
        self.posact_pos = np.zeros(0, dtype=int)  # joints kept on MuJoCo position actuators (none)
        self.bam_act, self.bam_qpos, self.bam_dof = (self.act_ids[self.bam_pos], self.act_qpos[self.bam_pos],
                                                     self.act_qvel[self.bam_pos])
        if self.servo == "bam":
            use_bam_servos(m, self.bam_act)
            self.force_max[self.bam_pos] = stall_torque(cfg0.supply_voltage)
        elif self.servo != "position":
            raise ValueError(f"servo must be 'bam' or 'position', not {self.servo!r}")
        self.targets = np.zeros(len(ACT_JOINTS))  # servo position targets of the last action
        # (indices, targets, weight): servo targets blended over the policy's after each action (the skill
        # controller's scripted salute, mico/salute.py); None in training
        self.target_override = None
        self.support_monitor = None
        self.servo_gain = np.ones(len(self.bam_pos))  # randomised per servo
        self.servo_friction = np.ones(len(self.bam_pos))
        self.servo_damping = np.ones(len(self.bam_pos))
        self.zero_offset = np.zeros(len(ACT_JOINTS))  # what each servo reads more than its joint's angle (zero_error)
        self.hip_roll_idx = np.array([i for i, j in enumerate(LEG_JOINTS) if j.endswith("hip_roll")])
        self.guard = ClearanceGuard(m, ACT_JOINTS) if m.npair else None

        self.torso_id = m.body("torso").id
        self.robot_body_ids = np.flatnonzero(m.body_rootid == self.torso_id)
        self.floor_id = m.geom("floor").id
        from mico.terrain import floor_geoms, has_body, has_geom
        self.floor_ids = np.array([self.floor_id] + [m.geom(n).id for n in ('rough_floor', 'home_floor') if has_geom(m, n)]
                                  + floor_geoms(m))
        # The rough ground's caps follow the robot by whole periods (mico.terrain.cap_origin), before every physics step.
        self.cap_mocap = int(m.body_mocapid[m.body("cap_ground").id]) if has_body(m, "cap_ground") else None
        self.foot_geoms = np.array([m.geom(f"{s}_foot_collision").id for s in ("left", "right")])
        self.foot_sites = np.array([m.site(f"{s}_foot").id for s in ("left", "right")])
        self.hand_geoms = np.array([m.geom(f"{s}_hand_collision").id for s in ("left", "right")])
        # Where knuckle_walk measures slip: the foot sites, the hands' collision boxes (_contacts(hands=True) order).
        self._limb_points = ([(mujoco.mjtObj.mjOBJ_SITE, int(s)) for s in self.foot_sites]
                             + [(mujoco.mjtObj.mjOBJ_GEOM, int(g)) for g in self.hand_geoms])
        self.head_geom = m.geom("head_collision").id
        self.fatal_geoms = {m.geom(n).id for n in ("torso_collision", "backpack_collision") if has_geom(m, n)}
        self.fatal_geoms.add(self.head_geom)  # (scenes written before the backpack box have none)
        self.undesired_geoms = {
            m.geom(n).id
            for n in ("left_shin_collision", "right_shin_collision", "left_thigh_collision", "right_thigh_collision",
                      "left_hand_collision", "right_hand_collision")
        } | {  # the rest of the legs (2026-12-14; scenes written before then have none). The arms' new boxes
            # (shoulder, upper arm, forearm) touch the floor but count as nothing: a hand catch that brushes the
            # forearm stays a hand catch, and kind 4 stays the legs (scripts/eval_stand_catch.py: leg_contact).
            m.geom(n).id
            for n in (f"{s}_{p}_collision" for s in ("left", "right") for p in ("thigh_servos", "hip_yaw", "hip_yoke"))
            if has_geom(m, n)
        }
        self.gyro_adr = m.sensor_adr[m.sensor("imu_gyro").id]
        # What touching the floor means for each geom (see _contacts): 0 nothing, 1/2 left/right foot, 3 fatal
        # (torso, backpack, head), 4 undesired, 5/6 left/right hand (undesired, except on all fours).
        self._geom_kind = np.zeros(m.ngeom + 1, dtype=np.int64)  # last entry: contacts not involving the floor
        self._geom_kind[self.foot_geoms] = [1, 2]
        self._geom_kind[list(self.fatal_geoms)] = 3
        self._geom_kind[list(self.undesired_geoms)] = 4
        self._geom_kind[self.hand_geoms] = [5, 6]
        self.style_qpos = self.act_qpos[len(LEG_JOINTS) :]
        self._vel6 = np.zeros(6)
        self.base_height_target = float(self.init_qpos[2])
        d0 = mujoco.MjData(m)
        d0.qpos[:] = self.init_qpos
        mujoco.mj_kinematics(m, d0)
        self.foot_rest_z = d0.site_xpos[self.foot_sites, 2].copy()  # foot sites standing on the flat floor
        self._box_corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        self.sole_rest_z = self.sole_heights(d0)  # lowest corner of each foot's collision box, standing
        self.mean_vel_error = np.zeros(3)

        # Reference motions (getup, somersault): per step the qpos, servo angles, torso height, gravity in the torso
        # frame, forward pitch turned so far and velocity (finite differences); set_config picks the task's. One
        # made for another version of the robot is left out (`reference_problems`): its task can't be used.
        self.references, self.reference_problems = {}, {}
        for name in REFERENCE_TASKS:
            if _model is None:
                qpos, turned, problem = load_reference(Path(xml_path).parent / f"{name}_reference.npz", m, self.model_id)
            else:  # building a pose bank: no task needs them
                qpos, turned, problem = np.zeros((0, m.nq)), np.zeros(0), "not loaded (pose-bank helper env)"
            if problem:
                self.reference_problems[name] = problem
                qpos, turned = self.init_qpos[None].copy(), np.zeros(1)  # a placeholder: standing still
            d_ref = mujoco.MjData(m)
            act, height, gravity, feet_up, limbs = [], [], [], [], []
            for q in qpos:
                d_ref.qpos[:] = q
                mujoco.mj_kinematics(m, d_ref)
                act.append(q[self.act_qpos].copy())
                height.append(float(q[2]))
                ids = np.r_[self.foot_geoms, self.hand_geoms]
                limbs.append((d_ref.geom_xpos[ids] - q[:3]) @ d_ref.xmat[self.torso_id].reshape(3, 3))
                gravity.append(-d_ref.xmat[self.torso_id].reshape(3, 3)[2].copy())
                feet_up.append(d_ref.geom_xmat[self.foot_geoms].reshape(2, 3, 3)[:, :, 2].copy())  # soles' up axes
            dt = max(1, round(cfg0.ctrl_dt / m.opt.timestep)) * m.opt.timestep
            qvel = np.zeros((len(qpos), m.nv))
            for k in range(len(qpos) - 1):
                mujoco.mj_differentiatePos(m, qvel[k], dt, qpos[k], qpos[k + 1])
            roll_steps, intro_steps = len(qpos), 0
            if not problem:
                with np.load(Path(xml_path).parent / f"{name}_reference.npz") as z:
                    roll_steps = int(z["simulated_steps"]) if "simulated_steps" in z else len(qpos)
                    intro_steps = int(z["intro_steps"]) if "intro_steps" in z else 0
                    if not 0 <= intro_steps < len(qpos) - 1:
                        raise ValueError(f"Invalid intro_steps in {name}_reference.npz")
            self.references[name] = {"qpos": qpos, "act": np.array(act), "height": np.array(height),
                                     "gravity": np.array(gravity), "turned": np.asarray(turned, dtype=float),
                                     "qvel": qvel, "roll_steps": roll_steps, "feet_up": np.array(feet_up),
                                     "intro_steps": intro_steps, "limbs": np.array(limbs)}
        self.ref_t = 0.0  # time along the reference

        # Posture goals (0: walk_ready, 1: sit): servo angles, torso height and gravity in the torso frame.
        d = mujoco.MjData(m)
        self.goal_act, self.goal_height, self.goal_gravity = [], [], []
        for name in ("walk_ready", "sit"):
            d.qpos[:] = self.keyframes[name]
            mujoco.mj_kinematics(m, d)
            self.goal_act.append(d.qpos[self.act_qpos].copy())
            self.goal_height.append(float(d.qpos[2]))
            self.goal_gravity.append(-d.xmat[self.torso_id].reshape(3, 3)[2].copy())
        self.goal_act, self.goal_height, self.goal_gravity = map(np.array, (self.goal_act, self.goal_height, self.goal_gravity))

        # Nominal values for domain randomisation.
        self._nominal = {
            "friction": m.geom_friction[self.floor_id].copy(),
            "torso_mass": float(m.body_mass[self.torso_id]),
            "gainprm": m.actuator_gainprm.copy(),
            "biasprm": m.actuator_biasprm.copy(),
            "damping": m.dof_damping.copy(),
            "foot_solref": m.geom_solref[self.foot_geoms].copy(),
        }

        n = len(ACT_JOINTS)
        # Observation noise (see _obs): uniform +-level on gyro, gravity, joint positions and velocities.
        self._noise_idx = np.r_[0:6, 9 : 9 + 2 * n]
        self._noise_level = np.r_[[0.05] * 3, [0.03] * 3, [0.01] * n, [0.05] * n]
        self._obs_scale = np.r_[[0.25] * 3, [1.0] * 6, [1.0] * n, [0.05] * n, [1.0] * (n + 3)]
        self._obs_buf = np.zeros(OBS_DIM)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)

        self._renderer = None
        self._viewer = None
        self.command = np.zeros(3)
        self.goal = 0
        self.fixed_command: np.ndarray | None = None  # set by play scripts to override sampling
        self.body_control = None
        self.control_context = None
        self.plant = None  # mico/plant.py: a robot that differs from the fitted model (stress tests); attach after reset
        self.supply, self.duty_limit, self.volts = None, 1., 0.  # set at reset (mico/supply.py)
        self.fixed_goal: int | None = None  # set by play scripts / the skill controller to hold a posture goal
        self.set_config(config or TaskConfig())

    def set_gait_clock(self, enabled: bool) -> None:
        # MJX and the hardware exporter use these same scales. Keep the two slots
        # for checkpoint compatibility and the separate goal/progress input intact.
        self._obs_scale[-3:-1] = float(enabled)

    def set_config(self, cfg: TaskConfig) -> None:
        """Switch task (the skill controller does this between policies); takes effect immediately."""
        self.cfg = cfg
        self.set_gait_clock(cfg.task in GAIT_TASKS)
        self.n_substeps = max(1, round(cfg.ctrl_dt / self.model.opt.timestep))
        self.dt = self.n_substeps * self.model.opt.timestep
        self.max_steps = int(cfg.episode_seconds / self.dt)
        st, n = cfg.style, len(ACT_JOINTS)
        if cfg.full_action_scale is not None:
            self.action_scales = np.full(n, cfg.full_action_scale)
        else:
            self.action_scales = np.array([cfg.action_scale] * len(LEG_JOINTS) + [st.scale_arms] * len(ARM_JOINTS)
                                          + [st.scale_neck] * len(NECK_JOINTS))
        probs = np.array([p for _, p in cfg.init_states], dtype=float)
        self._init_names, self._init_probs = [name for name, _ in cfg.init_states], probs / probs.sum()
        ref_name = cfg.task if cfg.task in REFERENCE_TASKS else "getup"
        if cfg.task in self.references and ref_name in self.reference_problems:
            raise RuntimeError(f"task {cfg.task!r} needs its reference motion: {self.reference_problems[ref_name]}")
        ref = self.references[ref_name]
        self.ref_qpos, self.ref_act, self.ref_height = ref["qpos"], ref["act"], ref["height"]
        self.ref_gravity, self.ref_turned, self.ref_qvel = ref["gravity"], ref["turned"], ref["qvel"]
        self.ref_roll_steps, self.ref_feet_up = ref["roll_steps"], ref["feet_up"]
        self.ref_intro_steps = ref["intro_steps"]
        self.ref_limbs = ref["limbs"]
        if cfg.task == "knuckle_walk" and not hasattr(self, "fours_act"):
            # The stance: servo angles, torso height and gravity in the torso frame.
            q, d = self.fours[0], mujoco.MjData(self.model)
            d.qpos[:] = q
            mujoco.mj_kinematics(self.model, d)
            self.fours_act, self.fours_height = q[self.act_qpos].copy(), float(q[2])
            self.fours_gravity = -d.xmat[self.torso_id].reshape(3, 3)[2].copy()
        # getup from all fours: the time of the reference's pose nearest the stance.
        from_fours = "fours" in self._init_names and cfg.task in ("getup", "recovery")
        self.fours_ref_t = self.nearest_reference_time(self.fours[0]) if from_fours else 0.0
        # Air time and contacts of the limbs that step: the feet, and on all fours the hands.
        self.n_limbs = 4 if cfg.task in ("knuckle_walk", "pushup") else 2
        self.feet_air_time, self.last_contact = np.zeros(self.n_limbs), np.ones(self.n_limbs, dtype=bool)

    # ------------------------------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        m, d, rng, cfg = self.model, self.data, self.np_random, self.cfg
        mujoco.mj_resetData(m, d)
        self._push_forces = np.empty((0, 2))
        self.servo_gain[:], self.servo_friction[:], self.servo_damping[:] = 1.0, 1.0, 1.0
        if cfg.randomize:
            self._randomize()
        self.zero_offset = (rng.uniform(-cfg.zero_error, cfg.zero_error, size=len(ACT_JOINTS)) if cfg.zero_error > 0
                            else np.zeros(len(ACT_JOINTS)))
        m.geom_solref[self.foot_geoms] = self._nominal["foot_solref"]
        if cfg.foot_solref[1] > 0:
            m.geom_solref[self.foot_geoms, 0] = rng.uniform(*cfg.foot_solref)
        self.mean_vel_error = np.zeros(3)

        from mico.terrain import apply as apply_terrain
        apply_terrain(self, cfg.terrain)

        start = self._init_names[rng.choice(len(self._init_names), p=self._init_probs)]
        yaw = rng.uniform(-np.pi, np.pi)
        yaw_quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        # getup from standing: at the end of its reference (stay up), from all fours at its all-fours point;
        # somersault: at the start of its
        self.ref_t = (self.ref_duration if start == "walk_ready" and cfg.task in ("getup", "recovery") else
                      self.fours_ref_t if start == "fours" and cfg.task in ("getup", "recovery") else 0.0)
        if start in ("reference", "roll"):
            k = int(rng.integers(len(self.ref_qpos) if start == "reference" else self.ref_roll_steps))
            self.ref_t = k * self.dt
            d.qpos[:] = self.ref_qpos[k]
            d.qpos[0:2] = 0.0
            d.qpos[3:7] = quat_mul(yaw_quat, d.qpos[3:7])
            d.qpos[self.act_qpos] += rng.uniform(-0.05, 0.05, size=len(self.act_qpos))
            if cfg.task in RESIDUAL_TASKS:  # reference starts move as the reference does
                d.qvel[:] = self.ref_qvel[k]
                c, s_ = math.cos(yaw), math.sin(yaw)
                d.qvel[0:2] = c * d.qvel[0] - s_ * d.qvel[1], s_ * d.qvel[0] + c * d.qvel[1]  # world frame
        elif start == "run":  # a running state: pose and velocities as recorded, turned to the start heading
            qp, qv = self.run_states
            k = int(rng.integers(len(qp)))
            d.qpos[:], d.qvel[:] = qp[k], qv[k]
            d.qpos[0:2] = 0.0
            d.qpos[3:7] = quat_mul(yaw_quat, d.qpos[3:7])
            c, s_ = math.cos(yaw), math.sin(yaw)
            d.qvel[0:2] = c * qv[k][0] - s_ * qv[k][1], s_ * qv[k][0] + c * qv[k][1]  # world frame; angular is local
        elif start in ("fallen", "squat"):
            bank = self.fallen if start == "fallen" else self.squats
            d.qpos[:] = bank[rng.integers(len(bank))]
            d.qpos[3:7] = quat_mul(yaw_quat, d.qpos[3:7])  # turned about the vertical
        else:
            d.qpos[:] = self.fours[0] if start == "fours" else self.keyframes[start]
            d.qpos[3:7] = quat_mul(yaw_quat, d.qpos[3:7])
            d.qpos[self.act_qpos] += rng.uniform(-cfg.init_joint_noise, cfg.init_joint_noise, size=len(self.act_qpos))
            d.qvel[0:2] = rng.uniform(-cfg.init_base_velocity, cfg.init_base_velocity, size=2)
            d.qvel[3:6] = rng.uniform(-cfg.init_base_angvel, cfg.init_base_angvel, size=3)
        d.qpos[self.act_qpos] = np.clip(d.qpos[self.act_qpos], self.ctrl_lo, self.ctrl_hi)
        if cfg.terrain_random_starts and self.terrain_kind == "rough":
            from mico.terrain import RELIEF, START_RADIUS
            angle = rng.uniform(-np.pi, np.pi)
            radius = rng.uniform(*START_RADIUS)
            d.qpos[:2] = radius * np.array([np.cos(angle), np.sin(angle)])
            d.qpos[2] += RELIEF  # start above the highest local contact, then settle physically
        if cfg.terrain_random_starts and self.terrain_kind == "home":
            from mico.terrain import HOME_START_LIFT, HOME_START_RADIUS
            angle, radius = rng.uniform(-np.pi, np.pi), HOME_START_RADIUS * np.sqrt(rng.uniform())
            d.qpos[:2] = radius * np.array([np.cos(angle), np.sin(angle)])
            d.qpos[2] += HOME_START_LIFT
        if self.terrain_kind == "tiled":
            from mico.terrain import LIPPAGE, TILE_TOP
            d.qpos[2] += TILE_TOP + LIPPAGE[1]  # the tiles stand on the plane; drop onto them and settle
        self.targets = d.qpos[self.act_qpos] + self.zero_offset  # servos start by holding the start pose
        self.body_control = self.control_context = None
        self.plant = None
        self.supply, self.duty_limit, self.volts = None, 1., float(cfg.supply_voltage)
        if cfg.supply_reference > 0:
            from mico.supply import SupplyGuard
            self.supply = SupplyGuard(cfg.supply_reference, low_battery_a=cfg.low_battery_a)
        self.current_policy = None
        self.skating_role = None
        self.bus_current_a = self.command_peak_a = self.peak_a = 0.
        if cfg.hardware_control and cfg.target_filter:
            from mico.hardware_control import BodyControl, encoder, make_stand_pose
            pose = {"walk_ready": self.default_act, "sit": self.goal_act[1]}.get(start, self.targets)
            self.body_control = BodyControl(m, pose, self.targets, self.dt)
            filters = {}
            for state, part, value in (("run", "hip_yaw", cfg.run_yaw_filter), ("run", "hip_roll", cfg.run_roll_filter),
                                       ("run", ("shoulder_pitch", "shoulder_roll", "elbow"), cfg.run_arm_filter),
                                       ("walk", "hip_yaw", cfg.walk_yaw_filter), *cfg.state_filters):
                if value > 0:
                    seconds = filters.setdefault(state, np.zeros(len(ACT_JOINTS)))
                    seconds[[i for i, name in enumerate(ACT_JOINTS) if name.endswith(part)]] = value
            for state, seconds in filters.items():
                self.body_control.blend[state] = np.where(seconds > 0,
                                                          -np.expm1(-self.dt / np.maximum(seconds, 1e-9)), 1.)
            for state, part, band in cfg.state_play:
                half = self.body_control.play.setdefault(state, np.zeros(len(ACT_JOINTS)))
                half[[i for i, name in enumerate(ACT_JOINTS) if name.endswith(part)]] = band / 2
            for state, part, band in cfg.state_hold:
                wait = self.body_control.hold.setdefault(state, np.zeros(len(ACT_JOINTS)))
                wait[[i for i, name in enumerate(ACT_JOINTS) if name.endswith(part)]] = band
            self.body_control.hold_upright = dict(cfg.hold_upright)
            if cfg.catch_graded:
                from mico.stand_catch import StandCatch
                self.body_control.stand_catch = StandCatch(graded=True)
                if cfg.catch_weakest:
                    pair = cfg.catch_weakest if isinstance(cfg.catch_weakest, (tuple, list)) else (cfg.catch_weakest,) * 2
                    self.body_control.stand_catch.WEAKEST, self.body_control.stand_catch.WEAKEST_BACK = map(float, pair)
            self.body_control.stand_pose = make_stand_pose(self)
            self.targets = encoder(pose)
        self._held_targets, self._held_step, self.delay_substeps = self.targets.copy(), -1, 0
        if cfg.action_delay[1] > 0:
            self.delay_substeps = min(self.n_substeps, int(round(rng.uniform(*cfg.action_delay) / m.opt.timestep)))
        if self.guard is not None:
            self.guard.reset(self.targets)
        if self.terrain_kind == "obstacles":
            from mico.terrain import place_blocks
            place_blocks(self, yaw)
        if self.terrain_kind == "tiled":
            from mico.terrain import place_rugs
            place_rugs(self)
        if self.cap_mocap is not None:
            self._follow_caps()
        self._set_ctrl()
        if self.servo == "bam":
            d.ctrl[self.bam_act] = 0.0  # torques come with the first physics step
            m.dof_frictionloss[self.bam_dof] = HD1910_M6["friction_base"]
        mujoco.mj_forward(m, d)

        self.step_count = 0
        self._target_delta = np.zeros_like(self.targets)
        self.last_action = np.zeros(self.action_space.shape)
        self.feet_air_time = np.zeros(self.n_limbs)
        self.last_contact = np.ones(self.n_limbs, dtype=bool)
        self.phase = self._pushup_phase() if cfg.task in CYCLIC_TASKS else rng.uniform(0, 1)
        self._sample_command()
        if start == "run" and self.fixed_command is None:
            self.command = np.array([rng.choice(cfg.run_stop_commands), 0.0, 0.0])
        self.goal = 0  # the posture goal input is 0 for the other tasks
        self.pitch = self._pitch()
        # somersault: forward pitch rotation so far (rad); a start inside the reference is as far round as it
        self.rotation = float(self.ref_turned[self._ref_index()]) if start in ("reference", "roll") else 0.0
        if cfg.task == "posture":
            self.goal = int(rng.integers(2)) if self.fixed_goal is None else self.fixed_goal
        self.style_ref = self.style_reference()
        self.next_resample = self._rand_time(cfg.resample_seconds)
        self.next_push = self._rand_time(cfg.push_interval)
        self.next_goal = self._rand_time(cfg.goal_seconds)
        self.episode_terms: dict[str, float] = {}
        self._publish()
        return self._obs(), {}

    @property
    def ref_duration(self) -> float:
        return (len(self.ref_qpos) - 1) * self.dt

    @property
    def ref_cycle_duration(self) -> float:
        return self.ref_duration - self.ref_intro_steps * self.dt

    def _pushup_phase(self) -> float:
        intro = self.ref_intro_steps * self.dt
        return (self.ref_t / intro - 1 if self.ref_t < intro else
                ((self.ref_t - intro) / self.ref_cycle_duration) % 1.)

    def restart_reference(self) -> None:
        """Get-up reference from its start (the skill controller, when the robot goes down)."""
        self.ref_t = 0.0
        if self.cfg.task in CYCLIC_TASKS:
            self.phase = self._pushup_phase()

    def nearest_reference_time(self, qpos: np.ndarray | None = None) -> float:
        """Time of the reference's pose nearest the robot's, or `qpos` (servo angles, torso tilt as in the tracking
        rewards): the skill controller starts the get-up from there when the robot is on all fours."""
        if qpos is None:
            act = self.data.qpos[self.act_qpos] if self.body_control is None else self.body_control.q
            up = self._base_rotation()[2]
        else:
            d = mujoco.MjData(self.model)
            d.qpos[:] = qpos
            mujoco.mj_kinematics(self.model, d)
            act, up = qpos[self.act_qpos], d.xmat[self.torso_id].reshape(3, 3)[2]
        pose_err = self.ref_act - act
        gravity_err = self.ref_gravity + up
        cost = (np.sum(pose_err**2, axis=1) / self.cfg.track_pose_sigma
                + np.sum(gravity_err**2, axis=1) / self.cfg.track_gravity_sigma)
        return float(np.argmin(cost)) * self.dt

    def _ref_index(self, ahead: int = 0) -> int:
        k = int(round(self.ref_t / self.dt)) + ahead
        if self.cfg.task in CYCLIC_TASKS and k >= self.ref_intro_steps:
            return self.ref_intro_steps + (k - self.ref_intro_steps) % (len(self.ref_qpos) - self.ref_intro_steps - 1)
        return min(k, len(self.ref_qpos) - 1)

    def apply_action(self, action) -> np.ndarray:
        """Servo targets for an action (also used by the skill controller); returns the clipped action."""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self._held_step != self.step_count:  # the targets written last step (apply_action may run twice a step)
            self._held_targets, self._held_step = self.targets.copy(), self.step_count
        if self.cfg.task in ("walk", "run"):
            self.style_ref = self.style_reference()
        self.targets = np.clip(self._action_base() + action * self.action_scales, self.ctrl_lo, self.ctrl_hi)
        if self.target_override is not None:
            idx, values, w = self.target_override
            self.targets[idx] = np.clip((1 - w) * self.targets[idx] + w * np.asarray(values), self.ctrl_lo[idx],
                                        self.ctrl_hi[idx])
        if self.cfg.clearance_guard and self.guard is not None:
            self.targets = self.guard.filter(self.targets)
        if self.cfg.target_filter and self.body_control is None:
            self.targets = np.clip(runtime_limit_targets(np, self._held_targets, self.targets, self.command, self.dt,
                                                         self.cfg.task == "walk"), self.ctrl_lo, self.ctrl_hi)
        if self.body_control is None and self.cfg.upper_filter > 0:
            delta = self.targets - self._held_targets
            delta[UPPER_FILTERED] *= -math.expm1(-self.dt / self.cfg.upper_filter)
            self.targets = np.clip(self._held_targets + delta, self.ctrl_lo, self.ctrl_hi)
        self._set_ctrl()
        return action

    def _set_ctrl(self) -> None:
        """Position actuators get their targets; BAM servos get torques in _physics_step."""
        if self.servo == "bam":
            self.data.ctrl[self.act_ids[self.posact_pos]] = self.targets[self.posact_pos]
        else:
            self.data.ctrl[self.act_ids] = self.targets

    def push(self, impulse_per_kg) -> None:
        """Queue a horizontal world-frame impulse at the chest. Only MuJoCo changes motion."""
        strength = np.asarray(impulse_per_kg, dtype=float)
        if strength.shape != (2,) or not np.isfinite(strength).all():
            raise ValueError("A push needs two finite horizontal components")
        # Integrate a half sine over each physics interval, including both endpoints.
        dt = self.model.opt.timestep
        n = max(1, round(PUSH_SECONDS / dt))
        weights = -.5 * np.diff(np.cos(np.linspace(0., np.pi, n + 1)))
        mass = self.model.body_mass[self.robot_body_ids].sum()  # excludes the ball and obstacles
        forces = weights[:, None] * (mass / dt) * strength
        forces[:len(self._push_forces)] += self._push_forces
        self._push_forces = forces

    def _step_with_push(self) -> None:
        d, torso = self.data, self.torso_id
        force = np.array([*self._push_forces[0], 0.])
        self._push_forces = self._push_forces[1:]
        # xfrc_applied acts at the body's COM. Include the moment of the chest
        # contact as the torso rotates, preserving other externally applied loads.
        chest = d.xpos[torso] + PUSH_HEIGHT * self._base_rotation()[:, 2]
        wrench = d.xfrc_applied[torso]
        previous = wrench.copy()
        try:
            wrench[:3] += force
            wrench[3:] += np.cross(chest - d.xipos[torso], force)
            mujoco.mj_step(self.model, d)
        finally:
            wrench[:] = previous

    def _follow_caps(self) -> None:
        from mico.terrain import cap_origin
        self.data.mocap_pos[self.cap_mocap, :2] = cap_origin(self.data.qpos[:2])

    def _physics_step(self) -> None:
        """One MuJoCo step, with the BAM servo torques and frictions updated first (bam.mujoco.MujocoController:
        the external torque and the motor torque are those of the previous step)."""
        m, d = self.model, self.data
        if self.cap_mocap is not None:
            self._follow_caps()
        if self.servo == "bam":
            dq = d.qvel[self.bam_dof]
            if self.plant is None:
                torque = motor_torque(np, self.targets[self.bam_pos],
                                      d.qpos[self.bam_qpos] + self.zero_offset[self.bam_pos],
                                      dq, self.cfg.servo_kp * self.servo_gain, self.cfg.supply_voltage,
                                      kd=self.cfg.servo_kd, duty_limit=self.duty_limit)
                self.bus_current_a = float(supply_current(np, torque, dq, self.cfg.supply_voltage))
            else:
                torque, self.bus_current_a = self.plant.drive(
                    self, self.targets[self.bam_pos], d.qpos[self.bam_qpos] + self.zero_offset[self.bam_pos], dq)
            d.ctrl[self.bam_act] = torque
            self.command_peak_a = max(self.command_peak_a, self.bus_current_a)
            self.peak_a = max(self.peak_a, self.bus_current_a)
            external = -d.qfrc_bias[self.bam_dof] + d.qfrc_constraint[self.bam_dof] - self._joint_friction_force()
            frictionloss, damping = friction(np, d.qfrc_actuator[self.bam_dof], external, dq)
            m.dof_frictionloss[self.bam_dof] = frictionloss * self.servo_friction
            m.dof_damping[self.bam_dof] = damping * self.servo_damping
        if len(self._push_forces):
            self._step_with_push()
        else:
            mujoco.mj_step(m, d)
        if self.plant is not None:
            self.plant.after_step(self)
        if self.support_monitor is not None:
            self.support_monitor.check_substep()

    def imu(self):
        """Gyro and gravity in the torso frame, as the controller reads them."""
        if self.plant is not None:
            return self.plant.imu(self)
        return self.data.sensordata[self.gyro_adr:self.gyro_adr + 3], -self._base_rotation()[2]

    def _joint_friction_force(self) -> np.ndarray:
        """Force of each BAM joint's own friction constraint (part of qfrc_constraint, not an external load)."""
        d = self.data
        force = np.zeros(self.model.nv)
        rows = d.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
        np.add.at(force, d.efc_id[rows], d.efc_force[rows])
        return force[self.bam_dof]

    def _action_base(self) -> np.ndarray:
        """Servo targets of a zero action: walk, the gait's style reference; posture, the goal keyframe (from
        walk_ready, sitting needs ~1.7 rad at the hips and ankles, which PPO never found); somersault, the
        reference's servo angles at the end of this step (played alone, they go round and land; a policy acting
        around walk_ready never learned the roll from standing: 2026-10-20); knuckle_walk, the stance; else
        walk_ready."""
        if self.cfg.task in ("walk", "run"):
            return np.concatenate([self.default_leg, self.style_reference()])
        if self.cfg.task in RESIDUAL_TASKS:
            return self.ref_act[self._ref_index(ahead=1)]
        if self.cfg.task == "knuckle_walk":
            return self.fours_act
        return self.goal_act[self.goal] if self.cfg.task == "posture" else self.default_act

    def action_for_ctrl(self) -> np.ndarray:
        """The action that gives the current servo targets in this task (for switching policies smoothly)."""
        # Controller.targets is the policy output. The Pi filters it later in Robot._run.
        targets = self.targets if self.body_control is None else self.body_control.raw
        return np.clip((targets - self._action_base()) / self.action_scales, -1.0, 1.0)

    def step(self, action, *, advance_phase=True):
        m, d, cfg = self.model, self.data, self.cfg
        action = self.apply_action(action)
        # One supply reading per control step, as the runtime's status read. The stress plant also applies the
        # runtime's low-voltage rule to it.
        self.volts = volts = cfg.supply_voltage if self.plant is None else self.plant.voltage(self.data.time)
        if self.supply is not None:
            self.duty_limit = self.supply.update(
                volts, self.current_policy.estimated if self.current_policy is not None else 0.)
        if self.body_control is not None:
            # Commit the command once per tick, never during an action preview.
            from mico.hardware_control import encoder
            ctrl = self.body_control
            if self.control_context is None:
                state = ctrl.single_state(cfg.task, self.command, self.goal)
                applied, command, stopping = state, self.command if cfg.task == "walk" else None, False
                if state == "stand":
                    advance_phase = False
            else:
                applied, state, command, stopping = self.control_context
            written = ctrl.apply(self.targets, *self.imu(), volts, applied_state=applied, state=state,
                                 walk_command=command, run_stopping=stopping, phase=self.phase,
                                 recovery_time=self.ref_t if cfg.task == "recovery" else None)
            if ctrl.walk_recovery.active:
                self.phase = 0.
                advance_phase = False
            self.targets = encoder(np.clip(written, self.ctrl_lo, self.ctrl_hi))
            self._set_ctrl()
        if self.servo == "bam" and (self.body_control is not None or self.skating_role is not None):
            from mico.current_policy import CurrentPolicy
            from mico.hardware_control import encoder
            if self.current_policy is None:
                self.current_policy = CurrentPolicy()
            ctrl = self.body_control
            measured = ctrl.q if ctrl is not None else encoder(d.qpos[self.act_qpos] + self.zero_offset)
            bracing = ctrl is not None and (ctrl.walk_recovery.active or
                                           (ctrl.stand_catch is not None and ctrl.stand_catch.bearing is not None))
            limited = self.current_policy.apply(self.skating_role or cfg.task, self.targets,
                                                self._held_targets, measured, cfg, bracing,
                                                volts=None if self.plant is None else volts,
                                                duty_limit=self.duty_limit,
                                                budget=None if self.supply is None else
                                                self.supply.brace_budget_a if bracing else self.supply.budget_a)
            if self.current_policy.limited:
                self.targets = limited
                if ctrl is not None:
                    self.targets = ctrl.previous = encoder(limited)
                self._set_ctrl()
        self.command_peak_a = 0.
        if self.plant is not None:
            self.delay_substeps = self.plant.delay_substeps(self)
        if self.delay_substeps:  # the previous targets stay in force for the first part of the step
            new, self.targets = self.targets, self._held_targets
            self._set_ctrl()
            for i in range(self.n_substeps):
                if i == self.delay_substeps:
                    self.targets = new
                    self._set_ctrl()
                self._physics_step()
            self.targets = new
            self._set_ctrl()
        else:
            for _ in range(self.n_substeps):
                self._physics_step()

        if self.body_control is not None:
            noise = 0. if self.plant is None else self.plant.encoder_error(len(self.act_qpos))
            self.body_control.feedback(d.qpos[self.act_qpos] + self.zero_offset + noise)
        self.step_count += 1
        self.ref_t += self.dt
        t = self.step_count * self.dt
        if advance_phase:
            self.phase = (self._pushup_phase() if cfg.task in CYCLIC_TASKS else
                          (self.phase + self.dt / cfg.gait_period) % 1.0)
        if t >= self.next_resample:
            self._sample_command()
            self.next_resample = t + self._rand_time(cfg.resample_seconds)
        if cfg.randomize and cfg.push_velocity > 0 and t >= self.next_push:
            d.qvel[0:2] += self.np_random.uniform(-cfg.push_velocity, cfg.push_velocity, size=2)
            self.next_push = t + self._rand_time(cfg.push_interval)
        if cfg.task == "posture" and t >= self.next_goal:
            self.goal = 1 - self.goal if self.fixed_goal is None else self.fixed_goal
            self.next_goal = t + self._rand_time(cfg.goal_seconds)

        contact, fatal, undesired, head = self._contacts(hands=cfg.task in ("knuckle_walk", "pushup"))
        if cfg.task == "pushup":
            terms, strayed = self._pushup_terms(action, contact, undesired)
            terminated = fatal or d.qpos[2] < cfg.min_base_height or (strayed and self.ref_t > cfg.track_grace)
        elif cfg.task in ROLL_TASKS:
            terms, terminated = self._somersault_terms(action)
        elif cfg.task in MOTION_TASKS:
            terms, strayed = self._motion_terms(action, contact)
            terminated = head or (strayed and self.ref_t > cfg.track_grace)
        elif cfg.task in ("walk", "run"):
            terms = self._walk_terms(action, contact, undesired)
            terminated = fatal or self._fallen()
        elif cfg.task == "knuckle_walk":
            terms = self._knuckle_terms(action, contact, undesired)
            terminated = fatal or self.data.qpos[2] < cfg.min_base_height
        elif cfg.task == "getup":
            terms, strayed = self._getup_terms(action)
            terminated = strayed and self.ref_t > cfg.track_grace
        else:
            terms = self._posture_terms(action)
            terminated = head or self._base_rotation()[2, 2] < cfg.posture_tilt_cos
        # Count actual writes, including the reference, joint limits and any
        # filtering. Previewing an action must not advance the history.
        if "target_jitter" in cfg.rewards:
            delta = self.targets - self._held_targets
            terms["target_jitter"] = (float(target_jitter(np, delta, self._target_delta, self.dt))
                                      if self.step_count >= 3 else 0.)
            self._target_delta = delta
        if terminated:
            terms["termination"] = 1.0
            self.last_fall_time = time.time()
        reward = float(sum(cfg.rewards[k] * v for k, v in terms.items()))
        for k, v in terms.items():
            self.episode_terms[k] = self.episode_terms.get(k, 0.0) + cfg.rewards[k] * v
        if self.servo == "bam":
            cost = float(current_reward(np, self.command_peak_a))
            self.episode_terms["current"] = self.episode_terms.get("current", 0.) + cost
            reward += cost

        self.last_action = action
        truncated = self.step_count >= self.max_steps
        info = {}
        if terminated or truncated:
            info["episode_terms"] = dict(self.episode_terms)
        self._publish()
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------------------------------
    def _publish(self):
        if self.stream_path is None:
            return
        if self._stream is None:
            self._stream = np.memmap(self.stream_path, dtype=np.float64, mode="r+").reshape(-1, stream_row_size(self.model.nq))
        nq = self.model.nq
        row = self._stream[self.stream_index]
        row[:nq] = self.data.qpos
        row[nq : nq + 3] = self.command
        row[nq + 3] = self.step_count * self.dt
        row[nq + 4] = self.last_fall_time

    def style_reference(self) -> np.ndarray:
        """Cute target pose for arms and neck (STYLE_JOINTS order) at the current phase."""
        st = self.cfg.style
        cx, cy, cz = self.command.tolist()
        s1 = math.sin(2 * math.pi * self.phase)  # once per stride
        s2 = math.sin(4 * math.pi * self.phase)  # once per step
        speed = min(max(math.hypot(cx, cy) / st.full_speed, 0.0), 1.0)
        speed = max(speed, 0.5 * min(1.0, abs(cz) / 0.6))  # turning in place also swings a bit
        swing = st.arm_swing_idle + (st.arm_swing_walk - st.arm_swing_idle) * speed
        ref = self.default_style.copy()
        for k, side_sign in ((0, 1.0), (3, -1.0)):  # left, right blocks of ARM_JOINTS
            # Shoulder axes are mirrored, so the same angle swings the arms in opposite directions:
            # the left arm comes forward while the right leg swings forward (left stance, s1 > 0).
            ref[k] += -swing * s1
            ref[k + 1] += side_sign * (st.arm_out + st.arm_flap * s2 * speed)
            ref[k + 2] += -side_sign * st.elbow_bounce * 0.5 * (1 + s2) * speed
        n = len(ARM_JOINTS)
        ref[n + 0] += min(max(st.head_turn * cz, -0.6), 0.6)  # neck yaw: look into the turn
        ref[n + 1] += -st.head_look_up + st.head_nod * s2 * speed  # neck pitch (negative = nose up)
        ref[n + 2] += st.head_bob * s1 * speed  # neck roll
        return ref

    def _rand_time(self, rng_range):
        return float(self.np_random.uniform(*rng_range))

    def _sample_command(self):
        if self.fixed_command is not None:
            self.command = np.asarray(self.fixed_command, dtype=float)
            return
        rng, cfg = self.np_random, self.cfg
        if rng.uniform() < cfg.zero_command_prob:
            self.command = np.zeros(3)
        else:
            self.command = np.array([rng.uniform(*cfg.vx_range), rng.uniform(*cfg.vy_range), rng.uniform(*cfg.wz_range)])

    def _randomize(self):
        m, rng, nom, cfg = self.model, self.np_random, self._nominal, self.cfg
        m.geom_friction[self.floor_ids, 0] = rng.uniform(*cfg.friction_range)
        m.body_mass[self.torso_id] = nom["torso_mass"] * rng.uniform(*cfg.torso_mass_scale)
        kp_scale = rng.uniform(*cfg.kp_scale, size=m.nu)
        positional = np.ones(m.nu, dtype=bool)
        if self.servo == "bam":
            positional[self.bam_act] = False  # BAM servos: the firmware gain instead
            self.servo_gain = kp_scale[self.bam_act]
            self.servo_friction = rng.uniform(*cfg.friction_scale, size=len(self.bam_pos))
        m.actuator_gainprm[positional, 0] = nom["gainprm"][positional, 0] * kp_scale[positional]
        m.actuator_biasprm[positional, 1] = nom["biasprm"][positional, 1] * kp_scale[positional]
        damping_scale = rng.uniform(*cfg.damping_scale, size=m.nv - 6)
        m.dof_damping[6:] = nom["damping"][6:] * damping_scale
        self.servo_damping = damping_scale[self.bam_dof - 6]

    def _base_rotation(self) -> np.ndarray:
        return self.data.xmat[self.torso_id].reshape(3, 3)

    def _obs(self) -> np.ndarray:
        d, n = self.data, len(ACT_JOINTS)
        o = self._obs_buf
        o[0:3], o[3:6] = self.imu()  # gravity in the body frame, R.T @ (0, 0, -1)
        o[6:9] = self.command * (4.0, 4.0, 1.0)
        o[9 : 9 + n] = d.qpos[self.act_qpos] + self.zero_offset - self.default_act
        o[9 + n : 9 + 2 * n] = d.qvel[self.act_qvel]
        if self.body_control is not None:
            ctrl = self.body_control
            q, dq = (ctrl.q, ctrl.dq) if ctrl.stand_pose is None else ctrl.stand_pose.observed(ctrl.q, ctrl.dq)
            o[9 : 9 + n] = q - self.default_act
            o[9 + n : 9 + 2 * n] = dq
        o[9 + 2 * n : 9 + 3 * n] = self.last_action
        o[-3:-1] = math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)
        # Last input: the posture goal, or for getup and somersault the progress through the reference (0 to 1).
        o[-1] = (self._pushup_phase() if self.cfg.task in CYCLIC_TASKS else
                 min(self.ref_t / self.ref_duration, 1.0) if self.cfg.task in REFERENCE_TASKS else self.goal)
        o *= self._obs_scale
        level = self._noise_level * self.cfg.obs_noise
        o[self._noise_idx] += self.np_random.uniform(-level, level)  # drawn even at zero noise: same RNG stream
        return o.astype(np.float32)

    def sole_heights(self, d) -> np.ndarray:
        """World height of the lowest corner of each foot's collision box (left, right)."""
        g = self.foot_geoms
        local = self._box_corners[None] * self.model.geom_size[g][:, None]               # (2, 8, 3)
        R = d.geom_xmat[g].reshape(-1, 3, 3)
        z = d.geom_xpos[g, 2][:, None] + np.einsum("fcj,fj->fc", local, R[:, 2, :])
        return z.min(axis=1)

    def _contacts(self, hands: bool = False):
        """Floor contacts: (left/right foot touching, torso or head touching, number of undesired contacts,
        head touching). hands=True (on all fours): the hands are feet, (left foot, right foot, left hand, right
        hand) touching, and their contacts aren't undesired."""
        c = self.data.contact
        g1, g2 = c.geom1, c.geom2
        other = np.where(np.isin(g1, self.floor_ids), g2, np.where(np.isin(g2, self.floor_ids), g1, -1))
        kinds = np.bincount(self._geom_kind[other], minlength=7)
        head = bool(np.any(other == self.head_geom))
        if hands:
            return kinds[[1, 2, 5, 6]] > 0, bool(kinds[3]), int(kinds[4]), head
        return kinds[1:3] > 0, bool(kinds[3]), int(kinds[4] + kinds[5] + kinds[6]), head

    def _fallen(self) -> bool:
        R = self._base_rotation()
        return bool(self.data.qpos[2] < self.cfg.min_base_height or R[2, 2] < self.cfg.max_tilt_cos)

    def _walk_terms(self, action, contact, undesired) -> dict[str, float]:
        m, d, cfg = self.model, self.data, self.cfg
        R = self._base_rotation()
        # Base velocity in the heading (yaw-only) frame. The robot faces its body -Y axis and +X is
        # its left, so heading-frame x = forward, y = left.
        yaw = heading_yaw(R)
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy, vz = d.qvel[0:3].tolist()
        fwd, left = c * vx + s * vy, -s * vx + c * vy
        wx, wy, wz = (R @ d.qvel[3:6]).tolist()
        gx, gy = -R[2, 0], -R[2, 1]  # gravity in the body frame, R.T @ (0, 0, -1)
        cx, cy, cz = self.command.tolist()
        moving = math.hypot(cx, cy) > 0.03 or abs(cz) > 0.1

        # Gait clock: left foot in stance during the first half of the cycle, right in the second.
        if moving:
            expected = (np.array([self.phase < 0.4, 0.5 <= self.phase < 0.9])
                        if cfg.task == "run" and cx > 0.3 else
                        np.array([self.phase < 0.5, self.phase >= 0.5]))
        else:
            expected = np.ones(2, dtype=bool)

        # Air time, rewarded at touchdown (legged_gym style).
        first_contact = contact & ~self.last_contact
        self.feet_air_time += self.dt
        air_reward = float((self.feet_air_time - cfg.target_air_time) @ first_contact) if moving else 0.0
        self.feet_air_time[contact] = 0.0
        self.last_contact = contact.copy()

        slip = 0.0  # squared horizontal speed of the feet on the ground
        vel = self._vel6
        for i, sid in enumerate(self.foot_sites):
            if contact[i]:
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sid, vel, 0)
                slip += vel[3] ** 2 + vel[4] ** 2

        q_err = d.qpos[self.leg_qpos] - self.default_leg
        hip_err = q_err[self.hip_roll_idx]
        torques = d.actuator_force[self.act_ids] / self.force_max
        action_change = action - self.last_action
        leg_vel = d.qvel[self.leg_qvel]
        style_err = d.qpos[self.style_qpos] - self.style_ref
        style_action = action[len(LEG_JOINTS) :]
        # Optional training-only balance shaping. No terrain or privileged-state inputs
        # enter the actor. The midpoint avoids forcing COM over the instantaneous stance
        # foot during dynamic walking; allow 5 mm rearward travel before penalising it.
        balance = {}
        if "rearward_com" in cfg.rewards:
            delta = self.robot_com() - d.geom_xpos[self.foot_geoms].mean(axis=0)
            rear = max(-(c * delta[0] + s * delta[1]) - 0.005, 0.) / 0.025
            balance["rearward_com"] = min(rear**2, 4.) if cx > 0.03 else 0.
        if "backward_lean" in cfg.rewards:
            balance["backward_lean"] = max(gy, 0.)**2 if cx > 0.03 else 0.
        if "foot_clearance" in cfg.rewards:
            # Each foot follows a half sine up to cfg.foot_clearance over its swing half of the gait clock; what it
            # is short of that, squared (the walk as first trained lifted its feet 5-9 mm and slid them).
            short = 0.0
            if moving:
                swing = np.array([self.phase - 0.5, self.phase]) * 2.0  # left swings in the second half
                height = d.site_xpos[self.foot_sites, 2] - self.foot_rest_z
                want = cfg.foot_clearance * np.sin(np.pi * np.clip(swing, 0.0, 1.0))
                short = float(np.sum((np.clip(want - height, 0.0, None) / cfg.foot_clearance) ** 2 * ~expected))
            balance["foot_clearance"] = short
        if "sole_clearance" in cfg.rewards:
            # As foot_clearance, measured at the lowest corner of each foot's collision box: the foot site can rise
            # while the toe still drags (2026-12-14, tiled floor with rugs: site lift 22-25 mm, sole 13-17 mm).
            short = 0.0
            if moving:
                swing = np.array([self.phase - 0.5, self.phase]) * 2.0
                height = self.sole_heights(d) - self.sole_rest_z
                want = cfg.foot_clearance * np.sin(np.pi * np.clip(swing, 0.0, 1.0))
                short = float(np.sum((np.clip(want - height, 0.0, None) / cfg.foot_clearance) ** 2 * ~expected))
            balance["sole_clearance"] = short
        if "mean_velocity" in cfg.rewards:
            # Velocity error averaged over a gait cycle, on tighter scales than the tracking terms: slow sideways
            # drift and turning that those hardly see (0.05 m/s forward, 0.02 m/s sideways, 0.1 rad/s each count 1).
            # Squared up to 1 and linear beyond, so a large error still pays for getting smaller (capped at 3 it
            # did not: turning on command fell from 103 to 23 deg of 413 asked over 18M steps, 2026-12-03).
            a = self.dt / cfg.gait_period
            self.mean_vel_error += a * (np.array([fwd - cx, left - cy, wz - cz]) - self.mean_vel_error)
            e = np.abs(self.mean_vel_error / (0.05, 0.02, 0.1))
            balance["mean_velocity"] = float(np.sum(np.where(e < 1.0, e**2, 2.0 * e - 1.0)))
        return {
            **balance,
            "tracking_lin_vel": math.exp(-((cx - fwd) ** 2 + (cy - left) ** 2) / cfg.tracking_sigma_lin),
            "tracking_ang_vel": math.exp(-((cz - wz) ** 2) / cfg.tracking_sigma_ang),
            "lin_vel_z": vz**2,
            "ang_vel_xy": wx**2 + wy**2,
            "orientation": gx**2 + gy**2,
            "base_height": (float(d.qpos[2]) - self.base_height_target) ** 2,
            "torques": float(torques @ torques),
            "action_rate": float(action_change @ action_change),
            "joint_vel": float(leg_vel @ leg_vel),
            "feet_air_time": air_reward,
            "contact_phase": float(np.count_nonzero(contact == expected)) / 2.0,
            "feet_slip": slip,
            "hip_roll": float(hip_err @ hip_err),
            "stand_still": 0.0 if moving else float(np.abs(q_err).sum()),
            "undesired_contacts": float(undesired),
            "style": math.exp(-float(style_err @ style_err) / cfg.style.tracking_sigma),
            "style_residual": float(style_action @ style_action),
            "alive": 1.0,
            **({"flight": float(not expected.any() and not contact.any()) * float(np.clip(fwd / 0.3, 0., 1.))}
               if cfg.task == "run" else {}),
        }

    def robot_com(self) -> np.ndarray:
        """Whole-robot COM using current randomized masses; exclude terrain and balls.

        MuJoCo's cached body_subtreemass is nominal after our per-reset mass changes,
        so subtree_com would become translation-dependent under randomization.
        """
        ids = self.robot_body_ids
        masses = self.model.body_mass[ids]
        return (self.data.xipos[ids] * masses[:, None]).sum(axis=0) / masses.sum()

    def _knuckle_terms(self, action, contact, undesired) -> dict[str, float]:
        """As _walk_terms on all fours: `contact` is (left foot, right foot, left hand, right hand), the gait clock
        asks for a trot, and the stance takes walk_ready's place (no style reference: the arms walk)."""
        m, d, cfg = self.model, self.data, self.cfg
        R = self._base_rotation()
        yaw = heading_yaw(R)  # the body -Y axis still points forward and down at the stance's lean
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy, vz = d.qvel[0:3].tolist()
        fwd, left = c * vx + s * vy, -s * vx + c * vy
        wx, wy, wz = (R @ d.qvel[3:6]).tolist()
        cx, cy, cz = self.command.tolist()
        moving = math.hypot(cx, cy) > 0.03 or abs(cz) > 0.1

        # Trot: left foot and right hand in stance during the first half of the cycle, the other pair in the second.
        first = self.phase < 0.5
        expected = np.array([first, not first, not first, first]) if moving else np.ones(4, dtype=bool)

        first_contact = contact & ~self.last_contact
        self.feet_air_time += self.dt
        air_reward = float((self.feet_air_time - cfg.target_air_time) @ first_contact) if moving else 0.0
        self.feet_air_time[contact] = 0.0
        self.last_contact = contact.copy()

        slip = 0.0  # squared horizontal speed of the feet (sites) and knuckles (geom centres) on the ground
        vel = self._vel6
        for i, (kind, oid) in enumerate(self._limb_points):
            if contact[i]:
                mujoco.mj_objectVelocity(m, d, kind, oid, vel, 0)
                slip += vel[3] ** 2 + vel[4] ** 2

        gravity_err = -R[2] - self.fours_gravity
        q_err = d.qpos[self.act_qpos] - self.fours_act
        return {
            "tracking_lin_vel": math.exp(-((cx - fwd) ** 2 + (cy - left) ** 2) / cfg.tracking_sigma_lin),
            "tracking_ang_vel": math.exp(-((cz - wz) ** 2) / cfg.tracking_sigma_ang),
            "lin_vel_z": vz**2,
            "ang_vel_xy": wx**2 + wy**2,
            "orientation": float(gravity_err @ gravity_err),
            "base_height": (float(d.qpos[2]) - self.fours_height) ** 2,
            **self._smoothness_terms(action),
            "feet_air_time": air_reward,
            "contact_phase": float(np.count_nonzero(contact == expected)) / 4.0,
            "feet_slip": slip,
            "stand_still": 0.0 if moving else float(np.abs(q_err).sum()),
            "undesired_contacts": float(undesired),
            "alive": 1.0,
        }

    def _pushup_terms(self, action, contact, undesired):
        terms, strayed = self._getup_terms(action)
        slip, vel = 0.0, self._vel6
        for i, (kind, oid) in enumerate(self._limb_points):
            if contact[i]:
                mujoco.mj_objectVelocity(self.model, self.data, kind, oid, vel, 0)
                slip += float(vel[3:5] @ vel[3:5])
        terms.update(support=float(np.mean(contact)), feet_slip=slip,
                     horizontal_motion=float(self.data.qvel[:2] @ self.data.qvel[:2]) + float(self.data.qvel[5]) ** 2,
                     undesired_contacts=float(undesired))
        if self.ref_t >= self.ref_intro_steps * self.dt:
            up = self.data.geom_xmat[self.hand_geoms].reshape(2, 3, 3)[:, 2, 2]
            tilt = np.arccos(np.clip(up, -1., 1.))
            joints = [self.model.joint(s + '_' + n).qposadr[0]
                      for s in ('left', 'right') for n in ('knee', 'hip_pitch')]
            bends = self.data.qpos[joints]
            terms.update(flat_hands=math.exp(-float(tilt @ tilt) / .01),
                         straight_legs=math.exp(-float(bends @ bends) / .02))
        else:
            terms.update(flat_hands=0., straight_legs=0.)
        return terms, strayed

    def _motion_terms(self, action, contact):
        terms, strayed = self._getup_terms(action)
        d = self.data
        ids = np.r_[self.foot_geoms, self.hand_geoms]
        limbs = (d.geom_xpos[ids] - d.qpos[:3]) @ self._base_rotation()
        error = limbs - self.ref_limbs[self._ref_index()]
        slip = 0.0
        for i, site in enumerate(self.foot_sites):
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, int(site), self._vel6, 0)
            slip += float(contact[i]) * float(self._vel6[3:5] @ self._vel6[3:5])
        terms.update(track_limbs=math.exp(-float(np.sum(error**2)) / 0.003), feet_slip=slip,
                     horizontal_motion=float(d.qvel[:2] @ d.qvel[:2]) + float(d.qvel[5])**2)
        return terms, strayed

    def _smoothness_terms(self, action) -> dict[str, float]:
        d = self.data
        torques = d.actuator_force[self.act_ids] / self.force_max
        action_change = action - self.last_action
        joint_vel = d.qvel[self.act_qvel]
        return {"torques": float(torques @ torques), "action_rate": float(action_change @ action_change),
                "joint_vel": float(joint_vel @ joint_vel)}

    def _getup_terms(self, action) -> tuple[dict[str, float], bool]:
        """Tracking of the get-up reference at the current time; also whether the robot has strayed too far."""
        d, cfg, k = self.data, self.cfg, self._ref_index()
        pose_err = d.qpos[self.act_qpos] - self.ref_act[k]
        height_err = float(d.qpos[2]) - self.ref_height[k]
        gravity_err = -self._base_rotation()[2] - self.ref_gravity[k]
        g2 = float(gravity_err @ gravity_err)
        terms = {
            "track_pose": math.exp(-float(pose_err @ pose_err) / cfg.track_pose_sigma),
            "track_height": math.exp(-height_err**2 / cfg.track_height_sigma),
            "track_orientation": math.exp(-g2 / cfg.track_gravity_sigma),
            **self._smoothness_terms(action),
        }
        return terms, abs(height_err) > cfg.track_max_height_error or g2 > cfg.track_max_gravity_error

    def _posture_terms(self, action) -> dict[str, float]:
        d, cfg, g = self.data, self.cfg, self.goal
        pose_err = d.qpos[self.act_qpos] - self.goal_act[g]
        gravity_err = -self._base_rotation()[2] - self.goal_gravity[g]
        return {
            "goal_pose": math.exp(-float(pose_err @ pose_err) / cfg.pose_sigma),
            "goal_height": math.exp(-(float(d.qpos[2]) - self.goal_height[g]) ** 2 / cfg.height_sigma),
            "goal_orientation": math.exp(-float(gravity_err @ gravity_err) / cfg.gravity_sigma),
            "lin_vel_z": float(d.qvel[2]) ** 2,
            **self._smoothness_terms(action),
        }

    def _pitch(self) -> float:
        """Torso pitch about its left-right axis (body +X), from the gravity direction in its Y-Z plane: 0
        upright, increasing as the nose goes down (forward)."""
        R = self._base_rotation()
        return math.atan2(R[2, 1], R[2, 2])

    def _somersault_terms(self, action) -> tuple[dict[str, float], bool]:
        """Tracking of the somersault reference (as _getup_terms, and the soles' orientation), flat soles on the floor
        and the forward pitch rotation until round once; also whether the robot has strayed too far from the
        reference. (Rolled onto its back, a policy brought its feet down on their edges, 75-85 deg from flat, and
        could not push up: 2026-10-20.)"""
        d, cfg, R = self.data, self.cfg, self._base_rotation()
        terms, strayed = self._getup_terms(action)
        pitch = self._pitch()
        delta = (pitch - self.pitch + math.pi) % (2 * math.pi) - math.pi
        self.pitch = pitch
        before = cfg.rotation_direction * self.rotation < cfg.somersault_turn
        self.rotation += delta
        terms.update({
            "rotation": cfg.rotation_direction * delta if before else 0.0,
            "completed": float(before and cfg.rotation_direction * self.rotation >= cfg.somersault_turn),
            "side_tilt": float(R[2, 0]) ** 2,
            "yaw_rate": float(d.qvel[5]) ** 2,  # free joint: angular velocity in the torso frame
        })
        up = d.geom_xmat[self.foot_geoms].reshape(2, 3, 3)[:, :, 2]  # soles' up axes
        feet_err = up - self.ref_feet_up[self._ref_index()]
        contact = self._contacts()[0]
        terms["track_feet"] = math.exp(-float(np.sum(feet_err**2)) / cfg.track_feet_sigma)
        terms["feet_flat"] = float(np.sum(contact * (2 * up[:, 2] - 1)))
        return terms, strayed

    # ------------------------------------------------------------------------------------------
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
                self._cam = mujoco.MjvCamera()
                self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self._cam.trackbodyid = self.torso_id
                self._cam.distance, self._cam.elevation, self._cam.azimuth = 0.8, -15.0, 135.0
            self._renderer.update_scene(self.data, self._cam)
            return self._renderer.render()
        if self.render_mode == "human":
            from mujoco import viewer as mj_viewer

            if self._viewer is None:
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self._viewer.cam.trackbodyid = self.torso_id
                self._viewer.cam.distance = 0.9
            self._viewer.sync()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
