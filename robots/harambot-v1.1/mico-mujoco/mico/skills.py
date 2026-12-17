"""Skill controller: runs the locomotion, balance and trick policies on one robot and switches
between them.

States and the policy that drives each:
- "stand": the same walking policy at zero command on every surface, falling back to run or posture;
- "walk" / "run": the corresponding policy; forward commands above 0.3 m/s select run;
  releasing run walks forward for at least a second, then hands off to stand;
- "getup": getup policy, entered whenever the robot is down (IMU tilt or torso low), left once it stands still;
- "sitting_down" -> "sitting": posture policy with the sit goal (it keeps holding the pose while sitting);
- "standing_up": posture policy with the stand goal, then back to "stand" (from sitting it stands up 256/256, the
  getup policy 0/256: its reference starts lying face down, GPU env, 2026-10-21; without a posture policy, getup);
- "somersault": somersault policy from its reference's start, then "stand" once back on the feet (or "getup");
- "fours": knuckle_walk policy with the velocity command (zero: standing still on all fours), entered from "stand" or
  "walk" (the policy goes down onto its hands); a robot down while on all fours (torso tilted well past the
  stance's, or low) gets up as from any fall;
- "fours_up": supported recovery from the nearest plank/all-fours reference pose, then "stand"; falls back
  to the existing getup policy when no recovery policy is selected.
- "reverse_somersault": backward roll, then stand or fall recovery.
- "dance": loop the rhythmic motion; X or T finishes at the cycle boundary.
- "kick": one right-foot strike, then return to standing.
- "salute": the walk policy stands (zero command) while the right arm's servo targets are blended to the scripted
  salute pose, thrown outward and lowered (mico/salute.py: no policy of its own), then "stand".
- "wave": the same, with the right arm raised beside the head and waved side to side three times (mico/wave.py).

Any subset of the policies works (Harambot Studio lets each be picked or left out): without a walk policy the
posture policy's stand goal holds "stand", without a posture policy the getup policy stands up from sitting, without
a getup policy a fallen robot stays down, and requests whose policy is missing (sit, somersault, walking, all fours, standing up
from all fours) are ignored.

Handover: every policy sees the same observation layout; at a switch the previous action is re-expressed in
the new policy's action space (MicoWalkEnv.action_for_ctrl) so the servo targets don't jump, and the walk
policy's gait clock restarts. Fitted sessions use the Pi's encoder and IMU criteria for transitions.
Nominal sessions use the simulator's height, speed and support contacts.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from mico.env import (ACT_JOINTS, GAIT_TASKS, REFERENCE_TASKS, ROLL_TASKS, TASKS, MicoWalkEnv,
                      TaskConfig, robot_like, stress_tuned, task_config)

ANKLES = [ACT_JOINTS.index(f"{side}_ankle") for side in ("left", "right")]
HIP_ROLL = [ACT_JOINTS.index(f"{side}_hip_roll") for side in ("left", "right")]
HIP_PITCH = [ACT_JOINTS.index(f"{side}_hip_pitch") for side in ("left", "right")]
MIRROR = np.array([1., -1.])
LAUNCH = [ACT_JOINTS.index(f"{side}_{joint}") for side in ("left", "right")
          for joint in ("hip_pitch", "knee", "ankle", "shoulder_pitch", "elbow")]
MAT_OFFSETS = np.array([-.09886, -.02489, -.00081, -.18699, -.21375])
MAT_LAUNCH = np.r_[MAT_OFFSETS, -MAT_OFFSETS]

SKILL_TASKS = TASKS
STATIONARY_WALK_STATES = ("stand", "salute", "wave")
# TaskConfig.run_brake (fitted loop): braking inside Run before Walk takes over.
RUN_BRAKE_MIN_S = .8  # s at Run's slowest speed before a handover (two strides)
RUN_BRAKE_S = 1.6  # s, hand over whatever the torso does
RUN_BRAKE_PITCH = .16  # rad nose down
RUN_BRAKE_RATE = 1.0  # rad/s of pitch rate
STATES = ("stand", "walk", "run", "getup", "sitting_down", "sitting", "standing_up", "somersault", "fours", "fours_up",
          "pushup_down", "pushup", "reverse_somersault", "dance", "kick", "chest_beat", "salute", "wave")
POLICY_OF = {"stand": "walk", "walk": "walk", "run": "run", "getup": "getup", "sitting_down": "posture", "sitting": "posture",
             "standing_up": "posture", "somersault": "somersault", "fours": "knuckle_walk", "fours_up": "recovery",
             "pushup_down": "knuckle_walk", "pushup": "pushup", "reverse_somersault": "reverse_somersault", "dance": "dance", "kick": "kick", "chest_beat": "chest_beat",
             "salute": "walk", "wave": "walk"}
FALLBACK_OF = {"stand": "posture", "standing_up": "getup", "fours_up": "getup", "salute": "posture", "wave": "posture"}  # policy for a state whose own one is missing


def uses_gait_clock(task, model):
    """Preserve old checkpoint inputs. New training records the contract on the SB3 model."""
    if task in GAIT_TASKS:
        return True
    declared = getattr(model, "gait_clock", None)
    if declared is not None:
        return bool(declared)
    extractor = getattr(getattr(model, "policy", None), "mlp_extractor", None)
    if extractor is None:
        return False
    # Older checkpoints predate the flag, including the feedback-only Sit and
    # Rise actor and distilled policies with both clock columns removed.
    first = extractor.policy_net[0]
    return bool(first.weight[:, -3:-1].detach().count_nonzero().item())


@dataclass
class Policy:
    task: str
    model: object  # stable_baselines3 PPO
    norm: object  # VecNormalize (observation statistics)
    label: str
    entry: dict | None = None

    def act(self, obs: np.ndarray) -> np.ndarray:
        a, _ = self.model.predict(self.norm.normalize_obs(obs), deterministic=True)
        return a


def getup_entry(directory: Path, task: str, checkpoint: str) -> dict | None:
    """Optional trained floor-to-support sequence, paired only with this final Get-up."""
    path = directory / "getup_entry.json"
    if task == "getup" and checkpoint == "model.zip" and path.is_file():
        return json.loads(path.read_text())
    return None


def run_task(run_dir: Path) -> str:
    """The task a run was trained on (runs/<name>/task.json, written by train.py / train_mjx.py)."""
    f = Path(run_dir) / "task.json"
    return json.loads(f.read_text())["task"] if f.exists() else "walk"


def load_policy(run_dir: Path, model_file: str | None = None, norm_file: str | None = None) -> Policy:
    """A run's policy: its final model, else its newest checkpoint (or the files given)."""
    import re

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    run_dir = Path(run_dir)
    if model_file is None:
        if (run_dir / "model.zip").exists() and (run_dir / "vecnormalize.pkl").exists():
            model_file, norm_file = "model.zip", "vecnormalize.pkl"
        else:
            steps = sorted(int(m.group(1)) for f in run_dir.glob("ckpt_*_steps.zip")
                           if (m := re.match(r"ckpt_(\d+)_steps\.zip$", f.name)) and (run_dir / f"vecnormalize_{m.group(1)}.pkl").exists())
            if not steps:
                raise FileNotFoundError(f"{run_dir} has no policy yet")
            model_file, norm_file = f"ckpt_{steps[-1]}_steps.zip", f"vecnormalize_{steps[-1]}.pkl"
    model = PPO.load(run_dir / model_file, device="cpu")
    norm = VecNormalize.load(str(run_dir / norm_file), DummyVecEnv([lambda: MicoWalkEnv(config=TaskConfig(randomize=False))]))
    norm.training = False
    task = run_task(run_dir)
    return Policy(task, model, norm, f"{run_dir.name}/{model_file}", getup_entry(run_dir, task, model_file))


@dataclass
class Thresholds:
    fallen_up: float = 0.5  # torso up-axis z below this: down
    fallen_height: float = 0.11  # m, torso below this while not sitting: down
    fallen_for: float = 0.15  # s, before switching to getup
    standing_up: float = 0.93  # up-axis z of a robot standing
    standing_height: float = 0.15  # m (walk_ready: 0.164, sit: 0.084)
    still_speed: float = 0.15  # m/s
    settle_for: float = 0.4  # s, standing (or sitting) still before the next state
    sit_height: float = 0.03  # m, torso within this of the sit keyframe's height
    sit_pose: float = 0.6  # rad^2, summed servo error to the sit pose
    somersault_land: float = 2.0  # s after the somersault reference ends to be standing, else get up
    run_stop_walk_for: float = 1.0  # s, forward walking before a released run can stop
    # On all fours (and standing up from there) the torso leans forward ~1.1 rad on purpose: down when it pitches
    # outside this range (rad, 0 upright, positive nose down), rolls past fours_roll (sine) or is this low.
    fours_pitch: tuple[float, float] = (-0.6, 1.9)
    fours_roll: float = 0.6
    fours_height: float = 0.08  # m (stance: 0.13)


RUN_PUSH_SPEED = .45  # m/s: the fastest run that answers a shove from behind (TaskConfig.stand_push_walk)


class SkillController:
    """Drives `env` (stepped by the caller through `step`) with the policies given (any of SKILL_TASKS; at least
    walk, run or posture, to stand on). Requests: set_command, sit, stand, somersault, fours. `env` is used as a simulator:
    its terminations and rewards are ignored."""

    def __init__(self, env: MicoWalkEnv, policies: dict[str, Policy], thresholds: Thresholds | None = None,
                 randomize: bool = False):
        if not {"walk", "run", "posture"} & set(policies):
            raise ValueError("the skill controller needs a walk, run or sit/stand (posture) policy to stand on")
        self.env, self.policies, self.th = env, policies, thresholds or Thresholds()
        # Each task's config, as a simulator: no pushes, no episode end; noise as asked.
        servo_settings = {name: getattr(env.cfg, name) for name in robot_like()}
        for name in ("supply_voltage", *stress_tuned()):
            servo_settings[name] = getattr(env.cfg, name)
        self.configs = {t: task_config(t, push_velocity=0.0, episode_seconds=1e9, randomize=randomize,
                                       terrain=env.terrain_model,
                                       obs_noise=1.0 if randomize else 0.0, **servo_settings) for t in SKILL_TASKS}
        self.command = np.zeros(3)
        self.run_stopping = False
        self.run_stop_elapsed = 0.0
        self.state = None
        self.timer = 0.0  # how long the current exit condition has held
        self.pushup_stop = False
        self.dance_stop = False
        self.down_for = 0.0
        self.log: list[tuple[float, str]] = []
        self.declined: list[tuple[float, str]] = []  # requests refused on a low battery (mico/supply.py)
        self.hold = None  # joint angles held on the floor while the battery is too low to get up
        self.time = 0.0
        self.obs = None
        self.entry = None
        self.avoidance = None
        self.stand_step = env.cfg.stand_step  # TaskConfig.stand_step, read once: every policy's config has its own
        self.stand_burst = env.cfg.stand_burst
        self.push_walk = env.cfg.stand_push_walk
        self.push_stepping = None  # [control steps done, the command given] while walking against a push
        self.push_rest = 0
        self.push_reads = 0  # the hand catch's count of shoves read, when last looked at
        self.push_read_at = -math.inf  # s: when it last read one
        self.run_gain = float(env.cfg.run_command_gain)
        self.lean_ticks = 0  # consecutive control steps past the lean
        self.lean_rest = 0  # control steps before the next lean or burst step may start
        self.reflex_age = 10 ** 6  # control steps since the standing reflex was last seen answering a tip
        self.stepping = None  # [control steps left, the command given, rest steps afterwards] in such a step
        if env.terrain_kind == "obstacles":
            from mico.avoidance import ObstacleSteering
            self.avoidance = ObstacleSteering()
        self._enter("stand")

    def task_of(self, state: str) -> str | None:
        """The policy that drives `state`, None if the controller has none for it."""
        if state == "stand" and "walk" in self.policies:
            return "walk"  # no terrain classifier or surface-dependent policy switching
        if state == "stand" and "run" in self.policies:
            return "run"  # the push-trained policy also balances at rest
        for task in (POLICY_OF[state], FALLBACK_OF.get(state)):
            if task in self.policies:
                return task
        return None

    # ------------------------------------------------------------------------------------------ requests
    def _low_battery(self, request: str) -> bool:
        """With the supply guard: whether the battery is too low for this request, which is then recorded."""
        supply = self.env.supply
        if supply is None or not supply.declines(request):
            return False
        if not self.declined or self.declined[-1][1] != request or self.time - self.declined[-1][0] > 2.:
            self.declined.append((round(self.time, 2), request))
        return True

    def set_command(self, cmd, *, immediate=False) -> None:
        self.command = np.array(cmd, dtype=float, copy=True)
        if np.any(np.abs(self.command) > 1e-3) and self._low_battery("move"):
            self.command[:] = 0.
            immediate = True
        if self.state in ("stand", "walk", "run"):
            moving = np.any(np.abs(self.command) > 1e-3)
            if not moving and self.run_stopping:
                return  # repeated key-release updates must not restart the walking interval
            self.run_stopping = False
            if not moving:
                ctrl = self.env.body_control
                if (not immediate and self.state == "walk" and ctrl is not None and not ctrl.walk_recovery.active
                        and ctrl.walk.brake(self.env.phase, self.env.cfg.gait_period / self.env.dt)):
                    self.command[:] = 0.
                    return
                if self.state == "run" and "walk" in self.policies:
                    self.run_stopping = True
                    self.run_stop_elapsed = 0.0
                    if self.env.cfg.target_filter and self.env.body_control is None:
                        # Take speed out of the running stride before changing gait.
                        self.env.command = self.env.fixed_command = np.array([.31, 0., 0.])
                        self.obs = self.env._obs()
                    elif self.env.cfg.run_brake:
                        slow = self.configs["run"].vx_range[0]
                        self.env.command = self.env.fixed_command = np.array([slow, 0., 0.])
                        self.obs = self.env._obs()
                    else:
                        self._enter("walk", keep_policy=True)
                else:
                    self._enter("stand", keep_policy=True)
            elif self.command[0] > 0.3 and "run" in self.policies:
                cfg = self.configs["run"]
                ranges = np.array([cfg.vx_range, cfg.vy_range, cfg.wz_range])
                self.command = np.clip(self.command, ranges[:, 0], ranges[:, 1])
                if self.avoidance is None or self.state != "walk" or not self.avoidance.side:
                    self._enter("run", keep_policy=True)
            elif "walk" in self.policies:
                # A missing run policy must not send G's speed to the walking policy.
                self.command[0] = np.clip(self.command[0], *self.configs["walk"].vx_range)
                self._enter("walk", keep_policy=True)
        elif self.state == "fours":
            self._enter("fours", keep_policy=True)

    def sit(self) -> None:
        if self._low_battery("sit"):
            return
        if self.state in ("stand", "walk", "run", "standing_up") and "posture" in self.policies:
            self._enter("sitting_down")

    def stand(self) -> None:
        if self.state == "dance":
            self.dance_stop = True
            return
        if self.state == "pushup":
            self.pushup_stop = True  # finish at the top before handing over to the get-up
            return
        if self.state == "pushup_down":
            self._enter("fours")
        if self.state in ("sitting", "sitting_down", "fours") and self._low_battery("stand"):
            return
        if self.state in ("sitting", "sitting_down"):
            self._enter("standing_up")
        elif self.state == "fours" and self.task_of("fours_up") is not None:
            self._enter("fours_up")
            self.env.ref_t = self.env.nearest_reference_time()  # the get-up from its all-fours part
            self.obs = self.env._obs()

    def fours(self) -> None:
        if self._low_battery("fours"):
            return
        if self.state in ("stand", "walk", "run") and "knuckle_walk" in self.policies:
            # Begin the same stationary descent as push-ups. A new command can steer on all fours.
            self.command[:] = 0.
            self._enter("fours")

    def somersault(self) -> None:
        if self._low_battery("somersault"):
            return
        if self.state in ("stand", "walk", "run") and "somersault" in self.policies:
            self._enter("somersault")

    def reverse_somersault(self) -> None:
        self._request_trick("reverse_somersault")

    def dance(self) -> None:
        if self.state == "dance":
            self.dance_stop = True
        else:
            self.dance_stop = False
            self._request_trick("dance")

    def chest_beat(self) -> None:
        self._request_trick("chest_beat")

    def kick(self) -> None:
        self._request_trick("kick")

    def salute(self) -> None:
        """The scripted right-hand salute while standing (needs only a walk or posture policy to stand on)."""
        if self.state in ("stand", "walk", "run") and self.task_of("salute") is not None:
            self.command[:] = 0.0
            self._enter("salute")

    def wave(self) -> None:
        """The scripted right-hand wave while standing (needs only a walk or posture policy to stand on)."""
        if self.state in ("stand", "walk", "run") and self.task_of("wave") is not None:
            self.command[:] = 0.0
            self._enter("wave")

    def _request_trick(self, task: str) -> None:
        if self._low_battery(task):
            return
        if self.state in ("stand", "walk", "run") and task in self.policies:
            self.command[:] = 0.0
            self._enter(task)

    def pushup(self) -> None:
        """Go to all fours, do three repetitions, then stand (or remain on all fours without a get-up policy)."""
        if "pushup" not in self.policies or "knuckle_walk" not in self.policies or self._low_battery("pushup"):
            return
        self.pushup_stop = False
        if self.state == "fours":
            self._enter("pushup")
        elif self.state in ("stand", "walk", "run"):
            self._enter("pushup_down")

    # ------------------------------------------------------------------------------------------ loop
    def _enter(self, state: str, keep_policy: bool = False) -> None:
        env = self.env
        if state != "walk":
            self.run_stopping = False
        old_task = env.cfg.task if self.state is not None else None
        task = self.task_of(state)
        if env.body_control is not None and old_task != task:
            # The Pi has an independent gait clock per policy.
            if old_task is not None:
                env.body_control.phases[old_task] = env.phase
            env.phase = env.body_control.phases.get(task, 0.)
        if not keep_policy or old_task != task:
            env.set_config(self.configs[task])
            model = getattr(self.policies[task], "model", None)
            env.set_gait_clock(uses_gait_clock(task, model))
        if task in REFERENCE_TASKS and (old_task != task or self.state != state):
            env.restart_reference()  # the get-up (from sitting too) or somersault reference from its start
            if task == "somersault" and env.body_control is not None:
                from mico.hardware_control import ForwardRoll
                env.body_control.forward_roll = ForwardRoll()
        self.entry = None
        if state == "getup" and "recovery" in self.policies:
            plan = getattr(self.policies[task], "entry", None)
            if plan is not None:
                from mico.fall_recovery import SupportedEntry
                self.entry = SupportedEntry(env, plan)
        if task in ROLL_TASKS:
            env.pitch, env.rotation = env._pitch(), 0.0
            # When the reference reaches its final standing pose (it holds it to its end, ~0.4 s for the backward
            # roll): from then on a landed robot may be handed over.
            moving = np.abs(env.ref_act - env.ref_act[-1]).max(axis=1) > 0.02
            self.ref_final_t = (np.nonzero(moving)[0].max() + 1) * env.dt if moving.any() else 0.0
        env.fixed_goal = 1 if state in ("sitting_down", "sitting") else 0
        env.goal = env.fixed_goal if task == "posture" else 0
        cmd = self.command if state in ("walk", "run", "fours") else np.zeros(3)
        if self.run_stopping:
            speed = .15 if env.cfg.target_filter and env.body_control is None else .22
            cmd = np.array([min(speed, self.configs["walk"].vx_range[1]), 0., 0.])
        env.fixed_command, env.command = cmd.copy(), cmd.copy()
        if (state in STATIONARY_WALK_STATES and task == "walk") or (old_task != task and task in GAIT_TASKS):
            env.phase = 0.0
        if old_task != task:
            env.last_action = env.action_for_ctrl()  # same servo targets, expressed for the new policy
        if state == "salute":
            from mico.salute import salute_pose, thrown_pose, act_indices
            self.salute_t = 0.0
            self.salute_idx = act_indices(ACT_JOINTS)
            self.salute_target = salute_pose(env.model, env.keyframes["walk_ready"])[0]
            self.salute_thrown = thrown_pose(env.model, env.keyframes["walk_ready"])[0]
        elif state == "wave":
            from mico.wave import act_indices
            self.wave_t = 0.0
            self.wave_idx = act_indices(ACT_JOINTS)
        else:
            env.target_override = None
        if state != self.state:
            self.log.append((round(self.time, 2), state))
        self.state, self.timer = state, 0.0
        self.obs = env._obs()

    def _measure(self):
        env, d = self.env, self.env.data
        up = float(env._base_rotation()[2, 2])
        height = float(d.qpos[2])
        speed = float(np.linalg.norm(d.qvel[0:2]))
        feet, _, _, _ = env._contacts()
        sit_err = d.qpos[env.act_qpos] - env.goal_act[1]
        return up, height, speed, bool(feet.all()), float(sit_err @ sit_err)

    def _balance(self, action):
        """Bounded residuals upstream of the normal action, rate and servo limits."""
        env = self.env
        if self.state == "reverse_somersault" and env.terrain_kind == "soft":
            # Fitted symmetric impulse at the second push-off on the compliant mat.
            weight = np.exp(-.5*((env.ref_t - 3.19)/.112)**2)
            action = action.copy()
            action[LAUNCH] += weight*MAT_LAUNCH/env.action_scales[LAUNCH]
        elif self.state == "kick" and env.terrain_kind == "rough":
            # Track the intended lean over the support foot on uneven ground.
            # The reference stores gravity, opposite to measured world up.
            error = env._base_rotation()[2] + env.ref_gravity[env._ref_index()]
            roll = error[0] - .05*env.data.qvel[4]
            # Dampen pitch while shifting weight to the support foot. Taper
            # back to normal tracking before the strike.
            u = np.clip((1.9 - env.ref_t) / .3, 0., 1.)
            lean = error[1] + .05*env.data.qvel[3]
            lean += u*u*(3. - 2.*u) * (1.3*(error[1] + .12*env.data.qvel[3]) - lean)
            action = action.copy()
            action[HIP_ROLL] += np.clip(-.18*roll, -.05, .05)/env.action_scales[HIP_ROLL]
            action[ANKLES] += MIRROR*np.clip(.07*lean, -.06, .06)/env.action_scales[ANKLES]
            action[HIP_PITCH] += MIRROR*np.clip(-.36*lean, -.06, .06)/env.action_scales[HIP_PITCH]
        elif env.cfg.task == "walk" and (self.state in ("wave", "salute")
                                       or self.run_stopping and env.body_control is None):
            lean = env._pitch() + .09*env.data.qvel[3]
            action = action.copy()
            if self.run_stopping:
                correction = max(-.06, -.25*max(lean-.04, 0.))
            else:
                # Balance through the arm raise and return with the stride held
                # still. Scale feedback only, preserving the joint caps below.
                w = 2. * env.target_override[2]
                roll = env._base_rotation()[2, 0] - .08*env.data.qvel[4]
                action[HIP_ROLL] += np.clip(.25*roll*w, -.05, .05)/env.action_scales[HIP_ROLL]
                action[HIP_PITCH] += MIRROR*np.clip(.25*lean*w, -.06, .06)/env.action_scales[HIP_PITCH]
                correction = np.clip(w*(.025 - .50*lean), -.08, .08)
            action[ANKLES] += correction*MIRROR/env.action_scales[ANKLES]
        return action

    def _push_walk(self):
        """Stand on the fitted controller: answer a push by walking the way it sends the torso.

        The hand catch reads a shove's strength and bearing on its first three IMU samples. One at least as strong
        as the option's first entry that the catch leaves alone (under its weakest) is answered here: the walk gait
        starts at once, forward or backward and sideways together, with the falling side's foot first."""
        env, ctrl = self.env, self.env.body_control
        weakest, gain, seconds, rest, side, longest, calm, side_forward, run_from, alone = self.push_walk
        gyro, gravity = env.imu()
        dt = env.dt
        catch = ctrl.stand_catch
        fresh = catch is not None and catch.reads != self.push_reads
        if catch is not None:
            self.push_reads = catch.reads
        since, self.push_read_at = (self.time - self.push_read_at, self.time) if fresh else (math.inf, self.push_read_at)
        if self.push_stepping is not None:
            done, command = self.push_stepping
            if not np.array_equal(self.command, command) or self.state not in ("stand", "walk", "run"):
                self.push_stepping, ctrl.walk_steps = None, None  # another request took over
                return
            self.push_stepping[0] = done = done + 1
            # A run is never calm: it gets its time and no more, and stops as any run does.
            going = self.state != "run" and (math.hypot(gyro[0], gyro[1]) >= calm or gravity[2] > -.97)
            if done >= round(longest / dt) or (done >= round(seconds / dt) and not going):
                self.push_stepping, ctrl.walk_steps = None, None
                self.push_rest = round(rest / dt)
                self.set_command(np.zeros(3), immediate=True)
            return
        self.push_rest = max(0, self.push_rest - 1)
        pose = ctrl.stand_pose
        if (not fresh or self.state != "stand" or np.any(self.command) or self.run_stopping or self.hold is not None
                or self.entry is not None or self.push_rest or ctrl.walk_recovery.active or pose is None
                or any(pose.levels) or pose.limited or gravity[2] > -.85 or catch.bearing is not None):
            return
        strength, bearing = catch.read
        if strength < weakest or since < alone:
            return  # too weak, or one of a series of pushes: the standing reflex's
        walk = self.configs["walk"]
        speed, angle = gain * strength, math.radians(bearing)
        command = np.array([np.clip(speed * math.cos(angle), *walk.vx_range),
                            np.clip(side * speed * math.sin(angle), *walk.vy_range), 0.])
        if run_from and speed * math.cos(angle) > run_from and "run" in self.policies:
            # Walk's top speed is too slow for a hard shove from behind: a few running strides instead.
            command[0] = min(RUN_PUSH_SPEED, speed * math.cos(angle) + .1)
        elif abs(command[0]) < .05:
            command[0] = side_forward  # a sideways step alone is slow: walking forward as well puts the foot out sooner
        ctrl.walk_steps = 1
        self.set_command(command)
        if self.state in ("walk", "run"):
            # The falling side's foot swings first: the gait clock has the right foot in the air in its first half.
            env.phase = .5 if bearing > 0 else 0.
            self.push_stepping = [0, self.command.copy()]
        else:
            ctrl.walk_steps = None

    def _lean_step(self):
        """Stand on the fitted controller: a few walking steps the way the torso is going over, then Stand again.

        The standing reflex (ankles, arms) answers a shove within a tenth of a second and then holds its pose; a
        robot left leaning on its toes or heels goes over slowly from there. Walking puts a foot under it. A shove
        the hand catch is still reading, or answering, is the catch's."""
        env, ctrl = self.env, self.env.body_control
        gyro, gravity = env.imu()
        pose = ctrl.stand_pose
        answering = self.state == "stand" and pose is not None and pose.recovery is not None
        self.reflex_age = 0 if answering else self.reflex_age + 1
        if self.stepping is not None:
            left, command, rest = self.stepping
            if not np.array_equal(self.command, command) or self.state not in ("stand", "walk"):
                self.stepping = None  # another request took over
            elif left <= 1:
                self.stepping = None
                self.lean_rest = rest
                self.set_command(np.zeros(3), immediate=True)
            else:
                self.stepping[0] = left - 1
            return
        self.lean_rest = max(0, self.lean_rest - 1)
        catch = ctrl.stand_catch
        ready = (self.state == "stand" and not np.any(self.command) and not self.run_stopping and self.hold is None
                 and self.entry is None and not self.lean_rest and not ctrl.walk_recovery.active
                 and catch is not None and catch.bearing is None and catch.samples is None and catch.onset is None)
        over = -gravity[1] + .08 * gyro[0]  # forward positive, as WalkRecovery.brace
        if self.stand_burst and ready and pose is not None and gravity[2] < -.85:
            fast, forward, backward, seconds, rest, recent = self.stand_burst
            spent = (pose.recovery_tick > 5 if pose.recovery is not None else
                     pose.steady_ticks < pose.READY_TICKS and self.reflex_age <= round(recent / env.dt))
            if spent and math.hypot(gyro[0], gyro[1]) >= fast:
                self.lean_ticks = 0
                self.set_command(np.array([forward if over > 0 else -backward, 0., 0.]))
                if self.state == "walk":
                    self.stepping = [round(seconds / env.dt), self.command.copy(), round(rest / env.dt)]
                return
        if not self.stand_step:
            return
        lean, forward, backward, seconds, ticks, rest = self.stand_step
        ahead, behind = lean if isinstance(lean, (tuple, list)) else (lean, lean)
        if not ready or -behind < over < ahead or gravity[2] > -.85:
            self.lean_ticks = 0
            return
        self.lean_ticks += 1
        if self.lean_ticks >= ticks:
            self.lean_ticks = 0
            command = np.array([forward if over > 0 else -backward, 0., 0.])
            self.set_command(command)
            if self.state == "walk":
                self.stepping = [round(seconds / env.dt), self.command.copy(), round(rest / env.dt)]

    def step(self) -> dict:
        """One control step (50 Hz): pick the policy of the current state, act, then update the state."""
        env, ctrl = self.env, self.env.body_control
        if self.push_walk and ctrl is not None:
            self._push_walk()
        if (self.stand_step or self.stand_burst) and ctrl is not None:
            self._lean_step()
        if (self.state in ("walk", "run") and (np.any(np.abs(self.command) > 1e-3)
                or ctrl is not None and ctrl.walk.stop_steps) and self._low_battery("move")):
            self.set_command(np.zeros(3), immediate=True)
        if self.hold is not None and not env.supply.low_battery:
            self.hold, env.target_override = None, None
        cmd = self.command
        if ctrl is not None:
            walking = self.state == "walk" and not self.run_stopping and cmd[0] <= .3
            cmd = ctrl.walk_command(cmd, walking)
            if walking and ctrl.walk.stop_steps and not np.any(np.abs(ctrl.walk.current) > .001):
                self._enter("stand", keep_policy=True)
                cmd = ctrl.walk_command(self.command, False)
        if self.avoidance is not None:
            if self.state in ("walk", "run") and not self.run_stopping:
                cmd = self.avoidance.command(env, cmd, can_walk="walk" in self.policies)
                if self.command[0] > .3 and "walk" in self.policies:
                    mode = "walk" if cmd[0] <= .3 else "run"
                    if self.state != mode:
                        self._enter(mode)
            else:
                self.avoidance.reset()
        if self.run_gain != 1. and self.state == "run" and not self.run_stopping:
            # The Run actor is shown a larger speed than the one asked for (TaskConfig.run_command_gain).
            cmd = cmd.copy()
            cmd[0] = min(self.configs["run"].vx_range[1], cmd[0] * self.run_gain)
        if self.state in ("walk", "run") and not self.run_stopping and not np.array_equal(cmd, env.command):
            env.command = env.fixed_command = cmd.copy()
            self.obs = env._obs()
        policy = self.policies[self.task_of(self.state)]
        if self.state == "salute":
            from mico.salute import pose_at, weight
            env.target_override = (self.salute_idx, pose_at(self.salute_t, self.salute_target, self.salute_thrown),
                                   weight(self.salute_t))
        elif self.state == "wave":
            from mico import wave
            env.target_override = (self.wave_idx, wave.pose_at(self.wave_t), wave.weight(self.wave_t))
        if self.entry is not None:
            target = self.entry.next_target()
            if target is None:
                self.entry = None
                env.target_override = None
                env.restart_reference()
                env.last_action = env.action_for_ctrl()
                self.obs = env._obs()
            else:
                env.target_override = (slice(None), target, 1.)
        action = policy.act(self.obs) if self.entry is None else env.action_for_ctrl()
        if self.hold is not None:
            env.target_override = (slice(None), self.hold, 1.)
        hold_roll = False
        if ctrl is not None:
            # The Pi decides on this sensor sample, before writing the actuator targets.
            if self.state == "somersault":
                gyro, gravity = env.imu()
                reference = env.ref_gravity[env._ref_index()]
                hold_roll = ctrl.forward_roll.hold(env.ref_t, env.dt, gravity, gyro, reference)
            following = self._stay_down(self._next_state())
            if following == "fours_up":
                # The recovery phase is chosen from this tick's sensors as well.
                recovery_pose = env.data.qpos.copy()
                recovery_pose[env.act_qpos] = ctrl.q
            state = following or self.state
            command = None
            if self.task_of(state) == "walk":
                command = self.command if self.run_stopping else env.command
            env.control_context = (self.state, state, command, self.run_stopping and state in ("walk", "run"))
        env.support_monitor = self.entry
        try:
            if hold_roll:
                # Keep the reference frame while physics, feedback and wall time advance.
                ref_t = env.ref_t
                env.step(self._balance(action), advance_phase=False)
                env.ref_t = ref_t
            elif self.state in STATIONARY_WALK_STATES and env.cfg.task == "walk":
                # Gestures borrow standing balance. Their arm trajectories have separate timers.
                env.step(self._balance(action), advance_phase=False)
            else:
                env.step(self._balance(action))
        finally:
            env.support_monitor = None
            env.control_context = None
        self.time += env.dt
        self.obs = env._obs()
        measured = self._measure()
        if ctrl is None:
            following = self._stay_down(self._next_state(measured))
        if following is not None:
            keep = following == "sitting" or (following == "stand" and self.run_stopping)
            self._enter(following, keep_policy=keep)
            if following == "fours_up":
                env.ref_t = env.nearest_reference_time(recovery_pose if ctrl is not None else None)
                if ctrl is None:
                    env.last_action = env.action_for_ctrl()
                self.obs = env._obs()
        up, height, speed, _, _ = measured
        return {"state": self.state, "up": up, "height": height, "speed": speed, "time": self.time}

    def _stay_down(self, following):
        """A get-up takes more than a low battery gives: hold the joints where they are instead."""
        if following != "getup" or not self._low_battery("getup"):
            return following
        if self.hold is None:
            ctrl = self.env.body_control
            self.hold = (self.env.data.qpos[self.env.act_qpos] if ctrl is None else ctrl.q).copy()
        return None

    def _next_state(self, measured=None):
        env, th, dt = self.env, self.th, self.env.dt
        ctrl = env.body_control
        ahead = int(ctrl is not None)
        ref_t = env.ref_t + ahead * dt
        if ctrl is not None:
            gyro, gravity = env.imu()
            up = float(-gravity[2])
            height = ctrl.kin.height(ctrl.q, gravity)
            still = ctrl.still(gyro)
            error = ctrl.q - env.goal_act[1]
            sit_err = float(error @ error)
        else:
            up, height, speed, _, sit_err = measured
            still = speed < th.still_speed
        # Upright, torso high and slow, held settle_for: then the walk policy takes over. Both feet down is not asked
        # for: the getup policy stands up but keeps stepping on the spot (one foot often up), so with it a stood-up
        # robot was almost never handed back (4/256 from all fours vs 256/256 without it, GPU env, 2026-10-21); the
        # walk policy balances a robot that is stepping.
        standing = up > th.standing_up and height > th.standing_height and still
        sitting_like = self.state in ("sitting_down", "sitting", "standing_up")
        if self.state in ("fours", "fours_up", "pushup_down", "pushup"):
            pitch, roll = env._pitch(), float(env._base_rotation()[2, 0])
            down = (not th.fours_pitch[0] < pitch < th.fours_pitch[1] or abs(roll) > th.fours_roll
                    or height < (0.07 if self.state == "pushup" else th.fours_height))
        else:
            down = up < th.fallen_up or (height < th.fallen_height and not sitting_like)
        self.down_for = self.down_for + dt if down else 0.0
        if self.entry is not None:
            if self.entry.ready():
                return "fours_up"
        elif self.state == "pushup_down":
            # The knuckle-walk policy brings the robot down; only start a repetition once the supports settle.
            settled = still if ctrl is not None else speed < .08 and env._contacts(hands=True)[0].all()
            ready = 0.8 < env._pitch() < 1.5 and height > 0.09 and settled
            self.timer = self.timer + dt if ready else 0.0
            if self.timer >= th.settle_for:
                return "pushup"
            elif self.time + ahead * dt - self.log[-1][0] > 6.0:
                return "fours"
        elif self.state == "pushup" and (ref_t >= env.ref_intro_steps * env.dt + 3 * env.ref_cycle_duration or
                                          self.pushup_stop and ref_t > env.ref_intro_steps * env.dt + 0.3
                                          and env._ref_index(ahead) <= env.ref_intro_steps + 2):
            return "fours_up" if self.task_of("fours_up") else "fours"
        elif self.state in ROLL_TASKS:  # upside down on purpose: judged once the reference is over
            if self.state == "somersault" and ctrl is not None and ctrl.forward_roll.stalled:
                return "getup" if "getup" in self.policies else "stand"
            if ref_t >= self.ref_final_t:
                # Upright and high is enough to hand over, as for getup: past its reference's end a roll policy keeps
                # twitching (joints ~3 rad/s, base 0.13-0.25 m/s after the backward roll, 2026-11-20), so a still
                # robot was never seen and the timeout gave a standing robot to the getup policy, which pulled it down.
                landed = up > th.standing_up and height > th.standing_height
                self.timer = self.timer + dt if landed else 0.0
                if self.timer >= th.settle_for:
                    return "stand"
                elif ref_t >= env.ref_duration + th.somersault_land:
                    return "getup" if "getup" in self.policies else "stand"
        elif self.state == "dance" and self.dance_stop and env._ref_index(ahead) <= 2 and ref_t > .3:
            self.command[:] = 0.0
            return "stand"
        elif self.state == "salute" and not (self.down_for >= th.fallen_for and "getup" in self.policies):
            from mico.salute import DURATION
            self.salute_t += dt
            if self.salute_t >= DURATION:
                return "stand"
        elif self.state == "wave" and not (self.down_for >= th.fallen_for and "getup" in self.policies):
            from mico.wave import DURATION
            self.wave_t += dt
            if self.wave_t >= DURATION:
                return "stand"
        elif self.state in ("kick", "chest_beat") and ref_t >= env.ref_duration and standing:
            return "stand"
        elif (self.state != "getup" and "getup" in self.policies and self.down_for >= th.fallen_for
              and not (sitting_like and up >= th.fallen_up)):
            return "getup"
        elif (ctrl is not None and self.state == "fours_up" and env.cfg.task == "recovery"
              and "knuckle_walk" in self.policies and ctrl.stalled_tuck(ref_t, math.atan2(-gravity[1], -gravity[2]))):
            self.command[:] = 0.
            return "fours"
        elif self.state in ("kick", "chest_beat", "fours_up") and ref_t > env.ref_duration + 2.0:
            return "getup" if "getup" in self.policies else "stand"
        elif self.state in ("getup", "standing_up", "fours_up"):
            # The rise from all fours hands over upright and high, still or not, as the rolls do: on the robot the
            # recovery policy, once up, swung the leg targets 7-9 degrees at 6-7 Hz, the robot was "still" a fifth
            # of the time, and the timeout gave a standing robot to getup (harambot_logs/20261213_162841.npz).
            # The Pi also hands a seated rise over at height after settle_for, even if the
            # posture actor is still stepping. Keep the nominal training rule unchanged.
            if self.state == "fours_up" or (ctrl is not None and self.state == "standing_up"):
                standing = up > th.standing_up and height > th.standing_height
            self.timer = self.timer + dt if standing else 0.0
            if self.timer >= th.settle_for:
                return "stand"
        elif self.state == "sitting_down":
            seated = abs(height - env.goal_height[1]) < th.sit_height and sit_err < th.sit_pose and still
            self.timer = self.timer + dt if seated else 0.0
            if self.timer >= th.settle_for:
                return "sitting"
        elif self.run_stopping and self.state == "run" and ctrl is None:
            self.run_stop_elapsed += dt
            # Hand over near a half-stride boundary. A fast, forward-leaning
            # torso needs another step to brake before Walk can take the load.
            boundary = abs(env.phase*2 - round(env.phase*2)) < .05
            pitch = abs(env._pitch())
            balanced = speed < .40 and pitch < .16
            # At speed, a forward lean can still tip Walk over. Allow extra
            # braking for a leaning torso, bounded to three running strides.
            ready = self.run_stop_elapsed >= .16 and boundary and balanced
            late = self.run_stop_elapsed >= .60 and (pitch < .16 or (speed < .32 and pitch < .20))
            if ready or late or self.run_stop_elapsed >= 1.2:
                self.run_stop_elapsed = 0.
                return "walk"
        elif self.run_stopping and self.state == "run":
            # Fitted loop (run_brake): the robot has no speed estimate. Run slowly for at least two strides, then hand
            # over at a half-stride boundary with the torso near level and turning slowly, from the IMU alone.
            self.run_stop_elapsed += dt
            period = self.configs["run"].gait_period
            boundary = abs(env.phase*2 - round(env.phase*2)) < .5 * dt / period + 1e-9
            pitch = math.atan2(-gravity[1], -gravity[2])
            level = -.05 < pitch < RUN_BRAKE_PITCH and abs(gyro[0]) < RUN_BRAKE_RATE
            if (self.run_stop_elapsed >= RUN_BRAKE_MIN_S and boundary and level) or self.run_stop_elapsed >= RUN_BRAKE_S:
                self.run_stop_elapsed = 0.
                return "walk"
        elif self.run_stopping:
            self.run_stop_elapsed += dt
            walking = (up > th.standing_up and height > th.standing_height
                       and (ctrl is not None or speed <= self.configs["walk"].vx_range[1] + 0.05))
            self.timer = self.timer + dt if walking else 0.0
            walk_for = max(th.run_stop_walk_for, self.configs["walk"].gait_period)
            if self.run_stop_elapsed >= walk_for and self.timer >= th.settle_for:
                return "stand"
        return None

    def push(self, velocity) -> None:
        """Apply a horizontal chest push, specified as impulse per kg (m/s)."""
        self.env.push(velocity)


def make_sim(seed: int = 0, randomize: bool = False, terrain: str = "flat", *,
             hardware_fitted: bool = False, hardware_control: bool = True, tuned: bool = False) -> MicoWalkEnv:
    """A simulator for the controller: walk config, reset standing at walk_ready. tuned: on the fitted simulator,
    the settings chosen on the stress tests as well (mico.env.stress_tuned)."""
    servo_settings = dict(robot_like(), hardware_control=hardware_control) if hardware_fitted else {}
    if tuned and hardware_fitted:
        servo_settings.update(stress_tuned())
    env = MicoWalkEnv(config=replace(task_config("walk", push_velocity=0.0, episode_seconds=1e9, **servo_settings),
                                     terrain=terrain, randomize=randomize, init_joint_noise=0.0, init_base_velocity=0.0,
                                     init_base_angvel=0.0, obs_noise=1.0 if randomize else 0.0))
    env.reset(seed=seed)
    return env
