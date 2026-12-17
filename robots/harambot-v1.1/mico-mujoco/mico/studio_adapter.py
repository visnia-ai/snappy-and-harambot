"""Harambot in Robot Studio (../../studio): the adapter named by [tool.studio] in pyproject.toml.

Only the studio imports this module (it needs the `studio` package: `uv run --group studio`).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from studio.live import LiveSession
from studio.robot import Command, Control, Robot, Task, TrainTarget

from mico.env import (
    ARM_JOINTS,
    LEG_JOINTS,
    NECK_JOINTS,
    OBS_DIM,
    SCENE_XML,
    MicoWalkEnv,
    heading_yaw,
    robot_like,
    stress_tuned,
    task_config,
)
from mico.servo import BUS_BUDGET_A
from mico.skills import SKILL_TASKS, Policy, SkillController, getup_entry, make_sim, uses_gait_clock

ROOT = Path(__file__).resolve().parent.parent
MICO = ROOT / "mico"
CAD = ROOT / "cad"
# The fitted simulator and skating also use the settings chosen on the stress tests (mico.env.stress_tuned,
# runs/stress_20261213/RESULTS.md). Simulation only. False: Studio's simulator as it was before 2026-12-13.
TUNED = True


def _remote_gpu() -> str:
    """Where scripts/remote.py trains, e.g. "my-host GPU 0": the environment's MICO_GPU_HOST and MICO_GPU."""
    host = os.environ.get("MICO_GPU_HOST", "").rpartition("@")[2]
    gpu = os.environ.get("MICO_GPU", "")
    return f"{host} GPU {gpu}" if host and gpu else "no remote GPU set (MICO_GPU_HOST, MICO_GPU, MICO_REMOTE_BASE)"


def base_velocity(env: MicoWalkEnv) -> list[float]:
    """Measured (forward m/s, left m/s, yaw rad/s) in the heading frame, as in the tracking rewards."""
    d = env.data
    R = d.xmat[env.torso_id].reshape(3, 3)
    yaw = heading_yaw(R)
    c, s = np.cos(yaw), np.sin(yaw)
    v = d.qvel[0:3]
    w = R @ d.qvel[3:6]
    return [float(c * v[0] + s * v[1]), float(-s * v[0] + c * v[1]), float(w[2])]


def foot_contacts(env: MicoWalkEnv) -> list[int]:
    return [int(c) for c in env._contacts()[0]]


class MicoRobot(Robot):
    name = "Harambot v1.1"
    root = ROOT
    scene_xml = SCENE_XML.with_name("assembly_scene.xml")
    joint_groups = {"legs": LEG_JOINTS, "arms": ARM_JOINTS, "neck": NECK_JOINTS}
    body_groups = {
        "Torso": ["torso"],
        "Head": ["neck_1"],
        "Left arm": ["left_shoulder"],
        "Right arm": ["right_shoulder"],
        "Left leg": ["left_hip_yaw"],
        "Right leg": ["right_hip_yaw"],
        "Detached rollerblades": ["left_rollerblade_display", "right_rollerblade_display"],
    }
    default_keyframe = "walk_ready"

    # ../export_mujoco.py and ../export_parts.py (run in monkey/ after a design change)
    cad_export = CAD / "freecad_export.json"
    parts_json = CAD / "parts.json"
    parts_bin = CAD / "parts.bin"
    electronics = ROOT.parent / "electronics.json"  # wiring + parts list (Electronics tab)

    build_command = [sys.executable, "-m", "mico.model_builder"]  # rewrites mico/assets/
    source_dirs = [MICO, CAD]
    built_file = MICO / "assets" / "mico.xml"

    tasks = [
        Task("walk", "walk", "Walk (velocity commands, pushes)"),
        Task("run", "run", "Biped running (forward velocity commands, alternating flight phases)"),
        Task("getup", "get up", "Get up from a fall"),
        Task("posture", "sit / stand", "Sit down / stand up"),
        Task("somersault", "somersault", "Forward roll from standing, back onto the feet"),
        Task("knuckle_walk", "knuckle walk", "Walk on all fours, on the knuckles (velocity commands, pushes)"),
        Task("reverse_somersault", "reverse somersault", "Backward roll from standing, back onto the feet"),
        Task("recovery", "supported get-up", "Return from a push-up or all fours with planted-foot support"),
        Task("dance", "dance", "Rhythmic knee bends, arm swings and head movement"),
        Task("chest_beat", "chest beating", "Raise the hands for six alternating chest-beating gestures, then stand (hands remain about 4 cm clear)"),
        Task("kick", "football kick", "Shift onto the left foot and kick forward with the right"),
        Task("pushup", "push-ups", "Lower and raise the torso on planted hands and feet"),
        Task("rollerblade", "rollerblade", "Skate on detachable passive inline wheels (flat floor)"),
    ]
    targets = [
        TrainTarget("cpu", "This machine (CPU, SB3)", ROOT / "scripts" / "train.py",
                    resume_file="model.zip", max_envs=128, default_steps=50e6, default_envs=64),
        # scripts/remote.py runs scripts/train_mjx.py on the remote GPU and mirrors the run into runs/<name>/;
        # GPU runs continue from Brax's own parameters
        TrainTarget("gpu", "Remote GPU (MJX + Brax)", ROOT / "scripts" / "remote.py", subcommand=("train",),
                    resume_file="brax_params.pkl", remote=True, where=_remote_gpu(), max_envs=65536,
                    default_steps=150e6, default_envs=8192),
    ]
    default_target = "cpu"
    control_dt = 0.02  # MicoWalkEnv.dt
    command = Command(labels=["vx", "vy", "wz"], units=["m/s", "m/s", "rad/s"],
                      note="Command ranges: walk vx −0.1…0.25; run vx 0.25…0.65, vy ±0.03, wz ±0.3; all fours vx −0.08…0.2; skates use the reviewed speed in the main panel, with one-leg arcs capped at 0.14 m/s (flat floor).")
    contacts = ["L foot", "R foot"]
    controls = [
        Control(["g"], "run forward", "Run", axis=0, value=0.45, tasks=["run"]),
        # (on all fours the same keys; knuckle_walk is trained to 0.2 forward, 0.05 sideways)
        Control(["w", "arrowup"], "forward", "Walk", axis=0, value=0.22, tasks=["walk", "knuckle_walk", "rollerblade"]),
        Control(["s", "arrowdown"], "back", "Walk", axis=0, value=-0.1, tasks=["walk", "knuckle_walk"]),
        Control(["a", "arrowleft"], "left", "Walk", axis=1, value=0.08, tasks=["walk", "knuckle_walk"]),
        Control(["d", "arrowright"], "right", "Walk", axis=1, value=-0.08, tasks=["walk", "knuckle_walk"]),
        Control(["q"], "turn left", "Walk", axis=2, value=0.6, tasks=["walk", "knuckle_walk", "rollerblade"]),
        Control(["e"], "turn right", "Walk", axis=2, value=-0.6, tasks=["walk", "knuckle_walk", "rollerblade"]),
        Control(["z"], "sit", "Posture", send={"type": "sit"}, tasks=["posture"]),
        Control(["x"], "stand up", "Posture", send={"type": "stand"}, tasks=["posture", "knuckle_walk", "pushup", "dance", "recovery"]),
        Control(["v"], "all fours", "Posture", send={"type": "fours"}, tasks=["knuckle_walk"]),
        Control(["f"], "somersault", "Tricks", send={"type": "somersault"}, tasks=["somersault"]),
        Control(["h"], "reverse somersault", "Tricks", send={"type": "reverse_somersault"}, tasks=["reverse_somersault"]),
        Control(["t"], "dance / finish", "Tricks", send={"type": "dance"}, tasks=["dance"]),
        Control(["c"], "chest beating", "Tricks", send={"type": "chest_beat"}, tasks=["chest_beat"]),
        Control(["k"], "kick football", "Tricks", send={"type": "kick"}, tasks=["kick"]),
        Control(["p"], "push-ups", "Tricks", send={"type": "pushup"}, tasks=["pushup"]),
        # scripted (mico/salute.py): needs only a policy to stand on
        Control(["l"], "salute", "Tricks", send={"type": "salute"}, tasks=["walk", "posture"]),
        Control(["y"], "wave", "Tricks", send={"type": "wave"}, tasks=["walk", "posture"]),
    ]
    skill_tasks = list(SKILL_TASKS)  # the Policies tab runs one policy of each together (MicoLiveSession)
    default_reward_terms = ["tracking_lin_vel", "tracking_ang_vel", "style", "feet_air_time", "termination"]
    forward_axis = (0.0, -1.0, 0.0)  # mico.env.heading_yaw
    label_height = 0.27

    def is_source(self, path: Path) -> bool:
        if path.is_relative_to(MICO):
            return path.suffix == ".py" and path != Path(__file__).resolve()
        return path == CAD / "freecad_export.json" or path.is_relative_to(CAD / "meshes")

    def obs_dim(self) -> int:
        return OBS_DIM

    def parse_training_command(self, args):
        found = super().parse_training_command(args)
        if found:
            return found
        # `remote.py follow <name>` also mirrors a GPU run
        for k, a in enumerate(args[1:], 1):
            if Path(a).name == "remote.py" and args[k + 1:k + 2] == ["follow"] and len(args) > k + 2:
                if Path(args[0]).name.lower().startswith("python"):
                    return args[k + 2], args[k + 1:], "gpu"
        return None

    def studio_runs(self):
        # Simulation picks can differ from the runs used to export hardware bundles.
        for filename in ("studio_policies.json", "default_policies.json"):
            try:
                runs = json.loads((self.runs_dir / filename).read_text())
            except (OSError, ValueError):
                continue
            if isinstance(runs, dict):
                return {task: run for task, run in runs.items()
                        if isinstance(run, str) and run and run not in (".", "..") and Path(run).name == run}
        return {}

    def manifest(self):
        from mico.terrain import LABELS
        from mico.rollerblade_policy import approved_fast_speed, FAST_RUN, FAST_TURN_SPEED
        preferred = self.studio_runs()
        speed = approved_fast_speed(self.runs_dir, preferred.get("rollerblade_fast", FAST_RUN))
        preferred = {task: name for task, name in preferred.items()
                     if task in self.skill_tasks and isinstance(name, str)}
        return {**super().manifest(), "terrains": [{"id": k, "label": v} for k, v in LABELS.items()],
                "terrain_note": "Changing floors resets the robot. Combined Walk and Run use simulated depth to steer around blocks. "
                                "Rough ground has bumps 2 to 9 mm high, about 10 cm apart. "
                                "The tiled floor has grout joints, uneven and cracked tiles and grit, with rugs, mats, a magazine and cables laid anew at each reset.",
                "default_skill_runs": preferred, "task_terrains": {"rollerblade": ["flat"]},
                "equipment": [{"id": "rollerblades", "label": "Rollerblades", "support_legs": True,
                               "forward_speed": speed, "turn_speed": min(speed, FAST_TURN_SPEED)}]}

    def train_command(self, target, name, task, total_steps, n_envs, seed, resume):
        if task == "rollerblade":
            if target.remote:
                raise ValueError("Use the isolated skating workflow; the shared remote sync is disabled for rollerblades")
            args = super().train_command(target, name, task, total_steps, n_envs, seed, resume)
            args[0] = str(ROOT / "scripts/train_rollerblade.py")
            return [*args, "--backend", "cpu"]
        return super().train_command(target, name, task, total_steps, n_envs, seed, resume)

    def qpos(self, env):
        return env.studio_qpos() if hasattr(env, "studio_qpos") else super().qpos(env)

    def push(self, env, strength):
        if not np.isfinite(strength) or strength < 0:
            raise ValueError("Push strength must be finite and nonnegative")
        world = env.unwrapped
        angle = world.np_random.uniform(0., 2 * np.pi)
        world.push(strength * np.array([np.cos(angle), np.sin(angle)]))

    def make_env(self, task, seconds, randomize, command):
        """walk and knuckle_walk follow `command`; getup starts on the floor; posture switches between sitting and
        standing every few seconds; knuckle_walk starts on all fours. No random pushes (the Push button gives them)."""
        if task == "rollerblade":
            from mico.rollerblade import RollerbladeEnv, skating_config
            env = RollerbladeEnv(skating_config(randomize=randomize, obs_noise=float(randomize), episode_seconds=seconds, push_velocity=0.))
            if command is not None:
                env.fixed_command = np.asarray(command, dtype=float)
            return env
        starts = {"getup": "fallen", "somersault": "walk_ready", "knuckle_walk": "fours", "pushup": "fours", "recovery": "fours", "reverse_somersault": "walk_ready", "dance": "walk_ready", "kick": "walk_ready", "chest_beat": "walk_ready"}
        cfg = task_config(task, randomize=randomize, obs_noise=1.0 if randomize else 0.0, episode_seconds=seconds,
                          push_velocity=0.0, **({"init_states": ((starts[task], 1.0),)} if task in starts else {}))
        env = MicoWalkEnv(config=cfg)
        if task in ("walk", "run", "knuckle_walk") and command is not None:
            env.fixed_command = np.asarray(command, dtype=float)
        return env

    def set_command(self, env, command):
        if env.cfg.task in ("walk", "run", "knuckle_walk"):
            cmd = np.asarray(command, dtype=float)
            if hasattr(env, "display_poses"):
                cmd = np.clip(cmd, [0., -1., -.35], [getattr(env,'skating_speed_limit',.18), 1., .35])
                if cmd[0] > .2:
                    from mico.rollerblade_policy import FAST_TURN_SPEED
                    cmd[2] = np.clip(cmd[2],-.25,.25)
                    if abs(cmd[2]) > .01:
                        cmd[0] = min(cmd[0],FAST_TURN_SPEED)
                if abs(cmd[1]) > .5:
                    cmd[0], cmd[2] = min(cmd[0], .14), 0.  # selected leg determines the arc
                if cmd[0] < .01:
                    cmd[1:] = 0.  # put both feet down when stopping
            env.fixed_command = env.command = cmd

    def frame_info(self, env):
        result = {"velocity": base_velocity(env), "contact": foot_contacts(env)}
        if hasattr(env, "display_poses"):
            result["body_poses"] = env.display_poses()
            result["contact"] = env._contacts()[0].tolist()
        return result

    def live_session(self, store):
        return MicoLiveSession(self, store)


class MicoLiveSession(LiveSession):
    """Adds sit/stand/somersault/all fours, and skills mode (the Policies tab's default): the skill controller
    (mico/skills.py) runs one policy per task together and switches between them as the controls ask."""

    def __init__(self, robot, store):
        self.terrain = "flat"
        super().__init__(robot, store)
        self.skills: SkillController | None = None
        self.skill_runs: dict[str, str] | None = None
        self.skill_state: str | None = None
        self._terrain_sent = None
        self.equipped = False
        self.support_leg = 0
        self._bare_runs = None
        self._bare_terrain = "flat"
        self.skating = None
        self.single_skating_role = "rollerblade_normal"

    def make_live_env(self):
        if self.task == "rollerblade":
            env = super().make_live_env()
            env.cfg.action_delay = robot_like()["action_delay"]
            if TUNED:
                env.cfg.upper_filter = stress_tuned()["upper_filter"]
            return env
        cfg = task_config(self.task, randomize=False, terrain=self.terrain, episode_seconds=1e9, obs_noise=0.,
                          **robot_like())
        env = MicoWalkEnv(config=cfg)
        env.set_gait_clock(uses_gait_clock(self.task, getattr(self.policy, "model", None)))
        if self.command is not None:
            self.robot.set_command(env, self.command)
        return env

    def handle(self, msg):
        kind = msg.get("type")
        if kind == "equipment":
            if msg.get("id") != "rollerblades":
                raise ValueError("Unknown equipment")
            self.equip_skates(bool(msg.get("equipped")))
        elif kind == "skate_support":
            if not self.equipped:
                raise ValueError("Equip rollerblades first")
            choices = {"both": 0, "left": 1, "right": -1}
            if msg.get("leg") not in choices:
                raise ValueError("Choose both, left or right support")
            self.support_leg = choices[msg["leg"]]
            self.set_command(self.command)
        elif kind == "terrain":
            from mico.terrain import LABELS
            terrain = msg.get("terrain")
            if terrain not in LABELS:
                raise ValueError("Unknown terrain")
            if self.task == "rollerblade" and terrain != "flat":
                raise ValueError("Rollerblading currently requires flat ground")
            self.terrain = terrain
            self.reset()
        elif kind == "skills":
            self.set_skills(msg.get("runs") if msg.get("enabled", True) else None)
        elif kind in ("sit", "stand"):
            self.posture(kind == "sit")
        elif kind == "fours":
            if self.skills is not None:
                self.skills.fours()
        elif kind == "pushup":
            if self.skills is not None:
                self.skills.pushup()
            elif self.task == "pushup":
                self.reset()
        elif kind in ("reverse_somersault", "dance", "kick", "chest_beat"):
            if self.skills is not None:
                if kind == "kick" and "kick" in self.skills.policies and self.skills.state in ("stand", "walk", "run"):
                    from mico.football import place_ball
                    place_ball(self.env)
                getattr(self.skills, kind)()
            elif self.task == kind:
                self.reset()
                if kind == "kick":
                    from mico.football import place_ball
                    place_ball(self.env)
        elif kind in ("salute", "wave"):
            if self.skills is not None:
                getattr(self.skills, kind)()
        elif kind == "somersault":
            if self.skills is not None:
                self.skills.somersault()
            elif self.task == "somersault":
                self.reset()  # the single somersault policy rolls from its start
        else:
            return super().handle(msg)
        return True

    def equip_skates(self, equipped):
        if equipped == self.equipped:
            return
        if equipped:
            # Resolve and load before changing the live state, so a missing run
            # leaves the barefoot controller intact.
            from mico.rollerblade_policy import (
                ARC_RUN, BRAKE_RUN, FAST_RUN, NORMAL_RUN, RollerbladeController, approved_fast_speed,
            )
            defaults = self.robot.studio_runs()
            preferred = defaults.get("rollerblade_normal", NORMAL_RUN)
            arc_run = defaults.get("rollerblade_arc", ARC_RUN)
            fast_run = defaults.get("rollerblade_fast", FAST_RUN)
            brake_run = defaults.get("rollerblade_brake", BRAKE_RUN)
            ck = self.store.best(preferred)
            arc_ck = self.store.best(arc_run)
            if ck is None or arc_ck is None or any(self.store.task(r) != "rollerblade" for r in (preferred, arc_run)):
                raise ValueError("No compatible reviewed rollerblading policy is installed")
            policy = self.store.load(preferred, ck["file"])
            arc = self.store.load(arc_run, arc_ck["file"])
            fast = None
            speed = approved_fast_speed(self.robot.runs_dir, fast_run)
            if speed > .18:
                fast_ck = self.store.best(fast_run)
                if fast_ck is None or self.store.task(fast_run) != 'rollerblade':
                    raise ValueError('The reviewed fast skating policy is unavailable')
                fast = self.store.load(fast_run,fast_ck['file'])
            brake = None
            brake_ck = self.store.best(brake_run)
            if brake_ck is not None and self.store.task(brake_run) == 'rollerblade':
                brake = self.store.load(brake_run, brake_ck['file'])
            if fast is not None and brake is None:
                raise ValueError('The reviewed high-speed braking policy is unavailable')
            self.skating = RollerbladeController(policy, arc, fast, brake)
            self.skating_speed_limit = speed
            self._bare_terrain = self.terrain
            self.skills = None
            self.skill_state = None
            self.skill_runs = None
            self.equipped, self.support_leg, self.terrain = True, 0, "flat"
            self.task, self.policy = "rollerblade", policy
            self.policy_label = "Rollerblades · automatic steering / one-leg arcs / braking"
            self.command = np.zeros(3)
            self.reset()
        else:
            self.skating = None
            self.equipped, self.support_leg = False, 0
            self.task, self.policy, self.policy_label = "walk", None, None
            self.terrain = self._bare_terrain
            self.command = np.zeros(3)
            if self._bare_runs is not None:
                self.set_skills(self._bare_runs)
            else:
                self.reset()

    def set_skills(self, runs: dict[str, str | None] | None) -> dict[str, str]:
        """Skills mode with the runs given per task (their best checkpoint; a task left out or None has no
        policy), or off for runs=None; returns the runs used."""
        self._bare_runs = dict(runs) if runs is not None else None
        if self.equipped:
            return {}
        if runs is None:
            self.skills, self.skill_runs, self.skill_state = None, None, None
            return {}
        policies, used = {}, {}
        for task in SKILL_TASKS:
            run = runs.get(task)
            if not run:
                continue
            if self.store.task(run) != task:
                raise ValueError(f"{run} is a {self.store.task(run)} run, not {task}")
            ck = self.store.best(run)
            if ck is None:
                raise ValueError(f"{run} has no checkpoint compatible with the current env")
            loaded = self.store.load(run, ck["file"])  # studio.run_formats.Sb3Policy
            entry = getup_entry(self.robot.runs_dir / run, task, ck["file"]) if task == "getup" else None
            policies[task] = Policy(task, loaded.model, loaded.norm, f"{run}/{ck['file']}", entry)
            used[task] = f"{run}/{ck['label']}"
        self.env = make_sim(seed=0, terrain=self.terrain, hardware_fitted=True, tuned=TUNED)
        # a task whose reference motion is out of date for the model can't run: leave it out, and say so below
        stale = {t: self.env.reference_problems[t] for t in policies if t in self.env.reference_problems}
        for t in stale:
            del policies[t], used[t]
        self.skills = SkillController(self.env, policies)
        self.skills.set_command(self.command if self.command is not None else np.zeros(3))
        self.skill_runs = used
        self.steps, self.fell_at = 0, None
        if stale:  # the session runs on without them; the browser shows this as an error
            raise ValueError("; ".join(f"{t} left out: {why}" for t, why in stale.items()))
        return used

    def set_command(self, cmd):
        if self.equipped:
            self.command = np.asarray(cmd, dtype=float).copy()
            self.command[1] = self.support_leg
            self.robot.set_command(self.env, self.command)
        elif self.skills is not None:
            self.command = np.asarray(cmd, dtype=float)
            self.skills.set_command(self.command)
        else:
            super().set_command(cmd)

    def set_policy(self, run, file):
        if not self.equipped:
            previous = self.env
            super().set_policy(run, file)
            if self.task == "rollerblade":
                self.single_skating_role = next(
                    (key for key, name in self.robot.studio_runs().items()
                     if key.startswith("rollerblade_") and name == run), "rollerblade_normal")
            if self.env is previous and self.task != "rollerblade":
                # Same-task checkpoint switches can change the input contract.
                self.env.set_gait_clock(uses_gait_clock(self.task, getattr(self.policy, "model", None)))
                self.obs = self.env._obs()

    def act(self):
        if self.equipped and self.skating is not None:
            return self.skating.act(self.obs, self.env)
        if self.task == "rollerblade":
            # Single-policy playback bypasses automatic skating handoffs.
            self.env.skating_role = self.single_skating_role
        if self.env.body_control is not None and self.task == "walk" and self.command is not None:
            cmd = self.env.body_control.walk_command(self.command, np.any(np.abs(self.command) > .001))
            self.env.fixed_command = self.env.command = cmd.copy()
            if not np.any(np.abs(cmd) > .001):
                self.env.phase = 0.
            self.obs = self.env._obs()
        return super().act()

    def posture(self, sit: bool):
        if self.skills is not None:
            self.skills.sit() if sit else self.skills.stand()
        elif self.task == "posture":
            self.env.fixed_goal = self.env.goal = int(sit)
            self.obs = self.env._obs()

    def reset(self):
        if self.skills is None:
            self.env = self.make_live_env()
            if self.task == "rollerblade" and self.equipped and self.skating is not None and self.skating.fast is not None:
                self.env.skating_speed_limit = self.skating_speed_limit
            return super().reset()
        policies, cmd = self.skills.policies, self.skills.command
        self.env = make_sim(seed=int(np.random.default_rng().integers(1 << 30)), terrain=self.terrain,
                            hardware_fitted=True, tuned=TUNED)
        self.skills = SkillController(self.env, policies)
        self.skills.set_command(cmd)

    def step(self):
        if self.skills is None:
            self.skill_state = None
            return super().step()
        self.skill_state = self.skills.step()["state"]
        return self.frame()

    def frame(self):
        f = super().frame()
        if self._terrain_sent is not self.env:
            from mico.terrain import description
            f["terrain"] = description(self.env)
            self._terrain_sent = self.env
        f["command"] = self.env.command.tolist()
        if self.skills is not None:
            f["time"] = self.skills.time
            f["task"] = self.skills.task_of(self.skills.state)
            if self.skills.avoidance and self.skills.avoidance.side:
                f["status"] = "Steering around an obstacle · simulated depth"
        f["skill"] = self.skill_state
        f["skill_runs"] = self.skill_runs
        f["equipment"] = {"rollerblades": self.equipped}
        f["support_leg"] = {0: "both", 1: "left", -1: "right"}[self.support_leg]
        f["simulation_timing"] = {
            "rate_hz": round(1.0 / self.env.dt),
            "command_delay_ms": round(self.env.delay_substeps * self.env.model.opt.timestep * 1000, 1),
            "body_controller": self.env.body_control is not None,
        }
        ctrl = self.env.body_control
        timing = f["simulation_timing"]
        timing["bus_budget_a"] = BUS_BUDGET_A
        timing["command_peak_a"] = self.env.command_peak_a
        timing["peak_a"] = self.env.peak_a
        timing["current_limited"] = bool(self.env.current_policy and self.env.current_policy.limited)
        if ctrl is not None and ctrl.walk_recovery.active:
            f["status"] = "Walk · catching balance"
        elif ctrl is not None and ctrl.stand_catch is not None and ctrl.stand_catch.bearing is not None:
            f["status"] = "Stand · recovery step and hand brace"
        elif ctrl is not None and ctrl.stand_pose is not None and ctrl.stand_pose.recovery:
            step, _, left = ctrl.stand_pose.recovery
            side = "left" if left >= 0 else "right"
            f["status"] = f"Stand · {side} recovery step" if step else "Stand · bracing"
        if ctrl is not None and ctrl.limiter is not None:
            from mico.hardware_control import robot
            f["simulation_timing"]["posture_budget_a"] = ctrl.limiter.amps / robot.CURRENT_SET_POINT
            f["simulation_timing"]["posture_setpoint_a"] = ctrl.limiter.amps
            timing["current_limited"] |= ctrl.amps[1] < ctrl.amps[0]
        if hasattr(self.env, "ball_info"):
            _, adr, _ = self.env.ball_info
            f["qpos"] = f["qpos"][:adr]  # the frontend robot remains the CAD model
            f["spheres"] = [{"position": self.env.data.qpos[adr:adr+3].tolist(), "radius": .035}]
        f["goal"] = int(self.env.goal)
        return f
