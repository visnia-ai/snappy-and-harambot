"""Robot Studio for any robot robogym trains: the adapter a robot.toml names with `adapter = "robogym"`.

    id = "crab-mini"
    name = "Crab Mini"
    frame = { forward = "+x", left = "+y", up = "+z" }
    [gym]
    manifest = "gym/robots/crab-mini.toml"          # from the repository root
    also = ["gym/bundles/crab-lean/*.toml"]        # frozen earlier designs whose runs to list too (optional)
    [studio]
    adapter = "robogym"
    port = 8771
    parts = "out_mini/studio"                      # parts.json, parts.bin, cad_export.json (tools/export_parts.py)
    joint_groups = { legs = ["?[MR]_J[012]_joint", "?F_J[012]_joint"], claws = ["?F_J[34]_joint"] }

Everything else comes from robogym: the model (the design's MJCF as robogym loads it, with a `home` keyframe), the
tasks (gym/tasks), the runs (gym/runs, the ones trained on this robot's manifest), their metrics (history.json),
vetting reports (report.json) and policies (policy.onnx, run with onnxruntime), and the live drive (one robogym
world, its command in m/s and rad/s).

Training targets: this machine's CPU, and one GPU target per profile in your ~/.config/robotics/remote.toml
(robogym.remote). A GPU run is started and followed by this module run as a script, in its own process:

    python -m robogym.studio_adapter remote-train --profile P --manifest M --name N --task T --worlds W \\
        --iterations I --seed S [--resume] [--gpu auto] [--dry-run]
    python -m robogym.studio_adapter remote-follow --profile P --manifest M --name N

remote-train freezes the design into gym/bundles/<manifest>/<run>/ (robogym bundle), syncs the code to the server
(robogym remote sync), copies the bundle, starts `robogym train --backend gpu` on one of the profile's GPUs (robogym
remote run: remote.json records it) and then follows it like remote-follow: every few seconds the run's folder is
mirrored into gym/runs/<run>/ (curves, vetting report, policy, live stream; like `robogym follow`, without filming)
and the server's train.log is appended to the local one. Ctrl-C (Studio's "Stop & save") asks the remote trainer to
save and stop (SIGINT) and keeps following until it has; SIGTERM ("Kill") kills it. --dry-run prints the plan and
touches nothing.
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import json
import math
import re
import shlex
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
from studio.live import LiveSession
from studio.robot import Command, Control, Robot, Task, TrainTarget

from . import remote as rg_remote
from .evaluate import is_skill_task, skill_cases
from .robot import ROOT as GYM, load_robot
from .tasks import Env, _yaw, load_task, task_home

REPO = GYM.parent
SKILL_KEYS = "zxcvgnmhjklyu" # skills mode: one key per skill (b, r, space, t, f: push, reset, big push, topple, on its
                             # back; w a s d q e walk; digits a task's moves or terrain bands)
BLEND_S = 0.6            # a skill switch blends the joint targets from the last skill's over this long
BRIDGE_EACH_S = 0.6      # a posture bridge: each of its groups of joints moves over this long
BRIDGE_HOLD_S = 0.3      # and the posture is held this long before the new skill's policy takes over
BRIDGE_SETTLE_S = 0.8    # first the current skill's policy brings the robot to a stop (a zero command) this long
BRIDGE_RAD = 0.3         # skills whose homes differ by more than this in any joint stand in different postures
STANCE_RAD = 0.1         # a learned switch starts from the skill's home (as trained, +-0.08 rad of noise): a stance
STANCE_S = 0.5           # further off than this in any joint is eased back to it over this long first
STILL_S = 0.6            # and the next skill stands (a zero command) this long before it walks as asked
PRE_POSE = True          # raising the arms, a learned switch first eases the legs into the next skill's stance (the
PRE_POSE_LOWER = True    # arms still down); lowering, the arms first (crab-hd1910-hang, -smooth2 walks, 2026-10-22: the
                         # body's tilt raising 19-21 deg -> 3-6, lowering 10-11 -> 6-7; the claws-up walk had swung its
                         # middle legs out to the wide stance while the claws pushed off, pitching the body nose down)
TOPPLE_SPIN = (8.0, 11.0)  # T: a spin about the robot's forward or left axis, pivoting on its outer feet, rad/s
TOPPLE_LIFT = 0.4        # (crab-hd1910-hang walking, 2026-10-21: 5 never, 7 three in 8, 9 every time; Studio's B push
                         # is sideways only and a low, wide crab just slides); a lift in standing heights per second
HORIZON = 24  # robogym's PPO rollout length per iteration (ppo.TrainConfig)
FRAME_AXES = {"+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0), "+y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0)}


def mjcf_keyframes(path: Path, tag: str = "key") -> set[str]:
    """The names of an MJCF's keyframes (<key name=...>, included files too), read from the XML without compiling the
    model (a crab's takes minutes to load); another `tag` ("joint", "body") gives those elements' names."""
    import xml.etree.ElementTree as ET

    names, todo, seen = set(), [Path(path)], set()
    while todo:
        f = todo.pop()
        if f in seen or not f.exists():
            continue
        seen.add(f)
        root = ET.parse(f).getroot()
        names |= {k.get("name") for k in root.iter(tag) if k.get("name")}
        todo += [f.parent / inc.get("file") for inc in root.iter("include") if inc.get("file")]
    return names


class RobogymRobot(Robot):
    def __init__(self, toml_path: Path):
        cfg = tomllib.loads(Path(toml_path).read_text())
        self.robot_dir = Path(toml_path).resolve().parent
        self.id = cfg.get("id") or self.robot_dir.name
        self.name = cfg.get("name") or self.id
        st = cfg.get("studio", {})
        self.manifest_path = (REPO / cfg["gym"]["manifest"]).resolve()
        self.also = {p.resolve() for pattern in cfg["gym"].get("also", []) for p in REPO.glob(pattern)}
        manifest = tomllib.loads(self.manifest_path.read_text())
        self.mjcf = (self.manifest_path.parent / manifest["mjcf"]).resolve()
        home = manifest.get("home")                  # a standing pose kept in a file beside the model (a design's
        self.model_inputs = ([(self.manifest_path.parent / home["file"]).resolve()]   # tree.json): rebuilt alone,
                             if isinstance(home, dict) and home.get("file") else [])  # it reloads the model too
        self.root = GYM
        self.scene_xml = self.mjcf
        self.model_dir = self.mjcf.parent
        parts = self.robot_dir / st["parts"] if st.get("parts") else None
        if parts:
            self.parts_json, self.parts_bin = parts / "parts.json", parts / "parts.bin"
            self.cad_export = parts / st.get("cad_export", "cad_export.json")
        self.forward_axis = FRAME_AXES.get(cfg.get("frame", {}).get("forward", "+x"), (1.0, 0.0, 0.0))
        # skills mode (Policies): [studio] skills = { label = "task", ... }, in the order their keys go (SKILL_KEYS)
        self.toml_path = Path(toml_path).resolve()
        # a switch between skills standing in different postures (their homes) plays a scripted bridge first:
        # [studio.bridge] first, second, together = joint patterns, BRIDGE_EACH_S each (studio_adapter.RobogymLiveSession)
        self._bridge = dict(st.get("bridge", {}))
        self._group_patterns = st.get("joint_groups", {})
        self._references = manifest.get("references", {})
        self.targets = [TrainTarget("cpu", "This machine (CPU)", GYM / "robogym" / "cli.py", ("train",),
                                    resume_file="model.pt", max_envs=4096, default_steps=20e6, default_envs=1024)]
        self.profiles = {f"gpu:{p.name}": p for p in remote_profiles()}
        self.targets += [TrainTarget(tid, f"Remote GPU: {p.name} ({p.where()})", Path(__file__), resume_file="model.pt",
                                     remote=True, where=p.where(), max_envs=65536, default_steps=100e6,
                                     default_envs=4096, dry_run_flag="--dry-run", status=True)
                         for tid, p in self.profiles.items()]
        self.default_target = "cpu"
        self.run_format = RobogymRuns(self)
        self.command = Command(["forward", "left", "turn"], ["m/s", "m/s", "rad/s"],
                               "commands as robogym's walk tasks train them")

    @property
    def tasks(self) -> list[Task]:
        """The tasks this robot can run (_find_tasks), found again whenever a task file is added or changed or a run
        appears: a Studio left running sees the tasks a training session adds (their keys too: `controls`)."""
        runs = Path(self.runs_dir)
        sig = (tuple(sorted((f.name, f.stat().st_mtime) for f in (GYM / "tasks").glob("*.toml"))),
               tuple(sorted(d.name for d in runs.glob("*") if d.is_dir())) if runs.exists() else ())
        if self.__dict__.get("_tasks_sig") != sig:
            self.__dict__["_tasks"], self.__dict__["_tasks_sig"] = self._find_tasks(), sig
        return self.__dict__["_tasks"]

    def _find_tasks(self) -> list[Task]:
        """The tasks this robot can run: gym/tasks minus those it lacks a reference motion or keyframe for
        (robogym.tasks.unmet_needs), the ones its own runs trained first (newest run first), then the rest by name.
        The first is the task the live session starts in before a policy is picked, so it must be one this robot runs:
        a crab is not offered Mico's get-up."""
        from .tasks import unmet_needs

        keyframes = mjcf_keyframes(self.mjcf)
        names = {"joints": mjcf_keyframes(self.mjcf, "joint"), "bodies": mjcf_keyframes(self.mjcf, "body")}
        runnable = []
        for p in sorted((GYM / "tasks").glob("*.toml")):
            cfg = tomllib.loads(p.read_text())
            if not unmet_needs(cfg, self._references, keyframes, names):
                runnable.append(Task(p.stem, p.stem, (cfg.get("description", "") or "")[:120]))
        runs = sorted((d for d in Path(self.runs_dir).glob("*") if d.is_dir() and self.run_format.ours(d)),
                      key=lambda d: d.stat().st_mtime, reverse=True)
        rank = {t: i for i, t in enumerate(dict.fromkeys(self.run_format.task(d) for d in runs))}
        return sorted(runnable, key=lambda t: rank.get(t.id, len(rank)))

    @property
    def _skills(self) -> dict[str, str]:
        """robot.toml's skills, read again whenever it changes: a skill swapped there takes effect without a restart."""
        sig = self.toml_path.stat().st_mtime_ns
        if self.__dict__.get("_skills_sig") != sig:
            cfg = tomllib.loads(self.toml_path.read_text())
            self.__dict__["_skills_v"] = dict(cfg.get("studio", {}).get("skills", {}))
            self.__dict__["_skills_sig"] = sig
        return self.__dict__["_skills_v"]

    @_skills.setter
    def _skills(self, skills: dict[str, str]) -> None:
        """Skills set by hand (tests): kept until robot.toml changes."""
        self.__dict__["_skills_v"], self.__dict__["_skills_sig"] = dict(skills), self.toml_path.stat().st_mtime_ns

    @property
    def skills_sig(self) -> str:  # noqa: D401  (Robot reads it as an attribute)
        """The skills as robot.toml has them now (label=task): with each live frame, so an older page reloads them."""
        return ",".join(f"{label}={task}" for label, task in self._skills.items())

    @property
    def skill_tasks(self) -> list[str]:  # noqa: D401  (Robot reads it as an attribute)
        """The skills' tasks this robot can run, in robot.toml's order: the Policies tab runs one policy of each."""
        have = {t.id for t in self.tasks}
        return [t for t in self._skills.values() if t in have]

    # ------------------------------------------------------------------------------------------ robogym robot
    @property
    def rg(self):
        """The robot as robogym loads it (sensors, collisions, servo model, settled home pose), loaded again whenever
        its manifest changes: a Studio left running sees the reference motions a training session adds to it."""
        sig = self.manifest_path.stat().st_mtime_ns
        if self.__dict__.get("_rg_sig") != sig:
            self.__dict__["_rg"], self.__dict__["_rg_sig"] = load_robot(str(self.manifest_path), n_variants=1), sig
        return self.__dict__["_rg"]

    def reload(self) -> None:
        """The model's files changed: load the robot again (its settled home pose with them)."""
        self.__dict__.pop("_rg_sig", None)

    @property
    def control_dt(self) -> float:  # noqa: D401  (Robot reads it as an attribute)
        return self.rg.dt

    @property
    def label_height(self) -> float:
        return max(0.15, 2.5 * self.rg.home_height)

    @property
    def contacts(self) -> list[str]:
        return list(self.rg.feet)

    @property
    def joint_groups(self) -> dict[str, list[str]]:
        joints = list(self.rg.joints)
        out = {}
        for group, patterns in self._group_patterns.items():
            out[group] = [j for j in joints if any(fnmatch.fnmatch(j, p) for p in patterns)]
        return out

    @property
    def controls(self) -> list[Control]:
        """The live drive's keys, each for the policies of the tasks it suits (Control.tasks; the Policies tab sends a
        key to the one that suits the policy running):

        - walking (tasks with [commands]): each key asks for the end of its axis's range in the task's own commands,
          what the policy was trained and evaluated to reach, so tasks with different ranges get keys of their own,
          and a direction a task never trains has none (climb-step: forward only). (They asked for 0.6 and 0.3
          heights/s and 0.6 rad/s until 2026-10-19: a third of what the walk tasks train.)
        - a style task with several moves ([[style.move]], expressive's wave and dance): 1, 2, ... hold one;
        - a terrain task ([terrain]): 1, 2, ... start on a band, where its evaluation does (RobogymLiveSession);
        - a task with [stages]: 1, 2, ... its commands; with an [item]: I hands the item over again.
        A task's own inputs (moves, bands, commands, the item) are `current`: in skills mode, only the running
        skill's work."""
        h = self.rg.home_height
        r = lambda x_: round(float(x_), 3)
        cfgs = {t.id: load_task(t.id) for t in self.tasks}
        walks: dict[tuple, list[str]] = {}
        for tid, cfg in cfgs.items():
            if c := cfg.get("commands"):                # robogym's Env: a range left out is [0, 0]
                ends = tuple(tuple(float(v) for v in c.get(k, [0.0, 0.0])) for k in ("forward", "sideways", "turn"))
                walks.setdefault(ends, []).append(tid)
        if not walks:                                   # a robot with no walk task: the walk tasks' own ends
            walks[((-1.5, 2.0), (-1.0, 1.0), (-1.0, 1.0))] = []
        out = []                                        # the most widely trained ranges first: the legend shows them
        for (fw, sw, tn), tasks in sorted(walks.items(), key=lambda kv: -len(kv[1])):   # when no walk is running
            for keys, label, axis, end, unit in ((["w", "arrowup"], "forward", 0, fw[1], h),
                                                 (["s", "arrowdown"], "backward", 0, fw[0], h),
                                                 (["a", "arrowleft"], "left", 1, sw[1], h),
                                                 (["d", "arrowright"], "right", 1, sw[0], h),
                                                 (["q"], "turn left", 2, tn[1], 1.0),
                                                 (["e"], "turn right", 2, tn[0], 1.0)):
                if end * (1 if label in ("forward", "left", "turn left") else -1) > 0:
                    out.append(Control(keys, label, "Walk", axis=axis, value=r(end * unit), tasks=list(tasks)))
        for tid, cfg in cfgs.items():
            moves = cfg.get("style", {}).get("move", [])
            if len(moves) > 1:
                out += [Control([str(k + 1)], m.get("name", f"move {k + 1}"), "Move", send={"type": "move", "move": k},
                                tasks=[tid], current=True) for k, m in enumerate(moves[:9])]
            bands = cfg.get("terrain", {}).get("band", [])
            out += [Control([str(k + 1)], b.get("name", b["kind"]), "Start on", send={"type": "band", "band": k},
                            tasks=[tid], current=True) for k, b in enumerate(bands[:9])]
            stages = cfg.get("stages", {}).get("names", [])
            out += [Control([str(k + 1)], name, "Command", send={"type": "stage", "stage": k}, tasks=[tid],
                            current=True) for k, name in enumerate(stages[:9])]
        if items := [tid for tid, cfg in cfgs.items() if cfg.get("item")]:
            out.append(Control(["i"], "new item", "Item", send={"type": "new_item"}, tasks=items, current=True))
        skills = [(label, task) for label, task in self._skills.items() if task in self.skill_tasks]
        out += [Control([key], label, "Skill", send={"type": "skill", "task": task}, tasks=[task])
                for key, (label, task) in zip(SKILL_KEYS, skills)]
        out += [Control(["t"], "topple", "Robot", send={"type": "topple"}),
                Control(["f"], "on its back", "Robot", send={"type": "on_back"})]
        return out

    def load_model(self):
        """The design's MJCF with a `home` keyframe: robogym's settled standing pose."""
        import mujoco

        spec = mujoco.MjSpec.from_file(str(self.mjcf))
        model = spec.compile()
        q = np.array(self.rg.settled_qpos, float)
        if len(q) == model.nq:
            spec.add_key(name="home", qpos=q)
            model = spec.compile()
        return model

    # ------------------------------------------------------------------------------------------ training
    def train_command(self, target, name, task, total_steps, n_envs, seed, resume) -> list[str]:
        iterations = max(1, math.ceil(total_steps / (n_envs * HORIZON)))
        if target.remote:
            cmd = ["-m", "robogym.studio_adapter", "remote-train", "--profile", self.profiles[target.id].name,
                   "--manifest", str(self.manifest_path), "--name", name, "--task", task, "--worlds", str(n_envs),
                   "--iterations", str(iterations), "--seed", str(seed)]
            return cmd + (["--resume"] if resume else [])
        cmd = ["-m", "robogym.cli", "train", "--robot", str(self.manifest_path), "--task", task,
               "--run", f"runs/{name}", "--worlds", str(n_envs), "--iterations", str(iterations), "--seed", str(seed)]
        if resume:
            cmd += ["--resume", f"runs/{name}/model.pt"]
        return cmd

    def follow_command(self, target, name) -> list[str] | None:
        if not target.remote:
            return None
        return ["-m", "robogym.studio_adapter", "remote-follow", "--profile", self.profiles[target.id].name,
                "--manifest", str(self.manifest_path), "--name", name]

    def remote_status(self, target) -> dict | None:
        """The profile's GPUs and the robogym runs started there (`robogym remote status`), this robot's marked."""
        profile = self.profiles.get(target.id)
        if profile is None:
            return None
        return server_status(rg_remote.Remote(profile), profile, self.manifest_path.stem)

    def parse_training_command(self, args: list[str]):
        """A `robogym train --robot <this manifest> --run runs/<name>` process (module or console script), or this
        module following a remote run of this robot (remote-train, remote-follow)."""
        if not args or not Path(args[0]).name.lower().startswith("python"):
            return None
        for sub in ("remote-train", "remote-follow"):
            if sub in args and any(a == "robogym.studio_adapter" or a.endswith("studio_adapter.py") for a in args[:5]):
                rest = args[args.index(sub) + 1:]
                opt = {rest[i]: rest[i + 1] for i in range(len(rest) - 1) if rest[i].startswith("--")}
                manifest = opt.get("--manifest", "")
                if Path(manifest).resolve() != self.manifest_path:
                    return None
                target = f"gpu:{opt.get('--profile', '')}"
                if "--name" not in opt or target not in self.profiles:
                    return None
                return opt["--name"], args[args.index(sub):], target
        if "train" not in args:
            return None
        if not any(a.endswith("robogym") or a == "robogym.cli" for a in args[:4]):
            return None
        rest = args[args.index("train") + 1:]
        opt = {rest[i]: rest[i + 1] for i in range(len(rest) - 1) if rest[i].startswith("--")}
        robot = opt.get("--robot", "")
        if Path(robot).stem != self.manifest_path.stem and Path(robot).resolve() != self.manifest_path:
            return None
        run = opt.get("--run")
        return (Path(run).name, rest, "cpu") if run else None

    def run_task(self, run_dir: Path) -> str:
        return self.run_format.task(run_dir)

    def obs_dim(self) -> int | None:
        return None  # each run is checked against its own task (RobogymRuns.checkpoints)

    # ------------------------------------------------------------------------------------------ live drive
    def make_env(self, task: str, seconds: float, randomize: bool, command):
        env = LiveEnv(self.rg, load_task(task), randomize)
        if command is not None:
            env.set_command(command)
        return env

    def spaces_env(self):
        return self.make_env(self.tasks[0].id, 10.0, False, None)

    def set_command(self, env, command) -> None:
        env.set_command(command)

    def push(self, env, strength: float) -> None:
        # Studio's push strengths (0.25, 1.5 m/s) suit a robot about 0.19 m tall: scale them to this one's height.
        env.env.sim.push(np.array([0]), strength * self.rg.home_height / 0.19)

    def qpos(self, env):
        return env.env.sim.qpos[0, :env.env.base_robot.model.nq]       # the robot's own (a task's object comes after)

    def frame_info(self, env) -> dict:
        e = env.env
        out = {"velocity": [float(e.vel_avg[0, 0]), float(e.vel_avg[0, 1]), float(e.turn_avg[0])],
               "contact": [int(c) for c in e.contact[0]],
               "command": [float(v) for v in e.command[0]]}        # as applied: within the task's trained ranges
        if e.item is not None:                                     # a task's item ([item]): its boxes where they are
            a = e.item_qadr                                        # (none while the person keeps it, parked)
            out["items"] = [{"pos": [float(v) for v in e.sim.qpos[0, a:a + 3]],
                             "quat": [float(v) for v in e.sim.qpos[0, a + 3:a + 7]],
                             "boxes": [{"half": b["half"].tolist(), "pos": b["pos"].tolist()} for b in e.item.boxes]}
                            ] if bool(e.item_placed[0]) else []
            out["item"] = env.item_view()
        return out

    def live_session(self, store):
        return RobogymLiveSession(self, store)


class RobogymLiveSession(LiveSession):
    """The live drive, plus the keys a task's own inputs need (RobogymRobot.controls): {type: "move", move: k} holds a
    style task's move input at k; {type: "band", band: k} starts a terrain task on band k, as evaluate_terrain does,
    and every reset (R, or after a fall) starts there again until another task's policy is loaded. Each frame says
    what the policy was trained for (`status`); the first frame of each env carries its terrain (`terrain`: the height
    field, or null), for the view. A task with an [item]: {type: "new_item"} hands it over again (I), {type:
    "item_spot", spot: [ahead, right, up (m), turn (deg)]} or {type: "item_spot", random: true} says where the
    person holds it ahead of the crab (grasp-seek's take), for every skill's world; each frame's `item` is
    LiveEnv.item_view."""

    def __init__(self, robot, store):
        self.band: int | None = None
        self._scene_sent = False
        self.skills: dict | None = None               # skills mode: {"envs": {task: LiveEnv}, "policies": {task: policy}}
        self.skill_runs: dict[str, str] | None = None
        self._back_to: str | None = None              # the skill a fall interrupted (get-up hands back to it)
        self._stood = 0
        self._bridge: dict | None = None              # a posture bridge under way (_start_bridge)
        self._still = 0                               # steps the skill a learned switch handed over to stands first
        self.item_spot: tuple | None = None           # where the person holds an item ahead (LiveEnv.set_item_spot)
        super().__init__(robot, store)

    def set_policy(self, run: str, file: str) -> None:
        env = self.env
        super().set_policy(run, file)
        if self.env is not env:                         # another task: a new env
            self.band, self._scene_sent = None, False
            self._spot_to([self.env])

    def _spot_to(self, envs) -> None:
        if self.item_spot is not None:
            for e in envs:
                e.set_item_spot(self.item_spot)

    def handle(self, msg: dict) -> bool:
        kind = msg.get("type")
        if kind == "skills":
            self.set_skills(msg.get("runs") if msg.get("enabled", True) else None)
        elif kind == "skill":
            self.switch(str(msg["task"]))
        elif kind == "move":
            self.env.set_move(int(msg["move"]))
        elif kind == "stage":
            self.env.set_stage(int(msg["stage"]))
        elif kind == "new_item":
            self.env.new_item()
        elif kind == "item_spot":
            self.item_spot = self.env.random_item_spot() if msg.get("random") else tuple(float(v) for v in msg["spot"])
            self._spot_to((self.skills or {}).get("envs", {}).values() or [self.env])
        elif kind == "target":                          # a [target] task's spot: [ahead, left] m from the robot as it
            self.target_spot = self.env.spot_from(msg["spot"]) if "spot" in msg else tuple(msg["world"])  # stands,
            for e in (self.skills or {}).get("envs", {}).values() or [self.env]:           # or world [x, y]
                e.set_target(self.target_spot)
        elif kind == "topple":
            if self._bridge:                            # (mid-bridge: the robot is in the bridge's world)
                self._bridge = None
            self.env.topple()
        elif kind == "on_back":
            self._bridge = None
            self.obs = self.env.turn_over()
            self.fell_at = None
        elif kind == "band":
            if self.env.env.terrain is None:
                raise ValueError(f"{self.task} has no terrain")
            self.band = int(msg["band"])
            self.reset()
        else:
            return super().handle(msg)
        return True

    # ------------------------------------------------------------------ skills mode
    def set_skills(self, runs: dict | None) -> None:
        """Skills mode with one run per skill task (its best checkpoint; a task left out or None has none), or off
        for runs=None. Each skill has its own world, the robot handed from one to the next (LiveEnv.take_over)."""
        if runs is None:
            self.skills = self.skill_runs = None
            return
        envs, policies, used = {}, {}, {}
        for task in self.robot.skill_tasks:
            run = runs.get(task)
            if not run:
                continue
            if self.store.task(run) != task:
                raise ValueError(f"{run} is a {self.store.task(run)} run, not {task}")
            ck = self.store.best(run)
            if ck is None:
                raise ValueError(f"{run} has no checkpoint compatible with the current env")
            policies[task] = self.store.load(run, ck["file"])
            envs[task] = LiveEnv(self.robot.rg, load_task(task), False, auto_reset=False)
            used[task] = f"{run}/{ck['label']}"
        if not envs:
            stale = set(runs) - set(self.robot.skill_tasks)
            raise ValueError("the robot's skills have changed since this page loaded: reload it" if stale and
                             any(runs.values()) else "no skill has a policy picked")
        self.skills, self.skill_runs = {"envs": envs, "policies": policies}, used
        for e in envs.values():
            e.set_command(self.command if self.command is not None else np.zeros(3))
        self._spot_to(envs.values())
        self._scene_sent = False                       # (no terrain in skills mode: the view clears one)
        self._enter(next(iter(envs)))

    def _enter(self, task: str) -> None:
        """Start skills mode afresh in `task`: standing at home."""
        self.env, self.task, self.policy = self.skills["envs"][task], task, self.skills["policies"][task]
        self.obs, _ = self.env.reset()
        self.steps, self.fell_at, self._back_to, self._stood = 0, None, None, 0

    def switch(self, task: str, bridge: bool = True, trained: bool = False) -> None:
        if not self.skills or task not in self.skills["envs"]:
            return
        if self._bridge:                              # mid-bridge: go there once it ends
            self._bridge["then"] = task
            return
        if task == self.task:
            return
        if bridge and self._start_bridge(task):
            return
        new = self.skills["envs"][task]
        if (new.env.ref_cfg or {}).get("home_at_start"):   # a motion from standing (a flip): it begins at once, as
            trained = True                                  # trained (no slow blend into its first steps)
        if trained:                                   # (walking off at once while raising the claws, after a walk
            new.set_command(np.zeros(3))              # at 0.15 m/s: it tipped onto them, 31 deg)
        self.obs = new.take_over(self.env, blend=not trained)
        self.env, self.task, self.policy = new, task, self.skills["policies"][task]
        self.fell_at, self._stood = None, 0
        self._still = int(round(STILL_S / self.robot.rg.dt)) if trained else 0

    def _start_bridge(self, task: str) -> bool:
        """Between skills standing in different postures (their homes differ, e.g. the claws down for walking, up for
        dancing), play the robot's [studio.bridge] plan without a policy: raising (to a home further from the robot's
        own), `together` at once, then `first`, then `second`; lowering, `first`, `second`, then `together`. Each
        group over BRIDGE_EACH_S, then BRIDGE_HOLD_S held. Measured on crab-hd1910-hang (2026-10-21, no policy):
        raising so, the body tilts 11 deg; lowering so, 22 deg (both claws over 1 s: 30, tipping). A skill whose task
        trained starts in the posture the robot is in (_trained_from) gets no bridge: it takes over as it learned to."""
        plan = self.robot._bridge
        rg = self.robot.rg
        dst = self.skills["envs"][task]
        h_now, h_next, h_robot = (np.asarray(e, float) for e in (self.env.env.home_np, dst.env.home_np, rg.home))
        if np.abs(h_next - h_now).max() < BRIDGE_RAD:
            return False
        if self._trained_from(task, h_now):           # its policy learned this transition, from standing at home:
            moving = self.command is not None and bool(np.abs(self.command).any())   # stop first if walking (at
            q = np.asarray(self.env.env.sim.joint_pos, float)[0]      # 0.15 m/s: 8-14 deg, 35-50 without), ease a
            target = h_now                                            # stance that has drifted back home, then
            if PRE_POSE and plan:
                arm = np.array([any(fnmatch.fnmatch(j, p_) for g in ("first", "second") for p_ in plan.get(g, []))
                                for j in rg.joints])
                if np.abs(h_next - h_robot).max() > np.abs(h_now - h_robot).max():
                    target = np.where(arm, h_now, h_next)    # raising: the legs first take the next skill's stance,
                elif PRE_POSE_LOWER:                         # the arms (the plan's groups) still down; lowering: the
                    target = np.where(arm, h_next, h_now)    # arms down first, the legs still in this one's
            if not moving and np.abs(q - target).max() <= STANCE_RAD:  # hand over (crab-hd1910-hang, 2026-10-21: its
                self.switch(task, bridge=False, trained=True)          # walk sags 0.55 rad in 20 s standing, and the
                return True                                            # claws-up walk then tipped onto its claws)
            self.env.set_command(np.zeros(3))
            self._bridge = {"env": self.env, "settle": int(round(BRIDGE_SETTLE_S / rg.dt)) if moving else 0,
                            "trained": True, "home": target, "then": task, "label": "stopping" if moving else "settling"}
            return True
        if not plan:
            return False
        raising = np.abs(h_next - h_robot).max() > np.abs(h_now - h_robot).max()
        groups = {k: np.array([any(fnmatch.fnmatch(j, p_) for p_ in plan.get(k, [])) for j in rg.joints])
                  for k in ("first", "second", "together")}
        order = ["together", "first", "second"] if raising else ["first", "second", "together"]
        home = {j: float(v) for j, v in zip(rg.joints, h_next) if abs(v - h_robot[rg.joints.index(j)]) > 1e-6}
        cache = self.__dict__.setdefault("_bridges", {})
        key = tuple(sorted(home.items()))
        if key not in cache:                          # a plain walk task standing in the next skill's posture
            cache[key] = LiveEnv(rg, dict(load_task("walk-v4"), name="bridge", home=home), False, auto_reset=False)
        b = cache[key]
        b.set_command(np.zeros(3))
        self.env.set_command(np.zeros(3))             # stop first (a stride's feet in the air tipped it 42 deg)
        self._bridge = {"env": b, "to": h_next, "groups": groups, "order": order, "k": 0, "then": task,
                        "settle": int(round(BRIDGE_SETTLE_S / rg.dt)), "label": "raising" if raising else "lowering"}
        return True

    def _trained_from(self, task: str, h_now: np.ndarray) -> bool:
        """Whether `task` trained starts in the posture the robot stands in now (its [start] states robot_home, or
        pose_of:<a task> with that task's home): then its policy has learned the switch and needs no bridge."""
        rg = self.robot.rg
        for state in load_task(task).get("start", {}).get("states", {}):
            if state == "robot_home":
                h = rg.home
            elif state.startswith("pose_of:"):
                h = task_home(rg, load_task(state.split(":", 1)[1]))
            else:
                continue
            if np.abs(np.asarray(h, float) - h_now).max() < BRIDGE_RAD:
                return True
        return False

    def _bridge_step(self):
        br = self._bridge
        if br.get("trained"):                         # stop under the current policy, ease the stance home, then
            if br["settle"] > 0:                      # hand over
                self.obs, _, terminated, _, _ = self.env.step(self.act())
                br["settle"] -= 1
            else:
                if "from" not in br:
                    q = np.asarray(self.env.env.sim.joint_pos, float)[0]
                    br["from"], br["k"] = self.env.target(), 0
                    br["n"] = int(round(STANCE_S / self.robot.rg.dt)) if np.abs(q - br["home"]).max() > STANCE_RAD else 0
                    br["label"] = "settling"
                u = min(1.0, (br["k"] + 1) / max(br["n"], 1))
                u = u * u * (3 - 2 * u)
                self.obs, _, terminated, _, _ = self.env.drive(br["from"] + (br["home"] - br["from"]) * u)
                br["k"] += 1
            if terminated:                            # it fell anyway: as from any fall
                self._bridge = None
                getup = self._getup()
                if getup:
                    self._back_to = br["then"]
                    self.switch(getup, bridge=False)
            elif "from" in br and br["k"] >= br["n"] + BRIDGE_HOLD_S / self.robot.rg.dt:
                self._bridge = None
                self.env.set_command(self.command if self.command is not None else np.zeros(3))
                self.switch(br["then"], bridge=False, trained=True)
            return
        if br["settle"]:                              # the current skill comes to a stop under its own policy
            self.obs, _, terminated, _, _ = self.env.step(self.act())
            br["settle"] -= 1
            if not br["settle"] and not terminated:
                b = br["env"]
                b.take_over(self.env)
                b.env.action_filter, b._blend = b._filter, 0
                br["from"] = self.env.target()
                self.env.set_command(self.command if self.command is not None else np.zeros(3))
                self.env = b
            elif terminated:
                br["settle"], br["k"] = 0, 0
                br["from"] = self.env.target()
                br["env"] = self.env
            return
        each = BRIDGE_EACH_S / self.robot.rg.dt
        q = br["to"].copy()
        moved = np.zeros(len(q), bool)
        for i, g in enumerate(br["order"]):
            m = br["groups"][g] & ~moved
            if g == "together" and i == 0:            # (raising: at once, while the first group starts)
                u = 1.0
            else:
                slot = i - (1 if br["order"][0] == "together" else 0)
                u = min(1.0, max(0.0, (br["k"] - slot * each) / each))
            u = u * u * (3 - 2 * u)
            q[m] = br["from"][m] + (br["to"][m] - br["from"][m]) * u
            moved |= m
        self.obs, _, terminated, _, _ = br["env"].drive(q)
        br["k"] += 1
        slots = len(br["order"]) - (1 if br["order"][0] == "together" else 0)
        if terminated:                                # it fell anyway: as from any fall
            self._bridge = None
            getup = self._getup()
            if getup:
                self._back_to = br["then"]
                self.switch(getup, bridge=False)
        elif br["k"] >= slots * each + BRIDGE_HOLD_S / self.robot.rg.dt:
            self._bridge = None
            self.switch(br["then"], bridge=False)

    def _getup(self) -> str | None:
        return next((t for t in (self.skills or {}).get("envs", {}) if t.startswith("getup")), None)

    def set_command(self, cmd) -> None:
        if self._still:                               # (kept for when the handed-over skill has stood)
            self.command = np.asarray(cmd, dtype=float)
        else:
            super().set_command(cmd)
        for e in (self.skills or {}).get("envs", {}).values():
            if not (self._still and e is self.env):
                e.set_command(self.command)

    def step(self) -> dict:
        if not self.skills:
            return super().step()
        if self._bridge:
            self._bridge_step()
            self.steps += 1
            return self.frame()
        self.obs, _, terminated, _, _ = self.env.step(self.act())
        self.steps += 1
        if self._still:
            self._still -= 1
            if not self._still:
                self.env.set_command(self.command if self.command is not None else np.zeros(3))
        getup = self._getup()
        if self.task == getup and self._back_to:
            self._stood = self._stood + 1 if self.env.standing() else 0
            if self._stood * self.dt >= 0.5:          # up for half a second: back to what the fall interrupted
                self.switch(self._back_to)
                self._back_to = None
        elif terminated and getup:                    # (fallen: straight to the get-up, no bridge)
            self._back_to = self.task
            self.switch(getup, bridge=False)
        elif terminated:                              # no get-up skill: start again standing, as the base session does
            if self.fell_at is None:
                self.fell_at = time.time()
            elif time.time() - self.fell_at > 1.0:
                self._enter(self.task)
        return self.frame()

    def reset(self) -> None:
        if self.skills:
            return self._enter(next(iter(self.skills["envs"])))
        if self.band is None or self.env.env.terrain is None:
            return super().reset()
        self.obs = self.env.start_on_band(self.band)
        self.steps, self.fell_at = 0, None

    def frame(self) -> dict:
        f = super().frame()
        f["status"] = self.env.status()
        if self.env.env.spot_cfg is not None:           # a [target] task: where its spot is (world x, y; m)
            f["target"] = [float(v) for v in np.asarray(self.env.env.spot_xy, float)[0]]
        f["skills_sig"] = self.robot.skills_sig
        if self.skills:
            labels = {t: label for label, t in self.robot._skills.items()}
            f["skill"] = (f"{self._bridge['label']} for {labels.get(self._bridge['then'], self._bridge['then'])}"
                          if self._bridge else labels.get(self.task, self.task) + (" (after a fall)" if self._back_to else ""))
            f["skill_runs"] = self.skill_runs
        if not self._scene_sent:
            f["terrain"] = self.env.terrain_view()
            self._scene_sent = True
        return f


class LiveEnv:
    """One robogym world behind the gymnasium calls Robot Studio's live session makes."""

    def __init__(self, robot, task: dict, randomize: bool, auto_reset: bool = True):
        self.robot, self.task = robot, task
        self.env = Env(robot, task, 1, evaluate=not randomize, auto_reset=auto_reset)
        self._blend = 0                                # steps left of a skill switch's slow action filter
        self._filter = self.env.action_filter
        self.dt = robot.dt
        self.action_space = type("Space", (), {"shape": (robot.n,)})()
        self._command = np.zeros(3)
        self._starts: list | None = None               # a skill's evaluation starts (getting up), built at the first reset
        self._resets = 0
        if (f := self._front()) is not None:           # an item held ahead: at the box's centre, level, as evaluated
            self.env.item_spot = tuple(0.5 * sum(f[a]) for a in ("x", "y", "z")) + (0.0,)

    def set_command(self, command) -> None:
        self._command = np.asarray(command, float)[:3]
        if self.task.get("commands"):                  # within the ranges it trained (climb-step: forward only, from
            self._command = np.clip(self._command, self.env.cmd_lo_np, self.env.cmd_hi_np)   # 0.5 heights/s)
        self.env.command[:] = self._command            # robogym's command is in m/s and rad/s already

    def spot_from(self, spot) -> tuple:
        """World (x, y) of a spot given as [ahead, left] (m) of the robot where it stands and faces now."""
        s = self.env.sim
        yaw = float(np.asarray(_yaw(np, np.asarray(s.base_quat, float)))[0])
        x, y = (float(v) for v in np.asarray(s.base_pos, float)[0, :2])
        a, l = float(spot[0]), float(spot[1])
        return (x + a * math.cos(yaw) - l * math.sin(yaw), y + a * math.sin(yaw) + l * math.cos(yaw))

    def set_target(self, xy) -> None:
        """A [target] task's spot at world (x, y), kept there (the live drive moves it; other tasks ignore it)."""
        if self.env.spot_cfg is not None:
            self.env.set_target(xy)
            self._spot = tuple(float(v) for v in xy)

    def set_move(self, move: int) -> None:
        if self.env.moves is None or not 0 <= move < len(self.env.moves):
            raise ValueError(f"{self.task['name']} has no move {move}")
        self.env.set_move(move)

    def set_stage(self, stage: int) -> None:
        """The operator's command (a task with [stages]: grasp-carry's offer, grip)."""
        if self.env.stages is None or not 0 <= stage < len(self.env.stages):
            raise ValueError(f"{self.task['name']} has no command {stage}")
        self.env.set_stage(stage)

    # ------------------------------------------------------------------ a task's item (the Policies tab's Item panel)
    def _front(self) -> dict | None:
        """[item.hand] front, for an item the person holds still ahead of the crab ("in_front"); else None."""
        e = self.env
        return e.item_hand["front"] if e.item is not None and e.item_mode == "in_front" else None

    def set_item_spot(self, spot) -> None:
        """Where the person holds the item ahead of the crab, from its next hand-over on: (ahead, right, up, turn) in
        m and deg, the robot's frame where it stands then (up: above the floor; turn: the blade's end toward the front).
        A world whose item is handed into the claw ignores it."""
        if self._front() is not None:
            ahead, right, up, turn = (float(v) for v in spot)
            self.env.item_spot = (ahead, -right, up, math.radians(turn))

    def random_item_spot(self) -> tuple:
        """A spot drawn from the box training holds the item in ([item.hand] front), as set_item_spot takes it."""
        f = self._front()
        if f is None:
            raise ValueError(f"{self.task['name']}: its item is handed into the claw, not held ahead")
        u = lambda lo, hi: float(np.random.uniform(lo, hi))          # noqa: E731
        yaw = float(f.get("yaw_deg", 20.0))
        return u(*f["x"]), -u(*f["y"]), u(*f["z"]), u(-yaw, yaw)

    def new_item(self) -> None:
        """Hand the item over again (Studio's I): the person takes it back and the task's first command starts over
        from where the robot is (grasp-carry's offer, grasp-seek's take)."""
        e = self.env
        if e.item is None:
            raise ValueError(f"{self.task['name']} has no item")
        mask = e.xp.bools(1, True)
        e._item_start(mask)
        e.set_stage(0, mask)

    def item_view(self) -> dict | None:
        """The Item panel's state: how the person hands it over (`mode`: "between_jaws" or "in_front"), where the
        hand-over is (`state`: waiting, in_hand, held, dropped), and for an item held ahead the spot it is held at
        (`spot`, as set_item_spot takes it), the box training drew spots from (`box`, the same units) and where the
        next hand-over holds it (`ghost`: pos, quat wxyz, world; boxes)."""
        e = self.env
        if e.item is None:
            return None
        placed, released = bool(e.item_placed[0]), bool(e.item_released[0])
        state = "dropped" if bool(e.item_dropped[0]) else "held" if released else "in_hand" if placed else "waiting"
        out = {"mode": e.item_mode, "state": state}
        f = self._front()
        if f is None:
            return out
        x, y, z, psi = e.item_spot
        yaw = float(np.asarray(_yaw(np, np.asarray(e.sim.base_quat, float)))[0])
        bx, by = (float(v) for v in np.asarray(e.sim.base_pos, float)[0, :2])
        th = 0.5 * (yaw - math.pi / 2 + psi)           # as Env._place_in_front: the blade to the robot's right
        yd = float(f.get("yaw_deg", 20.0))
        out["spot"] = [x, -y, z, math.degrees(psi)]
        out["box"] = [list(f["x"]), sorted(-v for v in f["y"]), list(f["z"]), [-yd, yd]]
        c, s_ = math.cos(yaw), math.sin(yaw)
        out["ghost"] = {"pos": [bx + x * c - y * s_, by + x * s_ + y * c, z],
                        "quat": [math.cos(th), 0.0, 0.0, math.sin(th)],
                        "boxes": [{"half": b["half"].tolist(), "pos": b["pos"].tolist()} for b in e.item.boxes]}
        return out

    def start_on_band(self, k: int):
        """Start as evaluate_terrain does: standing level at home, 15 cm before band k's first feature, mid-band."""
        e = self.env
        T, sr, b = e.terrain, e.robot, e.robot.base_qpos
        band = T.bands[k]
        qpos = np.array(sr.settled_qpos, float)[None]
        qpos[0, b], qpos[0, b + 1] = band.start_x - 0.15, (band.y0 + band.y1) / 2
        qpos[0, b + 2] += float(T.footprint_height(e.xp, qpos[:, b:b + 2], 1.6 * sr.home_height)[0]) + 0.003
        obs = e.reset_to(qpos)
        e.command[:] = self._command
        return obs[0]

    def status(self) -> str:
        """What the policy was trained for, and where it is: shown under the Policies tab's controls."""
        e, out = self.env, []
        if c := self.task.get("commands"):
            r = lambda k: "…".join(f"{v:g}" for v in c.get(k, [0, 0]))
            out.append(f"trained: forward {r('forward')}, sideways {r('sideways')} heights/s, turn {r('turn')} rad/s")
            if not all(lo <= 0 <= hi for lo, hi in zip(e.cmd_lo_np, e.cmd_hi_np)):
                out.append("released, it keeps the nearest trained command")
        elif e.moves is not None:
            out.append("no command: it plays its move on the task's clock")
        if e.move_names:
            out.append(f"move: {e.move_names[int(e.move[0])]}")
        if e.stages is not None:
            out.append(f"told to {e.stages[int(e.stage[0])]} {float(e.stage_t[0]):.1f} s ago")
            if e.item is not None:
                ahead = e.item_mode == "in_front"
                out.append("the item: " + ("dropped" if bool(e.item_dropped[0]) else "held by the claw"
                                           if bool(e.item_released[0]) else "in the person's hand, "
                                           + ("ahead of the crab" if ahead else "in the claw")
                                           if bool(e.item_placed[0]) else "not handed over yet" if ahead
                                           else "waiting for the claw to open"))
        if e.terrain is not None:
            y = float(e.sim.base_pos[0, 1])
            band = next((b.name for b in e.terrain.bands if b.y0 <= y < b.y1), "off the field")
            out.append(f"on {band}, ground {100 * float(e.ground[0]):.1f} cm")
        return " · ".join(out)

    def terrain_view(self) -> dict | None:
        """The terrain's height field for the view (Terrain: row i at y0 + i cell, column j at x0 + j cell), heights
        in 0.01 mm as little-endian uint16, base64; None on flat ground."""
        T = self.env.terrain
        if T is None:
            return None
        q = np.clip(np.round(T.heights / 1e-5), 0, 65535).astype("<u2")
        return {"x0": T.x0, "y0": T.y0, "cell": T.cell, "nrow": T.nrow, "ncol": T.ncol, "scale": 1e-5,
                "heights": base64.b64encode(q.tobytes()).decode()}

    def reset(self, seed: int | None = None):
        if self.env.evaluate and is_skill_task(self.task):
            # a skill starts where its evaluation does, each reset from the next case's poses (on its back, either
            # side, fallen): an evaluation world otherwise starts standing, which leaves getting up nothing to do
            if self._starts is None:
                self._starts = [c for c in skill_cases(self.robot, self.task) if c["start"] != "home"]
            if self._starts:
                c = self._starts[self._resets % len(self._starts)]
                qpos = c["qpos"][(self._resets // len(self._starts)) % len(c["qpos"])][None]
                self._resets += 1
                obs = self.env.reset_to(qpos, goal=c["goal"] if c["goal"] is not None else 0)
                self.env.command[:] = self._command
                return obs[0], {}
        self.env.reset()
        self.env.command[:] = self._command
        return self.env.observe()[0], {}

    def step(self, action):
        self.env.command[:] = self._command            # evaluation worlds keep the command they are given
        if self._blend:
            self._blend -= 1
            if not self._blend:
                self.env.action_filter = self._filter
        obs, reward, terminated, truncated = self.env.step(np.asarray(action, float)[None])
        return obs[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), {}

    def take_over(self, other: "LiveEnv", blend: bool = True):
        """Carry on from another skill's world (a skill switch in the live drive): its pose and velocities, this
        task's own inputs from their start, and its filtered action set so that the joint targets start where the
        other's were, then drift to this policy's under a slow filter for BLEND_S. blend=False starts as training's
        transition starts do (a task whose [start] has the other posture): the action at zero, the task's own filter.
        Returns the observation."""
        e, o = self.env, other.env
        nq, nv = o.base_robot.model.nq, o.base_robot.model.nv
        qpos, qvel = o.sim.qpos[:, :nq].copy(), o.sim.qvel[:, :nv].copy()
        if e.robot.model.nq > nq:              # this task's world has more in it (an item): that, where it starts
            qpos = np.concatenate([qpos, np.asarray(e.robot.settled_qpos, float)[None, nq:]], 1)
            qvel = np.concatenate([qvel, np.zeros((1, e.robot.model.nv - nv))], 1)
        target = o.style_ref + o.action_scale * o.action
        X = e.xp
        e._start(X.bools(1, True), X.asarray(qpos), X.asarray(qvel), X.zeros(1))
        if blend:
            start = X.clip((X.asarray(target) - e.style_ref) / e.action_scale, -e.action_clip, e.action_clip)
            e.action, e.prev_action = start, X.copy(start)
            e.action_filter = min(self._filter, 0.06)
            self._blend = int(round(BLEND_S / self.robot.dt))
        else:
            e.action_filter, self._blend = self._filter, 0
        e.command[:] = self._command
        if e.spot_cfg is not None:                     # the spot where the live drive last put it, else 4 heights ahead
            e.set_target(getattr(self, "_spot", None) or self.spot_from((4 * e.h, 0.0)))
        e._read()
        return e.observe()[0]

    def topple(self) -> None:
        """Knock the robot over (Studio's T): a spin of TOPPLE_SPIN rad/s about its own forward or left axis and a
        lift; a fall it then recovers from, or not (skills mode hands it to the get-up skill)."""
        e = self.env
        e.sim.tumble(np.array([0]), float(np.random.uniform(*TOPPLE_SPIN)), TOPPLE_LIFT * e.h, feet=np.asarray(e.foot_pos))

    def turn_over(self):
        """Put the robot on its back where it stands (Studio's F): turned half a turn about its forward axis, dropped
        from twice its standing height, still. Returns the observation."""
        e = self.env
        X, r = e.xp, e.base_robot
        q = np.asarray(e.sim.qpos, float)[0].copy()
        b = r.base_qpos
        w, x, y, z = q[b + 3:b + 7]
        q[b + 3:b + 7] = (-x, w, z, -y)                   # (the base's quaternion times a half turn about x)
        q[b + 2] = float(np.asarray(e.sim.qpos)[0, b + 2]) + 2.0 * e.h
        e._start(X.bools(1, True), X.asarray(q[None]), X.zeros((1, r.model.nv)), X.zeros(1))
        e._read()
        return e.observe()[0]

    def drive(self, q):
        """A step towards joint targets q (no policy): the action that asks for them, through this env's filter."""
        e = self.env
        act = np.clip((np.asarray(q, float)[None] - e.style_ref) / e.action_scale, -e.action_clip, e.action_clip)
        return self.step(np.asarray(act)[0])

    def target(self) -> np.ndarray:
        e = self.env
        return np.asarray(e.style_ref + e.action_scale * e.action, float)[0]

    def standing(self) -> bool:
        """Upright and at standing height (the skill evaluation's test, less feet and stillness)."""
        s = self.env.sim
        x, y = float(s.base_quat[0, 1]), float(s.base_quat[0, 2])
        return 1.0 - 2.0 * (x * x + y * y) > 0.93 and float(self.env.base_z[0]) > 0.8 * self.robot.home_height


class RobogymRuns:
    """robogym's run folders (gym/runs/<name>/): config.json, history.json, model.pt, policy.onnx + policy.json,
    report.json, log.txt, stream.json/bin. Only the runs trained on this robot's manifest are listed."""

    def __init__(self, robot: RobogymRobot):
        self.robot = robot
        self._configs: dict[str, tuple[float, dict]] = {}
        self._obs_dims: dict[str, int | None] = {}

    def _config(self, d: Path) -> dict:
        f = d / "config.json"
        if not f.exists():
            return {}
        stamp = f.stat().st_mtime
        hit = self._configs.get(str(d))
        if hit and hit[0] == stamp:
            return hit[1]
        try:
            cfg = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            cfg = {}
        self._configs[str(d)] = (stamp, cfg)
        return cfg

    def ours(self, d: Path) -> bool:
        robot = self._config(d).get("robot", "")
        mine = {self.robot.manifest_path, *self.robot.also}
        if not robot:
            return False
        p = Path(robot)
        if not p.suffix:
            return (GYM / "robots" / f"{robot}.toml").resolve() in mine
        path = (GYM / p).resolve()
        # a bundle cut for a GPU run of this robot (RemoteRun.bundle): gym/bundles/<manifest>/<run>/<name>.toml
        # ... or a dated copy of the design cut by hand: gym/bundles/<manifest>-<yyyymmdd>/<name>[-<servo volts>].toml
        # (2026-12-15: Snappy's December runs, trained from crab-hd1910-hang-20261210/, were missing from Studio, which
        # went on offering October's policies)
        stem = self.robot.manifest_path.stem
        bundles = (GYM / "bundles").resolve()
        dated = path.parent.parent == bundles and re.fullmatch(re.escape(stem) + r"-\d{8}", path.parent.name)
        # (by name, not by what is on disk: bundles stay out of git, and a fresh checkout has the runs without them)
        return (path in mine or p.resolve() in mine or bundles / stem in (path.parent, path.parent.parent)
                or bool(dated))

    def hidden(self, runs: Path) -> set[str]:
        return {p.name for p in runs.iterdir() if p.is_dir() and not self.ours(p)}

    def task(self, d: Path) -> str:
        return Path(self._config(d).get("task", "walk")).stem

    def checkpoints(self, d: Path) -> list[dict]:
        if not (d / "policy.onnx").exists():
            return []
        try:
            meta = json.loads((d / "policy.json").read_text())
        except (OSError, json.JSONDecodeError):
            meta = {}
        report = self.report(d) or {}
        it = report.get("iteration")
        steps = it * self._config(d).get("n_worlds", 0) * HORIZON if it else None
        obs = sum(n for _, n in meta.get("observation", [])) or None
        want = self._obs_dim(self.task(d))
        stale = meta.get("model_hash") not in (None, self.robot.rg.model_hash)
        label = (f"it {it}" if it else "latest") + (" (older design)" if stale else "")
        return [{"file": "policy.onnx", "norm": None, "steps": steps, "label": label, "obs_dim": obs,
                 "compatible": want is None or obs is None or obs == want}]

    def _obs_dim(self, task: str) -> int | None:
        """The observation size a policy of `task` takes on this robot, from robogym's layout alone (2026-10-21: it
        built an Env per task, which with terrain and transition tasks took the first run listing minutes and 5 GB)."""
        if task not in self._obs_dims:
            from .tasks import observation_layout
            try:
                self._obs_dims[task] = sum(k for _, k in observation_layout(self.robot.rg, load_task(task)))
            except Exception:
                self._obs_dims[task] = None
        return self._obs_dims[task]

    def has_final(self, d: Path) -> bool:
        log = d / "log.txt"
        return log.exists() and "done in" in log.read_text()[-400:]

    def has_metrics(self, d: Path) -> bool:
        return (d / "history.json").exists()

    def metrics(self, d: Path, max_points: int = 1500) -> dict:
        """history.json as the Training tab's series, keyed by environment steps."""
        from studio.run_formats import decimate

        try:
            history = json.loads((d / "history.json").read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        dt = self.robot.rg.dt
        names = {"ret": "rollout/ep_rew_mean", "sps": "time/fps", "fall_rate": "rollout/fall_rate",
                 "kl": "train/approx_kl", "lr": "train/learning_rate", "std": "train/std",
                 "eval_falls": "eval/falls", "eval_worst": "eval/worst_rms_over_rated"}
        series: dict[str, dict[int, float]] = {}
        for row in history:
            step = int(row["steps"])
            for key, value in row.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    if key in names:
                        series.setdefault(names[key], {})[step] = float(value)
                    elif key.startswith("term/"):
                        series.setdefault("reward_terms/" + key[5:], {})[step] = float(value)
                    elif key.startswith("focus/"):
                        series.setdefault("focus/" + key[6:], {})[step] = float(value)
            if isinstance(row.get("length_s"), (int, float)):
                series.setdefault("rollout/ep_len_mean", {})[step] = row["length_s"] / dt
            for label, tracking in (row.get("eval") or {}).items():
                series.setdefault(f"eval/tracking {label}", {})[step] = float(tracking)
        return decimate(series, max_points)

    def report(self, d: Path) -> dict | None:
        try:
            return json.loads((d / "report.json").read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def load_policy(self, d: Path, ck: dict):
        return OnnxPolicy(d / ck["file"])

    def policy_files(self, d: Path, ck: dict) -> list[Path]:
        return [d / ck["file"]]


class OnnxPolicy:
    """robogym's policy.onnx: the observation normaliser is inside the network; the output is the action mean."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def act(self, obs):
        return self.session.run(None, {"obs": np.asarray(obs, np.float32)[None]})[0][0]



# ---------------------------------------------------------------------------------------------- remote GPUs
def remote_profiles(config: Path | None = None) -> list:
    """Every valid profile in your remote.toml (robogym.remote; none if you have no file)."""
    config = Path(config or rg_remote.CONFIG)
    if not config.exists():
        return []
    try:
        cfg = tomllib.loads(config.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return []
    out = []
    for name, p in (cfg.get("profiles") or {}).items():
        try:
            out.append(rg_remote.Profile(name=name, **p))
        except (TypeError, ValueError):
            continue
    return out


def gym_folder(profile) -> str:
    """robogym's folder under the profile's root on the server: gym/ in a synced workspace, the root itself when only
    gym/ is synced there (layout "gym")."""
    return "gym" if profile.layout == "workspace" else "."


def _under(folder: str, *parts: str) -> str:
    return "/".join(p for p in (folder if folder != "." else "", *parts) if p)


def server_status(rem, profile, stem: str) -> dict:
    """A profile's GPUs and the robogym runs `robogym remote` started under its root; `mine` marks those of the robot
    whose manifest is `stem`, `here` those mirrored into this machine's gym/runs."""
    gpus = rem.gpus()
    prefix = _under(gym_folder(profile), "runs") + "/"
    runs = []
    for r in rem.runs():
        run_dir = r.get("run_dir", "")
        if not run_dir.startswith(prefix):
            continue
        cmd = r.get("command", "")
        name = run_dir[len(prefix):].split("/")[0]
        runs.append({"name": name, "run_dir": run_dir, "gpu": r.get("gpu"), "pid": r.get("pid"),
                     "start": r.get("start"), "user": r.get("user"), "alive": bool(r.get("alive")),
                     "mine": f"bundles/{stem}/" in cmd or f"robots/{stem}.toml" in cmd or f"--robot {stem} " in cmd,
                     "here": (GYM / "runs" / name / "remote.json").exists()})
    return {"profile": profile.name, "where": profile.where(), "host": profile.host, "root": profile.root,
            "gpus": gpus, "runs": runs}


class RemoteRun:
    """A robogym training on one of your remote GPUs (a robogym.remote profile), started and mirrored from here: see
    this module's docstring. `remote` replaces robogym.remote.Remote (tests); `say` prints progress."""

    EVERY = 15.0  # s between two copies of the run

    def __init__(self, profile, name: str, remote=None, gym: Path = GYM, say=None):
        from studio.runs import check_name

        self.p = profile
        self.rem = remote or rg_remote.Remote(profile)
        self.name = check_name(name)
        self.gym = gym
        self.folder = gym_folder(profile)
        self.run_rel = _under(self.folder, "runs", name)  # the run's folder under the server's root
        self.local = gym / "runs" / name
        self.say = say or (lambda msg: print(f"[remote {time.strftime('%H:%M:%S')}] {msg}", flush=True))
        self.log_offset = 0
        self.pending: str | None = None  # "interrupt" (Ctrl-C) or "kill" (SIGTERM), handled by follow()
        self.quit = False  # a second Ctrl-C: stop following, the run goes on

    def server(self, rel: str) -> str:
        return f"{self.p.host}:{self.p.root}/{rel}"

    # ------------------------------------------------------------------------------------------ start
    def bundle_paths(self, manifest: Path) -> tuple[Path, str]:
        """The local bundle folder for this run, and its manifest relative to gym/ (as the server's robogym gets it)."""
        name = tomllib.loads(manifest.read_text())["name"]
        return self.gym / "bundles" / manifest.stem / self.name, f"bundles/{manifest.stem}/{self.name}/{name}.toml"

    def train_command(self, robot_rel: str, task: str, worlds: int, iterations: int, seed: int, resume: bool) -> str:
        args = ["-m", "robogym.cli", "train", "--robot", robot_rel, "--task", task, "--run", f"runs/{self.name}",
                "--worlds", str(worlds), "--iterations", str(iterations), "--seed", str(seed), "--backend", "gpu",
                "--no-clips"]
        if resume:
            args += ["--resume", f"runs/{self.name}/model.pt"]
        return "{python} -u " + shlex.join(args)

    def plan(self, manifest: Path, task: str, worlds: int, iterations: int, seed: int, resume: bool = False,
             gpu: str = "auto") -> tuple[list[str], str, Path, str]:
        bundle, robot_rel = self.bundle_paths(manifest)
        cmd = self.train_command(robot_rel, task, worlds, iterations, seed, resume)
        where = (f"the least used of {self.p.where()}" if gpu == "auto" else self.p.where(int(gpu)))
        steps = [f"freeze {manifest.name} into gym/{bundle.relative_to(self.gym).as_posix()}/ (robogym bundle)",
                 f"sync the repository's code to {self.p.host}:{self.p.root} (robogym remote sync, {self.p.layout} "
                 "layout)",
                 f"copy the bundle to {self.server(_under(self.folder, robot_rel.rsplit('/', 1)[0]))}/"]
        if resume:
            steps.append(f"copy gym/runs/{self.name}/model.pt (and trainer.pt) to {self.server(self.run_rel)}/")
        steps += [f"start on {where}, in {self.p.root}/{self.folder}: {cmd.replace('{python}', self.p.python)}",
                  f"mirror {self.server(self.run_rel)}/ into gym/runs/{self.name}/ every {self.EVERY:g} s until it "
                  "ends (Ctrl-C: the run saves and stops; SIGTERM: it is killed)"]
        return steps, cmd, bundle, robot_rel

    def start(self, manifest: Path, task: str, worlds: int, iterations: int, seed: int, resume: bool = False,
              gpu: str = "auto", dry_run: bool = False) -> dict | None:
        """Bundle, sync, copy and launch; the run's remote.json (None for a dry run, which only prints the plan)."""
        steps, cmd, bundle, robot_rel = self.plan(manifest, task, worlds, iterations, seed, resume, gpu)
        self.say(("dry run, nothing was done. The plan:\n  " if dry_run else "plan:\n  ")
                 + "\n  ".join(f"{i + 1}. {s}" for i, s in enumerate(steps)))
        if dry_run:
            return None
        if resume and not (self.local / "model.pt").exists():
            raise SystemExit(f"cannot resume: gym/runs/{self.name}/model.pt is not here")
        import shutil

        from .robot import bundle as make_bundle

        if bundle.exists():
            shutil.rmtree(bundle)
        make_bundle(str(manifest), bundle)
        self.say(f"bundled {robot_rel}")
        self.rem.sync()
        self.say(f"synced the code to {self.p.host}:{self.p.root}")
        remote_bundle = _under(self.folder, robot_rel.rsplit("/", 1)[0])
        self.rem.ssh(f"mkdir -p {shlex.quote(remote_bundle)} {shlex.quote(self.run_rel)}")
        self.rem.rsync("--delete", f"{bundle}/", self.server(remote_bundle) + "/")
        if resume:
            files = [str(self.local / f) for f in ("model.pt", "trainer.pt") if (self.local / f).exists()]
            self.rem.rsync(*files, self.server(self.run_rel) + "/")
        rec = self.rem.launch(self.name, self.folder, cmd, run_dir=self.run_rel, gpu=gpu)
        self.local.mkdir(parents=True, exist_ok=True)
        (self.local / "remote.json").write_text(json.dumps(rec, indent=1))
        self.say(f"started on {self.p.where(rec['gpu'])}, pid {rec['pid']}")
        return rec

    # ------------------------------------------------------------------------------------------ follow
    def pull(self) -> bool:
        """Mirror the run's folder here: everything but its clips and train.log (whose new lines pull_log appends)."""
        try:
            self.rem.rsync("--exclude=clips", "--exclude=train.log", "--exclude=remote.pid",
                           self.server(self.run_rel) + "/", f"{self.local}/", timeout=300)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
            self.say(f"could not copy the run this round ({e})")
            return False
        return True

    def pull_log(self) -> None:
        """Append what the server's train.log gained since the last round to this process's output (Studio sends
        that to the local train.log)."""
        try:
            raw = self.rem.ssh_bytes(f"tail -c +{self.log_offset + 1} {shlex.quote(self.run_rel)}/train.log 2>/dev/null"
                                     " | head -c 2000000", check=False)
        except (subprocess.SubprocessError, OSError, RuntimeError):
            return
        if raw:
            self.log_offset += len(raw)
            sys.stdout.write(raw.decode(errors="replace"))
            sys.stdout.flush()

    def interrupt(self) -> str:
        """SIGINT to the remote trainer: robogym finishes its iteration, saves model.pt and the policy, and stops.
        Only a run started by robogym remote (remote.json) and by you."""
        rec = self.rem.record(self.run_rel)
        if rec is None:
            return f"no remote.json in {self.run_rel}: not touched"
        if rec.get("user") != self.rem.whoami():
            return f"{self.run_rel} was started by {rec.get('user')}, not you: not touched"
        if not self.rem.alive(int(rec["pid"])):
            return f"{self.name} is not running"
        self.rem.ssh(f"kill -INT {int(rec['pid'])}", check=False)
        return f"asked {self.name} to save and stop (pid {rec['pid']}, {self.p.where(rec.get('gpu'))})"

    def kill(self) -> str:
        try:
            return self.rem.stop(self.run_rel, force=True)
        except SystemExit as e:
            return str(e)

    def follow(self, every: float | None = None, attach: bool = False) -> None:
        """Mirror the run until it ends (or a second Ctrl-C). With `attach`, start from the end of its log."""
        every = every or self.EVERY
        rec = self.rem.record(self.run_rel)
        if rec is None:
            raise SystemExit(f"no run {self.run_rel} started by robogym remote on {self.p.host} (no remote.json)")
        self.local.mkdir(parents=True, exist_ok=True)
        (self.local / "remote.json").write_text(json.dumps(rec, indent=1))
        if attach:
            log = f"{shlex.quote(self.run_rel)}/train.log"
            size = self.rem.ssh(f"wc -c < {log} 2>/dev/null || echo 0", check=False).strip()
            self.log_offset = max(0, int(size) - 4000) if size.isdigit() else 0
        pid = int(rec["pid"])
        self.say(f"following {self.run_rel} on {self.p.where(rec.get('gpu'))}, pid {pid}, every {every:g} s")
        while True:
            self.pull_log()
            self.pull()
            if not self.rem.alive(pid):
                self.pull_log()
                self.pull()
                self.say("the remote run has ended")
                return
            t_end = time.time() + every
            while time.time() < t_end and not self.pending and not self.quit:
                time.sleep(0.2)
            if self.pending == "interrupt":
                self.pending = None
                self.say(self.interrupt() + "; following until it has")
            elif self.pending == "kill":
                self.say(self.kill())
                self.pull_log()
                self.pull()
                return
            if self.quit:
                self.say(f"stopped following; {self.name} goes on (follow it again from Studio)")
                return

    def install_signals(self) -> None:
        def on_int(*_):
            if self.pending == "interrupt" or getattr(self, "_interrupted", False):
                self.quit = True
            self._interrupted = True
            self.pending = self.pending or "interrupt"

        signal.signal(signal.SIGINT, on_int)
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "pending", "kill"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m robogym.studio_adapter",
                                 description="Train a robogym robot on one of your remote GPUs and mirror the run "
                                             "into gym/runs (Robot Studio's GPU targets).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("remote-train", "remote-follow"):
        p = sub.add_parser(cmd)
        p.add_argument("--profile", required=True, help="a profile of your remote.toml")
        p.add_argument("--manifest", required=True, help="the robot's gym manifest (gym/robots/<robot>.toml)")
        p.add_argument("--name", required=True, help="the run's name (gym/runs/<name>)")
        p.add_argument("--every", type=float, default=RemoteRun.EVERY, help="seconds between two copies of the run")
        if cmd == "remote-train":
            p.add_argument("--task", required=True)
            p.add_argument("--worlds", type=int, default=4096)
            p.add_argument("--iterations", type=int, required=True)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--resume", action="store_true", help="continue from gym/runs/<name>/model.pt")
            p.add_argument("--gpu", default="auto", help="auto (the least used of yours) or one of your profile's")
            p.add_argument("--dry-run", action="store_true", help="print the plan, touch nothing")
    a = ap.parse_args(argv)
    run = RemoteRun(rg_remote.load_profile(a.profile, config=rg_remote.CONFIG), a.name)
    run.install_signals()
    if a.cmd == "remote-train":
        if run.start(Path(a.manifest).resolve(), a.task, a.worlds, a.iterations, a.seed, a.resume, a.gpu,
                     a.dry_run) is None:
            return
    run.follow(a.every, attach=a.cmd == "remote-follow")


if __name__ == "__main__":
    main()
