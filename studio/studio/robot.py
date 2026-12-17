"""What the studio needs to know about a robot: one adapter per robot.

A robot registers itself with a robot.toml in its folder (robots/<name>/robot.toml):

    id = "mico"
    name = "Mico"                                  # in the robot menu
    design = "."                                   # its design folder (checks_config.py), default: the nearest
                                                   # folder up from here that has one
    [studio]
    adapter = "mico.studio_adapter:MicoRobot"      # module:Class; "robogym" for any robot robogym trains; "design"
                                                   # for a design without training (its MJCF and parts only)
    project = "mico-mujoco"                        # folder the adapter's code runs from (default: the robot's)
    port = 8765                                    # the port `python -m studio --robot <id>` takes by default
    parts = "mico-mujoco/cad"                      # parts.json/parts.bin for the exploded view and the Build view
    checks = "out/checks"                          # where `checks.run` writes report.json (default: newest out*/checks)
    hidden = true                                  # keep it out of the robot menu (its builds and checks still run)
    [build]                                        # the Build view (all optional)
    docs = ["README.md", "spec.md", "docs/*.md"]   # rendered, in this order (globs, relative to the design folder)
    bom = "out_mini/bom.json"                      # a priced bill of materials (crab-bot's cad/bom.py format)
    bom_script = "cad/bom.py"                      # writes it when it is missing or older than the script
    bom_env = { VARIANT = "mini" }

A project's pyproject.toml [tool.studio] (robot, name, port) still works too. One studio process serves every robot
(`.venv/bin/python -m studio [--robot <id>]`, studio/registry.py), in the repository's one environment, so each
adapter can import its robot's own code; adapters load when a robot is first opened.
Subclass `Robot`, set the class attributes, and override the methods whose defaults don't fit. `manifest()` is
what the web app gets (/api/robot): names, tasks, command axes, contacts and live-drive buttons, so nothing in the
browser is specific to one robot. How a robot's runs are stored (checkpoints, metrics, policies) is its
`run_format` (studio.runs: SB3 by default; robogym's adapter brings its own).

Conventions the studio relies on (scripts/train.py-style trainers write them):
- runs/<name>/: SB3 checkpoints `ckpt_<steps>_steps.zip` + `vecnormalize_<steps>.pkl`, the final `model.zip` +
  `vecnormalize.pkl`, `task.json` ({"task": ...}), `train.log`, and TensorBoard events in runs/<name>_<n>/.
- runs/<name>/stream.json ({n_envs, nq, row_size}) + stream.bin: float64 rows, one per training env, laid out as
  qpos (nq), command (3), episode time, wall-clock time of the last fall. The Training tab draws them live.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from studio import services
from studio.camera import camera_config

ENV_VAR = "STUDIO_ROBOT"
DEFAULT_PORT = 8765
REPO = Path(__file__).resolve().parents[2]  # studio/studio/robot.py -> the repository with the robot projects


@dataclass
class Task:
    id: str
    label: str  # short, for badges: "get up"
    description: str = ""  # for the Train menu: "Get up from a fall"


@dataclass
class TrainTarget:
    """Where a run trains: `python -u <script> [*subcommand] --name N --task T --total-steps S --n-envs E --seed X
    [--resume DIR]`, started in the robot's root directory with its output in runs/<name>/train.log."""

    id: str
    label: str
    script: Path
    subcommand: tuple[str, ...] = ()
    resume_file: str = "model.zip"  # in runs/<name>/: what --resume continues from
    # Follows a run on another machine: --resume gets runs/<name> relative (it is resolved there), Kill sends SIGTERM
    # to the local follower (which passes it on) instead of killing a process group, and resuming doesn't need a
    # checkpoint compatible with the local env.
    remote: bool = False
    where: str | None = None  # shown next to the running run, e.g. "my-host GPU 0"
    max_envs: int = 128
    default_steps: float = 50e6
    default_envs: int = 64
    # A remote target that can show its server (Robot.remote_status: GPUs, runs) and rehearse a start: the flag its
    # script takes to print what it would do without touching the server (e.g. "--dry-run"), or None.
    dry_run_flag: str | None = None
    status: bool = False  # Robot.remote_status(target) answers for it

    def manifest(self) -> dict:
        d = asdict(self)
        d.pop("script")
        d.pop("subcommand")
        return d


@dataclass
class Command:
    """A velocity-style command the policy follows; Controls with an `axis` drive it from the keyboard."""

    labels: list[str]  # ["vx", "vy", "wz"]
    units: list[str]  # ["m/s", "m/s", "rad/s"]
    note: str = ""  # shown with the controls, e.g. the trained range


@dataclass
class Control:
    """A key of the Policies tab's live drive (also a button in its legend).

    Either held: while pressed, `value` is added to command axis `axis` (keys on the same axis add up, so W+S
    cancel); or pressed: `send` goes to the live session once (e.g. {"type": "push", "strength": 0.25}; `reset`
    is handled by the studio, anything else by the robot's LiveSession.handle)."""

    keys: list[str]  # KeyboardEvent.key values, lower case: "w", "arrowup", " " (space)
    label: str  # "forward"
    group: str = ""  # legend heading: "Walk"
    axis: int | None = None
    value: float = 0.0
    send: dict | None = None
    tasks: list[str] = field(default_factory=list)  # only for policies of these tasks (or in skills mode); [] always
    current: bool = False  # skills mode: only while the skill running is one of `tasks` (a task's own inputs)


# Every robot gets these after its own controls.
COMMON_CONTROLS = [
    Control([" "], "push", "Robot", send={"type": "push", "strength": 0.25}),
    Control(["b"], "big push", "Robot", send={"type": "push", "strength": 1.5}),
    Control(["r"], "reset", "Robot", send={"type": "reset"}),
]


class Robot:
    name = "Robot"
    root: Path  # project directory: runs/ lives here and training scripts run from here
    scene_xml: Path  # MuJoCo scene the studio compiles (robot + floor)
    model_dir: Path | None = None  # files the model is read from (default: the scene's folder); a change reloads it
    joint_groups: dict[str, list[str]] = {}  # ordered: group name -> joint names; others are "other"
    body_groups: dict[str, list[str]] = {}  # Assembly folders: label -> root bodies; descendants inherit the nearest root
    default_keyframe: str | None = None  # pose shown when nothing moves it (default: the first keyframe)

    # CAD (optional): per-body CAD metadata and per-part meshes for the Assembly tab
    cad_export: Path | None = None  # {"links": {body: {"group", "parts"}}}
    parts_json: Path | None = None
    parts_bin: Path | None = None
    # Other files the model as shown depends on (e.g. a standing pose kept beside the MJCF): a change reloads it
    model_inputs: list[Path] = []

    def reload(self) -> None:
        """Forget whatever the adapter caches from its model's files (called when they change)."""

    # Electronics (optional): wiring diagram and parts list for the Electronics tab, a JSON file of
    # {"summary", "notes", "components": [{id, label, detail, where, kind, qty?, parts}],
    #  "connections": [{from, to, kind, label}], "parts": [{id, item, qty, price, shop, url}]}
    electronics: Path | None = None

    # Model rebuild (optional): when a source changes, run build_command in root, then reload the model
    build_command: list[str] | None = None
    source_dirs: list[Path] = []
    built_file: Path | None = None  # newest build output: sources newer than it trigger a build at startup

    # Training and policies
    tasks: list[Task] = [Task("default", "default")]
    targets: list[TrainTarget] = []
    default_target: str | None = None
    control_dt = 0.02  # policy step (s)
    command: Command | None = None
    contacts: list[str] = []  # labels of frame_info()["contact"], e.g. ["L foot", "R foot"]
    controls: list[Control] = []  # live-drive keys (COMMON_CONTROLS are added after them)
    skills_label: str | None = None  # a "skills" toggle in live drive (LiveSession subclasses handle it)
    # Tasks whose policies live drive runs together by default, one run picked per task: the session gets
    # {type: "skills", runs: {task: run | null}} (LiveSession subclasses handle it). Replaces skills_label.
    skill_tasks: list[str] = []
    # Changes whenever the skills do (e.g. robot.toml edited while the studio runs); sent with each live frame too, so a
    # page whose skills are older fetches the robot's manifest again. None: the skills never change.
    skills_sig: str | None = None
    default_reward_terms: list[str] = []  # reward_terms/<term> charts shown by default

    # 3D view
    forward_axis = (1.0, 0.0, 0.0)  # robot's forward direction in its root body frame (heading)
    label_height = 0.3  # m above the root body for labels and command arrows

    # How runs are stored: an object with studio.runs.Sb3Runs's methods; None means SB3 (Sb3Runs)
    run_format = None

    def load_model(self):
        """The compiled MuJoCo model the studio shows (default: scene_xml as it is on disk)."""
        import mujoco

        return mujoco.MjModel.from_xml_path(str(self.scene_xml))

    # ------------------------------------------------------------------------------------------ model
    def is_source(self, path: Path) -> bool:
        """Whether a file under source_dirs is a build input."""
        return False

    # ------------------------------------------------------------------------------------------ runs
    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    def run_task(self, run_dir: Path) -> str:
        f = run_dir / "task.json"
        return json.loads(f.read_text())["task"] if f.exists() else self.tasks[0].id

    def obs_dim(self) -> int | None:
        """Observation size of the current env: checkpoints of another size are listed but can't be run."""
        return None

    def train_command(self, target: TrainTarget, name: str, task: str, total_steps: float, n_envs: int, seed: int,
                      resume: bool) -> list[str]:
        """What follows the Python interpreter to train run `name` (started in `root`; see TrainTarget)."""
        args = ["--name", name, "--task", task, "--total-steps", str(int(total_steps)), "--n-envs", str(n_envs),
                "--seed", str(seed)]
        if resume:
            args += ["--resume", f"runs/{name}" if target.remote else str(self.runs_dir / name)]
        return [str(target.script), *target.subcommand, *args]

    def target(self, target_id: str) -> TrainTarget:
        t = next((t for t in self.targets if t.id == target_id), None)
        if t is None:
            raise ValueError(f"unknown training target {target_id!r}")
        return t

    def follow_command(self, target: TrainTarget, name: str) -> list[str] | None:
        """What follows the Python interpreter to mirror run `name`, already running on a remote target, into
        runs/<name> (started in `root`, like a training); None if the target can't follow a run it did not start."""
        return None

    def remote_status(self, target: TrainTarget) -> dict | None:
        """A remote target's server: {"where", "gpus": [{index, name, used, total, util}], "runs": [{name, run_dir,
        gpu, pid, start, user, alive}]}; None if the target has none to show (TrainTarget.status)."""
        return None

    def parse_training_command(self, args: list[str]) -> tuple[str, list[str], str] | None:
        """(run name, arguments after the script, target id) if `args` is a Python interpreter running one of this
        robot's training scripts, so a training started outside the studio can be adopted."""
        for k, a in enumerate(args):
            script = Path(a)
            # the process is a Python interpreter running it (python [-flags] script), not a shell or `uv run`
            # whose command line merely mentions it
            if not Path(args[0]).name.lower().startswith("python") or any(not x.startswith("-") for x in args[1:k]):
                continue
            rest = args[k + 1:]
            for t in self.targets:
                if script.name != t.script.name:
                    continue
                # an absolute path must be this project's; a relative one (run from a terminal) is assumed to be
                if script.is_absolute() and script.resolve() != t.script.resolve():
                    continue
                if tuple(rest[: len(t.subcommand)]) != t.subcommand:
                    continue
                if "--name" in rest and rest.index("--name") + 1 < len(rest):
                    return rest[rest.index("--name") + 1], rest, t.id
        return None

    # ------------------------------------------------------------------------------------------ policies
    def spaces_env(self):
        """An env with the policies' observation and action spaces (to load VecNormalize statistics)."""
        return self.make_env(self.tasks[0].id, 10.0, False, None)

    def make_env(self, task: str, seconds: float, randomize: bool, command):
        """A gymnasium env for a policy of `task`, `seconds` long, following `command` (None: robot's choice)."""
        raise NotImplementedError

    def set_command(self, env, command) -> None:
        """Change the command of a running env (Live drive)."""

    def push(self, env, strength: float) -> None:
        """Shove the robot (Live drive's Push): a random horizontal velocity kick of the floating base."""
        import numpy as np

        angle = np.random.default_rng().uniform(0, 2 * np.pi)
        self.data(env).qvel[0:2] += strength * np.array([np.cos(angle), np.sin(angle)])

    def data(self, env):
        """The env's mujoco.MjData."""
        return env.unwrapped.data

    def qpos(self, env):
        """The env's qpos, drawn by Live drive."""
        return self.data(env).qpos

    def frame_info(self, env) -> dict:
        """Per-step values shown with a rollout or live frame besides qpos: `velocity` (measured, same axes as the
        command) and `contact` (0/1 per `contacts` label) are charted when present."""
        return {}

    def live_session(self, store):
        """The Live-drive session (studio.live.LiveSession, or a subclass for robot-specific messages)."""
        from studio.live import LiveSession

        return LiveSession(self, store)

    # ------------------------------------------------------------------------------------------ browser
    def manifest(self) -> dict:
        return {
            "name": self.name,
            "tasks": [asdict(t) for t in self.tasks],
            "targets": [t.manifest() for t in self.targets],
            "default_target": self.default_target or (self.targets[0].id if self.targets else None),
            "joint_groups": list(self.joint_groups),
            "body_groups": self.body_groups,
            "default_keyframe": self.default_keyframe,
            "control_dt": self.control_dt,
            "command": asdict(self.command) if self.command else None,
            "contacts": self.contacts,
            "controls": [asdict(c) for c in [*self.controls, *COMMON_CONTROLS]],
            "skills_label": self.skills_label,
            "skill_tasks": self.skill_tasks,
            "skills_sig": self.skills_sig,
            "default_reward_terms": self.default_reward_terms,
            "forward_axis": list(self.forward_axis),
            "label_height": self.label_height,
            "has_electronics": bool(self.electronics and self.electronics.exists()),
        }


def studio_config(project: Path) -> dict:
    """[tool.studio] of a project's pyproject.toml ({} if it has none)."""
    pyproject = project / "pyproject.toml"
    if not pyproject.exists():
        return {}
    try:
        return tomllib.loads(pyproject.read_text()).get("tool", {}).get("studio", {})
    except (OSError, tomllib.TOMLDecodeError):
        return {}


SKIP_DIRS = ("node_modules", "runs", "__pycache__", "vendor", "history", "bundles")


def find_design(start: Path, root: Path = REPO) -> Path | None:
    """The design folder of a robot: `start` or the nearest folder above it (inside `root`) with a checks_config.py."""
    d, top = start.resolve(), root.resolve()
    while d.is_relative_to(top) and d != top:
        if (d / "checks_config.py").exists():
            return d
        d = d.parent
    return None


def robot_toml(path: Path, root: Path | None = None) -> dict:
    """A robot.toml, with its defaults filled in ({} if unreadable): id, name, adapter, project, port, toml, and for
    the Checks and Build views: design (its folder, found up to `root`, or None), parts, checks (folders or None),
    build ({}), gym, camera, and hardware_status (its [hardware_status] SSH probe, or None)."""
    try:
        cfg = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    st = cfg.get("studio", {})
    here = path.parent
    top = root or (REPO if path.resolve().is_relative_to(REPO) else here.parent)
    design = (here / cfg["design"]).resolve() if cfg.get("design") else find_design(here, top)
    return {"id": cfg.get("id") or here.name, "name": cfg.get("name") or here.name,
            "adapter": st.get("adapter"), "project": here / st.get("project", "."),
            "port": int(st.get("port", DEFAULT_PORT)), "toml": path, "hidden": bool(st.get("hidden", False)),
            "design": design,
            "parts": (here / st["parts"]).resolve() if st.get("parts") else None,
            "checks": ((design or here) / st["checks"]).resolve() if st.get("checks") else None,
            "electronics": _electronics(here, design, st.get("electronics")),
            "build": cfg.get("build", {}),
            "gym": cfg.get("gym", {}).get("manifest"),
            "camera": camera_config(here, cfg.get("camera")),
            "hardware_status": cfg.get("hardware_status"),
            "services": services.parse(here, st.get("services")),
            "frame": cfg.get("frame", {})}


def _electronics(here: Path, design: Path | None, named: str | None) -> Path | None:
    """The robot's electronics description (the Electronics tab): [studio] electronics, else an electronics.json in the
    robot.toml's folder or its design folder."""
    if named:
        return (here / named).resolve()
    for d in (here, design):
        if d is not None and (d / "electronics.json").exists():
            return (d / "electronics.json").resolve()
    return None


def _rel(p: Path | None, root: Path) -> str | None:
    if p is None:
        return None
    p, root = Path(p).resolve(), root.resolve()
    return p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)


def discover_robots(root: Path = REPO, depth: int = 3) -> list[dict]:
    """Every robot under `root`, for the registry and the robot menu, sorted by name: {id, name, project (relative to
    root), port, spec, adapter, toml, design, parts, checks, build, gym, camera, hardware_status, frame}. A robot is a folder with a robot.toml
    whose [studio] names an adapter and is not `hidden`, or (older) a project whose pyproject.toml has [tool.studio]
    robot."""
    found, seen = [], set()
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        rel = d.relative_to(root)
        dirnames[:] = [] if len(rel.parts) >= depth else sorted(
            n for n in dirnames if not n.startswith((".", "_", "out")) and n not in SKIP_DIRS)  # _template too
        if "robot.toml" in filenames:
            r = robot_toml(d / "robot.toml", root)
            if r.get("adapter") and r.get("hidden"):
                seen.add(r["project"].resolve())     # nor its project's older pyproject entry
            elif r.get("adapter"):
                found.append({"id": r["id"], "name": r["name"], "project": _rel(r["project"], root),
                              "port": r["port"], "spec": r["id"], "adapter": r["adapter"],
                              "toml": _rel(r["toml"], root), "design": _rel(r["design"], root),
                              "parts": _rel(r["parts"], root), "checks": _rel(r["checks"], root),
                              "electronics": _rel(r["electronics"], root),
                              "build": r["build"], "gym": r["gym"], "camera": r["camera"],
                              "hardware_status": r["hardware_status"], "services": r["services"],
                              "frame": r["frame"]})
                seen.add(r["project"].resolve())
        if "pyproject.toml" in filenames and d.resolve() not in seen:
            cfg = studio_config(d)
            if cfg.get("robot"):
                found.append({"id": rel.as_posix(), "name": cfg.get("name") or d.name, "project": rel.as_posix(),
                              "port": int(cfg.get("port", DEFAULT_PORT)), "spec": cfg["robot"],
                              "adapter": cfg["robot"], "toml": None, "design": _rel(find_design(d, root), root),
                              "parts": None, "checks": None, "electronics": None, "build": {}, "gym": None,
                              "camera": None, "hardware_status": None, "frame": {}})
    return sorted(found, key=lambda r: r["name"].lower())


def find_robot_toml(robot_id: str, root: Path = REPO) -> Path | None:
    for path in sorted(root.glob("robots/**/robot.toml")):
        rel = path.relative_to(root).parts
        if any(part in SKIP_DIRS or part.startswith("_") for part in rel) or len(rel) > 4:
            continue
        if robot_toml(path).get("id") == robot_id:
            return path
    return None


def resolve_spec(spec: str | None = None, project: Path | None = None) -> str | None:
    """The robot to open first: `spec` (a robot id from a robot.toml, or module:Class), else $STUDIO_ROBOT, else
    [tool.studio] robot in <project>/pyproject.toml, else the robot.toml in the current folder; None when nothing names
    one (the studio then opens the first robot it finds)."""
    if spec:
        return spec
    if os.environ.get(ENV_VAR):
        return os.environ[ENV_VAR]
    found = studio_config(project or Path.cwd()).get("robot")
    if found:
        return found
    if (Path.cwd() / "robot.toml").exists():
        return robot_toml(Path.cwd() / "robot.toml")["id"]
    return None


def spec_port(spec: str | None) -> int | None:
    """The port a robot.toml gives the robot `spec` names, if it is a robot id."""
    if not spec or ":" in spec:
        return None
    path = find_robot_toml(spec)
    return robot_toml(path)["port"] if path else None


def load_adapter(spec: str, toml: Path | None = None) -> Robot:
    """An adapter instance: `spec` is a robot id (its robot.toml, `toml` if known, names the adapter) or
    module:Class."""
    if toml is not None or ":" not in spec:
        path = toml or find_robot_toml(spec)
        if path is None:
            raise LookupError(f"no robot.toml with id {spec!r} under {REPO / 'robots'}")
        r = robot_toml(path)
        if r["adapter"] == "robogym":
            from robogym.studio_adapter import RobogymRobot

            return RobogymRobot(path)
        if r["adapter"] == "design":
            from studio.design_adapter import DesignRobot

            return DesignRobot(path)
        project = str(r["project"].resolve())
        if project in sys.path:  # first, so its package wins over another robot's of the same name
            sys.path.remove(project)
        sys.path.insert(0, project)
        spec = r["adapter"]
        # Two robots whose code is a package of the same name (Mico and its copy Harambot v1.1: `mico`) cannot share
        # a process: the second would get the first one's modules. Say so instead of showing the wrong robot.
        top = sys.modules.get(spec.partition(":")[0].split(".")[0])
        where = getattr(top, "__file__", None)
        if where and not Path(where).resolve().is_relative_to(project):
            raise ImportError(f"{r['name']}: its package {top.__name__!r} is already loaded from {Path(where).parent} "
                              f"by another robot; open it in its own studio: python -m studio --robot {r['id']}")
    module, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(module), attr or "robot")
    robot = obj() if isinstance(obj, type) else obj
    if not isinstance(robot, Robot):
        raise TypeError(f"{spec} is not a studio.robot.Robot")
    return robot
