"""Snappy's control loop on the Pi: one thread at 50 Hz that reads the servos and the IMU, decides the joint targets
(hold, a blend to a pose, or a policy), passes them through the safety layer and writes them.

Modes:
  off      torque off (the start, and every stop that lets go)
  hold     hold the targets where they are
  blend    every joint from where it is to a pose along a smoothstep, together (on the stand: not a get-up)
  plan     the crouch get-up or sit-down (analysis/crouch_planner.py), played through the same clips
  policy   a robogym policy (policy.onnx + policy.json), read as gym/robogym/skills.py's OnnxSkill reads it

The safety layer, on the robot whatever the client does:
  - targets clipped to the model's joint limits;
  - each target moves at most max_rate rad/s (a policy run: its own rate unless set);
  - torque on one servo at a time, stagger_s apart, each from where it stands; torque limit set first;
  - writes per limb, write_gap_s apart inside the frame, so the limbs don't all start a step at the same instant;
  - watchdog: no message from the client for link_stop_s: walking command zeroed; for link_hold_s: hold;
  - tilt: walking and flips have no fixed-angle Hold. Releasing a walk while tipped stops the legs immediately.
    A flip tracks the turn to decide whether to correct its landing. Upright routines and handover still use Hold.
  - a bad feedback frame cancels motion, a sustained loss lowers the robot;
  - supply dips are logged without changing drive or mode. No automatic stop lets go at once while the robot may
    be standing: it holds, then lowers (the torque limit down to nothing over lower_s), then torque off. Only the stop
    button, a refused start and repeated loop errors release at once;
  - gyro and gravity must both be fresh before arming and throughout motion."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from copy import deepcopy
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

import sys as _sys
_here = Path(__file__).resolve().parent
if not (_here / "crouch_planner.py").exists():          # in the repository: the planner lives in analysis/
    _sys.path.insert(0, str(_here.parent / "analysis"))
from bridge import needs_bridge, staged  # noqa: E402
from grasp import CARRY_GAP, CLOSE_GAP, Handover, TASKS as GRASP_TASKS, bounded  # noqa: E402
from neutral import (BackRecovery, Landing, Turn, ground_plan, identify, landing_start, landing_toe_lift,  # noqa: E402
                     neutral_poses, settle, walk_neutral)
from hardware import EXTRA, Imu, Servos, Velocity, health_of  # noqa: E402
from power import IDLE_A, PowerLog, RailMonitor, servo_current, sync_directory  # noqa: E402
from style import LateralReflection, RUNTIME_INSETS, inset_home  # noqa: E402

@dataclass(frozen=True)
class OneStepClimb:
    """Internal plan type for the intentional stair pivot. Never selected by a client label."""

    targets: Callable[[float], np.ndarray]

    def __call__(self, elapsed: float) -> np.ndarray:
        return self.targets(elapsed)


def zero_start(kin, q) -> bool:
    """Lying with the limbs out flat (every joint near zero, as zero_planner checks), not in the crouch."""
    try:
        from zero_planner import near_zero
    except ImportError:         # not deployed: only the crouch's get-up
        return False
    return not near_zero(kin, np.asarray(q, float))


# the mode column of a log: an index into this (saved with each log as `modes`)
LOG_MODES = ["off", "starting", "hold", "blend", "policy", "plan"]
ROLL_TRIAL = "barrel-roll-measured-trial"
BACKFLIP_TRIAL = "backflip-measured-trial"
GAIT_TRIALS = {"walk-claws-up-bench1", "crab-hang3-grasp-block-stride-7v4-s0"}
TRACK = "walk-claws-up-track"
RAVE_CORE = {"rave-gentle":3.84, "rave-bob":3.84, "rave-scuttle":3.84,
                "rave-bow":3.84, "rave-combined":15.36, "rave-full":61.44}
RAVE_SECONDS = {**RAVE_CORE, "rave-drums": 3.84}  # drums is a separate simulation rehearsal
RAVE_LIMIT = 510  # external to the script, applies throughout entry, playback and return

SUPPORTED_BLOCKS = {"gyro", "gravity", "joint_pos_minus_home", "joint_vel", "last_action",
                    "command_fwd_side_turn_normalised", "gait_clock_sin_cos", "goal_index", "reference_progress",
                    "move_index"}


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


@dataclass
class Safety:
    torque_limit: int = 300          # 0.1 % of the servo's maximum (300 = 30 %); the robot's ceiling is max_torque_limit
    bench_limit: int = 300           # torque-on, holds and pose blends on the stand (the user, 2026-12-10)
    motion_limit: int = 600          # get-up, sit-down, staged transitions, returns and open-loop playback
    policy_limit: int = 1000         # only once the bridge into a closed-loop policy is complete
    roll_limit: int | None = None   # override only for a confirmed, single measured roll
    backflip_limit: int | None = None
    gait_trial_limit: int | None = None  # raised walk and longer-stride carry only
    max_torque_limit: int = 1000
    max_rate: float = 10.0           # rad/s per joint target: above the vetted walk's 9.4 peak (walk-stride3 turning,
                                     # target_rates.py, 2026-12-10); the HD-1910 does about 9.6 rad/s unloaded at 6 V
    stagger_s: float = 0.03          # between servos switching on
    write_gap_s: float = 0.002       # between the limbs' writes inside a frame (shrunk to finish by write_by_s)
    write_by_s: float = 0.014        # the last limb written by this time into the 20 ms frame
    link_stop_s: float = 0.5
    link_hold_s: float = 1.5
    max_tilt_deg: float = 60.0
    release_s: float = 0.4           # time at zero command before the walk blends to neutral
    walk_start_s: float = 0.20       # full stick from rest. Zero always goes through immediately.
    walk_resume_s: float = 0.16      # blend from the current target when the stick interrupts a neutral return
    settle_s: float = 0.85
    plan_tilt_deg: float = 35.0      # the get-up, the sit-down and a posture bridge hold past this tilt
    effort_by_s: float = 0.016       # the load/current read (one limb) only if the frame is not past this
    bridge_each_s: float = 0.5       # three staged groups, then 0.3 s settling (bridge.py)
    imu_max_s: float = 0.1           # what a policy, a plan or a blend needs; a hold needs no IMU (2026-12-15:
                                     # the 14 Dec relaxation to 0.5 undone, an outage now holds, never drops)
    imu_pause_s: float = 1.0         # a plan or blend waits this long for a stale IMU before it holds
    policy_imu_pause_s: float = .45  # wait on the last target, never evaluate a policy on stale readings
    fault_clear_s: float = 1.0       # a fault held this long with healthy feedback clears (no stop and re-arm)
    feedback_stop_s: float = 10.0    # torque off only after this long without servo positions (holding meanwhile)
    stall_report_s: float = 0.06     # a frame running this long: the watchdog records every thread's stack
    ride_misses: int = 3             # missed position reads in a row ridden through on the last good positions
                                     # (the user, 2026-12-14, as the runtime of 11 Dec did); the next one faults
    feedback_timeout_s: float = 1.0  # positions lost this long: the move holds (was: torque off)
    bad_frames_per_s: int = 10
    health_max_s: float = 1.0
    health_due_s: float = 0.4       # a limb's health read even in a busy frame once its last read is this old
    health_by_s: float = 0.0175     # ... if the frame is not past this (its 15-byte read takes 1-2 ms)
    min_volt: float = 6.6            # diagnostic threshold only
    max_temp: int = 55
    hazard_s: float = 3.0            # a servo's fault bit or heat, seen twice, holds; still there after this: lowered
    lower_s: float = 3.0             # the torque limit's way down before an automatic torque-off (the user, 2026-12-15:
                                     # torque off mid-move is not the safest option; simulated: half the sinking speed)
    lag_rad: float = 0.8
    lag_s: float = 1.0
    arm_slip_rad: float = 0.15
    max_overruns: int = 10
    policy_late: int = 3             # frames in a row a policy may miss (the servos keep their goals): the next one holds.
                                     # One ended the swing and the salute on the robot (2026-12-15)
    policy_gap_s: float = 0.1        # ... and the longest stall it rides through, as for a stale IMU (imu_max_s)
    limit_margin: float = 0.02       # rad inside each joint limit


class Policy:
    """policy.onnx and policy.json from a robogym run, checked against the robot."""

    def __init__(self, run_dir: str | Path, joints: list[str]):
        import onnxruntime as ort
        run_dir = Path(run_dir)
        self.meta = m = json.loads((run_dir / "policy.json").read_text())
        if m.get("joints") != joints:
            raise ValueError(f"{run_dir.name}: the policy drives other joints than this robot's")
        self.blocks = [name for name, _ in m["observation"]]
        bad = [b for b in self.blocks if b not in SUPPORTED_BLOCKS]
        self.hand = Handover(m) if m.get("stages") else None
        if self.hand:
            bad = [b for b in bad if b not in ("joint_pos_minus_reference","stage_index_and_time")]
        if bad or (m["task"] in GRASP_TASKS and self.hand is None):
            raise ValueError(f"{run_dir.name}: unsupported observations or stages {bad}")
        # a scripted motion to track (the salute): reference.npz beside the policy (put_policy.py exports it)
        self.ref = None
        if m.get("reference"):
            rf = run_dir / "reference.npz"
            if not rf.exists():
                raise ValueError(f"{run_dir.name}: tracks the scripted motion {m['reference']!r}, and no reference.npz "
                                 "is beside it (copy policies with put_policy.py)")
            r = np.load(rf)
            if list(map(str, r["joint_names"])) != joints:
                raise ValueError(f"{run_dir.name}: reference.npz's joints differ from the robot's")
            self.ref = dict(joints=np.asarray(r["joints"], float), dt=float(r["dt"]), act_on=bool(r["act_on_reference"]),
                            lead=float(r["lead_s"]), episode=float(r["episode_s"]))
            self.reference_s = (len(self.ref["joints"]) - 1) * self.ref["dt"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(run_dir / "policy.onnx"), opts, providers=["CPUExecutionProvider"])
        n = len(joints)
        self.name, self.task, self.model_hash = run_dir.name, m["task"], m.get("model_hash")
        self.home = np.asarray(m["home"], float)
        self.middle_inset_mm = 0
        self.scale = np.broadcast_to(np.asarray(m["action_scale"], float), (n,)).copy()
        self.clip, self.filter = float(m.get("network_output_clip", 4.0)), float(m.get("action_filter", 1.0))
        self.clock_hz = float(m.get("clock_hz", 0.0))
        self.command_scale = np.asarray(m.get("command_scale", [1.0, 1.0, 1.0]), float)
        # a walk: driven by the stick (the dance, the swing and the salute carry a command too, scaled to nothing)
        self.steered = "command_fwd_side_turn_normalised" in self.blocks and bool(self.command_scale.max() > 1e-3)
        self.reference_s = float(m.get("reference_duration_s") or 0.0)
        self.limits = np.asarray(m["limits"], float)
        self.hz = int(m.get("control_hz", 50))
        # a rhythm reference (style.py): the dance's and swing's moves, or a walk's style; targets go round it
        self.style = None
        if m.get("style"):
            from style import Style
            self.style = Style(m["style"], joints, self.home, float(m.get("home_height_m", 0.09)))
        self.moves = self.style.names if self.style else []
        self.sidestep = None
        self.raised_sidestep = None
        if self.task == TRACK and m.get("sidestep") == "mirror-right":
            self.raised_sidestep = LateralReflection(m)
        elif m.get("sidestep"):
            from style import SideStep
            self.sidestep = SideStep(m)
        self.raised_traction = (self.raised_sidestep is not None
                                and m.get("raised_stride") == "smooth-traction")
        self.raised_steering = self.raised_traction or (
            self.raised_sidestep is not None and m.get("raised_stride") == "smooth-steering")
        self.raised_arc = self.raised_steering and m.get("raised_start") == "forward-arc"
        self.progressive_left = self.raised_arc and m.get("raised_corner") == "progressive-left"
        self.raised_corner = self.progressive_left or (self.raised_arc and m.get("raised_corner") == "left-curve")
        self.raised_reverse_ease = self.raised_arc and m.get("raised_reverse_ease") is True
        self.raised_knee_relief = (self.progressive_left and self.raised_reverse_ease
                                   and m.get("raised_knee_relief") is True)
        self.raised_start = self.raised_arc or (
            self.raised_steering and m.get("raised_start") == "forward-phase")
        self.raised_stride = self.raised_steering or (
            self.raised_sidestep is not None and m.get("raised_stride") == "smooth-support")
        self.raised_handoff_lead = (self.raised_sidestep is not None
                                    and m.get("raised_handoff_lead") is True)
        self.raised_handoff_rear_yaw = (self.raised_handoff_lead
                                       and m.get("raised_handoff_rear_yaw") is True)
        self.raised_handoff_diagonal = (self.raised_handoff_lead
                                        and m.get("raised_handoff_diagonal") is True)
        # the task's [action.bounds] (no target past them; walk-stride3: the fingers locked at 0), which policy.json
        # does not carry: put_policy.py writes them beside it as bounds.json from the run's task
        self.bounds = np.array([[-np.inf, np.inf]] * n)
        bf = run_dir / "bounds.json"
        if bf.exists():
            import fnmatch
            for pat, (lo, hi) in json.loads(bf.read_text()).items():
                for i, j in enumerate(joints):
                    if fnmatch.fnmatchcase(j, pat):
                        self.bounds[i] = [lo, hi]
        elif not (run_dir / "bounds.none").exists():
            raise ValueError(f"{run_dir.name}: no bounds.json (copy policies with put_policy.py)")
        if self.name in RAVE_SECONDS:
            length = RAVE_SECONDS[self.name]
            task = "undertow-v6" if self.name == "rave-full" else self.name.replace("rave-","undertow-")
            if (self.task != task or m.get("reference") != task or m.get("action") != "script"
                    or self.ref is None or self.ref["dt"] != .02 or not self.ref["act_on"] or self.ref["lead"]
                    or self.reference_s != length or abs(self.ref["episode"]-length-.3) > .0001
                    or self.ref["joints"].shape != (round(length*50)+1,n)
                    or not np.isfinite(self.ref["joints"]).all() or self.scale.any() or self.steered):
                raise ValueError("unexpected choreography reference or timing")

    def base(self, phase, command_si, ref_t=0.0):
        """What the actions move the joints around: a scripted motion's joints lead_s ahead (as robogym's ref_now:
        the nearest step, held at its end), the style's reference, or home."""
        if self.ref is not None and self.ref["act_on"]:
            j = self.ref["joints"]
            k = int(min(max((ref_t + self.ref["lead"]) / self.ref["dt"] + 0.5, 0), len(j) - 1))
            return j[k]
        return self.home if self.style is None else self.style.reference(phase, command_si)

    def done(self, ref_t):
        """A scripted motion is over at its training episode's end (the salute: 3.8 s)."""
        return self.ref is not None and ref_t >= max(self.ref["episode"], self.reference_s + 0.3)

    def act(self, obs):
        return self.session.run(None, {"obs": np.asarray(obs, np.float32)[None]})[0][0]


@dataclass
class State:
    mode: str = "off"
    note: str = ""
    q: np.ndarray | None = None
    qd: np.ndarray | None = None
    target: np.ndarray | None = None
    ok: np.ndarray | None = None
    gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]))
    frame_ms: float = 0.0
    overruns: int = 0
    frames: int = 0
    health: dict = field(default_factory=dict)
    events: list = field(default_factory=list)


class Controller:
    def __init__(self, servos: Servos, imu: Imu, robot: dict, imu_verified: bool, safety: Safety | None = None,
                 log_dir: Path | None = None, insets_mm: dict[str, int] | None = None):
        self.s, self.imu, self.safety = servos, imu, safety or Safety()
        self.robot, self.insets_mm = robot, dict(insets_mm or {})
        for task, mm in self.insets_mm.items():
            if mm not in RUNTIME_INSETS.get(task, ()):
                raise ValueError(f"unsupported runtime inset for {task}")
        self.joints = robot["joints"]
        self.n = len(self.joints)
        lim = np.asarray(robot["limits"], float)
        m = self.safety.limit_margin
        self.lo, self.hi = lim[:, 0] + m, lim[:, 1] - m
        self.home = np.asarray(robot["home"], float)
        self.neutrals = neutral_poses(self.joints,self.home,self.lo,self.hi)
        self.return_pose = self.duration_s = self.started_at = self.rest_plan = None
        self.turn = None
        self.on_back_frames = 0
        self.model_hash = robot.get("model_hash")
        self.dt = 1.0 / robot.get("control_hz", 50)
        self.stair_targets = self._load_stair_probe()
        self.stairs = None
        self.stair_factory = None
        if self.stair_targets is not None:
            try:
                from stair_probe.sequence import Sequence
                self.stair_factory = Sequence
            except (ImportError, OSError, ValueError):
                pass
        self.imu_verified = imu_verified
        self.groups = list(servos.limbs.values())
        self.st = State()
        self.vel = Velocity(self.n)
        self.lock = threading.RLock()
        self.policy: Policy | None = None
        self.command = np.zeros(3)
        self.walk_gain = 0.0
        self.walk_resume = None
        self.step_side = 0
        self.raised_mirror = False
        self.raised_mirror_used = False
        self.raised_lateral_input = 0
        self.raised_lateral_at = None
        self.raised_handoff_until = 0.
        self.raised_handoff_yaw_until = 0.
        self.forward_support = 0.
        self.track_inset = 0.
        self.stride_support = 0.
        self.start_phase_ticks = 0
        self.middle_axes = [[self.joints.index(f"{side}M_J{j}_joint") for j in range(3)] for side in "LR"]
        self.rear_axes = [[self.joints.index(f"{side}R_J{j}_joint") for j in range(3)] for side in "LR"]
        self.action = np.zeros(self.n)
        self.phase = self.ref_t = 0.0
        self.resting, self.let_go = True, None          # a walk with the stick let go (_rests)
        self.reverse_ease = False
        self.open_loop = False                # a scripted motion played alone, the network not asked
        self.yaw_trim = 0.
        self.script_bridge = False
        self.blend = None                     # (f(t) -> targets, pose, seconds, t0, then, staged)
        self.plan = None                      # (plan(t) -> targets, seconds, t0, name)
        self.plan_pool = self.sit_plan = None
        self.prepared_policies = {}
        self.kin = None
        self.flip_toe_lift = None
        self.goal = None                      # what hold holds: the targets move there at the rate limit
        self.held_hand = None
        self.held_open_owner = None
        self.logged_handover_phase = None
        self.last_msg = time.monotonic()
        self.driver, self.command_at = None, 0.0        # the client whose stick is pushed, and its last word
        self._arming = False
        self.shutdown_pending = False
        self._generation = 0
        self.fault = ""
        self.torque_unknown = []
        self.feedback_lost = None
        self.bad_frames = deque()
        self.miss_run, self.ridden = 0, 0
        # 2026-12-15: glitches hold the robot and clear by themselves; counters for the page and the log
        self.healthy_since = None             # a fault clears after fault_clear_s of healthy frames in hold
        self.imu_turned = False               # the IMU had its turn on the quiet bus this frame
        self.imu_cost, self.imu_cost_at = 0.0, 0
        self.reset_noted, self.reset_wait = None, 0
        self.skipped_run = 0
        self.imu_stale_since = None           # a plan, blend or policy paused for a stale IMU since
        self.loop_errors = deque()
        self.counts = {k: 0 for k in ('imu_pauses', 'late_frames', 'skipped_writes', 'write_deadline',
                                      'loop_errors', 'faults_cleared', 'stalls_recorded', 'gc_slow', 'rail_dips',
                                      'rail_cuts')}
        self.notes_once = set()                # events said once per episode (stale health)
        self.t_read = self.t_written = self.t_effort = None
        self.frame_running = False
        self.stalls = deque(maxlen=20)        # the watchdog's records: when, how long, every thread's stack
        self.lag_since = np.full(self.n, np.inf)
        self.rail = RailMonitor(self.safety.min_volt)
        self.amps = math.nan                  # the supply current the servo model estimates for this frame
        self.hazards = {}                     # joint index: (since, readings in a row, why)
        self.lowering = None                  # (since, the torque limit it started from, why)
        self.left_on = []                     # IDs with torque on when the server started (the Pi restarted under them)
        self.power_log = None
        self.health_times = np.zeros(self.n)
        self.imu_ages = (math.inf, math.inf)
        self.last_tick = None
        self.late_frames = 0
        self.effort_k, self.effort_skipped, self.effort = 0, 0, None
        self.rate = self.safety.max_rate
        self.frame_t0 = None
        self.log_dir = log_dir
        self.log: list[np.ndarray] = []
        # The phone receives snapshots at ~10 Hz. Preserve the intervening
        # body-rate samples for Film. This is read-only, independent of logging.
        self.film_gyro = deque(maxlen=16)
        self._log_writer = None
        self.trace_pending_reason = None
        self.rail_trace_until = -math.inf
        self.logged_through = -math.inf
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="control")

    # ---- requests (from the server; each returns a short message)
    def event(self, text):
        self.st.events = (self.st.events + [f"{time.strftime('%H:%M:%S')} {text}"])[-30:]

    @property
    def hand(self):
        return getattr(self.policy, "hand", None)

    @property
    def recovery(self):
        return getattr(self.policy, "recovery", None)

    def _back_ready(self):
        return bool(self.st.mode == "hold" and self.imu_verified and not self.fault
                    and self._imu_ok() and self.on_back_frames * self.dt >= .4
                    and BackRecovery.on_shell(self.st, self.home))

    def heartbeat(self, who=None):
        hand = self.hand
        if self.stairs and self.stairs.owner is not who:
            return
        if (hand and hand.owner is not who) or (self.recovery and self.recovery.owner is not who):
            return
        self.last_msg = time.monotonic()

    def _imu_ok(self):
        return (not self.imu.error and not getattr(self.imu,"restarting",False)
                and 0 <= self.imu.age() <= self.safety.imu_max_s)

    def _arm_positions(self):
        raw, self.st.ok = self.s.read_state(allow_fallback=False)
        self.st.ok &= np.isfinite(raw) & (raw >= 0) & (raw <= 4095)
        if not self.st.ok.all() or not self.s.sync_read_ok:
            ids = self.s.ids[~self.st.ok].tolist()
            raise RuntimeError(f"incomplete group position read, IDs {ids}")
        q = self.s.to_rad(raw)
        if not np.isfinite(q).all():
            raise RuntimeError("invalid joint angles")
        return q

    def _health(self, i, data):
        """Update diagnostics. Only non-voltage faults and heat inhibit torque."""
        joint = self.joints[i]
        self.st.health[joint] = health_of(data)
        self.health_times[i] = time.monotonic()
        # Log each affected joint once per episode. One low servo can be hidden by a normal limb median.
        key = f"volt {i}"
        if data["status"] & 1 or data["volt"] < self.safety.min_volt:
            if key not in self.notes_once:
                self.notes_once.add(key)
                self.event(f"{joint} voltage {data['volt']:.1f} V, status 0x{data['status']:02x}")
                if self.power_log is not None:
                    self.power_log.mark("servo_voltage_low", joint=joint, volts=float(data["volt"]),
                                        status=int(data["status"]), mode=self.st.mode)
        else:
            self.notes_once.discard(key)
        if data["status"] & ~1:
            return f"{joint} fault 0x{data['status']:02x}"
        if data["temp"] >= self.safety.max_temp:
            return f"{joint} hot ({data['temp']} C)"
        return None

    def _arm_checks(self, enabled):
        gyro, gravity, ages = self.imu.sample()
        if not self._valid_sample(gyro, gravity, ages):
            raise RuntimeError("stale IMU")
        mismatches = self.s.torque_mismatches(enabled)
        if mismatches:
            raise RuntimeError(f"cannot confirm torque {'on' if enabled else 'off'} on IDs {mismatches}")
        for group in self.groups:
            data = self.s.read_effort(group)
            for i in group:
                if i not in data:
                    raise RuntimeError(f"missing health data for {self.joints[i]} ({self.s.read_error(i)['error']})")
                reason = self._health(i, data[i])
                if reason:
                    raise RuntimeError(reason)
        return self._arm_positions()

    def request_shutdown(self, generation, expires, action):
        """Only after authentication. Serialize the final read with ALL clients' torque enables."""
        with self.lock:
            if (self.st.mode != "off" or self._arming or self.shutdown_pending or self.left_on
                    or self.torque_unknown or self.lowering is not None or generation != self._generation
                    or time.monotonic() >= expires):
                return "requires uninterrupted torque off"
            if self.n != 22 or self.s.torque_mismatches(False):
                return "cannot verify all 22 servos off"
            self.shutdown_pending = True
            if self.power_log is not None:
                self.power_log.mark("paired_poweroff_requested")
        try:
            action()
        except Exception as exc:
            # Only a definitive refusal permits a retry. A timeout may already have queued shutdown.
            import subprocess
            if isinstance(exc, (OSError, subprocess.CalledProcessError)):
                with self.lock:
                    self.shutdown_pending = False
                if self.power_log is not None:
                    self.power_log.mark("paired_poweroff_refused",error=str(exc))
                return "Pi refused poweroff"
            if self.power_log is not None:
                self.power_log.mark("paired_poweroff_uncertain",error=str(exc))
            return "poweroff uncertain, check Pi"
        if self.power_log is not None:
            self.power_log.mark("paired_poweroff_accepted")
        return "accepted"

    def torque_on(self, cancel=None):
        with self.lock:
            if self.shutdown_pending:
                return "Pi shutting down"
            if cancel is not None and cancel.is_set():
                return "cancelled"
            if self.st.mode != "off" or self._arming:
                return "already on or starting"
            if self.left_on:
                return f"torque is still on at {len(self.left_on)} servos from before a restart: press Lower first"
            self._arming = True
            self.safety.torque_limit = self.safety.bench_limit
            self.st.mode, self.st.note = "starting", "checking feedback"
            self.st.target = self.goal = None

        def cancelled():
            return self.st.mode != "starting" or (cancel is not None and cancel.is_set()) or not self._imu_ok()

        try:
            self._arm_checks(False)
            out = self.s.outside_stored_limits()
            if out:
                why = ", ".join(f"{self.joints[i][:-6]} {math.degrees(abs(min(max(p, lo), hi) - p) / 651.9):.0f} deg in its "
                                f"{'+' if (p < lo) == (self.s.dir[i] > 0) else '-'} direction (toward home)"
                                for i, p, lo, hi in out)
                raise RuntimeError(f"outside stored limits, move by hand into range first: {why}")
            done = self.s.torque_on_staggered(self.safety.bench_limit, self.safety.stagger_s, stop=cancelled)
            if len(done) != self.n or cancelled():
                raise RuntimeError("interrupted enable or stale IMU")
            q = self._arm_checks(True)
            moved = np.abs(q - self.s.to_rad(self.s.armed_raw))
            if moved.max() > self.safety.arm_slip_rad:
                raise RuntimeError(f"{self.joints[moved.argmax()]} moved during enable")
            with self.lock:
                if cancelled():
                    raise RuntimeError("stopped or stale IMU")
                self.st.target = q
                self.goal = np.clip(q, self.lo, self.hi)
                self.st.q = self.st.qd = None  # planner needs the first periodic sample after enabling
                self.vel = Velocity(self.n)
                self.feedback_lost = self.last_tick = None
                self.late_frames = 0
                self.bad_frames.clear()
                self.lag_since.fill(np.inf)
                self.fault, self.torque_unknown = "", []
                self.rail = RailMonitor(self.safety.min_volt)
                self.lowering = None
                self.hazards.clear()
                self.st.mode, self.st.note = "hold", ""
                self.event(f"verified {len(done)} servos on at {self.safety.torque_limit / 10:.0f} %")
                return f"{len(done)} servos on"
        except Exception as e:
            result = self.stop(f"torque on refused: {e}")
            return f"refused: {e} ({result})"
        finally:
            with self.lock:
                self._arming = False

    def stop(self, why="stop"):
        """Request torque off. A disconnected bus cannot prove that the servos let go."""
        with self.lock:
            if self.power_log is not None:
                self.power_log.mark("torque_off_requested",reason=why,prior_mode=self.st.mode,
                                    policy=getattr(self.policy,"name",None))
            self._generation += 1
            self.stairs = None
            self.st.mode, self.st.note, self.policy, self.blend, self.plan = "off", why, None, None, None
            self.on_back_frames = 0
            self.imu_stale_since = None
            self.fault, self.lowering, self.left_on = "", None, []
            self.st.target = self.goal = None
            self.command[:] = 0
            self.held_hand = self.held_open_owner = None
            self.safety.torque_limit = self.safety.bench_limit
            for _ in range(2):
                try:
                    self.s.torque_off_all()
                    self.torque_unknown = self.s.torque_mismatches(False)
                    if not self.torque_unknown:
                        break
                except Exception as e:
                    self.torque_unknown = self.s.ids.tolist()
                    self.event(f"release failed: {e}")
            result = "torque off"
            if self.torque_unknown:
                result = f"torque UNKNOWN on IDs {self.torque_unknown}"
                self.st.note = f"{why} / {result}"
            self.event(f"{result}: {why}")
            if self.power_log is not None:
                self.power_log.mark("torque_off_result",reason=why,unknown_ids=self.torque_unknown.copy())
            self.flush_log()
            return result

    def hold(self, why="hold"):
        with self.lock:
            if self.st.mode == "off":
                return "off"
            if self.st.mode == "starting":
                return self.stop("hold during startup")
            if self.power_log is not None and self.st.mode in ("policy","blend","plan"):
                self.power_log.mark("hold_requested",reason=why,prior_mode=self.st.mode,
                                    policy=getattr(self.policy,"name",None))
            self._generation += 1
            hand = self.hand
            grip_phases = ("closing", "gripped", "lifting", "carry", "presenting", "presented")
            # A cancelled wind-up still holds a loaded claw until the first opening target.
            if hand and hand.phase == "throwing" and hand.toss_frame <= 34:
                grip_phases += ("throwing",)
            if hand and hand.phase in grip_phases and self.st.target is not None:
                self.held_hand = hand
                hand.owner = None
            self.held_open_owner = None
            if not self.fault and self.st.q is not None and self.st.mode in ("policy", "blend", "plan"):
                target = np.clip(self.st.q, self.lo, self.hi)
                if self.held_hand:
                    finger = self.held_hand.finger
                    prior = self.st.target[finger]
                    gap = CLOSE_GAP if self.held_hand.phase in ("closing", "gripped") else CARRY_GAP
                    # Preserve the last commanded preload, bounded by the current measured closure error.
                    # Missing feedback leaves the last written goal in place.
                    target[finger] = (np.clip(prior, max(self.lo[finger], target[finger] - gap), target[finger])
                                      if self.st.ok is not None and self.st.ok.all() else prior)
                self.st.target = target
            self.goal = np.array(self.st.target)
            self.command[:] = 0
            self.stairs = None
            self.st.mode, self.st.note, self.policy, self.blend, self.plan = "hold", self.fault or why, None, None, None
            self.imu_stale_since = None
            if self.safety.torque_limit > self.safety.bench_limit:
                self.set_torque_limit(self.safety.bench_limit)
            self.event(f"hold: {self.st.note}")
            return "holding"

    def lower(self, why="lower button"):
        """Let the robot down: hold where it is, the torque limit down to nothing over lower_s, then torque off. Every
        automatic stop goes this way; so does torque found on after a restart of the Pi (no control loop on it yet)."""
        with self.lock:
            if self.st.mode == "starting":
                return self.stop(why)
            if self.lowering is not None:
                return "lowering already"
            if self.st.mode != "off":
                if self.power_log is not None:
                    self.power_log.mark("lower_requested",reason=why,prior_mode=self.st.mode,
                                        policy=getattr(self.policy,"name",None))
                self.hold(why)
                self.held_hand = None
                if self.st.mode == "off":               # the limit's write failed: let go there
                    return self.st.note
                self.fault = f"lowering: {why}"
                self.st.note = self.fault
                self.lowering = (None, self.safety.torque_limit, why)
                self.event(f"lowering over {self.safety.lower_s:.0f} s: {why}")
                return f"lowering over {self.safety.lower_s:.0f} s"
            if not self.left_on:
                return "torque is off"
        self.event(f"lowering {len(self.left_on)} servos left on")
        n = max(int(self.safety.lower_s / 0.1), 1)
        for k in range(n):                              # the loop writes nothing in mode off: from this thread
            if not self.left_on:                        # the stop button meanwhile
                return "torque off"
            self.s.set_torque_limit(int(self.safety.bench_limit * (1 - k / n)))
            time.sleep(0.1)
        return self.stop(f"lowered: {why}")

    def find_left_on(self):
        """At the server's start: servos still holding from before (a Pi that restarted on a supply dip leaves all of
        them on, with nothing in charge: Harambot, 2026-12-03)."""
        try:
            got = self.s.torque_on_ids()
        except Exception as e:  # noqa: BLE001
            return self.event(f"could not read the servos' torque at start: {e}")
        if got:
            self.left_on = got
            self.st.note = f"torque is on at {len(got)} servos from before this start: press Lower (or Stop)"
            self.event(self.st.note)

    def _lower_step(self, now):
        t0, start, why = self.lowering
        if t0 is None:
            t0 = now
            self.lowering = (now, start, why)
        u = (now - t0) / max(self.safety.lower_s, 1e-6)
        if u >= 1:
            return self.stop(f"lowered: {why}")
        if self.st.frames % 5 == 0:                     # ten times a second; the goals stay where they were
            try:
                self.s.set_torque_limit(int(start * (1 - u)))
            except Exception as e:  # noqa: BLE001
                self.event(f"lowering: {e}")

    def _freeze(self, why):
        if not self.fault:
            self.fault = f"{why} (holding; clears after {self.safety.fault_clear_s:.0f} s healthy)"
            self.hold(self.fault)

    def _motion_block(self, *, handover=False):
        if self.held_hand:
            return "support the prop and open the held claw first"
        if self.recovery:
            return "use Hold before changing out of back recovery"
        if self.hand and not handover:
            return "finish the handover or use Hold first"
        if self.st.mode in ("off", "starting"):
            return "torque is off"
        if self.fault:
            return self.fault
        if not self._valid_sample(*self.imu.sample()):
            return "needs a fresh IMU"
        return None

    def pose(self, name: str, seconds: float = 2.0, then: str = "hold", *, returning=False, braked=False):
        """Blend every joint to a pose: 'home' (standing), 'zero' (every joint 0 within its limits) or a policy's
        home ('policy:<run>')."""
        with self.lock:
            if reason := self._motion_block(handover=returning or then=="policy"):
                return reason
            if not math.isfinite(seconds):
                return "invalid blend duration"
            if returning:
                pose = self.neutrals[name]
            elif name == "home":
                pose = self.home
            elif name == "zero":
                pose = np.zeros(self.n)
            elif name.startswith("policy:") and self.policy is not None:
                pose = self.policy.base(0.0, np.zeros(3), 0.0)  # its reference where it starts (home for a walk)
                neutral = walk_neutral(getattr(self.policy,"task",""), self.neutrals)
                if neutral is not None:
                    pose = neutral
            else:
                return f"no pose {name!r}"
            start = np.array(self.st.target if self.st.target is not None else self.st.q)
            pose = np.clip(pose, self.lo, self.hi)
            # between postures (the swing's claws up, standing's down): the staged bridge (bridge.py), one group of
            # joints at a time at the planner's limit and guarded
            # like the get-up; a plain blend of every joint at once tipped the robot 68 deg in simulation, even
            # over 5 s (bridge_check.py, 2026-12-10)
            staged_move = name != "zero" and needs_bridge(start, pose)
            bridged = staged_move or returning
            if returning and name == "down" and self.hand and self.hand.phase == "returning":
                f, T = self.hand.delivery_curve(start, pose)
                how, staged_move = "delivery", False
            elif staged_move:
                each = self.safety.bridge_each_s
                if braked and returning and each == .5:
                    each = .42  # 0.4 s braking, 3 x 0.42 s on whole 50 Hz ticks and 0.3 s settling
                # With both claws already raised, let the swing's support
                # stance settle while the arms move into their entry pose.
                legs_first = (then == "policy" and self.return_pose == "up"
                              and getattr(self.policy, "name", "") == "arms-up-swing-late2-smooth-trial")
                paced_offer = (then == "policy" and self.return_pose == "down"
                               and self.hand is not None and self.hand.paced_offer)
                # The last claw lifts off its pad during Offer. Give that
                # shoulder time to track and leave one control tick under 2 s.
                extra = max(0., min(.16, 2. - self.dt - (3. * each + .3))) if paced_offer else 0.
                switch = (identify(self.neutrals, start), identify(self.neutrals, pose))
                defer_left_middle = (
                    braked and returning and name == "up" and switch[0] != "down"
                    and walk_neutral(getattr(self.policy,"task",""), self.neutrals) is self.neutrals["down"]
                )
                f, T, how = staged(self.joints, start, pose, self.home, each_s=each,
                                   legs_first=legs_first, right_raise_extra_s=extra,
                                   right_raise_ramp=paced_offer and self.hand.ramped_offer,
                                   defer_left_middle=defer_left_middle,
                                   left_raise_arc=self.hand.offer_arc if paced_offer else None)
                entering_carry = then == "policy" and self.return_pose == "down" and how == "raising"
                # Only unload the middle pair when both pads are down. In
                # particular, don't lift them between two raised-arm poses.
                switching_walk = switch in (("down", "up"), ("up", "down"))
                if switching_walk or (self.hand and (entering_carry or (returning and name == "down"))):
                    # The middle feet drag during the stance change. Unload them
                    # while the claws are planted, before lifting or after return.
                    curve = f
                    middle = [self.joints.index(side+"M_J1_joint") for side in "LR"]
                    begin = 0. if how == "raising" else T-.3-each
                    lift = .22 if switching_walk or not entering_carry else .30
                    def f(t):
                        q = curve(t)
                        u = (t-begin)/each
                        if 0. < u < 1.:
                            q[middle] += np.array([lift,-lift])*math.sin(math.pi*u)**2
                        return q
            else:
                T = max(float(seconds), 0.3)
                if then == "policy":
                    T = min(T, self.safety.settle_s)
                if (then == "policy" or returning) and np.max(np.abs(start-pose)) < .06:
                    T = .3
                f, how = (lambda t, a=start, b=pose, T=T: a + (b - a) * smoothstep(t / T)), "blend"
            self.blend = (f, pose, T, time.monotonic(), f"returned {name}" if returning else then, bridged)
            note = f"returning {name}" if returning else name
            script = getattr(self.policy,"name",None) in RAVE_SECONDS and (returning or then=="policy")
            self.script_bridge = script
            self.policy, self.st.mode, self.st.note = (self.policy if then == "policy" else None), "blend", note
            self._generation += 1
            if bridged:
                self.set_torque_limit(RAVE_LIMIT if script else self.safety.motion_limit)
                if self.st.mode == "off":
                    return self.st.note
            elif self.safety.torque_limit > self.safety.bench_limit:
                # A direct switch out of a trial must not carry its higher drive into a plain blend.
                self.set_torque_limit(self.safety.bench_limit)
                if self.st.mode == "off":
                    return self.st.note
        self.event(f"{how} to {name} over {T:.1f} s" + (", one group at a time" if staged_move else ""))
        return f"to {name}"

    # The get-up and sit-down: the crouch planner (analysis/crouch_planner.py and .npz, numpy only, from
    # analysis/tuck_getup.py --export; copied here by deploy.sh). The user rejected the blend from the zero pose
    # (2026-12-10: the feet drag 12-19 cm under load) and aligning to zero on the floor (links rub). Open-loop: it
    # assumes the body lies belly down on a flat, hard floor, 52.5 mm up; it refuses starts it can't handle (a thigh
    # under 0.9 rad up, a toe or pad that can't be pressed down) and does not see the rest, so this checks the IMU.
    # Never run on servos yet: on hardware only after the user's go, at a torque limit they choose (it peaks at
    # 41-47 % of stall, worst servo RMS 65-119 % of rating over its 10 s).
    # The flat path starts by lifting the palms clear of the middle legs. See neutral.ground_plan
    # and analysis/pose_trials.py for the local trajectories and clearance checks.
    def _kin(self):
        if getattr(self, "kin", None) is None:
            from crouch_planner import NumpyKin
            from pathlib import Path as _P
            import crouch_planner
            k = NumpyKin(str(_P(crouch_planner.__file__).with_suffix(".npz")))     # beside the planner, wherever it is
            if k.joints != self.joints:
                raise ValueError("the crouch planner's joints differ from the robot's")
            if k.model_hash != self.model_hash:
                self.event(f"note: crouch planner for model {k.model_hash}, robot {self.model_hash}")
            self.kin = k
        return self.kin

    def _load_stair_probe(self):
        """Load the isolated reach only when its model, calibration and reference match."""
        import hashlib
        root = Path(__file__).resolve().parent
        plan = root / "stair_probe" / "reach.npy"
        if not plan.exists():
            return None
        expected = {
            plan: "3863162eb3b600465035b158403f167f15b5d8acd6dbe60fb3563c42cad2b978",
            root/"calibration.json": "066b731963b3b17d36718bac0315d49909c6a0f39377493eae9b767983a3846a",
            root/"robot.json": "8972f460fbb2954327d1dcc6e39d5cbf4793881e7bd408a29b794d289a2c1f8d",
        }
        try:
            if any(hashlib.sha256(f.read_bytes()).hexdigest() != h for f,h in expected.items()):
                return None
            a = np.load(plan, allow_pickle=False)
            if (self.dt != .02 or a.shape != (360,self.n) or not np.isfinite(a).all()
                    or not np.array_equal(a[0],a[-1]) or np.max(abs(a[0]-self.neutrals["down"])) > .001):
                return None
            a.setflags(write=False)
            return a
        except (ValueError, OSError):
            return None

    def stair_command(self, action, token, who, current, distance=None):
        with self.lock:
            if who is None or not current() or not self.stair_factory:
                return "stairs unavailable"
            if action == "film":
                from stair_probe.sequence import DISTANCES
                if type(distance) is not int or distance not in DISTANCES:
                    return "choose a supported approach distance"
                return self._start_reach(current, who, distance)
            if action == "find":
                return self._start_reach(current, who)
            st, seq = self.st, self.stairs
            now = time.monotonic()
            if (action != "climb" or seq is None or seq.film or st.mode != "plan" or self._motion_block()
                    or not self._imu_ok() or self.imu_stale_since is not None or not st.ok.all()
                    or self.last_tick is None or not 0 <= now-self.last_tick < .10
                    or self.shutdown_pending or self.lowering or self.torque_unknown
                    or self.safety.motion_limit < 530 or not np.isfinite(st.q).all()
                    or not seq.begin(who,token,now,st.target,st.q)):
                return "requires current edge placement"
            return self._start_pivot(seq,now)

    def _start_pivot(self, seq, now):
        st = self.st
        self.set_torque_limit(530)
        if st.mode != "plan" or self.safety.torque_limit != 530:
            self.hold("climb drive unavailable")
            return "drive setup failed"
        self.plan = (OneStepClimb(seq.tick), 18., now, "climb one")
        st.note = seq.note
        self.event(st.note)
        return st.note

    def stair_probe(self, confirmed=False, aligned=False, current=None):
        if confirmed is not True or aligned is not True:
            return "requires the verified stair reach and explicit support and alignment confirmation"
        return self._start_reach(current)

    def _start_reach(self, current, owner=None, distance=None):
        """One supported test, with no follow-on action or full climb reference."""
        with self.lock:
            st, a = self.st, self.stair_targets
            if a is None:
                return "requires the verified stair reach and explicit support and alignment confirmation"
            if st.mode != "hold" or self.lowering is not None or self.shutdown_pending:
                return "requires claws-down Hold"
            if reason := self._motion_block():
                return reason
            if (not self.imu_verified or not self._imu_ok() or self.torque_unknown or st.q is None
                    or st.ok is None or not st.ok.all() or self.last_tick is None
                    or not 0 <= time.monotonic()-self.last_tick < .10):
                return "needs fresh IMU and all joint readings"
            if min(self.safety.max_torque_limit,self.safety.motion_limit) < (530 if distance else 480) or self.rate < 9.6:
                return "reach unavailable at current limits"
            if (st.target is None or np.max(abs(st.target-a[0])) > .08 or not np.isfinite(st.q).all()
                    or np.max(abs(st.q-a[0])) > .08 or st.qd is None or np.max(abs(st.qd)) > .35):
                return "settle in claws-down neutral first"
            gyro, grav, ages = self.imu.sample()
            if (not self._valid_sample(gyro,grav,ages) or np.linalg.norm(gyro) > .15
                    or -grav[2] < np.linalg.norm(grav)*math.cos(math.radians(3))):
                return "requires a stationary level body"
            if current is None or not current():
                return "reach cancelled"
            self._generation += 1
            self.set_torque_limit(480)
            if st.mode != "hold" or self.safety.torque_limit != 480:
                return "drive setup failed"
            if owner is not None:
                self.stairs = self.stair_factory(owner, distance)
                self.plan = (self.stairs.tick, 20. + len(self.stairs.walk)/50, time.monotonic(), "find edge")
                st.mode, st.note = "plan", self.stairs.note
                self.event(st.note)
                return st.note
            self.plan = (lambda t: a[min(359,max(0,round(t*50)))], 7.2, time.monotonic(), "stair reach")
            self.goal = None
            st.mode, st.note = "plan", "stair reach"
            self.event("stair reach and withdraw, 7.2 s")
            return "stair reach and withdraw"

    def prepare_planner(self):
        """Before the loop starts, isolate the expensive IK from the control and WebSocket threads.
        Spawn never inherits the open serial port or IMU handles. Sit-down starts from a fixed stand."""
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        kin = self._kin()
        if kin.model_hash == self.model_hash:
            self.flip_toe_lift = landing_toe_lift(kin, self.neutrals["down"], self.lo, self.hi)
        pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        try:
            self.sit_plan = pool.submit(ground_plan, kin, kin.home, "sitdown").result(timeout=20.)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        self.plan_pool = pool

    def _ground_plan(self, kin, q, which):
        if self.plan_pool is None:
            return ground_plan(kin, q, which)
        if which == "sitdown":
            return self.sit_plan
        job = self.plan_pool.submit(ground_plan, kin, q, which)
        try:
            return job.result(timeout=6.)
        except TimeoutError:
            job.cancel()
            raise RuntimeError("planning took over 6 s") from None

    def plan_move(self, which: str, current=None):  # noqa: C901
        """'getup' (from lying in the crouch on the floor to standing) or 'sitdown' (standing to the crouch)."""
        with self.lock:
            if reason := self._motion_block():
                return reason
            if self.st.mode in ("policy", "blend", "plan"):
                return f"busy ({self.st.mode}): hold first"
            if not self.imu_verified:
                return "needs a fresh, verified IMU (belly down and level)"
            _, grav = self.imu.read()
            if -grav[2] < math.cos(math.radians(15)):
                return f"the body is tilted {math.degrees(math.acos(min(1, -grav[2]))):.0f} deg: the plan assumes it flat"
            if self.st.q is None:
                return "no plan: waiting for the first feedback frame"
            generation = self._generation
            q = np.array(self.st.q)
        try:
            kin = self._kin()
            if which == "getup" and zero_start(kin, q):
                which = "getup from flat"
            plan, T = self._ground_plan(kin, q, which)
        except Exception as e:      # RuntimeError: a start the planner can't handle
            return f"no plan: {e}"
        if which == "sitdown" and np.abs(plan(0.0) - q).max() > 0.15:
            return "sit down starts from standing: go to stand first"
        with self.lock:
            if current is not None and not current():
                return "no plan: client disconnected or stopped sending heartbeats"
            if self._motion_block() or generation != self._generation or self.st.mode != "hold":
                return "no plan: controller changed during planning"
            if -self.imu.read()[1][2] < math.cos(math.radians(15)):
                return "no plan: body tilted during planning"
            if np.max(np.abs(self.st.q - q)) > 0.1:
                return "no plan: starting pose changed during planning"
            self._generation += 1
            self.plan = (plan, T, time.monotonic(), which)
            self.goal = None
            self.st.mode, self.st.note = "plan", which
            self.set_torque_limit(self.safety.motion_limit)
            if self.st.mode == "off":
                return self.st.note
        self.event(f"{which}: {T:.1f} s, planned from the servos' positions")
        return f"{which} {T:.1f} s"

    @staticmethod
    def _policy_files(folder):
        # A newly copied policy must never use an older network or bounds.
        versions = []
        for name in ("policy.json", "policy.onnx", "bounds.json", "bounds.none", "reference.npz"):
            try:
                st = (folder / name).stat()
                versions.append((st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
            except FileNotFoundError:
                versions.append(None)
        return tuple(versions)

    def prepare_policy(self, folder):
        """Load the native inference engine and exercise the model while disarmed, before the loop starts."""
        folder = Path(folder)
        version = self._policy_files(folder)
        model = Policy(folder, self.joints)
        obs = np.zeros(sum(w for _, w in model.meta["observation"]), np.float32)
        for _ in range(5):
            output = model.act(obs)
            if output.shape != (self.n,) or not np.isfinite(output).all():
                raise ValueError(f"{folder.name}: invalid initial action")
        self.prepared_policies[folder] = (version, model)

    def _load_policy(self, run_dir):
        folder = Path(run_dir)
        cached = self.prepared_policies.get(folder)
        if cached and cached[0] == self._policy_files(folder):
            # Only the stateless ONNX session is shared. Every run gets a fresh
            # style, handover phase, owner, bounds and posture.
            model = cached[1]
            return deepcopy(model, {id(model.session): model.session})
        return Policy(run_dir, self.joints)

    def start_policy(self, run_dir: str, seconds: float = 2.0, override_imu=False, open_loop=False, duration_s=None, who=None,
                     confirm_roll=False, current=None, confirm_backflip=False, confirm_script=None, confirm_recovery=False):
        if duration_s is not None and (type(duration_s) not in (int,float) or not 0.5 <= duration_s <= 300):
            return "invalid action duration"
        with self.lock:
            if reason := self._motion_block():
                return reason
            generation = self._generation
        if not (self.imu_verified or override_imu):
            return "the IMU's mounting is not verified (cli.py imu-calibrate): no policy"
        try:
            p = self._load_policy(run_dir)
            if mm := self.insets_mm.get(p.task):
                p.home = inset_home(self._kin(), p.meta, self.robot, mm)
                p.style.home = p.home
                p.middle_inset_mm = mm
        except Exception as e:
            return f"policy not loaded: {e}"
        if open_loop and p.ref is None and p.style is None:
            return "open-loop needs a scripted motion or a rhythm (this policy has neither)"
        for _ in range(5):              # the network's first runs are its slowest: not in the control loop
            p.act(np.zeros(sum(w for _, w in p.meta["observation"]), np.float32))
        if p.hz != round(1 / self.dt):
            return f"the policy runs at {p.hz} Hz, the loop at {round(1 / self.dt)}"
        with self.lock:
            if current is not None and not current():
                return "client disconnected or stopped sending heartbeats while loading the policy"
            if self._motion_block() or generation != self._generation:
                return "controller changed while loading the policy"
            if not math.isfinite(seconds):
                return "invalid blend duration"
            if p.model_hash != self.model_hash:
                self.event(f"note: {p.name} was trained on model {p.model_hash}, the robot is {self.model_hash}")
            if p.name == BackRecovery.name or p.task.startswith("getup-calm-") or confirm_recovery:
                if (confirm_recovery is not True or p.name != BackRecovery.name or p.task not in BackRecovery.tasks
                        or open_loop or override_imu or duration_s is not None or not self._back_ready()
                        or p.model_hash != self.model_hash or p.steered or p.ref or p.style or p.hand
                        or not np.allclose(p.home, self.home, atol=1e-5)):
                    return "confirm back recovery from a quiet, inverted Hold with limbs near standing"
                # Do not move to standing before running the recovery. Wait one tick
                # at the existing targets and recheck the measured start on the bus.
                start = self.st.target.copy()
                p.recovery = BackRecovery(who)
                self.policy, self.open_loop = p, False
                self.return_pose, self.duration_s = "down", None
                self.command[:] = 0.
                self.on_back_frames = 0
                self.script_bridge = False
                self.blend = (lambda t: start, start, self.dt, time.monotonic(), "policy", False)
                self.st.mode, self.st.note = "blend", "checking back recovery"
                self._generation += 1
                return "to policy:" + p.name
            if self.st.mode == "hold" and self.st.gravity[2] > 0.:
                return "robot overturned, check limbs before back recovery"
            origin = identify(self.neutrals, self.st.target)
            if origin != identify(self.neutrals,self.st.q):
                origin = None
            if duration_s is not None and (origin is None or self.st.mode != "hold"):
                return "timed actions need a neutral standing start"
            if p.name in (ROLL_TRIAL, BACKFLIP_TRIAL):
                roll = p.name == ROLL_TRIAL
                approved = confirm_roll if roll else confirm_backflip
                valid_task = (p.task in ("barrel-roll2-margin","barrel-roll2-elbow","barrel-roll2-load","barrel-roll2-relief") if roll
                              else p.task in ("backflip2-rail","backflip2-margin","backflip2-load","backflip2-relief"))
                if (approved is not True or origin != "down" or self.st.mode != "hold"
                        or open_loop or override_imu or duration_s is not None or not self.imu_verified
                        or not valid_task or p.meta.get("reference") != ("barrel_roll2" if roll else "backflip2")
                        or p.model_hash != self.model_hash or self.st.ok is None or not self.st.ok.all()):
                    return "confirm one closed-loop " + ("roll" if roll else "backflip") + " from claws-down Hold"
            if p.name in RAVE_SECONDS:
                if (origin != "down" or self.st.mode != "hold" or confirm_script != p.name
                        or open_loop is not True or override_imu or duration_s is not None or not self.imu_verified
                        or p.model_hash != self.model_hash or self.st.ok is None or not self.st.ok.all()
                        or self.safety.motion_limit < RAVE_LIMIT or self.safety.max_torque_limit < RAVE_LIMIT):
                    return "confirm the selected choreography from claws-down Hold at 51%"
            if getattr(p, "hand", None):
                if (self.st.mode != "hold" or origin is None or p.model_hash != self.model_hash
                        or open_loop or override_imu or duration_s is not None or not self.imu_verified):
                    return "handover needs a verified neutral stand and manual control"
                if origin == "down" and p.hand.planted_offer:
                    p.hand.plant_for_handover()
                    p.home = p.hand.home.copy()
                p.hand.owner = who
                p.hand.auto_delivery = p.hand.five_walk and origin == "down"
                self.command[:] = 0.
                self.driver = who
                self.heartbeat(who)
            self.return_pose, self.duration_s = origin, duration_s
            self.policy, self.open_loop = p, bool(open_loop)
            return self.pose(f"policy:{p.name}", seconds, then="policy")

    def _finish_policy(self, grav, *, braked=False):
        """Only normal completion can return to the start. An interruption always wins."""
        origin = self.return_pose
        self.command[:] = 0
        self.return_pose = self.duration_s = self.started_at = None
        self.rest_plan = None
        if (origin and -grav[2] >= math.cos(math.radians(self.safety.plan_tilt_deg))
                and time.monotonic() - self.last_msg <= self.safety.link_stop_s):
            if self.recovery or getattr(self.policy, "task", "").startswith(("barrel-roll", "backflip")):
                # Recovery verifies its own trained exit on the current frame.
                # A flip also needs its entire winding and reference.
                start = landing_start(self.neutrals, self.st.q, self.st.target)
                verified = (self.recovery.ready if self.recovery else
                            self.turn is not None and self.turn.complete and self.policy.done(self.ref_t))
                if (origin != "down" or not verified or start is None or self.st.ok is None or not self.st.ok.all()):
                    self.hold("landing unconfirmed, check limbs")
                    return
                self.st.target = np.clip(start, self.lo, self.hi)
                goal = self.neutrals["down"]
                duration = .3 if max(abs(self.st.target-goal)) < .06 else self.safety.settle_s
                measured_flip = getattr(self.policy, "name", None) in (ROLL_TRIAL, BACKFLIP_TRIAL)
                toe_lift = self.flip_toe_lift if measured_flip and not self.recovery and duration > .3 else None
                curve = Landing(self.st.target, goal, duration, toe_lift)
                self.blend = (curve, goal, duration, time.monotonic(), "returned down", True)
                self.policy, self.st.mode, self.st.note = None, "blend", "recovering landing"
                self._generation += 1
                self.set_torque_limit(self.safety.motion_limit)
                self.event(f"landing correction from {max(abs(start-goal)):.3f} rad")
                return
            reply = self.pose(origin, self.safety.settle_s, returning=True, braked=braked)
            if reply == f"to {origin}" or self.st.mode == "off":
                return
        self.hold("done, no neutral return")

    def _held_claw_ready(self):
        return (self.st.mode == "hold" and self.held_hand is not None and self.lowering is None
                and not self.fault and self._imu_ok() and self.st.ok is not None and self.st.ok.all()
                and self.st.gravity[2] <= -.95 and self.st.target is not None)

    def grasp_action(self, action, who=None, *, confirmed=False):
        with self.lock:
            if action == "release_held":
                if confirmed is not True or who is None or self.held_open_owner is not None or not self._held_claw_ready():
                    return "wait for a stable Hold and confirm that the prop is supported"
                self.held_open_owner = who
                self.event("opening held right claw in place")
                if self.power_log is not None:
                    self.power_log.mark("handover_action", action=action, phase="held")
                return action
            h = self.hand
            if not h or h.owner is not who or self.st.mode != "policy":
                return "no active handover for this client"
            if reason := self._motion_block(handover=True):
                return reason
            if action == "race_throw":
                if (confirmed is not True or who is None or self.return_pose != "down"
                        or self.policy.task != "grasp-block-stride" or self.fault
                        or self.safety.torque_limit < 570 or self.rate < 9.5 or not self._imu_ok()
                        or self.st.ok is None or not self.st.ok.all() or self.st.gravity[2] > -.98
                        or self.command.any() or not h.start_toss(self.st.target)):
                    return "race throw requires a centred loaded claw and steady stance"
                self.set_torque_limit(570)
                if self.st.mode != "policy" or self.safety.torque_limit != 570:
                    return "throw limit unavailable"
                self.event("race throw started")
                return action
            if action in ("drop","drop_return") and (confirmed is not True or not self._imu_ok() or self.fault):
                return "confirm drop with fresh feedback"
            phase = h.phase
            if (self.st.ok is None or not self.st.ok.all() or self.st.gravity[2] > -.95
                    or self.command.any() or h.speed.any() or not isinstance(action,str) or not h.request(action)):
                return "wait for a stable, stationary handover"
            self.event(f"right claw {action}")
            if self.power_log is not None:
                self.power_log.mark("handover_action", action=action, phase=phase)
            if action == "finish":
                self._finish_policy(self.st.gravity)
            return action

    def release(self, who):
        """The client `who` is gone: its stick is let go."""
        with self.lock:
            if self.stairs and self.stairs.owner is who:
                self.hold("stair controller disconnected")
            if self.held_open_owner is who and who is not None:
                self.hold("held claw opening interrupted")
            if self.hand and self.hand.owner is who:
                self.hold("handover disconnected")
            if self.recovery and self.recovery.owner is who:
                self.hold("back recovery disconnected")
            if who is self.driver:
                self.driver, self.command = None, np.zeros(3)

    def set_command(self, fwd, side, turn, who=None, arm=None):
        """The walking command as the policy sees it: each a share of the task's top command (robogym's
        command / command_scale), clipped to +-1, the range trained. 1 forward is the top forward speed (m/s in
        snapshot()); backward was trained to a smaller share (walk-stride3: 0.6), which the page's limit sets.
        With several clients open (the page and the app), the one whose stick is pushed drives until it lets go: on
        15 Dec the open page's zeros cut the app's walk 180 times in 29 s."""
        try:
            cmd = np.array([fwd, side, turn], float)
        except (ValueError,TypeError):
            cmd = np.zeros(3)
        if cmd.shape != (3,) or not np.isfinite(cmd).all():
            cmd = np.zeros(3)
        self.heartbeat(who)
        with self.lock:
            if self.recovery:
                return
            h = self.hand
            if h:
                if h.owner is not who or self.st.mode != "policy" or h.phase != "carry":
                    return
                try:
                    speed = np.asarray(arm if arm is not None else [0.]*4, float)
                except (ValueError,TypeError):
                    speed = np.zeros(4)
                h.speed = bounded(speed) if speed.shape == (4,) and np.isfinite(speed).all() else np.zeros(4)
                if h.speed.any():
                    h.centering = False
                cmd = np.clip(cmd, [-h.reverse_limit,-1.,-1.], 1.)
            if who is not self.driver and (not cmd.any() or self.command.any()):
                return
            self.driver, self.command_at = who, self.last_msg
            self.command = np.clip(cmd, -1.0, 1.0)

    def imu_calibrate(self, step: str):
        """The IMU's mounting from two still poses (as cli.py imu-calibrate): 'level' (the robot level on a table),
        then 'nose' (its nose tipped down 20-40 deg). Writes calibration.json and uses it at once."""
        import json as _json
        from hardware import imu_rotation
        if not self._imu_ok():
            return "no fresh IMU reading"
        a = []
        for _ in range(20):
            if not self._imu_ok():
                return "IMU stopped during calibration"
            a.append(np.array(self.imu.grav_chip, float))
            time.sleep(0.05)
        a = np.array(a)
        if np.ptp(a, axis=0).max() > 0.3:
            return "it moved while reading: hold it still and try again"
        if step == "level":
            self._cal_level = a.mean(0)
            return "level read: now tip the nose down about 30 deg, hold still, and press 'nose down'"
        if getattr(self, "_cal_level", None) is None:
            return "read 'level' first"
        try:
            R = imu_rotation(self._cal_level, a.mean(0))
        except ValueError as e:
            return str(e)
        near = np.round(R)
        rounded = bool(np.abs(R - near).max() < 0.15 and abs(abs(np.linalg.det(near)) - 1) < 1e-6)
        if rounded:
            R = near
        path = Path(__file__).resolve().parent / "calibration.json"
        cal = _json.loads(path.read_text())
        cal["imu"] = {"R": R.round(4).tolist(), "verified": True, "_measured": time.strftime("%Y-%m-%d %H:%M")}
        path.write_text(_json.dumps(cal, indent=2) + "\n")
        self.imu.R, self.imu_verified, self._cal_level = R, True, None
        self.event(f"IMU mounting measured{' (a right-angle mounting)' if rounded else ''}: {R.round(2).tolist()}")
        return f"IMU calibrated{' (rounded to a right-angle mounting)' if rounded else ''}: {R.round(2).tolist()}"

    def set_move(self, k):
        """Which of the policy's moves to perform (the dance's or swing's list; training switched every 4-8 s)."""
        p = self.policy
        if p is None or not p.moves:
            return "the policy has no moves"
        p.style.move = int(k) % len(p.moves)
        self.event(f"move: {p.moves[p.style.move]}")
        return p.moves[p.style.move]

    def manual_limit(self, v):
        """A web slider must not change the rehearsed drive during a clip or either bridge."""
        with self.lock:
            if (self.st.mode == "blend" and self.script_bridge
                    or self.st.mode == "policy" and getattr(self.policy,"name",None) in RAVE_SECONDS):
                return "fixed choreography drive"
            if self.stairs or (self.plan and self.plan[3] == "stair reach"):
                return "fixed reach drive"
            return self.set_torque_limit(v)

    def set_torque_limit(self, v):
        v = int(min(max(v, 50), self.safety.max_torque_limit))
        with self.lock:
            if self.st.mode == "starting" or self.lowering or (self.fault and v > self.safety.bench_limit):
                return "torque change inhibited"
            if self.st.mode != "off":
                try:
                    self.s.set_torque_limit(v)
                except Exception as e:
                    return self.stop(f"torque limit write failed: {e}")
            self.safety.torque_limit = v
        self.event(f"torque limit {v / 10:.0f} %")
        return f"{v / 10:.0f} %"

    def set_rate(self, v):
        if not math.isfinite(v):
            return "invalid target rate"
        self.rate = float(min(max(v, 0.5), 20.0))
        self.event(f"target rate limit {self.rate:.1f} rad/s")
        return f"{self.rate:.1f} rad/s"

    # ---- the loop
    def start(self):
        if self.log_dir is not None:
            self.power_log = PowerLog(self.log_dir / "power.txt", self._power_sample)
        self.thread.start()
        threading.Thread(target=self._watchdog, daemon=True, name="watchdog").start()
        import gc
        gc.callbacks.append(self._gc_timer)

    def _note_imu_resets(self):
        """Each restart of the IMU with what the supplies did then: its own reported cause, the lowest
        servo voltage of the last second and the Pi's 5 V flag; a line in the events and one in power.txt."""
        resets = list(getattr(self.imu, "resets", ()))
        if resets and resets[-1] is not self.reset_noted:
            if resets[-1]["cause"] is None:             # the chip is asked as soon as it answers again: wait 1 s for it
                self.reset_wait += 1
                if self.reset_wait < 50:
                    return
            self.reset_noted, self.reset_wait = resets[-1], 0
            v = [x for t, x in list(self.rail.recent) if time.monotonic() - t < 2.0]
            pi = {} if self.power_log is None else self.power_log.pi
            resets[-1].update(servo_v_min=min(v) if v else None, pi_5v_low=pi.get("pi_undervolt_now"), mode=self.st.mode)
            flag = {True: "LOW", False: "ok", None: "unknown"}.get(pi.get("pi_undervolt_now"), "unknown")
            self.event(f"IMU restarted ({resets[-1]['cause'] or 'cause not told'}); servos at least "
                       f"{min(v) if v else float('nan'):.1f} V, the Pi's 5 V {flag}")
            if self.power_log is not None:
                self.power_log.mark("imu_restart",detail=resets[-1])

    def _power_sample(self):
        """Snapshot for the background recorder, including torque-off transitions."""
        rec = list(self.rail.recent)
        frame_started = self.frame_t0
        now = time.monotonic()
        v = [x for t, x in rec if now - t < 1.0]
        return {"mode": self.st.mode, "note": self.st.note[:60],
                "frames": self.st.frames, "frame_running": self.frame_running,
                "frame_start_age_s": round(now - frame_started, 3) if frame_started is not None else None,
                "policy": getattr(self.policy,"name",None),
                "reference_s": round(self.ref_t,3) if self.st.mode == "policy" else None,
                "packet_voltage_flags": sum(self.s.voltage_flags.values()), "v": self.rail.v, "v_min_1s": min(v) if v else None,
                "rail_age_s": round(now-rec[-1][0],3) if rec else None, "limb_voltage": self.rail.limb_snapshot(now),
                "amps": None if not math.isfinite(self.amps) else round(self.amps, 1),
                "limit": self.safety.torque_limit}

    def _gc_timer(self, phase, info):
        """A garbage collection over 5 ms is a stall the loop cannot see the cause of: noted with its generation."""
        if phase == "start":
            self._gc_t0 = time.perf_counter()
        elif getattr(self, "_gc_t0", None) is not None:
            ms = (time.perf_counter() - self._gc_t0) * 1000
            if ms > 5:
                self.counts["gc_slow"] += 1
                self.stalls.append({"t": time.strftime("%H:%M:%S"), "what": f"gc gen {info.get('generation')}",
                                    "ms": round(ms, 1)})

    def _watchdog(self):
        """2026-12-15 diagnostics: when a frame runs longer than stall_report_s, or no frame starts for that long past
        its time, every thread's stack is recorded once (self.stalls, the page and logs/stalls.txt): where the loop
        was held up (a bus read, a lock held by a request, the IMU thread, the GIL), which the log's timings can't say."""
        import traceback
        seen = None
        while not self._stop.is_set():
            time.sleep(0.01)
            t0 = self.frame_t0
            if t0 is None:
                continue
            late = time.monotonic() - t0 - (0 if self.frame_running else self.dt)
            if late < self.safety.stall_report_s or seen == t0:
                continue
            seen = t0
            frames = _sys._current_frames()
            stacks = {}
            for th in threading.enumerate():
                f = frames.get(th.ident)
                if f is not None:
                    stacks[th.name] = [f"{x.filename.rsplit('/', 1)[-1]}:{x.lineno} {x.name}"
                                       for x in traceback.extract_stack(f)[-6:]]
            rec = {"t": time.strftime("%H:%M:%S"), "what": "frame running" if self.frame_running else "frame not started",
                   "ms": round(late * 1000, 1), "mode": self.st.mode, "stacks": stacks}
            self.stalls.append(rec)
            self.counts["stalls_recorded"] += 1
            if self.log_dir is not None:
                try:
                    self.log_dir.mkdir(parents=True, exist_ok=True)
                    with open(self.log_dir / "stalls.txt", "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                except OSError:
                    pass

    def close(self):
        import gc
        self._stop.set()
        if self._gc_timer in gc.callbacks:
            gc.callbacks.remove(self._gc_timer)
        if self.thread.is_alive():
            self.thread.join(timeout=1)
        if self.st.mode != "off":
            self.stop("controller closed")
        if self.power_log is not None:
            self.power_log.close()
        self.imu.close()
        if self.plan_pool is not None:
            self.plan_pool.shutdown(wait=False, cancel_futures=True)
            self.plan_pool = None
        self.flush_log()
        if self._log_writer is not None:
            self._log_writer.join()

    def _rests(self, now, tipped):
        """A walk with the stick let go (or no client: the command is zeroed after link_stop_s): the policy gets
        release_s at a zero command to put its feet down, none if the robot is tipped over, then the legs hold still."""
        if self.command.any():
            forward, side, turn = self.command
            self.reverse_ease = (getattr(self.policy, "raised_reverse_ease", False)
                                 and forward < -.45 and max(abs(side), abs(turn)) < .1)
            from_raised = self.resting and self.policy.task in (
                "walk-claws-up-glide2", "walk-claws-up-trot", "walk-claws-up-pace", TRACK)
            if (self.rest_plan is not None or from_raised) and self.safety.walk_resume_s > 0:
                # The gait was paused partway through its step while the target
                # continued toward neutral. The raised stance also places the
                # middle knees farther forward than this gait's first step.
                # An abrupt start or a stale residual can move almost
                # every leg on the first frame back, even with a slow stick ramp.
                self.walk_resume = (now, self.st.target.copy())
                self.phase = self.walk_gain = 0.
                self.action[:] = 0.
            self.rest_plan = None
            if self.resting:
                self.event("stick pushed: walking")
            self.resting, self.let_go = False, None
        elif not self.resting:
            self.let_go = now if self.let_go is None else self.let_go
            if tipped or now - self.let_go >= self.safety.release_s:
                self.resting = True
                goal = walk_neutral(self.policy.task,self.neutrals)
                if not tipped and goal is not None and now - self.last_msg <= self.safety.link_stop_s:
                    self.rest_plan = (now,self.st.target.copy(),goal)
                    self.event("stick let go: settling to neutral")
                else:
                    self.event("stick let go: legs held still")
        return self.resting

    def _rest_target(self, now, grav):
        if self.rest_plan is None:
            return self.st.target
        if (-grav[2] < math.cos(math.radians(self.safety.plan_tilt_deg))
                or now-self.last_msg > self.safety.link_stop_s):
            self.rest_plan = None
            return self.st.target
        t0, start, goal = self.rest_plan
        elapsed, duration = now-t0, self.safety.settle_s
        if self.reverse_ease and getattr(self.policy, "raised_reverse_ease", False) and elapsed > .6*duration:
            # A planted middle toe can hold the knee back as the lead bound
            # opens. Stretch only the final 40% of the blend by 180 ms.
            elapsed = .6*duration + (elapsed-.6*duration) * (.4*duration / (.4*duration + .18))
        want = settle(start,goal,elapsed,duration)
        if getattr(self.policy,"task",None) == TRACK and 0 < elapsed < duration:
            # A planted rear toe can resist the entire knee extension. Transfer
            # load to the other supports as each foot moves back to neutral.
            u = elapsed/duration
            for middle, rear, sign, onset in zip(self.middle_axes, self.rear_axes, (1.,-1.), (.45,.09)):
                if onset < u < onset+.49:
                    lift = sign*.26*math.sin(math.pi*(u-onset)/.49)**2
                    want[rear[1]] += lift
                    want[rear[2]] -= lift*.52
                    want[middle[1]] -= lift*.45
            if getattr(self.policy, "raised_steering", False) and self.st.ok is not None and self.st.ok.all():
                # Keep the returning knee from pushing against a planted toe.
                # Relax the bound near the endpoint to reach the exact neutral.
                lead = .065 + max(0., u-.80)*.8
                want = np.clip(want, np.minimum(self.st.target, self.st.q-lead),
                               np.maximum(self.st.target, self.st.q+lead))
        if elapsed >= duration and np.allclose(self.st.target,goal):
            self.rest_plan = None
            self.action[:] = 0
            self.phase = 0.
        return want

    def _walk_lead(self, want, now):
        """Limit new target lead on the opt-in six-foot gait without reversing a loaded joint."""
        st = self.st
        step = getattr(self.policy, "sidestep", None)
        if (not getattr(step, "bound_lead", False) or st.ok is None or not st.ok.all()
                or st.qd is None or st.target is None or st.q is None):
            return want
        # Reverse and yaw need a longer stroke to clear a planted rear
        # foot. Keep the smaller allowance for straight forward travel.
        forward, _, turn = self.command
        limit = .090 if self.step_side else .108 if forward < 0 or abs(turn) > .01 else .085
        if not self.command.any():
            limit = .060
            if self.rest_plan is not None:
                t0, start, goal = self.rest_plan
                u = (now - t0) / self.safety.settle_s
                # Offload a middle toe that would otherwise stay pinned until
                # the last part of the neutral blend. Preserve both endpoints.
                if 0. < u < 1.:
                    want = want.copy()
                    for ids, sign in zip(self.middle_axes, (1., -1.)):
                        gain = min(1., max(0., sign*(start[ids[2]]-goal[ids[2]])/.24))
                        lift = .14*sign*gain*np.sin(np.pi*u)**2
                        want[ids[1]] += lift
                        want[ids[2]] -= .53*lift
                limit = .085 + max(0., u-.8)*.6
        # The encoder sample predates the staggered write. Extrapolate by
        # 10 ms at most 0.04 rad. The previous target is always admissible.
        predicted = st.q + np.clip(st.qd*.010, -.04, .04)
        want = np.clip(want, st.target-.095, st.target+.095)
        return np.clip(want, np.minimum(st.target, predicted-limit),
                       np.maximum(st.target, predicted+limit))

    def _walk_command(self, gyro=None):
        """Bound the initial stick travel, preserving its direction and immediate release."""
        requested = self.command
        peak = np.abs(requested).max()
        # During carry, very small commands keep the gait pushing against
        # stationary feet. Ignore that region before ramping. Do not round a
        # request up or affect the arm, normal walks or an immediate release.
        if self.hand and not self.hand.accepts_steering(np.linalg.norm(requested), self.dt):
            self.walk_gain = self.yaw_trim = 0.
            return np.zeros(3)
        if not peak:
            self.walk_gain = 0.
            self.yaw_trim = 0.
            return requested
        self.walk_gain = min(1., self.walk_gain + self.dt/max(self.dt,self.safety.walk_start_s))
        cmd = requested * min(1.,self.walk_gain/peak)
        if self.hand and getattr(self.policy, "task", None) == "grasp-block-stride":
            if getattr(self.hand, "step", None) is not None:
                # The alternating foot path closes the loop on yaw itself.
                return bounded(cmd)
            # Compensate for forward drift during a loaded right sidestep.
            # A deliberate turn or diagonal always wins.
            if gyro is not None and max(abs(cmd[:2])) > .25 and not cmd[2] and not (cmd[0] and cmd[1]):
                self.yaw_trim = float(np.clip(self.yaw_trim-gyro[2]*self.dt*.55,-.25,.25))
                cmd[2] = self.yaw_trim
                if not cmd[0] and cmd[1] < 0:
                    cmd[0] = .27*cmd[1]
            else:
                self.yaw_trim = 0.
            if requested[2]:
                # Turn and translation can come from independent controls.
                # Saturate their combined travel without changing the direction.
                cmd = bounded(cmd)
        if getattr(self.policy,"task",None) in (
                "walk-claws-up-glide","walk-claws-up-glide2","walk-claws-up-pace",TRACK):
            # At full yaw the loaded legs fight the floor. Keep the yaw command
            # in the useful band and integrate a small gyro correction in translation.
            if self.policy.task == "walk-claws-up-glide2" and not cmd[2] and not cmd[0] and cmd[1] < 0:
                cmd[0] = .16*cmd[1]
            yaw = cmd[2]*.56
            if gyro is not None and np.linalg.norm(cmd[:2]) > .12:
                self.yaw_trim = float(np.clip(self.yaw_trim + (yaw-gyro[2])*self.dt*.55,-.15,.15))
            else:
                self.yaw_trim = 0.
            cmd[2] = np.clip(yaw + self.yaw_trim,-.6,.6)
            # Glide2 loses straight-line tracking near its fastest forward gait
            # after an IMU gap. Keep low stick values and the drive limit unchanged.
            if self.policy.task in ("walk-claws-up-glide2","walk-claws-up-pace",TRACK) and cmd[0] > .7:
                cmd[0] = .7 + (cmd[0]-.7)*(.13/.30)
            if self.policy.task == TRACK:
                # The reverse end of this policy's training range is -1.2/2.0.
                cmd[0] = max(-.6,cmd[0])
                if getattr(self.policy, "raised_steering", False):
                    # Equal stick components used to travel mostly forward.
                    if cmd[0] > 0.:
                        cmd[0] *= 1. - .35*min(1., 2*abs(requested[1]))
                    else:
                        cmd[0] = max(-.52, cmd[0])
                cmd[1] *= .85
                if getattr(self.policy, "raised_arc", False) and requested[0] > .5 and gyro is not None:
                    # Small steering requests need more response during a forward
                    # stride. Keep the gyro's reference unchanged. Fade the extra
                    # input for sidesteps and larger turns without reversing slope.
                    forward, side, turn = requested
                    active = np.clip(4*(forward-.5), 0., 1.) * np.clip(2.-8*abs(side), 0., 1.)
                    limit = max(0., (.5-abs(turn))*.25)
                    extra = .60*np.clip(turn, -limit, limit)*active*self.walk_gain
                    cmd[2] = np.clip(cmd[2]+extra, -.6, .6)
                if getattr(self.policy, "raised_corner", False) and cmd[0] > .2:
                    # In tight left curves after a right diagonal, the raised
                    # gait can continue rotating right. Trade forward travel
                    # for yaw while retaining the original support stance.
                    if getattr(self.policy, "progressive_left", False):
                        weight = self._curve_weight(requested)
                    else:
                        weight = min(1., max(0., (requested[2]-.3)*2.5), max(0., 1.-4*abs(requested[1])))
                    cmd[0] -= weight * min(.5*cmd[0], .7*(cmd[0]-.2))
        return cmd

    def _raised_start_phase(self, starting):
        """Begin a forward stride later in the leg cycle, then rejoin the ordinary clock."""
        ticks = max(1, round(.20/self.dt))
        if starting:
            forward, side, turn = self.command
            self.start_phase_ticks = 0
            if forward > 2*max(abs(side), abs(turn)) and self.walk_resume is not None:
                # Trim the first transfer towards a requested turn. Keep the
                # trim fixed through the blend even if the thumb moves.
                self.phase = math.radians(20 - float(np.clip(45*turn, -2., 3.)))
                self.start_phase_step = self.phase / ticks
                self.start_phase_ticks = ticks
        elif self.start_phase_ticks:
            self.phase = (self.phase - self.start_phase_step) % (2*math.pi)
            self.start_phase_ticks -= 1

    def _curve_weight(self, requested):
        # Knee relief can let an opposing diagonal carry through a gentle
        # left turn. Ease forward travel sooner, keeping the 0.4 endpoint.
        onset = .05 if getattr(self.policy, "raised_knee_relief", False) else .15
        return min(1., max(0., (requested[2]-onset)/(.40-onset)), max(0., 1.-4*abs(requested[1])))

    def _raised_base(self, p, now, command=None):
        """Adjust middle support for the requested direction and retain it through braking."""
        if p.task == TRACK:
            # Track was trained with the forward stance. Bring its feet inward
            # for sidesteps, reverse and yaw. Fade the forward sweep with it.
            fwd, side, turn = self.command
            if getattr(p, "progressive_left", False) and command is not None and fwd > .2:
                # Match forward knee support to the reduced speed in medium
                # curves. Fade back to the tight-turn stance by 0.70 yaw.
                mix = min(self._curve_weight(self.command), max(0., (.70-turn)/.15),
                          (fwd-.2)*5.)
                fwd += mix*(command[0]-fwd)
            if self.command.any():
                weight = min(1., max(0.,2*(max(abs(side),abs(turn),-fwd)-max(0.,fwd))))
                change = self.dt/.2
                self.forward_support += np.clip(weight-self.forward_support,-change,change)
                reverse = fwd < 0 and abs(fwd) > abs(side)
                if getattr(p, "raised_steering", False):
                    # Neither pure direction supplies knee inset when forward
                    # and lateral/yaw requests tie. Crossfade through a mixed
                    # stance while preserving the original sweep clock.
                    mixed = min(1., 2*max(abs(side),abs(turn)), 2*max(0.,fwd))
                    goal = weight*(.28 if reverse else .30) + .25*max(0.,mixed-weight)
                    rate = .30*change
                else:
                    reach = .36 if reverse else .23
                    goal, rate = weight*reach, change*reach
                self.track_inset += np.clip(goal-self.track_inset,-rate,rate)
            inset = self.track_inset
            if getattr(p, "raised_stride", False):
                # Fade a small extra knee inset in over 200 ms on a straight
                # stride. Let it unwind during braking before neutral takes over.
                forward = np.clip(2*(fwd-max(abs(side),abs(turn))), 0., 1.)
                self.stride_support += np.clip(forward-self.stride_support, -self.dt/.2, self.dt/.2)
                inset += .10*self.stride_support
            base = p.home.copy()
            for axes, sign in zip(self.middle_axes,(1.,-1.)):
                base[axes[2]] -= sign*inset
            if getattr(p, "raised_traction", False):
                # Share forward support with the rear legs. Use the same
                # 200 ms fade as the middle knees through turns and braking.
                for axes, sign in zip(self.rear_axes, (1., -1.)):
                    base[axes[1]] -= sign*.04*self.stride_support
            return base
        if p.task not in ("walk-claws-up-glide2","walk-claws-up-pace"):
            return None
        # A forward stop with the trained knee angles can tip before the neutral blend
        # begins. Keep the final 0.16 rad of knee extension for standing. Lateral and
        # reverse strides need the original stance to avoid dragging the feet.
        fwd, side, turn = self.command
        if self.command.any():
            weight = max(0., min(1., 2.*(fwd-max(abs(side),abs(turn)))))
            if self.walk_resume is None or self.walk_resume[0] != now:
                # The first command already blends from rest. Ease changes made mid-stride.
                step = self.dt/.4
                weight = min(self.forward_support+step, max(self.forward_support-step, weight))
            self.forward_support = weight
        if not self.forward_support:
            return None
        base = p.home.copy()
        for axes, sign in zip(self.middle_axes, (1.,-1.)):
            ahead = self.neutrals["up"][axes].copy()
            ahead[2] -= .16*sign
            base[axes] += self.forward_support * (ahead-base[axes])
        return base

    def _raised_stride_target(self, want, ok):
        """Keep enough encoder lead for a full stroke on the raised smooth-floor actor."""
        st = self.st
        if not ok.all() or st.qd is None:
            return want
        predicted = st.q + np.clip(st.qd*.008, -.04, .04)
        lead = .115
        if getattr(self.policy, "raised_steering", False):
            lead -= .030*np.clip(-2*self.command[0], 0., 1.)
        target = np.clip(want, np.minimum(st.target, predicted-lead),
                         np.maximum(st.target, predicted+lead))
        if getattr(self.policy, "raised_knee_relief", False):
            self._ease_middle_knees(target, predicted)
        return target

    def _ease_middle_knees(self, target, predicted):
        """Ease a lagging knee while its measured speed is low, mirrored about the body."""
        st = self.st
        for (_, hip, knee), sign in zip(self.middle_axes, (1., -1.)):
            lag = (st.q[knee] - st.target[knee]) * sign
            closing = lag > 0.
            strength = min(1., max(0., (abs(lag) - .035) / .025))
            strength *= min(1., max(0., (2. - abs(st.qd[knee])) / 1.6))
            if closing:
                pressure = (st.q[hip] - st.target[hip]) * sign
                strength *= min(1., max(0., (pressure - .010) / .030))
            if not strength:
                continue
            bound = .115 - strength * (.040 if closing else .045)
            direction = sign if closing else -sign
            excess = direction * (predicted[knee] - target[knee]) - bound
            if excess > 0.:
                # A loaded knee may retreat at most 12 mrad past the previous
                # target. Leave any faster policy-requested unloading intact.
                room = .012 + direction * (st.target[knee] - target[knee])
                target[knee] += direction * min(excess, max(0., room))

    def _raised_handoff_target(self, want, command, now, ok):
        forward, side, turn = command
        straight = max(abs(side), abs(turn)) < .24
        entering_forward = self.raised_lateral_input and forward > .35 and straight
        if entering_forward:
            right_exit = self.raised_lateral_input < 0 and getattr(self.policy, "raised_handoff_rear_yaw", False)
            self.raised_handoff_until = now + (.36 if right_exit else .26)
            self.raised_handoff_yaw_until = now + .12 if right_exit else 0.
        lateral = abs(side) >= .35 and abs(side) > 1.25*max(abs(forward), abs(turn))
        if lateral:
            self.raised_lateral_input = -1 if side < 0. else 1
            self.raised_lateral_at = now
        elif (entering_forward or not getattr(self.policy, "raised_handoff_diagonal", False)
              or self.raised_lateral_at is None or now-self.raised_lateral_at > .18
              or forward <= .05 or side*self.raised_lateral_input <= .10 or abs(turn) >= .24):
            # Brief diagonals can be part of a single thumb movement. A held
            # diagonal, a turn, or a stick release starts a different command.
            self.raised_lateral_input = 0
            self.raised_lateral_at = None
        if forward > .30 and straight and now < self.raised_handoff_until:
            # A planted middle knee can lag after the lateral stroke.
            # Limit target lead while the gait takes its first forward step.
            knees = [axes[2] for axes in self.middle_axes if ok[axes[2]]]
            measured = self.st.q[knees]
            want[knees] = np.clip(want[knees], measured-.10, measured+.10)
            if now < self.raised_handoff_yaw_until:
                # The rear yaw joints carry the early load after a right sidestep.
                hips = [axes[0] for axes in self.rear_axes if ok[axes[0]]]
                measured = self.st.q[hips]
                want[hips] = np.clip(want[hips], measured-.11, measured+.11)

    def _observe(self, p: Policy, q, qd, gyro, grav, command=None, center=None):
        parts = {"gyro": gyro, "gravity": grav, "joint_pos_minus_home": q - (p.home if center is None else center), "joint_vel": qd,
                 "last_action": self.action, "command_fwd_side_turn_normalised": self.command if command is None else command,
                 "gait_clock_sin_cos": np.array([math.sin(self.phase), math.cos(self.phase)]),
                 "goal_index": np.zeros(1),
                 "reference_progress": np.array([min(self.ref_t / max(p.reference_s, 1e-9), 1.0)]),
                 "move_index": np.array([float(p.style.move if p.style else 0)])}
        if self.hand:
            parts["joint_pos_minus_reference"] = q - self.hand.reference
            parts["stage_index_and_time"] = self.hand.observation
        return np.concatenate([parts[b] for b in p.blocks]).astype(np.float32)

    def _feedback_fault(self, now, reason):
        if self.feedback_lost is None:
            self.feedback_lost = now
            if self.log_dir is not None:
                self.trace_pending_reason = "feedback_loss"
            if self.power_log is not None:
                self.power_log.mark("servo_feedback_lost", reason=reason, sampled_at_s=round(now, 3))
        self.bad_frames.append(now)
        while self.bad_frames and now - self.bad_frames[0] > 1.0:
            self.bad_frames.popleft()
        # 2026-12-15 (the user: a working, stable robot first): a glitch holds; torque goes off only when the servos
        # have not been heard for feedback_stop_s (torque off drops a standing robot; the servos hold their goals)
        if now - self.feedback_lost >= self.safety.feedback_stop_s:
            self.lower(f"persistent feedback loss: {reason}")
        else:
            self._freeze(reason)

    def _check_timing(self, now):
        """Check scheduler gaps before evaluating a time-based trajectory."""
        gap = 0 if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        if self.st.mode in ("starting", "off"):
            self.late_frames = 0
            return
        if gap > 2 * self.dt or self.late_frames >= self.safety.max_overruns:
            self.counts["late_frames"] += 1
            self.event(f"control loop late: {gap * 1000:.0f} ms since the last frame, {self.late_frames} late in a row")
            # a plan or blend runs on its own clock: it skips the stall instead of jumping ahead (the rate limit
            # would catch a jump, but a paused clock keeps the motion as planned); a policy holds; a hold goes on
            if gap > 2 * self.dt:
                self._shift_clock(gap - self.dt, now)
            if self.st.mode == "policy" and (gap > self.safety.policy_gap_s or self.late_frames >= self.safety.max_overruns):
                self._freeze("control deadline missed")
            self.late_frames = 0

    def _shift_clock(self, by, now):
        """A plan or blend paused by `by` seconds (its targets as they were): a stall or a stale IMU. Never to before
        its start: a move made during a stall (planning one takes the CPU for about 1 s) starts now, not later."""
        if self.plan is not None:
            f, T, t0, name = self.plan
            self.plan = (f, T, max(t0, min(t0 + by, now)), name)
        if self.blend is not None:
            f, pose, T, t0, then, bridged = self.blend
            self.blend = (f, pose, T, max(t0, min(t0 + by, now)), then, bridged)

    @staticmethod
    def _valid_imu_vectors(gyro, gravity):
        return np.isfinite(gyro).all() and np.isfinite(gravity).all() and .9 < np.linalg.norm(gravity) < 1.1

    def _valid_sample(self, gyro, gravity, ages):
        return (not self.imu.error and not getattr(self.imu,"restarting",False)
                and all(0 <= age <= self.safety.imu_max_s for age in ages)
                and self._valid_imu_vectors(gyro, gravity))

    def _pause_imu(self, now, reason="stale IMU"):
        """Leave the servo goals and drive in place. The outer loop still services IMU and health."""
        mode = self.st.mode
        live = mode=="policy"
        if self.imu_stale_since is None and self.power_log is not None:
            # One record per interruption, including flips that freeze immediately.
            # These ages describe the last observed milestones, which may span
            # different polls. A stale report alone does not imply a chip reset.
            sampled = time.monotonic()
            stamps = {key: getattr(self.imu, key, None) for key in
                      ("last_turn", "poll_started", "bus_acquired", "poll_finished")}
            self.power_log.mark("imu_interruption", mode=mode, reason=reason,
                                sample_ms=[round(a*1000, 1) if math.isfinite(a) else None
                                           for a in self.imu_ages],
                                milestone_age_ms={k: round(max(0.,sampled-v)*1000, 1)
                                                  for k,v in stamps.items() if v is not None},
                                bad_reads=getattr(self.imu, "bad_reads", None),
                                chip_resets=getattr(self.imu, "chip_resets", None),
                                restarting=getattr(self.imu, "restarting", False))
        if self.recovery or (live and (self.turn is not None or self.policy is None)):
            return self._freeze(f"{reason} during uninterruptible motion")
        if self.imu_stale_since is None:
            self.imu_stale_since = now
            self.counts["imu_pauses"] += 1
            self.event(f"{mode} paused: {reason}" + (f" ({self.imu.error})" if self.imu.error else ""))
        wait = self.safety.policy_imu_pause_s if live else self.safety.imu_pause_s
        if now-self.imu_stale_since >= wait:
            return self._freeze(f"{reason} for {wait:.2f} s during the {mode}")
        if not live:
            self._shift_clock(self.dt,now)
            return self._write(self.st.target)

    def _resume_imu(self, now):
        paused = now-self.imu_stale_since
        wait = self.safety.policy_imu_pause_s if self.st.mode == "policy" else self.safety.imu_pause_s
        if paused >= wait:
            return self._freeze("IMU recovery timeout")
        if self.st.mode=="policy":
            # Phase, reference and handover advance by steps. Shift wall clocks only.
            if self.started_at is not None:
                self.started_at += paused
            if self.let_go is not None:
                self.let_go += paused
            if self.rest_plan:
                self.rest_plan = (self.rest_plan[0]+paused,*self.rest_plan[1:])
            if self.walk_resume:
                self.walk_resume = (self.walk_resume[0]+paused,self.walk_resume[1])
            if self.raised_handoff_until > self.imu_stale_since:
                self.raised_handoff_until += paused
            if self.raised_handoff_yaw_until > self.imu_stale_since:
                self.raised_handoff_yaw_until += paused
            if self.raised_lateral_at is not None:
                self.raised_lateral_at += paused
        if self.power_log is not None:
            self.power_log.mark("imu_resumed", mode=self.st.mode, paused_ms=round(paused*1000,1))
        self.event(f"IMU back after {paused:.2f} s")
        self.imu_stale_since = None

    def _tipped(self, grav):
        return -grav[2] < math.cos(math.radians(self.safety.max_tilt_deg))

    def _step(self, now):
        st, sf = self.st, self.safety
        if st.mode == "starting":  # the arming thread owns the bus
            self.film_gyro.clear()
            return
        active = st.mode != "off"
        raw, ok = self.s.read_state(allow_fallback=False, retries=2 if active else 0)
        self.t_read = time.monotonic()
        ok &= np.isfinite(raw) & (raw >= 0) & (raw <= 4095)
        st.ok = ok
        if ok.all():
            q = self.s.to_rad(raw)
            st.q, st.qd = q, self.vel.update(q, now)
        gyro, grav, self.imu_ages = self.imu.sample()
        valid_imu = self._valid_sample(gyro, grav, self.imu_ages)
        if valid_imu:
            st.gyro, st.gravity = gyro, grav
        if active and valid_imu and ok.all():
            self.film_gyro.append((now, float(gyro[0]), float(gyro[1]), float(gyro[2])))
        else:
            self.film_gyro.clear()
        if st.mode == "hold" and valid_imu and not self.fault and BackRecovery.on_shell(st, self.home):
            self.on_back_frames += 1
        else:
            self.on_back_frames = 0
        if not active or st.target is None:
            return
        if self.lowering is not None:
            return self._lower_step(now)
        if not ok.all():
            # the robot, 2026-12-14: about 3 whole-bus misses a minute and single ones (RF_J2-J4); one froze a move
            self.miss_run += 1
            if self.miss_run > sf.ride_misses or st.q is None:
                missing = [self.joints[i] + (f" ({self.s.read_error(i)['error']})"
                           if i in self.s.last_packet_fault else "") for i in np.flatnonzero(~ok)]
                detail = ", ".join(missing) if len(missing) <= 3 else f"{len(missing)} of {self.n} joints"
                return self._feedback_fault(now, f"invalid servo feedback: {detail}")
            self.ridden += 1
        else:
            self.miss_run = 0
        if ok.all():
            self.feedback_lost = None
        if self.frame_t0 is not None:
            stale = np.flatnonzero(time.monotonic() - self.health_times > sf.health_max_s)
            if len(stale) and "stale health" not in self.notes_once:
                self.notes_once.add("stale health")
                self.event(f"health data older than {sf.health_max_s:.0f} s: {self.joints[stale[0]]} (noted, holding on)")
            elif not len(stale):
                self.notes_once.discard("stale health")
            lagging = np.abs(st.target - st.q) > sf.lag_rad
            self.lag_since = np.where(lagging, np.minimum(self.lag_since, now), np.inf)
            if now - self.lag_since.min() >= sf.lag_s:
                return self.lower(f"sustained joint lag: {self.joints[self.lag_since.argmin()]}")
        if self.fault:
            if st.mode == "hold" and ok.all() and self.miss_run == 0 and valid_imu and not self.hazards:
                self.healthy_since = self.healthy_since or now
                if now - self.healthy_since >= sf.fault_clear_s:
                    self.event(f"cleared after {sf.fault_clear_s:.0f} s healthy: {self.fault}")
                    self.counts["faults_cleared"] += 1
                    self.fault, self.healthy_since = "", None
                    self.goal = np.array(st.target)            # holds where it stopped; the move is not resumed
                    st.note = "holding (cleared)"
            else:
                self.healthy_since = None
            return  # do not advance a target or resume a cancelled trajectory

        quiet = now - self.last_msg
        if (st.mode == "blend" and self.blend is not None and isinstance(self.blend[0], Landing)
                and quiet > sf.link_stop_s):
            self.hold("landing link lost")
            return self._write(st.target)
        if (st.mode == "policy" or (self.frame_t0 is not None and st.mode in ("plan", "blend"))) and quiet > sf.link_hold_s:
            self.hold(f"no word from the client for {quiet:.1f} s")
        elif quiet > sf.link_stop_s or now - self.command_at > sf.link_stop_s:     # another client's heartbeat is no stick
            self.command = np.zeros(3)
            if self.hand:
                self.hand.speed[:] = 0.
                if quiet > sf.link_stop_s:
                    self.hold("handover link lost")

        # A stale IMU may pause the gait. It must not bypass link loss, a sustained
        # joint error, a manual Hold, a stop request or a servo fault.
        if st.mode in ("plan","blend","policy"):
            if not valid_imu:
                reason = "stale IMU" if self._valid_imu_vectors(gyro, grav) else "invalid IMU vectors"
                return self._pause_imu(now, reason)
            if self.imu_stale_since is not None:
                self._resume_imu(now)
                if self.fault:
                    return

        want = st.target if self.goal is None else self.goal
        if self.held_open_owner is not None:
            if not valid_imu or not self._held_claw_ready():
                self.held_open_owner = None
                self.goal = np.array(st.target)
                want = self.goal
                self.event("held claw opening interrupted by feedback")
            else:
                finger = self.held_hand.finger
                opened = float(np.clip(self.held_hand.offer[finger], self.lo[finger], self.hi[finger]))
                want = np.array(st.target)
                want[finger] += np.clip(opened - want[finger], 0., self.dt)
                self.goal = want
                if st.q[finger] >= opened - .04 and want[finger] >= opened:
                    self.held_hand = self.held_open_owner = None
                    self.event("held right claw open")
        if st.mode == "blend" and self.blend is not None:
            f, pose, T, t0, then, bridged = self.blend
            if self.recovery and (quiet > sf.link_stop_s or not BackRecovery.on_shell(st, self.home)):
                self.hold("back recovery start changed")
                return self._write(st.target)
            if isinstance(f, Landing):
                feedback = ok.all()
                reason = f.fault(now-t0, st.q, st.target, grav, gyro, feedback=feedback)
                if reason:
                    self.hold(reason)
                    return self._write(st.target)
                if not feedback:
                    # The normal miss budget has already been checked above.
                    # Keep the last goals and wait for fresh position feedback
                    # before taking another step toward neutral.
                    self._shift_clock(self.dt, now)
                    return
            if bridged and -grav[2] < math.cos(math.radians(sf.plan_tilt_deg)):
                self.hold(f"tipped past {sf.plan_tilt_deg:.0f} deg between postures")
                return self._write(st.target)
            u = (now - t0) / T
            want = f(min(now - t0, T))
            if u >= 1.0:
                self.blend = None
                if then == "policy" and self.policy is not None:
                    st.mode, st.note = "policy", self.policy.name
                    limit = sf.motion_limit if self.open_loop else sf.policy_limit
                    if not self.open_loop and self.policy.name in GAIT_TRIALS and sf.gait_trial_limit is not None:
                        limit = sf.gait_trial_limit
                    if self.policy.name == ROLL_TRIAL and sf.roll_limit is not None:
                        limit = sf.roll_limit
                    if self.policy.name == BACKFLIP_TRIAL and sf.backflip_limit is not None:
                        limit = sf.backflip_limit
                    if self.policy.name in RAVE_SECONDS:
                        limit = RAVE_LIMIT
                    self.set_torque_limit(limit)
                    if st.mode == "off":
                        return
                    self.action[:] = 0.0
                    self.walk_gain, self.walk_resume = 0., None
                    self.step_side = 0
                    self.raised_mirror = False
                    self.raised_mirror_used = False
                    self.raised_lateral_input = 0
                    self.raised_lateral_at = None
                    self.raised_handoff_until = 0.
                    self.raised_handoff_yaw_until = 0.
                    self.forward_support = 0.
                    self.track_inset = 0.
                    self.stride_support = 0.
                    self.start_phase_ticks = 0
                    self.yaw_trim = 0.
                    self.phase = self.ref_t = 0.0
                    self.turn = Turn.for_task(self.policy.task)
                    self.started_at, self.rest_plan = now, None
                    self.resting, self.let_go = True, None
                    self.event(f"policy {self.policy.name} ({self.policy.task}) running at {sf.torque_limit/10:g}% drive limit")
                else:
                    self.goal = pose
                    st.mode = "hold"
                    st.note = f"done, {then}" if then.startswith("returned ") else "arrived"
                    if bridged:
                        self.set_torque_limit(self.safety.bench_limit)
        elif st.mode == "plan" and self.plan is not None:
            plan, T, t0, name = self.plan
            # A stair pivot intentionally exceeds 35 degrees. Reach-only stays guarded.
            if not isinstance(plan, OneStepClimb) and -grav[2] < math.cos(math.radians(sf.plan_tilt_deg)):
                self.hold(f"tipped past {sf.plan_tilt_deg:.0f} deg during the {name}")
                return self._write(st.target)
            u = now - t0
            if self.stairs:
                from stair_probe.sequence import Missed
                seq = self.stairs
                if u >= T or not ok.all() or quiet > sf.link_stop_s:
                    return self.hold("stair attempt interrupted")
                if (seq.film and seq.stage == "placed" and now >= seq.deadline - 2.6
                        and seq.supported(st.target-st.q) and now < seq.deadline):
                    if (self._motion_block() or not self._imu_ok() or self.imu_stale_since is not None
                            or self.shutdown_pending or self.lowering or self.torque_unknown
                            or self.safety.motion_limit < 530 or not np.isfinite(st.q).all()
                            or not seq.begin(seq.owner,seq.token,now,st.target,st.q)):
                        return self.hold("stair start interrupted")
                    self._start_pivot(seq,now)
                    if st.mode != "plan":
                        return
                pitch = math.degrees(math.asin(float(np.clip(-grav[0], -1, 1))))
                try:
                    want = seq.tick(now, st.target, st.q, pitch)
                except Missed as why:
                    return self.hold(f"stairs: {why}")
                st.note = seq.note
                if seq.stage == "finished":
                    self.stairs = None
                    self.plan, self.goal = None, want
                    st.mode = "hold"
                    self.set_torque_limit(sf.bench_limit)
                    self.event(st.note)
                if self._write(want) is not True and self.stairs:
                    self.hold("stair write interrupted")
                return
            want = np.asarray(plan(min(u, T)), float)
            if u >= T:
                self.plan, self.goal = None, want
                st.mode, st.note = "hold", f"{name} done"
                self.set_torque_limit(self.safety.bench_limit)
                self.event(f"{name} done")
        elif st.mode == "policy" and self.policy is not None:
            p = self.policy
            if self.turn is not None:
                self.turn.sample(grav, gyro, self.dt, ok.all())
            # An intentional inversion crosses every absolute tilt threshold.
            # Keep sampling the turn for the exit, without interrupting the flip.
            if self.recovery:
                age = now - self.started_at
                if quiet > sf.link_stop_s or age >= self.recovery.timeout:
                    self.hold("back recovery link lost" if quiet > sf.link_stop_s else "back recovery timed out")
                    return self._write(st.target)
                if self.recovery.complete(st, self.home, age, self.dt):
                    self._finish_policy(grav)
                    return self._write(st.target)
            tipped = self.turn is None and not self.recovery and self._tipped(grav)
            elapsed = (self.duration_s is not None and self.started_at is not None
                       and now-self.started_at >= self.duration_s)
            if elapsed and p.steered:
                # Land the feet, then plan one return straight to the starting neutral. Do not visit
                # the other walk's neutral first, or start a second settle after a normal stick release.
                self.command[:] = 0
                if self._rests(now, tipped):
                    self._finish_policy(grav, braked=self.rest_plan is not None)
                    return self._write(st.target)
                elapsed = False
            if elapsed:
                self._finish_policy(grav)
                return self._write(st.target)
            starting_walk = self.resting
            if p.steered and not self.hand:
                if self._rests(now, tipped):
                    self.yaw_trim = 0.
                    self.step_side = 0
                    self.raised_mirror = False
                    self.raised_mirror_used = False
                    self.raised_lateral_input = 0
                    self.raised_lateral_at = None
                    self.raised_handoff_until = 0.
                    self.raised_handoff_yaw_until = 0.
                    returning = self._rest_target(now,grav)
                    if self.rest_plan is not None:
                        returning = self._walk_lead(returning, now)
                    return self._write(returning)
            elif tipped:
                self.hold(f"tipped past {sf.max_tilt_deg:.0f} deg")
                return self._write(st.target)
            if self.hand and self.hand.phase == "throwing":
                hand = self.hand
                if (not ok.all() or sf.torque_limit != 570 or self.rate < 9.5
                        or (hand.toss_frame < 34 and st.q[hand.finger] < .06)):
                    self.hold("throw interrupted - check prop")
                    return self._write(st.target)
                if hand.toss_frame >= 82:
                    if st.q[hand.finger] < .45:
                        self.hold("check claw before continuing")
                    else:
                        hand.phase = "returning"
                        self._finish_policy(grav)
                    return self._write(st.target)
                if self._write(hand.toss_target(st.target)):
                    hand.toss_frame += 1
                elif self.st.mode == "policy":
                    self.hold("throw write interrupted")
                return
            if self.open_loop and getattr(p, "name", None) in RAVE_SECONDS:
                if p.done(self.ref_t):
                    self._finish_policy(grav)
                    return self._write(st.target)
                want = np.clip(p.base(self.phase, self.command * p.command_scale, self.ref_t),
                               p.bounds[:, 0], p.bounds[:, 1])
                # The music clock identifies targets sent to every limb. Retry
                # this reference frame if the bus only took part of the write.
                if self._write(want):
                    self.ref_t += self.dt
                return
            if getattr(p, "raised_start", False):
                self._raised_start_phase(starting_walk)
            command = self._walk_command(gyro) if p.steered else self.command
            center = self._raised_base(p,now,command) if p.steered and not self.hand else None
            step = getattr(p, "sidestep", None)
            if step:
                side = step.select(command, self.step_side)
                if (side < 0) != (self.step_side < 0) and not starting_walk:
                    # Preserve the physical support tripod on a direct reversal.
                    self.phase = (self.phase + math.pi) % (2 * math.pi)
                if self.step_side and not side and not starting_walk and command.any() and sf.walk_resume_s > 0.:
                    # The normal gait can ask a planted hip to turn abruptly
                    # when the mirrored step hands off to forward or turn.
                    self.walk_resume = (now, st.target.copy())
                self.step_side = side
            reflection = step if self.step_side < 0 else None
            raised_step = getattr(p, "raised_sidestep", None)
            if raised_step:
                # Track's rightward step slips less. Reflect for predominantly
                # leftward commands and retain the stance phase on reversals.
                forward, side, turn = command
                threshold = .16 if self.raised_mirror else .24
                # Keep the active gait's phase through the zero-stick braking
                # frames. _rests clears the reflection after those feet land.
                mirrored = (side > max(threshold, 1.25*max(abs(forward), abs(turn)))
                            if command.any() else self.raised_mirror)
                if mirrored != self.raised_mirror and not starting_walk:
                    self.phase = (self.phase + math.pi) % (2 * math.pi)
                self.raised_mirror = mirrored
                if mirrored:
                    self.raised_mirror_used = True
                    reflection = raised_step
            if not self.open_loop:
                obs = self._observe(p, st.q, st.qd, gyro, grav, command, center)
                raw_a = p.act(reflection.observe(obs) if reflection else obs)
                if raw_a.shape != self.action.shape or not np.isfinite(raw_a).all():
                    return self._freeze("invalid policy output")
                if reflection:
                    raw_a = reflection.reflect(raw_a)
                raw_a = np.clip(raw_a, -p.clip, p.clip)
                gain = (.29 if command.any() else .26) if step and self.step_side else p.filter
                self.action += gain * (raw_a - self.action)
            if p.done(self.ref_t):
                self._finish_policy(grav)
                return self._write(st.target)
            out = p.scale * self.action if not self.open_loop else 0.0
            if self.hand:
                ref = self.hand.advance(self.dt,st.q,ok.all(),command.any())
                if self.hand.phase == "returning":
                    self._finish_policy(grav)
                    return self._write(st.target)
                if getattr(self.hand, "step", None) is None:
                    want = self.hand.target(ref + out)
                else:
                    step = self.hand.step
                    eased = step.ease_cadence
                    eased_side = step.ease_side_stroke
                    step.update_cadence(command,st.q,st.target,ok,self.dt)
                    if step.ease_cadence != eased:
                        self.event("carry cadence easing for knee tracking" if step.ease_cadence else
                                   "carry cadence restored")
                    if step.ease_side_stroke != eased_side:
                        self.event("carry sidestep easing for knee tracking" if step.ease_side_stroke else
                                   "carry sidestep restored")
                    want = self.hand.target(ref + out,command=command,yaw_rate=gyro[2],dt=self.dt)
            elif center is not None:
                want = center + out
                if p.task == "walk-claws-up-pace":
                    want += p.base(self.phase, command * p.command_scale, self.ref_t) - p.home
                elif p.task == TRACK:
                    sweep = p.base(self.phase, command * p.command_scale, self.ref_t) - p.home
                    want += (1.-self.forward_support)*sweep
            else:
                want = p.base(self.phase, command * p.command_scale, self.ref_t) + out
            if step and self.step_side:
                want = step.target(self.phase, self.step_side, command, st.target, want, self.dt)
            want = np.clip(want,p.bounds[:, 0],p.bounds[:, 1])
            if self.walk_resume is not None and p.steered and not self.hand:
                began, source = self.walk_resume
                duration = self.safety.walk_resume_s
                elapsed = now - began + self.dt
                want = settle(source, want, elapsed, duration)
                if elapsed >= duration:
                    self.walk_resume = None
            if p.task == TRACK:
                if self.raised_mirror_used and self.let_go is not None and ok.all():
                    # During the short braking gait, avoid driving a planted
                    # knee further ahead of a lagging, valid encoder.
                    knees = [axes[2] for axes in self.middle_axes + self.rear_axes]
                    previous, measured = st.target[knees], st.q[knees]
                    lead = .075
                    want[knees] = np.clip(want[knees], np.minimum(previous,measured-lead),
                                          np.maximum(previous,measured+lead))
                if getattr(p, "raised_handoff_lead", False):
                    self._raised_handoff_target(want, command, now, ok)
                want = st.target + np.clip(.94*(want-st.target), -4.5*self.dt, 4.5*self.dt)
                if getattr(p, "raised_stride", False):
                    want = self._raised_stride_target(want, ok)
            if step:
                want = self._walk_lead(want, now)
            self.phase = (self.phase + 2 * math.pi * p.clock_hz * self.dt) % (2 * math.pi)
            self.ref_t += self.dt
        self._write(want)

    def _write(self, want):
        """Return true after sending the target to all limb groups."""
        st = self.st
        script = st.mode == "policy" and self.open_loop and getattr(self.policy, "name", None) in RAVE_SECONDS
        if st.mode in ("off", "starting") or self.fault:
            return
        if np.shape(want) != (self.n,) or not np.isfinite(want).all():
            return self._freeze("invalid target")        # the servos keep the last good goal
        if self.frame_t0 is not None and time.monotonic() - self.frame_t0 >= self.dt:
            self.counts["skipped_writes"] += 1
            self.skipped_run += 1
            if st.mode == "policy" and self.skipped_run > self.safety.policy_late:
                return self._freeze(f"{self.skipped_run} target calculations in a row missed their deadline")
            return                                          # the servos keep the last goal; next frame writes
        if not script:
            self.skipped_run = 0
        if st.mode == "policy" and not self._imu_ok():
            self.skipped_run = 0
            return self._pause_imu(time.monotonic())
        step = (min(self.rate, self.recovery.rate) if self.recovery else self.rate) * self.dt
        prev = st.target
        # limits first, then the rate: a joint that starts outside its limits (the arms' yaw lying at 0) is brought
        # in at the rate limit, never in one jump
        tgt = prev + np.clip(np.clip(np.asarray(want), self.lo, self.hi) - prev, -step, step)
        if self.recovery:
            tgt = self.recovery.target(prev, tgt)
        if (st.mode == "policy" and self.hand and self.hand.phase == "carry"
                and self.policy.task == "grasp-block-stride" and self.rate > 4.):
            # Sharp leg reversals in a loaded turn spike the middle hip drive.
            # Smooth only the gait. Arm travel, squeeze and drive stay independent.
            legs = self.hand.legs
            tgt[legs] = prev[legs] + np.clip(tgt[legs] - prev[legs], -4.*self.dt, 4.*self.dt)
            carry_step = self.hand.step
            if carry_step and carry_step.mix and self.hand.unload_pad and st.ok is not None and st.ok.all():
                # On a high-friction floor the left pad can still be planted
                # at the start of its sweep. Limit further lead over the
                # encoder without snapping a lagging axis back or changing grip.
                axes = self.hand.free[:4]
                tgt[axes] = np.clip(tgt[axes], np.minimum(prev[axes], st.q[axes] - .08),
                                    np.maximum(prev[axes], st.q[axes] + .08))
            if carry_step and carry_step.forward_balance and carry_step.mix:
                # The rear-right yaw drive peaks in the forward push and
                # can remain loaded through the first frames of release.
                forward = self.command[0] > .6 and max(abs(self.command[1:])) < .1
                releasing_forward = carry_step.forward_stance_mix > 0. and not self.command.any()
                if forward or releasing_forward:
                    hip = carry_step.rear_right_hip
                    tgt[hip] = prev[hip] + np.clip(tgt[hip] - prev[hip], -3.2*self.dt, 3.2*self.dt)
        gap = self.safety.write_gap_s
        if self.frame_t0 is not None and len(self.groups) > 1:
            # the limbs' writes spread inside the frame, never past write_by_s of it: the gap shrinks when the frame
            # is already late (a slow read), so the stagger never costs a frame. The IMU's turn comes before the last
            # limb and takes about 4 ms: left out of this until 15 Dec, it pushed the last write to 18.4 ms, and the
            # voltage, read in what is left of the frame, went unread for up to 2.5 s in a hold on the robot
            room = self.frame_t0 + self.safety.write_by_s - time.monotonic() - (0.0 if self.imu_turned else self._imu_cost())
            gap = min(gap, max(room, 0.0) / (len(self.groups) - 1))
        deadline = None if self.frame_t0 is None else self.frame_t0 + 2 * self.dt
        try:
            self.s.write_targets(tgt, self.groups, gap, deadline=deadline, before_last=self._imu_turn)
        except TimeoutError as e:                           # some limbs written: the rest next frame, from here
            self.counts["write_deadline"] += 1
            self.event(f"write: {e}")
            if script:
                self.skipped_run += 1
                if self.skipped_run > self.safety.policy_late:
                    self._freeze(f"{self.skipped_run} choreography targets missed their write deadline")
            return
        finally:
            self.t_written = time.monotonic()
        st.target = tgt
        self.skipped_run = 0
        return True

    def _imu_cost(self):
        """What a look at the IMU takes: the median of its last ones, renewed once a second, 6 ms at most."""
        if self.st.frames >= self.imu_cost_at:
            took = list(getattr(self.imu, "poll_ms", ()))[-50:]
            self.imu_cost = min(float(np.median(took)) / 1000, 0.006) if took else 0.0
            self.imu_cost_at = self.st.frames + 50
        return self.imu_cost

    def _imu_turn(self):
        """Once a frame, with the servo bus quiet: in the gap before the last limb's write (its value is then about
        12 ms old when the next frame's policy reads it), or after the position read when nothing is written."""
        if not self.imu_turned:
            self.imu_turned = True
            getattr(self.imu, "turn", lambda: None)()

    def _loop(self):
        nxt = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                with self.lock:
                    self.frame_t0 = now
                    self.frame_running, self.imu_turned = True, False
                    self.t_read = self.t_written = self.t_effort = None
                    self._check_timing(now)
                    self._step(now)
                    self._imu_turn()
                    self._read_effort(now)
                    self._note_imu_resets()
                    self._estimate()
                    self.t_effort = time.monotonic()
                    self.st.frame_ms = (time.monotonic() - now) * 1000
                    self.st.frames += 1
                    self._record(now)
            except Exception as e:
                reason = f"loop error: {type(e).__name__}: {e}"
                self.st.ok = np.zeros(self.n, bool)
                self.counts["loop_errors"] += 1
                self.loop_errors.append(now)
                while now - self.loop_errors[0] > 1.0:
                    self.loop_errors.popleft()
                # 2026-12-15: one error holds (a running move stops where it is); five inside a second release
                if self.st.mode != "off" and len(self.loop_errors) >= 5:
                    self.stop(reason)
                else:
                    self.event(reason)
                    if self.st.mode in ("policy", "plan", "blend"):
                        self._freeze(reason)
            finally:
                self.frame_running = False
            nxt += self.dt
            late = time.monotonic() - nxt
            if late > 0:
                self.st.overruns += 1
                self.late_frames += 1
                nxt = time.monotonic()
            else:
                self.late_frames = 0
                time.sleep(-late)

    def _read_effort(self, now):
        """After the frame's writes, in its spare time only: one limb's load, current, speed, voltage, temperature and
        status (registers 56-70, one SYNC READ), the next limb next frame, so each servo about every 6 frames (8 Hz).
        Skipped when the frame is past effort_by_s, so it never delays the policy's read or writes. Kept in
        self.effort for this frame's log row (NaN for servos not read this frame) and in the page's health table."""
        self.effort = {k: np.full(self.n, np.nan) for k in EXTRA}
        if not self.s.sync_read_ok or self.st.mode == "starting" or self.groups is None:
            return
        idx = self.groups[self.effort_k % len(self.groups)]
        # in spare time only, unless this limb's health data is getting old: with torque on the frame's writes run to
        # write_by_s (14 ms) and the frame is past effort_by_s most frames (the robot, 2026-12-14: 82 of 195 skipped,
        # no servo read in the last second and health_max_s stopped it 3 s after torque-on), so a limb whose last
        # read is older than health_due_s is read anyway (one 15-byte SYNC READ, about 1-2 ms, before the frame ends)
        # Keep sampling the duration of a dip within the same frame budget.
        due = ((self.rail.soft_since is not None and time.monotonic() - self.rail.recent[-1][0] > 0.05
                or (time.monotonic() - self.health_times[idx]).max() > self.safety.health_due_s)
               and time.monotonic() - now < self.safety.health_by_s)     # never into the next frame
        if not due and time.monotonic() - now > self.safety.effort_by_s:
            self.effort_skipped += 1
            return
        self.effort_k += 1
        got = self.s.read_effort(idx)
        for i in idx:
            if i in got:
                for k, v in got[i].items():
                    self.effort[k][i] = v
                self._hazard(now, i, got[i], self._health(i, got[i]))
            else:
                self.st.health[self.joints[i]] = self.s.read_error(i)
        if got:
            readings = [d["volt"] for d in got.values()]
            self._watch_rail(now, float(np.median(readings)), limb=self.joints[idx[0]][:2],
                             lowest=min(readings), complete=len(got) == len(idx))

    def _hazard(self, now, i, data, reason):
        """A servo's own fault bit, or its heat: seen on two reads in a row, the robot holds; still there hazard_s after
        the first, it is lowered. (Until 2026-12-15 one reading let go at once, mid-move too.)"""
        if reason is None or self.st.mode in ("off", "starting"):
            self.hazards.pop(i, None)
            return
        t0, n, _ = self.hazards.get(i, (now, 0, ""))
        self.hazards[i] = (t0, n + 1, reason)
        if n + 1 < 2 or self.lowering is not None:
            return
        self._freeze(reason)
        if now - t0 >= self.safety.hazard_s:
            self.lower(reason)

    def _watch_rail(self, now, volts, limb=None, lowest=None, complete=None):
        """Log dips without changing torque, mode or controller ownership."""
        g = self.rail
        dips = g.dips
        limb_notice = g.add(now, volts, limb, lowest, complete)
        dip_started = g.dips > dips
        low = (volts if lowest is None else lowest) < g.threshold
        if low and self.log_dir is not None and self.st.mode not in ("off", "starting"):
            if self.trace_pending_reason is None and (dip_started or limb_notice is not None):
                self.trace_pending_reason = "low_voltage"
            self.rail_trace_until = now + 2.0
        if dip_started:
            self.counts["rail_dips"] += 1
            # The frame's current estimate is computed after reading this limb.
            # Don't label the previous frame's estimate with the new voltage.
            self.event(f"supply {volts:.1f} V in {self.st.mode}")
            if limb_notice is None and self.power_log is not None:
                self.power_log.kick.set()                   # on the card now, in case the Pi goes down with it
        if limb_notice is not None and self.power_log is not None:
            self.power_log.mark("limb_voltage_low", **limb_notice)

    def _estimate(self):
        """The servos' supply current this frame, from the servo model: for the log (power.py; an estimate)."""
        st = self.st
        if st.mode in ("off", "starting") or st.q is None or st.target is None or st.qd is None:
            self.amps = math.nan
            return
        limit = self.safety.torque_limit / 1000
        self.amps = float(servo_current(st.target - st.q, st.qd, self.rail.v or 7.4, limit).sum()) + IDLE_A

    def _record(self, now):
        st = self.st
        if st.q is None:
            return
        if self.power_log is not None:
            hand = self.hand
            phase = None
            if hand:
                phase = hand.phase if st.mode == "policy" else "preparing"
            elif self.held_hand:
                phase = "held" if self.held_open_owner is None else "opening"
            if phase != self.logged_handover_phase:
                # Put the stage boundary on the same monotonic clock as the
                # joint trace, even if the buffered motion frames never reach disk.
                self.power_log.mark("handover_phase", phase=phase, prior_phase=self.logged_handover_phase,
                                    mode=st.mode, sampled_at_s=round(now,3))
                self.logged_handover_phase = phase
        ef = getattr(self, "effort", None) or {k: np.full(self.n, np.nan) for k in EXTRA}
        self.log.append(np.concatenate([[now, LOG_MODES.index(st.mode), st.frame_ms], st.q,
                                        st.target if st.target is not None else st.q,
                                        st.gyro, st.gravity, self.command]
                                       + [ef[k] for k in EXTRA] + [[self.safety.torque_limit, *self.imu_ages,
                                            len(self.s.last_retried), int(np.count_nonzero(~st.ok)),
                                            getattr(self.policy, "middle_inset_mm", 0)]]
                                       + [self._marks(now)]))
        reason = self.trace_pending_reason
        if reason is None and now <= self.rail_trace_until:
            reason = "low_voltage"
        incident_due = reason is not None and now - self.logged_through >= 1.0
        if (incident_due or len(self.log) >= 3000) and (self._log_writer is None or not self._log_writer.is_alive()):
            self.flush_log(background=True, reason=reason if incident_due else "periodic")

    MARKS = ["read_ms", "write_ms", "effort_ms", "bus_errors", "imu_bad_reads", "ridden_misses", "fault", "imu_stale",
             "missing_mask", "rail_v", "amps_est", "torque_cap"]

    def _marks(self, now):
        """2026-12-15 diagnostics, per frame: when the read, the last write and the effort read ended (ms into the
        frame, NaN when the step did not reach them), the running totals of bus errors, bad IMU reads and ridden
        misses, and whether a fault holds or a plan waits for the IMU."""
        ms = lambda t: np.nan if t is None else (t - now) * 1000      # noqa: E731
        return [ms(self.t_read), ms(self.t_written), ms(self.t_effort), sum(self.s.errors.values()),
                getattr(self.imu, "bad_reads", 0), self.ridden, float(bool(self.fault)),
                float(self.imu_stale_since is not None),
                # which joints missed this frame, bit i for joint i (in the group read's order): a dropout that takes
                # one side (14 Dec: RF, RM J2, RR together) points at the first one in the read order
                float(sum(1 << int(i) for i in np.flatnonzero(~self.st.ok))) if self.st.ok is not None else 0.0,
                # the supply: the last rail reading (held between reads), the estimated current, the guard's torque cap
                np.nan if self.rail.v is None else self.rail.v, self.amps, float(self.safety.max_torque_limit)]

    def flush_log(self, background=False, reason="requested"):
        if not self.log or self.log_dir is None:
            self.log = []
            return
        rows, self.log = self.log, []
        self.logged_through = float(rows[-1][0])
        reason = self.trace_pending_reason or reason
        self.trace_pending_reason = None
        before = time.monotonic_ns()
        wall = time.time_ns()
        after = time.monotonic_ns()
        seconds, fraction = divmod(wall, 10**9)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(seconds))
        path = self.log_dir / f"run_{stamp}_{fraction:09d}.npz"
        clock = {"unix_ns": wall, "monotonic_ns": (before + after) // 2, "span_ns": after - before,
                 "pid": os.getpid(), "boot_id": self.power_log.boot if self.power_log is not None else None,
                 "reason": reason}

        def save():
            incident = reason in ("low_voltage", "feedback_loss")
            attempts = 2 if incident else 1
            for attempt in range(attempts):
                try:
                    self._save_log(path, rows, clock)
                except Exception as error:
                    if isinstance(error, OSError) and attempt + 1 < attempts:
                        if background:
                            time.sleep(.05)
                        continue
                    self.event(f"log save failed: {error}")
                    if incident and self.power_log is not None:
                        self.power_log.mark("motion_trace_write_failed", reason=reason, trace=path.name,
                                            last_frame_s=float(rows[-1][0]),
                                            error=type(error).__name__)
                break

        if background:  # compression must not cause a missed control deadline
            self._log_writer = threading.Thread(target=save, name="log")
            self._log_writer.start()
        else:
            save()

    def _save_log(self, path, rows, clock):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                self._write_log(stream, rows, clock)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
            sync_directory(path.parent)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _write_log(self, stream, rows, clock):
        np.savez_compressed(stream, frames=np.asarray(rows), joints=np.asarray(self.joints),
                            clock=np.asarray(json.dumps(clock)),
                            modes=np.asarray(LOG_MODES),
                            columns=np.asarray(["t", "mode", "frame_ms"] + [f"q_{j}" for j in self.joints]
                                               + [f"target_{j}" for j in self.joints]
                                               + ["gyro_x", "gyro_y", "gyro_z", "grav_x", "grav_y", "grav_z",
                                                  "cmd_fwd", "cmd_side", "cmd_turn"]
                                               + [f"{k}_{j}" for k in EXTRA for j in self.joints]
                                               + ["torque_limit", "age_gyro_s", "age_gravity_s", "retries",
                                                  "invalid_positions", "middle_inset_mm"] + self.MARKS),
                            events=np.asarray(self.st.events), stalls=np.asarray([json.dumps(x) for x in self.stalls]),
                            imu_errors=np.asarray([json.dumps(x) for x in list(getattr(self.imu, "recent_errors", ()))]),
                            imu_transfers=np.asarray([json.dumps(x) for x in list(getattr(self.imu, "failure_traces", ()))]),
                            imu_resets=np.asarray([json.dumps(x) for x in list(getattr(self.imu, "resets", ()))]),
                            counts=np.asarray(json.dumps({**self.counts, "imu_reads": dict(getattr(self.imu, "read_stats", {})), "bus_errors": dict(self.s.errors), "packet_voltage_by_id": dict(self.s.voltage_flags),
                                                          "packet_faults_by_id": self.s.packet_fault_counts(),
                                                          "misses_by_id": {int(k): v for k, v in self.s.misses.items()},
                                                          "imu_error_types": dict(getattr(self.imu, "error_types", {}))})))

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        st = self.st
        gyro_s, gravity_s = self.imu.ages()
        # Legacy max_temp/min_volt below are limits. Keep actual samples together and count only fresh replies.
        now = time.monotonic()
        measured = [st.health[j] for i,j in enumerate(self.joints)
                    if "temp" in st.health.get(j,{}) and "volt" in st.health[j]
                    and now-self.health_times[i] <= self.safety.health_max_s]
        temps = [item["temp"] for item in measured]
        volts = [item["volt"] for item in measured]
        f = lambda a: None if a is None else [round(float(x), 4) for x in a]   # noqa: E731
        # A phone snapshot can fall between the age threshold and the next control tick.
        pausable = self.recovery is None and (st.mode in ("plan", "blend") or
                                             (st.mode == "policy" and self.policy is not None and self.turn is None))
        waiting = (self.imu_stale_since is not None or getattr(self.imu, "restarting", False)
                   or max(gyro_s, gravity_s) > self.safety.imu_max_s)
        return {"mode": st.mode, "note": st.note, "q": f(st.q), "target": f(st.target), "qd": f(st.qd),
                "shutdown_pending": self.shutdown_pending,
                "roll_percent": (self.safety.roll_limit or self.safety.policy_limit)//10,
                "backflip_percent": (self.safety.backflip_limit or self.safety.policy_limit)//10,
                "gait_trial_percent": (self.safety.gait_trial_limit or self.safety.policy_limit)//10,
                "rave_percent": RAVE_LIMIT//10 if self.safety.motion_limit >= RAVE_LIMIT else None,
                "stair_probe": self.stair_targets is not None,
                "stair_film": self.stair_factory is not None, "race_throw": True,
                "stair_stage": self.stairs.stage if self.stairs else ("ready" if self.stair_factory else None),
                "back_ready": self._back_ready(),
                "timed_return": True, "neutral_pose": identify(self.neutrals, st.q) if st.gravity[2] < -.95 else None,
                "film_gyro": list(self.film_gyro),
                "gyro": f(st.gyro), "gravity": f(st.gravity), "frame_ms": round(st.frame_ms, 1),
                "rave_clock_s": (round(max(0., self.ref_t - self.dt), 4)
                                 if st.mode == "policy" and getattr(self.policy, "name", None) == "rave-full" else 0.),
                "overruns": st.overruns, "frames": st.frames, "joints": self.joints,
                "missing": [] if st.ok is None else [self.joints[i] for i in np.nonzero(~st.ok)[0]],
                "health": st.health.copy(), "events": st.events, "imu_age_s": round(min(max(gyro_s, gravity_s), 99), 3),
                "ids": self.s.ids.tolist(), "max_temp": self.safety.max_temp, "min_volt": self.safety.min_volt,
                "limits": {"temperature_cutoff_c": self.safety.max_temp, "voltage_notice_v": self.safety.min_volt,
                           "motion_percent": self.safety.motion_limit/10, "bench_percent": self.safety.bench_limit/10,
                           "policy_percent": self.safety.policy_limit/10},
                "measured": {"servo_count": len(measured), "min_temp_c": min(temps, default=None),
                             "max_temp_c": max(temps, default=None), "min_servo_v": min(volts, default=None),
                             "max_servo_v": max(volts, default=None),
                             "voltage_flag_count": sum(bool(item.get("status",0) & 1) for item in measured)},
                "gyro_age_s": round(min(gyro_s, 99), 3), "gravity_age_s": round(min(gravity_s, 99), 3),
                "fault": self.fault, "torque_unknown": self.torque_unknown,
                "bus_errors": dict(self.s.errors), "packet_voltage_by_id": dict(self.s.voltage_flags), "retries_by_id": dict(self.s.retries),
                "packet_faults_by_id": self.s.packet_fault_counts(),
                "misses_by_id": dict(self.s.misses), "last_retried": self.s.last_retried.copy(),
                "middle_inset_mm": getattr(self.policy, "middle_inset_mm", 0),
                "imu_error": self.imu.error, "imu_verified": self.imu_verified,
                "imu_paused": pausable and not self.fault and waiting,
                "position_retry": (pausable and not self.fault and self.feedback_lost is None
                                   and st.q is not None and 0 < self.miss_run <= self.safety.ride_misses),
                "imu_bad_reads": getattr(self.imu, "bad_reads", 0), "imu_last_error": getattr(self.imu, "last_error", None),
                "imu_hz": round(getattr(self.imu, "rate_hz", lambda: 0.0)(), 1),
                "imu_note": getattr(self.imu, "report_note", ""),
                "imu_chip_resets": getattr(self.imu, "chip_resets", 0), "imu_resets": list(getattr(self.imu, "resets", ()))[-8:],
                "imu_poll_ms": [round(float(x), 2) for x in np.percentile(list(getattr(self.imu, "poll_ms", [])) or [0], [50, 95, 100])],
                "late_reads": getattr(self.s, "late_reads", 0),
                "power": {"voltage_action":"log_only", "rail_v": self.rail.v, "rail_min_v": None if math.isinf(self.rail.v_min) else self.rail.v_min,
                          "rail_age_s": round(now - self.rail.recent[-1][0],3) if self.rail.recent else None,
                          "limb_voltage": self.rail.limb_snapshot(now),
                          "amps_est": None if not math.isfinite(self.amps) else round(self.amps, 1),
                          "torque_cap": self.safety.max_torque_limit, "dips": self.counts["rail_dips"], "cuts": self.counts["rail_cuts"],
                          "low_s": round(self.rail.low_for(time.monotonic()), 1), "left_on": self.left_on,
                          "lowering": self.lowering is not None,
                          **({} if self.power_log is None else dict(self.power_log.pi,boot_id=self.power_log.boot))},
                "effort_skipped": self.effort_skipped, "ridden_misses": self.ridden, "counts": dict(self.counts),
                "stalls": [{k: v for k, v in x.items() if k != "stacks"} for x in list(self.stalls)[-5:]],
                "imu_error_types": dict(getattr(self.imu, "error_types", {})), "imu_opens": getattr(self.imu, "opens", 0), "imu_gaps": list(getattr(self.imu, "gaps", []))[-5:],
                "frame_marks_ms": None if self.frame_t0 is None else [None if not np.isfinite(x) else round(float(x), 1)
                                                                       for x in self._marks(self.frame_t0)[:3]],
                "sync_read": self.s.sync_read_ok, "torque_limit": self.safety.torque_limit, "rate": self.rate,
                "policy": None if self.policy is None else self.policy.name + (" (script only)" if self.open_loop else ""),
                "handover": ({"phase": self.hand.phase if st.mode == "policy" else "preparing",
                              "actions": self.hand.actions if st.mode == "policy" else [],
                              "grip_nearly_closed": self.hand.grip_nearly_closed,
                              "offset": f(self.hand.offset)} if self.hand else
                             {"phase": "held" if self.held_open_owner is None else "opening",
                              "actions": ["release_held"] if self.held_open_owner is None and self._held_claw_ready() else [],
                              "grip_nearly_closed": False, "offset": [0., 0., 0., 0.],
                              "in_hold": True} if self.held_hand else None),
                "command": f(self.command), "resting": bool(st.mode == "policy" and self.policy is not None and self.policy.steered and self.resting and not self.hand),
                "moves": [] if self.policy is None else self.policy.moves,
                "move": None if self.policy is None or not self.policy.moves else self.policy.style.move,
                "command_si": None if self.policy is None else f(self.command * self.policy.command_scale),
                "model_hash": self.model_hash}
