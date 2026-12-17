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
  - tilt guard: in a policy, the base tipped past max_tilt_deg: hold;
  - a bad feedback frame cancels motion, a sustained loss releases torque;
  - gyro and gravity must both be fresh before arming and throughout motion."""
from __future__ import annotations

from collections import deque
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import sys as _sys
_here = Path(__file__).resolve().parent
if not (_here / "crouch_planner.py").exists():          # in the repository: the planner lives in analysis/
    _sys.path.insert(0, str(_here.parent / "analysis"))
from bridge import needs_bridge, staged  # noqa: E402
from hardware import EXTRA, Imu, Servos, Velocity, health_of  # noqa: E402
from style import RUNTIME_INSETS, inset_home  # noqa: E402

def zero_start(kin, q) -> bool:
    """Lying with the limbs out flat (every joint near zero, as zero_planner checks), not in the crouch."""
    try:
        from zero_planner import near_zero
    except ImportError:         # not deployed: only the crouch's get-up
        return False
    return not near_zero(kin, np.asarray(q, float))


# the mode column of a log: an index into this (saved with each log as `modes`)
LOG_MODES = ["off", "starting", "hold", "blend", "policy", "plan"]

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
    motion_limit: int = 1000         # set as a policy, the get-up or the sit-down starts: full torque, as trained (the
                                     # user, 2026-12-10: "NOT 30% for any policy or get up"; 100 % chosen); any hold or
                                     # stop brings it back to bench_limit
    max_torque_limit: int = 1000
    max_rate: float = 10.0           # rad/s per joint target: above the vetted walk's 9.4 peak (walk-stride3 turning,
                                     # target_rates.py, 2026-12-10); the HD-1910 does about 9.6 rad/s unloaded at 6 V
    stagger_s: float = 0.03          # between servos switching on
    write_gap_s: float = 0.002       # between the limbs' writes inside a frame (shrunk to finish by write_by_s)
    write_by_s: float = 0.014        # the last limb written by this time into the 20 ms frame
    link_stop_s: float = 0.5
    link_hold_s: float = 1.5
    max_tilt_deg: float = 60.0
    plan_tilt_deg: float = 35.0      # the get-up, the sit-down and a posture bridge hold past this tilt
    effort_by_s: float = 0.016       # the load/current read (one limb) only if the frame is not past this
    bridge_each_s: float = 3.0       # a posture bridge: each group of joints moves over this long (bridge.py)
    imu_max_s: float = 0.1           # what a policy, a plan or a blend needs; a hold needs no IMU (2026-12-15:
                                     # the 14 Dec relaxation to 0.5 undone, an outage now holds, never drops)
    imu_pause_s: float = 1.0         # a plan or blend waits this long for a stale IMU before it holds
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
    min_volt: float = 6.6
    max_temp: int = 55
    lag_rad: float = 0.8
    lag_s: float = 1.0
    arm_slip_rad: float = 0.15
    max_overruns: int = 10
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
        if bad or m.get("stages"):
            raise ValueError(f"{run_dir.name}: needs {bad or 'stages'}, which the runtime does not provide yet")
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
        self.reference_s = float(m.get("reference_duration_s") or 0.0)
        self.limits = np.asarray(m["limits"], float)
        self.hz = int(m.get("control_hz", 50))
        # a rhythm reference (style.py): the dance's and swing's moves, or a walk's style; targets go round it
        self.style = None
        if m.get("style"):
            from style import Style
            self.style = Style(m["style"], joints, self.home, float(m.get("home_height_m", 0.09)))
        self.moves = self.style.names if self.style else []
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
        self.model_hash = robot.get("model_hash")
        self.dt = 1.0 / robot.get("control_hz", 50)
        self.imu_verified = imu_verified
        self.groups = list(servos.limbs.values())
        self.st = State()
        self.vel = Velocity(self.n)
        self.lock = threading.RLock()
        self.policy: Policy | None = None
        self.command = np.zeros(3)
        self.action = np.zeros(self.n)
        self.phase = self.ref_t = 0.0
        self.open_loop = False                # a scripted motion played alone, the network not asked
        self.blend = None                     # (f(t) -> targets, pose, seconds, t0, then, staged)
        self.plan = None                      # (plan(t) -> targets, seconds, t0, name)
        self.kin = None
        self.goal = None                      # what hold holds: the targets move there at the rate limit
        self.last_msg = time.monotonic()
        self._arming = False
        self._generation = 0
        self.fault = ""
        self.torque_unknown = []
        self.feedback_lost = None
        self.bad_frames = deque()
        self.miss_run, self.ridden = 0, 0
        # 2026-12-15: glitches hold the robot and clear by themselves; counters for the page and the log
        self.healthy_since = None             # a fault clears after fault_clear_s of healthy frames in hold
        self.imu_turned = False               # the IMU had its turn on the quiet bus this frame
        self.imu_stale_since = None           # a plan or blend paused for a stale IMU since
        self.loop_errors = deque()
        self.counts = {k: 0 for k in ('imu_pauses', 'late_frames', 'skipped_writes', 'write_deadline',
                                      'loop_errors', 'faults_cleared', 'stalls_recorded', 'gc_slow')}
        self.notes_once = set()                # events said once per episode (stale health)
        self.t_read = self.t_written = self.t_effort = None
        self.frame_running = False
        self.stalls = deque(maxlen=20)        # the watchdog's records: when, how long, every thread's stack
        self.lag_since = np.full(self.n, np.inf)
        self.health_times = np.zeros(self.n)
        self.imu_ages = (math.inf, math.inf)
        self.last_tick = None
        self.late_frames = 0
        self.effort_k, self.effort_skipped, self.effort = 0, 0, None
        self.rate = self.safety.max_rate
        self.frame_t0 = None
        self.log_dir = log_dir
        self.log: list[np.ndarray] = []
        self._log_writer = None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="control")

    # ---- requests (from the server; each returns a short message)
    def event(self, text):
        self.st.events = (self.st.events + [f"{time.strftime('%H:%M:%S')} {text}"])[-30:]

    def heartbeat(self):
        self.last_msg = time.monotonic()

    def _imu_ok(self):
        return not self.imu.error and 0 <= self.imu.age() <= self.safety.imu_max_s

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
        joint = self.joints[i]
        self.st.health[joint] = health_of(data)
        self.health_times[i] = time.monotonic()
        if data["status"]:
            return f"{joint} fault 0x{data['status']:02x}"
        if data["volt"] < self.safety.min_volt:
            return f"{joint} low supply {data['volt']:.1f} V"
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
                    raise RuntimeError(f"missing health data for {self.joints[i]}")
                reason = self._health(i, data[i])
                if reason:
                    raise RuntimeError(reason)
        return self._arm_positions()

    def torque_on(self, cancel=None):
        with self.lock:
            if cancel is not None and cancel.is_set():
                return "cancelled"
            if self.st.mode != "off" or self._arming:
                return "already on or starting"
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
            self._generation += 1
            self.st.mode, self.st.note, self.policy, self.blend, self.plan = "off", why, None, None, None
            self.fault = ""
            self.st.target = self.goal = None
            self.command[:] = 0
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
            self.flush_log()
            return result

    def hold(self, why="hold"):
        with self.lock:
            if self.st.mode == "off":
                return "off"
            if self.st.mode == "starting":
                return self.stop("hold during startup")
            self._generation += 1
            if not self.fault and self.st.q is not None and self.st.mode in ("policy", "blend", "plan"):
                self.st.target = np.clip(self.st.q, self.lo, self.hi)
            self.goal = np.array(self.st.target)
            self.command[:] = 0
            self.st.mode, self.st.note, self.policy, self.blend, self.plan = "hold", self.fault or why, None, None, None
            if self.safety.torque_limit > self.safety.bench_limit:
                self.set_torque_limit(self.safety.bench_limit)
            self.event(f"hold: {self.st.note}")
            return "holding"

    def _freeze(self, why):
        if not self.fault:
            self.fault = f"{why}. Stop and re-arm"
            self.hold(self.fault)

    def _motion_block(self):
        if self.st.mode in ("off", "starting"):
            return "torque is off"
        if self.fault:
            return self.fault
        if not self._imu_ok():
            return "needs a fresh IMU"
        return None

    def pose(self, name: str, seconds: float = 2.0, then: str = "hold"):
        """Blend every joint to a pose: 'home' (standing), 'zero' (every joint 0 within its limits) or a policy's
        home ('policy:<run>')."""
        with self.lock:
            if reason := self._motion_block():
                return reason
            if not math.isfinite(seconds):
                return "invalid blend duration"
            if name == "home":
                pose = self.home
            elif name == "zero":
                pose = np.zeros(self.n)
            elif name.startswith("policy:") and self.policy is not None:
                pose = self.policy.base(0.0, np.zeros(3), 0.0)  # its reference where it starts (home for a walk)
            else:
                return f"no pose {name!r}"
            start = np.array(self.st.target if self.st.target is not None else self.st.q)
            pose = np.clip(pose, self.lo, self.hi)
            # between postures (the swing's claws up, standing's down): the staged bridge (bridge.py), one group of
            # joints at a time, at full torque (its middle knees peak at 78 % of stall in simulation) and guarded
            # like the get-up; a plain blend of every joint at once tipped the robot 68 deg in simulation, even
            # over 5 s (bridge_check.py, 2026-12-10)
            bridged = name != "zero" and needs_bridge(start, pose)
            if bridged:
                f, T, how = staged(self.joints, start, pose, self.home, each_s=self.safety.bridge_each_s)
            else:
                T = max(float(seconds), 0.3)
                f, how = (lambda t, a=start, b=pose, T=T: a + (b - a) * smoothstep(t / T)), "blend"
            self.blend = (f, pose, T, time.monotonic(), then, bridged)
            self.policy, self.st.mode, self.st.note = (self.policy if then == "policy" else None), "blend", name
            self._generation += 1
            if bridged:
                self.set_torque_limit(self.safety.motion_limit)
                if self.st.mode == "off":
                    return self.st.note
        self.event(f"{how} to {name} over {T:.1f} s" + (", one group at a time, full torque" if bridged else ""))
        return f"to {name}"

    # The get-up and sit-down: the crouch planner (analysis/crouch_planner.py and .npz, numpy only, from
    # analysis/tuck_getup.py --export; copied here by deploy.sh). The user rejected the blend from the zero pose
    # (2026-12-10: the feet drag 12-19 cm under load) and aligning to zero on the floor (links rub). Open-loop: it
    # assumes the body lies belly down on a flat, hard floor, 52.5 mm up; it refuses starts it can't handle (a thigh
    # under 0.9 rad up, a toe or pad that can't be pressed down) and does not see the rest, so this checks the IMU.
    # Never run on servos yet: on hardware only after the user's go, at a torque limit they choose (it peaks at
    # 41-47 % of stall, worst servo RMS 65-119 % of rating over its 10 s).
    # From lying with the limbs out flat (2026-12-11, analysis/zero_planner.py, the training session's, for the user):
    # a staged get-up, not the rejected blend: rear legs in and planted, tail up, middle legs forward in the air and
    # planted, all four push up, arms to the stand, each leg steps in; 9.3 s, open loop, the base assumed 50.7 mm up.
    # Simulated 24 of 24 standing from scattered limp starts, but rougher than the crouch's (feet slide up to 41 mm,
    # peaks 0.99 of the 7.4 V stall, up to 115 deg/s of roll/pitch): not run on hardware yet. "getup" chooses it when
    # every joint is near zero (zero_planner.near_zero), else the crouch's; each refuses the other's start.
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

    def plan_move(self, which: str):  # noqa: C901
        """'getup' (from lying in the crouch on the floor to standing) or 'sitdown' (standing to the crouch)."""
        from crouch_planner import plan_getup, plan_sitdown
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
                from zero_planner import plan_zero_getup
                plan, T = plan_zero_getup(kin, q)
                which = "getup from flat"
            else:
                plan, T = plan_getup(kin, q) if which == "getup" else plan_sitdown(kin)
        except Exception as e:      # RuntimeError: a start the planner can't handle
            return f"no plan: {e}"
        if which == "sitdown" and np.abs(plan(0.0) - q).max() > 0.15:
            return "sit down starts from standing: go to stand first"
        with self.lock:
            if self._motion_block() or generation != self._generation or self.st.mode != "hold":
                return "no plan: controller changed during planning"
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

    def start_policy(self, run_dir: str, seconds: float = 2.0, override_imu=False, open_loop=False):
        with self.lock:
            if reason := self._motion_block():
                return reason
            generation = self._generation
        if not (self.imu_verified or override_imu):
            return "the IMU's mounting is not verified (cli.py imu-calibrate): no policy"
        try:
            p = Policy(run_dir, self.joints)
            if mm := self.insets_mm.get(p.task):
                p.home = inset_home(self._kin(), p.meta, self.robot, mm)
                p.style.home = p.home
                p.middle_inset_mm = mm
        except Exception as e:
            return f"policy not loaded: {e}"
        if open_loop and p.ref is None and p.style is None:
            return "open-loop needs a scripted motion or a rhythm (this policy has neither)"
        if p.hz != round(1 / self.dt):
            return f"the policy runs at {p.hz} Hz, the loop at {round(1 / self.dt)}"
        with self.lock:
            if self._motion_block() or generation != self._generation:
                return "controller changed while loading the policy"
            if not math.isfinite(seconds):
                return "invalid blend duration"
            if p.model_hash != self.model_hash:
                self.event(f"note: {p.name} was trained on model {p.model_hash}, the robot is {self.model_hash}")
            self.policy, self.open_loop = p, bool(open_loop)
            return self.pose(f"policy:{p.name}", seconds, then="policy")

    def set_command(self, fwd, side, turn):
        """The walking command as the policy sees it: each a share of the task's top command (robogym's
        command / command_scale), clipped to +-1, the range trained. 1 forward is the top forward speed (m/s in
        snapshot()); backward was trained to a smaller share (walk-stride3: 0.6), which the page's limit sets."""
        cmd = np.array([fwd, side, turn], float)
        if cmd.shape != (3,) or not np.isfinite(cmd).all():
            self.command[:] = 0
            return
        self.command = np.clip(cmd, -1.0, 1.0)
        self.heartbeat()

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

    def set_torque_limit(self, v):
        v = int(min(max(v, 50), self.safety.max_torque_limit))
        with self.lock:
            if self.st.mode == "starting" or (self.fault and v > self.safety.bench_limit):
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
        self.thread.start()
        threading.Thread(target=self._watchdog, daemon=True, name="watchdog").start()
        import gc
        gc.callbacks.append(self._gc_timer)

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
        self._stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1)
        if self.st.mode != "off":
            self.stop("controller closed")
        self.imu.close()
        self.flush_log()
        if self._log_writer is not None:
            self._log_writer.join()

    def _observe(self, p: Policy, q, qd, gyro, grav):
        parts = {"gyro": gyro, "gravity": grav, "joint_pos_minus_home": q - p.home, "joint_vel": qd,
                 "last_action": self.action, "command_fwd_side_turn_normalised": self.command,
                 "gait_clock_sin_cos": np.array([math.sin(self.phase), math.cos(self.phase)]),
                 "goal_index": np.zeros(1),
                 "reference_progress": np.array([min(self.ref_t / max(p.reference_s, 1e-9), 1.0)]),
                 "move_index": np.array([float(p.style.move if p.style else 0)])}
        return np.concatenate([parts[b] for b in p.blocks]).astype(np.float32)

    def _feedback_fault(self, now, reason):
        if self.feedback_lost is None:
            self.feedback_lost = now
        self.bad_frames.append(now)
        while self.bad_frames and now - self.bad_frames[0] > 1.0:
            self.bad_frames.popleft()
        # 2026-12-15 (the user: a working, stable robot first): a glitch holds; torque goes off only when the servos
        # have not been heard for feedback_stop_s (torque off drops a standing robot; the servos hold their goals)
        if now - self.feedback_lost >= self.safety.feedback_stop_s:
            self.stop(f"persistent feedback loss: {reason}")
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
            if self.st.mode == "policy":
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

    def _valid_sample(self, gyro, gravity, ages):
        return (not self.imu.error and all(0 <= age <= self.safety.imu_max_s for age in ages)
                and np.isfinite(gyro).all() and np.isfinite(gravity).all() and 0.9 < np.linalg.norm(gravity) < 1.1)

    def _step(self, now):
        st, sf = self.st, self.safety
        if st.mode == "starting":  # the arming thread owns the bus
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
        if not active or st.target is None:
            return
        if not ok.all():
            # the robot, 2026-12-14: about 3 whole-bus misses a minute and single ones (RF_J2-J4); one froze a move
            self.miss_run += 1
            if self.miss_run > sf.ride_misses or st.q is None:
                missing = [self.joints[i] for i in np.flatnonzero(~ok)]
                detail = ", ".join(missing) if len(missing) <= 3 else f"{len(missing)} of {self.n} joints"
                return self._feedback_fault(now, f"invalid servo feedback: {detail}")
            self.ridden += 1
        else:
            self.miss_run = 0
        if ok.all():
            self.feedback_lost = None
        if not valid_imu and st.mode == "policy":
            return self._freeze("stale or invalid IMU")
        if not valid_imu and st.mode in ("plan", "blend") and not self.fault:
            if self.imu_stale_since is None:
                self.imu_stale_since = now
                self.counts["imu_pauses"] += 1
                self.event(f"{st.mode} paused: stale IMU ({self.imu.error or 'no report'})")
            if now - self.imu_stale_since > sf.imu_pause_s:
                return self._freeze(f"stale IMU for {sf.imu_pause_s:.1f} s during the {st.mode}")
            self._shift_clock(self.dt, now)               # the motion waits where it is
            return self._write(st.target)
        if valid_imu and self.imu_stale_since is not None:
            self.event(f"IMU back after {now - self.imu_stale_since:.2f} s")
            self.imu_stale_since = None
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
                return self.stop(f"sustained joint lag: {self.joints[self.lag_since.argmin()]}")
        if self.fault:
            if st.mode == "hold" and ok.all() and self.miss_run == 0:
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
        if (st.mode == "policy" or (self.frame_t0 is not None and st.mode in ("plan", "blend"))) and quiet > sf.link_hold_s:
            self.hold(f"no word from the client for {quiet:.1f} s")
        elif quiet > sf.link_stop_s:
            self.command = np.zeros(3)

        want = st.target if self.goal is None else self.goal
        if st.mode == "blend" and self.blend is not None:
            f, pose, T, t0, then, bridged = self.blend
            if bridged and -grav[2] < math.cos(math.radians(sf.plan_tilt_deg)):
                self.hold(f"tipped past {sf.plan_tilt_deg:.0f} deg between postures")
                return self._write(st.target)
            u = (now - t0) / T
            want = f(min(now - t0, T))
            if u >= 1.0:
                self.blend = None
                if then == "policy" and self.policy is not None:
                    st.mode, st.note = "policy", self.policy.name
                    self.set_torque_limit(self.safety.motion_limit)
                    if st.mode == "off":
                        return
                    self.action[:] = 0.0
                    self.phase = self.ref_t = 0.0
                    self.event(f"policy {self.policy.name} ({self.policy.task}) running")
                else:
                    self.goal = pose
                    st.mode, st.note = "hold", "arrived"
                    if bridged:
                        self.set_torque_limit(self.safety.bench_limit)
        elif st.mode == "plan" and self.plan is not None:
            if -grav[2] < math.cos(math.radians(sf.plan_tilt_deg)):
                self.hold(f"tipped past {sf.plan_tilt_deg:.0f} deg during the {self.plan[3]}")
                return self._write(st.target)
            plan, T, t0, name = self.plan
            u = now - t0
            want = np.asarray(plan(min(u, T)), float)
            if u >= T:
                self.plan, self.goal = None, want
                st.mode, st.note = "hold", f"{name} done"
                self.set_torque_limit(self.safety.bench_limit)
                self.event(f"{name} done")
        elif st.mode == "policy" and self.policy is not None:
            p = self.policy
            if -grav[2] < math.cos(math.radians(sf.max_tilt_deg)):
                self.hold(f"tipped past {sf.max_tilt_deg:.0f} deg")
                return self._write(st.target)
            if not self.open_loop:
                raw_a = p.act(self._observe(p, st.q, st.qd, gyro, grav))
                if raw_a.shape != self.action.shape or not np.isfinite(raw_a).all():
                    return self.stop("invalid policy output")
                raw_a = np.clip(raw_a, -p.clip, p.clip)
                self.action += p.filter * (raw_a - self.action)
            if p.done(self.ref_t):
                self.hold(f"{p.name}: done")
                return self._write(st.target)
            out = p.scale * self.action if not self.open_loop else 0.0
            want = np.clip(p.base(self.phase, self.command * p.command_scale, self.ref_t) + out,
                           p.bounds[:, 0], p.bounds[:, 1])
            self.phase = (self.phase + 2 * math.pi * p.clock_hz * self.dt) % (2 * math.pi)
            self.ref_t += self.dt
        self._write(want)

    def _write(self, want):
        st = self.st
        if st.mode in ("off", "starting") or self.fault:
            return
        if np.shape(want) != (self.n,) or not np.isfinite(want).all():
            return self.stop("invalid target")
        if self.frame_t0 is not None and time.monotonic() - self.frame_t0 >= self.dt:
            self.counts["skipped_writes"] += 1
            if st.mode == "policy":
                return self._freeze("target calculation missed its deadline")
            return                                          # the servos keep the last goal; next frame writes
        if st.mode == "policy" and not self._imu_ok():
            return self._freeze("stale IMU before write")
        step = self.rate * self.dt
        prev = st.target
        # limits first, then the rate: a joint that starts outside its limits (the arms' yaw lying at 0) is brought
        # in at the rate limit, never in one jump
        tgt = prev + np.clip(np.clip(np.asarray(want), self.lo, self.hi) - prev, -step, step)
        gap = self.safety.write_gap_s
        if self.frame_t0 is not None and len(self.groups) > 1:
            # the limbs' writes spread inside the frame, never past write_by_s of it: the gap shrinks when the frame
            # is already late (a slow read), so the stagger never costs a frame
            room = self.frame_t0 + self.safety.write_by_s - time.monotonic()
            gap = min(gap, max(room, 0.0) / (len(self.groups) - 1))
        deadline = None if self.frame_t0 is None else self.frame_t0 + 2 * self.dt
        try:
            self.s.write_targets(tgt, self.groups, gap, deadline=deadline, before_last=self._imu_turn)
        except TimeoutError as e:                           # some limbs written: the rest next frame, from here
            self.counts["write_deadline"] += 1
            self.event(f"write: {e}")
            return
        finally:
            self.t_written = time.monotonic()
        st.target = tgt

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
        due = ((time.monotonic() - self.health_times[idx]).max() > self.safety.health_due_s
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
                reason = self._health(i, got[i])
                if reason and self.st.mode != "off":
                    return self.stop(reason)
            else:
                self.st.health[self.joints[i]] = {"error": "no answer"}

    def _record(self, now):
        st = self.st
        if st.q is None:
            return
        ef = getattr(self, "effort", None) or {k: np.full(self.n, np.nan) for k in EXTRA}
        self.log.append(np.concatenate([[now, LOG_MODES.index(st.mode), st.frame_ms], st.q,
                                        st.target if st.target is not None else st.q,
                                        st.gyro, st.gravity, self.command]
                                       + [ef[k] for k in EXTRA] + [[self.safety.torque_limit, *self.imu_ages,
                                            len(self.s.last_retried), int(np.count_nonzero(~st.ok)),
                                            getattr(self.policy, "middle_inset_mm", 0)]]
                                       + [self._marks(now)]))
        if len(self.log) >= 3000 and (self._log_writer is None or not self._log_writer.is_alive()):
            self.flush_log(background=True)

    MARKS = ["read_ms", "write_ms", "effort_ms", "bus_errors", "imu_bad_reads", "ridden_misses", "fault", "imu_stale",
             "missing_mask"]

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
                float(sum(1 << int(i) for i in np.flatnonzero(~self.st.ok))) if self.st.ok is not None else 0.0]

    def flush_log(self, background=False):
        if not self.log or self.log_dir is None:
            self.log = []
            return
        rows, self.log = self.log, []
        path = self.log_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 10**9:09d}.npz"

        def save():
            try:
                self._save_log(path, rows)
            except Exception as e:
                self.event(f"log save failed: {e}")

        if background:  # compression must not cause a missed control deadline
            self._log_writer = threading.Thread(target=save, name="log")
            self._log_writer.start()
        else:
            save()

    def _save_log(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, frames=np.asarray(rows), joints=np.asarray(self.joints),
                            modes=np.asarray(LOG_MODES),
                            columns=np.asarray(["t", "mode", "frame_ms"] + [f"q_{j}" for j in self.joints]
                                               + [f"target_{j}" for j in self.joints]
                                               + ["gyro_x", "gyro_y", "gyro_z", "grav_x", "grav_y", "grav_z",
                                                  "cmd_fwd", "cmd_side", "cmd_turn"]
                                               + [f"{k}_{j}" for k in EXTRA for j in self.joints]
                                               + ["torque_limit", "age_gyro_s", "age_gravity_s", "retries",
                                                  "invalid_positions", "middle_inset_mm"] + self.MARKS),
                            events=np.asarray(self.st.events), stalls=np.asarray([json.dumps(x) for x in self.stalls]),
                            imu_errors=np.asarray([json.dumps(x) for x in getattr(self.imu, "recent_errors", [])]),
                            counts=np.asarray(json.dumps({**self.counts, "bus_errors": dict(self.s.errors),
                                                          "misses_by_id": {int(k): v for k, v in self.s.misses.items()},
                                                          "imu_error_types": dict(getattr(self.imu, "error_types", {}))})))

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        st = self.st
        gyro_s, gravity_s = self.imu.ages()
        f = lambda a: None if a is None else [round(float(x), 4) for x in a]   # noqa: E731
        return {"mode": st.mode, "note": st.note, "q": f(st.q), "target": f(st.target), "qd": f(st.qd),
                "gyro": f(st.gyro), "gravity": f(st.gravity), "frame_ms": round(st.frame_ms, 1),
                "overruns": st.overruns, "frames": st.frames, "joints": self.joints,
                "missing": [] if st.ok is None else [self.joints[i] for i in np.nonzero(~st.ok)[0]],
                "health": st.health.copy(), "events": st.events, "imu_age_s": round(min(max(gyro_s, gravity_s), 99), 3),
                "ids": self.s.ids.tolist(), "max_temp": self.safety.max_temp, "min_volt": self.safety.min_volt,
                "gyro_age_s": round(min(gyro_s, 99), 3), "gravity_age_s": round(min(gravity_s, 99), 3),
                "fault": self.fault, "torque_unknown": self.torque_unknown,
                "bus_errors": dict(self.s.errors), "retries_by_id": dict(self.s.retries),
                "misses_by_id": dict(self.s.misses), "last_retried": self.s.last_retried.copy(),
                "middle_inset_mm": getattr(self.policy, "middle_inset_mm", 0),
                "imu_error": self.imu.error, "imu_verified": self.imu_verified,
                "imu_bad_reads": getattr(self.imu, "bad_reads", 0), "imu_last_error": getattr(self.imu, "last_error", None),
                "imu_hz": round(getattr(self.imu, "rate_hz", lambda: 0.0)(), 1),
                "imu_note": getattr(self.imu, "report_note", ""),
                "imu_chip_resets": getattr(self.imu, "chip_resets", 0),
                "imu_poll_ms": [round(float(x), 2) for x in np.percentile(list(getattr(self.imu, "poll_ms", [])) or [0], [50, 95, 100])],
                "late_reads": getattr(self.s, "late_reads", 0),
                "effort_skipped": self.effort_skipped, "ridden_misses": self.ridden, "counts": dict(self.counts),
                "stalls": [{k: v for k, v in x.items() if k != "stacks"} for x in list(self.stalls)[-5:]],
                "imu_error_types": dict(getattr(self.imu, "error_types", {})), "imu_opens": getattr(self.imu, "opens", 0), "imu_gaps": list(getattr(self.imu, "gaps", []))[-5:],
                "frame_marks_ms": None if self.frame_t0 is None else [None if not np.isfinite(x) else round(float(x), 1)
                                                                       for x in self._marks(self.frame_t0)[:3]],
                "sync_read": self.s.sync_read_ok, "torque_limit": self.safety.torque_limit, "rate": self.rate,
                "policy": None if self.policy is None else self.policy.name + (" (script only)" if self.open_loop else ""),
                "command": f(self.command),
                "moves": [] if self.policy is None else self.policy.moves,
                "move": None if self.policy is None or not self.policy.moves else self.policy.style.move,
                "command_si": None if self.policy is None else f(self.command * self.policy.command_scale),
                "model_hash": self.model_hash}
