"""Rhythm references for the dance and swing policies, without robogym (numpy only, for the Pi): the style tables
policy.json carries under "style", turned into per-joint coefficients and evaluated as gym/robogym/tasks.py's
style_table, style_moves and style_reference do (tests/test_runtime.py checks it against robogym's own).

A style joint's target is home + offset + speed * (sin1 sin(p) + sin2 sin(2p) + cos1 cos(p) + rise2 (1 + sin 2p) / 2)
+ clip(turn * turn command, +-turn_clip), p the gait clock's phase. A walk's style scales `speed` by the commanded
speed; a move ([[style.move]]: the dance, the swing) is at full amplitude always. The policy's actions are added on
top: target = reference + action_scale * action."""
from __future__ import annotations

import fnmatch

import numpy as np

KEYS = ("offset", "sin1", "sin2", "cos1", "rise2", "turn", "turn_clip")
STEP_KEYS = ("step_forward", "step_side", "step_yaw", "lift_first", "lift_second")
SWING, DANCE = "arms-up-swing-late2", "crab-dance-late2"
INSET_TASKS = (SWING, DANCE)
INSETS_MM = (0, 5, 10, 15, 20, 30)  # full comparison in bridge_check.py
RUNTIME_INSETS = {SWING: (0, 20, 30), DANCE: (0, 5, 10)}  # larger dance offsets unload the rear feet


def inset_home(kin, meta, robot, mm):
    """Move the two middle toes inward in radius, keeping toe height and hip yaw fixed."""
    from crouch_planner import solve

    q = np.array(meta["home"], float)
    if not mm:
        return q
    if mm not in INSETS_MM or meta["task"] not in INSET_TASKS or not meta.get("style", {}).get("move"):
        raise ValueError("unsupported middle-foot inset or style")
    if (kin.joints != robot["joints"] or kin.joints != meta["joints"] or not kin.model_hash
            or kin.model_hash != robot["model_hash"] or kin.model_hash != meta.get("model_hash")):
        raise ValueError("middle-foot inset requires matching kinematics, policy and robot")
    for leg, sign in (("LM", 1), ("RM", -1)):
        idx = [kin.joints.index(f"{leg}_J{k}_joint") for k in range(3)]
        if not np.allclose(q[idx] * sign, [-0.45, 0.4, -1.469], atol=1e-4):
            raise ValueError(f"{leg} already adjusted or different from the tested home")
        target = kin.foot(q, f"{leg}_foot").copy()
        target[:2] *= 1 - mm / 1000 / np.linalg.norm(target[:2])
        q, miss = solve(kin, q, leg, target)
        lo, hi = np.asarray(robot["limits"])[idx].T
        if not (miss < 0.0001 and np.all((q[idx] >= lo + 0.02) & (q[idx] <= hi - 0.02))):
            raise ValueError(f"{leg} cannot reach the requested stance within the runtime limits")
    return q


def _table(joints, st, entries, home_height):
    n = len(joints)
    keys = KEYS + STEP_KEYS if st.get("stepping") else KEYS
    t = {k: np.zeros(n) for k in keys}
    t["turn_clip"][:] = np.inf
    for e in entries:
        hit = [k for k, j in enumerate(joints) if any(fnmatch.fnmatch(j, p) for p in e["joints"])]
        if not hit:
            raise ValueError(f"style joints {e['joints']} match no joint")
        for key in keys:
            if key in e:
                t[key][hit] = float(e[key])
    t["full_speed"] = float(st.get("full_speed", 1.0)) * home_height
    t["turn_speed"] = float(st.get("turn_speed", 0.6))
    t["always"] = False
    return t


class LateralReflection:
    """Mirror an observation in the sagittal plane, keeping action history in robot order."""

    def __init__(self, meta):
        expected = [["gyro",3], ["gravity",3], ["joint_pos_minus_home",22], ["joint_vel",22],
                    ["last_action",22], ["command_fwd_side_turn_normalised",3], ["gait_clock_sin_cos",2]]
        joints = meta["joints"]
        if meta["observation"] != expected or len(joints) != 22:
            raise ValueError("unexpected sidestep policy or observation layout")
        self.swap = np.array([joints.index(("R" if j[0]=="L" else "L")+j[1:]) for j in joints])
        self.sign = np.array([1. if j[1:]=="F_J1_joint" else -1. for j in joints])
        if not np.allclose(self.reflect(np.asarray(meta["home"])), meta["home"], atol=1e-4):
            raise ValueError("sidestep requires a symmetric home")

    def reflect(self, values):
        return values[self.swap] * self.sign

    def observe(self, obs):
        reflected = obs.copy()
        # Gyro is an axial vector. Gravity is a polar vector. Reverse side and yaw.
        reflected[[0,2,4,73,74]] *= -1
        for start in (6,28,50):
            reflected[start:start+22] = self.reflect(obs[start:start+22])
        return reflected


class SideStep(LateralReflection):
    """Stride13's left step in either direction, for explicit side commands."""

    def __init__(self, meta):
        profile = meta["sidestep"]
        if (meta["task"] != "walk-stride13" or profile not in ("mirror-left", "mirror-left-support", "mirror-left-support-lead")
                or meta["clock_hz"] != 1.5):
            raise ValueError("unexpected sidestep policy or observation layout")
        super().__init__(meta)
        self.bound_lead = profile == "mirror-left-support-lead"
        self.trail_support = self.bound_lead or profile == "mirror-left-support"
        joints = meta["joints"]
        self.middle = [joints.index(f"LM_J{j}_joint") for j in (1,2)]
        self.rear = [joints.index(f"LR_J{j}_joint") for j in (1,2)]

    @staticmethod
    def select(cmd, previous):
        fwd, side, turn = cmd
        if fwd or turn:
            return 0
        # A zero stick still lets the same network put the last foot down.
        return int(np.sign(side)) if side else previous

    def target(self, phase, side, command, previous, want, dt):
        # Linearized vertical corrections (radians) about the two unloaded
        # left leg poses. The rear leg advances half a cycle after the middle.
        lift = np.zeros_like(want)
        s = np.sin(phase + .14)
        middle_phase, rear_phase = max(s,0.)**2, max(-s,0.)**2
        middle_vertical = np.array([.228,-.122])
        rear_vertical = np.array([.239,-.148])
        if self.trail_support and command[1]:
            # Extend the opposite support slightly as a leading foot rises.
            support = np.zeros_like(want)
            support[self.middle] = -.26 * middle_phase * middle_vertical
            support[self.rear] = -.26 * rear_phase * rear_vertical
            want = want + abs(command[1]) * (support if side < 0 else self.reflect(support))
        lift[self.middle] = middle_vertical * (.48 * middle_phase)
        lift[self.rear] = rear_vertical * (.65 * .72 * rear_phase)
        want = want + abs(command[1]) * (self.reflect(lift) if side < 0 else lift)
        # Bound the target change through first step and release, never the drive limit.
        return previous + np.clip(.75*(want-previous), -4.7*dt, 4.7*dt)


class Style:
    """A policy's style: one table (a walk's) or several moves, chosen by `move`."""

    def __init__(self, st: dict, joints: list[str], home, home_height: float):
        self.home = np.asarray(home, float)
        moves = st.get("move")
        if moves:
            self.tables = [_table(joints, st, m.get("joint", []), home_height) for m in moves]
            for t in self.tables:
                t["always"] = True
            self.names = [m.get("name", f"move {k}") for k, m in enumerate(moves)]
        else:
            self.tables, self.names = [_table(joints, st, st.get("joint", []), home_height)], []
        self.move = 0

    def reference(self, phase: float, command_si) -> np.ndarray:
        """Targets for every joint at this phase and command (m/s forward, m/s left, rad/s turn)."""
        t = self.tables[self.move]
        c = np.asarray(command_si, float)
        if t["always"]:
            speed = 1.0
        else:
            speed = min(np.hypot(c[0], c[1]) / t["full_speed"], 1.0)
            speed = max(speed, 0.5 * min(abs(c[2]) / t["turn_speed"], 1.0))
        wave = (t["sin1"] * np.sin(phase) + t["sin2"] * np.sin(2 * phase) + t["cos1"] * np.cos(phase)
                + t["rise2"] * 0.5 * (1 + np.sin(2 * phase)))
        turn = np.clip(t["turn"] * c[2], -t["turn_clip"], t["turn_clip"])
        if "step_forward" in t:
            sweep = t["step_forward"]*c[0] + t["step_side"]*c[1] + t["step_yaw"]*c[2]
            s1 = np.sin(phase)
            wave = wave + t["lift_first"]*max(s1,0.)**2 + t["lift_second"]*max(-s1,0.)**2
            turn = turn + np.cos(phase)*sweep
        return self.home + t["offset"] + speed * wave + turn
