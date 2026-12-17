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
    t = {k: np.zeros(n) for k in KEYS}
    t["turn_clip"][:] = np.inf
    for e in entries:
        hit = [k for k, j in enumerate(joints) if any(fnmatch.fnmatch(j, p) for p in e["joints"])]
        if not hit:
            raise ValueError(f"style joints {e['joints']} match no joint")
        for key in KEYS:
            if key in e:
                t[key][hit] = float(e[key])
    t["full_speed"] = float(st.get("full_speed", 1.0)) * home_height
    t["turn_speed"] = float(st.get("turn_speed", 0.6))
    t["always"] = False
    return t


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
        return self.home + t["offset"] + speed * wave + turn
