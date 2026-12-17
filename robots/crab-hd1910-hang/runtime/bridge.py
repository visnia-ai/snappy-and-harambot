"""A staged move between two postures, for switching between skills that stand differently (the walk's claws down,
the swing's claws up), the runtime's version of Robot Studio's posture bridge (gym/robogym/studio_adapter.py,
_start_bridge, and robot.toml's [studio.bridge]: first = LF_*, second = RF_*, together = the middle legs' yaws).

Raising the claws: the legs take the new stance first (the claws still down), then the left arm, then the right.
Lowering: the left arm, then the right, then the legs. One group moves at a time, each along a smoothstep, while
the others hold. A plain blend of every joint at once tipped the body 30-37 deg in Studio's simulation (2026-10-21);
staged so, 11 (raising) and 22 (lowering) at 0.6 s a group. Numpy only (it runs on the Pi).
"""
from fnmatch import fnmatch

import numpy as np

FIRST, SECOND = ("LF_*",), ("RF_*",)     # robot.toml [studio.bridge]
BRIDGE_RAD = 0.3                         # postures differing by more than this in any joint get a bridge (Studio's)


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def needs_bridge(start, goal) -> bool:
    return float(np.abs(np.asarray(goal) - np.asarray(start)).max()) > BRIDGE_RAD


def staged(joints, start, goal, home, each_s: float = 1.5, hold_s: float = 0.3):
    """(f, T): f(t) the targets t seconds in, T the whole move (its last hold_s holding the goal). `home` is the
    robot's standing pose: moving the arms further from it than they are is raising."""
    start, goal, home = (np.asarray(x, float) for x in (start, goal, home))
    first = np.array([any(fnmatch(j, p) for p in FIRST) for j in joints])
    second = np.array([any(fnmatch(j, p) for p in SECOND) for j in joints])
    legs = ~(first | second)
    arms = first | second
    raising = np.abs(goal - home)[arms].max() > np.abs(start - home)[arms].max()
    order = [legs, first, second] if raising else [first, second, legs]
    order = [g for g in order if np.abs(goal - start)[g].max(initial=0.0) > 1e-6]  # groups that don't move: no slot
    T = each_s * len(order) + hold_s

    def f(t):
        q = start.copy()
        for k, g in enumerate(order):
            q[g] = start[g] + (goal[g] - start[g]) * smoothstep((t - k * each_s) / each_s)
        return q
    return f, T, ("raising" if raising else "lowering")
