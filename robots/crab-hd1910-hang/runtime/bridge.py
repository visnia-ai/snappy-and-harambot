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


def offer_ramp(u):
    """Use the first and last quarter to ease into and out of constant velocity."""
    u = float(np.clip(u, 0., 1.))
    edge = min(u, 1.-u)
    ramp = .25
    if edge < ramp:
        travel = .5 * (edge - ramp/np.pi*np.sin(np.pi*edge/ramp)) / (1.-ramp)
        return travel if u < .5 else 1.-travel
    return (u-.5*ramp) / (1.-ramp)


def needs_bridge(start, goal) -> bool:
    return float(np.abs(np.asarray(goal) - np.asarray(start)).max()) > BRIDGE_RAD


def staged(joints, start, goal, home, each_s: float = 1.5, hold_s: float = 0.3, *,
           legs_first=False, right_raise_extra_s=0., right_raise_ramp=False, defer_left_middle=False,
           left_raise_arc=None):
    """(f, T): f(t) the targets t seconds in, T the whole move (its last hold_s holding the goal). `home` is the
    robot's standing pose: moving the arms further from it than they are is raising.
    An already raised stance can explicitly place the legs before adjusting its arms.
    A supported approach can give the right claw longer without retiming the other groups."""
    start, goal, home = (np.asarray(x, float) for x in (start, goal, home))
    first = np.array([any(fnmatch(j, p) for p in FIRST) for j in joints])
    second = np.array([any(fnmatch(j, p) for p in SECOND) for j in joints])
    legs = ~(first | second)
    arms = first | second
    raising = np.abs(goal - home)[arms].max() > np.abs(start - home)[arms].max()
    order = [legs, first, second] if raising or legs_first else [first, second, legs]
    order = [g for g in order if np.abs(goal - start)[g].max(initial=0.0) > 1e-6]  # groups that don't move: no slot
    stages = []
    extra_elapsed = 0.
    deferred = None
    if defer_left_middle and raising and len(order) == 3:
        # A braked forward walk can leave this calf in the path of the left palm.
        # Hold its yaw and reach until the left claw has mostly cleared its pad.
        deferred = np.array([joint.startswith("LM_") for joint in joints])
    for k, group in enumerate(order):
        extra = right_raise_extra_s if raising and group is second else 0.
        immediate = group & ~deferred if deferred is not None and group is legs else group
        ease = offer_ramp if right_raise_ramp and raising and group is second else smoothstep
        stages.append((immediate, k * each_s + extra_elapsed, each_s + extra, ease))
        extra_elapsed += extra
    if deferred is not None:
        stages.append((deferred, 5./3. * each_s, each_s, smoothstep))
    T = each_s * len(order) + hold_s + extra_elapsed

    def f(t):
        q = start.copy()
        for g, at, duration, ease in stages:
            q[g] = start[g] + (goal[g] - start[g]) * ease((t - at) / duration)
            if left_raise_arc is not None and raising and g is first and at < t < at + duration:
                ids, offset = left_raise_arc
                q[ids] += offset * np.sin(np.pi * (t - at) / duration)**2
        return q
    return f, T, ("raising" if raising else "lowering")
