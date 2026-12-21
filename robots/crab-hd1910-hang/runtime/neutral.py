"""Snappy v1 neutral targets. Hold and Lower are commands, independent of posture."""
import math
from functools import partial
import numpy as np


class BackRecovery:
    """One supervised attempt from a stationary shell start, never an automatic retry."""
    name = "recover-from-back"
    tasks = ("getup-calm-rail",)
    combined_step = .32
    rate = 10.
    earliest = 3.
    timeout = 6.

    def __init__(self, owner):
        self.owner = owner
        self.settled_frames = 0
        self.ready = False

    @staticmethod
    def on_shell(st, home):
        # Training starts have < .31 rad scatter around standing, inverted.
        return (st.q is not None and st.qd is not None and st.target is not None
                and st.ok is not None and st.ok.all() and st.gravity[2] > math.cos(math.radians(15))
                and np.linalg.norm(st.gyro) < .4 and np.max(np.abs(st.qd)) < 1.
                and np.max(np.abs(st.q-home)) < .4 and np.max(np.abs(st.q-st.target)) < .15)

    def complete(self, st, home, elapsed, dt):
        quiet = (st.ok.all() and -st.gravity[2] > math.cos(math.radians(12))
                 and np.linalg.norm(st.gyro) < .4 and np.max(np.abs(st.qd)) < 1.
                 and np.max(np.abs(st.q-home)) < .32
                 and np.max(np.abs(st.target-home)) < .38
                 and np.max(np.abs(st.q-st.target)) < .15)
        self.settled_frames = self.settled_frames + 1 if quiet else 0
        self.ready = self.settled_frames * dt >= .4 and self.earliest <= elapsed < self.timeout
        return self.ready

    def target(self, previous, clipped):
        delta = clipped - previous
        return previous + delta * min(1., self.combined_step / max(1e-8, np.linalg.norm(delta)))


class Turn:
    """Track one directed rotation from gravity, independent of the reference clock.

    Both trained motions wind in the negative direction in their respective plane.
    Ambiguous projections and jumps invalidate the attempt. A full winding still
    needs a quiet upright finish and the separate encoder checks.
    """
    def __init__(self, axis):
        self.axis = axis
        self.angle = 0.
        self.last = None
        self.inverted = False
        self.valid = True
        self.quiet = 0.

    @classmethod
    def for_task(cls, task):
        if task.startswith("barrel-roll"):
            return cls(1)
        if task.startswith("backflip"):
            return cls(0)
        return None

    def sample(self, gravity, gyro, dt, feedback):
        side, up = gravity[self.axis], -gravity[2]
        angle = math.atan2(side, up)
        delta = 0. if self.last is None else math.remainder(angle - self.last, math.tau)
        if (self.last is None and up < .95) or math.hypot(side, up) < .6 or abs(delta) >= math.pi/2:
            self.valid = False
        self.last = angle
        self.angle += delta
        self.inverted |= bool(up < -.8)
        settled = feedback and up > .985 and np.linalg.norm(gyro) < .4
        self.quiet = self.quiet + dt if settled else 0.

    @property
    def complete(self):
        return (self.valid and self.inverted and abs(self.angle + math.tau) < math.pi/4
                and self.quiet >= .4)

# Joint angles (left side, radians). Arm roll keeps the same sign on the right.
# Raised Walk only. Plant both middle toes farther forward for a larger
# support area. Swing and dance keep their own hardware-tested references.
RAISED = {"M": (-.66, .50, -1.68), "F": (-.7836, -2.8798, -1.0241, -.2411, 0.)}


def neutral_poses(joints, home, lo, hi):
    down = np.clip(home, lo, hi)
    up = down.copy()
    for i, name in enumerate(joints):
        if name[1] in RAISED:
            value = RAISED[name[1]][int(name[4])]
            up[i] = value if name[0] == "L" or name[1:5] == "F_J1" else -value
    return {"down": down, "up": np.clip(up, lo, hi)}


def identify(poses, q, tolerance=.15):
    """Do not classify an arbitrary Hold as a supported neutral starting pose."""
    if q is not None:
        for name, pose in poses.items():
            if np.max(np.abs(q - pose)) <= tolerance:
                return name
    return None


def landing_start(poses, measured, target):
    """Distinguish a tracked landing from a stalled joint. Neither is a neutral stand yet."""
    # Backflip's learned exit asks for up to .36 rad offset even with six feet down.
    # This envelope is for starting a monitored correction only.
    if identify(poses, measured, .4) != "down" or identify(poses, target, .4) != "down":
        return None
    if np.max(np.abs(measured-target)) > .15:
        return None
    return measured.copy()


def landing_toe_lift(kin, down, lo, hi):
    """Precompute a 2 mm middle-foot lift at the neutral stand."""
    from crouch_planner import solve

    lifted = down.copy()
    for limb in ("LM", "RM"):
        foot = f"{limb}_foot"
        target = kin.foot(lifted, foot)
        target[2] += .002
        lifted, error = solve(kin, lifted, limb, target)
        if error > .0001 or np.linalg.norm(kin.foot(lifted, foot) - target) > .0001:
            return None
    if np.any((lifted < lo) | (lifted > hi)):
        return None
    return lifted - down


class Landing:
    """Small, synchronised correction from actual joint angles with feedback throughout."""
    def __init__(self, start, goal, seconds, toe_lift=None):
        self.start, self.goal, self.seconds = start.copy(), goal, seconds
        self.toe_lift = toe_lift

    def __call__(self, elapsed):
        target = settle(self.start, self.goal, elapsed, self.seconds)
        if self.toe_lift is None or not .4*self.seconds < elapsed < self.seconds:
            return target
        phase = (elapsed/self.seconds - .4) / .6
        return target + self.toe_lift * math.sin(math.pi*phase)**2

    def fault(self, elapsed, measured, target, grav, gyro, *, feedback=True):
        if -grav[2] < math.cos(math.radians(12)) or np.linalg.norm(gyro) > 1.:
            return "landing disturbed"
        if not feedback:
            return None
        if max(abs(measured-target)) > .15:
            return "landing joint lag"
        if elapsed >= self.seconds and max(abs(measured-self.goal)) > .15:
            return "landing off neutral"


def walk_neutral(task, poses):
    if task.startswith("walk-claws-up-"):
        return poses["up"]
    if task.startswith("walk-stride"):
        return poses["down"]
    return None


def settle(start, goal, elapsed, seconds):
    u = min(1., max(0., elapsed / seconds))
    return start + (goal - start) * (u*u*(3-2*u))


def ground_plan(kin, q, action):
    """Local bench candidates. Finish at the endpoint before returning to the bench torque limit."""
    from crouch_planner import plan_getup, plan_sitdown
    from zero_planner import plan_flat_getup
    if action == "getup from flat":
        return plan_flat_getup(kin, q)
    elif action in ("getup","sitdown"):
        # A small shift out of tuck needs slightly more support time. Let the
        # timing blend into the conservative plan as the measured offset grows.
        offset = 0. if action == "sitdown" else float(np.max(np.abs(q - kin.placed)))
        slow = float(np.clip((offset - .08) / .08, 0., 1.))
        opts = dict(skip_aligned=True, step_order=("LM","RM","LR","RR"),
                    t_prop=.46+.09*slow, t_push=.78+.22*slow, t_step=.57+.18*slow)
        if action == "getup":
            path, duration = plan_getup(kin, q, t_aligned_step=.49+.26*slow, **opts)
        else:
            # Keep the four loaded foot placements at their original speed.
            # Once they're placed, shorten the descent and settling phases.
            opts.update(t_prop=.34, t_push=.56)
            path, duration = plan_sitdown(kin, **opts)
        ratio = .70
    else:
        raise ValueError("unknown ground plan")
    return partial(_scaled, path, ratio, duration), duration*ratio + .16


def _scaled(path, ratio, duration, t):
    return path(min(t/ratio, duration))
