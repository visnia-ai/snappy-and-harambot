"""Snappy's get-up from the crouch, with numpy only (2026-12-10): what the robot's runtime runs on the Pi, and what
analysis/tuck_getup.py checks in simulation (tuck_getup.prop_plan calls plan_getup with the model's own kinematics;
here NumpyKin does the same sums from crouch_planner.npz, written by `tuck_getup.py --export`).

    from crouch_planner import NumpyKin, plan_getup, plan_sitdown
    kin = NumpyKin("crouch_planner.npz")
    plan, seconds = plan_getup(kin, q_now)        # q_now: the 22 servo positions (rad, kin.joints' order) at torque-on
    targets = plan(t)                              # 22 joint targets at t seconds; holds the standing pose after `seconds`
    plan, seconds = plan_sitdown(kin)              # from the standing pose down into the crouch as it is placed

plan_getup raises RuntimeError when it has no plan for where the limbs lie. Covered, in simulation (26 of 26 standing):
the crouch as placed (kin.placed), a power cut while standing (arms out sideways), and each joint up to 0.25 rad
either side of those. The body must be upright, belly down, on a flat floor: the plan is open loop and assumes the
base lies kin.rest_height (52.5 mm) up. Not covered: the zero pose (legs straight out), on its back, on a stand.
"""
from functools import partial

import numpy as np

LEGS = ("LR", "RR", "LM", "RM")
TOE_OUT = 0.19                                            # m from the body's axis: where a crouched leg's toe usually lies


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _axis_mat(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


class NumpyKin:
    """A foot's place in the base's frame for a set of joint angles, from the exported chains (one per foot: per link
    its offset and turn from its parent, its hinge's anchor and axis, the joint's index and zero)."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.joints, self.feet = [str(x) for x in d["joints"]], [str(x) for x in d["feet"]]
        self.home, self.limits, self.placed = d["home"], d["limits"], d["placed"]
        self.home_height, self.rest_height = float(d["home_height"]), float(d["rest_height"])
        self.model_hash = str(d["model_hash"])
        self.chain = {f: [(d[f"{f}/pos"][k], _quat_mat(d[f"{f}/quat"][k]), d[f"{f}/anchor"][k], d[f"{f}/axis"][k],
                           int(d[f"{f}/joint"][k]), float(d[f"{f}/zero"][k])) for k in range(len(d[f"{f}/joint"]))] for f in self.feet}
        self.site = {f: d[f"{f}/site"] for f in self.feet}

    def foot(self, q, foot):
        p, R = np.zeros(3), np.eye(3)
        for pos, rot, anchor, axis, j, zero in self.chain[foot]:
            p, R = p + R @ pos, R @ rot
            if j >= 0:
                turn = _axis_mat(axis, q[j] - zero)
                p, R = p + R @ (anchor - turn @ anchor), R @ turn
        return p + R @ self.site[foot]


def solve(kin, q, leg, target, free=(1, 2), foot=None):
    """The leg's hip lift and knee (its yaw as in q) putting its foot at `target`'s distance from the base's axis and
    height: Newton steps from q. (q, the miss in m)."""
    joints, limits = list(kin.joints), np.asarray(kin.limits)
    idx = [joints.index(f"{leg}_J{k}_joint") for k in free]
    foot = foot or f"{leg}_foot"
    q = np.array(q, float)
    err = np.zeros(2)
    for _ in range(60):
        p = kin.foot(q, foot)
        err = np.array([np.hypot(*p[:2]) - np.hypot(*target[:2]), p[2] - target[2]])
        if np.abs(err).max() < 1e-5:
            break
        Jm = np.zeros((2, 2))
        for c, i in enumerate(idx):
            qq = q.copy()
            qq[i] += 1e-4
            pp = kin.foot(qq, foot)
            Jm[:, c] = (np.array([np.hypot(*pp[:2]), pp[2]]) - np.array([np.hypot(*p[:2]), p[2]])) / 1e-4
        step = np.linalg.solve(Jm + 1e-9 * np.eye(2), -err)
        q[idx] += np.clip(step, -0.2, 0.2)
        q[idx] = np.clip(q[idx], limits[idx, 0] + 0.02, limits[idx, 1] - 0.02)
    return q, float(np.abs(err).max())


def reach(kin, q, limb, foot, target, free=(1, 2, 3)):
    """The limb's `free` joints putting `foot` at `target` (x, y, z in the base's frame), from q: damped Newton
    steps. (q, the miss in m)."""
    joints, limits = list(kin.joints), np.asarray(kin.limits)
    idx = [joints.index(f"{limb}_J{k}_joint") for k in free]
    q = np.array(q, float)
    for _ in range(80):
        p = kin.foot(q, foot)
        err = p - target
        if np.abs(err).max() < 1e-5:
            break
        Jm = np.zeros((3, len(idx)))
        for c, i in enumerate(idx):
            qq = q.copy()
            qq[i] += 1e-4
            Jm[:, c] = (kin.foot(qq, foot) - p) / 1e-4
        step = np.linalg.solve(Jm.T @ Jm + 1e-6 * np.eye(len(idx)), -Jm.T @ err)
        q[idx] = np.clip(q[idx] + np.clip(step, -0.15, 0.15), limits[idx, 0] + 0.02, limits[idx, 1] - 0.02)
    return q, float(np.abs(kin.foot(q, foot) - target).max())


def plan_getup(kin, q0, rest_height=None, up1=0.012, toe_lift=0.015, pad_lift=0.02, mid_forward=0.45, step_lift=0.35,
               t_prop=1.0, t_arm=1.3, t_mid=1.1, t_push=1.5, t_step=0.75, verbose=False, skip_aligned=False,
               step_order=LEGS, t_aligned_step=None):
    """The get-up for limbs lying anywhere, the arms included (a power cut leaves them out sideways, in the middle
    legs' way): a list of moves, each a path of joint targets run with a smooth start and stop.

    1. all six limbs press down where they lie (legs without turning, arms on their pads): the body rises `up1` m and
       lies on nothing;
    2. each arm in turn lifts its pad, moves it in the air to its standing place and sets it down;
    3. each middle leg in turn lifts its toe, turns forward and sets it down;
    4. all six push the body straight up to standing height over their planted toes and pads;
    5. each leg steps in to its standing place.

    kin: the kinematics (NumpyKin, or anything with its fields and foot()); q0: the joint angles now.
    Returns (plan, seconds); plan(t) -> joint targets."""

    joints, limits = list(kin.joints), np.asarray(kin.limits, float)
    J = joints.index
    home = np.asarray(kin.home, float)
    q0 = np.clip(np.asarray(q0, float), limits[:, 0], limits[:, 1])
    rise = kin.home_height - (kin.rest_height if rest_height is None else rest_height)
    for leg in LEGS:                                     # only from a crouch: every thigh up, as in every start tested
        i = J(f"{leg}_J1_joint")
        if q0[i] * np.sign(home[i]) < 0.9:
            raise RuntimeError(f"not crouched: {leg}'s thigh is {q0[i] * np.sign(home[i]):.2f} rad up, under 0.9 "
                               "(tested: 0.98-1.35). Place Snappy in the crouch (kin.placed)")
    moves = []                                           # (seconds, [q, q, ...])

    def legs_to(q, drop, legs=LEGS):                  # the legs' toes at `drop` m under the lying body's floor, yaw kept
        q = q.copy()
        for leg in legs:
            p = kin.foot(q, f"{leg}_foot")
            z = kin.foot(home, f"{leg}_foot")[2] + rise - drop
            for w in (0.0, 0.25, 0.5, 0.75, 1.0):        # at its own distance from the body if it can; else towards the usual one
                d = (1 - w) * np.hypot(*p[:2]) + w * TOE_OUT
                qq, err = solve(kin, q, leg, np.array([d, 0.0, z]))
                if err <= 2e-3:
                    break
            else:
                raise RuntimeError(f"{leg}: cannot press its toe {1000 * drop:.0f} mm down from where it lies")
            q = qq
        return q

    def arm_to(q, arm, xy, drop):                        # the arm's pad at xy, `drop` m under the lying body's floor
        pad = f"{arm}_claw_pad"
        return reach(kin, q, arm, pad, np.array([xy[0], xy[1], kin.foot(home, pad)[2] + rise - drop]))

    # 1. press down where they lie
    path, q = [q0], q0
    lying_pads = {arm: kin.foot(q0, f"{arm}_claw_pad")[:2].copy() for arm in ("LF", "RF")}
    for k in range(0, 5):
        q = legs_to(q, up1 * k / 4)
        for arm in ("LF", "RF"):
            qa, err = arm_to(q, arm, lying_pads[arm], up1 * k / 4)
            if err < 2e-3:
                q = qa
        path.append(q)
    moves.append((t_prop, path))
    # 2. the arms forward, one at a time
    for arm in ("LF", "RF"):
        pad = f"{arm}_claw_pad"
        idx = [J(f"{arm}_J{k}_joint") for k in range(5)]
        if skip_aligned and np.linalg.norm(kin.foot(q,pad)[:2] - kin.foot(home,pad)[:2]) <= .005:
            continue
        there, qq = home.copy(), home.copy()             # from the standing pose up to this height: always solvable
        for k in range(1, 9):
            there, err = arm_to(there, arm, kin.foot(home, pad)[:2], -((rise - up1) * k / 8 - rise))
        over, _ = arm_to(there, arm, kin.foot(home, pad)[:2], up1 - pad_lift)
        ups, qq = [], q
        for k in (1, 2, 3, 4):                           # straight up off the floor, as far as it goes that way
            qq, err = arm_to(qq, arm, lying_pads[arm], up1 - pad_lift * k / 4)
            if err > 4e-3:
                break
            ups.append(qq)
        if verbose:
            print(arm, "lifts its pad straight up", 5 * len(ups), "mm before moving")
        path = [q]
        for target in (*ups, over, there):
            q = q.copy()
            q[idx] = target[idx]
            path.append(q)
        moves.append((t_arm, path))
    # 3. the middle legs forward, one at a time
    for leg in ("LM", "RM"):
        i0 = J(f"{leg}_J0_joint")
        yaw = float(np.clip(-mid_forward if leg[0] == "L" else mid_forward, limits[i0, 0] + 0.03, limits[i0, 1] - 0.03))
        if skip_aligned and abs(q[i0]-yaw) <= .04:
            continue
        up = legs_to(q, up1 - toe_lift, legs=(leg,))
        turned = up.copy()
        turned[i0] = yaw
        down = legs_to(turned, up1, legs=(leg,))
        moves.append((t_mid, [q, up, turned, down]))
        q = down
    # 4. straight up
    path = [q]
    n = max(2, int(np.ceil((rise - up1) / 0.004)))
    for k in range(1, n + 1):
        drop = up1 + (rise - up1) * k / n
        q = legs_to(q, drop)
        for arm in ("LF", "RF"):
            q, _ = arm_to(q, arm, kin.foot(home, f"{arm}_claw_pad")[:2], drop)
        path.append(q)
    q = q.copy()
    arms = [i for i, j in enumerate(joints) if j[:2] in ("LF", "RF")]
    q[arms] = home[arms]
    path.append(q)
    moves.append((t_push, path))
    # 5. each leg steps in
    if t_aligned_step is not None and len(moves) == 2:
        # The press and rise were enough. With extra placements, retain the
        # normal step timing to give the displaced supports time to settle.
        t_step = t_aligned_step
    for leg in step_order:
        idx = [J(f"{leg}_J{k}_joint") for k in range(3)]
        lift = np.array([0.0, np.sign(home[idx[1]]) * step_lift, 0.0])
        path = [q]
        for target in (q[idx] + lift, home[idx] + lift, home[idx]):
            q = q.copy()
            q[idx] = target
            path.append(q)
        moves.append((t_step, path))
    ends = np.cumsum([m[0] for m in moves])

    return partial(_sample, ends, moves, limits), float(ends[-1])


def _sample(ends, moves, limits, t):
    k = min(int(np.searchsorted(ends, t, side="right")), len(moves) - 1)
    T, path = moves[k]
    u = smooth((t - (ends[k] - T)) / T) * (len(path) - 1)
    i = min(int(u), len(path) - 2)
    return np.clip(path[i] + (path[i + 1] - path[i]) * (u - i), limits[:, 0], limits[:, 1])



def plan_sitdown(kin, **kw):
    """From the standing pose into the crouch as it is placed: that get-up backwards. (plan, seconds)."""
    up, T = plan_getup(kin, kin.placed, **kw)
    return partial(_reverse, up, T), T


def _reverse(up, T, t):
    return up(max(T - max(t, 0.0), 0.0))
