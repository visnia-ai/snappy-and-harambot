"""Snappy's get-up from lying roughly in the zero pose, with numpy only (2026-12-11, the user: "prepare a get up from
approximate zero pose to load up to the pi"): analysis/zero_getup.py's staged plan (checked in simulation there) on
crouch_planner's exported kinematics, for the robot's runtime.

    from crouch_planner import NumpyKin
    from zero_planner import plan_zero_getup
    kin = NumpyKin("crouch_planner.npz")
    plan, seconds = plan_zero_getup(kin, q_now)   # q_now: the 22 servo positions (rad, kin.joints' order) at torque-on
    targets = plan(t)                              # 22 joint targets at t seconds; the standing pose after `seconds`

Where the robot must lie: belly down on a flat floor, upright, every limb out flat from the body, roughly straight
(each joint within NEAR of 0: yaws and arm joints about 0.55 rad, a limp leg's hip lift and knee up to 1.4). plan_zero_getup raises RuntimeError otherwise.
The plan starts from the readings, so nothing jumps at torque-on (but its targets are clipped to the joint limits:
an arm's yaw lying at 0, outside its limit of 0.1 rad in, is brought in from the first step, at the runtime's rate
cap), and it is open loop: it assumes the base lies
ZERO_REST m up. The sequence (nothing the body lies on turns while it lies on it):
1. the rear legs swing in through the air (hip lift and knee only) and set their toes down;
2. they push the tail up 15 mm: the middle hips come off the floor;
3. the middle legs turn forward in the air, fold and set their toes down;
4. all four push the body straight up to standing height;
5. the arms move to the standing pose in the air, the pads coming down at the end;
6. each leg in turn steps in to its standing place.
"""
from functools import partial

import numpy as np

from crouch_planner import smooth, solve

LEGS = ("LR", "RR", "LM", "RM")                      # tuck and step order: rear pair, then middle
ZERO_REST = 0.0507                                     # m: the base's height lying in the zero pose (the model, settled)
NEAR = {"leg": (0.6, 1.4, 1.5), "arm": (0.55, 0.55, 0.55, 0.55, 0.55)}   # rad either side of zero, per joint J0.. (limp legs fold: up to 1.3 in simulation)


def near_zero(kin, q):
    """The joints further from the zero pose than the get-up is checked for: [(joint, rad off)]."""
    zero = np.clip(np.zeros(len(kin.joints)), kin.limits[:, 0], kin.limits[:, 1])
    out = []
    for i, j in enumerate(kin.joints):
        lim = NEAR["arm" if j[:2] in ("LF", "RF") else "leg"][int(j[4])]
        if abs(q[i] - zero[i]) > lim:
            out.append((j, round(float(q[i] - zero[i]), 2)))
    return out


def plan_flat_getup(kin, q0):
    """Flat start, with palm clearance and an end hold before the bench limit takes over."""
    path, duration = plan_zero_getup(kin, q0, clear_yaw=.62, transit_yaw=1.12, mid_forward=.52,
                                    t_arm=1.30, t_push=.75)
    return partial(_flat_time, path, duration), duration * .60 + .16


def _flat_time(path, duration, t):
    return path(min(t / .60, duration))


def plan_zero_getup(kin, q0, rest_height=None, tuck_margin=0.12, lift=0.35, mid_forward=0.45, tail_up=0.015, hover=0.02,
                    t_leg=1.1, t_tail=0.6, t_push=1.4, t_arm=1.6, t_step=0.75, mid_yaw=None,
                    clear_yaw=None, clear_lift=.24, transit_yaw=None, step_order=LEGS, rear_yaw=None):
    """The staged get-up from where the limbs lie (q0): (plan, seconds); plan(t) -> the 22 joint targets."""
    far = near_zero(kin, np.asarray(q0, float))
    if far:
        raise RuntimeError("not lying in the zero pose: " + ", ".join(f"{j} {d:+.2f} rad" for j, d in far[:6]))
    rest_height = ZERO_REST if rest_height is None else rest_height
    J = kin.joints.index
    home = np.array(kin.home, float)
    zero = np.asarray(q0, float).copy()   # where the limbs lie: the first targets
    clear = zero.copy()
    if clear_yaw is not None:
        # While tucking the rear legs, lift both pads and sweep the palms clear
        # of the middle calves. Keep them there until the body is up.
        for side, sign in (("LF",1),("RF",-1)):
            j0, j2 = J(side+"_J0_joint"), J(side+"_J2_joint")
            clear[j0] = sign*min(sign*zero[j0], -clear_yaw)
            clear[j2] = sign*max(sign*zero[j2], clear_lift)
    rise = kin.home_height - rest_height                  # how far the body goes up
    is_arm = np.array([j[:2] in ("LF", "RF") for j in kin.joints])
    # the arms' way down: the standing pose with the elbow (J2) turned until the pad is `hover` over the floor the body
    # lay on (so 20 mm + the rise over the floor once it stands); from there the pad comes straight down
    arm_up = home.copy()
    for arm in ("LF", "RF"):
        if transit_yaw is not None:
            arm_up[J(arm+"_J0_joint")] = -transit_yaw if arm == "LF" else transit_yaw
        i2, pad = J(f"{arm}_J2_joint"), f"{arm}_claw_pad"
        want = kin.foot(home, pad)[2] + rise + hover
        arm_up[i2] = min(np.linspace(kin.limits[i2, 0] + 0.05, kin.limits[i2, 1] - 0.05, 400),
                         key=lambda v: (abs(kin.foot(np.concatenate([home[:i2], [v], home[i2 + 1:]]), pad)[2] - want), abs(v - home[i2])))
    tuck, way = {}, {}
    for leg in LEGS:
        i0, i1, i2 = (J(f"{leg}_J{k}_joint") for k in range(3))
        s = np.sign(home[i1])                           # which way is "thigh up" on this side
        stand = kin.foot(home, f"{leg}_foot")           # the foot standing: z is the floor under a standing body
        floor_lying = stand[2] + rise
        q = home.copy()
        q[i0] = zero[i0]                                # the rear legs keep their yaw until the body is up
        if leg[1] == "R" and rear_yaw is not None:
            q[i0] = s * rear_yaw
        if leg[1] == "M":                               # the middle legs forward (the claws-up stance): the weight inside four feet
            q[i0] = np.clip(-mid_forward if leg[0] == "L" else mid_forward, kin.limits[i0, 0] + 0.03, kin.limits[i0, 1] - 0.03)
            if mid_yaw is not None:
                q[i0] = mid_yaw[leg]
        q[i1] = (kin.limits[i1, 1] - tuck_margin) if s > 0 else (kin.limits[i1, 0] + tuck_margin)
        f = lambda k: kin.foot(np.concatenate([q[:i2], [k], q[i2 + 1:]]), f"{leg}_foot")[2] - floor_lying
        lo, hi = 0.0, home[i2]                          # straight: toe high; folded: toe under the floor
        for _ in range(50):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if f(m) > 0 else (lo, m)
        q[i2] = 0.5 * (lo + hi)
        tuck[leg] = q[[i0, i1, i2]].copy()
        planted = kin.foot(q, f"{leg}_foot")
        pts, qq = [q[[i0, i1, i2]].copy()], q.copy()
        n = max(2, int(np.ceil(rise / 0.005)))
        for k in range(1, n + 1):
            qq, err = solve(kin, qq, leg, np.array([planted[0], planted[1], floor_lying - rise * k / n]))
            if err > 1e-3:
                raise RuntimeError(f"{leg}: no pose with its foot planted and the body {1000 * rise * k / n:.0f} mm up")
            pts.append(qq[[i0, i1, i2]].copy())
        way[leg] = np.array(pts)
    share = tail_up / rise                              # how far along the push-up the tail lift goes
    t_tailed = t_leg + 0.1 + t_tail                     # rear legs in, tail up
    t_mid = t_tailed + 0.1 + t_leg                      # middle legs in
    t_up = t_mid + 0.1 + t_push
    t_down = t_up + 0.1 + t_arm
    T = t_down + 0.1 + len(LEGS) * t_step

    # Send the solved waypoints to the control process. Only interpolation runs there.
    return partial(_flat_sample, kin.joints, kin.limits, home, zero, clear, arm_up, is_arm, tuck, way, share,
                   clear_yaw, t_leg, t_tail, t_push, t_arm, t_step, lift, step_order, t_tailed, t_mid, t_up, t_down, T), T


def _flat_sample(joints, limits, home, zero, clear, arm_up, is_arm, tuck, way, share,
                 clear_yaw, t_leg, t_tail, t_push, t_arm, t_step, lift, step_order, t_tailed, t_mid, t_up, t_down, T, t):
    J = joints.index

    def along(leg, u):                                  # a point of the leg's push-up, u in 0..1
        u = np.clip(u, 0, 1) * (len(way[leg]) - 1)
        k = min(int(u), len(way[leg]) - 2)
        return way[leg][k] + (way[leg][k + 1] - way[leg][k]) * (u - k)

    q = zero.copy()
    a = clear + (arm_up - clear) * smooth((t - t_up - 0.1) / (0.6 * t_arm))
    if clear_yaw is not None and t < t_leg:
        for side in ("LF","RF"):
            j0, j2 = J(side+"_J0_joint"), J(side+"_J2_joint")
            a[j2] = zero[j2] + (clear[j2]-zero[j2])*smooth(t / (.4*t_leg))
            a[j0] = zero[j0] + (clear[j0]-zero[j0])*smooth((t - .4*t_leg) / (.6*t_leg))
    x_down = smooth((t - t_up - 0.1 - 0.6 * t_arm) / (0.4 * t_arm))
    a = a + (home - arm_up) * x_down
    q[is_arm] = a[is_arm]
    for n, leg in enumerate(step_order):
        idx = [J(f"{leg}_J{k}_joint") for k in range(3)]
        rear = leg[1] == "R"
        start = 0.0 if rear else t_tailed + 0.1
        # the thigh up first (the toe leaves the floor), then the knee folds (and the middle yaw turns): the toe
        # comes down from above
        x1, x2 = smooth((t - start) / (0.4 * t_leg)), smooth((t - start - 0.4 * t_leg) / (0.6 * t_leg))
        v = zero[idx] + (tuck[leg] - zero[idx]) * np.array([x2, x1, x2])
        if rear and t > t_leg + 0.1:
            v = along(leg, share * smooth((t - t_leg - 0.1) / t_tail))
        if t > t_mid + 0.1:
            u = smooth((t - t_mid - 0.1) / t_push)
            v = along(leg, share + (1 - share) * u if rear else u)
        ts = t_down + 0.1 + n * t_step              # this leg's step in: up, across, down
        if t > ts:
            wide, hm = way[leg][-1], home[idx]
            up = np.array([0.0, np.sign(hm[1]) * lift, 0.0])
            x = (t - ts) / t_step
            if x < 0.3:
                v = wide + up * smooth(x / 0.3)
            elif x < 0.7:
                v = wide + up + (hm - wide) * smooth((x - 0.3) / 0.4)
            else:
                v = hm + up * (1 - smooth((x - 0.7) / 0.3))
        q[idx] = v
    return np.clip(q if t < T else home, limits[:, 0], limits[:, 1])
