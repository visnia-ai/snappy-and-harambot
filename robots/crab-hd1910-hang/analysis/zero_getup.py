"""Standing up from the zero pose by script, no policy (2026-12-10, the user: "train a new get up policy from zero
pose, if that isn't scriptable and doesn't already exist").

The zero pose: every joint at 0 (the legs straight out sideways and level, docs/servo_calibration.md "What zero
means"), clipped to its limits where 0 is outside them (the arms' J0: 0.1 rad in), lying where it settles: the base
51 mm up, against 94 standing.

Two plans:

- `blend`: every joint target from zero to the standing pose along a smoothstep. It stands (16 of 16 randomised
  worlds over 1-4 s; floor friction 0.2-3x), but every foot drags 12-19 cm inward under load. The user, 2026-12-10:
  "it has all limbs drag across a simulated floor perfectly in tandem. That is not a realistic method to get up. I
  would prefer controlled movement with limbs lifting up and into position while supported by others, after an
  initial positioning to get the weight of the servo under the base plate and in general avoid any dragging."

- `staged` (the default), for that:
  the sequence in staged_plan's own description: rear legs in and the tail up, so the middle hips leave the floor;
  the middle legs forward and in; all four push straight up; the arms to the standing pose in the air; each leg
  steps in. Nothing the body lies on turns while it lies on it.

Measured per foot: how far it slides while it carries load (its touch sensor over 0.3 N).

    .venv/bin/python robots/crab-hd1910-hang/analysis/zero_getup.py [--plan staged|blend] [--film] [--worlds 16]
        [--manifest gym/robots/crab-hd1910-hang.toml]     -> out/pictures/zero_getup_<plan>.mp4 with --film
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gym"))

LEGS = ("LR", "RR", "LM", "RM")                      # tuck and step order: rear pair, then middle
ARM_UP = {"LF_J0_joint": -0.5236, "LF_J1_joint": -2.8798, "LF_J2_joint": -1.2741, "LF_J3_joint": -0.5411,
          "RF_J0_joint": 0.5236, "RF_J1_joint": -2.8798, "RF_J2_joint": 1.2741, "RF_J3_joint": 0.5411}
LOADED_N = 0.3


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def zero_pose(r):
    return np.clip(np.zeros(len(r.joints)), r.limits[:, 0], r.limits[:, 1])


class Kin:
    """A foot's place in the base's frame for a set of joint angles (the model's own kinematics)."""

    def __init__(self, r):
        import mujoco
        from robogym.robot import PREFIX
        self.r, self.mj = r, mujoco
        self.d = mujoco.MjData(r.model)
        self.site = {f: mujoco.mj_name2id(r.model, mujoco.mjtObj.mjOBJ_SITE, PREFIX + f) for f in r.feet}

    def foot(self, q, foot):
        d, r = self.d, self.r
        d.qpos[:] = 0.0
        d.qpos[r.base_qpos + 3] = 1.0
        d.qpos[r.qpos_adr] = q
        self.mj.mj_kinematics(r.model, d)
        return d.site_xpos[self.site[foot]].copy()

    def solve(self, q, leg, target, free=(1, 2), foot=None):
        """The leg's hip lift and knee (its yaw as in q) putting its foot at `target` (y across, z up; the yaw keeps
        x): Newton steps on the foot's (horizontal distance from the base's axis, z), from q."""
        r = self.r
        idx = [r.joints.index(f"{leg}_J{k}_joint") for k in free]
        foot = foot or f"{leg}_foot"
        q = q.copy()
        for _ in range(60):
            p = self.foot(q, foot)
            err = np.array([np.hypot(*p[:2]) - np.hypot(*target[:2]), p[2] - target[2]])
            if np.abs(err).max() < 1e-5:
                break
            J = np.zeros((2, 2))
            for c, i in enumerate(idx):
                qq = q.copy()
                qq[i] += 1e-4
                pp = self.foot(qq, foot)
                J[:, c] = (np.array([np.hypot(*pp[:2]), pp[2]]) - np.array([np.hypot(*p[:2]), p[2]])) / 1e-4
            step = np.linalg.solve(J + 1e-9 * np.eye(2), -err)
            q[idx] += np.clip(step, -0.2, 0.2)
            q[idx] = np.clip(q[idx], r.limits[idx, 0] + 0.02, r.limits[idx, 1] - 0.02)
        return q, float(np.abs(err).max())


def reach(kin, q, limb, foot, target, free=(1, 2, 3)):
    """The limb's `free` joints putting `foot` at `target` (x, y, z in the base's frame), from q: damped Newton
    steps. (q, the miss in m)."""
    r = kin.r
    idx = [r.joints.index(f"{limb}_J{k}_joint") for k in free]
    q = q.copy()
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
        q[idx] = np.clip(q[idx] + np.clip(step, -0.15, 0.15), r.limits[idx, 0] + 0.02, r.limits[idx, 1] - 0.02)
    return q, float(np.abs(kin.foot(q, foot) - target).max())


def blend_plan(r, T=2.0):
    z, h = zero_pose(r), np.array(r.home, float)
    return (lambda t: z + (h - z) * smooth(t / T)), T


def staged_plan(r, rest_height, q_start=None, tuck_margin=0.12, lift=0.35, mid_forward=0.45, tail_up=0.015, hover=0.02,
                t_leg=1.1, t_tail=0.6, t_push=1.4, t_arm=1.6, t_step=0.75, verbose=False, mid_yaw=None, arm_down="elbow"):
    """The staged get-up as a function of time (s) -> joint targets, and its length. Nothing the body lies on turns
    while it is lying on it (the user, 2026-12-10: "suspicious of the j0 leg servos rotating and the j0/j1 [arm] servos
    rotating before the body is lifted ... the servos would be rubbing across the ground"):

    1. the rear legs swing in through the air (hip lift and knee only: no yaw) and set their toes down;
    2. they push the tail up `tail_up` m, the body pivoting on what lies at the front: the middle hips come off the floor;
    3. the middle legs, now free, turn forward (their yaw, in the air), fold and set their toes down;
    4. all four push the body straight up to standing height; the arms, still as they lay, rise with it;
    5. the arms move to the standing pose in the air, the pads coming down onto the floor at the end;
    6. each leg in turn steps in to its standing place (its yaw too)."""
    kin = Kin(r)
    J = r.joints.index
    home = np.array(r.home, float)
    zero = zero_pose(r) if q_start is None else np.asarray(q_start, float)   # where the limbs lie: the first targets
    rise = r.home_height - rest_height                  # how far the body goes up
    is_arm = np.array([j[:2] in ("LF", "RF") for j in r.joints])
    # the arms' way down: the standing pose with the elbow (J2) turned until the pad is `hover` over the floor the body
    # lay on (so 20 mm + the rise over the floor once it stands); from there the pad comes straight down
    arm_up = home.copy()
    for arm in ("LF", "RF"):
        i2, pad = J(f"{arm}_J2_joint"), f"{arm}_claw_pad"
        want = kin.foot(home, pad)[2] + rise + hover
        arm_up[i2] = min(np.linspace(r.limits[i2, 0] + 0.05, r.limits[i2, 1] - 0.05, 400),
                         key=lambda v: (abs(kin.foot(np.concatenate([home[:i2], [v], home[i2 + 1:]]), pad)[2] - want), abs(v - home[i2])))
    arm_way = None
    if arm_down == "straight":                          # the pad straight down onto its standing place (elbow and wrist)
        arm_way = {}
        for arm in ("LF", "RF"):
            pad = f"{arm}_claw_pad"
            idx = [J(f"{arm}_J{k}_joint") for k in (1, 2, 3)]
            p0, qq, pts = kin.foot(home, pad), home.copy(), [home[idx].copy()]
            for k in range(1, 9):
                qq, err = reach(kin, qq, arm, pad, np.array([p0[0], p0[1], p0[2] + (rise + hover) * k / 8]))
                if err > 1e-3:
                    raise RuntimeError(f"{arm}: no pose with its pad {1000 * (rise + hover) * k / 8:.0f} mm over its standing place")
                pts.append(qq[idx].copy())
            arm_way[arm] = (idx, np.array(pts[::-1]))   # from the hover down to home
            arm_up[idx] = pts[-1]
    tuck, way = {}, {}
    for leg in LEGS:
        i0, i1, i2 = (J(f"{leg}_J{k}_joint") for k in range(3))
        s = np.sign(home[i1])                           # which way is "thigh up" on this side
        stand = kin.foot(home, f"{leg}_foot")           # the foot standing: z is the floor under a standing body
        floor_lying = stand[2] + rise
        q = home.copy()
        q[i0] = zero[i0]                                # the rear legs keep their yaw until the body is up
        if leg[1] == "M":                               # the middle legs forward (the claws-up stance): the weight inside four feet
            q[i0] = np.clip(-mid_forward if leg[0] == "L" else mid_forward, r.limits[i0, 0] + 0.03, r.limits[i0, 1] - 0.03)
            if mid_yaw is not None:
                q[i0] = mid_yaw[leg]
        q[i1] = (r.limits[i1, 1] - tuck_margin) if s > 0 else (r.limits[i1, 0] + tuck_margin)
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
            qq, err = kin.solve(qq, leg, np.array([planted[0], planted[1], floor_lying - rise * k / n]))
            if err > 1e-3:
                raise RuntimeError(f"{leg}: no pose with its foot planted and the body {1000 * rise * k / n:.0f} mm up")
            pts.append(qq[[i0, i1, i2]].copy())
        way[leg] = np.array(pts)
        if verbose:
            print(leg, "tuck", np.round(tuck[leg], 3), "wide stand", np.round(pts[-1], 3), "home", np.round(home[[i0, i1, i2]], 3),
                  "foot from the body's axis: planted", round(1000 * float(np.hypot(*planted[:2])), 1), "standing",
                  round(1000 * float(np.hypot(*stand[:2])), 1), "mm")
    if verbose:
        for arm in ("LF", "RF"):
            pad = f"{arm}_claw_pad"
            path = [kin.foot(zero + (arm_up - zero) * x, pad)[2] - kin.foot(home, pad)[2] for x in np.linspace(0, 1, 41)]
            print(arm, "pad above the floor under the standing body on its way from where it lay to the hover, mm: start",
                  round(1000 * path[0], 1), "min", round(1000 * min(path), 1), "end", round(1000 * path[-1], 1))
    share = tail_up / rise                              # how far along the push-up the tail lift goes
    t_tailed = t_leg + 0.1 + t_tail                     # rear legs in, tail up
    t_mid = t_tailed + 0.1 + t_leg                      # middle legs in
    t_up = t_mid + 0.1 + t_push
    t_down = t_up + 0.1 + t_arm
    T = t_down + 0.1 + len(LEGS) * t_step

    def along(leg, u):                                  # a point of the leg's push-up, u in 0..1
        u = np.clip(u, 0, 1) * (len(way[leg]) - 1)
        k = min(int(u), len(way[leg]) - 2)
        return way[leg][k] + (way[leg][k + 1] - way[leg][k]) * (u - k)

    def plan(t):
        q = zero.copy()
        a = zero + (arm_up - zero) * smooth((t - t_up - 0.1) / (0.6 * t_arm))
        x_down = smooth((t - t_up - 0.1 - 0.6 * t_arm) / (0.4 * t_arm))
        a = a + (home - arm_up) * x_down
        if arm_way is not None and x_down > 0:
            for idx, pts in arm_way.values():
                u = x_down * (len(pts) - 1)
                k = min(int(u), len(pts) - 2)
                a[idx] = pts[k] + (pts[k + 1] - pts[k]) * (u - k)
        q[is_arm] = a[is_arm]
        for n, leg in enumerate(LEGS):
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
        return np.clip(q, r.limits[:, 0], r.limits[:, 1])
    return plan, T


def rubbing(r, rows):
    """How far each part other than a foot slides on the floor while touching it, over a recorded motion (qpos rows
    at the control rate): at every row the floor's contacts from the model's own collision check; each contact
    point is carried with its body to the next row, and its horizontal travel summed. {body: mm}."""
    import mujoco
    m, d = r.model, mujoco.MjData(r.model)
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in r.feet}
    out, prev = {}, []
    for q in rows:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        for body, local in prev:                        # where the last row's contact points are now
            now = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local[0]
            out[m.body(body).name] = out.get(m.body(body).name, 0.0) + float(np.linalg.norm((now - local[1])[:2]))
        prev = []
        for c in d.contact[:d.ncon]:
            for g, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if m.geom_bodyid[other] == 0 and m.geom_bodyid[g] != 0 and g not in feet and c.dist < 0.0005:
                    body = int(m.geom_bodyid[g])
                    prev.append((body, (d.xmat[body].reshape(3, 3).T @ (c.pos - d.xpos[body]), c.pos.copy())))
    return {k: round(1000 * v, 1) for k, v in sorted(out.items()) if v > 0.0002}


def _yaw(q):
    return np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


SPREAD = {"leg": (0.35, 0.25, 0.5), "arm": (0.3, 0.3, 0.3, 0.3, 0.3)}     # rad either side of zero, per joint J0..


def limp_starts(r, n=32, seed=0, settle_s=1.5):
    """`n` ways the robot might be put down with its torque off (the user, 2026-12-10: "it will be placed on the ground
    only approximately in zero pose ... the limbs all somewhat flat facing out from the body but not necessarily
    straight or aligned"): every joint a random angle within SPREAD of zero (inside its limits), the body set down
    and everything left to settle with no servo torque (the motors' own friction only). (n, nq)."""
    import mujoco
    if r.bam is None:
        raise RuntimeError("limp starts need torque motors (the BAM servo model): ctrl = 0 is then torque off")
    rng = np.random.default_rng(seed)
    q0 = lying(r)[0]
    m, d = r.model, mujoco.MjData(r.model)
    out = []
    for _ in range(n):
        q = zero_pose(r).copy()
        for i, j in enumerate(r.joints):
            k = int(j[4])
            q[i] += rng.uniform(-1, 1) * SPREAD["arm" if j[:2] in ("LF", "RF") else "leg"][k]
        q = np.clip(q, r.limits[:, 0] + 0.01, r.limits[:, 1] - 0.01)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q0
        d.qpos[r.qpos_adr] = q
        d.qpos[r.base_qpos + 2] += 0.03
        d.ctrl[:] = 0.0
        for _ in range(int(round(settle_s / m.opt.timestep))):
            mujoco.mj_step(m, d)
        out.append(d.qpos.copy())
    return np.array(out)


def to_zero_plan(r, q_now, leg_lift=0.3, arm_lift=0.5, t_lift=0.7, t_align=1.0, t_lower=0.7):
    """From wherever the limp limbs lie (q_now (B, n): the servos' readings at torque-on, which are the first
    targets, so nothing jumps) to the zero pose without dragging: each limb lifts first (the thigh `leg_lift` rad up
    from level, the elbow `arm_lift` rad the way that raises the pad), then straightens and aligns in the air, then
    lowers. Returns (plan, seconds); plan(t) is (B, n)."""
    kin = Kin(r)
    zero = zero_pose(r)
    J = r.joints.index
    lifted = zero.copy()
    lift_joint = np.zeros(len(r.joints), bool)
    for leg in LEGS:
        i1 = J(f"{leg}_J1_joint")
        lifted[i1] = np.sign(r.home[i1]) * leg_lift
        lift_joint[i1] = True
    for arm in ("LF", "RF"):
        i2, pad = J(f"{arm}_J2_joint"), f"{arm}_claw_pad"
        up = kin.foot(np.concatenate([zero[:i2], [zero[i2] + 0.1], zero[i2 + 1:]]), pad)[2] > kin.foot(zero, pad)[2]
        lifted[i2] = zero[i2] + (arm_lift if up else -arm_lift)
        lift_joint[i2] = True
    lifted = np.clip(lifted, r.limits[:, 0], r.limits[:, 1])
    q_now = np.atleast_2d(q_now)

    def plan(t):
        a, b, c = smooth(t / t_lift), smooth((t - t_lift) / t_align), smooth((t - t_lift - t_align) / t_lower)
        q = q_now.copy()
        q[:, lift_joint] += (lifted[lift_joint] - q_now[:, lift_joint]) * a          # lift
        q[:, ~lift_joint] += (zero[~lift_joint] - q_now[:, ~lift_joint]) * b         # straighten and align, in the air
        q[:, lift_joint] += (zero[lift_joint] - lifted[lift_joint]) * c              # lower
        return np.clip(q, r.limits[:, 0], r.limits[:, 1])
    return plan, t_lift + t_align + t_lower


def lying(r):
    from robogym.starts import make_posed
    return make_posed(r, zero_pose(r).tolist())


def run(r, plan, T, q0, B=16, variants=True, after_s=1.5, keep=False, loaded_n=LOADED_N):
    """`B` worlds through the plan and `after_s` standing: where it ends, the servos' load, each foot's loaded slide."""
    from robogym.sim import BatchSim
    sim = BatchSim(r, B, seed=1, variants=variants)
    sim.set_state(None, np.tile(q0, (B, 1)) if len(q0) == 1 else q0)
    home = np.array(r.home, float)
    start_xy, start_yaw = np.asarray(sim.base_pos)[:, :2].copy(), _yaw(np.asarray(sim.base_quat))
    tq, hz, up, gyro, vz, qd, rows, feet, touch = [], [], [], [], [], [], [], [], []
    for k in range(int(round((T + after_s) / r.dt))):
        tgt = np.asarray(plan(k * r.dt))
        sim.step(tgt if tgt.ndim == 2 else np.tile(tgt, (B, 1)))
        tq.append(np.asarray(sim.reading("torque")).copy()); hz.append(np.asarray(sim.base_pos)[:, 2].copy())
        up.append(-np.asarray(sim.gravity)[:, 2].copy()); gyro.append(np.asarray(sim.reading("gyro")).copy())
        vz.append(np.asarray(sim.base_vel)[:, 2].copy()); qd.append(np.asarray(sim.joint_vel).copy())
        feet.append(np.asarray(sim.reading("foot_pos")).reshape(B, -1, 3)[:, :, :2].copy())
        touch.append(np.asarray(sim.reading("touch")).reshape(B, -1).copy())
        if keep:
            rows.append(sim.qpos[0].copy())
    tq, hz, up, gyro, vz, qd, feet, touch = map(np.asarray, (tq, hz, up, gyro, vz, qd, feet, touch))
    err = np.abs(np.asarray(sim.joint_pos) - home).max(1)
    shift = np.linalg.norm(np.asarray(sim.base_pos)[:, :2] - start_xy, axis=1)
    turn = np.abs((_yaw(np.asarray(sim.base_quat)) - start_yaw + np.pi) % (2 * np.pi) - np.pi)
    end_q = np.asarray(sim.joint_pos).copy()
    sim.close()
    rated = np.where(np.isnan(r.rated_nm), r.stall_nm, r.rated_nm)
    moved = np.linalg.norm(np.diff(feet, axis=0), axis=3)                       # (t-1, B, feet)
    loaded = (touch[1:] > loaded_n) & (touch[:-1] > loaded_n)
    slide = (moved * loaded).sum(0)                                             # (B, feet) m
    peak = np.abs(tq).max(0) / r.stall_nm
    out = dict(seconds=round(T, 2), standing=int(((hz[-1] > 0.874 * r.home_height) & (up[-1] > 0.93) & (err < 0.15)).sum()), of=B,
               end_height_over_home=[round(float(hz[-1].min() / r.home_height), 3), round(float(hz[-1].max() / r.home_height), 3)],
               min_up=round(float(up.min()), 3), end_joint_err_max_rad=round(float(err.max()), 3),
               peak_roll_pitch_rate_deg_s=round(float(np.degrees(np.abs(gyro[..., :2]).max())), 1),
               peak_drop_speed_mm_s=round(float(-1000 * vz.min()), 1),
               peak_joint_speed_over_noload=round(float((np.abs(qd).max((0, 1)) / r.noload_rad_s).max()), 2),
               peak_over_stall=round(float(peak.max()), 2), peak_servo=r.joints[int(peak.max(0).argmax())],
               rms_over_rated=round(float((np.sqrt((tq ** 2).mean(0)) / rated).max()), 2),
               body_shift_mm_max=round(1000 * float(shift.max()), 1), body_turn_deg_max=round(float(np.degrees(turn.max())), 1),
               end_from_zero_max_rad=round(float(np.abs(end_q - zero_pose(r)).max()), 3),
               loaded_slide_mm={f: [round(1000 * float(slide[:, i].mean()), 1), round(1000 * float(slide[:, i].max()), 1)]
                                for i, f in enumerate(r.feet)})
    return (out, rows) if keep else out


def film(r, rows, out):
    """Two views in the print colours, real time."""
    import subprocess
    import mujoco
    from robogym.visuals import visual_model
    model = visual_model(r)
    model.vis.global_.offwidth, model.vis.global_.offheight = max(model.vis.global_.offwidth, 640), max(model.vis.global_.offheight, 480)
    data = mujoco.MjData(model)
    rend = mujoco.Renderer(model, 480, 640)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x480", "-r", "50",
                           "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for q in rows:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        frames = []
        for az, el, dist in ((135, -22, 0.62), (90, -4, 0.55)):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [q[r.base_qpos], q[r.base_qpos + 1], 0.05]
            cam.distance, cam.azimuth, cam.elevation = dist, az, el
            rend.update_scene(data, cam, opt)
            frames.append(rend.render())
        ff.stdin.write(np.concatenate(frames, 1).tobytes())
    ff.stdin.close()
    ff.wait()
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="staged", choices=("staged", "blend"))
    ap.add_argument("--manifest", default=str(REPO / "gym" / "robots" / "crab-hd1910-hang.toml"))
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--limp", action="store_true", help="start limp, roughly in the zero pose: lift, align, lower, then the plan")
    a = ap.parse_args()
    from robogym.robot import load_robot
    r = load_robot(a.manifest, n_variants=16)
    q0 = lying(r)
    rest = float(q0[0, r.base_qpos + 2])
    plan, T = staged_plan(r, rest, verbose=True) if a.plan == "staged" else blend_plan(r)
    if a.limp:
        # from wherever the limp limbs lie, with no alignment on the floor first: measured 2026-12-10, turning a middle
        # yaw 0.15-0.55 rad while lying rubs its hip link 6-9 mm under the body's weight (peak 95% of stall), the arm's
        # roll (J1) rubs the upper arm and palm 4-7 mm and shoves the body 13 mm; hip lift, knee and elbow rub nothing
        starts = limp_starts(r, a.worlds)
        rows_k, stood, agg = None, 0, []
        for k in range(a.worlds):
            pk, Tk = staged_plan(r, float(starts[k, r.base_qpos + 2]), q_start=starts[k, r.qpos_adr])
            res, rows = run(r, lambda t: pk(max(t - 0.6, 0.0)), Tk + 0.6, starts[k:k + 1], B=1, variants=False, keep=True)
            res["rub_mm"] = rubbing(r, rows)
            stood += res["standing"]
            agg.append(res)
            print("limp", k, json.dumps({x: res[x] for x in ("standing", "min_up", "peak_over_stall", "peak_servo", "peak_roll_pitch_rate_deg_s", "rub_mm")}),
                  "foot slide mm", {f: v[0] for f, v in res["loaded_slide_mm"].items()}, flush=True)
            if k == 3:
                rows_k = rows
        print("standing", stood, "of", a.worlds, "| worst rub mm", max([max(x["rub_mm"].values(), default=0) for x in agg]),
              "| worst foot slide mm", max(v[0] for x in agg for v in x["loaded_slide_mm"].values()),
              "| worst peak/stall", max(x["peak_over_stall"] for x in agg), "| lowest up", min(x["min_up"] for x in agg))
        if a.film:
            film(r, rows_k, REPO / "robots" / "crab-hd1910-hang" / "out" / "pictures" / f"zero_getup_limp_{a.plan}.mp4")
        return
    print(json.dumps(run(r, plan, T, q0, B=a.worlds)), flush=True)
    if a.film:
        res, rows = run(r, lambda t: plan(max(t - 0.6, 0.0)), T + 0.6, q0, B=1, variants=False, keep=True)
        print("nominal:", json.dumps(res))
        print("parts other than feet rubbing the floor, mm:", rubbing(r, rows))
        film(r, rows, REPO / "robots" / "crab-hd1910-hang" / "out" / "pictures" / f"zero_getup_{a.plan}.mp4")

if __name__ == "__main__":
    main()
