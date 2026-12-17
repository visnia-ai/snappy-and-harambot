"""Can crab-hd1910-hang climb a step with heuristics: feel the step's edge and height with its claws, use them for
support and leverage, and bring its legs up (2026-10-21/22, the user: "revisit climbing step using heuristics you come
up with such feeling out height with claws and gaining leverage"). No learning: a scripted, sensor-triggered controller
in robogym's own physics (the CPU Env with the climb tasks' terrain, the nominal model, BAM's HD-1910 servo model at
6 V, the collision hulls it trains on), its stages tuned by a cross-entropy search, each from the exact state (the
sim's and the controller's) that the best of the stage before ended in (flip_search.py's method).

The crab is blind. What the controller uses: its joint angles (so, by its own kinematics, where each foot and claw is
relative to its body), its IMU (the body's tilt), the feet's touch sensors, and whether a claw touches something and
which way it is pushed (MuJoCo's contact on the claw: a proxy for a claw that feels whether it is blocked forward or
held up from below). It never reads where the step is.

It is a free gait. Each limb's point (a toe's centre, a claw pad's centre) has a target in the body frame, turned into
joint targets by inverse kinematics (damped least squares on the limb's chain, Kin; the arms' spare joint leans to a
climbing posture that keeps their links high, arm_null). A limb on the ground holds its point still in the world by
moving its target opposite to the body's own motion: shifting the stance targets back moves the body forward, lowering
them raises it, and the IMU keeps it level. A swing lifts, moves and is lowered until its touch sensor fires, so it
lands on whatever is under it. The crawl cycle: the body forward, the rear pair, the middle pair, each claw in turn
(the body first, so the middle feet are behind the centre of mass when the rear pair lifts).

The heuristics, in the order they come into play:
  1. feel: a claw stepping forward (or coming down) is blocked by the riser: it slides up it, pressing a little
     forward, until it has been free of the riser for three control steps; the highest point where the riser pushed it
     back is the step's top, and where, its edge;
  2. claws on the top: that claw goes over and down until held up, then measures the step directly (its height along
     the vertical above the legs still on the floor); the other claw steps straight onto the top;
  3. approach: once the riser is near, the body is raised until the belly clears the sensed top (more whenever an arm
     touches the ground, up to the legs' reach) and crawls on, the claws on the top for support;
  4. footholds clear of the edge: a foot's next place is past the edge by `past` if the leg reaches (checked by inverse
     kinematics), else short of it by `before`; where the edge is follows from leg odometry (the stance feet's motion
     in the body frame) and is re-anchored by every landing (behind a foot on the top, ahead of one on the floor); a
     foot that lands part-way up has found the riser's slope and steps again, further;
  5. middle, then rear legs up: their swings lift above the sensed top and land on it;
  6. stand: on the top, the joints ease into the standing pose.

    .venv/bin/python robots/crab-hd1910-hang/analysis/climb_search.py play [riser_mm] [seconds]      one world, default
        settings, filmed (out/pictures/climb_<riser>_play.mp4 and _sheet.png)
    .venv/bin/python robots/crab-hd1910-hang/analysis/climb_search.py search [riser_mm] [iterations] [population]
        [from_stage] [base settings JSON] -> out/climb_search_<riser>.json (stages before from_stage run once with the
        base settings; each later one searched from where the best of the one before ended)
    climb_replay.py: the climb replayed, filmed and saved as a robogym reference
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heuristic_sim import OUT, Probe, exact_restore, exact_snapshot, film, setup  # noqa: E402

LIMBS = ["LM", "LR", "LF", "RM", "RR", "RF"]          # robot.feet's order: LM_foot, LR_foot, LF_claw_pad, ...
LEGS, CLAWS, MID, REAR = [0, 1, 3, 4], [2, 5], [0, 3], [1, 4]
BAND_Y = -2.0                                         # the steps band's middle (climb-step-padded's bands)


def terrain_cfg(riser):
    """climb-step-padded's terrain with one riser height: steps up at x = 0 and x = 0.5, the pad beside them."""
    return {"length": 16.0, "cell": 0.02, "seed": 0, "taper": 0.3, "start_margin": 0.5, "start_end_margin": 6.0,
            "band": [{"name": "steps", "kind": "steps", "width": 3.0, "share": 1.0, "risers": [riser, riser], "tread": 0.5},
                     {"name": "pad", "kind": "flat", "width": 4.0, "share": 0.0}]}


# ------------------------------------------------------------------------------------------------ kinematics
def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _rot(axis, q):
    """Rotations (N, 3, 3) about unit axis (3,) by angles q (N,)."""
    a = np.asarray(axis, float)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(q)[:, None, None], np.cos(q)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]


class Kin:
    """Each limb's point (its foot or claw pad geom's centre) in the base frame, from its joint angles, and the inverse
    (damped least squares). The model's limb chains: bodies with identity rotations, each with one hinge at its origin
    (checked)."""

    def __init__(self, r):
        import mujoco
        m = r.model
        self.r = r
        self.chains, self.qidx, self.ends = [], [], []
        for foot in r.feet:
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, foot)
            b = m.geom_bodyid[g]
            bodies = []
            while b != 1:
                bodies.append(b)
                b = m.body_parentid[b]
            chain, idx = [], []
            for b in reversed(bodies):
                assert np.allclose(m.body_quat[b], [1, 0, 0, 0])
                js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
                assert len(js) == 1 and np.allclose(m.jnt_pos[js[0]], 0)
                chain.append((m.body_pos[b].copy(), m.jnt_axis[js[0]].copy()))
                idx.append(r.joints.index(m.joint(js[0]).name))
            self.chains.append(chain)
            self.qidx.append(np.array(idx))
            self.ends.append(m.geom_pos[g].copy())
        self.lo, self.hi = r.limits[:, 0], r.limits[:, 1]

    def fk(self, limb, q):
        """q (N, k) the limb's joint angles -> (N, 3) its point in the base frame."""
        N = q.shape[0]
        p = np.zeros((N, 3))
        R = np.tile(np.eye(3), (N, 1, 1))
        for k, (pos, axis) in enumerate(self.chains[limb]):
            p = p + R @ pos
            R = R @ _rot(axis, q[:, k])
        return p + R @ self.ends[limb]

    def ik(self, limb, target, q0, iters=6, free=None, nominal=None, mu=0.004, lam=0.004, null=0.0):
        """Joint angles (N, k) putting the limb's point at target (N, 3), from q0 (N, k): damped least squares,
        within the joints' limits; `free` the joints it may move (the rest stay at q0), `nominal` a pose it leans
        towards (weight mu) where the limb has more joints than it needs (the claws); null > 0: towards `nominal`
        in the task's null space instead (gain null per iteration), which leaves the point where it is put."""
        if np.any(np.asarray(null) > 0) and nominal is not None:
            return self._ik_null(limb, target, q0, iters, free, nominal, lam, null)
        idx = self.qidx[limb]
        lo, hi = self.lo[idx], self.hi[idx]
        q = np.clip(q0.copy(), lo, hi)
        k = q.shape[1]
        free = np.ones(k, bool) if free is None else np.asarray(free)
        for _ in range(iters):
            p = self.fk(limb, q)
            e = target - p
            J = np.zeros((q.shape[0], 3, k))
            for j in np.flatnonzero(free):
                dq = q.copy()
                dq[:, j] += 1e-4
                J[:, :, j] = (self.fk(limb, dq) - p) / 1e-4
            A = np.einsum("nij,nik->njk", J, J) + (lam ** 2) * np.eye(k)[None]
            g = np.einsum("nij,ni->nj", J, e)
            if nominal is not None:
                A = A + (mu ** 2) * np.eye(k)[None]
                g = g + (mu ** 2) * (nominal - q)
            A[:, ~free, :] = 0.0
            A[:, :, ~free] = 0.0
            A[:, ~free, ~free] = 1.0
            g[:, ~free] = 0.0
            q = np.clip(q + np.linalg.solve(A, g[..., None])[..., 0], lo, hi)
        return q


    def _ik_null(self, limb, target, q0, iters, free, nominal, lam, gain):
        idx = self.qidx[limb]
        lo, hi = self.lo[idx], self.hi[idx]
        q = np.clip(q0.copy(), lo, hi)
        k = q.shape[1]
        free = np.ones(k, bool) if free is None else np.asarray(free)
        fi = np.flatnonzero(free)
        for _ in range(iters):
            p = self.fk(limb, q)
            e = target - p
            J = np.zeros((q.shape[0], 3, len(fi)))
            for c, j in enumerate(fi):
                dq = q.copy()
                dq[:, j] += 1e-4
                J[:, :, c] = (self.fk(limb, dq) - p) / 1e-4
            JJt = np.einsum("nij,nkj->nik", J, J) + (lam ** 2) * np.eye(3)[None]
            Jp = np.einsum("nji,njk->nik", J, np.linalg.inv(JJt))              # (N, f, 3) damped pseudo-inverse
            step = np.einsum("nij,nj->ni", Jp, e)
            Nproj = np.eye(len(fi))[None] - np.einsum("nij,njk->nik", Jp, J)
            g = np.broadcast_to(np.asarray(gain, float), (q.shape[0],))[:, None]      # per world
            step = step + g * np.einsum("nij,nj->ni", Nproj, (nominal[:, fi] if nominal.shape[0] > 1 else
                                                              np.broadcast_to(nominal[:, fi], q[:, fi].shape)) - q[:, fi])
            q[:, fi] = np.clip(q[:, fi] + step, lo[fi], hi[fi])
        return q


# ------------------------------------------------------------------------------------------------ the controller
SETTLE, CYC, STAND, DONE = range(4)
PHASES = ["settle", "crawl", "stand", "done"]
# a crawl cycle's steps: the body first, so the middle feet are behind the centre of mass when the rear pair lifts
# (lifting the rear pair with the middle feet at home, the centre of mass 4 mm ahead of them, tipped it backwards)
C_BODY, C_REAR, C_MID, C_CLAWL, C_CLAWR = range(5)
CYCLE = ["body forward", "rear pair", "middle pair", "left claw", "right claw"]
# a claw step's stages
K_NONE, K_LIFT, K_FWD, K_RISER, K_OVER, K_DOWN = range(6)

DEFAULTS = dict(
    stride=0.035,         # m a crawl cycle moves the body forward
    body_v=0.05,          # m/s the body moves
    lift=0.02,            # m a swing foot lifts above where it was (or above the sensed top plus this, near the edge)
    swing_v=0.15,         # m/s a swing foot or claw moves
    down_v=0.05,          # m/s lowering a foot or claw until it touches
    claw_lift=0.015,      # m a claw lifts to step
    claw_step=0.035,      # m a claw steps forward (as far as it reaches)
    riser_v=0.05,         # m/s a blocked claw slides up the riser
    press=0.004,          # m: its target this far ahead of the claw while it slides (pressing harder pushes the body back)
    riser_max=0.16,       # m: a claw gives up sliding past this rise
    over=0.03,            # m forward past the riser's face once clear
    over_lift=0.012,      # m above the clearing height while moving over
    belly_margin=0.03,    # m: the belly this far above the sensed top once the step is known (the arms' upper links
    #                       hang about as low as the belly: at 0.015 they caught the edge)
    raise_v=0.03,         # m/s
    raise_at=0.15,        # m: raise the body once the riser is this near (base frame x)
    max_rise=0.068,       # m: the most the body is raised above standing (the legs' reach, with some to spare)
    stand_s=2.0,          # s to ease into the standing pose on the top
    max_step=0.075,       # m: the longest a leg steps (to land clear past the edge)
    past=0.03,            # m: a foot lands this far past the edge (as sensed) or
    before=0.035,         # m: this far short of it
    max_pitch=8.0,        # deg: no pair lifts while the body is pitched more than this
    arm_null=0.0,         # > 0: once the step is known, the arms lean to their climbing posture (null-space gain)
)


class Climber:
    """B worlds of the step scene with the controller's state per world (all arrays (B, ...))."""

    def __init__(self, riser=0.06, pop=1, seed=0, filt=0.3, start_gap=0.03, randomise=False):
        self.riser = riser
        self.r, self.env = setup(pop, filt, seed, task_extra={"terrain": terrain_cfg(riser)}, randomise=randomise)
        self.robot = self.env.robot                     # the robot in the scene
        r, env = self.r, self.env
        self.kin = Kin(r)
        self.probe = Probe(env)
        self.B, self.dt = pop, r.dt
        self.home = np.asarray(env.home_np, float)
        self.T = self.robot.extras["terrain"]
        import mujoco
        m = self.robot.model
        self.claw_bodies = [{mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_palm_link"),
                             mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_finger_link")} for s in ("LF", "RF")]
        self.foot_geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in r.feet]
        self.arm_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_{k}_link") for s in ("LF", "RF")
                           for k in ("shoulder", "upper_arm", "forearm")]
        # standing at the start: the claw pads' front start_gap before the riser (its foot at x = -0.02), facing +x
        q = r.settled_qpos.copy()
        b = r.base_qpos
        d = mujoco.MjData(self.robot.model)
        d.qpos[:r.model.nq] = r.settled_qpos
        mujoco.mj_kinematics(self.robot.model, d)
        pad_front = max(d.geom_xpos[self.foot_geoms[2]][0], d.geom_xpos[self.foot_geoms[5]][0]) + 0.011
        q[b] = -0.02 - start_gap - pad_front
        q[b + 1] = BAND_Y
        self.start_x = q[b]
        env.reset()
        env.reset_to(np.tile(q, (pop, 1)))
        for _ in range(int(0.5 / self.dt)):
            env.step(np.zeros((pop, r.n)))
        self.start = exact_snapshot(env, 0)
        self.h0 = r.home_height
        self.home_pts = self.limb_points(np.tile(self.home, (1, 1)))[0]
        # the arms' posture while climbing (their spare joint): the one that keeps the shoulder, upper arm and forearm
        # highest with the claw pad on a 9 cm top 18.5 cm ahead (a kinematic search, 2026-10-22: their lowest point
        # 49 mm below the base against 58 mm in the standing pose), the right arm mirrored
        left = np.array([-1.29, -0.02, 1.279, -1.959, 0.0])
        self.arm_climb = {CLAWS[0]: left, CLAWS[1]: left * np.array([-1.0, 1.0, -1.0, -1.0, -1.0])}

    # ---- sensing
    def limb_points(self, q=None):
        """(B, 6, 3) each limb's point in the base frame, from the joint angles (measured, or q)."""
        q = np.asarray(self.env.sim.joint_pos) if q is None else q
        return np.stack([self.kin.fk(l, q[:, self.kin.qidx[l]]) for l in range(6)], 1)

    def claw_contacts(self):
        """(B, 2) blocked by a riser (a contact pushing the claw back: normal mostly horizontal), (B, 2) held up, and
        (B, 2, 3) the highest point (base frame) where the riser pushes it (nan without one)."""
        B = self.B
        riser, up = np.zeros((B, 2), bool), np.zeros((B, 2), bool)
        pt = np.full((B, 2, 3), np.nan)
        pos_b, quat = np.asarray(self.env.sim.base_pos), np.asarray(self.env.sim.base_quat)
        for w in range(B):
            rg, _, pos, n = self.probe.contacts(w)
            if not len(rg):
                continue
            body = self.probe.geom_body[rg]
            Rw = _quat_mat(quat[w])
            for c in range(2):
                sel = np.isin(body, list(self.claw_bodies[c]))
                if sel.any():
                    r_ = sel & (n[:, 2] < 0.6)
                    riser[w, c] = bool(r_.any())
                    up[w, c] = bool((sel & (n[:, 2] >= 0.6)).any())
                    if r_.any():
                        pb = (pos[r_] - pos_b[w]) @ Rw              # world -> base frame
                        pt[w, c] = pb[np.argmax(pb[:, 2])]
        return riser, up, pt

    def arm_touch(self):
        """(B,) a shoulder, upper arm or forearm touching the ground."""
        B = self.B
        out = np.zeros(B, bool)
        for w in range(B):
            rg = self.probe.contacts(w)[0]
            if len(rg):
                out[w] = bool(np.isin(self.probe.geom_body[rg], self.arm_bodies).any())
        return out

    def touch(self):
        return np.asarray(self.env.sim.touch_peak) > 0.3

    # ---- the controller's state
    def reset_ctrl(self, params=None):
        B = self.B
        self.p = {k: np.full(B, float(v)) for k, v in DEFAULTS.items()}
        for k, v in (params or {}).items():
            self.p[k] = np.broadcast_to(np.asarray(v, float), (B,)).copy()
        self.q_cmd = np.tile(self.home, (B, 1))
        self.tgt = np.tile(self.home_pts, (B, 1, 1))
        self.stance = np.ones((B, 6), bool)
        self.phase = np.full(B, SETTLE)
        self.t_phase = np.zeros(B)
        self.cyc = np.full(B, C_BODY)
        self.cyc_n = np.zeros(B, int)
        self.sw = np.zeros((B, 6), int)                  # a leg swing's stage: 0 none, 1 lift, 2 move, 3 lower
        self.sw_goal = np.zeros((B, 6, 3))
        self.sw_t = np.zeros((B, 6))
        self.started = np.zeros((B, 5), bool)            # a crawl step has started its swing
        self.moved = np.zeros(B)
        self.kst = np.zeros((B, 2), int)                 # each claw's step stage (K_*)
        self.k_free = np.zeros((B, 2), int)              # control steps a sliding claw has been free of the riser
        self.k_goal = np.zeros((B, 2, 3))
        self.k_t = np.zeros((B, 2))
        self.riser_x = np.full((B, 2), np.nan)           # where the riser blocked a claw (base frame x)
        self.riser_top = np.full((B, 2), np.nan)         # the highest point it pushed the claw back at (base frame z)
        self.riser_edge = np.full((B, 2), np.nan)        # ... and its x there
        self.edge_set = np.zeros(B, bool)                # the edge placed from a claw that cleared it
        self.top_z = np.full(B, np.nan)                  # the step's top as the claws found it (base frame z, body at its start height)
        self.floor_z = np.full(B, np.nan)                # the toes' points on the floor at the start (base frame z)
        self.step_h = np.full(B, np.nan)                 # the step's height as sensed
        self.edge_x = np.full(B, np.nan)                 # the riser's x in the base frame (moves with the body)
        self.level = np.zeros((B, 6), bool)              # each limb on the top (as sensed)
        self.body_z = np.zeros(B)                        # the body's commanded rise above its start (m)
        self.felt = np.zeros(B, bool)
        self.moved_real = np.zeros(B)                    # the body's travel by odometry (m)
        self.margin = np.zeros(B)                        # extra belly clearance added when an arm touched the ground
        self._prev_pts, self._prev_stance = None, None
        self.restep = np.zeros((B, 6), int)
        self.q_stand = np.tile(self.home, (B, 1))
        self.q_override = np.full((B, self.r.n), np.nan)
        self.log = [[] for _ in range(B)]
        self.events = {}

    def note(self, sel, what):
        for w in np.flatnonzero(sel):
            self.log[w].append((what, round(float(self.t_all), 2)))

    def _set_phase(self, sel, ph):
        sel = sel & (self.phase != ph)
        self.note(sel, PHASES[ph])
        self.phase = np.where(sel, ph, self.phase)
        self.t_phase = np.where(sel, 0.0, self.t_phase)

    def body_shift(self, sel, dx, dz):
        """Move the body dx forward and dz up (base frame) in the worlds sel: every stance limb's target the other way."""
        st = self.stance & sel[:, None]
        self.tgt[..., 0] -= np.where(st, dx[:, None], 0.0)
        self.tgt[..., 2] -= np.where(st, dz[:, None], 0.0)
        # a claw on its way keeps its goal in the world too
        for c in range(2):
            mv = sel & (self.kst[:, c] != K_NONE)
            self.k_goal[mv, c, 0] -= dx[mv]
            self.k_goal[mv, c, 2] -= dz[mv]
            self.riser_x[mv, c] -= dx[mv]
        self.sw_goal[..., 0] -= np.where(sel[:, None] & (self.sw > 0), dx[:, None], 0.0)
        self.sw_goal[..., 2] -= np.where(sel[:, None] & (self.sw > 0), dz[:, None], 0.0)
        self.body_z += np.where(sel, dz, 0.0)          # (the commanded rise; where the edge is comes from odometry)

    def top_b(self):
        """The step's top in the base frame now (z), as sensed: from the limbs standing on it, or from those on the floor
        plus the sensed height (nan before the step is known)."""
        pts = self._pts
        on_top = self.stance & self.level
        on_floor = self.stance & ~self.level
        nt, nf = on_top.sum(1), on_floor.sum(1)
        top = np.where(nt > 0, ((pts[..., 2] - 0.0085) * on_top).sum(1) / np.maximum(nt, 1), np.nan)
        floor = np.where(nf > 0, ((pts[..., 2] - 0.009) * on_floor).sum(1) / np.maximum(nf, 1), np.nan)
        return np.where(nt > 0, top, floor + self.step_h)

    def odometry(self, pts):
        """How far the body really moved forward since the last control step, from the stance feet (legged odometry):
        moves where the riser is in the base frame by it."""
        if self._prev_pts is not None:
            both = self.stance & self._prev_stance
            both[:, CLAWS] = False
            n = both.sum(1)
            dx = -((pts[..., 0] - self._prev_pts[..., 0]) * both).sum(1) / np.maximum(n, 1)
            self.edge_x -= np.where(n > 0, dx, 0.0)
            self.moved_real += np.where(n > 0, dx, 0.0)
        self._prev_pts, self._prev_stance = pts.copy(), self.stance.copy()

    def up_height(self, pts):
        """(B, 6) each limb's point's height along the vertical (from the IMU's gravity) above the base."""
        g = np.asarray(self.env.gravity)                 # unit gravity in the base frame
        return -(pts * g[:, None, :]).sum(2)

    def reachable(self, l, x, y, z):
        """(B,) whether limb l's point can be put at (x, y, z) (base frame; nan z: not known yet) within 6 mm."""
        idx = self.kin.qidx[l]
        z = np.where(np.isnan(z), self.tgt[:, l, 2], z)
        tgt = np.stack([x, y, z], 1)
        q = self.kin.ik(l, tgt, self.q_cmd[:, idx], iters=12)
        return np.linalg.norm(self.kin.fk(l, q) - tgt, axis=1) < 0.006

    def height_above_floor(self, pts, l):
        """(B,) limb l's height along the vertical above the stance legs on the floor (nan if none)."""
        hv = self.up_height(pts)
        floor = self.stance & ~self.level
        floor[:, l] = False
        floor[:, CLAWS] = False
        nf = floor.sum(1)
        return np.where(nf > 0, hv[:, l] - (hv * floor).sum(1) / np.maximum(nf, 1), np.nan)

    def landed_on_top(self, sel, l, pts):
        """Whether limb l, just landed, is on the step's top (worlds sel): its height along the vertical against the
        stance limbs already known to be on the floor (or, if none, on the top), by half the sensed step height."""
        hv = self.up_height(pts)
        h = np.nan_to_num(self.step_h, nan=1.0)
        others = self.stance.copy()
        others[:, l] = False
        on_floor = others & ~self.level
        on_top = others & self.level
        nf, nt = on_floor.sum(1), on_top.sum(1)
        floor_v = np.where(nf > 0, (hv * on_floor).sum(1) / np.maximum(nf, 1), np.nan)
        top_v = np.where(nt > 0, (hv * on_top).sum(1) / np.maximum(nt, 1), np.nan)
        by_floor = hv[:, l] - floor_v > 0.5 * h
        by_top = top_v - hv[:, l] < 0.5 * h
        res = np.where(nf > 0, by_floor, np.where(nt > 0, by_top, False))
        return res[sel]

    # ---- leg swings
    def start_swing(self, sel, l, dx, lift_to):
        s = sel & (self.sw[:, l] == 0)
        self.stance[s, l] = False
        self.sw[s, l] = 1
        self.sw_goal[s, l] = self.tgt[s, l]
        self.sw_goal[s, l, 0] += dx[s]
        self.sw_goal[s, l, 2] = lift_to[s]

    def run_swings(self, touch, pts):
        dt, v, dv = self.dt, self.p["swing_v"], self.p["down_v"]
        for l in LEGS:
            s1 = self.sw[:, l] == 1
            dz = np.clip(self.sw_goal[:, l, 2] - self.tgt[:, l, 2], -v * dt, v * dt)
            self.tgt[s1, l, 2] += dz[s1]
            self.sw[s1 & (np.abs(self.sw_goal[:, l, 2] - self.tgt[:, l, 2]) < 1e-4), l] = 2
            s2 = self.sw[:, l] == 2
            d = self.sw_goal[:, l, :2] - self.tgt[:, l, :2]
            n = np.linalg.norm(d, axis=1)
            step = np.minimum(n, v * dt) / np.maximum(n, 1e-9)
            self.tgt[s2, l, :2] += (d * step[:, None])[s2]
            there = s2 & (n < 1e-4)
            self.sw[there, l] = 3
            self.sw_t[there, l] = 0.0
            s3 = self.sw[:, l] == 3
            self.sw_t[s3, l] += dt
            self.tgt[s3, l, 2] -= (dv * dt)[s3]
            hit = s3 & ((touch[:, l] & (self.sw_t[:, l] > 0.06)) | (self.sw_t[:, l] > 2.5))
            if hit.any():
                self.tgt[hit, l] = pts[hit, l] - np.array([0, 0, 0.002])   # pressed 2 mm into what it found
                self.stance[hit, l] = True
                self.sw[hit, l] = 0
                self.level[hit, l] = self.landed_on_top(hit, l, pts)
                # landed part-way up (on the riser's slope): it has found the edge; step it again, further
                rel = self.height_above_floor(pts, l)
                slope = hit & ~np.isnan(self.step_h) & (rel > 0.2 * self.step_h) & (rel < 0.8 * self.step_h) & \
                    (self.restep[:, l] < 2)
                if slope.any():
                    self.edge_x[slope] = pts[slope, l, 0] + 0.01
                    self.restep[slope, l] += 1
                    self.note(slope, f"{LIMBS[l]} on the riser's slope: again")
                    top = self.top_b() + 0.009 + self.p["lift"]
                    self.start_swing(slope, l, self.p["past"] + 0.005, np.maximum(top, self.tgt[:, l, 2] + self.p["lift"]))
                    hit = hit & ~slope
                # where it landed says where the edge is: behind a foot on the top, ahead of one on the floor
                known = hit & ~np.isnan(self.edge_x)
                top = known & self.level[:, l]
                self.edge_x[top] = np.minimum(self.edge_x[top], pts[top, l, 0] - 0.012)
                low = known & ~self.level[:, l]
                self.edge_x[low] = np.maximum(self.edge_x[low], pts[low, l, 0] + 0.012)
                for w in np.flatnonzero(hit):
                    self.log[w].append((f"{LIMBS[l]} down on the {'top' if self.level[w, l] else 'floor'}", round(float(self.t_all), 2)))

    # ---- claw steps (and feeling the step with them)
    def start_claw(self, sel, c):
        l = CLAWS[c]
        s = sel & (self.kst[:, c] == K_NONE)
        self.stance[s, l] = False
        self.kst[s, c] = K_LIFT
        self.k_t[s, c] = 0.0
        self.k_goal[s, c] = self.tgt[s, l]
        known = ~np.isnan(self.step_h)
        # once the step is known: lift above the top if the claw's next place is past the edge
        lift_to = self.tgt[:, l, 2] + self.p["claw_lift"]
        past = known & (self.tgt[:, l, 0] + self.p["claw_step"] > self.edge_x - 0.01)
        lift_to = np.where(past, np.maximum(lift_to, self.top_b() + 0.008 + self.p["over_lift"]), lift_to)
        self.k_goal[s, c, 2] = lift_to[s]
        self.k_goal[s, c, 0] = self.tgt[s, l, 0] + self.p["claw_step"][s]

    def run_claws(self, touch, pts, riser, up, rpt):
        p, dt = self.p, self.dt
        for c, l in enumerate(CLAWS):
            self.k_t[:, c] += dt
            a = self.kst[:, c] == K_LIFT
            dz = np.clip(self.k_goal[:, c, 2] - self.tgt[:, l, 2], -p["swing_v"] * dt, p["swing_v"] * dt)
            self.tgt[a, l, 2] += dz[a]
            self.kst[a & (np.abs(self.k_goal[:, c, 2] - self.tgt[:, l, 2]) < 1e-4), c] = K_FWD
            # blocked by the riser going forward or coming down (onto its slope): feel it, slide up it
            feel = ((self.kst[:, c] == K_FWD) | (self.kst[:, c] == K_DOWN) | (self.kst[:, c] == K_OVER)) & riser[:, c]
            if feel.any():
                self.kst[feel, c] = K_RISER
                self.k_t[feel, c] = 0.0
                self.k_free[feel, c] = 0
                self.riser_top[feel, c] = rpt[feel, c, 2]
                self.riser_x[feel, c] = rpt[feel, c, 0]
                first = feel & np.isnan(self.edge_x)
                self.edge_x[first] = rpt[first, c, 0]
                self.note(feel & ~self.felt, f"{LIMBS[l]} felt the riser")
                self.felt |= feel
            a = self.kst[:, c] == K_FWD                          # forward, unless out of reach
            far = a & ((self.tgt[:, l, 0] - pts[:, l, 0]) > 0.015)
            dx = np.clip(self.k_goal[:, c, 0] - self.tgt[:, l, 0], 0, p["swing_v"] * dt)
            go = a & ~far
            self.tgt[go, l, 0] += dx[go]
            arrived = go & (np.abs(self.k_goal[:, c, 0] - self.tgt[:, l, 0]) < 1e-4)
            self.tgt[far, l, 0] = pts[far, l, 0]
            self.kst[arrived | far, c] = K_DOWN
            self.k_t[arrived | far, c] = 0.0
            a = self.kst[:, c] == K_RISER                        # slide up, pressing forward, until free of the riser
            if a.any():
                # (the terrain's riser is a slope over one 2 cm cell: the claw moves forward as it slides up it)
                hit = a & riser[:, c]
                higher = hit & ~(rpt[:, c, 2] <= self.riser_top[:, c])      # (nan-safe: a first contact counts)
                self.riser_top[higher, c] = rpt[higher, c, 2]
                self.riser_edge[higher, c] = rpt[higher, c, 0]             # the riser's x where it is highest: its edge
                self.k_free[:, c] = np.where(a & ~riser[:, c], self.k_free[:, c] + 1, 0)
                self.tgt[a, l, 0] = pts[a, l, 0] + p["press"][a]
                self.tgt[a, l, 2] += (p["riser_v"] * dt)[a]
                past = a & (self.k_free[:, c] >= 3)
                if past.any():
                    # the step's top: the highest point the riser pushed the claw back at (base frame, body at its start)
                    top = self.riser_top[past, c] + self.body_z[past]
                    known = ~np.isnan(self.top_z[past])
                    self.top_z[past] = np.where(known, np.fmax(self.top_z[past], top), top)
                    self.step_h[past] = self.top_z[past] - (self.floor_z[past] - 0.009)
                    self.note(past, f"{LIMBS[l]} over the edge")
                    first = past & ~self.edge_set
                    self.edge_x[first] = self.riser_edge[first, c]
                    self.edge_set |= past
                    lift = self.top_b() + 0.008 + p["over_lift"]
                    self.tgt[past, l, 2] = np.maximum(self.tgt[past, l, 2], lift[past])
                    self.k_goal[past, c, 0] = np.maximum(pts[past, l, 0], self.riser_x[past, c]) + p["over"][past]
                    self.kst[past, c] = K_OVER
                    self.k_t[past, c] = 0.0
                give_up = a & ~past & (self.k_t[:, c] * p["riser_v"] > p["riser_max"])
                self.tgt[give_up, l] = pts[give_up, l]
                self.kst[give_up, c] = K_DOWN
            a = self.kst[:, c] == K_OVER
            if a.any():
                far = a & ((self.tgt[:, l, 0] - pts[:, l, 0]) > 0.015)
                go = a & ~far
                self.tgt[go, l, 0] = np.minimum(self.tgt[go, l, 0] + (p["swing_v"] * dt)[go], self.k_goal[go, c, 0])
                there = a & ((np.abs(self.k_goal[:, c, 0] - self.tgt[:, l, 0]) < 1e-4) | far)
                self.kst[there, c] = K_DOWN
                self.k_t[there, c] = 0.0
            a = self.kst[:, c] == K_DOWN                         # lower until it touches or is held up
            if a.any():
                self.tgt[a, l, 2] -= (p["down_v"] * dt)[a]
                hit = a & ((touch[:, l] | up[:, c]) & (self.k_t[:, c] > 0.06) | (self.k_t[:, c] > 3.0))
                self.tgt[hit, l] = pts[hit, l] - np.array([0, 0, 0.003])
                self.stance[hit, l] = True
                self.kst[hit, c] = K_NONE
                self.level[hit, l] = self.landed_on_top(hit, l, pts)
                # a claw resting on the top measures the step directly: its height along the vertical above the legs
                # still on the floor (better than where the riser last pushed it back, which a palm rubbing the edge
                # overstates)
                top = hit & self.level[:, l]
                if top.any():
                    hv = self.up_height(pts)
                    floor = self.stance & ~self.level
                    floor[:, CLAWS] = False
                    nf = floor.sum(1)
                    fv = (hv * floor).sum(1) / np.maximum(nf, 1)
                    meas = top & (nf >= 2)
                    h = (hv[:, l] - 0.0085) - (fv - 0.009)
                    self.step_h[meas] = h[meas]
                for w in np.flatnonzero(hit):
                    self.log[w].append((f"{LIMBS[l]} down on the {'top' if self.level[w, l] else 'floor'}", round(float(self.t_all), 2)))

    # ---- one control step
    def control(self):
        p, dt, B = self.p, self.dt, self.B
        self.t_phase += dt
        riser, up, rpt = self.claw_contacts()
        touch = self.touch()
        pts = self.limb_points()
        self._pts = pts
        self.odometry(pts)
        # an arm's upper links on the ground (the body too low over the edge): more belly clearance
        arm_hit = self.arm_touch()
        self.margin = np.where(arm_hit & ~np.isnan(self.step_h), np.minimum(self.margin + 0.0005, 0.03), self.margin)
        s = self.phase == SETTLE
        if s.any():
            self.floor_z = np.where(s, pts[:, LEGS, 2].mean(1), self.floor_z)
            self._set_phase(s & (self.t_phase >= 0.3), CYC)
        s = self.phase == CYC
        if s.any():
            self.crawl(s)
        s = self.phase == STAND
        if s.any():
            self.stand(s)
        self.run_swings(touch, pts)
        self.run_claws(touch, pts, riser, up, rpt)
        # level the body (gravity in the base frame: x < 0 nose up, y < 0 left side up; a stance target raised shortens
        # that leg)
        g = np.asarray(self.env.gravity)
        corr = -np.clip(0.5 * g[:, 0], -0.003, 0.003)[:, None] * self.tgt[..., 0] / 0.1
        corr -= np.clip(0.5 * g[:, 1], -0.003, 0.003)[:, None] * self.tgt[..., 1] / 0.1
        self.tgt[..., 2] += np.where(self.stance & (self.phase >= CYC)[:, None], corr * 0.2, 0.0)
        known = ~np.isnan(self.step_h)
        for l in range(6):
            idx = self.kin.qidx[l]
            arm = l in CLAWS
            if not arm:
                self.q_cmd[:, idx] = self.kin.ik(l, self.tgt[:, l], self.q_cmd[:, idx], iters=4)
                continue
            free = np.array([True, True, True, True, False])
            qn = np.where(known[:, None] & (p["arm_null"] > 0)[:, None], self.arm_climb[l], self.home[idx])
            q_home = self.kin.ik(l, self.tgt[:, l], self.q_cmd[:, idx], iters=4, free=free, nominal=self.home[idx][None])
            if (known & (p["arm_null"] > 0)).any():
                q_null = self.kin.ik(l, self.tgt[:, l], self.q_cmd[:, idx], iters=4, free=free, nominal=qn,
                                     null=p["arm_null"])                     # (each world its own gain)
                self.q_cmd[:, idx] = np.where((known & (p["arm_null"] > 0))[:, None], q_null, q_home)
            else:
                self.q_cmd[:, idx] = q_home
        held = (self.phase >= STAND)
        if held.any():
            self.q_cmd[held] = np.where(np.isnan(self.q_override[held]), self.q_cmd[held], self.q_override[held])
        return self.q_cmd

    def crawl(self, s):
        p, dt, B = self.p, self.dt, self.B
        known = ~np.isnan(self.step_h)
        # the body up, once the step is known and its riser near: the belly (0.0415 below the base) clear of the sensed
        # top by belly_margin (more if an arm has touched the ground)
        short = np.nan_to_num(self.top_b() + 0.0415 + p["belly_margin"] + self.margin, nan=-1.0)   # m too low
        rise = s & known & (self.edge_x < p["raise_at"]) & (short > 1e-3) & (self.body_z < p["max_rise"]) & \
            (self.sw == 0).all(1) & (self.kst == K_NONE).all(1)
        if rise.any():
            dz = np.where(rise, np.minimum(p["raise_v"] * dt, short), 0.0)
            self.body_shift(rise, np.zeros(B), dz)
        c = self.cyc
        pitch = np.degrees(np.arcsin(np.clip(-np.asarray(self.env.gravity)[:, 0], -1, 1)))
        for step, pair in ((C_REAR, REAR), (C_MID, MID)):
            a = s & (c == step)
            new = a & ~self.started[:, step] & (self.sw[:, pair] == 0).all(1) & (np.abs(pitch) < p["max_pitch"])
            for l in pair:
                # the foothold clear of the edge (the riser and a margin either side): past it if the leg reaches,
                # else short of it
                x0 = self.tgt[:, l, 0]
                x1 = x0 + p["stride"]
                e = np.nan_to_num(self.edge_x, nan=1e3)
                # (the terrain's riser is a slope from e - 0.02 to e: the edge, e, as the claws and feet found it)
                bad = known & ~self.level[:, l] & (x1 > e - p["before"]) & (x1 < e + p["past"] - 0.005)
                long = e + p["past"]
                ok = (long - x0 <= p["max_step"]) & self.reachable(l, long, self.tgt[:, l, 1], self.top_b() + 0.009)
                x1 = np.where(bad, np.where(ok, long, np.minimum(x1, e - p["before"])), x1)
                near = known & (x1 > e - 0.035) & ~self.level[:, l]
                lift_to = self.tgt[:, l, 2] + p["lift"]
                lift_to = np.where(near, np.maximum(lift_to, self.top_b() + 0.009 + p["lift"]), lift_to)
                self.start_swing(new, l, x1 - x0, lift_to)
            self.started[new, step] = True
            fin = a & self.started[:, step] & (self.sw[:, pair] == 0).all(1)
            self.started[fin, step] = False
            self.cyc[fin] += 1
        a = s & (c == C_BODY) & ~rise
        if a.any():
            d = np.where(a, np.minimum(p["body_v"] * dt, np.maximum(p["stride"] - self.moved, 0.0)), 0.0)
            self.body_shift(a, d, np.zeros(B))
            self.moved += d
            done = a & (self.moved >= p["stride"] - 1e-6)
            self.moved[done] = 0.0
            self.cyc[done] += 1
        for step, ci in ((C_CLAWL, 0), (C_CLAWR, 1)):
            a = s & (c == step)
            new = a & ~self.started[:, step] & (self.kst[:, ci] == K_NONE)
            self.start_claw(new, ci)
            self.started[new, step] = True
            fin = a & self.started[:, step] & (self.kst[:, ci] == K_NONE)
            self.started[fin, step] = False
            self.cyc[fin] += 1
        wrap = s & (self.cyc > C_CLAWR)
        self.cyc[wrap] = C_BODY
        self.cyc_n[wrap] += 1
        self._set_phase(s & self.level[:, LEGS].all(1) & (self.sw == 0).all(1) & (self.kst == K_NONE).all(1), STAND)
        self._set_phase(s & (self.cyc_n > 16), DONE)

    def stand(self, s):
        """On the top: the joints eased from where they are to the standing pose over stand_s, then held (no inverse
        kinematics: the standing pose's own angles, so the motion ends exactly as robogym's standing start begins)."""
        new = s & (self.t_phase <= self.dt + 1e-9)
        self.q_stand[new] = self.q_cmd[new]
        a = np.clip(self.t_phase / self.p["stand_s"], 0.0, 1.0)[:, None]
        self.q_override = np.where(s[:, None], self.q_stand + (self.home - self.q_stand) * a, np.nan)
        self._set_phase(s & (self.t_phase > self.p["stand_s"] + 1.0), DONE)

    # ---- running
    def run(self, seconds, params=None, record=False, start=None):
        exact_restore(self.env, start or self.start)
        self.reset_ctrl(params)
        self.t_all = 0.0
        rows = []
        for k in range(int(seconds / self.dt)):
            q = self.control()
            self.env.step(np.clip(q - self.home, -8, 8))
            self.t_all += self.dt
            if record:
                rows.append(np.asarray(self.env.sim.qpos)[0, :self.r.model.nq].copy())
            if (self.phase == DONE).all():
                break
        return rows

    def outcome(self):
        """(B,) by the truth (the terrain under the feet, not the robot's belief): every foot and claw pad on the top,
        upright, and nothing but feet and claw pads on the ground."""
        from robogym.xp import NumpyXP
        fp = np.asarray(self.env.foot_pos)
        g = self.T.height_at(NumpyXP(), fp.reshape(-1, 3)[:, :2]).reshape(fp.shape[:2])
        up = (g > 0.8 * self.riser).all(1)
        gu = np.asarray(self.env.gravity)
        upright = gu[:, 2] < -0.95
        _, _, bodies = self.probe.touching()
        allowed = sorted({int(self.probe.geom_body[k]) for k in self.probe.feet} | set().union(*self.claw_bodies))
        nf = bodies.copy()
        nf[:, allowed] = False                       # feet, and the claws (pads, palms, fingers)
        return up & upright & ~nf.any(1), up

    def report(self, w=0):
        b = np.asarray(self.env.sim.base_pos)[w]
        fp = np.asarray(self.env.foot_pos)[w]
        from robogym.xp import NumpyXP
        ground = self.T.height_at(NumpyXP(), fp[:, :2])
        return {"phase": PHASES[self.phase[w]], "cycles": int(self.cyc_n[w]), "log": self.log[w],
                "sensed_step_mm": None if np.isnan(self.step_h[w]) else round(float(self.step_h[w]) * 1000, 1),
                "base_x": round(float(b[0]), 3), "base_z": round(float(b[2]), 3),
                "feet_ground_mm": dict(zip(LIMBS, (ground * 1000).round(0).tolist())),
                "tilt_deg": round(float(np.degrees(np.arccos(np.clip(-np.asarray(self.env.gravity)[w, 2], -1, 1)))), 1)}


# ------------------------------------------------------------------------------------------------ the stage search
# Each stage ends on what has happened (judged by the truth: the terrain under the feet, the base's place), and is
# tuned by a cross-entropy search over the controller's settings, every world starting from the exact state (the sim's
# and the controller's) the best of the stage before ended in (flip_search.py's method).
RANGES = dict(stride=(0.02, 0.05), body_v=(0.03, 0.08), lift=(0.01, 0.04), swing_v=(0.08, 0.25), down_v=(0.03, 0.08),
              claw_lift=(0.008, 0.03), claw_step=(0.02, 0.06), riser_v=(0.03, 0.08), press=(0.002, 0.008),
              over=(0.02, 0.05), over_lift=(0.005, 0.02), belly_margin=(0.005, 0.04), raise_v=(0.02, 0.06),
              raise_at=(0.10, 0.20), max_rise=(0.05, 0.07), max_step=(0.05, 0.09), past=(0.015, 0.045),
              before=(0.02, 0.05), max_pitch=(4.0, 15.0), arm_null=(0.0, 0.5))
KEYS = list(RANGES)


def stage_state(C):
    """(B, 6) the ground's height under each foot and claw pad (truth), and (B,) the base's x."""
    from robogym.xp import NumpyXP
    fp = np.asarray(C.env.foot_pos)
    g = C.T.height_at(NumpyXP(), fp.reshape(-1, 3)[:, :2]).reshape(fp.shape[:2])
    return g, np.asarray(C.env.sim.base_pos)[:, 0]


STAGES = [  # name, done(C, g, x) -> (B,), progress(C, g, x) -> (B,) in [0, 1], time limit (s)
    ("claws on the top", lambda C, g, x: (g[:, CLAWS] > 0.8 * C.riser).all(1),
     lambda C, g, x: (g[:, CLAWS] / C.riser).clip(0, 1).mean(1), 20.0),
    ("body over the edge", lambda C, g, x: x > 0.0,
     lambda C, g, x: ((x - C.start_x) / -C.start_x).clip(0, 1), 40.0),
    ("middle legs up", lambda C, g, x: (g[:, MID] > 0.8 * C.riser).all(1),
     lambda C, g, x: (g[:, MID] / C.riser).clip(0, 1).mean(1), 30.0),
    ("rear legs up", lambda C, g, x: (g[:, LEGS] > 0.8 * C.riser).all(1),
     lambda C, g, x: (g[:, LEGS] / C.riser).clip(0, 1).mean(1), 30.0),
    ("standing on the top", lambda C, g, x: C.outcome()[0] & (C.phase == DONE),
     lambda C, g, x: (g[:, LEGS] / C.riser).clip(0, 1).mean(1), 15.0),
]


def ctrl_snapshot(C, w):
    """The controller's state of world w (every per-world array, its settings and log)."""
    import copy
    out = {}
    for k, v in C.__dict__.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == C.B and k not in ("home_pts",):
            out[k] = v[w].copy()
    out["p"] = {k: float(v[w]) for k, v in C.p.items()}
    out["log"] = copy.deepcopy(C.log[w])
    out["_prev_pts"] = None if C._prev_pts is None else C._prev_pts[w].copy()
    out["_prev_stance"] = None if C._prev_stance is None else C._prev_stance[w].copy()
    out["t_all"] = C.t_all
    return out


def ctrl_restore(C, snap, params=None):
    """Every world to the controller state snap, with settings params (dict of (B,) arrays) laid over its own."""
    for k, v in snap.items():
        if k in ("p", "log", "_prev_pts", "_prev_stance", "t_all"):
            continue
        setattr(C, k, np.repeat(np.asarray(v)[None], C.B, 0))
    C.p = {k: np.full(C.B, v) for k, v in snap["p"].items()}
    for k, v in (params or {}).items():
        C.p[k] = np.asarray(v, float)
    C.log = [list(snap["log"]) for _ in range(C.B)]
    C._prev_pts = None if snap["_prev_pts"] is None else np.repeat(snap["_prev_pts"][None], C.B, 0)
    C._prev_stance = None if snap["_prev_stance"] is None else np.repeat(snap["_prev_stance"][None], C.B, 0)
    C.t_all = snap["t_all"]


def run_stage(C, stage, start, params, snap_world=None):
    """Every world from start (an exact sim snapshot and a controller snapshot) with its own settings, until the stage
    is done or its time is up: (done (B,), when (B,), progress (B,), upright (B,), and an exact snapshot of world
    snap_world when it is done)."""
    name, done_fn, prog_fn, limit = stage
    exact_restore(C.env, start["sim"])
    ctrl_restore(C, start["ctrl"], params)
    B = C.B
    done, when = np.zeros(B, bool), np.full(B, np.nan)
    best_prog = np.zeros(B)
    snap = None
    for k in range(int(limit / C.dt)):
        q = C.control()
        C.env.step(np.clip(q - C.home, -8, 8))
        C.t_all += C.dt
        g, x = stage_state(C)
        upright = np.asarray(C.env.gravity)[:, 2] < -0.9
        d = done_fn(C, g, x) & upright
        new = d & ~done
        when[new] = C.t_all
        done |= d
        best_prog = np.maximum(best_prog, np.where(upright, prog_fn(C, g, x), 0.0))
        if snap_world is not None and new[snap_world] and snap is None:
            snap = {"sim": exact_snapshot(C.env, snap_world), "ctrl": ctrl_snapshot(C, snap_world)}
        if done.all() or (snap_world is not None and snap is not None):
            break
    return done, when, best_prog, snap


def search(riser_mm=90, iterations=12, pop=32, from_stage=0, seed=0, base_params=None):
    riser = riser_mm / 1000.0
    rng = np.random.default_rng(seed)
    C = Climber(riser, pop=pop)
    lo = np.array([RANGES[k][0] for k in KEYS])
    hi = np.array([RANGES[k][1] for k in KEYS])
    base = {**DEFAULTS, **(base_params or {})}
    C.reset_ctrl({k: np.full(pop, v) for k, v in base.items()})
    C.t_all = 0.0
    start = {"sim": C.start, "ctrl": ctrl_snapshot(C, 0)}
    out = {"riser_mm": riser_mm, "population": pop, "iterations": iterations, "base_params": base, "stages": []}
    best_params = dict(base)
    t0 = time.time()
    for si, stage in enumerate(STAGES):
        name, _, _, limit = stage
        if si < from_stage:                              # stages that work with the base settings: run them once
            P = {k: np.full(pop, best_params[k]) for k in KEYS}
            done, when, prog, snap = run_stage(C, stage, start, P, snap_world=0)
            print(f"{name}: with the base settings {'done at %.1f s' % when[0] if done[0] else 'NOT done'}", flush=True)
            out["stages"].append({"stage": name, "searched": False, "done": bool(done[0]),
                                  "at_s": None if np.isnan(when[0]) else round(float(when[0]), 2)})
            if not done[0]:
                break
            start = snap
            continue
        mean = np.array([(best_params[k] - RANGES[k][0]) / (RANGES[k][1] - RANGES[k][0]) for k in KEYS]).clip(0, 1)
        std = np.full(len(KEYS), 0.25)
        top = None
        for it in range(iterations):
            U = np.clip(mean + std * rng.standard_normal((pop, len(KEYS))), 0, 1)
            if top is not None:
                U[0] = top[0]
            else:
                U[0] = mean
            P = {k: lo[j] + U[:, j] * (hi[j] - lo[j]) for j, k in enumerate(KEYS)}
            done, when, prog, _ = run_stage(C, stage, start, P)
            score = np.where(done, 100.0 + (limit - np.nan_to_num(when)), 50.0 * prog)
            order = np.argsort(-score)
            if top is None or score[order[0]] >= top[1]:
                i = order[0]
                top = (U[i].copy(), float(score[i]), bool(done[i]), float(when[i]), float(prog[i]))
            elite = U[order[:6]]
            mean, std = elite.mean(0), np.maximum(elite.std(0), 0.03)
            print(f"{name}, iteration {it + 1}: {int(done.sum())}/{pop} done; best {'done at %.1f s' % top[3] if top[2] else 'progress %.2f' % top[4]}"
                  f" ({time.time() - t0:.0f} s)", flush=True)
            if top[2] and it >= 3:
                break
        best_params = {k: float(lo[j] + top[0][j] * (hi[j] - lo[j])) for j, k in enumerate(KEYS)}
        rec = {"stage": name, "searched": True, "done": top[2], "at_s": None if not top[2] else round(top[3], 2),
               "progress": round(top[4], 3), "params": dict(best_params)}            # (full precision: a replay needs it)
        out["stages"].append(rec)
        if not top[2]:
            print(f"stuck at: {name} (best progress {top[4]:.2f})", flush=True)
            break
        P = {k: np.full(pop, best_params[k]) for k in KEYS}
        done, when, prog, start = run_stage(C, stage, start, P, snap_world=0)     # the best again, exactly, to its end
        if start is None:
            print(f"{name}: the best settings did not end the stage when run again", flush=True)
            break
    out["climbed"] = bool(out["stages"] and out["stages"][-1]["stage"] == STAGES[-1][0] and out["stages"][-1]["done"])
    out["seconds"] = round(time.time() - t0)
    path = OUT / f"climb_search_{riser_mm}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "stages"}), path, flush=True)


CAM = {"distance": 3.2, "fovy": 10.0, "azimuth": 90.0, "elevation": 0.0, "lookat": [-0.05, BAND_Y, 0.07],
       "strip": (BAND_Y + 0.25, 0.25), "terrain_alpha": 0.6}  # side on, nearly orthographic; the terrain only behind
#                                                                the robot's middle, so the riser shows in profile


def play(riser_mm=60, seconds=40.0, params=None):
    C = Climber(riser_mm / 1000.0, pop=1)
    rows = C.run(seconds, params=params, record=True)
    rep = C.report(0)
    print(json.dumps(rep), flush=True)
    path = film(C.robot, rows, OUT / "pictures" / f"climb_{riser_mm}_play.mp4", terrain=C.T, cam=CAM, slow=1)
    print(path, flush=True)
    idx = list(range(0, len(rows), max(1, len(rows) // 12)))[:12]
    print(film(C.robot, rows, OUT / "pictures" / f"climb_{riser_mm}_play_sheet.png", terrain=C.T, cam=CAM, size=(480, 330),
               sheet=[(i, f"t {i * C.dt:.1f} s") for i in idx]), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "play":
        play(int(a[1]) if len(a) > 1 else 60, float(a[2]) if len(a) > 2 else 40.0)
    elif a[0] == "search":
        search(int(a[1]) if len(a) > 1 else 90, int(a[2]) if len(a) > 2 else 12, int(a[3]) if len(a) > 3 else 32,
               int(a[4]) if len(a) > 4 else 0, base_params=json.loads(a[5]) if len(a) > 5 else None)
