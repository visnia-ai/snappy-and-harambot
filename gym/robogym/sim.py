"""Many copies of one robot, stepped in parallel on CPU.

``mujoco.rollout`` advances every world on its own thread; everything else is
numpy over the batch. The same class runs training and evaluation. On a GPU the
equivalent is MuJoCo Warp (robogym/warp_sim.py), which loads the same model files
and keeps the same interface, over torch tensors on the device instead of numpy
arrays (robogym/xp.py).

Worlds are chosen by a boolean mask (or, for convenience, a list of indices): a
reset or a shove touches the worlds whose mask is set and leaves the others alone.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from mujoco import rollout

from .robot import Robot
from .xp import NumpyXP

STATE = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
CONTACT_N = 0.05        # touch force that counts as a foot being down


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vector ``v`` (3,) into the frames of unit quaternions ``q`` (B, 4), wxyz."""
    w, xyz = q[:, :1], q[:, 1:]
    a = v * (2.0 * w ** 2 - 1.0)
    b = np.cross(xyz, np.broadcast_to(v, xyz.shape)) * w * 2.0
    c = xyz * (xyz @ v)[:, None] * 2.0
    return a - b + c


def gravity_in_frame(xp, q):
    """Unit gravity (0, 0, -1) in the frames of unit quaternions q (B, 4), wxyz: minus the third row of each
    rotation matrix. Written elementwise so it runs on numpy or torch alike."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return -xp.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], 1)


def quat_mul(xp, a, b):
    """Hamilton product of quaternion batches (B, 4), wxyz."""
    w1, x1, y1, z1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    w2, x2, y2, z2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return xp.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


class Sim:
    """What both backends share: the robot's constants on the backend's arrays, readings, the servo rate limit and
    the standard reset (home pose, random heading, slightly disturbed). Subclasses provide qpos, qvel, the sensors,
    set_state, push and _advance."""

    xp: object

    def _constants(self) -> None:
        X, r = self.xp, self.robot
        self.home_t = X.asarray(r.home)
        self.lo_t, self.hi_t = X.asarray(r.limits[:, 0]), X.asarray(r.limits[:, 1])
        self.reach_t = X.asarray(np.where(np.isnan(r.noload_rad_s), np.inf, r.noload_rad_s) * r.dt)
        self.qadr_t, self.dadr_t = X.index(r.qpos_adr), X.index(r.dof_adr)
        self.settled_t = X.asarray(r.settled_qpos)
        self.touch_s = r.sensor["touch"]

    def mask(self, sel):
        """A boolean mask over the worlds, from a mask or a list of indices (None: every world)."""
        X = self.xp
        if sel is None:
            return X.bools(self.B, True)
        if hasattr(sel, "dtype") and "bool" in str(sel.dtype):
            return X.asarray(sel)
        idx = np.asarray(X.host(sel) if hasattr(sel, "dtype") else sel, dtype=np.int64).ravel()
        m = X.bools(self.B, False)
        if len(idx):
            m[X.index(idx)] = True
        return m

    # ---------------------------------------------------------------- state
    def home_state(self, mask, joint_noise: float = 0.08):
        """The standard start: home pose with uniform joint noise, a random heading, dropped from 4 mm. Returns
        (qpos, qvel) for every world (rows outside the mask are ignored by set_state)."""
        X, r, B = self.xp, self.robot, self.B
        qpos = X.tile(r.settled_qpos, B)
        noisy = X.tile(r.home, B)
        if joint_noise:
            noisy = noisy + X.uniform(-joint_noise, joint_noise, (B, r.n))
        qpos[:, self.qadr_t] = X.clip(noisy, self.lo_t, self.hi_t)
        yaw = X.uniform(-np.pi, np.pi, B)
        b = r.base_qpos
        qpos[:, b + 3] = X.cos(yaw / 2)
        qpos[:, b + 4] = 0.0
        qpos[:, b + 5] = 0.0
        qpos[:, b + 6] = X.sin(yaw / 2)
        qpos[:, b + 2] = qpos[:, b + 2] + 0.004               # dropped from a hair above the ground
        return qpos, X.zeros((B, r.model.nv))

    def reset(self, sel, joint_noise: float = 0.08) -> None:
        """Stand the chosen worlds up again: home pose, a random heading, slightly disturbed."""
        mask = self.mask(sel)
        if not self.xp.any_host(mask):
            return
        qpos, qvel = self.home_state(mask, joint_noise)
        self.set_state(mask, qpos, qvel)

    def step(self, target) -> None:
        """Hold joint targets (B, n) for one control step."""
        X = self.xp
        # A real servo cannot be asked to move faster than it turns unloaded, and the
        # simulated one has no speed limit of its own: cap how far a target can jump.
        target = self.target + X.clip(X.asarray(target) - self.target, -self.reach_t, self.reach_t)
        self.target = X.clip(target, self.lo_t, self.hi_t)
        self._advance(self.target)

    # ---------------------------------------------------------------- a held item's hand (robogym/scene.py)
    def _user_defaults(self):
        """Per-world mocap poses and equality switches, for a model that has them (a task's [item]: the person's hand
        and its weld); None otherwise. Neither is part of a physics state, so each backend writes them every step."""
        m = self.robot.model
        if not (m.nmocap or m.neq):
            return None
        bodies = np.flatnonzero(m.body_mocapid >= 0)
        order = bodies[np.argsort(m.body_mocapid[bodies])]
        return (np.asarray(m.body_pos[order], float), np.asarray(m.body_quat[order], float),
                np.asarray(m.eq_active0, bool))

    # ---------------------------------------------------------------- readings
    @property
    def joint_pos(self):
        return self.qpos[:, self.qadr_t]

    @property
    def joint_vel(self):
        return self.qvel[:, self.dadr_t]

    @property
    def base_pos(self):
        b = self.robot.base_qpos
        return self.qpos[:, b:b + 3]

    @property
    def base_quat(self):
        b = self.robot.base_qpos
        return self.qpos[:, b + 3:b + 7]

    @property
    def base_vel(self):
        """The base's linear velocity in the world frame (a free joint's qvel)."""
        d = self.robot.base_dof
        return self.qvel[:, d:d + 3]

    @property
    def gravity(self):
        """Unit gravity in the base frame: (0, 0, -1) when level."""
        return gravity_in_frame(self.xp, self.base_quat)

    def reading(self, name: str):
        return self.sens[:, self.robot.sensor[name]]

    def floor_contact(self, group: str):
        """Whether any geom of a manifest [contacts] group touches the floor, per world."""
        return (self.sens[:, self.robot.contacts[group]] > 0.5).any(1)

    @property
    def foot_contact(self):
        return self.touch_peak > CONTACT_N

    def close(self) -> None:
        pass


class BatchSim(Sim):
    def __init__(self, robot: Robot, n_worlds: int, nthread: int | None = None, seed: int = 0,
                 variants: bool = True):
        """variants=False runs every world on the nominal model (evaluation); otherwise worlds take turns over the
        robot's randomised copies (robot.variants)."""
        self._setup(robot, n_worlds, seed)
        m = robot.model
        models = robot.variants if variants else [robot.model]
        self.models = [models[i % len(models)] for i in range(n_worlds)]
        nthread = nthread or min(n_worlds, os.cpu_count() or 1)
        self._pool = rollout.Rollout(nthread=nthread)
        self._data = [mujoco.MjData(m) for _ in range(nthread)]
        self._out = np.zeros((n_worlds, robot.decimation, self.nstate))
        self._sens_out = np.zeros((n_worlds, robot.decimation, m.nsensordata))
        if robot.bam is not None:
            # BAM's servos write each joint's friction into the model before every physics step, so worlds sharing a
            # model copy are stepped one after another; the copies (one per variant) are stepped side by side.
            self._wdata = [mujoco.MjData(self.models[w]) for w in range(n_worlds)]
            groups: dict[int, list[int]] = {}
            for w in range(n_worlds):
                groups.setdefault(id(self.models[w]), []).append(w)
            self._groups = [np.array(g) for g in groups.values()]
            self._bam_threads = max(1, min(nthread, len(self._groups)))
            self._bam_exec = ThreadPoolExecutor(self._bam_threads) if self._bam_threads > 1 else None
        self.reset(np.arange(n_worlds))

    def _setup(self, robot: Robot, n_worlds: int, seed: int) -> None:
        """The host-side copy of state, sensors and servo targets."""
        self.robot, self.B = robot, n_worlds
        self.xp = NumpyXP(seed)
        self._constants()
        m = robot.model
        self.nstate = mujoco.mj_stateSize(m, STATE)
        self._q0, self._v0 = 1, 1 + m.nq
        self.state = np.zeros((n_worlds, self.nstate))
        self.sens = np.zeros((n_worlds, m.nsensordata))
        self.touch_peak = np.zeros((n_worlds, len(robot.feet)))
        self.rng = self.xp.rng
        self.target = np.tile(robot.home, (n_worlds, 1))        # what each servo is currently told to hold
        self.prev_target = self.target.copy()                   # ... and was told the control step before
        user = self._user_defaults()
        self.user = user is not None
        if self.user:                                           # mocap poses and equality switches, per world
            self.mocap_pos = np.tile(user[0][None], (n_worlds, 1, 1))
            self.mocap_quat = np.tile(user[1][None], (n_worlds, 1, 1))
            self.eq_active = np.tile(user[2][None], (n_worlds, 1))
        if robot.bam is not None:
            self._bam_draw(robot.bam, n_worlds, seed)

    def _bam_draw(self, bam, n: int, seed: int) -> None:
        """Per-world servo randomisation for BAM: supply voltage, firmware gain, friction, command delay."""
        rng = np.random.default_rng(seed + 77)
        self.bam_vin = (rng.uniform(*bam.vin_range, (n, 1)) if bam.vin_range else np.full((n, 1), bam.vin))
        self.bam_kp = bam.kp_fw * rng.uniform(*bam.kp_scale_range, (n, 1))
        self.bam_fscale = rng.uniform(*bam.friction_scale_range, (n, 1))
        lo, hi = bam.delay_steps_range or (bam.delay_steps(self.robot.sim_dt),) * 2
        self.bam_lag = rng.integers(int(lo), int(hi) + 1, n)    # physics steps before a new target reaches the servo

    # ---------------------------------------------------------------- state
    def set_state(self, sel, qpos, qvel=None) -> None:
        """Put the chosen worlds in a state: qpos (B, nq) and qvel (B, nv), rows outside the mask ignored. Servos are
        told to hold the joints where they are; sensors read zero until the next step and feet count as down."""
        mask = self.mask(sel)
        r, m = self.robot, self.robot.model
        qpos = np.broadcast_to(np.asarray(qpos, float), (self.B, m.nq))
        qvel = np.zeros((self.B, m.nv)) if qvel is None else np.broadcast_to(np.asarray(qvel, float), (self.B, m.nv))
        self.state[mask] = 0.0
        self.state[mask, self._q0:self._q0 + m.nq] = qpos[mask]
        self.state[mask, self._v0:self._v0 + m.nv] = qvel[mask]
        self.sens[mask] = 0.0
        self.target[mask] = qpos[mask][:, r.qpos_adr]
        self.prev_target[mask] = self.target[mask]
        self.touch_peak[mask] = 1.0                     # assume grounded until the first step says otherwise

    def set_free_body(self, sel, qadr: int, dadr: int, pose) -> None:
        """Put a free body (a task's item) at pose (B, 7: position, quaternion wxyz), still, in the chosen worlds,
        leaving everything else as it is."""
        mask = self.mask(sel)
        pose = np.broadcast_to(np.asarray(pose, float), (self.B, 7))
        self.state[mask, self._q0 + qadr:self._q0 + qadr + 7] = pose[mask]
        self.state[mask, self._v0 + dadr:self._v0 + dadr + 6] = 0.0

    def set_mocap(self, sel, k: int, pos, quat) -> None:
        """Move mocap body k (a task's hand) to pos (B, 3), quat (B, 4) in the chosen worlds."""
        mask = self.mask(sel)
        self.mocap_pos[mask, k] = np.broadcast_to(np.asarray(pos, float), (self.B, 3))[mask]
        self.mocap_quat[mask, k] = np.broadcast_to(np.asarray(quat, float), (self.B, 4))[mask]

    def set_equality(self, sel, k: int, active) -> None:
        """Switch equality constraint k (a task's hand holding its item) on or off in the chosen worlds."""
        mask = self.mask(sel)
        self.eq_active[mask, k] = np.broadcast_to(np.asarray(active, bool), (self.B,))[mask]

    def _user_to(self, d: mujoco.MjData, w: int) -> None:
        if self.user:
            d.mocap_pos[:], d.mocap_quat[:], d.eq_active[:] = self.mocap_pos[w], self.mocap_quat[w], self.eq_active[w]

    def _advance(self, ctrl: np.ndarray) -> None:
        """Run the physics for one control step with ``ctrl`` held. Updates state and sensors."""
        r = self.robot
        if r.bam is not None:
            self._advance_bam(ctrl)
            return
        control, spec = ctrl[:, None, :], int(mujoco.mjtState.mjSTATE_CTRL)
        if self.user:                       # the hand's pose and hold ride along with the controls, in state order
            S = mujoco.mjtState
            spec = int(S.mjSTATE_CTRL | S.mjSTATE_EQ_ACTIVE | S.mjSTATE_MOCAP_POS | S.mjSTATE_MOCAP_QUAT)
            control = np.concatenate([ctrl, self.eq_active.astype(float), self.mocap_pos.reshape(self.B, -1),
                                      self.mocap_quat.reshape(self.B, -1)], 1)[:, None, :]
        self._pool.rollout(self.models, self._data, self.state, control, control_spec=spec, nstep=r.decimation,
                           state=self._out, sensordata=self._sens_out)
        self.state = self._out[:, -1].copy()
        self.sens = self._sens_out[:, -1].copy()
        # A foot that touched down and bounced within the step still counts as a touch.
        self.touch_peak = self._sens_out[:, :, self.touch_s].max(1)

    def _advance_bam(self, ctrl: np.ndarray) -> None:
        """BAM's servos (robogym/bam.py): before every physics step, the firmware law and the motor give each joint's
        torque, and the gearbox friction is written for the load it carries. The new target arrives after the delay.

        Vectorised over worlds: the servo arithmetic runs once per physics step for a whole group of worlds (those
        sharing a model copy), and the groups are stepped on threads of their own (MuJoCo releases the GIL in
        mj_step). Each world goes through exactly the arithmetic of `_advance_bam_per_world`, the reference."""
        peak = np.zeros((self.B, len(self.robot.feet)))
        if self._bam_exec is None:
            for g in self._groups:
                self._bam_group(g, ctrl, peak)
        else:
            list(self._bam_exec.map(lambda g: self._bam_group(g, ctrl, peak), self._groups))
        self.prev_target = ctrl.copy()
        self.touch_peak = peak

    def _bam_group(self, worlds: np.ndarray, ctrl: np.ndarray, peak: np.ndarray) -> None:
        from .bam import dof_friction_force_np, external_torque

        r, bam = self.robot, self.robot.bam
        b = r.bam_joints
        qadr, dadr = r.qpos_adr[b], r.dof_adr[b]
        m = self.models[worlds[0]]                              # every world of the group shares this model copy
        datas = [self._wdata[w] for w in worlds]
        G, nb, nv = len(worlds), len(b), m.nv
        q, dq, prev, bias, cons, fric = (np.zeros((G, nb)) for _ in range(6))
        for i, (w, d) in enumerate(zip(worlds, datas)):
            mujoco.mj_setState(m, d, self.state[w], STATE)
            self._user_to(d, w)
            d.ctrl[:] = ctrl[w]                                 # other groups' position servos: the target
        new, old = ctrl[worlds][:, b], self.prev_target[worlds][:, b]
        lag = self.bam_lag[worlds][:, None]
        vin, kp, fs = self.bam_vin[worlds], self.bam_kp[worlds], self.bam_fscale[worlds]
        touch = self.touch_s
        for k in range(r.decimation):
            for i, d in enumerate(datas):
                q[i], dq[i] = d.qpos[qadr], d.qvel[dadr]
                prev[i], bias[i], cons[i] = d.qfrc_actuator[dadr], d.qfrc_bias[dadr], d.qfrc_constraint[dadr]
                fric[i] = dof_friction_force_np(d, nv)[dadr]
            target = np.where(lag > k, old, new)
            torque, _ = bam.torque(np, target, q, dq, vin, kp)
            ext = external_torque(np, bias, cons, fric)
            fl = bam.friction_budget(np, prev, ext, dq) * fs
            damp = bam.p["friction_viscous"] * fs
            for i, (w, d) in enumerate(zip(worlds, datas)):
                m.dof_frictionloss[dadr] = fl[i]
                m.dof_damping[dadr] = damp[i]
                d.ctrl[b] = torque[i]
                mujoco.mj_step(m, d)
                peak[w] = np.maximum(peak[w], d.sensordata[touch])
        for w, d in zip(worlds, datas):
            mujoco.mj_getState(m, d, self.state[w], STATE)
            self.sens[w] = d.sensordata

    def _advance_bam_per_world(self, ctrl: np.ndarray) -> None:
        """The reference BAM step: one world at a time, BAM's controller (bam_step_cpu) before every physics step.
        Kept for tests: `_advance_bam` must give exactly what this gives."""
        from .bam import bam_step_cpu
        r, touch = self.robot, self.touch_s
        peak = np.zeros((self.B, len(r.feet)))
        for w in range(self.B):
            m, d = self.models[w], self._wdata[w]
            mujoco.mj_setState(m, d, self.state[w], STATE)
            self._user_to(d, w)
            b = r.bam_joints
            d.ctrl[:] = ctrl[w]                     # other groups' position servos: the target, as without BAM
            for k in range(r.decimation):
                tgt = self.prev_target[w] if k < self.bam_lag[w] else ctrl[w]
                bam_step_cpu(r.bam, m, d, tgt[b], r.qpos_adr[b], r.dof_adr[b], self.bam_vin[w], self.bam_kp[w],
                             self.bam_fscale[w], act=b)
                peak[w] = np.maximum(peak[w], d.sensordata[touch])
            mujoco.mj_getState(m, d, self.state[w], STATE)
            self.sens[w] = d.sensordata
        self.prev_target = ctrl.copy()
        self.touch_peak = peak

    def push(self, sel, speed: float) -> None:
        """Shove the base sideways: an instant change of horizontal velocity."""
        mask = self.mask(sel)
        if not mask.any():
            return
        angle = self.rng.uniform(0, 2 * np.pi, self.B)
        dof = self._v0 + self.robot.base_dof
        self.state[mask, dof] += (speed * np.cos(angle))[mask]
        self.state[mask, dof + 1] += (speed * np.sin(angle))[mask]

    def tumble(self, sel, spin: float, lift: float = 0.0, feet=None) -> None:
        """Knock the base over: an instant spin of `spin` rad/s about its own forward or left axis (each world picks
        one and a direction at random) and `lift` m/s upwards. Given the feet's world positions (B, feet, 3), the spin
        pivots about the foot furthest the way it falls, so the base also gets that pivot's velocity, omega x (base -
        pivot): a spin about the base alone is stopped at once by the feet on the floor. (A free joint's linear
        velocity is in the world frame, its angular velocity in its own.)"""
        mask = self.mask(sel)
        if not mask.any():
            return
        w = np.flatnonzero(mask)
        axis = self.rng.integers(0, 2, self.B)[w]
        sign = self.rng.choice([-1.0, 1.0], self.B)[w]
        b, dof = self.robot.base_qpos, self._v0 + self.robot.base_dof
        q = self.qpos[w]
        om_body = np.zeros((len(w), 3))
        om_body[np.arange(len(w)), axis] = sign * spin
        qw, qx, qy, qz = (q[:, b + k] for k in range(3, 7))
        R = np.stack([np.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)], 1),
                      np.stack([2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)], 1),
                      np.stack([2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)], 1)], 1)
        om = np.einsum("wij,wj->wi", R, om_body)
        v = np.zeros((len(w), 3))
        v[:, 2] = lift
        if feet is not None:
            f = np.asarray(feet, float)[w]
            heading = np.cross(om, [0.0, 0.0, 1.0])
            pivot = f[np.arange(len(w)), np.argmax(np.einsum("wfi,wi->wf", f, heading), 1)]
            v += np.cross(om, q[:, b:b + 3] - pivot)
        self.state[w, dof:dof + 3] += v
        self.state[w, dof + 3:dof + 6] += om_body

    # ---------------------------------------------------------------- readings
    @property
    def qpos(self) -> np.ndarray:
        return self.state[:, self._q0:self._v0]

    @property
    def qvel(self) -> np.ndarray:
        return self.state[:, self._v0:self._v0 + self.robot.model.nv]

    def close(self) -> None:
        self._pool.close()
        if getattr(self, "_bam_exec", None) is not None:
            self._bam_exec.shutdown()
