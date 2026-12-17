"""The same simulation on a GPU, through MuJoCo Warp, with everything kept on the device.

MuJoCo Warp is the engine the official Microduck trainer (mjlab) is built on. It
takes the same model and steps thousands of worlds in one batch on the GPU.
The state, sensors and servo targets are torch tensors that are zero-copy views of
MuJoCo Warp's arrays (robogym/xp.py), and the environment computes observations,
rewards, commands and resets on them with the same code the CPU backend runs over
numpy: a control step never copies the batch to the host and back. Torch and Warp
share one CUDA stream, so their work stays in order without the host waiting.

Differences from the CPU backend, all small:

- float32 throughout.
- Randomisation is per world (friction, servo gain, joint damping and friction
  each drawn separately for every world) instead of eight shared variants.
  Masses are left alone: changing them here would not update the quantities
  MuJoCo derives from them.
- A foot counts as down from the last physics step of each control step, not
  from any of them (BAM's servos: from any, as on the CPU).
- A reset writes qpos and qvel only; the solver's warm start and the time carry over.

`device="cpu"` runs MuJoCo Warp on the CPU: slow, but it lets the device path be tested without a GPU
(tests/test_device.py).
"""

from __future__ import annotations

import mujoco
import numpy as np

from .robot import Robot
from .sim import Sim
from .xp import TorchXP


class WarpSim(Sim):
    def __init__(self, robot: Robot, n_worlds: int, seed: int = 0, device: str | None = None,
                 randomise: bool = True):
        import mujoco_warp as mjw
        import torch
        import warp as wp

        wp.config.quiet = True
        self.robot, self.B = robot, n_worlds
        self._wp, self._mjw, self._torch = wp, mjw, torch
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        model = robot.model
        if model.na:
            raise ValueError("actuators with internal state are not supported on this backend yet")
        tdev = torch.device(self.device if self.device.startswith("cuda") else "cpu")
        self.xp = TorchXP(tdev, seed)
        self.rng = np.random.default_rng(seed)
        self._constants()

        # Size the contact and constraint buffers from the robot standing, with headroom.
        data = mujoco.MjData(model)
        data.qpos[:] = robot.settled_qpos
        mujoco.mj_forward(model, data)
        # A robot whose limbs collide makes many more contacts in motion than standing still, and one lying on the
        # floor (getting up) more again.
        spare = 3 if robot.manifest.get("self_collision") else 1
        spare *= int(robot.extras.get("contact_spare", 1))     # terrain: more contacts per foot (robogym/scene.py)
        nconmax, njmax = spare * max(32, 4 * data.ncon), spare * max(128, 4 * data.nefc + 64)

        with wp.ScopedDevice(self.device):
            self._m = mjw.put_model(model)
            self._d = mjw.make_data(model, nworld=n_worlds, nconmax=nconmax, njmax=njmax)
            if tdev.type == "cuda":
                # Torch's work runs on Warp's stream: the two stay in order with no host synchronisation between them.
                torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
            if randomise:
                self._randomise(model, seed)
            self._views()
            self._graph = None
            if robot.bam is not None:
                self._bam_draw(robot.bam, n_worlds, seed)
                self._bam_setup(model)
            elif wp.get_device().is_cuda:
                # Record one control step's worth of kernels once and replay it: on a GPU the
                # cost is mostly launching kernels, and a captured graph launches them all at once.
                mjw.step(self._m, self._d)                      # compile before capturing
                with wp.ScopedCapture() as capture:
                    for _ in range(robot.decimation):
                        mjw.step(self._m, self._d)
                self._graph = capture.graph
        X = self.xp
        self.sens = X.zeros((n_worlds, model.nsensordata))
        self.touch_peak = X.zeros((n_worlds, len(robot.feet)))
        self.target = X.tile(robot.home, n_worlds)
        self.prev_target = X.copy(self.target)
        self.reset(None)

    def _views(self) -> None:
        T = self._wp.to_torch                                  # zero-copy
        d = self._d
        self._qpos, self._qvel, self._ctrl, self._sensordata = T(d.qpos), T(d.qvel), T(d.ctrl), T(d.sensordata)
        self.user = self._user_defaults() is not None
        if self.user:                       # a task's hand: mocap poses and equality switches, per world, on the device
            self._mocap_pos, self._mocap_quat, self._eq_active = T(d.mocap_pos), T(d.mocap_quat), T(d.eq_active)

    def _randomise(self, model: mujoco.MjModel, seed: int) -> None:
        wp, N, rng = self._wp, self.B, np.random.default_rng(seed + 1234)
        feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f) for f in self.robot.feet]

        friction = np.tile(model.geom_friction[None], (N, 1, 1))
        friction[:, feet, 0] *= rng.uniform(0.6, 1.25, (N, 1))
        self._m.geom_friction = wp.array(friction.astype(np.float32), dtype=wp.vec3)

        gain = rng.uniform(0.85, 1.15, (N, model.nu))
        if self.robot.bam is not None:                          # BAM's servos draw their own firmware gain
            gain[:, self.robot.bam_joints] = 1.0
        gainprm = np.tile(model.actuator_gainprm[None], (N, 1, 1))
        biasprm = np.tile(model.actuator_biasprm[None], (N, 1, 1))
        gainprm[:, :, 0] *= gain
        biasprm[:, :, 1] *= gain                                # position servo: bias = -kp * q
        self._m.actuator_gainprm = wp.array(gainprm.astype(np.float32), dtype=self._m.actuator_gainprm.dtype)
        self._m.actuator_biasprm = wp.array(biasprm.astype(np.float32), dtype=self._m.actuator_biasprm.dtype)

        for field in ("dof_damping", "dof_frictionloss"):
            value = np.tile(getattr(model, field)[None], (N, 1)) * rng.uniform(0.7, 1.3, (N, model.nv))
            setattr(self._m, field, wp.array(value.astype(np.float32), dtype=float))

    def _bam_draw(self, bam, n: int, seed: int) -> None:
        """Per-world servo randomisation for BAM: supply voltage, firmware gain, friction, command delay."""
        rng = np.random.default_rng(seed + 77)
        self.bam_vin = (rng.uniform(*bam.vin_range, (n, 1)) if bam.vin_range else np.full((n, 1), bam.vin))
        self.bam_kp = bam.kp_fw * rng.uniform(*bam.kp_scale_range, (n, 1))
        self.bam_fscale = rng.uniform(*bam.friction_scale_range, (n, 1))
        lo, hi = bam.delay_steps_range or (bam.delay_steps(self.robot.sim_dt),) * 2
        self.bam_lag = rng.integers(int(lo), int(hi) + 1, n)    # physics steps before a new target reaches the servo

    def _bam_setup(self, model: mujoco.MjModel) -> None:
        """BAM's servos on the GPU (robogym/bam.py, after bam/mjlab.py): torch views on MuJoCo Warp's arrays, and
        per-world joint friction and damping, which BAM rewrites before every physics step."""
        torch, wp, mjw, N, r = self._torch, self._wp, self._mjw, self.B, self.robot
        if getattr(self._m.dof_frictionloss, "shape", (1,))[0] != N:
            for name in ("dof_damping", "dof_frictionloss"):
                setattr(self._m, name, wp.array(np.tile(getattr(model, name)[None], (N, 1)).astype(np.float32), dtype=float))
        dev = self.xp.device
        T = wp.to_torch                                                 # zero-copy views
        d = self._d
        self._t = dict(bias=T(d.qfrc_bias), constraint=T(d.qfrc_constraint), actuator=T(d.qfrc_actuator),
                       efc_type=T(d.efc.type), efc_id=T(d.efc.id), efc_force=T(d.efc.force), nefc=T(d.nefc),
                       fl=T(self._m.dof_frictionloss), damp=T(self._m.dof_damping))
        f32 = dict(dtype=torch.float32, device=dev)
        bj = r.bam_joints
        other = np.setdiff1d(np.arange(r.n), bj)                         # position servos of other groups
        self._tb = dict(qadr=torch.as_tensor(r.qpos_adr[bj], device=dev), dadr=torch.as_tensor(r.dof_adr[bj], device=dev),
                        bact=torch.as_tensor(bj, device=dev), pact=torch.as_tensor(other, device=dev),
                        vin=torch.as_tensor(self.bam_vin, **f32), kp=torch.as_tensor(self.bam_kp, **f32),
                        fscale=torch.as_tensor(self.bam_fscale, **f32),
                        lag=torch.as_tensor(self.bam_lag, device=dev).unsqueeze(1))
        # One physics step is captured as a graph and replayed between BAM's updates (as mjlab does: uncaptured,
        # MuJoCo Warp's solver loop checks its exit condition on the host, some 70x slower).
        self._graph1 = None
        if dev.type == "cuda":
            mjw.step(self._m, self._d)                          # compile before capturing
            with wp.ScopedCapture() as capture:
                mjw.step(self._m, self._d)
            self._graph1 = capture.graph

    def _bam_substeps(self, ctrl) -> None:
        from .bam import FRICTION_DOF, external_torque
        torch, wp, mjw, t, b, bam = self._torch, self._wp, self._mjw, self._t, self._tb, self.robot.bam
        dev = b["vin"].device
        qadr, dadr, nv = b["qadr"], b["dadr"], self.robot.model.nv
        new, old = ctrl, self.prev_target
        if len(b["pact"]):
            self._ctrl[:, b["pact"]] = new[:, b["pact"]]            # position servos: the target, no delay
        peak = None
        touch = self.touch_s
        for k in range(self.robot.decimation):
            target = torch.where(b["lag"] > k, old, new)[:, b["bact"]]
            q, dq = self._qpos[:, qadr], self._qvel[:, dadr]
            torque, _ = bam.torque(torch, target, q, dq, b["vin"], b["kp"])
            n_max = t["efc_type"].shape[1]
            valid = torch.arange(n_max, device=dev).unsqueeze(0) < t["nefc"].unsqueeze(1)
            fric = valid & (t["efc_type"] == FRICTION_DOF)
            qfrc_friction = torch.zeros(self.B, nv, device=dev).scatter_add_(
                1, torch.where(fric, t["efc_id"], torch.zeros_like(t["efc_id"])).long(),
                torch.where(fric, t["efc_force"], torch.zeros_like(t["efc_force"])))
            ext = external_torque(torch, t["bias"][:, dadr], t["constraint"][:, dadr], qfrc_friction[:, dadr])
            fl = bam.friction_budget(torch, t["actuator"][:, dadr], ext, dq) * b["fscale"]
            t["fl"][:, dadr] = fl
            t["damp"][:, dadr] = bam.p["friction_viscous"] * b["fscale"]
            self._ctrl[:, b["bact"]] = torque
            if self._graph1 is not None:
                wp.capture_launch(self._graph1)
            else:
                mjw.step(self._m, self._d)
            touch_now = self._sensordata[:, touch]
            peak = touch_now.clone() if peak is None else torch.maximum(peak, touch_now)
        self.prev_target = ctrl.clone()
        return peak

    def _advance(self, ctrl) -> None:
        wp, mjw, d, r = self._wp, self._mjw, self._d, self.robot
        with wp.ScopedDevice(self.device):
            if r.bam is not None:                               # BAM rewrites torque and friction every physics step
                peak = self._bam_substeps(ctrl)
            else:
                self._ctrl.copy_(ctrl)
                if self._graph is not None:
                    wp.capture_launch(self._graph)
                else:
                    for _ in range(r.decimation):
                        mjw.step(self._m, d)
                peak = None
        self.sens = self._sensordata.clone()
        self.touch_peak = self.sens[:, self.touch_s] if peak is None else peak

    # ---------------------------------------------------------------- state
    def set_state(self, sel, qpos, qvel=None) -> None:
        """Put the chosen worlds in a state, written straight into MuJoCo Warp's arrays on the device."""
        X, r = self.xp, self.robot
        mask = self.mask(sel)
        qpos = X.asarray(qpos)
        qvel = X.zeros((self.B, r.model.nv)) if qvel is None else X.asarray(qvel)
        X.put(self._qpos, mask, qpos)
        X.put(self._qvel, mask, qvel)
        X.put(self.sens, mask, 0.0)
        X.put(self.target, mask, qpos[:, self.qadr_t])
        X.put(self.prev_target, mask, qpos[:, self.qadr_t])
        X.put(self.touch_peak, mask, 1.0)              # assume grounded until the first step says otherwise

    def set_free_body(self, sel, qadr: int, dadr: int, pose) -> None:
        """Put a free body (a task's item) at pose (B, 7), still, in the chosen worlds (sim.BatchSim.set_free_body)."""
        X, mask = self.xp, self.mask(sel)
        X.put(self._qpos[:, qadr:qadr + 7], mask, X.asarray(pose))      # (views of MuJoCo Warp's arrays: in place)
        X.put(self._qvel[:, dadr:dadr + 6], mask, 0.0)

    def set_mocap(self, sel, k: int, pos, quat) -> None:
        X, mask = self.xp, self.mask(sel)
        X.put(self._mocap_pos[:, k], mask, X.asarray(pos))
        X.put(self._mocap_quat[:, k], mask, X.asarray(quat))

    def set_equality(self, sel, k: int, active) -> None:
        X, mask = self.xp, self.mask(sel)
        X.put(self._eq_active[:, k], mask, X.asarray(active))

    def push(self, sel, speed: float) -> None:
        """Shove the base sideways: an instant change of horizontal velocity."""
        X = self.xp
        mask = self.mask(sel)
        angle = X.uniform(0.0, 2 * np.pi, self.B)
        dof = self.robot.base_dof
        kick = X.where(mask, 1.0, 0.0) * speed
        self._qvel[:, dof] += kick * X.cos(angle)
        self._qvel[:, dof + 1] += kick * X.sin(angle)

    def tumble(self, sel, spin: float, lift: float = 0.0, feet=None) -> None:
        """Knock the base over (sim.Sim.tumble): `spin` rad/s about its own forward or left axis, `lift` m/s up, and
        given the feet's world positions, the velocity of pivoting about the foot furthest the way it falls."""
        import torch
        X = self.xp
        on = X.where(self.mask(sel), 1.0, 0.0)
        roll = X.uniform(0.0, 1.0, self.B) < 0.5
        sign = X.where(X.uniform(0.0, 1.0, self.B) < 0.5, -1.0, 1.0)
        b, dof = self.robot.base_qpos, self.robot.base_dof
        om_body = torch.zeros((self.B, 3), dtype=self._qvel.dtype, device=self._qvel.device)
        om_body[:, 0] = X.where(roll, on * spin * sign, 0.0)
        om_body[:, 1] = X.where(roll, 0.0, on * spin * sign)
        q = self._qpos
        qw, qx, qy, qz = (q[:, b + k] for k in range(3, 7))
        R = torch.stack([torch.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)], 1),
                         torch.stack([2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)], 1),
                         torch.stack([2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)], 1)], 1)
        om = torch.einsum("wij,wj->wi", R, om_body)
        v = torch.zeros_like(om)
        v[:, 2] = on * lift
        if feet is not None:
            up = torch.zeros_like(om)
            up[:, 2] = 1.0
            heading = torch.cross(om, up, dim=1)
            k = torch.argmax(torch.einsum("wfi,wi->wf", feet, heading), 1)
            pivot = feet[torch.arange(self.B, device=feet.device), k]
            v = v + torch.cross(om, q[:, b:b + 3] - pivot, dim=1)
        self._qvel[:, dof:dof + 3] += v
        self._qvel[:, dof + 3:dof + 6] += om_body

    @property
    def qpos(self):
        return self._qpos

    @property
    def qvel(self):
        return self._qvel

    @property
    def state(self) -> np.ndarray:
        """A host copy of (time, qpos, qvel), laid out as the CPU backend's mjSTATE_FULLPHYSICS rows, for drawing a
        world; nothing in the training loop reads it."""
        nq, nv = self.robot.model.nq, self.robot.model.nv
        out = np.zeros((self.B, mujoco.mj_stateSize(self.robot.model, int(mujoco.mjtState.mjSTATE_FULLPHYSICS))))
        out[:, 1:1 + nq] = self.xp.host(self._qpos)
        out[:, 1 + nq:1 + nq + nv] = self.xp.host(self._qvel)
        return out
