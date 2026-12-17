"""Servo models from Rhoban's BAM (Better Actuator Models), for servos someone has measured.

A plain MuJoCo position servo is a spring at the joint with a torque clamp. A hobby servo is not: its firmware
turns the position error into a PWM duty cycle, the duty cycle sets the voltage across a DC motor, the motor's
back-EMF takes torque away as it turns, and its gearbox's friction grows with the load it carries. BAM identified
all of that on real servos (Duclusaud et al., "Extended Friction Models for the Physics Simulation of Servo
Actuators", ICRA 2025). This module is a port of BAM's MuJoCo controllers (bam/mujoco.py for the CPU, bam/mjlab.py
for MuJoCo Warp) to this gym's two backends; the arithmetic is BAM's, written once over numpy or torch arrays.

Per physics step, for every actuated joint:
  duty   = clip((target - q) * kp_fw * error_gain, -max_pwm, max_pwm)        the firmware's P law
  torque = kt / R * (vin * duty) - kt^2 / R * dq                             DC motor with back-EMF
  friction budget (Coulomb, Stribeck, load-dependent: m1 .. m6) -> dof_frictionloss; viscous -> dof_damping
and the new target reaches the servo only after the model's command delay.

The parameters are BAM's fits (Apache-2.0), copied from https://github.com/Rhoban/bam/tree/main/bam/params, and the
XL330's firmware constants from bam/dynamixel/actuator.py. The Feetech HD-1910's fit and firmware constants come from
Feetech's own fork of BAM (Apache-2.0): https://gitee.com/ftservo/ftservo-bam, bam/params/feetech_hd1910_7_4V/m6.json
and bam/feetech/actuator.py (HD1910Actuator: a plain P law, no D, no rate limit on the target; read 2026-10-15).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# BAM's fits, bam/params/<actuator>/<model>.json (Rhoban, Apache-2.0)
PARAMS = {
    "xl330/m1": dict(kt=0.37062307455549115, R=3.452252366570699, armature=0.001609112468267143,
                     command_delay=0.005934804684998987, friction_base=0.01909359679968616,
                     friction_viscous=0.003923501485844748),
    "xl330/m4": dict(kt=0.35272971627796024, R=2.7276098226475973, armature=0.0015344644956449603,
                     command_delay=0.010533588133394464, friction_base=0.011871383519534998,
                     friction_stribeck=0.002279983955924576, load_friction_base=0.14906002679251124,
                     load_friction_stribeck=0.036485925499742604, dtheta_stribeck=0.23906736110687724,
                     alpha=9.999999997593289, friction_viscous=0.005265335052686551),
    "xl330/m6": dict(kt=0.3459739511711113, R=2.501880848390462, armature=0.001573222677933975,
                     command_delay=0.010220594809412403, friction_base=0.011919956825702578,
                     friction_stribeck=0.0008513719673776765, load_friction_motor=0.22781736172050673,
                     load_friction_external=0.10651211228971481, load_friction_motor_stribeck=1.4725366831870136e-08,
                     load_friction_external_stribeck=0.14201808120858034,
                     load_friction_motor_quad=0.00526632315329998, load_friction_external_quad=0.00298581585293041,
                     dtheta_stribeck=0.2606668812858925, alpha=8.528815753151498,
                     friction_viscous=0.005788445053875673),
    # Feetech's fit of its HD-1910 at 7.4 V (ftservo-bam, feetech_hd1910_7_4V/m6.json; its q_offset is not used here).
    # LuwuDynamics' independent fit of the same servo gives about 0.94 N m of stall at 7.4 V against this one's 1.37.
    "hd1910/m6": dict(kt=0.5644993059031307, R=2.9664762312357853, armature=0.0018273861091867637,
                      command_delay=0.0009781055842204172, friction_base=0.011950659296477161,
                      friction_stribeck=0.0, load_friction_motor=0.3534653049182988,
                      load_friction_external=0.04335300722280222, load_friction_motor_stribeck=1.6996676628765351e-06,
                      load_friction_external_stribeck=0.14250972390583813,
                      load_friction_motor_quad=0.006861907376104702, load_friction_external_quad=0.009999951209775423,
                      dtheta_stribeck=0.716192604078371, alpha=4.248291402139783,
                      friction_viscous=0.004767196924056633),
    # Our own fit (2026-11-19): the bench spare on the 200 mm pendulum, 180 recordings at 7.4 V, P 16 held out
    # (robots/crab-hd1910-hang/docs/servo_calibration.md, B5; ~/Documents/ftservo-bam/params/hd1910_bench/m5.json,
    # its q_offset not used). Mean position error 0.87 deg on its training set, 0.85 held out, 1.11 at 8.3 V,
    # against Feetech's m5 1.30 / 1.12 / 1.22. One servo so far (B6 checks two more).
    "hd1910/m5-bench": dict(kt=0.5641211438417189, R=2.889056489375017, armature=0.0019100999646328252,
                            command_delay=0.0015637224766119199, friction_base=0.003850745602329928,
                            friction_stribeck=7.687044592446644e-09, load_friction_motor=0.3556286459102059,
                            load_friction_external=1.0772555811302354e-07,
                            load_friction_motor_stribeck=3.8652794320419535e-07,
                            load_friction_external_stribeck=0.10258334674006604, dtheta_stribeck=0.2714128680468349,
                            alpha=7.592373212093204, friction_viscous=0.006873621027826814),
}
# the firmware: duty per (rad x firmware gain), and the duty limit (bam/dynamixel/actuator.py, XL330Actuator;
# ftservo-bam's bam/feetech/actuator.py, HD1910Actuator, whose default P register is 32)
FIRMWARE = {"xl330": dict(kp_fw=400.0, error_gain=(4096 / (2 * np.pi)) / (256 * 885), max_pwm=1.0),
            "hd1910": dict(kp_fw=32.0, error_gain=0.163, max_pwm=0.97)}
# which friction terms each model has (bam/model.py)
FLAGS = {"m1": (), "m2": ("stribeck",), "m3": ("load",), "m4": ("load", "stribeck"),
         "m5": ("load", "directional", "stribeck"), "m6": ("load", "directional", "stribeck", "quadratic")}
FRICTION_DOF = 1                      # mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
# bam/mjlab.py's stiff joint friction: direct solref (-stiffness, -damping), solimp with dmax near 1
SOLREF_FRICTION = (-5.0e4, -2.0e2)
SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)


@dataclass
class BamServo:
    """One BAM model for every actuated joint of a robot, with the firmware gain and supply the design uses."""

    name: str                         # e.g. "xl330/m6"
    kp_fw: float                      # firmware position gain (XL330: ROBOTIS's default is 400, Microduck runs 200;
                                      # HD-1910: the P register, BAM's default 32, HD-1910 ducks run 3-5)
    vin: float                        # supply voltage (V)
    p: dict = field(default_factory=dict)
    error_gain: float = 0.0
    max_pwm: float = 1.0
    flags: tuple = ()
    # randomisation, per world (the GPU backend; the CPU one draws them per world too)
    vin_range: tuple | None = None
    kp_scale_range: tuple = (1.0, 1.0)
    friction_scale_range: tuple = (1.0, 1.0)
    delay_steps_range: tuple | None = None    # command delay in physics steps; None: the model's own, rounded

    @classmethod
    def from_manifest(cls, servo: dict) -> "BamServo":
        name = servo["bam"]
        actuator, model = name.split("/")
        fw = FIRMWARE[actuator]
        return cls(name=name, kp_fw=float(servo.get("kp_fw", fw["kp_fw"])), vin=float(servo.get("vin", 6.0)),
                   p=PARAMS[name], error_gain=fw["error_gain"], max_pwm=fw["max_pwm"], flags=FLAGS[model.split("-")[0]],
                   vin_range=tuple(servo["vin_range"]) if "vin_range" in servo else None,
                   kp_scale_range=tuple(servo.get("kp_scale_range", (1.0, 1.0))),
                   friction_scale_range=tuple(servo.get("friction_scale_range", (1.0, 1.0))),
                   delay_steps_range=tuple(servo["delay_steps_range"]) if "delay_steps_range" in servo else None)

    # ------------------------------------------------------------------ the physics, over numpy or torch arrays
    def stiffness(self, vin=None) -> float:
        """Small-error stiffness of the firmware's P law at the motor (N m/rad): what a position servo's kp would be."""
        return self.p["kt"] * (vin or self.vin) * self.kp_fw * self.error_gain / self.p["R"]

    def stall(self, vin=None) -> float:
        return self.p["kt"] * (vin or self.vin) * self.max_pwm / self.p["R"]

    def torque(self, xp, target, q, dq, vin, kp):
        """Motor torque (N m) and duty cycle; arrays (B, n); vin and kp broadcast (B, 1)."""
        duty = xp.clip((target - q) * kp * self.error_gain, -self.max_pwm, self.max_pwm)
        kt, R = self.p["kt"], self.p["R"]
        return kt * (vin * duty) / R - kt * kt * dq / R, duty

    def friction_budget(self, xp, motor_torque, external_torque, dq):
        """dof_frictionloss for each joint (N m): BAM's velocity-independent friction (bam/mjlab.py)."""
        p, f = self.p, self.flags
        fl = xp.zeros_like(motor_torque) + p["friction_base"]
        s = xp.exp(-(xp.abs(dq / p["dtheta_stribeck"]) ** p["alpha"])) if "stribeck" in f else None
        if "stribeck" in f:
            fl = fl + s * p["friction_stribeck"]
        if "load" in f:
            if "directional" in f:
                fl = fl + xp.abs(external_torque * p["load_friction_external"] - motor_torque * p["load_friction_motor"])
                if "stribeck" in f:
                    fl = fl + s * xp.abs(external_torque * p["load_friction_external_stribeck"]
                                         - motor_torque * p["load_friction_motor_stribeck"])
                    if "quadratic" in f:
                        a_e, a_m = xp.abs(external_torque), xp.abs(motor_torque)
                        drive = (a_m > a_e) * 1.0
                        fl = fl + s * (drive * p["load_friction_external_quad"] * a_e ** 2
                                       + (1.0 - drive) * p["load_friction_motor_quad"] * a_m ** 2)
            else:
                g = xp.abs(external_torque - motor_torque)
                fl = fl + p["load_friction_base"] * g
                if "stribeck" in f:
                    fl = fl + s * p["load_friction_stribeck"] * g
        return fl

    def delay_steps(self, sim_dt: float) -> int:
        return int(round(self.p["command_delay"] / sim_dt))


def external_torque(xp, qfrc_bias, qfrc_constraint, qfrc_friction):
    """The load on each joint's gearbox: gravity and Coriolis, contacts and limits, but not the joint friction BAM
    itself put in (bam/mujoco.py)."""
    return -qfrc_bias + qfrc_constraint - qfrc_friction


def dof_friction_force_np(d, nv: int) -> np.ndarray:
    """MuJoCo CPU: per-DOF force of the dof-friction constraints in the last solve."""
    out = np.zeros(nv)
    n = d.nefc
    if n:
        sel = d.efc_type[:n] == FRICTION_DOF
        np.add.at(out, d.efc_id[:n][sel], d.efc_force[:n][sel])
    return out


def bam_step_cpu(servo: BamServo, model, data, target, qpos_adr, dof_adr, vin, kp, friction_scale,
                 act=None) -> None:
    """One MuJoCo CPU physics step with BAM's servos holding `target` (rad, one per BAM joint): bam/mujoco.py's
    MujocoController.update, then mj_step. Writes the joints' friction into `model` (BAM does the same). `act` are
    the BAM joints' actuator indices (default: every actuator); other actuators keep whatever ctrl they have."""
    import mujoco

    q, dq = data.qpos[qpos_adr], data.qvel[dof_adr]
    torque, _ = servo.torque(np, np.asarray(target), q, dq, vin, kp)
    prev = data.qfrc_actuator[dof_adr]                     # the torque applied on the previous solve, as BAM uses
    ext = external_torque(np, data.qfrc_bias[dof_adr], data.qfrc_constraint[dof_adr],
                          dof_friction_force_np(data, model.nv)[dof_adr])
    model.dof_frictionloss[dof_adr] = servo.friction_budget(np, prev, ext, dq) * friction_scale
    model.dof_damping[dof_adr] = servo.p["friction_viscous"] * friction_scale
    if act is None:
        data.ctrl[:] = torque
    else:
        data.ctrl[act] = torque
    mujoco.mj_step(model, data)
