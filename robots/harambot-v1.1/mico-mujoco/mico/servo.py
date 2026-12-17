"""Feetech HD-1910-C001 servo model, after BAM (Better Actuator Models).

BAM, https://github.com/Rhoban/bam (Apache-2.0), Duclusaud & Passault, "Extended Friction Models for the
Physics Simulation of Servo Actuators", ICRA 2025 (arXiv:2410.08650). The package itself needs Python 3.12 and
MuJoCo 3.7, so its equations are reproduced here, for numpy (mico/env.py) and JAX (mico/mjx_env.py) alike
(`xp` is the array module): the Feetech control law (bam.feetech.actuator.STS3215Actuator) and the M6 friction
model.

No HD-1910 has been identified on BAM's bench yet. The parameters are xgoduck_rl's identification of the Feetech
HLS1910 (model M6, ../../mico-v2/mico_v2/assets/1910_m6.json): the same 1910 frame and Feetech firmware. At 4.8 V
they give 0.73 N m stall and 78 rpm free, against the HD-1910-C001 datasheet's 0.88 N m (9 kg cm) and 73 rpm:
identify an HD-1910 before sim-to-real.

Each physics step, for every HD-1910:
- the firmware's position P controller sets the PWM duty: clip((target - q) * kp * error_gain, -max_pwm, max_pwm)
  (the firmware also rate-limits its target, at 100 rad/s for this identification: never reached, left out);
- the DC motor gives the torque: kt * (supply_voltage * duty - kt * dq) / R (back-EMF included), applied by a
  plain torque actuator;
- the friction budget (M6: Coulomb, Stribeck, load-dependent and directional terms, quadratic coupling) from
  the motor torque, the external torque on the joint (gravity, contacts, limits) and the joint speed becomes
  the joint's MuJoCo frictionloss and damping.
The rotor and gearbox inertia is the joint armature.
"""

from __future__ import annotations

# xgoduck_rl's HLS1910 identification (BAM M6, Feetech STS control law), see the module docstring.
HD1910_M6 = {
    "kt": 0.5902751281248466,  # N m / A, also V / (rad/s)
    "R": 3.873416730120185,  # ohm
    "armature": 0.0016061152351689203,  # kg m^2
    "error_gain_ratio": 1.094087993482008,  # identified correction of the firmware's error gain
    "friction_base": 0.013650829169246578,  # N m
    "friction_stribeck": 6.809781750384922e-09,
    "load_friction_motor": 0.22486490009385338,
    "load_friction_external": 0.12430089061191386,
    "load_friction_motor_stribeck": 1.976437354908368e-06,
    "load_friction_external_stribeck": 0.2899395727280123,
    "load_friction_motor_quad": 0.0033279821079753363,
    "load_friction_external_quad": 0.001790096486000897,
    "dtheta_stribeck": 0.9999969764758595,  # rad/s
    "alpha": 1.00000668079038,
    "friction_viscous": 0.007757596996348061,  # N m / (rad/s)
}
FACTORY_KP = 32  # Feetech P coefficient register, factory default
MICO_KP = FACTORY_KP  # the gain Harambot's servos run at: ~6.5 N m/rad at 7.4 V, full duty past ~8.6 deg of error
# Turns kp * position error [rad] into a PWM duty (bam.feetech.actuator.STS3215Actuator, measured on an STS3215).
ERROR_GAIN = 0.166
MAX_PWM = 0.97  # largest duty the firmware gives
# The HD-1910-C001 datasheet's own figures (0.88 N m stall, 73 rpm free, both at 4.8 V) as motor constants:
# kt = 4.8 V * MAX_PWM / free speed, R = kt * 4.8 V * MAX_PWM / stall. No friction is refitted: an estimate that
# bounds the HLS1910 fit from the strong side (24 % more torque per volt, 20 % more stall current).
DATASHEET_KT = 4.8 * MAX_PWM / (73 * 2 * 3.141592653589793 / 60)  # 0.609 N m / A
DATASHEET_R = DATASHEET_KT * 4.8 * MAX_PWM / 0.88  # 3.22 ohm
SUPPLY_VOLTAGE = 7.4  # V, Harambot's servo bus: the 2S battery, straight (the HD-1910 takes 4-8.4 V)
BUS_BUDGET_A = 20.0


def supply_current(xp, torque, initial_speed, voltage, p: dict = HD1910_M6):
    """Positive input current on the common rail, before this integration step.

    Motor current times PWM duty, with no regenerative credit. Sum across
    motors only, preserving any leading batch or time dimensions.
    """
    motor = torque / p["kt"]
    applied = motor * p["R"] + p["kt"] * initial_speed
    return xp.sum(xp.maximum(0., motor * applied), axis=-1) / voltage


def current_reward(xp, peak):
    """Penalize a 2 ms spike even if the rest of the 50 Hz command was quiet."""
    excess = xp.maximum(0., peak - .9 * BUS_BUDGET_A)
    return -.25 * excess * excess


def stall_torque(voltage: float = SUPPLY_VOLTAGE, p: dict = HD1910_M6) -> float:
    """Torque at full duty and zero speed [N m]."""
    return p["kt"] * voltage * MAX_PWM / p["R"]


def motor_torque(xp, target, q, dq, kp=MICO_KP, voltage: float = SUPPLY_VOLTAGE, p: dict = HD1910_M6, kd: float = 0.0,
                 duty_limit: float = 1.0):
    """Torque of the motor for a position target (firmware P control with gain kp + DC motor with back-EMF).
    kd [duty per rad/s] is the firmware's D term on the joint speed; 0 is BAM's P-only law.
    duty_limit: the servo's torque limit, as a share of full PWM (mico/supply.py)."""
    limit = MAX_PWM * duty_limit
    duty = xp.clip((target - q) * (kp * ERROR_GAIN * p["error_gain_ratio"]) - kd * dq, -limit, limit)
    return p["kt"] * (voltage * duty - p["kt"] * dq) / p["R"]


def friction(xp, motor, external, dq, p: dict = HD1910_M6):
    """BAM M6 friction budget: (frictionloss, damping) for the joint (bam.model.Model.compute_frictions)."""
    gearbox = xp.abs(external * p["load_friction_external"] - motor * p["load_friction_motor"])
    gearbox_stribeck = xp.abs(external * p["load_friction_external_stribeck"]
                              - motor * p["load_friction_motor_stribeck"])
    stribeck = xp.exp(-(xp.abs(dq / p["dtheta_stribeck"]) ** p["alpha"]))  # 1 when stopped, 0 when moving
    frictionloss = p["friction_base"] + gearbox + stribeck * (p["friction_stribeck"] + gearbox_stribeck)
    # Quadratic coupling when the motor and the load push against each other.
    opposed = xp.sign(external) != xp.sign(motor)
    motor_wins = xp.abs(external) < xp.abs(motor)
    external_wins = xp.abs(external) > xp.abs(motor)
    frictionloss = frictionloss + stribeck * opposed * (
        motor_wins * p["load_friction_external_quad"] * external**2
        + external_wins * p["load_friction_motor_quad"] * motor**2)
    return frictionloss, p["friction_viscous"] + 0.0 * dq
