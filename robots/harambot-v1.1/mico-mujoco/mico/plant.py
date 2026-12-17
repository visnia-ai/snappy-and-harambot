"""A simulated robot that differs from the fitted model, for stress tests in the CPU simulator only.

MicoWalkEnv runs the fitted model when `env.plant` is None (the default: nothing here is used). With a Plant
attached after reset, the servo bus, the transmission, the sensors and the control timing deviate from it:

- motors anywhere between the HLS1910 identification (mico/servo.py) and the HD-1910 datasheet's constants, with
  unit-to-unit spread; the firmware gain is rescaled so the position stiffness stays the one measured on the robot;
- one of the robot's two supplies, within its own limits (BATTERY, BENCH below): the 2S pack between the
  runtime's minimum and full charge, behind the cells', the BMS's and the harness's resistance, with the BMS's
  overcurrent trip; or the bench supply at its set voltage, which lets the rail fall once its current limit is
  reached. The rail sags with the bus current, and every servo's torque with it. The electronics' own draw is on
  the rail too;
- each servo's own lead (off unless asked for): its motor and its voltage register see the rail less its own
  supply current times the lead's resistance, and the runtime reads one servo's register per step, so a loaded
  servo at the end of a chain can read low while the rail is fine (robots/harambot-v1.1/CLAUDE.md: servo 11 read
  6.4-6.5 V and stopped three runs; scripts/sysid_registers.py: 0.16 to 0.30 ohm in the bench recordings);
- backlash as a dead time at torque reversals: the rotor crosses the free play before the output is driven again
  (the output's own friction and inertia stay as modelled: free play under an external load is not represented);
- IMU bias, noise and report age, encoder noise, a voltage reading in 0.1 V steps;
- write timing that changes every cycle, and cycles whose write arrives a full period late.

Every range in `sample` is an estimate, not a measurement of this robot. None of it changes training, the
default evaluations, Studio or the Pi runtime.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from mico.servo import DATASHEET_KT, DATASHEET_R, ERROR_GAIN, HD1910_M6, MAX_PWM

V_STOP_HARD = 5.8  # V: the Pi runtime releases torque at once (hardware/harambot_runtime/robot.py, V_HARD_MIN)
V_STOP_SOFT = 6.6  # V: and after 80 ms below this (V_MIN, V_DIP_GRACE)
V_STOP_GRACE = 0.080

# The two supplies the robot has run from. Voltages and current limits are the parts' own; resistances are
# built up from them and are estimates where marked. Nothing here was measured on this robot.
START_A = 1.5  # A drawn while the runtime checks the voltage before a run (estimate)
BATTERY = dict(
    name="battery",
    # Molicel P28A 18650, 2S1P (parts/PARTS.md): 8.4 V full, 7.4 V nominal. The pack itself goes down to 5.0 V
    # (2.5 V per cell), but the runtime refuses to start below V_STOP_SOFT at the servos, so that is its floor.
    volts=(V_STOP_SOFT, 8.4),
    # Cells: 20 mOhm DC each at 10 A for 1 s when new (the cell's specification, as resellers copy it), more
    # when aged, cold or nearly empty (estimate: up to 1.6 times). HW-391 BMS: two AOD472A stages of 5.5 mOhm
    # and its sense path (estimate 10-20 mOhm in all). Nickel strip, leads, switch, connectors and the hub's
    # jumpers: estimate 10-35 mOhm.
    ohm=(.060, .120), healthy_ohm=(.055, .080),
    continuous_a=20.,  # HW-391 "2S 20A"
    trip_a=25.,  # its overcurrent trip, "about 25 A" (listings give 20 to 25 A; the delay is not published)
    limit_a=None,
)
BENCH = dict(
    name="bench",
    volts=(7.4, 7.4),  # the bench supply's setting (robots/harambot-v1.1/CLAUDE.md, 2026-12-03)
    ohm=(.030, .100),  # its leads and the harness: estimate
    healthy_ohm=(.030, .060),
    continuous_a=10., trip_a=None,
    limit_a=10.,  # its current limit: past it the supply lowers its voltage (the Pi browned out on Sit)
)
TRIP_SECONDS = .020  # estimate: the BMS opens when the bus stays over its trip current this long


@dataclass
class Plant:
    kt: np.ndarray  # N m / A, per servo
    resistance: np.ndarray  # ohm, per servo
    stiffness: np.ndarray  # factor on the firmware gain, per servo
    open_circuit_v: float = 7.4
    series_ohm: float = 0.0
    electronics_a: float = 0.0
    source: str = "stiff"  # "battery", "bench", or "stiff": an ideal rail
    limit_a: float | None = None  # the supply's current limit: at it, the rail falls instead (bench supply)
    trip_a: float | None = None  # the supply opens for good when the bus stays above this (BMS)
    backlash: np.ndarray | float = 0.0  # rad, half the free play at each output
    lead_ohm: np.ndarray | float = 0.0  # ohm between the rail and each servo, carrying that servo's own current
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gyro_noise: float = 0.0  # rad/s, standard deviation per report
    tilt_bias: np.ndarray = field(default_factory=lambda: np.zeros(2))  # rad about the torso's x and y
    imu_age: float = 0.0  # s, how old the report is when the controller reads it
    encoder_noise: float = 0.0  # ticks, standard deviation before rounding
    delay_jitter: tuple[float, float] = (0.0, 0.0)  # s, added to the trial's write delay each cycle
    missed_cycle: float = 0.0  # probability that a write arrives one period late
    seed: int = 0

    def __post_init__(self):
        n = len(self.kt)
        self.rng = np.random.default_rng([self.seed, 0x51A7])
        self.backlash = np.broadcast_to(np.asarray(self.backlash, dtype=float), (n,)).copy()
        self.lead_ohm = np.broadcast_to(np.asarray(self.lead_ohm, dtype=float), (n,)).copy()
        self.poll = 0  # the servo whose voltage register the runtime reads this step
        self._tick_drop = np.zeros(n)  # V each servo sat under the rail, summed over the control step
        self.gap = np.zeros(n)  # rotor ahead of the output, within +-backlash
        self.gap_rate = np.zeros(n)
        self.bus_v = self.reading = float(self.open_circuit_v)
        self.min_v = float(self.open_circuit_v)
        self.low_s = 0.0  # s with the rail below V_STOP_SOFT
        self._low_since = None  # time of the first low reading of the current dip
        self.stop = None  # time at which the Pi runtime's voltage rule would have released torque
        self.trip = None  # time at which the BMS would have opened
        self.limited_s = 0.0  # s spent at the supply's current limit
        self._over = 0.0
        self.charge = self.samples = 0.0
        self.missed = 0
        self._tick_v, self._tick_n = 0.0, 0
        self._history = []  # (gyro, gravity) per physics step, newest last
        self._imu_time, self._imu = None, None
        self._base_delay = None

    # ---------------------------------------------------------------------------------------- servo bus
    def drive(self, env, targets, q, dq):
        """Motor torques on the outputs and the bus current for one physics step."""
        cfg, dt = env.cfg, env.model.opt.timestep
        gain = cfg.servo_kp * env.servo_gain * self.stiffness * ERROR_GAIN * HD1910_M6["error_gain_ratio"]
        limit = MAX_PWM * env.duty_limit  # the servos' torque limit (mico/supply.py); 1 unless regulated
        duty = np.clip((targets - q) * gain - cfg.servo_kd * dq, -limit, limit)
        rotor = dq + self.gap_rate
        a = duty * duty / self.resistance
        b = duty * self.kt * rotor / self.resistance
        # A servo taking a*v - b from the rail through its own lead sits lead * (its current) under the rail, which
        # divides what it takes by 1 + lead * a. One that gives current back is left on the rail's voltage.
        lead = 1. + self.lead_ohm * a
        a, b = a / lead, b / lead
        v = self.bus_v
        for _ in range(3):  # the set of motors taking power from the rail depends on its voltage
            active = a * v - b > 0.
            v = ((self.open_circuit_v - self.series_ohm * (self.electronics_a - b[active].sum()))
                 / (1. + self.series_ohm * a[active].sum()))
        if self.limit_a is not None and (a[active] * v - b[active]).sum() + self.electronics_a > self.limit_a:
            # Constant current: the supply lowers its voltage until the load takes no more than the limit.
            for _ in range(3):
                active = a * v - b > 0.
                if not active.any():
                    break
                v = max(0., (self.limit_a - self.electronics_a + b[active].sum()) / a[active].sum())
            self.limited_s += dt
        drop = self.lead_ohm * np.maximum(0., a * v - b)
        amps = ((v - drop) * duty - self.kt * rotor) / self.resistance
        torque = self.kt * amps
        self._tick_drop += drop
        bus = float(np.maximum(0., amps * duty).sum() + self.electronics_a)
        if self.trip_a is not None and self.trip is None:
            self._over = self._over + dt if bus > self.trip_a else 0.
            if self._over >= TRIP_SECONDS - 1e-9:
                self.trip = round(float(env.data.time), 3)
        self.bus_v = float(v)
        self.min_v = min(self.min_v, self.bus_v)
        self._tick_v += self.bus_v
        self._tick_n += 1
        self.charge += bus * dt
        self.samples += dt
        if self.bus_v < V_STOP_SOFT:
            self.low_s += dt
        if self.backlash.any():
            side = np.sign(torque)
            engaged = (self.backlash == 0.) | (self.gap * side >= self.backlash - 1e-12)
            free = ~engaged
            # A rotor held by its own friction stays where it is in the free play.
            push = np.where(np.abs(torque) > HD1910_M6["friction_base"],
                            torque - side * HD1910_M6["friction_base"], 0.)
            self.gap_rate[free] += push[free] / HD1910_M6["armature"] * dt
            self.gap[free] += self.gap_rate[free] * dt
            closed = np.abs(self.gap) >= self.backlash
            self.gap = np.clip(self.gap, -self.backlash, self.backlash)
            self.gap_rate[engaged | closed] = 0.
            torque = np.where(engaged, torque, 0.)
        return torque, bus

    def after_step(self, env):
        """Keep the IMU's recent samples for a report that is read late."""
        d = env.data
        self._history.append((d.sensordata[env.gyro_adr:env.gyro_adr + 3].copy(), -env._base_rotation()[2]))
        del self._history[:-16]

    # ---------------------------------------------------------------------------------------- sensors
    def imu(self, env):
        """One report per control step: the same sample for the policy and the reflexes."""
        d = env.data
        if self._imu_time != d.time:
            if self._history:
                back = min(len(self._history) - 1, round(self.imu_age / env.model.opt.timestep))
                gyro, gravity = self._history[-1 - back]
            else:
                gyro, gravity = d.sensordata[env.gyro_adr:env.gyro_adr + 3].copy(), -env._base_rotation()[2]
            gyro = gyro + self.gyro_bias + self.gyro_noise * self.rng.standard_normal(3)
            rx, ry = self.tilt_bias
            gravity = gravity + np.cross([rx, ry, 0.], gravity)
            gravity = gravity / np.linalg.norm(gravity)
            self._imu_time, self._imu = d.time, (gyro, gravity)
        return self._imu

    def encoder_error(self, n):
        if not self.encoder_noise:
            return 0.
        return self.rng.standard_normal(n) * (self.encoder_noise * math.tau / 4096)

    def voltage(self, now):
        """What a servo reports: the rail over the last control step, in 0.1 V (the register's filter is not known).

        The Pi runtime reads one servo's status per policy step and applies robot.VoltageGuard: below V_HARD_MIN
        it releases torque at once; below V_MIN it rechecks every step and releases when a reading is still low
        80 ms after the first. `stop` is when that would have happened; the simulation goes on.
        """
        if self._tick_n:
            self.reading = round((self._tick_v - self._tick_drop[self.poll]) / self._tick_n, 1)
            self._tick_v, self._tick_n = 0., 0
            self._tick_drop[:] = 0.
            if self.reading >= V_STOP_SOFT:
                self._low_since = None
                self.poll = (self.poll + 1) % len(self.kt)  # a low reading is checked again on the same servo
            elif self.stop is None:
                if self._low_since is None:
                    self._low_since = now
                if self.reading < V_STOP_HARD or now - self._low_since >= V_STOP_GRACE - 1e-9:
                    self.stop = round(float(now), 3)
        return self.reading

    # ---------------------------------------------------------------------------------------- timing
    def delay_substeps(self, env):
        """Physics steps the previous targets stay in force this cycle. A missed write: all of them."""
        if self._base_delay is None:
            self._base_delay = env.delay_substeps
        if self.missed_cycle and self.rng.uniform() < self.missed_cycle:
            self.missed += 1
            return env.n_substeps
        dt = env.model.opt.timestep
        jitter = self.rng.uniform(*self.delay_jitter) if self.delay_jitter[1] > self.delay_jitter[0] else 0.
        return int(np.clip(self._base_delay + round(jitter / dt), 1, env.n_substeps - 1))

    def summary(self):
        return dict(source=self.source, min_v=round(self.min_v, 3), low_s=round(self.low_s, 3),
                    voltage_stop_s=self.stop, bms_trip_s=self.trip, current_limited_s=round(self.limited_s, 3),
                    mean_a=round(self.charge / self.samples, 3) if self.samples else 0., missed_cycles=self.missed)


def nominal(n, **overrides):
    """The fitted model expressed as a Plant: same torques and current as env.plant = None."""
    return Plant(kt=np.full(n, HD1910_M6["kt"]), resistance=np.full(n, HD1910_M6["R"]), stiffness=np.ones(n),
                 **overrides)


def sample(rng, n, level="stress", *, voltage=None, motor=None, source=None, seed=0, leads=False):
    """Draw one robot. `level`: "stress" (everything varies) or "mild" (half the ranges, a healthy battery
    above its nominal voltage).

    source: "battery" or "bench"; drawn at "stress" (three trials in four on the battery), the battery at "mild".
    voltage: fix the supply's open-circuit voltage; motor: 0 (HLS1910 fit) to 1 (datasheet), drawn when None.
    leads: also draw each servo's own lead, 0.10 to 0.30 ohm at "stress" and to 0.20 at "mild" (the bench recordings'
    0.16 to 0.30 ohm, an estimate through the datasheet's stall current; drawn last, so the other draws stay).
    The supplies' limits are BATTERY and BENCH above. Estimates: BNO085 gyro and gravity errors from its
    datasheet's order of magnitude; backlash from hobby-servo gear trains. None is measured on this robot.
    """
    k = 1. if level == "stress" else .5
    blend = rng.uniform(0., 1.) if motor is None else float(motor)
    kt = (HD1910_M6["kt"] + blend * (DATASHEET_KT - HD1910_M6["kt"])) * rng.uniform(1 - .05 * k, 1 + .05 * k, n)
    resistance = ((HD1910_M6["R"] + blend * (DATASHEET_R - HD1910_M6["R"]))
                  * rng.uniform(1 - .06 * k, 1 + .06 * k, n))
    # The robot's measured position stiffness is the fitted model's (kp 36.8 on the HLS1910 constants).
    stiffness = (HD1910_M6["kt"] / HD1910_M6["R"]) / (kt / resistance) * rng.uniform(1 - .1 * k, 1 + .1 * k, n)
    on_bench = rng.uniform() < .25  # drawn at every level, so the other draws don't depend on the level
    if source is None:
        source = "bench" if on_bench and level == "stress" else "battery"
    supply = dict(battery=BATTERY, bench=BENCH)[source]
    lo, hi = supply["volts"]
    volts = rng.uniform(lo if level == "stress" else max(lo, 7.4), hi)
    ohm = rng.uniform(*supply["ohm" if level == "stress" else "healthy_ohm"])
    # The runtime starts only with 6.6 V at the servos while the robot stands (robot.check_status): an emptier
    # pack is never run. Standing takes about 1.5 A with the electronics (estimate); 0.05 V for the reading's step.
    volts = max(volts, V_STOP_SOFT + .05 + START_A * ohm)
    angle = rng.uniform(0., math.tau)
    tilt = math.radians(1.5 * k) * math.sqrt(rng.uniform()) * np.array([math.cos(angle), math.sin(angle)])
    made = dict(
        kt=kt, resistance=resistance, stiffness=stiffness,
        open_circuit_v=float(volts if voltage is None else voltage), series_ohm=float(ohm), electronics_a=.5,
        source=source, limit_a=supply["limit_a"], trip_a=supply["trip_a"],
        backlash=np.radians(rng.uniform(0., .4 * k, n)) * (rng.uniform() < .8),
        gyro_bias=rng.uniform(-.02 * k, .02 * k, 3), gyro_noise=float(rng.uniform(0., .02 * k)),
        tilt_bias=tilt, imu_age=float(rng.uniform(0., .010)),
        encoder_noise=float(rng.uniform(0., .5 * k)),
        delay_jitter=(-.002, .004 * k), missed_cycle=float(rng.uniform(0., .02 * k)), seed=seed)
    if leads:
        made["lead_ohm"] = rng.uniform(.10, .10 + .20 * k, n)
    return Plant(**made)


def perturb_model(env, rng, level="stress"):
    """Mass distribution, floor friction and per-servo spread, on this env's own model. Returns what was drawn."""
    k = 1. if level == "stress" else .5
    m = env.model
    torso = env.torso_id
    scale = rng.uniform(1 - .10 * k, 1 + .15 * k)
    m.body_mass[torso] *= scale
    m.body_inertia[torso] *= scale
    shift = rng.uniform(-1., 1., 3) * np.array([.006, .006, .008]) * k
    m.body_ipos[torso] += shift
    limbs = [b for b in env.robot_body_ids if b != torso]
    limb_scale = rng.uniform(1 - .07 * k, 1 + .07 * k, len(limbs))
    m.body_mass[limbs] *= limb_scale
    m.body_inertia[limbs] *= limb_scale[:, None]
    friction = float(rng.uniform(.4, 1.1) if level == "stress" else rng.uniform(.6, 1.0))
    m.geom_friction[env.floor_ids, 0] = friction
    env.servo_gain = rng.uniform(1 - .10 * k, 1 + .10 * k, len(env.bam_pos))
    env.servo_friction = rng.uniform(1 - .25 * k, 1 + .25 * k, len(env.bam_pos))
    env.servo_damping = rng.uniform(1 - .25 * k, 1 + .25 * k, len(env.bam_pos))
    return dict(torso_mass=round(float(scale), 4), com_shift_mm=(1000 * shift).round(2).tolist(),
                floor_friction=round(friction, 3))
