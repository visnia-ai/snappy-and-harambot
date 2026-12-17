"""What the controller does with the supply voltage the servos report. Simulation only.

The servos' firmware sets a PWM duty, so torque and speed follow the supply: a full pack makes every saturated
move 14 % faster and stronger than the 7.4 V the policies and motions were fitted at, and a tired one drops
under the runtime's voltage floor during a burst and the run stops. SupplyGuard works from the two supplies'
own limits (mico/plant.py: BATTERY, BENCH):

1. Regulation. Every servo's duty is capped at reference / measured voltage, so a servo at full command sees
   the reference (7.4 V: the pack's nominal voltage and the bench supply's setting) on any rail above it. Below
   the reference nothing is capped: the robot is as weak as its battery. The reading is a control step old, so
   the first 20 ms of a burst from a resting full pack are capped for the resting voltage and run about 1 V
   short. Capping for the sag the burst was expected to cause instead was tried and dropped: it raised the
   current on healthy packs (one walk trial to 21.2 A) for three more big shoves caught in 80.
2. A current budget. The bus may take what the supply allows (20 A from the BMS, 10 A from the bench supply)
   and no more than the runtime's voltage rule lets it (hardware/harambot_runtime/robot.py: VoltageGuard): a
   reading under 6.6 V must be back above it within 80 ms, and none may be under 5.8 V. The guard learns how many
   volts the rail loses per estimated amp from its own readings (slope). The current limiter
   (mico/current_policy.py) holds its estimate under (resting voltage - BURST_FLOOR_V) / slope, which a burst
   may use, and from the first low reading until the rail is back under (resting voltage - FLOOR_V) / slope,
   the reserve. A catch (Stand's hand catch, Walk's recovery step) is over within the runtime's 80 ms more often
   than not, so on a rail with at least GRACE_RESERVE_A of reserve it keeps the burst budget through two low
   readings (brace_budget_a). No other move gets it: with the same grace in every state, more runs on a nearly
   empty pack ended on the voltage stop (runs/stress_20261213/volt3).
3. A low battery. When the rail could not carry low_battery_a (TaskConfig) above the floor, the skill
   controller declines new moves and stops walking (mico/skills.py) instead of running into the voltage stop.
   The moves in LIGHT take under 2 A in any 20 ms and are declined only under LIGHT_A.

On the robot, (1) would be the servos' torque limit (register 48 of the Feetech STS table, in 0.1 % of full PWM;
not checked on an HD-1910), written when it changes, and (2) needs nothing new from the servos. Nothing in
hardware/ uses either.

A small error still follows the rail: the firmware's proportional gain acts on the real voltage, so the position
stiffness is higher on a full battery. Only the saturated torque and speed are equalised.
"""
from __future__ import annotations

REFERENCE_V = 7.4  # V: Molicel P28A 2S nominal (parts/PARTS.md) and the bench supply's setting
RUNTIME_MIN_V = 6.6  # V: robot.V_MIN; a reading under it starts the runtime's 80 ms grace period
FLOOR_V = 6.65  # V: where a sustained load may hold the rail
BURST_FLOOR_V = 6.1  # V: where a burst may take it until the first low reading (robot.V_HARD_MIN is 5.8 V)
LIMITS_A = dict(battery=20., bench=10.)  # HW-391's continuous rating; the bench supply's current limit
# Share of the limit the estimate may reach. 0.85 on the bench was tried: the limiter's estimate runs above the bus
# current, so rolls were held under what they need and stalled (runs/stress_20261213/dev/margin1). At the limit the
# bench supply lowers its voltage, which the guard reads and answers like any other sag.
MARGIN = dict(battery=1., bench=1.)
MIN_BUDGET_A = 3.  # standing takes about 1 A: under this the battery is empty and the runtime may stop
REST_A = 2.5  # the rail is "at rest" under this estimated current
SLOPE_START = .06  # ohm: two P28A cells (20 mohm each), the BMS and the leads (estimate)
SLOPE_RANGE = (.02, .30)
LOW_BATTERY_STEPS = 10  # control steps under low_battery_a before moves are declined
LOW_BATTERY_CLEAR = 1.3  # times low_battery_a, for as long, before they are accepted again
GRACE_STEPS = 2  # low readings a catch may go on through before its budget falls to the sustained one,
GRACE_RESERVE_A = 7.  # while the rail could carry this much above the floor afterwards
# Moves on the spot that take little: at the fitted model's 7.4 V, dance and chest beat peak at 1.5 and 1.9 A and
# stay under 1 A in any 20 ms (runs/current_20a_20261212_provenance/selected_suite.jsonl, 120 trials each).
LIGHT = ("dance", "chest_beat")
LIGHT_A = 2.5  # the reserve they are declined under (0: as every other move)


class SupplyGuard:
    def __init__(self, reference: float = REFERENCE_V, source: str = "battery", low_battery_a: float = 0.):
        if not reference > 0:
            raise ValueError("The reference voltage must be positive")
        self.reference = float(reference)
        self.low_battery_a = float(low_battery_a)  # 0: never decline
        self.set_source(source)
        self.duty_limit = 1.
        self.rest_v = None  # the rail with next to no load
        self.slope = SLOPE_START  # volts lost per estimated amp
        self.budget_a = self.brace_budget_a = self.reserve_a = self.limit_a
        self.low_steps = 0  # consecutive readings under the runtime's minimum
        self.low_battery, self._count = False, 0  # under low_battery_a,
        self.empty, self._empty_count = False, 0  # and under LIGHT_A

    def set_source(self, source: str) -> None:
        """As the runtime is told which supply it is on (run --sit-current-limit 10 on the bench)."""
        self.source = source
        self.limit_a = LIMITS_A[source] * MARGIN[source]

    def update(self, volts: float, estimate_a: float) -> float:
        """The duty limit for the next write. volts: the latest reading (0.1 V steps, one control step old);
        estimate_a: what the current limiter expected the write before it to draw."""
        if not volts > 0:
            return self.duty_limit
        if self.rest_v is None:
            self.rest_v = volts
        if estimate_a < REST_A:
            self.rest_v += .12 * (volts - self.rest_v)
        elif estimate_a >= 4. or self.rest_v - volts >= .2:
            sample = (self.rest_v - volts) / (estimate_a - .5 * REST_A)
            # Believe a deeper sag at once and a shallower one slowly; a reading under the floor leaves no time.
            gain = 1. if volts < FLOOR_V and sample > self.slope else .5 if sample > self.slope else .03
            self.slope = min(SLOPE_RANGE[1], max(SLOPE_RANGE[0], self.slope + gain * (sample - self.slope)))
        self.low_steps = self.low_steps + 1 if volts < RUNTIME_MIN_V else 0
        self.reserve_a = max(0., self.rest_v - FLOOR_V) / self.slope + .5 * REST_A
        burst = max(0., self.rest_v - BURST_FLOOR_V) / self.slope + .5 * REST_A
        self.budget_a = max(MIN_BUDGET_A, min(self.limit_a, self.reserve_a if self.low_steps else burst))
        grace = GRACE_STEPS if self.reserve_a >= GRACE_RESERVE_A else 0
        self.brace_budget_a = max(MIN_BUDGET_A, min(self.limit_a,
                                                    self.reserve_a if self.low_steps > grace else burst))
        if self.low_battery_a > 0:
            self.low_battery, self._count = self._low(self.low_battery_a, self.low_battery, self._count)
            light = min(LIGHT_A, self.low_battery_a) if LIGHT_A > 0 else self.low_battery_a
            self.empty, self._empty_count = self._low(light, self.empty, self._empty_count)
        self.duty_limit = min(1., self.reference / volts)
        return self.duty_limit

    def _low(self, need_a, low, count):
        """Under need_a for LOW_BATTERY_STEPS readings: low. Over LOW_BATTERY_CLEAR times it for as long: not."""
        count = count + 1 if (self.reserve_a < need_a * (LOW_BATTERY_CLEAR if low else 1.)) != low else 0
        return (not low, 0) if count >= LOW_BATTERY_STEPS else (low, count)

    def declines(self, request: str) -> bool:
        """Whether the battery is too low for this request (mico/skills.py)."""
        return self.empty if request in LIGHT else self.low_battery
