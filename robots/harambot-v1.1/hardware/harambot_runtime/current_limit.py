"""Keep the servo bus current, as estimated from the targets, under a budget (2026-12-11).

Why: the sit move asked the supply for about 30 A in the simulator (14 servos at full duty at once) and browned out
the Pi on the 10 A bench supply (2026-12-03). The supply voltage is read from one servo per step, too late to act
on, so the current is predicted instead, before the targets are written.

The estimate is the simulator's servo model (mico-mujoco/mico/servo.py, BAM's Feetech law): the firmware turns the
position error into a PWM duty, clip((target - angle) * DUTY_PER_RAD, +-MAX_PWM); the motor draws
(volts * duty - KT * speed) / R; the supply sees duty * that current (a servo that is driven back returns none).
When the sum over the active servos passes the budget, every target is pulled toward its measured angle by one
common factor, so the pose still moves in the same direction, only with less force. The move slows down; a servo
that was holding weight holds less, so the robot can sag or fall where the uncapped move would have browned out.

It is an estimate: the parameters were identified on a Feetech HLS1910, not on an HD-1910 (servo.py's note), and
between two 50 Hz updates the servos move on by themselves, so the draw passes the budget (robot.py's
CURRENT_SET_POINT allows for it). test_current_limit.py checks the constants against mico/servo.py.
"""
from __future__ import annotations

import numpy as np

KT = 0.5902751281248466  # N m / A, also V / (rad/s): servo.py HD1910_M6["kt"]
R = 3.873416730120185  # ohm: HD1910_M6["R"]
DUTY_PER_RAD = 32 * 0.166 * 1.094087993482008  # MICO_KP * ERROR_GAIN * error_gain_ratio: full duty at 9.6 deg
MAX_PWM = 0.97
NOMINAL_VOLTS = 7.4
SEARCH_STEPS = 8  # halvings of the common factor: 0.4 % of the lead


def bus_current(lead: np.ndarray, speed: np.ndarray, volts: float = NOMINAL_VOLTS) -> float:
    """Supply current [A] for position errors `lead` (target - angle, rad) at joint speeds `speed` (rad/s)."""
    duty = np.clip(lead * DUTY_PER_RAD, -MAX_PWM, MAX_PWM)
    return float(np.maximum(duty * (volts * duty - KT * speed), 0.0).sum() / R)


class CurrentLimit:
    def __init__(self, amps: float):
        if not amps > 0:
            raise ValueError("The current budget must be positive")
        self.amps = float(amps)
        self.limited_steps, self.peak_asked = 0, 0.0  # since the last report()

    def apply(self, targets: np.ndarray, q: np.ndarray, dq: np.ndarray, active, volts: float = 0.0, *,
              limit: bool = True) -> tuple[np.ndarray, float, float]:
        """(targets, the current they asked for, the current after the cap). `active`: indices of the joints with
        a servo; `volts`: the newest supply reading, never taken below the nominal 7.4 V, so a sagging rail cannot
        raise the allowed duty. limit=False only estimates."""
        volts = max(float(volts), NOMINAL_VOLTS)
        lead, speed = (targets - q)[active], np.asarray(dq)[active]
        asked = bus_current(lead, speed, volts)
        if not limit or asked <= self.amps:
            return targets, asked, asked
        # One factor for every servo. Pulling the arms and neck back before the legs was tried in the simulated
        # hardware loop (2026-12-11): the sit drew more (12 A at a 6 A set point) and the rise did worse.
        low, high = 0.0, 1.0  # the estimate never falls as the factor grows, and is 0 at 0
        for _ in range(SEARCH_STEPS):
            middle = 0.5 * (low + high)
            if bus_current(lead * middle, speed, volts) <= self.amps:
                low = middle
            else:
                high = middle
        capped = np.array(targets, dtype=float)
        capped[active] = q[active] + low * lead
        self.limited_steps += 1
        self.peak_asked = max(self.peak_asked, asked)
        return capped, asked, bus_current(lead * low, speed, volts)

    def report(self) -> str | None:
        """One line about the steps capped since the last call, or None."""
        if not self.limited_steps:
            return None
        text = (f"current cap (set point {self.amps:.1f} A) acted on {self.limited_steps} steps "
                f"(the move asked for up to {self.peak_asked:.0f} A, estimated)")
        self.limited_steps, self.peak_asked = 0, 0.0
        return text
