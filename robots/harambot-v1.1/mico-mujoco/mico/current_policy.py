"""Current-aware final action layer for Harambot's fitted CPU policies.

The inputs are the requested step, two previous commands and encoder history.
The actuator state when the delayed write arrives is a training label only.
The solver can shorten a joint's commanded step but cannot advance or reverse it.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from mico.servo import BUS_BUDGET_A, ERROR_GAIN, HD1910_M6, MAX_PWM

SKATE_ROLES = ("rollerblade_normal", "rollerblade_arc", "rollerblade_fast", "rollerblade_brake")
ACTION_THRESHOLD_A = 8.  # The second network was trained on high-load frames.


@lru_cache(maxsize=1)
def _weights():
    from mico.env import ACT_JOINTS, TASKS

    with np.load(Path(__file__).with_suffix(".npz"), allow_pickle=False) as archive:
        data = dict(archive)
    if list(data["joints"]) != ACT_JOINTS or sorted(data["roles"]) != sorted((*TASKS, *SKATE_ROLES)):
        raise ValueError("Current policy does not match the joint order or skill catalog")
    limits = data["limits"]
    if limits.shape != data["roles"].shape or not np.all((limits > 0) & (limits < BUS_BUDGET_A)):
        raise ValueError("Invalid current policy headroom")
    return data


def motor_features(previous, speed, older, old_speed, gain, kd):
    """Previous targets relative to the latest encoder reading, and two 50 Hz speeds."""
    duty = np.clip(gain * previous - kd * speed, -MAX_PWM, MAX_PWM)
    prior = np.clip(gain * older - kd * speed, -MAX_PWM, MAX_PWM)
    motion = (abs(speed) + abs(old_speed)).mean(axis=-1, keepdims=True) * .1
    lag = (older * duty).sum(axis=-1, keepdims=True) / (.01 + (duty * duty).sum(axis=-1, keepdims=True))
    return np.stack((previous.clip(-.5, .5) * 3, speed * .1, older.clip(-.5, .5) * 3, old_speed * .1,
                     duty, prior, np.broadcast_to(lag.clip(-.3, .3) * 6, speed.shape),
                     np.broadcast_to(motion, speed.shape)), axis=-1).astype(np.float32)


def hidden(x, weights, prefix=""):
    for layer in ("0", "2"):
        key = prefix + layer
        x = x @ weights[key + ".weight"].T + weights[key + ".bias"]
        x = x / (1 + np.exp(-x.clip(-80., 80.)))
    return x


def predict(x, weights, head):
    # Reversing all joint signs must reverse the motion prediction.
    h = hidden(np.concatenate((x, -x), axis=-2), weights)
    forward, reverse = np.split(h, 2, axis=-2)
    output = (forward - reverse) @ head
    return .1 * output[..., 0], 10. * output[..., 1]


def motor_amps(duty, speed, volts):
    return np.maximum(0., (volts * duty - HD1910_M6["kt"] * speed) * duty / HD1910_M6["R"])


def draw(lead, speed, gain, volts, cap=MAX_PWM):
    duty = np.clip(lead * gain, -cap, cap)
    return np.maximum(0., duty * (volts * duty - HD1910_M6["kt"] * speed)).sum(axis=-1) / HD1910_M6["R"]


def action_features(previous, speed, older, old_speed, target, shift, velocity, gain, kd, volts):
    """Compare the learned motor response to constant speed at the middle of the delay range."""
    step = target - previous
    error = (target - (shift + velocity * (kd / gain))) * gain
    amps = motor_amps(error.clip(-MAX_PWM, MAX_PWM), velocity, volts)
    linear = (gain * (target - .012 * speed) - kd * speed).clip(-MAX_PWM, MAX_PWM)
    extrapolated = motor_amps(linear, speed, volts)
    return np.concatenate((
        previous.clip(-.4, .4) * 2.5, speed * .1, older.clip(-.4, .4) * 2.5, old_speed * .1, step * 3,
        error.clip(-2, 2) * .5, velocity * .1, amps * .5, extrapolated * .5,
        abs(speed) * .1, abs(speed - old_speed) * .1, abs(step) * 3,
        amps.sum(-1, keepdims=True) * .05, extrapolated.sum(-1, keepdims=True) * .05,
    ), axis=-1).astype(np.float32)


class CurrentPolicy:
    """One history per environment, retained across skill handoffs."""

    def __init__(self):
        self.weights = _weights()
        self.roles = {name: i for i, name in enumerate(self.weights["roles"])}
        self.q = self.last_target = self.speed = None
        self.limited = False
        self.count = 0
        self.requested = self.estimated = 0.

    def apply(self, role, target, previous, q, cfg, bracing=False, volts=None, duty_limit=1., budget=None):
        """budget: what the supply can give now (mico/supply.py), when that is less than the role's own limit."""
        speed = (q - self.q) / cfg.ctrl_dt if self.q is not None else np.zeros_like(q)
        older = self.last_target if self.last_target is not None else previous
        old_speed = self.speed if self.speed is not None else speed
        self.q, self.last_target, self.speed = q, previous, speed
        gain = cfg.servo_kp * ERROR_GAIN * HD1910_M6["error_gain_ratio"]
        history = previous - q, speed, older - q, old_speed
        x = motor_features(*history, gain, cfg.servo_kd)
        index = self.roles[role]
        shift, velocity = predict(x, self.weights, self.weights["head"][index])
        center = q + shift + (cfg.servo_kd / gain) * velocity
        volts = cfg.supply_voltage if volts is None else volts
        cap = MAX_PWM * duty_limit  # the servos' torque limit (mico/supply.py)
        self.requested = self.estimated = float(draw(target - center, velocity, gain, volts, cap))
        self.limited = False
        # The second network was fitted on frames above ACTION_THRESHOLD_A. A tighter supply uses the motor
        # estimate alone.
        tight = budget is not None and budget < ACTION_THRESHOLD_A
        if self.requested < (budget if tight else ACTION_THRESHOLD_A):
            return target
        if tight:
            limit, correction = budget, None
        else:
            inputs = action_features(*history, target - q, shift, velocity, gain, cfg.servo_kd, volts)
            output = hidden(inputs, self.weights, "act_") @ self.weights["act_head"][index]
            bias, correction = output + self.weights["act_bias"]
            # The second head predicts the aggregate error and the smallest change
            # in hundredths of a radian. Bound how much it can relax the reserve.
            limit = self.weights["limits"][index] - max(-.6, bias)
            if bracing:
                # A hand can hit the ground during the delay. When both the
                # immediate and constant-speed estimates exceed 125% of budget,
                # allow less reliance on free joint motion before the next write.
                immediate = draw(target - q - cfg.servo_kd / gain * speed, speed, gain, volts, cap)
                linear = float(inputs[-1]) * 20.
                limit -= np.clip(.5 * (min(immediate, linear) - 1.25 * BUS_BUDGET_A), 0., 2.5)
            if budget is not None:
                limit = min(limit, budget)
        if self.requested <= limit:
            return target

        self.limited = True
        self.count += 1
        anchor = np.clip(center, np.minimum(previous, target), np.maximum(previous, target))
        change = target - anchor
        lo, hi = 0., np.max(abs(change))
        mid = .5 * hi if correction is None else np.clip(.01 * correction, 0., hi)
        # Find the smallest maximum joint correction. A saturated joint should
        # not have to lose most of its stroke to save a little bus current.
        for _ in range(10):
            delta = np.clip(change, -mid, mid)
            if draw(target - center - delta, velocity, gain, volts, cap) <= limit:
                hi = mid
            else:
                lo = mid
            mid = (lo + hi) / 2
        result = target - np.clip(change, -hi, hi)
        self.estimated = float(draw(result - center, velocity, gain, volts, cap))
        return result
