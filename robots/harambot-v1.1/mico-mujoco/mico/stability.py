"""Motion quality for 50 Hz Harambot traces. Input angles in radians, one column per servo."""
import numpy as np
from mico.servo import BUS_BUDGET_A, supply_current


class ContactMonitor:
    """Track unexpected support across handovers without penalizing intentional rolls."""

    def __init__(self, dt):
        self.limit = round(.06/dt)
        self.frames = 0

    def update(self, state, next_state, body, head):
        if next_state == "getup" and state != "getup":
            return "unexpected getup"
        if state in ("somersault", "reverse_somersault", "getup"):
            self.frames = 0
            return None
        seated = state in ("sitting", "sitting_down", "standing_up")
        self.frames = self.frames+1 if head or (body and not seated) else 0
        return "head or torso contact" if self.frames >= self.limit else None


def motor_demand(motor_torque, initial_velocity, dt, volts):
    """Reconstruct positive input power from the fitted motor law before each integration.

    Motor current = torque / kt. Applied voltage = I*R + kt*speed.
    No regenerative credit, electronics load or battery model.
    """
    amps = supply_current(np, np.asarray(motor_torque), np.asarray(initial_velocity), volts)
    n = min(len(amps), max(1, round(.02/dt)))
    peak = np.convolve(amps, np.ones(n)/n, mode="valid").max()
    return dict(energy_j=float(amps.sum()*volts*dt), mean_w=float(amps.mean()*volts),
                peak_a=float(amps.max()), peak_20ms_a=float(peak))


def within_budget(peak_a, budget=None):
    """Always enforce the servo bus ceiling, including on incomplete motions."""
    limit = min(BUS_BUDGET_A, budget) if budget is not None else BUS_BUDGET_A
    return bool(0 <= peak_a < limit)


def effort(torque, velocity, dt):
    """Mechanical proxies at every physics step, including the held part of a delayed command.

    Integrate positive shaft work per joint without credit for regeneration.
    Torque squared captures effort while holding still. No electrical model is assumed.
    """
    t, v = np.asarray(torque), np.asarray(velocity)
    if t.ndim != 2 or not len(t) or v.shape != t.shape or dt <= 0 or not np.isfinite([t, v]).all():
        raise ValueError("Invalid torque or velocity samples")
    power = np.maximum(t*v, 0).sum(axis=1)
    load = np.abs(t).sum(axis=1)
    return dict(work_j=float(power.sum()*dt), mean_w=float(power.mean()), peak_w=float(power.max()),
                torque_sq_integral=float(np.square(t).sum()*dt), peak_sum_nm=float(load.max()),
                p99_sum_nm=float(np.percentile(load, 99)))


def oscillation(angles, names, dt=.02, threshold_deg=1.0, window_s=.24, frames=False):
    """Measure the weakest of four consecutive alternating strokes in a short window.

    A sustained swing, one impact or one correction cannot qualify. Use successive
    extrema so that oversampling or a plateau doesn't multiply the stroke count.
    """
    x = np.rad2deg(np.asarray(angles, dtype=float))
    if x.ndim != 2 or x.shape[1] != len(names) or not np.isfinite(x).all():
        raise ValueError("Expected finite joint samples with one column per joint")
    peak, where, joint = 0., None, None
    hit = np.zeros(len(x), bool)
    for name, q in zip(names, x.T):
        moving = np.flatnonzero(np.abs(np.diff(q)) > 1e-6)
        if len(moving) < 4:
            continue
        signs = np.sign(np.diff(q)[moving])
        ends = np.r_[moving[0], moving[:-1][signs[1:] != signs[:-1]] + 1, moving[-1] + 1]
        if len(ends) < 5:
            continue
        swings = np.abs(np.diff(q[ends]))
        strength = np.minimum.reduce([swings[i:i+len(swings)-3] for i in range(4)])
        strength[(ends[4:] - ends[:-4]) > round(window_s / dt)] = 0.
        i = int(strength.argmax())
        if strength[i] > peak:
            peak, where, joint = float(strength[i]), round(float(ends[i] * dt), 3), name
        for start, stop in zip(ends[:-4][strength >= threshold_deg], ends[4:][strength >= threshold_deg]):
            hit[start:stop] = True
    report = dict(peak_deg=round(peak, 4), joint=joint, start_s=where,
                  seconds=round(float(hit.sum() * dt), 3), failed=bool(hit.any()))
    return (report, hit) if frames else report


def quiet_frames(joint_speed, gyro, planar_speed):
    return (joint_speed < .6) & (gyro < .5) & (planar_speed < .05)


def settled(joint_speed, gyro, planar_speed, dt=.02):
    """Require two seconds of quiet hold. A moving or too-short tail cannot pass."""
    n = round(2 / dt)
    a = np.asarray([joint_speed, gyro, planar_speed], dtype=float)[:, -n:]
    quiet = quiet_frames(*a)
    return bool(len(quiet) == n and quiet.mean() >= .95)
