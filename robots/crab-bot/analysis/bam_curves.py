"""What Rhoban's BAM fits say about each servo, in numbers that compare across servos.

BAM (github.com/Rhoban/bam; Duclusaud et al., ICRA 2025) fits, per servo, a DC-motor model at the
output shaft (torque constant kt and resistance R, both seen through the gearbox), the reflected
inertia (armature) and a friction budget m1..m6. The parameters are copied in
vendor/rhoban/bam-params (SOURCE.md gives the commit and each fit's supply voltage).

From them this module derives, at the supply BAM modelled:
- the motor's stall torque (kt * V * max PWM / R; the eRob: kt * 12 A, or less if 48 V cannot drive it)
  and its no-load speed (V * max PWM / kt), before friction;
- with the m6 friction budget: the load the servo can still lift at a crawl, the load at which an
  unpowered servo is back-driven, and the steady torque-speed line (load against speed at full drive);
- back-EMF damping kt^2 / R and the fitted viscous friction.

Friction follows bam/model.py (Model.compute_frictions), evaluated for the motor pushing with
torque M against an opposing load E (both >= 0). The m6 budget is
    f = fb + s*fs + (E*lfe + M*lfm) + s*(E*lfes + M*lfms) + s*quad + fv*|w|,  s = exp(-|w/ws|^alpha),
    quad = lfeq*E^2 if E < M else lfmq*M^2,
and the joint turns the motor's way at steady speed when M - E = f.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

PARAMS = Path(__file__).resolve().parents[1] / "vendor" / "rhoban" / "bam-params"

# The test conditions each fit assumes (BAM's actuator classes; SOURCE.md).
SUPPLY = {
    "mx64": dict(vin=15.0, max_pwm=0.9625),
    "mx106": dict(vin=15.0, max_pwm=0.9625),
    "xl320": dict(vin=7.5, max_pwm=1.0),
    "xl330": dict(vin=7.5, max_pwm=1.0),
    "feetech_sts3215_7_4V": dict(vin=7.4, max_pwm=0.97),
    "erob80_50": dict(vin=48.0, max_amps=12.0),
    "erob80_100": dict(vin=48.0, max_amps=12.0),
}
R_DEFAULT = {"erob80_100": 2.0}   # not fitted: BAM's initial value, used only for the voltage bound


def load(servo: str, model: str = "m6") -> dict:
    p = json.loads((PARAMS / servo / f"{model}.json").read_text())
    p.setdefault("R", R_DEFAULT.get(servo))
    return p


def motor_torque(servo: str, p: dict, w: float, vin: float | None = None) -> float:
    """Full-drive motor torque at the output [N m] at speed w [rad/s], before friction."""
    s = dict(SUPPLY[servo], **({"vin": vin} if vin else {}))
    kt, R = p["kt"], p["R"]
    if "max_amps" in s:   # current-controlled, bounded by what the supply can push past the back-EMF
        return min(kt * s["max_amps"], kt / R * (s["vin"] - kt * w))
    return kt / R * (s["vin"] * s["max_pwm"] - kt * w)


def friction(p: dict, M: float, E: float, w: float) -> float:
    """BAM friction budget [N m] for motor torque M against an opposing load E, at speed w."""
    g = lambda k: p.get(k, 0.0)  # noqa: E731
    s = np.exp(-abs(w / p["dtheta_stribeck"]) ** p["alpha"]) if "dtheta_stribeck" in p else 0.0
    f = g("friction_base") + s * g("friction_stribeck") + g("friction_viscous") * abs(w)
    if "load_friction_motor" in p:                       # m5, m6: directional
        f += E * g("load_friction_external") + M * g("load_friction_motor")
        f += s * (E * g("load_friction_external_stribeck") + M * g("load_friction_motor_stribeck"))
        if "load_friction_motor_quad" in p and M != E:   # m6: signs differ here, so it is on
            f += s * (g("load_friction_external_quad") * E**2 if E < M else g("load_friction_motor_quad") * M**2)
    elif "load_friction_base" in p:                      # m3, m4: one coefficient on |M - E|
        f += abs(M - E) * (g("load_friction_base") + s * g("load_friction_stribeck"))
    return f


def load_at_speed(servo: str, p: dict, w: float, vin: float | None = None) -> float:
    """The opposing load [N m] the servo holds at steady speed w under full drive (nan if none)."""
    M = motor_torque(servo, p, w, vin)
    h = lambda E: M - E - friction(p, M, E, w)  # noqa: E731
    if h(0.0) <= 0:
        return np.nan
    return brentq(h, 0.0, M)


def backdrive_torque(p: dict) -> float:
    """Load [N m] that turns an unpowered servo (M = 0, starting from rest)."""
    return brentq(lambda E: E - friction(p, 0.0, E, 0.0), 0.0, 1e4) if \
        p.get("load_friction_external", 0) + p.get("load_friction_external_stribeck", 0) < 1 else np.inf


def summary(servo: str, model: str = "m6", vin: float | None = None) -> dict:
    """At BAM's test supply, or at vin: the motor model scaled to another voltage (an extrapolation)."""
    p = load(servo, model)
    s = dict(SUPPLY[servo], **({"vin": vin} if vin else {}))
    kt, R = p["kt"], p["R"]
    stall = motor_torque(servo, p, 0.0, vin)
    v_drive = s["vin"] * s.get("max_pwm", 1.0)
    w0 = v_drive / kt
    ws = np.linspace(0.0, w0, 400)
    loads = np.array([load_at_speed(servo, p, w, vin) for w in ws])
    ok = ~np.isnan(loads)
    return {
        "servo": servo, "model": model, "vin": s["vin"],
        "kt": kt, "R": p["R"], "R_fitted": servo not in R_DEFAULT,
        "armature": p["armature"],
        "stall_motor": stall,                          # N m, before friction
        "no_load_ideal_rpm": w0 * 60 / (2 * np.pi),    # before friction
        "stall_net": loads[0],                         # load lifted at a crawl, after friction
        "no_load_rpm": ws[ok][-1] * 60 / (2 * np.pi),  # where the load it can hold reaches zero
        "backdrive": backdrive_torque(p),
        "emf_damping": kt**2 / R,                      # N m s/rad, if the drive holds the voltage
        "viscous": p.get("friction_viscous", 0.0),
        "coulomb_m1": load(servo, "m1")["friction_base"],
        "command_delay": p.get("command_delay"),
        "curve": {"rpm": (ws[ok] * 60 / (2 * np.pi)).tolist(), "load": loads[ok].tolist()},
    }


if __name__ == "__main__":
    for servo in SUPPLY:
        r = summary(servo)
        print(f"{servo:22s} kt {r['kt']:.3f} R {r['R']:.2f} arm {r['armature']:.5f} | stall motor {r['stall_motor']:7.3f}"
              f" net {r['stall_net']:7.3f} | no-load {r['no_load_ideal_rpm']:6.1f} -> {r['no_load_rpm']:6.1f} rpm"
              f" | backdrive {r['backdrive']:.3f} | emf {r['emf_damping']:.4f} visc {r['viscous']:.4f}"
              f" | m1 coulomb {r['coulomb_m1']:.3f} | delay {r['command_delay']}")
