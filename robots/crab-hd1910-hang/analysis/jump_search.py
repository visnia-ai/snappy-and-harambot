"""Can crab-hd1910-hang jump: get every foot and every other part off the floor at once, and land standing? A heuristic
test, no learning (2026-10-21, the user), in flip_search.py's pattern: a staged scripted controller in robogym's own
physics (the CPU Env, the nominal model, BAM's HD-1910 servo model at 6 V, the collision hulls it trains on), its
stages tuned one after another by a cross-entropy search, each from the exact state the best of the stage before left.

The jump is symmetric left to right (each pose is 11 left-side angles, the right side mirrored: heuristic_sim.mirror):
  1. crouch: pose C, held for t_c (0.1-1.0 s);
  2. push off: pose P1, then P2 from a switch time s (0-0.3 s) on; it ends at lift-off, the first control step in
     which nothing of the robot touches the floor (no MuJoCo contact with it, no foot touch sensor in any of the step's
     physics steps) and the lowest point of every collision hull is above it (heuristic_sim.Probe), or after 0.5 s;
  3. flight: pose A from lift-off, until anything touches again (touch-down).
Stage 1-3 is searched as one, for the flight's peak clearance (the lowest hull point's height, mm, counted up to 30) and its length
(s, counted in 20 ms control steps) and the centre of mass's own rise from lift-off to the top of the flight (what
folding the legs up in the air cannot fake), with partial credit for the push's peak upward speed of the centre of mass
before a first lift-off; a hop (mode "hop") adds the distance forward at touch-down.
  4. landing: pose L from touch-down, the standing pose from a switch time (0-1 s) on, for 2.5 s; it counts if the
     robot ends upright (up axis within 18 deg), at 0.8 or more of its standing height, still, and nothing but its feet
     and claw pads on the floor. Searched from the best jump's touch-down state.

Reported for the best jump: clearance, air time, the push's peak joint speed against the servos' no-load speed and peak
torque against stall (BAM's torque, the sim's own limits; % of rated is only a comparison, never a verdict), how high
the centre of mass went, and whether it landed. flight resolution is one control step (20 ms).

    .venv/bin/python robots/crab-hd1910-hang/analysis/jump_search.py [vertical | hop] [iterations] [filter]
        -> out/jump_search_<mode>[_f<filter>].json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heuristic_sim import OUT, Probe, exact_snapshot, mirror, mirror_map, restore, setup, snapshot  # noqa: E402

POP, ELITE = 96, 10
CROUCH_MAX, SWITCH_MAX, PUSH_MAX, FLIGHT_MAX = 1.0, 0.3, 0.5, 0.6     # s
LAND_S, LAND_SWITCH_MAX = 2.5, 1.0


def tag(mode, filt):
    return mode + ("" if abs(filt - 0.3) < 1e-9 else f"_f{filt:g}")


class Jump:
    def __init__(self, mode="vertical", filt=0.3, seed=0, pop=POP, randomise=False):
        self.mode, self.filt, self.pop = mode, filt, pop
        self.r, self.env = setup(pop, filt, seed, randomise=randomise)
        r, env = self.r, self.env
        self.probe = Probe(env)
        self.left, self.li, _, _ = mirror_map(r)
        self.lo, self.hi = r.limits[self.li, 0], r.limits[self.li, 1]
        self.home = np.asarray(env.home_np, float)
        self.dt = r.dt
        self.stall = np.asarray(r.stall_nm, float)
        self.noload = np.asarray(r.noload_rad_s, float)
        self.rated = np.asarray(r.rated_nm, float)
        # standing, facing +x at the origin, settled 0.5 s
        q = np.tile(r.settled_qpos, (pop, 1))
        env.reset()
        env.reset_to(q)
        for _ in range(int(0.5 / self.dt)):
            env.step(np.zeros((pop, r.n)))
        # every run starts from world 0's exact settled state (the randomised check: each world's own, roughly)
        self.start = snapshot(env) if randomise else exact_snapshot(env, 0)
        self.h0 = float(np.asarray(env.base_z).mean())
        self.com0 = self.com()

    def com(self):
        return np.array([d.subtree_com[1].copy() for d in self.probe.datas()])

    def pose(self, u):
        """Unit-cube parameters (..., 11) -> all joints (..., 22)."""
        return mirror(self.r, self.lo + np.clip(u, 0, 1) * (self.hi - self.lo))

    def unit_home(self):
        return (self.home[self.li] - self.lo) / (self.hi - self.lo)

    def step(self, q):
        self.env.step(np.clip(q - self.home, -8, 8))

    def grounded(self):
        any_c, feet, bodies = self.probe.touching()
        low, _ = self.probe.lowest()
        return any_c | feet | (low <= 0.0), low, bodies

    # ---- stages 1-3: crouch, push, flight
    def run_jump(self, P, record=False, snap=False):
        """Stages 1-3 for parameters P (B x 46); snap: also an exact snapshot of world 0 at its touch-down."""
        r, env, B, dt = self.r, self.env, self.pop, self.dt
        restore(env, self.start)
        C, P1, P2, A = (self.pose(P[:, 11 * k:11 * k + 11]) for k in range(4))
        t_c = 0.1 + P[:, 44] * (CROUCH_MAX - 0.1)
        sw = P[:, 45] * SWITCH_MAX
        phase = np.zeros(B, int)                 # 0 crouch, 1 push, 2 flight, 3 down again (or failed)
        t_phase = np.zeros(B)
        flew = np.zeros(B, bool)
        air = np.zeros(B)
        clear = np.zeros(B)
        peak_vz = np.zeros(B)
        peak_com = np.zeros(B)
        lift_t = np.full(B, np.nan)
        lift_z = np.full(B, np.nan)              # the centre of mass at lift-off, and its highest point in the flight
        apex_z = np.zeros(B)
        x0 = self.com0[:, 0]
        fwd = np.zeros(B)
        tilt_air = np.zeros(B)
        push_speed = np.zeros((B, r.n))
        push_torque = np.zeros((B, r.n))
        down = None
        com_prev = self.com0.copy()
        rows = []
        steps = int((CROUCH_MAX + PUSH_MAX + FLIGHT_MAX) / dt) + 2
        for k in range(steps):
            q = np.where((phase == 0)[:, None], C, np.where(((phase == 1) & (t_phase >= sw))[:, None], P2, P1))
            q = np.where((phase >= 2)[:, None], A, q)
            self.step(q)
            t_phase += dt
            g, low, bodies = self.grounded()
            com = self.com()
            vz = (com[:, 2] - com_prev[:, 2]) / dt
            com_prev = com
            if record:
                rows.append(np.asarray(env.sim.qpos)[0].copy())
            pushing = phase == 1
            peak_vz = np.where(pushing | (phase == 2), np.maximum(peak_vz, vz), peak_vz)
            peak_com = np.maximum(peak_com, com[:, 2] - self.com0[:, 2])
            push_speed = np.where(pushing[:, None], np.maximum(push_speed, np.abs(np.asarray(env.sim.joint_vel))), push_speed)
            push_torque = np.where(pushing[:, None], np.maximum(push_torque, np.abs(np.asarray(env.torque))), push_torque)
            # transitions
            go = (phase == 0) & (t_phase >= t_c)
            phase[go], t_phase[go] = 1, 0.0
            off = pushing & ~g & (t_phase > dt / 2)
            phase[off], t_phase[off] = 2, 0.0
            lift_t[off] = k * dt
            lift_z[off] = com[off, 2]
            flew |= off
            failed = pushing & (t_phase >= PUSH_MAX)
            phase[failed] = 3
            inair = (phase == 2) & ~g
            air += np.where(inair, dt, 0.0)
            clear = np.where(inair, np.maximum(clear, low), clear)
            apex_z = np.where(inair, np.maximum(apex_z, com[:, 2]), apex_z)
            gu = np.asarray(env.gravity)
            tilt_air = np.where(phase == 2, np.maximum(tilt_air, np.degrees(np.arccos(np.clip(-gu[:, 2], -1, 1)))), tilt_air)
            land = (phase == 2) & (g | (t_phase >= FLIGHT_MAX))
            if land.any():
                if snap and land[0]:
                    down = exact_snapshot(env, 0)
                fwd[land] = com[land, 0] - x0[land]
                phase[land] = 3
            if not record and (phase == 3).all():
                break
        rise = np.where(flew, np.maximum(apex_z - np.nan_to_num(lift_z), 0.0), 0.0)
        # clearance counts up to 30 mm: past that, folding the legs up in the air buys it, not the jump (a search that
        # paid for all of it found a stand-tall-and-tuck with the centre of mass rising 1.4 mm after lift-off)
        score = np.where(flew, 20 + 1000 * np.minimum(clear, 0.03) + 300 * air + 3000 * rise, 0.0) + 30 * peak_vz
        score -= 2.0 * np.maximum(0.0, tilt_air - 20.0)          # a jump, not a tumble: tilt past 20 deg costs
        if self.mode == "hop":
            score += 500 * np.where(flew, fwd, 0.0)
        return dict(score=score, flew=flew, air=air, clear=clear, rise=rise, peak_vz=peak_vz, peak_com=peak_com, lift_t=lift_t,
                    fwd=fwd, tilt_air=tilt_air, push_speed=push_speed, push_torque=push_torque, down=down, rows=rows)

    # ---- stage 4: landing
    def run_land(self, P, st, record=False):
        r, env, B, dt = self.r, self.env, self.pop, self.dt
        restore(env, st)
        L = self.pose(P[:, :11])
        sw = P[:, 11] * LAND_SWITCH_MAX
        other = np.zeros(B)                       # seconds with anything but feet and claw pads on the floor
        feet_bodies = sorted({int(self.probe.geom_body[g]) for g in self.probe.feet})
        tilt = np.zeros(B)
        rows = []
        for k in range(int(LAND_S / dt)):
            t = k * dt
            q = np.where((t >= sw)[:, None], self.home, L)
            self.step(q)
            if record:
                rows.append(np.asarray(env.sim.qpos)[0].copy())
            _, _, bodies = self.grounded()
            nf = bodies.copy()
            nf[:, feet_bodies] = False
            other += np.where(nf.any(1), dt, 0.0)
            gu = np.asarray(env.gravity)
            tilt = np.maximum(tilt, np.degrees(np.arccos(np.clip(-gu[:, 2], -1, 1))))
        gu = np.asarray(env.gravity)
        z = np.asarray(env.base_z)
        v = np.linalg.norm(np.asarray(env.sim.qvel)[:, :3], axis=1)
        w = np.linalg.norm(np.asarray(env.sim.qvel)[:, 3:6], axis=1)
        _, _, bodies = self.grounded()
        nf = bodies.copy()
        nf[:, feet_bodies] = False
        stood = (gu[:, 2] < -0.95) & (z > 0.8 * self.h0) & (v < 0.03) & (w < 0.3) & ~nf.any(1)
        score = 100 * stood - 50 * np.abs(z - self.h0) / self.h0 - 30 * other - 0.3 * tilt - 20 * v
        return dict(score=score, stood=stood, other=other, tilt=tilt, end_z=z, rows=rows)


def cem(fn, dim, mean, iterations, rng, label, done=None, std0=0.3, pop=POP):
    std = np.full(dim, std0)
    top = None
    t0 = time.time()
    for it in range(iterations):
        P = np.clip(mean + std * rng.standard_normal((pop, dim)), 0, 1)
        if top is not None:
            P[0] = top[0]
        res = fn(P)
        order = np.argsort(-res["score"])
        i = order[0]
        if top is None or res["score"][i] >= top[1]:
            top = (P[i].copy(), float(res["score"][i]), {k: (v[i] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == pop else v)
                                                        for k, v in res.items() if k not in ("down", "rows")}, i, res)
        elite = P[order[:ELITE]]
        mean, std = elite.mean(0), np.maximum(elite.std(0), 0.03)
        b = top[2]
        print(f"{label} {it + 1}: best score {top[1]:.1f} "
              + ", ".join(f"{k} {float(v):.3f}" for k, v in b.items() if np.ndim(v) == 0 and k != "score")
              + f" ({time.time() - t0:.0f} s)", flush=True)
        if done is not None and done(top) and it >= 5:
            break
    return top


def describe_pose(jump, u):
    return dict(zip(jump.r.joints, jump.pose(u).round(3).tolist()))


def main(mode="vertical", iterations=40, filt=0.3, seed=0):
    rng = np.random.default_rng(seed)
    J = Jump(mode, filt, seed)
    r = J.r
    print(f"standing: base {J.h0 * 1000:.1f} mm, CoM {J.com0[0, 2] * 1000:.1f} mm; mass {r.mass:.3f} kg", flush=True)
    uh = J.unit_home()
    mean = np.concatenate([uh] * 4 + [[0.4, 0.3]])
    total = time.time()
    top = cem(J.run_jump, 46, mean, iterations, rng, f"jump ({mode}, filter {filt:g})")
    p = top[0]
    best = top[2]
    i = top[3]
    res = top[4]
    jump = {"flew": bool(best["flew"]), "clearance_mm": round(float(best["clear"]) * 1000, 1),
            "air_s": round(float(best["air"]), 3), "com_flight_rise_mm": round(float(best["rise"]) * 1000, 1),
            "peak_com_rise_mm": round(float(best["peak_com"]) * 1000, 1),
            "peak_com_vz_m_s": round(float(best["peak_vz"]), 3), "forward_mm": round(float(best["fwd"]) * 1000, 1),
            "tilt_in_air_deg": round(float(best["tilt_air"]), 1),
            "lift_off_s": None if math.isnan(best["lift_t"]) else round(float(best["lift_t"]), 2),
            "push_joint_speed_of_noload": dict(zip(r.joints, (best["push_speed"] / J.noload).round(2).tolist())),
            "push_torque_of_stall": dict(zip(r.joints, (best["push_torque"] / J.stall).round(2).tolist())),
            "push_torque_of_rated": dict(zip(r.joints, (best["push_torque"] / J.rated).round(2).tolist())),
            "crouch": describe_pose(J, p[0:11]), "push_1": describe_pose(J, p[11:22]), "push_2": describe_pose(J, p[22:33]),
            "air": describe_pose(J, p[33:44]), "crouch_s": round(0.1 + p[44] * (CROUCH_MAX - 0.1), 3),
            "push_switch_s": round(p[45] * SWITCH_MAX, 3), "params": p.tolist()}
    print(json.dumps({k: v for k, v in jump.items() if not isinstance(v, (dict, list))}), flush=True)
    out = {"mode": mode, "filter": filt, "population": POP, "iterations": iterations, "standing_base_mm": round(J.h0 * 1000, 1),
           "jump": jump}
    if best["flew"]:
        st = J.run_jump(np.tile(p, (POP, 1)), snap=True)["down"]       # the best jump again, to its touch-down, exactly
        lmean = np.concatenate([uh, [0.2]])
        ltop = cem(lambda P: J.run_land(P, st), 12, lmean, max(10, iterations // 2), rng, "landing",
                   done=lambda t: bool(t[2]["stood"]))
        lp, lb = ltop[0], ltop[2]
        out["landing"] = {"stood": bool(lb["stood"]), "other_parts_on_floor_s": round(float(lb["other"]), 2),
                          "max_tilt_deg": round(float(lb["tilt"]), 1), "end_base_mm": round(float(lb["end_z"]) * 1000, 1),
                          "pose": describe_pose(J, lp[:11]), "switch_s": round(lp[11] * LAND_SWITCH_MAX, 3),
                          "params": lp.tolist()}
        print(json.dumps({k: v for k, v in out["landing"].items() if not isinstance(v, (dict, list))}), flush=True)
    out["seconds"] = round(time.time() - total)
    path = OUT / f"jump_search_{tag(mode, filt)}.json"
    path.write_text(json.dumps(out, indent=1))
    print(path, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "vertical", int(a[1]) if len(a) > 1 else 40, float(a[2]) if len(a) > 2 else 0.3)
