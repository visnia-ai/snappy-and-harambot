"""Replay what jump_search.py found for crab-hd1910-hang: the same staged controller (crouch, push off, flight, landing,
stand) in the same sim, one world, run straight through (the search restarted the landing from a saved state). Reports
the flight (clearance of the lowest collision-hull point, air time, how high and fast the centre of mass went), the
servos at push-off (peak speed against no-load, peak torque against stall and, as a comparison only, against rated),
the landing (upright, height, still, what else touched the floor), and films it in the print colours. Then the same
open-loop controller on robogym's randomised training copies of the robot (servo gain, friction, supply, mass), as a
first look at how sensitive it is.

    .venv/bin/python robots/crab-hd1910-hang/analysis/jump_replay.py [vertical | hop] [filter] [--reference NAME]
        [--randomised] -> out/jump_replay_<tag>.json, out/pictures/jump_<tag>.mp4; --randomised instead adds the
        randomised check to the json (a separate run: the model copies take memory); --reference also saves the motion as robogym
        reference NAME (qpos at the control rate, 0.5 s standing first, stamped with the model's hash):
        out/NAME_reference.npz and the bundle's copy
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heuristic_sim import OUT, film, restore, save_reference  # noqa: E402
from jump_search import CROUCH_MAX, FLIGHT_MAX, LAND_S, LAND_SWITCH_MAX, PUSH_MAX, SWITCH_MAX, Jump, tag  # noqa: E402

STAND_S = 1.0          # the standing pose held this long after the landing's 2.5 s


def play(J, found, record=True):
    """Every world runs the found controller from the settled start; returns per-world results and world 0's rows."""
    env, r, B, dt = J.env, J.r, J.pop, J.dt
    restore(env, J.start)
    p = np.asarray(found["jump"]["params"])
    C, P1, P2, A = (J.pose(np.tile(p[11 * k:11 * k + 11], (B, 1))) for k in range(4))
    t_c = 0.1 + p[44] * (CROUCH_MAX - 0.1)
    sw = p[45] * SWITCH_MAX
    lp = np.asarray(found["landing"]["params"]) if "landing" in found else None
    L = J.pose(np.tile(lp[:11], (B, 1))) if lp is not None else np.tile(J.home, (B, 1))
    lsw = lp[11] * LAND_SWITCH_MAX if lp is not None else 0.0
    feet_bodies = sorted({int(J.probe.geom_body[g]) for g in J.probe.feet})
    phase, t_phase = np.zeros(B, int), np.zeros(B)
    air, clear, flights = np.zeros(B), np.zeros(B), np.zeros(B, int)
    peak_vz, peak_com = np.zeros(B), np.zeros(B)
    speed, torque = np.zeros((B, r.n)), np.zeros((B, r.n))
    other, tilt_land = np.zeros(B), np.zeros(B)
    com_prev = J.com0.copy()
    lift_z, apex_z = np.full(B, np.nan), np.zeros(B)
    rows, events, trace = [], [], []
    total = CROUCH_MAX + PUSH_MAX + FLIGHT_MAX + LAND_S + STAND_S
    for k in range(int(total / dt)):
        q = np.where((phase == 0)[:, None], C, np.where(((phase == 1) & (t_phase >= sw))[:, None], P2, P1))
        q = np.where((phase == 2)[:, None], A, q)
        q = np.where((phase == 3)[:, None], np.where((t_phase >= lsw)[:, None], J.home, L), q)
        q = np.where((phase == 4)[:, None], J.home, q)
        J.step(q)
        t_phase += dt
        g, low, bodies = J.grounded()
        com = J.com()
        vz = (com[:, 2] - com_prev[:, 2]) / dt
        com_prev = com
        if record:
            rows.append(np.asarray(env.sim.qpos)[0].copy())
            trace.append((float(low[0]), float(com[0, 2]), bool(g[0])))
        pushing = phase == 1
        peak_vz = np.where(pushing | (phase == 2), np.maximum(peak_vz, vz), peak_vz)
        peak_com = np.maximum(peak_com, com[:, 2] - J.com0[:, 2])
        speed = np.where(pushing[:, None], np.maximum(speed, np.abs(np.asarray(env.sim.joint_vel))), speed)
        torque = np.where(pushing[:, None], np.maximum(torque, np.abs(np.asarray(env.torque))), torque)
        if (phase >= 3).any():
            nf = bodies.copy()
            nf[:, feet_bodies] = False
            other += np.where((phase >= 3) & nf.any(1), dt, 0.0)
            gu = np.asarray(env.gravity)
            tilt_land = np.where(phase >= 3, np.maximum(tilt_land, np.degrees(np.arccos(np.clip(-gu[:, 2], -1, 1)))), tilt_land)
        go = (phase == 0) & (t_phase >= t_c)
        phase[go], t_phase[go] = 1, 0.0
        off = pushing & ~g & (t_phase > dt / 2)
        phase[off], t_phase[off] = 2, 0.0
        flights += off
        lift_z = np.where(off & np.isnan(lift_z), com[:, 2], lift_z)
        if off[0]:
            events.append(("lift-off", round(k * dt, 2)))
        failed = pushing & (t_phase >= PUSH_MAX)
        phase[failed], t_phase[failed] = 3, 0.0
        inair = (phase == 2) & ~g
        air += np.where(inair, dt, 0.0)
        clear = np.where(inair, np.maximum(clear, low), clear)
        apex_z = np.where(inair, np.maximum(apex_z, com[:, 2]), apex_z)
        land = (phase == 2) & (g | (t_phase >= FLIGHT_MAX))
        if land[0]:
            events.append(("touch-down", round(k * dt, 2)))
        phase[land], t_phase[land] = 3, 0.0
        settle = (phase == 3) & (t_phase >= LAND_S)
        phase[settle], t_phase[settle] = 4, 0.0
        if (phase == 4).all() and (t_phase >= STAND_S).all():
            break
    gu = np.asarray(env.gravity)
    z = np.asarray(env.base_z)
    v = np.linalg.norm(np.asarray(env.sim.qvel)[:, :3], axis=1)
    w = np.linalg.norm(np.asarray(env.sim.qvel)[:, 3:6], axis=1)
    _, _, bodies = J.grounded()
    nf = bodies.copy()
    nf[:, feet_bodies] = False
    stood = (gu[:, 2] < -0.95) & (z > 0.8 * J.h0) & (v < 0.03) & (w < 0.3) & ~nf.any(1)
    rise = np.where(flights > 0, np.maximum(apex_z - np.nan_to_num(lift_z), 0.0), 0.0)
    return dict(air=air, clear=clear, rise=rise, flew=flights > 0, peak_vz=peak_vz, peak_com=peak_com, speed=speed, torque=torque,
                other=other, tilt_land=tilt_land, stood=stood, end_z=z), rows, (events, trace)


def main(mode="vertical", filt=0.3, reference=None, randomised=False):
    run_tag = tag(mode, filt)
    found = json.loads((OUT / f"jump_search_{run_tag}.json").read_text())
    path = OUT / f"jump_replay_{run_tag}.json"
    if randomised:
        # the same open-loop controller on robogym's randomised copies of the robot (and per-world servo draws)
        Jr = Jump(mode, filt, pop=32, randomise=True)
        rr, _, _ = play(Jr, found, record=False)
        out = json.loads(path.read_text()) if path.exists() else {}
        out["randomised_32"] = {"flew": int(rr["flew"].sum()),
                                "clear_5mm_50ms": int(((rr["clear"] >= 0.005) & (rr["air"] >= 0.05)).sum()),
                                "landed_standing": int(rr["stood"].sum()),
                                "clearance_mm_median": round(float(np.median(rr["clear"])) * 1000, 1),
                                "air_s_median": round(float(np.median(rr["air"])), 3)}
        print(json.dumps(out["randomised_32"]), flush=True)
        path.write_text(json.dumps(out, indent=1))
        return
    J = Jump(mode, filt, pop=1)
    r = J.r
    res, rows, (events, trace) = play(J, found)
    one = {k: (v[0] if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    out = {"mode": mode, "filter": filt, "events_s": events, "flew": bool(one["flew"]),
           "clearance_mm": round(float(one["clear"]) * 1000, 1), "air_s": round(float(one["air"]), 3),
           "com_flight_rise_mm": round(float(one["rise"]) * 1000, 1),
           "peak_com_rise_mm": round(float(one["peak_com"]) * 1000, 1), "peak_com_vz_m_s": round(float(one["peak_vz"]), 3),
           "landed_standing": bool(one["stood"]), "other_parts_on_floor_after_touchdown_s": round(float(one["other"]), 2),
           "max_tilt_after_touchdown_deg": round(float(one["tilt_land"]), 1), "end_base_mm": round(float(one["end_z"]) * 1000, 1),
           "standing_base_mm": round(J.h0 * 1000, 1), "seconds": round(len(rows) * J.dt, 2),
           "push_peak_speed_of_noload": round(float((one["speed"] / J.noload).max()), 2),
           "push_peak_torque_of_stall": round(float((one["torque"] / J.stall).max()), 2),
           "push_peak_torque_of_rated": round(float((one["torque"] / J.rated).max()), 2),
           "push_speed_of_noload": dict(zip(r.joints, (one["speed"] / J.noload).round(2).tolist())),
           "push_torque_of_stall": dict(zip(r.joints, (one["torque"] / J.stall).round(2).tolist()))}
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}), flush=True)
    path.write_text(json.dumps(out, indent=1))
    if reference:
        st = J.start
        standing = st["state"][J.env.sim._q0:J.env.sim._v0] if st.get("exact") else st["qpos"][0]
        _, paths = save_reference(r, rows, reference, standing=standing, lead_s=0.5)
        print(paths, flush=True)
    cam = {"distance": 0.7, "azimuth": 90.0, "elevation": -8.0, "lookat_z": 0.08}
    film_path = film(r, rows, OUT / "pictures" / f"jump_{run_tag}.mp4", cam=cam, slow=4, follow=False)
    print(film_path, flush=True)
    # a sheet of the moments that matter: standing, deepest crouch, push, lift-off, top of the flight, touch-down, standing
    times = dict(events)
    lift = int(round(times.get("lift-off", 0.5) / J.dt)) - 1
    down = int(round(times.get("touch-down", lift * J.dt + 0.2) / J.dt)) - 1
    com_z = np.array([c for _, c, _ in trace])
    low = int(np.argmin(com_z[:lift])) if lift > 0 else 0
    apex = lift + int(np.argmax(com_z[lift:down + 1]))
    picks = [0, low, (low + lift) // 2, lift, apex, down, min(down + 10, len(rows) - 1), min(down + 40, len(rows) - 1), len(rows) - 1]
    names = ["standing", "crouch", "push", "lift-off", "top of the flight", "touch-down", "landing", "", "standing"]
    picks = [(i, f"{nm} t {i * J.dt:.2f} s: lowest point {trace[i][0] * 1000:.0f} mm, centre of mass {trace[i][1] * 1000:.0f} mm"
                 f"{'' if trace[i][2] else ', nothing touching'}") for i, nm in zip(picks, names)]
    cam_sheet = {"distance": 0.75, "azimuth": 90.0, "elevation": 0.0, "lookat_z": 0.0}
    print(film(r, rows, OUT / "pictures" / f"jump_{run_tag}_sheet.png", cam=cam_sheet, follow=False, size=(520, 300),
               sheet=picks), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    ref = None
    if "--reference" in a:
        i = a.index("--reference")
        ref, a = a[i + 1], a[:i] + a[i + 2:]
    rnd = "--randomised" in a
    a = [x for x in a if x != "--randomised"]
    main(a[0] if a else "vertical", float(a[1]) if len(a) > 1 else 0.3, ref, rnd)
