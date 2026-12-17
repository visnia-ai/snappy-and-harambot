"""The crouch: Snappy's rest pose with the power off, getting up from it and sitting back down into it (2026-12-10).

The user, after the zero-pose get-up (zero_getup.py) turned out to rub the parts the body lies on: "make the tucked
rest pose with a reverse sit-down the main route ... add animation so that I know how to place the robot when powered
off in approximately that position. Therefore, the startup and get up must be able to first align the right position
based on the actual starting position."

The crouch is where a standing Snappy ends when its torque is cut and its feet slide out: belly down (base 52 mm up,
94 standing), thighs up against their stops, knees high, toes on the floor beside the body, the arms folded in front.
Nothing has to turn on the floor to leave it: the legs are already bent the way they push.

Getting up reads where the limbs actually lie (the servos' positions at torque-on are the first targets, so nothing
jumps) and plans from there. Two plans:

- `prop` (the default; prop_plan's own description): all six limbs press down where they lie, each arm then each
  middle leg moves to its place in the air while the others hold the body, all six push up, each leg steps in.
  26 of 26 starts stand (the crouch as placed, a power cut, 24 rough placements), tilting at most 17 deg/s, peak 47%
  of stall, parts other than feet rubbing at most 6 mm.
- `staged` (zero_getup.staged_plan, the first try): rear legs lift the tail, middle legs turn forward as far as the
  arms leave room, four legs push up, the arms come down last. With the arms lying out sideways (a power cut) the
  middle legs cannot turn forward and 2 of 9 such starts tipped onto the palms (45-55 deg/s, a palm dragged 43 mm).

Sitting down is the get-up from the crouch as it is placed (`nominal`), run backwards.

    .venv/bin/python robots/crab-hd1910-hang/analysis/tuck_getup.py [--worlds 16] [--film]
        -> out/pictures/crouch_getup.mp4 (the placement, a get-up from a rough placement, the sit-down)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zero_getup as zg                                   # noqa: E402

REPO = zg.REPO
TOE_OUT = 0.19                                            # m from the body's axis: where a crouched leg's toe usually lies
SPREAD = 0.25                                             # rad either side of the crouch, per joint: a rough placement


def nominal(r, rest_height, mid_forward=0.45, tuck_margin=0.12):
    """The crouch as it should be placed: the legs as the get-up plants them (rear yaw as standing, the middle legs
    forward), the arms as standing with roll, elbow and wrist bent until the pads lie on the floor."""
    kin = zg.Kin(r)
    J = r.joints.index
    home = np.array(r.home, float)
    rise = r.home_height - rest_height
    q = home.copy()
    for leg in zg.LEGS:
        i0, i1, i2 = (J(f"{leg}_J{k}_joint") for k in range(3))
        if leg[1] == "M":
            q[i0] = -mid_forward if leg[0] == "L" else mid_forward
        q[i1] = (r.limits[i1, 1] - tuck_margin) if home[i1] > 0 else (r.limits[i1, 0] + tuck_margin)
        floor = kin.foot(home, f"{leg}_foot")[2] + rise
        lo, hi = 0.0, home[i2]
        for _ in range(50):
            m = 0.5 * (lo + hi)
            z = kin.foot(np.concatenate([q[:i2], [m], q[i2 + 1:]]), f"{leg}_foot")[2] - floor
            lo, hi = (m, hi) if z > 0 else (lo, m)
        q[i2] = 0.5 * (lo + hi)
    for arm in ("LF", "RF"):
        pad = f"{arm}_claw_pad"
        p = kin.foot(home, pad)
        for k in range(1, 9):
            q, err = zg.reach(kin, q, arm, pad, np.array([p[0], p[1], p[2] + rise * k / 8]))
            if err > 1e-3:
                raise RuntimeError(f"{arm}: no pose with its pad on the floor under the lying body")
    return np.clip(q, r.limits[:, 0] + 0.01, r.limits[:, 1] - 0.01)


def limp(r, q, z, seconds=2.0, friction=1.0):
    """The whole state after `seconds` with the torque off, from joint angles q set down with the base at z."""
    import mujoco
    if r.bam is None:
        raise RuntimeError("limp needs torque motors (the BAM servo model): ctrl = 0 is then torque off")
    m, d = r.model, mujoco.MjData(r.model)
    mujoco.mj_resetData(m, d)
    d.qpos[r.base_qpos + 3] = 1.0
    d.qpos[r.base_qpos + 2] = z
    d.qpos[r.qpos_adr] = q
    d.ctrl[:] = 0.0
    keep = m.geom_friction.copy()
    m.geom_friction[:, 0] *= friction
    for _ in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d)
    m.geom_friction[:] = keep
    return d.qpos.copy()


def collapsed(r):
    """Where a standing Snappy ends with its torque cut on a slippery floor (a quarter of the usual friction)."""
    return limp(r, np.array(r.home, float), r.home_height + 0.002, 5.0, 0.25)


def middle_yaw(r, q, want=0.45, clear=0.006, lift=0.25):
    """Per middle leg, the yaw nearest `want` rad forward that it can turn to from where it lies (q) with its toe
    lifted, staying `clear` m from the arm of its side as that arm lies."""
    import mujoco
    m, d = r.model, mujoco.MjData(r.model)
    J = r.joints.index
    geoms = lambda names: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.split("_")[0] in names
                           and m.geom_contype[g] | m.geom_conaffinity[g]]
    out = {}
    for leg, arm in (("LM", "LF"), ("RM", "RF")):
        i0, i2 = J(f"{leg}_J0_joint"), J(f"{leg}_J2_joint")
        target = float(np.clip(-want if leg[0] == "L" else want, r.limits[i0, 0] + 0.03, r.limits[i0, 1] - 0.03))
        a, b = geoms({leg}), geoms({arm})
        best = float(q[i0])
        for yaw in np.linspace(q[i0], target, 31)[1:]:
            d.qpos[:] = 0.0
            d.qpos[r.base_qpos + 3] = 1.0
            d.qpos[r.qpos_adr] = q
            d.qpos[r.qpos_adr[i0]] = yaw
            mujoco.mj_kinematics(m, d)
            gap = min(mujoco.mj_geomDistance(m, d, x, y, 0.05, None) for x in a for y in b)
            if gap < clear:
                break
            best = float(yaw)
        out[leg] = best
    return out


def getup_plan(r, start, **kw):
    """The get-up from the whole state `start` (qpos): (plan, seconds, the middle legs' yaws)."""
    q = start[r.qpos_adr]
    yaws = middle_yaw(r, q)
    plan, T = zg.staged_plan(r, float(start[r.base_qpos + 2]), q_start=q, mid_yaw=yaws, arm_down="straight", **kw)
    return plan, T, yaws


class ModelKin(zg.Kin):
    """The model's kinematics with the fields crouch_planner wants."""

    def __init__(self, r, rest_height):
        super().__init__(r)
        self.joints, self.feet, self.home, self.limits = r.joints, r.feet, np.array(r.home, float), r.limits
        self.home_height, self.rest_height = r.home_height, rest_height


def prop_plan(r, start, **kw):
    """crouch_planner.plan_getup from the whole state `start` (qpos), on the model's own kinematics."""
    import crouch_planner
    return crouch_planner.plan_getup(ModelKin(r, float(start[r.base_qpos + 2])), start[r.qpos_adr], **kw)


def export(r, placed, out):
    """crouch_planner.npz: every foot's chain of links from the base, for NumpyKin."""
    import mujoco
    from robogym.robot import PREFIX
    m = r.model
    d = dict(joints=np.array(r.joints), feet=np.array(r.feet), home=np.array(r.home, float), limits=np.array(r.limits, float),
             placed=np.array(placed[r.qpos_adr], float), home_height=r.home_height, rest_height=float(placed[r.base_qpos + 2]),
             model_hash=np.array(r.model_hash))
    base = int(m.jnt_bodyid[[j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]])
    adr = {int(a): k for k, a in enumerate(r.qpos_adr)}
    for f in r.feet:
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, PREFIX + f)
        chain, b = [], int(m.site_bodyid[site])
        while b != base:
            chain.append(b)
            b = int(m.body_parentid[b])
        rows = dict(pos=[], quat=[], anchor=[], axis=[], joint=[], zero=[])
        for b in chain[::-1]:
            js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
            if len(js) > 1 or (js and m.jnt_type[js[0]] != mujoco.mjtJoint.mjJNT_HINGE):
                raise RuntimeError(f"{m.body(b).name}: not one hinge")
            rows["pos"].append(m.body_pos[b]); rows["quat"].append(m.body_quat[b])
            rows["anchor"].append(m.jnt_pos[js[0]] if js else np.zeros(3)); rows["axis"].append(m.jnt_axis[js[0]] if js else [0, 0, 1])
            rows["joint"].append(adr[int(m.jnt_qposadr[js[0]])] if js else -1)
            rows["zero"].append(m.qpos0[m.jnt_qposadr[js[0]]] if js else 0.0)
        for k, v in rows.items():
            d[f"{f}/{k}"] = np.array(v)
        d[f"{f}/site"] = np.array(m.site_pos[site])
    np.savez(out, **d)
    # the same answers as the model's: feet within 0.01 mm over random poses, and the same plan
    import crouch_planner
    nk, mk = crouch_planner.NumpyKin(out), ModelKin(r, float(placed[r.base_qpos + 2]))
    rng = np.random.default_rng(0)
    worst = max(np.abs(nk.foot(q, f) - mk.foot(q, f)).max() for q in rng.uniform(r.limits[:, 0], r.limits[:, 1], (50, len(r.joints))) for f in r.feet)
    a, Ta = crouch_planner.plan_getup(nk, placed[r.qpos_adr])
    b, Tb = crouch_planner.plan_getup(mk, placed[r.qpos_adr])
    diff = max(np.abs(a(t) - b(t)).max() for t in np.linspace(0, Ta, 200))
    print(out, "| feet differ from the model's by at most", f"{1000 * worst:.4f} mm | plans differ by at most", f"{diff:.5f} rad | seconds", Ta, Tb)
    if worst > 1e-5 or diff > 1e-3:
        raise RuntimeError("the numpy kinematics do not match the model's")


def starts(r, around, z, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q = np.clip(around + rng.uniform(-SPREAD, SPREAD, len(around)), r.limits[:, 0] + 0.01, r.limits[:, 1] - 0.01)
        out.append(limp(r, q, z + 0.03))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(REPO / "gym" / "robots" / "crab-hd1910-hang.toml"))
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--plan", default="prop", choices=("prop", "staged"))
    ap.add_argument("--export", action="store_true", help="write crouch_planner.npz beside this file and stop")
    a = ap.parse_args()
    from robogym.robot import load_robot
    r = load_robot(a.manifest, n_variants=16)
    fallen = collapsed(r)
    rest = float(fallen[r.base_qpos + 2])
    nom = nominal(r, rest)
    placed = limp(r, nom, rest + 0.01)
    print("crouch, base", round(1000 * rest, 1), "mm up; as placed, limp:", dict(zip(r.joints, np.round(placed[r.qpos_adr], 2).tolist())))
    if a.export:
        export(r, placed, Path(__file__).resolve().parent / "crouch_planner.npz")
        return
    cases = [("placed", placed), ("power cut while standing", fallen)]
    cases += [(f"rough {k}", s) for k, s in enumerate(starts(r, placed[r.qpos_adr], rest, a.worlds))]
    cases += [(f"rough from collapsed {k}", s) for k, s in enumerate(starts(r, fallen[r.qpos_adr], rest, a.worlds // 2, seed=1))]
    keys = ("standing", "min_up", "peak_over_stall", "peak_servo", "rms_over_rated", "peak_roll_pitch_rate_deg_s", "peak_drop_speed_mm_s")
    agg, filmed = [], {}
    for name, s in cases:
        if a.plan == "prop":
            (plan, T), yaws = prop_plan(r, s), {}
        else:
            plan, T, yaws = getup_plan(r, s)
        res, rows = zg.run(r, lambda t: plan(max(t - 0.6, 0.0)), T + 0.6, s[None], B=1, variants=False, keep=True)
        res["rub_mm"] = zg.rubbing(r, rows)
        agg.append(res)
        if name in ("placed", "rough 3"):
            filmed[name] = rows
        print(name, {k: res[k] for k in keys}, "middle yaw", {k: round(v, 2) for k, v in yaws.items()}, "rub", res["rub_mm"],
              "foot slide", {f: v[0] for f, v in res["loaded_slide_mm"].items()}, flush=True)
    print("standing", sum(x["standing"] for x in agg), "of", len(agg), "| worst rub mm", max(max(x["rub_mm"].values(), default=0) for x in agg),
          "| worst foot slide mm", max(v[0] for x in agg for v in x["loaded_slide_mm"].values()),
          "| worst peak/stall", max(x["peak_over_stall"] for x in agg), "| fastest roll/pitch deg/s", max(x["peak_roll_pitch_rate_deg_s"] for x in agg))
    # the same get-up in the randomised worlds (friction, mass, servo strength), from the crouch as placed
    plan, T = prop_plan(r, placed) if a.plan == "prop" else getup_plan(r, placed)[:2]
    print("randomised worlds:", json.dumps(zg.run(r, plan, T, placed[None], B=a.worlds)))
    # sitting down: the placed get-up backwards, from standing
    stand = np.array(filmed["placed"][-1])
    sit = lambda t: plan(max(T - max(t - 0.5, 0.0), 0.0))
    res, rows = sit_run(r, sit, T + 0.5, stand)
    print("sit-down:", json.dumps(res))
    if a.film:
        hold = lambda row, s: [row] * int(s / r.dt)
        seq = hold(filmed["placed"][0], 2.0) + filmed["rough 3"] + hold(filmed["rough 3"][-1], 0.5) + rows
        zg.film(r, seq, REPO / "robots" / "crab-hd1910-hang" / "out" / "pictures" / "crouch_getup.mp4")


def sit_run(r, plan, T, start, limp_s=2.0):
    """One world through the sit-down from the standing state `start`, then the torque off for `limp_s`."""
    import mujoco
    from robogym.sim import BatchSim
    sim = BatchSim(r, 1, seed=1, variants=False)
    sim.set_state(None, start[None])
    rows, tq, gyro, vz = [], [], [], []
    for k in range(int(round(T / r.dt))):
        sim.step(np.asarray(plan(k * r.dt))[None])
        rows.append(sim.qpos[0].copy()); tq.append(np.asarray(sim.reading("torque"))[0].copy())
        gyro.append(np.asarray(sim.reading("gyro"))[0].copy()); vz.append(float(np.asarray(sim.base_vel)[0, 2]))
    sim.close()
    tq, gyro = np.array(tq), np.array(gyro)
    end = rows[-1]
    after = limp(r, end[r.qpos_adr], float(end[r.base_qpos + 2]), limp_s)
    m, d = r.model, mujoco.MjData(r.model)
    off = []                                             # torque off: the settle, filmed at the control rate
    d.qpos[:] = end
    d.ctrl[:] = 0.0
    n = int(round(r.dt / m.opt.timestep))
    for k in range(int(round(limp_s / m.opt.timestep))):
        mujoco.mj_step(m, d)
        if k % n == 0:
            off.append(d.qpos.copy())
    res = dict(seconds=round(T, 2), end_height_mm=round(1000 * float(end[r.base_qpos + 2]), 1),
               peak_over_stall=round(float((np.abs(tq).max(0) / r.stall_nm).max()), 2),
               peak_roll_pitch_rate_deg_s=round(float(np.degrees(np.abs(gyro[:, :2]).max())), 1),
               peak_drop_speed_mm_s=round(-1000 * min(vz), 1), rub_mm=zg.rubbing(r, rows),
               limp_moves_max_rad=round(float(np.abs(after[r.qpos_adr] - end[r.qpos_adr]).max()), 3),
               limp_height_mm=round(1000 * float(after[r.base_qpos + 2]), 1))
    return res, rows + off


if __name__ == "__main__":
    main()
