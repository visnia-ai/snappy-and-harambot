"""Stress trials for the Studio controller: random scripts on a robot and a floor it was not tuned on.

Three things are drawn per trial, each from its own random stream of the trial's seed, so a level only changes
the robot and never the script or the floor:
- the script (`plan`): gestures, velocity commands, pushes of every strength at random times and bearings,
  quick series of small pushes ("burst"), chains of skills, running and skating;
- the floor: flat, a soft mat of random stiffness, or a procedural field (slope, smooth relief, raised plates);
- the robot (mico/plant.py), at level "mild" or "stress"; "fitted" keeps the fitted model.

A trial is never reset: after a fall the get-up runs and the script goes on. Balance, recovery from each push,
each skill, command tracking, jitter and the supply are scored separately.

Seeds: `SPLITS` keeps the trials used while changing a controller ("dev", "dev2") apart from the ones that
judge it. Nothing may be tuned on a held-out trial, and one that has been read is development data from then
on: "heldout" was read on 2026-12-13, so "heldout2" judges what was changed after it. The robots of "dev2" and
"heldout2" also have a lead to each servo (LEAD_SPLITS, mico/plant.py).
"""
from __future__ import annotations

from collections import Counter
import copy
from functools import lru_cache
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter

from mico import plant as plant_model
from mico.env import ACT_JOINTS, MicoWalkEnv, heading_yaw, robot_like, task_config
from mico.stability import ContactMonitor, oscillation, quiet_frames, within_budget
from mico.terrain import FIELD_ELEVATION, RELIEF

FAMILIES = ("stand", "walk", "shove", "sequence", "run", "skate", "burst")  # seed_of: append only
LEVELS = ("fitted", "mild", "stress")
SPLITS = {"dev": 510_000, "heldout": 730_000, "dev2": 910_000, "heldout2": 1_130_000}
# The second pair's robots also have a lead between the rail and each servo (mico/plant.py, after the bench
# recordings' voltage readings). "heldout" was read on 2026-12-13 and has been development data since.
LEAD_SPLITS = ("dev2", "heldout2")
PUSHES = dict(light=(.05, .15), medium=(.15, .35), intermediate=(.35, 1.0), big=(1.0, 1.5))
WARMUP_S = 2.
SKILLS = {  # name: (state that must be reached, seconds allowed after the request to be standing again)
    "wave": ("wave", 6.), "salute": ("salute", 6.), "kick": ("kick", 10.), "chest_beat": ("chest_beat", 10.),
    "somersault": ("somersault", 12.), "reverse_somersault": ("reverse_somersault", 12.),
    "pushup": ("pushup", 22.), "sit": ("sitting", 8.), "dance": ("dance", 8.), "fours": ("fours", 9.),
    "walk": ("walk", 4.), "run": ("run", 6.),
}


def seed_of(split, family, index):
    return SPLITS[split] + 10_000 * FAMILIES.index(family) + index


# ------------------------------------------------------------------------------------------------ floor
def write_field(env, rng):
    """Heights for this trial: a slope, smooth relief and raised plates. The robot is set down on it."""
    m, d = env.model, env.data
    nrow, ncol = int(m.hfield_nrow[0]), int(m.hfield_ncol[0])
    extent = float(m.hfield_size[0, 1])
    cell = 2 * extent / (nrow - 1)
    first = (ncol - 1) // 2  # the columns from here on are the patch under the robot, world x -extent..extent
    cols = ncol - first
    x = np.linspace(-extent, extent, cols)[None, :]
    y = np.linspace(-extent, extent, nrow)[:, None]
    slope, direction = math.radians(rng.uniform(0., 2.5)), rng.uniform(0., math.tau)
    relief, length = rng.uniform(.004, .016), rng.uniform(.06, .30)
    h = math.tan(slope) * (math.cos(direction) * x + math.sin(direction) * y)
    noise = gaussian_filter(rng.standard_normal((nrow, cols)), length / cell, mode="wrap")
    h = h + noise / noise.std() * relief / 5.  # about `relief` from trough to crest nearby
    plates = int(rng.poisson(.4 * (2 * extent) ** 2))
    corner = rng.uniform(-extent, extent, (plates, 2))
    size = rng.uniform(.15, .5, (plates, 2))
    height = rng.uniform(.003, .008, plates)
    lo = np.clip(((corner + extent) / cell).astype(int), 0, None)
    hi = lo + np.maximum(1, (size / cell).astype(int))
    for (c0, r0), (c1, r1), z in zip(lo, hi, height):
        h[r0:r1, c0:c1] += z
    h -= h.min()
    if h.max() >= FIELD_ELEVATION:
        raise ValueError("The field is taller than its heightfield")
    data = np.zeros((nrow, ncol), np.float32)
    data[:, first:] = h / FIELD_ELEVATION
    m.hfield_data[:] = data.ravel()
    # reset() left the robot RELIEF above a level floor. Put it just above the ground under its feet.
    col, row = ((d.qpos[:2] + extent) / cell).round().astype(int)
    reach = max(1, round(.08 / cell))
    under = h[max(0, row - reach):row + reach + 1, max(0, col - reach):col + reach + 1].max()
    d.qpos[2] += under - RELIEF + .002
    mujoco.mj_forward(m, d)
    return dict(slope_deg=round(math.degrees(slope), 2), relief_mm=round(1000 * relief, 1),
                relief_length_m=round(length, 3), plates_per_m2=.4)


# ------------------------------------------------------------------------------------------------ scripts
def _push(rng, classes, weights=None):
    name = str(rng.choice(classes, p=weights))
    return name, float(rng.uniform(*PUSHES[name])), float(rng.uniform(-180., 180.))


def _gesture(rng):
    from mico.stand_balance import pose

    a = lambda: float(rng.uniform(.5, 1.))
    kind = rng.integers(7)
    if kind == 0:
        return pose(left=a())
    if kind == 1:
        return pose(right=a())
    if kind == 2:
        return pose(left=a(), right=a())
    if kind == 3:
        s = float(rng.choice([-1., 1.])) * a()
        return pose(left_forward=s, right_forward=s * float(rng.choice([-1., 1.])))
    angle, r = rng.uniform(0., math.tau), a()
    head = dict(yaw=r * math.cos(angle), pitch=r * math.sin(angle))
    if kind == 4:
        return pose(**head)
    return pose(**{("left", "right")[kind - 5]: a()}, **head)


def _walk_command(rng):
    kind = rng.choice(6, p=[.35, .2, .1, .1, .1, .15])
    sign = float(rng.choice([-1., 1.]))
    if kind == 0:
        return [float(rng.uniform(.1, .24)), 0., 0.]
    if kind == 1:
        return [float(rng.uniform(.1, .22)), 0., sign * float(rng.uniform(.15, .5))]
    if kind == 2:
        return [0., 0., sign * float(rng.uniform(.3, .6))]
    if kind == 3:
        return [0., sign * float(rng.uniform(.04, .08)), 0.]
    if kind == 4:
        return [-float(rng.uniform(.04, .1)), 0., 0.]
    return [0., 0., 0.]


def plan(family, rng):
    """Events (seconds, operation, argument), the skills to score, the floor and the trial's length."""
    from mico.stand_balance import pose

    floor = str(rng.choice(["flat", "soft", "field"], p=[.35, .15, .5]))
    events, skills = [], []
    if family == "stand":
        t = 1.
        while t < 26.:
            if rng.uniform() < .6:
                hold = float(rng.uniform(1.5, 3.5))
                events.append((t, "pose", _gesture(rng)))
                if rng.uniform() < .5:
                    events.append((t + float(rng.uniform(.2, hold)), "push", _push(rng, ["light", "medium"])))
                events.append((t + hold, "pose", pose()))
                t += hold + float(rng.uniform(1.5, 2.5))
            else:
                events.append((t, "push", _push(rng, ["light", "medium"])))
                t += float(rng.uniform(2.5, 4.))
        seconds = 30.
    elif family == "walk":
        t = .5
        while t < 32.:
            hold = float(rng.uniform(2., 5.))
            events.append((t, "command", _walk_command(rng)))
            if rng.uniform() < .45:
                events.append((t + float(rng.uniform(.3, hold - .2)), "push", _push(rng, ["light", "medium"])))
            t += hold
        events.append((t, "command", [0., 0., 0.]))
        seconds = t + 6.
    elif family == "shove":
        mode = str(rng.choice(["stand", "walk", "start", "release"], p=[.45, .3, .125, .125]))
        shove = _push(rng, ["intermediate", "big"], [.6, .4])
        speed = float(rng.uniform(.12, .24))
        if mode == "stand":
            at = float(rng.uniform(1., 2.))
            events.append((at, "push", shove))
        else:
            events.append((.5, "command", [speed, 0., 0.]))
            if mode == "start":
                at = .5 + float(rng.uniform(.08, .3))
                stop = at + 3.5
            elif mode == "walk":
                at = float(rng.uniform(3., 4.))
                stop = at + 3.5
            else:
                stop = float(rng.uniform(3., 4.))
                at = stop + float(rng.uniform(0., .2))
            events += [(at, "push", shove), (stop, "command", [0., 0., 0.])]
        seconds = at + 16.  # long enough for a get-up, so a fall that ends standing is told from one that doesn't
        floor = f"{floor}:{mode}"
    elif family == "sequence":
        t = 1.
        names = ["wave", "salute", "kick", "chest_beat", "somersault", "reverse_somersault", "pushup", "sit",
                 "dance", "fours", "walk", "run"]
        for name in rng.permutation(names)[:6]:
            name = str(name)
            state, allowed = SKILLS[name]
            if name == "sit":
                up = t + float(rng.uniform(4., 7.))
                events += [(t, "sit", None), (up, "stand", None)]
            elif name == "dance":
                up = t + float(rng.uniform(4., 7.))
                events += [(t, "dance", None), (up, "stand", None)]
            elif name == "fours":
                up = t + 8.
                events += [(t, "fours", None), (t + 3., "command", [.12, 0., 0.]),
                           (t + 6., "command", [0., 0., 0.]), (up, "stand", None)]
            elif name in ("walk", "run"):
                up = t + float(rng.uniform(3., 6.))
                cmd = _walk_command(rng) if name == "walk" else [float(rng.uniform(.4, .6)), 0., 0.]
                if name == "walk" and not any(cmd):
                    cmd = [.2, 0., 0.]
                events += [(t, "command", cmd), (up, "command", [0., 0., 0.])]
            else:
                up = t
                events.append((t, name, None))
            skills.append((t, name, up + allowed))
            t = up + allowed + float(rng.uniform(.5, 2.))
            if rng.uniform() < .3:
                events.append((t - .3, "push", _push(rng, ["light", "medium"], [.7, .3])))
                t += 4.  # the push is judged before the next skill starts
        seconds = t + 2.
    elif family == "run":
        t = .5
        for _ in range(2):
            hold = float(rng.uniform(4., 8.))
            cmd = [float(rng.uniform(.4, .65)), 0., float(rng.uniform(-.15, .15))]
            events.append((t, "command", cmd))
            if rng.uniform() < .5:
                events.append((t + float(rng.uniform(1., hold)), "push", _push(rng, ["light"])))
            events.append((t + hold, "command", [0., 0., 0.]))
            skills.append((t, "run", t + hold + SKILLS["run"][1]))
            t += hold + SKILLS["run"][1] + float(rng.uniform(.5, 2.))
        seconds = t + 1.
    elif family == "burst":
        # Small pushes in quick succession on a standing robot, each from a new bearing (the user, 2026-12-13, in
        # Studio: a fast series fells it although each push alone is recovered). Two series a trial, far enough
        # apart for a get-up; a series is judged as one event.
        t, bursts = 1.5, []
        for _ in range(2):
            gap, count = float(rng.uniform(.2, .8)), int(rng.integers(3, 9))
            for k in range(count):
                events.append((t + k * gap, "push", ("burst", float(rng.uniform(.15, .3)),
                                                     float(rng.uniform(-180., 180.)))))
            bursts.append((t, t + (count - 1) * gap, count, gap))
            t += (count - 1) * gap + 14.
        seconds = t - 8.
    elif family == "skate":
        kind = str(rng.choice(["glide", "fast", "leg"]))
        sign = float(rng.choice([-1., 1.]))
        if kind == "glide":
            v, turn = float(rng.uniform(.12, .2)), float(rng.uniform(.2, .35))
            a, b = float(rng.uniform(4., 6.)), float(rng.uniform(8., 10.))
            events = [(0., "command", [v, 0., 0.]), (a, "command", [v, 0., sign * turn]),
                      (b, "command", [v, 0., -sign * turn]), (b + 4., "command", [0., 0., 0.])]
        elif kind == "fast":
            v = float(rng.uniform(.28, .35))
            events = [(0., "command", [v, 0., 0.]), (float(rng.uniform(7., 9.)), "command", [.30, 0., sign * .25]),
                      (16., "command", [0., 0., 0.])]
        else:
            events = [(0., "command", [.14, 0., 0.]), (4., "command", [.14, sign, 0.]),
                      (float(rng.uniform(10., 12.)), "command", [.14, 0., 0.]), (15., "command", [0., 0., 0.])]
        if rng.uniform() < .5:
            events.append((float(rng.uniform(1., 12.)), "push", ("light", float(rng.uniform(.03, .08)),
                                                                 float(rng.uniform(-180., 180.)))))
        seconds = events[3 if kind == "glide" else 2 if kind == "fast" else 3][0] + 7.
        floor = f"flat:{kind}"
    else:
        raise ValueError(f"Unknown family {family!r}")
    script = dict(events=sorted(events, key=lambda e: e[0]), skills=skills, floor=floor, seconds=seconds)
    if family == "burst":
        script["bursts"] = bursts
    return script


# ------------------------------------------------------------------------------------------------ worlds
@lru_cache(maxsize=16)
def _world(kind, extent, options=()):
    """options: TaskConfig overrides as sorted (name, value) pairs, for comparing controller settings."""
    cfg = task_config("walk", terrain=kind, terrain_random_starts=kind == "field", terrain_extent=extent,
                      randomize=False, init_joint_noise=0., init_base_velocity=0., init_base_angvel=0.,
                      obs_noise=0., push_velocity=0., episode_seconds=1e6, **{**robot_like(), **dict(options)})
    return MicoWalkEnv(config=cfg)


@lru_cache(maxsize=1)
def _skate_world(options=()):
    from mico.rollerblade import RollerbladeEnv, skating_config

    cfg = skating_config(randomize=False, obs_noise=0., push_velocity=0., episode_seconds=1e6,
                         action_delay=robot_like()["action_delay"], **dict(options))
    env = RollerbladeEnv(cfg)
    env.fixed_command = np.zeros(3)
    return env


@lru_cache(maxsize=32)
def policy(path):
    import torch

    from mico.skills import load_policy

    torch.set_num_threads(1)
    actor = load_policy(Path(path))
    actor.norm.venv = None
    return actor


def _robot(env, seed, level, skating=False, voltage=None):
    """Attach this trial's robot. The fitted level changes nothing, unless a stiff supply voltage is asked for."""
    if level == "fitted":
        if voltage is not None:
            env.plant = plant_model.nominal(len(ACT_JOINTS), open_circuit_v=float(voltage))
            return dict(open_circuit_v=float(voltage), series_ohm=0.)
        return {}
    rng = np.random.default_rng([seed, 13])
    friction = env.model.geom_friction[env.floor_ids, 0].copy()
    factors = plant_model.perturb_model(env, rng, level)
    if skating:  # the wheels' contact model was fitted on this floor
        env.model.geom_friction[env.floor_ids, 0] = friction
        factors.pop("floor_friction")
    leads = any(SPLITS[split] <= seed < SPLITS[split] + 10_000 * len(FAMILIES) for split in LEAD_SPLITS)
    env.plant = p = plant_model.sample(rng, len(ACT_JOINTS), level, voltage=voltage, seed=seed, leads=leads)
    factors.update(source=p.source, open_circuit_v=round(p.open_circuit_v, 3), series_ohm=round(p.series_ohm, 4),
                   motor_kt=round(float(p.kt.mean()), 4), motor_ohm=round(float(p.resistance.mean()), 4),
                   backlash_deg=round(float(np.degrees(p.backlash).mean()), 3),
                   gyro_noise=round(p.gyro_noise, 4), tilt_bias_deg=round(float(np.degrees(np.hypot(*p.tilt_bias))), 3),
                   imu_age_ms=round(1000 * p.imu_age, 2), encoder_noise=round(p.encoder_noise, 3),
                   missed_cycle=round(p.missed_cycle, 4))
    if leads:
        factors["lead_ohm"] = round(float(p.lead_ohm.mean()), 4)
    if getattr(env, "supply", None) is not None:
        env.supply.set_source(p.source)  # as the operator tells the runtime which supply it is on
    mujoco.mj_forward(env.model, env.data)
    return factors


def _jitter(samples, states, dt, threshold):
    report, hit = oscillation(samples, ACT_JOINTS, dt, threshold_deg=threshold, frames=True)
    by_state = Counter(np.asarray(states)[hit].tolist())
    report["by_state_s"] = {k: round(v * dt, 2) for k, v in by_state.items()}
    samples = np.asarray(samples)
    each = {name: oscillation(samples[:, [i]], [name], dt, threshold_deg=threshold)["seconds"]
            for i, name in enumerate(ACT_JOINTS)}
    report["by_joint_s"] = {k: round(v, 2) for k, v in each.items() if v}
    return report


def _supply(env, warmup):
    """Times are the script's: zero when the warm-up ends."""
    report = dict(peak_a=round(float(env.peak_a), 3), current_ok=within_budget(env.peak_a))
    if env.plant is not None:
        report.update(env.plant.summary())
        for key in ("voltage_stop_s", "bms_trip_s"):
            if report[key] is not None:
                report[key] = round(report[key] - warmup, 2)
    return report


def _stopped(supply, falls, states):
    """When the supply would have ended the run (script time), else infinity: the Pi runtime's voltage rule
    releasing torque, or the BMS opening on overcurrent.

    The simulation goes on, but the robot would be on the floor without power: it is recorded as a fall, and no
    later push, skill or stand counts.
    """
    ends = [(supply[key], reason) for key, reason in (("voltage_stop_s", "low-voltage stop"),
                                                      ("bms_trip_s", "BMS overcurrent trip"))
            if supply.get(key) is not None]
    if not ends:
        return math.inf
    stop, reason = min(ends)
    index = min(len(states) - 1, max(0, round(stop / .02)))
    falls.append((stop, reason, states[index] if states else "stand"))
    falls.sort(key=lambda f: f[0])
    return stop


# ------------------------------------------------------------------------------------------------ trials
def body_trial(paths, family, seed, level, voltage=None, options=()):
    from mico.skills import SkillController

    script = plan(family, np.random.default_rng([seed, 11]))
    kind, _, mode = script["floor"].partition(":")
    extent = 3. if family == "stand" else 5. if family in ("shove", "burst") else 12.
    env = copy.deepcopy(_world(kind, extent, options))
    env.reset(seed=seed)
    floor_rng = np.random.default_rng([seed, 12])
    factors = dict(delay_ms=round(1000 * env.delay_substeps * env.model.opt.timestep, 1))
    if kind == "field":
        factors.update(write_field(env, floor_rng))
    elif kind == "soft":
        env.model.geom_solref[env.floor_id, 0] = factors["mat_solref_s"] = round(float(floor_rng.uniform(.03, .07)), 4)
    factors.update(_robot(env, seed, level, voltage=voltage))
    needed = {"walk", "getup", "recovery", "run", "posture", "knuckle_walk", "pushup", "somersault",
              "reverse_somersault", "dance", "kick", "chest_beat"}
    if family in ("stand", "walk", "shove", "burst"):
        needed = {"walk", "getup", "recovery"}
    elif family == "run":
        needed = {"walk", "run", "getup", "recovery"}
    ctl = SkillController(env, {k: policy(paths[k]) for k in needed if k in paths})
    d, dt = env.data, env.dt
    warm, length = round(WARMUP_S / dt), round(script["seconds"] / dt)
    ticks = {}
    for t, op, arg in script["events"]:
        ticks.setdefault(round(t / dt), []).append((op, arg))
    monitor = ContactMonitor(dt)
    q, targets, states, speeds, up, velocity, pushes, falls, commands = [], [], [], [], [], [], [], [], []
    ready, left_field, command = 0, False, np.zeros(3)
    lifted = True
    for i in range(-warm, length):
        for op, arg in ticks.get(i, ()):
            if op == "command":
                command = np.array(arg)
                ctl.set_command(arg)
            elif op == "pose":
                env.body_control.stand_pose.levels = arg
            elif op == "push":
                name, strength, bearing = arg
                heading = heading_yaw(env._base_rotation()) + math.radians(bearing)
                ctl.push(strength * np.array([math.cos(heading), math.sin(heading)]))
                pushes.append(dict(t=round(i * dt, 2), kind=name, strength=round(strength, 3),
                                   bearing_deg=round(bearing, 1), state=ctl.state))
            else:
                getattr(ctl, op)()
        state = ctl.state
        ctl.step()
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            raise RuntimeError(f"Nonfinite simulation: {family} {seed} {level}")
        feet, body, _, head = env._contacts()
        reason = monitor.update(state, ctl.state, body, head)
        lifted = lifted or not (body or head)
        if reason:
            monitor.frames = 0
            # One fall until the head and torso have been off the floor again: a robot that stays down (a get-up
            # declined on a low battery) or never lifts itself in a failed get-up has fallen once.
            if not falls or (lifted and i * dt - falls[-1][0] > 3.):
                falls.append((round(i * dt, 2), reason, state))
                lifted = False
        R, v = env._base_rotation(), d.qvel
        joint, gyro, planar = np.abs(v[env.act_qvel]).mean(), np.linalg.norm(v[3:6]), np.linalg.norm(v[:2])
        if i < 0:
            steady = (ctl.state == "stand" and feet.all() and R[2, 2] > math.cos(math.radians(8))
                      and quiet_frames(joint, gyro, planar))
            ready = ready + 1 if steady else 0
            continue
        q.append(d.qpos[env.act_qpos].copy())
        targets.append(env.targets.copy())
        states.append(ctl.state)
        speeds.append((joint, gyro, planar))
        up.append(R[2, 2])
        velocity.append((float(-v[:2] @ R[:2, 1]), float(v[5])))
        commands.append(command)
        if kind == "field" and np.abs(d.qpos[:2]).max() > extent - .4:
            left_field = True
            break
    n = len(states)
    states_a, up, velocity, commands = np.array(states), np.array(up), np.array(velocity), np.array(commands)
    supply = _supply(env, warm * dt)
    stop = _stopped(supply, falls, states)
    fall_times = np.array([f[0] for f in falls])
    for p in pushes:
        end = min(n - 1, round((p["t"] + 4.) / dt))
        fell = bool(((fall_times > p["t"] - 1e-9) & (fall_times <= p["t"] + 4.)).any()) or p["t"] >= stop
        p["fell"] = fell
        # On its feet four seconds later, or busy with the script's next skill, and never through a get-up.
        upright = states_a[end] not in ("stand", "walk", "run") or up[end] > .93
        p["recovered"] = bool(not fell and upright and not np.any(states_a[round(p["t"] / dt):end + 1] == "getup"))
    bursts = []
    for first, last, count, gap in script.get("bursts", ()):
        a, end = round(first / dt), min(n - 1, round((last + 4.) / dt))
        if a >= n:
            continue  # the trial ended before this series: the robot had left the field
        fell = bool(((fall_times > first - 1e-9) & (fall_times <= last + 4.)).any()) or first >= stop
        upright = states_a[end] in ("stand", "walk") and up[end] > .93
        bursts.append(dict(t=round(first, 2), pushes=count, gap_s=round(gap, 2), standing=bool(states_a[a] == "stand"),
                           fell=fell, stepped=bool(np.any(states_a[a:end + 1] == "walk")),
                           recovered=bool(not fell and upright and not np.any(states_a[a:end + 1] == "getup"))))
    # Requests the controller refused on a low battery (mico/supply.py), in script time.
    declined = [(round(t - warm * dt, 2), request) for t, request in getattr(ctl, "declined", ())]
    refused = np.array([t for t, _ in declined])
    skills = []
    for t, name, deadline in script["skills"]:
        a, b = round(t / dt), min(n, round(deadline / dt))
        window = states_a[a:b]
        fell = bool(((fall_times >= t) & (fall_times <= deadline)).any()) or t >= stop
        reached = bool((window == SKILLS[name][0]).any())
        skills.append(dict(name=name, t=round(t, 2), reached=reached, fell=fell,
                           completed=bool(reached and not fell and len(window) and window[-1] == "stand"),
                           declined=bool(not reached and ((refused >= t - .05) & (refused <= t + 1.)).any())))
        if name == "run" and reached:
            running = window == "run"
            skills[-1]["speed_ratio"] = round(float(velocity[a:b, 0][running].mean() / commands[a, 0]), 3)
    tracking = []
    if family == "walk":
        change = [0, *(np.flatnonzero(np.any(np.diff(commands, axis=0) != 0, axis=1)) + 1), n]
        for a, b in zip(change[:-1], change[1:]):
            if (b - a >= round(2.5 / dt) and np.all(states_a[a:b] != "getup") and b * dt < stop
                    and not ((refused >= a * dt - .05) & (refused < b * dt)).any()):
                tail = slice(b - round(1.5 / dt), b)
                tracking.append(dict(command=commands[a].round(3).tolist(),
                                     forward=round(float(velocity[tail, 0].mean()), 3),
                                     yaw=round(float(velocity[tail, 1].mean()), 3)))
    joint, gyro, planar = np.array(speeds).T
    tail = slice(n - round(2. / dt), n)
    quiet = bool(not left_field and n >= round(2. / dt) and states_a[-1] == "stand" and up[tail].min() > .93
                 and quiet_frames(joint[tail], gyro[tail], planar[tail]).mean() >= .95 and stop == math.inf)
    motion, command_jitter = _jitter(q, states, dt, 1.), _jitter(targets, states, dt, 2.)
    gentle = [p for p in pushes if p["kind"] in ("light", "medium")]
    result = dict(family=family, seed=seed, level=level, floor=kind, mode=mode or None, seconds=round(n * dt, 2),
                  ready=bool(ready >= round(.4 / dt)), left_field=left_field, factors=factors,
                  falls=[list(f) for f in falls], pushes=pushes, skills=skills, tracking=tracking,
                  quiet=quiet, motion=motion, command=command_jitter, supply=supply,
                  declined=[list(x) for x in declined],
                  states=[[round(t - warm * dt, 2), state] for t, state in ctl.log])
    if family == "burst":
        result["bursts"] = bursts
    result["passed"] = bool(not falls and quiet and all(s["completed"] for s in skills)
                            and all(p["recovered"] for p in gentle) and all(b["recovered"] for b in bursts)
                            and supply["current_ok"]
                            and supply.get("voltage_stop_s") is None
                            and not motion["failed"] and not command_jitter["failed"])
    env.close()
    return result


def skate_trial(paths, seed, level, voltage=None, options=()):
    from mico.rollerblade_policy import RollerbladeController

    script = plan("skate", np.random.default_rng([seed, 11]))
    env = copy.deepcopy(_skate_world(options))
    obs, _ = env.reset(seed=seed)
    factors = dict(delay_ms=round(1000 * env.delay_substeps * env.model.opt.timestep, 1))
    factors.update(_robot(env, seed, level, skating=True, voltage=voltage))
    ctl = RollerbladeController(*(policy(paths["rollerblade_" + k]) for k in ("normal", "arc", "fast", "brake")))
    d, dt = env.data, env.dt
    warm, length = round(1.5 / dt), round(script["seconds"] / dt)
    ticks = {}
    for t, op, arg in script["events"]:
        ticks.setdefault(round(t / dt), []).append((op, arg))
    q, targets, speeds, forward, commands = [], [], [], [], []
    fall, command = None, np.zeros(3)
    for i in range(-warm, length):
        for op, arg in ticks.get(i, ()):
            if op == "command":
                env.fixed_command = env.command = command = np.array(arg, float)
            else:
                _, strength, bearing = arg
                heading = heading_yaw(env._base_rotation()) + math.radians(bearing)
                env.push(strength * np.array([math.cos(heading), math.sin(heading)]))
        obs, _, failed, _, _ = env.step(ctl.act(obs, env))
        v = d.qvel
        if failed:
            fall = round(i * dt, 2)
            break
        if i < 0:
            continue
        q.append(d.qpos[env.act_qpos].copy())
        targets.append(env.targets.copy())
        speeds.append((np.abs(v[env.act_qvel]).mean(), np.linalg.norm(v[3:6]), np.linalg.norm(v[:2])))
        forward.append(float(-v[:2] @ env._base_rotation()[:2, 1]))
        commands.append(command[0])
    n = len(q)
    states = ["skate"] * n
    supply = _supply(env, warm * dt)
    falls = [] if fall is None else [(fall, "wheel support lost", "skate")]
    stop = _stopped(supply, falls, states)
    forward, commands = np.array(forward), np.array(commands)
    moving = commands > .01
    ratio = float(forward[moving][round(2 / dt):].mean() / commands[moving][round(2 / dt):].mean()) if moving.sum() > round(3 / dt) else 0.
    quiet = False
    if not falls and n >= round(2 / dt):
        joint, gyro, planar = np.array(speeds).T[:, -round(2 / dt):]
        quiet = bool(quiet_frames(joint, gyro, planar).mean() >= .95)
    motion = _jitter(q, states, dt, 1.) if n > 8 else dict(failed=False, seconds=0., peak_deg=0.)
    command_jitter = _jitter(targets, states, dt, 2.) if n > 8 else dict(failed=False, seconds=0., peak_deg=0.)
    _, _, mode = script["floor"].partition(":")
    declined = [[round(t - warm * dt, 2), "skate"] for t in getattr(ctl, "declined", ())]
    result = dict(family="skate", seed=seed, level=level, floor="flat", mode=mode, seconds=round(n * dt, 2),
                  ready=True, left_field=False, factors=factors, falls=[list(f) for f in falls],
                  pushes=[], skills=[dict(name="skate_" + mode, completed=bool(not falls and ratio > .5),
                                          speed_ratio=round(ratio, 3), declined=bool(declined))],
                  tracking=[], quiet=quiet, motion=motion, command=command_jitter, supply=supply,
                  declined=declined, states=[])
    result["passed"] = bool(not falls and quiet and result["skills"][0]["completed"] and supply["current_ok"]
                            and not motion["failed"] and not command_jitter["failed"])
    env.close()
    return result


def trial(paths, family, seed, level, voltage=None, options=()):
    """voltage: the supply's open-circuit voltage instead of the level's draw (a stiff rail at level "fitted").
    options: TaskConfig overrides as (name, value) pairs."""
    if level not in LEVELS:
        raise ValueError(f"Unknown level {level!r}")
    options = tuple(sorted(dict(options).items()))
    if family == "skate":
        return skate_trial(paths, seed, level, voltage, options)
    return body_trial(paths, family, seed, level, voltage, options)
