"""Experiments A and B: scripted servo targets, the same for the robot and the simulator. B (standing) is at the end.

A: the on-its-back joint tests.

The robot lies on its back. One limb at a time is raised into the air (its joints at POSE) while the other three
rest on the table (REST) and keep the body from rolling on its rounded back; raising both legs at once rolled the
simulated robot over. One joint of the raised limb at a time then moves about that pose:
  hold   1.0 s
  steps  +A, 0, -A, 0, each held 1.2 s           (delay, speed, overshoot)
  chirp  a sine of amplitude C, 0.5 to 5 Hz in 10 s (bandwidth, phase)
  sweep  0 -> +R -> -R -> 0 at 15 deg/s           (load against gravity: the joint's sign and zero; friction,
                                                   backlash from the two directions)
Numpy only, no hardware: hardware/sysid_supine.py runs it on the Pi, mico-mujoco/scripts/sysid_supine_sim.py in
MuJoCo."""
from __future__ import annotations

import numpy as np

DT = 0.02
JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
          "left_shoulder_pitch", "left_shoulder_roll", "left_elbow",
          "right_shoulder_pitch", "right_shoulder_roll", "right_elbow",
          "neck_yaw", "neck_pitch", "neck_roll"]
# The raised limb's pose, rad (left; the right side is mirrored: every right joint has the opposite sign): thigh
# up with the knee bent, or the arm up to the ceiling, clear of the table and of the other limbs.
POSE_LEFT = {"hip_yaw": 0.0, "hip_roll": 0.0, "hip_pitch": -1.2, "knee": 0.6, "ankle": 0.0,
             "shoulder_pitch": -1.4, "shoulder_roll": 0.25, "elbow": -0.5}
# The resting limbs: legs flat, arms on the table and spread. Also the pose before torque goes off.
REST_LEFT = {"hip_yaw": 0.0, "hip_roll": 0.0, "hip_pitch": 0.0, "knee": 0.0, "ankle": 0.0,
             "shoulder_pitch": 0.0, "shoulder_roll": 0.5, "elbow": -0.3}
# Per joint, degrees: step A, chirp C, sweep R. Hip roll has +-15 deg of travel in all.
AMPLITUDES = {"hip_roll": (6.0, 4.0, 10.0)}
DEFAULT_AMPLITUDES = (10.0, 5.0, 25.0)
TESTED = [j for j in JOINTS if not j.startswith("neck")]  # the head lies on the table
HOLD_S, STEP_S, CHIRP_S, CHIRP_HZ, SWEEP_RATE, MOVE_S = 1.0, 1.2, 10.0, (0.5, 5.0), 15.0, 2.5  # s, s, s, Hz, deg/s, s
SEGMENTS = ("hold", "steps", "chirp", "sweep", "move")
LIMBS = {"left_leg": JOINTS[0:5], "right_leg": JOINTS[5:10], "left_arm": JOINTS[10:13], "right_arm": JOINTS[13:16]}


def _pose(left: dict) -> np.ndarray:
    q = np.zeros(len(JOINTS))
    for i, name in enumerate(JOINTS):
        side, _, joint = name.partition("_")
        if joint in left:
            q[i] = left[joint] if side == "left" else -left[joint]
    return q


POSE, REST = _pose(POSE_LEFT), _pose(REST_LEFT)


def limb_pose(limb: str) -> np.ndarray:
    """Every joint at rest except the named limb's, which are raised."""
    q = REST.copy()
    idx = [JOINTS.index(j) for j in LIMBS[limb]]
    q[idx] = POSE[idx]
    return q


def offsets(joint: str) -> tuple[np.ndarray, np.ndarray]:
    """One joint's test: (offset from the pose [rad], segment index into SEGMENTS) per 20 ms step."""
    a, c, r = np.radians(AMPLITUDES.get(joint.split("_", 1)[1], DEFAULT_AMPLITUDES))
    n = lambda s: int(round(s / DT))  # noqa: E731
    hold = np.zeros(n(HOLD_S))
    steps = np.concatenate([np.full(n(STEP_S), v) for v in (a, 0.0, -a, 0.0)])
    t = np.arange(n(CHIRP_S)) * DT
    f0, f1 = CHIRP_HZ
    k = (f1 / f0) ** (1.0 / CHIRP_S)  # exponential sweep: equal time per octave
    chirp = c * np.sin(2 * np.pi * f0 * (k**t - 1) / np.log(k))
    chirp *= np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.3)  # 0.3 s fade in and out
    rate = np.radians(SWEEP_RATE) * DT
    up = np.arange(0.0, r, rate)
    sweep = np.concatenate([up, np.arange(r, -r, -rate), np.arange(-r, 0.0, rate), [0.0]])
    parts = [hold, steps, np.zeros(n(0.5)), chirp, np.zeros(n(0.5)), sweep, np.zeros(n(0.5))]
    seg = np.concatenate([np.full(len(p), s) for p, s in zip(parts, (0, 1, 0, 2, 0, 3, 0))])
    return np.concatenate(parts), seg


def schedule(joints: list[str] | None = None) -> dict:
    """The whole run from REST and back to it: targets (N, 19) rad, the joint under test per step (index into
    JOINTS; -1 while a limb is raised or lowered) and the segment (index into SEGMENTS)."""
    wanted = joints or TESTED
    targets, tested, segment = [], [], []
    at = REST
    for limb, members in LIMBS.items():
        names = [j for j in members if j in wanted]
        if not names:
            continue
        base = limb_pose(limb)
        for tg, j, seg in [(ramp(at, base, MOVE_S), -1, None)] + [(None, JOINTS.index(n), n) for n in names]:
            if tg is None:
                off, seg = offsets(seg)
                tg = np.tile(base, (len(off), 1))
                tg[:, j] += off
            else:
                seg = np.full(len(tg), SEGMENTS.index("move"))
            targets.append(tg)
            tested.append(np.full(len(tg), j))
            segment.append(seg)
        at = base
    back = ramp(at, REST, MOVE_S)
    targets.append(back)
    tested.append(np.full(len(back), -1))
    segment.append(np.full(len(back), SEGMENTS.index("move")))
    return dict(targets=np.concatenate(targets), joint=np.concatenate(tested), segment=np.concatenate(segment))


def ramp(start: np.ndarray, end: np.ndarray, seconds: float) -> np.ndarray:
    """Cosine ramp between two poses, one row per step."""
    n = int(round(seconds / DT))
    s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
    return start + s[:, None] * (end - start)


# ---------------------------------------------------------------- experiment B: standing, fixed pose, no policy
# The servos hold the stand pose while small offsets are added to both legs at once. Each move: 1 s in, 3 s held,
# 1 s out, 1.5 s at the stand pose. (label, {joint: sign}, degrees); a right joint mirrors its left one, so
# opposite signs move both legs the same way front to back, and equal signs lean both legs to one side.
_PITCH = lambda joint: {f"left_{joint}": 1.0, f"right_{joint}": -1.0}  # noqa: E731
_ROLL = {"left_hip_roll": 1.0, "right_hip_roll": 1.0}
STAND_QUIET_S, STAND_IN_S, STAND_HOLD_S, STAND_BACK_S = 20.0, 1.0, 3.0, 1.5
STAND_SWEEP_DEG, STAND_SWEEP_RATE = 4.0, 2.0  # deg, deg/s
STAND_MOVES = ([(f"ankle {a:+.0f}", _PITCH("ankle"), a) for a in (2.0, -2.0, 4.0, -4.0)]
               + [(f"hip pitch {a:+.0f}", _PITCH("hip_pitch"), a) for a in (2.0, -2.0, 4.0, -4.0)]
               + [(f"hip roll {a:+.0f}", _ROLL, a) for a in (2.0, -2.0)])
STAND_LABELS = ["quiet"] + [m[0] for m in STAND_MOVES] + ["ankle sweep"]


def stand_schedule(pose: np.ndarray) -> dict:
    """Experiment B about the stand pose: targets (N, 19), the move per step (index into STAND_LABELS), whether
    the offset is fully applied and held (the samples to average), and the offset in degrees."""
    n = lambda s: int(round(s / DT))  # noqa: E731
    cos = lambda k: 0.5 - 0.5 * np.cos(np.pi * np.arange(1, k + 1) / k)  # noqa: E731
    targets, move, held, offset = [np.tile(pose, (n(STAND_QUIET_S), 1))], [np.zeros(n(STAND_QUIET_S), int)], \
        [np.ones(n(STAND_QUIET_S), bool)], [np.zeros(n(STAND_QUIET_S))]

    def add(index, signs, profile, hold):
        tg = np.tile(pose, (len(profile), 1))
        for joint, sign in signs.items():
            tg[:, JOINTS.index(joint)] += sign * np.radians(profile)
        targets.append(tg)
        move.append(np.full(len(profile), index))
        held.append(hold)
        offset.append(profile)

    for i, (_, signs, deg) in enumerate(STAND_MOVES, start=1):
        profile = np.concatenate([deg * cos(n(STAND_IN_S)), np.full(n(STAND_HOLD_S), deg), deg * cos(n(STAND_IN_S))[::-1],
                                  np.zeros(n(STAND_BACK_S))])
        hold = np.zeros(len(profile), bool)
        hold[n(STAND_IN_S) + n(1.0): n(STAND_IN_S) + n(STAND_HOLD_S)] = True  # the last 2 s of the 3 s held
        add(i, signs, profile, hold)
    r, step = STAND_SWEEP_DEG, STAND_SWEEP_RATE * DT
    sweep = np.concatenate([np.arange(0, r, step), np.arange(r, -r, -step), np.arange(-r, 0, step), np.zeros(n(1.0))])
    add(len(STAND_MOVES) + 1, _PITCH("ankle"), sweep, np.zeros(len(sweep), bool))
    return dict(targets=np.concatenate(targets), move=np.concatenate(move), held=np.concatenate(held),
                offset=np.concatenate(offset))


# ---------------------------------------------------------------- symmetry check: on its back, mirrored poses
# Both legs, then both arms, are raised into the same mirrored pose and held for a look or a photo from the side:
# a servo horn fitted one tooth off (14.4 deg) shows as one foot, shin or forearm at a different angle from the
# other. The limbs not shown rest on the table. (label, left-side joint angles in rad over REST, seconds held)
SYMMETRY_POSES = [
    ("legs straight up", {"hip_pitch": -np.pi / 2, "knee": 0.0, "ankle": 0.0}, 25.0),
    # The knees bend away from the chest here: bent the other way on 2026-12-02 (+90), the feet met the chest at
    # 78-79 deg and both knee servos stalled. The simulator does not stop a foot at the torso.
    ("legs up, knees bent 60 away from the chest", {"hip_pitch": -np.pi / 2, "knee": -np.pi / 3, "ankle": 0.0}, 25.0),
    ("arms straight up", {"shoulder_pitch": -np.pi / 2, "shoulder_roll": 0.0, "elbow": 0.0}, 20.0),
    ("arms up, elbows bent 90", {"shoulder_pitch": -np.pi / 2, "shoulder_roll": 0.0, "elbow": -np.pi / 2}, 20.0),
]
SYMMETRY_MOVE_S = 3.0


def symmetry_pose(index: int) -> np.ndarray:
    return _pose({**REST_LEFT, **SYMMETRY_POSES[index][1]})


def lean(gravity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(forward, to its left) lean in degrees from gravity in the torso frame (+x left, -y forward, +z up)."""
    g = np.asarray(gravity, dtype=float)
    return np.degrees(np.arctan2(-g[..., 1], -g[..., 2])), np.degrees(np.arctan2(g[..., 0], -g[..., 2]))


def stand_table(sched: dict, gravity: np.ndarray, n: int | None = None) -> list[tuple]:
    """Per move of experiment B: (label, forward lean, left lean) averaged over its held samples, relative to the
    quiet stand; the quiet stand's own row gives the absolute lean."""
    n = n or len(sched["move"])
    fwd, left = lean(gravity[:n])
    rows, base = [], None
    for i, label in enumerate(STAND_LABELS[:-1]):
        w = (sched["move"][:n] == i) & sched["held"][:n]
        if not w.any():
            continue
        f, l = float(fwd[w].mean()), float(left[w].mean())
        if base is None:
            base = (f, l)
            rows.append((label, f, l))
        else:
            rows.append((label, f - base[0], l - base[1]))
    return rows


if __name__ == "__main__":
    s = schedule()
    print(f"{len(TESTED)} joints, {len(s['joint']) * DT / 60:.1f} min, {len(offsets('left_knee')[0]) * DT:.1f} s per joint")
