"""Blind, two-pad stair registration experiment. Simulation only.
50 Hz generator. Send (paired target minus measured joint position in radians,
nose-up pitch in degrees). No world coordinates or simulator contacts as inputs.
No pivot or transfer. Returns to the ground after checking both pads.
"""

from pathlib import Path

import numpy as np

p = np.load(Path(__file__).with_name("reach.npy"), allow_pickle=False)


def target(i, move=0):
    a = p[min(i, 114)].copy()
    if 38 < i < 92:
        a[6] = np.interp(i, [38, 67, 78, 89], [p[38, 6], -0.27, -0.20, p[89, 6]])
        a[8:10] = [
            np.interp(i, [38, 77, 92], [p[38, k], v, p[89, k]])
            for k, v in [(8, 0.62), (9, -1.03)]
        ]
    if i >= 92:
        a[6] = np.interp(i, [92, 114], [p[89, 6], -1.48])
        a[8:10] = [1.52, -0.65]
    f = np.clip((i - 90) / 30, 0, 1) * move
    a[[0, 3]] += f
    a[11:] = -a[:11]
    a[18] = a[7]
    return a


# Left arm angles, radians. Nominal pad scan at 182 mm height in 10 mm increments.
# The other arm mirrors these angles except for its axial rotation.
grid = np.array(
    [
        [-0.91, -0.033, 1.60, -0.81, -1.49],
        [-1.077, -0.066, 1.6, -0.901, -1.449],
        [-1.11, -0.049, 1.526, -0.986, -1.268],
        [-1.14, -0.032, 1.394, -0.956, -1.165],
        [-1.167, -0.019, 1.261, -0.914, -1.059],
        [-1.193, -0.008, 1.126, -0.859, -0.95],
        [-1.215, -0.001, 0.986, -0.791, -0.835],
        [-1.236, 0.005, 0.839, -0.709, -0.712],
    ]
)


def feel(x):
    return np.array([np.interp(x, np.arange(-40, 31, 10), r) for r in grid.T])


def arms(a, l, r):
    a = a.copy()
    a[6:11] = l
    a[17:] = -r
    a[18] = r[1]
    return a


def entry(i):
    a = target(i)
    f = np.clip((i - 95) / 40, 0, 1)
    u = a[6:11] * (1 - f) + feel(-40) * f
    return arms(a, u, u)


def blend(a, b, t):
    return a + (b - a) * np.clip(t, 0, 1)


def sweep(x):
    a = feel(x)
    a[0] += np.interp(x, [-56, -40], [0.23, 0])
    return a


def clear(i):
    a = entry(i)
    if i >= 95:
        u = blend(target(95)[6:11], sweep(-56), (i - 95) / 40)
        u[0] = np.interp(i, [95, 114, 135], [target(95)[6], -0.68, -0.68])
        a = arms(a, u, u)
    return a


def withdraw(i):
    a = clear(i)
    a[6] -= np.interp(i, [48, 61, 72, 78], [0, 0.055, 0.055, 0])
    a[17] = -a[6]
    return a


def drive(*, handoff=False, pause=False):
    for i in range(140):
        e, _pitch = yield clear(i), "Clear the lip"
    # Each arm backs off independently. Early in the sweep the shoulder
    # moves the pad horizontally. Later the finger and elbow lag together.
    marks = [None, None]
    # A moving finger can trail its target by 22 mrad in free space.
    # Require resistance on a second pass, with release between passes.
    x = [-56.0, -56.0]
    candidate = [None, None]
    pending = [0, 0]
    released = [False, False]
    blocked = False
    for _ in range(250):
        e, _pitch = yield (arms(target(120), *[sweep(v) for v in x]), "Find the edge")
        for j, sgn in enumerate((1, -1)):
            if marks[j] is not None:
                continue
            err = e[j * 11 : j * 11 + 11] * sgn
            contact = (err[6] < -0.027 and x[j] < -27) or (
                err[10] > 0.024 and err[10] - err[8] > 0.030
            )
            if pending[j]:
                pending[j] -= 1
                if not contact:
                    released[j] = True
                if pending[j] == 0:
                    if not released[j]:
                        blocked = True
                        break
                    x[j] += 0.5
                continue
            if contact and x[j] > -53:
                if candidate[j] is None:
                    candidate[j] = x[j]
                    x[j] -= 4
                    pending[j] = 6
                    released[j] = False
                    continue
                if released[j] and x[j] >= candidate[j] - 1:
                    marks[j] = x[j]
                    x[j] -= 5
                    continue
            if candidate[j] is not None and x[j] > candidate[j] + 5:
                candidate[j] = None
            x[j] = min(33.5, x[j] + 0.5)
        if (
            blocked
            or None not in marks
            or all(m is not None or v >= 33.5 for m, v in zip(marks, x))
        ):
            break
    if None in marks or abs(marks[0] - marks[1]) > 25:
        for i in range(1, 36):
            e, _pitch = yield (
                arms(
                    target(120),
                    *[blend(sweep(v), target(95)[6:11], i / 35) for v in x],
                ),
                "No match • lift away",
            )
        for i in range(95, -1, -1):
            e, _pitch = yield withdraw(i), "Return to stance"
        for i in range(30):
            e, _pitch = yield clear(0), "Settle"
        return "miss", marks
    # Empirical calibration in mm. Average search index sets body shift.
    # Preserve the left/right difference for a skewed approach.
    mid = np.mean(marks) + 5
    move = np.clip(0.345 + mid * 0.013, 0, 0.39)

    def landing(m):
        adj = (m + 5 - mid) * 0.95 + mid - move * 70 + 24 + max(mid, 0) * 0.20
        return np.array(
            [
                -1.38,
                0.1,
                1.10 - adj * 0.010,
                -0.71 + max(0, mid - 13) * 0.005,
                -1.00 + adj * 0.008 - max(0, mid - 13) * 0.008,
            ]
        )

    high = np.array([-1.34, 0.08, 1.40, -0.68, -0.65])
    # Unload the exploratory contact before lifting past the corner.
    for i in range(1, 11):
        e, _pitch = yield (
            arms(target(120), *[sweep(m - 5 - i) for m in marks]),
            "Release the edge",
        )
    for i in range(1, 31):
        e, _pitch = yield (
            arms(target(120), *[blend(sweep(m - 15), high, i / 30) for m in marks]),
            "Lift clear",
        )
    for i in range(1, 41):
        e, _pitch = yield arms(target(120, move * i / 40), high, high), "Adjust stance"
    for i in range(1, 36):
        e, _pitch = yield (
            arms(target(120, move), *[blend(high, landing(m), i / 35) for m in marks]),
            "Set both pads",
        )
    # Require correlated elbow and finger resistance on both sides for
    # 320 ms. Confirmation is provisional until observed on real hardware.
    depth = np.zeros(2)
    good = 0
    for i in range(80):
        drag = e[[8, 19]] * [-1, 1]
        depth = np.clip(
            depth + np.clip((0.023 - drag) * 0.23, -0.004, 0.005), -0.13, 0.27
        )
        good = (
            good + 1 if min(drag) > 0.012 and min(e[[10, 21]] * [-1, 1]) > 0.008 else 0
        )
        if good >= 16:
            break
        e, _pitch = yield (
            arms(
                target(120, move),
                *[
                    landing(m) - np.array([0, 0, 0.4, 0.6, 0.35]) * z
                    for m, z in zip(marks, depth)
                ],
            ),
            "Check both pads",
        )
    result = "done" if good >= 16 else "unconfirmed"
    if pause and result == "done":
        yield None, "placed"
    if handoff and result == "done":
        return result, marks
    for i in range(1, 36):
        e, _pitch = yield (
            arms(
                target(120, move),
                *[
                    blend(
                        landing(m) - np.array([0, 0, 0.4, 0.6, 0.35]) * z, high, i / 35
                    )
                    for m, z in zip(marks, depth)
                ],
            ),
            "Lift off",
        )
    for i in range(1, 41):
        u = blend(high, target(95)[6:11], i / 40)
        e, _pitch = yield arms(target(120, move * (1 - i / 40)), u, u), "Back away"
    for i in range(95, -1, -1):
        e, _pitch = yield withdraw(i), "Return to stance"
    for i in range(30):
        e, _pitch = yield clear(0), "Settle"
    return result, marks
