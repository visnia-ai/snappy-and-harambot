"""One replay clock and twelve shots. The middle square is the 1:1 delivery window."""

import mujoco as mj
import numpy as np
from motion import CRAB, DT, MONKEY, OUT, START, TRACK, crossing
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

FPS = 30
N = 408
CUTS = [0, 24, 48, 72, 112, 139, 182, 201, 245, 283, 303, 348]
FRAMES = np.arange(N)
S, H = (dict(np.load(OUT / f"{name}.npz")) for name in ["Snappy", "Harambot"])
fins = np.array([crossing(take["high"][:, 0]) for take in (S, H)])
first = np.min(fins)
# 2x on the straight, ramp down to a freeze at the actual crossing, back up after the flag.
ticks = PchipInterpolator(
    [0, 72, 300, 311, 327, 334, 344, 360, N - 1],
    [15, 135, 895, 923, first + 0.05, first + 0.05, 962, 1006, 1105],
)(FRAMES)
ticks[:73] = 15 + FRAMES[:73] * 50 / 30
ticks[72:301] = 135 + (FRAMES[72:301] - 72) * (50 / 15)
assert first == fins[0] and fins[1] - first > 5 and np.all(np.diff(ticks) >= -1e-8)


def retime(take, xml):
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    vel = np.empty(m.nv)
    frames = []
    for t in ticks:
        i = int(t)
        q = take["qpos"]
        d.qpos[:] = q[i]
        mj.mj_differentiatePos(m, vel, 1, q[i], q[i + 1])
        mj.mj_integratePos(m, d.qpos, vel, float(t - i))
        mj.mj_kinematics(m, d)
        frames.append((d.xpos.copy(), d.xmat.copy().reshape(-1, 3, 3)))
    xyz, rot = map(np.array, zip(*frames))
    return {
        "xyz": xyz,
        "rot": rot,
        "rest": take["rest"],
        "basis": take["basis"],
        "bodies": take["bodies"],
    }


def smooth(a, b, n):
    t = np.clip((n - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def track(take):
    return np.stack(
        [
            np.interp(ticks, np.arange(len(y)), gaussian_filter1d(y, 10))
            for y in take["xyz"][:, 1, :].T
        ],
        1,
    )


s, h = track(S), track(H)


def view(n):
    # Aim point, azimuth from +X, elevation, horizontal field, focal length, f-stop, focus bias.
    a, b = s[n], h[n]
    u = (a[0] + b[0]) / 2
    if n < 24:
        t = n / 24
        return (
            [u + 0.035, 0, 0.177],
            -15 + 9 * t,
            17 - 6 * t,
            1.235 - 0.095 * t,
            40,
            4.2,
            -0.06,
        )
    if n < 48:
        t = (n - 24) / 24
        return (
            [a[0] + 0.044, a[1] + 0.007, 0.085],
            -18 + 17 * t,
            10 - 4 * t,
            0.447 - 0.078 * t,
            51,
            5.6,
            -0.034,
        )
    if n < 72:
        t = (n - 48) / 24
        return (
            [b[0] + 0.043, b[1] - 0.017, 0.293],
            -13 + 17 * t,
            -3 + 3 * t,
            0.322 - 0.057 * t,
            54,
            6.3,
            -0.03,
        )
    if n < 112:
        t = smooth(72, 112, n)
        return (
            [u + 0.049, 0, 0.164],
            -4 - 25 * t,
            17 - 6 * t,
            1.26 - 0.105 * t,
            41,
            5.0,
            -0.052,
        )
    if n < 139:
        t = (n - 112) / 27
        return (
            [a[0] + 0.048, a[1] + 0.031, 0.109],
            -38 - 25 * t,
            10 - 5 * t,
            0.558 + 0.07 * t,
            40,
            4.2,
            -0.032,
        )
    if n < 182:
        t = smooth(139, 182, n)
        return (
            [u + 0.09, -0.006, 0.156],
            -76 + 33 * t,
            61 - 37 * t,
            1.34 - 0.18 * t,
            46,
            6.3,
            -0.02,
        )
    if n < 201:
        t = (n - 182) / 19
        return (
            [b[0] + 0.043, b[1] - 0.022, 0.205],
            -50 + 23 * t,
            7 - 10 * t,
            0.536 - 0.048 * t,
            47,
            5.6,
            -0.046,
        )
    if n < 245:
        t = smooth(201, 245, n)
        return (
            [a[0] + 0.039, a[1] + 0.014, 0.117],
            -46 + 32 * t,
            33 - 25 * t,
            0.625 - 0.13 * t,
            42,
            5.6,
            -0.02,
        )
    if n < 283:
        t = smooth(245, 283, n)
        return (
            [u + 0.065, -0.025, 0.171],
            -17 - 24 * t,
            9 + 12 * t,
            1.33 - 0.145 * t,
            42,
            7.0,
            -0.05,
        )
    if n < 303:
        t = smooth(283, 303, n)
        return (
            [u + 0.143, 0, 0.133],
            -118 + 12 * t,
            48 + 13 * t,
            1.34 - 0.06 * t,
            53,
            7.1,
            0.0,
        )
    if n < 348:
        t = smooth(303, 327, n)
        return (
            [1.834 + 0.091 * t, -0.014, 0.1],
            -90,
            89.97,
            1.39 - 0.15 * t,
            100,
            11,
            0,
        )
    t = smooth(348, 407, n)
    return (
        [a[0] + 0.050, a[1] + 0.024 - 0.022 * t, 0.111 + 0.01 * t],
        -17 + 13 * t,
        14 - 6 * t,
        0.616 - 0.11 * t,
        46,
        5.6,
        -0.012,
    )


def main():
    np.savez(OUT / "crab.npz", **retime(S, CRAB / "mjcf/crab_hd1910.xml"))
    np.savez(OUT / "monkey.npz", **retime(H, MONKEY / "mico/assets/mico.xml"))
    camera = np.stack([np.r_[c, params] for c, *params in map(view, FRAMES)])
    front = np.stack(
        [np.interp(ticks, np.arange(len(d["high"])), d["high"][:, 0]) for d in [S, H]]
    )
    np.savez(
        OUT / "race.npz",
        frame=FRAMES,
        fps=FPS,
        cuts=CUTS,
        tick=ticks,
        camera=camera,
        front=front,
        fins=fins,
        seconds=(fins - START) * DT,
        finish=TRACK,
    )
    print(
        "Finish times (s)",
        (fins - START) * DT,
        "at first crossing (m)",
        front[:, 327],
        "boost frames",
        np.interp([400, 585], ticks, FRAMES),
    )
    for k in CUTS:
        print(k, round(ticks[k], 2), front[:, k].round(2), camera[k, :6].round(3))


if __name__ == "__main__":
    main()
