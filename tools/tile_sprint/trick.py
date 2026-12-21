"""Second cut. Direct the full banana gag on the existing MuJoCo walks."""

import mujoco as mj
import numpy as np
from motion import CRAB, MONKEY
from motion import OUT as BASE
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

OUT = BASE / "banana"
SOURCE = dict(np.load(BASE / "race.npz"))
IN = 224
RESUME = 283
EXTRA = 132
OUT_FRAME = RESUME + EXTRA
END = len(SOURCE["frame"]) + EXTRA
CUTS = [
    0,
    24,
    48,
    72,
    112,
    139,
    182,
    201,
    224,
    259,
    286,
    304,
    327,
    354,
    380,
    415,
    435,
    480,
]
LABELS = [
    "Grid",
    "Snappy",
    "Harambot",
    "Go",
    "Breakaway",
    "Blue boost",
    "Pass",
    "Red boost",
    "The prize",
    "The toss",
    "Bounce",
    "Temptation",
    "Overtaken",
    "Double take",
    "Chase",
    "Run in",
    "Photo finish",
    "Victory",
]
RELEASE = 42
LAND = 65
TARGET = np.array([1.526, 0.116, 0.020])
SCALE = 0.94


def blend(a, b, t):
    v = np.clip((t - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def splice(src, mid):
    return np.concatenate([src[:IN], mid, src[RESUME:]])


def clock(keys):
    return splice(
        SOURCE["tick"], PchipInterpolator(*zip(*keys))(np.arange(OUT_FRAME - IN))
    )


t0, t1 = SOURCE["tick"][[IN, RESUME]]
ST = clock(
    [
        (0, t0),
        (16, 653),
        (34, 660),
        (48, 667),
        (75, 677),
        (97, 700),
        (128, 780),
        (155, 799),
        (178, 810),
        (191, t1),
    ]
)
HT = clock(
    [(0, t0), (34, 667), (48, 679), (73, 699), (137, 699), (154, 707), (191, t1)]
)


def direct_crab(t, q):
    # The inward claw raises, anticipates, opens on release and follows through.
    angles = [
        (0, [-5, -18, 31, -102, 0]),
        (6, [-28, -12, 28, -63, -28]),
        (12, [-56, -6, 32, 1, -72]),
        (17, [-57, -6, 32, -1, -43]),
        (25, [-58, -9, 34, 2, -42]),
        (31, [-62, -9, 30, 1, -42]),
        (36, [-79, -12, 26, -32, -42]),
        (39, [-73, -8, 30, -15, -42]),
        (41, [-61, -6, 36, 3, -49]),
        (43, [-45, -4, 40, 17, -73]),
        (47, [-17, -9, 45, 24, -86]),
        (52, [-20, -13, 28, 8, -68]),
        (61, [-9, -26, 20, -68, -14]),
        (69, [-5, -32, 23, -98, -1]),
    ]
    if 0 <= t < 69:
        target = np.radians(PchipInterpolator(*zip(*angles))(t))
        q[13:18] += (target - q[13:18]) * blend(0, 6, t) * (1 - blend(59, 69, t))


def direct_monkey(t, q):
    # Follow the object in flight. Inspect it, cock the head, then snap towards Snappy.
    head = [
        (31, [-2, 0, 0]),
        (44, [2, -50, 0]),
        (52, [-8, -54, 2]),
        (60, [16, -46, 1]),
        (66, [34, -37, 0]),
        (78, [40, -34, 1]),
        (86, [51, -34, -10]),
        (94, [47, -27, 15]),
        (104, [49, -34, 9]),
        (117, [52, -34, -5]),
        (128, [48, -35, 9]),
        (134, [50, -33, 8]),
        (141, [-20, -68, -7]),
        (145, [-7, -64, 2]),
        (149, [0, -53, -3]),
        (155, [-6, 5, 0]),
        (160, [10, 0, 0]),
        (172, [-2, 0, 0]),
    ]
    if 31 <= t < 172:
        target = np.radians(PchipInterpolator(*zip(*head))(t))
        q[23:26] += (target - q[23:26]) * blend(31, 44, t) * (1 - blend(155, 172, t))
        interest = blend(72, 91, t) * (1 - blend(133, 143, t))
        shock = blend(133, 141, t) * (1 - blend(142, 158, t))
        q[20:23] += [
            0.53 * interest + 0.24 * shock,
            0.12 * interest - 0.47 * shock,
            0.29 * interest + 0.38 * shock,
        ]
        q[17:20] += [-0.15 * interest - 0.37 * shock, 0.41 * shock, -0.25 * shock]


def directed(name, tag, model_file, ticks, pose):
    raw = dict(np.load(BASE / f"{name}.npz"))
    old = dict(np.load(BASE / f"{tag}.npz"))
    model = mj.MjModel.from_xml_path(str(model_file))
    d = mj.MjData(model)
    vel = np.empty(model.nv)
    xyz = []
    rot = []
    for t, tick in enumerate(ticks[IN:OUT_FRAME]):
        lo = int(tick)
        a, b = raw["qpos"][lo : lo + 2]
        d.qpos[:] = a
        mj.mj_differentiatePos(model, vel, 1, a, b)
        mj.mj_integratePos(model, d.qpos, vel, float(tick - lo))
        pose(t, d.qpos)
        mj.mj_kinematics(model, d)
        xyz.append(d.xpos.copy())
        rot.append(d.xmat.copy().reshape(-1, 3, 3))
    old["xyz"] = splice(old["xyz"], xyz)
    old["rot"] = splice(old["rot"], rot)
    np.savez(OUT / f"{tag}.npz", **old)
    return old, np.interp(ticks, np.arange(len(raw["high"])), raw["high"][:, 0])


def prop(take):
    palm = list(take["bodies"]).index("LF_palm_link")
    pos = take["xyz"][:, palm].copy()
    rot = take["rot"][:, palm].copy()
    # The curved fruit lies across the opposed fingertips. Its stem points out of the claw.
    pos += rot @ np.array([-0.016, 0.084, -0.019])
    k = IN + RELEASE
    b = IN + LAND
    finish = Rotation.from_euler("z", -13, degrees=True) * Rotation.from_euler(
        "x", 89, degrees=True
    )
    flight = np.arange(1, b - k + 1) / (b - k)
    turn = Slerp([0, 1], Rotation.from_matrix([rot[k], finish.as_matrix()]))
    spin = Rotation.from_euler("x", -2 * np.pi * flight[:, None])
    rot[k + 1 : b + 1] = (spin * turn(flight)).as_matrix()
    # A ballistic arc viewed in slow motion. Shorter rebounds lose energy on the tile.
    hit = TARGET - [0.038, 0.029, 0]
    pos[k + 1 : b + 1] = pos[k] + (hit - pos[k]) * flight[:, None]
    pos[k + 1 : b + 1, 2] += 0.5 * 9.81 * 0.467**2 * flight * (1 - flight)
    for n in range(b, END):
        u = n - b
        pos[n] = hit + (TARGET - hit) * (1 - max(0.0, 1 - u / 15) ** 2)
        r = u / 8 if u <= 8 else (u - 8) / 5
        if u <= 13:
            pos[n, 2] += 4 * r * (1 - r) * (0.04 if u <= 8 else 0.008)
        rot[n] = (
            Rotation.from_euler("z", -13 - 15 * np.exp(-u / 5), degrees=True)
            * Rotation.from_euler(
                "x", 90 + 23 * np.sin(u * 0.73) * np.exp(-u / 4), degrees=True
            )
        ).as_matrix()
    size = (
        np.array(
            [
                0
                if n < IN + 11
                else [0.24, 0.65, 0.99, 1.10, 1.05][n - IN - 11]
                if n < IN + 16
                else 1.0
                for n in range(END)
            ]
        )
        * SCALE
    )
    return pos, rot, size


def cameras(take, other):
    s, h = [gaussian_filter1d(m["xyz"][:, 1, :], 3.8, axis=0) for m in [take, other]]

    def cam(n):
        t = n - IN
        x, y, _ = s[n]
        a, b, _ = h[n]
        if t < 35:
            r = blend(0, 29, t)
            return (
                [x + 0.127, y + 0.066, 0.13],
                -24 + 16 * r,
                21 - 5 * r,
                0.493 - 0.092 * r,
                57,
                12,
                -0.036,
            )
        if t < 62:
            r = blend(35, 62, t)
            return (
                [
                    (x + a) / 2 + 0.093,
                    -0.035 + 0.053 * r,
                    0.165 + 0.061 * np.sin(np.pi * r),
                ],
                -6 + 3 * r,
                13 - 5 * r,
                1.158 - 0.102 * r,
                49,
                9,
                -0.04,
            )
        if t < 80:
            r = blend(62, 80, t)
            return (
                [1.487 + 0.023 * r, 0.128, 0.052 - 0.02 * r],
                -33 + 9 * r,
                34 - 15 * r,
                0.415 - 0.088 * r,
                58,
                7.0,
                -0.009,
            )
        if t < 103:
            r = blend(80, 103, t)
            return (
                [a + 0.110, b - 0.086, 0.154],
                -5 - 7 * r,
                7 - 6 * r,
                0.612 - 0.034 * r,
                55,
                12,
                -0.025,
            )
        if t < 130:
            r = blend(103, 130, t)
            return (
                [(x + a) / 2 + 0.095, -0.014, 0.146],
                -80 - 21 * r,
                67 - 15 * r,
                1.265 - 0.084 * r,
                49,
                8,
                -0.028,
            )
        if t < 156:
            r = blend(134, 141, t)
            return (
                [a + 0.057, b - 0.036, 0.288 + 0.039 * r],
                -22 - 21 * r,
                -8 + 11 * r,
                0.324 - 0.084 * r,
                55,
                7,
                -0.018,
            )
        r = blend(156, 191, t)
        return (
            [(a + x) / 2 + 0.081, -0.01, 0.17],
            -42 + 26 * r,
            25 - 15 * r,
            1.26 - 0.04 * r,
            44,
            7,
            -0.04,
        )

    return splice(
        SOURCE["camera"],
        np.stack([np.r_[c, p] for c, *p in map(cam, range(IN, OUT_FRAME))]),
    )


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    crab, s = directed("Snappy", "crab", CRAB / "mjcf/crab_hd1910.xml", ST, direct_crab)
    monkey, h = directed(
        "Harambot", "monkey", MONKEY / "mico/assets/mico.xml", HT, direct_monkey
    )
    loc, rot, size = prop(crab)
    np.savez(OUT / "banana.npz", xyz=loc, rot=rot, scale=size)
    cam = cameras(crab, monkey)
    assert np.all(np.diff(ST) >= 0) and np.all(np.diff(HT) >= 0)
    assert np.allclose([s[459], h[459]], SOURCE["front"][:, 327])
    np.savez(
        OUT / "race.npz",
        frame=np.arange(END),
        fps=30,
        cuts=CUTS,
        labels=LABELS,
        camera=cam,
        front=np.stack([s, h]),
        tick=ST,
        monkey_tick=HT,
        finish=2.0,
    )
    for t in (11, 18, 33, 38, 41, 42, 43, 48, 54, 60, 65, 84, 108, 124, 145, 164, 188):
        n = t + IN
        print(
            n,
            "snappy",
            crab["xyz"][n, 1].round(3),
            "harambot",
            monkey["xyz"][n, 1].round(3),
            "fruit",
            loc[n].round(3),
        )


if __name__ == "__main__":
    main()
