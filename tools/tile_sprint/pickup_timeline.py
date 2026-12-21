"""Re-time the two policy replays for the monkey's lead and a single item pickup."""

import mujoco as mj
import numpy as np
from motion import CRAB, MONKEY, OUT, local_hulls
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

FABLE = OUT / "banana" / "fable"
ROOT = FABLE / "arcade"
START = 72
END = 267
EXTRA = 43
PARENT = dict(np.load(FABLE / "race.npz"))


def replace(a, mid):
    return np.concatenate([a[:START], mid, a[END - EXTRA :]])


def clock(keys, field):
    src = PARENT[field]
    keys = [(71, src[71]), *keys, (END, src[END - EXTRA])]
    return replace(src, PchipInterpolator(*zip(*keys))(np.arange(START, END)))


def sample(name, folder, xml, ticks, qpos):
    original = dict(np.load(FABLE / f"{name}.npz"))
    model = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(model)
    vel = np.empty(model.nv)
    xyz = []
    rot = []
    for t in ticks[START:END]:
        i = int(t)
        d.qpos[:] = qpos[i]
        mj.mj_differentiatePos(model, vel, 1, qpos[i], qpos[i + 1])
        mj.mj_integratePos(model, d.qpos, vel, float(t - i))
        mj.mj_kinematics(model, d)
        xyz.append(d.xpos.copy())
        rot.append(d.xmat.copy().reshape(-1, 3, 3))
    original["xyz"] = replace(original["xyz"], xyz)
    original["rot"] = replace(original["rot"], rot)
    np.savez(ROOT / f"{name}.npz", **original)
    hulls = local_hulls(folder, original["bodies"], original["rest"], original["basis"])
    tips = np.stack(
        [
            original["xyz"][:, b, 0] + (original["rot"][:, b, 0] @ v.T).max(1)
            for b, v in hulls.items()
        ]
    )
    return original["xyz"][:, 1], tips.max(0)


def cameras(s, h):
    s, h = [gaussian_filter1d(q, 3.8, axis=0) for q in (s, h)]

    def camera(n):
        def ease(a, b):
            t = (n - a) / (b - a)
            return t * t * (3 - 2 * t)

        x, y, _ = s[n]
        a, b, _ = h[n]
        u = (x + a) / 2
        if n < 112:
            r = ease(72, 112)
            return (
                u + 0.065,
                0,
                0.159,
                -10 - 41 * r,
                15 + 12 * r,
                1.255 - 0.084 * r,
                46,
                6.3,
                -0.049,
            )
        if n < 139:
            r = ease(112, 139)
            return (
                u - 0.012,
                0,
                0.146,
                -74 - 9 * r,
                17 - 4 * r,
                1.00 - 0.041 * r,
                50,
                10,
                -0.04,
            )
        if n < 182:
            r = ease(139, 182)
            return (
                u + 0.092 - 0.036 * r,
                -0.013,
                0.152,
                -84 + 28 * r,
                61 - 31 * r,
                1.35 - 0.044 * r,
                46,
                7,
                -0.02,
            )
        if n < 201:
            r = ease(182, 201)
            return (
                a + 0.039,
                b - 0.024,
                0.203,
                -56 + 17 * r,
                10 - 8 * r,
                0.54 - 0.038 * r,
                49,
                6,
                -0.04,
            )
        if n < 227:
            r = ease(201, 227)
            return (
                x + 0.108 - 0.04 * r,
                y,
                0.112,
                -59 + 7 * r,
                15 - 5 * r,
                0.692 - 0.111 * r,
                48,
                8,
                -0.012,
            )
        r = ease(227, 267)
        return (
            x + 0.049,
            y + 0.012,
            0.181 - 0.017 * r,
            -29 + 16 * r,
            10 - 4 * r,
            0.571 - 0.115 * r,
            54,
            9,
            -0.041,
        )

    return replace(PARENT["camera"], np.array([camera(n) for n in range(START, END)]))


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    st = clock(
        [
            (78, 135),
            (88, 158),
            (105, 214),
            (120, 267),
            (145, 357),
            (182, 485),
            (201, 557),
            (218, 606),
            (227, 626),
        ],
        "tick",
    )
    ht = clock(
        [
            (72, 137),
            (74, 147),
            (82, 194),
            (96, 267),
            (112, 346),
            (126, 405),
            (145, 452),
            (181, 536),
            (201, 582),
            (227, 616),
        ],
        "monkey_tick",
    )
    s, claw = sample(
        "crab",
        CRAB / "studio",
        CRAB / "mjcf/crab_hd1910.xml",
        st,
        np.load(OUT / "Snappy.npz")["qpos"],
    )
    h, head = sample(
        "monkey",
        MONKEY / "cad",
        MONKEY / "mico/assets/mico.xml",
        ht,
        np.load(FABLE / "turn.npz")["qpos"],
    )
    cam = cameras(s, h)
    cam[:, [1, 3]] *= -1
    old = dict(np.load(FABLE / "banana.npz"))
    np.savez(
        ROOT / "banana.npz",
        **{
            k: replace(a, np.repeat(a[71:72], END - START, axis=0))
            for k, a in old.items()
        },
    )
    cut = np.r_[PARENT["cuts"][:8], 227, PARENT["cuts"][8:] + EXTRA]
    labels = [
        "Grid",
        "Snappy",
        "Harambot",
        "Go",
        "Monkey leads",
        "Mystery box",
        "The leader",
        "Pickup",
        "Item draw",
        *PARENT["labels"][8:],
    ]
    np.savez(
        ROOT / "race.npz",
        frame=np.arange(len(st)),
        fps=30,
        cuts=cut,
        labels=labels,
        tick=st,
        monkey_tick=ht,
        camera=cam,
        front=np.stack([claw, head]),
        finish=2.0,
    )
    assert np.all(np.diff(ht) >= 0) and np.all(np.diff(st) >= 0)
    assert np.all(head[73:370] > claw[73:370])
    assert np.all(h[72:370, 0] > s[72:370, 0])
    print("Lead at green and every second", np.round((head - claw)[72:370:30], 3))
    print("First pass", np.flatnonzero(claw[73:] >= head[73:])[0] + 73)
    print("Crossings", [np.flatnonzero(x >= 2)[0] for x in (claw, head)])


if __name__ == "__main__":
    main()
