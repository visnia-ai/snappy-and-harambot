"""Policy-driven look-back, approach to the banana and chase for Harambot."""

import json

import mujoco as mj
import numpy as np
from motion import CRAB, MONKEY, OUT, local_hulls
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from trick import blend

PARENT = OUT / "banana"
DEST = PARENT / "fable"
OLD = dict(np.load(PARENT / "race.npz"))


def run_turn():
    import torch
    from mico.skills import SkillController, load_policy, make_sim

    torch.set_num_threads(1)
    run = json.loads((MONKEY / "runs/studio_policies.json").read_text())["walk"]
    env = make_sim(seed=0, terrain="flat", hardware_fitted=True, tuned=True)
    skill = SkillController(env, {"walk": load_policy(MONKEY / "runs" / run)})
    last = None
    poses = []
    contacts = []

    def cmd(i):
        if i < 135:
            return [0, 0, 0]
        if i < 400:
            return [0.094, 0, 0]
        if i < 550:
            return [0.225, 0, 0]
        if i < 724:
            return [0.196, 0, 0]
        if i < 820:
            return [0, 0, -1.9]
        # Step back along the lane to inspect the fruit before turning for the tape.
        if i < 890:
            return [0.066, -0.166, 0.71]
        if i < 953:
            return [0, 0, 0]
        if i < 1019:
            return [0, 0, 1.9]
        return [0.215, 0, 0]

    for i in range(1185):
        t = (i - 135) * 0.02
        if t < 0:
            env.body_control.stand_pose.levels = (
                0,
                0,
                -0.61 if -1.96 <= t < -0.74 else 0,
                0.27 if -1.96 <= t < -0.74 else 0,
                0,
                0,
            )
        c = cmd(i)
        if c != last and i:
            skill.set_command(c)
        last = c
        skill.step()
        poses.append(env.data.qpos.copy())
        contacts.append(env._contacts(hands=False)[0].copy())
    env.close()
    q = np.array(poses)
    old = np.load(OUT / "Harambot.npz")["qpos"]
    ix = 499
    a = (
        Rotation.from_quat(old[ix, 3:7], scalar_first=True)
        * Rotation.from_quat(q[ix, 3:7], scalar_first=True).inv()
    )
    q[:, :3] = a.apply(q[:, :3] - q[ix, :3]) + old[ix, :3]
    q[:, 3:7] = (a * Rotation.from_quat(q[:, 3:7], scalar_first=True)).as_quat(
        scalar_first=True
    )
    rot = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    v = rot.apply([0, -1, 0])
    yaw = np.unwrap(np.arctan2(v[:, 1], v[:, 0])) * 180 / np.pi
    assert q[:, 2].min() > 0.125
    print("Transitions", skill.log)
    np.savez(DEST / "turn.npz", qpos=q, contacts=contacts, yaw=yaw, run=run)


def track(keys, domain):
    return PchipInterpolator(*zip(*keys))(domain)


def acting(n, q):
    # Yaw leads the change of footing, then relaxes as the torso faces the fruit.
    head = [
        (265, [0, 0, 0]),
        (267, [0, -6, 0]),
        (273, [-6, -75, 4]),
        (277, [-4, -61, 2]),
        (284, [16, -14, 0]),
        (290, [33, 17, -2]),
        (302, [38, 18, 1]),
        (310, [47, 22, -11]),
        (318, [44, 26, 13]),
        (328, [47, 22, 8]),
        (341, [45, 21, -5]),
        (355, [47, 21, 9]),
        (358, [48, 21, 9]),
        (365, [-9, 34, -7]),
        (369, [1, 27, 2]),
        (373, [3, 31, -2]),
        (380, [-3, 42, 0]),
        (390, [2, 22, 0]),
        (399, [-3, 0, 0]),
    ]
    if 265 <= n < 399:
        ang = track(head, n)
        q[23:26] += (
            (np.radians(ang) - q[23:26]) * blend(265, 267, n) * (1 - blend(390, 399, n))
        )
        want = blend(296, 315, n) * (1 - blend(357, 367, n))
        gasp = blend(357, 365, n) * (1 - blend(366, 382, n))
        q[20:23] += [0.27 * want + 0.18 * gasp, -0.20 * gasp, 0.19 * want + 0.20 * gasp]
        q[17:20] += [-0.42 * want - 0.22 * gasp, 0.24 * gasp, -0.2 * gasp]


def retime(monkey, ticks, source):
    tag = "monkey" if monkey else "crab"
    m = mj.MjModel.from_xml_path(
        str(
            MONKEY / "mico/assets/mico.xml" if monkey else CRAB / "mjcf/crab_hd1910.xml"
        )
    )
    d = mj.MjData(m)
    old = dict(np.load(PARENT / f"{tag}.npz"))
    vel = np.empty(m.nv)
    for n in range(201, 540) if monkey else range(294, 459):
        u = ticks[n]
        lo = int(u)
        a, b = source[lo : lo + 2]
        d.qpos[:] = a
        mj.mj_differentiatePos(m, vel, 1, a, b)
        mj.mj_integratePos(m, d.qpos, vel, float(u - lo))
        if monkey:
            acting(n, d.qpos)
        mj.mj_kinematics(m, d)
        old["xyz"][n] = d.xpos
        old["rot"][n] = d.xmat.reshape(-1, 3, 3)
    np.savez(DEST / f"{tag}.npz", **old)
    folder = MONKEY / "cad" if monkey else CRAB / "studio"
    hulls = local_hulls(folder, old["bodies"], old["rest"], old["basis"])
    tips = np.array(
        [
            old["xyz"][:, b, 0] + (old["rot"][:, b, 0] @ v.T).max(axis=1)
            for b, v in hulls.items()
        ]
    )
    return old["xyz"][:, 1], tips.max(axis=0)


def camera(n, s, h):
    x, y, _ = s[n]
    a, b, _ = h[n]
    if 249 <= n < 286:
        r = blend(249, 285, n)
        return (
            [(x + a) / 2 + 0.018, -0.042, 0.162 + 0.05 * np.sin(np.pi * r)],
            -58 - 12 * r,
            23 - 6 * r,
            1.35 - 0.028 * r,
            49,
            10,
            0.0,
        )
    if 286 <= n < 304:
        r = blend(286, 304, n)
        return (
            [1.536, 0.151, 0.060 - 0.022 * r],
            -154 + 9 * r,
            35 - 10 * r,
            0.483 - 0.065 * r,
            55,
            8,
            -0.012,
        )
    if 304 <= n < 327:
        r = blend(304, 327, n)
        return (
            [a + 0.005, b - 0.098, 0.169],
            -53 + 12 * r,
            12 - 5 * r,
            0.595 - 0.042 * r,
            52,
            10,
            -0.01,
        )
    if 327 <= n < 354:
        r = blend(327, 354, n)
        return (
            [(x + a) / 2 + 0.064, -0.005, 0.137],
            -88 - 9 * r,
            64 - 11 * r,
            1.255 - 0.043 * r,
            48,
            8,
            -0.03,
        )
    if 354 <= n < 380:
        r = blend(358, 366, n)
        return (
            [a + 0.002 + 0.028 * r, b - 0.053, 0.297 + 0.024 * r],
            -73 + 14 * r,
            -8 + 11 * r,
            0.335 - 0.083 * r,
            56,
            7,
            -0.02,
        )
    if 380 <= n < 415:
        r = blend(380, 415, n)
        return (
            [(x + a) / 2 + 0.06, 0, 0.152],
            -100 + 10 * r,
            28 - 5 * r,
            1.17 - 0.11 * r,
            58,
            8,
            -0.04,
        )
    if 415 <= n < 435:
        r = blend(415, 435, n)
        return (
            [1.735, 0, 0.146],
            -103 + 12 * r,
            49 + 15 * r,
            1.30 - 0.10 * r,
            52,
            8,
            0.0,
        )
    if 435 <= n < 480:
        r = blend(435, 459, n)
        return ([1.83 + 0.08 * r, 0, 0.1], -90, 89.97, 1.275 - 0.165 * r, 96, 11, 0.0)
    if n >= 480:
        r = blend(480, 539, n)
        return (
            [x + 0.031, y + 0.109, 0.168],
            -23 - 11 * r,
            10 - 8 * r,
            0.75 - 0.066 * r,
            48,
            3.8,
            -0.064,
        )
    return None


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    run_turn()
    walk = np.load(DEST / "turn.npz")
    ht = OLD["monkey_tick"].copy()
    ht[201:] = track(
        [
            (200, ht[200]),
            (224, 633),
            (249, 689),
            (266, 724),
            (271, 742),
            (286, 810),
            (289, 818.8),
            (304, 859),
            (320, 904),
            (354, 943),
            (363, 953),
            (380, 990),
            (394, 1019),
            (415, 1031),
            (435, 1042),
            (459, 1051),
            (466, 1051),
            (479, 1072),
            (539, 1179),
        ],
        np.arange(201, 540),
    )
    st = OLD["tick"].copy()
    st[294:459] = track(
        [
            (293, st[293]),
            (305, 702),
            (327, 755),
            (353, 851),
            (380, 883),
            (415, 904),
            (435, 921),
            (459, st[459]),
            (466, st[466]),
        ],
        np.arange(294, 459),
    )
    h, high = retime(True, ht, walk["qpos"])
    s, claw = retime(False, st, np.load(OUT / "Snappy.npz")["qpos"])
    np.savez(DEST / "banana.npz", **dict(np.load(PARENT / "banana.npz")))
    cam = OLD["camera"].copy()
    smooth_s, smooth_h = [gaussian_filter1d(x, 3.8, axis=0) for x in [s, h]]
    for n in range(249, 540):
        xyz, *settings = camera(n, smooth_s, smooth_h)
        cam[n] = np.r_[xyz, settings]
    cuts = OLD["cuts"].copy()
    cuts[9] = 249
    data = {
        **OLD,
        "cuts": cuts,
        "camera": cam,
        "tick": st,
        "monkey_tick": ht,
        "front": np.stack([claw, high]),
    }
    np.savez(DEST / "race.npz", **data)
    for n in (
        201,
        223,
        249,
        258,
        266,
        273,
        282,
        290,
        300,
        330,
        350,
        366,
        380,
        395,
        415,
        435,
        459,
        466,
        476,
    ):
        print(
            n,
            "body x",
            np.round([s[n, 0], h[n, 0]], 3),
            "leading point",
            data["front"][:, n].round(3),
            "yaw",
            round(walk["yaw"][round(ht[n])]),
        )
    print("Crossings", [int(np.flatnonzero(y >= 2)[0]) for y in data["front"]])
    assert h[266, 0] - s[266, 0] > 0.45 and high[266] - claw[266] > 0.25
    assert abs(walk["yaw"][724]) < 7 and walk["yaw"][820] < -125
    assert np.all(np.diff(ht) >= 0) and np.all(np.diff(st) >= 0)
    assert np.flatnonzero(claw >= 2)[0] == 459 and high[459] < 2


if __name__ == "__main__":
    main()
