"""Render the crowd, depth and portal camera using the local CAD and motion cache on macOS."""

import ctypes as c
import json
import math
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from project import CACHE, ROBOT
from project import WORK as out

source = Path(__file__).with_name("low.cpp")
library = out / "low.dylib"
subprocess.run(
    ["clang++", "-std=c++17", "-O3", "-dynamiclib", source, "-framework", "OpenGL", "-o", library], check=True
)

take = out / "frames"


def smooth(u):
    t = min(1.0, max(0.0, u))
    return t * t * (3 - 2 * t)


lib = c.CDLL(str(library))
test = "test" in sys.argv
S = 3840
if lib.init(S) != 0:
    raise RuntimeError("OpenGL context unavailable")
pixels = np.empty((S, S, 3), np.uint8)
P = c.c_void_p


def add(v, f):
    v = np.ascontiguousarray(v, "f")
    f = np.ascontiguousarray(f, "i")
    lib.add(len(v), P(v.ctypes.data), f.size, P(f.ctypes.data))


root = ROBOT / "mico-mujoco/cad"
parts = [p for p in json.loads((root / "parts.json").read_text())["parts"] if "rollerblade" not in p["body"]]
names = {p["name"]: p for p in parts}
data = (root / "parts.bin").read_bytes()
m = mj.MjModel.from_xml_path(str(ROBOT / "mico-mujoco/mico/assets/mico.xml"))
d = mj.MjData(m)
mj.mj_forward(m, d)
rest = d.xpos.copy()


def read(p, scale=0):
    v = np.frombuffer(data, "f", p["nvert"] * 3, p["offset"]).reshape(-1, 3).astype(float) * 0.001
    f = np.frombuffer(data, "i", p["nface"] * 3, p["offset"] + p["nvert"] * 12).reshape(-1, 3)
    name = p["name"]
    # Preserve the shared rim of each printed insert at every distance.
    if p["kind"] == "printed":
        scale = 0
    if scale:
        a, b, e = v[f].transpose(1, 0, 2)
        sn = np.cross(b - a, e - a)
        orig = np.zeros_like(v)
        for k in range(3):
            np.add.at(orig, f[:, k], sn)
        key, first, inv = np.unique(
            np.round(v / scale).astype(int), axis=0, return_index=True, return_inverse=True
        )
        vv = np.zeros_like(v[first])
        np.add.at(vv, inv, v)
        v = vv / np.bincount(inv)[:, None]
        f = inv[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        f = np.unique(f, axis=0)
    a, b, e = v[f].transpose(1, 0, 2)
    normal = np.cross(b - a, e - a)
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, f[:, k], normal)
    if scale:
        normals[:] = 0
        np.add.at(normals, inv, orig)
    # Shared CAD curvature across the inlaid colours, without averaging
    # the front surface normals with normals inside the cutout.
    if name.startswith("Eye") or name == "Head shell":
        r = v - [0.0, -0.012, 0.3295]
        surface = np.abs(np.linalg.norm(r, axis=1) - (0.060 if name == "Head shell" else 0.0625)) < 0.00002
        normals[surface] = r[surface]
    if name.startswith("Ear inner"):
        r = v - [0.071 if name.endswith("L") else -0.071, 0, 0.3355]
        normals[:] = r
    if name == "Torso shell (belly)":
        normals[:] = v - [0, -0.0103, 0.1898]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    return np.c_[v, normals, np.tile(p["color"], (len(v), 1))], f


walk = np.load(CACHE / "walk.npz")
rollouts = {"walk": walk["q"]}
kernel = np.exp(-(np.arange(-24, 25) ** 2) / 72)
xy = (1 - 0.33) * walk["q"][:, :2] + 0.33 * walk["head"][:, :2]
tracks = {"walk": np.stack([np.convolve(x, kernel / kernel.sum(), "same") for x in xy.T], axis=1)}
take = out / ("test" if test else "frames")
take.mkdir(exist_ok=True)


def ease(i, a, b):
    return smooth((i - a) / (b - a))


def mix(a, b, x):
    return a + (b - a) * x


def path(t, knots):
    # Cubic Hermite spline with zero velocity at an extremum
    a = np.asarray(knots, float)
    x, y = a[:, 0], a[:, 1:]
    dx = np.diff(x)
    slope = np.diff(y, axis=0) / dx[:, None]
    tangent = np.zeros_like(y)
    tangent[1:-1] = np.where(
        slope[1:] * slope[:-1] > 0,
        2 * slope[1:] * slope[:-1] / np.where(abs(slope[1:] + slope[:-1]) > 1e-8, slope[1:] + slope[:-1], 1),
        0,
    )
    tangent[0] = slope[0]
    tangent[-1] = slope[-1]
    j = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
    u = (t - x[j]) / dx[j]
    return mix(y[j], y[j + 1], smooth(u)) + u * (1 - u) * dx[j] * ((1 - u) * tangent[j] - u * tangent[j + 1])


def render(name, camera, matrices, mesh, crowd):
    cam = np.array(camera, "f")
    tr = np.ascontiguousarray(matrices.transpose(0, 2, 1), "f")
    idx = np.ascontiguousarray(mesh, "i")
    lib.render(
        P(cam.ctypes.data), len(tr), P(tr.ctypes.data), P(idx.ctypes.data), P(pixels.ctypes.data), crowd
    )
    im = Image.fromarray(pixels[::-1].copy())
    return im


bounds = []


def bbox(v):
    from itertools import product

    lo = v[:, :3].min(0)
    hi = v[:, :3].max(0)
    return np.array(list(product(*zip(lo, hi))))


def glide(n, knots, width, log=False):
    a = np.asarray(knots, float)
    if log:
        a[:, 1] = np.log(a[:, 1])
    # Gaussian convolution removes angular acceleration steps at the control points.
    ts = np.arange(-3 * width, 3 * width + 0.01, 1.0)
    poses = [path(float(np.clip(n + v, 0, a[-1, 0])), a) for v in ts]
    result = np.average(poses, axis=0, weights=np.exp(-0.5 * (ts / width) ** 2))
    if log:
        result[0] = np.exp(result[0])
    return result


def crowd():
    idx = []
    bounds.extend([[], []])
    for b in range(1, 21):
        vv = []
        ff = []
        cnt = 0
        for p in parts:
            if p["body"] != m.body(b).name or p["kind"] not in ["servo", "printed", "component"]:
                continue
            if p["kind"] != "printed" and "(case)" not in p["name"]:
                continue
            v, f = read(p, 0.0013 if "Eye" in p["name"] else 0.0045)
            if not len(f):
                continue
            v[:, :3] -= rest[b]
            vv.append(v)
            ff.append(f + cnt)
            cnt += len(v)
        if not vv:
            p = next(p for p in parts if p["body"] == m.body(b).name)
            v, f = read(p, 0.003)
            v[:, :3] -= rest[b]
            vv = [v]
            ff = [f]
        add(np.vstack(vv), np.vstack(ff))
        bounds[0].append(bbox(np.vstack(vv)))
        idx.append(b - 1)
    rng = np.random.default_rng(16)
    q = np.concatenate([np.load(CACHE / f"crowd{i}.npz")["q"] for i in range(3)])[rng.permutation(240)]
    q = q.copy()
    # Individually simulated stumbles at different times in the formation.
    fall = np.load(CACHE / "crowdfalls.npz")["q"]
    for ix, j in enumerate([99, 40, 164, 216, 30, 51, 13, 91, 0, 6]):
        q[j] = fall[ix]
    yaw = 2 * np.arctan2(q[:, 0, 6], q[:, 0, 3])
    # Keep a clear centre aisle and let every robot sway within its lane.
    target = rng.uniform(-0.22, 0.22, 240)
    # Sixteen staggered columns with an open strip along the front. Lead stands one pace ahead.
    offsets = np.array(
        [
            [sign * (0.355 + col * 0.457 + 0.19 * (row % 2)), row * 0.65 + 0.19 + 0.042 * (col % 2)]
            for row in range(15)
            for sign in (-1, 1)
            for col in range(8)
        ]
    )
    offsets[:16, 1] += 0.065 * np.exp(-np.arange(16) // 2)
    # Foreground takes are the steady walkers. Stumbles remain in the deeper ranks.
    ranked = sorted(
        range(240),
        key=lambda j: (
            float(np.std(q[j, 60:, 2])) + abs(float(np.linalg.norm(q[j, -1, :2] - q[j, 0, :2])) - 1) * 0.05
        ),
    )
    q = q[ranked]
    yaw = 2 * np.arctan2(q[:, 0, 6], q[:, 0, 3])
    # Cast front row for a forward-facing gait across the full duration.
    turning = np.unwrap(2 * np.arctan2(q[:, :, 6], q[:, :, 3]), axis=1)
    quality = (
        turning[:, 62:].std(axis=1) + np.abs(np.linalg.norm(q[:, -1, :2] - q[:, 0, :2], axis=1) - 1) * 0.5
    )
    order = np.argsort(quality)
    front = order[:16]
    q = q[np.r_[front, np.delete(np.arange(240), front)]]
    turning = np.unwrap(2 * np.arctan2(q[:, :, 6], q[:, :, 3]), axis=1)
    yaw = turning[:, 68:295].mean(axis=1)
    target[:16] = np.array(
        [
            0.06,
            -0.07,
            0.06,
            -0.14,
            -0.045,
            0.04,
            -0.11,
            0.05,
            -0.05,
            -0.06,
            -0.12,
            0.06,
            -0.05,
            0.04,
            0.05,
            -0.03,
        ]
    )

    fidx = np.maximum(np.arange(301) - 60, 0)
    focus = rollouts["walk"][fidx].copy()
    rotxy = np.array(
        [[np.cos(3 * np.pi / 4), np.sin(3 * np.pi / 4)], [-np.sin(3 * np.pi / 4), np.cos(3 * np.pi / 4)]]
    )
    formation = (tracks["walk"][fidx] - tracks["walk"][0]) @ rotxy
    focus[:, :2] = (focus[:, :2] - tracks["walk"][0]) @ rotxy
    for j in range(len(q)):
        ang = target[j] - yaw[j]
        cs, ss = math.cos(ang / 2), math.sin(ang / 2)
        w, x, y, z = q[j, :, 3:7].copy().T
        q[j, :, 3:7] = np.stack([cs * w - ss * z, cs * x - ss * y, cs * y + ss * x, cs * z + ss * w], 1)
        xy = (q[j, :, :2] - q[j, 0, :2]) @ np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
        drift = np.linspace(0, 1, len(xy))[:, None] * xy[-1]
        q[j, :, :2] = offsets[j] + formation + 0.032 * np.tanh((xy - drift) / 0.032)
    for j in range(len(focus)):
        rot = np.array([math.cos(3 * np.pi / 8), 0.0, 0.0, math.sin(3 * np.pi / 8)])
        mj.mju_mulQuat(focus[j, 3:7], rot, focus[j, 3:7].copy())
    q = np.concatenate([q, focus[None]])
    for b in range(1, 21):
        vv = []
        ff = []
        cnt = 0
        for p in parts:
            if p["body"] != m.body(b).name:
                continue
            v, f = read(p)
            v[:, :3] -= rest[b]
            vv.append(v)
            ff.append(f + cnt)
            cnt += len(v)
        add(np.vstack(vv), np.vstack(ff))
        bounds[1].append(bbox(np.vstack(vv)))
    for b in range(1, 21):
        vv = []
        ff = []
        cnt = 0
        for p in parts:
            if p["body"] != m.body(b).name or p["kind"] not in ["servo", "printed", "component", "horn"]:
                continue
            if p["kind"] == "servo" and "(case)" not in p["name"]:
                continue
            v, f = read(p, 0.0008 if "Eye" in p["name"] else 0.0019)
            if not len(f):
                continue
            v[:, :3] -= rest[b]
            vv.append(v)
            ff.append(f + cnt)
            cnt += len(v)
        add(np.vstack(vv), np.vstack(ff))
    alltr = np.tile(np.eye(4), (len(q), 20, 1, 1))
    allverts = np.array(bounds)[np.r_[np.zeros(240, dtype=int), 1]]
    checks = []

    # Walk the ranks at 90 percent of the original simulation speed.
    velocity = np.empty(m.nv)
    # Frame, lens-to-subject range, view azimuth, camera height, aim x, aim y, aim z, focal scale.
    keys = [
        [0, 0.456, 10, 0.302, -1.269, 0.184, 0.333, 0.77],
        [18, 0.54, 14, 0.215, -1.175, 0.181, 0.302, 0.738],
        [38, 0.622, 22, 0.125, -0.935, 0.175, 0.273, 0.609],
        [57, 0.688, 25, 0.073, -0.624, 0.13, 0.254, 0.523],
        [78, 0.82, 16, 0.129, -0.33, 0.092, 0.257, 0.47],
        [100, 0.962, 6, 0.193, -0.06, 0.029, 0.27, 0.469],
        [116, 0.975, -2, 0.224, 0.005, 0, 0.277, 0.503],
        [137, 0.829, -11, 0.180, 0.006, 0, 0.268, 0.55],
        [155, 0.686, -15, 0.137, 0, 0, 0.269, 0.56],
    ]

    # Carry the camera around the lead and ease down with him into the original first landing.
    endkeys = keys[:7] + [
        [135, 0.889, 4, 0.214, 0, 0, 0.244, 0.589],
        [155, 0.835, 27, 0.264, 0, 0, 0.214, 0.687],
        [167, 0.909, 41, 0.319, 0, 0, 0.208, 0.699],
        [181, 1.034, 49, 0.383, 0, 0, 0.151, 0.686],
        [191, 1.055, 51, 0.398, 0, 0, 0.14, 0.686],
    ]

    def pose_at(sequence, u):
        j = int(u)
        p = sequence[j].copy()
        mj.mj_differentiatePos(m, velocity, 1, p, sequence[j + 1])
        mj.mj_integratePos(m, p, velocity, u - j)
        return p

    def plate(cam, trans, ids, selected, i):
        from PIL import ImageFilter

        im = render(None, cam, trans[selected].reshape(-1, 4, 4), ids[selected], 1)
        z = np.empty((S, S), np.float32)
        lib.depth(P(z.ctypes.data))
        # Downsample in linear screen space before applying the depth of field.
        im = im.reduce(2)
        z = z[::-1].reshape(1920, 2, 1920, 2).min(axis=3).min(axis=1)
        z = 0.02 / (1 - z * (1 - 0.02 / 180))
        blur = np.clip((np.abs(z - cam[0]) - 0.21) * 0.51, 0, 1)
        blur *= 1 - 0.76 * ease(i, 12, 100)
        layer = im.filter(ImageFilter.GaussianBlur(1920 * 0.0036))
        return Image.composite(layer, im, Image.fromarray(np.uint8(255 * blur)))

    # Same world transform, clock and grid as the crowd, all the way to the ring.
    def sweep(i):
        dist, az, ht, cx, cy, cz, lens = mix(glide(i, keys, 7), glide(i, endkeys, 7), ease(i, 102, 125))
        f = 62 + 1.5 * i
        ix = int(f)
        cx, cy = mix(formation[ix], formation[ix + 1], f - ix) + [cx, cy]
        return np.array([dist, az, np.degrees(np.arcsin((ht - cz) / dist)), cx, cy, cz, lens])

    ref = sweep(135)
    base = rollouts["walk"]
    origin = (tracks["walk"] - tracks["walk"][0]) @ rotxy

    def timing(i):
        # Continue 90% speed. Ease out three physics ticks over two seconds to land on cue.
        return 2 + 1.5 * i - 3 * ease(i, 135, 198)

    def anchor(k):
        j = int(k)
        return mix(origin[j], origin[j + 1], k - j)

    near = anchor(timing(199))
    np.save(take / "plane", near)
    for i in [8, 53, 85, 118, 136, 157, 198] if test else range(199):
        f = min(62 + 1.5 * i, 297)
        if i < 135:
            lead = pose_at(focus, f)
        else:
            k = timing(i)
            lead = pose_at(base, k)
            lead[:2] = (lead[:2] - tracks["walk"][0]) @ rotxy
            mj.mju_mulQuat(lead[3:7], rot, lead[3:7].copy())
        # Back ranks dissolve first, then the foreground, including all cast shadows.
        levels = [240, 64, 16, 0]
        step = max(0, min(2, (i - 102) // 14))
        blend = ease(i, 102 + 14 * step, 116 + 14 * step)
        for j in [*range(levels[step] if i < 144 else 0), 240]:
            d.qpos[:] = lead if j == 240 else pose_at(q[j], f)
            mj.mj_kinematics(m, d)
            alltr[j, :, :3, :3] = d.xmat[1:].reshape(-1, 3, 3)
            alltr[j, :, :3, 3] = d.xpos[1:]
        ids = np.tile(idx, (len(q), 1))
        ids[-1] += 20
        ids[:48] += 40
        ids[:16] -= 20
        if i < 135:
            cam = sweep(i)
            alpha = 0
        else:
            # Ease out of the crowd push-in without reversing the orbit or tilting abruptly.
            t = i - 135
            lift = ease(i, 160, 199)
            az = ref[1] + 0.68 * 5.2 * (1 - np.exp(-t / 5.2)) + 4.1 * ease(i, 161, 199)
            el = ref[2] + 0.15 * 11 * (1 - np.exp(-t / 11)) + 11.05 * lift
            cz = ref[5] - 0.00187 * 18 * (1 - np.exp(-t / 18)) - 0.006 * lift
            dist = ref[0] - 0.00425 * 5 * (1 - np.exp(-t / 5)) + 0.453 * ease(i, 137, 199)
            mag = ref[6] / ref[0] + 0.00891 * 6 * (1 - np.exp(-t / 6)) + 0.04 * lift
            lens = mag * dist
            offset = (ref[3:5] - anchor(204.5)) * (1 - ease(i, 135, 150))
            cx, cy = anchor(k) + offset
            cam = np.array([dist, az, el, cx, cy, cz, lens])
            alpha = lift
        dist, az, el, cx, cy, cz, lens = cam
        co, si = np.cos(np.deg2rad(az)), np.sin(np.deg2rad(az))
        corners = (allverts @ alltr[:, :, :3, :3].transpose(0, 1, 3, 2) + alltr[:, :, None, :3, 3]).reshape(
            len(q), -1, 3
        )
        X, Y, Z = (corners - [cx, cy, cz]).transpose(2, 0, 1)
        X, Y = co * X - si * Y, si * X + co * Y
        co, si = np.cos(np.deg2rad(el)), np.sin(np.deg2rad(el))
        depth = dist + co * Y - si * Z
        scale = 960 * lens / 0.296213 / np.maximum(depth, 0.001)
        xx = 960 + X * scale
        yy = 960 - (Y * si + Z * co) * scale
        rect = np.c_[xx.min(1), yy.min(1), xx.max(1), yy.max(1)]
        selected = (rect[:, 0] < 2500) & (rect[:, 2] > -580) & (depth.max(1) > 0.02)

        def layer(count):
            return plate(cam, alltr, ids, selected & ((np.arange(241) < count) | (np.arange(241) == 240)), i)

        if blend >= 1:
            im = layer(levels[step + 1])
        elif blend <= 0:
            im = layer(levels[step])
        else:
            im = Image.blend(layer(levels[step]), layer(levels[step + 1]), blend)
        if i >= 168:
            # Store camera and metric depth for occlusion by limbs and contact lighting.
            za, ze = np.deg2rad([az, el])
            fw = np.array([np.sin(za) * np.cos(ze), np.cos(za) * np.cos(ze), -np.sin(ze)])
            right = np.array([np.cos(za), -np.sin(za), 0])
            up = np.cross(right, fw)
            eye = np.array([cx, cy, cz]) - fw * dist
            np.save(take / f"c{i + 510}", np.r_[eye, fw, up, lens])
            z = np.empty((S, S), np.float32)
            lib.depth(P(z.ctypes.data))
            z = 0.02 / (1 - z[::-1].reshape(1920, 2, 1920, 2).min(axis=3).min(axis=1) * (1 - 0.02 / 180))
            Image.fromarray((z.clip(0, 5) * 10000).astype("uint16")).save(
                take / f"d{i + 510}.png", compress_level=1
            )
        if i == 198:
            empty = render(None, cam, np.zeros((0, 4, 4)), np.zeros(0, dtype=int), 1)
            empty.reduce(2).save(take / "empty.jpg", quality=99, subsampling=0)
        checks.append([i, *rect[-1], *cam, alpha, blend])
        im.save(take / f"row{i:03}.jpg", quality=99, subsampling=0)
        if i % 15 == 0:
            print(i, rect[-1].round(), flush=True)
    np.savetxt(take / "bounds.csv", checks, delimiter=",")


if __name__ == "__main__":
    crowd()
