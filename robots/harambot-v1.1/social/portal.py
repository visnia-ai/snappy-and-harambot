import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from project import CACHE, WORK

folder = WORK / "frames"


def ease(x):
    v = np.clip(x, 0.0, 1.0)
    return v * v * (3 - 2 * v)


def scene(n):
    if not 678 <= n < 709:
        raise ValueError("Expected simulated portal frames 678 through 708")
    warm = Image.open(CACHE / "LivePortal/room.jpg")
    sim = Image.open(folder / f"row{n - 510:03}.jpg")
    S = warm.width
    matrix = np.load(folder / f"c{n}.npy")
    eye, forward, up = matrix[:9].astype("f").reshape(3, 3)
    f = S / 2 / 0.296213 * matrix[9]
    near = np.r_[np.load(folder / "plane.npy"), 0.195].astype("f")
    normal = np.array([0, -1.0, 0.0], "f")
    side = np.array([-1.0, 0.0, 0.0], "f")
    right = np.cross(forward, up)
    g = ((np.arange(S, dtype="f") + 0.5 - S / 2) / f).astype("f")

    def axis(vec):
        return forward @ vec + (right @ vec) * g[None, :] - (up @ vec) * g[:, None]

    ray_d = axis(normal)
    ray_h = axis(side)
    ray_z = axis(np.array([0, 0, 1.0], "f"))
    z = np.asarray(Image.open(folder / f"d{n}.png"), dtype="f") * 0.0001
    # Hold the distant haze at its original tone as the portal fills the frame.
    w = ease((n - 678) / 12)
    grad = Image.new("RGB", (S, S))
    arr = np.interp(np.arange(S), [0, 400, 850, 1130, 1919], [0, 0.43, 1, 1, 1])
    grad = Image.fromarray(
        np.uint8(np.array([7, 12, 25]) + arr[:, None, None] * np.array([36, 52, 68]))
    ).resize((S, S))
    sim = Image.composite(grad, sim, Image.fromarray(np.uint8(255 * w * ease((z - 2.0) / 2.5))))
    d = (near - eye) @ normal / ray_d
    x = (eye - near) @ side + ray_h * d
    y = eye[2] - near[2] + ray_z * d
    h = eye[2] + z * ray_z
    robot = (h > 0.0033) & (z < 1.70)
    # Use the per-pixel camera depth, so limbs step through independently and hide the near rim.
    infront = Image.fromarray(((z < d - 0.0003) & robot).astype("uint8") * 255).filter(
        ImageFilter.GaussianBlur(1.3)
    )
    occ = np.asarray(infront, dtype="f") / 255
    # Two jets climb out of the floor and meet. The wave of warm light
    # follows them before the front of the torso crosses the threshold.
    open_u = float(ease((n - 678) / 22))
    burst = float(np.exp(-0.5 * ((n - 700) / 1.8) ** 2))
    crossing = float(np.exp(-0.5 * ((n - 709) / 2.0) ** 2))
    radius = 0.228 + 0.0045 * burst + 0.006 * crossing - 0.226 * ease((n - 716) / 19)
    r = np.sqrt((x * 1.14) ** 2 + y * y)
    stop = -1.01 + open_u * (np.pi / 2 + 1.01)
    height = radius * np.sin(stop)
    # Reveal the room from the point of origin, with a bright edge as the wave travels.
    arc = ease((height - y + 0.006) / 0.021)
    wavefront = 0.018 + 0.87 * float(ease((n - 681) / 24)) ** 1.7
    ground_r = np.sqrt(x * x + (y + 0.196) ** 2)
    reveal = ease((wavefront - ground_r + 0.04) / 0.108) * ease((n - 682) / 11)
    reveal = np.maximum(reveal, float(ease((n - 699) / 6)))
    # The far world is visible only in the opening, past the ground contact line.
    floor = np.clip((y + 0.196) * 260, 0, 1)
    aperture = ease((radius - r) * 410 + 0.5) * (1 - occ)
    aperture *= np.where(robot, 1.0, np.maximum(floor, 1 - ease((n - 679) / 10)))
    aperture = np.maximum(robot, aperture)
    aperture = 1 - reveal * (1 - aperture)
    mask = Image.fromarray(np.uint8(255 * aperture)).filter(ImageFilter.GaussianBlur(0.96))
    im = Image.composite(sim, warm, mask)
    # Streaks and embers stay on the physical portal plane as the camera travels sideways.
    rng = np.random.default_rng(8149)
    light = Image.new("RGB", (S, S))
    draw = ImageDraw.Draw(light)

    def project(angle, r, zoff=0):
        xx = np.cos(angle) * r / 1.14
        yy = np.sin(angle) * r
        orig = near - eye
        vx = orig[0] + side[0] * xx
        vy = orig[1] + side[1] * xx
        vz = orig[2] + yy + zoff

        def dot(v):
            return vx * v[0] + vy * v[1] + vz * v[2]

        return np.stack((S / 2 + f * dot(right) / dot(forward), S / 2 - f * dot(up) / dot(forward)), axis=-1)

    def stroke(angles, radii, col, width):
        pts = project(angles, radii)
        draw.line([tuple(p) for p in pts], fill=col, width=width, joint="curve")

    u = np.linspace(0, 2 * np.pi, 490)
    pulse = (n - 678) * 0.17
    for j in range(13):
        spread = 0.002 + 0.0011 * j
        rad = radius + spread * np.sin(3 * u + pulse * (j % 3 + 1) + j) * np.cos(5 * u - 2 * pulse + j)
        stroke(u, rad, [(255, 107, 13), (255, 161, 39), (23, 191, 251)][j % 3], 2 + j % 3)
    for j in range(51):
        a = rng.uniform(0, 6.283) + pulse * rng.uniform(0.36, 1.13)
        v = np.linspace(a, a + rng.uniform(0.12, 0.83), 41)
        offset = rng.uniform(-0.021, 0.022)
        stroke(
            v,
            radius + offset + 0.003 * np.sin(v * 9 + pulse * 3 + j),
            (17, 210, 255) if offset < -0.005 else (255, 109 + int(rng.random() * 83), 17),
            int(rng.integers(1, 5)),
        )
    stroke(u, radius + 0.0013 * np.sin(u * 19 + pulse * 4), (255, 249, 193), 8)
    # Distinct expanding sparks with hot heads and short trailing arcs.
    count = 540
    life = (rng.random(count) + (n - 678) / rng.uniform(8, 19, count)) % 1
    theta = rng.random(count) * 6.283 + life * rng.uniform(0.05, 0.81, count)
    rr = radius + life**1.6 * rng.uniform(0.008, 0.134, count)
    pts = project(theta, rr)
    tails = project(theta - rng.uniform(0.003, 0.051, count), rr - life * 0.009)
    for j, (p, q) in enumerate(zip(pts, tails)):
        v = 1 - life[j] ** 2
        col = (255, 194, 61) if j % 5 else (70, 209, 255)
        draw.line([tuple(p), tuple(q)], tuple(int(u * v) for u in col), width=1 + j % 4)
        if j % 7 == 0:
            s = 4 * v
            draw.ellipse((p[0] - s, p[1] - s, p[0] + s, p[1] + s), fill=(255, 254, 218))
    # Tight cores and twisting particle tails at the two moving tips.
    if n <= 703:
        for a in [stop, np.pi - stop]:
            cx, cy = project(a, radius)
            for k in range(75):
                dtheta = rng.uniform(-0.24, 0.085)
                dist = rng.normal(0, 0.015)
                point = project(a + dtheta, radius + dist)
                draw.line([(cx, cy), tuple(point)], fill=(255, int(rng.integers(122, 244)), 48), width=2)
            w = 15 + 20 * burst
            draw.ellipse((cx - w, cy - w, cx + w, cy + w), fill=(255, 255, 255))
    opacity = (1 - ease((n - 728) / 8)) * ease((n - 678) / 3)
    light = Image.composite(
        light,
        Image.new("RGB", light.size),
        Image.fromarray(np.uint8(255 * opacity * (1 - occ) * floor * (arc if n < 700 else 1))),
    )
    # Diffuse warm spill on the mat and a cool inner edge.
    rgb = np.asarray(im, dtype="f")
    floor_glow = (
        (1 - robot.astype("f"))
        * np.exp(-13 * np.abs(d - z) - 9 * np.abs(np.abs(x) - 0.105))
        * np.clip(1 - np.abs(h) * 160, 0, 1)
    )
    spill = np.exp(-np.abs(r - radius) * 28) * (0.45 + 0.55 * (1 - occ))
    flare = (floor_glow * 76 + spill * 35 * floor) * opacity
    if n < 700:
        flare *= arc
    if n <= 703:
        sx = radius * np.cos(stop) / 1.14
        hot = np.exp(-((np.abs(x) - sx) ** 2 + (y - height) ** 2) / 0.0011)
        flare += hot * 180 * opacity
    rgb += flare[:, :, None] * np.array([1, 0.54, 0.145], "f")
    if 682 <= n <= 704:
        lightfront = (
            np.exp(-(((ground_r - wavefront) / 0.035) ** 2)) * ease((n - 682) / 9) * (1 - ease((n - 697) / 6))
        )
        rgb += lightfront[:, :, None] * np.array([52.0, 37.0, 18.0], "f")
    if 694 <= n <= 717:
        # A warm cast across the head on ignition and a cool contour where the robot crosses.
        arcglow = np.exp(-(((y - 0.22) / 0.17) ** 2) - (x / 0.25) ** 2)
        rgb += burst * arcglow[:, :, None] * np.array([75.0, 55.0, 27.0], "f")
        edge = np.exp(-(((d - z) / 0.023) ** 2)) * robot
        # One flash on the crossing hit, concentrated at the moving silhouette.
        glint = np.exp(-0.5 * ((n - 708.6) / 0.98) ** 2) * np.exp(-0.55 * (r / 0.218) ** 2)
        rgb += glint[:, :, None] * np.array([139.0, 163.0, 190.0], "f")
        rgb += crossing * (0.17 + edge[:, :, None]) * np.array([22.0, 75.0, 91.0], "f")
        rgb += (np.exp(-(((1.14**2 * x * x + y * y) ** 0.5 - radius - 0.066) ** 2) / 0.002) * crossing)[
            :, :, None
        ] * np.array([14, 57, 62], "f")
    small = light.resize((S // 4, S // 4), Image.Resampling.BILINEAR)
    for lum, w in [
        (light, 0.94),
        (light.filter(ImageFilter.GaussianBlur(6)), 0.82),
        (small.filter(ImageFilter.GaussianBlur(6)).resize((S, S)), 1.16),
        (small.filter(ImageFilter.GaussianBlur(22)).resize((S, S)), 1.44),
    ]:
        rgb += w * (1 + 0.35 * crossing + 0.38 * burst) * np.asarray(lum, dtype="f")
    Image.fromarray(rgb.clip(0, 255).astype("uint8")).save(
        folder / f"portal{n}.jpg", quality=97, subsampling=0
    )


if __name__ == "__main__":
    seq = list(map(int, sys.argv[1:])) or list(range(678, 709))
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(scene, seq)):
            if i % 10 == 0:
                print(i, flush=True)
