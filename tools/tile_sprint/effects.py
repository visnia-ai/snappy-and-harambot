"""Camera-tracked, removable track paint, boost effects and finish. All coordinates in metres."""

from pathlib import Path

import cv2 as cv
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "out/tile-sprint"
RACE = dict(np.load(OUT / "race.npz"))
S, H = [np.load(OUT / f"{tag}.npz")["xyz"][:, 1] for tag in ("crab", "monkey")]
WHITE = (255, 253, 239)
NAVY = (14, 22, 43)
RED = (255, 77, 41)
GOLD = (255, 201, 23)
CYAN = (43, 236, 255)
W = 1080
HEIGHT = 1920
cv.setNumThreads(2)


def ease(a, b, x):
    z = np.clip((x - a) / (b - a), 0, 1)
    return z * z * (3 - 2 * z)


def project(frame, xyz, camera=None):
    x, y, z, az, el, width, lens, _, _ = (
        RACE["camera"][frame] if camera is None else camera
    )
    a, b = np.radians([az, el])
    co, si = np.cos(a), np.sin(a)
    cx, sx = np.cos(b), np.sin(b)
    axes = np.array([[-si, co, 0], [co * sx, si * sx, -cx], [-co * cx, -si * cx, -sx]])
    local = (np.asarray(xyz) - [x, y, z]) @ axes.T
    depth = local[..., 2:3] + width * lens / 36
    return [540, 960] + local[..., :2] * (W * lens / 36) / np.maximum(0.05, depth)


def floor_art(n, boosts=True, reverse=False):
    # Every decal is two dimensional in the plane of the floor. No new geometry
    # or collision objects in either controller's simulation.
    polys = []

    def poly(pts, color, k=1):
        if k > 0.003:
            polys.append((pts, (*color, round(255 * min(k, 1)))))

    def rect(x0, x1, y0, y1, c, alpha=1):
        poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], c, alpha)

    def dashed(x, y, dx, dy, length, gap, count, c, alpha):
        for j in range(count):
            rect(
                x + j * dx, x + j * dx + length, y + j * dy, y + j * dy + gap, c, alpha
            )

    if n < 145:
        opacity = 1 - ease(112, 145, n)
        for yc, col in [(-0.30, RED), (0.30, GOLD)]:
            if reverse:
                yc = -yc
            for d in (-1, 1):
                y = yc + 0.223 * d
                rect(-0.42, -0.325, y - 0.005, y + 0.005, col, 0.95 * opacity)
                rect(-0.105, -0.010, y - 0.005, y + 0.005, col, 0.95 * opacity)
                for x in [-0.42, -0.019]:
                    rect(x, x + 0.009, y, y - 0.066 * d, col, 0.95 * opacity)
            rect(-0.006, 0.004, yc - 0.216, yc + 0.216, WHITE, 0.98 * opacity)
            dashed(0.016, yc - 0.21, 0, 0.033, 0.011, 0.016, 13, WHITE, 0.7 * opacity)
    if 71 <= n < 328:
        fade = ease(71, 90, n) * (1 - ease(282, 304, n))
        # Light split between the lanes and two rows of timing ticks.
        dashed(0.068, 0, 0.16, 0, 0.07, 0.005, 12, WHITE, 0.48 * fade)
        for side in (-1, 1):
            y = side * 0.586
            for k in range(20):
                x = 0.1 * k
                rect(
                    x,
                    x + 0.008,
                    y,
                    y - side * (0.055 if k % 5 == 0 else 0.024),
                    WHITE,
                    (0.74 if k % 5 == 0 else 0.48) * fade,
                )
    for x, y, col, mark, who in (
        [
            (0.438, 0.30, CYAN, 152, H),
            (0.906, -0.34, RED, 207, S),
        ]
        if boosts
        else []
    ):
        vis = ease(mark - 39, mark - 27, n) * (1 - ease(mark + 17, mark + 38, n))
        if vis < 0.005:
            continue
        blast = np.exp(-(((n - mark - 1) / 5) ** 2))
        rect(x - 0.18, x + 0.18, y - 0.175, y + 0.175, NAVY, 0.59 * vis)
        for sign in (-1, 1):
            for j in (0, 1):
                v = y + sign * (0.169 + j * 0.010)
                rect(
                    x - 0.177,
                    x + 0.177,
                    v - 0.0022,
                    v + 0.0022,
                    col,
                    (0.96 if not j else 0.4) * vis,
                )
            for k in range(4):
                t = x - 0.146 + k * 0.076
                strength = vis * (0.6 + 0.4 * np.cos((n - mark) * 0.63 - k * 1.52) ** 2)
                for a, b, tint, power in [
                    (0, 0.059, col, strength),
                    (0.018, 0.035, WHITE, vis * (0.68 + 0.26 * blast)),
                ]:
                    poly(
                        [
                            (t + a, y),
                            (t + a - 0.056, y + 0.135 * sign),
                            (t + b - 0.056, y + 0.135 * sign),
                            (t + b, y),
                        ],
                        tint,
                        power,
                    )
        if mark <= n < mark + 23:
            phase = (n - mark) / 23
            q = np.linspace(0, 2 * np.pi, 73)
            circle = np.stack([np.cos(q), np.sin(q)], axis=1)
            r = 0.083 + 0.35 * phase**0.55
            for k in range(72):
                poly(
                    [
                        *(circle[k : k + 2] * r + who[n, :2]),
                        *(circle[k : k + 2][::-1] * (r - 0.012) + who[n, :2]),
                    ],
                    col,
                    (1 - phase) ** 1.5,
                )
    if n >= 240:
        opacity = ease(240, 252, n)
        for j in range(30):
            y0 = -0.71 + j * 1.42 / 30
            for k in (0, 1):
                rect(
                    2 + k * 0.048,
                    2 + (k + 1) * 0.048,
                    y0,
                    y0 + 1.42 / 30,
                    WHITE if (j + k) % 2 else NAVY,
                    opacity * 0.93,
                )
        rect(1.995, 2, -0.71, 0.71, WHITE, opacity)
        rect(2.096, 2.1, -0.71, 0.71, WHITE, opacity)
    return polys


def ground(n, mask, camera=None, boosts=True, reverse=False):
    polys = floor_art(n, boosts, reverse)
    canvas = np.zeros((HEIGHT, W, 4), np.uint8)
    if polys:
        positions = np.array([p for p, c in polys])
        pts = np.concatenate(
            [positions, np.full((*positions.shape[:2], 1), 0.00032)], 2
        )
        screen = np.rint(project(n, pts, camera) * 8).astype(np.int32)
        valid = (screen.min(1) < [W * 8, HEIGHT * 8]).all(axis=1) & (
            screen.max(1) > [0, 0]
        ).all(axis=1)
        for i in np.flatnonzero(valid):
            cv.fillConvexPoly(
                canvas, screen[i], polys[i][1], lineType=cv.LINE_AA, shift=3
            )
    # Account for the in-camera occlusion of the race graphics.
    canvas[..., 3] = cv.subtract(canvas[..., 3], mask)
    return canvas


def read_img(file):
    bgr = cv.imread(str(file))
    if bgr is None:
        raise FileNotFoundError(file)
    return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def blend(base, rgba):
    # Alpha compositing in 16-bit integers; crop work to the visible area.
    x, y, w, h = cv.boundingRect(rgba[:, :, 3])
    if w == 0:
        return
    dest = base[y : y + h, x : x + w]
    src = rgba[y : y + h, x : x + w]
    alpha = src[:, :, 3:].astype(np.uint16)
    dest[:] = (src[:, :, :3] * alpha + dest * (255 - alpha) + 127) // 255


def prepare(n, proof=False, root=OUT):
    file = f"{n:04d}.png"
    src = root / ("proof" if proof else "frames") / file
    im = read_img(src)
    if im.shape[:2] != (HEIGHT, W):
        im = cv.resize(im, (W, HEIGHT), interpolation=cv.INTER_CUBIC)
    # A gentle display contrast curve and slightly richer red and yellow PLA.
    lin = np.arange(256) / 255
    curve = np.rint(np.clip((lin - 0.44) * 1.063 + 0.44, 0, 1) * 255).astype(np.uint8)
    im = cv.LUT(im, curve)
    grey = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
    im = cv.addWeighted(im, 1.13, cv.cvtColor(grey, cv.COLOR_GRAY2RGB), -0.13, 0.0)
    mask = read_img(root / "masks" / file)
    fg = cv.GaussianBlur(
        cv.max(cv.max(mask[:, :, 0], mask[:, :, 1]), mask[:, :, 2]), (5, 5), 0.85
    )
    return im, fg


def paint_race(n, im, mask):
    layer = ground(n, mask)
    if 119 <= n <= 245:
        glow = layer[:, :, :3].astype(np.float32) * (layer[:, :, 3:] / 255.0).astype(
            np.float32
        )
        glow *= ((glow.max(2) - glow.min(2)) > 100)[:, :, None]
        bloom = cv.resize(glow, (W // 6, HEIGHT // 6), interpolation=cv.INTER_AREA)
        bloom = cv.resize(cv.GaussianBlur(bloom, (0, 0), 3.7), (W, HEIGHT))
        im = cv.add(im, cv.convertScaleAbs(bloom, alpha=0.59))
    blend(im, layer)
    # Short luminous sparks are thrown backward from the active runner only.
    for mark, who, col in [(72, S, RED), (72, H, GOLD), (152, H, CYAN), (207, S, RED)]:
        if not mark <= n < mark + 29:
            continue
        rng = np.random.default_rng(mark + int(who is S))
        a = np.zeros_like(layer)
        m = 50
        life = rng.uniform(6, 16, m)
        dt = n - mark - rng.uniform(0, 13, m)
        seed = rng.random(m)
        height = 0.012 + seed * 0.043
        y = rng.choice([-1, 1], m) * rng.uniform(0.055, 0.105, m)
        vel = rng.uniform(0.012, 0.025, m)

        def points(t, who=who, vel=vel, y=y, height=height):
            return (
                project(
                    n,
                    np.stack(
                        [
                            who[n, 0] - 0.042 - t * vel,
                            who[n, 1] + y * (1 + 0.07 * t),
                            height + 0.015 * t - 0.0014 * t * t,
                        ],
                        1,
                    ),
                )
                .round()
                .astype(int)
            )

        start = points(dt)
        end = points(dt + 0.9)
        for k in np.flatnonzero((dt >= 0) & (dt < life) & (dt < 11)):
            tint = WHITE if k % 3 == 0 else col
            cv.line(
                a,
                start[k],
                end[k],
                (*tint, int(249 * (1 - dt[k] / life[k]))),
                int(2 + seed[k] * 6),
                cv.LINE_AA,
            )
        a[:, :, 3] = cv.subtract(a[:, :, 3], mask)
        blend(im, a)
    return im


def rays(n, im, origin, strength):
    if strength < 0.03:
        return
    layer = np.zeros((HEIGHT, W, 4), np.uint8)
    rng = np.random.default_rng(35840)
    for i in range(92):
        angle = i * 2.40008
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-u[1], u[0]])
        scale = 1 / max(abs(u[0]), abs(u[1]) * 0.64)
        radius = scale * (344 + ((rng.uniform(0, 400) + n * 36) % 400))
        tip = origin + radius * u
        base = tip + u * rng.uniform(112, 355)
        w = rng.uniform(1, 6)
        tri = np.array([tip, base + v * w, base - v * w], np.int32)
        cv.fillConvexPoly(
            layer,
            tri,
            (*WHITE, int(rng.uniform(45, 161) * strength)),
            lineType=cv.LINE_AA,
        )
    blend(im, layer)
