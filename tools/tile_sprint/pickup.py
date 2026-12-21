"""Original 3D collectible, projected light and deterministic prize reel for the edit."""

import math
import subprocess
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
from effects import HEIGHT, W, ease, project
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial.transform import Rotation

BOX = np.array([1.115, 0.342, 0.131])
HIT = 220
REEL = 227
LOCK = 259
REVEAL = 278
WIN = 11
ICONS = [
    "bell",
    "heart",
    "magnet",
    "gem",
    "glove",
    "cherry",
    "bell",
    "magnet",
    "heart",
    "glove",
    "gem",
    "banana",
    "cherry",
    "magnet",
    "bell",
]
ART = Path(__file__).with_name("items.svg")
CREAM = (255, 254, 205)
YELLOW = (255, 201, 23)
VIOLET = (191, 71, 255)
CYAN = (74, 248, 255)
NAVY = (11, 12, 48)


@lru_cache(None)
def icon(key):
    src = subprocess.check_output(["rsvg-convert", "-i", key, "-w", "564", str(ART)])
    return Image.open(BytesIO(src)).convert("RGBA")


def stamp(layer, art, x, y, width, angle=0, alpha=1):
    if alpha <= 0.005 or width < 1:
        return
    img = art.resize(
        (round(width), max(1, round(width * art.height / art.width))),
        Image.Resampling.LANCZOS,
    )
    if angle:
        img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    if alpha < 1:
        img.putalpha(img.getchannel("A").point(lambda k: round(k * alpha)))
    layer.alpha_composite(img, (round(x - img.width / 2), round(y - img.height / 2)))


def star(pen, x, y, r, tint=CREAM):
    if r < 2:
        return

    def glint(k, c):
        pen.polygon(
            [
                (x + dx * r * k, y + dy * r * k)
                for dx, dy in [
                    (0, -1),
                    (0.2, -0.18),
                    (0.77, 0),
                    (0.19, 0.19),
                    (0, 1),
                    (-0.19, 0.18),
                    (-0.77, 0),
                    (-0.19, -0.18),
                ]
            ],
            fill=c,
        )

    glint(1, tint)
    glint(0.57, "white")


def shine(im, col, r):
    a = im.getchannel("A").filter(ImageFilter.GaussianBlur(radius=r))
    glow = Image.new("RGBA", im.size, col)
    glow.putalpha(a)
    glow.alpha_composite(im)
    return glow


def cube_pose(n):
    z = 0.011 * math.sin((n - 181) * 0.21)
    middle = BOX + [0, 0, z]
    orientation = Rotation.from_euler(
        "ZYX",
        [32 + (n - 201) * 3.94, 8 * math.cos(0.12 * n), 10 * math.sin(0.118 * n)],
        degrees=True,
    ).as_matrix()
    return middle, orientation


def chest(n, cam, middle, orientation, scale):
    """Project the six textured panels, the twelve bevels and the brass corner caps."""
    normal = np.eye(3)
    radius = 0.073 * scale
    inset = 0.064 * scale
    panels = []
    edges = []
    az, el = np.radians(cam[3:5])
    eye = np.array(cam[:3]) + cam[5] * cam[6] / 36 * np.array(
        [math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]
    )
    view = (eye - middle) @ orientation

    def screen(coords):
        return project(n, middle + np.asarray(coords) @ orientation.T, cam)

    center = screen(np.zeros(3))
    # Supersample only the small bounding rectangle around the moving object.
    corners = np.array(
        [
            [a, b, c]
            for a in [-radius, radius]
            for b in [-radius, radius]
            for c in [-radius, radius]
        ]
    )
    projected = screen(corners)
    left, top = np.floor(projected.min(0) - 7).astype(int)
    width, height = np.ceil(projected.max(0) + 7 - [left, top]).astype(int)
    canvas = np.zeros((height * 2, width * 2, 4), np.uint8)

    def xy(pts):
        return (screen(pts) - [left, top]) * 2

    for axis, sign in enumerate(np.sign(view)):
        v = normal[axis] * sign
        right = normal[1] if axis == 2 else np.cross(normal[2], v)
        up = np.cross(v, right)
        face = radius * v + inset * np.array(
            [up - right, up + right, -up + right, -up - right]
        )
        panels.append(
            (
                max(
                    0.72,
                    min(
                        1.09,
                        0.61
                        + 0.39 * abs(view[axis]) / np.linalg.norm(view)
                        + 0.13 * (orientation @ v)[2],
                    ),
                ),
                xy(face),
            )
        )
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for a in (-1, 1):
            for b in (-1, 1):
                u = normal[j] * a
                v = normal[k] * b
                if view @ (u + v) < radius + inset:
                    continue
                end = inset * normal[i]
                lo = u * radius + v * inset
                hi = v * radius + u * inset
                edges.append(
                    (
                        xy([lo + end, lo - end, hi - end, hi + end]),
                        (118, 247, 255, 255)
                        if (orientation @ (u + v))[2] > 0.28
                        else (89, 76, 197, 255),
                    )
                )
    for p in corners:
        sign = np.sign(p)
        if view @ sign < radius + 2 * inset:
            continue
        edges.append(
            (xy(inset * sign + normal * sign * (radius - inset)), (255, 215, 72, 255))
        )
    hull = cv.convexHull(
        np.rint(np.vstack([v for _, v in panels] + [v for v, _ in edges])).astype(
            "int32"
        )
    )
    cv.fillConvexPoly(canvas, hull, (*NAVY, 255), cv.LINE_AA)
    cv.polylines(canvas, [hull], True, (116, 255, 255, 255), 6, cv.LINE_AA)
    for v, c in edges:
        cv.fillConvexPoly(canvas, np.rint(v).astype("int32"), c, cv.LINE_AA)
    tex = np.asarray(icon("box"))
    uv = np.float32(
        [
            [0, 0],
            [tex.shape[1] - 1, 0],
            [tex.shape[1] - 1, tex.shape[0] - 1],
            [0, tex.shape[0] - 1],
        ]
    )
    for light, pts in panels:
        if cv.contourArea(np.float32(pts)) < 12:
            continue
        transform = cv.getPerspectiveTransform(uv, np.float32(pts))
        img = cv.warpPerspective(
            tex, transform, (width * 2, height * 2), flags=cv.INTER_LINEAR
        )
        core = img[:, :, 3] > 100
        canvas[core, :3] = np.clip(img[core, :3] * light, 0, 255).astype("uint8")
        canvas[core, 3] = 255
    return (
        Image.fromarray(
            cv.resize(canvas, (width, height), interpolation=cv.INTER_AREA)
        ),
        (int(left), int(top)),
        center,
    )


def box(n, cam, mask=None):
    """Alpha overlay in camera coordinates. The light on the tile sits behind the feet."""
    layer = Image.new("RGBA", (W, HEIGHT))
    middle, orientation = cube_pose(n)
    size = math.sqrt(ease(147, 157, n))
    if size == 0:
        return layer
    center = project(n, middle, cam)
    apparent = cam[6] * W / 36
    distance = cam[5] * cam[6] / 36
    span = 0.145 * apparent / distance
    # Ground illumination and two broken orbits in the plane of the tile.
    if n <= HIT + 6:
        rings = np.zeros((HEIGHT, W, 4), np.uint8)
        phase = np.linspace(0, 2 * np.pi, 100)
        t = (n - HIT) / 7
        fade = (1 - ease(HIT, HIT + 7, n)) * size

        def ring(r, angles):
            points = np.stack(
                (
                    BOX[0] + r * np.cos(angles),
                    BOX[1] + r * np.sin(angles),
                    np.full_like(angles, 0.001),
                ),
                1,
            )
            return np.rint(project(n, points, cam)).astype(np.int32)

        r = (0.092 + max(t, 0) * 0.124) * size
        cv.fillConvexPoly(
            rings, ring(r * 0.88, phase), (49, 10, 106, int(132 * fade)), cv.LINE_AA
        )
        cv.polylines(
            rings,
            [ring(r * 0.92, phase)],
            True,
            (212, 119, 255, int(181 * fade)),
            3,
            cv.LINE_AA,
        )
        for j in range(4):
            path = ring(r, phase[:19] + n * 0.084 + np.pi * j / 2)
            cv.polylines(
                rings,
                [path],
                False,
                (*(CYAN if j % 2 else CREAM), int(245 * fade)),
                round(span * 0.023),
                cv.LINE_AA,
            )
        plane = shine(Image.fromarray(rings), VIOLET, 12)
        if mask is not None:
            plane.putalpha(
                Image.fromarray(cv.subtract(np.asarray(plane.getchannel("A")), mask))
            )
        layer.alpha_composite(plane)
    if n <= HIT:
        art, origin, center = chest(
            n, cam, middle, orientation, size * (1 + 0.085 * ease(217, 220, n))
        )
        box_layer = Image.new("RGBA", layer.size)
        box_layer.alpha_composite(art, origin)
        layer.alpha_composite(shine(box_layer, (115, 72, 255), span * 0.085))
        pen = ImageDraw.Draw(layer)
        for j in range(13):
            p = (j * 0.618 + 0.027 * n) % 1
            q = j * 2.39 + n * 0.03
            x, y = center + span * np.array(
                [0.92 * np.cos(q), 0.48 * np.sin(q) + 0.46 - 0.91 * p]
            )
            star(
                pen,
                x,
                y,
                np.sin(p * np.pi) ** 2 * span * 0.08 * size,
                [CYAN, CREAM, (240, 147, 255)][j % 3],
            )
    if HIT <= n < REEL:
        rng = np.random.default_rng(998)
        age = n - HIT
        burst = Image.new("RGBA", layer.size)
        d = ImageDraw.Draw(burst)
        for j in range(46):
            a = 2.4 * j
            pos = (
                center
                + span
                * (0.20 + age * rng.uniform(0.10, 0.30))
                * np.array([np.cos(a), np.sin(a)])
                + [0, age**2 * 1.55]
            )
            col = [YELLOW, CREAM, CYAN, (190, 62, 254), (255, 135, 238), (88, 82, 255)][
                j % 6
            ]
            length = (1 - ease(1, 7, age)) * span * rng.uniform(0.06, 0.17)
            if j % 4 == 0:
                star(d, *pos, length, col)
                continue
            b = a + 0.49 * age
            v = length * np.array([np.cos(b), np.sin(b)])
            u = np.array([-v[1], v[0]]) * rng.uniform(0.24, 0.57)
            tri = [pos + v, pos - u, pos - v * 0.76, pos + u]
            d.polygon([tuple(pt) for pt in tri], col)
            d.polygon(
                [tuple(pt) for pt in tri[:3]], tuple((np.array(col) * 0.68).astype(int))
            )
        if age < 5:
            flash = [0.26, 1, 0.76, 0.40, 0.16][age]
            for j in range(14):
                angle = 2 * np.pi * j / 14
                v = (
                    span
                    * (0.79 + 0.31 * (j % 2))
                    * flash
                    * np.array([np.cos(angle), np.sin(angle)])
                )
                u = np.array([-v[1], v[0]]) * 0.23
                d.polygon([tuple(center + x) for x in (u, v, -u)], (255, 252, 205, 222))
            star(d, *center, span * 0.82 * flash, (255, 255, 255))
        layer.alpha_composite(shine(burst, (255, 206, 96), 13))
    return layer


def reel_progress(n):
    """Item spacings travelled. The final detent lands on the banana."""
    t = np.clip((n - REEL) / (LOCK - REEL), 0.0, 1.0)
    return (
        WIN * (1 - (1 - t) ** 1.83)
        if n <= LOCK
        else WIN + 0.061 * np.sin((n - LOCK) * 1.12) * np.exp(-0.4 * (n - LOCK))
    )


def ticks():
    return [
        REEL + (LOCK - REEL) * (1 - (1 - i / WIN) ** (1 / 1.83))
        for i in range(1, WIN + 1)
    ]


def reel(n, wide):
    cx = 540
    y = 245 if wide else 524
    canvas = Image.new("RGBA", (1080, 1080 if wide else 1920))
    case = Image.new("RGBA", (928, 396))
    d = ImageDraw.Draw(case)
    age = n - REEL
    win = ease(257, 260, n)

    # Backlit, enamel-framed single horizontal drum. The marked centre is the winning slot.
    def trim(x, y, w, h, r, c):
        d.rounded_rectangle((x, y, x + w, y + h), radius=r, fill=c)

    trim(29, 69, 870, 272, 74, (9, 5, 37, 138))
    trim(24, 52, 880, 278, 76, (246, 255, 255))
    trim(28, 56, 872, 270, 72, NAVY)
    trim(37, 64, 854, 249, 66, (72, 36, 142))
    trim(39, 64, 850, 230, 60, (98, 67, 211))
    trim(42, 65, 844, 214, 58, (166, 135, 255) if win < 0.5 else (249, 161, 22))
    trim(49, 77, 830, 216, 52, (59, 36, 121) if win < 0.5 else (203, 97, 5))
    trim(73, 91, 782, 197, 41, NAVY)
    trim(81, 99, 766, 180, 35, (22, 26, 64))
    for j in range(6):
        for x in [57, 871]:
            cy = 114 + j * 30
            c = CREAM if (j + age // 2) % 3 == 0 or win else (132, 104, 219)
            d.ellipse((x - 8, cy - 8, x + 8, cy + 8), c)
    active = (255, 214, 69) if win else CYAN
    trim(354, 71, 220, 236, 48, active)
    trim(361, 78, 206, 222, 40, (255, 251, 197))
    trim(367, 84, 194, 210, 35, (74, 30, 133) if win else (64, 62, 154))
    if win:
        for i in range(12):
            a = i * math.pi / 6 + n * 0.048
            d.polygon(
                [
                    (464, 190),
                    *(
                        (464 + 91 * math.cos(v), 190 + 97 * math.sin(v))
                        for v in (a, a + 0.21)
                    ),
                ],
                fill=(130, 71, 207),
            )
    for dx in [-280, -96, 96, 280]:
        if abs(dx) > 100:
            d.line((464 + dx, 120, 464 + dx, 259), (90, 81, 141), width=3)
    drum = Image.new("RGBA", (748, 248))
    u = reel_progress(n)
    for j in range(math.floor(u) - 2, math.floor(u) + 4):
        offset = j - u
        if abs(offset) > 2.6:
            continue
        key = ICONS[j % len(ICONS)]
        focus = 1 - ease(0.05, 0.70, abs(offset))
        if j == WIN and n >= 267:
            continue
        grow = 0.22 * math.sin((n - 257) * 0.33) * win if j == WIN and n <= 266 else 0
        stamp(
            drum,
            icon(key),
            374 + 184 * offset,
            126,
            133 + focus * 46 + grow * 110,
            5 * math.sin(offset * 0.89),
            (0.6 + 0.4 * focus) * (1 - 0.37 * win * (1 - focus)),
        )
    case.alpha_composite(drum, (90, 62))
    for side in (-1, 1):
        cy = 187 + side * 165
        tri = [(424, cy), (504, cy), (464, cy - 54 * side)]
        d.polygon(tri, NAVY)
        d.polygon(
            [(435, cy - 5 * side), (493, cy - 5 * side), (464, cy - 43 * side)],
            CREAM if win else YELLOW,
        )
    if win:
        for i in range(6):
            a = 1.047 * i + 0.065 * n
            star(d, 464 + 144 * np.cos(a), 190 + 121 * np.sin(a), 20 * win)
    grow = 0.22 * math.exp(-0.4 * age) * math.sin(0.71 * age)
    amount = ease(226, 230, n) * (1 - ease(266, 273, n))
    stamp(
        canvas,
        case,
        cx,
        y,
        (0.93 + grow) * case.width * (0.63 + 0.37 * amount),
        alpha=amount,
    )
    if n >= 267:
        # Fly the result into the real gripping point, then let the 3D fruit take over.
        t = ease(267, REVEAL, n)
        p = np.array([540, y]) * (1 - t) + np.array([367, 542 if wide else 962]) * t
        p[0] += 61 * np.sin(np.pi * t)
        if n < REVEAL:
            stamp(
                canvas,
                icon("banana"),
                *p,
                201 + 35 * np.sin(np.pi * t) - 107 * t,
                -15 * math.sin(t * np.pi),
                1 - ease(276, 279, n),
            )
            pen = ImageDraw.Draw(canvas)
            for i in range(3):
                star(
                    pen,
                    p[0] + (-1) ** i * (42 + i * 21),
                    p[1] - 52 - i * 24,
                    17 * math.sin(np.pi * t),
                )
    return canvas
