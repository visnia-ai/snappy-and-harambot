"""Original race graphics and particle animation for both aspect ratios."""

import math
from functools import lru_cache

import cv2 as cv
import numpy as np
from effects import (
    CYAN,
    GOLD,
    OUT,
    RACE,
    RED,
    WHITE,
    W,
    blend,
    ease,
    rays,
)
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

INK = (10, 18, 37)
BLACK = (6, 12, 22)
MILK = (255, 255, 255)
PALE = (255, 246, 168)
ORANGE = (255, 124, 3)
FONT = "/System/Library/Fonts/Supplemental/Arial Black.ttf"
COND = "/System/Library/Fonts/Supplemental/Impact.ttf"
PROGRESS = gaussian_filter1d(RACE["front"], 3.8, axis=1) / RACE["finish"]


def gradient(top, bottom, t):
    return tuple(
        np.rint(np.array(top) * (1 - t) + np.array(bottom) * t).astype(int).tolist()
    )


def plate(w, h, col=(0, 0, 0, 0)):
    canvas = Image.new("RGBA", (w, h), col)
    return canvas, ImageDraw.Draw(canvas)


def sprite(base, obj, x, y, scale=1, opacity=1, theta=0):
    if scale < 0.03 or opacity < 0.01:
        return
    img = np.asarray(obj)
    if abs(scale - 1) > 0.001:
        img = cv.resize(
            img,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR,
        )
    h, w = img.shape[:2]
    if theta != 0:
        t = cv.getRotationMatrix2D((w * 0.5, h * 0.5), theta, 1)
        extra = int(max(h, w) * 0.13)
        t[:, 2] += extra
        img = cv.warpAffine(
            img, t, (w + 2 * extra, h + 2 * extra), flags=cv.INTER_CUBIC
        )
        h, w = img.shape[:2]
    left, top = round(x - w / 2), round(y - h / 2)
    x0 = max(0, left)
    x1 = min(base.shape[1], left + w)
    y0 = max(0, top)
    y1 = min(base.shape[0], top + h)
    if x0 >= x1 or y0 >= y1:
        return
    sr = img[y0 - top : y1 - top, x0 - left : x1 - left]
    if opacity < 0.999:
        sr = sr.copy()
        sr[:, :, 3] = np.rint(sr[:, :, 3] * opacity).astype(np.uint8)
    blend(base[y0:y1, x0:x1], sr)


@lru_cache(None)
def label(
    text,
    height,
    top=WHITE,
    bottom=GOLD,
    slope=0.19,
    edge=0.069,
    depth=0.083,
    condensed=False,
):
    # Slanted type with a graduated face, coloured bevel, navy extrusion and white keyline.
    size = int(height * 2)
    font = ImageFont.truetype(COND if condensed else FONT, size)
    bounds = font.getbbox(text)
    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    pad = int(h * 0.32)
    im = Image.new("L", (w + pad * 2, h + pad * 2))
    draw = ImageDraw.Draw(im)
    draw.text((pad - bounds[0], pad - bounds[1]), text, font=font, fill=255)
    source = np.asarray(im)
    fluid = cv.warpAffine(
        source,
        np.array([[1.0, -slope, slope * im.height * 0.5], [0.0, 1.0, 0.0]]),
        im.size,
        flags=cv.INTER_CUBIC,
    )

    def expand(v, r):
        if r == 0:
            return v
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
        return cv.dilate(v, k)

    def shift(v, n):
        return np.roll(v, n, axis=0)

    px = max(2, int(h * edge))
    wide = expand(fluid, px)
    thick = wide.copy()
    for i in range(1, int(h * depth) + 1, 3):
        thick = np.maximum(thick, shift(wide, i))
    c = Image.new("RGBA", im.size)

    def paint(m, col):
        c.paste(col, (0, 0, *im.size), Image.fromarray(m))

    if edge > 0:
        paint(shift(expand(thick, 3), max(3, int(h * 0.026))), (*BLACK, 138))
        paint(expand(thick, max(2, int(0.015 * h))), (*MILK, 230))
        paint(thick, (*INK, 255))
        paint(shift(wide, max(1, int(h * depth * 0.50))), (33, 48, 82, 255))
        paint(wide, (*INK, 255))
        paint(fluid, (255, 239, 197, 255))
    grad = np.clip((np.arange(im.height) - pad) / h, 0, 1)
    grad = np.clip((grad - 0.07) / 0.93, 0, 1)
    rgb = np.round(np.array(top) + (np.array(bottom) - top) * grad[:, None]).astype(
        "uint8"
    )
    fg = Image.fromarray(
        np.ascontiguousarray(np.broadcast_to(rgb[:, None, :], (im.height, im.width, 3)))
    )
    interior = (
        fluid if edge == 0 else np.minimum(fluid, shift(fluid, max(1, int(0.033 * h))))
    )
    c.paste(fg, (0, 0), Image.fromarray(interior))
    c = c.crop(c.getbbox())
    return np.array(
        c.resize(
            (round(c.width * height / h), round(c.height * height / h)),
            Image.Resampling.LANCZOS,
        )
    )


@lru_cache(None)
def driver(name):
    is_s = name == "SNAPPY"
    tint = (255, 77, 47) if is_s else (255, 209, 36)
    face = (255, 255, 255) if is_s else INK
    w = 400 if is_s else 430
    im, dr = plate(w + 30, 128)

    def stripe(a, b, c, d, fill):
        dr.polygon([(a + 20, b), (c, b), (c - 20, d), (a, d)], fill)

    stripe(5, 16, w + 25, 115, (*BLACK, 157))
    stripe(3, 5, w + 24, 106, MILK)
    stripe(7, 9, w + 20, 102, INK)
    stripe(14, 15, w + 12, 96, tint)
    stripe(18, 19, w + 7, 27, (*WHITE, 118))
    stripe(12, 89, w - 4, 96, (182, 37, 18) if is_s else (249, 145, 3))
    txt = label(name, 47, face, face, 0.2, 0, 0)
    if txt.shape[1] > w - 66:
        txt = cv.resize(txt, (w - 66, 47), interpolation=cv.INTER_AREA)
    im.alpha_composite(Image.fromarray(txt), (int((w + 27 - txt.shape[1]) / 2), 32))
    return np.array(im)


@lru_cache(None)
def emblem(snappy):
    im, d = plate(170, 134)

    def oval(cx, cy, rx, ry, c, edge=None, l=0):
        d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=c, outline=edge, width=l)

    if snappy:
        for x in (24, 146):
            oval(x, 65, 21, 30, RED, INK, 7)
        d.rounded_rectangle(
            (23, 17, 147, 118), radius=37, fill=(255, 60, 37), outline=INK, width=8
        )
        d.rounded_rectangle((34, 39, 136, 99), radius=26, fill=INK)
        for x in (65, 105):
            oval(x, 65, 11, 14, (84, 249, 255))
    else:
        for x in (26, 144):
            oval(x, 67, 22, 25, GOLD, INK, 7)
        oval(85, 65, 59, 58, GOLD, INK, 7)
        for x in (64, 106):
            oval(x, 68, 22, 27, WHITE, INK, 4)
            oval(x + 2, 71, 10, 14, INK)
            oval(x - 1, 65, 3, 4, WHITE)
        oval(85, 99, 6, 6, INK)
    return np.array(im.resize((74, 58), Image.Resampling.LANCZOS))


@lru_cache(None)
def board():
    im, dr = plate(706, 136)
    dr.rounded_rectangle((5, 7, 700, 132), 34, fill=(10, 20, 39, 185))
    dr.rounded_rectangle(
        (4, 3, 699, 126), 34, fill=(15, 24, 44, 243), outline=(*WHITE, 166), width=3
    )
    for y in [39, 91]:
        dr.rounded_rectangle((42, y - 7, 643, y + 7), 6, (70, 82, 103))
    for k in range(1, 4):
        x = 44 + 149 * k
        dr.line((x, 22, x, 108), fill=(156, 170, 187, 78), width=2)
    for j in range(8):
        for k in range(3):
            x = 641 + k * 11
            y = 21 + j * 11
            dr.rectangle((x, y, x + 10, y + 10), fill=WHITE if (j + k) % 2 else INK)
    return np.array(im)


def leaderboard(base, n, y, progress=PROGRESS, opacity=None):
    # Two positions on the same distance scale. Filter only the icons' one-step sway.
    bg = board().copy()
    for k, (sy, col) in enumerate([(39, RED), (91, GOLD)]):
        x = round(47 + 580 * np.clip(progress[k, n], 0, 1))
        cv.line(bg, (44, sy), (x, sy), (*col, 255), 13, cv.LINE_AA)
        cv.line(
            bg,
            (44, sy - 2),
            (x, sy - 2),
            (*gradient(col, MILK, 0.5), 255),
            3,
            cv.LINE_AA,
        )
    if opacity is None:
        opacity = ease(90, 99, n) * (1 - ease(289, 302, n))
    scale = 0.9
    yy = y - (1 - opacity) * 34
    sprite(base, bg, 540, yy, scale, opacity)
    for k, (sy, col) in enumerate([(39, RED), (91, GOLD)]):
        x = round(47 + 580 * np.clip(progress[k, n], 0, 1))
        sprite(
            base,
            emblem(k == 0),
            540 + (x - 353) * scale,
            yy + (sy - 68) * scale,
            scale,
            opacity,
        )


def dots(base, x, y, phase, win):
    # Small illuminated gate lamps either side of the counting figure.
    im, dr = plate(204, 70)
    dr.rounded_rectangle((1, 1, 202, 67), 32, fill=INK, outline=WHITE, width=3)
    for k in range(3):
        cx = 42 + k * 60
        on = k < phase
        col = (35, 248, 172) if win else (253, 74, 45)
        dr.ellipse((cx - 22, 12, cx + 22, 56), fill=col if on else (50, 65, 89))
        if on:
            dr.ellipse(
                (cx - 15, 17, cx + 15, 49),
                fill=(164, 255, 221) if win else (255, 147, 74),
            )
            dr.ellipse((cx - 11, 19, cx + 6, 25), fill=WHITE)
    sprite(base, im, x, y, 0.81)


def prestart(im, n, cast=None):
    wide = im.shape[0] == W
    if n < 72:
        k = n // 24
        step = n % 24
        y = (170 if k < 2 else 108) if wide else 398
        number = label(
            str(3 - k),
            177 if k < 2 or not wide else 138,
            (255, 250, 156),
            (255, 135, 0),
        )
        scale = (
            0.86
            + 0.23 * math.exp(-step * 0.15) * math.sin(step * 0.56 + 0.6)
            + 0.14 * ease(0, 4, step)
        )
        for sign in (-1, 1):
            dots(im, 540 + sign * 212, y, k + 1, False)
        sprite(im, number, 540, y, scale, theta=3)
        if cast is not None:
            cast(im, n, wide)
            return
        if k == 0:
            row = 912 if wide else 1450
            sprite(im, driver("SNAPPY"), 267, row, 0.90)
            sprite(im, driver("HARAMBOT"), 808, row, 0.90)
            sprite(im, label("VS", 58, WHITE, GOLD), 532, row - 6, 1, theta=5)
        else:
            row = 967 if wide else 1446
            sprite(im, driver("SNAPPY" if k == 1 else "HARAMBOT"), 540, row, 0.99)
    elif n < 93:
        u = n - 72
        vis = 1 - ease(12, 21, u)
        scale = (
            0.74
            + 0.29 * ease(0, 3, u)
            + 0.13 * math.exp(-u * 0.21) * math.sin(u * 0.75)
        )
        row = 179 if wide else 419
        for sign in (-1, 1):
            if u < 13:
                dots(im, 540 + sign * 320, row, 3, True)
        sprite(
            im,
            label("GO!", 152, (220, 255, 230), (35, 235, 153)),
            540,
            row - u * 1.1,
            scale,
            vis,
            3,
        )


def confetti(n, im):
    # Ballistic streamers projected from two launch points. No objects in the robot path.
    rng = np.random.default_rng(7441)
    count = 345
    side = rng.choice([-1, 1], count)
    z = rng.uniform(0.78, 1.42, count)
    t = (n - 348 - rng.uniform(-2, 26, count)) / 30
    vx = -side * rng.uniform(0.13, 0.96, count)
    x = side * 0.58 * z + vx * t
    y = 0.43 * z - rng.uniform(1.05, 2.38, count) * t + 1.12 * t * t
    z = z + t * rng.uniform(-0.14, 0.12, count)
    point = np.stack([x, y], axis=-1) * 1080 / z[:, None] + [540, im.shape[0] / 2]
    k = rng.uniform(0, 6.28, count) + t * rng.uniform(5, 16, count)
    u = np.stack([np.cos(k), np.sin(k)], 1) * (rng.uniform(6, 19, count) / z)[:, None]
    v = np.stack([-u[:, 1], u[:, 0]], 1) * (0.35 * np.cos(1.9 * k))[:, None]
    q = (
        np.stack([point - u - v, point + u - v, point + u + v, point - u + v], 1)
        .round()
        .astype(np.int32)
    )
    palette = [RED, WHITE, GOLD, CYAN, (255, 71, 163), (134, 252, 95)]
    for j in np.flatnonzero(
        (t > 0)
        & (point[:, 1] > -30)
        & (point[:, 1] < im.shape[0] + 30)
        & (
            (point[:, 0] < 165)
            | (point[:, 0] > 915)
            | (np.abs(point[:, 1] - im.shape[0] * 0.5) > 167)
        )
    ):
        cv.fillConvexPoly(im, q[j], palette[j % len(palette)], cv.LINE_AA)


def victory(im, n, wide, french=False, two_shot=False):
    t = n - 348
    confetti(n, im)
    # Reveal the winner after the camera flash, with room for the robot to blink.
    if t < 3:
        return
    p = ease(2, 8, t)
    s = p * (1 + 0.11 * math.exp(-0.13 * max(0, t - 8)) * math.sin(0.52 * (t - 8)))
    y = 185 if wide else 421
    # Keep the trailing monkey's face clear in the square crop.
    x = 686 if two_shot and wide else 540
    if two_shot and wide:
        s *= 0.81
    sprite(im, label("SNAPPY", 106, MILK, (199, 234, 255)), x, y - 49, s, theta=4)
    if t >= 7:
        sprite(
            im,
            label(
                "GAGNE !" if french else "WINS!",
                119 if french else 136,
                (255, 255, 166),
                ORANGE,
            ),
            x,
            y + 80,
            s * ease(6, 11, t),
            theta=4,
        )
    if t > 24 and not two_shot:
        r = ease(24, 30, t)
        sprite(
            im,
            label(
                "À UNE PINCE PRÈS !" if french else "BY A CLAW!",
                51,
                WHITE,
                PALE,
                0.15,
                0.082,
                0.08,
            ),
            540,
            (940 if wide else 1475) + (1 - r) * 23,
            1,
            r,
            -2,
        )


def composite(
    image, n, wide=False, finish_mask=None, french=False, reverse=False, two_shot=False
):
    offset = 420 if wide else 0
    im = image[420:1500].copy() if wide else image.copy()
    if n <= 92:
        prestart(im, n)
    if 90 <= n <= 302:
        leaderboard(im, n, 91 if wide else 253)
    if 327 <= n < 348:
        t = n - 327
        # Freeze on the crossing. Locate the front claw in the saved projection.
        path = OUT / "masks" / f"{n:04d}.png" if finish_mask is None else finish_mask
        mask = cv.imread(str(path), cv.IMREAD_COLOR)[:, :, 2]
        ys, xs = np.where(mask > 128)
        x = int(xs.min() if reverse else xs.max())
        y = round(float(np.median(ys[np.abs(xs - x) <= 4]))) - offset
        if t < 14:
            rad = round(35 + 27 * (1 - ease(0, 6, t)))
            cv.circle(im, (x, y), rad + 2, INK, 8, cv.LINE_AA)
            cv.circle(im, (x, y), rad, GOLD, 5, cv.LINE_AA)
        sprite(
            im,
            label(
                "ARRIVÉE" if french else "FINISH!",
                78 if finish_mask is None else (44 if french else 49),
                PALE,
                ORANGE,
            ),
            300 if finish_mask is None else (179 if reverse else 888),
            im.shape[0] / 2 - 10,
            0.94 + 0.12 * ease(0, 4, t),
            1,
            4,
        )
        gain = 0.69 * math.exp(-t * 0.73)
        im = cv.convertScaleAbs(im, alpha=1 - gain, beta=255 * gain)
    if n >= 348:
        victory(im, n, wide, french, two_shot)
    return im


def speedfx(n, im):
    for trigger in (72, 152, 207):
        age = n - trigger
        if 0 <= age < 20:
            rays(n, im, np.array([540, 960]), np.sin(np.pi * (age + 1) / 21) ** 1.4)
