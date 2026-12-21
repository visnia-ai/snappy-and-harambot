"""Tracked effects for the whole banana cut. The clean plate already includes the fruit."""

import itertools
from functools import lru_cache

import cv2 as cv
import numpy as np
from effects import GOLD, WHITE, blend, ease, ground, project, rays
from effects import OUT as BASE
from graphics import (
    INK,
    MILK,
    ORANGE,
    PALE,
    composite,
    label,
    leaderboard,
    plate,
    sprite,
)
from scipy.ndimage import gaussian_filter1d

OUT = BASE / "banana"
RACE = dict(np.load(OUT / "race.npz"))
FRUIT = np.load(OUT / "banana.npz")["xyz"]
PROGRESS = gaussian_filter1d(RACE["front"], 3.8, axis=1) / RACE["finish"]
FIRST = int(RACE["cuts"][8])
BACK = int(RACE["cuts"][-3])
OFFSET = BACK - 283


def point(n, xyz):
    return np.asarray(project(n, xyz, RACE["camera"][n]))


@lru_cache(None)
def diamond(colour):
    im, d = plate(152, 176)
    points = np.array(
        [
            [0, -82],
            [14, -19],
            [69, 0],
            [14, 16],
            [0, 82],
            [-15, 16],
            [-69, 0],
            [-15, -19],
        ]
    )
    for r, c in [(1, INK), (0.88, colour), (0.54, MILK)]:
        d.polygon([tuple(p) for p in (points * r + [76, 88]).astype(int)], c)
    return np.array(im)


@lru_cache(None)
def heart():
    im, d = plate(214, 210)
    t = np.linspace(0, 2 * np.pi, 160)
    x = 16 * np.sin(t) ** 3
    y = -13 * np.cos(t) + 5 * np.cos(2 * t) + 2 * np.cos(3 * t) + np.cos(4 * t)
    points = np.c_[x, y]
    for size, delta, col in [
        (6.33, 4, MILK),
        (6.0, 4, INK),
        (5.4, 5, (189, 20, 75)),
        (5.2, -4, (255, 53, 105)),
    ]:
        d.polygon(
            [tuple(p) for p in (points * size + [107, 87 + delta]).astype(int)], col
        )
    d.arc((42, 33, 102, 93), 195, 266, MILK, 11)
    return np.array(im)


def pop(n, im):
    # A glint at the tips just before the fruit pops into view.
    center = point(n, FRUIT[n])
    flash = max(0, 1 - abs(n - 235.6) / 2.7)
    if flash:
        sprite(
            im,
            diamond((255, 238, 63)),
            *center,
            0.2 + 1.5 * flash,
            flash,
            25 - 3 * (n - 235),
        )
    for j in range(9):
        a = j * 2 * np.pi / 9 - 0.36
        age = n - 234 - j % 4 * 1.9
        if age < 0 or age >= 14:
            continue
        pos = center + np.array([np.cos(a) * 241, np.sin(a) * 163]) * (
            0.25 + 0.94 * ease(0, 7, age)
        )
        if pos[0] < 512:
            continue
        strength = np.sin(np.pi * age / 14) ** 0.75
        sprite(
            im,
            diamond(GOLD),
            *pos,
            (0.3 + 0.24 * (j % 3 == 0)) * strength,
            strength,
            11 * np.sin(age * 0.5),
        )


def arc(n, im, mask, camera=None):
    # Draw a short, tapered wake in world space so it follows the actual flight.
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    age = n - 266
    for j in range(3):
        q = np.linspace(max(266, n - 6 - j), n, 22)
        pts = np.stack(
            [np.interp(q, RACE["frame"], FRUIT[:, k]) for k in range(3)], axis=1
        )
        pts[:, 2] += (j - 1) * 0.025
        pts = np.rint(
            project(n, pts, camera if camera is not None else RACE["camera"][n])
        ).astype(int)
        for k, (u, v) in enumerate(itertools.pairwise(pts)):
            ratio = (k + 1) / len(pts)
            alpha = int(213 * ratio * ease(0, 5, age) * (1 - ease(16, 21, age)))
            col = WHITE if j == 1 else GOLD
            cv.line(
                rgba,
                u,
                v,
                (*col, alpha),
                max(1, int((9 if j == 1 else 5) * ratio)),
                cv.LINE_AA,
            )
    rgba[:, :, 3] = cv.subtract(rgba[:, :, 3], mask)
    blend(im, rgba)


def love(n, im, reverse=False):
    # A small cluster floats upward beside the head, clear of the eyes in both crops.
    for beat, x, y, w, drift, angle in [
        (305, 456, 771, 0.59, -79, 16),
        (309, 331, 812, 0.34, -87, -11),
        (314, 491, 591, 0.39, -46, 10),
    ]:
        t = n - beat
        if t < 0:
            continue
        if reverse:
            x, drift, angle = 1200 - x, -drift, -angle
        r = ease(0, 4, t) * (1 + 0.12 * np.sin(0.9 * (t - 4)))
        sprite(
            im,
            heart(),
            x + drift * ease(0, 18, t),
            y - t * 9.2,
            w * r,
            1 - ease(322, 327, n),
            angle,
        )
    for i, angle in enumerate([8, -10]):
        k = n - 305 - 6 * i
        if 0 < k < 14:
            sprite(
                im,
                diamond(GOLD),
                ([610, 812] if reverse else [270, 440])[i],
                1109 + i * 27,
                0.37 * np.sin(k * np.pi / 14),
                1,
                angle,
            )


def realisation(n, im):
    t = n - 359
    visible = 1 - ease(373, 379, n)
    # A little heart pops out of existence, followed by a snap zoom and the alert.
    if t < 6:
        sprite(im, heart(), 302, 760 - 21 * t, 0.49 * (1 - ease(0, 5, t)), 1, 21)
    if t >= 2:
        size = ease(2, 5, t) * (
            1 + 0.12 * np.sin((t - 4) * 0.9) * np.exp(-0.13 * max(0, t - 5))
        )
        sprite(
            im,
            label("!", 162, PALE, ORANGE, 0.085, 0.063, 0.078),
            525,
            594,
            size,
            visible,
            6,
        )
        for j in [-1, 1]:
            sprite(im, diamond(GOLD), 525 + j * 101, 603, 0.35 * size, visible, -20 * j)


def overlay(n, im, mask, camera=None, boosts=True):
    # The start and finish use the original edit's clock. This insert gets its own cameras.
    if n < FIRST or n >= BACK:
        raise ValueError("outside the trick sequence")
    clock = 312 if 286 <= n < 327 else min(281, n + 6)
    layer = ground(
        clock,
        mask,
        camera=camera if camera is not None else RACE["camera"][n],
        boosts=boosts,
    )
    blend(im, layer)
    if 233 <= n < (249 if camera is not None else 258):
        pop(n, im)
    if 266 <= n < 286:
        arc(n, im, mask, camera)
    if 304 <= n < 327:
        love(n, im, reverse=camera is not None)
    if 354 <= n < 380:
        realisation(n, im)
    if 380 <= n <= 397:
        rays(n, im, np.array([540, 960]), 0.66 * np.sin(np.pi * (n - 380) / 18) ** 1.4)
    return im


def hud(im, n, wide):
    if n < FIRST:
        return composite(im, n, wide)
    if n >= BACK:
        return composite(
            im, n - OFFSET, wide, finish_mask=OUT / "masks" / f"{n:04d}.png"
        )
    result = im[420:1500].copy() if wide else im.copy()
    # Hide the race clock for the distraction so the joke reads without captions.
    opacity = (
        1 - ease(224, 231, n)
        if n < 327
        else ease(326, 332, n) * (1 - ease(350, 354, n))
        if n < 380
        else ease(380, 389, n)
    )
    if opacity > 0.01:
        leaderboard(result, n, 91 if wide else 253, PROGRESS, opacity)
    return result
