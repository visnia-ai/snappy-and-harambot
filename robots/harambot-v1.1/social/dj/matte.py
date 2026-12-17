"""Prepare the foreground masks, relighting layers and per-frame Metal uniforms."""

import multiprocessing as mp
from itertools import pairwise, product
from pathlib import Path

import cv2 as cv
import numpy as np
from assets import frame
from geometry import C, R, centers, f, robot

cv.setNumThreads(1)
glass = np.load("glass.npy")

ballpts = np.array(
    [
        [np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)]
        for a in np.linspace(0, np.pi * 2, 24, endpoint=False)
        for b in np.linspace(0, np.pi, 13)
    ]
)
pc = np.array(list(product([-1, 1], repeat=3)))


def p2(i, X):
    v = np.array(X) @ R[i].T + C[i, 3:]
    return v[..., :2] * f / v[..., 2:3] + [216, 384]


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def hull(lay, p, k, val=255):
    cv.fillConvexPoly(
        lay, cv.convexHull(np.rint(p * k * 16).astype("int32")), val, lineType=cv.LINE_AA, shift=4
    )


def blur(a, s):
    return cv.GaussianBlur(a, (0, 0), s) if s > 0.25 else a


def dil(a, n):
    return cv.dilate(a, cv.getStructuringElement(cv.MORPH_ELLIPSE, (n * 2 + 1, n * 2 + 1)))


def ero(a, n):
    return cv.erode(a, cv.getStructuringElement(cv.MORPH_ELLIPSE, (n * 2 + 1, n * 2 + 1)))


def mask(i):
    """Project simple 3D solids, then refine the mask with shot-specific keys and outlines."""
    k = 2
    w, h = 432 * k, 768 * k
    img = frame(i)
    b, g, r = [c.astype("float32") for c in cv.split(img)]
    Y = r * 0.32 + g * 0.58 + b * 0.10
    scr, keys, chest, box, boat, head, strap, core, arm, cord, eyes = [
        np.zeros((h, w), "uint8") for _ in range(11)
    ]

    def solid(m, points, val=255):
        hull(m, p2(i, points), k, val)

    def ball(m, c, dim, val=255):
        solid(m, ballpts * dim + c, val)

    def cap(m, a, b, ra, rb=None, val=255):
        if rb is None:
            rb = ra
        solid(m, np.vstack([ballpts * ra + a, ballpts * rb + b]), val)

    q = glass[i].copy()
    hull(scr, q, k)
    mfront = np.array(
        [[-0.609, -1.25, 0.211], [-0.631, -1.264, 1.781], [0.554, -1.262, 1.845], [0.554, -1.255, 0.17]]
    )
    solid(keys, np.r_[mfront, mfront + [0, 0.052, 0]])
    # steamer trunk
    for x, y, z, dx, dy, dz in [
        (0, -0.585, 1.007, 0.5, 0.534, 1.023),
        (0, -0.13, 1.007, 0.519, 0.102, 1.039),
        (0, -1.129, 1.003, 0.489, 0.073, 1.001),
    ]:
        solid(chest, pc * [dx, dy, dz] + [x, y, z])
    for x in [-0.45, 0.45]:
        for z0 in [0.05, 1.94]:
            solid(chest, pc * [0.066, 0.062, 0.060] + [x, -0.06, z0])
    # stand
    base = np.array([[-1.902, 0, 0.458], [-0.790, 0, 0.274], [-0.640, 0, 1.397], [-1.752, 0, 1.57]])
    solid(box, np.r_[base, base + [0, -0.37, 0]])
    cap(boat, [-1.53, -0.093, 0.16], [-1.03, -0.104, 0.097], [0.095, 0.109, 0.106], [0.100, 0.106, 0.133])
    solid(boat, [[-1.53, -0.13, 0.14], [-1.225, -0.70, 0.127], [-1.06, -0.13, 0.1]])
    # robot
    ball(head, [-1.318, -2.16, 1.109], [0.35, 0.312, 0.35])
    ball(head, [-1.472, -2.19, 0.686], [0.277, 0.322, 0.205])
    ball(head, [-1.152, -2.13, 1.539], [0.264, 0.314, 0.192])
    cap(eyes, robot[5], robot[6], [0.067, 0.135, 0.099])
    arch = [
        [-1.54, -2.4, 0.649],
        [-1.605, -2.74, 0.71],
        [-1.54, -2.925, 0.915],
        [-1.5, -2.974, 1.12],
        [-1.435, -2.926, 1.322],
        [-1.349, -2.78, 1.478],
        [-1.287, -2.56, 1.56],
        [-1.2, -2.29, 1.622],
    ]
    for a0, b0 in pairwise(arch):
        cap(strap, a0, b0, [0.101, 0.073, 0.069])
    # torso + legs
    cap(core, [-1.386, -1.55, 1.1], [-1.36, -1.963, 1.10], [0.159, 0.09, 0.16])
    ball(core, [-1.36, -1.415, 1.094], [0.345, 0.265, 0.288])
    solid(core, pc * [0.098, 0.214, 0.221] + [-1.68, -1.42, 1.08])
    cap(core, [-1.45, -1.25, 1.076], [-1.455, -0.862, 1.09], [0.165, 0.09, 0.258])
    for p in [[-1.48, -0.62, 0.91], [-1.32, -0.62, 1.242]]:
        cap(core, np.array(p) + [-0.105, -0.40, 0], np.array(p) + [0.095, 0.21, 0], [0.116, 0.13, 0.134])
        cap(core, np.array(p) + [-0.15, -0.06, 0], np.array(p) + [0.1, -0.38, 0], 0.115)
        solid(core, pc * [0.163, 0.09, 0.126] + [p[0], -0.447, p[2]])
    cap(arm, [-1.506, -1.392, 0.754], [-1.219, -1.073, 0.559], [0.147, 0.14, 0.133])
    cap(arm, [-1.315, -1.091, 0.555], [-0.685, -1.153, 0.344], [0.104, 0.115, 0.152], [0.108, 0.116, 0.135])
    cap(arm, [-1.36, -1.437, 1.387], robot[16], [0.159, 0.128, 0.15], 0.131)
    cap(arm, robot[16], robot[15], 0.130, 0.137)
    # cable
    cap(cord, [-1.530, -1.975, 0.52], [-1.623, -0.41, 0.63], [0.095, 0.080, 0.12])
    # local silhouette coordinates from moving ear cup
    scale = f / (R[i] @ robot[0] + C[i, 3:])[2] / 128.0
    center2 = p2(i, robot[0])

    def rel(p):
        return center2 + (np.array(p) - [112, 140]) * scale

    def poly(m, p):
        cv.fillPoly(m, [np.int32((rel(p) * k * 16).round())], 255, lineType=cv.LINE_AA, shift=4)

    def ellipse(m, c, dim, angle=0):
        cv.ellipse(
            m,
            np.int32((rel(c) * k * 16).round()),
            np.int32((np.array(dim) * scale * k * 16).round()),
            angle,
            0,
            360,
            255,
            -1,
            cv.LINE_AA,
            shift=4,
        )

    def inter(rows):
        return np.array(
            [
                np.interp(i, *zip(*[(j, v[h]) for j, v in rows.items()]))
                for h in range(len(next(iter(rows.values()))))
            ]
        )

    def u(a):
        return a.astype("float32") / 255

    # Early wall plate. Keep the white parts enclosed by outlines
    yloc = (np.arange(h, dtype="float32")[:, None] / k - center2[1]) / scale + 140
    xloc = (np.arange(w, dtype="float32")[None, :] / k - center2[0]) / scale + 112
    bounds = inter(
        {
            0: [150, 164],
            125: [146, 157],
            182: [137, 151],
            210: [119, 145],
            240: [111, 142],
            262: [107, 143],
            274: [127, 158],
            285: [129, 159],
            309: [135, 161],
        }
    )
    dark = smooth(bounds[1], bounds[0], Y)
    yellow = smooth(39, 92, r - b) * smooth(21, 46, g - b)
    keep = np.maximum(dark, yellow)
    # mask out warm shadow in the wall
    keep *= 1 - smooth(112, 164, Y) * smooth(38, 78, r - b) * (1 - smooth(59, 101, g - b)) * (
        1 - smooth(20, 25, g - r)
    )
    hero = np.maximum.reduce([head, core, arm, eyes, strap, cord])
    hero = u(dil(hero, k * 5))
    # reserve lenses
    lens = np.zeros_like(keys)
    heart = np.zeros_like(keys)
    ex, ey, ew, eh = inter(
        {
            0: [180, 148, 15, 20],
            170: [180, 146, 15, 20],
            216: [179, 147, 14, 20],
            242: [177, 147, 13, 19],
            268: [175, 145, 11, 18],
            280: [174, 144, 11, 18],
            302: [169, 140, 8, 17],
            322: [160, 137, 6, 16],
            340: [155, 135, 5, 14],
        }
    )
    ellipse(lens, [ex, ey], [ew, eh], -6)
    ellipse(lens, [ex + 13, ey - 1], [9, 17], -6)
    hx, hy, hw, hh = inter(
        {
            0: [177, 240, 16, 19],
            105: [179, 239, 16, 19],
            185: [179, 235, 14, 18],
            210: [176, 234, 13, 18],
            242: [171, 231, 10, 17],
            274: [169, 225, 9, 17],
            300: [166, 218, 8, 17],
            322: [158, 214, 5, 16],
            335: [151, 212, 4, 15],
        }
    )
    ellipse(heart, [hx, hy], [hw, hh], -12)
    wh = smooth(161, 208, Y) * smooth(78, 17, abs(b - g)) * smooth(59, 12, abs(r - g))
    keep = np.maximum(keep, wh * u(np.maximum(lens, heart)))
    # fill small holes and the midtones on ear cushions
    keep = np.maximum(keep, smooth(21, 46, r - b) * smooth(165, 120, Y) * u(head) * smooth(150, 129, xloc))
    mat = np.uint8(255 * keep * hero)
    mm = cv.morphologyEx(mat, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k * 2 + 1,) * 2))
    mt = cv.threshold(mm, 83, 255, cv.THRESH_BINARY)[1]
    cn, _ = cv.findContours(mt, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    for ct in cn:
        if cv.contourArea(ct) < (scale * k) ** 2 * 34:
            cv.drawContours(mt, [ct], 0, 255, -1)
    toon = np.maximum(u(mat), u(ero(mt, max(1, k))) * 0.995)
    # neutral walls and track of the shadow
    shadow = smooth(101, 143, Y) * smooth(44, 23, g - b) * smooth(112, 60, r - b)
    shadow = np.maximum(shadow, smooth(144, 178, Y) * (1.0 - yellow))
    shadow *= 1.0 - np.maximum(u(heart), u(lens)) * wh
    shadow *= np.maximum(smooth(115, 152, xloc), smooth(148, 185, Y) * smooth(211, 194, yloc))
    toon *= 1.0 - shadow
    # retain inner rim through reflections
    rim = np.zeros_like(keys)
    ellipse(rim, [117, 144], [20, 35], -5)
    toon = np.maximum(toon, u(rim) * keep)
    # Erase surrounding wall that is visible through the band wire

    # local brightness limits for parts in front of props
    body = np.zeros_like(keys)
    cx, cy, cw, ch = inter(
        {
            0: [159, 238, 34, 25],
            110: [155, 238, 37, 25],
            185: [152, 235, 39, 23],
            215: [148, 232, 39, 24],
            242: [143, 230, 33, 23],
            275: [140, 224, 34, 23],
            300: [136, 219, 34, 24],
            315: [131, 218, 33, 24],
            330: [121, 220, 34, 24],
            355: [120, 219, 32, 25],
            385: [115, 216, 32, 25],
            415: [109, 216, 31, 25],
        }
    )
    ellipse(body, [cx, cy], [cw, ch], 3)
    late = smooth(196, 239, i)
    if i > 191:
        edge = inter(
            {
                190: [229, 212, 207],
                215: [217, 207, 191],
                230: [206, 187, 172],
                242: [193, 174, 162],
                260: [188, 164, 162],
                275: [185, 161, 162],
                290: [179, 158, 153],
                300: [175, 153, 151],
                310: [170, 147, 146],
                322: [164, 140, 140],
                335: [153, 136, 135],
            }
        )
        xlimit = np.interp(
            yloc,
            [100, 156, 175, 187, 197, 225, 254, 265, 280],
            [edge[0] + 2, edge[0] + 2, edge[1], edge[2], edge[2], cx + cw + 1, cx + cw - 6, 156, 166],
        ).astype("f")
        spec = 1 - late * smooth(150, 176, yloc) * smooth(xlimit - 2, xlimit + 1, xloc)
        toon *= np.maximum(spec, smooth(263, 279, yloc))
        toon = np.maximum(toon, late * u(body) * np.maximum(wh, yellow))
    # ensure yellow parts are kept, chest and lower legs are protected, even across a dim floor
    toon = np.maximum(toon, hero * yellow)
    if i < 316:
        toon *= 1.0 - smooth(87, 141, Y) * (1.0 - yellow) * (1 - wh * u(heart)) * (1 - wh * u(lens)) * smooth(
            269, 292, yloc
        ) * smooth(170, 134, xloc)
        # eliminate isolated background near the gripper
        toon *= 1.0 - smooth(105, 162, Y) * (1.0 - yellow) * smooth(212, 249, yloc) * smooth(187, 199, xloc)
        toon *= 1.0 - smooth(187, 202, xloc) * smooth(214, 184, yloc) * smooth(116, 151, yloc) * smooth(
            220, 280, i
        ) * (1.0 - yellow)
    # Late ear cup, rear band and shoulder roto
    if i >= 261:
        lateHead = np.zeros_like(keys)
        lateBand = np.zeros_like(keys)
        ccx, ccy, rx, ry, angle = inter(
            {
                260: [115, 143, 35, 39, -6],
                285: [112, 140, 40, 40, 0],
                305: [112, 140, 41, 40, 0],
                328: [114, 141, 42, 40, -14],
                352: [113, 140, 42, 40, -15],
                381: [112, 140, 42, 39, 0],
                400: [111, 140, 42, 39, 0],
                435: [112, 140, 40, 39, 0],
                482: [112, 140, 40, 39, 0],
            }
        )
        ellipse(lateHead, [ccx, ccy], [rx, ry], angle)
        dx, dy, hwid, hhei = inter(
            {
                260: [152, 140, 32, 36],
                277: [147, 138, 33, 35],
                299: [142, 134, 30, 34],
                315: [134, 133, 30, 33],
                330: [126, 132, 31, 32],
                346: [118, 130, 30, 31],
                375: [110, 124, 31, 30],
                415: [91, 124, 34, 30],
                440: [89, 124, 34, 30],
                482: [88, 124, 34, 30],
            }
        )
        ellipse(lateHead, [dx, dy], [hwid, hhei], 12)
        if i < 339:
            ellipse(lateHead, [ex, ey], [max(2, ew - 1), eh - 2], -5)
        if i > 366:
            ellipse(lateHead, [max(72, dx - 2), 125], [31, 31])
        # center beam and top band
        tx, ty, _tilt = inter(
            {
                304: [119, 32, 13],
                322: [101, 31, 13],
                330: [91, 30, 12],
                346: [85, 28, 12],
                355: [78, 29, 12],
                370: [71, 28, 12],
                388: [69, 26, 12],
                400: [68, 26, 12],
                422: [69, 26, 12],
                482: [69, 26, 12],
            }
        )
        poly(
            lateBand,
            np.array(
                [
                    [0, 0],
                    [7, 1],
                    [13, 7],
                    [21, 30],
                    [26, 35],
                    [27, 43],
                    [20, 47],
                    [25, 73],
                    [-11, 92],
                    [-18, 78],
                    [3, 69],
                    [2, 62],
                    [-8, 60],
                    [-10, 52],
                    [-9, 48],
                    [-14, 13],
                    [-13, 5],
                ]
            )
            + [tx, ty],
        )
        poly(lateBand, np.array([[7, 43], [15, 40], [24, 72], [5, 72]]) + [tx, ty])
        if i >= 381:
            poly(
                lateHead,
                [
                    [68, 102],
                    [56, 113],
                    [51, 121],
                    [50, 157],
                    [54, 167],
                    [62, 168],
                    [68, 164],
                    [80, 154],
                    [73, 118],
                ],
            )
        # cut at wall line
        a = smooth(287, 315, i) * smooth(96, 114, yloc)
        toon = toon * (1 - a * smooth(183, 167, yloc)) + a * u(lateHead) * smooth(183, 167, yloc)
        a = smooth(312, 335, i) * (1 - smooth(95, 114, yloc))
        upper = np.maximum(u(lateBand), u(lateHead))
        toon = toon * (1 - a) + a * upper
        if i < 323:
            limit = inter(
                {260: [197, 198, 193], 279: [185, 185, 183], 301: [176, 177, 170], 322: [166, 164, 158]}
            )
            cut = np.interp(
                yloc, [110, 128, 154, 168, 174], limit.tolist() + [limit[2] - 8, limit[2] - 21]
            ).astype("f")
            toon *= 1.0 - smooth(cut - 1, cut + 1, xloc) * smooth(95, 124, yloc) * smooth(189, 175, yloc)
    if i > 265:
        toon *= 1 - smooth(270, 291, i) * smooth(115, 147, xloc) * smooth(116, 84, yloc) * smooth(115, 166, Y)
    if i > 300:
        trunk = np.zeros_like(keys)
        neckx, necky = inter(
            {
                300: [127, 180],
                330: [122, 182],
                350: [115, 182],
                390: [110, 182],
                430: [108, 182],
                482: [106, 182],
            }
        )
        poly(
            trunk,
            np.array([[-12, -11], [8, -13], [10, 14], [14, 20], [9, 27], [-14, 25], [-14, 17], [-12, 14]])
            + [neckx, necky],
        )
        ellipse(trunk, [cx, cy], [cw, ch], 4)
        if i > 373:
            poly(
                trunk,
                [
                    [62, 154],
                    [76, 162],
                    [87, 185],
                    [99, 189],
                    [110, 201],
                    [105, 224],
                    [85, 209],
                    [68, 190],
                    [53, 174],
                ],
            )
            poly(trunk, [[61, 185], [79, 187], [94, 204], [95, 244], [86, 247], [64, 230], [57, 210]])
        a = smooth(305, 326, i) * smooth(175, 181, yloc) * smooth(237, 219, yloc)
        tr = np.maximum.reduce([u(lateHead), u(trunk), yellow * hero])
        toon = toon * (1 - a) + a * tr
        # orange robot arm against matte grey floor
        a = smooth(306, 326, i) * smooth(219, 232, yloc) * smooth(274, 262, yloc) * smooth(122, 144, xloc)
        toon *= 1 - a * (1 - np.maximum(yellow, smooth(88, 55, Y)))
        if i > 370:
            a = smooth(372, 400, i) * smooth(105, 66, xloc) * smooth(302, 261, yloc) * smooth(162, 213, yloc)
            toon = toon * (1 - a) + a * np.maximum(u(trunk), yellow * hero)
    # cut out final wall spills and restore mid-tone ear pads
    if i < 316:
        a = smooth(55, 107, xloc) * smooth(160, 199, xloc) * smooth(87, 131, yloc) * smooth(260, 196, yloc)
        toon *= 1 - a * smooth(102, 132, Y) * (1.0 - yellow) * (
            1.0 - np.maximum(u(heart), u(lens)) * wh
        ) * smooth(71, 37, r - b)
        a = smooth(113, 153, xloc) * smooth(192, 163, yloc) * smooth(129, 157, yloc)
        toon *= 1.0 - a * smooth(123, 144, Y) * smooth(82, 39, r - b) * (1.0 - u(lens) * wh) * smooth(
            203, 257, i
        )
        a = smooth(100, 148, Y) * smooth(123, 153, xloc) * smooth(55, 31, g - b)
        toon *= 1 - a * smooth(209, 243, yloc) * smooth(279, 257, yloc) * (
            1.0 - np.maximum(u(heart) * wh, yellow)
        )
    if i >= 275:
        a = smooth(300, 326, i) * smooth(180, 155, yloc) * smooth(123, 154, xloc)
        toon *= 1.0 - a * (1.0 - np.maximum(u(lateHead), yellow))
    # protect the eye, earpad and chest
    if i < 335:
        floorWhite = np.zeros_like(core)
        ellipse(floorWhite, [ex, ey], [ew - 0.5, eh - 2], -5)
        if i < 240:
            ellipse(floorWhite, [ex + 13, ey - 1], [5, 14], -7)
        ellipse(floorWhite, [hx, hy], [hw - 1, hh - 2], -13)
        toon = np.maximum(toon, u(floorWhite) * smooth(95, 150, Y) * smooth(114, 39, r - b))
        pad = np.zeros_like(core)
        px, py, pw, ph = inter(
            {
                0: [124, 143, 12, 31],
                110: [124, 142, 13, 31],
                185: [126, 142, 13, 33],
                227: [128, 142, 14, 34],
                256: [129, 142, 15, 34],
                278: [130, 142, 13, 32],
                297: [131, 141, 12, 31],
                322: [135, 142, 11, 30],
            }
        )
        ellipse(pad, [px, py], [pw, ph], 5)
        toon = np.maximum(toon, u(pad))
        # protect furthest lens
        if i < 228:
            ell = np.zeros_like(core)
            ellipse(ell, [ex + 13, ey], [5, 14], -6)
            toon = np.maximum(toon, u(ell) * smooth(100, 185, Y) * smooth(92, 31, r - b))
        # bridged joins for the headband and cable
        fix = np.zeros_like(core)
        m0 = inter({0: [131, 215], 140: [128, 210], 210: [119, 200], 265: [114, 187], 290: [109, 192]})
        cv.line(
            fix,
            tuple(np.int32(rel([m0[0], 110]) * k)),
            tuple(np.int32(rel([m0[0] + 5, 127]) * k)),
            255,
            max(2, k * 2),
            cv.LINE_AA,
        )
        toon = np.maximum(toon, u(fix) * smooth(166, 114, Y))
        # keep the earpiece closed across reflections
        toon = np.maximum(
            toon,
            u(ero(head, k * 6))
            * smooth(115, 135, xloc)
            * smooth(153, 137, xloc)
            * smooth(106, 122, yloc)
            * smooth(176, 156, yloc),
        )
        a = smooth(252, 266, yloc) * smooth(286, 263, yloc) * smooth(171, 201, xloc)
        toon *= 1.0 - a * (1.0 - yellow) * smooth(71, 122, Y)
    if i > 285:
        # fill join in elbow
        a = (
            smooth(285, 314, i)
            * smooth(121, 132, xloc)
            * smooth(167, 152, xloc)
            * smooth(225, 240, yloc)
            * smooth(278, 260, yloc)
        )
        toon = np.maximum(toon, a * u(arm) * smooth(86, 45, Y))
    # Key out neutral, unlit floor at the feet
    gray = np.maximum.reduce([r, b, g]) - np.minimum.reduce([r, b, g])
    if i < 335:
        gate = smooth(264, 291, yloc) * smooth(133, 111, xloc) * smooth(332, 296, i)
        gate = np.maximum(gate, smooth(274, 297, yloc) * smooth(99, 80, xloc) * smooth(338, 288, i))
        gate = np.maximum(gate, smooth(242, 270, yloc) * smooth(111, 93, xloc) * smooth(320, 278, i))
        floorTone = smooth(42, 69, Y) * smooth(55, 23, gray) * (1.0 - yellow)
        tone = np.maximum(floorTone, smooth(117, 160, Y) * smooth(49, 16, gray))
        toon *= 1.0 - gate * tone
        if i > 142:
            # remove shadow between feet where the camera changes sides
            a = smooth(142, 207, i) * smooth(298, 310, yloc) * smooth(132, 156, xloc) * smooth(197, 168, xloc)
            toon *= 1.0 - a * smooth(38, 74, Y) * smooth(60, 15, gray)
        # loose edge below right cheek and around chest light
        spill = np.interp(
            yloc,
            [128, 155, 169, 179, 187, 209, 221, 227, 234, 244, 251, 260],
            [
                ex + ew + 33,
                ex + ew + 22,
                ex + ew + 13,
                ex + ew - 4,
                ex + ew - 19,
                hx + 4,
                hx + hw,
                hx + hw + 1,
                hx + hw,
                hx + hw - 3,
                hx + 1,
                hx - 6,
            ],
        ).astype("f")
        br = (
            smooth(204, 258, i)
            * smooth(183, 206, yloc)
            * smooth(268, 252, yloc)
            * smooth(spill + 0.7, spill + 3.0, xloc)
        )
        toon *= 1 - br * (1.0 - yellow)
        aa = smooth(196, 240, i) * smooth(194, 173, yloc) * smooth(112, 132, yloc)
        lim = inter(
            {196: [219], 219: [203], 242: [191], 266: [185], 285: [180], 300: [174], 310: [170], 322: [162]}
        )[0]
        toon *= 1 - aa * smooth(lim + 1, lim + 4, xloc) * (1.0 - yellow)
        a = smooth(190, 243, i) * smooth(170, 186, xloc) * smooth(255, 268, yloc) * smooth(282, 269, yloc)
        toon *= 1 - a * (1.0 - yellow)
        # black joint of the top arm
        join = np.zeros_like(core)
        jx, jy = inter(
            {
                225: [210, 290],
                245: [210, 290],
                265: [215, 289],
                280: [216, 287],
                300: [216, 272],
                315: [224, 263],
                335: [222, 261],
            }
        )
        ellipse(join, [jx, jy], [9, 9])
        toon = np.maximum(toon, u(join) * smooth(109, 42, Y) * smooth(185, 221, i))
        a = smooth(208, 236, i) * smooth(225, 200, xloc) * smooth(164, 184, xloc) * smooth(266, 292, yloc)
        toon *= 1.0 - a * smooth(32, 85, Y) * (1.0 - yellow)
        # keep chest centered against the hard shadow, add small wiring
        if i < 237:
            targetMask = np.zeros_like(core)
            ellipse(targetMask, [hx, hy], [hw - 0.7, hh - 1.6], -19)
            toon = np.maximum(toon, u(targetMask))
        if i > 245 and i < 309:
            # preserve specular reflection on headband
            band = cv.morphologyEx(
                np.uint8(toon * 255), cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
            )
            toon = np.maximum(
                toon, u(band) * smooth(105, 54, yloc) * smooth(239, 254, i) * smooth(310, 289, i)
            )
    if i >= 298:
        a = smooth(302, 326, i) * smooth(129, 82, xloc) * smooth(242, 258, yloc)
        toon *= 1.0 - a * smooth(31, 56, Y) * smooth(66, 21, gray)
        a = smooth(360, 399, i) * smooth(97, 74, xloc) * smooth(282, 260, yloc) * smooth(216, 238, yloc)
        toon *= 1.0 - a * smooth(40, 61, Y) * smooth(58, 30, gray)
        a = smooth(259, 225, yloc) * smooth(182, 201, yloc) * smooth(116, 84, xloc)
        bodyMask = np.zeros_like(core)
        poly(bodyMask, [[58, 192], [74, 191], [92, 204], [94, 241], [90, 246], [82, 245], [60, 224]])
        toon = np.maximum(toon, u(bodyMask) * a * smooth(399, 414, i))
        # dark elbow linkage
        e = inter(
            {
                298: [161, 260],
                318: [167, 259],
                340: [163, 255],
                355: [163, 254],
                380: [166, 247],
                405: [164, 244],
                455: [163, 244],
            }
        )
        mi = np.zeros_like(keys)
        poly(mi, np.array([[-10, -10], [3, -5], [2, 5], [-11, 10], [-18, 2]]) + e)
        toon = np.maximum(toon, u(mi) * smooth(130, 53, Y) * smooth(298, 321, i))
        # remove highlighted wall marks at band
        a = smooth(292, 317, i) * smooth(357, 331, i) * smooth(111, 81, yloc) * smooth(111, 133, xloc)
        toon *= 1 - a * smooth(99, 160, Y)
    # Last outline pass
    if i < 316:
        # Recover the thin wire and its return through the headband
        wire = np.zeros_like(core)
        poly(wire, [[95, 56], [120, 56], [145, 80], [146, 114], [97, 109]])
        poly(wire, [[160, 51], [235, 70], [238, 143], [184, 123]])
        line = np.float32(blur(Y, 2.1 * k) - Y)
        a = u(wire) * smooth(114, 98, yloc) * smooth(53, 66, yloc)
        toon = np.maximum(toon, a * smooth(10, 38, line) * smooth(205, 141, Y))
        pad = np.zeros_like(core)
        # upper earpad covers the shell, through the change of angle
        ox, oy, ewd = inter(
            {
                0: [136, 130, 9],
                120: [137, 129, 10],
                182: [137, 128, 10],
                214: [138, 128, 11],
                238: [139, 129, 9],
                260: [138, 129, 8],
                280: [136, 129, 7],
                297: [136, 130, 6],
            }
        )
        ellipse(pad, [ox, oy], [ewd, 20], -13)
        poly(
            pad,
            [[110, 118], [127, 108], [135, 108], [143, 111], [158, 112], [165, 133], [144, 149], [120, 158]],
        )
        toon = np.maximum(toon, u(pad) * smooth(209, 171, Y))
        # suppress pale gaps at the back of the headphone shell
        toon *= 1.0 - smooth(173, 190, Y) * smooth(51, 29, gray) * smooth(118, 138, yloc) * smooth(
            104, 87, xloc
        ) * smooth(171, 149, yloc)
        # remove scraps beneath the neck
        toon *= 1.0 - smooth(92, 132, Y) * smooth(47, 22, gray) * smooth(174, 184, yloc) * smooth(
            211, 194, yloc
        ) * smooth(162, 135, xloc)
        # trim to the front of the white lens as it turns
        if i > 230:
            edge = inter(
                {
                    225: [202, 207, 204],
                    239: [193, 195, 193],
                    254: [185, 190, 186],
                    264: [184, 188, 183],
                    280: [179, 181, 178],
                    292: [174, 176, 174],
                    300: [172, 174, 171],
                    307: [168, 170, 168],
                    315: [164, 166, 164],
                }
            )
            right = np.interp(
                yloc,
                [ey - 20, ey - 13, ey, ey + 11, ey + 20],
                [edge[0] - 5, edge[0], edge[1], edge[2], edge[2] - 5],
            ).astype("f")
            area = smooth(232, 254, i) * smooth(ey - 23, ey - 16, yloc) * smooth(ey + 29, ey + 15, yloc)
            toon *= 1.0 - area * smooth(right - 0.3, right + 1.0, xloc) * (1.0 - yellow)
        if i > 174:
            # chest light ends in a smooth white oval
            extent = inter(
                {
                    175: [192, 235, 20],
                    213: [188, 232, 18],
                    220: [186, 231, 18],
                    238: [180, 229, 18],
                    250: [178, 226, 18],
                    265: [176, 224, 17],
                    280: [174, 220, 17],
                    290: [172, 218, 17],
                    300: [169, 216, 17],
                    310: [166, 215, 16],
                    320: [161, 214, 16],
                }
            )
            tip = extent[0] - (np.minimum(1.0, abs(yloc - extent[1]) / extent[2]) ** 2) * 6
            a = (
                smooth(174, 195, i)
                * smooth(extent[1] - 21, extent[1] - 12, yloc)
                * smooth(extent[1] + 24, extent[1] + 13, yloc)
            )
            toon *= 1 - a * smooth(tip, tip + 1.6, xloc) * (1.0 - yellow)
        if i > 227:
            # keep the motor transition where it crosses the table
            jx, jy = inter(
                {
                    226: [130, 271],
                    250: [135, 265],
                    265: [144, 268],
                    280: [149, 261],
                    290: [155, 260],
                    300: [159, 256],
                    310: [164, 254],
                    320: [163, 251],
                }
            )
            jm = np.zeros_like(core)
            poly(jm, np.array([[-15, -9], [-5, -13], [9, -4], [11, 4], [4, 15], [-9, 9]]) + [jx, jy])
            toon = np.maximum(toon, u(jm) * smooth(99, 76, Y))
            area = (
                smooth(244, 270, i)
                * smooth(jy - 13, jy - 4, yloc)
                * smooth(jy + 10, jy, yloc)
                * smooth(jx + 4, jx + 10, xloc)
            )
            toon *= 1 - area * (1.0 - yellow) * smooth(51, 109, Y)
            # Cut the grey gap under the palm
            px, py0 = inter(
                {
                    225: [180, 309],
                    240: [196, 311],
                    252: [196, 305],
                    265: [199, 301],
                    280: [216, 295],
                    290: [223, 288],
                    300: [224, 280],
                    315: [226, 274],
                }
            )
            limit = py0 - 0.165 * (px - xloc)
            toon *= 1.0 - smooth(226, 249, i) * smooth(170, 186, xloc) * smooth(limit, limit + 4, yloc) * (
                1.0 - yellow
            )
    if i >= 307:
        # connect the near audio cable with the shoulder
        vx, vy, xx, yy = inter(
            {
                303: [133, 174, 135, 210],
                320: [128, 176, 133, 209],
                330: [126, 176, 129, 214],
                345: [127, 177, 128, 214],
                360: [128, 177, 129, 212],
                382: [130, 176, 135, 213],
                400: [130, 176, 134, 211],
                420: [129, 177, 134, 211],
                457: [129, 177, 133, 210],
                482: [128, 177, 133, 211],
            }
        )
        strip = np.zeros_like(core)
        poly(strip, [[vx - 3, vy - 5], [vx + 4, vy - 4], [xx + 2.7, yy], [xx - 3, yy]])
        area = smooth(308, 329, i) * u(strip)
        toon = np.maximum(toon, area * np.maximum(smooth(97, 48, Y), smooth(7, 28, blur(Y, 3 * k) - Y)))
        # cut the small wall spill to the right of the far band and bridge the hinge
        if i > 366:
            st = np.zeros_like(core)
            poly(st, [[84, 63], [94, 64], [108, 103], [90, 115], [81, 80]])
            poly(
                st,
                [
                    [54, 119],
                    [62, 109],
                    [72, 101],
                    [86, 96],
                    [95, 95],
                    [117, 94],
                    [130, 99],
                    [132, 115],
                    [80, 143],
                    [67, 148],
                    [58, 138],
                ],
            )
            poly(st, [[54, 139], [59, 161], [68, 166], [75, 165], [67, 148]])
            toon = np.maximum(toon, u(st) * smooth(183, 125, Y) * smooth(366, 389, i))
            a = smooth(372, 402, i) * smooth(49, 62, xloc) * smooth(116, 89, yloc) * smooth(52, 68, yloc)
            toon *= 1.0 - a * smooth(147, 196, Y) * smooth(37, 18, gray)
            # restore the short part of the overhead wire
            top = np.zeros_like(core)
            poly(top, [[81, 63], [115, 74], [138, 97], [137, 110], [105, 93], [84, 84]])
            wline = np.float32(Y - blur(Y, 1.8 * k))
            toon = np.maximum(
                toon, u(top) * smooth(379, 405, i) * smooth(15, 35, wline) * smooth(53, 27, gray)
            )
            # plug and lower arm
            lower = np.zeros_like(core)
            poly(lower, [[81, 237], [102, 238], [109, 265], [95, 254], [92, 249], [81, 248]])
            poly(lower, [[57, 159], [65, 153], [73, 173], [69, 183], [57, 174]])
            toon = np.maximum(toon, u(lower) * smooth(93, 39, Y) * smooth(373, 401, i))
            # fill the interior of the yellow link
            poly(lower, [[76, 172], [84, 177], [91, 192], [83, 194], [73, 178]])
            toon = np.maximum(toon, u(lower) * smooth(374, 396, i) * smooth(118, 73, Y))
    # avoid lifting dark textured floor fragments under boat
    # refine the laptop edges against bright walls
    if i > 252:
        xx = np.arange(w, dtype="f")[None, :] / k
        yy = np.arange(h, dtype="f")[:, None] / k
        a = (
            smooth(249, 272, i)
            * smooth(q[2, 0] - 25, q[2, 0] - 8, xx)
            * smooth(q[2, 1] - 17, q[2, 1] - 5, yy)
        )
        keys = np.uint8(keys * (1.0 - a * smooth(63, 132, Y)))
        # remove the light at angular bezel corners
        for x0, y0 in q[:2]:
            if -5 < x0 < 437:
                ry, rx = np.ogrid[:h, :w]
                dist = (rx / k - x0) ** 2 + (ry / k - y0) ** 2
                scr = np.uint8(scr * (1.0 - smooth(2.9, 0.45, np.float32(np.sqrt(dist)))))
    # precision turn on the fast orbit
    if i > 270:
        ry = (yloc - 140) / 0.46 - 110
        rx = (xloc - 112) / 0.46 + 80
        area = (
            smooth(242, 270, i)
            * smooth(65, 84, ry)
            * smooth(238, 201, ry)
            * smooth(66, 98, rx)
            * smooth(356, 331, rx)
        )
        gold = smooth(64, 106, r - b) * smooth(19, 54, g - b)
        toon = np.maximum(toon, area * gold)
        # link and servo
        jc = inter(
            {
                270: [176, 158],
                280: [177, 164],
                290: [184, 160],
                300: [187, 150],
                310: [194, 148],
                320: [203, 140],
                330: [204, 138],
                350: [205, 126],
                385: [202, 126],
                417: [199, 126],
                481: [200, 126],
            }
        )
        jnt = np.zeros_like(core)
        poly(
            jnt,
            (np.array([[-19, -12], [-4, -27], [16, -6], [13, 13], [-11, 13], [-24, 4]]) + jc - [80, -110])
            * 0.46
            + [112, 140],
        )
        toon = np.maximum(toon, u(jnt) * smooth(105, 60, Y))
    if 279 < i < 356:
        # outside edge of eye
        left, r0, cyy0 = inter(
            {
                280: [306, 337, 102],
                295: [245, 276, 91],
                305: [241, 267, 86],
                310: [236, 260, 83],
                315: [231, 252, 81],
                318: [226, 248, 81],
                322: [222, 241, 78],
                325: [216, 236, 78],
                328: [213, 230, 78],
                330: [211, 228, 77],
                332: [208, 225, 77],
                334: [207, 224, 77],
                336: [204, 222, 77],
                340: [202, 220, 77],
                344: [200, 218, 77],
                348: [199, 216, 77],
                355: [199, 215, 77],
            }
        )
        rx = (xloc - 112) / 0.34 + 90
        ry = (yloc - 140) / 0.34 + 88
        lim = r0 - ((ry - cyy0) / 44) ** 2 * 7 + 0.077 * (ry - cyy0)
        a = smooth(284, 296, i) * smooth(355, 340, i) * smooth(6, 42, ry) * smooth(155, 113, ry)
        v = smooth(46, 34, abs(ry - cyy0)) * smooth(left - 5, left + 1, rx)
        toon = np.maximum(toon, v * smooth(lim + 1.5, lim - 2.0, rx) * smooth(284, 295, i))
        toon *= 1.0 - a * smooth(lim - 1.0, lim + 3, rx)
    if 292 < i < 376:
        # mechanical band with reflected highlights
        rx = (xloc - 112) / 0.34 + 147
        ry = (yloc - 140) / 0.34 + 345
        limit = inter(
            {
                292: [206, 227, 261, 288],
                299: [180, 215, 238, 259],
                309: [160, 184, 207, 234],
                313: [142, 173, 196, 220],
                318: [129, 153, 178, 204],
                322: [109, 139, 160, 184],
                328: [104, 122, 142, 160],
                332: [97, 110, 130, 148],
                340: [78, 99, 112, 130],
                355: [64, 76, 94, 105],
                370: [60, 69, 76, 97],
            }
        )
        bandEdge = np.interp(ry, [30, 75, 132, 195], limit).astype("f")
        a = smooth(294, 308, i) * smooth(372, 351, i) * smooth(22, 51, ry) * smooth(230, 197, ry)
        cut = smooth(99, 145, Y) * smooth(bandEdge - 24, bandEdge - 3, rx)
        toon *= 1.0 - a * cut
        a = smooth(307, 322, i) * smooth(372, 351, i) * smooth(99, 141, ry) * smooth(251, 218, ry)
        wire = smooth(5, 37, blur(Y, 1.3 * k) - Y)
        toon = np.maximum(toon, wire * a * smooth(110, 145, rx) * smooth(226, 192, rx))
    if i >= 356:
        a = smooth(356, 396, i) * smooth(58, 78, yloc) * smooth(105, 94, yloc) * smooth(88, 104, xloc)
        toon *= 1 - a * smooth(76, 127, Y) * smooth(64, 37, r - b)
    if i < 360:
        # trim loose fragments of the white chest light
        pt = inter(
            {
                0: [333, 103, 23, 34],
                182: [249, 95, 21, 34],
                220: [209, 90, 20, 33],
                250: [203, 79, 16, 30],
                265: [202, 76, 17, 32],
                280: [202, 69, 12, 30],
                290: [198, 65, 11, 30],
                300: [194, 62, 11, 30],
                310: [188, 58, 8, 28],
                320: [180, 56, 7, 26],
                330: [163, 58, 6, 26],
                350: [157, 56, 4, 26],
            }
        )
        rx = (xloc - 112) / 0.46 + 80
        ry = (yloc - 140) / 0.46 - 110
        lim = pt[0] + pt[2] - pt[2] * 0.59 * ((ry - pt[1]) / pt[3]) ** 2 + 0.21 * (ry - pt[1])
        a = smooth(217, 243, i) * smooth(334, 321, i) * smooth(46, 23, abs(ry - pt[1]))
        toon *= 1.0 - a * smooth(lim, lim + 4.0, rx) * (1.0 - yellow)
    # neutralize stray slivers between panels and reflections
    toon = np.float32(np.clip(toon, 0, 1))
    # fill tiny residual holes in core
    toon = np.maximum(toon, hero * yellow)
    drawn = np.uint8(np.clip(toon * 255, 0, 255))
    matte = cv.morphologyEx(
        drawn, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * k + 1,) * 2)
    )
    toon = np.maximum(toon, u(ero(matte, 1)))
    corner = np.interp(i, [0, 100, 170, 215, 258, 290, 320, 350, 380], [0, 0, 1, 1, 1, 0.7, 0.3, 0, 0])
    bx, by = p2(i, [-1.91, -0.373, 0.443])
    less = smooth(
        5, -2, (np.arange(h)[:, None] / k) - (by - ((np.arange(w)[None, :] / k) - bx) * 0.47)
    ) * smooth(98, 36, xloc)
    box = np.uint8(box * (1.0 - less * corner))
    rest = np.maximum.reduce([u(chest), u(box), u(keys), u(scr)])
    mat = np.maximum(toon, rest)
    boatLine = np.zeros_like(boat)
    cap(boatLine, [-1.499, -0.107, 0.11], [-1.047, -0.103, 0.087], [0.061, 0.12, 0.08], [0.06, 0.107, 0.116])
    boatMix = smooth(292, 357, i)
    boatLight = np.maximum(smooth(64, 127, Y), smooth(0, 32, b - r))
    boatLight = boatLight * (1.0 - boatMix) + boatMix * np.maximum(smooth(19, 63, b - r), smooth(108, 158, Y))
    mat = np.maximum(mat, u(boatLine) * boatLight)
    mat = np.maximum(
        mat, u(boat) * np.maximum(smooth(108, 163, Y) * smooth(31, 60, b - r), smooth(21, 62, b - r))
    )
    # Slight edge antialias and separate lighting passes
    mat = blur(np.float32(mat), 0.85)
    detail = np.maximum(u(keys) * 0.65, u(scr))
    hero = np.maximum(toon * 0.999, yellow * hero)
    hero *= 1.0 - u(scr)
    return np.uint8(
        np.stack(
            [mat, blur(np.float32(hero), 1.2), blur(np.float32(detail), 1.3), blur(np.float32(mat), 6.0)],
            axis=-1,
        ).clip(0, 1)
        * 255
    )


def write(i):
    # Generate packed matte, head vs props, glass + deck, ridge distance for light wrap
    out = mask(i)
    out.tofile(f"m/{i:03d}")
    return i


def export():
    # One row of 36 float32 values per frame. See show.mm and light.metal for the layout.
    pars = []
    for i in range(483):
        q = glass[i].copy()
        q[3, 1] -= 1.5
        P = cv.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
        sc = (f / (R[i] @ robot[0] + C[i, 3:])[2]) / 128.0
        pars.append(
            np.r_[
                centers[i],
                R[i].ravel(),
                P.ravel(),
                p2(i, robot[0]),
                sc,
                glass[i].ravel(),
                p2(i, [-1.385, -1.47, 1.0]),
                f,
                0,
            ]
        )
    np.float32(pars).tofile("camera.bin")


if __name__ == "__main__":
    Path("m").mkdir(exist_ok=True)
    export()
    with mp.get_context("spawn").Pool(6) as pool:
        for i in pool.imap(write, range(483), chunksize=2):
            if i % 80 == 0:
                print(f"Matte {i + 1}/483", flush=True)
