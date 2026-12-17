"""Build the Logic Pro screen texture, moving playhead and stereo meters."""

import os
from functools import lru_cache

import cv2 as cv
import numpy as np
from assets import FONT, logic_controls
from PIL import Image, ImageDraw, ImageFont

os.makedirs("ui", exist_ok=True)
cv.setNumThreads(1)
W, H = 1440, 900
top, mixer, icons = logic_controls()
levels = np.load("levels.npy")
pcm = np.load("audioslice.npy")
rng = np.random.default_rng(16)


@lru_cache(None)
def font(sz, b=False):
    return ImageFont.truetype(str(FONT), sz, index=0)


def lab(x, y, t, z=14, c="#eeeeee", a="lm", bold=False):
    draw.text(
        (int(x), int(y)),
        t,
        fill=c,
        font=font(z, bold),
        anchor=a,
        stroke_width=round(z * 0.033) if bold else 0,
    )


def box(x, y, w, h, c, r=0):
    draw.rounded_rectangle((int(x), int(y), int(x + w - 1), int(y + h - 1)), r, fill=c)


def paste(im, rect, x, y, w=None, h=None):
    p = im.crop(rect)
    if w:
        p = p.resize((w, h), Image.Resampling.LANCZOS)
    canvas.paste(p, (x, y))


names = [
    "Kick",
    "House Kit",
    "Claps",
    "Hi-Hats",
    "Moog Bass",
    "Disco Keys",
    "Lead Stack",
    "Pluck",
    "Sweep FX",
    "Echo",
    "Room",
    "Stereo Out",
]
colors = [
    "#228ffe",
    "#38b2ff",
    "#01c7e9",
    "#22d795",
    "#50df67",
    "#15d09a",
    "#c579fc",
    "#fb5893",
    "#ff9842",
    "#b597fb",
    "#839ffa",
    "#95989c",
]


def build():
    global canvas, draw
    canvas = Image.new("RGB", (W, H), "#242425")
    draw = ImageDraw.Draw(canvas)
    box(0, 0, W, 29, "#17171a")
    lab(10, 14, "", 21)
    lab(43, 14, "Logic Pro", 19, bold=True)
    lab(158, 14, "File     Edit     Track     Navigate     Record     Mix     View     Window     Help", 14)
    box(674, -10, 92, 36, "#050506", 9)
    lab(1417, 14, "Wed  10:42 PM", 15, a="rm")
    lab(1200, 14, "100%", 14, a="rm")
    draw.ellipse((1248, 7, 1259, 18), outline="#fff", width=2)
    draw.line((1257, 16, 1263, 22), fill="#fff", width=2)
    draw.rounded_rectangle((1207, 8, 1229, 19), 3, fill="#ededee")
    box(0, 29, W, 63, "#a8a8a8")
    for j, c in enumerate(["#ff5c58", "#ffbf30", "#29c840"]):
        box(13 + j * 18, 53, 13, 13, c, 7)
    paste(top, (10, 0, 276, 54), 75, 32, 263, 54)
    paste(top, (911, 0, 1621, 57), 358, 32, 710, 57)
    paste(top, (1926, 0, 2094, 58), 1094, 30)
    paste(top, (2408, 0, 2558, 59), 1280, 29)
    box(473, 41, 35, 31, "#23b449", 5)
    draw.polygon([(485, 46), (485, 67), (501, 56)], fill="white")
    box(601, 32, 248, 47, "#21242a", 4)
    lab(748, 45, "120", 19, a="mm")
    lab(748, 67, "TEMPO", 9, "#a1aabc", "mm")
    lab(811, 46, "4/4", 17, a="mm")
    lab(811, 67, "Fm", 14, a="mm")
    for x in [706, 785]:
        box(x, 34, 1, 44, "#44444a")
    for x, t in [(628, "BAR"), (682, "BEAT")]:
        lab(x, 69, t, 9, "#a0afc4", "mm")
    box(0, 92, W, 37, "#454545")
    paste(top, (230, 60, 702, 96), 0, 92)
    paste(top, (1350, 60, 1442, 96), 656, 92)
    paste(top, (1930, 60, 2556, 96), 865, 92, 575, 34)
    x = 268
    tw = 1172
    box(0, 129, x, 30, "#4e4e4f")
    paste(top, (235, 98, 592, 131), 1, 129, 267, 27)
    box(x, 129, tw, 32, "#393939")
    for j in range(65):
        xx = x + j * tw / 64
        box(xx, 129 if j % 4 == 0 else 149, 1, 380, "#17191b" if j % 4 == 0 else "#373738")
        if j % 4 == 0 and j < 64:
            lab(
                xx + 4,
                143,
                str(3 + j // 32)
                + ("   " + str((j // 8) % 4 + 1) if j % 8 == 0 else "   " + str((j // 8) % 4 + 1) + "  3"),
                11,
                "#ddd",
            )
    # arrangement with stems
    tracks = [0, 1, 2, 4, 5, 6, 8]
    for ix, j in enumerate(tracks):
        y = 160 + ix * 51
        box(0, y, x - 1, 50, "#505050" if ix != 4 else "#747474")
        lab(14, y + 25, str(ix + 1), 13, "#fff", "mm")
        a = [6, 6, 7, 3, 8, 9, 10][ix] * 88
        paste(icons, (269, a + 8, 363, a + 81), 29, y + 6, 53, 40)
        lab(90, y + 14, names[j], 15, bold=False)
        paste(icons, (370, 48, 420, 67), 90, y + 27, 43, 17)
        paste(icons, (557, 43, 585, 71), 234, y + 16, 27, 27)
        box(137, y + 30, 91, 11, "#232323", 6)
        box(205, y + 28, 14, 15, "#bbb", 7)
        box(x, y + 50, tw, 1, "#131315")
        regions = [
            [(0, 4), (4, 7), (9, 12), (12, 16)],
            [(0, 2), (2, 6), (6, 8), (8, 12), (12, 16)],
            [(2, 4), (4, 8), (9, 13), (13, 15)],
            [(0, 3.8), (4, 7), (9, 12), (12, 15.8)],
            [(0, 4), (4, 8), (8, 10), (10, 13), (13, 16)],
            [(1, 4), (5, 7.7), (9, 12), (12, 16)],
            [(0, 2), (5, 9), (9, 12), (13, 16)],
        ][ix]
        for start, end in regions:
            xx = round(x + start * tw / 16)
            ww = round((end - start) * tw / 16) - 2
            rgb = np.array(list(bytes.fromhex(colors[j][1:])))
            m = j in [4, 5, 6]
            box(xx + 1, y + 1, ww, 48, tuple((rgb * (0.91 if m else 0.70)).astype(int)), 5)
            box(xx + 2, y + 2, ww - 2, 14, tuple((rgb * 0.66).astype(int)), 3)
            lab(xx + 7, y + 9, names[j] + "  " + str(int(start) + 1).zfill(2), 11, "white")
            if not m:
                low = int(len(pcm[j]) * start / 16)
                a = pcm[j, low : low + (ww - 6) * 20].reshape(ww - 6, -1)
                a = abs(a).max(1)
                a = np.clip((a / (a.max() + 0.001)) ** 0.61 * 14, 0.1, 14)
                for k, t in enumerate(a):
                    draw.line(
                        (xx + 4 + k, y + 32 - t, xx + 4 + k, y + 32 + t),
                        fill=tuple(np.clip(rgb * 0.58 + 131, 0, 255).astype(int)),
                    )
            else:
                for u in range(0, ww - 8, 12):
                    for b in range(3 if j == 5 else 1):
                        if rng.random() > 0.72:
                            continue
                        v = y + 17 + int(rng.integers(0, 8)) * 3
                        box(
                            xx + u + 4,
                            v,
                            min(ww - u - 5, int(rng.integers(6, 24))),
                            3,
                            "#06482f" if j != 6 else "#532075",
                        )
    box(0, 517, W, 33, "#414142")
    paste(top, (275, 60, 512, 96), 12, 517, 230, 31)
    lab(250, 534, "Options     View", 13)
    box(606, 521, 228, 24, "#616162", 6)
    box(669, 521, 86, 24, "#2388db", 5)
    lab(631, 533, "Single", 13, a="mm")
    lab(711, 533, "Tracks", 13, a="mm")
    lab(792, 533, "All", 13, a="mm")
    lab(1425, 534, "Audio     Inst     Aux     Bus     Input     Output      MIDI", 13, a="rm")
    for j in range(12):
        x = 120 * j
        box(x, 551, 119, 349, "#515153" if j < 11 else "#626265")
        for k, t in enumerate(
            [
                ["Channel EQ", "Compressor"],
                ["Phat FX", "Channel EQ"],
                ["Alchemy", "Stereo Delay"],
                ["Bus  1", "ChromaVerb"],
            ][[0, 0, 1, 0, 1, 2, 2, 2, 1, 3, 3, 0][j]]
        ):
            if j == 11:
                t = ["Adaptive Lim", "Multimeter"][k]
            box(x + 9, 556 + k * 17, 101, 16, "#226eb0", 4)
            lab(x + 60, 564 + k * 17, t, 12, "#fcfcfc", "mm")
        box(x + 9, 594, 58, 14, "#267d34", 3)
        lab(x + 38, 601, "Read", 11, "#fff", "mm")
        box(x + 10, 612, 55, 17, "#262629")
        lab(x + 38, 620, f"{[-2, -1, -5, -9, -3, -5, -7, -13, -5, -11, -13, 0][j]:.1f}", 12, "#fff", "mm")
        paste(mixer, (37, 394, 77, 434), x + 75, 591, 37, 37)
        paste(mixer, (22, 475, 53, 614), x + 11, 638, 40, 198)
        crop = canvas.crop((x + 11, 638, x + 51, 836))
        n = [-13, -15, 6, 20, -7, 8, 15, 37, 8, 30, 39, -18][j]

        canvas.paste(crop.crop((0, 0, 40, 40)).resize((40, 41 + n)), (x + 11, 638))
        canvas.paste(crop.crop((0, 102, 40, 198)).resize((40, 96 - n)), (x + 11, 740 + n))
        canvas.paste(crop.crop((0, 40, 40, 102)), (x + 11, 678 + n))
        paste(mixer, (55, 475, 65, 614), x + 55, 636, 13, 200)
        box(x + 70, 635, 39, 204, "#141617", 3)
        paste(mixer, (22, 637, 92, 659), x + 11, 845, 98, 24)
        box(x, 871, 119, 29, tuple(int(k * 0.48) for k in bytes.fromhex(colors[j][1:])))
        lab(x + 60, 885, names[j], 14, "#fff", "mm")
    return np.array(canvas)


base = build()
i = np.arange(200)[:, None]
rgb = np.array([[255, 108, 32], [254, 225, 47], [185, 251, 45], [57, 250, 80], [13, 208, 122]])
bar = np.uint8(np.stack([np.interp(i.ravel(), [0, 14, 47, 83, 199], v) for v in rgb.T], axis=1))
bar[3::4] = np.uint8(bar[3::4] * 0.6)


def ui(n):
    a = base.copy()
    b = n / 30
    for x, t in [(622, str(int(b / 4) + 1)), (674, str(int(b % 4) + 1))]:
        cv.putText(a, t, (x, 60), cv.FONT_HERSHEY_SIMPLEX, 0.82, (209, 230, 255), 1, cv.LINE_AA)
    v = levels[:, n]
    h = int(126 * v[-1].mean())
    a[54:61, 1115 : 1115 + h] = (80, 250, 103)
    for j, pair in enumerate(v):
        x = j * 120 + 73
        for k, vv in enumerate(pair):
            mx = x + k * 18
            size = int(196 * vv)
            if size > 0:
                a[837 - size : 837, mx : mx + 15] = bar[-size:, None]
            pk = max(637, 837 - int(197 * np.max(levels[j, max(0, n - 12) : n + 1, k])))
            a[pk : pk + 3, mx : mx + 15] = bar[max(1, pk - 637)]
    for j, ix in enumerate([0, 1, 2, 4, 5, 6, 8]):
        y = 193 + j * 51
        a[y : y + 6, 139 : 139 + int(70 * v[ix, 0])] = (72, 243, 76)
    x = int(268 + 1172 * max(0, min(1, (b - 8) / 8)))
    cv.line(a, (x, 151), (x, 516), (255, 253, 199), 3, cv.LINE_AA)
    cv.fillConvexPoly(
        a,
        np.int32([[x - 8, 131], [x + 8, 131], [x + 8, 148], [x, 157], [x - 8, 148]]),
        (255, 246, 183),
        cv.LINE_AA,
    )
    return a


if __name__ == "__main__":
    for n in range(231, 483):
        a = ui(n)
        if n == 407:
            cv.imwrite("logic.jpg", a[:, :, ::-1], [1, 96])
        cv.cvtColor(a, cv.COLOR_RGB2RGBA).tofile(f"ui/{n:03d}")
