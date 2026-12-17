"""Frame-accurate type animation for the two 30 fps storyboard edits."""

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GOLD = "#FFDB3A"
INK = "#111826"


def smooth(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def pop(t):
    t = min(1, max(0, t)) - 1
    return 1 + 2.35 * t**3 + 1.35 * t**2


@lru_cache(maxsize=128)
def label(words, face, fill, stroke=0):
    left, top, right, bottom = face.getbbox(words, stroke_width=stroke)
    layer = Image.new("RGBA", (right - left + 12, bottom - top + 12))
    ImageDraw.Draw(layer).text(
        (6 - left, 6 - top), words, font=face, fill=fill, stroke_width=stroke, stroke_fill="#141d2a"
    )
    return layer


def place(im, layer, y, scale=1, opacity=1, dx=0, tilt=0):
    if opacity <= 0 or scale <= 0:
        return
    if abs(scale - 1) > 0.001:
        layer = layer.resize(
            (max(1, round(layer.width * scale)), max(1, round(layer.height * scale))),
            Image.Resampling.LANCZOS,
        )
    if abs(tilt) > 0.05:
        layer = layer.rotate(tilt, Image.Resampling.BICUBIC, expand=True)
    mask = layer.getchannel("A")
    if opacity < 1:
        mask = mask.point(lambda c: round(c * opacity))
    im.paste(layer, (round(540 + dx - layer.width / 2), round(y - layer.height / 2)), mask)


ink = "#13132c"
coral = "#ff8668"
yellow = "#ffda28"
aqua = "#7dffdc"
paper = "#fff9e6"


@lru_cache(None)
def ff(size, style="caption"):
    file, k = {
        "caption": ("Avenir Next.ttc", 8),
        "bubble": ("Avenir Next.ttc", 8),
        "impact": ("Supplemental/Impact.ttf", 0),
        "comic": ("Avenir Next Condensed.ttc", 9),
    }[style]
    return ImageFont.truetype("/System/Library/Fonts/" + file, size, index=k)


@lru_cache(None)
def wordmark(text, sz, width):
    face = ff(sz, "bubble")
    if face.getlength(text) > width:
        face = ff(int(sz * width / face.getlength(text)), "bubble")
    w = int(face.getlength(text)) + 72
    im = Image.new("RGBA", (w, 216))
    d = ImageDraw.Draw(im)
    for off, col, sw, edge in [(10, ink, 18, ink), (0, paper, 14, paper), (0, yellow, 9, ink)]:
        d.text((w / 2, 94 + off), text, font=face, anchor="mm", fill=col, stroke_width=sw, stroke_fill=edge)
    return im


@lru_cache(None)
def source_tag(both=True):
    im = Image.new("RGBA", (484, 90))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((3, 4, 479, 85), 40, fill=ink, outline=paper, width=5)
    d.text(
        (244, 45),
        "</>   OPEN SOURCE" if both else "</>   OPEN",
        font=ff(42, "bubble"),
        anchor="mm",
        fill="#7cffe1",
    )
    return im


@lru_cache(None)
def balloon(text, small=False):
    f = ff(61 if small else 70, "bubble")
    if f.getlength(text) > 790:
        f = ff(int(f.size * 790 / f.getlength(text)), "bubble")
    width = round(f.getlength(text)) + 132
    lay = Image.new("RGBA", (width, 234))
    d = ImageDraw.Draw(lay)
    for dx, dy, col in [(6, 11, ink), (0, 0, paper)]:
        d.rounded_rectangle(
            (7 + dx, 8 + dy, width - 18 + dx, 163 + dy), radius=66, fill=col, outline=ink, width=8
        )
        d.polygon(
            [(width * 0.53 + dx, 151 + dy), (width * 0.62 + dx, 151 + dy), (width * 0.51 + dx, 209 + dy)],
            fill=col,
        )
    d.line([(width * 0.53, 158), (width * 0.51, 209), (width * 0.62, 159)], fill=ink, width=8)
    d.text((width // 2 - 5, 83), text, font=f, anchor="mm", fill=ink)
    return lay


def appear(n, a, b):
    return smooth((n - a + 1) / 4) * smooth((b - n) / 5)


WORD_FRAMES = {
    "I learned to walk": [378, 382, 386, 390],
    "in simulation": [395, 399],
    "Then I got a": [681, 685, 689, 693],
}


def cap(im, t, n, a, b, y, sz, maxw=925, color=paper, style="caption", tilt=0, dx=0):
    if not a <= n < b:
        return
    words = t.split()
    times = WORD_FRAMES.get(t, [a])
    assert len(times) == len(words), t
    font = ff(sz, style)
    if font.getlength(t) > maxw:
        font = ff(int(sz * maxw / font.getlength(t)), style)
    width = font.getlength(t)
    gap = font.getlength(" ")
    xx = dx - width / 2
    for i, (word, start) in enumerate(zip(words, times)):
        if n < start:
            break
        age = n - start + 1
        tw = font.getlength(word)
        pos = xx + tw / 2
        k = pop(age / 4)
        active = age <= 4 and len(words) > 1
        col = (yellow if color == paper else paper) if active else color
        # Use the same baseline even when the new word has a descender.
        fbox = font.getbbox(word)
        box = font.getbbox(t)
        baseline = (fbox[1] + fbox[3] - box[1] - box[3]) * 0.5
        yy = y + baseline + 16 * (1 - k) - (pos - dx) * math.sin(math.radians(tilt))
        size = 0.74 + 0.26 * k + 0.038 * math.sin(math.pi * min(age / 5, 1))
        place(im, label(word, font, col, 8), yy, size, smooth(age / 2) * smooth((b - n) / 4), pos, tilt)
        xx += tw + gap


@lru_cache(None)
def vignette(w, h):
    yy, xx = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    v = 255 - 42 * ((xx * xx + yy * yy) / 2) ** 1.35 - 45 * np.maximum(0, -yy - 0.48) ** 0.65
    return Image.fromarray(v.clip(0, 255).astype("uint8")).convert("RGB")


@lru_cache(None)
def fruit():
    # Curved peel, sweeping ridge, hooked stem and end cap, in the caption palette.
    s = 3
    im = Image.new("RGBA", (480 * s, 216 * s))
    d = ImageDraw.Draw(im)

    def path(start, *curves):
        pts = [start]
        for c in curves:
            a, b = pts[-1]
            if len(c) == 2:
                pts.append(c)
                continue
            u, v, p, q, x, y = c
            for t in np.linspace(0.025, 1, 40):
                r = 1 - t
                pts.append(
                    (
                        r**3 * a + 3 * r * r * t * u + 3 * r * t * t * p + t**3 * x,
                        r**3 * b + 3 * r * r * t * v + 3 * r * t * t * q + t**3 * y,
                    )
                )
        return [(round(x * s), round(y * s)) for x, y in pts]

    def stroke(points, color, weight):
        d.line(points, fill=color, width=round(weight * s), joint="curve")
        for x, y in (points[0], points[-1]):
            r = weight * s / 2
            d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    peel = path(
        (35, 74),
        (100, 109, 168, 122, 234, 116),
        (297, 111, 366, 94, 400, 54),
        (407, 45, 406, 34, 405, 27),
        (414, 18, 427, 15, 438, 21),
        (436, 30, 432, 47, 434, 62),
        (436, 80, 427, 96, 405, 115),
        (331, 185, 225, 209, 127, 171),
        (81, 153, 49, 121, 26, 91),
        (22, 83, 27, 76, 35, 74),
    )
    for w, col in [(24, paper), (12, ink)]:
        stroke(peel, col, w)
    d.polygon(peel, fill="#ffdb24")
    shade = path(
        (31, 85),
        (105, 165, 228, 183, 337, 131),
        (377, 112, 408, 91, 431, 62),
        (431, 82, 420, 95, 403, 111),
        (328, 182, 226, 205, 129, 169),
        (79, 151, 46, 116, 31, 85),
    )
    d.polygon(shade, fill="#ff9f19")
    d.polygon(
        path(
            (409, 29),
            (434, 22),
            (427, 39, 426, 55, 429, 65),
            (419, 56, 410, 56, 397, 65),
            (407, 51, 413, 39, 409, 29),
        ),
        fill="#b9db35",
    )
    stroke(path((79, 103), (147, 134, 242, 141, 319, 110)), "#fff59c", 9)
    stroke(path((337, 104), (351, 99, 364, 91, 374, 83)), "#fff8cb", 7)
    stroke(path((106, 143), (189, 179, 308, 160, 382, 104)), "#e68913", 4)
    d.polygon(path((24, 90), (27, 74), (41, 76), (51, 83), (43, 91), (37, 105)), fill="#713922")
    stroke(peel, ink, 7)
    stroke(path((408, 26), (417, 20, 429, 19, 437, 22)), ink, 11)
    stroke(path((412, 25), (417, 22, 423, 21, 430, 22)), "#95522d", 4)
    for x, y, r in [(388, 87, 3.8), (379, 94, 2.1), (65, 111, 2.2)]:
        d.ellipse(((x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s), fill="#b46014")
    return im


@lru_cache(None)
def sign(text, x):
    long = text == "Monkey walk"
    w = (726 if x else 925) if long else (636 if x else 830)
    h = (151 if x else 193) if long else (132 if x else 190)
    s = 3
    im = Image.new("RGBA", (w * s, h * s))
    d = ImageDraw.Draw(im)

    def rbox(box, r, col):
        d.rounded_rectangle(tuple(round(i * s) for i in box), radius=round(r * s), fill=col)

    def circle(x, y, r, col):
        d.ellipse(tuple(round(i * s) for i in (x - r, y - r, x + r, y + r)), fill=col)

    pad = h * 0.27
    edge = h * 0.032
    for dy, col in [(h * 0.045, ink), (0, paper)]:
        for xx in (pad, w - pad):
            circle(xx, h * 0.50 + dy, h * 0.24, col)
        rbox((pad, edge + dy, w - pad, h * 0.91 + dy), h * 0.40, col)
    for xx in (pad, w - pad):
        for r, c in [(0.21, ink), (0.161, yellow), (0.103, "#ff9348")]:
            circle(xx, h * 0.50, h * r, c)
    rbox((pad, edge * 2, w - pad, h * 0.88), h * 0.4, ink)
    rbox((pad + edge * 1.35, edge * 3.35, w - pad - edge * 1.35, h * 0.88 - edge * 1.35), h * 0.36, "#105357")
    size = int(min(h * 0.65, (w - h * 1.16) * 100 / ff(100, "bubble").getlength(text)) * s)
    f = ff(size, "bubble")
    left, t, r, b = f.getbbox(text)
    px = (im.width - left - r) / 2
    py = (im.height * 0.935 - t - b) / 2
    d.text(
        (px, py + 0.028 * h * s), text, font=f, fill=ink, stroke_width=round(0.025 * h * s), stroke_fill=ink
    )
    d.text((px, py), text, font=f, fill=paper)
    return im.resize((w, h), Image.Resampling.LANCZOS)


def badge(im, text, x, age, remaining, cy, dx, angle):
    s = sign(text, x)
    k = pop((age + 1) / 6)
    opacity = smooth((age + 1) / 4) * smooth(remaining / 5)
    scale = (0.68 + 0.32 * k) * (1 + 0.008 * math.cos(age * 0.24))
    tilt = angle + 4 * (k - 1) + 0.72 * math.sin(age * 0.17)
    place(im, s, cy, scale, opacity, dx, tilt)
    if age < 4:
        return
    # The banana swings into place after the words.
    u = pop((age - 3) / 7)
    bw = (282 if x else 385) if text == "Monkey walk" else (244 if x else 355)
    offset = s.height * 0.65
    shift = 0 if text == "Monkey walk" else (18 if x else 26)
    place(
        im,
        fruit(),
        cy + offset + shift * 0.3 + (1 - u) * 17,
        bw / fruit().width * (0.63 + 0.37 * u),
        opacity * smooth((age - 3) / 4),
        dx - shift + offset * math.sin(math.radians(tilt)),
        tilt + 3 + 13 * (u - 1),
    )


def training_caption(im, t, x):
    text = "Training."
    cap(im, "Currently", t, 15, 60, 82 if x else 224, 58 if x else 87, 420 if x else 925, dx=-174 if x else 0)
    if not 28 <= t < 105:
        return
    rise = smooth((t - 59) / 11)
    if not x:
        badge(im, text, x, t - 28, 105 - t, 429 - 84 * rise, 0, 4)
        return
    # Keep the square crop's badge beside the robot's face.
    y = 189 - 56 * rise
    tilt = 4 + 0.65 * math.sin(t * 0.19)
    opacity = smooth((t - 27) / 4) * smooth((105 - t) / 5)
    place(im, sign(text, x), y, (0.67 + 0.33 * pop((t - 27) / 6)) * 0.85, opacity, -170, tilt)
    if t >= 32:
        gain = pop((t - 31) / 7)
        place(
            im,
            fruit(),
            y + 83,
            205 / fruit().width * (0.63 + 0.37 * gain),
            opacity * smooth((t - 31) / 4),
            -198,
            tilt + 3 + 13 * (gain - 1),
        )
