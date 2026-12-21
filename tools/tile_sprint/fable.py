"""English square and portrait editions of The Monkey & the Crab."""

import argparse
import math
import subprocess
import time
from contextlib import ExitStack
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import cv2 as cv
import gag
import numpy as np
import pickup
from effects import HEIGHT, W, blend, ease, ground, prepare
from effects import OUT as BASE
from finish import encode, ready
from graphics import (
    FONT,
    GOLD,
    INK,
    MILK,
    WHITE,
    composite,
    label,
    leaderboard,
    prestart,
    speedfx,
    sprite,
)
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

PLATES = gag.OUT / "fable"
ROOT = PLATES / "arcade"
EXPORT = BASE / "the-monkey-and-the-crab"
EXTRA = 43
LIVE = 540 + EXTRA
NAME = "Monkey-and-Crab"
PREVIOUS = dict(np.load(PLATES / "race.npz"))
ART = Path(__file__).with_name("fable.svg")
FONTS = Path("/System/Library/Fonts/Supplemental")
FPS = 30
TURN = 530 + EXTRA
PAPER = 544 + EXTRA
STRIKE = 585 + EXTRA
PEN = 594 + EXTRA
LAST = 646 + EXTRA
DARK = "#1d3331"
RUST = "#ab3c23"
BRASS = "#ae7832"
INK_RED = (181, 42, 30)
RACE = dict(np.load(ROOT / "race.npz"))
CUT = {**RACE, "cuts": np.r_[RACE["cuts"], LIVE], "frame": np.arange(LAST + 1)}
PROGRESS = gaussian_filter1d(RACE["front"], 3.8, axis=1) / RACE["finish"]


@lru_cache(None)
def artwork(name="", width=1000):
    args = ["rsvg-convert", "-w", str(width * 2)]
    if name:
        args += ["-i", name]
    im = Image.open(BytesIO(subprocess.check_output([*args, str(ART)]))).convert("RGBA")
    return im.resize(
        (width, round(im.height * width / im.width)), Image.Resampling.LANCZOS
    )


@lru_cache(None)
def face(size, style="Baskerville.ttc", index=0):
    return ImageFont.truetype(str(FONTS / style), size, index=index)


def fit(line, size, width, style="Baskerville.ttc", index=0):
    while size > 10:
        f = face(size, style, index)
        if f.getlength(line) <= width:
            return f
        size -= 1
    raise ValueError(line)


def typeset(d, x, y, line, f, c, spacing=0):
    """Use a visual centre, preserving each typeface's own letter spacing."""
    if not spacing:
        d.text((x, y), line, font=f, anchor="mm", fill=c)
        return
    width = sum(f.getlength(ch) for ch in line) + (len(line) - 1) * spacing
    x -= width / 2
    for ch in line:
        d.text((x, y), ch, font=f, anchor="lm", fill=c)
        x += f.getlength(ch) + spacing


@lru_cache(None)
def cast_tag(snappy, french, duel):
    # The colours and slanted name strips carry over from the original race.
    w, h = (482, 162) if duel else (634, 216)
    k = 2
    canvas = Image.new("RGBA", (w * k, h * k))
    d = ImageDraw.Draw(canvas)
    hue = (249, 66, 34) if snappy else (255, 207, 31)
    rim = (155, 33, 24) if snappy else (206, 115, 13)
    name = "SNAPPY" if snappy else "HARAMBOT"
    role = (
        ("LE CRABE" if snappy else "LE SINGE")
        if french
        else ("THE CRAB" if snappy else "THE MONKEY")
    )
    cy = h // 2
    radius = 69 if duel else 88
    cx = radius + 7
    left = cx
    top = cy - (46 if duel else 66)
    bottom = cy + (49 if duel else 70)
    mid = bottom - 7 if duel else cy + 10

    def panel(x, y, u, v, col):
        d.polygon(
            [(x * k, y * k), (u * k, y * k), ((u - 24) * k, v * k), (x * k, v * k)], col
        )

    panel(left, top, w - 3, bottom + 7, (*INK, 155))
    panel(left, top - 5, w, bottom, MILK)
    panel(left, top - 2, w - 5, bottom - 4, INK)
    panel(left, top + 5, w - 14, mid - 1, rim)
    panel(left, top + 6, w - 14, mid - 7, hue)
    panel(
        left, top + 8, w - 15, top + 14, (255, 183, 120) if snappy else (255, 239, 130)
    )
    tx = (cx + radius + w - 15) // 2
    tn = fit(name, 116 if duel else 120, (w - cx - radius - 43) * k, FONT)
    typeset(d, tx * k, ((top + mid) // 2 - 3) * k, name, tn, MILK if snappy else INK)
    if not duel:
        typeset(
            d, (tx - 8) * k, (cy + 37) * k, role, face(65, "Arial Bold.ttf"), MILK, 4
        )
    for r, c in [
        (radius + 4, MILK),
        (radius + 1, INK),
        (radius - 6, hue),
        (radius - 10, (255, 245, 206)),
    ]:
        d.ellipse(((cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k), c)
    creature = artwork(
        "crab" if snappy else "monkey", round(radius * k * (1.86 if snappy else 1.47))
    )
    canvas.alpha_composite(
        creature, (cx * k - creature.width // 2, cy * k - creature.height // 2)
    )
    return np.array(canvas.resize((w, h), Image.Resampling.LANCZOS))


def cast(im, n, wide, french):
    if n < 24:
        y = 917 if wide else 1446
        for snappy, x in [(False, 255), (True, 825)]:
            sprite(im, cast_tag(snappy, french, True), x, y, 0.897)
        sprite(im, label("VS", 53, WHITE, GOLD), 543, y, theta=5)
    else:
        step = n % 24
        amount = 1 + 0.075 * math.sin(step * 0.56) * math.exp(-step * 0.20)
        sprite(im, cast_tag(n < 48, french, False), 540, 911 if wide else 1475, amount)


@lru_cache(None)
def paper(height):
    # Deckled stock with a shadow in the binding and warm edges.
    y, x = np.ogrid[:height, :1080]
    rng = np.random.default_rng(433)

    def fibre(scale):
        return cv.resize(
            rng.standard_normal((height // scale, 1080 // scale)).astype("f"),
            (1080, height),
            interpolation=cv.INTER_CUBIC,
        )

    edge = ((x - 540) / 550) ** 4 + ((y - height * 0.5) / (height * 0.5)) ** 4
    shade = (
        4 * fibre(1)
        + 2.5 * fibre(19)
        + 2.1 * fibre(82)
        - 7 * edge
        - 34 * np.exp(-x / 24)
    )
    rgb = np.clip([255, 244, 215] + shade[:, :, None] * [0.75, 1, 1.25], 0, 255).astype(
        "uint8"
    )
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    for r, col, w in [(26, BRASS, 2), (34, DARK, 4), (43, BRASS, 1)]:
        d.rectangle((r, r, 1079 - r, height - r), outline=col, width=w)
    # Corner leaves and printer's diamonds.
    for left in [True, False]:
        for top in [True, False]:

            def p(x, y, left=left, top=top):
                return (x if left else 1079 - x, y if top else height - y - 1)

            for x, y in [(73, 34), (34, 73)]:
                d.polygon(
                    [p(x + 11, y), p(x, y - 10), p(x - 11, y), p(x, y + 10)], fill=RUST
                )
            d.polygon(
                [p(49, 49), p(72, 52), p(77, 68), p(66, 78), p(52, 71)], fill=BRASS
            )
            d.ellipse(
                (*np.minimum(p(58, 58), p(69, 69)), *np.maximum(p(58, 58), p(69, 69))),
                fill=DARK,
            )
            for swap in [False, True]:
                shape = [(74, 54), (140, 54), (99, 64), (84, 62)]
                d.polygon(
                    [p(*((y, x) if swap else (x, y))) for x, y in shape], fill=DARK
                )
    return im


def ornament(d, y, length=158):
    for sign in (-1, 1):
        d.line((540 + sign * 25, y, 540 + sign * length, y), fill=BRASS, width=2)
        d.line(
            (540 + sign * 40, y + 5, 540 + sign * (length - 18), y + 5),
            fill=BRASS,
            width=1,
        )
    d.polygon([(540, y - 13), (552, y), (540, y + 13), (528, y)], fill=RUST)
    d.ellipse((537, y - 3, 543, y + 3), fill="#fff5db")


@lru_cache(None)
def book(french, wide):
    height = W if wide else HEIGHT
    im = paper(height).copy()
    d = ImageDraw.Draw(im)
    byline = "D’APRÈS JEAN DE LA FONTAINE" if french else "AFTER JEAN DE LA FONTAINE"
    typeset(
        d,
        540,
        105 if wide else 222,
        byline,
        face(28 if wide else 35, "Baskerville.ttc", 4),
        RUST,
        4 if wide else 5,
    )
    if wide:
        title = "Le Singe et le Crabe" if french else "The Monkey & the Crab"
        typeset(d, 540, 186, title, fit(title, 91, 903, index=1), DARK)
    else:
        first, last = (
            ("Le Singe", "et le Crabe") if french else ("The Monkey", "& the Crab")
        )
        typeset(d, 540, 355, first, fit(first, 146, 904, index=1), DARK)
        typeset(d, 540, 505, last, fit(last, 148, 904, index=1), DARK)
    ornament(d, 244 if wide else 619)
    art = artwork("", 932 if wide else 982)
    ay = 262 if wide else 682
    im.paste(art, ((1080 - art.width) // 2, ay), art)
    if french:
        quote = "Rien ne sert de courir…"
        typeset(
            d,
            540,
            681 if wide else 1210,
            quote,
            fit(quote, 68 if wide else 94, 908, index=2),
            DARK,
        )
        line = "il faut partir à point."
        keyword = "partir"
        baseline = 780 if wide else 1340
        f = fit(line, 69 if wide else 94, 905, index=2)
    else:
        line = "Slow and steady wins the race."
        keyword = "steady"
        baseline = 738 if wide else 1300
        f = fit(line, 79 if wide else 87, 907, index=2)
    d.text((540, baseline), line, fill=DARK, font=f, anchor="ms")
    prefix = line.split(keyword)[0]
    edge = (1080 - f.getlength(line)) * 0.5 + f.getlength(prefix)
    extent = f.getlength(keyword)
    ornament(d, 978 if wide else 1658, 108 if wide else 150)
    if not wide:
        folio = "LIVRE VI    ·    FABLE X" if french else "BOOK VI    ·    FABLE X"
        typeset(d, 540, 1748, folio, face(30, index=4), RUST, 4)
    return np.asarray(im), edge, extent, baseline, f.size, ay


def stroke_path(segments):
    result = []
    p = np.array(segments[0], float)
    for segment in segments[1:]:
        controls = np.vstack([p, np.array(segment).reshape(-1, 2)])
        t = np.linspace(0, 1, 32, endpoint=False)[:, None, None]
        pts = controls[None, :, :]
        while pts.shape[1] > 1:
            pts = pts[:, :-1] * (1 - t) + pts[:, 1:] * t
        result.extend(pts[:, 0, :])
        p = controls[-1]
    result.append(p)
    return np.array(result)


# Hand-lettered red-ink corrections. Coordinates follow a common cursive baseline.
SCRIPT = {
    "s": (
        34,
        [
            (31, -28),
            (32, -45, 10, -37, 8, -28),
            (5, -18, 35, -17, 27, -5),
            (19, 5, 0, 1, 4, -8),
            (8, -12, 28, 2, 37, -9),
        ],
    ),
    "n": (
        43,
        [
            (0, -8),
            (9, -19, 14, -49, 9, -27),
            (5, -9, 4, 0),
            (16, -30, 39, -53, 33, -26),
            (27, -4, 23, 11, 45, -8),
        ],
    ),
    "e": (33, [(0, -8), (37, -28, 28, -45, 14, -33), (1, -24, -3, 19, 35, -9)]),
    "a": (
        41,
        [
            (30, -28),
            (22, -49, 2, -27, 4, -7),
            (6, 9, 23, -7, 31, -31),
            (34, -45, 28, -22, 27, -9),
            (26, 4, 34, 2, 42, -8),
        ],
    ),
    "k": (
        43,
        [
            (0, -8),
            (23, -39, 33, -76, 18, -57),
            (9, -45, 9, -25, 6, 0),
            (21, -49, 55, -41, 32, -23),
            (25, -18, 17, -16),
            (30, 1, 34, 5, 44, -7),
        ],
    ),
    "y": (
        48,
        [
            (0, -8),
            (12, -32, 14, -42, 10, -23),
            (4, 3, 14, 9, 33, -27),
            (43, -52, 32, -8, 24, 16),
            (15, 47, -13, 36, 13, 16),
            (22, 9, 39, -3, 51, -11),
        ],
    ),
    "l": (26, [(0, -6), (25, -44, 27, -70, 14, -59), (1, -46, -6, 19, 28, -9)]),
    "c": (34, [(27, -25), (27, -46, 3, -32, 4, -11), (4, 6, 18, 3, 36, -10)]),
    "r": (
        39,
        [
            (0, -8),
            (17, -37, 12, -46, 8, -36),
            (3, -19, 23, -36, 27, -30),
            (31, -25, 22, -9, 39, -16),
        ],
    ),
}


@lru_cache(None)
def handwriting(word):
    cursor = 0
    letters = []
    for char in word:
        advance, pts = SCRIPT[char]
        x = stroke_path(pts)
        x[:, 0] += cursor
        letters.append(x)
        cursor += advance
    return letters, cursor


def draw_ink(im, paths, amount, thickness):
    if amount <= 0:
        return
    lengths = [
        np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] for p in paths
    ]
    remaining = sum(d[-1] for d in lengths) * amount
    for d, p in zip(lengths, paths, strict=True):
        if remaining <= 0:
            break
        end = np.searchsorted(d, remaining, side="right")
        points = np.rint(p[:end] * 8).astype(np.int32)
        if len(points) > 1:
            cv.polylines(
                im, [points], False, INK_RED, thickness, lineType=cv.LINE_AA, shift=3
            )
        remaining -= d[-1]


def page(n, french, wide):
    img, left, width, baseline, font_size, ay = book(french, wide)
    im = img.copy()
    top = baseline - 0.27 * font_size
    # The crossed-out word stays readable under a quick pair of different strokes.
    mark = stroke_path(
        [
            (left - 14, top + 7),
            (left + width * 0.52, top - 7, left + width + 10, top - 8),
            (left + width * 0.4, top + 10, left - 5, top + 13),
        ]
    )
    draw_ink(im, [mark], ease(STRIKE, STRIKE + 7, n), 5)
    if n >= PEN:
        letters, total = handwriting("lancer" if french else "sneaky")
        mid = left + width * 0.5
        scale = 1.36 if wide else 1.7

        def pen(p):
            x = (p[:, 0] - total / 2) * scale
            return np.stack(
                (
                    mid + x,
                    baseline
                    + (102 if french else 125)
                    + (0 if wide else 26)
                    + p[:, 1] * scale
                    - x * 0.097,
                ),
                axis=1,
            )

        draw_ink(
            im, [pen(p) for p in letters], ease(PEN, PEN + 18, n), 8 if wide else 10
        )
        dash = stroke_path([(10, 30), (72, 17, total * 0.7, 15, total + 19, 22)])
        draw_ink(im, [pen(dash)], ease(PEN + 19, PEN + 24, n), 5)
    # Small glints on the banana and the trophy flag.
    sx = (932 if wide else 982) / 1000
    for x, y, beat in [(379, 234, 548), (463, 252, 557), (757, 90, 615)]:
        beat += EXTRA
        if not beat < n < beat + 13:
            continue
        pos = np.rint([540 + (x - 500) * sx, ay + y * sx]).astype(int)
        a = np.sin((n - beat) * np.pi / 13)
        pts = np.array(
            [[0, -34], [5, -5], [26, 0], [5, 5], [0, 34], [-5, 5], [-26, 0], [-5, -5]]
        )
        cv.fillPoly(im, [np.int32(pts * a + pos)], (255, 255, 225), cv.LINE_AA)
    return im


def flip(original, new, n):
    # A strip of the back of the sheet rolls across the old picture as the page turns.
    t = ease(TURN, PAPER, n)
    height = original.shape[0]
    y, x = np.ogrid[:height, :W]
    dist = (W + 140) * (1 - t) - 100 - t * 90 - x + (y - height * 0.5) * 0.11
    out = new.copy()
    keep = dist > 0
    out[keep] = original[keep]
    strip = (dist < 0) & (dist > -102)
    v = (dist[strip] + 102) / 102
    out[strip] = np.clip(
        (0.78 + 0.24 * np.sin(v * 3.2))[:, None] * np.array([254, 242, 212]), 0, 255
    )
    shadow = (dist <= -102) & (dist > -202)
    out[shadow] = out[shadow] * (1 - 0.29 * np.exp((dist[shadow] + 102) / 29))[:, None]
    return out


def plate_source(n):
    if n < 72:
        return BASE, n, True
    if 267 <= n < 329:
        return PLATES, n - EXTRA, True
    return ROOT, n, False


def clean_frame(n):
    folder, i, flipped = plate_source(n)
    im, _ = prepare(i, root=folder)
    return cv.flip(im, 1) if flipped else im


def layers(n, proof=False, clean=None):
    folder, i, flipped = plate_source(n)
    im, mask = prepare(i, root=folder, proof=proof)
    if clean:
        image = cv.flip(im, 1) if flipped else im
        clean[False].write(image.tobytes())
        clean[True].write(image[420:1500].tobytes())
    if 267 <= n < 329:
        # Match the saved 3D throw, including its world-space wake. All lettering is added later.
        return cv.flip(
            gag.overlay(i, im, mask, camera=PREVIOUS["camera"][i], boosts=False), 1
        )
    if 329 <= n < gag.BACK + EXTRA:
        return gag.overlay(n - EXTRA, im, mask, camera=RACE["camera"][n], boosts=False)
    clock = n - EXTRA - gag.OFFSET if n >= gag.BACK + EXTRA else min(n, 223)
    if flipped:
        im, mask = cv.flip(im, 1), cv.flip(mask, 1)
    blend(im, ground(clock, mask, camera=RACE["camera"][n], boosts=False, reverse=True))
    if 72 <= n < 92:
        speedfx(n, im)
    if 148 <= n < 182 or 201 <= n < pickup.REEL:
        blend(im, np.asarray(pickup.box(n, RACE["camera"][n], mask)))
    return im


def picture(n, french, wide, im=None):
    if n >= PAPER:
        return page(n, french, wide)
    if im is None:
        im = layers(min(n, LIVE - 1))
    if n < 93:
        base = im[420:1500].copy() if wide else im.copy()
        prestart(base, n, lambda img, i, w: cast(img, i, w, french))
        return base
    if n < 459 + EXTRA:
        base = im[420:1500].copy() if wide else im.copy()
        if pickup.REEL <= n < pickup.REVEAL:
            blend(base, np.asarray(pickup.reel(n, wide)))
        t = n - EXTRA
        alpha = max(
            1 - ease(194, 201, n),
            ease(248, 253, t) * (1 - ease(281, 286, t)),
            ease(326, 332, t) * (1 - ease(350, 354, t)),
            ease(390, 398, t),
        ) * (1 - ease(421, 434, t))
        if alpha > 0.01:
            leaderboard(base, n, 91 if wide else 253, PROGRESS, alpha * ease(90, 99, n))
        return base
    frame = min(n, LIVE - 1)
    base = composite(
        im,
        frame - EXTRA - gag.OFFSET,
        wide,
        finish_mask=ROOT / "masks" / f"{frame:04d}.png",
        reverse=True,
        two_shot=True,
        french=french,
    )
    return flip(base, page(n, french, wide), n) if n >= TURN else base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    EXPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        feeds = {}
        clean = {}
        for wide, h, version in [(True, W, "X"), (False, HEIGHT, "Vertical")]:
            clean[wide] = stack.enter_context(
                encode("Clean-" + version, h, EXPORT, RACE, NAME, "Race.wav")
            )
            feeds[wide] = stack.enter_context(
                encode("EN-" + version, h, EXPORT, CUT, NAME)
            )
        start = time.monotonic()
        for n in CUT["frame"]:
            if n < LIVE:
                root, frame, _ = plate_source(n)
                deadline = time.monotonic() + 120
                while not ready(frame, root):
                    if not args.follow or time.monotonic() > deadline:
                        raise RuntimeError(f"No finished image for frame {n}")
                    time.sleep(0.65)
                im = layers(n, clean=clean)
            for wide in (False, True):
                feeds[wide].write(picture(n, False, wide, im).tobytes())
            if n % 25 == 0 or n == LAST:
                print(f"Frame {n} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
