"""Visor-screen renderer for Harambot's face (one 2.8" 320 x 240 IPS behind a 58 x 30 mm smoked visor).

Only a 312 x 160 px band is visible through the visor's rounded window. Both eyes live on that one
screen as soft, glowing warm-white shapes on black, like small companion robots: open eyes are
rounded pills, happy eyes are arcs, plus hearts, stars, spirals and sleepy lines.

Same expression model as the "Mico Eyes" design page (https://claude.ai/artifact/RJZhMi3mT4KDGB6c2jN7d9):
paste a JSON look copied from that page into `Look.from_json`, then `render_visor(look, ...)`.

    uv run python -m mico.eyes --gif eyes_preview.gif     # every expression with blinks
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

from PIL import Image, ImageChops, ImageDraw, ImageFilter

W, H = 312, 160  # visible window in screen pixels
GLOW = (255, 242, 220)
SS = 3  # supersampling


@dataclass
class Look:
    open: float = 1.0  # eye height 0 (line) .. 1 (full pill)
    arc: float = 0.0  # 0 = pill, 1 = happy arc (n-shape)
    droop: float = 0.0  # >0 = sad/sleepy flattening from the top
    tilt: float = 0.0  # degrees, + = inner ends down (determined), - = inner ends up (worried)
    size: float = 1.0
    spacing: float = 1.0
    gazeX: float = 0.0  # noqa: N815  -1..1 (screen right = +)
    gazeY: float = 0.0  # noqa: N815  -1..1 (down = +)
    asym: float = 0.0  # + = robot's right eye (screen left) smaller, - = the other
    glyph: str = "eye"  # eye | heart | star | spiral | line

    @classmethod
    def from_json(cls, text_or_dict) -> "Look":
        d = json.loads(text_or_dict) if isinstance(text_or_dict, str) else dict(text_or_dict)
        return cls(**{k: d[k] for k in asdict(cls()) if k in d})


EXPRESSIONS = {
    "neutral": Look(),
    "happy": Look(arc=1.0, size=1.05),
    "excited": Look(glyph="star", size=1.1),
    "love": Look(glyph="heart", size=1.05),
    "curious": Look(gazeX=.35, gazeY=-.2, asym=.35, size=1.05),
    "surprised": Look(open=1.0, size=1.25, spacing=1.05),
    "focused": Look(open=.85, droop=.3, tilt=14, size=.95),
    "sleepy": Look(open=.5, droop=.55, gazeY=.25, size=.95),
    "sad": Look(open=.8, droop=.35, tilt=-18, gazeY=.3),
    "dizzy": Look(glyph="spiral"),
}

BLINK_CLOSE, BLINK_HOLD, BLINK_OPEN = 0.070, 0.040, 0.140  # seconds


def blink_amount(t: float) -> float:
    if t < 0:
        return 0.0
    if t < BLINK_CLOSE:
        return t / BLINK_CLOSE
    if t < BLINK_CLOSE + BLINK_HOLD:
        return 1.0
    o = (t - BLINK_CLOSE - BLINK_HOLD) / BLINK_OPEN
    return 1 - o * o if o < 1 else 0.0


def _rot(pts, cx, cy, deg):
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return [(cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca) for x, y in pts]


def _pill(cx, cy, w, h, n=20):
    """Rounded vertical pill (stadium) outline."""
    r = min(w, h) / 2
    pts = []
    for i in range(n + 1):  # top cap
        a = math.pi + math.pi * i / n
        pts.append((cx + r * math.cos(a), cy - (h / 2 - r) + r * math.sin(a)))
    for i in range(n + 1):  # bottom cap
        a = math.pi * i / n
        pts.append((cx + r * math.cos(a), cy + (h / 2 - r) + r * math.sin(a)))
    return pts


def _heart(cx, cy, s, n=48):
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        x = 16 * math.sin(t) ** 3
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((cx + x * s / 17, cy + y * s / 17))
    return pts


def _star(cx, cy, r):
    return [(cx + math.cos(-math.pi / 2 + i * math.pi / 4) * (r if i % 2 == 0 else r * .3),
             cy + math.sin(-math.pi / 2 + i * math.pi / 4) * (r if i % 2 == 0 else r * .3)) for i in range(8)]


def _draw_eye(d: ImageDraw.ImageDraw, cx, cy, look: Look, inner_sign: int, blink: float, t: float, s: float):
    size = look.size * s
    w, hmax = 34 * size, 62 * size
    open_ = max(0.0, look.open * (1 - blink))
    tilt = look.tilt * inner_sign
    if look.glyph == "heart":
        d.polygon(_heart(cx, cy, 34 * size * (1 + .06 * math.sin(t * 9)) * (1 - .8 * blink)), fill=GLOW)
        return
    if look.glyph == "star":
        tw = 1 + .1 * math.sin(t * 12)
        d.polygon(_star(cx, cy, 34 * size * tw * (1 - .8 * blink)), fill=GLOW)
        return
    if look.glyph == "spiral":
        pts, spin = [], t * 8.0 * inner_sign
        for i in range(140):
            a = i / 140 * 5 * math.pi
            rr = 30 * size * i / 140
            pts.append((cx + math.cos(a + spin) * rr, cy + math.sin(a + spin) * rr))
        d.line(pts, fill=GLOW, width=int(7 * s), joint="curve")
        return
    lw = 8 * s * look.size
    if look.arc > 0.02:  # happy arc (n-shape), a thick round-capped stroke
        pts = []
        for i in range(25):
            u = -1 + i / 12
            pts.append((cx + u * w * .9, cy + 5 * s - look.arc * 11 * s * size * math.sqrt(max(0.0, 1 - u * u)) - u * tilt * .3 * s))
        d.line(pts, fill=GLOW, width=int(lw), joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse([x - lw / 2, y - lw / 2, x + lw / 2, y + lw / 2], fill=GLOW)
        return
    h = max(lw, hmax * open_)
    pts = _pill(cx, cy, w, h)
    if look.droop > 0:  # flatten the top (sleepy / sad)
        top = cy - h / 2 + look.droop * h
        pts = [(x, max(y, top)) for x, y in pts]
    d.polygon(_rot(pts, cx, cy, tilt), fill=GLOW)


def render_visor(look: Look, blink: float = 0.0, t: float = 0.0, wink: int = 0) -> Image.Image:
    """One visor frame (RGB, W x H). `wink`: +1 closes only the screen-left eye, -1 the right."""
    S = SS
    img = Image.new("RGB", (W * S, H * S), (0, 0, 0))
    d = ImageDraw.Draw(img)
    cx0, cy0 = W * S / 2 + look.gazeX * 34 * S, H * S / 2 + look.gazeY * 22 * S
    dx = 62 * S * look.spacing
    for side in (-1, 1):  # -1 = screen left (robot's right eye)
        sub = Look(**asdict(look))
        sub.size *= 1 - look.asym * .25 * (1 if side < 0 else -1)
        b = blink if wink == 0 or wink == (1 if side < 0 else -1) else 0.0
        _draw_eye(d, cx0 + side * dx, cy0, sub, inner_sign=-side, blink=b, t=t, s=S)
    # soft glow: the shape plus a blurred halo (the smoked acrylic diffuses the backlight a little)
    glow = img.filter(ImageFilter.GaussianBlur(5 * S)).point(lambda v: int(v * 0.55))
    out = ImageChops.add(img, glow)
    # rounded window mask (the visor opening)
    mask = Image.new("L", (W * S, H * S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W * S - 1, H * S - 1], radius=int(52 * S), fill=255)
    out = Image.composite(out, Image.new("RGB", out.size, (0, 0, 0)), mask)
    return out.resize((W, H), Image.LANCZOS)


def preview_gif(path: str, fps: int = 25) -> None:
    frames = []
    for name, look in EXPRESSIONS.items():
        for i in range(int(1.3 * fps)):
            t = i / fps
            b = blink_amount(t - .55) if name not in ("dizzy", "surprised", "happy") else 0.0
            frames.append(render_visor(look, b, t))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", default="eyes_preview.gif")
    args = ap.parse_args()
    preview_gif(args.gif)
    print(f"wrote {args.gif}")
