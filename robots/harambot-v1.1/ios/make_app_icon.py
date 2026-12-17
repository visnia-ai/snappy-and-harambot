"""Draw the iOS app icon from Harambot v1.1's eyes.

The eye sizes and colours are read from ../mico_robot.py (EYE_*, C_FUR, C_EYE, C_WHITE), so the icon follows the
CAD: two white ovals in black outlines that meet between the eyes, black pupils looking a little in and down, and a
white catch-light in each, on the yellow fur. Drawn flat, as seen from the front (the head's curve is ignored).

Run from the repository root:  .venv/bin/python robots/harambot-v1.1/ios/make_app_icon.py
"""
import ast
import re
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
CAD = HERE.parent / "mico_robot.py"
OUT = HERE / "Harambot/Assets.xcassets/AppIcon.appiconset/AppIcon.png"

SIZE = 1024
SS = 4  # supersampling for smooth edges
EYES_WIDTH = 0.80  # share of the icon's width the pair of eyes spans


def cad_constants(*names):
    src = CAD.read_text()
    out = {}
    for n in names:
        m = re.search(r"^%s\s*=\s*([^#\n]+)" % n, src, re.M)
        out[n] = ast.literal_eval(m.group(1).strip())
    return out


def rgb(c):
    return tuple(round(v * 255) for v in c)


def main():
    k = cad_constants("EYE_X", "EYE_OVAL", "EYE_OVAL_LINE", "EYE_OVAL_Z", "EYE_PUPIL", "EYE_LIGHT",
                      "C_FUR", "C_EYE", "C_WHITE")
    rx, rz = k["EYE_OVAL"]
    line = k["EYE_OVAL_LINE"]
    Rx, Rz = rx + line, rz + line
    width_mm = 2 * (k["EYE_X"] + Rx)
    s = EYES_WIDTH * SIZE * SS / width_mm  # px per mm
    cx, cy = SIZE * SS / 2, SIZE * SS / 2 + k["EYE_OVAL_Z"] * s  # eye centres sit EYE_OVAL_Z above the face centre

    def ellipse(draw, x, z, ax, az, fill):
        # (x, z) in mm from the centre between the eyes as seen from the front, z up
        px, py = cx + x * s, cy - z * s
        draw.ellipse((px - ax * s, py - az * s, px + ax * s, py + az * s), fill=fill)

    img = Image.new("RGB", (SIZE * SS, SIZE * SS), rgb(k["C_FUR"]))
    for side in (-1, 1):  # -1: the eye on the viewer's left
        # Each eye is its own layer, cut at the centre line (the two prints meet there).
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        ex, ez = side * k["EYE_X"], k["EYE_OVAL_Z"]
        ellipse(d, ex, ez, Rx, Rz, rgb(k["C_EYE"]))
        ellipse(d, ex, ez, rx, rz, rgb(k["C_WHITE"]))
        pin, pup, pax, paz = k["EYE_PUPIL"]
        px, pz = ex + side * pin, ez + pup  # EYE_PUPIL[0] < 0 is inward, toward the centre line
        ellipse(d, px, pz, pax, paz, rgb(k["C_EYE"]))
        lx, lz, lax, laz = k["EYE_LIGHT"]
        ellipse(d, px + lx, pz + lz, lax, laz, rgb(k["C_WHITE"]))  # same side on both eyes, as in the CAD
        half = (0, 0, int(cx), img.size[1]) if side < 0 else (int(cx), 0, img.size[0], img.size[1])
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).rectangle(half, fill=255)
        alpha = Image.composite(layer.getchannel("A"), mask, mask)
        img.paste(layer, (0, 0), alpha)

    img.resize((SIZE, SIZE), Image.LANCZOS).save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
