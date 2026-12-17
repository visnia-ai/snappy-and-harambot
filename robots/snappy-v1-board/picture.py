"""A picture of the board in Snappy's body, looking down with the top plate, the Pi and the shell taken away:

    .venv/bin/python robots/snappy-v1-board/picture.py        (after cad/snappy_board.py)

Draws out/studio's parts (the model Robot Studio shows) below the top plate by sampling points on their triangles
into a height buffer; writes docs/board_in_body.png."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ZCUT = 110.7                      # just under the top plate
X, Y = (-84.0, 84.0), (-68.0, 68.0)
PPM = 9                           # pixels per mm


def main():
    p = json.loads((HERE / "out/studio/parts.json").read_text())
    raw = (HERE / "out/studio/parts.bin").read_bytes()
    w, h = int((X[1] - X[0]) * PPM), int((Y[1] - Y[0]) * PPM)
    zbuf = np.full((h, w), -1e9)
    img = np.zeros((h, w, 3))
    img[:] = (0.97, 0.97, 0.96)
    rng = np.random.default_rng(1)
    for q in p["parts"]:
        if q["body"] != "base_link" or any(s in q["name"] for s in ("shell", "plate_top", "/pi", "bonnet", "imu", "lid")):
            continue
        o, nv, nf = q["offset"], q["nvert"], q["nface"]
        v = np.frombuffer(raw, "<f4", nv * 3, o).reshape(nv, 3).astype(float)
        f = np.frombuffer(raw, "<u4", nf * 3, o + nv * 12).reshape(nf, 3)
        if v[:, 2].min() > ZCUT:
            continue
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        nrm = np.cross(b - a, c - a)
        area = np.linalg.norm(nrm, axis=1) / 2
        keep = (area > 0) & (np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2]) < ZCUT)
        a, b, c, nrm, area = a[keep], b[keep], c[keep], nrm[keep], area[keep]
        n = np.maximum((area * PPM * PPM * 2.5).astype(int), 3)          # points per triangle
        idx = np.repeat(np.arange(len(a)), n)
        r1, r2 = np.sqrt(rng.random(len(idx))), rng.random(len(idx))
        pts = (1 - r1)[:, None] * a[idx] + (r1 * (1 - r2))[:, None] * b[idx] + (r1 * r2)[:, None] * c[idx]
        ok = pts[:, 2] <= ZCUT
        pts, idx = pts[ok], idx[ok]
        px = ((pts[:, 0] - X[0]) * PPM).astype(int)
        py = ((Y[1] - pts[:, 1]) * PPM).astype(int)
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        px, py, z, idx = px[ok], py[ok], pts[ok, 2], idx[ok]
        up = np.abs(nrm[idx, 2]) / (np.linalg.norm(nrm[idx], axis=1) + 1e-12)
        shade = 0.45 + 0.4 * up + 0.15 * np.clip((z - 80) / 30, 0, 1)
        col = np.clip(np.array(q["color"])[None, :] * 1.25 + 0.06, 0, 1) * shade[:, None]
        order = np.argsort(z)
        px, py, z, col = px[order], py[order], z[order], col[order]
        better = z > zbuf[py, px]
        zbuf[py[better], px[better]] = z[better]
        img[py[better], px[better]] = col[better]
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except OSError:
        font = ImageFont.load_default()

    def label(txt, x, y, tx, ty):
        a = ((x - X[0]) * PPM, (Y[1] - y) * PPM)
        b = ((tx - X[0]) * PPM, (Y[1] - ty) * PPM)
        d.line([a, b], fill=(20, 20, 20), width=2)
        d.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], fill=(20, 20, 20))
        box = d.textbbox(b, txt, font=font, anchor="lm" if tx > x else "rm")
        d.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=(255, 255, 255))
        d.text(b, txt, fill=(20, 20, 20), font=font, anchor="lm" if tx > x else "rm")
    label("servo driver board", 44, 8, 58, 50)
    label("six servo sockets (the hub's positions)", 15, -21, 30, -64)
    label("Pi plug and harness", 33, -4, 62, -58)
    label("pack's leads", 4, 2, -30, 62)
    label("third standoff, as a foot (no hole)", 32.5, 22.6, 40, 60)
    label("battery", -45, 0, -70, -62)
    d.text((12, 10), "Snappy v1 + driver board: between the plates, from above (front to the right)", fill=(20, 20, 20), font=font)
    (HERE / "docs").mkdir(exist_ok=True)
    im.save(HERE / "docs" / "board_in_body.png")
    print("wrote", HERE / "docs" / "board_in_body.png", im.size)


if __name__ == "__main__":
    main()
