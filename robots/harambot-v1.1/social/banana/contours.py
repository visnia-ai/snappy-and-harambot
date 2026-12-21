# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.4", "opencv-python-headless==5.1.0.95"]
# ///
"""Trace the visible layers of the square storyboard into the iPhone's framing guide."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MASKS = ROOT / "out_ios/film/banana/masks"
OUTPUT = ROOT / "ios/Harambot/BananaContours.json"


def rings(mask, *, minimum=90, tolerance=1.3, external=False):
    mode = cv2.RETR_EXTERNAL if external else cv2.RETR_LIST
    paths, _ = cv2.findContours(mask.astype("uint8"), mode, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for path in paths:
        if cv2.contourArea(path) >= minimum:
            polygon = cv2.approxPolyDP(path, tolerance, True)
            if len(polygon) >= 3:
                result.append(polygon.ravel().tolist())
    return result


def score(mask, paths):
    traced = np.zeros(mask.shape, dtype="uint8")
    cv2.fillPoly(traced, [np.asarray(p, dtype="int32").reshape(-1, 2) for p in paths], 1)
    return float((mask & traced).sum() / (mask | traced).sum())


def main():
    motion = np.load(ROOT / "out_social/banana/motion.npz")
    times, cuts = motion["times"], motion["cuts"].tolist()
    fps = int(motion["fps"])
    assert fps == 30 and cuts == [0, 90, 120, 147, 164, 176, 271] and len(times) == 342
    frames, scores = [], {"body": [], "peel": [], "pulp": []}
    for n, tick in enumerate(times):
        image = cv2.imread(str(MASKS / f"mask{n:04d}.png"))
        assert image is not None and image.shape == (1080, 1080, 3), n
        b, g, r = (c > 127 for c in cv2.split(image))
        body = r | (g & ~b)
        peel = b & ~r & ~g
        pulp = b & g & ~r
        start = max(k for k in cuts if k <= n)
        # Preserve source seconds (50 Hz policies) as well as the 30 fps edit clock.
        frame = {"ms": round((tick - times[start]) * 20)}
        for name, mask in (("body", body), ("peel", peel), ("pulp", pulp)):
            frame[name] = rings(mask)
            if mask.sum() > 5000:
                scores[name].append(score(mask, frame[name]))
        # White inserts trace both eyes and the pupils. Ignore tiny screw holes and crumbs.
        frame["face"] = rings(g & ~b & ~r, minimum=50) + rings(b & r, minimum=48, external=True)
        assert bool(frame["body"]) == (start not in (120, 164)), n
        assert bool(frame["pulp"]) == (278 <= n < 306), n
        if start in (120, 164, 271) or 265 <= n < 271:
            assert frame["peel"], n
        if start in (90, 147):
            assert frame["face"], n
        frames.append(frame)
    for name, values in scores.items():
        print(
            name,
            len(values),
            "masks over 5000 px, min/mean IoU",
            round(min(values), 4),
            round(np.mean(values), 4),
        )
        assert min(values) > 0.95
    print("First visible banana in dash", next(i for i in range(176, 271) if frames[i]["peel"]))
    data = {"fps": fps, "cuts": cuts, "frames": frames}
    OUTPUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
