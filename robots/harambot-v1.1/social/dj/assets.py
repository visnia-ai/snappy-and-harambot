"""Read local source frames, Logic Pro window controls and three Apple Loops."""

import os
import re
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.io import wavfile

LOOPS = Path(os.environ.get("DJ_APPLE_LOOPS", "/Library/Audio/Apple Loops/Apple"))
WINDOW = Path(
    os.environ.get(
        "DJ_LOGIC_WINDOW",
        "/Library/Application Support/Logic/Logic Pro X Demosongs/"
        "MONTERO.logicx/Alternatives/002/WindowImage.jpg",
    )
)
FONT = Path("/System/Library/Fonts/SFNS.ttf")
SAMPLES = {
    "Deep Shuffle Beat": LOOPS / "02 Electro House/Deep Shuffle Beat.caf",
    "Hat Clap Shuffle Topper": LOOPS / "02 Electro House/Hat Clap Shuffle Topper.caf",
    "Boogie Right Hi-Hat Topper": LOOPS / "09 Disco Funk/Boogie Right Hi-Hat Topper.caf",
}


def frame(index, mode=cv.IMREAD_COLOR):
    path = f"f/{index:03d}.jpg"
    image = cv.imread(path, mode)
    if image is None or image.shape[:2] != (1536, 864):
        raise ValueError(f"Expected an 864 x 1536 tracking image at {path}")
    return image


def logic_controls():
    image = cv.imread(str(WINDOW))
    if image is None or image.shape[:2] != (1387, 2560):
        raise ValueError(f"Expected the 2560 x 1387 Logic demo preview at {WINDOW}")
    preview = Image.fromarray(cv.cvtColor(image, cv.COLOR_BGR2RGB))
    return (
        preview.crop((0, 0, 2560, 133)),
        preview.crop((0, 695, 230, 1387)),
        preview.crop((0, 130, 602, 1387)),
    )


def read_loop(name):
    """Use Core Audio's CAF packet counts to discard AAC priming and padding."""
    path = SAMPLES[name]
    info = subprocess.check_output(["afinfo", path], text=True)
    match = re.search(r"audio (\d+) valid frames \+ (\d+) priming", info)
    if not match:
        raise ValueError(f"Could not read the sample count and priming for {path}")
    length, skip = map(int, match.groups())
    out = Path(name + ".wav")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-af",
            f"atrim=start_sample={skip}:end_sample={skip + length}",
            out,
        ],
        check=True,
    )
    sr, samples = wavfile.read(out)
    if sr != 44100 or len(samples) != length:
        raise ValueError(f"Unexpected sample rate or length in {path}")
    if samples.ndim == 1:
        samples = np.stack([samples, samples], axis=1)
    return samples / 32768
