# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy==2.5.4",
#     "scipy==1.18.1",
#     "opencv-python-headless==5.1.0.95",
#     "pillow==12.2.0",
# ]
# ///
"""Rebuild both 60 fps DJ Harambot edits from the original IMG_6828.MOV."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import assets

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parents[1] / "out_social" / "dj"
OUTPUTS = ("DJ-Harambot-4K.mp4", "DJ-Harambot-1080p.mp4")


def preflight(source):
    missing = [exe for exe in ("ffmpeg", "ffprobe", "afinfo", "clang++") if not shutil.which(exe)]
    missing.extend(
        str(p) for p in (source, assets.WINDOW, assets.FONT, *assets.SAMPLES.values()) if not p.is_file()
    )
    if missing:
        raise SystemExit("Missing tools or inputs\n" + "\n".join(missing))
    assets.logic_controls()
    stream = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", source]
        )
    )["streams"][0]
    if (stream["width"], stream["height"], stream.get("nb_frames"), stream["avg_frame_rate"]) != (
        3840,
        2160,
        "483",
        "60/1",
    ):
        raise SystemExit("The camera solve requires the original 483-frame, 60 fps IMG_6828.MOV.")


def build(source, work):
    # All stages run in an empty scratch folder, including spawned matte workers.
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

    def run(*cmd):
        subprocess.run(cmd, cwd=work, env=env, check=True)

    def stage(name):
        print(f"Running {name}", flush=True)
        run(sys.executable, HERE / name)

    (work / "light.metal").symlink_to(HERE / "light.metal")
    print("Compiling and checking the Metal renderer", flush=True)
    run(
        "clang++",
        "-O3",
        "-std=c++17",
        "-fobjc-arc",
        f"-fmodules-cache-path={work}/modules",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        HERE / "show.mm",
        "-o",
        "show",
    )
    run("./show")
    stage("score.py")
    stage("logic.py")
    (work / "f").mkdir()
    run(
        "ffmpeg",
        "-v",
        "error",
        "-i",
        source,
        "-an",
        "-filter_complex",
        "[0:v]scale=864:1536:flags=lanczos:in_color_matrix=bt709:out_color_matrix=bt601,format=yuvj444p",
        "-start_number",
        "0",
        "-q:v",
        "1",
        "-fps_mode",
        "passthrough",
        "f/%03d.jpg",
    )
    for step in ("features.py", "camera.py", "bundle.py", "refine.py", "screen.py", "matte.py"):
        stage(step)
    run("bash", HERE / "encode.sh", source)
    stage("verify.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path, help="Original IMG_6828.MOV with its rotation metadata")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Directory for both MP4s")
    args = parser.parse_args()
    source = args.movie.resolve()
    out = args.output.resolve()
    if source in (out / name for name in OUTPUTS):
        parser.error("Choose an output directory that keeps the source separate.")
    preflight(source)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="render-", dir=out) as folder:
        work = Path(folder)
        build(source, work)
        # Keep previous exports until both new files pass verification.
        for name in OUTPUTS:
            (work / name).replace(out / name)
            print(out / name)


if __name__ == "__main__":
    main()
