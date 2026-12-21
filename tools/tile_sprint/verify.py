"""Regression checks for the fable's throw, turn, winner and exported media."""

import argparse
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "out/tile-sprint/banana/fable"


def verify_turn():
    with (
        np.load(ROOT / "race.npz") as replay,
        np.load(ROOT / "monkey.npz") as monkey,
        np.load(ROOT / "crab.npz") as crab,
        np.load(ROOT / "banana.npz") as fruit,
    ):
        h = monkey["xyz"][:, 1]
        s = crab["xyz"][:, 1]
        # In Harambot's body frame the forward direction is negative Y.
        forward = -monkey["rot"][:, 1, :, 1]
        yaw = np.degrees(np.arctan2(forward[:, 1], forward[:, 0]))
        assert np.all(np.diff(replay["tick"]) >= 0) and np.all(
            np.diff(replay["monkey_tick"]) >= 0
        )
        assert np.all(h[249:267, 0] - s[249:267, 0] > 0.35)
        assert h[266, 0] - s[266, 0] > 0.45
        assert np.all(replay["front"][1, 249:267] > replay["front"][0, 249:267])
        assert np.abs(yaw[249:267]).max() < 8
        assert yaw[289] < -120 and np.all(yaw[296:354] < -120)
        assert abs(yaw[400]) < 8
        assert fruit["scale"][234] == 0 and fruit["scale"][240] > 0.9
        assert fruit["xyz"][275, 2] > 0.3 and fruit["xyz"][289, 2] < 0.03
        assert fruit["xyz"][289, 0] < h[289, 0]
        aim = fruit["xyz"][310, :2] - h[310, :2]
        assert forward[310, :2] @ aim / np.linalg.norm(aim) > 0.87
        assert np.ptp(h[312:354, 0]) < 0.015
        assert s[353, 0] - s[327, 0] > 0.16
        crossings = [int(np.flatnonzero(row >= 2)[0]) for row in replay["front"]]
        assert crossings[0] == 459 and crossings[1] > crossings[0]
        print(
            "Torso lead at release (m)",
            round(float(h[266, 0] - s[266, 0]), 3),
            "yaw at release, landing and restart (deg)",
            yaw[[266, 289, 400]].round(1),
            "crossings",
            crossings,
            flush=True,
        )


def probe(path, *args):
    return json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", *args, "-of", "json", str(path)]
        )
    )


def verify_media(path, width, height, count, alpha=False):
    streams = probe(path, "-show_streams")["streams"]
    video = streams[0]
    assert (video["width"], video["height"]) == (width, height)
    assert video["r_frame_rate"] == "30/1" and int(video["nb_frames"]) == count
    assert abs(float(video["duration"]) - count / 30) < 0.00001
    if alpha:
        assert video["profile"] == "4444" and video["pix_fmt"].startswith("yuva")
    else:
        audio = streams[1]
        assert video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
        assert video["color_space"] == "bt709" and audio["codec_name"] == "aac"
        assert audio["channels"] == 2 and audio["sample_rate"] == "48000"
        assert abs(float(audio["duration"]) - count / 30) < 0.002
        assert abs(float(video["start_time"]) - float(audio["start_time"])) < 0.002
    packets = probe(path, "-select_streams", "v", "-show_entries", "packet=pts_time")[
        "packets"
    ]
    times = sorted(float(p["pts_time"]) for p in packets)
    assert len(times) == count and np.allclose(
        times, np.arange(count) / 30, rtol=0, atol=0.000001
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    print(path.name, width, height, count, "frames", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion-only", action="store_true")
    if parser.parse_args().motion_only:
        verify_turn()
        return
    verify_turn()
    for lang in ("EN", "FR", "Clean"):
        for aspect, h in [("X", 1080), ("Vertical", 1920)]:
            verify_media(
                ROOT / f"Banana-Fable-{lang}-{aspect}.mp4",
                1080,
                h,
                540 if lang == "Clean" else 647,
            )
    verify_media(ROOT / "Banana-Toss.mov", 1080, 1080, 60, alpha=True)
    with ZipFile(ROOT / "Banana-Fable-Filming-Kit.zip") as kit:
        assert kit.testzip() is None
        assert {
            "Camera-guide.png",
            "Filming-notes.txt",
            "Banana-Toss.mov",
            "Mix.wav",
            "Race-SFX.wav",
            "Illustrations/Moral-FR-X.png",
            "Illustrations/Moral-EN-Vertical.png",
        } <= set(kit.namelist())
    print("Filming kit passed")


if __name__ == "__main__":
    main()
