"""Decode the exports, check sync and measure the animation on the tracked display."""

import json
import subprocess

import cv2 as cv
import numpy as np
from scipy import signal
from scipy.io import wavfile


def check_streams(movie, width, reference):
    streams = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", movie])
    )["streams"]
    video, audio = streams
    if (video["codec_name"], video["width"], video["height"], video["avg_frame_rate"]) != (
        "h264",
        width,
        width * 16 // 9,
        "60/1",
    ):
        raise ValueError(f"{movie} has an unexpected video stream")
    if audio["codec_name"] != "aac" or audio["channels"] != 2 or audio["sample_rate"] != "48000":
        raise ValueError(f"{movie} has an unexpected audio stream")
    for stream in streams:
        if float(stream["start_time"]) != 0 or abs(float(stream["duration"]) - 483 / 60) > 0.001:
            raise ValueError(f"Incorrect timing for {stream['codec_type']} in {movie}")
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-xerror", "-i", movie, "-vn", "-f", "s16le", "-"]
    )
    samples = np.frombuffer(raw, "<i2").reshape(-1, 2)[: len(reference)]
    corr = signal.correlate(reference[:, 0].astype(float), samples[:, 0].astype(float))
    offset = int(np.argmax(corr)) - len(samples) + 1
    if abs(offset) >= 8:
        raise ValueError(f"{movie} audio offset is {offset} samples")
    return offset


def display_metrics(frame, corners):
    transform = cv.getPerspectiveTransform(
        np.float32(corners * frame.shape[1] / 432), np.float32([[0, 0], [720, 0], [720, 450], [0, 450]])
    )
    screen = cv.warpPerspective(frame, transform, (720, 450))
    # Measure the green bars, excluding the faders and channel labels.
    green = screen[301:390, :, 1].astype(float) - screen[301:390, :, 2]
    meters = []
    for channel in range(12):
        start = 14 + 0.479 * (120 * channel + 72)
        meters.append(np.clip(green[:, int(start) : int(start + 0.479 * 36)], 0, 200).mean())
    # The playhead is the brightest full-height column in the arrangement.
    white = np.all(screen[94:240, 135:704] > [165, 182, 186], axis=2)
    return meters, int(np.argmax(white.mean(axis=0))) + 135


def verify(movie, width, reference, glass):
    offset = check_streams(movie, width, reference)
    video = cv.VideoCapture(movie)
    index = 0
    meters = []
    cursor = []
    previous = None
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            thumb = cv.resize(frame, (270, 480), interpolation=cv.INTER_AREA)
            if previous is not None and cv.absdiff(thumb, previous).mean() < 0.01:
                raise ValueError(f"Duplicate frame {index} in {movie}")
            previous = thumb
            if 345 <= index < 480:
                bars, mark = display_metrics(frame, glass[index])
                meters.append(bars)
                cursor.append(mark)
            index += 1
    finally:
        video.release()
    if index != 483:
        raise ValueError(f"Decoded {index} frames from {movie}, expected 483")
    if np.min(np.std(meters, axis=0)) < 0.5 or np.median(cursor[-10:]) - np.median(cursor[:10]) < 250:
        raise ValueError(f"Check the playhead and meter animation in {movie}")
    print(f"{movie} passed with {index} frames, {offset} samples of offset and 12 moving meters")


if __name__ == "__main__":
    _, mix = wavfile.read("club.wav")
    glass = np.load("glass.npy")
    verify("DJ-Harambot-4K.mp4", 2160, mix, glass)
    verify("DJ-Harambot-1080p.mp4", 1080, mix, glass)
