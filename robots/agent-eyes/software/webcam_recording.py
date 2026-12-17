"""Record a Mac webcam locally and put the glasses' view in the corner."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path


FFMPEG = ("ffmpeg", "-hide_banner", "-loglevel", "error")


def _webcam_timing(path: Path) -> tuple[float, float] | None:
    """Get the first frame's offset and the playback duration from the raw MKV."""
    if not path.is_file():
        return None
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
             "-show_entries", "packet=pts_time:format=duration", "-of", "json", str(path)],
            check=True, capture_output=True, text=True, timeout=5,
        )
        info = json.loads(result.stdout)
        start = float(info["packets"][0]["pts_time"])
        duration = float(info["format"]["duration"]) - start
    except (IndexError, KeyError, ValueError, OSError, subprocess.SubprocessError):
        return None
    if not (math.isfinite(start) and math.isfinite(duration) and start >= 0 and duration > 0):
        return None
    return start, duration


class WebcamRecording:
    """Capture video only, with the same clock origin as the glasses and audio tracks."""

    def __init__(self, folder: Path, device: str, t0: float, log=print):
        self.path = folder / "webcam.mkv"
        self.log = log
        self.process: subprocess.Popen | None = None
        if not device or ":" in device:
            log("webcam: use a video device name or index")
            return
        try:
            # Keep the time until the first frame in the MKV's timestamps. The camera may take
            # a moment to open, so starting both processes together does not align their footage.
            self.process = subprocess.Popen(
                [*FFMPEG, "-y", "-copyts", "-use_wallclock_as_timestamps", "1", "-f", "avfoundation",
                 "-framerate", "30", "-i", f"{device}:none", "-vf", f"setpts=PTS-{t0:.6f}/TB",
                 "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
                 "-fps_mode", "vfr", "-enc_time_base", "1:1000", "-avoid_negative_ts", "disabled", str(self.path)],
                stdin=subprocess.PIPE, start_new_session=True,
            )
        except OSError as error:
            log(f"webcam: could not start FFmpeg: {error}")

    def request_stop(self) -> None:
        """Ask FFmpeg to stop recording and finalize the container without waiting."""
        process = self.process
        if process is None or process.stdin.closed:
            return
        try:
            with process.stdin as stdin:
                if process.poll() is None:
                    stdin.write(b"q\n")
        except BrokenPipeError:
            pass

    def finish(self) -> bool:
        """Wait for the camera file to close and check that it contains footage."""
        self.request_stop()
        process, self.process = self.process, None
        if process is None:
            return False
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if _webcam_timing(self.path) is None:
            self.log("webcam: no usable footage. Check the camera, macOS permission and FFprobe installation.")
            return False
        return True


def compose_webcam(folder: Path, log=print) -> Path | None:
    """Export the webcam as the main shot with the glasses video and session audio aligned to it."""
    webcam = folder / "webcam.mkv"
    glasses = folder / "pov.mkv"
    audio = folder / "audio.wav"
    timing = _webcam_timing(webcam)
    if timing is None or not glasses.is_file() or not audio.is_file():
        log("webcam: export needs usable webcam footage, glasses footage and the session audio mix")
        return None
    start, duration = timing

    # The webcam starts playback at zero. Keep the POV PTS relative to that first frame so
    # overlay can use the most recent POV frame, including one just before playback starts.
    filters = (
        "[0:v]setpts=PTS-STARTPTS,scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1[webcam];"
        f"[1:v]setpts=PTS-STARTPTS-{start:.6f}/TB,scale=384:-2,pad=iw+8:ih+8:4:4:white,setsar=1[pov];"
        "[webcam][pov]overlay=W-w-24:H-h-24:eof_action=pass:repeatlast=0[video];"
        f"[2:a]atrim=start={start:.6f},asetpts=PTS-STARTPTS,"
        f"apad=packet_size=1024:whole_dur={duration:.6f},atrim=duration={duration:.6f}[audio]"
    )
    out = folder / "demo_webcam.mp4"
    try:
        with tempfile.TemporaryDirectory(prefix=".webcam-export-", dir=folder) as tmp:
            rendered = Path(tmp) / out.name
            subprocess.run(
                [*FFMPEG, "-nostdin", "-i", str(webcam), "-i", str(glasses), "-i", str(audio),
                 "-filter_complex", filters, "-map", "[video]", "-map", "[audio]", "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-fps_mode", "vfr",
                 "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(rendered)],
                check=True,
            )
            rendered.replace(out)
    except (OSError, subprocess.CalledProcessError):
        log("webcam: could not export the picture-in-picture video")
        return None
    log(f"webcam and glasses demo: {out}")
    return out
