# DJ Harambot

Rebuild the 8.05-second vertical edit from the original iPhone recording. Run from the repository root on a Mac with Metal access.

```sh
uv run --script robots/harambot-v1.1/social/dj/render.py /path/to/IMG_6828.MOV
```

The renderer writes `DJ-Harambot-4K.mp4` and `DJ-Harambot-1080p.mp4` to `robots/harambot-v1.1/out_social/dj/`. Use `--output DIR` to choose another folder. Allow about 5 GB of scratch space. Both exports are checked before existing files are replaced.

## Local inputs

- Use the original 483-frame, 60 fps movie with its rotation metadata. The camera landmarks and masks are specific to this take. Its SHA-256 is `d58c4ea549542eccd698497621bf9b7f6fdbd2fcd5b73e1329071a5911fa0c4b`.
- Install the Xcode command line tools, FFmpeg with libx264 and ffprobe, and uv. The script pins its own Python 3.12 dependencies. It also uses macOS afinfo and the system SFNS font.
- The Logic Pro demo window comes from `/Library/Application Support/Logic/Logic Pro X Demosongs/MONTERO.logicx/Alternatives/002/WindowImage.jpg`. Set `DJ_LOGIC_WINDOW` to the absolute path of that 2560 × 1387 file if stored elsewhere.
- The three CAF files below come from `/Library/Audio/Apple Loops/Apple`. Set `DJ_APPLE_LOOPS` to the absolute path of another installation with the same subfolders.

```text
02 Electro House/Deep Shuffle Beat.caf
02 Electro House/Hat Clap Shuffle Topper.caf
09 Disco Funk/Boogie Right Hi-Hat Topper.caf
```

The footage and Apple assets stay local. The scripts do not launch Logic Pro.

## Editing the shot

- `score.py` mixes the 120 BPM cue and calculates per-channel levels. `logic.py` uses those levels and the window controls extracted by `assets.py` to animate the Mac display.
- `features.py`, `camera.py`, `bundle.py` and `refine.py` recover the camera path. `geometry.py` triangulates landmarks. `screen.py` aligns the display to the bezel. The landmark coordinates use a 432 × 768 portrait frame.
- `matte.py` isolates the foreground and packs the masks and camera parameters. `show.mm` runs the three passes in `light.metal` for the club, foreground composite and final grade.
- `encode.sh` streams the master into FFmpeg and scales it for the smaller export. `verify.py` decodes both files and checks timing, audio alignment, duplicate frames, playhead travel and motion in all twelve meters.
