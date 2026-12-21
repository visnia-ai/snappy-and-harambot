# Tile Sprint

## Banana Fable

Snappy plays the tortoise and Harambot plays the hare. This cut adapts Jean de La Fontaine’s *Le Lièvre et la Tortue*, book VI, fable X. The original drawing in `fable.svg` supplies the two race badges and the closing illustration. The English ending revises “steady” to “sneaky”. The French ending revises “partir” to “lancer”. Both corrections are jokes for the film.

The original race, Banana Run and Banana Fable are separate cuts. To reproduce them from scratch, follow **Render locally** below first, then **Banana Run**, then the commands here. Use the same shell variables throughout. In addition to the base setup, the illustrated cut needs `rsvg-convert` from librsvg and the macOS Baskerville font. The renderer reuses frames 0–200 from the original race and 480–539 from Banana Run. The new camera, throw, turn and approach are in frames 201–479.

```bash
"$PY" "$DIR/turn.py"
"$PY" "$DIR/fable_sound.py"
"$BLENDER" -b --factory-startup --python-exit-code 1 --python "$DIR/shoot.py" -- --fable --start 201 --end 479 --samples 4 --save
SCENE=out/tile-sprint/banana/fable/Tile-Sprint.blend
"$BLENDER" -b "$SCENE" -s 201 -e 479 --python-exit-code 1 --python "$DIR/matte.py"
"$BLENDER" -b "$SCENE" --python-exit-code 1 --python "$DIR/toss.py" -- --side
"$PY" "$DIR/fable.py"
"$PY" "$DIR/fable_kit.py"
"$PY" "$DIR/verify.py"
```

In `out/tile-sprint/banana/fable/`, the English and French exports are each 647 frames at 30 fps. For each language `X` is square and `Vertical` is 9:16. The two clean filming references end with the 540-frame live-action plan, before the illustrated page. The filming kit includes a camera guide, cast badges, both illustrated endings, audio mixes, floor overlays and a new side-view toss. Its first frame aligns with frame 249 in this edit. Release and landing are frames 17 and 40 of the transparent clip.

Harambot’s new MuJoCo replay uses the walk controller to turn back after release, pause, then turn towards the finish. `turn.py` paces the two takes independently and poses the head and arms for the reaction. The fruit and grip are animated. At frame 266, Harambot’s torso is about 52 cm ahead of Snappy’s base. At frame 289 the banana lands behind him. The timing, controller commands and finishing margin are specific to this simulated story, with no physical robot validation.

## Banana Run

The second cut adds a whole banana, Snappy's throw and Harambot's double take. It runs 18 seconds at 30 fps. The first 224 frames come from the original render below. The new scene uses separate replay clocks, so Harambot can pause with both feet planted while Snappy passes. The clocks converge again at the approach to the tape. The throw, finger grip and reaction poses are keyframed over the walks using MuJoCo forward kinematics. They are storyboard animation. The prop follows a ballistic arc and two damped bounces. There is no hardware command or simulated grip force.

After building the original cut and its floor art, use the same shell variables and Python environment as below.

```bash
"$PY" "$DIR/trick.py"
"$PY" "$DIR/trick_sound.py"
"$BLENDER" -b --factory-startup --python-exit-code 1 --python "$DIR/shoot.py" -- --banana --start 224 --samples 5 --save
SCENE=out/tile-sprint/banana/Tile-Sprint.blend
"$BLENDER" -b "$SCENE" -s 224 --python-exit-code 1 --python "$DIR/matte.py"
"$BLENDER" -b "$SCENE" --python-exit-code 1 --python "$DIR/toss.py"
"$PY" "$DIR/finish.py" --banana
"$PY" "$DIR/board.py" --banana
"$PY" "$DIR/kit.py"
```

In `out/tile-sprint/banana/`, the square and vertical MP4s have matching clean copies. The clean versions keep the banana. The filming kit includes the camera guide, two stereo mixes, the floor graphics and a fixed-camera ProRes 4444 toss with alpha. Align toss frame 7 to the claw release and frame 30 to the first landing. See `Filming-notes.txt` for the other cues.

## Original race

A 13.6 second simulation storyboard for Snappy v1 and Harambot v1.1. The room has dark tiles and a single 48 mm strip of tape. All start markings, boost arrows, finish checks and race graphics go on in post. The robot meshes occlude the floor art through a separate ID pass.

## Staging

The robots face the finish from 2 m away, with their centres 60 cm apart. The grid view puts Snappy on the left. Align their foremost parts and allow space past the tape. Shoot a wide continuous take first, then pick up individual angles. Keep the centre square clear in the vertical frame for both exports. Record a couple of seconds without robots at each angle to help track the floor.

The speed changes are choreographed. Each robot runs its own flat-ground MuJoCo simulation with its walking policy. The two takes are aligned once by rigid transforms. The trajectories retain their lateral drift. There is no robot-to-robot contact simulation. The result is a story beat and makes no prediction about actual hardware.

The main straight plays at 2× until the overhead shot. The clock ramps down, holds the first crossing for eight frames and resumes. The finish is judged by the foremost vertex of each animated CAD assembly. Changing the motion may also change the winner. The timeline asserts the expected outcome because the final shot and lettering feature Snappy.

| Frame at 30 fps | Action |
| --- | --- |
| 0, 24, 48 | Grid, Snappy blink and Harambot glance |
| 72 | Launch |
| 152 | Blue boost under Harambot |
| 207 | Red boost under Snappy |
| 303 | Overhead camera |
| 327 | Photo finish |
| 348 | Winner shot |

## Render locally

Run from the repository root with the usual CAD exports, simulation environments and trained weights present. This cut used Snappy's `crab-hang3-walk-stride13-7v4-s0` and Harambot's `walk_lift2m_sym_20261203`. Harambot resolves the walk entry in the local Studio configuration. Each take stores its actual run name. The Blender pass reuses the Harambot banana short's `workshop.py` mesh importer.

Use Blender 5, FFmpeg with libx264 and ProRes, and the workspace Python with NumPy, SciPy, Pillow and OpenCV. The graphics pass uses the macOS supplemental Arial fonts. Expose `cv2` on the Python path if it lives outside the workspace environment.

```bash
PY=.venv/bin/python
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
DIR=tools/tile_sprint
"$PY" "$DIR/motion.py"
"$PY" "$DIR/timeline.py"
"$PY" "$DIR/sound.py"
"$BLENDER" -b --factory-startup --python-exit-code 1 --python "$DIR/shoot.py" -- --save
"$BLENDER" -b out/tile-sprint/Tile-Sprint.blend --python-exit-code 1 --python "$DIR/matte.py"
"$PY" "$DIR/finish.py"
"$PY" "$DIR/board.py"
"$PY" "$DIR/post.py"
```

For fast checks pass `--test 8 38 53 89 128 152 188 214 270 293 327 372 --width 396 --samples 3` after the Blender script separator. Use `--cpu` on systems without Metal. The full render produces 408 frames from 0 to 407. After the scene has been saved, the matte pass can run while Cycles finishes. Once the mattes and audio are ready, `finish.py --follow` can encode completed frames as they appear.

## Files in `out/tile-sprint/`

- `Snappy-vs-Harambot-X.mp4` and `Snappy-vs-Harambot-Vertical.mp4` contain the full race. The two `Clean` versions use identical timing and audio and omit all overlays.
- `Camera-guide.png` is the shot list without graphics. Its times are the start of each edit.
- `Floor-art.zip` contains transparent PNGs, two looping ProRes 4444 boost clips and instructions for attaching each graphic to the real floor.
- `Race-SFX.wav` keeps the event cues including the victory sting. `Mix.wav` adds the rhythm track. All sounds are synthesized here.
- `Tile-Sprint.blend` contains the keyframed robots, room and camera with shot markers. The soundtrack and graphics are separate.
