# Tile Sprint

## The Monkey & the Crab

The English cut pairs Harambot on the left with Snappy on the right. The original drawing and icons live in `fable.svg` and `items.svg`. The closing page credits La Fontaine and gives his fable a new punchline.

Start with **Render locally** and **Banana Run** below, keeping the same Python environment and shell variables. The illustrated cut needs `rsvg-convert` from librsvg and the macOS Baskerville font. The turn pass supplies the walking-policy turn, claw close-up and throw. The pickup pass gives Harambot the quicker start, repositions the lanes and adds 43 frames. The countdown and throw reuse unlettered frames with the same horizontal reflection as the Blender rig. The pickup scene supplies both the start of the race and the full chase from the landing through the winner shot.

```bash
"$PY" "$DIR/turn.py"
"$BLENDER" -b --factory-startup --python-exit-code 1 --python "$DIR/shoot.py" -- --fable --start 224 --end 285 --samples 4 --save
SCENE=out/tile-sprint/banana/fable/Tile-Sprint.blend
"$BLENDER" -b "$SCENE" -s 224 -e 285 --python-exit-code 1 --python "$DIR/matte.py"
"$BLENDER" -b "$SCENE" --python-exit-code 1 --python "$DIR/toss.py" -- --side
"$PY" "$DIR/pickup_timeline.py"
"$BLENDER" -b --factory-startup --python-exit-code 1 --python "$DIR/shoot.py" -- --pickup --start 72 --end 266 --samples 4 --save
SCENE=out/tile-sprint/banana/fable/arcade/Tile-Sprint.blend
"$BLENDER" -b "$SCENE" -s 72 -e 266 --python-exit-code 1 --python "$DIR/matte.py"
"$BLENDER" -b --factory-startup --python-exit-code 1 --python "$DIR/shoot.py" -- --pickup --start 329 --end 582 --samples 4 --save
"$BLENDER" -b "$SCENE" -s 329 -e 582 --python-exit-code 1 --python "$DIR/matte.py"
"$PY" "$DIR/fable_sound.py"
"$PY" "$DIR/fable.py"
"$PY" "$DIR/fable_kit.py"
"$PY" "$DIR/verify.py"
```

The exports are in `out/tile-sprint/the-monkey-and-the-crab/`. The square and vertical English cuts last exactly 23 seconds at 30 fps. The two clean filming references omit the overlays and end page. The filming kit contains transparent ProRes 4444 clips for the box, both versions of the reel and the throw. It also includes start and finish artwork, a shot list, audio, illustrated end cards and the annotated `Finish-reference.png`. Only a strip of finish tape is needed on the black tiles.

Harambot steps back about 16 cm to inspect the fruit. For the live shoot, pause him with his torso about 50 cm short of the finish. Turn him back towards the line when Snappy's leading claw is about 20 cm from the stripe. At Snappy's first touch aim for 30–35 cm of clear floor between the tape and Harambot's nearest part, roughly half a 60 cm tile. Adjust the pause to the real gaits. The side and overhead cameras keep both racers in view through the finish.

| Frame | Cue |
| --- | --- |
| 72 | Harambot starts on the left |
| 78 | Snappy sets off on the right |
| 148 | The floating box appears in Snappy’s lane |
| 220 | Snappy reaches the box |
| 227 | Prize reel spins |
| 259 | Banana selected |
| 278 | Whole banana appears in the claw |
| 309 | Release with Harambot ahead by about half a metre |
| 332 | Banana lands behind Harambot |
| 383 | Snappy passes while Harambot is looking down |
| 502 | Snappy crosses with a 33 cm lead in the simulation |
| 559 | Harambot crosses in the background |
| 573 | Page turn |

Neither racer collects a speed boost in this cut. The two flat-ground MuJoCo replays are independently paced for the edit. Harambot’s turn uses the walk controller with an animated gaze. Snappy’s grip and the throw are storyboard animation. The timing and race outcome are specific to this simulation.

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
