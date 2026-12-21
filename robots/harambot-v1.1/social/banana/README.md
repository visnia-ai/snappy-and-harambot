# Harambot and the banana

An 11.4-second square storyboard at 30 fps. The files are generated in `robots/harambot-v1.1/out_social/banana/`.

- `Harambot-Banana.mp4` is the clean 1080 × 1080 edit with synthetic sound effects.
- `Storyboard.html` embeds the movie, seven shot cues, a single-shot loop and frame controls. It works offline.
- `Harambot-Banana.blend` contains the camera and cut markers, Harambot's animated CAD pieces, the workshop and the fruit replacements. The sound is mixed separately in `Foley.wav`.

## Shooting notes

Use the robot's left for the turn. It reads as screen right. Frame the first walk without the fruit and stop with room for him to look into. Start the next take already facing the banana. Its second close-up hides the reset.

| Start (s) | Frame | Picture | Approximate lens height |
| ---: | ---: | --- | ---: |
| 0.00 | 0 | Walk, pause at 2.3 s, turn the head about 50° left | 24–26 cm |
| 3.00 | 90 | Finish the turn in a close-up | 25 cm |
| 4.00 | 120 | Push in on the whole banana | 18–21 cm |
| 4.90 | 147 | Fill the square with the eyes and dip the head | 24 cm |
| 5.47 | 164 | Low, tighter view of the banana | 11 cm |
| 5.87 | 176 | Drop to all fours and dash from left to right | 17–24 cm |
| 9.03 | 271 | Locked shot for the peel and three bites | 29 cm |

The drop is sped up about 1.45× and the all-fours travel about 1.9× in the edit. Start with about a metre between the torso and fruit for the second take. Record the robot's dips and the fruit separately from the same locked camera. Use the same light and a clean plate of the mat. Open the peel at frame 278 and remove a third of the fruit at frames 288, 297 and 306. Keep the final 36 frames on the peel.

The motion comes from two independent flat-floor MuJoCo simulations. The final dips are retimed push-ups. The fruit is an animated Blender prop with no physical contact model. The cut gives a framing and timing reference only. Nothing here operates the robot.

## Rebuild

Run from the repository root with its Python environment, the current Harambot CAD export, the three local Studio policies, Blender 5 and FFmpeg with libx264. No network access is needed.

```sh
film=robots/harambot-v1.1/social/banana
.venv/bin/python "$film/motion.py"
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 --python "$film/render.py" -- --save
.venv/bin/python "$film/finish.py"
```

For a quick proof use `-- --size 540 --samples 5 --frames 15 85 105 130 153 170 191 251 268 285 297 320` on the Blender command. The proofs go into a separate folder. Use `--cpu` for machines without Metal. The editable file is saved before the frame render when `--save` is present.

`motion.py` reads `mico-mujoco/runs/studio_policies.json`. This cut used `walk_lift2m_sym_20261203`, `knuckle_walk_fitted_delay_20261211` and `pushup_clockless_20261212`. The two raw 50 Hz takes and policy names are in `takes.npz`. To preserve the exact blocking after policy changes, keep `motion.npz` and skip the first command. The per-frame lens and camera positions are in `camera.csv` in metres.

## iPhone contours

To rebuild **Film → Banana** after changing the animation, use the saved scene and matching motion file. From the repository root run

```sh
robot=robots/harambot-v1.1
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --disable-autoexec "$robot/out_social/banana/Harambot-Banana.blend" --python-exit-code 1 --python "$robot/social/banana/masks.py"
uv run --offline --script "$robot/social/banana/contours.py"
```

The first command uses the animated camera to render visible object masks in `out_ios/film/banana/masks`. The second uses the locally cached OpenCV and NumPy packages, verifies shot coverage and silhouette overlap, and writes the bundled `ios/Harambot/BananaContours.json`. Frame coordinates cover the central 1080 × 1080 crop. Each frame carries milliseconds from that shot’s original simulation start.
