# Front Pi on shell posts and the Camera Module 3 Wide nose

2026-11-04, Harambot v1.1 only. This replaces Codex's front carriers and the same day's sled-on-arms version.

The roll servo and the head frame stay at the rear (`NECK_ROLL_Y`). The 60 mm head radius, 3 mm wall, servo
frames and joint ranges are unchanged.

## Layout

- **Pi.** The Raspberry Pi 3 A+ sits just in front of the roll servo (`PI_CORNER`; `PI_TILT` = 25.5° back from
  upright). Its parts side faces the face, with the GPIO header and bonnet at the top. During a roll every neck part
  stays in its own y plane, behind y −3.5. The binding limit is lower down: the neck-yaw servo's yaw × roll sweep
  rises to about z −5 in front of the column. The pose was searched against that sweep, the camera and the shell.
- **Mounting.** The same as the rear Pi before 2026-11-04 (`MicoRobot.front_pi`):
  - The Pi's two lower holes sit on two shell posts, each with an M2x6 from behind the board into an insert.
  - The carrier has two 11 mm posts with an insert at each end. A short M2x6 from behind clamps the Pi's upper
    holes; another from the top clamps the bonnet.
  - The carrier's two side tabs go onto two more shell posts. The posts reach only to the middle of the wall.
- **Camera.** It keeps Codex's lens position and the nose's 33° downward view. It is turned socket-up, so the FPC
  leaves its top edge toward the Pi. The 102 × 67° image stays landscape but comes out upside down: flip it in
  libcamera. Four shell posts round the nose end on the PCB's front at its mounting holes. An M2x6 from the
  camera's back goes into each post (`MicoRobot.nose_camera`).
- **Nose.** The black lip stays 7.8 mm.
- **Ribbon.** The Pi's CSI socket is on its lower edge, right above the camera. A **40 mm** 15-way 1 mm FFC
  (`CSI_LENGTH`) runs from it, down in front of the board's lower edge, into the camera's socket from above.
  - About 36 mm of route, a 10.4 mm minimum bend, no joint crossed.
  - Its width turns a quarter turn on the way: twist it gently, or crease one 45° fold.
  - Contacts are on the same side at both ends, as on the camera's own cable. The exact part, stock and price are
    not checked.

## Assembly

The head is off the robot, with the frame already in the shell.

1. Plug the ribbon into the camera. Screw the camera onto its four posts (flexible driver through the neck
   opening).
2. Screw the Pi's upper holes and the bonnet to the carrier on the bench.
3. Plug the ribbon into the Pi's CSI socket, which is on its lower edge. Set the Pi onto its posts.
4. Drive the Pi's two post screws with a straight driver: their axes leave through the neck opening. Drive the two
   carrier-tab screws with a flexible driver.

A 50 mm ribbon would leave more slack for plugging it in, if 40 mm proves tight.

## Evidence

`.venv/bin/python analysis/verify_front_pi.py` (about 3 min, no design-check runner) passes with no failures.
Results are in `out_front_pi/measurements.json` and `verify.log`; the sections are in
`out_front_pi/sections_before_after.png`.

| Measured | Result |
|---|---|
| Neck sweep, 13 roll × 25 yaw poses | carrier 6.6 mm, Pi 6.4, bonnet 10.3, camera 12.6, ribbon 19.2 |
| Resting overlaps | none |
| Fixings | Pi posts 3.1 mm engagement, carrier tabs 3.5, carrier/bonnet and camera 4.0; room at every pilot floor |
| Drivers | 25 mm straight approach clear for all eight shell screws; Pi post axes exit through the neck opening |
| Ribbon | 1.0 mm to the camera, 0.5 to the Pi, 1.2 to the shell; camera 0.38 mm to the nose lip |

**Head frame.** A black "D" in the plane of the roll horn. The upper half of a ring (`HF_RING_R` 39–45 mm) is
closed by a straight bar through the head's centre. A hub on the horn carries the four J52 horn screws, meets the
ring at the top and meets the bar by a short stem. Three M2x6 run along the roll axis, heads sunk in the frame's
front face, into inserts in short bosses on the shell's back wall. One is at the top and one at each end of the
bar; the side bosses are 14.6° above the neck opening. Engagement is 3.8 mm. The head yaw bracket is black too.

**Head yaw bracket.** A black U under the roll servo: a base under the case and an arm up each end face (one
rounded profile across the case's width), on a column from the neck-yaw horn plate. It screws to the case's bottom
corners only: two on the idler face, and the far one on the drive face (the near one is 11 mm from the roll axis,
too close to the turning horn). The case's top face, with its upper bus socket for the daisy chain from the
neck-yaw servo, stays open. To make room for the drive arm's screw, the head frame's hub is a round disc on the
roll axis (r 10.5), and the "D" sits one plate further back.

On the robot, the frame goes onto the horn with the shell off; the shell then goes on, and the three screws are
driven with a flexible driver (25 mm of straight approach each, the neck at rest). The shell sliding over the
frame is not checked.

Rebuilt: `export_parts.py`, `export_mujoco.py` and `mico.model_builder`, giving **1182.9 g** (the `test_model.py` pin
is updated).

Not done or not checked:
- The shell passing over the frame when it goes onto the head.
- References and policies; the print STEPs in `out_print/step/` are not rebuilt.
- Codex's `analysis/verify_front_head.py` and `out_front_head/` are superseded.

## Screwed-on eyes (2026-11-05; replaces the slide-on eyes)

Each eye is its own print in black and white filaments, standing 2.5 mm proud and following the head's curve.
Print it on supports, since its back is curved and carries two bosses.

To fit it: set an RX-M2x4 insert in each of its two bosses, push the bosses straight into their sockets in the
shell, and drive a DIN 84 M2x6 into each from inside the head. Fit both eyes **before** the camera and the Pi,
which stand in front of the screws.

To remove it: take the Pi and camera out, then the two screws.

Details: `CLAUDE.md`, "Screwed-on eyes".
