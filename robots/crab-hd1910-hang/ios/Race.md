# The Monkey & the Crab · Build 28

Use Film → Race · Snappy + Harambot. The private phone integration expects a Snappy server with race_throw, timed Walk and Carry · long step, and Harambot’s paired protocol 3 service with walk enabled. Preview works offline. Select 22 takes for individual shots with moving camera outlines. Preview the move and reset before shooting. Video only leaves the robots alone. The two master runs remain available for continuous coverage.

## Standalone shots

| Shot | Action |
| --- | --- |
| 01–03 | Portrait walk or Harambot glance |
| 04–07 | Launch and lead |
| 08–11 | Empty approach or offer and automatic withdrawal. Keep hands clear. |
| 12 | Split reveal, or loaded half only from stationary Carry |
| 13–14 | Each runs a real throw from loaded Carry. Use Video only for a second angle without a second throw. |
| 15–16 | Harambot reacts and retreats. Film the landing separately. |
| 17–22 | Pass, reaction, chase, finish and winner |

For 12 The reveal, start from claws-down Hold and keep Harambot in Stand. Lock the camera. Tap Record 12A + 12B. Wait for the first recording to save and for the placement prompt. Rest the soft prop in the offered claw, clear hands and tap Close claw. Use Open claw to reposition and retry before lifting. Keep the camera fixed. Tap Record 12B once the prop is secure. The camera gets 1.2 seconds of closed claw before lift. Snappy walks briefly and remains loaded. Select 13 separately. For a retake from loaded Carry only the second half runs.

In post align Roulette-X.mov or Roulette-Vertical.mov with frame 227. At frame 278 cut from the empty claw to the loaded one as the prize arrives. Align on Snappy’s shell and match the claw using the overlay to hide the pose change. No automatic compositing or pickup.

## Master runs

## Shooting

1. Place the robots facing the finish, Harambot on camera left and Snappy on camera right, about 60 cm between centres. The supplied kit uses a 2 m straight. Choose 3 m for the longer course. Leave runway past the stripe. Use an empty landing area between the lanes and a soft 90–115 g prop. Film the catch, real fruit and full look-back separately.
2. Start Snappy in owned claws-down Hold. Connect Harambot and establish Stand. Do not prepare DJ hover. Select Track or High, try Preview, then Reset. Keep the centre square clear for a square edit. Tap the inset to enlarge the reference. The dashed crop and outlines exist only on screen. Get two seconds of clean floor before each setup.
3. Record + start both starts the camera before motion. Harambot gets a 0.2 s lead in requested motion. Take 1 closes when both have stopped and the claw is offered. Wait for save confirmation. The screen advances to the second framing. Place the prop, remove hands, verify clearance and tap Close claw. Reopen if necessary. After checking grip and the landing zone, tap Record take 2 + throw.
4. Take 2 starts after lift and stationary Carry are confirmed. Keep both lanes in view. Snappy walks, throws, returns down and sprints. Harambot dips its head after the release cue, steps back, pauses and follows. The app brakes the pair and saves the second take. Use Takes to review or share. To shoot take 2 independently start with an already loaded, centred Carry owned by the same session. This path does not grip again.
5. Interruptions cancel the run. Check torque and pose on both robots before retrying. Reconnecting does not resume a take. Harambot torque remains unknown after a lost connection until verified. Support before release.

## Timing

The kit's edit uses 30 fps. Align the first trace of release with frame 309, the throw overlay with 292, and its landing with 332. Box contact is frame 220, the draw starts at 227, the loaded match cut is 278, the pass is 383 and the overhead finish is 502. These are editing cues. The live guides estimate positions from time. No sensor measures finish, prop flight or ground clearance.

## Replay

From this directory, compile the independent sequence and synthetic feedback test using Swift.

```sh
swiftc Snappy/Race.swift Tests/RaceReplay.swift -o /tmp/snappy-race-replay
/tmp/snappy-race-replay
```

The portable sequence and replay alone do not control hardware. They omit the private camera assets, phone integration and robot runtime.
