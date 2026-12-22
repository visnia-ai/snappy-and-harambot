# The Monkey & the Crab · Build 35

Use **Film → Race · Snappy + Harambot → Race shots**. The same 22 shots and both continuous camera angles are available. The list identifies each sprint. Preview works offline. Video only leaves the robots alone.

The paired sequence starts with ordinary Walk, offers the claw and pauses for the prop. After confirmed lift, Carry and throw, Snappy waits for its Pi to report a completed return to claws-down Hold. It then requests the dedicated `race-traction-v1` profile. The Pi must advertise the exact profile at 100% policy drive. A missing or mismatched profile prevents the sprint. The signed phone app alone cannot add the gait to Snappy.

For continuous takes, the percentage sets the launch speed. After the launch the approach uses 40% to reduce the change of heading before pickup. The screen shows both values when they differ. Start with the default 40%. Traction always gets full forward, zero side and zero turn. Manual Walk remains omnidirectional.

## 3 m straight

Open **Film → Race · Snappy + Harambot → Race shots → 3 m straight · Snappy only**. This opens a Timed take. Selecting the shot starts neither the camera nor either robot. The same preset appears in **Film → Timed → Performances**.

Line Snappy up square to the lane in claws-down Hold. Leave clear space beyond the finish. **Record + run** starts recording, counts down and requests 10.84 seconds of Traction. The phone waits for the sprint profile and holds the stick centred for at least 0.42 s, then sends full forward with zero side and zero turn. The Pi handles braking and return to Hold. The phone continues recording through the return. Harambot stays out of this shot.

In simulation the body travelled up to about 23 cm past the stripe before settling on this solo preset. Leave additional space for the limbs and variations in speed. The paired 3 m run includes the approach and handoff, so its sprint is shorter.

## Recovering control

Race opens on **01 Grid**. The optional two-part runs sit below the 22 individual shots. If the camera finishes at the handoff, the app verifies the specific movie file before continuing.

On the Race screen, **Offer empty claw** starts from claws-down Hold. With an empty, open claw and hands clear, choose **Claws down** to withdraw. The same control can recover a recognised open offer interrupted by Hold. Keep Harambot connected. If the phone is monitoring, take control of Snappy first.

Paired runs require Harambot's phone service to advertise `race_walk`. Older DJ services close the connection on the first walk command. Preview works independently. An interruption cancels the take. Reconnection sends neutral commands and never restarts motion.

Stay in Film when Snappy reconnects. If telemetry confirms Hold, choose **Take control of Snappy · keep Hold** and wait for confirmation. If torque is off, use **Slide to arm Snappy** and check the pose before starting a new take. Harambot can remain connected.

## Standalone shots

| Shot | Action |
| --- | --- |
| 01–03 | Portrait walk or Harambot glance |
| 04–07 | Launch and lead |
| 08–11 | Empty approach or offer and automatic withdrawal. Keep hands clear. |
| 12 | Split reveal, or loaded half only from stationary Carry |
| 13–14 | Each runs a real throw from loaded Carry. Use Video only for a second angle without a second throw. |
| 15–16 | Harambot reacts and retreats. Film the landing separately. |
| 17 | Traction pass, 2.10 s. Harambot stays in Stand. |
| 18 | Harambot reacts while Snappy stays still. |
| 19–20 | Traction chase, 2.72 s, with Harambot walking. |
| 21 | Traction finish, 1.76 s. Harambot continues after Snappy brakes. |
| 22 | Winner portrait at the original slow speed. |

For 12 The reveal, start from claws-down Hold and keep Harambot in Stand. Lock the camera. Tap Record 12A + 12B. Wait for the first recording to save and for the placement prompt. Rest the soft prop in the offered claw, clear hands and tap Close claw. Use Open claw to reposition and retry before lifting. Keep the camera fixed. Tap Record 12B once the prop is secure. The camera gets 1.2 seconds of closed claw before lift. Snappy walks briefly and remains loaded. Select 13 separately. For a retake from loaded Carry only the second half runs.

In post align Roulette-X.mov or Roulette-Vertical.mov with frame 227. At frame 278 cut from the empty claw to the loaded one as the prize arrives. Align on Snappy’s shell and match the claw using the overlay to hide the pose change. No automatic compositing or pickup.

## Master runs

The sprint timer starts after entry and includes the centred stick interval. The continuous run uses 4.00 s for the 2 m kit or 7.24 s for the 3 m course. Its throw aims the right claw about 3.4° farther out and opens it one 20 ms frame later to help the right middle leg clear the landing. Shots 13–14 retain the original throw and stop in Hold. In a recorded run the sprint guide follows the first forward command. Preview and camera-only mode use estimated timing.

1. Place Harambot on camera left and Snappy on camera right, about 60 cm between centres. Aim Snappy straight. In separate simulations Harambot drifted toward Snappy. For a continuous start, try aiming Harambot slightly away from Snappy, 4° on the 2 m kit or 6° on the 3 m course. Check this on your floor before filming together. Leave runway past the stripe. Use an empty landing area and a soft 90–115 g prop. Film the catch, real fruit and full look-back separately.
2. Start Snappy in owned claws-down Hold. Connect Harambot and establish Stand. Do not prepare DJ hover. Select Track or High, try Preview, then Reset. Keep the centre square clear for a square edit. Tap the inset to enlarge the reference. The dashed crop and outlines exist only on screen. Get two seconds of clean floor before each setup.
3. Record + start both starts the camera before motion. Harambot gets a 0.2 s lead in requested motion. Take 1 closes when both have stopped and the claw is offered. Wait for save confirmation. The screen advances to the second framing. Place the prop, remove hands, verify clearance and tap Close claw. Reopen if necessary. After checking grip and the landing zone, tap Record take 2 + throw.
4. Take 2 starts after lift and stationary Carry are confirmed. Keep both lanes in view. Snappy walks, throws, returns down and sprints. Harambot dips its head after the release cue, steps back, pauses and follows. The app brakes the pair and saves the second take. Use Saved to review or share. To shoot take 2 independently start with an already loaded, centred Carry owned by the same session. This path does not grip again.
5. Interruptions cancel the run. Check torque and pose on both robots before retrying. Reconnecting does not resume a take. Harambot torque remains unknown after a lost connection until verified. Support before release.

## Timing

The kit's edit uses 30 fps. Align the first trace of release with frame 309, the throw overlay with 292, and its landing with 332. Box contact is frame 220, the draw starts at 227, the loaded match cut is 278, the pass is 383 and the overhead finish is 502. These are editing cues. The live guides estimate positions from time. No sensor measures finish, prop flight or ground clearance.

## Replay

From this directory, compile the independent sequence and synthetic feedback test using Swift.

```sh
swiftc Snappy/Protocol.swift Snappy/Race.swift Tests/RaceReplay.swift -o /tmp/snappy-race-replay
/tmp/snappy-race-replay
bash Tests/film-replay.sh
```

The portable sequence and replay alone do not control hardware. They omit the private camera assets, phone integration and robot runtime.

## Starting marks

Use the 2 m kit course with the lane centres 60 cm apart. The numbers are centimetres from the start line to each robot’s leading edge at the first frame of the shot. Zero means just behind the line. Camera heights are approximate. These are framing references, not measured travel or an automatic stop at the stripe. Allow room for the rest of the movement past the finish.

| Shot | Snappy (cm) | Harambot (cm) | Camera |
| --- | ---: | ---: | --- |
| 01 Grid | 0 | 0 | Front wide · 58 cm high |
| 02 The crab | 0 | 0 | Front close on Snappy · 19 cm high |
| 03 The monkey | 0 | 0 | Front close on Harambot · 27 cm high |
| 04 Launch | 0 | 0 | Front wide · 57 cm high |
| 05 In the lead | 24 | 38 | Snappy’s side · 55 cm high |
| 06 The box | 48 | 64 | High diagonal · 166 cm high |
| 07 Eyes forward | 84 | 103 | Front diagonal · 33 cm high |
| 08 Approach | 98 | 119 | Snappy’s side · 35 cm high |
| 09 Pickup | 113 | 129 | Low diagonal · 26 cm high |
| 10 The draw | 114 | 132 | Claw close-up · 33 cm high |
| 11 Banana! | 120 | 137 | Claw close-up · 24 cm high |
| 12 The reveal | 120 | 137 | Lock on claw · 41 cm high |
| 13 The lead | 131 | 158 | Wide diagonal · 88 cm high |
| 14 Look back | 130 | 170 | Wide diagonal · 84 cm high |
| 15 Bounce | 127 | 176 | Separate landing insert · 48 cm high |
| 16 Distracted | 132 | 167 | Front diagonal · 35 cm high |
| 17 Overtaken | 149 | 160 | High diagonal · 164 cm high |
| 18 Double take | 176 | 160 | Low reaction · 22 cm high |
| 19 The chase | 185 | 164 | Side tracking · 104 cm high |
| 20 Run in | 188 | 158 | High diagonal · 156 cm high |
| 21 Photo finish | 193 | 162 | Overhead · centre the finish line |
| 22 Winner | 207 | 175 | Past finish · 34 cm high |
