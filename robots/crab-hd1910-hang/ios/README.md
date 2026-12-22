# Snappy for iPhone

Native SwiftUI remote for Snappy v1. It connects directly to the existing Pi runtime at `ws://snappy.local:8080/ws`. The prototype page stays available. Film uses the iPhone camera. The Pi needs no camera for filming. Phone shutdown uses optional pairing in the existing server.

## Build 35 · paired race shots and Photos

Choose **Film → Race · Snappy + Harambot** for the [paired race](Race.md). Both continuous camera angles switch to Traction after the throw and return to claws-down Hold. Shots 17, 19, 20 and 21 use the same sprint. The app checks for the matching Snappy runtime before recording a run that needs it. Ordinary Walk and the other shots keep their existing controls. The [solo straight](Race.md#3-m-straight) remains a separate option.

## Build 25 · one stair

From level claws-down Hold, open the policy list → **Stairs**. The first test requires independent fall support, clear space and a square approach to the open 20 cm tread. There is no failed-pivot recovery. The Pi estimates loading from joint tracking error and attitude. It cannot verify height, contact or landing.

* **Manual** starts close, with the face about 3 cm back from the leading edge. Tap **Find edge**. After placement, tap **Climb one** within three seconds or the claws withdraw.
* **Film climb one → No walk-in** is the default. Start with the shell face about 3 cm from the tread edge. Tap **Record + run · Find edge + climb one** once. After camera startup and the lead-in, the app requests Find edge. If the Pi reports both pads loaded with the same placement token for 0.4 seconds, the app requests one pivot. The Pi checks support again. A missed edge or lost support during placement causes withdrawal.
* **Film climb one → Walk in** adds a fixed alternating tripod walk. Select the horizontal gap from the face to the leading edge, 10–30 cm in 5 cm increments, then tap **Record + run · Walk + climb one**. The Pi manages the automatic pivot.
* Both modes record through the return to Hold. Check the actual footing. Cancel motion requests Hold and leaves video running. Never rely on Hold to prevent a fall. Open **Takes** at the top of the stair camera to share the recording.
* While the Pi reports an active plan paused for IMU recovery, Film keeps recording and sends no new stair action. The Pi freezes the current targets and can continue on fresh readings within its one-second window. Hold cancels the sequence permanently. There is no automatic withdrawal from a cancelled pivot. Support the body before using Lower.
* Walking and registration use 48% drive, the pivot and transfer 53%, and Hold 30%. The pivot allows pitch beyond 35°. The walk and search retain the ordinary posture check. The previews do not send commands.
* Motion buttons act on a single tap. Check the selected action before tapping. Shutdown and Harambot release also have no second prompt.

## Film performances in Build 21

Start with **Cue the music**. To preview any composition with the robot offline, open **Film → Timed → Performances · choose shot**. For motion, connect to Snappy and set up the indicated pose first. Keep Harambot DJ disconnected. Use portrait 1× and a fixed phone. Line up the shell and feet in the mint outline. It is an alignment aid only and stays out of the movie. Match the outline by moving the phone before recording. Use the full 4K frame if available and leave cropping for the edit.

Choose **Record + run** once. The circular red shutter is camera only. **Rehearse** runs the timing display without robot motion. The default lead is 3 seconds after the camera acknowledges recording, with a 2 second tail after completion. Times below include the lead and tail. Do not select a different policy between moves.

| Film performance | Start pose and approximate camera placement | Expected action |
|---|---|---|
| Cue the music | Upright claws-down Hold. Lens about 73 cm straight ahead and 33 cm above the floor, pitched down 16°. | About 15 s. Both claws rise, Wide dance runs for 6 s, then both lower to Hold. The preview soundtrack is added in the edit. |
| Knife entrance | First offer, grip, confirm and lift a **light, blunt foam prop** in Carry · long step. Centre both sticks and keep the same controller. Film opens in Timed. Lens about 1.17 m ahead, 74 cm to Snappy’s right and 38 cm high. Match the lead feet at frame left. | About 12 s. Drive forward at 55% stick for 5.2 s, stop and retain the grip. Use Carry for handback. No automatic pickup or release. Travel will vary. |
| Take One | **Defer the physical run pending load review.** Rehearse camera timing only. Upright claws-down Hold without any prop. Lens about 1.85 m straight ahead and 52 cm high, pitched down 13°. Aim slightly right so the robot begins just left of centre. | About 33 s. One approval covers the displayed roll and backflip limits for this take only. One Record + run starts the approach, barrel roll, turn back toward the initial heading and backflip. Film checks the Pi’s landing and Hold between moves. |

For a retake after interruption, end the take, check Snappy’s posture and controller status, and start again from the appropriate pose. Cancel motion keeps filming. During the loaded entrance it zeros steering while preserving Carry. A lost connection requires checking actual robot state. The stunt runner never resumes an interrupted sequence. The turn uses gyro integration relative to the starting heading. It cannot track the phone or detect obstacles.

The Pi sends up to 16 timestamped body-rate samples per snapshot in the optional film_gyro field. Take One requires that update. The two shorter takes use the existing Timed and Carry commands. The first simulation review found elevated rolling load on both flips. The normal controller settings remain unchanged.

## Local build 10

With the matching Pi runtime, tap the policy title beside Run. Choose **Policies** or **Crab Rave**, then tap a name. Choosing a row only selects it. Hold ends a running move before changing policies. The live connection and Stop remain visible in the list when armed. Flips and individual choreography clips run directly from a claws-down Hold. Follow [the test sequence](../docs/test_batch_2026-12-16.md) for the rehearsal order.

**Drive limits.** The policy list shows the configured ceiling for each choice. Run drive cap shows what the Pi will request once the policy is active. The mode-specific drive cap follows the current controller request, including entry, Hold and return. Neither value measures mechanical torque. Max stick input sets the largest command the stick can send. It starts at 50% on a fresh launch. For full forward input set 100% and push straight to the rim. Target reports the Pi’s requested motion, not measured travel. The new local configuration sets active learned policies to 100%, ordinary transitions to 60%, Crab Rave scripts to 51% and Hold to 30%. A phone update alone cannot change these settings on the Pi.

## Install

1. Open `Snappy.xcodeproj` in Xcode 16 or newer with the matching iOS platform installed. Sign in under Xcode → Settings → Apple Accounts. To keep personal settings out of Git, create `Signing.local.xcconfig` beside `Snappy.xcconfig` with `DEVELOPMENT_TEAM = YOUR_TEAM_ID` and, if needed, a unique `PRODUCT_BUNDLE_IDENTIFIER`. Connect a paired iPhone running iOS 17 or newer with Developer Mode enabled and press Run.
2. With the phone and Pi on the same trusted local network, allow Local Network access. Tap Wi-Fi to enter the Pi’s hostname or IPv4 address and optional port if discovery fails. The address is saved on the phone.
3. To test without hardware, run `.venv/bin/python robots/crab-hd1910-hang/ios/Tests/simulated_pi.py` from the repository root. In the iPhone Simulator enter `127.0.0.1:18080` or use the Debug launch argument `-simulatedPi`. The fixture has no policy files. Its simulated torque and hold flow uses the repository controller.

## Policy list

The phone filters the names advertised by the Pi. The main tab offers Walk, Walk · claws up, Carry · long step, Smooth swing, Wide dance, Salute, Recover from back, Barrel roll and Backflip when available. Older installations with only Grasp & carry keep that entry until the long-step version is installed. The details screen uses the same names.

The Crab Rave tab offers Gentle bob, Full bob, Scuttle, Bow, Rave · 15 s and Crab Rave · full. The tab disappears when no scripts are installed. **Crab Rave · full** selects `rave-full` on the Pi. The [Pi package paired with Build 11](../docs/test_batch_10_2026-12-16.md) puts **Undertow V7 — Seven** there. The app cannot tell which version is installed from this alias alone.

Build 9 also recognized Claw swing, Dance, Swing test, Dance test and Rocking dance. Build 10 hides them without deleting any files. Updating the phone alone cannot load models, change drive settings or install the revised claw controller.

See the [Build 10 menu and matching Pi package](../docs/test_batch_10_2026-12-16.md). Select one item per run. Recovery starts directly from a stationary inverted Hold near its trained start. Film supports both flips from Build 13 onward. Back recovery remains on the dashboard.

The first script target follows the entry transition. Sync the matching music excerpt to that target. The nominal delay from controller acceptance is 1.82 s in simulation. Camera startup, network latency and frame timing can change the observed offset.

### Carry · long step

With the matching Pi package, use a light blunt prop. The reference block weighs 25 g and measures 84 × 20 × 14 mm. The claw closes across the 14 mm thickness. A 14 mm round prop slipped in the original Build 10 simulations. The [separate Pi grip revision](../docs/carry_2026-12-16.md) retained it in simulation. Physical results still need verification.

1. From either neutral standing Hold, choose **Offer claw** and wait for placement. Clear fingers before tapping **Close claw**. Inspect the grip visually and use **Lift block** once hands are clear. The app has no grip sensor or camera tracking.
2. The left stick walks and turns. The 50%, 75% and 100% selections change walking speed independently of arm speed and motor drive.
3. The right stick controls the vertical plane. With **Arm · Snappy** selected, right moves to Snappy’s right and up lifts the grip point. **Arm · Facing** mirrors horizontal motion and rotation for an operator facing the robot. Use **Extend**, **Retract** and the rotation buttons for depth and angle. Let go to keep the new arm position or choose **Center arm** to recenter.
4. Release both sticks before **Hand back**. Support the item before tapping **Open claw**. Select **Return to stand** once clear. A timed recording cannot start this sequence.

See the [simulator preview](../out/policy-trials-20261215/grasp-iphone.png). To repeat the UI check, run `analysis/grasp_replay.py` from the robot folder using the repository Python environment, then `ios/Tests/simulated_pi.py --handover` with that environment. Select `SnappyUITests/testHandover` on an iPhone simulator. The fixture binds only to loopback and uses simulated servos.

## Shut Down Pi

With Snappy supported and torque off, open Wi-Fi → **Shut Down Pi**. The server requires all 22 servos to answer with torque off. Missing or unknown replies, a client enabling torque, or a stale request prevent shutdown. The server locks out arming while poweroff is pending. An acknowledgment only confirms that the OS accepted the request. The battery remains connected. Confirm the Pi has halted before unplugging power. Tap Connect after the next boot.

Pairing uses a P-256 signing key created in the iPhone Keychain. Only the public key in the app’s Documents folder is copied to the Mac. To pair a replacement phone, launch the trusted development build, copy its public key from the paired device using the steps below, and install it on the Pi while the runtime is stopped. Replacing the Pi file revokes the previous phone. Keep the public key outside the deployed runtime directory so normal runtime updates preserve pairing.

```sh
xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer --domain-identifier com.visnia.Snappy --source Documents/snappy-shutdown.pub --destination "$PWD/snappy-shutdown.pub"
/usr/bin/openssl pkey -pubin -in snappy-shutdown.pub -noout
ssh denis@snappy.local 'mkdir -p ~/.config/snappy'
scp snappy-shutdown.pub denis@snappy.local:.config/snappy/shutdown.pub
```

The Pi needs OpenSSL and existing permission to queue poweroff with systemctl through noninteractive sudo. No extra sudo permissions were added. Pairing is disabled without the public key and on the fake server. Test with the loopback fixture, which substitutes a recorder for the OS call.

## Film

Open **Film** with torque off the first time. Allow camera access and optionally microphone access. Without the microphone the clip is silent. The rear wide camera stays at 1× in portrait. It requests standard stabilization on supported formats, preferring 4K60, 4K30, HD60 and then HD30. The preview shows the active format. All timing cues and controls stay out of the movie. Filming works offline.

Build 11 adds **V7 guides** in Free and Timed. Choose **A** for the front master, **B** for a low angle, **C** for a high diagonal or **D** for overhead. Use the displayed camera offset relative to Snappy. Match the mint outline to the starting Hold and leave room for the gold travel envelope. **Preview** animates all 61.44 seconds offline without recording or sending any motion. It shows the simulated route, so allow room for real drift. Hide the guide with the eye button. It disappears during recording.

For synchronized recording, select the routine on the dashboard and enter **Film → Timed → Record + run**. Check the routine before tapping. The red **Video only** shutter never starts motion.

In build 12, **Rehearse** and **Video only** in Timed use the selected script's nominal length, plus the lead and tail. They do not include entry, the return to stand or delays on the Pi. Build 11 uses the ordinary action interval for these two paths, initially five seconds. A linked take on either build waits for the Pi to finish returning before the tail. Use **Preview** to check framing through the whole choreography.

- **Free** records until you stop it.
- **Timed** includes a lead-in, an action interval and a tail. Tap the timer to adjust them. **Rehearse** plays the countdown without starting video or sending policy requests.
- **Plate** records five seconds of empty background for editing.

The red shutter records video only. **End take** finalizes interrupted recordings so you can retry in the same Film session. On first opening Film with both robots disarmed, allow Snappy to add videos to Photos. New completed takes save automatically. Each original stays in the app even if Photos fails.

Open **Takes** or **Race → Saved**. Use **Save today’s takes to Photos** for earlier recordings or **Save to Photos** on one movie. A successful import is remembered across launches. Share works independently of Photos permission and robot ownership. Finish the current take before sharing. Switching to another app can interrupt control.

**Share Film diagnostics** exports timestamped camera, link, Hold and cue status. If the run button is disabled, Film displays the blocking condition below it.

### Seven with Harambot

In **Film → Timed**, choose **V7 guides → Duet A–D** for the paired framing. **Preview** animates both robots for the full Seven routine. Film remembers the angle and restores it after recording and rehearsal. The **Harambot DJ** control can reconnect with its saved pairing even while Snappy is offline or the camera is recording. **Release Harambot torque** acts immediately. A lost link leaves torque unverified until the service reports a verified result.

Build 16 uses the matching Harambot DJ service for choreography. Build 15’s service still supports explicit Stop for an active session. The Build 16 service gives 45 seconds for framing after hovering, with one optional 15-second extension. The tail has its own limit. A return that does not settle within eight seconds reports a fault. Support Harambot before stopping it.


### Cake Duty in Build 14

Open **Film → Timed → Cake Duty · choose shot**. Select a shot, check its cue and use **Record + run**. Each new selection starts with a three-second lead and a two-second tail. The timer adjusts both. **Rehearse** and the red shutter send no motion commands.

**01 Cold open** and **05 Cake reveal** appear only during an existing **Carry · long step**. Start from standing Hold on the dashboard. Use Offer claw, position a lightweight soft prop, clear fingers and tap Close claw. Check the grasp, then use Lift block. Set the arm pose, release the sticks and wait for Hand back to become available. Open Film on the same phone. The countdown leaves the existing grasp in place. The shot steers toward Snappy’s right at half stick for 2.5 s or 1.5 s, then sends zero. **Cancel motion** releases steering and keeps recording. To end Carry, close Film, use **Hand back**, support the prop clear of the jaws, tap **Open claw**, remove it and use **Return to stand**.

The other eight presets start from claws-down Hold. Shots 03 and 04 steer Walk automatically. Check the path before starting. The other presets cue Salute, Smooth swing, Wide dance, Backflip, Barrel roll and Bow. Timing alone cannot predict travel on a given surface. Confirmed zero means the Pi reported zero steering input. Check Snappy’s position and grip visually before another take. An interrupted shot requires a fresh tap.

### Optional synchronized policy

**Filming a flip in build 13.** Choose **Barrel roll** or **Backflip** on the dashboard. From claws-down Hold, open **Film**. Timed is selected automatically for these two routines. Use the timer to adjust lead-in and tail. Check the move and drive limit before tapping **Record + run**. For a Free take, start filming first and use **Cue**.

The Pi runs the complete closed-loop move once. It accepts no duration setting for a flip. The active package uses 5.9 s for the roll and 5.0 s for the backflip, plus entry and landing correction. A timed recording runs until the Pi confirms the return to Hold and the tail elapses. If the landing is unconfirmed, check Snappy and stop the video manually. The adjustable 12 s default in the timer is for video-only and rehearsal timing. Neither sends a flip command.

Choose a compatible installed policy on the dashboard. Film never arms Snappy. For a cue, the app needs an uninterrupted Hold it controls, a standing posture and healthy telemetry. The posture check cannot detect a support stand or a clear floor. Use battery power on level ground with the cutoff accessible. Close all other controllers.

**Record + run** in Timed starts the take directly. The countdown begins after the camera confirms recording. The action interval starts when the Pi acknowledges the request and reports that policy running. A transition can add several seconds to the recording. On the original runtime the app requests Hold at the end and waits for confirmation before starting the tail. With build 5 and a server advertising timed_return, a normal cue starts from a neutral stand. The Pi times the routine, returns to the starting neutral and confirms Hold before the tail. Cancel still requests Hold immediately. **Free** allows a single cue during recording with the same action limit. Video then continues until you stop. Walk uses live steering and the dashboard speed setting.

**Cancel motion** cancels a pending cue or requests Hold for a cue in progress, leaving video running until manually stopped. Ending a take also requests Hold for a policy started by Film. A policy already active before opening Film is independent of the shutter. Hold keeps torque on. **Lower** requests a gradual release and keeps recording. **Torque off** requests immediate release and stops recording. A link failure may prevent any of these requests from arriving. Support the body before releasing torque and check the robot if confirmation is missing.

## Controls

- The app starts as a passive monitor. Tap the animated visor for a map of all 22 joints. Amber marks missing feedback, a status error or uncertain torque. The header shows the lowest reported servo voltage when available. Tap Wi-Fi while disarmed for temperatures, retry and miss counts, IMU freshness, available routines and transition duration.
- Close other controllers including the browser page. Keep the physical cutoff accessible and support the body. Slide to enable torque. Wait for Hold. The Pi checks the actual servo and IMU state. The slider does not start a get-up.
- Posture offers Get up and Sit down on the floor, and Stand and Zero with the body supported. The Pi chooses the available planner. The Build 8 configuration requests 60% during planned moves. Watch the drive cap during transitions.
- Select Walk, Smooth swing, Wide dance or Salute, then Run. Hold before switching. The move picker follows the active policy’s move list.
- During Walk, drag vertically for forward and reverse, horizontally to turn, or hold a side chevron to sidestep. Speed defaults to 50% of trained command scale. Release sends zero. On the installed Pi the walk settles for one second and holds the last targets. The revised controller on the Mac blends back to neutral. Hold exits the policy and keeps torque on.
- **Hold** ends the move and keeps torque on. **Lower** tells the Pi to hold, ramp torque down over about three seconds and release. **Stop** requests immediate torque release and can drop a standing robot. Support Snappy before release. Wait for confirmed **Torque off**. The same release options are available in Film.
- If the app loses focus, it clears steering, requests Hold for its own session and reconnects passively. In build 17, if an owned session's frame counter stops for 0.6 s with no command pending, the foreground app clears the stick and requests Hold over the same connection. It keeps ownership when the Pi acknowledges Hold and supplies a newer Hold frame. Otherwise it reconnects passively by 1.5 s without frame progress. Use Run to start motion again after confirmed Hold. Delivery depends on connectivity and whether iOS suspends the app. A quiet link triggers the Pi’s watchdog. Check the robot if torque is unconfirmed.
- After reconnecting with torque on you can request Hold or Lower. After a Pi restart, servos can retain torque even when the runtime reports its mode as off. The app shows **Torque left on** and offers Lower, with arming blocked until confirmed release.
- With the paired build 8 runtime, a voltage dip or a voltage-only status flag appears as a notice. These alone have no effect on drive, steering or the current move. Older servers may still react to low voltage.
- The Pi explicitly reports a brief IMU pause or a position retry. The phone retains ownership, Film and stick input through these events. A paused move resumes at the existing drive when both reports recover in time. Hold cancels the move. A sustained sensor failure, a real server fault or a broken connection still interrupts control. See [the investigation](../docs/imu_2026-12-16.md).

## Limits of this connection

Ordinary motion commands on the Pi endpoint are plaintext and unauthenticated. The shutdown operation additionally verifies a single-use signed challenge. A matching joint map checks compatibility only. Anyone with network access can send commands. Use an isolated, trusted network and never expose the port to the internet. The active stick has priority over idle clients. Motion has no exclusive control lease. Any client sending messages can keep the shared watchdog alive. Lost heartbeats can leave the robot holding torque. The app preserves the runtime's safety settings and omits calibration, open-loop operation and torque overrides.

## Verification

Run `bash Tests/check.sh` from this directory on a Mac with Swift command-line tools and the repository Python environment. It uses loopback only. The real server handler with fake servos exercises enable, explicit stop, background Hold, reconnect and gradual release. A separate scripted socket tests the policy list, steering through voltage dips, faults, frozen telemetry and torque remaining after restart without loading a policy. With the simulator fixture running, choose Product → Test in Xcode for the slider, background recovery, camera-only and synchronized cue UI tests. The last test uses a scripted WebSocket on the local fixture at `/ws/film`. The simulator creates no movie. Run `bash Tests/film-replay.sh` for the offline mock camera and Harambot replay, including the Build 15 incident Hold fixture. Check lens framing, audio, interruptions and Photos export on a physical iPhone before relying on a take.

The app icon uses the neutral frame from `Snappy/Face.swift`. The in-app eyes blink, glance, follow steering and show a dance expression. Reduce Motion freezes idle animation. [KingKong’s Jumper](https://shop.kingkong.tech/products/jumper) inspired the simple cyan bars. Rebuild the icon and an optional animation preview from this folder with `swiftc Snappy/Face.swift Tests/Icon.swift -o /tmp/snappy-icon && /tmp/snappy-icon /tmp/snappy-preview.gif`.

## Build 18 · Delivery

With a matching Pi runtime, enter Carry and close and lift as usual. Position a soft prop above a clear area. Release both sticks and wait for the free claw to fold. Tap **Drop here**. The jaw opens at the current height. A round prop can roll away. Visually confirm it is free and the path is clear, then tap **Retract open claw** and **Return to stand**. The app cannot detect landing. **Hand back** remains available for a human recipient. Film never initiates a drop. Older Pi versions do not advertise the action.

## Build 19 · Drop & stand

Start Carry · long step from claws-down standing with the v15 Pi package. After Lift the free claw steps with the legs and stays on the floor when stopped. For an unattended delivery, use a soft prop, stop both sticks and clear the space in front and to Snappy’s right. Tap **Drop & stand**. Snappy reaches forward, opens the jaw and automatically returns to claws-down Hold. The encoder confirms opening only. A stuck or rolling prop can still obstruct a foot. **Hand back** keeps manual clearance for a human recipient. From claws-up or on an older runtime, **Drop here** still requires manual retraction.

[Race camera guides, 22 takes and the banana handoff](Race.md)
