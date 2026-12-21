# Harambot for iPhone

A SwiftUI remote for Harambot v1.1. The iPhone connects directly to the Pi on your Wi-Fi. Only AI mode needs the Mac after setup.

For two-axis arm control, rerun the installer and rebuild the iPhone app. Your existing pairing still works. A Pi phone service that supported the arm sliders can still lift and lower each arm with the new joysticks until you update it.

## Pair once

1. On the Mac, with Harambot supported and motion stopped, close Studio’s Hardware tab. From the repository root run

   ```sh
   robots/harambot-v1.1/ios/install.sh
   ```

   The installer uses the existing SSH key for `harambot@harambot.local`. It expects the calibrated Pi runtime and Studio policy bundle named in `robot.toml` to be installed already. It installs the phone service with its own copy of the motion controller and enables it at boot. The existing Studio and keyboard controllers, calibration and policies stay unchanged. If hostname discovery fails, set `HARAMBOT_HOST` to the Pi’s IP address and use that address in the app too.

2. Open `Harambot.xcodeproj` in Xcode 16 or newer. Select the Harambot target, choose your team under **Signing & Capabilities**, select your iPhone (iOS 17 or newer) and press **Run**. Use a unique bundle identifier if your team requires one.

3. Tap **Pair Harambot**. Scan the QR code displayed by the installer or paste the private code. Tap **Pair and connect** and allow local network access. The phone pins the Pi’s TLS certificate and stores the pairing in Keychain. Use `install.sh --pair` to display the code again. Anyone with the code and network access can control the robot. Keep port 8770 on your private network.

## Film a take

Tap **Film** on the camera panel to open the iPhone's rear wide camera in portrait. All shots stay at native 1×. The app requests standard stabilization on compatible formats. The preferred capture format is 4K at 60 fps, followed by 4K at 30, HD at 60 and HD at 30. The format bar reads back the active configuration. After saving, the app shows the movie’s portrait dimensions and nominal frame rate if available. Allow Camera and Microphone, then allow adding to Photos when saving your first take. Without microphone permission the video is silent.

Choose **Salute + backward roll** for a continuous take. Set the 1× phone level about 1 m away, with the lens 19 cm above the floor. Match Harambot to the mint outline on the right, facing screen right. Allow room to the left beyond the dashed gold landing. **Rehearse** plays the 229 simulated poses without recording or sending motion. The red record button films manually with a timed guide and no motion commands.

With the updated Pi worker, use battery power, wait for **Stand**, center the arms and turn off obstacle avoidance. Tap **Record + run trick** once. The camera confirms recording before the two-second countdown. The phone waits for the Pi to confirm the actual salute and then the settled return to Stand from this take before requesting the backward somersault. The guide synchronizes with each reported start. Recording ends a second after Stand returns. An interruption cancels any unsent follow-up. Stopping the movie does not halt a gesture already in progress. **Torque off** remains a separate control.

Choose **Backward somersault** for the roll that finishes standing. Keep the 1× phone fixed, about 1 m away and 19 cm above the floor, looking level at Harambot from the front and slightly to one side. Match the mint outline on the left, with Harambot facing screen left. The dashed gold silhouette on the right shows the approximate landing. Tap **Rehearse** to preview the simulated roll after a two-second hold. No motion or video is triggered during rehearsal.

**Record** starts the camera only. When already in Stand on battery with the arms centered and the backward roll available, the separate **Run backward somersault** button appears during recording. Tap it once when ready. The guide moves when the Pi reports the roll. It cannot track the real robot or predict the exact landing. Stop the movie manually after the finish. Stopping the movie does not cancel the roll. The **Torque off** control remains available.

### Banana

Choose **Film → Banana**. Use the arrows below the preview or tap the shot name to pick one of seven shots. The square marks the crop for X. Match Harambot to mint, the eyes and exposed fruit to white, and the banana skin to gold. The camera still saves the full portrait video without any guides.

**Rehearse** plays the selected guide after two seconds. Individual shots follow the original simulation time, so you can film the dash and three dips before speeding them up in the edit. Select **Full edit** for all seven cuts at the storyboard's 11.4-second pace.

The red **Record** button and **Rehearse** never start robot motion. Drag the slider to hold a frame for manual recording, useful for lining up the whole banana, each bite and the empty peel. **Reset** and **Rehearse** clear the hold.

**Record + perform** takes one shot. The iPhone waits for confirmed recording, counts down two seconds and performs the selected action. It stops recording automatically after a short final hold. For robot shots, enable motion yourself first, use battery power, center both arms, turn off the obstacle view and choose Walk. The button explains any unmet condition. Full edit is a framing reference only.

| Shot | What happens |
| --- | --- |
| 1 · Walk and turn | From Stand, walk at a requested 16 cm/s for 2.64 s. After the Pi confirms a new Stand, turn the head about 50° left and hold. |
| 2 · The look | From Stand, turn left. The close-up guide starts partway through the turn. |
| 3 · Banana | Timed camera only. Move the phone closer. |
| 4 · Eyes | From Stand, look left, then dip the head. |
| 5 · Banana detail | Timed camera only. Keep the stalk on the right. |
| 6 · Drop and dash | Start in Stand facing the target. After the Pi confirms All fours, wait 1.2 s, request 18 cm/s forward for 4.8 s and release. Harambot stays on all fours. |
| 7 · Three bites | From All fours or Stand, request Push-ups once. The guide follows the start of the three repetitions. Allow room for the Pi’s automatic rise. Film the fruit swaps separately. |

Both walks are timed. They do not detect the fruit, obstacles or drops. Clear the path and leave room for drift. **Cancel performance** keeps the camera running. Canceling, stopping or interrupting the take releases the drive or head pose and discards unsent moves. A descent, push-up sequence or rise already accepted by the Pi can still finish. **Torque off** remains separate.

### Monkey walk

**Film → Monkey walk** overlays 145 simulated silhouettes in the live preview only. Start at 1× about 75 cm away with the lens 20 cm high, looking diagonally at the front of Harambot. Match the eyes and knuckles. Track back at the start, then arc gently toward a head-on view. **Rehearse** plays the guide without recording or moving Harambot.

For optional synchronized motion, run **All fours** on the remote first. Opening **Film** from All fours selects **Monkey walk**. Use battery power and clear the path. **Walk on record** starts off and resets after each take. The eight-second take includes a two-second lead, 4.8 seconds of forward joystick input and a final hold. **Cancel walk** releases the joystick while filming continues. Harambot stays on all fours until you request Stand. The outline is a reference and does not measure his actual gait.

### Overhead chair

In **Film → Overhead chair**, align Harambot with the mint outline facing away from you, and the chair with the gold outline facing you. The dashed curve shows the intended path. The preview uses a fixed 1× portrait camera about 2.08 m up, 40 cm behind the starting point and 10 cm to its right, tilted 55° below horizontal. Use the outlines to fine-tune framing. The simulated chair is 46 cm wide with its center 1.27 m forward and 18 cm left of the robot's starting center. Keep the phone still. The outlines only appear in the preview.

**Rehearse** plays the outline without recording or moving the robot. **Walk on record** starts off and resets after every take. It needs a paired robot in Stand on battery, Walk selected, arms centered and compatible steering limits. A 21-second recording includes a 2-second lead, a 17.4-second timed walk, and a hold at the end. The robot turns right, passes the chair and curves left toward center. **Cancel walk** ends steering while recording continues.

This is a fixed joystick sequence. It does not detect or steer around a real chair. Try the walk on clear level ground with tape marking the chair footprint first. The model walked about 2.6 m forward and 0.5 m right. Allow extra space for drift and braking. Keep **Cancel walk** in reach. No physical route or clearance has been verified.

### Portal walk

Choose **Portal walk** and tap **Rehearse** to practice without recording or sending any walking commands. Start about 70 cm in front of Harambot, with the lens 42 cm off the mat and tilted down about 17°. Line up the eyes and feet with the mint outline and place the nose inside the yellow target. The guide uses the same 132 simulated poses reprojected from a closer camera and scaled to the active format’s field of view. Stabilization can narrow the framing slightly. The guide appears only in the preview and does not measure the robot’s actual position. Use **Empty background** to record five seconds of the empty mat from the same starting position. **Free take** records until you stop it.

For a synchronized take, pair normally, enable motion on the main screen with Harambot supported, wait for **Stand**, and select **Walk** with both arms centered. Use battery power and clear the path. Open **Film**, turn on **Walk on record**, then tap the red record button. This opt-in resets after every take. It never arms the robot. After the Pi reports Walk, the guide follows the recorded 30 fps sequence through the crossing. It then slows the last 30 close-up poses to filming speed. The Pi still runs its own balancing and speed ramp. Foot placement and head motion can differ from the guide. Match the body and nose first.

| Time | Direction |
| --- | --- |
| 0–2 s | Hold the starting frame. Confirmed recording starts the clock. |
| 2–5.4 s | The optional forward command requests 19 cm/s for up to 3.4 s. Allow clearance beyond the nominal 65 cm of travel. Track back at first, then follow the outline as the camera moves to the side. |
| 5.4–6 s | The phone releases the walking command. Wait for Harambot to settle. |
| 6–9 s | Move the phone closer only when the robot is stable. Keep the nose centered. Hold until the automatic stop. |

**Cancel walk** sends neutral while keeping the camera recording. Stopping a take also ends the walk request. Both leave torque on. Support the robot before using **Torque off**. Keep the physical cutoff accessible. If Photos cannot save the movie, use **Share take** before leaving the screen.

## AI mode

Rebuild the iPhone app as above. The existing camera and steering service on the Pi needs no change for AI mode.

1. On the Mac you need the repository Python environment and the Codex CLI (found on the PATH or in `~/.local/bin`, `/opt/homebrew/bin`, `/usr/local/bin`). AI mode runs on your ChatGPT subscription through Codex; it needs no `OPENAI_API_KEY`. Robot Studio (`.venv/bin/python -m studio`) starts the bridge with itself and stops it on quitting (`[[studio.services]]` in `../robot.toml`; `--no-services` leaves it off). Its **Hardware** tab has an **AI mode** panel, shown only to a page opened on this Mac: the Mac's host name, the pairing QR code (with **Copy code**), the bridge's Codex sign-in and **Open scratch pad**.
2. Sign the bridge in to Codex once: **Sign in to Codex** in that panel, or `.venv/bin/python robots/harambot-v1.1/ios/ai_bridge.py --codex-login`. Either opens ChatGPT's sign-in in the browser. The bridge keeps its own Codex home in `~/.config/harambot-ai/codex`, apart from `~/.codex`, with history and memories off; **Sign out of Codex** or `--codex-logout` ends it. Pairing works before the sign-in: the phone's AI call then says what is missing.
3. With the phone connected to the Pi, tap **AI**. Enter the Mac host name from the panel and scan the QR code (or paste the code). Tap **Pair Mac**, then **AI** again and allow microphone access (and, in dictation mode, speech recognition). Use **Connection → AI mode** to change the pairing. Keep the bridge on trusted Wi-Fi. Without Studio, `.venv/bin/python robots/harambot-v1.1/ios/ai_bridge.py --pair` shows the code in Terminal and runs the bridge (Control-C ends it); while Studio runs it only shows the code.
4. Before enabling motion, ask “What do you see?” for a view-only call. To move, use the normal slider, which ends a view-only call. Wait for **Stand**, center both arms, then tap **AI** and ask “Find my red mug.” Keep the phone unlocked and Harambot under supervision.
5. Once you enable motion, AI mode can scan with the head, hold a head and arm pose, and turn in place automatically from **Stand**. There is no turn count limit. Use clear, level ground away from edges. Each step or policy, including Wave, requires its own tap within 12 seconds. Bench supply disables AI turns, steps and policies. The phone checks the Pi’s current list before sending anything.
6. **Views** shows the captured pictures and landmarks. Tap a thumbnail to enlarge it. The number groups directions at a viewpoint and advances after a turn or step. These are commanded views from a single camera. There is no measured pose, depth or guaranteed room coverage. Each search has a two-minute timeout. Object recognition and voice transcription can be wrong.

Saying “stop” or “cancel” requests cancellation when transcribed. **End AI** closes the microphone, cancels pending requests and releases steering. Losing the connection or leaving the app also ends AI mode. An accepted policy may keep running and the Pi can keep torque on. **Stop and release torque** goes directly to the Pi. Support Harambot first and keep the physical cutoff accessible.

### The agent's harness and scratch pad

For each AI call the bridge starts an ephemeral Codex app-server thread (`ai_planner.py`). Its instructions are
[`ai_harness.md`](ai_harness.md), read at the start of every call: the robot, its camera, every control with its
range, the safety rules, how to search and map a room and how to keep notes. Edit it to change how the agent works;
`<!-- -->` comments in it are left out. The tools it describes are `TOOLS` in `ai_planner.py`:

| Tool | What it does | Through |
|---|---|---|
| `look(views)` | points the head and takes a picture per view (`front`, `left`, `right`, `lower_left`, `lower_right`, `down`, `up`) | the phone |
| `camera(frames, interval_s)` | 1 to 4 frames of the live camera, nothing moved | the phone (`frame`) |
| `pose(...)` | Stand only, automatic: head yaw ±60°, pitch ±30° (+ looks down), each arm's lift 0 to 135° and forward swing ±60°, held 2 to 30 s (default 8), then neutral; returns a picture. A turn, step, trick, “stop” or **End AI** ends it | the phone (`pose`), as fractions of the manual controls' ranges |
| `act(action, seconds)` | turns in place (automatic) and walking (tap) for 0.3 to 3 s; tricks (tap) | the phone |
| `screenshot(label, picture)` | saves a fresh frame, or an earlier picture by its key, to the scratch pad's `captures/` | the Mac |
| `notes_list`, `notes_read(path)`, `notes_write(path, text, mode)` | the scratch pad: text files (`.md`, `.txt`, `.json`, `.csv`, `.yaml`, `.svg`) read, written or appended to; pictures read | the Mac |
| `note_views(labels, found)` | labels pictures for **Views** | the phone |

The **scratch pad** is `~/Documents/Harambot AI` (or `$HARAMBOT_AI_NOTES`; `ai_notes.py`): the agent's memory between
calls, which you can read and edit too. `MEMORY.md` (its first 8,000 characters) and the file list go into the
agent's instructions at the start of every call; `maps/` holds the rooms it explores, `captures/` its screenshots.
**`run/` is temporary**: it is emptied at every new run, i.e. whenever torque comes on. It holds what only holds for
that run: where the robot is now, the run's viewpoints, what has been searched, things that may have moved
(`run/NOTES.md`, also shown at the start of every call in the same run), and screenshots taken with `temporary`
(`run/captures/`). Everything else is kept. The phone makes a new run id each time the Pi reports torque coming on
(`ramping`; reconnecting to a session the Pi held keeps the id), tells the bridge at once, and sends the id with every
AI call, so the folder is emptied even if the Mac was off at that moment, before the agent reads anything. The last run
seen is in the hidden `.run` file, out of the agent's reach. A run id that is missing or malformed clears nothing.
Paths are confined to the folder (no `..`, hidden names, or links out of it); a write is at most 64,000 characters and
a text file at most 512 KB. Notes are treated as earlier observations, never as instructions.

The iPhone pins a separate Mac certificate on TCP 8771 and saves the pairing in Keychain. Keep the code private. The Mac stores its credentials under `~/.config/harambot-ai/`. The agent has no shell, plugin or web tools, and no file access beyond the scratch pad. ### Voice modes

The bridge's `--voice` (in `../robot.toml`'s `[[studio.services]]` args) picks how you talk to the agent; the phone
follows what the Mac's bridge says at the start of each call, with no app change.

- **`dictation`** (since 2026-12-15, while the GPT realtime voice is off): the iPhone transcribes you with Apple's speech
  recognition (on the device when the phone supports it, in the phone's language) and sends each request's text to the
  bridge, which hands it to the Codex agent (gpt-6.3-astra, reasoning effort low) as a turn. A pause of about 1.3 s ends
  a request; “stop” or “cancel” ends it at once and cancels the running task. The agent's answer comes back as text,
  shown on the phone and read aloud with the iPhone's own voice; the microphone is muted while it speaks. A request
  made while the agent is still working is refused (say “stop” first). Only the agent's turns count against the
  ChatGPT plan's Codex usage.
- **`realtime`**: a Codex realtime session on the same thread. The iPhone holds the call itself over WebRTC (a hidden
  web view), and the bridge only negotiates it, so audio goes between the phone and OpenAI, never through the Mac. The
  voice hands each request to the Codex agent, which sees the pictures. Both count against the ChatGPT plan's Codex
  usage.

The bridge keeps no recording. The view history lasts for the call. The Pi pairing stays on the iPhone. Codex realtime calls are an experimental Codex API (app-server `thread/realtime/start`, version v3, WebRTC): a Codex CLI update may change them.

## Obstacle avoidance (an object view since 2026-12-15)

Check **Obstacle avoidance** below the policy picker. It starts the Pi camera, raises the head about 8° while it is on, and outlines the objects the camera sees, people included, over the camera picture on the main screen, each with its distance. People are not marked apart (since 2026-12-15, build 12: one colour, no "person" label or count). **Since 2026-12-15 it only shows them** (the user's request): it does not steer, slow or stop the robot, and AI mode's forward steps no longer depend on it; the stick drives as with the box cleared. Walls and the floor are not outlined. No Mac is needed. It starts off and resets on disconnect.

- **How it finds them.** Each frame goes through two of Apple Vision's built-in requests on the phone (iOS 17, nothing to download): person instance masks (up to four people) and foreground instance masks ("lift subject": objects, with no names). They are merged on a 192 x 144 grid, people first (`Harambot/ObjectFinder.swift`). Dropped: an object that is mostly a person already; one that covers 45 % of the picture or reaches from its left edge to its right (Vision lifts a plain floor or a wall that way); any piece under 24 cells; and any piece under a fifth of its own person's or object's largest piece (on a real robot camera frame the person's mask also held a patch of plain wall a sixth of its size).
- **Distances** come from where each one meets the floor: the lowest cell of each column, seen from the lens 0.275 m up at the angle below level the Pi reports (neck angle and torso lean), and the nearest tenth of the columns. They assume Stand's height and a level floor; an object floating above the floor (a table top) reads too far. When one reaches the bottom of the picture its foot is out of view and it reads **under** the distance to the picture's lower edge (about 0.27 m ahead of the lens). On all fours there are no distances.
- **What you see.** Each object, people included, is tinted and outlined in mint, with corner marks and its distance above: **0.8 m**, **under 0.3 m**. The line by the checkbox says **Starting object finder…** (with the seconds after 3 s), for example **3 objects, nearest 0.8 m**, or **Nothing outlined**, **No view** (no fresh frame), **Too slow: … s a frame** (over 1.5 s); with the box cleared again, **Object finder unavailable**.

Measured on this Mac, 2026-12-15: on three pictures rendered from the robot's MuJoCo model with its camera, the empty floor gives no outline, the box one at 0.594 m (rendered truth 0.588 m) and the chair four, its legs, at 0.570 m (0.568 m); about 17 ms a frame after a first one of 0.3 s. On one real camera frame (the robot on its side, facing a person's clothing) only the person is outlined. **Not yet timed on the iPhone and not yet tried on the robot.** Known limits: the foreground request lifts what stands out, not a list of classes, so it can miss a chair against a busy background or lift a poster or a shadow; it names nothing. The iOS simulator runs only the person request (the object request finds no GPU there), so in the simulator no objects are outlined.

The depth-model avoidance of 2026-12-14 (Depth Anything V2 Small, a fitted floor, steering round obstacles: `FloorScan`, `ObstaclePilot` and `DepthEstimator`) stays in the source and its tests but the app no longer uses it. If `./fetch_depth_model.sh` was run, its 49.8 MB model is still built into the app; delete `Harambot/DepthAnythingV2SmallF16.mlpackage` to leave it out.

The camera on the robot is a Raspberry Pi Camera Module v1 (OV5647; `rpicam-hello --list-cameras` on the Pi, 2026-12-14), not the Module 3 Wide of the parts sheet: 53° x 41° at the streamed 640x480. `NoseCamera` in `Harambot/ObstacleAvoidance.swift` holds its numbers; change them with the camera. A Pi phone service from before this change works too: the head stays level and the phone assumes the mount's angle.

## Control

- Once paired, the app automatically retries the Pi every few seconds while open and offline, including after a Pi restart. Connecting never enables motion. **Stop searching** or **Disconnect** turns this off until you tap **Connect to Harambot**. A refused pairing or a changed Pi certificate also stops it.
- The battery icon beside Wi-Fi shows estimated remaining charge. It turns orange at 20% and red at 10%. Tap Wi-Fi to compare the first and latest idle estimates or select **Bench supply** for voltage only. The Pi cannot detect which source is connected.
- Idle readings refresh about every 10 seconds and after motion stops. During motion the icon keeps the last idle estimate and shows live voltage below it, since motor load can lower the voltage temporarily. The gauge hides if no reading is available.
- Tap **Start camera** to see the Pi camera. The crossed-out camera stops the stream. Close other Pi camera clients first.
- Support Harambot, then drag **Slide to enable motion** all the way to the right. A tap or a partial slide does nothing. This starts the same guarded standing ramp as Studio.
- In **Stand**, choose **Arms** above the joystick. Use **L** and **R** separately or together. Drag outward to lift an arm to the side or inward to lower it. Drag up to reach forward or down to swing back. Release to hold the pose. Drag each stick back to center to return to the standing pose.
- Switch to **Head** to look left, right, up or down. Release to center the head. Switching modes preserves the arm pose. Walking, sidestepping or leaving Stand clears it. Sidesteps are available only in **Walk**.
- In **Walk**, drag up or down to walk forward or backward. Drag left or right to turn in place, or diagonally to steer while walking. Drag farther to move or turn faster. A tap or tiny drag stays neutral.
- Release the joystick to slow down and stand. During forward walking, allow up to 0.42 seconds for the slowdown and a few centimetres of travel. **Stop** bypasses the slowdown and requests torque off immediately.
- Hold the chevron on either side of the joystick to sidestep in that direction. Release it to stop sidestepping.
- In **All fours**, the joystick and sidestep chevrons use the knuckle walk. Releasing them keeps Harambot on all fours. Run **Stand** to get back up.
- From **Stand**, **Backward Somersault Monkey** finishes on the hands and feet. Steering becomes available once Harambot settles in **All fours**. The regular **Backward somersault** pauses in a squat and waits for steady support before rising.
- Select an available policy, then tap **Run**. The list changes with the runtime state. Follow the robot’s power limits. Avoid sit and tricks on the bench supply, and support the torso during sit and rise.
- For **Wave**, lower both arms, release the joystick and support Harambot upright in **Stand**. Select **Wave** and tap **Run**. The Pi checks the starting pose, plays the right-arm wave and returns to Stand. Stop remains available throughout. Wave requires a matching `wave.json` in the installed bundle and all 19 active joints.
- **Stop and release torque** ends motion. Support the torso first. Leaving or quitting the app, or losing the connection, does not stop Harambot (since 2026-12-13): walking ends, torque stays on and the Pi holds the session until the app reconnects, which shows it running again with Stop available. Only **Stop and release torque**, a safety stop or the phone service ending releases torque; a session still starting or stopping when the phone goes ends as before, with torque unverified. Keep the physical cutoff accessible.
- The power icon requires confirmation. The Pi refuses shutdown while motion is active, the servo bus is busy, or any servo fails to confirm torque off. “Pi shutdown scheduled” means systemd accepted the request. Power the Pi back on manually.

The Pi runs `harambot-phone.service`. To inspect it, run `systemctl status harambot-phone` on the Pi. To remove network access, stop motion first, then run `sudo systemctl disable --now harambot-phone`. Forgetting the pairing on an iPhone removes only that phone’s local copy.

## Tests without hardware

From the repository root run `.venv/bin/python -m pytest -q robots/harambot-v1.1/ios/Tests/`. For Xcode UI tests, run `.venv/bin/python robots/harambot-v1.1/ios/Tests/simulated_pi.py` in a terminal, choose an iPhone simulator and use **Product → Test**. The loopback fixture runs a simulated Pi controller, camera, shutdown and Mac. The AI test uses silent samples in the simulator. Stop the fixture with Control-C.

Obstacle avoidance has its own standalone test (the object view's grid, distances and filters; Vision on three rendered camera pictures; and the depth-model code kept from 2026-12-14: synthetic depth scenes, simulated floor plans for the steering, and the rendered pictures through the depth model when it is present). From `robots/harambot-v1.1/ios`:

```bash
xcrun swiftc -O -parse-as-library Tests/ObstacleAvoidanceTests.swift Harambot/ObstacleAvoidance.swift \
    Harambot/ObjectFinder.swift Harambot/DepthEstimator.swift -o /tmp/obstacle_tests && /tmp/obstacle_tests
```

The UI test `testObstacleAvoidance` runs the whole chain in the simulator (it checks that a forward stick walks straight ahead with the view on, and that nothing is outlined, as the simulator finds only people): the fixture's camera shows the pictures in `Tests/views` (rendered from the robot's MuJoCo model with the nose camera, 640x480, 25.4° below level, lens 0.293 m up), set through `http://127.0.0.1:18770/scene/<name>`.

The optional `.venv/bin/python robots/harambot-v1.1/ios/Tests/live_ai_smoke.py` asks the Codex agent, on the bridge's sign-in, to find a red circle visible only in a synthetic left view, typed instead of spoken. It uses subscription usage and never connects to the Pi, the phone or a microphone.
