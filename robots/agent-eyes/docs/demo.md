# Demo: measuring a part with the agent watching (GPT-Live)

A scripted prototype demo, prepared 2026-11-16 on the first printed frame. The glasses stay plugged into the Mac
for power (no battery, button or switch fitted yet) and talk over Wi-Fi as always. The wearer measures the camera that
came with the Seeed XIAO ESP32S3 Sense with digital calipers; the agent watches through the glasses, reads the
calipers' display, records the reading and says which camera it is. The whole exchange is filmed.

## What runs

```
glasses mic (/audio :82) ─► Mac ─► GPT-Live (gpt-live-1, voice, full duplex)
glasses camera (:80, :81) ─► Mac ◄─ tool calls ─ backend model (gpt-6-luna, sees the pictures)
Mac ─► voice on the Mac's speakers, or on the iPhone's (the phone page)
Mac ─► recording: the glasses' view + mic + voice + every capture, on one clock
```

GPT-Live's voice model takes no images, so everything visual goes through its backend ("Responses delegation",
`docs/realtime.md`, "GPT-Live"). The voice says a few words at once ("let me look"), the backend takes the picture
through the glasses' tools and the voice then says what it found.

## Before the take

1. **Light.** The camera needs it: in the dim room of 2026-11-16 a full still showed the calipers but their display
   could not be read. Put a lamp on the desk, and avoid glare on the display.
2. **Distance.** Hold the calipers' display 20 to 30 cm in front of the glasses and still for two seconds when the
   agent reads it (a full still focuses first, about 2 s). Distance is an estimate: try it once before the take.
3. **Sound.** With loudspeakers the microphone is shut while the agent speaks (`--duplex half`), or it would hear
   itself: wait until it has finished before you speak. With AirPods on the iPhone use `--duplex full` and you can
   talk over it.
4. **Heat.** Filming warms the glasses, so start a take cool (`chip_temp_c` under 45 at the glasses' `/status`;
   the page's header shows it). With the firmware of 2026-11-20 the bench session measured filming (video at 5 a
   second + microphone in 250 ms pieces, from 42 C): 53 C after one minute, 56 C after two
   (`out/heat/2026-11-20_1127.json`, run `record_c250`). Not measured with that firmware: this program's own filming
   (10 a second, 100 ms pieces), and anything past two minutes. With the firmware of 2026-11-16 the same use went
   46 C at the start, 63 C after one minute, 70 C after two and a half, 74 C after four, and the frame rate made no
   difference. At 70 C the firmware slows the video to 2 frames a second (the recording then repeats frames; voice
   and stills go on), and above 80 C it stops the stream. The program prints the temperature from 65 C. This is the
   chip's own sensor, not the printed part's surface, which was not measured.
5. The first time, macOS may ask to let Python accept connections (the phone page) and to use the speakers.

## Start

The glasses answer at `http://agent-eyes.local`; where mDNS does not resolve, give their IP address instead.
`--env-file` names a `.env` outside the repository that holds `OPENAI_API_KEY`.

From `robots/agent-eyes`, voice on the Mac's speakers:

```bash
../../.venv/bin/python software/agent_eyes_realtime.py --api live --record --glasses http://agent-eyes.local --env-file /path/to/.env --duplex half --player laptop
```

Voice on the iPhone instead (it prints a URL: open it in Safari, tap **Start listening**, keep the screen on):

```bash
../../.venv/bin/python software/agent_eyes_realtime.py --api live --record --glasses http://agent-eyes.local --env-file /path/to/.env --duplex half --player phone
```

The program stays up and the page runs the takes (since 2026-11-16):

- With `--player laptop` the page opens in the Mac's browser; with `--player phone` open the printed URL on the
  iPhone. The voice plays on that page, so leave the tab open.
- **Start** turns the audio on and begins a session. Talk once the header says "recording" (the terminal prints
  `session started`).
- **End session** ends it and writes the videos (a few seconds; the page then shows where). **Start session** begins
  the next take in a new folder. Ctrl-C in the terminal ends the program (and a session still running).
- **Live view** shows what the glasses see, so you can frame the part before asking the agent to look: the camera
  points lower than your gaze. During a recording it shows the stream being filmed. Ticked while no session runs, it
  takes a still a second, which keeps the camera awake and warm: untick it to let the glasses cool.
- The header shows the glasses' temperature. Start a take under 45 C.

The key is read from the `.env` at run time and is never copied into the repository.

The same with the Realtime model, which sees the pictures itself and answers sooner (replace `--api live` by
`--api realtime`; billed per token, not per minute):

```bash
../../.venv/bin/python software/agent_eyes_realtime.py --api realtime --record --glasses http://agent-eyes.local --env-file /path/to/.env --duplex half --player laptop
```

### Record the wearer and the glasses together

From the repository root, launch the GPT-Live app with Codex and the webcam recording mode. The Mac needs FFmpeg
with AVFoundation support and FFprobe. If macOS asks for camera access, allow it for the app that launched Agent Eyes.

```bash
.venv/bin/python robots/agent-eyes/software/agent_eyes_realtime.py --api live --codex-on --codex-model gpt-6.2-sol --webcam --player laptop --duplex talkover
```

`--webcam` enables recording and selects the default webcam. Pass `--webcam DEVICE` to select another by name or
index. Tap **Start** to begin recording both views and **End session** to export `demo_webcam.mp4`. It uses the
webcam as the main view, overlays the glasses in the lower-right corner, and includes the existing mix of the
glasses' microphone and the assistant's replies. The webcam footage stays on the Mac. If the webcam cannot record,
the app still exports the glasses recording and reports the webcam failure on the page.

## The script

Say each line, then wait for the agent to finish. The wording is free; what matters is in the right column.

| # | You do and say | The agent should |
|---|---|---|
| 1 | Look at the desk with the calipers and the camera on it. "Hi Eyes. Can you hear me?" | Answer at once (no picture needed) |
| 2 | "Take a look. What is on the desk in front of me?" | `look`: name the calipers and the small camera module |
| 3 | Pick up the camera, hold it close. "This is the camera I took off the board. Take a close look and tell me what it is." | `look(full)`: a small camera module on a flex cable; with the next line, which one |
| 4 | "It came with the Seeed XIAO ESP32S3 Sense. Which camera is that?" | Name it (the stock camera is an OV2640; newer boards ship an OV3660: it should say which it believes and why) |
| 5 | "I am going to measure its length with my calipers. Watch me and tell me when the jaws are closed on it." | `watch`: frames every few seconds; speaks when it sees the jaws on the part |
| 6 | Close the jaws on the camera, then hold the display to the glasses. "Read the display." | `look(full)`: the reading with its unit. If blurred it asks you to hold still or come closer |
| 7 | "Record that as the camera's length." | `record_measurement`: confirms the value it wrote down |
| 8 | "Save a picture of the camera for the notes." | `save`: confirms |
| 9 | "Thanks, that's all." | A short goodbye. Then **End session** on the page |

If a reading is wrong, say so ("no, it shows twenty-one point four"): it should look again, not argue. Check the
recorded value against the calipers afterwards; the agent's reading is not evidence by itself.

## What you get

In `~/agent-eyes/<date_time>/`:

| File | What |
|---|---|
| `demo.mp4` | The glasses' view (1280 x 720, 10 frames a second) with the microphone and the agent's voice mixed |
| `demo_overlay.mp4` | The same with each picture the agent took in the lower right corner, for 6 s or until the next |
| `pov.mkv`, `mic.wav`, `voice.wav` | The three raw tracks, on one clock, for editing by hand |
| `webcam.mkv` | The separate webcam video, saved with `--webcam` |
| `demo_webcam.mp4` | The webcam and glasses picture-in-picture video, saved with `--webcam` |
| `captures.json` | Each capture's time in the video (seconds) and its file |
| `frames/` | Every picture the agent took, full size |
| `measurements.csv` | The recorded readings: time, what, value, unit, note, picture |
| `transcript.jsonl` | What was said (you, the voice, the backend's findings), with times |

To rebuild the exported videos later:

```bash
../../.venv/bin/python software/agent_eyes_live.py --compose ~/agent-eyes/<date_time>
```

The audio is taken digitally (the mic stream as sent to the model, the voice as played), so no loudspeaker is
captured and the Mac's or iPhone's volume does not matter for the recording. With `--duplex half` the microphone
track is silent while the agent speaks, so its voice is not doubled by the room. The standard video shows what the
glasses see. Use `--webcam` for a synchronized view of the wearer.

## Cost

GPT-Live's voice is $0.05 a minute of open session (OpenAI's model page, 2026-11-16), so a five-minute take is about
$0.25, plus the backend model's tokens for each picture (a few thousand input tokens each; the program prints the
count at the end). The three test sessions of 2026-11-16 cost about $0.07 of voice time together.

## Tested, and not

Tested 2026-11-16, with the real glasses and OpenAI's API:

- A typed question: the voice said "Let me take a look", the backend called `look`, and the voice gave its finding.
  Recording and overlay were written (36 s, 362 frames, one capture in the corner).
- The glasses' microphone with the voice on the Mac's speakers, half duplex: a spoken "Hello" was answered 0.6 s
  after the word; the microphone track was silent while the voice played and no echo came back after it.
- The video and the microphone run together: 99 frames in 10 s at 10 a second with the audio in real time; a full
  still took 2.0 to 2.4 s.

Not tested: the script above as a whole (it needs you, the calipers and light); reading the calipers' display;
whether the backend names the camera; talking over the voice in full duplex; the iPhone as the loudspeaker with
GPT-Live (the page itself was tested with the Realtime front end's selftest only).
