# Software: firmware, bridge, agents

```
glasses (XIAO ESP32-S3)                laptop                                       agent
camera, mic, button, LED   --Wi-Fi-->  software/agent_eyes_bridge.py   --MCP-->    Claude Code / Codex
HTTP: /capture /stream(:81)           stills on demand, short bursts, pins,       look, watch, recent, pinned,
/status /pin.jpg /voice.*              speech-to-text (Whisper)                    wait_for_pin, wait_for_voice,
                                       or --drive: one agent turn per utterance    voice, status

baseline voice front end (docs/realtime.md):
glasses /audio (:82) --> software/agent_eyes_realtime.py <--WebSocket--> OpenAI gpt-realtime-2.1
                         --LAN--> page in the iPhone's Safari --> AirPods
                         tools: look, clip, recent, watch, save, delegate (Claude Code / Codex), jobs, status
```

## Firmware (`firmware/agent_eyes/agent_eyes.ino`)

Compiled and run on the bench 2026-11-14 (esp32 core 3.3.12, "OV5640 Auto Focus for ESP32 Camera" 0.1.1): Wi-Fi,
stills, short streams, the microphone and the button input work. It uses esp32-camera (OV5640: 1280 x 720 for the
stream, 2560 x 1920 QSXGA for stills), the core's PDM I2S driver (mic CLK GPIO42, DATA GPIO41) and the IDF HTTP server,
and it advertises itself as `agent-eyes.local`.

- Build and upload: `arduino-cli compile -b esp32:esp32:XIAO_ESP32S3:PSRAM=opi -u -p /dev/cu.usbmodem…` (Arduino IDE:
  board "XIAO_ESP32S3", PSRAM "OPI PSRAM", the default partition, 3 MB app; the XIAO has 8 MB of flash and lists no
  "Huge APP"). The sketch takes 31 % of the app partition.
- Wi-Fi: copy `secrets.h.example` to `secrets.h` (git-ignored) and fill it in; 2.4 GHz only. It may name a second
  network (`WIFI_SSID2`, `WIFI_PASS2`): the glasses join whichever they find.
- HTTP on port 80: `/status`, `/capture` (720p in about 0.2 s; `?res=full`: 2560 x 1920, autofocused, about 1.7 s,
  150-200 kB), `/pin.jpg`, `/voice.wav` and `/voice.jpg`, `/record?s=N` (records N s as if the button were held: bench
  tests without touching the pads). `/stream` on port 80 answers 307 to port 81, where the stream has a server of its
  own: a stream holds its server's task while it runs, and on port 80 nothing else answered meanwhile (seen on the
  bench). A stream ends by itself: `?s=10&fps=5` are the defaults, 60 s and 15 fps at most.
- Heat (measured on the board, 2026-11-20: `firmware/heat_test.py`, results in `out/heat/`; the chip's own sensor,
  two minutes from about 41 °C, on USB). The heat follows how continuously the radio works, not the camera:

  | Use | Chip after 2 min |
  |---|---|
  | idle: on Wi-Fi, camera asleep | 36 °C |
  | camera awake, nothing sent | 43 °C |
  | live microphone, sent every 20 ms (the first `/audio`) | 51 °C |
  | live microphone, sent every 100 / 250 / 500 ms | 46 / 42 / 41 °C |
  | microphone (250 ms) + a 720p still every 10 s / every 3 s | 44 / 45 °C (59 °C before the fixes) |
  | filming: video 5 fps + microphone | 56 °C (61 °C before; 70 °C after 2.5 min in `docs/demo.md`) |

  So: `/audio` sends 250 ms of sound at a time (`?chunk=` asks for 20-1000 ms; a task of its own reads the
  microphone into a 2 s buffer, so nothing is lost while a send waits on the radio) and leaves Wi-Fi power save on;
  the sensor goes to standby 1.5 s after its last frame (`camera_asleep` in `/status`), also while the microphone
  streams and from power-up, and wakes in about 0.2 s; autofocus runs once per still. Worth only 1-3 °C each: the
  camera's clock (20 MHz kept: at 10 MHz a full still takes 3.4 s, not 1.7), the CPU's (160 MHz), the transmit power
  (13 dBm). The sensor's pads drive at 1x (register 0x302C, Seeed's note). `/set?chunk=&idle=&xclk=&cpu=&ps=&
  audio_awake=&vcm=&txp=` changes these while it runs, for tests; `/status` reports them. Continuous video keeps the
  radio busy whatever the settings: other users of this board report the same or worse (Seeed's forum, "My XIAO
  ESP32S3 with camera attached is overheating"), and Seeed ships it with heat sinks.
- Look button (D1, to GND): a short press pins a focused full still (`/pin.jpg`, the `pins` counter in `/status`).
  Holding it records speech for up to 30 s (`/voice.wav`, 16 kHz mono, with the frame from the start at `/voice.jpg`;
  the `utterances` counter). The button counts as released only after 60 ms open (a hand-held jumper bounced one hold
  into two recordings).
- Microphone: its output sits about 1440 above zero and is quiet (speech at glasses distance peaked near 1000 of
  32767, 5-8 times the room noise), so each recording has its mean removed and is scaled until its loudest sample is at
  half of full scale (32x at most). Whisper base.en transcribed the bench test clips correctly.
- LED (D0): lit while any frame is sent, blinking while recording. It is driven from the same code paths that
  send, so the camera cannot stream with the LED dark.
- Governor: 2 fps at most above 70 °C chip temperature, no stream above 80 °C.
- Low battery: deep sleep (woken by switching off and on) only once a cell has been seen above 3.6 V since power-up and
  after 10 s below 3.4 V. Without a cell or the divider, D2 floats; a hand near it read as 2.5-3.4 V and put the board
  to sleep on the bench (USB and Wi-Fi gone until replugged), three times, before this rule.
- Wi-Fi transmit power 13 dBm, modem sleep on (also while the microphone streams).

Endpoints are mirrored by `software/fake_glasses.py`, which serves drawn frames, a button press every 4 s and an
utterance every 5 s, so the bridge and the agent setup can be tested without hardware.

## Bridge (`software/agent_eyes_bridge.py`)

Python 3, standard library only. The camera sleeps until it is asked (the firmware of 2026-11-14: the board and camera
get warm streaming). So by default the bridge takes stills on demand, and it streams only short bursts
(`/stream?s=&fps=`, at most 60 s, on the glasses' port 81) when the agent wants motion. As an MCP server over stdio it
gives the agent:

| Tool | Returns |
|---|---|
| `look(detail)` | `fast`: a 1280 x 720 still (~0.2-0.4 s: the camera wakes for it; a running burst's newest frame if there is one); `full`: a fresh autofocused 2560 x 1920 still (~1.7 s) |
| `watch(seconds, fps, count)` | films a burst now (≤ 60 s, ≤ 15 fps) and returns `count` frames spread over it, oldest first |
| `recent(seconds, count)` | up to 6 frames from the bursts of the last 30 s, oldest first (empty if none ran) |
| `pinned()` | frames the wearer pinned since the last call |
| `wait_for_pin(timeout_s)` | waits for the wearer to point and press, returns that frame |
| `wait_for_voice(timeout_s)` | waits for the wearer to speak, returns the words (text) and the frame from that moment |
| `voice()` | what was said since the last call, with frames |
| `status()` | battery, chip temperature, Wi-Fi signal, frame rate, the bridge's own state |

Images are JPEG image content; there is no `structuredContent` (see `docs/feasibility.md` 4.7).

**Orientation.** The camera sits in the printed frame however it fits for now, so the bridge turns every picture
on arrival (`--orient none|vflip|hflip|rot180|rot90|rot270`; default from `software/glasses.json`). Measured
2026-11-16 on the first printed frame: a top-to-bottom flip (`vflip`) makes text readable. The realtime front end
uses the same setting. Redo it when the camera is remounted: take `/capture?res=720p` of some text and pick the
option that reads correctly. It costs a JPEG decode and encode per picture (about 15 ms at 1280 x 720, estimate); the
firmware could do it for nothing with the sensor's `set_vflip` (proposed, not built).

Options: `--glasses URL` (default `http://agent-eyes.local`; an IP such as `http://192.168.1.50` where Python
cannot resolve mDNS), `--stream` (60 s bursts back to back, like the first firmware's continuous stream: warm glasses;
`--on-demand` is now the default and still accepted), `--stt "cmd {wav}"` (a speech-to-text command; otherwise the first of
`mlx_whisper`, `faster_whisper`, `whisper` that is installed), `--drive "cmd {prompt}"` and `--speak` (below),
`--selftest`.

Test without hardware:

```bash
../../.venv/bin/python software/fake_glasses.py --port 8099 &      # its stream server takes 8100, as the glasses' 81
python3 software/agent_eyes_bridge.py --glasses http://127.0.0.1:8099 --selftest
```

## Connecting an agent

Claude Code:

```bash
claude mcp add agent-eyes -- python3 /path/to/robotics/robots/agent-eyes/software/agent_eyes_bridge.py
```

Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.agent-eyes]
command = "python3"
args = ["/path/to/robotics/robots/agent-eyes/software/agent_eyes_bridge.py"]
```

Then, for example: "I'm assembling the crab's leg. Watch with look() when I ask, and wait_for_voice() for my
questions."

## Realtime voice (the baseline)

`software/agent_eyes_realtime.py` lets the wearer talk with OpenAI's Realtime model (`gpt-realtime-2.1`) through the
glasses' live microphone (`/audio`). They hear it in AirPods paired with an iPhone, which opens a page the front end
serves on the LAN (`software/phone_out.py`); the laptop can be elsewhere on the same Wi-Fi. Barge-in works. The model
looks through the glasses with tools (look, clip, recent, watch, save) and hands bigger jobs to Claude Code or Codex
in the background. The design, the verified API facts, the latency budget and the cost per hour are in
`docs/realtime.md`. It needs `OPENAI_API_KEY` in the environment (never in the repository). Selftest, with no key and
no hardware: `../../.venv/bin/python software/agent_eyes_realtime.py --selftest`.

Since 2026-11-16 it also runs on GPT-Live (`--api live`, `software/agent_eyes_live.py`), whose voice model sees through
a backend model, and can film a session for a demo (`--record`): `docs/realtime.md`, "GPT-Live", and `docs/demo.md`.

## Voice through an agent turn (Whisper, --drive)

- **Speech to text** on the laptop: `pip install mlx-whisper` (Apple silicon) or `faster-whisper`; or whisper.cpp via
  `--stt "whisper-cli -m ggml-base.en.bin -nt -f {wav}"`. Nothing is installed by this repository.
- **Pulled by the agent:** the agent calls `wait_for_voice()` and answers in its own turn (you read the answer on
  screen).
- **Hands-free:** the bridge runs one agent turn per utterance and reads the answer aloud:

```bash
python3 software/agent_eyes_bridge.py --drive "claude -p --continue {prompt}" --speak
```

  `{prompt}` carries the words and the path of the frame from that moment (`{image}` is that path alone, for agents
  that take an image flag). The agent started this way needs the bridge as its MCP server too, to look again. The
  glasses serve one burst at a time, so a second bridge's `watch` waits for the first one's burst to end.

## Open software work

- Compile and bring up the firmware (milestone M0); check the OV5640 autofocus library on the core version used.
- A USB webcam (UVC) mode on the XIAO's USB-C, as a wired fallback.
- Over-the-air updates (ArduinoOTA) once the frame is closed.
- If Claude Code's MCP "channels" let a server push messages into a session, use them for voice instead of `--drive`.
- The firmware change the realtime front end proposes (`docs/realtime.md`): a continuous `/audio` stream, with modem
  sleep off while it runs. (Its other point, `/stream` blocking `/status`, was fixed on 2026-11-14: the stream has its
  own server on port 81.)
