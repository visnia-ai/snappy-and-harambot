# Realtime voice front end

The baseline way of working with Agent Eyes: the wearer talks with OpenAI's Realtime model through the glasses' own
microphone. They hear it in AirPods paired with an iPhone near them, while the laptop that runs the front end can be
elsewhere on the same Wi-Fi. The model uses the glasses' camera as a tool, the way a coding agent uses screenshots in
a game's feedback loop, and it hands bigger jobs to Claude Code or Codex. There is no speaker in the glasses.

```
glasses ── Wi-Fi: /audio (:82) 16 kHz PCM ──▶ laptop                                       OpenAI Realtime
  mic, camera, button                         software/agent_eyes_realtime.py               gpt-realtime-2.1
                                                │ resample to 24 kHz ── WebSocket ────────▶ ┌──────────────────┐
                                                │ Player (paced, 40 ms slices) ◀── audio ── │ semantic VAD,    │
                                                │ Glasses (bridge): stills, bursts (:81),   │ speech-to-speech,│
                                                │   pins, hold-to-talk         tool calls ─ │ tools            │
                                                │ Jobs: claude -p / codex exec ─▶ results   └──────────────────┘
iPhone (Safari page) ◀── LAN: WebSocket ───────┘ software/phone_out.py: page + voice + transcript
  AirPods                                      session folder ~/agent-eyes/<date_time>/ (frames, jobs, transcript)
```

The MCP server mode (`software/agent_eyes_bridge.py`, `docs/software.md`) is unchanged and still the way a Claude
Code or Codex session gets eyes on its own. The realtime front end is a second program. It reuses the bridge's
`Glasses` class.

## What was verified (OpenAI's live docs, 2026-11-13)

| Fact | Source |
|---|---|
| Current model `gpt-realtime-2.1` (also `gpt-realtime-2.1-mini`, `gpt-realtime-2`, `gpt-realtime-1.5`, `gpt-realtime`, `gpt-realtime-mini`). Input text, audio, **image**. Output text, audio. 128k context, function calling, reasoning effort `minimal` to `xhigh` (default `low`) | developers.openai.com/api/docs/models/gpt-realtime-2.1, `-mini`; client events reference |
| WebSocket `wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1` with `Authorization: Bearer`. `session.update` with `type: "realtime"`, `audio.input/output.format {"type": "audio/pcm", "rate": 24000}` (mono 16-bit LE), `audio.input.turn_detection` (`semantic_vad` with `eagerness`, or `server_vad`), `tools`, `truncation {type: retention_ratio, token_limits.post_instructions}` | guides voice-websockets, realtime-conversations, realtime-vad; client events reference |
| Images: `conversation.item.create`, a user message with `{"type": "input_image", "image_url": "data:image/jpeg;base64,..."}`. Audio messages: `{"type": "input_audio", "audio": <base64 PCM>}` | realtime-conversations ("Image inputs", "Send full audio messages") |
| Tools: the call arrives in `response.done` (`output[].type == "function_call"`, `call_id`, `arguments`). Answer with a `function_call_output` item, then `response.create` | realtime-conversations ("Function calling") |
| Barge-in over WebSocket: the client plays the audio, so on `input_audio_buffer.speech_started` it stops playback and sends `conversation.item.truncate` (`item_id`, `content_index`, `audio_end_ms` = what was heard). The server cancels the response itself (`response.done`, status `cancelled`) | realtime-conversations ("Interruption and Truncation") |
| Prices per 1M tokens: **gpt-realtime-2.1**: text in $4 (cached $0.40), text out $24, audio in $32 (cached $0.40), audio out $64, image in $5 (cached $0.50). **gpt-realtime-2.1-mini**: text $0.60 / $0.06 / $2.40, audio $10 / $0.30 / $20, image $0.80 / $0.08 | developers.openai.com/api/docs/pricing and the model pages |
| Audio tokens: 1 per 100 ms of the user's audio, 1 per 50 ms of the model's. Costs accrue per response (input and output tokens). Bandwidth and the open connection are free, so idle time costs nothing | guide voice-latency-cost |
| Also new: **GPT-Live** (`gpt-live-1`, `wss://api.openai.com/v1/live/sessions`). It is full duplex and delegates to a backend (OpenAI's Responses, or "client delegation" to any agent). Billed **$0.05 per minute** of session, per second, plus the backend. Its voice model takes **no images** (model page: "Unsupported modalities: image, video", checked 2026-11-16); pictures go to the backend. Built as `--api live`, see "GPT-Live" below | guides live, live-delegation, voice-websockets?api=live; model page gpt-live-1 |

**Assumed, not verified**: how many tokens a 1280 x 720 or 2560 x 1920 JPEG costs the Realtime model (no published
figure found; the estimates below assume about 1,000 for a 720p frame). The model's time to first audio (not
published). Every
latency in the budget below is an estimate until measured with the glasses.

## Audio path

### In: the glasses' microphone (the default, `--mic glasses`)

The firmware flashed on 2026-11-14 streams the PDM microphone live. `GET /audio?s=&gain=` on port 80 is redirected
to the glasses' own audio server on port 82, so it runs alongside a camera burst on :81 and port 80 keeps answering.
The body is raw 16 kHz 16-bit mono PCM, in real time, sent in pieces of `chunk` ms (20-1000; the firmware's default
is 250 since 2026-11-20). The piece length is heat against delay: the bench session measured the chip after 2 min
from 41 C at 51 C with 20 ms pieces, 46 C with 100 ms, 42 C with 250 ms (`out/heat/2026-11-20_*.json`); and a piece
is heard only once it is complete, so its length is added to the delay before the model hears a word. The front end
asks for `chunk=100` (`--mic-chunk`). Checked on the glasses 2026-11-20: with `chunk=100` the stream arrives in
bursts 99 ms apart (median; 188 ms at most) at 32.5 kB/s, with `chunk=250` 222 ms apart at 33.3 kB/s; nothing is
lost either way. The DC offset
is removed and the signal amplified `gain` times (default 16; quiet room rms ~200, speech should peak ~16,000). A
stream ends by itself after `s` seconds (1-300). The front end asks for 300 s and renews at once when one ends: the
selftest crosses three renewals with no gap. It resamples to the API's 24 kHz and sends 20 ms appends (a burst's
worth at once). While `/audio` runs the LED is lit; Wi-Fi power save stays on since 2026-11-20. What the bursts
change downstream: the half-duplex gate and the talk-over detector count 20 ms appends, so they work as before, but
on sound up to one piece old (covered by `--half-tail`, 0.6 s); the recorder's microphone track is placed on the
wall clock one piece late; GPT-Live gets its input in bursts (it took 20 ms appends before; bursts of 100 ms are not
yet tried in a spoken session).

| Mic | Added latency (estimate) | Notes |
|---|---|---|
| `glasses` (live `/audio`; default) | +100-200 ms (a 100 ms piece, then Wi-Fi) | 12 cm from the mouth, travels with the wearer. Costs battery while it runs (not measured). Holding the look button records nothing meanwhile (the firmware answers 409 if /audio is asked for during a held-button recording; the front end retries) |
| `glasses-ptt` (hold the look button) | the utterance's length + ≤ 0.25 s poll + fetch | No VAD. The recording goes in as one audio message with the frame from the moment the wearer started talking |
| `laptop` (this Mac's input device) | ~20-40 ms built-in | For sitting at the laptop. ffmpeg's avfoundation input |
| `none` | - | Type on the phone page or in the terminal |

### Out: the phone (the default, `--player phone`)

The front end serves a small page (`software/phone_out.py`) on the LAN, on port 8765 with a random key in the URL. It
prints the URL at start, for example `http://192.168.1.20:8765/?k=…`. The wearer opens it in Safari on the iPhone
their AirPods are paired with and taps **Start listening**. Safari only allows audio after a tap.

- **The voice**: the page opens a WebSocket to the same port. The laptop sends raw 24 kHz PCM as binary messages,
  paced by the Player in 40 ms slices at most 120 ms ahead of real time. The page schedules each slice with Web Audio
  behind a 60 ms jitter buffer. Safari resamples to the phone's rate, and iOS routes it to the AirPods.
- **Barge-in**: when the VAD hears the wearer, the laptop sends `{"type": "flush"}` and the page stops every scheduled
  slice. What was already on its way is at most ~0.2 s, and the front end truncates the model's item where the wearer
  stopped hearing it.
- **The page also shows** the model's words as it speaks them, what it is doing ("looking", "handing a job to
  claude", "job j1 done"), a **Stop talking** button (interrupts the model and cancels its response), **Mute glasses
  mic**, and a text box to type instead of speaking.
- **Why this route**: it needs nothing installed on the phone. Web Audio over a WebSocket keeps the latency to the
  pacing lead plus the LAN (a few ms), and a barge-in can drop queued audio at once. An `<audio>` element on a live
  HTTP stream would survive the screen locking, but Safari buffers such streams for seconds and cannot flush them on
  a barge-in. WebRTC from the laptop would need a media stack in Python. AirPlay or Bluetooth from the laptop cannot
  reach AirPods that are paired with the phone.
- **Limits** (iOS, not yet tried on the user's iPhone): iOS suspends a page's audio when the screen locks or Safari
  goes to the background. Keep the page in front with the screen on (Settings → Display & Brightness → Auto-Lock:
  Never while using it, or Guided Access). Safari's Wake Lock API would do this from the page, but it needs HTTPS,
  and this is plain HTTP on the LAN. The page reconnects by itself if the laptop restarts. macOS may ask once to allow
  incoming connections for Python.
- **Security**: anyone on the Wi-Fi who has the URL with its key can listen and send text. The key is new each run.
  Nothing listens without it (403).

`--player laptop` plays on this Mac's own output instead, through ffmpeg's audiotoolbox (when the wearer is at the
laptop). `--player null` is silent (tests).

**Echo**: with AirPods the model cannot hear itself, so the wearer can talk over it (`--duplex full`, the default).
If the phone's or the laptop's loudspeaker plays while the glasses' or laptop's mic listens, use `--duplex half`: the
mic is muted while the model talks plus 0.3 s, so barge-in is by the page's Stop button instead.

### Latency budget: end of speech to first sound (estimates, to be measured)

| Hop | Glasses mic → phone → AirPods | Laptop mic → laptop speaker |
|---|---|---|
| Capture (the glasses: 100 ms pieces since 2026-11-20), Wi-Fi to the laptop | 100-200 ms | 20-40 ms |
| Upload to OpenAI (Luxembourg; one way) | 40-80 ms | 40-80 ms |
| End of turn: semantic VAD at `eagerness=high` (server VAD: 400 ms of silence) | 200-500 ms | 200-500 ms |
| Model to first audio (reasoning `low`) | 300-700 ms (assumed) | 300-700 ms |
| Download (one way) | 40-80 ms | 40-80 ms |
| Player lead, LAN, page jitter buffer | 70-190 ms | 20-50 ms |
| Bluetooth to the AirPods (A2DP) | 150-250 ms | - |
| **Total** | **~0.8-1.9 s** | **~0.6-1.4 s** |
| A `look(fast)` adds | ~0.1-0.4 s (bench: 0.1 s with the camera awake; ~0.2 s more to wake it) | |
| A `look(full)` adds | ~2.2 s (bench: 2.2 s for 448 kB, autofocus included) | |

The largest items are turn detection and the model itself, not the glasses or the phone. `--eagerness high` and
`--reasoning low` are the defaults for that reason. `--model gpt-realtime-2.1-mini` should be faster still (not
measured).

## Frames: on demand, not periodic

The model gets frames through tools, not as a running feed, for two reasons:

- **Heat and battery.** The camera sleeps 5 s after its last frame and wakes in about 0.2 s for a still. The firmware
  flashed on 2026-11-14 measured 41 °C idle with the camera asleep, against 51 °C after streaming with the first
  firmware. Streams are short bursts (`/stream?s=&fps=` on port 81, at most 60 s) that end by themselves, and only
  `clip` and `watch` start one.
- **Cost.** Every image stays in the conversation and is read again, cached, at every later response. A frame every
  2 s for an hour would be 1,800 images: about 1.8M fresh image tokens, ~$9 on gpt-realtime-2.1 (at the assumed
  1,000 tokens a frame), before they are re-read.

| Tool | What the model gets | When it is for |
|---|---|---|
| `look(detail)` | `fast`: a 1280 x 720 still (~0.2-0.4 s; the camera wakes for it, or a running burst's newest frame). `full`: a fresh autofocused 2560 x 1920 still (~1.7 s, 150-200 kB) | before saying anything about the scene; `full` for small text, part numbers, displays |
| `clip(seconds, count)` | films 1-10 s now at 5 fps and returns up to 4 frames as **one 2 x 2 contact sheet**, each labelled with its age (one image instead of four) | motion now: what the wearer is doing, whether something moves |
| `recent(seconds, count)` | the same contact sheet from the clips and watches of the last ≤ 30 s; empty if none ran | "what just happened" after a clip or watch |
| `watch(seconds, every_s, speak)` | a burst films for ≤ 60 s and a frame goes in every ≥ 1 s. `speak=false`: added quietly, and the model sees them at the next turn. `speak=true`: it is asked after each frame and stays quiet unless something matters. `seconds=0` stops it and its burst | following a step ("tell me when it's aligned"), the game-dev feedback loop |
| `save(note, detail)` | saves the current frame or a full still to `<session>/frames/` and returns the path | anything a worker or a later turn needs |
| `delegate(agent, task, images)` | starts `claude -p` (Claude Code) or `codex exec` (Codex) in the background and returns a job id at once. The answer comes back as a message (≤ 1,500 characters; the full text is in `<session>/jobs/<id>.txt`) and the model sums it up | code, CAD, files, research, anything over a minute |
| `jobs()`, `cancel_job(job)` | the jobs and their state; stop one | |
| `status()` | battery, chip temperature, Wi-Fi signal, stream rate | |

The **look button** goes to the model on its own. A short press pins a full still, which is sent at once with "look
at this" and a request to respond. Every frame the model was shown is saved, so a worker can be given its path.

Workers cannot see the conversation, so the model is told to write the whole task with the image paths. Claude Code
reads images with its Read tool, and Codex takes `-i <path>` (pass `--codex "codex exec -i {images} {prompt}"` if
wanted). Workers run in `--workdir` with their own permission settings. `claude -p` cannot stop to ask for a permission, so a
tool it is not already allowed is refused. Set its allowed tools or permission mode in its own settings, not here.

## Barge-in

1. The server's VAD hears the wearer start speaking and sends `input_audio_buffer.speech_started`. By default it
   cancels the running response itself.
2. The client flushes the player (the sound stops within ~0.1 s) and sends `conversation.item.truncate` with the
   milliseconds actually played. The model then knows where it was cut off.
3. Responses are serialised: one at a time. Tool results, pins, finished jobs and typed lines that arrive during a
   response ask for the next one only when it ends. A response with several tool calls gets one `response.create`
   after the last result.

## Cost per hour (estimates; the program prints the real figure from `response.done` usage when it ends)

An "active helper" hour: the wearer talks 8 minutes, the model talks 8 minutes, ~150 responses (tool calls
included), 40 looks and 2 one-minute watches (80 images), conversation capped at 16k tokens re-read per response
(`--max-context`).

| Item | gpt-realtime-2.1 | gpt-realtime-2.1-mini |
|---|---|---|
| Wearer's audio: 480 s x 10 tokens/s = 4.8k fresh | $0.15 | $0.05 |
| Model's audio: 480 s x 20 tokens/s = 9.6k | $0.61 | $0.19 |
| Model's text and reasoning, ~5k (assumed) | $0.12 | $0.01 |
| Images: 80 x ~1k (assumed) fresh | $0.40 | $0.06 |
| Re-read context: 150 x ~10k = 1.5M, ~80 % cached (assumed) | ~$0.6 + ~$3 uncached (mixed rates) | ~$0.1 + ~$0.8 |
| **Total** | **~$2-5 an hour of active use** | **~$0.6-1.5** |
| Idle (nobody talking, no watch) | ~$0: billing is per response | ~$0 |

Noise that the VAD takes for speech creates responses, and those cost money. In a noisy room use `--vad server`,
push-to-talk (`--mic glasses-ptt`), or `--mic laptop` with a headset. For comparison, GPT-Live would be a flat $3 an hour of open
session plus its backend. Claude Code and Codex jobs are billed by their own plans.

## Realtime with the page and the recorder (2026-11-16)

`--api realtime` (the default) with `--record` or `--player laptop|phone` now runs through the same page and
recorder as GPT-Live (`RT` and `Sessions` in `software/agent_eyes_live.py`): Start/End session and the live view on
the page, `demo.mp4` and `demo_overlay.mp4`, pictures prepared by `views()` (a quick look: the newest stream frame,
contrast raised; a full look: the still whole and in four quarters), and `record_measurement` with its
confirmation. The key comes from the environment or `--env-file`. It was tried because GPT-Live's answers took
about 12 s through its backend; here the voice model sees the picture itself.

First real Realtime session (typed questions, real glasses, 36 s, recorded): `session.update` accepted as written,
a quick look returned in 0.0 s from the running stream and a full one in 1.8 s, both pictures were described, the
recording was written. Tokens: 3,700 text in, 2,300 image in, 620 audio out; the program's estimate $0.075. Not yet
tested: speech in and out, barge-in with a real server, reading the calipers' display.

First spoken Realtime take (18:36, loudspeakers, half duplex), from its audio tracks: a "yes" was answered in
1.4 s; "measure this" got a spoken preamble at 1.5 s, the still at 5 s and the reading at 9.2 s; a request to find
resellers was handed to a Codex worker, which failed (Codex's own configuration names a model its account cannot
use). Changes after it, none yet confirmed in a spoken take:

- Rules for this mode (`RT_RULES`): tools at once and silently, one short sentence, no greetings.
- A sharp still is taken as soon as a sentence of more than 1.2 s ends, so `look(full)` finds it ready.
- `--duplex talkover`: as half duplex, but the mic opens when the wearer speaks over the voice (0.12 s at more
  than three times the voice's level at the mic, learnt while it plays, and above 1200 RMS); the voice is stopped
  and the last 0.3 s of the mic go in first. The thresholds are a first guess; the log prints both levels when it
  opens.
- `--web-search`: a `look_up` tool that asks the Responses API (`--backend`, its `web_search` tool) in the
  background and brings the answer back as a message. Tried typed: shops and prices for a RAM kit came back in
  11 to 15 s. Billed per search to the same key.
- The worker tools (`delegate`, `jobs`, `cancel_job`) are off in this mode unless `--workers`.

## Codex: work on the Mac by voice (`--codex-on`, 2026-11-19)

`software/codex_worker.py`. With `--codex-on` the agent (the GPT-Live backend, or the Realtime model) gets three
tools: `codex(task, images)`, `codex_status`, `codex_cancel`. `codex` returns at once; Codex's steps show on the
page and in the terminal; its last message comes back as a message item with a `response.create`, and the voice
says it. One Codex conversation per program: the first task is `codex exec --json`, later ones `codex exec resume
<thread>`, so follow-ups remember. Tasks run one at a time, in order. Codex works in `--workdir` with the user's own
`~/.codex/config.toml` (model, sandbox `workspace-write`, approvals) unless `--codex-sandbox` or `--codex-model`
say otherwise, and has the glasses as an MCP server (`agent_eyes_bridge.py`), so it can look.

The binary: the ChatGPT app's (`/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex`, 0.163) is found
first. The `codex` on PATH here (npm, 0.142.0) is too old for the account's models ("requires a newer version of
Codex"; with the configured `gpt-6.1-sol`, "not supported when using Codex with a ChatGPT account"): that is why the
worker of 2026-11-16 failed.

Tested 2026-11-19 with GPT-Live, typed requests, sandbox `read-only`, in `software/`: "count the Python files and
their lines" went voice model, backend, Codex (27 s: it read the project's CLAUDE.md files first, then counted: 7
files, 3,512 lines), and the voice said the result; the follow-up "which is the longest?" resumed the same Codex
conversation and answered in 11 s. Not tested: by speech; a task that writes files; Codex looking through the
glasses; the Realtime mode with Codex; cancelling.

Pictures are no longer taken before the model asks (2026-11-19, the user's call). In GPT-Live the still starts when
the backend's `look` call first appears (`response.output_item.added`), a little before the call is complete. A
frame from the running video is not a substitute for reading: on four takes whose stills were read correctly, the
video frame from just before was read right once (20.63) and wrong three times (28.88 for 21.07, 20.11 for 20.71,
24.98 for 20.98). The video is not focused; the still is.

## GPT-Live (`--api live`, since 2026-11-16)

GPT-Live now uses client delegation by default. It keeps listening and speaking while Agent Eyes analyzes requested
glasses frames with GPT-6 Luna and sends longer jobs to the configured Codex worker if `--codex-on` is enabled.
Finished results wait until both the wearer and the assistant have paused. Use `--duplex full` with headphones or
`--duplex talkover` with speakers. Speaker talk-over filters out the assistant's playback, then opens the mic and
forwards the start of the utterance when it detects the wearer speaking over it. `--mic laptop` selects the Mac's
microphone if the glasses microphone is unavailable. The earlier server-managed behavior is available with
`--live-delegation responses` and is the mode described below.

`software/agent_eyes_live.py`, started through `agent_eyes_realtime.py --api live`. It is the second way to run the
front end, built for the demo in `docs/demo.md`; the Realtime model stays the default because it sees the pictures
itself.

How it differs:

| | Realtime (`--api realtime`) | GPT-Live (`--api live`) |
|---|---|---|
| Who sees the pictures | The voice model | A backend model (`--backend`, default `gpt-6-luna`) that OpenAI runs; the voice model hands it anything visual ("Responses delegation") |
| Tools | Called by the voice model | Called by the backend: `look`, `clip`, `recent`, `watch`, `save`, `status`, and `record_measurement` (writes `measurements.csv` with a full still) |
| Turn taking | The server's VAD events; the client truncates on a barge-in | The model listens and speaks on one continuous stream both ways; there are no turn or barge-in events |
| Price | Per token, nothing while idle | $0.05 a minute while the session is open, plus the backend's tokens |

Verified on the wire with a real session (2026-11-16):

- Connect to `wss://api.openai.com/v1/live/sessions` with `Authorization: Bearer`; no other header was needed.
- First message `session.start` with `session: {model, instructions, audio: {format: {type: "audio/pcm", rate:
  24000}, output: {voice}}, delegation: {type: "responses", responses: {model, instructions, tools, tool_choice,
  parallel_tool_calls, reasoning}}}`. The server answers `session.started`.
- Microphone: `session.input_audio.append` (base64 PCM), continuously. Voice: `session.output_audio.delta`,
  continuously, silence included, in real time. The program plays only the chunks louder than a threshold and the
  silence inside speech.
- Transcripts arrive as `session.input_transcript.delta` and `session.output_transcript.delta` fragments; a line is
  written once its speaker has paused for a second.
- Backend work arrives wrapped: `{"type": "response.event", "event": {...}}`. A tool call is a nested
  `response.output_item.done` whose item is a `function_call`. The answer is `response.item.create` with a
  `function_call_output`, then (our addition, as the guide's "Add images and visual context" describes)
  `response.item.create` with a user message holding the still as `input_image`, then `response.create`. In the test
  the backend described the picture, so image items are accepted this way.
- `session.close` is answered by `session.closed` with the final `usage.seconds`.

Pictures are prepared for the backend (`views()`): contrast stretched, and a full still sent whole plus as four
overlapping quarters at half the camera's resolution, because a still sent whole is shrunk until a display's digits
are a few pixels tall. On the first take's still of the calipers (dark room, display at the frame's edge) the backend
then read 20.93, and 20.79 on the second take's still, which is what the display shows in the enlarged pictures.

The Mac's speaker (`--player laptop`) is the phone page opened in the Mac's own browser since 2026-11-16 (click
Start listening). The ffmpeg players failed in the demo's first two takes: `ffmpeg -f audiotoolbox` played nothing
after a pause in its input and, fed silence through the pauses, stopped reading and jammed the player (no voice in
the room, then none in the recording either); ffplay stayed silent after a pause too. Checked with the Mac's
microphone: through the page, three phrases with pauses of 4 to 11 s between them were all audible. `--player
ffmpeg` keeps the old route (ffplay, writes that cannot block), for the Realtime front end's use; it is not reliable.

The page also runs the sessions (`Sessions` in `agent_eyes_live.py`): its Start/End session button sends
`{"type": "session", "on": bool}`; the program keeps one connection to the glasses, one page and one player, and
gives each session its own folder, GPT-Live connection, microphone stream and recording. `/frame.jpg?k=` serves the
page's live view (the newest stream frame while recording, else a quick still, one a second at most, only while the
page's Live view box is ticked). Tested with the real glasses and API: two sessions started and ended from the page
in a row, each writing its video.

A stutter in the voice (third take) came from the page: it put a small gap in front of every piece of audio that
arrived with less than 60 ms queued, so speech broke up and fell behind. Pieces now follow each other without a gap
while anything is queued, and speech starts 150 ms ahead only after a real pause. Not yet confirmed by ear.

Where an answer's time goes (take of 18:25 on 2026-11-16, from its audio tracks and capture times; question ended
at 0): the voice's "let me check" began at 2.7 s; the picture was saved at 6.0 s; the answer began at 11.9 s. A
turn in which the backend took a quick look and then a full one took 12.2 s. On the Mac, preparing a still takes
0.15 s. The rest is the two models and the camera: the voice model handing over (about 2.5 s), the backend deciding
to look (1 to 2 s), the still (2 to 2.5 s), the backend reading it (3.5 s at reasoning `low`, 2.3 s at `none`,
measured alone on a calipers still, the reading right both ways), and the voice model taking the finding (about 2 s).
Since then: `--backend-reasoning none` is the default; a sharp still is taken as soon as the backend is handed the
question, so `look` finds it ready (1.4 s instead of over 2 in the one test); `look` has no quick/full choice, so
one look per question. Expected about 8 to 9 s (estimate, not yet measured in a spoken take). The log now prints
the seconds since your last word at each step.

The backend keeps at most 128 items and 4 MB of input per session (error `response_input_buffer_full`, met in the
second take). A full still is therefore sent as five JPEGs of about 60 kB (0.4 to 0.6 MB with base64), a quick one
as one of 80 kB: about eight full stills per session. The program warns from 3 MB; start a new session then.

Half duplex (`--duplex half`, for loudspeakers): while the model's output is louder than the threshold, and for
`--half-tail` seconds after (0.6 by default), silence is sent in place of the microphone. Measured with the Mac's
speakers: the microphone track is silent during the voice and no echo follows it. Full duplex needs earbuds.

`--record` films the session (`docs/demo.md`, "What you get"): the glasses stream in 60 s bursts back to back at
`--record-fps` (10), the newest frame is written on a steady clock, and a full still stops the stream for its two
seconds (the camera does one thing at a time), so the video holds its last frame meanwhile.

Not tested: talking over the voice in full duplex; the Stop button's `session.instructions.append`; `watch` and the
look button with the backend; sessions longer than a minute.

## Firmware

Since 2026-11-20 (bench session): `/set?chunk=&idle=&xclk=&cpu=&ps=&audio_awake=&vcm=&txp=` changes the audio piece
length, the camera's idle time before sleep and other settings while running, and `/status` reports them. The camera
sleeps 1.5 s after its last frame, also while `/audio` runs, so a preview of one still a second keeps it awake: the
page's Live view is off unless ticked. The glasses answer at `agent-eyes.local` (mDNS); where that does not
resolve, the commands in these documents take their IP address instead.

Everything the front end needs is in the firmware flashed on 2026-11-14 (bench session, tested on the real glasses):

| Port | What | Notes |
|---|---|---|
| 80 | `/status`, `/capture?res=720p\|full`, `/pin.jpg`, `/voice.*`, `/record?s=` | stills on demand: the camera sleeps 5 s after its last frame and wakes in ~0.2 s; autofocus once per full still (2560 x 1920) |
| 81 | `/stream?s=&fps=` (port 80 answers 307 to it) | bursts, ≤ 60 s, ≤ 15 fps, ending by themselves |
| 82 | `/audio?s=&gain=` (port 80 answers 307 to it) | raw 16 kHz 16-bit mono PCM in pieces of `chunk` ms (20-1000, default 250), `s` 1-300 (default 30), `gain` 1-64 (default 16), DC offset removed; LED lit while it runs, Wi-Fi power save on; 409 while a held button records |

Each server has its own task, so a burst, the audio and `/status` run at the same time (bench: a 2 s burst and
`/status` during a 4 s `/audio`). The low-battery deep sleep is compiled out until the battery divider is fitted.

Still open, optional: push button events (`/events`, server-sent events) instead of the bridge polling `/status` 4
times a second. That would save ~125 ms on average from press to the model.

## Running it

```bash
export OPENAI_API_KEY=...                  # from your OpenAI account; never in the repository
cd robots/agent-eyes
../../.venv/bin/python software/agent_eyes_realtime.py --glasses http://agent-eyes.local
```

It prints the phone page's URL. Open it in Safari on the iPhone with the AirPods (same Wi-Fi), tap **Start
listening**, keep the screen on and talk.

- `agent-eyes.local` works where the laptop resolves mDNS. Python could not in the bench session's sandbox, so pass
  the IP.
- At the laptop instead: `--mic laptop --player laptop` (and `--duplex half` without earbuds).
- Without the glasses: `../../.venv/bin/python software/fake_glasses.py --port 8099 &` (stream and audio take 8100
  and 8101, as the glasses' 81 and 82), then add `--glasses http://127.0.0.1:8099`.
- Selftest, no key, no network, no hardware: `../../.venv/bin/python software/agent_eyes_realtime.py --selftest`
  (`software/realtime_selftest.py`: a scripted stand-in for the Realtime server, the fake glasses and a phone client,
  18 checks: session; the live mic through its redirect and three renewals; no stream by default and look; barge-in;
  parallel tool calls with a clip through the stream port's redirect; the worker's result; the look button;
  hold-to-talk; watch; the phone page's key, paced voice, flush on barge-in, and Stop/Mute buttons; then GPT-Live against a scripted stand-in: start, half duplex, a
  backend tool call with its image item, record_measurement and the recording).
- Options: `--model gpt-realtime-2.1-mini`, `--mic glasses|laptop|glasses-ptt|none`, `--mic-gain 16`,
  `--mic-renew 300`, `--player phone|laptop|null`, `--phone-port 8765`, `--mic-device ':0'` (list devices:
  `ffmpeg -f avfoundation -list_devices true -i ''`), `--duplex full|half`, `--vad semantic|server`, `--eagerness`,
  `--reasoning`, `--voice`, `--max-context`, `--claude "claude -p {prompt}"`, `--codex "codex exec {prompt}"`,
  `--workdir`, `--stream` (continuous, warm; not the default), `--save ~/agent-eyes`.
- Needs the repository's `.venv` (websockets, numpy, Pillow), and ffmpeg (Homebrew) only for `--mic laptop` or
  `--player laptop`.
- Every session writes `~/agent-eyes/<date_time>/`: `frames/` (every frame the model saw, pins, saves), `jobs/` (the
  workers' answers) and `transcript.jsonl` (the model's spoken text).

**Tested** (2026-11-14):

- The selftest passed 13/13, three runs in a row.
- The phone page in a desktop browser at phone width: Start, a tone played through Web Audio, transcript lines, and
  Stop and Mute reaching the session.
- The ffmpeg player on this Mac: silence plays, stops on a flush and restarts.
- The bridge's MCP selftest passes against the fake glasses, and against the real glasses (bench session).

**Not tested**:

- A real Realtime session (no API key used).
- The page on the user's iPhone with AirPods.
- The front end against the real glasses' `/audio`.
- Every latency and cost figure above.

## Later

- If the phone page should keep playing with the screen locked: an HTTPS page (a local certificate the iPhone
  trusts) for Safari's Wake Lock, or a small native app.
- A local WebRTC page for echo cancellation, so a loudspeaker can work full duplex.
- GPT-Live with client delegation to Claude Code as the backend (today its backend is OpenAI's, "GPT-Live" above).
- Input transcription (`audio.input.transcription`, billed separately), to keep the wearer's words in the transcript.
- Measure the latency budget at M0 with the real glasses and earbuds.
