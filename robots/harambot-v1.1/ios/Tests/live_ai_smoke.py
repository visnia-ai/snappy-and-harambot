"""Opt-in smoke test of AI mode's Codex agent, on the bridge's own Codex sign-in (ChatGPT subscription usage).

The request goes in as the iPhone's dictation would send it (voice mode "dictation", the default), and the answer must
come back as the text the phone reads aloud; a synthetic camera shows a red circle only in the left view. The agent is asked to save a screenshot and a note, in a temporary scratch pad. No Pi,
phone or microphone. Run from the repository root:
  .venv/bin/python robots/harambot-v1.1/ios/Tests/live_ai_smoke.py
"""
import asyncio
import base64
import io
import json
import struct
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ai_bridge as ai
import ai_notes

REQUEST = ("Find the red circle in the room using your camera. Save a screenshot of it, and note in MEMORY.md "
           "where it is.")


class Phone:
    """The phone's side of the link: state every 0.5 s, camera views on request; collects what the bridge says."""
    def __init__(self):
        self.input = asyncio.StreamReader()
        self.ready = asyncio.Event()
        self.frames, self.found, self.spoken = [], [], []

    def send(self, **data):
        self.input.feed_data(json.dumps(data).encode() + b"\n")

    def write(self, packet):
        size, = struct.unpack("!I", packet[:4])
        assert size == len(packet) - 4
        event = json.loads(packet[4:])
        kind = event["type"]
        if kind == "ready":
            self.ready.set()
        elif kind == "status":
            print("status:", event["text"], flush=True)
        elif kind == "speech":  # what the phone would read aloud
            print("speech:", event["text"], flush=True)
            self.spoken.append(event["text"])
        elif kind == "landmark":
            print("landmark:", event, flush=True)
            if event["found"]:
                self.found.append(event["view"])
        elif kind == "action":
            view = event["name"]
            assert view in (*ai.VIEWS, "frame"), event
            self.frames.append(view)  # "frame": the head is back at the front
            picture = Image.new("RGB", (640, 480), "#eeeeee")
            if view == "left":
                ImageDraw.Draw(picture).ellipse((120, 130, 270, 280), fill="red")
            buf = io.BytesIO()
            picture.save(buf, format="JPEG")
            self.send(type="result", id=event["id"], ok=True, jpeg=base64.b64encode(buf.getvalue()).decode())

    async def drain(self):
        pass

    def close(self):
        pass

    async def heartbeat(self):
        tick = 0
        while True:
            self.send(type="state", tick=tick, available=[*ai.VIEWS, "frame"], robot="stand")
            tick += 1
            await asyncio.sleep(.5)


async def main():
    if problem := ai.setup_problem():
        sys.exit(problem.removeprefix("Paired. "))
    phone = Phone()
    notes = ai_notes.Notes(Path(tempfile.mkdtemp(prefix="harambot-notes-")))
    session = ai.Session(phone.input, phone, notes=notes, run="smoke-run", voice="dictation")
    finished, replies = asyncio.Event(), []
    notify = session.notify

    async def watch(method, params):  # the agent's answer, which the voice would speak
        await notify(method, params)
        item = params.get("item") or {}
        if method == "item/completed" and item.get("type") == "agentMessage":
            replies.append(item.get("text", ""))
        if method == "turn/completed":
            finished.set()

    session.notify = watch
    heartbeat = asyncio.create_task(phone.heartbeat())
    run = asyncio.create_task(session.run())
    try:
        await asyncio.wait_for(phone.ready.wait(), 60)
        start = time.monotonic()
        await session.say(REQUEST)
        await asyncio.wait_for(finished.wait(), ai.TURN_LIMIT)
        print(f"Turn took {time.monotonic() - start:.1f} s. Views {phone.frames}. Codex: {' '.join(replies)!r}")
        assert phone.frames and phone.frames[0] == "front", phone.frames
        assert phone.found and phone.found[0].endswith("left"), phone.found
        assert "left" in " ".join(replies).lower(), replies
        assert phone.spoken and "left" in " ".join(phone.spoken).lower(), phone.spoken
        captures = sorted(p.name for p in (notes.root / "captures").iterdir())
        memory = (notes.root / "MEMORY.md").read_text()
        print(f"Scratch pad {notes.root}: captures {captures}; MEMORY.md ends {memory[-300:]!r}")
        assert captures, "no screenshot saved"
        assert "circle" in memory.lower(), memory
        print("PASS")
    finally:
        session.end("Smoke test over.")
        heartbeat.cancel()
        await asyncio.gather(run, heartbeat, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
