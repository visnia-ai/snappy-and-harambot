"""Offline checks for the Mac bridge. No Codex sign-in, hardware or network required."""
import asyncio
import base64
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ai_bridge as ai
import ai_notes
import ai_planner

JPEG = base64.b64encode(b"\xff\xd8image\xff\xd9").decode()


class Writer:
    def __init__(self):
        self.events = []
        self.closed = False

    def write(self, packet):
        size, = struct.unpack("!I", packet[:4])
        assert size == len(packet) - 4
        self.events.append(json.loads(packet[4:]))

    async def drain(self):
        pass

    def close(self):
        self.closed = True


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.reader = asyncio.StreamReader()
        self.writer = Writer()
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.notes = ai_notes.Notes(self.folder / "Harambot AI")
        self.session = ai.Session(self.reader, self.writer, notes=self.notes)
        self.session.state = dict(available=[*ai.VIEWS, "wave", "turn_left", "forward"], tick=12, robot="stand")
        self.session.agent = AsyncMock()
        self.session.thread = "t1"

    def feed(self, **data):
        self.reader.feed_data(json.dumps(data).encode() + b"\n")

    def kinds(self):
        return [e["type"] for e in self.writer.events]

    # ------------------------------------------------------------------------------------------ pairing
    async def test_unpaired_or_second_phone_cannot_start_a_call(self):
        for busy in [False, True]:
            self.reader = asyncio.StreamReader()
            bridge = ai.Bridge(bytes(32))
            bridge.busy = busy
            self.feed(type="ai", token=base64.b64encode(bytes(32) if busy else b"other").decode())
            with patch.object(ai, "Session") as session, patch.object(ai, "setup_problem", return_value=None):
                await bridge.handle(self.reader, self.writer)
                session.assert_not_called()
            self.assertEqual(self.writer.events[-1]["type"], "error")
            self.assertIn("Pair again" if not busy else "Another AI call", self.writer.events[-1]["text"])
            self.assertTrue(self.writer.closed)

    async def test_paired_phone_hears_what_the_mac_lacks(self):
        old = "The Codex CLI on the Mac (/bin/codex, 0.140.0) is too old for AI mode: update it to 0.177 or newer."
        for codex, age, signed, words in [(None, None, False, "Install the Codex CLI"),
                                          ("/bin/codex", old, True, "The Codex CLI on the Mac (/bin/codex, 0.140.0)"),
                                          ("/bin/codex", None, False, "Sign the AI bridge in")]:
            self.writer = Writer()
            self.reader = asyncio.StreamReader()
            bridge = ai.Bridge(bytes(32))
            self.feed(type="ai", token=base64.b64encode(bytes(32)).decode())
            with patch.object(ai, "find_codex", return_value=codex), patch.object(ai, "signed_in", return_value=signed), \
                    patch.object(ai, "too_old", return_value=age), patch.object(ai, "Session") as session:
                await bridge.handle(self.reader, self.writer)
                session.assert_not_called()
            self.assertEqual(self.writer.events[-1]["type"], "error")
            self.assertTrue(self.writer.events[-1]["text"].startswith("Paired. " + words))
            self.assertFalse(bridge.busy)

    # ------------------------------------------------------------------------------------------ the call
    async def test_offer_starts_one_codex_voice_call_over_webrtc(self):
        await self.session.call("v=0 offer")
        method, params = self.session.agent.request.await_args.args
        self.assertEqual(method, "thread/realtime/start")
        self.assertEqual(params["transport"], {"type": "webrtc", "sdp": "v=0 offer"})
        self.assertEqual((params["version"], params["outputModality"], params["threadId"]), ("v3", "audio", "t1"))
        self.assertEqual(params["prompt"], ai_planner.VOICE)
        with self.assertRaises(ValueError):
            await self.session.call("v=0 again")

    async def test_call_events_reach_the_phone(self):
        await self.session.notify("thread/realtime/sdp", dict(threadId="t1", sdp="v=0 answer"))
        await self.session.notify("thread/realtime/started", dict(threadId="t1", version="v3"))
        await self.session.notify("thread/realtime/transcript/delta", dict(threadId="t1", role="assistant", delta="Hi"))
        await self.session.notify("thread/realtime/transcript/delta", dict(threadId="t1", role="user", delta="find it"))
        await self.session.notify("thread/realtime/sdp", dict(threadId="other", sdp="not ours"))
        self.assertEqual(self.writer.events, [dict(type="answer", sdp="v=0 answer"), dict(type="live"),
                                              dict(type="speech", text="Hi"), dict(type="heard", text="find it")])

    async def test_call_failure_ends_the_session(self):
        await self.session.notify("thread/realtime/error", dict(threadId="t1", message="requires API key auth"))
        with self.assertRaises(ai.PlannerError) as error:
            await self.session.ended
        self.assertIn("Voice call failed", str(error.exception))

    async def test_an_old_app_is_told_to_update(self):
        self.feed(type="audio", audio="AAAA")
        with self.assertRaises(ai.PlannerError) as error:
            await self.session.phone()
        self.assertIn("Update the Harambot app", str(error.exception))

    async def test_spoken_cancel_interrupts_the_running_turn(self):
        await self.session.notify("turn/started", dict(threadId="t1", turn=dict(id="u7")))
        self.session.waiting = asyncio.get_running_loop().create_future()
        for part in ["st", "op", " moving"]:
            await self.session.notify("thread/realtime/transcript/delta", dict(threadId="t1", role="user", delta=part))
        self.assertIn({"type": "cancel"}, self.writer.events)
        self.assertEqual(self.session.waiting.result()["ok"], False)
        self.session.agent.request.assert_awaited_with("turn/interrupt", {"threadId": "t1", "turnId": "u7"}, timeout=5)
        self.assertEqual(self.session.words, " moving")

    async def test_watchdog_interrupts_a_long_turn(self):
        await self.session.notify("turn/started", dict(threadId="t1", turn=dict(id="u1")))
        self.session.turn_deadline = 0
        watchdog = asyncio.create_task(self.session.watchdog())
        await asyncio.sleep(.8)
        watchdog.cancel()
        self.session.agent.request.assert_awaited_with("turn/interrupt", {"threadId": "t1", "turnId": "u1"}, timeout=5)
        self.assertIn(dict(type="status", text="Task timed out. Please try again."), self.writer.events)

    # ------------------------------------------------------------------------------------------ robot tools
    async def test_look_returns_pictures_in_order_with_keys(self):
        self.session.action = AsyncMock(side_effect=[JPEG, ai.PlannerError("No fresh camera view."), JPEG])
        result = await self.session.tool(dict(tool="look", arguments=dict(views=["left", "down", "front", "left"])))
        self.assertTrue(result["success"])
        texts = [i["text"] for i in result["contentItems"] if i["type"] == "inputText"]
        images = [i["imageUrl"] for i in result["contentItems"] if i["type"] == "inputImage"]
        self.assertEqual(texts[:3], ["Picture 1 · left", "1 · down: no picture (No fresh camera view.)", "Picture 1 · front"])
        self.assertEqual(images, ["data:image/jpeg;base64," + JPEG] * 2)
        self.assertIn("Available now:", texts[-1])
        self.assertEqual(list(self.session.captures), ["1 · left", "1 · front"])

    async def test_look_rejects_unknown_views(self):
        for views in [[], ["behind"], "front", None]:
            result = await self.session.tool(dict(tool="look", arguments=dict(views=views)))
            self.assertFalse(result["success"])

    async def test_note_views_labels_the_phone_map_and_marks_found(self):
        self.session.captures = {"1 · left": 4, "1 · front": 5}
        result = await self.session.tool(dict(tool="note_views", arguments=dict(
            labels={"1 · left": "sofa", "1 · front": "red mug on the rug", "9 · up": "ceiling"}, found="1 · front")))
        self.assertTrue(result["success"])
        marks = [e for e in self.writer.events if e["type"] == "landmark"]
        self.assertEqual(marks, [dict(type="landmark", view="1 · left", label="sofa", id=4, found=False),
                                 dict(type="landmark", view="1 · front", label="red mug on the rug", id=5, found=True)])
        bad = await self.session.tool(dict(tool="note_views", arguments=dict(labels={"1 · left": "x"}, found="1 · up")))
        self.assertFalse(bad["success"])

    async def test_unlabelled_pictures_still_reach_the_map(self):
        self.session.captures = {"2 · right": 9}
        await self.session.notify("turn/completed", dict(threadId="t1", turn=dict(id="u1")))
        self.assertIn(dict(type="landmark", view="2 · right", label="unlabelled", id=9, found=False), self.writer.events)
        self.assertEqual(self.session.captures, {})

    async def test_turns_move_the_viewpoint_and_tricks_report_only_acceptance(self):
        self.session.action = AsyncMock(side_effect=["Sent a short turn left command. Travel is unmeasured.",
                                                     "Pi accepted Wave."])
        turned = await self.session.tool(dict(tool="act", arguments=dict(action="turn_left")))
        self.assertEqual(self.session.position, 2)
        self.assertIn("Look again", turned["contentItems"][0]["text"])
        waved = await self.session.tool(dict(tool="act", arguments=dict(action="wave")))
        self.assertTrue(waved["contentItems"][0]["text"].startswith("Pi accepted Wave."))
        self.assertEqual(self.session.position, 2)

    async def test_unavailable_or_declined_actions_fail(self):
        self.session.state["available"] = ["front"]
        result = await self.session.tool(dict(tool="act", arguments=dict(action="turn_left")))
        self.assertFalse(result["success"])
        self.assertIn("not available", result["errorMessage"])
        self.assertFalse(self.writer.events[1:])  # only the status line: nothing sent to the robot
        for name in ["shutdown", "arm", None]:
            self.assertFalse((await self.session.tool(dict(tool="act", arguments=dict(action=name))))["success"])
        self.assertFalse((await self.session.tool(dict(tool="torque_off", arguments={})))["success"])

    async def test_recheck_capabilities_before_dispatch(self):
        with self.assertRaises(ai.PlannerError):
            await self.session.action("backward")
        self.assertFalse(self.writer.events)

    async def test_replayed_results_are_ignored_and_bad_frames_fail(self):
        phone = asyncio.create_task(self.session.phone())
        try:
            for i, jpeg in enumerate([JPEG, "AAAA"], 1):
                task = asyncio.create_task(self.session.action("front"))
                await asyncio.sleep(.01)
                self.feed(type="result", id=i - 1, ok=True, jpeg="AAAA")
                self.feed(type="result", id=i, ok=True, jpeg=jpeg)
                if i == 1:
                    self.assertEqual(await task, JPEG)
                else:
                    with self.assertRaises(ai.PlannerError):
                        await task
        finally:
            phone.cancel()
            await asyncio.gather(phone, return_exceptions=True)

    async def test_pose_sends_fractions_of_the_manual_ranges_and_returns_a_picture(self):
        self.session.state["available"] += ["pose", "frame"]
        self.session.request = AsyncMock(return_value=dict(ok=True, message="Posed.", jpeg=JPEG))
        result = await self.session.tool(dict(tool="pose", arguments=dict(
            head_yaw=30, head_pitch=-15, left_arm_lift=67.5, right_arm_forward=-60, seconds=5)))
        self.assertTrue(result["success"])
        self.session.request.assert_awaited_once_with("pose", seconds=5, pose=dict(
            left=.5, right=0, yaw=.5, pitch=-.5, left_forward=0, right_forward=-1))
        self.assertIn(dict(type="inputImage", imageUrl="data:image/jpeg;base64," + JPEG), result["contentItems"])
        self.assertEqual(list(self.session.pictures), ["1 · pose 1"])
        self.assertIn("1 · pose 1", self.session.captures)
        for bad in [dict(head_pitch=45), dict(left_arm_lift=-1), dict(head_yaw="30"), dict(seconds=60),
                    dict(seconds=1), dict(elbow=10), dict(head_yaw=float("nan"))]:
            self.assertFalse((await self.session.tool(dict(tool="pose", arguments=bad)))["success"], bad)
        self.session.request.assert_awaited_once()
        self.session.request = ai.Session.request.__get__(self.session)
        self.session.state["available"] = ["front", "frame"]  # not standing
        self.assertIn("not available", (await self.session.tool(dict(tool="pose", arguments={})))["errorMessage"])

    async def test_camera_returns_frames_without_moving(self):
        self.session.state["available"] += ["frame"]
        self.session.action = AsyncMock(side_effect=[JPEG, JPEG])
        result = await self.session.tool(dict(tool="camera", arguments=dict(frames=2, interval_s=.2)))
        self.assertEqual(self.session.action.await_args_list, [unittest.mock.call("frame")] * 2)
        texts = [i["text"] for i in result["contentItems"] if i["type"] == "inputText"]
        self.assertEqual(texts[:2], ["Picture 1 · camera 1", "Picture 1 · camera 2"])
        self.assertIn("camera yes", texts[-1])
        for frames, interval in [(0, 1), (5, 1), ("2", 1), (2, .1), (2, 9)]:
            bad = await self.session.tool(dict(tool="camera", arguments=dict(frames=frames, interval_s=interval)))
            self.assertFalse(bad["success"])

    async def test_screenshots_go_to_the_scratch_pad(self):
        self.session.state["available"] += ["frame"]
        self.session.action = AsyncMock(side_effect=[JPEG, JPEG])
        await self.session.tool(dict(tool="look", arguments=dict(views=["left"])))
        earlier = await self.session.tool(dict(tool="screenshot", arguments=dict(picture="1 · left")))
        fresh = await self.session.tool(dict(tool="screenshot", arguments=dict(label="Red mug, kitchen!")))
        saved = sorted((self.notes.root / "captures").iterdir())
        self.assertEqual([p.name.split("_", 2)[-1] for p in saved], ["1-left.jpg", "red-mug-kitchen.jpg"])
        self.assertTrue(all(p.read_bytes() == base64.b64decode(JPEG) for p in saved))
        self.assertIn("captures/", earlier["contentItems"][0]["text"])
        self.assertEqual(len([i for i in earlier["contentItems"] if i["type"] == "inputImage"]), 0)
        self.assertEqual(len([i for i in fresh["contentItems"] if i["type"] == "inputImage"]), 1)
        missing = await self.session.tool(dict(tool="screenshot", arguments=dict(picture="7 · up")))
        self.assertIn("1 · left", missing["errorMessage"])

    async def test_notes_stay_inside_the_scratch_pad(self):
        tool = self.session.tool
        wrote = await tool(dict(tool="notes_write", arguments=dict(path="maps/kitchen.md", text="# Kitchen\n")))
        self.assertTrue(wrote["success"], wrote)
        await tool(dict(tool="notes_write", arguments=dict(path="maps/kitchen.md", text="Mug by the sink.\n",
                                                            mode="append")))
        read = await tool(dict(tool="notes_read", arguments=dict(path="maps/kitchen.md")))
        self.assertEqual(read["contentItems"][0]["text"], "# Kitchen\nMug by the sink.\n")
        listed = (await tool(dict(tool="notes_list", arguments={})))["contentItems"][0]["text"]
        self.assertIn("maps/kitchen.md", listed)
        self.assertIn("MEMORY.md", listed)
        outside = self.folder / "outside.md"
        outside.write_text("secret")
        (self.notes.root / "maps" / "link.md").symlink_to(outside)
        for path in ["../outside.md", str(outside), ".git/config.md", "maps/../../outside.md", "maps/link.md",
                     "", None, "a\nb.md", "maps"]:
            for name, extra in [("notes_read", {}), ("notes_write", dict(text="x"))]:
                result = await tool(dict(tool=name, arguments=dict(path=path, **extra)))
                self.assertFalse(result["success"], (name, path))
        self.assertEqual(outside.read_text(), "secret")
        for path, text, mode in [("run.py", "x", "replace"), ("a.md", "x" * 70_000, "replace"),
                                 ("a.md", "x", "overwrite"), ("a.md", 5, "replace")]:
            self.assertFalse((await tool(dict(tool="notes_write", arguments=dict(path=path, text=text, mode=mode))))
                             ["success"], path)
        (self.notes.root / "captures" / "room.png").write_bytes(b"\x89PNG")
        image = await tool(dict(tool="notes_read", arguments=dict(path="captures/room.png")))
        self.assertEqual(image["contentItems"][1]["imageUrl"], "data:image/png;base64," + base64.b64encode(b"\x89PNG").decode())

    async def test_each_call_starts_from_the_harness_and_the_memory(self):
        self.notes.ensure()
        (self.notes.root / "MEMORY.md").write_text("Keys usually on the hall shelf.\n" + "x" * 9000)
        text = ai_planner.instructions(self.notes)
        self.assertTrue(text.startswith("# Harambot's planner"))
        self.assertNotIn("<!--", text)
        for tool in ai_planner.TOOLS:
            self.assertIn(f"`{tool['name']}", text, tool["name"])
        self.assertIn("Keys usually on the hall shelf.", text)
        self.assertIn("shorten it", text)
        self.assertIn("- MEMORY.md", text)

    async def test_act_takes_a_bounded_duration_for_turns_and_walking_only(self):
        self.session.action = AsyncMock(return_value="Sent 1.5 s of turn left.")
        self.assertTrue((await self.session.tool(dict(tool="act", arguments=dict(action="turn_left", seconds=1.5))))
                        ["success"])
        self.session.action.assert_awaited_once_with("turn_left", seconds=1.5)
        for action, seconds in [("wave", 1), ("forward", 5), ("forward", .1), ("forward", True)]:
            result = await self.session.tool(dict(tool="act", arguments=dict(action=action, seconds=seconds)))
            self.assertFalse(result["success"], (action, seconds))
        self.session.action.assert_awaited_once()

    async def test_a_new_run_empties_only_the_temporary_notes(self):
        self.notes.ensure()
        self.assertFalse(self.notes.begin_run(None))  # no evidence of a new run: nothing cleared
        self.assertTrue(self.notes.begin_run("run-1"))
        (self.notes.root / "run" / "NOTES.md").write_text("Facing the sofa, viewpoint 3.")
        (self.notes.root / "run" / "captures").mkdir()
        (self.notes.root / "run" / "captures" / "a.jpg").write_bytes(b"x")
        (self.notes.root / "maps" / "lounge.md").write_text("Sofa on the north wall.")
        (self.notes.root / "captures" / "keep.jpg").write_bytes(b"x")
        self.session.run_id = "run-1"
        self.assertIn("Facing the sofa", self.session.opening())  # same run: its notes come back
        for bad in ["", "../x", "a" * 65, 7]:
            self.assertFalse(self.notes.begin_run(bad))
        self.session.run_id = "run-2"
        text = self.session.opening()
        self.assertIn("run/ was just emptied", text)
        self.assertNotIn("Facing the sofa", text)
        self.assertEqual(list((self.notes.root / "run").iterdir()), [])
        self.assertEqual((self.notes.root / "maps" / "lounge.md").read_text(), "Sofa on the north wall.")
        self.assertTrue((self.notes.root / "captures" / "keep.jpg").exists())
        self.assertIn("Harambot's memory", (self.notes.root / "MEMORY.md").read_text())
        # The marker is out of the agent's reach.
        for name in ["notes_read", "notes_write"]:
            self.assertFalse((await self.session.tool(dict(tool=name, arguments=dict(path=".run", text="{}"))))
                             ["success"])
        self.session.state["available"] += ["frame"]
        self.session.action = AsyncMock(return_value=JPEG)
        saved = await self.session.tool(dict(tool="screenshot", arguments=dict(label="cup", temporary=True)))
        self.assertIn("run/captures/", saved["contentItems"][0]["text"])

    async def test_torque_notice_clears_the_run_without_a_call(self):
        self.notes.ensure()
        self.notes.begin_run("old")
        (self.notes.root / "run" / "NOTES.md").write_text("stale")
        bridge = ai.Bridge(bytes(32), notes=self.notes)
        self.feed(type="ai", token=base64.b64encode(bytes(32)).decode(), run="new", notice=True)
        with patch.object(ai, "Session") as session, patch.object(ai, "setup_problem", return_value="no Codex"):
            await bridge.handle(self.reader, self.writer)
            session.assert_not_called()
        self.assertEqual(self.writer.events[-1], dict(type="ok"))
        self.assertFalse((self.notes.root / "run" / "NOTES.md").exists())
        self.assertEqual(self.notes.run()["run"], "new")
        # A wrong token clears nothing.
        (self.notes.root / "run" / "NOTES.md").write_text("kept")
        self.reader = asyncio.StreamReader()
        self.feed(type="ai", token=base64.b64encode(b"x" * 32).decode(), run="newer", notice=True)
        await bridge.handle(self.reader, self.writer)
        self.assertEqual((self.notes.root / "run" / "NOTES.md").read_text(), "kept")

    async def test_dictated_requests_become_turns_and_answers_come_back_as_text(self):
        self.session.voice = "dictation"
        self.session.agent.request = AsyncMock(return_value=dict(turn=dict(id="u9")))
        await self.session.say("find my red mug")
        method, params = self.session.agent.request.await_args.args
        self.assertEqual(method, "turn/start")
        self.assertEqual(params["input"], [dict(type="text", text="find my red mug", text_elements=[])])
        self.assertEqual(self.session.turn, "u9")
        await self.session.say("and the keys")  # busy: not a second turn
        self.assertEqual(self.session.agent.request.await_count, 1)
        self.assertIn("Still working", self.writer.events[-1]["text"])
        await self.session.notify("item/completed", dict(threadId="t1", item=dict(type="agentMessage",
                                                                                     text="It is on the sofa.")))
        self.assertIn(dict(type="speech", text="It is on the sofa."), self.writer.events)
        await self.session.say("stop")
        self.session.agent.request.assert_awaited_with("turn/interrupt", {"threadId": "t1", "turnId": "u9"}, timeout=5)
        self.session.voice = "realtime"  # the realtime voice speaks the answer itself
        await self.session.notify("item/completed", dict(threadId="t1", item=dict(type="agentMessage", text="x")))
        self.assertNotIn(dict(type="speech", text="x"), self.writer.events)

    async def test_the_phone_hears_the_voice_mode_and_dictation_is_checked(self):
        self.feed(type="say", text=" " * 3)
        with self.assertRaises(ValueError):
            await self.session.phone()
        self.assertIn("Voice mode: dictation", ai_planner.instructions(self.notes, voice="dictation"))
        self.assertIn("Answer in English", ai_planner.instructions(self.notes, voice="realtime"))

    async def test_disconnect_ends_the_session_and_its_capture(self):
        capture = asyncio.create_task(self.session.action("front"))
        phone = asyncio.create_task(self.session.phone())
        await asyncio.sleep(.02)
        self.assertIsNotNone(self.session.waiting)
        self.reader.feed_eof()
        with self.assertRaises(ConnectionError):
            await phone
        capture.cancel()
        await asyncio.gather(capture, return_exceptions=True)
        self.assertIsNone(self.session.waiting)


class CodexClientTests(unittest.IsolatedAsyncioTestCase):
    """The app-server client: tool calls go to the bridge in their own tasks; nothing else is granted."""
    async def test_tool_calls_answered_and_other_requests_refused(self):
        stdout, written = asyncio.StreamReader(), []

        class Stdin:
            def write(self, data):
                written.append(json.loads(data))

            async def drain(self):
                pass

        process = type("P", (), {"stdin": Stdin(), "stdout": stdout})()
        notes = []

        async def notify(method, params):
            notes.append(method)

        async def tool(params):
            return dict(success=True, contentItems=[dict(type="inputText", text=params["tool"])])

        client = ai_planner.Codex(process, notify, tool)
        for event in [dict(id=1, method="item/tool/call", params=dict(tool="look", arguments={})),
                      dict(id=2, method="item/commandExecution/requestApproval", params={}),
                      dict(method="turn/started", params=dict(turn=dict(id="u")))]:
            stdout.feed_data(json.dumps(event).encode() + b"\n")
        await asyncio.sleep(.05)
        replies = {r["id"]: r for r in written}
        self.assertEqual(replies[1]["result"], dict(success=True, contentItems=[dict(type="inputText", text="look")]))
        self.assertEqual(replies[2]["error"]["code"], -32601)
        self.assertEqual(notes, ["turn/started"])
        request = asyncio.create_task(client.request("thread/start", {}))
        await asyncio.sleep(.01)
        stdout.feed_data(json.dumps(dict(id=written[-1]["id"], error=dict(message="no"))).encode() + b"\n")
        with self.assertRaises(ai_planner.PlannerError):
            await request
        stdout.feed_eof()
        await asyncio.sleep(.01)
        self.assertEqual(notes[-1], "codex/exited")
        await client.close()

    async def test_a_failing_event_is_skipped_and_an_exit_says_why(self):
        stdout, seen = asyncio.StreamReader(), []

        class Process:
            stdin = None
            returncode = 101

            def __init__(self):
                self.stdout = stdout

            async def wait(self):
                return 101

        async def notify(method, params):
            seen.append((method, params))
            if method == "thread/realtime/transcript/delta":
                raise TypeError("bad delta")

        log = Path(self.enterContext(tempfile.TemporaryDirectory())) / "codex.log"
        log.write_text("WARN starting\nERROR realtime sideband closed\n")
        with patch.object(ai_planner, "CODEX_LOG", log), patch("sys.stderr", io.StringIO()) as stderr:
            client = ai_planner.Codex(Process(), notify, None)
            for event in [dict(method="thread/realtime/transcript/delta", params=dict(delta=None)),
                          dict(method="turn/started", params={}), "not json"]:
                stdout.feed_data((event if isinstance(event, str) else json.dumps(event)).encode() + b"\n")
            stdout.feed_eof()
            await asyncio.wait_for(client.reader, 3)
        methods = [m for m, _ in seen]
        self.assertEqual(methods, ["thread/realtime/transcript/delta", "turn/started", "codex/exited"])
        self.assertEqual(seen[-1][1]["message"],
                         f"Codex stopped (exit code 101): ERROR realtime sideband closed Its log: {log}")
        self.assertIn("bad delta", stderr.getvalue())
        self.assertIn("not JSON", stderr.getvalue())

    def test_the_newest_codex_wins_and_an_old_one_is_refused(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, version in [("brew", "0.140.0"), ("local", "0.177.4"), ("odd", "nonsense")]:
            path = folder / name
            path.write_text(f"#!/bin/sh\necho codex-cli {version}\n")
            path.chmod(0o755)
        brew, local, odd = (str(folder / n) for n in ("brew", "local", "odd"))
        # Robot Studio's PATH finds the old Homebrew copy first; the newer one still wins.
        self.assertEqual(ai_planner.find_codex([brew, odd, None, str(folder / "missing"), local, brew]), local)
        self.assertIsNone(ai_planner.find_codex([None, str(folder / "missing")]))
        self.assertIsNone(ai_planner.too_old(local))
        self.assertIn("too old for AI mode", ai_planner.too_old(brew))
        self.assertIn("unknown version", ai_planner.too_old(odd))

    async def test_tools_offer_only_robot_actions(self):
        names = {t["name"] for t in ai_planner.TOOLS}
        self.assertEqual(names, {"look", "camera", "screenshot", "pose", "act", "note_views", "notes_list",
                                 "notes_read", "notes_write"})
        act = next(t for t in ai_planner.TOOLS if t["name"] == "act")
        self.assertEqual(set(act["inputSchema"]["properties"]["action"]["enum"]), set(ai_planner.MOVES))
        self.assertNotIn("stop", ai_planner.MOVES)
        self.assertIn("shell_tool", ai_planner.FEATURES_OFF)
