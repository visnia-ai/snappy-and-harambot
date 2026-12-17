"""Focused protocol tests. No network, servo bus, power commands or actual camera."""
import asyncio
import io
import json
import math
import os
import struct
import sys
import time
import unittest
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock, patch

import simulated_pi as fixture
from simulated_pi import phone


class Output:
    def __init__(self):
        self.data = asyncio.Queue()
        self.closed = False

    def write(self, packet):
        size, = struct.unpack("!I", packet[:4])
        assert size == len(packet) - 4
        self.data.put_nowait(packet[4:])

    async def drain(self):
        pass

    async def event(self, expected):
        async with asyncio.timeout(4):
            while True:
                data = json.loads(await self.data.get())
                if data["type"] == expected or data["type"] not in ("ping", "velocity"):
                    break
        assert data["type"] == expected, data
        return data

    def close(self):
        self.closed = True

    def is_closing(self):
        return self.closed


class RemoteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.remote = phone.Remote(bytes(32), ["stand", "dance"])
        self.reader, self.writer = asyncio.StreamReader(), Output()
        self.start = self.enterContext(patch.object(phone, "start_motion"))
        self.start.side_effect = self.fake_motion
        self.shutdown = self.enterContext(patch.object(phone, "schedule_shutdown"))
        self.idle = self.enterContext(patch.object(phone, "idle_voltage", return_value=7.9))

    async def fake_motion(self):
        self.child = await fixture.child("motion")
        return self.child

    def send(self, kind, **fields):
        self.reader.feed_data(json.dumps(dict(type=kind, tick=phone.tick(), **fields)).encode() + b"\n")

    async def connect(self):
        self.send("control", token=self.remote.token)
        task = asyncio.create_task(self.remote.handle(self.reader, self.writer))
        hello = await self.writer.event("hello")
        self.assertIn("dance", hello["policies"])
        self.assertTrue(hello["steering"])
        self.assertTrue(hello["arm_reach"])
        self.start.assert_not_called()
        return task

    async def arm(self):
        task = await self.connect()
        self.send("arm")
        self.send("heartbeat", speed=0.1)
        await self.writer.event("starting")
        await self.writer.event("ramping")
        ready = await self.writer.event("ready")
        self.assertTrue(ready["can_walk"])
        self.ready_policies = ready["policies"]
        self.stand_id = ready["stand_id"]
        return task

    async def test_pose_only_in_current_stand(self):
        def pose(token, left, right, yaw=0, pitch=0, **reach):
            self.send("heartbeat", speed=0, pose=dict(stand_id=token, left=left, right=right,
                                                      yaw=yaw, pitch=pitch, **reach))

        task = await self.arm()
        pose(self.stand_id, 0.5, 0.25, -0.5, 1, left_forward=0.4, right_forward=-0.75)
        self.assertEqual((await self.writer.event("pose"))["levels"], [0.5, 0.25, -0.5, 1, 0.4, -0.75])
        # A legacy phone still has lift and head control, with no residual pitch on either arm.
        pose(self.stand_id, 1, 0.25, -0.5, 1)
        self.assertEqual((await self.writer.event("pose"))["levels"], [1, 0.25, -0.5, 1, 0, 0])
        self.send("heartbeat", direction="left", speed=0.08)
        walk = await self.writer.event("state")
        self.assertEqual(walk["state"], "walk")
        self.assertNotIn("stand_id", walk)
        self.assertNotIn("wave", walk["policies"])
        self.assertEqual((await self.writer.event("pose"))["levels"], [0] * 6)
        pose(self.stand_id, 0, 1, 1, 1)
        # A stale Stand packet must not release the walk.
        self.assertNotEqual((await self.writer.event("velocity"))["command"], [0, 0, 0])
        self.send("heartbeat", speed=0)
        stand = await self.writer.event("state")
        self.assertNotEqual(stand["stand_id"], self.stand_id)
        self.assertIn("wave", stand["policies"])
        pose(self.stand_id, 0.5, 0.5, left_forward=0.8)
        pose(stand["stand_id"], 0.25, 1, left_forward=-0.5)
        self.assertEqual((await self.writer.event("pose"))["levels"], [0.25, 1, 0, 0, -0.5, 0])
        self.send("policy", policy="dance")
        self.assertTrue((await self.writer.event("policy"))["accepted"])
        self.assertNotIn("stand_id", await self.writer.event("state"))
        self.assertEqual((await self.writer.event("pose"))["levels"], [0] * 6)
        pose(stand["stand_id"], 1, 1, 1, -1)
        self.send("stop")
        self.assertTrue((await self.writer.event("ended"))["torque_off"])
        self.reader.feed_eof()
        await task

    async def test_expired_or_disabled_pose_never_forwards(self):
        session = phone.Session(self.reader, self.writer, [])
        session.motion = Mock()
        session.forward = AsyncMock()
        pose = dict(stand_id=1, left=0.2, right=0.6, yaw=1, pitch=0)
        command = dict(type="heartbeat", speed=0, pose=pose)
        await session.command(dict(command, tick=phone.tick()))
        session.forward.assert_not_awaited()
        session.stand_id = 1
        await session.command(dict(command, tick=phone.tick() - 600))
        session.stopping = True
        await session.command(dict(command, tick=phone.tick()))
        session.forward.assert_not_awaited()

    async def test_wave_blocks_motion_but_keeps_stop_available(self):
        task = await self.arm()
        self.send("policy", policy="wave")
        self.assertTrue((await self.writer.event("policy"))["accepted"])
        wave = await self.writer.event("state")
        self.assertEqual(wave, dict(type="state", state="wave", can_walk=False, policies=[]))
        self.send("heartbeat", direction="left", speed=0.08)
        self.send("policy", policy="sit")
        await self.writer.event("blocked")
        self.send("stop")
        self.assertTrue((await self.writer.event("ended"))["torque_off"])
        self.reader.feed_eof()
        await task

    async def test_voltage_switches_to_motion_feedback_then_resumes_idle_reads(self):
        async def sample():
            async with asyncio.timeout(3):
                while True:
                    ping = await self.writer.event("ping")
                    self.send("heartbeat", speed=0)
                    if ping["voltage_v"] is not None:
                        return ping["voltage_v"]

        task = await self.connect()
        self.assertEqual(await sample(), 7.9)
        self.idle.return_value = 7.4
        self.send("arm")
        self.send("heartbeat", speed=0)
        await self.writer.event("starting")
        await self.writer.event("ramping")
        await self.writer.event("ready")
        self.assertEqual(await sample(), 7.2)
        self.idle.assert_called_once()
        self.send("stop")
        await self.writer.event("ended")
        self.assertEqual(await sample(), 7.4)
        self.reader.feed_eof()
        await task

    async def test_busy_probe_does_not_break_heartbeats_or_reuse_old_voltage(self):
        self.idle.side_effect = [7.9, BlockingIOError()]
        with patch.object(phone, "IDLE_SAMPLE_SECONDS", 0):
            task = await self.connect()
            async with asyncio.timeout(3):
                while (await self.writer.event("ping"))["voltage_v"] is None:
                    self.send("heartbeat", speed=0)
                while (await self.writer.event("ping"))["voltage_v"] is not None:
                    self.send("heartbeat", speed=0)
            self.assertFalse(task.done())
            self.reader.feed_eof()
            await task

    async def test_unpaired_and_second_controllers_are_denied(self):
        self.send("control", token="wrong")
        await self.remote.handle(self.reader, self.writer)
        self.assertIn("rejected", (await self.writer.event("error"))["message"])
        self.reader, self.writer = asyncio.StreamReader(), Output()
        task = await self.connect()
        another, output = asyncio.StreamReader(), Output()
        another.feed_data(json.dumps(dict(type="control", token=self.remote.token)).encode() + b"\n")
        await self.remote.handle(another, output)
        self.assertIn("Another session", (await output.event("error"))["message"])
        self.reader.feed_eof()
        await task
        self.start.assert_not_called()

    async def test_walk_release_policy_and_stop(self):
        task = await self.arm()
        for direction in [*phone.control.DIRECTIONS, [0.6, -0.8]]:
            self.send("heartbeat", speed=0.12, direction=direction)
            self.assertEqual((await self.writer.event("state"))["state"], "walk")
            self.send("heartbeat", speed=0.12)
            self.assertEqual((await self.writer.event("state"))["state"], "stand")
        self.send("policy", policy="dance")
        self.assertTrue((await self.writer.event("policy"))["accepted"])
        state = await self.writer.event("state")
        self.assertEqual(state["policies"], ["stand"])
        self.assertFalse(state["can_walk"])
        self.send("policy", policy="dance")
        await self.writer.event("blocked")
        self.send("shutdown")
        await self.writer.event("blocked")
        self.shutdown.assert_not_called()
        self.send("stop")
        self.assertTrue((await self.writer.event("ended"))["torque_off"])
        self.reader.feed_eof()
        await task

    async def test_full_forward_joystick_eases_to_stand(self):
        task = await self.arm()
        self.send("heartbeat", direction=dict(drive=1, turn=0))
        self.assertEqual((await self.writer.event("state"))["state"], "walk")
        for _ in range(phone.control.WALK_ACCEL_STEPS):
            velocity = (await self.writer.event("velocity"))["command"][0]
        self.assertAlmostEqual(velocity, .25)
        self.send("heartbeat", speed=0)
        speeds = [velocity]
        steps = phone.control.walk_stop_steps(0., 25)
        for _ in range(steps - 1):
            speeds.append((await self.writer.event("velocity"))["command"][0])
        self.assertEqual((await self.writer.event("state"))["state"], "stand")
        speeds.append((await self.writer.event("velocity"))["command"][0])
        self.assertEqual(speeds[-1], 0)
        self.assertTrue(all(0 < a - b < .04 for a, b in zip(speeds, speeds[1:])))
        self.send("stop")
        self.assertTrue((await self.writer.event("ended"))["torque_off"])
        self.reader.feed_eof()
        await task

    async def test_monkey_roll_has_its_own_selection_then_enables_fours_controls(self):
        task = await self.arm()
        policy = "reverse_somersault_monkey"
        self.assertIn("reverse_somersault", self.ready_policies)
        self.assertIn(policy, self.ready_policies)
        self.send("policy", policy=policy)
        self.assertTrue((await self.writer.event("policy"))["accepted"])
        rolling = await self.writer.event("state")
        self.assertEqual(rolling["state"], policy)
        self.assertFalse(rolling["can_walk"])
        self.assertEqual(rolling["policies"], [])
        landed = await self.writer.event("state")
        self.assertEqual(landed["state"], "fours")
        self.assertTrue(landed["can_walk"])
        self.assertIn("stand", landed["policies"])
        self.send("stop")
        self.assertTrue((await self.writer.event("ended"))["torque_off"])
        self.reader.feed_eof()
        await task

    async def test_all_fours_steering_and_release(self):
        task = await self.arm()
        self.send("policy", policy="fours")
        self.assertTrue((await self.writer.event("policy"))["accepted"])
        state = await self.writer.event("state")
        self.assertEqual(state["state"], "fours")
        self.assertTrue(state["can_walk"])
        self.assertIn("stand", state["policies"])

        for inputs, target, steps in [
            (dict(direction=dict(drive=1, turn=0)), [0.20, 0, 0], phone.control.WALK_ACCEL_STEPS),
            (dict(direction=dict(drive=-0.5, turn=0.5)), [-0.05, 0, 0.3], phone.control.WALK_ACCEL_STEPS),
            (dict(direction="right", speed=0.08), [0, -0.05, 0], phone.control.SIDE_STEP_ACCEL_STEPS),
        ]:
            self.send("heartbeat", **inputs)
            for _ in range(steps):
                command = (await self.writer.event("velocity"))["command"]
            self.assertEqual(command, target)
            self.send("heartbeat", speed=0)
            self.assertEqual((await self.writer.event("velocity"))["command"], [0, 0, 0])

        # No state change until the user explicitly asks to stand.
        self.send("policy", policy="stand")
        self.assertTrue((await self.writer.event("policy"))["accepted"])
        self.assertEqual((await self.writer.event("state"))["state"], "stand")
        self.send("stop")
        await self.writer.event("ended")
        self.reader.feed_eof()
        await task

    async def reconnect(self):
        self.reader, self.writer = asyncio.StreamReader(), Output()
        self.send("control", token=self.remote.token)
        return asyncio.create_task(self.remote.handle(self.reader, self.writer))

    async def test_stalled_phone_frees_controller_and_keeps_torque(self):
        task = await self.arm()
        self.send("heartbeat", speed=0.1, direction="left")
        self.assertEqual((await self.writer.event("state"))["state"], "walk")
        await asyncio.wait_for(task, 4)
        self.assertFalse(self.remote.busy)
        await asyncio.sleep(2 * phone.control.CONTACT_TIMEOUT)  # past the runtime's own contact watchdog
        self.assertIsNone(self.child.returncode)
        task = await self.reconnect()
        self.assertTrue((await self.writer.event("hello"))["running"])
        state = await self.writer.event("state")
        self.assertEqual(state["state"], "stand")  # walking ended with the phone
        self.assertTrue(state["can_walk"])
        self.send("stop")
        self.assertTrue((await self.writer.event("ended"))["torque_off"])
        self.assertIsNotNone(self.child.returncode)
        self.reader.feed_eof()
        await task
        self.assertIsNone(self.remote.held)

    async def test_quitting_the_app_keeps_torque_and_the_session(self):
        task = await self.connect()
        async with asyncio.timeout(3):
            while (await self.writer.event("ping"))["voltage_v"] is None:
                self.send("heartbeat", speed=0)
        self.send("arm")
        self.send("heartbeat", speed=0)
        for kind in ("starting", "ramping", "ready"):
            await self.writer.event(kind)
        self.send("policy", policy="fours")
        await self.writer.event("policy")
        await self.writer.event("state")
        self.reader.feed_eof()  # the app quits: the connection closes with no stop
        await asyncio.wait_for(task, 2)
        await asyncio.sleep(2 * phone.control.CONTACT_TIMEOUT)
        self.assertIsNone(self.child.returncode)
        self.start.assert_called_once()
        task = await self.reconnect()
        hello = await self.writer.event("hello")
        self.assertTrue(hello["running"])
        self.assertEqual(hello["idle_voltage_v"], 7.9)  # the reading at rest from before the session
        self.assertEqual((await self.writer.event("state"))["state"], "fours")
        self.send("policy", policy="stand")
        self.assertTrue((await self.writer.event("policy"))["accepted"])
        self.assertEqual((await self.writer.event("state"))["state"], "stand")
        self.send("stop")
        self.assertTrue((await self.writer.event("ended"))["torque_off"])
        self.start.assert_called_once()
        self.reader.feed_eof()
        await task

    async def test_a_session_ending_with_no_phone_is_reported_on_return(self):
        task = await self.arm()
        self.reader.feed_eof()
        await asyncio.wait_for(task, 2)
        self.child.kill()  # stands for a safety stop that could not report
        await self.child.wait()
        await asyncio.sleep(3 * phone.HOLD_BEAT)
        task = await self.reconnect()
        self.assertFalse((await self.writer.event("hello"))["running"])
        self.assertFalse((await self.writer.event("ended"))["torque_off"])
        self.send("arm")  # a new session starts as usual
        self.send("heartbeat", speed=0)
        await self.writer.event("starting")
        await self.writer.event("ramping")
        await self.writer.event("ready")
        self.send("stop")
        await self.writer.event("ended")
        self.reader.feed_eof()
        await task

    async def test_disconnect_during_startup(self):
        task = await self.connect()
        self.send("arm")
        await self.writer.event("starting")
        self.reader.feed_eof()
        await asyncio.wait_for(task, 3)
        self.assertIsNotNone(self.child.returncode)

    async def test_stale_commands_do_not_arm_or_shutdown(self):
        for kind in ("arm", "shutdown"):
            session = phone.Session(self.reader, self.writer, [])
            with self.assertRaises(ValueError):
                await session.command({"type": kind, "tick": phone.tick() - 500})
        self.start.assert_not_called()
        self.shutdown.assert_not_called()

    async def test_commands_expiring_during_an_idle_read_are_not_executed(self):
        for kind in ("arm", "shutdown"):
            session = phone.Session(self.reader, self.writer, [])
            with patch.object(phone, "tick", return_value=1000) as clock:
                async def slow_read():
                    clock.return_value += 500
                    return 7.9

                session.probe = asyncio.create_task(slow_read())
                with self.assertRaisesRegex(ValueError, "Expired command"):
                    await session.command({"type": kind, "tick": clock()})
            self.assertIsNone(session.probe)
        self.start.assert_not_called()
        self.shutdown.assert_not_called()

    async def test_delayed_walk_does_not_refresh_contact_or_move(self):
        session = phone.Session(self.reader, self.writer, [])
        session.motion = Mock()
        session.can_walk = True
        session.forward = AsyncMock()
        beat = dict(type="heartbeat", direction="left", speed=0.1)
        await session.command(dict(beat, tick=phone.tick() - 600))
        session.forward.assert_not_awaited()
        await session.command(dict(beat, tick=phone.tick()))
        session.forward.assert_awaited_once_with(beat)

    async def test_invalid_inputs(self):
        self.assertIsNone(phone.heartbeat({"speed": 0})["direction"])
        for speed in [True, -1, 0, 0.26, float("nan"), "fast", None]:
            with self.assertRaises(ValueError):
                phone.heartbeat({"speed": speed, "direction": [1, 0]})
        for direction in ([1, 1], [0, 0], [1], [1, 0, 0], [True, 0], ["1", 0], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                phone.heartbeat({"speed": 0.1, "direction": direction})
        with self.assertRaises(ValueError):
            phone.heartbeat({"direction": "spin", "speed": 0.1})
        for invalid in ({"turn": 1}, {"drive": 0, "turn": 0}, {"drive": 0, "turn": True},
                        {"drive": 1.1, "turn": 0}, {"drive": 0, "turn": -1.01},
                        {"drive": 1, "turn": float("nan")}, {"drive": 1, "turn": 0, "left": 1}):
            with self.assertRaises(ValueError):
                phone.heartbeat({"direction": invalid})
        with self.assertRaises(ValueError):
            phone.heartbeat({"direction": {"drive": 0, "turn": 1}, "speed": 0.1})

    async def test_camera_isolated_from_motion(self):
        async def camera():
            return await fixture.child("camera")
        with patch.object(phone, "start_camera", camera):
            self.send("camera", token=self.remote.token)
            task = asyncio.create_task(self.remote.handle(self.reader, self.writer))
            one = await asyncio.wait_for(self.writer.data.get(), 4)
            two = await asyncio.wait_for(self.writer.data.get(), 2)
            self.assertNotEqual(one, two)
            self.assertTrue(one.startswith(b"\xff\xd8") and one.endswith(b"\xff\xd9"))
            self.reader.feed_eof()
            await task
        self.start.assert_not_called()
        self.assertFalse(self.remote.busy)


class BatteryTests(unittest.TestCase):
    def test_only_lightly_loaded_valid_feedback_contributes(self):
        probe, bench = Mock(), Mock()
        probe.exclusive_uart.side_effect = lambda _: nullcontext(42)
        servos = {
            10: dict(state="online", load_pct=0, voltage_v=7.6),
            11: dict(state="fault", load_pct=5, voltage_v=7.8),
            12: dict(state="fault", reason="corrupt_reply", load_pct=0, voltage_v=6.7),
            13: dict(state="online", load_pct=0, voltage_v=float("nan")),
            14: dict(state="disconnected"),
        }
        probe.read_servos.return_value = {"servos": servos}
        with patch.dict(sys.modules, studio_probe=probe, servo_bench=bench):
            self.assertAlmostEqual(phone.idle_voltage(), 7.7)
            probe.read_servos.assert_called_once_with(42, bench)
            servos[10]["load_pct"] = -5.1
            self.assertIsNone(phone.idle_voltage())
            servos.clear()
            self.assertIsNone(phone.idle_voltage())


class StandPoseTests(unittest.TestCase):
    def test_validate_levels(self):
        pose = dict(stand_id=1, left=0, right=1, yaw=-1, pitch=1)
        for field in ("left", "right", "yaw", "pitch", "left_forward", "right_forward"):
            low = -0.01 if field in ("left", "right") else -1.01
            for value in (None, low, 1.01, True, "1", float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    phone.heartbeat(dict(speed=0, pose={**pose, field: value}))
        for invalid in (None, {}, dict(pose, stand_id=True)):
            with self.assertRaises(ValueError):
                phone.heartbeat(dict(speed=0, pose=invalid))
        with self.assertRaises(ValueError):
            phone.heartbeat(dict(direction=dict(drive=1, turn=0), pose=pose))

    def test_lifts_only_requested_shoulder_and_returns_to_policy(self):
        left, right, *rest = fixture.JOINTS
        pose = phone.control.StandPose([right, {"name": "other"}, left, *rest], range(7))
        pose.enable(True)
        policy = [-0.3, 0.17, 0.3, 0., -0.1, 0.2, -0.2]
        previous = policy
        for levels in [(1, 0), (1, 0.5), (0, 1), (0, 0)]:
            pose.levels = (*levels, 0, 0, 0, 0)
            for _ in range(40):
                result = pose.apply("stand", previous, policy)
                self.assertEqual(result[1], policy[1])
                self.assertEqual(result[3:], policy[3:])
                self.assertLessEqual(max(abs(x - y) for x, y in zip(result, previous)), math.radians(4) + 1e-10)
                previous = result
            self.assertAlmostEqual(result[2], 0.3 + levels[0] * (math.radians(135) - 0.3))
            self.assertAlmostEqual(result[0], -0.3 - levels[1] * (math.radians(135) - 0.3))
        self.assertEqual(policy, [-0.3, 0.17, 0.3, 0., -0.1, 0.2, -0.2])
        self.assertIs(pose.apply("stand", previous, policy), policy)

    def test_arm_swings_are_mirrored_independent_and_rate_limited(self):
        pose = phone.control.StandPose(fixture.JOINTS, range(len(fixture.JOINTS)))
        pose.enable(True)
        policy = [0.12, -0.12, 0.1, -0.1, 0., 0.]
        previous = policy
        for left, right in [(1, 0), (1, 1), (-1, 0.5), (0, -1), (0, 0)]:
            pose.levels = (0, 0, 0, 0, left, right)
            for _ in range(35):
                result = pose.apply("stand", previous, policy)
                self.assertEqual(result[:4], policy[:4])
                self.assertLessEqual(max(abs(x - y) for x, y in zip(result, previous)), math.radians(4) + 1e-10)
                previous = result
            self.assertAlmostEqual(result[4], -left * math.radians(60) * math.cos(policy[0]))
            self.assertAlmostEqual(result[5], right * math.radians(60) * math.cos(policy[1]))
        self.assertIs(pose.apply("stand", previous, policy), policy)

    def test_forward_swing_follows_the_hand_above_and_below_the_shoulder(self):
        pose = phone.control.StandPose(fixture.JOINTS, range(len(fixture.JOINTS)))
        pose.enable(True)
        policy = [0.] * len(fixture.JOINTS)
        target = policy
        for lift, direction in [(0.8, -1), (2 / 3, 0), (0.4, 1)]:
            pose.levels = (lift, lift, 0, 0, 0.4, 0.4)
            for _ in range(40):
                target = pose.apply("stand", target, policy)
            self.assertAlmostEqual(target[4], -target[5])
            if direction:
                self.assertGreater(target[5] * direction, 0)
            else:
                self.assertAlmostEqual(target[5], 0)

    def test_head_limits_and_release_never_move_shoulders(self):
        pose = phone.control.StandPose(fixture.JOINTS, range(len(fixture.JOINTS)))
        pose.enable(True)
        policy = [0.3, -0.3, 0., -0.1, 0.1, -0.2]
        previous = policy
        for direction in (1, -1, 0):
            pose.levels = (0, 0, direction, -direction, 0, 0)
            for _ in range(65):
                target = pose.apply("stand", previous, policy)
                self.assertEqual(target[:2], policy[:2])
                self.assertEqual(target[4:], policy[4:])
                self.assertLessEqual(max(abs(x - y) for x, y in zip(target, previous)), math.radians(2) + 1e-10)
                previous = target
            self.assertAlmostEqual(target[2], math.radians(60) * direction)
            self.assertAlmostEqual(target[3], -math.radians(30) * direction if direction else policy[3])

    def test_walk_locks_pose_before_the_first_step_and_ignores_late_pose_packets(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.addCleanup(os.close, writer)
        session = phone.control.ControlSession(reader, io.StringIO())
        session.stand_pose = phone.control.StandPose(fixture.JOINTS, range(len(fixture.JOINTS)))
        ctl = fixture.Controller()
        ctl.set_command = Mock()  # The controller still reports Stand below its movement threshold.

        def beat(**fields):
            os.write(writer, json.dumps(dict(type="heartbeat", **fields)).encode() + b"\n")
            session.update(ctl, None, None)

        beat()
        old = dict(stand_id=session.stand_pose.session, left=1, right=0, yaw=1, pitch=0, right_forward=-1)
        beat(pose=old)
        beat(direction="forward")
        self.assertIsNone(session.stand_pose.session)
        self.assertEqual(session.stand_pose.levels, (0,) * 6)
        beat(pose=old)
        self.assertEqual(session.direction, "forward")
        beat()
        self.assertIsNotNone(session.stand_pose.session)
        self.assertNotEqual(session.stand_pose.session, old["stand_id"])

    def test_control_loop_interlock_for_timing_hold_and_all_nonstand_states(self):
        from harambot_runtime.controller import POLICY_OF

        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.addCleanup(os.close, writer)
        session = phone.control.ControlSession(reader, io.StringIO())
        session.stand_pose = phone.control.StandPose(fixture.JOINTS, range(len(fixture.JOINTS)))
        ctl = fixture.Controller()
        os.write(writer, b'{"type":"heartbeat"}\n')
        session.update(ctl, None, None)

        def move(token):
            command = dict(type="heartbeat", pose=dict(stand_id=token, left=0.75, right=1, yaw=-1, pitch=0.5,
                                                       left_forward=0.5, right_forward=-0.25))
            os.write(writer, json.dumps(command).encode() + b"\n")
            session.update(ctl, None, None)

        for state in [*set(POLICY_OF).difference({"stand"}), "timing_hold", "hold", "wave"]:
            token = session.stand_pose.session
            move(token)
            self.assertEqual(session.stand_pose.levels, (0.75, 1, -1, 0.5, 0.5, -0.25))
            if state == "timing_hold":
                session.set_timing_hold(ctl, active=True)
            else:
                ctl.state = state
            move(token)
            self.assertIsNone(session.stand_pose.session)
            self.assertEqual(session.stand_pose.levels, (0,) * 6)
            ctl.state = "stand"
            session.set_timing_hold(ctl, active=False)
            move(token)
            self.assertEqual(session.stand_pose.levels, (0,) * 6)


class LookTests(unittest.TestCase):
    """Obstacle view: the phone asks for a raised head and is told where the camera points."""

    NECK = 3  # neck_pitch in fixture.JOINTS
    LOOK = -0.27  # the app's request: 8.1 degrees up on the 30 degree axis

    def pose(self):
        pose = phone.control.StandPose(fixture.JOINTS, range(len(fixture.JOINTS)))
        pose.enable(True)
        return pose

    def session(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.addCleanup(os.close, writer)
        output = io.StringIO()
        session = phone.control.ControlSession(reader, output)
        session.stand_pose = self.pose()

        def beat(q=None, gravity=None, **fields):
            os.write(writer, json.dumps(dict(type="heartbeat", **fields)).encode() + b"\n")
            session.update(fixture.Controller(), q, gravity)

        def events(kind):
            return [event for event in map(json.loads, output.getvalue().splitlines()) if event["type"] == kind]

        return session, beat, events

    def test_heartbeat_carries_a_valid_look_with_every_kind_of_input(self):
        stand = dict(stand_id=1, left=0, right=0, yaw=0, pitch=0)
        for fields in (dict(speed=0), dict(direction=dict(drive=1, turn=0)), dict(speed=0, pose=stand),
                       dict(direction="left", speed=0.05)):
            self.assertNotIn("look", phone.heartbeat(fields))
            self.assertNotIn("look", phone.heartbeat({**fields, "look": 0}))
            self.assertEqual(phone.heartbeat({**fields, "look": self.LOOK})["look"], self.LOOK)
        for value in (True, "up", 1.01, -1.01, float("nan"), float("inf"), [0]):
            with self.assertRaises(ValueError):
                phone.heartbeat(dict(speed=0, look=value))

    def test_head_rises_slowly_in_stand_and_walk_and_returns(self):
        pose = self.pose()
        policy = [0., 0., 0., 0.2, 0., 0., 0.]
        raised = 0.2 + self.LOOK * math.radians(30)
        pose.look = self.LOOK
        previous = policy
        for state in ("stand", "walk"):
            for _ in range(30):
                result = pose.apply(state, previous, policy)
                self.assertLessEqual(abs(result[self.NECK] - previous[self.NECK]), math.radians(0.5) + 1e-12)
                self.assertEqual(result[:3] + result[4:], policy[:3] + policy[4:])
                previous = result
            self.assertAlmostEqual(result[self.NECK], raised)
        self.assertEqual(policy[self.NECK], 0.2)  # the policy's targets are not written to
        # Neither a phone pose nor a held joint: the wave, the arm brace and the foot settling see a neutral Stand.
        self.assertFalse(any(pose.levels))
        self.assertFalse(pose.limited)
        # Any other state, and a phone that stops asking, give the head back at the same pace.
        for state, look in (("sitting", self.LOOK), ("stand", 0.)):
            pose.look = self.LOOK
            for _ in range(30):
                previous = pose.apply("stand", previous, policy)
            pose.look = look
            for _ in range(30):
                result = pose.apply(state, previous, policy)
                self.assertLessEqual(abs(result[self.NECK] - previous[self.NECK]), math.radians(0.5) + 1e-12)
                previous = result
            self.assertAlmostEqual(result[self.NECK], 0.2)

    def test_head_stops_at_the_joint_limit(self):
        pose = self.pose()
        pose.look = -1.
        low = fixture.JOINTS[self.NECK]["lo"]
        policy = [0., 0., 0., low + 0.1, 0., 0., 0.]
        for _ in range(80):
            result = pose.apply("stand", policy, policy)
        self.assertAlmostEqual(result[self.NECK], low)

    def test_raised_head_is_hidden_from_the_policy(self):
        import numpy as np

        pose = self.pose()
        pose.look = self.LOOK
        policy = np.zeros(7)
        before = 0.
        for _ in range(30):
            written = pose.apply("walk", policy, policy)
            pose.wrote(written, policy, 0.02)
            q, dq = np.array(written), np.zeros(7)
            dq[self.NECK] = (written[self.NECK] - before) / 0.02
            before = written[self.NECK]
            seen, speed = pose.observed(q, dq)
            self.assertAlmostEqual(seen[self.NECK], 0.)  # the servo following its target reads as the policy's own
            self.assertAlmostEqual(speed[self.NECK], 0., places=6)
        self.assertAlmostEqual(written[self.NECK], self.LOOK * math.radians(30))

    def test_head_pose_from_the_phone_starts_from_the_raised_head(self):
        pose = self.pose()
        pose.look = self.LOOK
        policy = [0.] * 7
        previous = policy
        for _ in range(30):
            previous = pose.apply("stand", previous, policy)
        raised = self.LOOK * math.radians(30)
        self.assertAlmostEqual(previous[self.NECK], raised)
        pose.levels = (0, 0, 0, 1, 0, 0)  # the head stick, fully down
        for _ in range(40):
            previous = pose.apply("stand", previous, policy)
        self.assertAlmostEqual(previous[self.NECK], math.radians(30))
        pose.levels = pose.NEUTRAL
        for _ in range(40):
            previous = pose.apply("stand", previous, policy)
        self.assertAlmostEqual(previous[self.NECK], raised)

    def test_session_takes_the_look_from_each_heartbeat_and_drops_it_with_the_phone(self):
        session, beat, _ = self.session()
        beat(look=self.LOOK)
        self.assertEqual(session.stand_pose.look, self.LOOK)
        beat(direction=dict(drive=1, turn=0), look=self.LOOK)
        self.assertEqual(session.stand_pose.look, self.LOOK)
        beat()  # avoidance turned off: heartbeats come without it
        self.assertEqual(session.stand_pose.look, 0.)
        beat(look=self.LOOK)
        with patch("time.monotonic", return_value=time.monotonic() + phone.control.WALK_TIMEOUT + 0.1):
            session.guard()  # a phone gone quiet
        self.assertEqual(session.stand_pose.look, 0.)

    def test_camera_angle_is_reported_while_the_head_is_held(self):
        session, beat, events = self.session()
        q = [0.] * 7
        beat(q, (0., 0., -1.))
        self.assertEqual(events("view"), [])  # nothing to report to a phone that is not looking
        q[self.NECK] = math.radians(-8.1)
        lean = math.radians(5)  # forward: gravity tips toward -Y
        for _ in range(9):
            beat(q, (0., -math.sin(lean), -math.cos(lean)), look=self.LOOK)
        views = events("view")
        self.assertEqual(len(views), 3)  # every third 50 Hz step
        self.assertAlmostEqual(views[0]["pitch_deg"], 33.4 - 8.1 + 5, places=2)
        # Upright with the head level the camera looks down by its mount alone.
        self.assertAlmostEqual(session.stand_pose.camera_pitch([0.] * 7, (0., 0., -1.)), 33.4)
        beat(q, None, look=self.LOOK)  # no IMU sample this step: no angle
        self.assertEqual(len(events("view")), 3)

    def test_server_keeps_the_look_when_it_neutralises_a_direction(self):
        async def run():
            session = phone.Session(Mock(), Mock(), [])
            session.motion, session.stopping, session.can_walk = Mock(), False, False
            session.forward = AsyncMock()
            await session.command(dict(type="heartbeat", tick=phone.tick(), direction=dict(drive=1, turn=0), look=self.LOOK))
            return session.forward.await_args.args[0]

        self.assertEqual(asyncio.run(run()), dict(type="heartbeat", direction=None, look=self.LOOK))


class JoystickTests(unittest.TestCase):
    def test_only_all_fours_uses_knuckle_walk(self):
        robot = fixture.Controller()
        robot.tasks = {"knuckle_walk": fixture.TASKS["knuckle_walk"]}
        for robot.state in ("stand", "walk", "pushup_down", "pushup", "fours_up"):
            self.assertFalse(phone.control.ControlSession.can_walk(robot))
        robot.state = "fours"
        self.assertTrue(phone.control.ControlSession.can_walk(robot))
        robot.tasks = {"walk": fixture.TASKS["walk"]}
        self.assertFalse(phone.control.ControlSession.can_walk(robot))

    def test_velocity_ramp_limits_and_release(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.addCleanup(os.close, writer)
        session = phone.control.ControlSession(reader, io.StringIO())
        robot = fixture.Controller()
        robot.set_command = Mock()

        def move(direction, speed, steps):
            message = phone.heartbeat(dict(direction=direction, speed=speed))
            os.write(writer, json.dumps(message).encode() + b"\n")
            for _ in range(steps):
                session.update(robot, None, None)
            return robot.set_command.call_args.args[0]

        ramp = phone.control.WALK_ACCEL_STEPS
        x, y, yaw = move([0.6, -0.8], 0.1, ramp)
        self.assertAlmostEqual(x, 0.06)
        self.assertAlmostEqual(y, -0.08)
        self.assertEqual(yaw, 0)
        self.assertGreater(move([0, 1], 0.08, 2)[0], 0)  # Sweep from forward travel.
        self.assertEqual(move(None, 0, 1), phone.control.ZERO)
        self.assertEqual(move([0, 1], 0.25, phone.control.SIDE_STEP_ACCEL_STEPS), (0, 0.08, 0))
        self.assertEqual(move([-1, 0], 0.25, ramp), (-0.10, 0, 0))
        self.assertEqual(move(None, 0, 1), phone.control.ZERO)
        for sign, side in ((1, "left"), (-1, "right")):
            turn = dict(drive=0, turn=sign)
            self.assertLess(abs(move(turn, None, 2)[2]), 0.6)
            self.assertEqual(move(turn, None, ramp), (0, 0, sign * 0.6))
            self.assertEqual(move(None, 0, 1), phone.control.ZERO)
            self.assertEqual(move(side, 0.08, phone.control.SIDE_STEP_ACCEL_STEPS), (0, sign * 0.08, 0))
            self.assertEqual(move(None, 0, 1), phone.control.ZERO)
            vx, vy, yaw = move(dict(drive=sign * 0.5, turn=-sign * 0.25), None, ramp)
            self.assertAlmostEqual(vx, 0.135 if sign == 1 else -0.06)
            self.assertEqual(vy, 0)
            self.assertAlmostEqual(yaw, -sign * 0.15)
            self.assertEqual(move(None, 0, 1), phone.control.ZERO)


class ShutdownTests(unittest.TestCase):
    def test_requires_uart_and_verified_torque_off_before_scheduling(self):
        pose, probe, bench = Mock(), Mock(), Mock()
        probe.exclusive_uart.side_effect = lambda _: nullcontext(42)
        pose.configuration.return_value = ({}, {}, "")
        pose.locked_servos.return_value.ids = list(range(19))
        bench.HARAMBOT_IDS = dict.fromkeys(range(19))
        with patch.dict(sys.modules, pose_setup_pi=pose, studio_probe=probe, servo_bench=bench), \
                patch.object(phone.subprocess, "run") as run:
            for unreadable_or_on in (None, 1):
                pose.torque_mismatches.return_value = {3: unreadable_or_on}
                with self.assertRaises(RuntimeError), phone.schedule_shutdown():
                    pass
            pose.torque_mismatches.return_value = {}
            probe.exclusive_uart.side_effect = BlockingIOError
            with self.assertRaises(BlockingIOError), phone.schedule_shutdown():
                pass
            run.assert_not_called()
            probe.exclusive_uart.side_effect = lambda _: nullcontext(42)
            with phone.schedule_shutdown():
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0][-3:], ["/usr/sbin/shutdown", "-h", "now"])
