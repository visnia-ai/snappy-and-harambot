"""Loopback only. Exercise the real WebSocket handler with fake hardware and temporary logs."""
import argparse
import sys
import tempfile
from pathlib import Path

from aiohttp import web

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "runtime"), str(root / "tools")]
import server  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", type=Path, help="compiled Swift integration test")
    parser.add_argument("--handover", action="store_true", help="start fake servos at neutral and run the local block network")
    parser.add_argument("--batch",type=Path,help="use a staged policy directory for simulator UI checks")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        ctl = server.build(argparse.Namespace(fake=True, motion_limit=None, swing_inset_mm=0, dance_inset_mm=0))
        ctl.log_dir = Path(folder)
        if args.handover or args.batch:
            import shutil
            from grasp import RUN
            if args.check:
                parser.error("the UI fixtures must run separately")
            sources = ([args.batch/name for name in server.policies(args.batch)] if args.batch else
                       [Path(__file__).resolve().parents[2]/"out/policy-trials-20261215"/RUN])
            if not sources or not all((s/"bounds.json").is_file() for s in sources):
                parser.error("prepare the policy files first")
            for source in sources:
                shutil.copytree(source,Path(folder)/source.name)
                ctl.prepare_policy(Path(folder)/source.name)
            if args.batch:
                ctl.safety.policy_limit=1000
                ctl.safety.gait_trial_limit=ctl.safety.roll_limit=ctl.safety.backflip_limit=1000
            # The in-memory port has no UART. Do not sleep between simulated limb writes.
            ctl.safety.write_gap_s = 0
            for sid,raw in zip(ctl.s.ids,ctl.s.to_raw(ctl.neutrals["down"])):
                ctl.s.bus.port.servos[sid].pos = float(raw)
        app = web.Application()
        app["ctl"], app["policies"] = ctl, Path(folder)
        app.router.add_get("/",server.index)
        app.router.add_get("/ws", server.ws_handler)
        app.router.add_get("/ws/film", film_fixture)
        ctl.start()
        try:
            if args.check:
                import asyncio
                asyncio.run(check(app, args.check))
            else:
                web.run_app(app, host="127.0.0.1", port=18080)
        finally:
            ctl.stop("test complete")
            ctl.close()


async def film_fixture(request):
    """Loopback UI tests only. Report a transition, then the active policy, without touching the controller."""
    import asyncio
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    state = request.app["ctl"].snapshot()
    dance = "crab-dance-late2-wide-trial"
    roll, flip = "barrel-roll-measured-trial", "backflip-measured-trial"
    state.update(mode="off", policy=None, policies=[dance, roll, flip], imu_age_s=.01, timed_return=True,
                 neutral_pose="down", roll_percent=100, backflip_percent=100, stair_stage="ready", stair_film=True, missing=[],
                 gravity=[0, 0, -1], q=[-2.4 if j.endswith("_J2_joint") else 0 for j in state["joints"]])
    approach = None
    started = None
    loop = asyncio.get_running_loop()
    while not ws.closed:
        if approach is not None:
            age = loop.time() - approach
            # Keep telemetry live during a sensor restart, as on the Pi.
            paused = .30 <= age < .64
            state.update(imu_paused=paused, imu_age_s=.32 if paused else .01)
            if age > 4:
                state.update(mode="hold",neutral_pose="down",stair_stage="ready",note="Climb ended · check footing")
                approach = None
            elif age > .7 and state["note"] == "Pivot started":
                state.update(note="Climbing from edge")
            elif age > 1 and state["note"] != "Climbing from edge":
                state.update(stair_stage="climbing",note="Climbing one step")
        if started is not None:
            elapsed = loop.time() - started - .55
            if elapsed >= duration + .5:
                # The roll lands. The backflip's landing check fails.
                started = None
                state.update(mode="hold",policy=None,gravity=[0,0,-1],torque_limit=300,
                             neutral_pose=None if routine == flip else "down",
                             note="landing feedback lost" if routine == flip else "done, returned down")
            elif elapsed >= duration:
                state.update(mode="blend",policy=None,gravity=[0,0,-1],
                             note="returning down" if routine == dance else "recovering landing")
            elif elapsed >= 0:
                state.update(mode="policy",neutral_pose=None,note=routine,torque_limit=1000,
                             gravity=[0,0,1] if routine != dance and 1 < elapsed < 1.4 else [0,0,-1])
        state["frames"] += 1
        await ws.send_json({"state": state})
        try:
            msg = await ws.receive(timeout=.09)
        except asyncio.TimeoutError:
            continue
        if msg.type != web.WSMsgType.TEXT:
            break
        fields = msg.json()
        op = fields["op"]
        if op in ("command", "heartbeat"):
            continue
        if op == "torque_on":
            assert state["mode"] == "off"
            state.update(mode="hold")
            reply = "22 servos on"
        elif op == "stairs":
            if fields.get("action") == "film":
                assert fields["distance_cm"] == 15 and state["mode"] == "hold"
                approach=loop.time()
                state.update(mode="plan",stair_stage="approaching",note="Walking to stair")
                reply="Walking to stair"
            elif fields.get("action") == "find":
                assert state["mode"] == "hold" and state["stair_stage"] == "ready"
                state.update(mode="plan",stair_stage="placed",stair_token="test-placement",neutral_pose=None)
                reply="placed"
            else:
                assert fields.get("action")=="climb" and state["stair_stage"]=="placed"
                assert fields.get("token")=="test-placement"
                approach=loop.time()
                state.update(stair_stage="climbing",stair_token=None,note="Pivot started")
                reply="climbing"
        elif op == "policy":
            routine = fields["name"]
            assert state["mode"] == "hold" and routine in state["policies"] and not fields["open_loop"]
            if routine == dance:
                duration = fields["duration_s"]
            else:
                assert routine in (roll,flip) and "duration_s" not in fields
                assert fields["confirm_roll" if routine == roll else "confirm_backflip"] is True
                duration = 5.9 if routine == roll else 5.0
            state.update(mode="blend", policy=routine)
            started = loop.time()
            reply = "to policy:" + routine
        elif op in ("hold", "stop"):
            started = None
            approach=None
            state.update(mode="hold" if op == "hold" else "off", policy=None,stair_stage="ready")
            reply = "holding" if op == "hold" else "off"
        else:
            raise AssertionError(op)
        await ws.send_json({"reply": f"{op}: {reply}"})
    return ws


async def scripted(request):
    """Supply policy telemetry without loading a network or moving even fake servos."""
    import asyncio
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    snap = request.app["ctl"].snapshot()
    snap["timed_return"] = False
    walk = "crab-hang3-walk-stride13-7v4-s0"
    snap.update(policies=[walk, "crab-hang3-arms-up-swing-late2-7v4-s0",
                          "crab-hang3-crab-dance-late2-7v4-s0", "crab-hang3-salute2-late-7v4-s0",
                          "arms-up-swing-late2-stance-trial", "crab-dance-late2-stance-trial",
                          "crab-dance-late2-rock-trial", "walk-claws-up-bench1",
                          "crab-hang3-grasp-block-drive-7v4-s0","arms-up-swing-late2-smooth-trial",
                          "crab-dance-late2-wide-trial","walk-claws-up-bench1-copy","barrel-roll-measured-trial","unknown",
                          "backflip-measured-trial","crab-hang3-grasp-block-stride-7v4-s0","rave-gentle","rave-bob",
                          "rave-scuttle","rave-bow","rave-combined","rave-full","recover-from-back"], imu_age_s=0.01)

    async def push(**values):
        snap.update(values)
        snap["frames"] += 1
        await ws.send_json({"state": snap})

    async def expect(op):
        while True:
            m = await asyncio.wait_for(ws.receive_json(), 2)
            if m["op"] == op:
                return m
            assert m["op"] == "heartbeat" or (op == "policy" and m["op"] == "command" and m["fwd"] == 0)

    if request.app["held"].is_set():
        await push(mode="off", power={"left_on": [10, 11], "lowering": False})
        await expect("lower")
        await ws.send_json({"reply":"lower: torque off"})
        await push(mode="off", power={"left_on": [], "lowering": False})
        # Leave the confirmed state visible until the client closes, just like the live stream.
        assert (await ws.receive(timeout=2)).type != web.WSMsgType.TEXT
        return ws

    joint = snap["joints"][0]
    await push(imu_age_s=0.8)
    await asyncio.sleep(.2)
    assert (await asyncio.wait_for(no_message(ws), .2))
    await push(imu_age_s=.01, note="low at rest", health={joint: {"volt": 6.3, "status": 1}}, measured=None)
    await asyncio.sleep(.2)
    assert await no_message(ws)
    await push(note="fresh supply", health={joint: {"volt": 5.2, "status": 1}},
               measured={"servo_count": 1, "min_servo_v": 7.1, "max_temp_c": 24, "voltage_flag_count": 0})
    await asyncio.sleep(.25)
    await push(note="no fresh supply", measured={"servo_count": 0, "min_servo_v": None, "max_temp_c": None})
    await asyncio.sleep(.25)
    await push(note="", health={}, measured=None)
    await expect("torque_on")
    await ws.send_json({"reply":"torque_on: 22 servos on"})
    # Standing telemetry for the film tests. No policies or motors are actually run.
    standing = [-2.4 if name.endswith("_J2_joint") else 0 for name in snap["joints"]]
    await push(mode="hold", q=standing, gravity=[0, 0, -1], power={"low_s": 5.0})
    await asyncio.sleep(.2)
    await push(power={"low_s": 0})
    dance = "crab-dance-late2-wide-trial"
    for cancel in (False, True):
        msg = await expect("policy")
        assert msg["name"] == dance and msg["open_loop"] is False
        await ws.send_json({"reply": "policy: to policy:" + dance})
        await push(mode="blend", policy=dance)
        if not cancel:
            await asyncio.sleep(.15)
            await push(mode="policy")
        neutral = await expect("command")
        assert neutral["fwd"] == neutral["side"] == neutral["turn"] == 0
        await expect("hold")
        await ws.send_json({"reply": "hold: holding"})
        await push(mode="hold", policy=None)
    await push(timed_return=True,neutral_pose="down")
    msg = await expect("policy")
    assert msg["name"] == dance and msg["duration_s"] == 2
    await ws.send_json({"reply":"policy: to policy:" + dance})
    await push(mode="policy", policy=dance)
    await asyncio.sleep(.2)
    await push(mode="blend", policy=None, note="returning down",neutral_pose=None)
    await asyncio.sleep(.2)
    await push(mode="hold",note="done, returned down",neutral_pose="down")
    msg = await expect("policy")
    assert msg["name"] == "walk-claws-up-bench1" and not msg["open_loop"]
    await ws.send_json({"reply":"policy: ok"})
    await push(mode="blend",policy=msg["name"],note="raising", torque_limit=600,
               limits={"policy_percent":60.0}, gait_trial_percent=100)
    await asyncio.sleep(.2)
    await push(mode="policy",neutral_pose="up",note="raised",torque_limit=1000)
    while True:
        command = await expect("command")
        if command["side"] == .25:
            break
    await push(note="raised sidestep")
    while True:
        msg = await ws.receive_json(timeout=2)
        if msg["op"] == "hold":
            break
        assert msg["op"] in ("heartbeat","command")
    await ws.send_json({"reply":"hold: holding"})
    await push(mode="hold",policy=None,note="raised hold",neutral_pose="down",roll_percent=100,
               limits={"policy_percent":100.0},torque_limit=300)
    roll = await expect("policy")
    assert roll["name"]=="barrel-roll-measured-trial" and roll["confirm_roll"] is True
    assert "duration_s" not in roll and not roll["open_loop"]
    await ws.send_json({"reply":"policy: ok"})
    await push(mode="hold",policy=None,note="single roll finished")
    flip = await expect("policy")
    assert flip["name"]=="backflip-measured-trial" and flip["confirm_backflip"] is True
    assert "duration_s" not in flip and not flip["open_loop"] and "confirm_roll" not in flip
    await ws.send_json({"reply":"policy: ok"})
    await push(mode="hold",policy=None,note="single backflip finished")
    for kind, success in (("roll", True), ("backflip", True), ("roll", False)):
        msg = await expect("policy")
        name = "barrel-roll-measured-trial" if kind == "roll" else "backflip-measured-trial"
        assert msg["name"] == name and not msg["open_loop"] and "duration_s" not in msg
        assert {k: v for k, v in msg.items() if k.startswith("confirm_")} == {"confirm_"+kind: True}
        await ws.send_json({"reply":"policy: to policy:"+name})
        await push(mode="policy", policy=name, note="inverting", gravity=[0,0,1], neutral_pose=None)
        await asyncio.sleep(.2)
        await push(mode="blend", policy=None, note="recovering landing", gravity=[0,0,-1])
        await asyncio.sleep(.2)
        await push(mode="hold", note="done, returned down" if success else "landing feedback lost",
                   neutral_pose="down" if success else None)
    # Allow the client to observe the failed landing before a new shell start,
    # even if a heartbeat was already queued during the last blend.
    await asyncio.sleep(.2)
    await expect("heartbeat")
    await push(note="on shell",back_ready=True,neutral_pose=None,gravity=[0,0,1])
    recovery = await expect("policy")
    assert recovery["name"] == "recover-from-back" and recovery["confirm_recovery"] is True
    assert not recovery["open_loop"] and "duration_s" not in recovery and "confirm_backflip" not in recovery
    await ws.send_json({"reply":"policy: ok"})
    await push(note="recovery finished",back_ready=False,neutral_pose="down",gravity=[0,0,-1])
    show = await expect("policy")
    assert show["name"]==show["confirm_script"]=="rave-full"
    assert show["open_loop"] is True and "duration_s" not in show
    await ws.send_json({"reply":"policy: to policy:rave-full"})
    await push(mode="policy",policy="rave-full (script only)",note="music")
    await expect("heartbeat")
    await push(mode="blend",policy=None,note="returning down")
    await expect("heartbeat")
    await push(mode="hold",policy=None,note="done, returned down")
    msg = await expect("policy")
    assert msg["name"] == "crab-hang3-grasp-block-stride-7v4-s0" and "duration_s" not in msg
    await ws.send_json({"reply":"policy: ok"})
    for phase,action in (("ready","grip"),("gripped","lift"),("carry","present"),
                         ("presented","open"),("open","finish")):
        hand = dict(phase=phase, actions=[action], owner=True, offset=[0]*4)
        await push(mode="policy",policy=msg["name"],handover=hand)
        if phase=="carry":
            for sign, label in ((1,"up"),(-1,"down")):
                while True:
                    cmd = await expect("command")
                    if cmd["arm"] == [0,sign,0,0]:
                        assert cmd["fwd"] == 0
                        break
                await push(note=label)
            while True:
                cmd = await expect("command")
                if cmd["fwd"] == .4 and cmd["arm"] == [.6,.8,0.,0.]:
                    break
            await push(note="dual")
            while True:
                cmd = await expect("command")
                if cmd["arm"] == [0]*4:
                    assert cmd["fwd"] == .4
                    break
            await push(note="arm stopped")
            while (await expect("command"))["fwd"] != 0:
                pass
            # Only command packets can steer the existing session. Any policy,
            # Hold or grasp request in these takes fails this wire test.
            for case in ("cancel", "paused", "owner", "stale", "propCancel", "prop", "done"):
                moving = False
                await push(note="cake "+case, command_si=[0,0,0], imu_paused=False,
                           handover=hand)
                while True:
                    packet = await expect("command")
                    forward = case.startswith("prop")
                    axis, other, value = ("fwd", "side", .55) if forward else ("side", "fwd", -.5)
                    assert packet[other] == packet["turn"] == 0 and packet["arm"] == [0]*4
                    assert packet[axis] in (0,value)
                    if packet[axis] == 0 and moving:
                        await push(note="zero "+case, command_si=[0,0,0])
                        break
                    if packet[axis] == value and not moving:
                        moving = True
                        if case == "owner":
                            await push(handover=dict(hand,owner=False))
                            await asyncio.sleep(.08)
                            await push(handover=hand, command_si=[0,0,0])
                            break
                        if case == "paused":
                            await push(imu_paused=True)
                            await asyncio.sleep(.04)
                            await push(imu_paused=False)
                    if case != "stale" or not moving:
                        await push(command_si=[packet["fwd"]*.1,packet["side"]*.1,0])
                # Keep the frame stream alive while the accepted stop settles.
                for _ in range(0 if case=="done" else 3):
                    packet = await expect("command")
                    assert packet["side"] == packet["fwd"] == packet["turn"] == 0
                    await push(command_si=[0,0,0])
        while True:
            packet = await ws.receive_json(timeout=2)
            if packet["op"] == "grasp":
                assert packet["action"] == action
                break
            assert packet["op"] in ("heartbeat","command")
            if phase == "carry":
                assert packet["op"] == "command" and packet["fwd"] == packet["side"] == packet["turn"] == 0
                assert packet["arm"] == [0]*4
                await push(command_si=[0,0,0])
        await ws.send_json({"reply":"grasp: "+action})
    await push(mode="hold",policy=None,handover=None,note="done, returned up")
    delivery = await expect("policy")
    assert delivery["name"] == "crab-hang3-grasp-block-stride-7v4-s0"
    await ws.send_json({"reply":"policy: ok"})
    for phase,action in (("carry","drop"),("dropped","clear"),("open","finish")):
        await push(mode="policy",policy=delivery["name"],
                   handover=dict(phase=phase, actions=[action], owner=True, offset=[0]*4))
        while True:
            packet = await ws.receive_json(timeout=2)
            if packet["op"] == "grasp":
                assert packet["action"] == action
                if action == "drop":
                    assert packet["confirmed"] is True
                break
            assert packet["op"] in ("heartbeat","command")
        await ws.send_json({"reply":"grasp: "+action})
    await push(mode="hold",policy=None,handover=None,note="delivery complete")
    assert (await expect("policy"))["name"] == delivery["name"]
    await ws.send_json({"reply":"policy: ok"})
    await push(mode="policy",policy=delivery["name"],
               handover=dict(phase="carry",actions=["drop_return"],owner=True,offset=[0]*4))
    while True:
        packet = await ws.receive_json(timeout=2)
        if packet["op"] == "grasp":
            assert packet["action"] == "drop_return" and packet["confirmed"] is True
            break
        assert packet["op"] in ("heartbeat","command")
    await ws.send_json({"reply":"grasp: drop_return"})
    await push(mode="blend",policy=None,handover=None,note="returning down")
    await push(mode="hold",policy=None,handover=None,note="auto complete")
    msg = await expect("policy")
    assert msg["name"] == walk and msg["open_loop"] is False and "duration_s" not in msg
    await ws.send_json({"reply":"policy: ok"})
    await push(mode="policy", policy=walk)
    while True:
        command = await expect("command")
        if command["fwd"] == 0.5:
            break
    await push(health={joint: {"status": 1, "volt": 6.3}}, power={"low_s": 9., "rail_v": 5.5, "pi_undervolt_now":True})
    for _ in range(2):
        assert (await expect("command"))["fwd"] == .5
    await push(note="IMU waiting",imu_paused=True,imu_age_s=.333,imu_error="restarting")
    assert (await expect("command"))["fwd"] == .5
    await push(note="IMU and position retry", imu_age_s=.016, imu_error="invalid IMU vectors",
               position_retry=True, missing=[joint])
    while True:
        command = await expect("command")
        if command["fwd"] == command["turn"] == command["side"] == 0:
            break
        assert command["fwd"] == .5
    await push(note="IMU recovered at neutral",imu_paused=False,imu_age_s=.016,imu_error=None,
               position_retry=False, missing=[])
    command = await expect("command")
    assert command["fwd"] == command["turn"] == command["side"] == 0
    await push(note="neutral after IMU recovery")
    while (await expect("command"))["fwd"] != .5:
        pass
    await push(note="retrying",imu_paused=False,imu_age_s=.016,imu_error=None,missing=[joint],position_retry=True)
    for _ in range(2):
        assert (await expect("command"))["fwd"] == .5
    await push(note="still steering",missing=[],position_retry=False)
    while True:
        cmd = await expect("command")
        if cmd["fwd"] == cmd["turn"] == cmd["side"] == 0:
            break
    await push(mode="hold", fault="feedback lost")
    await asyncio.sleep(.2)
    await push(mode="policy", fault="", note="fault bit", health={joint: {"status": 3, "volt": 6.3}})
    await asyncio.sleep(.2)
    await push(note="brief telemetry stall", health={}, power={"boot_id": "fixture-boot"})
    while (await expect("command"))["fwd"] != .5:
        pass
    while True:
        packet = await asyncio.wait_for(ws.receive_json(), 2)
        if packet["op"] == "hold":
            break
        assert packet["op"] in ("heartbeat", "command")
        await ws.send_json({"state": snap})
    await ws.send_json({"reply": "hold: holding"})
    await ws.send_json({"state": {**snap, "mode": "hold", "policy": None}})
    assert await no_message(ws)
    await push(mode="hold", policy=None, note="hold button")
    assert (await expect("policy"))["name"] == walk
    await ws.send_json({"reply": "policy: walking"})
    await push(mode="policy", policy=walk, note="walking again after explicit Run")
    while (await expect("command"))["fwd"] != .5:
        pass
    await push(note="watchdog scheduling gap")
    await asyncio.sleep(.7)
    await push(note="late advancing policy frame")
    while True:
        packet = await asyncio.wait_for(ws.receive_json(), 2)
        if packet["op"] == "hold":
            break
        assert packet["op"] in ("heartbeat", "command")
    await push(mode="hold", policy=None, note="hold button after late frame")
    await ws.send_json({"reply": "hold: holding"})
    assert (await expect("policy"))["name"] == walk
    await ws.send_json({"reply": "policy: walking"})
    await push(mode="policy", policy=walk, note="walking before persistent freeze")
    await push(note="frozen", health={}, shutdown_key="fixture-secret", shutdown_challenge="fixture-secret",
               power={"low_s": 0, "boot_id": "fixture-boot", "limb_voltage": {
                   "LF": {"median_v": 5.4, "min_v": 5.2, "age_s": .17, "complete": False}}})
    # The outgoing path still works while the frame counter stops. Check the actual wire command.
    while True:
        packet = await asyncio.wait_for(ws.receive_json(), 2)
        if packet["op"] == "hold":
            request.app["held"].set()
            break
        assert packet["op"] in ("heartbeat", "command")
        await ws.send_json({"state": snap})
    assert (await ws.receive(timeout=2)).type != web.WSMsgType.TEXT
    return ws


async def no_message(ws):
    import asyncio
    try:
        await asyncio.wait_for(ws.receive(), .05)
    except asyncio.TimeoutError:
        return True
    return False


async def held_claw_fixture(request):
    """Confirm handback over a new socket while the iPhone is monitoring Hold."""
    import asyncio

    ws = web.WebSocketResponse()
    await ws.prepare(request)
    state = request.app["ctl"].snapshot()
    state.update(mode="hold", note="handover disconnected", torque_limit=300, policies=[],
                 shutdown_pending=False, imu_age_s=.01,
                 measured={"servo_count": 22, "min_servo_v": 6.3, "max_temp_c": 25},
                 handover={"phase": "held", "actions": [], "owner": False,
                           "offset": [0.]*4, "in_hold": True})

    async def push():
        state["frames"] += 1
        await ws.send_json({"state": state})

    await push()
    await asyncio.sleep(.2)
    assert await no_message(ws)
    state["handover"]["actions"] = ["release_held"]
    await push()
    command = await ws.receive_json(timeout=2)
    assert command == {"op": "grasp", "action": "release_held", "confirmed": True}
    await ws.send_json({"reply": "grasp: release_held"})
    state["handover"].update(phase="opening", actions=[])
    await push()
    await asyncio.sleep(.15)
    state.update(handover=None, note="held right claw open")
    await push()
    assert (await ws.receive(timeout=2)).type != web.WSMsgType.TEXT
    return ws


async def check(app, binary):
    import asyncio
    from aiohttp.test_utils import TestServer
    mock = web.Application()
    mock["ctl"] = app["ctl"]
    mock["held"] = asyncio.Event()
    mock.router.add_get("/ws", scripted)
    handback = web.Application()
    handback["ctl"] = app["ctl"]
    handback.router.add_get("/ws", held_claw_fixture)
    from aiohttp.test_utils import unused_port
    pub = app["policies"] / "fake.pub"
    accepted = []
    async with TestServer(mock) as script, TestServer(handback) as claw:
        port = unused_port()
        proc = await asyncio.create_subprocess_exec(str(binary), str(port), str(script.port), str(pub), str(claw.port),
                                                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        assert await proc.stdout.readline() == b"key ready\n"
        app["shutdown"] = server.Pairing(pub, lambda: accepted.append(True))
        async with TestServer(app, port=port):
            output, _ = await proc.communicate(input=b"go\n")
            print(output.decode())
        if await proc.wait():
            raise SystemExit("Swift client test failed")
        assert accepted == [True]


if __name__ == "__main__":
    main()
