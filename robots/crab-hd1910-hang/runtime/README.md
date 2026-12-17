# Snappy's runtime (on the Pi)

This runs Snappy on its Raspberry Pi 3 A+:
- a 50 Hz control loop that reads the 22 servos and the BNO085;
- holds a pose, blends to a pose, or runs a robogym policy (`policy.onnx` + `policy.json`);
- a web page to drive it from a phone or laptop on the same network: http://snappy.local:8080.

| File | What it is |
|---|---|
| `hardware.py` | servos (Feetech SYNC READ/WRITE over `tools/hd1910.py`, bounded recovery and packet counters), joint ↔ raw units, the IMU read directly and only while no servo replies (one turn a frame; `SNAPPY_IMU_DRIVER=library` for Adafruit's driver), IMU mounting from two poses |
| `controller.py` | the loop, its modes (off, hold, blend, policy) and the safety layer |
| `server.py`, `web/index.html` | the WebSocket server and the page (stop, torque, poses, get-up, policy, joystick, telemetry) |
| `cli.py` | bench commands: `bus-test`, `imu`, `imu-calibrate` (stop the server first: one user of the bus) |
| `calibration.json` | per joint: servo id, direction, zero reading (docs/servo_calibration.md); the IMU's chip-to-base rotation |
| `robot.json` | joints, limits, home pose, model hash: written from the model by `make_robot_json.py` (rerun after a CAD change) |
| `fake.py` | simulated servos and IMU: `server.py --fake`, and the tests |
| `deploy.sh` | copies all this to `~/snappy-runtime` on the Pi and installs aiohttp, onnxruntime, numpy, pyserial and the BNO08x library into `~/snappy` |

## Use

**Hardware status, 12 December 2026.** The intermittent bus fault is unresolved. The changes here have been exercised on simulated devices only. Leave torque off. On a supported robot with the server stopped, compare `cli.py bus-test` and `bus_watch.py` before enabling any motion. Watch all 22 IDs, packet errors and misses, including with the IMU reader running. The watcher uses group reads without retries. The first CLI probe can also check individual replies if the group is silent. Its timed samples are group requests only.

The local preview uses simulated devices and starts with torque off.

```bash
.venv/bin/python robots/crab-hd1910-hang/runtime/server.py --fake --swing-inset-mm 20 --dance-inset-mm 10
```

For a future deployment after bench checks, use the commands below.

```bash
robots/crab-hd1910-hang/runtime/deploy.sh
```

```bash
ssh snappy.local '~/snappy/bin/python ~/snappy-runtime/server.py'
```

Then open http://snappy.local:8080.

Policies go in `~/policies/<run>/` on the Pi with `.venv/bin/python robots/crab-hd1910-hang/runtime/put_policy.py gym/runs/<run>`. It copies policy.onnx and policy.json, plus bounds.json: the task's `[action.bounds]` (walk-stride3 locks the fingers at 0), which policy.json doesn't record. The runtime refuses a policy without bounds.json. The page lists what is there.

The order on the bench:
1. Torque on (one servo at a time).
2. To zero / To stand, on the stand; or, on the floor, Get up from the crouch.
3. Run a policy, then drive it with the pad.

Space, Escape and the STOP button request torque off. Support the robot because it can drop. Check for any unconfirmed IDs.

**15 December 2026: hold first, and diagnostics.** After 14 Dec's holds (every torque-off from a 12 Dec guard
tripping on a glitch), a glitch now holds the robot and the hold clears by itself after 1 s of healthy feedback; torque
goes off only for a hazard or after 10 s without servo feedback. A hold needs no IMU; a get-up or blend waits for it up
to 1 s; a policy needs it fresh (0.1 s). The watchdog records every thread's stack for a frame over 60 ms
(`logs/stalls.txt`), and each log row has the frame's read/write/effort times and the error totals. `diag.py` (on the
Pi, server stopped, torque off) measures the system settings, the bus alone and beside the IMU and a busy thread, and
the IMU at 50 and 100 Hz; `analyse_logs.py --fetch USER@HOST` (on the Mac) summarises the logs. The session plan:
`../docs/test_plan_2026-12-15.md`.

## Safety: on the robot, whatever the client does

- **Torque limit:** 30 % (the servos' TORQUE_LIMIT register) for torque-on, holds and pose blends on the stand. 100 % is set automatically as a policy, the get-up or the sit-down starts, as they were trained (the user, 2026-12-10). Any hold, stop or the end of a get-up brings it back to 30 %. The page's slider still overrides it by hand.
- **Arming** requires fresh gyro and gravity, confirmed torque off, complete health and position reads and valid stored limits. The runtime verifies the goal and torque limit before enabling each servo 30 ms apart, then checks all torque states, health and positions again. The final readings must be within 0.15 rad of the individually captured positions. Startup never fills missing positions, retries IDs or falls back to sequential polling.
- **Interrupted or failed startup** requests torque off for all and verifies it, with a second attempt if needed. The phone can interrupt startup with Stop. **Torque unconfirmed** means a servo may still be powered. Keep the robot supported. An off controller state alone cannot establish electrical isolation.
- **Writes per limb:** one SYNC WRITE per limb, 2 ms apart. The gap shrinks when the frame is late, so the last limb is written by 14 ms into the 20 ms frame. The six limbs don't start a step at the same instant.
- **Targets:**
  - clipped to the model's joint limits, 0.02 rad inside them;
  - each moves at most 10 rad/s, 0.5–20 from the page. The vetted walk `crab-hang3-walk-stride3-s0` peaks at 9.4 rad/s turning (LR_J0) and 7.3–7.9 rad/s walking (`target_rates.py`). A joint lying outside its limits, such as the arms' yaw at 0, is brought in at that rate.
- **Poses:** blended by smoothstep, all joints together, when the two postures are close (no joint more than 0.3 rad apart). Between postures that differ more, such as standing (claws down) and the swing's or dance's stance (claws up), the move is a **staged bridge** (`bridge.py`, after Robot Studio's): raising the claws, the legs take the new stance first, then the left arm, then the right; lowering, the reverse. Each group of joints moves over 3 s while the others hold. A bridge runs at 100 % torque, holds past 35° of tilt, and drops back to 30 % when it arrives. In simulation (`bridge_check.py`, 7.4 V, 2026-12-10), standing into the swing's stance and back: no falls, tilt 4.1° at most, peak 78–79 % of stall (the middle knees), feet sliding up to 42 mm as the middle legs swing out. A plain blend of every joint at once tipped the robot 68° and fell, even over 5 s.
- **Get-up and sit-down:** the crouch planner (`analysis/crouch_planner.py`), from the crouch rest pose, planned from the servos' positions. First run on the robot 2026-12-10: it stood in 10.3 s, level within 1.6°.
- **IMU freshness** uses the older of two host reception times. The reader requests 10 ms reports, polls every 2 ms and timestamps parsed gyro and gravity independently using the [Adafruit report handler](https://github.com/adafruit/Adafruit_CircuitPython_BNO08x/blob/main/adafruit_bno08x/__init__.py). Identical new reports count. Polling cached properties leaves the timestamps unchanged. A missing driver hook blocks arming. These times exclude any backlog before the driver receives data. Check both channels on the installed Pi library.
- **Link and tilt** retain the 0.5 s command timeout, 1.5 s hold timeout, 60° policy tilt limit and 35° bridge or plan limit. Loss of the client also cancels plans and blends. Reading `/state` does not count as a heartbeat.
- **Packet recovery** handles echo and scans by byte after a bad header, length or checksum. Duplicate replies, error flags and out-of-turn encoder values invalidate the reading. The armed loop budgets 7 ms for a position group and up to two individual rereads, one per missing ID, within 12 ms total. These are software timing targets. A silent group never starts a sequential scan in the loop. The next frame tries a fresh group.
- **Feedback loss** cancels the policy, plan or blend on the first unresolved position gap or either IMU age over 100 ms. The controller requests the bench torque limit and sends no new goals. Recovery cannot resume the move. Stop and deliberately re-arm after diagnosis. Ten invalid frames in a rolling second or one second of sustained loss triggers torque-off. A dropped connection can prevent both the limit change and the release.
- **Loop timing** cancels motion if target computation takes a full frame, updates are over 40 ms apart or ten consecutive deadlines are missed. A gap over 100 ms or another timing fault while latched requests release. The loop releases on exceptions, non-finite targets and a joint lagging by more than 0.8 rad for one second.
- **Health** blocks arming and requests release on a servo fault register, a reading below the 6.6 V cutoff or temperature at or above 55 °C. Health data older than one second while armed also triggers release. The 55 °C threshold and timing and lag thresholds are provisional. Confirm them against bench logs. Telemetry samples cannot rule out shorter supply dips.
- **Policies refuse to start:**
  - without a fresh IMU reading;
  - before the IMU's mounting is measured (`cli.py imu-calibrate`; `calibration.json` → `imu.verified`);
  - when trained for other joints or another frame rate;
  - when they need what the runtime doesn't build (stages, camera or target inputs), or a scripted motion without its `reference.npz`.

  A policy trained on a different model hash runs, but the page notes it.
- **Telemetry** reads one limb after writes if the frame has reached at most 16 ms. The phone and `/state` show per-ID retries and misses, both IMU ages, missing positions, any unconfirmed torque state and the active inset. Counts accumulate for the process lifetime. The logs add `age_gyro_s`, `age_gravity_s`, `retries`, `invalid_positions` and `middle_inset_mm`. Ignore the retained position vector on invalid frames. `imu_freshness.py` summarizes report ages and falls back to value changes for older logs. Periodic log compression runs outside the control loop.

## Middle-foot stance

Both settings default to 0 mm. Use `--swing-inset-mm 20` or `30` for `arms-up-swing-late2`, and `--dance-inset-mm 5` or `10` for `crab-dance-late2`. Each setting applies only to its named task. The runtime checks the model hash, joint order and original middle-leg pose, and solves the two hip lifts and knees once at load time. The requested distance is a reduction in radius measured from the body axis, preserving toe height and hip yaw. The entry bridge, rhythm reference and observation origin use that same adjusted home. The robot's standing pose, get-ups, walk, cable limits, saved policies and training files stay unchanged.

### Simulated checks, 12 December 2026

Each row used 12 matched worlds at the nominal 7.4 V setting with 6.6–8.4 V variation, the late2 sensing delays and 4096-count encoders. From standing, each world took the staged bridge in, ran the ONNX policy for 8 s, then returned to standing. RMS is the maximum across joints after averaging squared torque across the entire policy window and all worlds. The worst joint was a middle hip in every row. The previous static screen and the settled policy evaluations in the [review](../docs/snappy_review_2026-12-12.md) use different starts and sampling windows.

| Move | Inset | Worst RMS, N·m | Change | Peak tilt during policy | Left / right rear contact |
|---|---:|---:|---:|---:|---:|
| Swing | 0 mm | 0.4814 | — | 1.3° | 100 / 100% |
| Swing | 20 mm | 0.4137 | −14% | 2.4° | 100 / 100% |
| Swing | 30 mm | 0.3791 | −21% | 2.8° | 100 / 100% |
| Dance | 0 mm | 0.3600 | — | 6.6° | 98.3 / 99.6% |
| Dance | 5 mm | 0.3402 | −6% | 6.5° | 97.9 / 99.0% |
| Dance | 10 mm | 0.3251 | −10% | 6.4° | 97.7 / 96.0% |
| Dance | 15 mm | 0.3128 | −13% | 6.2° | 96.8 / 91.1% |
| Dance | 20 mm | 0.2977 | −17% | 6.0° | 94.6 / 82.7% |
| Dance | 30 mm | 0.2717 | −25% | 5.3° | 73.5 / 65.0% |

No simulated falls or task terminations occurred. The larger dance offsets unloaded the rear legs, so offsets over 10 mm remain simulation-only for dance. Fixed-voltage repeats at 6.6 and 8.4 V also completed with no falls for the baselines, swing 20 and 30 mm and dance 10 mm. With 30 mm, swing RMS reached 0.3671 and 0.3880 N·m respectively. **Swing still exceeds the review's approximate 0.36 N·m continuous reference.** Limit exposure in any later trial. The runs do not establish thermal endurance, cable clearance, push recovery or performance on the physical bus.

Reproduce from the repository root with the frozen bundle and saved runs. Change the run and inset for the other rows. Add `--vin 6.6` or `--vin 8.4` for fixed-voltage checks. Omitting values after `--blend` skips the plain simultaneous blends.

```bash
.venv/bin/python robots/crab-hd1910-hang/runtime/bridge_check.py \
  gym/runs/crab-hang3-arms-up-swing-late2-7v4-s0 \
  --model gym/bundles/crab-hd1910-hang-20261210/crab-hd1910-hang-7v4.toml \
  --middle-inset-mm 30 --each 3 --blend --policy-s 8 --worlds 12
```

## Observations

Observations are built as `gym/robogym/skills.py`'s OnnxSkill does, in the order `policy.json` lists:
- gyro and gravity in the base frame (gravity `(0, 0, -1)` when level);
- q − home and joint speeds. Speeds come from successive positions, unfiltered: training saw the simulator's true speed plus 0.3 rad/s noise, and a low-pass would add lag it never saw. The HD-1910's speed register's units aren't known.
- the last action, the command (sent by the page already as a share of the task's top command, i.e. robogym's command ÷ `command_scale`, clipped to ±1), and the gait clock (`clock_hz`);
- goal index 0, and reference progress;
- for the dance and the swing, the move's index (a list on the page when the policy has several moves).

**Rhythm references** (`style.py`, numpy only): for a policy whose `policy.json` has a `style`, the targets go round its reference, not home. A style joint's reference is home + offset + speed · (sin1 sin p + sin2 sin 2p + cos1 cos p + rise2 (1 + sin 2p)/2) + the turn term, where p is the gait clock. A move is always at full amplitude; a walk's style scales with the commanded speed. The test checks it against robogym's own `style_reference` for every move of the dance and the swing.

**Scripted motions** (`policy.json` has `reference`: the salute, the flips, the jump):
- **The script:** `put_policy.py` exports it beside the policy as `reference.npz`: its joints at every control step, made for the current design by robogym's `load_reference`.
- **Targets:** with `act_on_reference`, they are the script's joints `lead_s` ahead plus the actions; the network observes the reference's progress.
- **End:** the policy holds at its training episode's end (the salute: 3.8 s).
- **Refused without the file:** a policy with no `reference.npz` won't start, so it can't play wrong.

**Script only (no network):** the page's checkbox plays a scripted motion or a rhythm with the actions at zero, the targets being the script itself. The same IMU freshness and mounting checks apply. For the salute that is the gentlest way (see below), but for the dance it isn't.

Targets are `home + action_scale · a`, where `a += action_filter · (clip(net, ±clip) − a)`.

## Tested

`.venv/bin/python -m pytest robots/crab-hd1910-hang/runtime/tests` covers the following on simulated devices.
- units;
- malformed packets, echo, deadlines, individual retries, fallback isolation and recovery
- incomplete enables, interrupted starts, WebSocket Stop and unconfirmed release
- channel stalls, repeated IMU values, timing, supply, temperature and lag faults
- stance geometry, style reference, entry bridge and policy observation alignment
- per-limb writes and their gaps;
- staggered torque-on;
- the rate limit and the joint limits;
- the watchdog, tilt guard and bus guard;
- the IMU mounting maths;
- a policy's observation and targets.

On the Pi, against the fake bus (2026-12-10), with the unvetted `crab-hang3-walk-stride-s0` as a load test only:
- frames were 14–18 ms, the limbs' gaps included, with 0.5–1 % late;
- the ONNX policy takes 0.5 ms;
- the watchdog held it, and stop let go.

**Not yet seen on the servos.** The Pi's UART got no answer from the bus (wiring under check). Whether firmware 3.46 answers SYNC READ is still open: `cli.py bus-test` says so, and times a real read of all 22.

## Bench motions checked in simulation

Checked at 7.4 V (varied over 6.6–8.4 V) on the current design (1dc788e9c9f3d029) with `sim_check.py`, 2026-12-10. All three were trained on the previous design (5c632b276e2c2474) at 6 V.

| Run | Policy at 7.4 V | Open-loop (no network) at 7.4 V |
|---|---|---|
| `crab-hang2-crab-dance-wide2-s0` | 0 falls of 8; 98 % in step; tilt 5.4° RMS; worst servo (LM_J1) 96 % of rating | 0 falls; tilt 9.5°; LM_J1 at 212 % of rating: use the policy |
| `crab-hang2-arms-up-swing-wide-s0` | 0 falls; in step; tilt 1.6°; LM_J1 at 111 % of rating | 0 falls; tilt 0.3°; RM_J1 at 92 % |
| `crab-hang2-salute2-ref-s0` | 0 falls of 8; tilt 1.1° at most; peak 29 % of stall; worst 53 % of rating | 0 falls; tilt 1.8° at most; peak 21 % of stall; 30 % of rating: the bench choice |

Run on simulated servos through the controller, the salute's targets follow the script exactly with the network off, and stay within 0.07 rad of it with the network on. It ends in a hold after 3.8 s.
