# Snappy v1 · Servo dropouts, control loop and gait review

12 December 2026 · HD-1910 hanging hips · shared checkout on main

**Implementation update, 12 December.** This review describes the original controller. The [runtime notes](../runtime/README.md#middle-foot-stance) now cover the local startup fix, feedback guards, test results and opt-in stances. The corrected moving-policy checks reduced swing hip RMS by 14–21% at 20–30 mm. Dance lost rear contact at those offsets, so its runtime options stop at 10 mm. No changes were deployed. The physical dropout remains unresolved.

## First read

**Keep torque off.** Two things need to be resolved before motion. The bus is unreliable, and the controller can turn one missing reply at startup into a large unintended command. I reproduced the second problem on the fake bus. No hardware was accessed.

**First place to look** — the purple D lead at both ends, especially the N6 hub joint, and the adapter’s DC− return. Check the adapter’s RX lead to the Pi at the same time. The partner’s newly published measurements make an RX glitch a strong alternative for the later near-total dropout. Snappy has no confirming waveform yet.

**On the next visit** — disconnect power before changing wiring, check the A jumpers and header alignment, then take a torque-off baseline with the runtime stopped. Compare individual and group replies with the IMU idle and active. Try D beside the existing DC− lead, the other D socket, then isolate the UART or one limb at a time. Change one thing per test. A clean group read by itself is insufficient to clear startup.

**For the gait** — match the finger targets in training and on the Pi before tuning steering. In simulation the current runtime margins changed full-forward error from 7.1 to 19.8 cm per metre. Removing the arm yaw margin alone made it slightly worse. For claws-up moves, bringing the middle feet inward is a better first experiment than lowering the body. Prefer the crouch get-up whenever the starting posture permits it.

### Evidence and scope

- **Reported hardware** comes from the operator and [11 December incident notes](handoff_2026-12-12.md). The **only physical policy test** was the earlier swinging-arms test. It shook. The later IMU setting and all three delay-trained policies await a motion test. Every drift, walking speed, get-up load and stance result below is simulated.
- **Measured** identifies existing logs, simulated runs or host tests as stated. **Configured** values come from the code, calibration, spec or saved run metadata. Calculations identify their inputs. Costs and future effects in the rankings are **estimates** unless a measurement is specified. Times are hands-on engineering or bench time, excluding queueing and parts procurement.
- This is a review. The peer training session owns [tasks.py](../../../gym/robogym/tasks.py), [ppo.py](../../../gym/robogym/ppo.py), the gym tasks and the planners. Changes below are proposals. There was no training, deployment, soldering or motion.

## 1 · Find the communication fault

### Why start at the shared wiring?

**Reported, torque off throughout.** At 19:08 all 22 responded. After the move to the floor, individual pings to LF_J0 (10) were 50–85% corrupt and LR_J1 (31) 15–65%. LM_J0 (20) joined later. Other units, including downstream units on the same limbs, still managed 20/20. After moving D, group reads missed 10 in 62/1,500 frames (4.13%) and 31 in 2/1,500 (0.13%). Those denominators measure a different operation from pings. After rerouting, coiling **and power cycling**, almost all answers disappeared. Only some right J0s (50, 60, 40) got through about 40% of the time. Uncoiling failed to restore service.

**Interpretation.** The first pattern fits marginal edges, contact resistance, branch loading or differences between transmitters. A completely broken left chain fits poorly. The later collapse puts the common D connection, adapter supply/return, A selectors and UART plug first. Handling may have disturbed a joint. The power cycle also changed the initial conditions for software detection. Neither the coil nor a Pi-side fault is proven. A UART fault can still depend on byte pattern or timing. The original corrupt *individual* replies cannot be explained solely by a group parser. With torque off and only the BNO085 fitted on the bonnet, motion current and absent peripherals are poor first explanations.

### What is connected

I reviewed Studio’s Wiring, Board assembly and Hub 3D views against the [hub layout](hub_layout.perfboard.json), [assembly connections](hub_assembly.json), [bonnet plan](bonnet_layout.md) and [calibration A5](servo_calibration.md). The operator confirms six adapter conductors. Pad locations below are documented and need checking against the build.

| Path | Expected connection | Check |
|---|---|---|
| Hub to adapter power | N11 → DC+, M14 → DC− | Direct servo-ground reference already present. The hub feeds the servos. Check conductor capture and polarity. |
| Hub to adapter data | N6 → **D only** on either servo socket | V and G on that socket stay empty. Hub ports use 1 data, 2 positive, 3 negative. |
| Bonnet UART | J2, Pi 8/GPIO14 TXD → TX and 10/GPIO15 RXD → RX. J3 → UART GND | Read the silk screen, check for a one-pin shift and both jumper caps on A. [Waveshare specifies same-label wiring and A for UART](https://docs.waveshare.com/Bus_Servo_Adapter_A/Product-Wiring-Example). |

The [logical schematic](../electronics.json), [shared electronics notes](../../../parts/ELECTRONICS.md), [earlier hub build](hub_build.md) and the “only ground” text in `c-uart-g` can mislead here. The later `c-adapter-g` connection and calibration agree with the operator. **Keep both existing grounds.** Confirm the direct path separately so the UART and UBEC path cannot mask an open DC− lead.

With column 1 at the robot’s left, the layout shows LF joining data at **N6**, LM at I6 and LR at D6. The top jumper K6–K22 reaches the right rail, with RR at B22, RM at G22 and RF at L22. Inspect N6 and the column 6 joints first. On this topology a completely open K6–K22 alone would isolate the right side, which still gave some replies.

### Ranked bench work

Support the robot independently. Shut down the Pi, isolate the pack, USB and any other supply, and verify power is absent before reseating, rerouting or checking continuity. Let stored charge dissipate. [Fluke’s meter guidance](https://www.fluke.com/en-us/learn/blog/maintenance-monitoring/how-to-use-a-multimeter-guide) covers unpowered checks. Power down between configurations. No hot-plugging, cutting or soldering.

| Rank | Action and type | Expected result and decision | Estimated cost |
|---|---|---|---|
| 1 | Hardware inspection. Photograph the routing. Check A/A, J2/J3, D grip, DC±, N6, M14 and the rail jumper. Test isolated leads end-to-end while gently flexing them unpowered. | Best first chance of restoring the common path. A change with flex identifies a contact to repair. Stop if polarity or continuity is uncertain. | 10–25 min, existing meter |
| 2 | Read-only diagnostics. Check UART ownership and timing, run individual pings and position reads, then grouped reads with the same IDs in different orders. | Separate a real corrupt reply from a lost group tail or slow fallback. Capture a baseline before changing routing. | 15–30 min plus 1–3 h if adding packet counters |
| 3 | Hardware routing. Bring D close alongside the **existing M14 → DC−** wire along the run, gently twist where practical, avoid coils and power bundles, relieve strain. Separately try the other D socket. | Smaller loop area may reduce pickup. A socket-specific result points to contact. Use a short replacement only if reversible. [Both sockets are equivalent](https://docs.waveshare.com/Bus_Servo_Adapter_A/FAQ). [Cable noise mechanisms](https://www.analog.com/en/resources/technical-articles/understanding-commonmode-signals.html) | 10–25 min, no purchase for rerouting |
| 4 | Isolate the UART if failures remain widespread. With power off, disconnect Pi UART and select B for a USB read-only comparison. Keep hub power and traffic comparable. If available, compare D at the adapter with the RX reply arriving at Pi pin 10 using suitable test equipment. | Clean D and damaged RX prioritize the adapter/bonnet/UART. USB success alone also changes grounding and timing. Corrupt D on both paths favors the servo side. | 30–90 min, existing USB cable and optional scope |
| 5 | Hardware isolation, earlier for localized failures. Start with one previously responsive limb, then LF alone. Add branches singly. Swap whole LF/RF, LM/RM, LR/RR leads only across verified identical hub pinouts. | A fault following the port implicates the hub. Following the limb implicates its chain or transmitter. Returning with population suggests loading or a shared supply/return. | 30–60 min |
| 6 | Conditional hardware trial. With Pi-side evidence, compare a removable **1 kΩ series lead at the adapter RX end**, going to Pi RXD on J2, against a plain lead. Leave D and ground alone. | Tests the documented Harambot fix. Added resistance can slow transitions within a calculated 1 µs bit at 1 Mbaud. Reject it if errors or timing worsen. | 15–30 min with a prepared lead, small parts. Ask first before any last-resort soldering. |

**Read-only baseline.** With torque confirmed off and the runtime and other serial clients stopped, the existing Pi command is `~/snappy/bin/python ~/snappy-runtime/bus_watch.py`. It never switches torque off itself. Each line covers **ten reads**, with no fixed two-per-second timer. `22/22 clean` means ten good responses per ID. The watcher expects all 22. For a partial harness or to distinguish individual errors from a lost tail, use the [optional bench diagnostic](#optional-bench-diagnostic) below.

**IMU comparison.** Start the watcher with no IMU reader. In a separate Pi terminal run `~/snappy/bin/python ~/snappy-runtime/cli.py imu` once. This reads only the IMU for 10 s. Mark start and end times and compare the watcher before, during and after. Keep the wiring still. Repeat if the error rate changes. Close the watcher before running another UART client. Separately, `~/snappy/bin/python ~/snappy-runtime/cli.py bus-test` prints its initial mode and times 100 reads. Only its first frame reports completeness.

**Proposed acceptance test.** Record wiring photo, power cycle, supply, serial mode, elapsed time, per-ID good/bad counts, first bad packet, error class and longest bad streak. Repeat the same 1,500 full reads per configuration and equal individual samples. Require zero corrupt/missing replies, actual SYNC mode, repeat clean cold starts and a longer shell-on floor soak covering the original minutes-long deterioration. This tests static communication only. Motion still needs the controller fixes and an explicit go.

### What Harambot actually changed

I reviewed the partner’s Pi runtime in commit `b8ef007` on `origin/main` at `28b2142`. The operator reports successful physical walking and push-ups. [Harambot’s project notes](../../harambot-v1.1/CLAUDE.md) also record a 172 s walk without falling, with foot drag and lateral drift despite only 7° heading change in 33 s. Stabilizing yaw alone would miss this failure mode on either robot. The hardware figures here are the partner’s recorded measurements. I did not inspect the deployed Pi or the original scope captures.

**The 1 kΩ fix is now documented.** [Harambot’s wiring record](../../harambot-v1.1/docs/hub_wiring.md#L75) describes **five** conductors, D and V on the servo socket, UART TX/RX/GND, DC terminals unused and ground returning via J3. It has 19 servos and a chest IMU. Snappy has a direct DC− return as well as UART ground. Retain both.

Early Harambot errors also varied with wiring near the UBEC and with I²C activity. On 1 December a servo reply triggered repeating **60 ns low pulses at 3–6 MHz on the adapter RX output**. The partner reports that a 1 kΩ series resistor at the adapter end eliminated the pulses and yielded about 160,000 clean replies across bench-supply tests including IMU activity. The notes explicitly leave battery performance and 1 Mbaud unverified in that experiment. The earlier 1 Mbaud trial had yielded only one clean reply in 950, before the fix.

**Implication for Snappy.** Routing sensitivity and single-bit errors fit both histories. The early left-side selectivity favors checking hub/contact and D routing first. The later widespread failure makes RX instability a close alternative. Look for wrong 1→0 bits in known reply bytes and compare D against RX during and immediately after a response. An instrument that only resolves the 1 µs serial bits can miss 60 ns glitches. Compare identical pings with the IMU idle and with an IMU-only reader active, keeping other variables fixed. An association justifies testing timing and RX, without assigning blame to the IMU. If RX spikes repeat, move the reversible R1 comparison ahead of branch swaps.

### Which Pi techniques transfer

| Priority | Observed Harambot implementation | Recommendation for Snappy |
|---|---|---|
| First | [Servo parser](../../harambot-v1.1/hardware/harambot_runtime/servos.py) strips echo, seeks valid fixed-length packets one byte at a time after damage, counts per-ID retries and stale samples, and raises when no initial position exists. [Studio arming](../../harambot-v1.1/hardware/harambot_runtime/studio_control.py#L302) rejects stale, non-finite and out-of-turn readings, then verifies torque. | Port recovery, validation and counters. Keep Snappy’s per-joint zero offsets and explicit fresh startup checks. Bound retries to the remaining frame budget. Harambot allows three single-ID retries at 2 ms each and up to five stale steps. A burst of missing IDs would exhaust Snappy’s frame. Both implementations can latch fallback on an empty first read. |
| First | [IMU reader](../../harambot-v1.1/hardware/harambot_runtime/imu.py) timestamps gyro and game rotation reports separately even when values repeat. The older timestamp controls a 100 ms timeout before and during motion. | Start with report timestamps for Snappy’s existing gyro and gravity and test a stalled channel independently. Preserve the measured mounting transform. Compare a scheduled sensor read with the free-running I²C thread under torque-off conditions. |
| Next | [50 Hz loop](../../harambot-v1.1/hardware/harambot_runtime/robot.py) overlaps **different buses**. At 500 kbaud it begins servo reads immediately and schedules the IMU at +3.2 ms during normal policies. Reads split 10 + 9 with a 0.8 ms gap after a long burst caused IMU errors. Goals use one group write and check transmitter drain. Startup and lean trim read sequentially. | Trial two groups of 11 at the current baud if simultaneous traffic hurts reliability. Keep the two UART directions serialized. Measure transmit completion and rail sag before collapsing six writes. Do not copy the 3.2 ms offset without a Snappy timing trace. |
| Next | [Export checks](../../harambot-v1.1/hardware/export_robot_policies.py#L88) compare NumPy inference and targets step by step with the training implementation. [Studio commands](../../harambot-v1.1/hardware/harambot_runtime/studio_control.py#L580) ramp and clip directional ranges. | Keep ONNX. Compare identical observation histories, actions, task bounds, final rate-limited targets and raw counts against gym. This would flag the J4 difference. Include missing frames, command release and reversed directions. |
| Conditional | [Target smoothing](../../harambot-v1.1/hardware/harambot_runtime/robot.py#L171) uses skill-specific filters and detects rapid reversals in **both** targets and encoders. The partner’s Dance log replay cut left-knee p95 target step from 8.45° to 4.04°. A timing hold requires fresh feedback and balance. | Log synchronized reversal counts in the swing retest. Add damping only if the delay-trained policy still shakes. Calibrate per joint and model the filter in evaluation. Harambot’s ankle lean trim, posture thresholds and leg speed cap are specific to its biped. |

**Baud decision.** The partner reports two 3,000-cycle torque-off tests at 500 kbaud, no UART or IMU transfer errors, and two keyboard deadline misses versus zero in Studio. In Snappy’s 22-servo case the calculated minimum for two groups of 11 at 500 kbaud is 214 bytes × 20 µs + 0.8 ms = **5.08 ms** before turnaround. At 1 Mbaud the same split would take at least **2.94 ms**, versus 2.06 ms unsplit. The 500 kbaud option is a later configuration experiment, estimated ½–1 day including recovery planning and timing validation. It requires compatible settings at both ends. Leave the servo configuration intact while communication is unreliable.

**Additional checks.** [Pi setup](../../harambot-v1.1/hardware/pi_setup.sh) intends to put the PL011 on GPIO14/15 and free the console. It writes the overlay conditionally. On Snappy check `readlink -f /dev/serial0`, boot console, serial getty and competing users. Confirm the actual UART and, if it is the mini UART, its clock stability. See [Raspberry Pi UART configuration](https://www.raspberrypi.com/documentation/computers/configuration.html#configuring-uarts). Borrow the [probe’s](../../harambot-v1.1/hardware/studio_probe.py) exclusive access and raw-byte diagnostics. Preserve Snappy’s read-only Studio `/state`.

## 2 · Ranked software and policy work

| Rank | Change and owner | Expected effect | Estimated cost |
|---|---|---|---|
| 1 | Runtime · fail safely on partial startup, bad packets and stale sensors | Prevent the reproduced unintended goal and continued motion on stale state. Required before torque-on. | 1–2 days including fault tests |
| 2 | Runtime and evaluation · match per-joint limits, command envelope and installed mass | Remove a large simulated source of disagreement before steering changes. Keep cable clearance. | ½–1 day plus calibration check. Retrain if endpoints change. |
| 3 | Runtime · measure each stage and trial smaller write gaps | Estimated 4–5 ms earlier final limb on healthy reads, subject to power and timing tests | ½–1 day, no retrain for profiling |
| 4 | Peer planners and style policies · prefer crouch, redistribute support, reduce sustained hip load | Largest measured opportunities for reducing load. Static middle-foot trial reduced worst RMS 15–22%. | 1–2 days plus style fine-tunes |
| 5 | Runtime prototype and peer retrain · separate heading control and lateral tracking | Smaller heading error immediately in simulation. Lateral error needs its own objective or measurement. | ½–1 day for prototype, then one remote comparison |
| 6 | Peer retrain · improve high-speed sampling and reward, then test cadence | Target the full-forward and rightward deficits without increasing shaking or heat | 1–2 days of experiments, one remote run at a time |

**Training cost basis.** The saved run logs record about 28 min for stride13 and 15 min each for swing and dance. These are historical GPU measurements. An equivalent run on comparable hardware is an estimate of that order. There is no measured Titan X timing here. If training is warranted, the peer can benchmark a short run on the offered remote GPU first.

### Why startup takes priority

**Measured on the fake bus.** In [Controller.torque_on](../runtime/controller.py#L219), the initial stored-limit checks and staggered enables can all succeed. The last read then discards its validity mask. [Servos.read_state](../runtime/hardware.py#L92) supplies zero for a missing ID. The controller adopts that as the position and enters hold. The next rate limit starts from the invented position.

With `FakePort` at home and a valid initial frame, I flipped one checksum bit in LF_J0’s final group reply, then restored clean reads. Startup still reported “22 servos on”. Measured position was **1,562 counts**. The next goal sent was **130 counts**. The difference is 1,432 counts, calculated as 126° before any servo-side clamp. This is a requested goal in a test. No physical travel was measured. The existing 28 runtime tests passed without catching it.

1. Require a complete, fresh, plausible position vector before enabling and again before committing to hold. Check every enable, handle exceptions and interrupted starts, and never write from placeholders. On failed startup abort, request torque-off for all, verify where possible and flag unknown torque state if the bus is lost. Keep the robot supported. Latch the fault until deliberate re-arm. Add tests for first, middle and last failures, corrupt length, stale readings, partial enables and failed rollback.
2. [The loop](../runtime/controller.py#L482) advances on old joint state for up to four bad frames. Five consecutive failures trigger hold, 50 trigger off, nominally **1 s** at 50 Hz despite the 0.5 s message. A good frame resets the count. Freeze target and phase progression immediately on invalid data, account for wall-clock plans and blends, and enforce elapsed age and recurring-error limits. Avoid a jump forward on recovery. Define the supported stop response for each posture.
3. [IMU age](../runtime/hardware.py#L237) resets when the library returns usable values, including cached values. A changed gyro is only a freshness proxy. Track timestamp or sequence per gyro and gravity report, monitor them throughout motion and inhibit continuation on stale data. Check the [specified 6.6 V cutoff](../spec.md) separately. I found telemetry but no enforcement in the reviewed controller/server. Verify any external protection and inhibit new high-load moves on undervoltage. A park sequence needs valid feedback.

### Why a lost tail is ambiguous

**Measured on an identical fake 22-ID byte stream.** Both parsers recovered all 22 clean packets and 21 after one bad LF_J0 checksum. Changing its length byte from 4 to 132 left Snappy with **6/22** and Harambot with **21/22**, missing only ID 10. [Snappy’s parser](../runtime/hardware.py#L67) trusts the length to advance or stop. On the real bus a missing response could also interrupt the reply sequence. Capture raw bytes to distinguish them. Validate exact length, expected ID, checksum, error byte, duplicates and frame boundaries. On damage, rescan by byte within the original time budget. Never fill gaps from earlier frames.

An empty first group read permanently selects sequential reads in that process. The [watcher](../runtime/bus_watch.py) does not show the mode. Restart for each test and log `sync_read_ok` in the same process. With [the bus library](../../../tools/hd1910.py) waiting up to 100 ms per missing servo, a silent bus could cost **about 2.2 s per scan, estimated**. Refuse policy start in fallback. Give diagnostic reads their own explicit mode and bounded retries.

## 3 · Walking and straightness

**Measured in MuJoCo** with stride13, matching frozen model `1dc788e9c9f3d029`, 16 worlds per direction, 10 s from home with staggered gait phases, first 1.5 s excluded. No falls in 112 trials. Speeds are magnitudes along the requested body axis. Positive yaw is left. Off-line is the mean absolute perpendicular endpoint error divided by distance along the initial commanded line. RMS is the worst joint over time and worlds **for that command**, relative to the configured 0.294 N·m reference.

| Command | Asked → measured, m/s or rad/s | Tracked | Heading change | Off-line | Worst joint RMS |
|---|---:|---:|---:|---:|---|
| Forward | 0.1891 → 0.1326 | 70.2% | −7.63° | 7.08% | LM_J1 77.8% |
| Half forward | 0.0945 → 0.0876 | 92.6% | +5.20° | 1.37% | RM_J1 57.9% |
| Reverse | 0.1134 → 0.0955 | 84.2% | +4.76° | 6.84% | RF_J1 66.5% |
| Left | 0.0945 → 0.0928 | 98.2% | +10.56° | 17.85% | LF_J1 65.6% |
| Right | 0.0945 → 0.0778 | 82.3% | −4.29° | 4.16% | LM_J1 73.0% |
| Turn left | 1 → 0.969 | 96.9% | — | — | LF_J1 80.7% |
| Turn right | 1 → 0.941 | 94.1% | — | — | RF_J2 63.9% |

The saved walk report pools all commands including standing across eight worlds each. Its 49.5% RM_J1 average obscures the left-turn limit. Leftward travel nearly meets its speed request yet misses the line most. Full forward has a **+0.019 m/s leftward** body velocity even while yawing right. These errors can cancel in the world frame.

### The fingers change where the robot goes

[Stride13](../../../gym/tasks/walk-stride13.toml) fixes both J4 fingers at 0 because the claw pads are feet. [Deployment](../runtime/put_policy.py) exports this as `bounds.json`. [The final write](../runtime/controller.py#L558) then applies a 0.02 rad inset to **all** model limits. It opens LF to −0.02 and RF to +0.02 rad, calculated as 1.15° or 13 counts each. Verify the actual Pi files before relying on this prediction.

**Measured matched replay** using the same gait starts above. The runtime approximation changes only target limits and default target rate (10 versus gym 9.6 rad/s). It omits wire delays, target count rounding, actual calibration errors, supply transients and temperature.

| Simulated target rules | Full-forward off-line | Forward yaw | Worst forward RMS | Half / reverse / left / right off-line |
|---|---:|---:|---:|---:|
| Training rules | 7.08% | −7.63° | 77.8% | 1.37 / 6.84 / 17.85 / 4.16% |
| Runtime defaults | 19.75% | +3.94° | 71.0% | 3.72 / 6.51 / 11.34 / 4.75% |
| Runtime with only J4 restored to 0 | 7.82% | −6.82° | 76.9% | 1.52 / 7.46 / 12.77 / 3.53% |
| Runtime with only arm J0 inset removed | 20.62% | +4.64° | 72.0% | 5.11 / 6.51 / 11.34 / 4.75% |

**Decision.** Align training, vetting and runtime on a measured, repeatable pad posture. A walking-only J4 exception up to zero is worth testing after checking both closed stops, clearance, calibration and sustained drive. Never command past the stop. If closure preloads either claw, keep a safe opening and retrain for it. Restoring J4 increased forward hip RMS and worsened some directions. This is a sensitivity finding, not a universal cure. Include arm J3 in future checks too.

### Which limits are worth changing?

The software insets are adjustable. [Calibration D1 and D7](servo_calibration.md) distinguish programmed endpoints from demonstrated cable and collision clearance.

- **Arm J0** can reach zero in stored limits for calibration. The model ends 4.30° short of straight out, the runtime 5.44° short. LF was tested to −5°. The palm can meet the middle calf in standing and the operator reports little cable travel outside zero. Keep the standing restriction. A special zeroing posture would need adjacent-joint clearance and slack verified on both sides.
- **Arm J1** spans −4.725 to +1.375 rad in the model, calculated as 349.5° overall and 347.2° with the inset. LF was tested slowly from −271° to +78.5° at 30%. RF’s full sweep is unverified. Preserve cable margin, including coupled J1/J2 poses. The spliced LF elbow cable pushed back below about −65° and the elbow test stopped at −86°. Style policies also bound J1 to ±π.
- **Measured pre-runtime policy targets** over 8 s, eight phases per standard command or style. Walking entered the J0 inset on 19.6% of LF and 1.2% of RF samples, the J3 inset on 15.6% and 47.1%, and J4 on every frame. Across walk, swing and dance, neither arm’s J1 entered its inset. There is no demonstrated gain from extending J1.

### Heading hold and lateral error

**Separate simulation**, full forward only, 16 worlds per seed, phase zero, 8.5 s measured after settling. The reference line starts at the settled heading. For this test, only delayed and held policy IMU inputs drive the correction. The simulator’s ground truth scores it.

| Runtime approximation | Mean absolute heading error, seed 100 | Mean absolute endpoint miss, seeds 100 / 101 | Speed, seed 100 | Worst RMS, seed 100 |
|---|---:|---:|---:|---:|
| Default | 3.56° | 217 / 226 mm | 0.1351 m/s | 70.5% |
| Add relative heading hold | 1.20° | 182 / 186 mm | 0.1346 m/s | 71.0% |
| Add hold and a diagnostic rightward bias | 1.01° | 31 / 30 mm | 0.1355 m/s | 73.2% |

The prototype integrated `−(gy·ωy + gz·ωz) / max(0.5, gy² + gz²)` with unit gravity and a 20 ms step, filtered the angle with α = 0.08 and applied negative feedback of 1 s⁻¹ capped at ±0.10 rad/s. The lateral test added −0.30 of the side command range **only at full forward**. Do not ship this constant. Direction, speed, pad posture and floor all matter. A gyro can stabilize relative yaw for a short run. It cannot observe accumulated lateral translation.

Prototype a ramped hold for steady translation with zero requested turn. Estimate bias at rest, use report timestamps, reset on intentional turns, stops or direction changes and inhibit on stale data, tilt or watchdog. Retain the original command separately from the corrected command. For feedback on actual line position use external tracking, such as a fixed overhead camera and floor scale during tests. No onboard camera is fitted.

### Speed experiments in order

1. **Fix command semantics first.** [The UI](../runtime/web/index.html) defaults to half range, horizontal drag turns and the side command stays zero. The server-side controller clips all axes to ±1. The saved 77-input policy scales are [0.189056, 0.094528, 1.0] in SI units, slightly different from the handoff. The trained forward range is −1.2 to +2 body heights/s, so enforce **−0.60 to +1** normalized forward in the controller, including WebSocket clients. Expose side travel separately and log requested and applied values.
2. **Train for the missing speed and line.** The task selects standing 20% of the time and emphasizes one axis for 40% of moving draws at 40–100% amplitude. Commands change every 4–8 s. Reserve examples near top forward and rightward speed and longer straight segments. Keep mixed commands and the existing delay distribution. Capped progress pays up to 1 along the desired direction. The weight-1.5 velocity reward falls exponentially with squared error at a calculated width of 0.033 m/s. Its measured mean contribution at full forward in the phase-zero trial was only 0.133. Test a broad along-axis term plus fine tracking, separate cross-axis error, and accumulated heading error for straight commands. The weight-3 turn term rewards smoothed rate. Side balance (−6) compares arms and pads. Neither measures the path. Keep slip, tilt and heat costs.
3. **Test cadence next.** Measured 1.498 leg touchdowns/s, 89 mm stride and 0.319 s airborne. At 1.5 Hz the target requires an estimated 126 mm forward per cycle, or about 2.14 Hz at current forward advance. Tripod phase (+2), flight bonus (up to +1 after a 0.22 s threshold) and touchdown cost (−1.5) favor longer steps. Changing the clock alone to 1.65 Hz in the phase-zero training simulation raised 0.131 to 0.142 m/s but increased endpoint miss from 71 to 101 mm. Test a trained cadence variant and scale the flight threshold with period. Reject gains bought with shuffling, slip, higher acceleration or excessive RMS.
4. **Inspect saturation before changing gain.** Scale 0.3 and raw clipping at ±4 give ±1.2 rad of residual authority. In the full-forward phase-zero baseline LM_J2 output was 4.26–5.11, clipped throughout, fixing its target at −1.269 rad inside its physical range. Try recentering that joint or tuning its residual scale in training. In a separate 128-world replay the largest settled target rate was 5.71 rad/s. Raising the runtime cap has little rationale. At 50 Hz the 0.3 filter’s calculated gain is 0.885 at 1.5 Hz with 23° phase lag, and 0.292 at 10 Hz. Preserve that shake attenuation during the first comparisons.

## 4 · Load, stance and get-ups

### Use the right denominator

**Configured and calculated.** The [robot spec](../spec.md) and [servo evidence](../../crab-bot/docs/servo_hd1910.md) give rounded continuous ratings of 0.29 N·m at 6 V and 0.36 N·m at 7.4 V, with 1.47 N·m stall at 7.4 V. The walking design budget is below **0.203 N·m RMS** (70% of 0.29). The full-forward, rightward and left-turn simulations exceed that budget. The operator’s acceptance of the higher rating for short moves leaves sustained heating a separate concern. Runtime 30% hold and 100% motion are configured drive ceilings. They do not measure torque or guarantee a thermal margin.

The live manifest defaults to 6 V. The reviewed **frozen 7.4 V** policy bundle already varies voltage over 6.6–8.4 V, gain by 0.9–1.1 and friction by 0.8–1.25. It retains 0.294 N·m rated, 1.177 N·m stall and 9.6 rad/s for normalization or limits. [BAM](../../../gym/robogym/bam.py) calculates motor stall at zero speed from the fitted motor constants and available voltage. For 6.0 / 6.6 / 7.4 / 8.4 V the model gives **1.136 / 1.250 / 1.402 / 1.591 N·m**. The calibrated 1.56 ms delay rounds to zero 5 ms physics steps. Retain the battery range and explicitly test latency, harness drop, friction and gain spread. Treat the single-spare fit and simulated actuator torque before gearbox friction as proxies.

**Mass check.** The frozen model is 1.238 kg. The operator confirms only the IMU as a bonnet peripheral. The current CAD’s absent camera, eye electronics, displays, mics, amp and speaker total an estimated 21 g before mounts and cables. Weigh the assembled variant and check fore/aft balance. Applying a blanket mass subtraction to the frozen model would assume identical contents and placement.

### Claws raised

**Saved simulation measurements** from the late2 runs, eight worlds for 8 s, settled samples. The swing’s RM_J1 and LM_J1 reached 125.4% and 121.4% RMS of 0.294, both above that reference throughout the measured window. The worst converts to **0.369 N·m**, about 102% of the rounded 7.4 V continuous rating. Dance reached 113.2% on LM_J1 (0.333 N·m) and 108.6% on RM_J1. LM_J1 exceeded 0.294 for 55.4% of samples. The handoff’s 107–123% and 134% figures lack a matched window. Keep them separate from instantaneous stall percentages.

**Measured static screen.** I used the swing home pose, solved each middle toe radially toward the body origin, and held targets without a policy for 4 s at 7.4 V, P32, nominal friction. One world per pose, RMS over the last 2 s. All four leg contacts held.

| Geometry | Worst hip RMS, N·m | Change from baseline |
|---|---:|---:|
| Current | 0.246 | — |
| Lower body 6 mm only | 0.259 | +5% |
| Middle toes 20 mm inward | 0.209 | −15% |
| Middle toes 30 mm inward | 0.191 | −22% |
| 20 mm inward and 6 mm lower | 0.215 | −13% |

Start with 20 mm and retain forward support. Inward feet also narrow the support polygon. Check rear load share, tip margin, arm clearance, bridge entry/exit, pushes and dance extremes before accepting a pose. The static percentages cannot be applied directly to a moving policy. Rebuild the style reference and fine-tune around the new stance. Both style tasks already weight mean squared torque −0.1 and heat −1 beyond 80% rating over 3 s. The walk uses −16 above 60% plus −2.5 for over-rating. Test a stronger worst-joint running RMS penalty in stages, score all joints and preserve style, delay tolerance and smoothness. Limit time spent holding claws up in early trials.

### Get-ups

**Measured fixed-voltage simulation.** The current [flat planner](../analysis/zero_planner.py) and [crouch planner](../analysis/crouch_planner.py) both stood 16/16 at 6.6 and 7.4 V. Flat starts used 16 limp poses. Crouch used the same settled placed pose in every world. Gain and friction varied. Sampled peaks are at 50 Hz. Loaded slide is the worst cumulative horizontal travel of a foot while loaded.

| Plan | Duration | Peak at 7.4 V | Peak at 6.6 V | Maximum tilt / slide at 7.4 V |
|---|---:|---|---:|---|
| Flat | 9.3 s | 1.402 N·m, RR_J1 at 2.34 s | 1.250 N·m | 10.7° / 38.9 mm |
| Crouch | 10.3 s | 0.606 N·m, LR_J1 at 7.98 s | 0.617 N·m | 1.7° / 15.2 mm |

Flat also peaked at 1.591 N·m at 8.4 V. It follows the modeled saturation ceiling across voltages. At 7.4 V this is about 95% of the specified stall and effectively 100% of BAM stall. The existing [flat check](../analysis/zero_planner_check.py) measured 1.18 times the **1.177** reference with a repeated random draw. That explains a seemingly impossible ratio above one.

**Planner proposal.** Keep flat experimental. At 2.34 s the rears support the tail while the middle legs tuck. Test a smaller tail lift, earlier middle contact or staggered tucks, and shorter loaded lever arms. Retiming can reduce acceleration but extends a static effort. Compare saturation duration, RMS, tilt, body rub, loaded slide and success across actual starting offsets and voltage. Use crouch only from its validated starting posture.

**Separate estimate of bus current.** Harambot’s [current limiter](../../harambot-v1.1/hardware/harambot_runtime/current_limit.py) scales the error between measured position and target during sit and rise. Its notes record a bench brownout that left torque enabled after the Pi rebooted. This matters when considering simultaneous writes. Their 10 A example and the code’s 20 A default describe different supply assumptions. Neither is a Snappy budget.

I applied the same current calculation offline to Snappy’s get-ups with Snappy’s own BAM constants, without limiting targets. At each 20 ms command, I summed positive motor supply contributions, `max(0, duty × motor torque / kt)` per joint. At 7.4 V the **estimated** median and maximum of 16 world peaks were **8.4 / 12.0 A flat** versus **1.47 / 1.70 A crouched**. Flat’s largest estimate came at 4.80 s, well after the worst single-joint torque. These estimates omit electronics, switching transients, wiring drop, actual stagger and between-sample peaks. They cannot size the supply or establish a safe current limit. Add this metric to planner comparisons, then validate against an independent rail trace. Budget an estimated half day for logging and comparison. A target limiter can also remove needed support, so retest every transition before considering one.

## 5 · Timing and the first useful physical comparison

**Measured historical logs.** Two policy segments in `run_20261210_190345.npz` and `run_20261210_190548.npz` contained 1,161 policy frames. Frame work p50/p95/p99 was 16.65/19.04/20.42 ms, with 24 above 20 ms. Gyro changes were typically 40–60 ms apart. Leg target acceleration was about 35–37 rad/s² RMS. Replay of the older `crab-hang2-arms-up-swing-wide-s0` matched targets to about 0.020 rad RMS. This is evidence of the shake and timing exposure. It cannot isolate IMU lag from joint delay. The later IMU request is 100 Hz, with about 54 Hz reported on 11 December. The new policies model joint delay 0–1 frames, IMU delay 0–3, report holds 1–3 and velocities from 4,096-count positions. Their physical effectiveness remains open.

**Reported Pi timing.** Position SYNC READ took 3.6–3.8 ms and the last write was around 14 ms from frame start. An earlier [Pi fake-bus benchmark](../runtime/README.md) measured 0.5 ms inference with a different walk. No real Pi stage trace for stride13 exists here.

**Measured local host medians in ms**, actual stride13 ONNX, fake serial port and IMU, 25 warm-up and 250 timed frames per setting. First and last times are relative to frame start. Writes include sleeps. The measured loop spans the control step and effort call, excluding logging. There is no wire time in this test.

| Gap cap | Position read | Observe | ONNX | First / last write | Writes | Effort | Loop |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 ms | 0.182 | 0.035 | 0.164 | 0.67 / 16.06 | 15.48 | 0.059 | 16.14 |
| 1 ms | 0.163 | 0.030 | 0.145 | 0.60 / 8.55 | 8.03 | 0.166 | 8.73 |

In this repeat the 2 ms setting skipped effort in 136/250 frames, which explains the short effort median. The 1 ms setting skipped none. The p99 final writes were 17.11 and 9.40 ms. An earlier host run measured medians of 13.71 and 7.46 ms. Sleep and host scheduling varied enough to miss the intended 14 ms deadline even without UART traffic. Quantify the gain on the Pi before adopting it.

**Calculated wire floors**, 1 Mbaud 8N1. A 30-byte request and 176-byte response set need 2.06 ms. Six grouped writes take 114 bytes or 1.14 ms. A single write takes 74 bytes or 0.74 ms. Most available savings are in the five waits. The bus stays half-duplex. Multiple independent buses require hardware changes and are low priority.

1. Timestamp read start/end, IMU report age, observation, ONNX, first/last write, effort, log flush and next start with a monotonic clock. Report p50/p95/p99 and missed deadlines. A write call can return while bytes are queued. Confirm wire timing independently where possible.
2. Compare 2 ms and 1 ms staggering with the same observations and goals. Budget packet duration and scheduler overshoot against 14 ms. Preserve staggered torque-on. After authorization, reject shorter spacing if voltage sag, drive peaks, errors or shaking increase.
3. Effort takes a calculated 0.74–1.18 ms of wire time plus turnaround. The 16 ms gate limits when the read starts. The 4 ms read budget and inner serial timeout can overrun. Skip it when too little time remains. Move compressed saves every 3,000 rows off the loop and count dropped log rows. Current `frame_ms` ends before that work.

### Compare simulated and measured loads once data exists

**Measured inventory.** None of the 198 local 10 December logs contains the new effort columns. There is no physical load comparison available. After bus recovery, startup fixes and explicit motion approval, start with a short supported swing for timing and shaking. Support changes forces, so use separately identified, equivalently loaded trials for torque comparisons.

- Record run/model hash, actual bounds, calibration, supply, floor, support and command. Add per-frame validity, sensor timestamps, limb write times and actual effort sample times. Keep pose transitions separate from steady policy windows.
- Match joints by name and sign, align to command and phase, and use only finite samples for that servo. One limb per frame gives at most about 8.3 Hz per servo. Sample the simulation on the same mask and retain a separate full-rate trace. This stream cannot resolve 10 Hz shaking or reliably capture short peaks. Use 50 Hz targets and positions for shake spectra.
- [Register 60](../runtime/hardware.py#L199) is signed drive in 0.1% units. Compare `load / 1000` with modeled drive duty at measured voltage and torque ceiling, alongside target error, speed and phase lag. Calibrate before converting to N·m. The current channel remains unverified. Report RMS, p95 absolute drive, high-drive duration, minimum voltage, temperature rise, fault flags, missing samples and applied `torque_limit` per joint. Investigate LM/RM_J1 first. Compare matched trials before changing BAM parameters.

## Optional bench diagnostic

This is a read-only Pi command for the deployed runtime directory. Use it only with the robot supported, torque already off, runtime stopped and UART free. Stop the watcher first. It sends 20 pings per selected ID and 1,500 position SYNC READs in each order, with no automatic fallback. I checked the instructions against the fake bus only. It uses the current private parser, so the counts reflect what Snappy can decode. A missing reply might be malformed or late. A passing count does not certify servo status or enable torque.

```sh
cd ~/snappy-runtime && ~/snappy/bin/python - <<'PY'
from collections import Counter
import time
from cli import load, hd, Servos

robot, cal = load()
limbs = set()  # All connected. For LF alone use {"LF"}.
names = [j for j in robot["joints"] if not limbs or j[:2] in limbs]
assert names
bus = hd.Bus.open(cal["port"], timeout=0.002)
try:
    s = Servos(bus, names, cal["joints"])
    ids = list(map(int, s.ids))
    counts = {i: Counter() for i in ids}
    bus.wait = 0.01
    for _ in range(20):
        for sid in ids:
            try:
                flags, data = bus.call(sid, hd.PING)
                key = "flags" if flags else ("unexpected data" if data else "ok")
            except hd.ServoError as exc:
                msg = str(exc)
                key = ("checksum" if "checksum" in msg else
                       "no valid reply" if "no answer" in msg else "other")
            counts[sid][key] += 1
    for sid in ids:
        print(sid, dict(counts[sid]), flush=True)
    order = list(range(len(ids)))
    for label, idx in [("normal", order), ("reverse", order[::-1])]:
        missing = Counter()
        bad = streak = longest = 0
        start = time.monotonic()
        for _ in range(1500):
            got = s._sync_read(idx, hd.POS[0], 2)
            lost = [ids[i] for i in idx if i not in got]
            missing.update(lost)
            bad += bool(lost)
            streak = streak + 1 if lost else 0
            longest = max(longest, streak)
            time.sleep(0.005)
        print(label, "seconds", round(time.monotonic() - start, 1),
              "bad frames", bad, "longest", longest, "misses", dict(missing))
finally:
    bus.port.close()
PY
```

Compare per-ID counts across orders. If the missing tail changes with order, inspect framing and chain timing before blaming those servos. If the same ID corrupts pings alone, follow it between physical ports. Repeat unchanged if time or temperature could explain an order effect. Save the output with each harness configuration.

## Reproduction notes

The reviewed local artifacts are `gym/runs/crab-hang3-walk-stride13-7v4-s0`, `gym/runs/crab-hang3-arms-up-swing-late2-7v4-s0` and `gym/runs/crab-hang3-crab-dance-late2-7v4-s0`. Use each run’s `policy.json`, `policy.onnx`, `report.json`, `config.json` and `log.txt`. Runs and bundles are local generated files. To reproduce the first walking table from the repository root, override both the live 6 V model and the gait tool’s default reverse command.

```sh
.venv/bin/python robots/crab-hd1910-hang/analysis/gait.py \
  gym/runs/crab-hang3-walk-stride13-7v4-s0 \
  --robot gym/bundles/crab-hd1910-hang-20261210/crab-hd1910-hang-7v4.toml \
  --commands 'forward:2,0,0;half:1,0,0;reverse:-1.2,0,0;left:0,1,0;right:0,-1,0;turn-left:0,0,1;turn-right:0,0,-1' \
  --worlds 16 --seconds 10
```

Additional experiments used temporary offline probes. For the matched replay, use [gait.py](../analysis/gait.py) starts, seed 100, set `sim.reach_t` to 0.2 rad/frame and apply the inset after task bounds immediately before `sim.step`. For heading tests use `Env(evaluate=True, auto_reset=False)`, the standard full-forward command before and after reset, and enable corrections at step 75 of 500. For get-ups use `limp_starts(seed=0)` or the settled `kin.placed` pose, `BatchSim(seed=1, variants=False)`, fixed input voltage, 0.6 s pre-roll and 1.5 s after the plan. No changes were made to the training tasks, runtime or planners.
