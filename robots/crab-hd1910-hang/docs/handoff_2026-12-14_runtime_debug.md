# Handoff: Snappy v1 runtime will not hold torque on the real robot (2026-12-14)

You are debugging why Snappy v1 (`robots/crab-hd1910-hang`, 22 Feetech HD-1910 servos, Raspberry Pi 3 A+, BNO085
IMU) could not complete a single test on 14 December. The goal is narrow: **the runtime must hold torque for 10
minutes and complete a get-up on the real robot, without loosening anything that protects the hardware more than
needed.** No get-up, swing, dance or walk ran that day; every attempt ended in an automatic torque-off or a freeze
within 2 to 83 seconds of plain holding at 30 % torque, with the robot lying still in the zero pose.

Read first: the root `CLAUDE.md`, `robots/crab-hd1910-hang/CLAUDE.md`, `runtime/README.md`,
`docs/handoff_2026-12-12.md` (hardware, wiring symptoms of 11 Dec, policies). Rules that matter:
- Shared checkout on `main`: stage only your own paths, never `git add -A`, never push.
- **No motion on the robot without the user's explicit "go".** Torque-on and holds included.
- The user wants hardware tests working first; fuller revisions later. Label estimates as estimates.

## State when this was written
**Later (15 Dec):** the runtime has moved on; see `git log -- robots/crab-hd1910-hang/runtime` and
`docs/test_plan_2026-12-15.md`. What follows is the evidence from 14 Dec.
- **Pi:** shut down cleanly at about 20:26, torque off confirmed on all 22 servos. On the hotspot as
  `snappy.local`.
- **Repository runtime:** `741973f` on top of `27efb57`, `24b9a29` (local `main`, 3 commits ahead of origin, not
  pushed). **`27efb57` and `741973f` have never run on the robot.**
- **Pi's disk:** `24b9a29` plus hand patches marked `TEMPORARY` in `~/snappy-runtime/{server,controller,hardware}.py`
  (originals in `~/server.py.committed`, `~/controller.py.committed`, `~/hardware.py.committed`). `deploy.sh`
  overwrites them. One of those patches is **not** in `741973f`: a late control frame no longer freezes the move
  (see cause 6). It was applied seconds before shutdown and never ran.
- **Policies on the Pi** match `gym/runs` by checksum: `crab-hang3-arms-up-swing-late2-7v4-s0`,
  `crab-hang3-crab-dance-late2-7v4-s0`, `crab-hang3-walk-stride13-7v4-s0`.
- **Hardware change since 11 Dec:** a 1 kΩ resistor in series from the adapter's RX to the bonnet (the user's;
  it removed the gross interference of 11 Dec). The IMU is soldered to the bonnet; the user rules out a loose IMU
  connection.
- **Battery:** servos read 7.0–7.2 V at rest all session (2S pack, 6.6 V is the runtime's cut-off). Not charged.

## What is verified, and how
Baseline, torque off, server stopped: `cli.py bus-test` 22 of 22, no packet errors, group read 3.8 ms median;
`bus_watch.py` 248 of 248 ten-read batches clean (2,480 full reads). Pi: `serial0 -> ttyAMA0` (PL011,
`disable-bt`), 4 cores, `throttled=0x0`, 46 °C, governor `ondemand`, I2C at 400 kHz, load about 1.1.

The runtime that ran the crouch get-up and the swing on the robot on 10–11 December had none of the checks below
(they arrived in `9212ccd`, exercised on simulated devices only). Each stop, in the order met:

| # | Stop message | Verified cause | Evidence | Status |
|---|---|---|---|---|
| 1 | `torque on refused: outside stored limits ... RF_J0` | RF_J0 lay 2° outside its stored limit in the zero pose (limit about 0, reading −0.035 rad). Working as designed. | `/state`; armed after the user nudged the arm to +0.10 rad | Not a bug. The zero pose puts both arm yaws at the edge of their limits. |
| 2 | `stale health data: RF_J0_joint`, 3–4 s after every torque-on | With torque on, a frame takes 16.7 ms median (17.8 p95). `_read_effort` skipped whenever the frame was past `effort_by_s` = 16 ms, so health reads stopped and `health_max_s` = 1.0 tripped. | `run_20261214_200641_118360942.npz`: each servo read 12 times between 1.2 and 2.9 s, then never; `effort_skipped` 82 of 195 powered frames | Fixed in `24b9a29` (a limb older than 0.4 s is read anyway). Confirmed on the robot: no stale-health stop in later holds. |
| 3 | `torque on refused: stale IMU` | The IMU reader thread exited for good on one library exception (`KeyError: 0`); `imu_hz` 0, ages past 20 s. | `/state` four times, 1 s apart | Fixed in `24b9a29` (bad read skipped). Confirmed: later bad reads were counted and survived. |
| 4 | `loop error: SerialTimeoutException: Write timeout`, after 45 s of hold; also 2–3 times at every server start | `bus.port.write_timeout = 0.005` (new in `9212ccd`). pyserial 3.5's posix `write()` checks the timeout after `os.write()` has taken the bytes, so a thread kept off the CPU or the GIL for 5 ms raises although the packet went out. 5 ms is CPython's default GIL switch interval. | `git log -S write_timeout`; the hardware session read the Pi's `serialposix.py`; misses were 0 on every ID during that hold | Cause from code reading, **not proven by an experiment**. With the limit removed on the Pi it did not recur in about 4 minutes of holds. `27efb57`/`741973f`: no limit, `sys.setswitchinterval(0.0005)`. Untested on hardware. |
| 5 | `persistent feedback loss: stale or invalid IMU` | The BNO085 driver returns bursts of failed reads: `OSError: [Errno 5] Input/output error` and `RuntimeError: ('Unprocessable Batch bytes', 1)`, 20 or more in a row. `24b9a29`'s reader then reopened the driver (soft reset), leaving no IMU data for more than 0.68 s. | At 100 Hz reports / 2 ms poll: twice within 16–20 s of hold (`run_20261214_201432_407849858.npz`: ages climb 0.06 → 0.24 s). At 50 Hz / 5 ms poll: 1 bad read in 70 s, then a burst of 20 at 83 s | **Open.** Rate matters (verified); root cause of the bursts unknown. `741973f` reopens only after 1 s without a report, and `imu_max_s` is 0.5: untested. On 10 Dec the IMU ran at the library's default rate (a new value every 40–60 ms). |
| 6 | `invalid servo feedback: 22 of 22 joints. Stop and re-arm` and `... RF_J2, RF_J3, RF_J4` | Any single missed position read froze the move. Two kinds of miss: (a) whole-bus, every ID missing one read, about 3 a minute with torque on, each with a `bus_errors['deadline']` count; (b) RF_J2/J3/J4 together once, and earlier single extra misses on IDs 22, 41, 42, 43. | `/state` `misses_by_id` over several holds; with up to 3 misses ridden through, a 70 s hold rode two whole-bus dropouts with no fault | Ride-through is in `741973f` (`ride_misses = 3`). **Why the reads are missed is open**: (a) may be the 7 ms group-read deadline used when active (12 ms when off) plus thread scheduling, since the bus was clean with the server stopped; (b) does **not** point at the right arm: RF_J2/J3/J4 (IDs 42-44) are the last three in the group read's order, and the later partial dropout (52, 60-62, 40-44) is its last nine, so both fit a read cut short (corrected 15 Dec; the hardware session reproduced in simulation that replies read after the deadline were thrown away). Not yet confirmed on the robot. |
| 7 | `control deadline missed. Stop and re-arm`, 1 s after `verified 22 servos on` | `_check_timing` freezes on a tick gap over 40 ms or 10 late frames in a row. | `run_20261214_202449_954591893.npz`: largest tick gap 168 ms; overruns about 0.5 a second in every powered hold | **Open, and still in `741973f`** (`controller.py` near line 663). Where the 168 ms gap came from is unknown (arming thread, log flush, page load?). |

## Measured timing, powered hold (before `27efb57`)
- `frame_ms` 16.1–19.3 of the 20 ms frame (6.5–7.7 with torque off); overruns about 0.5 a second.
- The writes are spread to `write_by_s` = 14 ms with a 2 ms gap between limbs: the user chose that gap, so changing
  it is their decision.

## Not verified: do not treat as fact
- That the GIL explains the write timeouts and the long frames (cause 4). Test: measure `frame_ms`, overruns and
  `bus_errors` with `741973f` before and after `setswitchinterval`.
- That the whole-bus misses are software-side. Test: `bus_watch.py`-style reads at the 7 ms deadline with the IMU
  thread running, torque off, server stopped; then the same with torque on.
- That a USB cable from the adapter to the Pi would help. The user is considering one. The Pi 3 A+ needs USB-C to
  **USB-A** (its only data port); the adapter's jumper moves to USB and `calibration.json`'s `port` changes. It can
  only affect the Pi-side link; try the runtime's read fix first (cause 6).
- The battery under load: nothing ran at 100 % torque, so the sag below 6.6 V during a get-up is a risk, not a
  measurement.
- The flat get-up itself (`analysis/zero_planner.py`): simulation only (24 of 24, peak 0.99 of stall at 7.4 V).

## Suggested order
1. With the user's go: deploy `741973f`, torque off, and repeat the baseline (`bus-test`, `bus_watch`, `cli.py imu`
   for a few minutes counting bad reads).
2. Hold at 30 % for 10 minutes, robot lying in the zero pose. Record per minute: `frame_ms` (median, max),
   overruns, `effort_skipped`, `bus_errors` by kind, `misses_by_id`, `ridden_misses`, `imu_bad_reads`,
   `imu_last_error`, the largest tick gap. Every stop is a finding: note its message and the log file.
3. Find the 168 ms tick gap (cause 7) and the source of the whole-bus misses (cause 6a) before touching limits.
4. IMU bursts (cause 5): try the report rate, the I2C speed (400 kHz now), and reading from the driver without the
   library's batch parser failing on one packet. Decide what a policy may do on an old gyro value: 0.5 s is fine
   for holds and the open-loop get-ups, too long for a walking policy.
5. Only then ask the user for a get-up, hand under the body, on a charged pack.

## People and files
- The runtime (`runtime/`) belongs to the session "Main crab (snappy) build"; the planners, `gym/robogym/tasks.py`
  and the gym tasks to the training session. Propose changes to the other's files rather than editing them.
- Logs on the Pi: `~/snappy-runtime/logs/run_20261214_*.npz` (columns include `frame_ms`, `age_gyro_s`,
  `age_gravity_s`, `retries`, `invalid_positions`, per-servo load, current, voltage, temperature); server logs
  `~/snappy-server.log*`.
