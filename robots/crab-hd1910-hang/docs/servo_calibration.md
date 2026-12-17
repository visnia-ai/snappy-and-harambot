# Servo calibration: BAM on the bench, then the legs' J0, J1, J2 (2026-10-28; revised 2026-11-19)

Three parts, in this order. Everything runs from the bench supply and a laptop: no Pi.

- **A.** The bench: the supply, the leads, the hub, the adapter and the Mac.
- **B.** BAM: one servo on the printed pendulum gives the simulator a measured model of the HD-1910; two more servos
  and a second voltage check it.
- **C.** The legs: each one built on the bench and hung on the bottom plate, then its servos zeroed, checked and
  limited.
- **D.** The arms, the same way. The roll's nearly whole turn needs a zero reading of its own.

**Revised 2026-11-19:**
- The hub is built, so the one-servo offcut is gone.
- The adapter is wired as BOM 4 has it since 2026-10-29/30: no solder on it. The hub's + and − go into its screw
  terminal, and its D goes on a servo socket's D pin by half a Dupont jumper.
- BAM gets a check row at 8.3 V and a short check on two more servos (B6).
- The bench spare has been through A and B. Its fits run (B5), and B4-B6 are written as they were done.
- C is rewritten for building the first leg (LM):
  - in the order of its assembly animation, remade from the current CAD;
  - with the horns' holes checked first;
  - with the zero set while each servo holds its joint in the pose (`hd zero --pose`).

**The supply or the battery?** The supply, for two steps above all:
- **The hub's first power-up (A4).** On the supply, at 0.20 A, a short just lights the C.C lamp. On the pack, it gets
  whatever the pack gives before its protection board trips. That current isn't published, and the pack's listed
  maximum is 20 A: enough to burn a wire or a perfboard track.
- **BAM (B).** The recorder takes one `--vin` per run, and the fitted torque scales with it. The pack falls from
  8.4 V full to about 7.4 V over a charge and sags under load, so its voltage would be off by up to about 13 %, and
  the model with it.
- **Elsewhere** (IDs in A7, the legs in C): these draw a fraction of an amp. Once the hub has passed A4's checks the
  pack will do, through the hub's XT30 like the bench lead. The supply's current limit still catches a joint that
  stalls or turns the wrong way in C5.

**The figures** are in `out/servo_calibration/`, made by `analysis/calibration_figures.py`:

```bash
.venv/bin/python robots/crab-hd1910-hang/analysis/calibration_figures.py
```

Run it after a build and `tools.export_parts`; the robot views come from the CAD at zero.

**Sources** (read 2026-10-28):
- BAM's documentation (bam.readthedocs.io, Identification).
- Feetech's fork of BAM, which has the HD-1910 (gitee.com/ftservo/ftservo-bam).
- Feetech's HD-1910-C001 datasheet A/0 (`vendor/feetech/hd1910/`).
- Feetech's memory table, and the Microduck clone's findings on firmware 3.46, both via
  github.com/fanhao375/microduck-replica.
- Waveshare's photos and schematic of the Bus Servo Adapter (A).
- The supply's Amazon listing and its maker's manual.
- The pendulum bench, `parts/benches/bam-pendulum-hd1910/README.md`.
- This robot's model.

**What has run so far** (2026-11-19): the bench spare, through A and B. No leg has been built yet. See the end.

## What you need

| Item | From | Note |
|---|---|---|
| HD-1910-C001 servos, each with its 150 mm cable | BOM 1, 2 | 1 for the bench (a spare: the heavy loads warm it), 3 per leg |
| Waveshare Bus Servo Adapter (A) and its USB-C cable | BOM 3 | its jumper on B on the bench (A5) |
| The hub's three adapter leads | BOM 4 | from the hub's D, + and − (holes N6, N11 and M14 in the layout of 29 Oct). + and − end bare, for the adapter's screw terminal; D ends in half a female-to-female Dupont jumper, for a servo socket's D pin. No solder on the adapter |
| The hub, built | BOM 5, 6 | the layout of 29 Oct: `docs/hub_layout.perfboard.json`, Robot Studio's hub view |
| XT30 pigtails, male and female | BOM 6 | the male one on the hub, the female one makes the bench lead |
| Bench supply RUZIZAO SPS3010, 30 V 10 A | [amazon.fr B0B1TLVXPF](https://www.amazon.fr/dp/B0B1TLVXPF), €49.96, 2026-10-28 | figure 1 |
| Multimeter: BEVA W-002 | [amazon.fr B07H824437](https://www.amazon.fr/dp/B07H824437) | the beep and DC volts (A0) |
| Laptop | | data only: it cannot power a servo |
| Soldering iron, solder, heat-shrink, a little 18 AWG and 26 AWG wire | | |
| The pendulum bench | `parts/benches/bam-pendulum-hd1910/README.md` | printed bracket and arms, M10 x 70 bolt, nut, 20 washers, 8 x M2 x 5, a clamp, a 0.01 g scale |
| For the legs | | a box under the bottom plate (C4), a ruler or calipers, a straight edge of 30 cm or more, a square, a spirit level or a phone's; screwdrivers for the TP's Torx T6, the DIN 84's slot (about 2 mm blade) and the horns' M2.5 centre screws; an M2 hand tap if the horns' holes are plain (C1) |

**What comes with the supply.** The maker's manual lists five things in the box:
- the supply;
- a mains cord;
- "one output cable", of an unstated type (with these supplies it is usually a red and a black lead, banana plug to
  crocodile clip);
- the manual;
- a warranty card.

The listing itself doesn't say. You don't need that lead: the bench lead (A2) goes straight into the posts.

**Why the Mac can't power a servo.** On the adapter, the DC jack, the screw terminal and pin 2 of both servo ports are
one power net. The USB port feeds only the adapter's own serial chip (Waveshare's schematic). So the servos get
power from the supply, through the hub. The adapter's power net gets it the same way, through the hub's + and − leads
on its screw terminal.

## A. The bench

### A0. The multimeter: two settings

![The multimeter](../out/servo_calibration/16_multimeter.png)

The meter is the BEVA W-002, a manual-range meter: you choose the range on the dial. Its leads go in the same two
sockets for every test here: **black into COM, red into VΩmA**. Never use the 10ADC socket for these tests.

**The beep (continuity)** tells you whether two points are joined by metal: a wire, a pin, a solder joint.
- **Power off.** No supply, no USB: never beep a live circuit.
- **The dial:** turn it to **•)))**, at the bottom between 10A and 200 Ω.
- **Try it first:** touch the two tips together. It beeps and shows a small number; held apart, it shows 0L. If it
  doesn't beep, press the red **H** (SELECT) button once: that position is shared with the diode test.
- **Using it:** each tip on one of the two points. A beep means they are connected; 0L means they aren't.

**Volts** checks that the supply reaches the right pin the right way round.
- **Supply on.**
- **The dial:** turn it to **20** in the DC-volt range: the orange numbers on the right, under the V with a solid
  and a dashed line. The V~ range on the left is AC and gives a wrong reading here.
- **The tips:** red on the point that should be +, black on −.
- **Reading it:** +7.40 is right; −7.40 means + and − are swapped; 0 means nothing is connected there.

### A1. The supply

![The supply's front panel](../out/servo_calibration/01_supply_panel.png)

What you need from the panel:
- **The knobs:** voltage on the right, current limit on the left, each with a COARSE and a FINE knob.
- **The C.V and C.C lamps:**
  - C.V lit: normal, it holds the voltage you set.
  - C.C lit: it is at the current limit and the voltage is dropping.
- **The posts:** red + and black −. Leave the green GND post (earth) and the USB port alone.
- **No output button:** the posts are live whenever the supply is on. The power switch is on the back.

![Setting the voltage and the current limit](../out/servo_calibration/02_supply_setup.png)

The current limit comes first. This is the maker's method; the display shows the limit only while the posts are
shorted.

1. Nothing on the posts. Switch on (the switch is on the back).
2. Turn the V knobs down below 3 V (the maker's rule, so the short doesn't spark), and both A knobs fully
   anticlockwise.
3. Connect + to − with one lead. Turn the A knobs up until the display reads the limit for the stage you are at
   (the table below); the C.C lamp lights.
4. Remove the short. Turn the V knobs, COARSE then FINE, up to **7.40 V**: the 2S pack's nominal voltage, and the
   voltage of Feetech's own BAM fit. (8.30 V for BAM's check row only, B3.)
5. Switch off, connect the bench lead (A2), switch on.

**The limit for each stage, in the guide's order.** The table lists one limit per stage; you set only the one you
are at. Each is set a little above what that stage should draw, so the C.C lamp warns you when something stalls or
is shorted.

| Stage | What's on the hub | Limit | Why this limit |
|---|---|---|---|
| A4: the hub's first power-up | no servo | **0.20 A** | nothing should draw current: a short lights C.C at 0.2 A before anything heats |
| A7 and B2: the bench servo set up (scan, read, a test move, D 0) and zeroed on the pendulum | one servo, no load | **1.00 A** | an unloaded servo draws about 0.21 A and stalls at 2.0 A (datasheet, 7.4 V), so C.C here means it jams or something is shorted. 3.00 A works too; you only lose that warning |
| B3: the BAM runs | the bench servo with the pendulum's loads | **3.00 A** | the heavy rows come near the stall current: the limit must never cut in during a run |
| C: the legs, each servo already given its ID one at a time (A7) | a leg's three servos | **1.50 A** | the three draw well under 1 A at rest; one stalling (2.0 A) lights C.C |

To change the limit, unplug the bench lead and repeat steps 2-4. The voltage alone can be changed with nothing on the
posts (step 4).

### A2. The bench lead

![The bench lead](../out/servo_calibration/03_bench_lead.png)

1. Take the XT30 kit's **female** pigtail and strip 8 mm off each wire's free end.
2. Unscrew the red post's cap a few turns. Push the red wire's bare end through the hole in the post, then screw the
   cap down hard.
3. Do the same with the black wire on the black post.
4. Tug each wire: it must not move.

The XT30 end then plugs into the hub's **male** XT30. Keep the bench lead: it stands in for the battery from now on.

### A3. Which pin is which

![Pins](../out/servo_calibration/04_header_pins.png)

Every 3-pin 2.0 mm socket follows one rule: the hub's ports and both sockets on each servo.

- **The rule:** look into the opening with its key slot toward the board. Pin 1 (data) is on the left, pin 2 (+) in
  the middle, pin 3 (−) on the right (Feetech's datasheet, page 3/7).
  - **+ is always the middle pin.**
  - This is also how XGO-Duck's board labels the same header (S V G).
- **Soldering:** you solder on the underside, and turning the board over swaps left and right.
  - Go by picture **c**: board turned over, the opening pointing away from you. Pin 1 is then on the left.
- **The cable:** the servo cable is wired straight through and only plugs in one way. Once the ports are right,
  every cable is.

### A4. The hub

The hub is the one built from the layout of 29 Oct: `docs/hub_layout.perfboard.json`, which opens in the perfboard
planner and shows as Robot Studio's hub view. (`docs/hub_build.md`, of 28 Oct, describes an earlier layout.) Whatever
the route of its tracks, every port joins the same three nets:

| Net | What joins it |
|---|---|
| **data** | every port's **pin 1**; the adapter's D lead (N6) |
| **+** | every port's **pin 2**; the XT30 male pigtail's red; the adapter's + lead (N11); the 1000 µF capacitor's long leg |
| **−** | every port's **pin 3**; the XT30 male pigtail's black; the adapter's − lead (M14); the capacitor's striped side |

- **The capacitor:** fitted backwards, it can burst.
- **In the robot:** the UBEC's two wires also go to + and −. They aren't needed on the bench.

**Check it before any servo goes on, and before the adapter is connected**

1. Look at it against the layout:
   - every pin 2 on the + net;
   - no solder bridge between neighbouring tails (they are 2 mm apart).
2. Supply off, meter on the beep (A0):
   1. On every port, probe the pin inside the header's opening:
      - pin 1 beeps to the D lead's end;
      - pin 2 beeps to the XT30's + pin;
      - pin 3 beeps to its − pin.
   2. A port's neighbouring pins (1-2 and 2-3): no beep.
   3. The XT30's + and − pins: **expect a short chirp that stops, then 0L.** The 1000 µF capacitor charges from the
      meter, which beeps for a moment. A beep that doesn't stop means + and − touch somewhere: find it before powering
      up.
3. Set the supply's limit to **0.20 A** at 7.40 V (A1). With the supply off, plug the bench lead into the hub's XT30,
   then switch on.
   - **Right:** a brief current spike as the capacitor charges, then about 0.00 A.
   - **A short:** the C.C lamp stays lit and the voltage drops. Switch off at once and go back to step 2.
4. Meter on DC volts:
   1. Red probe on a port's pin 2, black probe on its pin 3: it should read **+7.4 V** (figure 4e). Repeat on all six
      ports. −7.4 V or 0 V means a fault: switch off and find it first.
   2. Pin 1 against pin 3: never 7.4 V.
5. Switch off. Set the limit to **1.00 A** for the servos (A1).

**The bench**

![The bench with the hub](../out/servo_calibration/07_bench_with_hub.png)

1. The hub's three leads on the adapter, the jumper on **B** (A5). The adapter's USB is still unplugged.
2. The bench lead's XT30 into the hub's XT30.
3. Switch the supply on. Then, meter on DC volts, red probe on the adapter's **other** servo port's V pin, black on
   its G: **+7.4 V**. That shows the screw terminal is wired the right way round. Switch off.
4. A servo's cable into any hub port, the other end into either of the servo's two sockets.
5. The adapter's USB-C to the Mac.
6. Switch the supply on.

### A5. The adapter's jumper

![The adapter's jumper](../out/servo_calibration/05_adapter_jumper.png)

"The jumper" means the **two yellow caps** that come fitted on the adapter: small plastic sleeves with a metal clip
inside, each joining two pins. There are no cables to buy or attach; "jumper on B" only says where the caps sit.

The jumper chooses who talks to the servos (Waveshare's schematic, header H4). The caps sit on a block of 2 x 3
pins, and the middle row (the servo bus) is always covered. It switches only the data line. Power reaches the
servos the same way in either position.
- **On B (the bench):** the caps join the bus to the USB chip, so the Mac talks to the servos.
- **On A (the robot):** they join it to the UART header, so the Pi talks to them through its serial pins.

To move it:
1. Pull each cap straight off, with fingernails or tweezers.
2. Push it back on two pins lower (B) or higher (A). Both caps always sit in the same rows.

**One servo port is enough.** The adapter's two servo ports are one bus wired in parallel: D to D, V to V, G to G
(its schematic, ports H3 and H5). Waveshare fits two so that two chains can plug in. Here the hub does the branching,
so the hub's D lead goes on one port's D pin and the other port stays empty.

Both ports' V pins, the DC jack and the screw terminal are live at 7.4 V whenever the supply is on. Keep metal away
from them, or put tape over the empty port.

**Connecting the hub's leads (BOM 4): no solder on the adapter** (figure 16, panel 2)

The hub's + and − go into the adapter's screw terminal, so the terminal's polarity matters. Fed backwards, the
adapter's ground, which is also the Mac's through the USB cable, would sit on the hub's +. Find which screw is which
with the meter, not by eye.

1. **Power off:** the hub's XT30 unplugged, no USB. Turn the meter to the beep (A0).
2. **Find DC+.**
   1. Put the **red** tip down into one servo port, on the metal pin under the printed "V".
   2. Touch the **black** tip to each of the screw terminal's two screws in turn.
   3. The one that beeps is DC+: the terminal, the DC jack and the ports' V pins are one power net (Waveshare's
      schematic). Mark it with a dot of marker on the board.
3. **Find DC−:** the red tip on the pin under "G". The other screw beeps.
4. **The + and − leads:** loosen both screws, put the hub's + lead under DC+ and its − lead under DC−, each stripped
   end folded double so the clamp has more to grip. Tighten, then tug each lead: it must not move.
5. **The D lead:** push the hub's D lead (its half Dupont jumper) onto the pin under the printed "D" of one servo port.
6. **Check, power still off:**
   - the adapter's other port, its V pin against the hub's XT30 + pin: beep;
   - its G pin against the XT30 − pin: beep;
   - the D pin against any hub port's pin 1: beep;
   - V against G: a short chirp, then 0L (the hub's capacitor).

Then the volt check with the supply on and the USB still unplugged (A4, "The bench", step 3).

Its ports themselves (2.5 mm) never take an HD-1910 plug.

**The voltage print.** "DC 9~12.6V" printed on the adapter is Waveshare's voltage for its own 12 V servos. Its power
net here runs at the hub's 7.4 V. Its own 5.3 V regulator feeds its circuits in the robot; on the bench, its USB chip
also runs from the Mac's USB (its schematic).

### A6. Software on the Mac

Done on 2026-11-19: the fork is in `~/Documents/ftservo-bam` (commit bab3967), installed with step 2's fallback,
and `hd selftest` passes. A fresh Mac needs the steps below.

1. Clone Feetech's BAM fork **outside this repository**. It drives the HD-1910 and ships Feetech's own fit to compare
   against.

   ```bash
   git clone https://gitee.com/ftservo/ftservo-bam.git ~/Documents/ftservo-bam
   ```

2. Install it with Python 3.12 and `uv`, as BAM's documentation does:

   ```bash
   cd ~/Documents/ftservo-bam && uv sync --extra identification
   ```

   Its `pyproject.toml` pins `pyqt5-qt5==5.15.2` for Windows, which has no wheel for Apple Silicon, so on this Mac
   that install fails (2026-11-19). Install only what recording and fitting need instead:

   ```bash
   cd ~/Documents/ftservo-bam && uv venv --python 3.12 && uv pip install -e . ftservo-python-sdk optuna cmaes wandb matplotlib pyserial
   ```

   Every command and flag in B3-B6 is in this install (their `--help`, 2026-11-19), and the dry run in B3 prints its
   20 recordings.

3. Find the adapter's port: run `hd ports` (step 4) or `ls /dev/cu.*` before and after plugging its USB into the
   Mac. The new name is the adapter (its USB chip is a CH343P). If nothing new appears, see Waveshare's page for the
   board's driver. `hd` finds the one USB serial port by itself; BAM's recorder needs it as `--port $HD1910_PORT`.

   ```bash
   export HD1910_PORT=/dev/cu.usbmodem1234   # the new name you saw
   ```

4. Set up the bench tool, `tools/hd1910.py` (the repository's, shared with the other HD-1910 robots since 2026-11-19). It does what Feetech's Windows-only software would: scan, ID,
   setup, zero, limits, watch. It runs in BAM's Python:

   ```bash
   alias hd="$HOME/Documents/ftservo-bam/.venv/bin/python $HOME/Documents/robotics/tools/hd1910.py"
   ```

   ```bash
   hd selftest
   ```

   Every `hd` command below assumes this alias. (A shell function does the same, where an alias can't be typed:
   `hd() { ~/Documents/ftservo-bam/.venv/bin/python ~/Documents/robotics/tools/hd1910.py "$@"; }`.)

### A7. Every new servo, one at a time

Every HD-1910 ships as ID 1, so only one new servo goes on the bus at a time.

![Servo IDs](../out/servo_calibration/10_servo_ids.png)

1. Plug in only this servo:

   ```bash
   hd scan
   ```

   It should find `ID 1`.
   - The first time, start with the bench spare: this is the first real servo `tools/hd1910.py` talks to (its
     self-test runs against a simulated one).
   - Nothing found: check the jumper on B, the D lead on the D pin, and `HD1910_PORT`.
2. Read its settings:

   ```bash
   hd info 1
   ```

   Note the firmware (the clone's servos had 3.46). You should see:
   - mode 4 (position PD, the factory default);
   - EEPROM P 32 and D 40;
   - about 7.4 V.

   If the mode isn't 4, stop: the gym's servo model is that mode.
3. Run test:

   ```bash
   hd goto 1 --deg 45
   ```

   Then `--deg -45`, then `--deg 0`. It should move smoothly and quietly, about 0.2 A or less on the supply.
   `goto` caps torque at 30 % until power-off.
4. Give it its ID (the figure above shows the plan):

   ```bash
   hd set-id 1 21
   ```

5. Set D to 0:

   ```bash
   hd setup 21
   ```

   This puts D = 0 in EEPROM, so it holds after every power-up, and in use now; P stays 32. The reason: the gym's
   HD-1910 model (Feetech's fit, `gym/robogym/bam.py`) is a plain P law with no D. The factory D of 40 damps the real
   servo in a way the simulation never sees. The Microduck clone measured the jitter in its body's sway falling from
   51 % to 4-8 % at D 0.
   **EEPROM writes keep only with the torque off** (the bench servo, firmware 3.46, 2026-11-19). After the test
   move (torque on), `hd setup` read back D 0 but the servo was at D 40 again after a power-off. Written with the
   torque off, D 0 stayed. Since then the tool turns the torque off for every EEPROM write (the ID, D, the limits),
   then holds the servo where it is again.
6. Supply off, then on:

   ```bash
   hd info 21
   ```

   It should show ID 21 and D 0, so the EEPROM writes held.
7. Write the ID on the case (tape and a pen).

**ID plan** (a proposal; change it before the first servo if you like): ID = 10 x limb + joint. ID 1 is never used in
the robot, so a fresh servo never clashes with one already numbered.

| Limb | J0 | J1 | J2 | J3 | J4 |
|---|---|---|---|---|---|
| LF (left arm) | 10 | 11 | 12 | 13 | 14 |
| LM (left middle leg) | 20 | 21 | 22 | | |
| LR (left rear leg) | 30 | 31 | 32 | | |
| RF (right arm) | 40 | 41 | 42 | 43 | 44 |
| RM (right middle leg) | 50 | 51 | 52 | | |
| RR (right rear leg) | 60 | 61 | 62 | | |

The bench servo can stay ID 1 (still give it `hd setup 1`) until it goes into the robot.

## B. BAM: identify the HD-1910 on the pendulum

BAM fits a motor and friction model to recordings of a pendulum that the servo drives. It identifies the servo
type, not one particular servo.

**One servo in full, two more briefly, not all 22:**
- One servo, the bench spare, is recorded in full (B1-B5).
- Two more servos record one row each and are compared with its fit (B6). That shows whether your servos differ more
  than training already allows for.
- The gym varies each servo's gain by +/-10 % and its friction by 0.8 to 1.25 times (`gym/robots/crab-hd1910-hang.toml`).
- Every servo in full would take 25-30 hours (estimate), and the heavy rows warm each one.

### B1. Build and weigh

1. Print and assemble the bench as its README says. Its pictures are `setup.png` and `swing.png` in
   `parts/benches/bam-pendulum-hd1910/out/pictures/`.
   - The bracket prints plate-down, 4 walls, 40 % infill.
   - The arms print flat, at **100 % infill**.
   - The servo goes in the cup with its sockets toward the table and its horn outward, held by 4 screws.
   - The clamp's screw goes on top.
2. Weigh, on the 0.01 g scale:
   - each arm;
   - each load assembled: the bolt, the nut and 4, 12 or 20 washers.
3. BAM's arm mass is the weighed arm times **1.052** (100 mm arm), **1.019** (150) or **1.001** (200).
   - BAM treats the arm as a uniform rod.
   - These arms balance slightly off their middle, and the factor (bench.json's 2 M c / l) corrects for it.

### B2. Zero the bench servo

![The pendulum's zero](../out/servo_calibration/14_bam_zero.png)

BAM's 0 rad is the arm hanging straight down: Feetech's recorder reads 2048 as 0 rad.

1. Set the servo up as in A7 (at least `hd setup 1`).
2. Fit an arm with a load on it (it settles truer against friction).
3. Turn the torque off, tap the arm, let it hang still, then zero it:

   ```bash
   hd torque off 1
   hd zero 1
   ```

4. Check the reading:

   ```bash
   hd watch 1
   ```

   It should read about 2048 hanging, and about 1024 and 3072 when you hold the arm level to either side.
5. Zero again after every arm change.

### B3. Record

![BAM's trajectories](../out/servo_calibration/15_bam_trajectories.png)

1. Supply: 7.4 V, 3.0 A limit. If the C.C lamp lights during a run, that run is void: raise the limit (the servo
   stalls at 2.0 A +/-10 %).
2. **Check the swing first.**
   - `sin_sin` commands up to **+/-100.8 deg**, but the bench's clearance check (`bench.py`) sweeps only +/-90 deg.
     BAM's own setup page also asks for only +/-90.
   - With the 200 mm arm and the heavy load, move the arm slowly by hand to about 100 deg each way (torque off).
     It must touch nothing: the bracket's overhang, the clamp, the table.
3. Dry run. It prints the 20 commands without touching the servo:

   ```bash
   cd ~/Documents/ftservo-bam
   .venv/bin/python -m bam.feetech.all_record --port $HD1910_PORT --id 1 --motor hd1910 --vin 7.4 \
       --mass 0.1003 --arm-mass 0.0160 --length 0.100 --logdir data_raw --dry-run
   ```

4. Run the same command without `--dry-run` once for each row below, with your own weighed numbers.
   - Each run is 5 gains x 4 trajectories = 20 six-second recordings in `data_raw/`.
   - Before each gain's block it waits for the servo to cool under 45 °C.
   - Keep hands and cables clear.
   - About 4-10 minutes per row plus cooling, 1-1.5 h in all (estimate).
5. Feetech's recorder writes only P. D stays whatever the servo has, which is why `hd setup` put 0 in EEPROM: a
   brown-out reloads D from there. Feetech's own fit was probably recorded at the factory D of 40 (the clone's
   reading).

| Row | Arm | Washers | `--length` | `--mass` (load weighed, kg) | `--arm-mass` (weighed x factor, kg) |
|---|---|---|---|---|---|
| 1 | 100 mm | 4 | 0.100 | | |
| 2 | 100 mm | 12 | 0.100 | | |
| 3 | 100 mm | 20 | 0.100 | | |
| 4 | 150 mm | 4 | 0.150 | | |
| 5 | 150 mm | 12 | 0.150 | | |
| 6 | 150 mm | 20 | 0.150 | | |
| 7 | 200 mm | 4 | 0.200 | | |
| 8 | 200 mm | 12 | 0.200 | | |
| 9 | 200 mm | 20 | 0.200 | | |
| 10 | 200 mm | 12 | 0.200 | as row 8 | as row 8 |

Before weighing, the loads are about 100, 197 and 295 g (estimates). The heaviest row takes about 41 % of the
servo's 7.4 V stall torque.

**Row 10 is a check, not part of the fit:**
- Run it straight after row 8, with row 8's arm and load still on, then go on to row 9. That saves an arm change: the
  fit has every arm, so any row checks the voltage. (Until 2026-11-19 this row was row 5's, on the 150 mm arm.)
- Unplug the bench lead, set the supply to **8.30 V** (A1, step 4), and plug it back in.
- Run row 8's command with `--vin 8.3 --logdir data_raw_8v3`.
- Then set the supply back to 7.40 V.
- Why 8.3 V: the servo is rated to 8.4 V, and a full pack gives 8.4 V. A little under it allows for the supply's own
  error (an estimate).
- B6 compares it with the fit: it shows whether the model holds at a full pack's voltage as well as at 7.4 V.

### B4. Check, process, plot

All from `~/Documents/ftservo-bam`:

1. Timing jitter:

   ```bash
   .venv/bin/python -m bam.jitter --logdir data_raw/
   ```

   This shows how evenly the Mac sampled. The next step resamples to 5 ms, so most samples should be well under that.
2. **A row recorded more than once** (a run cut off, the servo re-seated) leaves its older files in `data_raw`, and
   the fit would count that row twice. Keep only the latest of each row, gain and trajectory; the older ones move to
   `data_raw_superseded` (a dry run without `--apply`):

   ```bash
   .venv/bin/python -I ~/Documents/robotics/robots/crab-hd1910-hang/bench/bam_keep_latest.py data_raw data_raw_superseded --apply
   ```

   The bench spare's set (2026-11-19): 211 files, 31 moved (row 4's cut-off start, row 5's cut-off run and its
   first full run), 180 kept, every row one complete run.
3. Resample to a fixed timestep. BAM doesn't make the output folder itself:

   ```bash
   mkdir -p data_processed && .venv/bin/python -m bam.process --raw data_raw --logdir data_processed --dt 0.005
   ```

4. Plot:

   ```bash
   .venv/bin/python -m bam.plot --actuator hd1910 --logdir data_processed
   ```

   The arm should rest at 0 and follow the curves above. In `lift_and_drop` it falls freely after the torque goes off.

Keep `data_raw/` and `data_processed/`: they are the evidence for the model.

### B5. Fit

Fit all six models, holding out the P 16 recordings for validation.

**How long:** measured 2026-11-19, one core per model, with the bench spare's 180 recordings. m1 ran
about 20 trials/s and m6 about 12, so 100,000 trials take about 1.5 h (m1) to 2.5 h (m6). Each fit uses one core, so
all six run side by side. On the Mac, run them as its only heavy job.

**On a remote machine** (the host in your remote profile):
1. Copy `~/Documents/ftservo-bam` there without `.venv` and `data_raw*`, then `uv sync --frozen --extra identification`
   in it.
2. Start the six side by side, each limited to one thread and at low priority, and note their PIDs:

   ```bash
   mkdir -p params/hd1910_bench runs
   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
   for model in m1 m2 m3 m4 m5 m6; do
     setsid nohup nice -n 10 .venv/bin/python -m bam.fit --actuator hd1910 --model $model --logdir data_processed \
         --validation_kp 16 --trials 100000 --output params/hd1910_bench/$model.json > runs/$model.log 2>&1 < /dev/null &
     echo "$model $!" >> runs/pids
   done
   ```

   Without the thread limit, numpy may spread each fit over many cores. `bam.fit` writes its output file when it
   starts, so the folder must exist. Each output file holds the best parameters so far, rewritten as the fit goes.
3. Copy `params/hd1910_bench/` back to `~/Documents/ftservo-bam/params/hd1910_bench/` when they finish.

On the Mac, the same loop without `setsid nohup nice` and `&` runs them one after another.

**Score and compare** (from `~/Documents/ftservo-bam`). BAM's own `bam.fit --eval` scores only a `params.json` in the
current folder, and it reports the held-out error only to wandb. So use the bench folder's script, which gives the mean
position error in degrees on the training recordings, on the held-out P 16 ones and on each check folder:

```bash
.venv/bin/python ~/Documents/robotics/robots/crab-hd1910-hang/bench/bam_eval.py --logdir data_processed \
    --validation_kp 16 --check data_processed_8v3 params/hd1910_bench/m*.json bam/params/feetech_hd1910_7_4V/m*.json
```

- **The baseline:** Feetech's own fits, scored on the bench spare's recordings (2026-11-19), are off by 1.3-1.7° on the
  training set and 1.1-1.7° on the held-out set. Their m5 is best: 1.30° and 1.12°. Ours should beat that.
- **Plot measured against simulated:**
  `bam.plot --actuator hd1910 --logdir data_processed --sim --params params/hd1910_bench/m6.json`. Add Feetech's
  `bam/params/feetech_hd1910_7_4V/m6.json` as a second params file to overlay it.

Use the model with the best held-out error.

The fit then goes into the gym (`gym/robogym/bam.py`'s `PARAMS`, and the manifest's `bam =`). One thing to settle then:
- `gym/robots/crab-hd1910-hang.toml` trains at `vin = 6.0` (`vin_range` 5.7-6.2).
- But the servos run straight off the 2S pack: 8.4 V full, 7.4 V nominal, and about 7.0 V under load near empty (an
  estimate).
- Once B6 shows the fit holds at 8.3 V, `vin` and `vin_range` move to the pack's range. That is a change to the gym,
  made after the fit.

### B6. Check the fit: a second voltage and two more servos

1. **Two more servos.** Use two that already have their ID and D 0 (A7), say two of one leg's.
   - **Before A7:** two new servos work just as well. Each is ID 1 out of the box, and it is alone on the bench lead.
     Run `hd setup 1` on it (D 0), record it with `--id 1`, and give its folder a name you mark on the servo (say
     `data_raw_s2`). A7 gives it its own ID later.

   Then, for each:
   1. Put each in turn on the pendulum.
   2. Zero it (B2), with its own ID in place of 1. The leg's zero in C4 overwrites this later.
   3. Record row 8 only (200 mm, 12 washers, 7.4 V), with `--id` its ID and `--logdir data_raw_<ID>`. The 200 mm
      arm is the one on the bench by then, so it simply moves to each servo.
2. **Process each check folder on its own.** Row 10 and the two servos stay out of `data_processed/`, so the fit
   never sees them:

   ```bash
   mkdir -p data_processed_8v3 && .venv/bin/python -m bam.process --raw data_raw_8v3 --logdir data_processed_8v3 --dt 0.005
   ```

   The same for each `data_raw_<ID>`.
3. **Score each against the chosen fit.** Add a `--check` for each folder to B5's `bam_eval.py` command. Then plot:

   ```bash
   .venv/bin/python -m bam.plot --actuator hd1910 --logdir data_processed_8v3 --sim --params params/hd1910_bench/m6.json
   ```

   Use the model B5 chose, in place of m6.
4. **Reading it:** each should follow the simulated curves about as closely as the bench servo's own held-out P 16
   recordings.
   - **The 8.3 V row clearly off:** the gym can't rely on the fit's voltage scaling. Record the full set at 8.3 V too,
     before moving the gym's `vin`.
   - **One servo clearly off:** that unit is bad (more friction, a slack gear), or the gym's friction range needs
     widening. Try a third servo to tell which.

## C. The legs: build each one, then zero, check and limit its joints

Each leg is built on the bench and hung on the bottom plate, then its three joints are zeroed, their directions
checked and their ranges written into the servos. **The first leg is LM (left middle):**
- **Its parts:** the 10-28 delivery's project B (its coxa, calf blade, rings, thigh plate and rear cover).
- **Still current:** the 11-06 delivery's note found them the same as the build of 2026-11-08, the CAD's last change,
  except for edge finishing on the coxa, at most 0.7 mm. Its TPU toe is in the pending prints (`5_tpu`).
- **IDs:** J0 (yaw) 20, J1 (hip lift) 21, J2 (knee) 22.
- **The body at this stage:** the bottom plate alone, bare.

The other legs follow the same steps with their own IDs (A7's table), ranges (C6) and, for the rear legs, J0's
distance (C4).

### What zero means

![Each joint's + direction](../out/servo_calibration/13_joint_directions.png)

At q = 0 the model's leg sticks straight out sideways, level. The figures here are drawn from the CAD in that pose.

| Joint | q = 0 | + direction |
|---|---|---|
| J0, yaw (axis up) | the leg square to the body: its toe's middle straight out sideways from the yaw axis | counter-clockwise seen from above: left legs' feet swing back, right legs' forward |
| J1, hip lift (axis forward) | thigh level: the hip lift's and the knee's axes at one height | counter-clockwise seen from the front: left thigh up, right thigh down |
| J2, knee (axis forward) | calf in line with the thigh: the toe's middle at the knee axis's height | the same: left calf up, right calf down |

Measured in the build of 2026-11-08 (the left middle leg; the others the same along their own axes):
- the hip lift's and the knee's axes are 50.0 mm apart, both 14.5 mm below the bottom plate's underside;
- the toe's tip is 97.1 mm past the knee's axis, its middle at the knee's height and on the yaw axis's line (its sides
  3.7 mm either side). Without the TPU toe, the calf's barbed stub ends 89.0 mm past the knee, centred the same way.

Each joint's zero is set in software after assembly, as the design intends (README, 2026-10-22). So no spline tooth
has to be picked when fitting a horn: put it on wherever its holes meet the part's.
- The 0x0B instruction makes the zero pose read 2048.
- Every leg joint's range then stays inside one encoder turn: at most +/-156 deg, which is 272..3824 of 0..4095.
- **A horn taken off its spline, or a yoke taken off its horn, loses its joint's zero.** Zero that joint again (C4).

### C1. Before: the leg's servos, horns and cables

1. **IDs.** Give each of the leg's three servos its ID (A7), one at a time: J0 → 20, J1 → 21, J2 → 22.
   - Write the leg, the joint and the ID on each case's tape ("LM J1 21"): the thigh's two servos look the same.
2. **B6, if you like, now.** B6's two extra servos can be two of these, say 21 and 22, before they go into the leg.
   - Move the bench servo's horn, with the arm on it, to each one: take its centre screw out and pull it off the
     spline. The leg servos' own horns stay unused.
   - Their zero on the pendulum is overwritten in C4.
3. **The horns' holes.** Feetech's drawing calls them "8-M2.0", and the design screws DIN 84 M2 machine screws into
   them. But the bench spare's horn (plastic, 2026-11-19) has plain holes, about 1.6 mm by eye, and an M2 screw won't
   start in them. So check one of this leg's horns and one rear disc:
   - **A DIN 84 M2 x 6 turns in by hand and holds:** they're tapped. Go on.
   - **It won't start:** tap them M2 first. 1.6 mm is an M2 tap's drill size, so the holes are ready for it.
     - Tap all 8 of each horn's holes, so whichever 4 meet the yoke's holes are threaded, and the rear discs' holes
       (J1's and J2's; J0's rear disc takes no screw).
     - Tap straight and by hand, back half a turn every turn, and blow the chips out.
   - **Why tap rather than change the screws:** tapping keeps the design as drawn. Thread-forming screws would be a
     design change:
     - the rear discs and the yaw horns take 10 mm screws, and the TP pack is 6 mm;
     - the rear discs' screw seats are sunk 1.8 mm and sized for the DIN 84's head, narrower than the TP's 4.5 mm one;
     - the 8 small self-tapping screws in each servo's box aren't drawn anywhere (their size is unpublished).
   - Tell me what you find, so the BOM and this guide can say it for certain.
4. **The J1 → J2 chain cable: a stock 150 mm cable, as it comes** (the first leg, LM, 2026-11-20).
   - **No short cable needed:** the thigh's rear cover hides its spare length, and nothing pulled or pinched over the
     full range (C8). So every leg cable is a stock one.
   - **The CAD differs:** it draws a 49 mm cable there, with only 0.6 mm to the cover and a pocket of 4.4 x 16 mm.
     The real part has more room than that, so the CAD's cable model is to be redrawn to match.
5. **The TPU toe:** print the LM toe now (10-28's `B_LM_3_tpu_foot`, 12 min) if you can. Without it, C4 measures to
   the calf's barbed stub instead.

### C2. Build the leg

**The animation:** `out/assembly/leg_LM.html` (open it in a browser: it turns, and it steps). Remade 2026-11-19 from
the build of 2026-11-08:
- every one of its 31 steps passes: each part's path in is clear, and a screwdriver reaches every screw on the bench;
- the steps below carry its numbers;
- `.venv/bin/python robots/crab-hd1910-hang/analysis/leg_assembly.py LM` remakes it after a CAD change (about 6 min).

**Screws for one leg:** TP 2 x 6 x 10, DIN 84 M2 x 6 x 8, DIN 84 M2 x 10 x 8, and the three M2.5 x 6 centre screws
that come with the servos.

**The thigh, on the bench** (J1 and J2 between two plates; both horns face forward, +x, for a left leg; the sockets
face back):

1. Lay out the hip lift (21) and the knee (22) side by side. The hip lift goes at the hip's end and the knee at the
   foot's end. Their rear discs stay on, as they ship.
2. Plug one end of the J1 → J2 cable (a stock one, C1 item 4) into the hip lift's top socket.
3. Plug its other end into the knee's top socket.
4. Plug one stock cable into the hip lift's bottom socket. This is the chain from J0. The knee's bottom socket stays
   empty.
   - **Push each plug home until its latch clicks.** Once the thigh sits in its yokes, none of these three plugs can
     be pulled out (the animation's service check): fixing a loose one means taking the leg apart.
5. The rear plate (`thigh_rear`) over the socket side. Its lips run over the plugs, and it hides the J1 → J2 cable's
   spare length.
6. 4 x TP 2 x 6 through the rear plate into the servos' cases.
7. The front plate (`thigh_plates`) on the horn side.
8. 4 x TP 2 x 6 through it into the cases, their heads in its slots.

**The knee:**

9. The knee's horn on its spline. Any tooth will do; turn it so its holes meet the calf arm's.
10. The 6 mm ring (`J2_ring_disc`) on the knee's rear disc.
11. Take the calf blade. Its yoke end goes over the knee next.
12. Slide the calf's yoke over the knee servo from the foot's end, its front arm onto the horn, its rear arm onto the
    ring.
13. 4 x DIN 84 M2 x 6 through the front arm into the horn, and 2 x DIN 84 M2 x 10 through the rear arm and the ring
    into the rear disc.
14. **The knee's centre screw** (M2.5 x 6, from the servo's box), last, through the calf arm's centre hole (the
    teardrop). Not before: its head stands 0.8 mm proud of the horn and would catch the arm as it slides on.
15. Press the TPU toe over the calf's barbed stub.

**The hip, on the bench** (the yaw servo hangs in the coxa, its horn up):

16. The coxa (`coxa_bracket`).
17. Press the 6703 bearing's outer ring into the coxa's seat.
18. Put the yaw servo (20) into the coxa, its horn up and its rear disc on, as it ships.
19. 2 x TP 2 x 6 through the coxa into the case, their heads sunk 5.2 mm. **Do these now:** with the hip on the plate
    they can't be reached.
20. Plug the body's cable (the second stock cable) into the yaw servo's rear socket.
21. Plug the thigh's chain cable (step 4) into its front socket. The thigh hangs on that cable until step 26. That
    cable is 150 mm, and the CAD's run needs 146 mm of it: route it as the animation shows.
22. Put the yaw horn down through the bearing onto its spline. Any tooth will do.
23. The yaw horn's centre screw (M2.5 x 6) down into it.

**The hip lift:**

24. The hip lift's horn on its spline. Any tooth will do; turn it so its holes meet the coxa arm's.
25. The 6 mm ring (`J1_ring_disc`) on its rear disc.
26. Slide the thigh, with the calf, into the coxa's yoke from outboard, onto the horn and the ring.
27. 4 x DIN 84 M2 x 6 through the coxa's arm into the horn, and 2 x DIN 84 M2 x 10 through its rear arm and the ring
    into the rear disc.
28. **The hip lift's centre screw** (M2.5 x 6), last, through the coxa arm's teardrop hole, for the same reason as
    step 14.

**On the body:**

29. The bottom plate, bare, its top up.
30. Lift the leg up to the plate's hip boss from below: the bearing's inner ring slides onto the boss (a snug fit),
    and the horn sits under it.
31. 4 x DIN 84 M2 x 10 down through the plate and its boss into the yaw horn, their heads sunk 0.9 mm.

**Then, by hand, before any power:**
- Turn each joint slowly through its range. Starting from the leg straight out, LM's ranges are:
  - J0: 40 deg forward, 26 deg back;
  - J1: 77 deg up, 49 deg down;
  - J2: 102 deg up, 156 deg down.

  The servos are unpowered, so their gears turn with the leg.
- **Nothing may rub or catch,** and no cable may pull tight or be pinched in a closing gap.
- J0's cable from the body goes to the bench hub for now; leave it loose.

### C3. Power

1. Plug the leg's body cable into a hub port. Power the hub from the bench lead, in place of the pack: 7.4 V,
   **1.5 A** limit.
   - The pack will do here too, once the hub has passed A4's checks: a leg at rest draws a fraction of an amp.
   - The supply is still better: its limit catches a joint that stalls or turns the wrong way, and the pack's
     protection board wouldn't.
2. Adapter jumper on B, USB to the Mac.
3. Scan:

   ```bash
   hd scan
   ```

   It should find `20, 21, 22`.

### C4. The zero pose

![J1 and J2 at zero](../out/servo_calibration/11_leg_zero_front.png)

**When:** the final zero is set once every limb is on (the user, 2026-11-20).
- **Each leg as it's built gets a rough zero only:** the leg held straight out and level by eye, then
  `hd zero 20 21 22` while the servos hold it. That is enough for its limits (C6) and its range test (C8), which check
  the build.
- **Why wait:** measured on one leg overhanging a bare plate, the zero wouldn't be precise anyway. And a zero is redone
  whenever a horn or yoke comes off.
- The steps below are for the final zero.

**The method:** each servo holds its joint in the pose with its torque on, while you measure and adjust it in small
moves. Then `hd zero` makes that position the zero.
- **Why not just hold it by hand?** With the torque off, a leg sags under its own weight: the bench servo's free falls
  in B3 showed how easily these gears turn backwards. And `hd zero` turns the torque off before it sets the zero.
- **Why it still works with the torque on:** `hd zero` takes the zero within a few milliseconds of letting go, and
  then holds the joint again. For a joint that isn't in the pose any more, `--pose` takes the zero from the reading it
  had in the pose (step 10).

**Set up:**

1. **Support the plate.**
   - Rest the bottom plate on a box on a flat table, the leg free. The box goes under the plate's middle, at least
     40 mm tall: the leg hangs up to 27 mm below the plate's underside.
   - **Weigh down or clamp the plate's far side.** With one leg on it, the plate tips toward the leg.
2. **Level it.**
   - Put a spirit level (or a phone's) on the plate's top face, both ways, and shim the box until it reads level.
   - Check the table too: J1 and J2 are judged by heights above the table, so the plate and the table must be
     parallel.
3. **A rough zero.** Torque off, hold the leg about straight out and level by eye, then:

   ```bash
   hd zero 20 21 22
   ```

4. **Torque on.** Each servo holds where it is:

   ```bash
   hd torque on 20 21 22
   ```

**Put the leg in the pose.** Move a joint with `hd goto ID --deg D`, where D is degrees from the zero you just set.
- Go in steps of 0.5 to 1 deg.
- If it moves the wrong way, use the other sign: the directions are checked only in C5.
- `goto` caps the torque at 30 % until a power-off, enough to hold the leg.
- **Judge each joint by what you measure, not by the goal.** Under the leg's weight, the servo stops a little short of
  the goal you sent.

5. **J1, thigh level.** Measure two heights from the table, to the middle of each screw head:
   - the hip lift's centre screw, through the coxa's teardrop hole;
   - the knee's centre screw, through the calf's teardrop hole.

   Make them equal. They are 50 mm apart, so 1 mm = 1.1 deg.

   ```bash
   hd goto 21 --deg 0.5
   ```

6. **J2, calf in line.** Make the toe's tip as high as the knee's centre screw. Measure the tip's top and bottom
   edges and take the middle. They are 97 mm apart (89 to the bare stub), so 1 mm = 0.6 deg.

   ```bash
   hd goto 22 --deg 0.5
   ```

7. **J1 again.** Moving the calf shifts the weight the hip lift holds, so check step 5 again.
8. **J0, square to the body.**
   1. Hold a straight edge of 30 cm or more against the bottom plate's straight front edge (80 mm wide, square to the
      body).
   2. Measure from it to the toe's tip, square to the edge, on both of the tip's sides, and take the middle.
   3. It should be **70.8 mm for the middle legs** (the near side 67.1, the far side 74.5) and **133.8 mm for the rear
      legs**. Those are the yaw axes' own distances from the edge, so as a check, the yaw servo's rear disc (under
      the coxa) is centred at the same distance.
   4. 1 mm at the toe = 0.3 deg. The right side is the mirror image.

   ```bash
   hd goto 20 --deg 0.5
   ```

9. **Zero all three where they're held.** Don't touch the leg between measuring and this:

   ```bash
   hd zero 20 21 22
   ```

   - **How it holds the pose:** each servo lets go for about 50 ms and then holds again ("holding again"), so the leg
     doesn't drop (the tool since 2026-11-20).
   - **How precisely:** the tool takes the zero a few milliseconds after the torque goes off, too soon for the leg to
     sag more than about a count (an estimate).
   - "NOT SET" means the servo answered but didn't take it: run it again for that one.
   - The zero now lives in the servo. If the leg moves or goes limp afterwards, `hd goto ID --deg 0` brings it back to
     the pose.
10. **Only if a joint is no longer in the pose when you zero** (it moved after you measured, or you hold it by hand
    with the torque off): note the reading it had in the pose with `hd watch`, then zero it at that reading. Then it
    doesn't matter where it is now:

    ```bash
    hd zero 21 --pose 2061
    ```

11. **Check it.** Torque on (`hd torque on 20 21 22`) and put the leg in the pose again, as in steps 5-8.
    - `hd watch 20 21 22` should now read **2048 +/- 3 (0.3 deg)** for each.
    - If one doesn't, repeat steps 9-10 for it.

**How close this gets** (estimates):
- J1: +/-0.6 deg, from +/-0.5 mm on its two heights;
- J2: +/-0.3 deg;
- J0: +/-0.3 deg.

The gym doesn't vary the joints' zeros in training, so a careful zero is worth the time.

### C5. Direction

Use the figure under "What zero means".

1. Torque on (the tool holds each servo where it is, so nothing jumps):

   ```bash
   hd torque on 20 21 22
   ```

2. Move one joint a little:

   ```bash
   hd goto 21 --rad 0.1
   ```

   Watch which way it moves, then send it back with `hd goto 21 --rad 0`. Do the same for 22 and 20.
3. Its **dir** is +1 if it moved the + way, −1 if not.
   - 0.1 rad keeps inside every leg's range: the rear yaws stop at −0.125.
   - **LM, 2026-11-19: +1 for J0, +1 for J1, −1 for J2.** The test was first run with the leg on the right boss by
     mistake, turned half round:
     - there, + readings swung the foot forward (counter-clockwise from above), the thigh up and the calf down;
     - on its own side, counter-clockwise swings the foot back, so J0 is +1 there; the thigh and calf move the same
       way relative to the leg;
     - on the left boss, J0 and J1 then moved the + way and J2 the other: confirmed.
   - These match the prediction from the CAD and the datasheet's "clockwise 0->4095", which doesn't say from which
     side.
   - The other legs should match. Each yaw servo hangs horn-up and each hip lift and knee faces its horn forward, on
     both sides, so a servo's + turns its joint the same way everywhere (an expectation: check each leg).
   - If one differs from its twin on the other side, check that the servo sits in its seat the right way round.

### C6. Limits

Write each joint's range into the servo, with its own dir, so it never drives into the parts:

```bash
hd limits 20 -0.700 0.450 --dir 1
```

The model's ranges in rad (`out/mjcf/crab_hd1910.xml`: the same in the builds of 2026-10-27 and 2026-11-08, checked
again 2026-11-19). The motion check sweeps each joint through them without contact:

| Leg | J0 | J1 | J2 |
|---|---|---|---|
| LM | -0.700 .. 0.450 | -0.850 .. 1.350 | -2.725 .. 1.775 |
| LR | -0.125 .. 1.500 | -0.850 .. 1.350 | -2.725 .. 1.775 |
| RM | -0.450 .. 0.700 | -1.350 .. 0.850 | -1.775 .. 2.725 |
| RR | -1.500 .. 0.125 | -1.350 .. 0.850 | -1.775 .. 2.725 |

### C7. Confirm, record, next leg

1. Supply off and on.
2. Check that the zero and the limits held:
   - `hd info 20 21 22` should show each one's limits, and the offset register `hd zero` printed in C4.
   - Then repeat C4's check (step 11): the pose should read 2048 +/- 3 for each.
3. Fill in the table below, then do the next leg.
4. Once all four legs are done, put the adapter's jumper back on A for the Pi.

| Limb, joint | ID | dir | offset (`hd info`) | firmware | date |
|---|---|---|---|---|---|
| LM J0 / J1 / J2 | 20 / 21 / 22 | +1 / +1 / −1 | −289 / −79 / +88 (rough zero; limits 1592..2341, 1494..2928, 891..3824) | 3.46 | 2026-11-20 |
| LR J0 / J1 / J2 | 30 / 31 / 32 | +1 / +1 / −1 | −197 / −155 / +175 (rough zero; the design's limits 1967..3026, 1494..2928, 891..3824, not range-tested) | 3.46 | 2026-12-03 |
| RM J0 / J1 / J2 | 50 / 51 / 52 | +1 / +1 / −1 | +399 / −221 / −292 (rough zero; the design's limits 1755..2504, 1168..2602, 272..3205, not range-tested) | 3.46 | 2026-12-03 |
| RR J0 / J1 / J2 | 60 / 61 / 62 | +1 / +1 / −1 | −183 / −73 / −166 (rough zero; the design's limits 1070..2129, 1168..2602, 272..3205, not range-tested) | 3.46 | 2026-12-03 |

The robot's controller will need each joint's ID and dir from this table; no controller exists yet.

### C8. Range of motion, powered

Each joint alone, the other two held at 0, in steps up to each end of its range.
- `goto` caps the torque at 30 %, and the servo's own limits (C6) clip any goal past an end. So a contact pushes
  gently and nothing gets forced.
- `--deg` counts the servo's own reading. With dir −1 (LM's knee), it is the joint's angle with the sign turned.

1. **Clear room below the leg.** Set the plate at the table's edge, the leg out over it, and clamp or weigh down the
   far side. Thigh down and calf down reach 110-150 mm below the hip, far below a 40 mm box.
2. **Hold the leg at zero.** Torque on, then each joint to 0:

   ```bash
   hd torque on 20 21 22
   ```

   ```bash
   hd goto 21 --deg 0
   ```

   Then the same for 22 and 20.
3. **Step each joint out to each end and back to 0** (LM's values; mirrored legs as their dir and range give):

   | Servo | Toward | `--deg` steps | Then |
   |---|---|---|---|
   | 21, J1 | thigh up | 20, 40, 60, 70, 77 | 0 |
   | 21, J1 | thigh down | −20, −35, −45, −48.5 | 0 |
   | 22, J2 (dir −1) | calf up | −20, −45, −70, −90, −101.5 | 0 |
   | 22, J2 (dir −1) | calf down | 30, 60, 90, 120, 140, 150, 156 | 0 |
   | 20, J0 | foot back | 10, 20, 25.5 | 0 |
   | 20, J0 | foot forward | −10, −20, −30, −36, −40 | 0 |

4. **At each step, look, listen and read the current `goto` prints.**
   - **Nothing should rub or click,** and no cable should pull tight or get pinched. Watch the J0 → J1 cable at the
     hip lift's ends, and the J1 → J2 cable at the knee's.
   - **The current at rest:** the bench tests held at 117-124 mA with no load. If it stays much higher at rest (about
     400 mA or more, an estimate), the joint is pushing on something: go back one step and note where.
5. **Back at 0, the torque off** (support the leg):

   ```bash
   hd torque off 20 21 22
   ```

Note any step that rubbed, clicked or drew current, with its joint and angle. A contact inside a range means the CAD
and the part disagree there.

**LM, 2026-11-20 (rough zero, the bare plate): passed.** Every joint reached both ends with no contact:
- **The hip lift:** about 120 mA going up. 260 mA once at +77 deg, the servo pushing 2 counts past its goal: 117 mA when
  sent again. Level and down, 210-290 mA, the leg's weight held with a sag of 5-7 counts (P only).
- **The knee:** 0-340 mA.
- **The yaw:** about 120 mA throughout.
- **One C.C on the supply** at the hip lift's top: a loose wire shorting at the supply's end, not the leg. All three
  servos read status 0x00 afterwards, and their limits and offsets held over the power-off.

## D. The arms: build each one, then a rough zero, directions, limits and a range test

As C for the legs: built on the bench, hung under the bottom plate, then a rough zero by eye (the final zero comes once
every limb is on). **The first arm is LF (left front):**
- **Its parts:** the 10-28 delivery's project A, the same as the build of 2026-11-08. Its TPU grip strips and tip caps
  are in the pending prints (`5_tpu`); the test doesn't need them.
- **IDs:** J0 yaw 10, J1 roll 11, J2 elbow 12, J3 wrist 13, J4 claw 14 (A7, one at a time).

**Checked like the leg** (`out/assembly/arm_LF.html`, the animation, 2026-11-20): `analysis/leg_assembly.py LF` builds the
arm in D2's order, and every part's path and screw passes, except the claw (D2, "The claw").

### What zero means

Measured in the model (the build of 2026-11-08, LF; the right arm is its mirror):

| Joint | q = 0 | + direction | Range (rad) | Range (deg) |
|---|---|---|---|---|
| J0, yaw (axis up) | the arm straight out sideways | the arm swings back | −2.250 .. −0.075 | 129 forward .. 4 forward |
| J1, roll (axis along the arm) | the forearm's black plate facing straight forward, upright | the top of the arm rolls forward | −4.725 .. 1.375 | 271 .. 79 the other way: almost a whole turn |
| J2, elbow (axis forward) | the forearm in line with the upper arm, level | the forearm up | −1.550 .. 1.625 | 89 down .. 93 up |
| J3, wrist (axis forward) | the palm in line with the forearm | the palm up | −1.775 .. 1.625 | 102 down .. 93 up |
| J4, claw (axis forward) | the claw shut (its stop; the bare jaws stay 7.5 mm apart) | the finger up, closing | −1.575 .. 0 | 90 open .. shut |

**Two things the legs don't have:**
- **J0's zero is outside its own range.** Straight out sideways, the palm would meet the middle leg's calf in the
  standing pose, so the range stops 4 deg short of it. On the bench nothing is there, so the zero pose can still be held
  by hand. Once the limits are in, `goto 10 --deg 0` stops at 4 deg forward.
- **J1's range is nearly a whole turn** (349 deg), so it doesn't fit round 2048. Its zero must read 3140 (dir +1) or
  956 (dir −1), so that the whole range sits inside 0..4095 with about 5 deg to spare at each end.
  - `hd limits` says which, if it's given the wrong one.
  - `--mid` tells `limits` and `goto` where the zero is.
  - The robot's controller will need that reading too: record it (D7).

### D1. Before: the servos and the cables

1. **IDs** (A7): 10, 11, 12, 13, 14, each case taped ("LF J2 12"). The forearm's two servos look the same.
2. **The horns' holes** as for the leg (C1, item 3).
3. **Cables:** four, each a stock 150 mm one as it comes:
   - body → yaw;
   - yaw → roll (the CAD's run 128 mm);
   - roll → elbow;
   - inside the forearm, elbow → wrist;
   - wrist → claw (79 mm).

   **On the built LF arm (2026-12-02)** the roll → elbow cable is spliced 5-6 cm longer and runs OVER the upper arm
   bracket, from the roll's lower plug to the elbow's lower plug (the user: the CAD's route under it hangs slack at zero,
   and most of J1's range is backwards). It passed J1's whole range (D7); the CAD's route and lengths below don't describe it.

   **Roll → elbow is the one to watch.** The CAD wants 169 mm for J1's whole turn, against the stock 150 (the user,
   2026-10-21: probably 150 is enough; to be measured). D3 tests it by hand. The forearm's jumper is drawn 49 mm,
   but it goes under the rear cover as the thigh's did (C1, item 4).

### D2. Build the arm

**Screws for one arm:** TP 2 x 6 x 22 (2 of them through the top plate), DIN 84 M2 x 6 x 12, DIN 84 M2 x 10 x 14,
and the five M2.5 x 6 centre screws from the servos' boxes. Any horn tooth will do, as on the legs: the zero is set
afterwards.

**The order matters more than on the legs.** Two sets of screws are covered by the next part:
- the yaw horn's 4 screws, by the roll servo;
- the roll horn's 4, by the forearm.

So the arm goes on from the body outward, and the forearm with the claw goes on last.

**The forearm, on the bench** (as the thigh; both horns face forward, the sockets back):

1. The elbow (12) at the shoulder's end and the wrist (13) at the claw's end, side by side, their rear discs on as
   they ship.
2. Plug in:
   - the forearm's jumper between their two top sockets;
   - the roll → elbow cable into the elbow's bottom socket;
   - the wrist → claw cable into the wrist's bottom socket.

   Push each home until it clicks: the rear cover goes over them.
3. The rear cover (`forearm_rear`), 4 x TP 2 x 6.
4. The front plate (`forearm_plates`), 4 x TP 2 x 6.

**The claw, on the bench: open (2026-11-20).** In the CAD, the palm's rear cover and the finger's yoke block each other.
- **What the check found:**
  - with the rear cover on, the finger can't slide onto the claw servo;
  - with the finger on, the rear cover can't go in, at any finger angle from shut to 86 deg open;
  - the same goes for the palm's two plate screws by the horn, which the finger covers at any angle;
  - the claw servo and finger can't go into the palm shell together either.
- **The rest of the claw passes:** the far pair of plate screws and both rear-cover screws can be reached with the finger
  swung open about 45 deg or more.
- **PLA flexes and parts tilt in,** which the check's straight paths don't model.

**Dry-fit it by hand first, with no screws:** the claw servo in the palm shell, the finger on its horn, and the rear cover.
Tell me which order goes together, or what blocks it. If it won't go, the rear cover needs changing (a design change I'll
pitch). The order to try:

5. The claw servo (14) into the palm shell, from behind, its rear disc on as it ships. Plug the wrist → claw cable's
   socket end aside for now: it goes on at step 13.
6. The two plate screws by the horn (TP 2 x 6). The finger covers them later.
7. The claw's horn on its spline, then the finger's yoke over the servo, onto the horn and the disc. Then 4 x DIN 84
   M2 x 6 into the horn, 2 x DIN 84 M2 x 10 into the disc, and the centre screw last.
8. With the finger swung open about 45 deg: the other two plate screws, then the rear cover (`palm_rear`) and its
   2 x TP 2 x 6.

**On the body** (the yaw servo on the bottom plate, its horn down through it):

9. Press the yaw bearing's (6703) outer ring into the bottom plate's front-left seat, from below.
10. Stand the yaw servo (10) on the plate, its horn's end down through the seat, its rear disc on as it ships.
    - 2 x TP 2 x 6 up through the plate into its case. Its other 2 go down through the top plate; until the top plate is
      on, the 2 from below hold it for the test.
    - Plug the hub's cable and the cable down to the shoulder into its two sockets (on top).
11. The yaw horn on its spline from below, and its centre screw.

**The shoulder** (the bracket goes on bare: its hub's screws are under where the roll servo sits):

12. Slide the yaw bearing's inner ring onto the bracket's boss. Lift the bare shoulder bracket up to the yaw horn:
    the ring goes into the plate's bearing. Then 4 x DIN 84 M2 x 10 up through the bracket's hub into the yaw horn,
    their heads sunk 3 mm. **Do these now:** the roll servo covers them.
13. Press the roll bearing's (6703) outer ring into the bracket's seat, from outboard.
14. Put the roll servo (11) into the bracket from below, its rear disc on as it ships. Then 2 x TP 2 x 6 through each
    of the bracket's two plates into the case.
15. Plug the cable from the yaw servo into the roll servo's upper socket, and the roll → elbow cable into its lower one.
    The sockets face the body.
16. The roll horn on its spline, along the roll axis, and its centre screw.
17. Press the roll bearing's inner ring onto the upper arm's boss, from inboard. Push the upper arm
    (`upper_arm_bracket`) onto the roll horn along the roll axis: the ring goes into the bearing. Then 4 x DIN 84
    M2 x 10 through the upper arm into the roll horn. **Do these now:** the forearm covers them.

**The wrist and the elbow** (the forearm, with the claw, goes on last):

18. On the bench: the wrist's horn on its spline, then the palm (with the claw) onto the wrist servo from outboard,
    onto the horn and the disc. Then 4 x DIN 84 M2 x 6 into the horn, 2 x DIN 84 M2 x 10 into the disc, and the
    centre screw last. Plug the wrist → claw cable into the claw servo's top socket, over the palm's bar.
19. The elbow's horn on its spline, and the 6 mm ring (`J2_ring_disc`) on its rear disc.
20. Slide the forearm (with the claw) into the upper arm's yoke from outboard, onto the horn and the ring. Then
    4 x DIN 84 M2 x 6 into the horn, 2 x DIN 84 M2 x 10 through the rear arm and the ring into the disc, and the
    centre screw last.

**Taking it apart later** (the animation's service check, with the arm built):
- The forearm's and claw's plugs can't be pulled out without taking those parts off, as in the thigh.
- The yaw and roll horns' screws are covered.
- So the arm comes apart in the reverse order.

### D3. By hand, before power

- **Turn each joint slowly through its range,** from the zero pose (the table under "What zero means"). Nothing may rub
  or catch, and no cable may pull tight or be pinched.
- **The roll's whole turn is the cable test.** Turn it from 79 deg one way to 271 deg the other. If the roll → elbow
  cable goes tight before either end, stop and tell me how far it went.

### D4. Rough zero and directions

1. Power as in C3: the arm's body cable to a hub port, 7.4 V, 1.5 A limit. `hd scan` should find 10, 11, 12, 13 and 14.
2. **Hold the arm in the zero pose by hand,** then let the servos take it and zero all five there:
   - straight out sideways and level;
   - the forearm's black plate facing forward, upright;
   - the palm in line;
   - the claw shut.

   ```bash
   hd torque on 10 11 12 13 14
   ```

   ```bash
   hd zero 10 11 12 13 14
   ```

3. **Directions:** move each a little and see which way it goes. Then send it back with `--rad 0`.

   | Move | dir +1 if it | dir −1 if it |
   |---|---|---|
   | `hd goto 10 --rad -0.1` | swings the arm forward | swings it back |
   | `hd goto 11 --rad 0.1` | rolls the top of the arm forward | rolls it back |
   | `hd goto 12 --rad 0.1` | raises the forearm | lowers it |
   | `hd goto 13 --rad 0.1` | raises the palm | lowers it |
   | `hd goto 14 --rad -0.1` | opens the claw (the finger down) | presses it shut |

   - J0 is tested toward forward because back is outside its range.
   - The claw toward open because shut is its end.

### D5. The roll's zero reading, then the limits

1. **Hold the arm in the zero pose again** (torque on, as in D4, step 2), then give the roll its reading. **3140** if
   its dir is +1:

   ```bash
   hd zero 11 --to 3140
   ```

   Use `--to 956` instead if it's −1.
2. **The limits,** with each one's dir in place of D. The roll's also takes its zero reading:

   ```bash
   hd limits 10 -2.250 -0.075 --dir D
   ```

   ```bash
   hd limits 11 -4.725 1.375 --dir D --mid 3140
   ```

   (`--mid 956` with dir −1.)

   ```bash
   hd limits 12 -1.550 1.625 --dir D
   ```

   ```bash
   hd limits 13 -1.775 1.625 --dir D
   ```

   ```bash
   hd limits 14 -1.575 0 --dir D
   ```

   - The claw's limit is its shut position, so a `goto` to 0 squeezes the jaws together, at most at `goto`'s 30 %.
   - **Then the power cycle and `hd info` check, as C7.**

### D6. Range test, powered

As C8: one joint at a time, the others held at 0 (J0 at −5 deg), in steps to each end and back. Watch for rubbing,
clicks, cables pulling tight, and the current at rest.
- `--deg` is the servo's reading: the joint's degrees times its dir.
- The roll also needs `--mid` (its zero reading).
- Send me the five dirs and I'll write the exact step list, as for the leg.
- Give the arm room: the plate at the table's edge, its front over the edge.

| Joint | Steps (joint degrees) |
|---|---|
| J0 | forward: −20, −50, −80, −110, −125, −128.5 |
| J1 | one way: 30, 60, 78.5; the other: −45, −90, −135, −180, −225, −250, −270 (the roll → elbow cable at every step) |
| J2 | up: 30, 60, 90, 92.5; down: −30, −60, −85, −88.5 |
| J3 | up: 30, 60, 90, 92.5; down: −30, −60, −90, −101.5 |
| J4 | open: −30, −60, −85, −90 |

### D7. Record

| Limb, joint | ID | dir | offset | zero reading | date |
|---|---|---|---|---|---|
| LF J0 / J1 / J2 / J3 / J4 | 10 / 11 / 12 / 13 / 14 | +1 / −1 / +1 / −1 / −1 | −1091 / 1788 / 141 / 230 / −6 | 2048 / 956 / 2048 / 2048 / 2048 | 2026-12-02 (rough zero, by eye) |
| RF J0 / J1 / J2 / J3 / J4 | 40 / 41 / 42 / 43 / 44 | +1 / +1 / +1 / −1 / −1 | 1812 / −3098 / −1753 / −1845 / −1514 | 2048 / 3140 / 2048 / 2048 / 2048 | 2026-12-09 (zero as assembled, by eye) |

**Whole robot re-zeroed, 2026-12-10**, on the assembled body (no battery, no top shells). All 22 servos were set by
hand to the zero pose, more precisely than the rough zeros, by the user. Each was zeroed there from the Pi
(`hd zero ... --to 2048`; LF J1 `--to 956`; RF J1 `--to 3140`), with the torque off. Each reads its zero exactly after.
The change from the rough zeros was at most 66 counts (5.8 deg: LR J2), mostly under 30. The stored limits are
unchanged (they are counted from the zero). New offset registers:

| Limb | IDs | offsets J0 / J1 / J2 (/ J3 / J4) |
|---|---|---|
| LM | 20 / 21 / 22 | −283 / −143 / 119 |
| LR | 30 / 31 / 32 | −196 / −150 / 241 |
| LF | 10 / 11 / 12 / 13 / 14 | −1099 / 1789 / 163 / 248 / −4 |
| RM | 50 / 51 / 52 | 372 / −241 / −309 |
| RR | 60 / 61 / 62 | −198 / −73 / −182 |
| RF | 40 / 41 / 42 / 43 / 44 | 1819 / −3119 / −1777 / −1865 / −1514 |

Before it, RF's roll (J1) had been lying half a turn from its zero (reading −3.17 rad), which the user corrected, and the
rear hips 4 and 25 deg outside their stored limits. The runtime now refuses torque-on in that case.

**RF, 2026-12-09**, on the assembled robot (all 22 servos on the hub): J3 and J4 had been fitted the wrong way round,
so their IDs were swapped (43 is the wrist, 44 the claw). Zeroed where it was assembled; each joint moved +10 deg
(the claw −10) at 30 % torque and the user named the way it went: J0 forward, J1 clockwise looking into the robot from
its right side, J2 down, J3 up for +reading, the claw open for −reading; each against the model's axis, giving the
directions above. The roll's zero reads 3140 (LF's 956 mirrored) so its range fits. Limits written from the design's
ranges (J0 from 0, as on LF, for zeroing): 2048..3515, 60..4036, 989..3058, 891..3107, 1021..2048; not range-tested.

**LF, tested 2026-12-02** at 30 % torque and 25 deg/s, one joint at a time, the body held in the air. Limits are the
servos' stored ones, written that day (a joint never goes past them):

| Joint | Range reached (joint deg) | Stored limits | Notes |
|---|---|---|---|
| J0 | −128.5 .. −5 | 586..2048 (−128.5 .. 0) | clean; 0 (straight out) allowed for zeroing by hand or by goal (the user, 2026-12-02): the design's end is −4.3, past it the palm can meet the middle leg's calf in its standing pose |
| J1 | −271 .. +78.5 | 63..4039 | clean; from +35 a steady 2-4 % drive |
| J2 | −86 .. +92.5 | 1070..3100 | stopped by the script's current limit at −86 (the CAD's end is −88.8); the stiff spliced cable pushes back below about −65 |
| J3 | −101.5 .. +92.5 | 996..3203 | first stopped at +83: the wrist → claw cable was caught on an edge; freed, then clean |
| J4 | −90 .. 0 | 2048..3072 | clean opening; closing past 0 not tested |

- **Combined:** J0, J1 and J2 moved together through 20 points from the demo policies' recordings (J1 +53..−271, J2
  −86..+85), the wrist straight and the claw shut: no stop, no fault, 33 C at most. Largest load: the elbow at −86 with the
  roll at +26, 10.8 % drive.
- **Sag:** the elbow sits up to 1 deg, the wrist up to 0.5 deg, below its goal under load (a plain P law).
- **Kept over a power-off:** the zeros (offsets), checked. The limits were written after it and not power-cycled yet.
- **Not tested:** policy speed, full torque, payload, the wrist and claw in combination, repeated bending of the cable.
- The current register isn't amps to trust: judge by position error, drive (register 60) and temperature. `hd zero` on a
  held joint that sags can print "NOT SET" though the offset did change: read the offset.

## Not verified

**Run on the real parts** (the bench spare, 2026-11-19):
- **The bench:** the hub, the bench lead and the adapter, with its jumper on B and the D lead on its socket's D pin.
  The servo ran through them, so its port's pin order and the adapter's power net are right.
- **`tools/hd1910.py` on a real servo:** `scan`, `info`, `setup`, `torque`, `zero` (0x0B) and `watch`.
  - The factory P 32 / D 40 / I 0 and mode 4 were as the Microduck clone found.
  - D 0 kept over a power-off once it was written with the torque off (A7).
  - A new ID (20) and the zero's offset (−300) kept over a power-off too. Afterwards the servo came up with its torque
    off and its torque limit back at 1000, so only the volatile settings reset.
- **Feetech's fork on the Mac:**
  - all ten rows recorded (200 recordings), sampled every 1.1 ms (median), 95 % within 1.2 ms;
  - each recording started within 0.3 deg of its zero;
  - the arm's swing to about +/-100 deg checked by hand before each row.

**Not yet:**
- **`hd zero --pose`** (added 2026-11-19): only its self-test, against a simulated servo. C4 is its first real use.
- **The horns' holes:** the bench spare's horn has plain holes, against the drawing's "8-M2.0". C1 checks one of
  each leg's horns and rear discs.
- **The J1 → J2 cable in the thigh:** a stock 150 mm one fits under the rear cover on the real part (LM, 2026-11-20),
  though the CAD draws 49 mm and less room.
- **The leg's build:** the animation passes on the CAD (every path and screw), not on real parts yet.
- **Estimates:**
  - the direction predictions;
  - the times;
  - the zero precision.
- **The arms (D):** the animation checks D2's order (2026-11-20), and the claw doesn't pass: its rear cover and its finger
  block each other in the CAD. Dry-fit it before screwing.
