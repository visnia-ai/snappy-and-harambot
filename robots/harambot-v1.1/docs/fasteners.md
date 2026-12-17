# Harambot v1.1 — DIN 84 and TP 2x6 hardware

2026-10-26. Machine screws are restricted to **DIN 84 M2x6, M2x10 and M2x12**, so they can share stock with
Pierre's other robot. M2 pitch is 0.4 mm; length is measured under the head. The head envelope is 3.8 mm diameter
and 1.3 mm high, with a slotted drive. A suitable screwdriver must pass the modelled recesses.
[DIN 84 dimensions](https://www.accu.co.uk/slotted-cheese-head-screws/201953-SFE-M2-6-BR).
The servo case corners take **TP 2x6** thread-forming screws for plastics
([minischrauben.com tphtx-2-26-50](https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50):
4.5 mm lens head, 1.6 mm high, TX6, A2; modelled as a cylinder head of that envelope).

## Servo attachments: every one 6 mm (2026-10-26)

All 188 servo attachments are now one length, as on XGO-Duck with the same servo
([assembly guide](https://github.com/LuwuDynamics/xgoduck_hardware/blob/master/Assembly_Guide.pdf), page 3):
**120 DIN 84 M2x6** in the horns and **68 TP 2x6** in the case corners. The servo positions, axes and mounting
holes are unchanged; the servo's own internal and horn-centre screws stay in place.

- **Case corners.** The maker's STEP has 1.6 mm holes only through the case's end walls, 3.5 mm deep at the
  front (drive) face and 4.5 mm at the back, with a 3–4 mm bore between them that a screw cannot grip. The
  former rule (2.0 mm clearance through the "covers", 4.5–6.5 mm of thread in the body, hence PT 2x10/12/16)
  was the wrong way round. `case_screws` now grips the end wall: at least the fastener check's 85 % of the wall
  plus 0.2 mm, with the tip at most 2 mm into the bore. Measured: 3.3–3.5 mm of thread at the front, 4.1 mm at
  the back; 2.0–2.7 mm of plate under the head at the front, 1.9 mm at the back. Plates thicker than that are
  counterbored (5.1 mm; 4.3 mm deep on the hip-yaw bracket's 7 mm front plate).
- **Horns.** 2.3–2.5 mm of thread in the horns' 2.7 mm holes and 3.4–3.7 mm of plate under the head. The thick
  hip, knee and ankle plates have counterbores 4.4 mm wide and up to 6.2 mm deep. The former 3 mm horn plates
  are 3.5 mm (`HORN_PLATE_T`), grown outward over their whole side so each side stays one continuous face:
  shoulder flanges, upper arms (collar included, 36 mm across in y), forearms (palm included: the hand is 1 mm
  wider, 36 mm), the neck yoke and the plate joining it, the head-yaw bracket's base and the head frame. The
  heads stand 1 mm further out than before. A head beside a wall gets a relief cut (head-yaw bracket, J50). The
  torso's neck opening is 1 mm wider each side (x ±21.5) so the neck-pitch horn heads keep 1.15 mm to the shell
  (1.29 mm before).
- **Edges.** Where a case screw sits 2 mm from a plate edge flush with the case side or end, the 5.1 mm
  counterbore opens through that edge and up to 6 % of the 4.5 mm head overhangs it: hip-yaw brackets,
  neck mount, neck and head-yaw brackets, hip-yaw cradle. The head still bears on the plate round the hole.
- **Motion.** All servo screws and the added plate material were swept over every joint at nine positions and
  measured statically: no new static overlap. Overlaps that already existed at range ends grew: shoulder roll
  at −34° (case screws J31/J41 against the upper arm, 5.5 → 9.6 mm³), elbow at ±126° (J32/J42 against the
  forearm, 0.19 → 1.15 mm³; the bigger TP head causes most of these two) and shoulder pitch at −170..−178°
  (forearm against the ear, 23 → 52 mm³, now from −167.6°). The other overlaps found are arm-against-leg
  sweeps of a single joint over its full range, where the forearm already passes through the thigh: limb pairs
  the clearance guard keeps apart. Its 2.5 mm margin round screw heads is 1 mm smaller at the thin-plate horns.

Before printing, confirm the end walls on a real servo: a 1.5 mm pin should stop gripping after about 3.5 mm
at the front corner holes. Strength of the thinner plates under the back-face heads (1.9 mm) is not yet tested. The DIN 84 print files in `out_din84/` predate this change.

## Purchasing

Robot-only list: 184 DIN 84 M2x6 (120 horn attachments plus 64 other fixings), 4 DIN 84 M2x4 (nose camera),
67 TP 2x6, 66 RX-M2x4 inserts,
18 M2 washers and 10 bearings. Keep the servos' fitted central and internal screws. The rollerblades are
excluded from the current purchasing scope.

Listings inspected on 2026-10-26, without placing an order:

| Item | Listing | Purchase quantity for the proposed robot |
|---|---|---:|
| Button-head M2x6 machine screw, 0.4 mm pitch | [Sourcing Map, 100 pieces](https://www.amazon.de/dp/B01B1OD9UQ); listed head 4 mm diameter, approximately 1.5 mm high, 1.5 mm Allen drive | 2 packs |
| Lower-cost DIN 912 M2x6 machine screw option | [ddckj stainless steel, 250 pieces](https://www.amazon.de/dp/B0H3PDBS5P); taller socket-cap heads need matching recesses | 1 pack |
| ruthex RX-M2x4 insert | [70 pieces](https://www.amazon.de/dp/B088QJG676) | 1 pack |
| M2 ISO 7089 / DIN 125 A washer | [WZHUIDA, 100 pieces](https://www.amazon.de/dp/B0DH4W16YV) | 1 pack |
| 17 x 23 x 4 mm bearing option | [XiKe 6703ZZ, 10 pieces](https://www.amazon.de/dp/B09SD8TKM4); shielded alternative to the CAD's NTN open-bearing reference | 1 pack |
| TP 2x6 casing screw for plastics (modelled) | [minischrauben.com tphtx-2-26-50, 50 pieces, €3.45](https://minischrauben.com/schrauben-fuer-kunststoffe-mit-linsenkopf-2-x-6-mm-ve-50-stueck-tphtx-2-26-50); 4.5 mm lens head, TX6 | 2 packs |
| 2 x 6 mm countersunk, flat-ended casing self-tapper (not modelled) | [AYYSSM KB 2x6, 500 pieces, amazon.fr](https://www.amazon.fr/dp/B0DSKRYM26); seller without reviews, head size not listed | Would need countersinks instead of counterbores |

The countersunk alternative's length includes its head, unlike the TP's under-head length; the CAD's
counterbores are for the TP lens head.

## Hardware to provide separately

| Item | Robot | Optional pair of skates | Total with skates |
|---|---:|---:|---:|
| DIN 84 M2x4 machine screw (nose camera posts) | 4 | 0 | 4 |
| DIN 84 M2x6 machine screw (120 servo horn, 64 other) | 184 | 0 | 184 |
| TP 2x6 thread-forming screw for plastics (servo case corners; J52 takes 3) | 67 | 0 | 67 |
| DIN 84 M2x10 machine screw | 0 | 6 | 6 |
| DIN 84 M2x12 machine screw | 0 | 0 | 0 |
| ruthex RX-M2x4 heat-set insert | 66 | 0 | 66 |
| ISO 7089 M2 flat washer | 18 | 6 | 24 |
| ISO 4032 M2 hex nut | 0 | 6 | 6 |
| 6703 ball bearing, 17x23x4 mm | 10 | 0 | 10 |
| 604-Z ball bearing, 4x12x4 mm | 0 | 6 | 6 |

Counts are installed quantities without spares. Skate counts are for the unibody design from 2026-12-04.
No M2x4 listing has been inspected yet. No M3 screws/inserts/nuts, M2x5, M2x20 or long through-bolts are
needed. M2x12 is allowed for future mounts but currently unnecessary.
The Pi carrier, skate axles and removable rails are printed parts.
Screw material/mass in the CAD is steel; match the other robot's actual stock. No purchase was made.

## Servo attachments supplied with the servos

The CAD cannot establish which loose mounting screws a particular seller includes. Check the bag's lengths and
quantities before subtracting servo-attachment hardware from a shopping list. The plastic thread-forming screws
are not interchangeable with DIN 84 M2 machine screws. Case labels refer to physical corners 1–4.

## Changed mounts and assembly

- **Backpack (2026-11-04):** the black box attaches only to the torso shell: two upper screws and two lower
  corner screws enter RX-M2x4 inserts in shell bosses, forward through the partition. The four former screws
  through the pelvis plate and their box bosses are removed; the frame stops 0.2 mm ahead of the partition.
  Four screw/insert pairs retain the lid and two retain the power board at the user's Ø2.5 mm holes: ten DIN 84
  M2x6 screws and ten inserts in all. Fit the box to the removed shell, with board/lid off for driver access;
  lay lower harnesses into its three open floor slots before attaching it. The shell/backpack comes off the frame
  as one assembly. The box extends 6 mm below the rim with matching rounded corners (`docs/backpack.md`).
- **Powerboard CAD (2026-10-29):** 52 x 32 x 1.6 mm, four 2.2 mm holes on a 46 x 26 mm pattern, each
  3 mm from the edges. Lower holes retain their positions; upper holes and their integral shell posts move up
  4 mm. Keep the same four DIN 84 M2x6 screws and RX-M2x4 inserts. Screws enter from the solder face into
  posts on the component face. The ventilation panel moves up 4 mm to clear the upper posts. Five right-angle
  TE 292253-3 headers were inset to clear the fixing posts. The electronics view now uses the user's measured
  two Ø2.5 mm holes, 15–16 mm from the top and each side (15.5 mm nominal), with two servo headers left and
  three right at columns 3 / 25. These drills replace the four corner holes in the view; revised shell mounts remain to be designed.
  The capacitor lies on the board in that view; installed height and retention remain unvalidated.
  The crab-derived wiring now uses D/V between hub and adapter, with ground through the bonnet UART.
- **Snap-in belly (2026-11-03):** the adapter's four posts, inserts and both tie eyes are now on the torso shell
  (yellow), not the belly; the screws and inserts are unchanged. The cream belly prints separately and snaps in
  without hardware: press it straight onto its pocket until the three clips click. Fit it after the adapter and its
  pigtails. To remove it, take the shell off and spread each clip's two arms from inside with a 2 mm flat blade
  (`CLAUDE.md`, "Snap-in belly"). This supersedes the posts-in-the-belly arrangement below.
- **Waveshare (2026-10-29):** the maker's 42 x 33 mm board mounts landscape on four integral posts
  inside the front belly, components inward. The four RX-M2x4 inserts and DIN 84 M2x6 screws move from the
  cradle to the belly; no hardware is added. The old cradle posts, upper panel and tie slots are removed.
  Fit the IMU and its upper QT lead to the body frame first. Fit the adapter to the removed shell, attach
  its low-profile UART and D/V pigtails, and retain them in the two side tie eyes. The transverse tunnels
  leave the outer belly closed. Install the torso before the head/arm assemblies; leave slack for removal.
  The adapter clears the front shell lug. Its bosses extend through the structural wall into the cream
  inlay; print these regions solid. The cream oval moves up 3 mm to contain all four post roots; the torso
  outline is now 115 x 118 x 100 mm after the rear reduction. Current print files are in `out_hub_diagram/step/`; load
  `Torso_shell_with_belly.step` as two aligned colour parts in one assembly. The old smaller neck opening
  is restored, with forward neck pitch limited to 0.89 rad (about 51 degrees).
- **Pi/bonnet:** unchanged boards, GPIO connection and 11 mm spacing. Fit four inserts into the carrier's two
  double-ended posts. Attach the Pi and bonnet separately with two M2x6 screws each, from opposite sides. Their
  tips have 1.9 mm separation. Install the assembled carrier in the head using the two remaining Pi holes and two outboard
  carrier tabs (four more M2x6 screws into shell inserts). The outboard arms clear the Pi's USB-A and DSI connectors.
  The carrier prints flat in its own board coordinates; the underside pockets remain accessible during assembly.
- **Shells/cradle:** each former M3 connection uses two M2 inserts and two M2x6 screws. The torso lugs widen
  tangentially to clear the battery and power board. The hip-yaw cradle remains located by its captured web and
  battery-wall slot; its screws retain it against the pelvis. The head shell has four flat spotfaces.
- **Ears (2026-11-03):** no glue. Each ear takes two RX-M2x4 inserts in its seat, 10 mm above and below its
  centre, and two M2x6 screws driven from inside the head through the shell, square to it (heads 0.4 mm into the
  inner face). Set the inserts before fitting; reach the heads through the neck opening with a flexible driver.
  The driver's path past the head frame and Pi carrier is not measured; check it on the real head.
- **Eyes (2026-11-05):** no glue, no slide. Each eye has two bosses on its back, parallel to its axis, 16 mm
  apart on its vertical centre line; they go straight through Ø6.1 mm sockets in the shell and bear on a 2 mm pad
  inside it. Each boss takes an RX-M2x4 insert; a DIN 84 M2x6 from inside the head, through the pad (head 0.4 mm
  into it), clamps 1.6 mm and engages the insert's full 4 mm. Set the inserts, then screw both eyes on **before**
  the camera and the Pi go in: those stand in front of the screws.
- **IMU/microphone:** six M2 inserts replace direct threading into PLA. The microphone has washers to bridge
  the PCB's copper/mask relief. Install inserts before the boards; keep the microphone's sound port clear.
  Since 2026-10-29 the IMU's four inserts are in the body frame's front chest plate, on 3 mm-high bosses between
  the shoulder-pitch servos. Turn the board 90 degrees so a STEMMA QT socket points up. Fit the upper cable and
  four existing M2x6 screws before installing the neck mount and torso shell. Its former battery-wall mounts
  are removed from the hip-yaw cradle; no additional hardware is needed. Updated STEP files for both printed
  parts are in `out_imu_chest/step/`.
- **Soles/palms:** four M2x6 screws, washers and RX-M2x4 inserts per pad. The palm pilots are 5.5 mm deep,
  leaving 0.7 mm tip room; a 0.85 mm TPU web is clamped above each washer. Tighten gently.
- **Unibody skates (2026-12-04)** use three DIN 84 M2x10 screws, ISO 7089 washers
  and ISO 4032 nuts per skate, one set above each wheel axle. The toe cap,
  sole pocket and heel release are integral to the PLA boot.
  See [the skate assembly guide](rollerblades.md#original-boot-with-removable-wheel-rail-2026-12-04).

The M2 joints, axle rail and heel catch need physical retention, impact, fatigue and creep validation.
They are not covered by any earlier M3 head-shell FEM results. No full design checklist or new FEM run is implied.

## Print files and verification

The current frame, shell, backpack and lid STEPs (2026-11-04) are in `out_backpack_shell/step/`; all print STEPs
are rebuilt in `out_print/step/`. Use these instead of older torso packages: the rear frame cut, lower shell
bosses, taller side slits and floor slots change those four prints. The belly remains the separate snap-in print.
Focused measurements and STEP round trips pass; the CAD/model tests pass. Full simulation: 76 passed, 33 failed,
7 skipped, with every failure caused by stale motion references. No design-check runner was invoked.

The earlier torso revision (2026-10-29) used `out_hub_diagram/step/Body_frame_pelvis_chest.step` and
`out_hub_diagram/step/Torso_shell_with_belly.step`. Its upper powerboard posts and ventilation panel accommodate
the 32 mm board. The frame and cradle from `out_rear_compact/` can be reused. The back is 15 mm shallower, giving a 115 x 118 x 100 mm
envelope before openings; the front belly and its four Waveshare fixings retain their positions. The rear
powerboard stays at y=45.5, with revised integral shell posts. Its solder side has 9.2 mm
to the cradle, or 7.2 mm after a 2 mm solder allowance. The four board screws/inserts and all shell fixing
locations are retained. The hip-yaw cradle from the belly-mounted adapter revision can be reused.

`out_din84/harambot-v1.1-din84-print-parts.zip` contains STL and STEP files for the eleven changed robot parts,
the optional skate print files, the hardware sheet and the measurement report. The two old Pi spacers are obsolete.
The existing feet and TPU soles keep their printed geometry. Review orientation/supports in the slicer and print
insert regions solid; the carrier is already laid flat in its board frame. Skate filenames state the quantity to
print for a pair.

All exported STLs are closed, consistently wound volumes. `robot/mesh_report.json` records removal of collapsed
facets and stitching of the torso's tessellation seams within 0.05 mm; the exact STEP/CAD geometry is unchanged.

The final CAD measurements found zero failures across all 47 body screw interfaces and six opposed wheel axle
pairs. They measured thread engagement, tip clearance, head seating, insert surrounds, metal interference and
new material against the assembly. Motion sampling covered nine positions per joint plus 49 combined neck
yaw/roll poses. All 188 servo attachment fixings and both PCB positions matched the baseline (before the 6 mm servo change above).

The regenerated CAD/MuJoCo model and motion references passed **107 tests, with 6 skipped**. A separate push-up
playback completed three supported repetitions. These are geometric and simulation results; they do not establish
the printed parts' physical strength or screw retention.

## Rebuild and focused measurements

Use this robot's `.venv/bin/python` for CAD (OCP 7); the root CAD runtime generates the standard hardware STEP
files locally. From this robot folder, run:

```bash
.venv/bin/python export_parts.py
.venv/bin/python export_mujoco.py
cd mico-mujoco
../../../.venv/bin/python -m mico.model_builder
../../../.venv/bin/python -m pytest -q
```

Regenerate the scripted motion references after a model hash change; `scripts/*_reference.py --save` provides
the respective playback generators.

`analysis/verify_din84.py --baseline out_din84/baseline/robot.pkl --motion` measures the changed fixing interfaces
and added mounting material, including the preserved servo fixings and PCB positions. It does not invoke the
design-check runners. Results are generated under `out_din84/`. Full design checks remain opt-in (3–5 minutes).
