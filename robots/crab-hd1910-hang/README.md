# Crab HD-1910, hanging hips

A fork of `robots/crab-hd1910` (2026-10-20, the user: a separate build so the original stays). What differs is below;
the rest of this README is the original's, with its numbers where this fork's are not given.

## This fork (2026-10-20, revised 2026-10-21)

- **Hanging hips** (the user chose concept D for all four legs, `analysis/hang_hip.py`): each leg's yaw servo rides in
  its coxa under the body, its horn bolted under a printed boss under the bottom plate (4 x M2 from inside the body, a
  driver hole at the axis for the horn's centre screw; since 2026-10-22 the boss carries a yaw bearing, 17 x 23 x 4 (6703) since 2026-10-23,
  below). The coxa is one printed part, the **tray** (`coxa_bracket`): on the case's horn face (2 x TP 2 x 6 into its
  far-end corner holes, their heads sunk 5.2 mm), narrow round the case
  (25 mm) and as wide as the hip-lift yoke (41.6 mm) only at its outer end, where the yoke's two flat-topped arms run
  out to the hip-lift servo's horn and disc. No slot and no cover (2026-10-21, the user: simpler and narrower, the
  cover held nothing): the hub's cable comes down outside the tray's edge, 21-22 mm from the yaw axis, into the
  socket on its side; the plugs are open.
- **Legs** (2026-10-21, the user: a longer coxa, and the middle legs further out and forward, centred on
  the shell): coxa 55 mm (40 before), the middle yaw axes at x +10, y 48 (-4.4, 38 before), the
  rear ones at -53, 29. The middle legs' cable comes down behind the hip, 25 deg toward the body's middle, clear of the
  arms. Ranges, swept against every other part: yaw LM -0.675..0.425 (-39 to +24 deg; forward, the calf meets the
  standing forearm, `analysis/mid_yaw_blocker.py`), LR -0.125..1.5; hip lift -0.85..1.475 (LM) and -0.85..1.575 (LR);
  knees -2.725..1.775.
- **Body**: the shell a crab's outline, widest at x +25 (`analysis/crab_body_concept.py`), 170 x 128 x 58 mm. Between
  the plates (2026-10-21, the user): Hiwonder's 2S 2200 mAh pack (69.5 x 37 x 19 mm, 105 g, its own protection board,
  so no fuse) at the back, its leads out of its front end; the hub (28 x 52 mm of 2.0 mm perfboard) in front of it with its six
  sockets three to a side edge, each limb's cable leaving toward it (`analysis/body_layout.py`); the battery strap's
  slots round the pack's front part, 14.7 mm or more from every hip tray (`analysis/strap_vs_hips.py`). The plates'
  windows are symmetric about the mid-plane.
- **Arms**: as in the original, without the shoulder's cover over the roll servo's plugs (`SHOULDER_COVER`) and with
  the shoulder's yaw plate trimmed to the horn's disc and the neck. Standing pose (2026-10-21, the user posed it in
  Studio: elbows out, the claws on the floor): the search targets J0 -43, J1 -55, J2 +2.3, J3 -87 deg
  (`ARM_STYLE = "target"`) and found -40, -57, +10, -84; the claws touch down at x 193, y 77.
- **Claw flipped** (2026-10-21, `CLAW_FLIP`): the moving jaw (the finger, on the claw servo's horn) on the palm's
  -z side, below the fixed jaw; both jaws mirrored about the palm's
  mid-plane, the claw servo's plug on its top socket (the finger's rear arm now passes the bottom one), the wrist's
  cable over the palm's bar to it. The claw stands on the finger's tip cap (`CLAW_TOE`; the MJCF's ?F_claw_pad geom),
  pressed shut against the fixed jaw; J4's axis is reversed with it, so 0 is still closed and the left claw opens at
  negative angles (the tasks' convention).
- **Colours** (2026-10-21, the user's pick of `analysis/colour_variants.py`'s variants, number 4): Bambu PLA Basic Red
  for the shell, the limb brackets, the claws and the rear covers; Black for the limbs' side plates, the body plates
  and the visor; the TPU parts black (`C` in `cad/crab_hd1910.py`, `docs/bom.md` line 20). Until then the shell and
  side plates were off-white, never chosen.
- **Arm ranges** (2026-10-21; `analysis/arm_range.py` sweeps a joint a whole turn and names what touches): the roll J1
  -4.75..1.4 rad (-272..+80 deg; it was -1.5: no part stops it a whole turn round);
  the wrist J3 -2.075..1.45 (-119..+83 deg): the palm's rear cover starts at the claw servo's near end (reaching on to
  the wrist, it met the forearm's cover at -110 deg), the top end the palm against the middle leg's calf, standing.
- **Numbers** (2026-10-21, the claw flipped): 1135 g, static torque against the 6 V rating 27 % on all six supports and
  55 % on a tripod (the arm roll, LF/RF J1). With the arms raised as in walk-claws-up, the centre of mass stands 27.7 mm
  inside the four feet (2.1 in the original); lifting a middle foot still leaves it 29 mm outside the other three.
- **Cables**: hub to the hanging hips 105 (middle) and 131 mm (rear), the hips' chains 147 and 124, the wrist to the
  claw 78. The arm's roll to elbow needs 163 mm with J1's whole range (the CAD's estimate: half the range's arc at
  14 mm from the roll axis, 43 mm of slack): past Feetech's 150, a longer lead or a crossing nearer the axis; the user
  (2026-10-21) doubts it needs more than 150, to be measured on the real cable.
- **Rounding**: as the original's, except the face's top edge, left sharp: it runs on into the dome's past the
  colours' seam, and a fillet stopping at the seam left a step in the print.
- **Checks** (2026-10-21, rounded build before the claw's flip): every check passes but spec-mjcf, where the body's MuJoCo mesh differs from the
  CAD by 0.47-0.60 mm at two points on the dome (the masses, inertias, joints and collision shapes match); not traced
  yet.
- **Training** (2026-10-21, the flipped claw; runs crab-hang2-*, one seed each): walking and standing
  still, walking with the arms raised (pose B), the swing and the crab dance, all with no falls; rough ground (curves
  right at full speed); a 6-9 cm step (not learned: it stands still).
  - **Transitions**: the walk, claws-up walk, dance and swing fine-tuned (-tr tasks) to start in the other posture as
    well. Studio's skills mode hands over between them with no scripted bridge (robot.toml): 3-12 deg of body tilt
    standing, the arms over in 0.2-0.3 s; from a walk it stops first, 8-14 deg.
  - **Get-up**: smooth from the start (getup-smooth, getup-smooth-wide) never learned to rise from its back. The plain
    getup fine-tuned on getup-smooth-wide (crab-hang2-getup-smooth-ft-s0) rises from every start in 1.2-1.8 s, but
    turns over about as fast as the plain one (peak 9-11 rad/s).
  - **Barrel roll and backflip** (2026-10-21): the policies trained on the kinematic roll reference never turned past
    a side: nothing in that reference tips the body over, and a robogym bug started every standing episode at the
    reference's end (fixed: `[reference] home_at_start`). A staged scripted controller in robogym's own physics
    (`analysis/flip_search.py`, a cross-entropy search over each quarter turn's poses; `flip_replay.py` films and saves
    the result) turns the crab over both ways: a clean barrel roll in 3.2 s, but only flung (peak spin 8 rad/s, the
    body thrown to 162 mm); a backflip in 1.1 s, or slowly in 4.6 s (spin under ~5 rad/s). Held under 4 rad/s the roll
    cannot even tip onto its side. The energy barrier agrees (`flip_energy.py`, the lowest centre of mass through each
    turn): the roll must lift it 82 mm above standing folded (0.91 J), the backflip 54 mm (0.60 J). The slow backflip is
    the robot's `[references.backflip]` (task backflip-ref, acting around the reference: a zero policy flips 4 of 4
    and stands in 3).

- **Printing with less support** (2026-10-22, the user: eliminate as many support requirements as possible without
  changing the design substantially). Measured by slicing every part in Bambu Studio (the P1S, PLA Basic, 0.20 mm
  Standard, tree supports on; `analysis/print_slice.py`, pictures of where the support goes from
  `print_slice_pictures.py`): the robot needed 222 g of support, 109 g now (the rounded build, 2026-10-22), from three changes:
  (Correction, later on 2026-10-22: these grams counted the slicer's de-retractions, the filament pushed back into
  the nozzle where the next feature starts, as support whenever they followed a support line. On the small parts
  that was most of it, e.g. the coxa 0.54 g, not 1.48; the counters skip them now. The robot's totals are still to
  be sliced again.)
  - the bottom plate's four hip bosses are rings of their own (`?M/?R_hip_spacer`, 1.5 mm), clamped between plate and
    yaw horn by the horn's screws: the plate prints flat on its underside, 11 g of support to none, 92 to 58 minutes
    (it had printed standing on its 2 mm edge);
  - every yoke's horn ring and rear-disc boss is a ring of its own (`J*_ring_horn`, 2 mm; `J*_ring_disc`, 6 mm), on the
    same screws, the arms plain plates: on the arms' inner faces their undersides printed on tall support trees. Calf
    blades 9.4 to 1.1 g each, middle coxas 4.5 to 0.4, finger jaws 6.6 to 3.0, palm shells 17.5 to 10.2, upper arms
    3.6 to 2.6; the 28 rings print flat with none. Nothing moves: the same joint stack, cable path and screws;
  - the shell prints laid on its face plate (Bambu Studio's "lay on face"), not standing on its nose: 92 to 58 g of
    support, 5.2 to 4 hours. The printability check tries only the six axis-aligned orientations and still reports it
    nose up (`analysis/print_orient.py` finds the face plate).
  Not done (each reshapes a visible part): the shell's top flattened (8-12 mm off the top for 5300-2000 mm2 of support,
  against 4045 on its face, and the Pi stack's headroom goes), the palm's neck bridging 37 mm between its side plates,
  the jaws' roots narrowing steeply under the yoke. The computed mass rises 1137 -> 1148 g: the rings count as solid PLA,
  as parts of the arms they took the arms' infill factor.

- **Legs simplified, yaw bearings** (2026-10-22, the user, after going through the legs' parts for the first build):
  - **Rings back on the arms** (`CRAB_RINGS=1` still prints them apart): fewer separate parts. Except on the coxa:
    with its horn arm straight on the horn, its rear-disc boss was the only one left, and it printed on a tree of
    support, so it is a ring of its own again (`J1_ring_disc`, printed flat), and the rear arm has no centre hole (the
    ring's clears the disc's screw head). The horn arm's centre hole is a teardrop pointing up as the coxa prints
    (on its top face), and the hip-lift's screw holes are turned 22.5 deg (`J1_ROT`; the horn fitted on its spline
    to match, the servo's zero set in software), so the tip points midway between two screws, 45 deg from each.
    The screw holes stay round (2.2 mm, they bridge). The calf blade the same (the user, 2026-10-22): its rear-disc
    boss a ring of its own (`J2_ring_disc`), the rear arm without a centre hole, the horn arm's a teardrop, the knee's
    screw pattern turned 22.5 deg (`J2_ROT`). It prints standing on its toe's stub, the knee up (`FORCED_UP` "-y"),
    as Bambu Studio's auto-orient sets it and the user prints it (2026-10-22), so its teardrop points along the calf
    toward the knee (between two screws still, 90 deg from where it pointed lying). Lying on its inner face it took
    3.0 g of support and 41 min against 2.6 g and 46 min standing, on a 100 x 42 mm footprint instead of the stub's 7 x
    6 mm (a brim helps it stand). Where the arms meet the blade, its first sections enclose their tails (r 6) 0.3 mm
    every way, near square (42.2 x 12.6, r 0.5), then taper to its rounded middle: r 6.6 tails on its r 5.8 corners
    stood out of them, a faceted bump.
  - **Thigh's front plate** only across the two cases' far ends (y 15-35), 4 x M2 x 5 into their far-end corner
    holes, their heads sunk 0.9 mm in a slot per pair (the folded calf passes 0.55 mm over the lower pair, -131 to -156 deg): the four screws
    by the shafts are gone. Their heads were what the coxa's and calf's horn arms stood 2.2 mm off the horn for, so
    both arms now sit straight on their horns (3.2 mm there, M2 x 6), no ring or boss on that side, the coxa 41.6 mm
    wide (43.4). The thigh's horn face moves 0.9 mm along J1 to stay centred; the foot stays where it was.
  - **A 17 x 23 x 4 bearing (6703 / 61703) at each hanging hip's yaw** (2026-10-23, the user: stocked in the EU, 10 for
    EUR 9.82 on Amazon.de; it replaced the 16 x 22 x 4, cheap only from China. 1 mm more bore and outside, the same
    width, measured against the 16 x 22 x 4 build (`out/pictures/hip_bearing_6703.png`): the hip boss 17 mm, its wall
    outside the horn screws' holes 1.4 mm (0.9); the coxa's seat 23 mm, its thinnest wall beside the case 1.08 mm
    (1.61), the seat's floor cone 2.2 mm deep to stay 42 deg off vertical; the legs where they were; 1159 g. A bore
    under 16 mm cannot be used: the boss carries the horn's 4 screws, whose holes reach 7.1 mm out.) Before: a 16 x 22
    x 4 (SMR2216-ZZ; as Harambot's and XGO-Duck's on the same
    servo): standing, the leg puts about 0.21 N m of bending on the yaw servo's output (76 mm lever, 2.8 N a foot;
    an estimate), which now goes through the bearing into the body. Its inner ring is pressed on the hip boss
    (`?M/?R_hip_boss`, 6.35 mm, the old spacer's place, 16 mm under a shoulder), its outer ring into a seat in the
    coxa, whose floor is a cone so it prints without support. The coxa is a block over the case up to its top face,
    flush with the bearing's (it prints on it); it holds the case by its 2 far-end corner holes (M2 x 12), as the
    two by the shaft lie under the seat, and the bearing carries the bending. The horn's 4 screws are M2 x 10 with
    their heads sunk 0.9 mm into the bottom plate. The legs hang 4.85 mm lower; the standing arm was solved again
    for it (J0 -42, J1 -55, J2 +7.5, J3 -83 deg) and stands on all six supports, the worst servo at 26 % of its 6 V
    rating. 1165 g. Sliced in Bambu Studio (2026-10-22, counted without the de-retractions): the coxa, its ring, the
    thigh plate and the hip boss print with no support; the calf blade 1.8 g.
  - **Thigh rear cover** (the user, 2026-10-22): its skin only over the cases' far ends (15-35 mm, as the front plate
    on the other face), where its 4 screws are, so nothing of it hangs past them or under the coxa's and calf's arms
    (it had reached on round both discs, 0.6 mm from the turning arms, held only by those screws). Its lips run on
    past the skin over the plugs in use, 0.3 mm clear of their latches: along the top edge over both servos' top
    sockets (the jumper), along the bottom over the hip-lift's bottom one (the chain from the body); the knee's bottom
    socket is empty and has none. The plugs' latches are under the lips: the cover comes off (4 screws) to unplug.
    **Print it with support off**: its only support was 0.04 g in the two screw pockets (their floors 1.8 mm over the
    bed, 4.4 mm wide), which the printer bridges. The heads stay sunk: the folded calf's rear arm passes 0.85 mm over
    the lower pair (on the surface they would hit it by 0.95 mm). Countersunk screws in 45 deg seats (as XGO-Duck's
    M2 x 6 throughout) would make it support-free by design; the fastener check would first need countersunk heads.
- **Arms as the legs** (2026-10-22, the user):
  - **Forearm plates** as the thigh's: the front plate across the two cases' far ends (15-35 mm), 4 x M2 x 5 sunk 0.9 mm
    in a slot per pair; the short rear cover, black, with its lips on to all four sockets, as every one is in use here
    (the chain in at the elbow's top socket, the jumper along the bottom, the claw's cable out at the wrist's top one).
    The front plates are 0.3 mm taller than before (22.6), the thigh's too: under a slot's edge 0.8 mm was left.
  - **Upper arm's elbow yoke** as the calf's: the horn arm straight on the horn (3.2 mm, M2 x 6) with a teardrop centre
    hole, the rear-disc boss a ring of its own (`J2_ring_disc`), the rear arm with no centre hole, the elbow's screws
    turned 22.5 deg. The forearm's horn face moves 0.9 mm along the elbow axis to stay centred; the standing arm was
    solved again (`CRAB_RESOLVE`).
  - **Smoother joints**: the upper arm's cross bar is a 3.6 x 10 stadium, its arms' tails round its two ends (a 3 x 10
    box stood out of them), within 10.6 mm of the roll horn as the box was: the elbow servo's case turns 14.1 mm round
    J2 between the arms, and a round bar (r 4.2 at 11.5) stopped the elbow at +-17 deg (2026-10-23). Its flange and the
    ring round the horn screws are one cylinder (r 11.3) out to the bar. The 2.4 mm hub
    under the flange stays while the shoulder's plate has screw heads by the roll horn (0.55 mm proud, 11 mm out): it
    goes with the shoulder's redesign. The palm's wrist bar is whole and round (r 3.3, the tails r 3.6, as big as the
    room between the wrist servo's case corners and the finger's arms allows) and its neck a loft flaring from the bar
    to the claw servo's plate (a 12 mm box on a half-cut 5.4 mm bar). The coxa's arms end flush with its 2 mm plate
    (their r 1.5 root left a nub 1 mm under it). 1157 g.

- **Arm bearings and a compact shoulder** (2026-10-23, the user):
  - **A 6703 at the arm's yaw and at its roll**, as at the hips: at the yaw the inner ring on the shoulder bracket's
    boss under the horn (a snug fit, slid on), the outer ring pressed into a seat ring under the bottom plate, part of
    the plate; at the roll the inner ring on the upper arm's boss past the roll horn, the outer ring in a seat ring on
    the bracket's horn-face plate. 8 bearings a robot.
  - **The shoulder bracket** is one U: a hub under the yaw horn sitting on the roll servo (1.1 mm over its case, 0.3
    over its top plug, which stands 0.8 proud), its outline a round end (r 14) and two straight sides on the plates'
    outer faces, the plates (3 mm on the horn face, 2 on the rear) running up into it flush at the case's far end, 2 x M2
    each into its far-end corner holes (M2 x 6 and x 5). The yaw horn's 4 screws are M2 x 12, their heads sunk 1 mm,
    put in before the roll servo. The roll
    axis is 21.5 mm under the yaw horn again, as before the bearings (the first bearing build had lowered it 4.4 mm
    to run the yaw cable under the hub, leaving 8.4 mm of empty space, and cut a notch in the hub for it).
  - **The yaw cable** leaves the bottom plate behind the yaw axis (18 mm out, 128 deg round from straight ahead, in a
    slit open to the plate's edge, 0.9 mm clear of the seat's tongue), so over the yaw it comes down past the roll
    servo's near end or behind its rear face, never over the hub. Its free span drops on a 3.5 mm turn into a loop 17.5
    mm out under the yaw seat's tongue, turns in on 2.4 mm and down on 3 mm into a slot in the hub's rim beyond the
    case's near end (a 4.4 mm notch over a 2.6 mm keyhole with a 2 mm neck the cable is pressed through: the tie
    point), then runs down the case's near end and behind its rear face to the top socket. The span is checked at 24
    yaws over the declared range (-2.75 to 0.7 rad): 13.7 to 41.5 mm long (16.3 standing), at least 1.25 mm clear of
    the bracket, the roll servo and the body's seat; its 25 mm of extra length counted in the cable (128 mm, the 150
    mm one). In the model the
    body's piece ends under the tongue and the shoulder's piece starts there, so the sweep no longer stops the yaw
    on a cable piece turning into the tongue (it had cut the yaw's high end to -0.45 rad). The arm yaws -2.225 to
    -0.075 rad (the palm meets the middle leg's calf, the claw the other arm's forearm), -2.125 to -0.1 in build 9.
  - **Cable openings** (check 12, 2026-10-23, the user: no plug passes a 3.6 mm hole): every hole a cable is laid
    through runs into an opening its plug passes, or is a slit open to an edge (the top plate's holes into the plugs'
    openings, the bottom plate's to its edge, the legs' openings 12 x 6).
  - **The elbow's travel**: the forearm's rear cover's lip over the elbow servo's socket on the incoming chain's side
    met that cable as the elbow bent back, stopping it at -0.65 rad. The lips are cut back where the chain swings past
    over ELBOW_KEEP (-1.55 to 1.65 rad: the barrel roll's reference bends the elbow to -1.48, the roll's to -1.25);
    the elbow now reaches -1.55 to +1.625 rad (the claw meets the other arm's roll servo).

- **The bottom plate as one part** (2026-10-23, the user): the four hip bosses and the arms' two yaw seats are part of
  it, and it prints upside down, its top face on the bed (the bosses and seats up, no support). For that its top face is
  flat: the hub board stands on two bought M2.5 x 5 + 6 mm brass standoffs (the user's GeeekPi kit) with their studs
  through the plate and a nut under it, not on printed bosses; the face bracket, a print of its own, is held by two
  M2 x 5 up through the plate into its foot (it was recorded as printed with the plate, and held by nothing). The yaw
  bearings' inner rings slide on their bosses (16.95 mm, a snug fit: 0 to 0.1 mm on the P1S) and the outer rings are
  pressed in, so neither press goes through the balls; `analysis/fit_coupon.py` prints one seat and one boss to test
  the fits before the plate (56 x 30 x 8.3 mm). The arms' seats no longer need a tongue: the yaw servos' far-end screws
  are M2 x 5 through the plate again.
- **The battery without a strap** (2026-10-23, the user: no strap in the BOM, and its slots had ended up round the
  pack's front end since the battery moved back; centred they would pass 0.7 mm from the rear hips' yaw bearings): its
  printed stops hold it front and back, with side arms 8 mm along it (the front one on +y only, the XT30 pair lies on
  -y), and a 5 mm EVA foam pad under the top plate presses it down (4 mm between pack and plate). The strap's slots are
  gone.
- **Bed faces chamfered** (2026-10-23, the user: the edges the rounding leaves sharp on the face a part prints standing
  on did not fit the rest): the shoulder bracket's far end, on which it prints, chamfered 0.8 mm at 45 deg
  (`bed_chamfer`, a cut: OpenCascade's own chamfer would not take the outline). The coxa's top face is still sharp:
  its arms stand 0.5 mm proud of the plate's sides in short edges a chamfer turns into slivers, and with the sides
  flush the union drops an arm; it needs the coxa's top built as one outline first.

- **The bevelled face** (2026-10-23, the user's pick of three concepts, `out/pictures/face_concepts_overview.png`, C): the
  face's flat meets the dome in a 4 mm bevel (the inside 3.4, so the wall keeps 1.2), the black part an 88 x 38 mm
  cushion (a superellipse, exponent 3) instead of the rectangle; the eyes and the mics 3 mm lower (the bevel took the
  room over the eyes, and the eye module then met the mics), the camera where it was (3 mm lower its board ran into the
  face bracket's foot). The face still leans back 20 deg.
  The same day, the user: the bevel all round was a little much, so the top half stays C and the bottom half is B
  (the rolled concept): the crease is a 9 mm round all round, with C's 4 mm bevel cut back in over the top half and
  narrowing out across the middle of the sides. (B's round was 10 mm: at 10 it touches 3.99 mm back at the top, where
  the 4 mm bevel then left sliver faces; the inside's bevel is the outside's moved a wall in, so the wall keeps 1.2.)
  The shell's boolean takes ~90 s cut this way, so its result is kept in `out/cad_cache/` by the two bodies' geometry.
- **Three screw lengths** (2026-10-23, the user: as few as the design allows): M2 x 6 (117), x 10 (32), x 12 (64), from
  five (x5 to x12). A horn's or disc's screw may reach only 2.4-2.95 mm into its thread, so each length serves a
  0.55 mm band of grip: the palm's and finger's horn screws' heads are sunk 1.8 mm (x8 to x6), the shoulders' 3 mm (x12
  to x10); the case screws, which take any reach over 3 mm, are x6 through the plates (the servos' own self-tapping
  screws, if they are 6 mm) and x12 through the rear covers and the coxas; the face bracket's holes run through its
  foot. Every screw and its reach: `docs/bom.md`, section 2.
- **Print files checked** (2026-10-27, the user: the STLs had gaps, folds and a dome 3.8 % thin, and no check looked at
  them): check 13 (`checks/printfiles.py`) holds every STL in `out/print/stl` to its part (closed, its volume within
  0.5 % of a fine mesh, its size turned as it prints, on the bed, in the build volume), and the export reads each file
  back as it writes it (`parts.json`'s "faults"). Fixed for it: the print meshes at an absolute 0.02 mm, put at the
  STL's float32 precision before they are merged (the upper arm's fold was that rounding); the calf blade's straight
  start a prism (a loft through a repeated section folded there); the palm rear cover's cable notch left out where the
  cable only touches it (kind-boyd's patch: the mesher dropped that face). The rounding now also rolls back a fillet
  whose part no longer meshes closed. The 23 October print set's arms (`~/Downloads/crab_leg_test_prints`) had a
  31 mm seam open in the palm rear covers: print the arms from the regenerated set (`out/pictures/print_gaps_2026-10-23.png`
  shows the legs' 0.38 mm gaps, at the teardrop holes' tips).
- **Three screw types, one shop** (2026-10-26, the user: minischrauben.com): TP 2 x 6 thread-forming screws for
  plastics in all 84 servo case corner holes, DIN 84 slotted cheese heads M2 x 6 (69) and x 10 (60) into the horns',
  rear discs' and printed threads; no x 12 left. The rear covers' and the coxas' case screws went from x 12 to the TP x 6,
  their heads down counterbores to 2 mm off the case (the thigh's and forearm's jumper dipping 0.8 mm lower under the
  upper ones); the rear-disc screws from x 12 to x 10, their heads sunk 1.8 mm into the yoke's rear arm (the rings stay
  printed apart). The TP screw is in the checks' library catalogue (`checks/fasteners.py`). Every check passes, and the
  leg-assembly sweep reaches every screw on the bench; DIN 912 machine screws pass too (`CRAB_MACHINE=iso4762`), not
  bought. `CRAB_SCREWS=old` builds the set before. What, where and from which shop: `docs/bom.md`, section 2.
- **Leg assembly, step by step** (2026-10-24, the user: validate the room for securing and screwing every part):
  `analysis/leg_assembly.py [LM LR]` puts a middle and a rear leg together in 31 steps (the thigh with the calf and the
  hip on the bench, joined, hung on the bare bottom plate), checks each part's path in for collisions and sweeps a
  precision screwdriver (blade 3 mm, handle 15 mm across: estimates) along every screw, each horn's supplied M2.5 centre
  screw included, then tries every screw and plug again with the rest of the body built. It writes
  `out/assembly/leg_<leg>.html`, an animation to turn and step through; `analysis/leg_service_views.py` draws what a
  driver sees once the body is built (`out/assembly/service_<leg>.png`: straight down the yaw horn's screws with and
  without the top plate, and sections with the blade drawn to where it stops). Found: every path is clear and all 29
  screws of each leg take a 60 mm blade, the tightest 1.3 mm round it (the thigh's rear plate). The order matters: the
  plugs go into the thigh's servos before its rear plate; a yoke's horn centre screw goes in last, through the arm's
  centre hole (fitted first, its head, 0.8 mm proud of the horn, catches the arm as the yoke slides on); the yaw horn's
  goes in through the bearing before the hip is hung; the rear discs ship on the servos, screwed. The thigh's three
  plugs unplug (they pull 10.5 mm clear of their pins) but cannot leave the gap under the yokes' rear arms, so changing
  one of those cables means sliding a yoke off (the user, 2026-10-24: accepted for now).
- **A leg off without taking the body apart** (2026-10-25, the user: the leg's horn screws reachable with the top plate
  on, the shell's posts moved). Before, the top plate covered the yaw horn's screws (a driver stopped 22 mm up: 3 of 4
  on a middle leg, all 4 on a rear one) and the shell's screws, which go up through the top plate into its posts, could
  only be driven from between the plates. Now: a dia 17 hole in the top plate over each hanging hip (the plate's windows
  placed round it); the rear hips' yaw horn screws turned 23.4 deg (holes 45/135/225/315), clear of the bus adapter over
  them (the rear yaw horn then sits 11 teeth, 158.4 deg, round its spline from the front ones' arrangement: line its
  holes up with the plate's with the leg straight out, then set the zero in software; the HD-1910's 360 deg magnetic
  encoder has no end stop); the shell's posts at (32, +-44) and (-28, +-37), each with a dia 4.5 hole under it in the
  bottom plate for the screw and a driver from below (the front pair had stood straight over the middle legs' coxas,
  the rear pair's holes ran into the rear hips' cable slots). With the shell off, every yaw horn screw and centre screw
  of all four hanging hips takes a straight 60 mm driver, and the shell's four screws do from below with everything on.
  Left as it is: a rear leg's coxa screw 0, into the yaw servo, sits 0.24 mm under the bottom plate's edge (it turns,
  but comes out only with the hip off the plate).
# The original's README


The 22-joint crab on Feetech HD-1910-C001 servos (XL330 outline, 25T front horn and a Ø16 rear disc). Started
2026-10-16 from A4's layout (`robots/crab-a4`), with three changes:
- the printed parts are kept minimally complex;
- the cables daisy-chain servo to servo;
- every joint is a two-sided U-yoke (horn and rear disc, no bearings), each limb centred on the joint above it.

Pollen's Microduck (printed coverage, cabling) is the model; open-source Microduck clones (fanhao375/microduck-replica
runs 15 HD-1910s) are a secondary reference. The servo's numbers and the trained comparison are in
`robots/crab-bot/docs/servo_hd1910.md`.

## State

**Draft 2 (2026-10-17), the checklist:** `cad/crab_hd1910.py` builds the whole robot with the shared electronics
set: every servo (from Feetech's drawing), board (makers' STEP files where they exist), cable, plug, screw, insert and
printed part at its real size and mass, the joints, a standing pose (`analysis/home.json`), the MJCF and stance tests in
MuJoCo (all supports, and each tripod), and the printed parts' edges rounded (`cad/rounding.py`). Run it from the
repository root: `.venv/bin/python robots/crab-hd1910-hang/cad/crab_hd1910.py` (`out/summary.json`, `out/pictures/`), then
`.venv/bin/python -m checks.run robots/crab-hd1910-hang --quick`. Build times (measured on the Mac): about
2.6 minutes with the rounding cached, plus up to 90 s for each changed part (6 rounded at a time since 2026-10-27,
`CRAB_ROUND_JOBS`; 4 before); 4.2 minutes for a change to two parts (2026-10-27), then 3.1 for the full checks. A part
whose shape is the same but whose neighbours changed (new screws, say) keeps its rounding once they are checked against
it (2026-10-27: a change of screw heads had re-rounded all 30 parts, 14 minutes); every part rounded afresh about 15
minutes; `CRAB_ROUND=0` skips the rounding (1.9 minutes). The rounding keeps
a fillet only if it adds no tiny face, sliver, opening or round hole and puts no material into a neighbouring part; a
part that comes out with a wall thinned below the printer's two lines is rolled back to before the fillet that did it
(found by bisection over the saved steps), which is banned.

- **Checklist** (2026-10-18, the rounded build): every check passes: spec and MJCF 1:1, motion (each joint over its
  range against the whole robot), interference, centre of mass, geometry, edges, printability, fasteners, holes, fits,
  attachment, cables and part models (every bought part from its maker's STEP, a reliable third party's, or a drawing
  after a recorded search). The edge check runs the repository's "reference" rule (the user, 2026-10-18: what
  well-built reference robots' printed parts pass; `analysis/reference_edges.py` measured Microduck's, and this crab has
  fewer sharp edges of every kind). The rounding still aims at the strict rule: of the edges it targets it rounds what it can
  without a sliver, an opening, a new round hole, material in a neighbour or a wall under the printer's two lines
  (`analysis/sharp_edges.py` lists what is left).
- **Mass** 1152 g with the Pi 3 A+ (2026-10-19, the arm revision below). The robot 281 x 249 x 138 standing, the body
  171 x 128 x 58. The user, 2026-10-18:
  the electronics stay as they are, and 1.15 kg is acceptable as long as the robot can still move (below).
- **Torque**, static in MuJoCo against the 6 V rating (0.29 N m): 24 % standing on all six supports (the arm roll), 44 %
  on a tripod (the elbow).
- **Arms** (2026-10-19, the user: too long, held out forward, the shoulder too complex and too low):
  - **Yaw servos turned round** (`ARM_YAW`): the horn at the front of the case, 15 mm further forward (x 62), in the same
    footprint, and 41 mm out like the middle legs (37 before).
  - **Roll axis higher**: 21.5 mm under the yaw horn (27 before). The upper arm's yoke begins 7 mm out along the roll
    axis, so only its round flange turns under the body; at the end of the roll the yoke clears the shell by 1.4 mm
    (measured).
  - **Shoulder**: one L-shaped part (the plate under the yaw horn, a neck over the roll servo, a plate on its horn face)
    and a flat cover over its plugs. The drum is gone: the elbow's cable crosses the roll joint in a free loop just under
    the axis.
  - **Upper arm**: a round flange on the roll horn, a ring, and a cross bar in two halves (the horn's screws reached
    through the ring), then the yoke. It is 26 mm long (23.5 before), so the forearm's end swings clear of the bar.
  - **Claw**: 71 mm from the claw axis to the tips (88 before), 110 from the wrist (the Mini's share of its body
    length).
  - **Palm**: a flat cover; the wrist cable runs open along the palm's rear side.
  - **Standing pose**: folded in front of the body. The search weighs closeness, the moment arms and the roll, and
    keeps the arms 10 mm off the mid-plane. The claw tips stand 104 mm ahead of the body (157 before; the Mini
    60). The forearm, two cases end to end, is what keeps them from coming closer.
- **Claws** (2026-10-19, the pincer shape the user chose): two slender jaws, 71 mm
  from the claw axis to their tips, whose flat grip faces open into a V-shaped window and meet at the tips. Each grip
  face carries a ribbed TPU 90A strip that slides into a T-slot (closed at the jaw's root) and is stopped by the TPU cap
  pushed onto the jaw's barbed stub, as the legs' toes are; the fixed jaw's cap, with a 3.6 mm sole, is the claw's
  walking toe (the Bumpon is gone). The strip's sliding fit (0.15 mm a side) is an estimate to set with a test print.
- **Walking** (`gym/robots/crab-hd1910.toml`: BAM's measured HD-1910 model at 6 V, randomised supply, gain and
  friction; walk-v4 on one GPU, 4,096 worlds, 1,500 iterations, 147 M steps, 20 minutes; evaluated over
  8 worlds a command, 20 s each). These runs are of the design before the arm revision: it needs a new run. Run
  `crab-hd1910-walk-v4-claw-s1` (51abde7b5fc85a51): no falls;
  forward 0.17 m/s (94 % of the command), backward 0.11 (80 %), sideways 0.09 either way (98-105 %), turning 0.92-0.94
  rad/s (92-94 %); the hardest-worked servo, the right arm's roll, at 80 % of its rating (RMS), the highest peak 84 % of
  stall, the fastest joint at 98 % of its no-load speed. The claws are longer than before and the arms work harder: the
  same test with the earlier, shorter claws (`crab-hd1910-walk-v4-pad-s0`) put the worst servo at 69 %. One seed and a
  short run: policies to look at (Studio's Policies tab), not to put on the robot yet.
- **Ranges** (each left joint swept against every other part, `summary.json` safe_range, also the MJCF's): body yaws
  LM -0.5..0.25, LR -0.1..1.475; hip lifts -1.375..1.325 (LM) and -1.375..1.1 (LR); knees -2.725..1.775; arm yaw
  -1.65..0.3 (inward the two palms meet, outward a palm meets the middle leg's calf), roll -1.475..1.375, elbow
  -1.325..1.625, wrist -1.875..1.625, claw -1.575..0. The legs touch at the knees when
  two neighbours swing toward each other by about 0.25 rad each.
- **Holder F**: a 2 mm plate on a servo pair's horn faces (8 x M2 into the corner holes) and one rear shell on its rear
  faces (a 1.2 mm skin over the plugs and cables, lips down over the cases' edges as far as each joint's crossing cable
  allows, bosses into the far-end corner holes); each two-sided joint is crossed round its boss, the arm roll in a
  free loop under its axis (Arms, above). The body plates are trimmed to the shell's cavity all round; each body servo's rear disc and both
  plugs share one opening in the top plate.
- **Cables**: every servo cable is drawn from the hub to the last servo, bends at 1 x its diameter or more where fixed
  and 4 x where it flexes. The arm's roll-to-elbow cable needs 162 mm, more than Feetech's 150: a longer cable or a
  splice.
- **Robot Studio**: `robot.toml` registers the assembly; `.venv/bin/python -m tools.export_parts robots/crab-hd1910-hang`
  after a build gives it the parts' colours and the exploded view.
- **Feet**: each leg ends in a printed Bambu TPU 90A toe pushed onto a barbed PLA stub (`analysis/foot_concepts.py`,
  concept B, chosen 2026-10-17); printed apart from the external spool. The claws
  walk on their fixed jaws' TPU tip caps (Claws, above).
- **Boards**: the bus adapter on three of its four holes (a part on its board leaves no room for the fourth screw's head;
  that corner rests on its boss).
- **Printing** (`analysis/printability_review.py`, `analysis/support_animation.py`): every part fits the P1S and
  prints with walls of 0.8 mm or more, but the check stands several parts on 4-44 mm2 of bed (it picks the least
  support); on a stable face the yokes need 3-17 cm2 of support each, and the dome about 180 cm2, all inside its roof
  (about 160 g and 4.5 h more as grid support, an estimate; tree support less). The thinnest spots (0.80-0.95 mm): the
  bosses at every rear disc, the rear shells' and covers' skins at their filleted edges.
- **Open**: the strips' sliding fit (a test print); the bosses' 0.9 mm walls (a larger boss); the eye module's clips; the
  arm's roll-to-elbow cable (162 mm, Feetech's is 150: a longer cable or a splice).
  - **Yaw cable**: the body's cable comes down through the shoulder's slot on its outer side. With the arm yawed
    straight out (near 0) it lies over the horn-face plate; the cable is drawn only in the standing pose, so no check
    sees this. Coming down on the inner side instead would avoid it.
  - **A new walking run** for the revised arms. The computer is the Pi 3 A+
  (the user, 2026-10-19; `CRAB_PI=Zero` still draws the Zero); the wiring bench (`cad/wiring_bench.py`) still draws
  a Zero with its bonnet.

The concept sketches (2026-10-16) that came before it: `concepts/sketch.py` draws one leg, one arm and the whole robot in two styles (`concepts/out/`):

- **A, plates and U-yokes:**
  - flat 3 mm yokes;
  - a servo pair held by two 2 mm side plates on its horn faces (inside the horns' 3 mm);
  - servos exposed.
- **B, Microduck-style shells:**
  - each servo pair in one rounded case (two halves in practice);
  - thicker, rounder yokes;
  - servos enclosed, cables inside.

The two share one skeleton:
- **Leg:**
  - coxa: a C-bracket under the body servo, round the hip-lift servo;
  - thigh: the hip-lift and knee servos side by side, 30 mm apart, both hanging below their axes;
  - calf: a U-yoke, bridge 44 mm out, then a blade to the foot.
- **Arm:**
  - shoulder: a cradle for the roll servo;
  - upper arm: two U-yokes (roll, elbow);
  - forearm: the elbow and wrist servos as a pair;
  - palm: a U-yoke round the wrist that holds the claw servo;
  - finger: a U-yoke round the claw servo; the fixed jaw and the finger both lie on the centre line.

Daisy chains, one per limb from the bus:
- **Leg:** body servo → (loops across the yaw and the hip lift) → hip-lift servo → a short jumper → knee servo.
- **Arm:** body servo → roll servo → elbow → wrist → claw.

Each cable crosses a joint in a short loop near its axis.

Open, for the user:
- the style;
- the servo model (Feetech publishes only a drawing).

## Electronics

The crab shares one electronics set with Mico (`parts/ELECTRONICS.md`, 2026-10-16). In short:
- the Waveshare Bus Servo Adapter (A) on the Pi's serial pins;
- a passive hub of six 2.0 mm sockets;
- a Hiwonder 2S Li-ion pack with its own protection board, and a software cut-off (since 2026-10-19; no fuse);
- a Hobbywing UBEC for the Pi;
- a Pi 3 A+ with a proto bonnet, carrying the IMU and amplifier.

Where to find it:
- `docs/bom.md`: the crab's purchase list with checked listings.
- `electronics.json`: the wiring and parts for Robot Studio's Electronics tab (`robot.toml` registers the crab).
- `cad/wiring_bench.py`: every board laid flat with every wire. Run it from the repository root:
  `.venv/bin/python robots/crab-hd1910-hang/cad/wiring_bench.py`. It writes `out/wiring_bench/` (STEP, GLB, top views,
  the hub, the bonnet and how the bonnet plugs onto the Pi).

## Testing

As A4's README "Testing": a fast check per edit, per-part checks per batch, the full checklist only at milestones,
one heavy job at a time.
