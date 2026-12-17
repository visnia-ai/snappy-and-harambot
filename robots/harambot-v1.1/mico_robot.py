"""Harambot robot monkey, parametric CAD on OpenCascade.

Line-by-line port of the "MicoRobot" custom feature in Onshape (FeatureScript MCP Workspace,
Feature Studio 1). Every part is made from primitives, booleans, transforms and fillets in the same
order as the FeatureScript, so this file is the full construction history, not a dumb STEP import.

World frame: +X = robot's left, -Y = forward, +Z = up, ground at Z = 0. Units: mm.
Every joint actuator is a Feetech HD-1910-C001 (TTL serial bus, coreless, metal gears, dual
shaft), the official Feetech STEP model next to this file: 20 x 34 x 23 mm (26 with the 16 mm drive horn), shaft
9.5 mm from the top end, idler horn on the back. (It shares the ROBOTIS XL330's envelope, holes and frame.)
Each joint gets a pair of coincident mate frames ("J<bus id> servo" on the servo body, "J<bus id> horn" on the
horn), the equivalent of Onshape mate connectors.

OpenCascade is the geometry kernel (occ.py, through kernel.py: FreeCAD's Part API on the OCP bindings; this code was
first written for FreeCAD, which it no longer needs). MicoRobot().run() builds the parts in memory,
export_mujoco.py / export_parts.py write them out for the simulation and Harambot Studio (../studio/, run from mico-mujoco/), which is
where the robot is viewed. Run everything from this folder with `uv run python ...`.
"""
import math
import os
import sys


HD1910 = "HD-1910-C001"  # Feetech, every joint

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # exec(open(...).read()) has no __file__: run it from this folder
    HERE = os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from kernel import Matrix, Part, Vector  # noqa: E402  (FreeCAD or OpenCascade: kernel.py)
import fasteners as fl  # noqa: E402  (standard screws, nuts and inserts)
import din84_hardware as dh  # noqa: E402  (the non-servo screw catalogue)

# Stance and shoulder width: each leg sits LEG_OUT further out than the original FeatureScript layout and each
# arm ARM_OUT (outside the shoulder-pitch servo), so hip roll and shoulder roll can move without the legs
# touching each other or the arms touching the legs (checks/: motion check).
LEG_OUT = 22  # (the legs below the hip roll: the hip bracket's plate B clears the roll case beside it as the leg rolls)
ARM_OUT = 34  # (the hands clear the thighs and shins beside them as the legs roll and yaw)
# The hip-roll servos slide along their own axis (same joint axis, so the same kinematics) to sit centred under the
# hip-yaw axis (negative: backward), so the leg's load goes straight up the yaw axis.
HIP_ROLL_FWD = -6.8
# Hip yaw: a servo under each side of the pelvis (horn down, its length front to back) turns the whole leg (pelvis ->
# yaw -> roll -> pitch), so the robot can turn on the spot. The hip-roll servo stands upright under it (roll axis
# front to back near its top, at HIP_ROLL_Z), in one U bracket screwed to the yaw horn and to all four corner holes
# of both its faces. As Mico v2's hip yaw2rol bracket, the U bracket turns in a bearing round the yaw drive horn: the
# outer race is pressed into the yaw case's cradle, the inner race onto a 17 mm boss on the bracket's top plate that
# reaches up to the horn face and is screwed to it, so the leg's load and bending go into the pelvis. As on Mico v2,
# the hip-pitch servo sits beside the roll servo, outboard, not under it, its case
# on the thigh: one L-shaped hip bracket joins the roll drive horn to the pitch drive horn. The upper body (torso,
# arms, neck, head) is built in its old place and then lifted by HIP_YAW_LIFT onto the yaw servos (MicoRobot.run).
HIP_X = 17  # hip-yaw and hip-roll axes x (mirrored for the right leg): the two yaw cases 14 mm apart
# Leg heights, from the ankle up (since 2026-10-21): the ankle, knee and hip-pitch axes one above the other in the
# design pose (a straight leg). The thigh is the hip-pitch and knee cases end to end (THIGH_ALONG, below); SHANK is the
# shortest that keeps the knee's range: it folds 122 deg forward and 121 deg back before the ankle case's screw heads
# meet the knee case's (42 mm: 116 / 115 deg). The knee case standing up the thigh keeps out of the shin's way, so
# the shank is 44 mm where the L thigh (knee case level, behind the knee horn) needed 54 for less fold.
ANKLE_Z = 33  # ankle axis z: the ankle case's near end (13.8 mm swing radius) clears the foot's floor at any ankle angle
SHANK = 44.0  # knee axis over the ankle axis (the ankle case's top end 10 mm under the knee case's near end)
THIGH_GAP = 1.0  # between the hip-pitch and knee cases' far ends
THIGH_ALONG = 24.5 + THIGH_GAP + 24.5  # hip-pitch horn down its case, the gap, up the knee case to its horn
KNEE_Y, KNEE_Z = 0.0, ANKLE_Z + SHANK  # knee axis
# Hip-pitch axis (y = 0) and hip-roll axis z: level (2026-10-27), so the hip bracket's two bosses, on the roll and
# pitch drive horns, sit at one height. (They were 4.42 mm apart: the pitch case's top end level with the top of the
# roll drive horn.) The legs keep their length and the feet the ground, so the body sits 4.42 mm lower on them.
HIP_PITCH_Z = KNEE_Z + THIGH_ALONG
HIP_ROLL_Z = HIP_PITCH_Z
HIP_YAW_BOSS = 5.0  # the bracket's boss from the yaw horn face to its top plate (bearing, shoulder, 1 mm clear of the cradle)
# Yaw horn face on the boss over the bracket's 4 mm top plate on the roll case; the upper body is drawn for a hip-roll
# axis at z 140 (yaw horn face at 158.5) and lifted onto it.
HIP_YAW_LIFT = 19.5 + HIP_YAW_BOSS + HIP_ROLL_Z - 140
HIP_YAW_Y = 5.3  # hip-yaw axis y
# Hip-roll bearing (as the XGO-Duck's hips): the hip bracket turns in a 17x23x4 bearing right outside the roll drive
# horn, on a 17 mm boss of the bracket; its outer race is pressed into the hip-yaw bracket's front plate. The leg's
# side loads and bending go into the yaw bracket, not through the roll servo's output shaft. (The horn's own disc
# can't take the bearing: Feetech's STEP has a 17.3 mm lip at its face.)
BEARING_ID, BEARING_OD, BEARING_W = 17.0, 23.0, 4.0  # 6703; HD-1910 servos and joint axes unchanged
BEARING_SIZE = "%gx%gx%g" % (BEARING_ID, BEARING_OD, BEARING_W)
BEARING_RACES_R = (9.65, 10.35)  # simplified race envelopes; internal ball/cage geometry is not reproduced
BEARING_LIP_R = 10.0  # outer-race abutment opening: clears inner race and the horn's 8.66 mm rim radius
BEARING_SHOULDER_R = 9.35  # 18.7 mm shoulder, within NTN 6703's 18.6..18.8 mm shaft abutment range
BEARING_MASS_G = 4.0  # NTN 6703 catalogue reference; replace with measured purchased-bearing mass
# Hip pitch and knee turn in the same bearings (MicoRobot.bearing), so the thigh's drive horn faces stand THIGH_X
# out (leg x, see leg()): the hip bracket's plate B, 8.9 mm off the pitch horn over its bearing, stays where it was
# on the bare horn, clear of the roll case beside it as the leg rolls.
THIGH_X = 20
# The thigh is a straight bar of the two cases end to end (seen from the side, since 2026-10-21; Mico v2's was an L):
# the hip-pitch case hangs from its horn, the knee case stands on the knee horn under it, far ends THIGH_GAP apart.
# Against the L, the hip swings 23 deg further back (114 deg) and 13 deg less forward (141 deg: the knee horn's screw
# heads reach the torso shell).
THIGH_PLATE_T = 2.0  # the thigh's bearing plate on the cases' drive faces (its rings round the horns stand 7 mm)
SHIN_T = 3 + BEARING_W  # the shin's one thickness: the ankle case's drive face out past the ankle bearing's far face
THIGH_HP_DIR = (0.0, 1.0)  # the hip-pitch case's top end (y, z): up, the case below its horn
THIGH_KN_DIR = (0.0, -1.0)  # the knee case's top end: down, the case above its horn
# Foot (the ankle servo stands upright on the shin, as on Mico v2, its near end over the foot's floor: ANKLE_Z above).
SOLE_T = 4.2  # separate TPU 95A sole below the rigid foot's floor, split from the finished outline
SOLE_MOUNTS = ((36.0, -24.0), (54.0, -24.0), (36.0, 26.0), (54.0, 26.0))  # left foot; mirror x for right
SOLE_BOSS_R = 4.0
SOLE_BOSS_T = 6.0  # local rigid thickness above the sole, including a 1 mm roof over the insert pocket
SOLE_INSERT_DEPTH = 5.0  # ruthex RX-M2x4: 4 mm insert + 1 mm blind-hole clearance
SOLE_WASHER_SEAT = 2.55  # washer underside / screw head seat; DIN 84 head clears the floor by 1.25 mm
SOLE_WASHER_T = 0.35  # bd_warehouse ISO 7089 M2 model: 2.2 x 5 mm, maximum thickness of nominal 0.3 mm washer
SOLE_RECESS_R = 2.8  # 5.6 mm pocket for the washer and cap head, open to the underside
SOLE_SCREW_L = 6.0
FOOT_R = 14.0  # the footprint's corner radius
FOOT_TOP_R = 5.0  # the foot block's top edges at the toe and heel
FOOT_RIM_R = 2.5  # ... along its sides and over the cheeks
FOOT_BOTTOM_R = 3.0  # the foot block's bottom edges
FOOT_CHEEK_FILLET = 5.0  # where the foot's cheeks curve into its top
# Bolt-on ankle cheek (2026-11-23): the outer cheek, on the idler horn, is a separate part, so the foot goes onto the
# ankle servo without spreading its cheeks (the one-piece foot snapped there in assembly). It is cut off the finished
# foot at CHEEK_SPLIT_Z and has a flange reaching CHEEK_FLANGE_W inward along the floor, on a pad of the foot, held
# besides the four idler-horn screws by one TP 2x6 thread-forming screw in the middle (y 0), hidden under the sole: it
# goes up from the foot's underside (head in a counterbore above the sole), through the pad, into a 1.6 mm pilot in the
# flat flange (no boss, no insert, so the flange stays thin: the user, 2026-11-23). Remove the sole to reach it.
CHEEK_SPLIT_Z = SOLE_T + 6.0  # 10.2: the pad's top and the cheek's seat
CHEEK_FLANGE_T = 4.3  # CHEEK_PILOT + a 1 mm roof over it (5.5 with an insert before)
CHEEK_FLANGE_W = 10.0  # from the cheek's horn face inward (8 before the user's resize; the case's back face is 3 mm in, well above it)
CHEEK_FLANGE_HW = 12.0  # the flange's and the pad's half-width fore and aft (18 before, the cheek's base half-width)
CHEEK_SCREW_X = 4.0  # the screw's axis, inward from the horn face (y 0)
CHEEK_SCREW_L = 6  # TP 2x6, as in the servo cases (DIN 84 M2x10, then M2x6 into an insert, before)
CHEEK_SCREW_SEAT = CHEEK_SPLIT_Z - 3.0  # 7.2: the head's seat; 3 mm of pad clamped, 3 mm of thread in the flange
CHEEK_PILOT = 3.3  # the screw's pilot up into the flange: its tip 0.3 mm short of the end
# Neck opening of the head: swept from the head centre (edges square to the shell) round an axis 25 deg behind
# the bottom pole. Its half-angle in degrees every 15 deg round that axis, from the robot's left (+x) through the
# front: the envelope of the neck bracket, the neck-yaw servo and the head yaw bracket (the parts that move against
# the head, pitch moves the head with them) over all neck yaw x roll combinations within JOINT_LIMITS (17 x 11
# poses), mirrored left/right, widened over +-15 deg and padded 3 deg (~3 mm), then opened up wherever it
# changed by more than 8 deg per 15 deg step (the rim spline then stays within 1.8 deg of the outline).
# Neck: pitch at the bottom (on the neck mount between the shoulder-pitch servos), so the whole neck and head nod about it, then yaw, then roll in
# the head. Heights before the hip-yaw lift. The head sits 18 mm higher than when pitch turned about its centre (282),
# so it clears the torso as it swings, and NECK_RAISE more: the neck mount's base then clears the heads of the screws
# into the shoulder-pitch cases under it (pan heads up to z 199.4) with room for the driver. Since 2026-11-04 15 mm more:
# the neck mount's arms are 15 mm taller, so above the shoulder-pitch cases (z 199.5) they stand clear and take a
# cable slit each (NECK_MOUNT_SLIT_*).
NECK_RAISE = 18.0  # mm, the whole neck and head (3.0 before 2026-11-04)
NECK_PITCH_Z = 225.5 + NECK_RAISE  # neck-pitch axis (y = 0): its case's far end stands on the neck mount
NECK_MOUNT_T = 3.0  # mm, the neck mount's arms (on the shoulder-pitch cases' back faces) and base
NECK_MOUNT_BOTTOM_Z = 188.0  # before HIP_YAW_LIFT: 2.6 mm above the shoulder socket openings' top at z 185.4
# A slit through each neck-mount arm just above the shoulder-pitch case (its top at z 199.5, the case screws' pan heads
# at 199.4): the TTL bus leads from the shoulder-pitch servos pass through into the U under the neck-pitch servo,
# and out of its open front or back up to J51's sockets. Sized like the neck-yaw slits: the nominal 8 x 4.6 mm plug
# (latch included) passes end first with 1 mm / 0.7 mm to spare.
NECK_MOUNT_SLIT_Z = 201.0  # bottom of the slit, before HIP_YAW_LIFT
NECK_MOUNT_SLIT_H = 6.0
NECK_MOUNT_SLIT_Y = (-6.0, 4.0)  # fore/aft: 10 mm, between the case screws at y +-8 (2 mm clear of their holes)
NECK_MOUNT_SLIT_R = 1.0
NECK_MOUNT_BACK_Y = 12.0  # the mount's back face above NECK_MOUNT_BACK_Z (y 10 below, beside the chest wall)
NECK_MOUNT_BACK_Z = 200.0  # before HIP_YAW_LIFT: 2 mm over the chest wall's top (z 198)
# The side tabs on the neck-pitch case faces (2026-11-04; 5.5 mm tall before) stop short of the neck bracket at every
# pitch angle, so the mount never limits neck pitch. Full thickness (x +-11.5..17, under the bracket's arms at
# x +-14.5..18) they reach 13 mm under the pitch axis: the arms' round foot is r 12 about the axis and their sides
# never come lower than that below the axis within +-90 deg. (A thinner skin that ran 3.5 mm higher inside the arms,
# between the J51 socket and its horn, was removed on 2026-11-04 at the user's request.)
NECK_MOUNT_TAB_TOP = 13.0  # mm under the neck-pitch axis: the full-thickness tab's top
NECK_YAW_Z = 272 + NECK_RAISE  # neck-yaw horn face (axis x = 0, y = -12)
NECK_YAW_CABLE_SLIT_W = 10.0  # fore/aft opening: nominal 8 mm AMP CT plug plus 1 mm each side
NECK_YAW_CABLE_SLIT_H = 6.0  # nominal 4.6 mm plug including latch, plus 0.7 mm above/below
NECK_YAW_CABLE_SLIT_R = 1.0  # rounded corners in the neck bracket's side arms
NECK_YAW_CABLE_SLIT_ROOF = 1.5  # material below the unchanged 3 mm yaw-servo mounting plate
# Slits through that 3 mm plate right under J50 (2026-11-04): one per side, centred on the bus sockets' fore/aft
# position, from the idler-hub opening (J50's idler horn is left off) out to the arm's inner face.
NECK_YAW_PLATE_SLIT_W = 10.0  # fore/aft: the nominal 8 mm plug plus 1 mm each side
NECK_YAW_PLATE_SLIT_X = (5.0, 13.5)  # |x| from inside the hub opening to 1 mm short of the side arm (keeps the
                                     # arm's R3 top edge: its rounding needs CORNER_WALL to the slit)
NECK_YAW_PLATE_SLIT_R = 1.0  # rounded corners (vertical edges)
HEAD_Z = 300 + NECK_RAISE  # head centre (x = 0, y = -12)
HEAD_YAW_CABLE_SLIT_W = 6.6  # across the head yaw bracket's 24 mm column: the 4.6 mm plug side plus 1 mm each side
HEAD_YAW_CABLE_SLIT_H = 10.0  # up the column: the 8 mm plug side plus 1 mm each side
HEAD_YAW_CABLE_SLIT_R = 2.5  # rounded corners (1.0 before 2026-12-13); the plug's corners still clear them by 0.38 mm
HEAD_YAW_CABLE_SLIT_MOUTH_R = 1.0  # both mouths rounded all round, so the build's corner pass leaves them alone
# 2026-12-13, the head yaw bracket's column snapped in use: 4 mm fore/aft (y 1.5..5.5) carried the whole head 36 mm
# above the plate. It is 8 mm now, grown forward only (its back face stays flush with the plate's back edge); its
# front face stays 1.6 mm off the J50 horn screw head at y -6. Every face that meets a servo, a horn or a screw (plate,
# U, screw seats, horn pockets) is unchanged, and the bracket keeps its bounding box, so the head's neck opening too.
HEAD_YAW_COLUMN_FRONT = -2.5  # y of the column's front face (1.5 before)
HEAD_YAW_FOOT_R = 1.0  # fillet where the column's front meets the plate (0.6 mm to the J50 horn screw head)
HEAD_YAW_TOP_R = 4.0  # fillets where the column meets the U's base, front and back
# It prints lying on its +x side (no supports): the plate and the column run out to the U's +x face (x 17), and the
# one gusset in front of the column runs from x 9.6 (1.7 mm beside the J50 horn screw heads) out to that face too.
HEAD_YAW_SIDE_X = 17.0  # x of the face it prints on: the U's +x side, now also the plate's, column's and gusset's
HEAD_YAW_RIB_X = 9.6  # the gusset's inner face
HEAD_YAW_RIB_Y = -11.0  # how far forward the gussets reach along the plate
HEAD_YAW_RIB_H = 20.0  # how high they reach up the column's front
# 2026-10-20, head shell 53..56 -> 57..60: the front three (forward-down) opened from 53, 46, 53 to 55 so the neck-yaw case clears
# the bigger shell over the full yaw range (each neck joint alone, padded 3 deg as above; the rest still covers it).
NECK_OPEN_PROFILE = [74, 74, 74, 66, 61, 55, 55, 55, 61, 66, 74, 74, 74, 72, 64, 56, 48, 40, 32, 40, 48, 56, 64, 72]

# Joint limits in radians, MuJoCo names and servo sign convention (+ = the horn turns positively about its axis
# relative to the case). The single source for the FreeCAD assembly, the motion check and the simulation.
# Each joint is collision-free against the parts that can't move out of its way (checks/ motion check, each joint alone
# from the design pose), minus ~0.1 rad. Parts of another limb that can (CLEARANCE_LIMBS) are kept clear by the
# clearance policy instead.
JOINT_LIMITS = {
    "left_hip_yaw": (-1.4, 1.4), "right_hip_yaw": (-1.4, 1.4),  # no fixed part within +-1.5 (only the other leg and the arm)
    "left_hip_roll": (-0.28, 0.27), "right_hip_roll": (-0.27, 0.28),  # hip bracket vs own roll case (-0.38), body frame (+0.37)
    # Leg joints from the straight-leg design pose (since 2026-10-21; the L thigh's zero had the knee bent 39 deg):
    "left_hip_pitch": (-2.2, 1.9), "right_hip_pitch": (-1.9, 2.2),  # shin vs the closed torso front (-2.24, 2026-11-20; was -2.35 with the shin recesses), ankle case vs body frame (+1.99)
    "left_knee": (-2.0, 2.0), "right_knee": (-2.0, 2.0),  # ankle case screws vs knee case screws (-2.13, +2.11)
    "left_ankle": (-1.75, 1.75), "right_ankle": (-1.75, 1.75),  # foot vs shin (-1.85, +1.87)
    "left_shoulder_pitch": (-3.1, 3.1), "right_shoulder_pitch": (-3.1, 3.1),  # free all round
    "left_shoulder_roll": (-0.6, 3.0), "right_shoulder_roll": (-3.0, 0.6),  # inward: forearm vs body frame (-0.70)
    "left_elbow": (-2.2, 2.2), "right_elbow": (-2.2, 2.2),  # hand vs shoulder-roll case (2.30)
    "neck_yaw": (-2.25, 2.25), "neck_pitch": (-0.96, 1.065), "neck_roll": (-0.6, 0.6),  # pitch 2026-11-04: 61 deg forward / 55 back, >= 0.5 mm to the torso over every yaw x roll (the right ear meets the shell / backpack next)
    # (2.36), the deep back over the power board (-0.80) and the chest (1.14), head yaw bracket (0.70)
}

# Clearance policy: the limbs move in each other's way within JOINT_LIMITS (a leg rolling out into its hand, the feet
# into each other, an arm rolling in onto the thigh), so their links are kept CLEARANCE_MM apart instead: by contacts
# between their guard boxes in the simulation, and on the robot by mico-mujoco/mico/clearance.py, which holds back a
# joint whose target would bring two of them closer. Reaching further with one limb then needs the other out of the
# way first. Every pair of links on two different limbs is guarded, except the two arms (out of each other's reach).
CLEARANCE_LIMBS = {
    "left arm": ["Upper arm L", "Forearm L"], "right arm": ["Upper arm R", "Forearm R"],
    "left leg": ["Hip yaw L", "Hip yoke L", "Thigh L", "Shin L", "Foot L"],
    "right leg": ["Hip yaw R", "Hip yoke R", "Thigh R", "Shin R", "Foot R"],
}
CLEARANCE_SKIP = {("left arm", "right arm")}
CLEARANCE_MM = 2.5  # covers the screw heads and horns the guard boxes leave out (export_mujoco.guard_boxes)


def clearance_pairs():
    """(link, link) pairs the clearance policy keeps apart (FreeCAD link names)."""
    limbs = list(CLEARANCE_LIMBS)
    return [(a, b) for i, la in enumerate(limbs) for lb in limbs[i + 1:] if (la, lb) not in CLEARANCE_SKIP
            for a in CLEARANCE_LIMBS[la] for b in CLEARANCE_LIMBS[lb]]


# Bought / non-printed parts by name prefix (everything else is printed in PLA).
BOUGHT_PREFIXES = ("Servo ", "Horn ", "Bearing ", "Battery", "Compute board", "Compute bonnet", "Power board",
                   "Camera", "ToF", "Nose (tinted PC", "IMU", "Waveshare ", "Screw ",
                   "Insert ", "Nut ", "Washer ", "Microphone", "Cable ", "Plug ")
GRAPHIC_PREFIXES = ()
# The HD-1910-C001 drawn by the repository's tools/drawn_parts.py (2026-12-16) in the frame and with the fourteen
# solids of Feetech's STEP (github.com/ftservo/ftservo-wiki, docs/en/products/models/hd-1910-c001, revision 20260902,
# which carries no licence to pass it on and is no longer kept here; gear teeth, splines and ribs left out): shaft on
# its Z axis, case x +-10, y -24.5..9.5, z -19.5..3.5 (plus the idler bearing hub), drive horn (16 mm disc, 17.3 mm
# over its rim) out to z = 6.5, idler horn back to z = -22.5. Each horn's centre screw stands proud of it: 0.8 mm
# on the drive side, 0.4 mm on the idler side.
SERVO_STEP = os.path.join(HERE, "Feetech HD-1910-C001 (drawn).step")
SERVO_HORN_FACE_Z = 6.5
SERVO_HORN_SCREW_PROUD = {"drive": 0.8, "idler": 0.4}
SERVO_FAR_END = -24.9  # case y of the far end in the STEP: a rib stands 0.4 mm past the nominal -24.5
HORN_CLEAR_R = 8.95  # clearance radius round a horn that turns in a printed part (the horn's rim is r 8.66)
HUB_SKIN = 0.4  # skin left over an idler-hub pocket in the pelvis plate (two 0.2 mm layers)
# IMU: Adafruit 4754 BNO085 breakout, official Adafruit STEP (github.com/adafruit/Adafruit_CAD_Parts).
# STEP frame: PCB 25.4 x 22.86 x 1.57 mm in x 0..25.4, y 0..22.86, z 0..1.57, parts on +z (tallest: the
# STEMMA QT connectors, z = 4.53); four 2.5 mm holes 2.54 mm in from the corners; BNO085 chip centre (12.7, 12.24).
IMU_STEP = os.path.join(HERE, "BNO085 STEMMA QT 4754.step")
IMU_HOLES = [(2.54, 2.54), (22.86, 2.54), (2.54, 20.32), (22.86, 20.32)]
IMU_SIZE = (25.4, 22.86)
IMU_PCB_T = 1.57
IMU_STANDOFF = 3.0
IMU_BOSS_R = 3.0
IMU_CHEST_Z = 166.0  # board bottom before HIP_YAW_LIFT; 3 mm above the pelvis plate
IMU_CHIP_CENTER = (12.7, 12.2, 2.2)  # nominal chip reference in the maker STEP's board frame
CHEST_FRONT_Y = 10.5
# Waveshare Bus Servo Adapter (A), drawn by tools/drawn_parts.py in the frame of Waveshare's STEP, shared with the crabs.
# PCB x 0..42, y 0..33, z -1.6..0; solder pins reach z=-3.6, components z=11.
BUS_STEP = os.path.join(HERE, "..", "crab-bot", "vendor", "drawn", "waveshare-bus-servo-adapter-a.step")
BUS_HOLES = ((2.5, 2.5), (39.5, 2.5), (2.5, 30.5), (39.5, 30.5))
BUS_SIZE = (42.0, 33.0)
BUS_PCB_T = 1.6
BUS_BACK_Y = -35.0  # planar PCB underside inside the belly; the components face inward (+Y)
BUS_BOSS_R = 3.0
BUS_BOTTOM_Z = 171.0  # landscape PCB's y=0 edge, before HIP_YAW_LIFT; clears the front shell lug
BUS_TIE_X = (-26.0, 26.0)
BUS_TIE_Z = 187.0
BUS_TIE_SIZE = (5.0, 5.0)  # Y x Z tunnel, crossing each side eye along X; the outer skin stays closed. Widened
# from 1.8 mm (the user, 2026-11-20) toward the belly, its back face kept, for three 18 AWG leads at up to 2.3 mm
# OD each (an estimate for PVC or silicone hook-up wire; two side by side, two high: four fit) or a tie
BUS_TIE_BACK_Y = BUS_BACK_Y + 0.2  # the tunnel's inner (+Y) face, as before: 2.8 mm of eye behind it
TORSO_TIE_EYES = (("front", 30.0, 205.0),  # (kind, a, b) before HIP_YAW_LIFT, mirrored: front at |x|, z;
                  ("side", -12.0, 212.0), ("side", 24.0, 212.0))  # side at y, z (above the shoulder servos)
BUS_MASS_G = 9.0  # estimate, inherited from crab-hd1910; weigh the actual board before final mass validation
# Compute: Raspberry Pi 3 Model A+ with an Adafruit Perma-Proto Bonnet Mini (3203) on its GPIO header. Neither maker
# publishes a STEP (searched 2026-10-20: Raspberry Pi's product documents, Adafruit_CAD_Parts, KiCad libraries).
# - Pi 3 A+ since 2026-12-16: PI3A_STEP, drawn from RP-008330 (below) by the repository's tools/drawn_parts.py, in
#   this frame: 12 solids, the CSI socket with its ribbon slot, the radio module's can. From 2026-11-04 until then it
#   was a GrabCAD model, which cannot be redistributed. The 2x20 header's pins are cut at its 2.5 mm base, where the
#   bonnet's socket takes over; the microSD card is drawn 2.5 mm past the left edge.
# - Raspberry Pi's mechanical drawing RP-008330 (2019-01-23). Frame: PCB x 0..65, y 0..56, z 0..PI_T,
#   parts on +z, corner radius 3; four 2.75 mm holes 3.5 mm in from the corners. Connectors as drawn (centre, height
#   over the PCB): HDMI x 32 (6.5), micro USB x 10.6, CSI x 45 (5.5) and the audio jack x 53.5 (6.0, its barrel
#   3.4 mm past the edge) along y = 0; DSI y 28 (5.5) on the left edge; USB-A y 31.5 (7.0, 2.6 mm past the right
#   edge); 2x20 header centred (32.5, 52.5), pins 8.5 tall. Estimates (not on the drawing): PCB 1.4 thick, micro
#   USB 3.0 and SoC 1.2 tall, the microSD socket under the left edge (y 22..34) with the card 2.5 mm past it.
# - Bonnet: Adafruit's board file (github.com/adafruit/Adafruit-Perma-Proto-Bonnet-PCB): 65 x 30 x 1.5 (Adafruit's
#   product page), corner radius 3, four 2.8 mm holes on a 58 x 23 grid, its 2x20 socket (8.5 tall) on the hole line,
#   so on the Pi it covers y 26..56 and its two header-side holes sit over the Pi's. It stands on the Pi's header base
#   (2.5 mm): underside BONNET_Z over the Pi's PCB bottom. Its proto grid of 1 mm holes is not drawn.
PI_T = 1.4
PI3A_STEP = os.path.join(HERE, "Raspberry Pi 3 Model A+ (drawn).step")
PI_HOLE_D = 2.75
PI_HOLES = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]  # the last two also take the bonnet
BONNET_Z = PI_T + 2.5 + 8.5
BONNET_T = 1.5
# The Pi carrier's lower part (2026-11-04): the feet to the Pi's lower holes, 4 mm wide, are PI_LOW_RING_T thick at the
# ring (a DIN 84 M2x6 through them and the PCB still takes the whole nut under it) and the arm's 3.5 mm up to
# PI_LOW_HEAD_R from the hole; the lower tabs lie in the carrier's plane, PI_LOW_TAB_OUT outboard of the arms.
PI_LOW_RING_T = 2.5  # mm (1.5 before)
PI_LOW_HEAD_R = 3.2  # mm: the M2 head (dk 3.8) has 1.3 mm round it
PI_LOW_TAB_OUT = 4.0  # mm from the arm's centre line
PI_LOW_TAB_Y = 12.0  # board y of the lower tabs (the arms' feet)
PI_BAR_Y = 55.4  # board y of the carrier's top bar's lower side: 0.55 mm past the header (y 54.85)
PI_BAR_GUSSET = 10.0  # mm along the bar from each post over which it rises to the post's full height
BONNET_HOLE_D = 2.8
BONNET_Y = 26.0  # the bonnet's y = 0 edge on the Pi
BONNET_HOLES = [(3.5, 3.5), (61.5, 3.5), (3.5, 26.5), (61.5, 26.5)]
# Audio: official Adafruit STEP (github.com/adafruit/Adafruit_CAD_Parts); the PCB lies in z 0..t, parts on +z.
# Mic: Adafruit 6049 ICS-43434 I2S MEMS microphone: PCB 16.51 x 12.70 x 1.5, holes 2.5 mm; bottom-port mic, its
# sound port is the 1 mm hole through the PCB at MIC_PORT, so the PCB's back faces the outside.
MIC_STEP = os.path.join(HERE, "ICS-43434 I2S MEMS Microphone 6049.step")
MIC_HOLES = [(2.54, 10.16), (13.97, 10.16)]
MIC_PORT = (8.26, 7.82)
MIC_T = 1.5525  # highest PCB bearing face in the vendor STEP (1.5 mm board plus solder mask)
MIC_BACK = 0.07  # opposite-face copper extends this far below the vendor PCB datum
MIC_FLARE = 0.7  # mic pocket wall flare in the ear (0.7 = 55 deg from the pocket floor)
# Front Pi (2026-11-04): on the front wall of the head, on shell posts as the rear Pi was. Pi frame: local x = the
# robot's +x, local y up the board (GPIO and bonnet at the top), local z = the component side, forward and up toward
# the face; the board leans back PI_TILT from upright so its top edge tucks in front of the roll servo, and its CSI
# socket is low, just above the camera. Found by a search over tilt/position against the neck's yaw x roll sweep,
# the camera and the shell: analysis/verify_front_pi.py measures them on the CAD.
PI_CORNER = (-32.5, -31.0, -20.0)  # from the head centre: the PCB underside at its (0, 0) corner (bottom right)
PI_TILT = 25.5  # deg the board leans back from upright
NECK_ROLL_Y = 29.0  # rear driven attachment; the roll-axis line x=5, z=HEAD_Z+25 is retained
HF_RING_R = (37.0, 42.5)  # head frame "D" radii round the head centre (shell inside: 46.8 at its back face)
HF_WEB_R = 6.0  # radius of the concave arcs blending the head frame's hub into the top of its ring
HF_STEM_R = 9.0  # radius of the concave arcs blending the hub down into the head frame's bar (waist 10.6 mm)
HF_LUG_DEG =(90.0, 0.0, 180.0)  # its three shell fixings, degrees from +x toward +z: the side two on the bar through the centre, 14.6 deg above the neck opening
CAMERA_STEP = os.path.join(HERE, "..", "crab-bot", "vendor", "drawn", "camera-module-3-wide.step")
CAMERA_NAME = "Camera Raspberry Pi Camera Module 3 Wide (nose)"
CAMERA_LENS_AT = (14.4, 12.5, -8.805)  # maker STEP, lens looks along local -z
CAMERA_HOLES = ((2.0, 2.0), (14.5, 2.0), (2.0, 23.0), (14.5, 23.0))
CAMERA_LENS_R = 60.3  # real lens 0.3 mm proud of the flush black surround; mounting heads stay inside the wall
CAMERA_PCB_BACK = 0.013
CAMERA_PCB_FRONT = -0.744
CSI_WIDTH, CSI_THICKNESS, CSI_LENGTH = 16.0, 0.2, 40.0  # 15-way, 1 mm pitch; thickness is an allocation; the route needs ~36

# Arm extensions beyond the original 118 mm shoulder-to-palm length (monkey proportions: arms longer than legs).
ARM_UPPER_EXT = 18
ARM_FORE_EXT = 18
# The palm block at the forearm's foot (before ARM_UPPER_EXT + ARM_FORE_EXT lowers it): x 50..85 (+ARM_OUT, the
# forearm edge to edge), y +-FOREARM_HW, z PALM_BOTTOM..PALM_TOP; every edge but the top ones PALM_R round.
PALM_BOTTOM, PALM_TOP, PALM_R = 72, 93, 3.0
PALM_PAD_T = 3.0  # separate solid TPU 95A contact layer, replacing the bottom 3 mm of the rigid palm
PALM_PAD_MOUNTS = ((96.0, -5.5), (107.0, -5.5), (96.0, 5.5), (107.0, 5.5))  # mirror x for right
PALM_PAD_SCREW_SEAT = 1.8  # 1.3 mm DIN 84 head + 0.5 mm floor clearance; 0.85 mm of TPU above the washer
PALM_PAD_INSERT_DEPTH = 5.5  # 6 mm under-head screw: 4 mm insert engagement and 0.7 mm tip clearance
PALM_PAD_RECESS_R = 2.8  # ISO 7089 M2 washer, plus 0.3 mm radial room
HORN_PLATE_T = 3.5  # mm, the arm, neck and head plates screwed to a horn: a DIN 84 M2x6 engages 2.5 mm without a counterbore
LIMB_ROOT_R = 8.0  # mm, the inside fillet where each plate of the forearm's and upper arm's U grows out of its base
FOREARM_EDGE_R = 1.2  # mm, every other edge of the forearm (its plates are 3 mm thick)
UA_COLLAR_Z = 190 - 49  # upper arm's collar bottom: its tabs' screw holes 3.5 mm above it
FOREARM_HW = 12.0  # mm, the forearm's half width (y), centred on the elbow axis: its plates' tops a half circle round it

C_SERVO = (0.12, 0.12, 0.14)
C_HORN = (0.72, 0.72, 0.75)
# HD-1910-C001 as it looks (Feetech's photo): black case and horns, silver horn screws, white bus sockets. The idler
# horn is drawn grey, so the drive side (black) can still be told apart.
C_HD_CASE = (0.05, 0.05, 0.06)
C_HORN_DRIVE = (0.05, 0.05, 0.06)
C_HORN_IDLER = (0.36, 0.36, 0.38)
C_HD_SOCKET = (0.93, 0.93, 0.90)
C_FRAME = (0.26, 0.27, 0.30)
C_FUR = (0.98, 0.80, 0.06)  # Marsupilami yellow
C_FUR_DARK = (0.45, 0.27, 0.12)
C_FOOT = (0.05, 0.05, 0.05)
C_BLACK = (0.05, 0.05, 0.05)  # black PLA Basic, as the feet
C_CREAM = (0.96, 0.89, 0.77)
C_EYE = (0.05, 0.05, 0.07)
C_RUBBER = (0.18, 0.16, 0.15)
C_BATT = (0.20, 0.22, 0.28)
BATT_CLEAR = 0.3  # mm, the battery strap's inner faces off the pack (it slides in sideways)
C_PCB = (0.07, 0.35, 0.22)
C_TPU = (0.30, 0.30, 0.32)
C_WHITE = (1.0, 1.0, 1.0)
C_NOSE = (0.30, 0.17, 0.10)
C_BLUSH = (0.98, 0.62, 0.62)
C_MUZZLE = (0.93, 0.74, 0.52)  # light tan, like the plush monkey's snout
C_GLOW = (1.0, 0.95, 0.86)
C_STEEL = (0.62, 0.63, 0.66)
C_BRASS = (0.78, 0.62, 0.25)

# Head shell: a sphere round the head centre. Inside radius 57 (was 53) since 2026-10-20, to make room for the Pi 3 A+
# and its bonnet. The face features keep their sizes and move out with the surface (HEAD_DR). A 2 mm wall was tried
# and dropped: in the fall FEM (analysis/fem_head_shell.py) it keeps ~15 % less margin than 3 mm, and neither survives
# a head-first fall with all the energy in the shell, because the shell hangs on its two forehead screws.
HEAD_R = 60.0  # outer radius
HEAD_WALL = 3.0
EYE_INLAY = 1.5  # mm, depth of the printed eye inlay in the shell
HEAD_DR = HEAD_R - 56.0  # how far the face features, ears and fixings moved out with the bigger shell

# Face layout (unit directions from the head centre).
VISOR_DIR = Vector(0, -0.98, -0.2)
EYE_X = 18  # mm, offset from the face centre to each eye centre
# Outlines swept into cutting cones (footprint_cone) are B-splines through this many points: smooth ovals need few,
# and every boolean on the cone slows down with its pole count.
OUTLINE_N = 36  # ovals and circles
OUTLINE_N_RECT = 60  # rounded rectangles (enough for their corner arcs)
# Backpack (2026-11-03): a black box in a window of the torso's back that holds the power board. Its thin partition
# wall (the box's front) separates the board from the body frame; the harnesses cross it through slits.
BP_WALL = 1.6  # side, floor, ceiling and lid walls
BP_PART_T = 1.2  # the thin partition toward the body frame
BP_PART_Y = 44.0  # partition front face; the cradle's back face is at y 36.3
BP_STANDOFF = 5.5  # partition rear face to the board's solder face (3 mm leads + 2.5 mm)
BP_COMP_H = 9.2  # component height over the board (the lying 1000 uF can, docs/hub_wiring.md)
BP_COMP_CLEAR = 1.5  # mm, tallest component to the lid
# The hub's five servo sockets (TE 292253-3, right-angle; docs/hub_layout.perfboard.json, columns 3 / 25): their
# plugs reach x +-30.6 and their cables leave outward, then turn forward past the board's edge to a side slit.
BP_PLUG_X = 30.6  # the plugs' outer ends
BP_PLUG_EXIT = 7.0  # cable exit room past a plug: 2 mm straight, a 3 mm bend, a 2 mm bundle (estimates)
BP_HALF_X = 39.0  # inner half-width: the plugs, their cable exits (to x 37.6) and 1.4 mm to spare
BP_BOTTOM_Z = 154.0  # 6 mm below the shell rim, balancing the top's projection past the curved back
BP_WINDOW_Z0 = 150.0  # the shell's window runs out through the rim
BP_CEIL_GAP_Z = 1.0  # the board's top edge to the inner ceiling
BP_CABLE_Z = 10.0  # cable room above that gap: the harnesses turn from their slits to the plugs and keep slack there
BP_FIT = 0.2  # mm, the shell window is this much bigger than the backpack on the sides and top
BP_R_OUT, BP_R_IN = 10.0, 8.4  # matching top and bottom corner radii (outer / inner)
BP_LID_FIX_INSET = 5.0  # screw centres from the outer side/top/bottom edges; posts stay inside the R10 outline
BP_LID_POST_R = 2.6  # 1 mm of material around each 3.2 mm insert pilot
# (x0, x1, z0, z1, harnesses): partition slits end 5 mm above the battery (top z 200).
# Their upper branches step inward inside the curved shell; no opening is cut through the outer skin.
BP_SLIT_APPROACH = 10.0  # free route forward of the partition, clear of the battery's y=33 rear face
BP_SLIT_INSET = 9.0  # inward shift of the upper 8 mm branch, leaving the outer torso skin intact
BP_SLIT_STEP_Z = 190.0
BP_SLIT_BRIDGE_H = 4.0  # cross-passage joins the lower outboard and upper inboard branches
BP_SLITS = ((-35.5, -27.5, 178.6, 205.0, "right leg, neck and right arm"),
            (27.5, 35.5, 178.6, 205.0, "left leg, left arm and power (XT30 pigtail and adapter D/V)"))
# Floor slots are open through the partition's bottom edge: lay cables in before fitting the backpack, without
# passing their plugs through a closed hole. Only the front half of the floor is open; the rear half stays solid.
BP_FLOOR_SLITS = ((-28.0, -20.0, "right leg"), (-5.0, 5.0, "battery and adapter power"),
                  (20.0, 28.0, "left leg"))
BP_FLOOR_SLIT_H = 6.0  # height of the open notch in the partition, above the inside floor
BP_FLOOR_OPEN_FRACTION = 0.5  # floor slot depth / base depth, measured from the partition front to the lid seat
BP_VENT_RINGS = ((0.0, 1), (4.0, 6), (8.0, 12), (12.0, 18))  # lid vents, (radius mm, count), same 2 mm holes
BP_TOP_FIX_X, BP_TOP_FIX_Z = 30.0, 202.0  # inside the side rim, forward of the partition and outside the PCB/slit
BP_BOTTOM_FIX_X, BP_BOTTOM_FIX_Z = 35.5, 168.0  # lower corner screws through the partition into shell lugs
BP_BOTTOM_SLOT = 0.5  # the box's lower holes run this far inward as x slots: printed torsos measured 70 mm, CAD 71 (the user, 2026-11-25)
BP_TOP_POST_R = 2.5  # the box's upper insert posts, 1 mm thinner than 3.0 (the user, 2026-11-25: they did not enter the shell roots)
BP_POST_CLEAR = 0.5  # mm of shift; leaves about 0.3 mm between the trimmed upper posts and the shell skin they crossed
BP_TOP_WEB_X, BP_TOP_WEB_HZ = 27.3, 2.8  # inner web of each upper post: to |x| 27.3, z +-2.8 (in the shell root's U slot)
# Fixed hip-yaw feeds (2026-11-04): shallow circuit-like recesses in the frame's underside, not added cradle ducts.
# AMP2.0 plug allowance from parts/PARTS.md (nominal AMP CT 179228-3 envelope; confirm the actual supplied plug).
FRAME_CABLE_PLUG = (6.6, 8.0, 4.6)  # outward length, fore/aft width, height including latch
FRAME_CABLE_D = 3.0  # round clearance envelope for three conductors; actual bundle size is unmeasured
FRAME_CABLE_CLEAR = 0.2
FRAME_CABLE_DEPTH = 1.5  # half of the 3 mm plate, leaving a continuous 1.5 mm roof above every recess
FRAME_CABLE_POCKET_INSET = 8.0  # carry the shallow entry inward over the socket, giving room to fit the plug
FRAME_CABLE_POCKET_SIDE_CLEAR = 2.0  # room beside the nominal 8 mm-wide plug to guide its cable into the track
FRAME_CABLE_BEND = 3.5  # fixed-run centreline radius, greater than the 3 mm bundle diameter
FRAME_CABLE_STRAIGHT = 2.0
FRAME_CABLE_INSERT = 3.0
FRAME_CABLE_REAR_Y = 31.0
FRAME_CABLE_SEAT_R = 3.0  # keep full-thickness islands around the existing shell fixings
# Power perf board, upright with its long edge across the torso, now in the backpack. Its two 2.5 mm holes are drilled
# 15.5 mm from the top and from the nearest side: at x +-10.5, 0.5 mm over its middle (docs/hub_wiring.md).
PB_W, PB_H, PB_T = 52.0, 32.0, 1.6
PB_Y = BP_PART_Y + BP_PART_T + BP_STANDOFF  # solder-side/front face
PB_MOUNT_X, PB_MOUNT_DZ, PB_MOUNT_D = 10.5, 0.5, 2.5
PB_STOP_EDGE = 3.0  # anti-rock stops 3 mm in from each corner, 0.3 mm short of the board
PB_PLATE_CLEAR = 16.1  # mm, the board's bottom edge over the pelvis plate (z 163): room below it for cables from the body
# Two tangent ellipsoid halves share x/z semi-axes and the original y=10 body plane. Only the rear half
# shrinks; the front belly, adapter posts and neck-front clearance keep their geometry.
TORSO_CENTER = (0.0, 10.0, 180.0)
TORSO_R = (57.5, 66.5, 50)  # front half
TORSO_REAR_RY = 51.5  # 15 mm less rear depth; total front-to-back envelope is now 118 mm
TORSO_ARM_SLOT_LUG_GAP = 1.0  # wall left between the shoulder slot's back side and the side shell lug
TORSO_ARM_SLOT_X0 = 40.0  # |x| where the slot tool starts, inside the shell's side wall (inner face |x| >= 49)
TORSO_REAR_LUG_Y = 51.5  # two rear fixings moved inward from y=62 to stay inside the rounded shell and pelvis
TORSO_LUG_REACH = 36.0  # clip to the shell; reaches its larger front wall from the unchanged fixing
TORSO_NECK_FRONT_Y = -26.0  # original smaller opening restored; neck pitch is limited to 0.89 rad
# Cream belly: a plain oval (2026-11-20, the user; no tab down to the rim), 60 x 46 mm, z 167..213 (pre-lift).
# On the centre line it leaves 7 mm of fur above the front rim and 9.5 mm below the neck opening; the 48 mm tall oval at z 187
# would have thinned to a sliver. The adapter posts stand on the wall behind it, so it carries nothing.
BELLY_CENTER_Z = 190.0
BELLY_HALF_W, BELLY_HALF_H = 30.0, 23.0
# Belly (2026-11-04): the cream belly is the outer BELLY_T of the shell wall inside its outline, printed in one piece
# with the shell (multi-material, cream filament) with the belly face up, so only the top layers change filament.
# It replaces the snap-in belly of 2026-11-03 (three clips: teeth, slots and spring arms, all removed).
BELLY_T = 1.2
TORSO_VENT_R = 1.0  # mm, the backpack lid's vent holes (the shell itself has none since 2026-11-03)
# Big Marsupilami eyes: tall white ovals printed in the outer EYE_INLAY of the shell (white filament), in a black outline;
# the two outlines merge between the eyes. A black pupil with a white catch-light is printed in each white.
# Visor-frame mm, relative to the eye centres.
EYE_OVAL = (17.8, 21.8)  # white oval radii (across, up)
EYE_OVAL_LINE = 1.4  # mm, black outline width
EYE_OVAL_Z = 1.5  # mm, ovals raised above the eye centres
EYE_PUPIL = (-3.0, -1.2, 6.5, 8.5)  # pupil centre (inward, up) and radii (across, up): looking a little in and down
EYE_LIGHT = (-2.2, 3.4, 2.0, 2.4)  # catch-light centre (left, up) from the pupil centre, and radii
# Each eye a separate print, screwed on from inside the head (2026-11-05; replaces the slide-on dovetail): it stands
# EYE_PROUD proud, following the head's curve. Two bosses on its back (EYE_BOSS_*, parallel to the eye's normal, so
# both go in together) pass through sockets in the shell onto a pad inside it; each boss holds an RX-M2x4 insert and
# takes a DIN 84 M2x6 driven from inside, the head 0.4 mm into the pad. Fit the eyes before the Pi and camera.
EYE_PROUD = 2.5
EYE_EDGE_R = 1.0  # the front edge's rounding
EYE_SEAM = 0.2  # gap between the two eyes on the centre line
EYE_BOSS_DZ = (9.0, -7.0)  # boss positions up from the eye centre, mm (visor frame, on the eye's centre line)
EYE_BOSS_R = 2.8  # insert hole 3.2 + 1.2 mm wall
EYE_BOSS_FIT = 0.25  # radial clearance in the shell's socket (holes print about 0.1 mm small)
EYE_BOSS_TOP = 0.7  # the insert hole stops this far out from the eye's back, under the 1.5 mm colour layer
EYE_PAD_R = 5.0  # the pad inside the shell round each socket
EYE_PAD_T = 2.0  # pad under the boss's end (the screw clamps EYE_PAD_T - 0.4)
NOSE_DIR = Vector(0, -0.835, -0.550)  # from the head centre to the nose, tucked under and between the eyes
NOSE_DIST = HEAD_R  # mm from the head centre along NOSE_DIR (a big round Marsupilami nose bulging off the face)
NOSE_R = (8.6, 7.2, 7.6)  # printed black camera surround (was 10 x 8 x 8.4); still leaves about 1 mm rim round the 12.8 mm housing clearance
NOSE_HOLE_R = 6.4  # 12.8 mm opening in the head shell; the black nose insert fills it
# Black nose insert (glued in from inside the head): a collar in the shell's opening and a flange on the inner face.
NOSE_INSERT_R = 6.3  # collar outside: 0.1 mm glue gap to the shell's opening
NOSE_INSERT_FLANGE_R = 7.8  # flange outside, glued to the shell's inner face (clear of the two lower camera posts)
NOSE_INSERT_FLANGE_T = 1.0  # flange thickness inward from the shell's inner face
NOSE_LENS_CLEAR_R = 4.1  # 8.2 mm front opening round the 7.2 mm lens barrel (0.5 mm play)
NOSE_HOUSING_CLEAR_R = 4.75  # 9.5 mm counterbore round the 8.5 mm autofocus housing (0.5 mm play)
NOSE_HOUSING_TO = 58.2  # counterbore depth: radius from the head centre (housing ends at r 57.7)
C_NOSE_BLACK = (0.02, 0.02, 0.025)
CHEEK_DIR = Vector(0.70, -0.62, -0.36)

# Masses (same model as the MuJoCo sim): every printed part is Bambu PLA Basic (1.26 g/cm^3) at an
# effective fill for its shape (thin walls/shells are mostly perimeters, chunky blocks are mostly infill);
# bought parts use their datasheet / measured mass.
RHO_PLA = 1.26  # g/cm^3, Bambu PLA Basic
RHO_PLATE = RHO_PLA * 0.85  # thin plates and shells (2-3 mm walls)
RHO_BLOCK = RHO_PLA * 0.45  # chunky printed blocks (~20 % infill)
RHO_TPU = 1.22  # g/cm^3, solid TPU 95A HF soles; https://eu.store.bambulab.com/products/tpu-95a-hf
RHO_STEEL = 7.85  # nuts; screws are modelled at their nominal diameter, the rolled thread is ~80 % of that
RHO_SCREW = RHO_STEEL * 0.8
RHO_BRASS = 8.5  # heat-set inserts
RHO_CABLE = 1.6  # cables (copper in PVC, averaged over the round section) and their plugs
FIXED_MASS = [("Servo ", 19), ("Horn ", 2),  # HD-1910-C001: 21 +- 2 g with its horns
              ("Bearing ", BEARING_MASS_G / 2),  # equal mass split across the two simplified race solids
              ("Battery", 105), ("Compute board", 29), ("Compute bonnet", 5.3),  # Pi 3 A+ (retailers' 29 g); bonnet kit (Adafruit)
              ("Power board", 25), ("IMU", 3), ("Waveshare ", BUS_MASS_G),
              ("Camera", 4), ("Cable CSI", 0.8),
              ("Microphone", 0.6)]  # grams, bought parts


# ---------------------------------------------------------------------------------------------
# Geometry helpers: the FreeCAD equivalents of the FeatureScript ops
# ---------------------------------------------------------------------------------------------

def torso_r(off, rear=False):
    """Front or rear torso semi-axes, offset inwards (-) or outwards (+)."""
    radii = (TORSO_R[0], TORSO_REAR_RY, TORSO_R[2]) if rear else TORSO_R
    return tuple(r + off for r in radii)


def torso_envelope(off=0):
    """Closed solid bounded by the tangent front and rear ellipsoid halves."""
    ctr = v(*TORSO_CENTER)
    front, rear = mk_ell(ctr, *torso_r(off)), mk_ell(ctr, *torso_r(off, rear=True))
    common(front, mk_box(-200, 200, -200, ctr.y, -100, 400))
    common(rear, mk_box(-200, 200, ctr.y, 200, -100, 400))
    return fuse([front, rear])


def v(x, y, z):
    return Vector(x, y, z)


def normalize(a):
    return Vector(a).normalize()


class Body:
    """A solid that later ops modify in place, like a FeatureScript body query."""

    def __init__(self, shape):
        self.shape = shape
        self.deleted = False


def cs_matrix(origin, x_axis, z_axis):
    """toWorld(coordSystem(origin, xAxis, zAxis))."""
    x = normalize(x_axis)
    z = normalize(z_axis)
    y = z.cross(x)
    return Matrix(x.x, y.x, z.x, origin.x,
                  x.y, y.y, z.y, origin.y,
                  x.z, y.z, z.z, origin.z,
                  0, 0, 0, 1)


def transform(body, m):
    """opTransform with a rigid transform."""
    s = body.shape.copy()
    s.transformShape(m)
    body.shape = s


def scale_nonuniformly(body, sx, sy, sz, about):
    """opTransform with scaleNonuniformly(sx, sy, sz, about)."""
    m = Matrix()
    m.move(-about)
    s = Matrix()
    s.scale(sx, sy, sz)
    m = s.multiply(m)
    t = Matrix()
    t.move(about)
    body.shape = body.shape.transformGeometry(t.multiply(m))


def mk_box(x1, x2, y1, y2, z1, z2):
    """fCuboid between two corners."""
    lo = Vector(min(x1, x2), min(y1, y2), min(z1, z2))
    return Body(Part.makeBox(abs(x2 - x1), abs(y2 - y1), abs(z2 - z1), lo))


def mk_cyl(p1, p2, r):
    """fCylinder from bottomCenter to topCenter."""
    d = p2 - p1
    return Body(Part.makeCylinder(r, d.Length, p1, d))


def mk_sph(ctr, r):
    return Body(Part.makeSphere(r, ctr))


def mk_ell(ctr, rx, ry, rz):
    """fEllipsoid: a sphere stretched per axis."""
    if rx == ry == rz:
        return mk_sph(ctr, rx)
    m = Matrix()
    m.scale(rx, ry, rz)
    s = Part.makeSphere(1).transformGeometry(m)
    s.translate(ctr)
    return Body(s)


def mk_ell_cyl_y(x0, z0, y1, y2, rx, rz):
    """Elliptic cylinder along Y, centred on (x0, z0)."""
    b = mk_cyl(v(x0, y1, z0), v(x0, y2, z0), rx)
    scale_nonuniformly(b, 1, 1, rz / rx, v(x0, 0, z0))
    return b


def fillet_all(body, r):
    """opFillet on every edge of the body."""
    body.shape = body.shape.makeFillet(r, body.shape.Edges)


def slab(x1, x2, p, q, hw):
    """A plate x1..x2 thick from point p to point q (y, z), 2 * hw wide."""
    e = Vector(0, q[0] - p[0], q[1] - p[1])
    b = mk_box(x1, x2, -hw, hw, 0, e.Length)
    transform(b, cs_matrix(Vector(0, p[0], p[1]), Vector(1, 0, 0), e))
    return b


def flared_plate(x1, x2, c, r, hw, z, rf=0.0, z0=None):
    """A plate x1..x2 thick: a disc of radius r round c (y, z) flaring down, along the tangents, to a base 2 * hw
    wide at height z. rf: the flanks curve out into the base's plane with that radius (a concave fillet), and the
    plate goes on straight down from there to z0 (into the part it stands on)."""
    d = math.hypot(hw, z - c[1])
    a = math.atan2(z - c[1], hw) + math.acos(r / d)  # the right-hand tangent point's angle round c
    ty, tz = r * math.cos(a), c[1] + r * math.sin(a)
    P = lambda y, zz: Vector(x1, c[0] + y, zz)
    top = Part.Arc(P(ty, tz), P(0, c[1] + r), P(-ty, tz)).toShape()
    if rf <= 0:
        edges = [Part.LineSegment(P(-hw, z), P(hw, z)).toShape(), Part.LineSegment(P(hw, z), P(ty, tz)).toShape(),
                 top, Part.LineSegment(P(-ty, tz), P(-hw, z)).toShape()]
    else:
        L = math.hypot(ty - hw, tz - z)
        uy, uz = (ty - hw) / L, (tz - z) / L  # the right flank, upward
        t = rf * (1 + uy) / uz  # from the base corner to where the fillet meets the flank
        p1 = (hw + t * uy, z + t * uz)
        cy = p1[0] + rf * uz  # the fillet's centre (cy, z + rf), outside the plate
        m = (math.cos(math.radians(-90) + (math.atan2(p1[1] - z - rf, p1[0] - cy) + math.radians(90)) / 2),
             math.sin(math.radians(-90) + (math.atan2(p1[1] - z - rf, p1[0] - cy) + math.radians(90)) / 2))
        edges = []
        for k in (1, -1):
            edges += [Part.LineSegment(P(k * p1[0], p1[1]), P(k * ty, tz)).toShape(),
                      Part.Arc(P(k * cy, z), P(k * (cy + rf * m[0]), z + rf + rf * m[1]), P(k * p1[0], p1[1])).toShape(),
                      Part.LineSegment(P(k * cy, z), P(k * cy, z0)).toShape()]
        edges += [top, Part.LineSegment(P(-cy, z0), P(cy, z0)).toShape()]
    return Body(Part.Face(Part.Wire(Part.__sortEdges__(edges))).extrude(Vector(x2 - x1, 0, 0)))


def round_plate_outline(shape, normal, r_convex, r_concave):
    """Round the corners of a flat plate's outline (a prism along `normal`, before any holes): every straight edge
    through its thickness where two side faces meet at an angle, r_convex on outside corners and r_concave in inside
    ones. Corners are told apart by probing round the edge's middle: a quarter of the probes inside is an outside
    corner, three quarters an inside one (half: a smooth join, left alone)."""
    shape = shape.removeSplitter()
    n = Vector(normal).normalize()
    u = n.cross(Vector(1, 0, 0) if abs(n.x) < 0.9 else Vector(0, 1, 0)).normalize()
    w = n.cross(u)
    for convex, r in ((True, r_convex), (False, r_concave)):
        picked = []
        for e in shape.Edges:
            if e.Curve.__class__.__name__ != "Line":
                continue
            t0, t1 = e.ParameterRange
            if abs(e.tangentAt(t0).dot(n)) < 0.999:
                continue
            m = e.valueAt((t0 + t1) / 2)
            k = sum(shape.isInside(m + (u * math.cos(a) + w * math.sin(a)) * 0.3, 1e-6, True)
                    for a in [(i + 0.5) * math.pi / 8 for i in range(16)])
            if (convex and k <= 5) or (not convex and k >= 11):
                picked.append(e)
        if picked:
            shape = shape.makeFillet(r, picked)
    return shape


def rounded_box(x1, x2, y1, y2, z1, z2, axis, r):
    """A box with the edges parallel to `axis` filleted by r, i.e.
    opFillet(qParallelEdges(box edges, axis)). Built as an extruded rounded rectangle, which is the
    same solid and stays robust when r is (almost) half the box width."""
    lo = [min(x1, x2), min(y1, y2), min(z1, z2)]
    hi = [max(x1, x2), max(y1, y2), max(z1, z2)]
    a = "xyz".index(axis)
    iu, iv = [i for i in range(3) if i != a]

    def P(u, w, along):
        c = [0.0, 0.0, 0.0]
        c[iu], c[iv], c[a] = u, w, along
        return Vector(*c)

    u1, u2, v1, v2 = lo[iu], hi[iu], lo[iv], hi[iv]
    r = min(r, (u2 - u1) / 2, (v2 - v1) / 2)
    k = r * (1 - math.sqrt(0.5))  # arc midpoint inset from the corner
    w0 = lo[a]
    edges = []

    def line(p, q):
        if (q - p).Length > 1e-7:
            edges.append(Part.LineSegment(p, q).toShape())

    line(P(u1 + r, v1, w0), P(u2 - r, v1, w0))
    edges.append(Part.Arc(P(u2 - r, v1, w0), P(u2 - k, v1 + k, w0), P(u2, v1 + r, w0)).toShape())
    line(P(u2, v1 + r, w0), P(u2, v2 - r, w0))
    edges.append(Part.Arc(P(u2, v2 - r, w0), P(u2 - k, v2 - k, w0), P(u2 - r, v2, w0)).toShape())
    line(P(u2 - r, v2, w0), P(u1 + r, v2, w0))
    edges.append(Part.Arc(P(u1 + r, v2, w0), P(u1 + k, v2 - k, w0), P(u1, v2 - r, w0)).toShape())
    line(P(u1, v2 - r, w0), P(u1, v1 + r, w0))
    edges.append(Part.Arc(P(u1, v1 + r, w0), P(u1 + k, v1 + k, w0), P(u1 + r, v1, w0)).toShape())
    face = Part.Face(Part.Wire(Part.__sortEdges__(edges)))
    return Body(face.extrude(P(0, 0, hi[a] - lo[a])))


CORNER_R = 3.0  # mm, corner radius of the printed parts' outlines
CORNER_R_MIN = 1.0  # corners whose faces are too narrow for this stay sharp
SOFT_EDGE_PARTS = ("Forearm ", "Upper arm ", "Thigh ", "Shin ")  # then every other crease of these is rounded
SOFT_EDGE_R = 1.0  # mm (soften_edges; the rims of holes stay sharp)
CORNER_R_FRACTION = 0.35  # at most this fraction of the narrower face's width across the corner


def corner_edges(shape):
    """(edge, radius, material directions) for each convex right-angle corner of a part's outline: a straight edge
    between two planar faces at 90 deg, no longer than either face is wide across it (a plate's edge through its
    thickness, not the long rim edges of its faces). Radius: CORNER_R, less on narrow faces, in 0.5 mm steps;
    the two unit vectors point from the edge into the material along each face."""
    out, outlines = [], {}  # face hash -> [(face, its outer wire's points)], each face discretised once

    def outline(f):
        key = hash(f.wrapped) if hasattr(f, "wrapped") else f.hashCode()
        for g, pts in outlines.setdefault(key, []):
            if g.isSame(f):
                return pts
        pts = f.OuterWire.discretize(Number=64)
        outlines[key].append((f, pts))
        return pts

    def on_face(f, p):
        return f.isInsideUV(*f.Surface.parameter(p))

    for e in shape.Edges:
        if e.Degenerated or not isinstance(e.Curve, Part.Line):  # (.Curve of a degenerated edge crashes OCC)
            continue
        faces = shape.ancestorsOfType(e, Part.Face)
        if len(faces) != 2 or not all(isinstance(f.Surface, Part.Plane) for f in faces):
            continue
        a, b = faces[0].Surface.Axis, faces[1].Surface.Axis
        if abs(a.dot(b)) > 1e-6:
            continue
        mid = e.valueAt((e.FirstParameter + e.LastParameter) / 2)
        # A convex corner: each face runs from the edge away from the other face's outward normal (decided on the
        # two faces alone; the same corners as classifying points around the edge against the whole solid).
        fa, fb = faces
        na, nb = fa.normalAt(*fa.Surface.parameter(mid)), fb.normalAt(*fb.Surface.parameter(mid))  # (outward)
        if not (on_face(fa, mid - nb * 0.05) and on_face(fb, mid - na * 0.05)):
            continue
        quads = [(-1 if a.dot(na) > 0 else 1, -1 if b.dot(nb) > 0 else 1)]  # the material's quadrant
        d = normalize(e.Curve.Direction)
        widths = []
        for f, n in ((faces[0], a), (faces[1], b)):
            w = n.cross(d)
            ts = [p.dot(w) for p in outline(f)]
            widths.append(max(ts) - min(ts))
        if e.Length > min(widths) + 1e-6:
            continue
        r = min(CORNER_R, math.floor(CORNER_R_FRACTION * min(widths) * 2) / 2)
        if r >= CORNER_R_MIN:
            i, j = quads[0]
            out.append((e, r, (a * i, b * j)))
    return out


def corner_cutter(e, r, dirs):
    """The material a radius r fillet takes off a right-angle corner edge: the r x r square at the corner (0.05 mm
    past the faces) minus the fillet's cylinder, along the whole edge."""
    p0, p1 = e.Vertexes[0].Point, e.Vertexes[-1].Point
    u, w = dirs
    sq = [p0 - u * 0.05 - w * 0.05, p0 + u * r - w * 0.05, p0 + u * r + w * r, p0 - u * 0.05 + w * r]
    prism = Part.Face(Part.makePolygon(sq + [sq[0]])).extrude(p1 - p0)
    return prism.cut(Part.makeCylinder(r, (p1 - p0).Length, p0 + (u + w) * r, p1 - p0))


CORNER_WALL = 1.2  # mm, least wall left between a rounded corner and any other face (a hole, a step)


def corner_clearance(shape, e, cutter):
    """Distance from a corner's cutter to the faces of the part other than the corner's own and those at its ends."""
    own = shape.ancestorsOfType(e, Part.Face)
    ends = [f for v in e.Vertexes for f in shape.ancestorsOfType(v, Part.Face)]
    bb = cutter.BoundBox
    bb.enlarge(CORNER_WALL + 0.5)
    near = [f for f in shape.Faces if f.BoundBox.intersect(bb) and not any(f.isSame(g) for g in own + ends)]
    if not near:
        return 1e9
    return cutter.distToShape(near[0] if len(near) == 1 else Part.makeCompound(near))[0]  # (one query: OCC prunes)


def shape_defects(shape):
    """Centres of the faces and edges the geometry check would fail (with a margin): tiny or sliver faces, short
    edges."""
    out = []
    for f in shape.Faces:
        a, per = f.Area, sum(x.Length for x in f.Edges)
        if a < 0.1 or (per > 0 and 2 * a / per < 0.3):
            out.append(f.CenterOfMass)
    out += [x.CenterOfMass for x in shape.Edges if not x.Degenerated and x.Length < 0.15]
    return out


def round_corners(body):
    """Round the corner_edges of a solid by cutting their corner_cutters (booleans: robust where OCC's fillet
    fails or crashes on these fused parts). Each corner's radius shrinks until it keeps CORNER_WALL to the part's
    other faces; corners whose cut leaves a sliver face or a short edge stay sharp.
    Returns (corners rounded, [midpoints of the corners left sharp])."""
    shape = body.shape
    failed, todo = [], []

    def key(e):
        c = e.valueAt((e.FirstParameter + e.LastParameter) / 2)
        return (round(c.x, 2), round(c.y, 2), round(c.z, 2))

    for e, r, dirs in corner_edges(shape):
        # A larger radius's cutter contains a smaller one's, so a corner whose smallest cutter is too close to the
        # part's other faces fails at every radius: test that one first.
        t_min = corner_cutter(e, CORNER_R_MIN, dirs)
        if r > CORNER_R_MIN and corner_clearance(shape, e, t_min) < CORNER_WALL:
            failed.append(key(e))
            continue
        while r >= CORNER_R_MIN:
            t = t_min if r == CORNER_R_MIN else corner_cutter(e, r, dirs)
            if corner_clearance(shape, e, t) >= CORNER_WALL:
                todo.append((e, t))
                break
            r -= 0.5
        else:
            failed.append(key(e))
    before = shape_defects(shape)
    for _ in range(6):
        if not todo:
            break
        s = shape.cut([t for _, t in todo])
        if not (s.isValid() and len(s.Solids) == 1 and 0 < shape.Volume - s.Volume < shape.Volume * 0.2):
            failed += [key(e) for e, _ in todo]  # (never seen: the cuts are simple)
            todo = []
            break
        new = [p for p in shape_defects(s.Solids[0]) if all((p - q).Length > 0.05 for q in before)]
        if not new:
            body.shape = s.Solids[0]
            break
        bad = [(e, t) for e, t in todo if any(t.distToShape(Part.Vertex(p))[0] < 0.3 for p in new)]
        bad = bad or todo  # a defect no corner explains: give up on rounding this part
        failed += [key(e) for e, _ in bad]
        todo = [x for x in todo if x not in bad]
    return len(todo), failed


def add_to(body, *others):
    """Fuse more solids into an existing body, in place (it keeps its identity)."""
    body.shape = fuse([body] + list(others)).shape


def fuse(bodies):
    """opBoolean UNION of all the bodies; returns the merged body."""
    if len(bodies) == 1:
        return bodies[0]
    s = bodies[0].shape.fuse([b.shape for b in bodies[1:]]).removeSplitter()
    if len(s.Solids) == 1:
        s = s.Solids[0]
    return Body(s)


def cut(target, tool, glue=False):
    """opBoolean SUBTRACTION: the target keeps its identity. glue: the tool shares faces with the target (an inlay
    taken from it), which OpenCascade's glue mode handles much faster."""
    s = target.shape.cut(tool.shape, glue=True) if glue else target.shape.cut(tool.shape)
    target.shape = s.Solids[0] if len(s.Solids) == 1 else s


def common(a, b):
    """Intersection that keeps a's identity."""
    s = a.shape.common(b.shape)
    a.shape = s.Solids[0] if len(s.Solids) == 1 else s
    return a


def delete_bodies(*bodies):
    """opDeleteBodies."""
    for b in bodies:
        b.deleted = True


def servo_visual(solid, horn):
    """(label, colour) of one solid of the servo STEP, in the servo frame (servo_shapes)."""
    b = solid.BoundBox
    dims = sorted((b.XLength, b.YLength, b.ZLength))
    if horn:
        side = "front drive" if b.ZMax > -0.01 else "rear idler"
        if b.XLength < 10:  # the horn's centre screw
            return "%s screw" % side, C_STEEL
        return side, C_HORN_DRIVE if side == "front drive" else C_HORN_IDLER
    if all(abs(d - e) < 0.3 for d, e in zip(dims, (3.6, 7.8, 10.0))):  # bus socket in a side face
        return "bus socket", C_HD_SOCKET
    if dims[2] > 15 and dims[1] < 4.5:  # case screw in a corner hole
        return "case screw", C_STEEL
    return "case", C_HD_CASE


def visual_parts(part):
    """Separate disc colours for rendering; keep the compound intact for mass and joints."""
    inlay = part.get("meta", {}).get("inlay")  # (label, colour, how many solids at the end of the compound)
    if inlay is not None:
        label, color, n = inlay
        sols = part["body"].shape.Solids
        yield dict(part, body=Body(sols[0] if len(sols) == n + 1 else Part.makeCompound(sols[:-n])))
        yield dict(part, body=Body(Part.makeCompound(sols[-n:])), name=f"{part['name']} ({label})", color=color)
        return
    discs = part.get("meta", {}).get("disc_visuals")
    if discs is None:
        yield part
        return
    for solid, (label, color) in zip(part["body"].shape.Solids, discs, strict=True):
        yield dict(part, body=Body(solid), name=f"{part['name']} ({label})", color=color)


_SERVO = None
_IMU = None


def servo_shapes():
    """(case, horns) compounds of the servo STEP in the servo frame of MicoRobot.servo: origin = drive horn
    outer-face centre, z = horn axis (out of the horn), +y = toward the top end. The horns are what turns with the
    output outside the case: the two horn discs and their centre screws; the case keeps the rest (corner screws,
    bus sockets, the idler bearing hub). Cached on disk (step_cached): splitting them takes ~5 s of booleans."""
    global _SERVO
    if _SERVO is None:
        import inspect

        _SERVO = step_cached(SERVO_STEP, "servo_shapes %r %s %s" % (
            SERVO_HORN_FACE_Z, inspect.getsource(_servo_make), inspect.getsource(mk_box)), _servo_make)
    return _SERVO


def _servo_make():
    """servo_shapes' work: (case, horns) from the servo STEP."""
    step = Part.Shape()
    step.read(SERVO_STEP)
    step.translate(Vector(0, 0, -SERVO_HORN_FACE_Z))
    case, horns = [], []
    inside = mk_box(-15, 15, -30, 15, -26, -3).shape  # between the case faces
    for so in step.Solids:
        bb = so.BoundBox
        on_axis = abs(bb.Center.x) < 0.05 and abs(bb.Center.y) < 0.05
        if not (on_axis and (bb.ZMax > -0.1 or bb.ZMin < -28.9)):  # past a horn face
            case.append(so)
            continue
        # The horn hubs and centre screws reach into the case: that part stays with the case (it turns on the
        # axis, so the case's envelope is unchanged), the rest is the horn.
        horns += [x for x in so.cut(inside).Solids if x.Volume > 1e-3]
        case += [x for x in so.common(inside).Solids if x.Volume > 1e-3]
    if len(horns) != 4:
        raise RuntimeError("%s: expected 2 horn discs and 2 centre screws, found %d" % (SERVO_STEP, len(horns)))
    # The idler bearing hub stands out of the back cover into the idler horn's bore (a fit, not a clash).
    for c in case:
        if c.BoundBox.ZMin < -26.05 or c.BoundBox.ZMax > -2.95:
            horns = [h.cut(c).Solids[0] if h.common(c).Volume > 1e-3 else h for h in horns]
    return (Part.makeCompound(case), Part.makeCompound(horns))


def imu_shape():
    """Compound of the BNO085 breakout STEP in its own frame (see IMU_STEP)."""
    global _IMU
    if _IMU is None:
        _IMU = step_shape(IMU_STEP)
    return _IMU


_STEPS = {}


def step_cached(path, what, make):
    """make()'s shape(s) from the STEP at `path`, cached on disk in .cache/steps/ under the file's hash and `what`
    (name what make() does: change it when make() changes). Stored with the build cache's pickling (BREP text),
    which reads back ~20x faster than STEP; a fresh result goes through the same round trip, so a cache miss and a
    hit give the same shapes. Only for the OpenCascade kernel."""
    import kernel

    if kernel.NAME != "occ":
        return make()
    import hashlib
    import pickle

    with open(path, "rb") as f:
        h = hashlib.sha256(f.read())
    h.update(what.encode())
    cache = os.path.join(HERE, ".cache", "steps", "%s-%s.pkl" % (
        os.path.splitext(os.path.basename(path))[0].replace(" ", "_"), h.hexdigest()[:20]))
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    data = pickle.dumps(make(), protocol=pickle.HIGHEST_PROTOCOL)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = cache + ".%d.tmp" % os.getpid()
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, cache)
    return pickle.loads(data)


def step_shape(path):
    """Compound of the solids of a bought part's STEP, in the STEP's own frame (cached per file: step_cached)."""
    if path not in _STEPS:
        def make():
            step = Part.Shape()
            step.read(path)
            return Part.makeCompound(step.Solids)

        _STEPS[path] = step_cached(path, "step_shape v1", make)
    return _STEPS[path]


def pi3a_bonnet_shapes():
    """(Pi 3 A+, bonnet) compounds in the Pi's frame, drawn from the makers' data (see PI_T): plain boards with their
    mounting holes and the connectors as boxes."""
    def board(x2, y2, z1, t, holes, d):
        b = rounded_box(0, x2, 0, y2, z1, z1 + t, "z", 3.0)
        for hx, hy in holes:
            cut(b, mk_cyl(v(hx, hy, z1 - 1), v(hx, hy, z1 + t + 1), d / 2))
        return b

    z = PI_T
    header = mk_box(7.0, 58.1, 49.8, 55.2, -5, 20).shape
    above = mk_box(-5, 70, 40, 60, z + 2.5, 20).shape  # the header's pins over its base: in the bonnet's socket
    pi = []
    for solid in step_shape(PI3A_STEP).Solids:  # already in this frame
        if solid.common(header).Volume > 0.5 * solid.Volume:
            solid = solid.cut(above)
        pi += [Body(q) for q in solid.Solids]
    pi.append(mk_box(-2.5, 1.0, 22.5, 33.5, -1.5, -0.5))  # the microSD card past the left edge (not in the STEP)
    bonnet = board(65, 30, BONNET_Z, BONNET_T, BONNET_HOLES, BONNET_HOLE_D)
    transform(bonnet, Matrix(1, 0, 0, 0, 0, 1, 0, BONNET_Y, 0, 0, 1, 0, 0, 0, 0, 1))
    socket = mk_box(7.1, 57.9, 49.96, 55.04, z + 2.5, BONNET_Z)  # the bonnet's 2x20 socket
    return Part.makeCompound([b.shape for b in pi]), Part.makeCompound([socket.shape, bonnet.shape])


def front_pi_frame(Hc):
    """The Pi's frame (see PI_CORNER): x along the robot's +x, y up the board, z (components) forward and up."""
    a = math.radians(PI_TILT)
    return cs_matrix(Hc + v(*PI_CORNER), v(1, 0, 0), v(0, -math.cos(a), math.sin(a)))


def nose_camera_frame(Hc):
    """The camera's frame: the lens on NOSE_DIR, its FPC socket edge (local +x) up toward the Pi's CSI socket, so the
    ribbon leaves straight up and the 102 x 67 degree image stays landscape (upside down: flip it in software)."""
    d = normalize(NOSE_DIR)
    z = -d
    x = normalize(v(0, 0, 1) - d * d.z)  # up, square to the optical axis
    y = z.cross(x)  # the robot's +x
    origin = Hc + d * CAMERA_LENS_R - x * CAMERA_LENS_AT[0] - y * CAMERA_LENS_AT[1] - z * CAMERA_LENS_AT[2]
    return cs_matrix(origin, x, z)


def nose_camera_shape():
    """Existing maker STEP, retaining 99.57% of its volume (tiny passives/mask slivers omitted).

    Keep the PCB, FPC socket and complete autofocus/lens housing; separate their colours for Studio.
    """
    solids = [s for s in step_shape(CAMERA_STEP).Solids if s.Volume >= 0.2]
    looks = []
    for s in solids:
        b = s.BoundBox
        if b.ZMin < -3:
            color, label = C_EYE, "autofocus lens"
        elif b.XLength > 22 and b.YLength > 24:
            color, label = C_PCB, "PCB"
        elif b.ZMax > 2:
            color, label = (0.78, 0.76, 0.69), "CSI socket"
        else:
            color, label = C_STEEL if b.ZMin >= 0 else C_EYE, "component"
        looks.append((label, color))
    return Part.makeCompound(solids), looks


def csi_ribbon(Hc):
    """Full-width routing envelope for the CSI_LENGTH FFC, 3 mm seated at each end.

    It leaves the Pi's CSI socket square to the board, swings down in front of the board's lower edge and enters the
    camera's FPC socket from above. Its width turns a quarter turn on the way (the Pi's socket stands across the
    board, the camera's lies along its top edge): a gentle twist over the free length, or one 45 degree fold at
    assembly. The handles are sized so the route uses the whole cable. The real cable's contact orientation,
    stiffness and retention still need assembly validation.
    """
    import numpy as np

    pi, cam = front_pi_frame(Hc), nose_camera_frame(Hc)
    def axis(m, a):
        return np.array(tuple((m.multiply(v(*a)) - m.multiply(v(0, 0, 0))).normalize()))
    # The CSI socket's mouth in PI3A_STEP: its slot x 44.55..45.15, y 3.4..19.8, floor z 3.8, top 6.9
    p0 = np.array(tuple(pi.multiply(v(44.85, 11.6, PI_T + 5.7))))
    p3 = np.array(tuple(cam.multiply(v(23.862, 12.5, 1.3))))  # the camera's FPC socket mouth
    out0, out3 = axis(pi, (0, 0, 1)), axis(cam, (1, 0, 0))
    ts = np.linspace(0, 1, 121)
    def bernstein(degree):
        return np.array([math.comb(degree,k)*ts**k*(1-ts)**(degree-k) for k in range(degree+1)]).T
    def curve(h):  # 11 mm at the camera: off the face, 10 mm bend radius; the Pi's handle takes up the length
        c = np.vstack((p0, p0 + out0 * h, p3 + out3 * 11.0, p3))
        return c, bernstein(3) @ c
    lo, hi = 1.0, 60.0  # Pi-end handle so the free route plus 2 x 3 mm seated is CSI_LENGTH
    for _ in range(50):
        h = (lo + hi) / 2
        free = np.linalg.norm(np.diff(curve(h)[1], axis=0), axis=1).sum()
        lo, hi = (h, hi) if free + 6 < CSI_LENGTH else (lo, h)
    controls, pts = curve(h)
    vel = bernstein(2) @ (3*np.diff(controls,axis=0))
    acc = bernstein(1) @ (6*np.diff(controls,n=2,axis=0))
    speed = np.linalg.norm(vel,axis=1)
    tangent = vel/speed[:,None]
    w0, w1 = axis(pi, (0, 1, 0)), axis(cam, (0, 1, 0))
    if np.dot(w0, w1) < 0:
        w1 = -w1
    s = (3 * ts**2 - 2 * ts**3)[:, None]
    widths = (1 - s) * w0 + s * w1
    widths -= (widths*tangent).sum(axis=1)[:,None]*tangent
    widths /= np.linalg.norm(widths,axis=1)[:,None]
    normals = np.cross(tangent,widths)
    points = np.vstack((pts[0]-tangent[0]*3,pts,pts[-1]+tangent[-1]*3))
    widths = np.vstack((widths[0],widths,widths[-1]))
    normals = np.vstack((normals[0],normals,normals[-1]))
    indices = [0]+list(range(1,len(points)-1,3))+[len(points)-2,len(points)-1]
    wires=[]
    for i in sorted(set(indices)):
        p,w,n=points[i],widths[i],normals[i]
        thickness=.3 if i in (0,len(points)-1) else CSI_THICKNESS
        corners=[v(*(p+w*a*CSI_WIDTH/2+n*b*thickness/2)) for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))]
        wires.append(Part.makePolygon(corners+[corners[0]]))
    body=Body(Part.makeLoft(wires,True,True))
    radius=speed**3/np.maximum(np.linalg.norm(np.cross(vel,acc),axis=1),1e-12)
    return body,dict(centerline_mm=points.tolist(),width_axes=widths.tolist(),normal_axes=normals.tolist(),
                     length_mm=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),
                     minimum_radius_mm=float(radius.min()),width_mm=CSI_WIDTH,thickness_mm=CSI_THICKNESS,
                     twist_deg=float(np.degrees(np.arccos(np.clip(abs(np.dot(w0, w1)), 0, 1)))),
                     crosses_joints=False,routing_envelope=True,physical_cable_validated=False)


# ---------------------------------------------------------------------------------------------
# The robot
# ---------------------------------------------------------------------------------------------

class MicoRobot:
    def __init__(self):
        self.parts = []  # {"body", "name", "color", "group"}
        self.groups = {}  # group name -> [Body], in creation order
        self.mates = []  # {"name", "matrix", "owner"}
        self.servos = {}
        self.pelvis = None
        self.cradle = None  # the hip-yaw cradle with the battery wall (torso: the wall; hip_yaw: the cradle)
        self.reasons = []  # holes without a fastener: {"body", "tool", "reason"}
        self.bonds = []  # parts held by adhesive / press fit instead of a fastener: (body a, body b, how)

    def finish(self, body, name, col, group, multi=False, meta=None):
        """multi: an imported multi-solid compound (STEP servo), kept as one part."""
        n = len(body.shape.Solids)
        if n != 1 and not (multi and n > 1):
            print("RESOLVE %d: %s" % (n, name))
            return
        self.parts.append({"body": body, "name": name, "color": col, "group": group, "meta": meta or {}, "multi": multi})
        self.groups.setdefault(group, []).append(body)

    # ---- holes with a purpose, bonded joints -------------------------------------------------------

    def bore(self, target, tool, reason):
        """Cut a hole or opening that holds no fastener, and record why it is there."""
        cut(target, tool)
        self.reasons.append({"body": target, "tool": tool.shape, "reason": reason})

    def bond(self, a, b, how):
        self.bonds.append((a, b, how))

    # ---- servo case frame ----------------------------------------------------------------------
    # Case frame of a servo (as placed): origin = drive horn outer-face centre, z = shaft (out of the drive
    # horn), y = toward the top end. HD-1910 in this frame: case x +-10, y -24.5..9.5, z -26..-3 (front face F at
    # z = -3, back face B at z = -26); drive horn disc r 8 out to z = 0, idler horn disc r 8 back to z = -29.
    # Both horns: eight 1.6 mm holes (tapped M2) through their 2.4 mm discs on a 12 mm circle; the plates use
    # four. Case: corner holes at x +-8, y 7.5 and -22.5, 1.6 mm (threaded by the screw) only through the end walls,
    # 3.5 mm deep at the front face and 4.5 mm at the back, with a 3-4 mm bore between them (measured on the maker's
    # STEP, 2026-10-26). Bus sockets in both side faces (x +-10), centred at y -8.75, z -18.45.
    HORN_HOLES = ((6, 0), (0, 6), (-6, 0), (0, -6))

    def sp(self, sid, x, y, z):
        return self.servos[sid]["frame"].multVec(Vector(x, y, z))

    def sd(self, sid, x, y, z):
        m = self.servos[sid]["frame"]
        return (m.multVec(Vector(x, y, z)) - m.multVec(Vector(0, 0, 0))).normalize()

    def sbox(self, sid, x1, x2, y1, y2, z1, z2):
        b = mk_box(x1, x2, y1, y2, z1, z2)
        transform(b, self.servos[sid]["frame"])
        return b

    def scyl(self, sid, p1, p2, r):
        return mk_cyl(self.sp(sid, *p1), self.sp(sid, *p2), r)

    # ---- fasteners -----------------------------------------------------------------------------

    def screw(self, label, group, d, L, seat, u, kind="tf"):
        """A catalogue screw: head underside on `seat`, shank along unit `u`. kind: "tf" = 2.0 mm thread-forming
        for servo cases, "iso" = ISO 7380 button head, "din84" = horn and non-servo machine screws."""
        if kind == "din84":
            if d != 2.0 or L not in dh.LENGTHS:
                raise ValueError("Machine screws must be DIN 84 M2x4 (nose camera posts), M2x6, M2x10 or M2x12")
            dims, std = dh.M2, "DIN 84 M2x%g" % L
            body = Body(step_shape(dh.models()["screw_%d" % L]).copy())
            x = normalize((Vector(1, 0, 0) if abs(u.x) < 0.9 else Vector(0, 1, 0)).cross(u))
            transform(body, cs_matrix(seat, x, u))
        else:
            dims = fl.THREAD_FORMING[d] if kind == "tf" else fl.ISO7380[d]
            std = "TP %gx%g" % (d, L) if kind == "tf" else "ISO 7380 M%gx%g" % (d, L)
            body = Body(fl.screw_shape(d, L, dims["dk"], dims["k"], seat, u))
        meta = {"d": d, "L": L, "dk": dims["dk"], "k": dims["k"], "u": [u.x, u.y, u.z],
                "head_at": [seat.x, seat.y, seat.z], "std": std}
        if kind == "din84":
            meta.update(source=dh.SOURCE, drive="slot")
        meta["servo_mounting"] = label.startswith("J") and (" case " in label or " horn " in label)
        self.finish(body, "Screw %s (%s)" % (label, std), C_STEEL, group, meta=meta)
        return body

    def insert(self, label, group, d, top, u, host, depth=None, slack=1.0):
        """Heat-set insert pressed into `host` from its face at `top`, along u; cuts the insert hole, `slack` mm
        deeper than the insert."""
        i = fl.INSERTS[d]
        depth = max(i["len"] + slack, depth or 0)
        cut(host, mk_cyl(top - u * 0.01, top + u * depth, i["hole"] / 2))
        body = Body(fl.insert_shape(d, top, u))
        host_name = next((p["name"] for p in self.parts if p["body"] is host), None)
        self.finish(body, "Insert %s (%s)" % (label, i["std"]), C_BRASS, group,
                    meta={"insert_len": i["len"], "host": host_name, "pilot_depth": depth,
                          "top_at": list(top), "u": list(u)})
        return body

    def nut(self, label, group, d, face, u):
        body = Body(fl.nut_shape(d, face, u))
        self.finish(body, "Nut %s (ISO 4032 M%g)" % (label, d), C_STEEL, group, meta={"nut_m": fl.ISO4032[d]["m"]})
        return body

    def clamp_hole(self, plate, seat, u, t, d, cb=0.0, dk=None, k=None):
        """Clearance hole for a d screw through `plate` (t thick under the seat, along u); with a counterbore cb
        deep above the seat when the head sits below the plate surface. k: the head's height, also cleared above
        the seat (where a wall of the plate stands beside the head)."""
        dims = fl.THREAD_FORMING.get(d) if d == 2.0 else fl.ISO7380[d]
        cut(plate, mk_cyl(seat - u * (cb + 1.0), seat + u * (t + 0.5), dims["clear"] / 2))  # 0.5 past: no skin left on curved walls
        room = max(cb + 1.0 if cb > 0 else 0.0, k + 0.3 if k else 0.0)
        if room > 0:
            cut(plate, mk_cyl(seat - u * room, seat, ((dk or dims["dk"]) + 0.6) / 2))

    # Every servo attachment is one length, so the robot shares its screw stock (2026-10-26): DIN 84 M2x6 in the
    # horns, TP 2x6 in the case corners (XGO-Duck's casing screw length on the same servo).
    HORN_SCREW_L = 6
    CASE_SCREW_L = 6
    CASE_WALL = {"F": 3.5, "B": 4.5}  # the case end walls' threaded depth (see the case frame above)

    def horn_screws(self, sid, plate, t, which, group, label, holes=None, flush=False):
        """Four DIN 84 M2x6 screws through `plate` (t thick, lying on the horn face; at least 3.4 mm) into the
        horn's tapped holes, 2.3 to 2.6 mm deep (the holes are 2.7 deep); a counterbore takes up any extra plate
        thickness (flush: deep enough to sink the heads, for a plate with a part right against its far face). A
        pocket in the plate clears the horn's centre screw head. Returns t, the plate's outer face under the heads."""
        z0, out = (0.0, 1) if which == "drive" else (-29.0, -1)
        L = self.HORN_SCREW_L
        # Engagement e = L - (t - c) within 2.3..2.6 mm, with no counterbore or one at least 0.6 mm deep (the
        # shallowest that works), at least 1.2 mm of plate under the head.
        options = [c / 10 for c in [0] + list(range(6, int((t - 1.2) * 10) + 1))
                   if 2.3 <= L - t + c / 10 <= 2.6 and (not flush or c / 10 >= dh.M2["k"] + 0.2)]
        if not options:
            raise ValueError("J%d %s horn: a %g mm plate is too thin for an M2x%g (HORN_PLATE_T)" % (sid, which, t, L))
        c = min(options, key=lambda c: (c, abs(L - t + c - 2.45)))  # shallowest counterbore
        u = self.sd(sid, 0, 0, -out)
        self.bore(plate, self.scyl(sid, (0, 0, z0 - out * 0.1), (0, 0, z0 + out * (SERVO_HORN_SCREW_PROUD[which] + 0.3)),
                                   3.1), "pocket for the J%d %s horn's centre screw head" % (sid, which))
        for k, (x, y) in enumerate(holes or self.HORN_HOLES):
            seat = self.sp(sid, x, y, z0 + out * (t - c))
            self.clamp_hole(plate, seat, u, t - c, 2.0, cb=c, dk=dh.M2["dk"], k=dh.M2["k"])
            self.screw("%s %s horn %d" % (label, which, k + 1), group, 2.0, L, seat, u, kind="din84")
        return t

    def case_screws(self, sid, plate, face, corners, t, group, label):
        """TP 2x6 thread-forming screws through `plate` (t thick, lying on case face "F" or "B") into the case's
        corner holes, gripping the end wall's 1.6 mm hole (CASE_WALL): at least 0.2 mm more than the fastener
        check's 85 % of the wall, the tip at most 2 mm into the bore behind it. A counterbore sinks the head where
        the plate is too thick (closest to 0.3 mm over that minimum), leaving at least 1.2 mm of plate under it."""
        z0, out = (-3.0, 1) if face == "F" else (-26.0, -1)
        wall, L = self.CASE_WALL[face], self.CASE_SCREW_L
        grip = max(2.3, min(4.0, 0.85 * wall)) + 0.2
        options = [c / 10 for c in [0] + list(range(6, int((t - 1.2) * 10) + 1))
                   if grip <= min(L - t + c / 10, wall) and L - t + c / 10 <= wall + 2.0]
        if not options:
            raise ValueError("J%d case %s: no counterbore in a %g mm plate gives a TP 2x%g its grip" % (sid, face, t, L))
        c = min(options, key=lambda c: (c > 0, abs(L - t + c - grip - 0.1)))
        u = self.sd(sid, 0, 0, -out)
        hole_ids = {(8, 7.5): 1, (-8, 7.5): 2, (8, -22.5): 3, (-8, -22.5): 4}
        for k, (x, y) in enumerate(corners):
            seat = self.sp(sid, x, y, z0 + out * (t - c))
            self.clamp_hole(plate, seat, u, t - c, 2.0, cb=c)
            self.screw("%s case %s%d" % (label, face, hole_ids.get((x, y), k + 1)), group, 2.0, L, seat, u)

    def mate(self, m, owner, name):
        """opMateConnector + its name."""
        self.mates.append({"name": name, "matrix": m, "owner": owner})

    # O = horn outer-face centre, zA = horn axis (out of the horn), yA = from the horn toward the near (top) end of the case.
    # body_y: the case's top end, when the case is turned about the shaft from the mate frame's yA (the mate frames,
    # and so the joints' zero, stay those of yA). idler_group: the idler horn (it turns free on its hub) as a part of
    # its own in that group, for a plate screwed to it that stays with the case; otherwise it goes with the drive horn.
    # idler=False: the idler horn and its centre screw are left off (a plate lies on the back face round the hub).
    def servo(self, O, zA, yA, model, bus_id, label, body_group, horn_group, body_y=None, idler_group=None,
              idler=True):
        cs = cs_matrix(O, yA.cross(zA), zA)
        body_cs = cs_matrix(O, body_y.cross(zA), zA) if body_y is not None else cs
        case, horns = servo_shapes()
        case_visuals = [servo_visual(s, horn=False) for s in case.Solids]
        body = Body(case)
        transform(body, body_cs)
        self.finish(body, "Servo %d %s (%s)" % (bus_id, model, label), C_HD_CASE, body_group, multi=True,
                    meta={"disc_visuals": case_visuals})
        sets = [([x for x in horns.Solids if idler or x.BoundBox.ZMax >= -0.01], "Horn %d" % bus_id, horn_group)]
        if idler_group is not None:
            idler = [x for x in horns.Solids if x.BoundBox.ZMax < -0.01]
            sets = [([x for x in horns.Solids if x.BoundBox.ZMax >= -0.01], "Horn %d" % bus_id, horn_group),
                    (idler, "Horn %d idler" % bus_id, idler_group)]
        bodies = []
        for solids, name, group in sets:
            bodies.append(Body(Part.makeCompound(solids)))
            transform(bodies[-1], body_cs)
            self.finish(bodies[-1], name, C_HORN_DRIVE, group, multi=True,
                        meta={"disc_visuals": [servo_visual(x, horn=True) for x in solids]})
        horn = bodies[0]  # the drive horn: the joint's mate
        if idler_group is not None:
            self.bond(bodies[1], body, "J%d idler horn on the case's idler hub (turns free; the plate on it holds it)" % bus_id)
        self.mate(cs, body, "J%d servo" % bus_id)
        self.mate(cs, horn, "J%d horn" % bus_id)
        self.servos[bus_id] = {"body": body, "horn": horn, "frame": body_cs, "group": body_group, "horn_group": horn_group}

    # ---- joint bearings (17x23x4) ---------------------------------------------------------------
    # The link on a drive horn turns in a bearing right outside it (as the XGO-Duck's hips and Mico v2's legs): the
    # outer race is pressed into a seat of the part that holds the case, the inner race onto a 17 mm boss of the
    # link that reaches down to the horn face. Side loads and bending go into the case's part, not the output shaft.

    def bearing_boss(self, sid, plate=5.9):
        """The link's 17 mm boss from the drive horn face out to its plate (`plate` mm out), with a shoulder under
        the bearing's inner race."""
        return fuse([self.scyl(sid, (0, 0, 0), (0, 0, plate + 0.01), BEARING_ID / 2),
                     self.scyl(sid, (0, 0, BEARING_W), (0, 0, BEARING_W + 0.5), BEARING_SHOULDER_R)])

    def bearing_seat(self, sid, host):
        """Cut the bearing's seat in `host` (a plate on the case's drive face, 3 mm, and a ring round the bearing):
        a lip under the outer race clears the drive horn and the inner race."""
        self.bore(host, self.scyl(sid, (0, 0, -3.1), (0, 0, 0.01), BEARING_LIP_R),
                  "clearance round the J%d drive horn and the bearing's inner race (a lip under its outer race)" % sid)
        self.bore(host, self.scyl(sid, (0, 0, 0), (0, 0, BEARING_W + 0.1), BEARING_OD / 2),
                  "seat of the J%d bearing (outer race pressed in)" % sid)

    def bearing(self, sid, label, outer_host, inner_host, outer_group, inner_group):
        outer = self.scyl(sid, (0, 0, 0), (0, 0, BEARING_W), BEARING_OD / 2)
        cut(outer, self.scyl(sid, (0, 0, -0.1), (0, 0, BEARING_W + 0.1), BEARING_RACES_R[1]))
        inner = self.scyl(sid, (0, 0, 0), (0, 0, BEARING_W), BEARING_RACES_R[0])
        cut(inner, self.scyl(sid, (0, 0, -0.1), (0, 0, BEARING_W + 0.1), BEARING_ID / 2))
        self.finish(outer, "Bearing %s outer race (%s)" % (BEARING_SIZE, label), C_STEEL, outer_group)
        self.finish(inner, "Bearing %s inner race (%s)" % (BEARING_SIZE, label), C_STEEL, inner_group)
        self.bond(outer, outer_host, "%s bearing's outer race pressed into its seat" % label)
        self.bond(inner, inner_host, "%s bearing's inner race pressed onto the %g mm boss" % (label, BEARING_ID))

    def leg(self, s, ids):
        side = "L" if s > 0 else "R"
        sn = "left " if s > 0 else "right "
        gYaw = "Hip yaw " + side
        gY = "Hip yoke " + side
        gTh = "Thigh " + side
        gS = "Shin " + side
        gF = "Foot " + side

        def X(a):  # leg x coordinate (original layout + LEG_OUT), mirrored for the right leg
            return (a + LEG_OUT) * s

        yw, hr, hp, kn, an = ids
        # Hip yaw: under the pelvis (lifted by HIP_YAW_LIFT), horn down, its length front to back with the near
        # end forward, its axis 5.3 mm behind the leg plane. Hip roll: upright under it, near end up, horn forward.
        yh = -16 - HIP_ROLL_FWD  # hip-roll drive horn face
        hx, zr = HIP_X * s, HIP_ROLL_Z
        self.servo(v(hx, HIP_YAW_Y, zr + 13.5 + HIP_YAW_BOSS), v(0, 0, -1), v(0, -1, 0), HD1910, yw, sn + "hip yaw",
                   "Torso", gYaw, idler=False)  # the pelvis plate lies on its back face
        self.servo(v(hx, yh, zr), v(0, -1, 0), v(0, 0, 1), HD1910, hr, sn + "hip roll", gYaw, gY)
        ubr = self.hip_yaw(s, yw, hr, gYaw)
        # Hip-pitch servo beside the roll servo, outboard, drive horn inward: its case is on the thigh, its drive
        # horn on the hip bracket. Thigh: the hip-pitch and knee cases end to end in one plane, far ends together, the
        # knee horn THIGH_ALONG straight under the hip-pitch horn (KNEE_Y, KNEE_Z).
        xd = THIGH_X  # both drive horn faces
        self.servo(v(X(xd), 0, HIP_PITCH_Z), v(-s, 0, 0), v(0, 1, 0), HD1910, hp, sn + "hip pitch", gTh, gY,
                   body_y=v(0, *THIGH_HP_DIR), idler_group=gTh)
        self.servo(v(X(xd), KNEE_Y, KNEE_Z), v(-s, 0, 0), v(0, 0, -1), HD1910, kn, sn + "knee", gTh, gS,
                   body_y=v(0, *THIGH_KN_DIR), idler_group=gTh)
        # Hip bracket, a plain L of two flat plates in one band of height (z1..z2: 10 mm either side of the roll and
        # pitch bosses, which are level): plate A across the front of the roll case on the roll drive horn, its inner
        # end a half disc round the horn, out to plate B, which runs straight back between the roll and pitch servos
        # past the pitch drive horn, its back end a half disc round that horn, and turns in the hip-pitch bearing on a
        # 17 mm boss onto the pitch drive horn. (The roll idler horn turns free.) Plate A stands on a 17 mm boss through the roll
        # bearing (a shoulder under its inner race), clear of the hip-yaw bracket's lower front screw heads.
        ya1, ya2 = yh - 8.9, yh - 5.9  # plate A
        xb1, xb2 = xd - 8.9, xd - 5.9  # plate B
        z1, z2 = HIP_PITCH_Z - 10, zr + 10  # (the top as before over the roll axis: clear of the yaw cradle)
        xa = HIP_X - 10  # plate A's inner end (body x, mirrored): the roll case's inner side
        plate_a = rounded_box(s * xa, X(xb2 + 20), ya1, ya2, z1, z2, "y", 10)  # corners rounded, then the outer
        cut(plate_a, mk_box(X(xb2), X(xb2 + 21), ya1 - 1, ya2 + 1, z1 - 1, z2 + 1))  # end cut square into plate B
        plate_b = rounded_box(X(xb1), X(xb2), ya1 - 20, 10, z1, z2, "x", 10)
        cut(plate_b, mk_box(X(xb1 - 1), X(xb2 + 1), ya1 - 21, ya1, z1 - 1, z2 + 1))
        band = fuse([plate_a, plate_b])
        # Its edges run tangent into the rounded ends, which round_corners can't follow: filleted here instead.
        band.shape = band.shape.makeFillet(1.0, band.shape.Edges)
        bracket = fuse([band, self.bearing_boss(hr), self.bearing_boss(hp)])
        self.horn_screws(hr, bracket, 8.9, "drive", gY, "J%d" % hr)
        self.horn_screws(hp, bracket, 8.9, "drive", gY, "J%d" % hp)
        self.finish(bracket, "Hip bracket " + side, C_FUR, gY)
        self.bearing(hr, sn + "hip roll", ubr, bracket, gYaw, gY)

        # Thigh, two plates (Mico v2's thigh): the bearing plate, THIGH_PLATE_T on the drive faces of both cases (two screws
        # in each case's far-end corner holes: the near ones lie under the bearings), holds the hip-pitch and knee
        # bearings in rings round the drive horns; the outer plate, 4 mm, is screwed to both idler horns. An idler
        # horn turns free on its hub, so the outer plate, held at two axes, stays with the cases and ties them.
        # Both plates are the two cases' outlines, round each horn: one straight bar from the hip-pitch horn down past
        # the knee horn (THIGH_ALONG along it).
        def outline(hw, z1, z2):  # (round at both ends: the bar ends at each axis, in its disc)
            return [self.sbox(hp, -hw, hw, -THIGH_ALONG, 0, z1, z2), self.sbox(kn, -hw, hw, -26, 0, z1, z2)] + \
                [self.scyl(sid, (0, 0, z1), (0, 0, z2), hw) for sid in (hp, kn)]

        r_th = BEARING_OD / 2 + 1.5
        plate = Body(round_plate_outline(fuse(outline(r_th, -3, THIGH_PLATE_T - 3)).shape, v(1, 0, 0), 8, 4))
        add_to(plate, *[self.scyl(sid, (0, 0, -3), (0, 0, BEARING_W), r_th) for sid in (hp, kn)])
        for sid in (hp, kn):
            self.bearing_seat(sid, plate)
            self.case_screws(sid, plate, "F", [(8, -22.5), (-8, -22.5)], THIGH_PLATE_T, gTh, "J%d" % sid)
        self.finish(plate, "Thigh bearing plate " + side, C_BLACK, gTh)
        thigh = Body(round_plate_outline(fuse(outline(14, -33, -29)).shape, v(1, 0, 0), 8, 4))
        for sid in (hp, kn):
            self.horn_screws(sid, thigh, 4.0, "idler", gTh, "J%d" % sid)
        self.finish(thigh, "Thigh " + side, C_FUR, gTh)
        self.bearing(hp, sn + "hip pitch", plate, bracket, gTh, gY)

        # Ankle as on Mico v2: the ankle servo stands upright under the knee (near end down, horns at the bottom),
        # its case on the shin. Shin: one inner plate (the shank), turning in the knee bearing on a 17 mm boss onto
        # the knee drive horn, down onto the ankle case's drive face (two screws in its far-end corner holes: the
        # near ones lie under the bearing), holding the ankle bearing in a ring round the drive horn. Foot: a cup
        # under the case, an inner cheek on a 17 mm boss through that bearing onto the ankle drive horn and an outer
        # cheek on the idler horn. The axis sits ANKLE_Z up, so the case's near end (13.8 mm swing radius) clears
        # the tray's floor at any ankle angle; the case's far end stays below the knee case's swing.
        xs = xb2  # shin plate's outer face: on the ankle case's drive face
        za = ANKLE_Z
        r_an = BEARING_OD / 2 + 1.5
        # The shank, one outline: the 20 mm disc round the knee flaring straight down to 24 mm at the ankle axis
        # (inside the bearing ring there), so 22 mm across at the ankle case's screws (KNEE_Y = 0: straight down).
        # One even SHIN_T slab (2026-10-27): the ankle bearing's ring no longer stands proud of a thinner plate, so
        # the inner face is flat and the shin prints lying on it with no support, the knee boss standing up (its
        # bearing shoulder runs down to the slab, so it doesn't overhang the boss).
        shin = fuse([flared_plate(X(xs - SHIN_T), X(xs), (KNEE_Y, KNEE_Z), 10, 12, za),
                     mk_cyl(v(X(xs - SHIN_T), 0, za), v(X(xs), 0, za), r_an),
                     self.bearing_boss(kn), self.scyl(kn, (0, 0, BEARING_W), (0, 0, 5.91), BEARING_SHOULDER_R)])
        self.servo(v(X(xs - 3), 0, za), v(-s, 0, 0), v(0, 0, -1), HD1910, an, sn + "ankle", gS, gF)
        self.bearing_seat(an, shin)
        self.case_screws(an, shin, "F", [(8, -22.5), (-8, -22.5)], SHIN_T, gS, "J%d" % an)
        self.horn_screws(kn, shin, 5.9 + SHIN_T, "drive", gS, "J%d" % kn)
        self.finish(shin, "Shin " + side, C_FUR, gS)
        self.bearing(kn, sn + "knee", plate, shin, gTh, gS)

        # Foot and sole share one finished outline, split at SOLE_T by split_soles after edge finishing.
        # The base is SOLE_T + 3.9 mm thick, flat underneath, its outline rounded by FOOT_R and its bottom edges by FOOT_BOTTOM_R.
        # The cheeks stand on it either side of the ankle case (inner 3 mm on the drive horn's boss, outer 4 mm on the
        # idler horn), their outer faces flush with its sides, each a disc round the ankle axis flaring down into the
        # block's top through a FOOT_CHEEK_FILLET concave curve. The block's top outline and the cheeks' outer outlines
        # are one smooth edge, rounded in one fillet: FOOT_TOP_R at the toe and heel, narrowing round the corners to
        # FOOT_RIM_R along the sides and over the cheeks (the inner one is 3 mm thick). Footprint Harambot's own,
        # longer than Mico v2's: 8 mm back under the ankle and 14 mm longer at the heel, so the centre of gravity
        # sits over the middle of the feet.
        ci, co = xs - 3 - 8.9, xs - 3 + 29  # inner cheek's inner face, outer cheek's horn face
        x1, x2, y1, y2 = ci, co + 4, -36, 38  # footprint (leg x)
        z_floor = SOLE_T + 3.9
        block = rounded_box(X(x1), X(x2), y1, y2, 0, z_floor, "z", FOOT_R)
        block.shape = block.shape.makeFillet(FOOT_BOTTOM_R, [e for e in block.shape.Edges if e.BoundBox.ZMax < 0.01])
        hw = CHEEK_FLANGE_HW  # the pad under the bolt-on cheek's flange (fused before the rounding: cheap there)
        pad = rounded_box(X(co - CHEEK_FLANGE_W), X(co + 1), -hw, hw, z_floor - 1, CHEEK_SPLIT_Z + CHEEK_FLANGE_T, "z", 3)
        foot = fuse([block, self.bearing_boss(an), pad] + [flared_plate(X(xa), X(xb), (0, za), 11, 18, z_floor, FOOT_CHEEK_FILLET,
                                                                   z_floor - 1) for xa, xb in ((ci, ci + 3), (co, co + 4))])

        def on_rim(e):  # the block's top outline, and the cheeks' outlines in the block's two sides
            t0, t1 = e.ParameterRange
            ps = [e.valueAt(t) for t in (t0, (t0 + t1) / 2, t1)]
            if ps[1].z < z_floor - 0.01:
                return False
            if any(all(abs(p.x - X(a)) < 0.01 for p in ps) for a in (x1, x2)):
                return True
            q = [abs(ps[1].x - (X(x1) + X(x2)) / 2) - (x2 - x1) / 2 + FOOT_R, abs(ps[1].y - (y1 + y2) / 2) - (y2 - y1) / 2 + FOOT_R]
            d = math.hypot(max(q[0], 0), max(q[1], 0)) + min(max(q), 0) - FOOT_R  # to the footprint's outline
            return abs(ps[1].z - z_floor) < 0.01 and abs(d) < 0.01

        foot.shape = foot.shape.makeFilletVarying([e for e in foot.shape.Edges if on_rim(e)],
                                                  lambda p: FOOT_TOP_R if min(abs(p.y - y1), abs(p.y - y2)) < 0.05 else FOOT_RIM_R)
        # The outer cheek comes off the finished foot as its own part (CHEEK_SPLIT_Z), with a flange on a pad of the
        # foot's floor: the foot slides onto the drive horn's bearing with nothing to spread, then the cheek goes
        # down beside the idler horn and is screwed to it and to the pad.
        # (The pad was built CHEEK_FLANGE_T taller: its top is the flange, which goes with the cheek.)
        split = mk_box(X(co - CHEEK_FLANGE_W - 1), X(x2 + 1), y1 - 1, y2 + 1, CHEEK_SPLIT_Z, za + 30)
        cheek = Body(foot.shape.common(split.shape))
        cheek.shape = cheek.shape.Solids[0] if len(cheek.shape.Solids) == 1 else cheek.shape
        cut(foot, split)
        gC = "Ankle cheek " + side
        self.horn_screws(an, foot, 8.9, "drive", gF, "J%d" % an)
        self.horn_screws(an, cheek, 4.0, "idler", gF, "J%d" % an)
        self.bearing(an, sn + "ankle", shin, foot, gS, gF)
        self.finish(foot, "Foot " + side, C_FOOT, gF)
        self.finish(cheek, gC, C_FOOT, gF)
        up, xc = v(0, 0, 1), X(co - CHEEK_SCREW_X)
        tf = fl.THREAD_FORMING[2.0]
        cut(cheek, mk_cyl(v(xc, 0, CHEEK_SPLIT_Z - 0.01), v(xc, 0, CHEEK_SPLIT_Z + CHEEK_PILOT), tf["pilot"] / 2))
        seat = v(xc, 0, CHEEK_SCREW_SEAT)
        cut(foot, mk_cyl(seat, v(xc, 0, CHEEK_SPLIT_Z + 0.01), tf["clear"] / 2))
        cut(foot, mk_cyl(v(xc, 0, SOLE_T), seat, (tf["dk"] + 0.6) / 2))  # counterbore, open under the sole
        self.screw("ankle cheek %s" % side, gF, 2.0, CHEEK_SCREW_L, seat, up)
        # (No thigh/shin front cover plates: they were cosmetic only, and the shin plate cut into the ankle servo.)

    def hip_yaw(self, s, yw, hr, group):
        """Mount the hip-yaw case under the pelvis and hang the hip-roll case from the yaw horn in one U bracket
        that turns in a bearing held by the yaw case's cradle (returned: it holds the hip-roll bearing)."""
        pelvis = self.pelvis
        yh = -16 - HIP_ROLL_FWD  # hip-roll drive horn face
        zr = HIP_ROLL_Z
        x1, x2 = (HIP_X - 10) * s, (HIP_X + 10) * s  # the roll case's sides
        # U bracket (three plates): a 4 mm top plate on the roll case's upper end with a 17 mm boss up through the
        # yaw bearing to the yaw horn (four screws up through plate and boss into the horn), a 7 mm front plate on the
        # roll case's front face holding the roll bearing (two screws in the case's lower corner holes: the upper ones
        # lie under the bearing) and a 3 mm back plate round the idler horn (four screws in its corner holes). The horn
        # screws go in from below before the roll case is hung on.
        bracket = fuse([mk_box(x1, x2, yh, yh + 29, zr + 9.5, zr + 13.5),
                        self.bearing_boss(yw, plate=HIP_YAW_BOSS),
                        mk_box(x1, x2, yh - BEARING_W, yh + 3, zr - 24.5, zr + 13.5),
                        mk_cyl(v(HIP_X * s, yh - BEARING_W, zr), v(HIP_X * s, yh + 3, zr), BEARING_OD / 2 + 1.5),  # round the seat
                        mk_box(x1, x2, yh + 26, yh + 29, zr - 24.5, zr + 13.5)])
        self.bearing_seat(hr, bracket)
        self.bore(bracket, self.scyl(hr, (0, 0, -25.9), (0, 0, -29.1), HORN_CLEAR_R), "clearance round the hip-roll idler horn")
        corners = [(8, 7.5), (-8, 7.5), (8, -22.5), (-8, -22.5)]
        self.case_screws(hr, bracket, "F", corners[2:], 3.0 + BEARING_W, group, "J%d" % hr)
        self.case_screws(hr, bracket, "B", corners, 3.0, group, "J%d" % hr)
        self.horn_screws(yw, bracket, 4.0 + HIP_YAW_BOSS, "drive", group, "J%d" % yw, flush=True)  # heads sunk: the roll case is under them
        self.finish(bracket, "Hip yaw bracket " + ("L" if s > 0 else "R"), C_BLACK, group)

        # Yaw case: in the hip-yaw cradle, a part of its own shared by both yaw cases (C-shaped seen from the side),
        # under the pelvis plate. It starts round the drive horn as the seat of the yaw bearing (outer race pressed
        # in, a lip over it, in a ring standing BEARING_W proud of the plate, 1 mm clear of the U bracket's top plate),
        # runs back under the whole front face as one 3 mm plate across both legs and rolls up round the cases' far
        # (rear) ends as a 2.5 mm back wall to the pelvis plate; its middle (x +-15) carries on back 4 mm and up
        # through a slit in the pelvis plate as the battery wall (torso). Between the two cases a web fills the 14 mm
        # gap from the plate up to the pelvis plate: solid at the front, round the cradle's insert, hollow and open
        # at the top behind it (weight, print time), its 2 mm side walls along the cases' inner faces. The cases' outer sides stay open (the bus plug goes straight into
        # the outboard socket). Each side adds its half (x from 0 outward). Assembly: each case drops into the cradle
        # from above and two screws up through the cradle's plate into its far-end corner holes hold it; the bearing
        # is pressed in. Then the cradle goes up under the pelvis plate, its battery wall through the slit, each idler
        # hub (r 2.5, 2.5 mm proud, the idler horn left off) into a round hole in the plate, the cases' back faces
        # against the plate; two M2 screws retain the captured web against the pelvis plate.
        cradle = self.cradle
        # Blind from below: a HUB_SKIN skin closes its top (the hub, 2.5 mm proud, stays 0.1 mm under it).
        self.bore(pelvis, self.scyl(yw, (0, 0, -25.9), (0, 0, -29 + HUB_SKIN), 3.0),
                  "clearance pocket over the J%d idler hub (its idler horn is left off)" % yw)
        xs = sorted((-HIP_X * s, 10 * s))  # from the body's centre plane to the case's outer side
        yf = SERVO_FAR_END
        add_to(cradle, self.sbox(yw, *xs, yf - 2.5, 9.5, -3, 0),  # the plate
               self.scyl(yw, (0, 0, -3), (0, 0, BEARING_W), BEARING_OD / 2 + 1.5),  # the ring round the bearing's seat
               self.sbox(yw, *xs, yf - 2.5, yf, -26, 0),  # the back wall
               self.sbox(yw, *sorted((-HIP_X * s, -10 * s)), yf - 2.5, 9.5, -26, 0),  # half the web
               mk_box(*sorted((0, 15 * s)), self.sp(yw, 0, yf, 0).y, 33 + BATT_CLEAR + 3,  # on to the battery wall
                      self.sp(yw, 0, 0, 0).z, self.sp(yw, 0, 0, -26).z))
        self.bore(cradle, mk_box(*sorted((0, (HIP_X - 12) * s)), 6.0, self.sp(yw, 0, yf, 0).y,
                                 self.sp(yw, 0, 0, -3).z, self.sp(yw, 0, 0, -26.1).z),
                  "the web between the hip-yaw cases is hollow behind its insert (weight, print time)")
        self.bearing_seat(yw, cradle)
        self.bore(cradle, self.sbox(yw, -HORN_CLEAR_R, HORN_CLEAR_R, 0, 20, -3.1, 0.01),
                  "slot the J%d drive horn slides along when the case goes into its cradle from the front" % yw)
        self.bore(cradle, self.sbox(yw, -3.4, 3.4, 0, 20, -0.1, SERVO_HORN_SCREW_PROUD["drive"] + 0.3),
                  "slot the J%d drive horn's centre screw head slides along through the bearing ring" % yw)
        self.case_screws(yw, cradle, "F", [(8, -22.5), (-8, -22.5)], 3.0, "Torso", "J%d" % yw)
        self.bearing(yw, ("left " if s > 0 else "right ") + "hip yaw", cradle, bracket, "Torso", group)
        if s < 0:  # both halves of the web are there: the cradle's screw into the pelvis plate (in front of the chest wall)
            z = self.sp(yw, 0, 0, -26).z  # the pelvis plate's underside
            for k, x in enumerate((-3.5, 3.5), 1):
                label = "hip yaw cradle %d" % k
                seat = v(x, 0, z + 3)
                self.clamp_hole(pelvis, seat, Vector(0, 0, -1), 3.0, 2.0)
                self.insert(label, "Torso", 2.0, v(x, 0, z), Vector(0, 0, -1), cradle)
                self.screw(label, "Torso", 2.0, 6, seat, Vector(0, 0, -1), kind="din84")
        return bracket

    def body_frame_cable_recesses(self):
        """Half-depth circuit-like tracks in the pelvis underside, from hip-yaw plug pockets to the backpack.

        A broad shallow pocket extends inward above each outboard socket for plug access. The wire rises into a rectangular recessed track,
        turns inside the original shell-fixing islands, and exits at the outer backpack floor slit. The frame keeps
        a continuous roof; the cradle is unchanged. Only the two fixed feed sections are modelled.
        """
        plug_l, plug_w, plug_h = FRAME_CABLE_PLUG
        radius = FRAME_CABLE_BEND
        socket = self.sp(14, 10, -8.75, -18.45)
        xs, ys, zs = socket.x, socket.y, socket.z
        plate_z = self.sp(14, 0, 0, -26).z
        tool_r = FRAME_CABLE_D / 2 + FRAME_CABLE_CLEAR
        track_z = plate_z + FRAME_CABLE_DEPTH - tool_r
        start = v(xs + plug_l, ys, zs)
        bend = start + v(FRAME_CABLE_STRAIGHT, 0, 0)
        up = bend + v(radius, 0, radius)
        upright = v(up.x, ys, track_z - radius)
        assert upright.z > up.z, "frame cable entry needs room for its vertical rise"
        trace = v(up.x, ys - radius, track_z)
        trunk_x = trace.x - 2 * radius
        front_y = trace.y - radius
        inward = v(trace.x - radius, front_y, track_z)
        trunk = v(trunk_x, trace.y, track_z)
        rear = v(trunk_x, FRAME_CABLE_REAR_Y, track_z)
        corner = rear + v(-radius, radius, 0)
        slot_x = sum(BP_FLOOR_SLITS[-1][:2]) / 2
        approach = v(slot_x + radius, corner.y, track_z)
        exit_point = v(slot_x, corner.y + radius, track_z)
        lift_start = v(slot_x, BP_PART_Y + 3, track_z)
        lift_end = lift_start + v(0, radius, radius)
        end = v(slot_x, lift_end.y, track_z + radius + 5)
        root2 = math.sqrt(2)

        def line(a, b):
            return Part.LineSegment(a, b).toShape()

        def arc(a, b, c):
            return Part.Arc(a, b, c).toShape()

        edges = [line(start, bend),
            arc(bend, bend + v(radius / root2, 0, radius * (1 - 1 / root2)), up), line(up, upright),
            arc(upright, v(up.x, ys - radius + radius / root2, track_z - radius + radius / root2), trace),
            arc(trace, v(trace.x - radius + radius / root2, trace.y - radius / root2, track_z), inward),
            arc(inward, v(inward.x - radius / root2, trace.y - radius / root2, track_z), trunk),
            line(trunk, rear), arc(rear, rear + v(-radius + radius / root2, radius / root2, 0), corner),
            line(corner, approach),
            arc(approach, v(approach.x - radius / root2, exit_point.y - radius / root2, track_z), exit_point),
            line(exit_point, lift_start),
            arc(lift_start, lift_start + v(0, radius / root2, radius * (1 - 1 / root2)), lift_end), line(lift_end, end)]
        wire = Part.Wire(edges)

        def tube(r):
            profile = Part.Wire([Part.makeCircle(r, start, v(1, 0, 0))])
            return wire.makePipeShell([profile], True, False)

        # A vertical rectangular cutter gives flat floors and straight walls, including around the bends.
        # Sweep each planar section separately and unite them, keeping the cutter a valid solid at the joins.
        sections = []
        for edge in edges[4:11]:
            p = edge.valueAt(edge.FirstParameter)
            t = edge.tangentAt(edge.FirstParameter)
            n = v(-t.y, t.x, 0)
            low, high = v(p.x, p.y, plate_z - .1), v(p.x, p.y, plate_z + FRAME_CABLE_DEPTH)
            pts = [low - n * tool_r, low + n * tool_r, high + n * tool_r, high - n * tool_r]
            profile = Part.Wire(Part.makePolygon(pts + [pts[0]]).Edges)
            sections.append(Body(Part.Wire([edge]).makePipeShell([profile], True, False)))
        groove = fuse(sections).shape
        pocket = mk_box(xs - FRAME_CABLE_POCKET_INSET, up.x + 2,
                        ys - plug_w / 2 - FRAME_CABLE_POCKET_SIDE_CLEAR,
                        ys + plug_w / 2 + FRAME_CABLE_POCKET_SIDE_CLEAR,
                        plate_z - .1, plate_z + FRAME_CABLE_DEPTH).shape
        plug = mk_box(xs + .2, xs + plug_l, ys - plug_w / 2, ys + plug_w / 2,
                      zs - plug_h / 2, zs + plug_h / 2).shape
        cable = tube(FRAME_CABLE_D / 2)
        self.frame_cable_routes = []
        protected = [mk_cyl(v(*p["meta"]["head_at"]) - v(0, 0, .2),
                            v(*p["meta"]["head_at"]) + v(0, 0, 3.2), FRAME_CABLE_SEAT_R)
                     for p in self.parts if p["name"].startswith("Screw shell lug ")]
        protection = fuse(protected)
        for sign, side in ((1, "L"), (-1, "R")):
            def mirrored(shape):
                return shape.copy() if sign > 0 else shape.mirror(v(0, 0, 0), v(1, 0, 0))
            route_cut, pocket_cut = Body(mirrored(groove)), Body(mirrored(pocket))
            cut(route_cut, protection)
            cut(pocket_cut, protection)
            self.bore(self.pelvis, pocket_cut,
                      f"cable: half-depth hip-yaw {side} connector access pocket in the body frame underside (1.5 mm roof)")
            self.bore(self.pelvis, route_cut,
                      f"cable: rectangular recessed track from hip-yaw {side} plug pocket to the backpack bottom slit (1.5 mm roof)")
            feed = Body(mirrored(cable))
            self.finish(feed, f"Cable hip yaw {side} to backpack (fixed feed)", C_BLACK, "Torso",
                        meta=dict(flex=False, d=FRAME_CABLE_D, bend_r=radius, length=wire.Length,
                                  envelope_estimate=True, partial_harness=True, source="parts/PARTS.md: HD-1910 AMP2.0-3P"))
            self.bond(feed, self.pelvis, "fixed feed laid into the frame's underside recess, supported by its servo "
                                       "plug and harness retention in the backpack; leave service slack inside")
            self.frame_cable_routes.append(dict(side=side, socket=[sign * xs, ys, zs], slot_x=sign * slot_x,
                plate_z=plate_z, track_z=track_z, plug=mirrored(plug), wire=mirrored(wire), cable=feed,
                groove=route_cut.shape, pocket=pocket_cut.shape))

    def lift(self, dz):
        """Move everything built so far up by dz: parts, fastener seats, mate frames, servo frames, bore tools."""
        m = Matrix()
        m.move(Vector(0, 0, dz))
        for p in self.parts:
            transform(p["body"], m)
            if "head_at" in p["meta"]:
                p["meta"]["head_at"][2] += dz
            if "top_at" in p["meta"]:
                p["meta"]["top_at"][2] += dz
            if "centerline_mm" in p["meta"]:
                for point in p["meta"]["centerline_mm"]:
                    point[2] += dz
        for mt in self.mates:
            mt["matrix"] = m.multiply(mt["matrix"])
        for sv in self.servos.values():
            sv["frame"] = m.multiply(sv["frame"])
        self.imu_mount = m.multiply(self.imu_mount)
        self.bus_mount = m.multiply(self.bus_mount)
        self.front_pi_mount = m.multiply(self.front_pi_mount)
        self.camera_mount = m.multiply(self.camera_mount)
        for r in self.reasons:
            r["tool"] = r["tool"].copy()
            r["tool"].translate(Vector(0, 0, dz))

    def arm(self, s, ids):
        side = "L" if s > 0 else "R"
        sn = "left " if s > 0 else "right "
        gSh = "Shoulder " + side
        gU = "Upper arm " + side
        gFo = "Forearm " + side
        dU = ARM_UPPER_EXT
        dL = ARM_UPPER_EXT + ARM_FORE_EXT

        def X(a):  # arm x coordinate outside the shoulder-pitch servo (original layout + ARM_OUT), mirrored
            return (a + ARM_OUT) * s

        sp_, sr, el = ids
        self.servo(v(43 * s, 0, 190), v(s, 0, 0), v(0, 0, 1), HD1910, sp_, sn + "shoulder pitch", "Torso", gSh,
                   idler=False)  # the neck mount lies on its back face
        # Bracket: flange on the shoulder-pitch drive horn, a round stem out through the shell to a cap over the
        # shoulder-roll case's far end. The roll case lies flat along x, horn forward at its outer end; tabs along
        # both case faces take four screws in its far-end corner holes.
        self.servo(v(X(68), -16, 190), v(0, -1, 0), v(s, 0, 0), HD1910, sr, sn + "shoulder roll", gSh, gU)
        sh = fuse([mk_cyl(v(43 * s, 0, 190), v((43 + HORN_PLATE_T) * s, 0, 190), 12),
                   mk_cyl(v(46 * s, 0, 190), v(X(41), 0, 190), 9),
                   self.sbox(sr, -12, 12, -27.5, -24.5, -28.5, -0.5),
                   self.sbox(sr, -12, 12, -27.5, -19, -3, -0.5), self.sbox(sr, -12, 12, -27.5, -19, -28.5, -26)])
        self.case_screws(sr, sh, "F", [(8, -22.5), (-8, -22.5)], 2.5, gSh, "J%d" % sr)
        self.case_screws(sr, sh, "B", [(8, -22.5), (-8, -22.5)], 2.5, gSh, "J%d" % sr)
        flange = self.horn_screws(sp_, sh, HORN_PLATE_T, "drive", gSh, "J%d" % sp_)
        # The stem covers the horn screws: a bore down its axis from the cap's outer face to the flange passes the
        # screws (heads out to r 7.9) and a long screwdriver. The bracket goes on before the roll servo, whose case end
        # closes the bore.
        self.bore(sh, self.scyl(sp_, (0, 0, flange), (0, 0, X(68) * s - 24.5 - 43 + 0.5), 8.0),
                  "tool access: the J%d horn screws go in through the stem" % sp_)
        self.finish(sh, "Shoulder bracket " + side, C_BLACK, gSh)

        # Upper arm, one piece: a plate on each shoulder-roll horn (drive in front, idler behind), both down to a
        # collar round the elbow case's far end only, as wide as the collar edge to edge (upper_arm_shape); the
        # collar's tabs on both case faces take four screws in its far-end corner holes. The rest of the elbow
        # servo, its bus sockets included, stays open.
        ua = upper_arm_shape(s)
        self.servo(v(X(82), 0, 140 - dU), v(s, 0, 0), v(0, 0, -1), HD1910, el, sn + "elbow", gU, gFo)
        cut(ua, self.sbox(el, -10, 10, -24.5, 9.5, -26, -3))
        self.case_screws(el, ua, "F", [(8, -22.5), (-8, -22.5)], 2.5, gU, "J%d" % el)
        self.case_screws(el, ua, "B", [(8, -22.5), (-8, -22.5)], 2.5, gU, "J%d" % el)
        self.horn_screws(sr, ua, HORN_PLATE_T, "drive", gU, "J%d" % sr)
        self.horn_screws(sr, ua, HORN_PLATE_T, "idler", gU, "J%d" % sr)
        self.finish(ua, "Upper arm " + side, C_FUR, gU)

        # Forearm, one printed piece (2026-10-21; was a yoke, a palm on two screws and a bonded contact-switch pad):
        # a plate on each side of the elbow servo (outer on the drive horn, inner on the idler horn) growing out of
        # the rounded palm block (forearm_shape).
        fa = forearm_shape(s)
        self.horn_screws(el, fa, HORN_PLATE_T, "drive", gFo, "J%d" % el)
        self.horn_screws(el, fa, HORN_PLATE_T, "idler", gFo, "J%d" % el)
        # (The FeatureScript builds finger tubes and tips here and immediately deletes them; skipped.)
        self.finish(fa, "Forearm " + side, C_FUR, gFo)

    def torso(self):
        ctr = v(*TORSO_CENTER)
        outer = mk_ell(ctr, *TORSO_R)
        shell = Body(outer.shape.copy())
        cut(shell, mk_ell(ctr, *torso_r(-2.5)))
        # Open bottom: a cone from the shell centre (68 deg from straight down), so the rim is square to the wall;
        # it meets the shell at z 160 at the sides and 162 front and back, over the pelvis plate (z 160..163).
        self.bore(shell, Body(Part.makeCone(0, 120 * math.tan(math.radians(68)), 120, ctr, Vector(0, 0, -1))),
                  "open bottom: the shell slips down over the pelvis plate")
        # Trim the rim level with the pelvis plate's underside (z 160).
        cut(shell, mk_box(-200, 200, -200, 200, 0, 160))
        # (No front shin recesses since 2026-11-20, the user: the belly is closed, and hip flexion is limited to
        # 2.2 rad instead, where the shin and the thigh's bearing plate come within 0.5 mm of the shell at 2.24.)
        top = []
        # (x +-21.5: 1.2 mm round the neck-pitch horn screw heads, which stand 1 mm further out since they are M2x6)
        for px, py in self.rounded_rect_points(-21.5, 21.5, TORSO_NECK_FRONT_Y, 28, 6, n=OUTLINE_N_RECT):
            q = 1 - (px / TORSO_R[0]) ** 2 - ((py - ctr.y) / TORSO_R[1]) ** 2
            top.append(v(px, py, ctr.z + TORSO_R[2] * math.sqrt(max(q, 0.0))))
        self.bore(shell, self.mirror_x_half(self.footprint_cone(ctr, top)),
                  "neck opening: the neck-pitch servo's top, the neck bracket and the neck cables pass through")
        # Shoulder openings: cones from the shell centre, so the cut edges stay square to the wall (a straight
        # cylinder along x leaves a knife edge where it leaves the curved shell).
        for s in (1, -1):
            d = normalize(v(52 * s, -ctr.y, 190 - ctr.z))  # aim at the unchanged shoulder shaft after deepening
            self.bore(shell, Body(Part.makeCone(0, 70 * math.tan(math.radians(16.5)), 70, ctr, d)),
                      "shoulder opening: the shoulder bracket stem passes through and turns in it")
        # Shoulder slots (the user, 2026-11-20): a vertical slot from each shoulder opening down through the rim,
        # so the shell slides down onto the body frame with both arms already assembled. About as wide (y) as the
        # opening where it leaves the outer face (its outline traced by rays along the cone, on the +x side), up to
        # the opening's mid-height. At the back it stops TORSO_ARM_SLOT_LUG_GAP short of the side shell lug
        # (x 40, y 20, added below), which keeps its place. Upright sides, square to the side wall. Cut on the
        # +x half; the mirror below makes the -x one.
        d = normalize(v(52, -ctr.y, 190 - ctr.z))
        e1 = normalize(d.cross(Vector(0, 0, 1)))
        e2 = d.cross(e1)
        ta = math.tan(math.radians(16.5))
        rim = []
        for k in range(360):
            r = d + (e1 * math.cos(math.radians(k)) + e2 * math.sin(math.radians(k))) * ta
            t = 1 / math.sqrt(sum((c / R) ** 2 for c, R in zip((r.x, r.y, r.z), TORSO_R)))
            rim.append(ctr + r * t)
        w = normalize(v(40, 20 - 10, 0))  # the side lug's footprint (as in the lug loop below): its inner edge
        lug_y = 20 - w.y * 3.5 - w.x * 6.2
        y0, y1 = min(p.y for p in rim), min(max(p.y for p in rim), lug_y - TORSO_ARM_SLOT_LUG_GAP)
        z1 = (min(p.z for p in rim) + max(p.z for p in rim)) / 2
        self.bore(shell, mk_box(TORSO_ARM_SLOT_X0, 200, y0, y1, 0, z1),
                  "shoulder slot: the shoulder bracket stem slides up it as the shell goes on over assembled arms")
        self.arm_slot = (y0, y1, z1, min(p.y for p in rim), max(p.y for p in rim))
        # Cut one x half and mirror it: a centreline hole through the full ellipsoid's periodic face makes
        # OpenCascade lose the shell. This also keeps the back exactly left/right symmetric.
        common(shell, mk_box(0, 200, -200, 200, 0, 600))
        # (The backpack replaces the board's shell posts; its window takes the back wall behind the partition.)
        self.bore(shell, self.backpack_outline(BP_HALF_X + BP_WALL + BP_FIT, BP_WINDOW_Z0,
                                               self.backpack_top() + BP_FIT, BP_R_OUT + BP_FIT, BP_PART_Y, 120),
                  "backpack window: the box stands in the back wall from its partition rearward (0.2 mm all round, "
                  "open through the rim below, so the shell lifts off past the box)")
        shell.shape = self.mirror_x_half(shell).shape
        # Apply the same openings to the smaller rear ellipsoid before joining the two skins. Cutting the
        # bottom cone through an already fused pair at its apex can make OpenCascade discard the skin.
        rear = mk_ell(ctr, *torso_r(0, rear=True))
        cut(rear, mk_ell(ctr, *torso_r(-2.5, rear=True)))
        for reason in [r for r in self.reasons if r["body"] is shell]:
            if reason["reason"].startswith("backpack window:"):
                common(rear, mk_box(0, 200, -200, 200, 0, 600))
            cut(rear, Body(reason["tool"].copy()))
        rear.shape = self.mirror_x_half(rear).shape
        common(shell, mk_box(-200, 200, -200, ctr.y, 0, 600))
        common(rear, mk_box(-200, 200, ctr.y, 200, 0, 600))
        shell.shape = fuse([shell, rear]).shape
        # The curved side skin beside the window used to extend 2.29 mm behind the partition. End both sides
        # on the backpack's front plane so the visible seam stays straight instead of bulging over the box.
        self.bore(shell, mk_box(-200, 200, BP_PART_Y, 120, 0, 600),
                  "backpack seam: trim the torso side skin flush with the partition front plane")
        self.finish(shell, "Torso shell", C_FUR, "Torso")
        self.shell = shell

        # Belly: the outer BELLY_T of the shell wall inside the belly outline (a cone from the shell centre, so
        # the colour boundary is square to the surface), flush with the fur. It is a cream inlay of the shell: one
        # part, one print, two filaments (joined at the end of torso()). A plain oval, clear of the rim.
        foot = [self.ell_front(ctr, torso_r(0.75),
                               BELLY_HALF_W * math.cos(math.pi / 2 + 2 * math.pi * k / OUTLINE_N),
                               BELLY_CENTER_Z + BELLY_HALF_H * math.sin(math.pi / 2 + 2 * math.pi * k / OUTLINE_N))
                for k in range(OUTLINE_N)]
        belly = Body(shell.shape.copy())
        common(belly, self.footprint_cone(ctr, foot))
        cut(belly, mk_ell(ctr, *torso_r(-BELLY_T)))
        cut(shell, belly, glue=True)
        self.belly = belly

        # Pelvis plate: the shell's inner section at the rim (z = 160), 0.3 mm inside it, straight up 3 mm (the
        # wall only widens above, so the shell slips down over it).
        rim = common(torso_envelope(-2.8), mk_box(-100, 100, -100, 100, 159, 160))
        tops = [f for f in rim.shape.Faces if abs(f.BoundBox.ZMax - 160) < 1e-6
                and abs(f.BoundBox.ZMin - 160) < 1e-6]
        plate = fuse([Body(f.extrude(Vector(0, 0, 3))) for f in tops])
        pelvis = plate
        self.bore(pelvis, self.backpack_outline(BP_HALF_X + BP_WALL + BP_FIT, BP_WINDOW_Z0,
                                               self.backpack_top() + BP_FIT, BP_R_OUT + BP_FIT,
                                               BP_PART_Y - BP_FIT, 120),
                  "backpack clearance: the body frame stops at the shell's rear window, with 0.2 mm clearance; "
                  "the backpack attaches to the shell")
        self.finish(pelvis,"Body frame (pelvis, chest)", C_BLACK, "Torso")
        self.pelvis = pelvis

        # Out to the shoulder-pitch cups' outer faces (x +-42.5, torso_mounts), so each cup's face wall runs on flush
        # into the wall's end: one face, no step beside the cup's screws.
        chest = mk_box(-42.5, 42.5, CHEST_FRONT_Y, 13.5, 163, 198)
        # The chest frame is printed in one piece with the pelvis plate: the body frame.
        add_to(pelvis, chest)
        self.chest = pelvis

        # Battery on the pelvis plate, against the chest wall, in front of the battery wall, BATT_CLEAR off the pack:
        # the back wall of the hip-yaw cradle (a part of its own, hip_yaw) run up through a slit in the pelvis plate.
        # The pack goes in from above (before the torso shell goes on); the shell's wall over it stops it lifting and
        # holds it endwise.
        # Hiwonder 7.4 V 2200 mAh 10C: two 18650 cells side by side in shrink wrap, 69.5 x 37 x 19 mm (no CAD
        # published: placeholder from the spec sheet), stood on its long edge, the cells along x one above the other.
        battery = fuse([mk_cyl(v(-34.75, 23.5, z), v(34.75, 23.5, z), 9.5) for z in (172.5, 190.5)]
                       + [mk_box(-34.75, 34.75, 14, 33, 172.5, 190.5)])
        self.finish(battery, "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)", C_BATT, "Torso")
        yb = 33 + BATT_CLEAR  # the battery wall's front face
        cradle = mk_box(-15, 15, yb, yb + 3, 160, 200)
        self.bore(pelvis, mk_box(-15.2, 15.2, yb - 0.2, yb + 3.2, 159.9, 163.1),
                  "slit: the hip-yaw cradle's back wall runs up through the pelvis plate as the battery wall")
        self.finish(cradle, "Hip yaw cradle (and battery wall)", C_BLACK, "Torso")
        self.cradle = cradle

        # IMU on the front of the chest wall, between the shoulder-pitch servos. Turn the board 90 degrees
        # in its plane: STEP x -> up, y -> robot's right, components toward the belly. Its 22.86 mm width
        # leaves 2.57 mm each side inside the neck mount; the upper STEMMA QT socket leads toward the head.
        # Four 3 mm-high, 6 mm-diameter bosses carry the existing DIN 84 M2x6 screws and RX-M2x4 inserts.
        # The 5 mm blind pilots leave 1 mm of chest wall behind them. Fit the inserts and upper cable before
        # fitting the neck mount and torso shell; the exact mating plug and flexing neck route remain to validate.
        imu_y = CHEST_FRONT_Y - IMU_STANDOFF
        imu_cs = cs_matrix(v(IMU_SIZE[1] / 2, imu_y, IMU_CHEST_Z), Vector(0, 0, 1), Vector(0, -1, 0))
        self.imu_mount = imu_cs  # lifted with the torso and exported for the simulator's sensor site
        holes = [imu_cs.multiply(Vector(hx, hy, 0)) for hx, hy in IMU_HOLES]
        add_to(pelvis, *[mk_cyl(v(h.x, imu_y, h.z), v(h.x, CHEST_FRONT_Y + 0.01, h.z), IMU_BOSS_R)
                        for h in holes])
        for k, h in enumerate(holes, 1):
            self.insert("IMU %d" % k, "Torso", 2.0, h, Vector(0, 1, 0), pelvis)
        imu = Body(imu_shape())
        transform(imu, imu_cs)
        self.finish(imu, "IMU Adafruit BNO085 breakout (9-DoF, on-chip fusion, I2C)", C_PCB, "Torso", multi=True)
        for k, h in enumerate(holes):
            self.screw("IMU %d" % (k + 1), "Torso", 2.0, 6, h + Vector(0, -IMU_PCB_T, 0),
                       Vector(0, 1, 0), kind="din84")

        # Waveshare directly behind the belly, landscape, components inward. The four posts stand on the shell's
        # wall behind the cream belly inlay, so the cream layers carry nothing.
        # Fit the adapter and low-profile pigtails to the removed shell. Install the IMU on the body frame
        # first; the entire shell/adapter assembly then lowers into place without covering its screw access.
        bus_cs = cs_matrix(v(BUS_SIZE[0] / 2, BUS_BACK_Y + BUS_PCB_T, BUS_BOTTOM_Z),
                           Vector(-1, 0, 0), Vector(0, 1, 0))
        self.bus_mount = bus_cs
        bus_holes = [bus_cs.multiply(v(hx, hy, -BUS_PCB_T)) for hx, hy in BUS_HOLES]
        belly_wall = mk_ell(ctr, *torso_r(-BELLY_T))  # the belly's inner face: shell parts behind it stop here
        for h in bus_holes:
            post = mk_cyl(h, h + v(0, -30, 0), BUS_BOSS_R)
            common(post, belly_wall)
            add_to(shell, post)
        for k, h in enumerate(bus_holes, 1):
            self.insert("Waveshare %d" % k, "Torso", 2.0, h, Vector(0, -1, 0), shell)
        adapter = Body(step_shape(BUS_STEP).copy())
        transform(adapter, bus_cs)
        self.finish(adapter, "Waveshare Bus Servo Adapter (A)", C_PCB, "Torso", multi=True)
        for k, h in enumerate(bus_holes, 1):
            self.screw("Waveshare %d" % k, "Torso", 2.0, 6, h + v(0, BUS_PCB_T, 0),
                       Vector(0, -1, 0), kind="din84")
        # Tie eyes beside the board have transverse tunnels, so ties never pass through the outer belly.
        # UART goes up the front/side toward the neck; D/V/G follows the side toward the rear powerboard.
        for x in BUS_TIE_X:
            eye = mk_box(x - 2.5, x + 2.5, -70, BUS_BACK_Y + 3, BUS_TIE_Z - 4, BUS_TIE_Z + 4)
            common(eye, belly_wall)
            add_to(shell, eye)
            self.bore(shell, mk_box(x - 2.6, x + 2.6,
                                    BUS_TIE_BACK_Y - BUS_TIE_SIZE[0], BUS_TIE_BACK_Y,
                                    BUS_TIE_Z - BUS_TIE_SIZE[1] / 2, BUS_TIE_Z + BUS_TIE_SIZE[1] / 2),
                      "cable: side tie-eye tunnel for the belly-mounted Waveshare UART and D/V/G pigtails (room for three 18 AWG leads)")
        # Upper tie eyes (the user, 2026-11-20): more eyes like the two above, high on the inside of the shell for
        # cable management, each with the same 5 x 5 mm tunnel (BUS_TIE_SIZE) along the wall: per side one at the
        # front beside the belly, tunnel upright, toward the neck opening, and two on the side wall above the
        # shoulder servo, tunnels fore and aft (TORSO_TIE_EYES). Each stands 1.5 mm round its tunnel and reaches
        # into the wall, short of the cream layer and the outer face.
        cap = torso_envelope(-BELLY_T - 0.1)
        for kind, a, b in TORSO_TIE_EYES:
            for s in (1, -1):
                if kind == "side":  # a = y, b = z: on the side wall, tunnel along y
                    rr = torso_r(-2.5, rear=a > ctr.y)
                    q = 1 - ((a - ctr.y) / rr[1]) ** 2 - ((b - ctr.z) / rr[2]) ** 2
                    P = v(s * rr[0] * math.sqrt(q), a, b)
                    t0 = Vector(0, 1, 0)
                else:  # "front": a = |x|, b = z: on the front wall, tunnel up the wall
                    rr = torso_r(-2.5)
                    q = 1 - (a / rr[0]) ** 2 - ((b - ctr.z) / rr[2]) ** 2
                    P = v(s * a, ctr.y - rr[1] * math.sqrt(q), b)
                    t0 = Vector(0, 0, 1)
                g = P - ctr
                n = normalize(v(-g.x / rr[0] ** 2, -g.y / rr[1] ** 2, -g.z / rr[2] ** 2))  # inward
                t = normalize(t0 - n * t0.dot(n))
                m = cs_matrix(P, t, n)
                hy, hz = BUS_TIE_SIZE[1] / 2, BUS_TIE_SIZE[0]
                eye = mk_box(-2.5, 2.5, -hy - 1.5, hy + 1.5, -3, 0.3 + hz + 1.5)
                transform(eye, m)
                common(eye, cap)
                add_to(shell, eye)
                tunnel = mk_box(-2.6, 2.6, -hy, hy, 0.3, 0.3 + hz)
                transform(tunnel, m)
                self.bore(shell, tunnel, "cable: upper tie-eye tunnel for harness management inside the torso shell")
        self.bond(battery, pelvis, "battery held between the chest wall, the pelvis plate and the strap, "
                                   "and from above and endwise by the torso shell")

        # Power perf board (32 x 52 mm), long edge across the body, in the backpack: solder face toward the partition
        # (BP_STANDOFF off it), components rearward under the lid. Two M2 posts on the partition take it at the user's
        # two drilled holes; four stops 0.3 mm short of its corners keep it from rocking. The component layout is not
        # modelled; the backpack leaves 9.2 mm + 1.5 mm over the board.
        pb_y, pb_t, pb_x = PB_Y, PB_T, PB_W / 2
        pb_z = (163 + PB_PLATE_CLEAR, 163 + PB_PLATE_CLEAR + PB_H)
        pb_zc = (pb_z[0] + pb_z[1]) / 2
        pboard = mk_box(-pb_x, pb_x, pb_y, pb_y + pb_t, *pb_z)
        holes = [(s * PB_MOUNT_X, pb_zc + PB_MOUNT_DZ) for s in (-1, 1)]
        for x, z in holes:
            cut(pboard, mk_cyl(v(x, pb_y - 0.1, z), v(x, pb_y + pb_t + 0.1, z), PB_MOUNT_D / 2))
        self.finish(pboard, f"Power board ({PB_H:g} x {PB_W:g} mm perf board: 7.4 V to 5 V, TTL bus hub)", C_PCB, "Torso")
        self.backpack(holes, pb_z)

        # Shell lugs: blocks inside the shell wall resting on the pelvis plate; screws from below through the
        # plate into M2 inserts: one front fixing, paired fixings at the back and sides.
        for k, (px, py, count, top) in enumerate(((0, -26, 1, 169), (0, TORSO_REAR_LUG_Y, 2, 171),
                                                (40, 20, 2, 171), (-40, 20, 2, 171))):
            if k == 1:  # the rear fixing is gone: the backpack stands in its place (see MicoRobot.backpack)
                continue
            P = v(px, py, 163)
            w = normalize(v(px, py - 10, 0))
            n = Vector(-w.y, w.x, 0)
            half = 3.5 if count == 1 else 6.2
            # Widen tangentially, keeping the battery and power-board clearance inside the shell.
            pts = [P - w * 3.5 + n * half, P + w * TORSO_LUG_REACH + n * half,
                   P + w * TORSO_LUG_REACH - n * half, P - w * 3.5 - n * half]
            lug = Body(Part.Face(Part.makePolygon(pts + [pts[0]])).extrude(Vector(0, 0, top - 163)))
            common(lug, mk_ell(ctr, *torso_r(0, rear=py >= ctr.y)))
            cut(lug, belly)  # the front lug stops at the belly's inner face
            add_to(shell, lug)
            for j, shift in enumerate((0,) if count == 1 else (-3.2, 3.2), 1):
                at = P + n * shift
                label = "shell lug %d.%d" % (k + 1, j)
                self.insert(label, "Torso", 2.0, at, Vector(0, 0, 1), shell)
                seat = at - v(0, 0, 3)
                self.clamp_hole(pelvis, seat, Vector(0, 0, 1), 3, 2.0)
                self.screw(label, "Torso", 2.0, 6, seat, Vector(0, 0, 1), kind="din84")

        # One print: the shell with the belly as its cream inlay, its last solid (visual_parts shows it cream; the
        # print STEP keeps both solids, one per filament). Nothing is added to the shell after this.
        assert len(shell.shape.Solids) == 1 and len(belly.shape.Solids) == 1
        shell.shape = Part.makeCompound([shell.shape.Solids[0], belly.shape.Solids[0]])
        part = next(p for p in self.parts if p["body"] is shell)
        part["multi"] = True
        part["meta"]["inlay"] = ("belly", C_CREAM, 1)

        # (The FeatureScript builds the old XL330 tendon drives, servos 60/61 and their spools, here and
        # immediately deletes them to keep its ids stable; skipped.)

    @staticmethod
    def backpack_cable_slit(xa, xb, za, zb, y0, y1):
        """Stepped cable opening: the upper branch stays inside the dome instead of notching its outer skin."""
        side = 1 if xa > 0 else -1
        low, high = sorted((abs(xa), abs(xb)))
        inner, outer = low - BP_SLIT_INSET, high - BP_SLIT_INSET
        step, top = BP_SLIT_STEP_Z, BP_SLIT_STEP_Z + BP_SLIT_BRIDGE_H
        points = [(low, za), (high, za), (high, top), (outer, top),
                  (outer, zb), (inner, zb), (inner, step), (low, step)]
        poly = [v(side * x, y0, z) for x, z in points]
        return Body(Part.Face(Part.makePolygon(poly + [poly[0]])).extrude(v(0, y1 - y0, 0)))

    @staticmethod
    def backpack_top():
        """Outer top of the backpack (z, before HIP_YAW_LIFT)."""
        return 163 + PB_PLATE_CLEAR + PB_H + BP_CEIL_GAP_Z + BP_CABLE_Z + BP_WALL  # 223.7

    @staticmethod
    def backpack_outline(half_x, z0, z1, r, y0, y1, r_bottom=0.0, n=24):
        """A prism along +y from y0 to y1 over a rectangle in x/z (half_x either side of the centreline) with top
        corners of radius r and bottom corners of radius r_bottom (0: square)."""
        def arc(cx, cz, a0, a1, rad):
            if rad <= 0:
                return [(cx, cz)]
            return [(cx + rad * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                     cz + rad * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
        pts = (arc(half_x - r_bottom, z0 + r_bottom, -90, 0, r_bottom) + arc(half_x - r, z1 - r, 0, 90, r)
               + arc(-half_x + r, z1 - r, 90, 180, r) + arc(-half_x + r_bottom, z0 + r_bottom, 180, 270, r_bottom))
        if r_bottom <= 0:  # a square corner is its point, not the arc's centre
            pts = ([(half_x, z0)] + arc(half_x - r, z1 - r, 0, 90, r) + arc(-half_x + r, z1 - r, 90, 180, r)
                   + [(-half_x, z0)])
        poly = [Vector(px, y0, pz) for px, pz in pts]
        return Body(Part.Face(Part.makePolygon(poly + [poly[0]])).extrude(Vector(0, y1 - y0, 0)))

    def backpack(self, holes, pb_z):
        """The backpack: a black box in a window of the torso's back, holding the power board. It runs down to the
        shell's rim by 6 mm, with matching round top and bottom corners. The pelvis plate stops at the shell's rear
        window, clear of the box. Its
        front wall is a thin partition (BP_PART_T) toward the body frame, with slits for the harnesses. The board
        sits on two posts on the partition; a lid, on four screws into posts in the box's corners, closes the rear
        and vents it. Two upper and two lower corner M2x6 screws go forward through the partition into shell bosses;
        the backpack has no fixings to the body frame. Three floor slots open through the partition's bottom edge.
        Assembly: shell off the frame; lay lower harnesses into the floor slots; attach the box to the shell with
        the lid and board off; fit the board and harnesses, then the lid. Lower the shell/backpack assembly onto the
        frame. Hub-end plugs using the closed side slits are fitted after threading; bundle sizes are estimates."""
        shell = self.shell
        hx, wall = BP_HALF_X, BP_WALL
        y0, y1 = BP_PART_Y, BP_PART_Y + BP_PART_T
        y_lid = PB_Y + PB_T + BP_COMP_H + BP_COMP_CLEAR  # the box's rear edge and the lid's front face
        z0, z1 = BP_BOTTOM_Z, self.backpack_top()
        zc = (z0 + z1) / 2  # centre the ventilation panel on the lid
        box = self.backpack_outline(hx + wall, z0, z1, BP_R_OUT, y0, y_lid, r_bottom=BP_R_OUT)
        cut(box, self.backpack_outline(hx, z0 + wall, z1 - wall, BP_R_IN, y1, y_lid + 1, r_bottom=BP_R_IN))
        # One fixing pattern drives the posts, lid bores, inserts and screws. Keep the whole posts inside the
        # rounded outer corners, with overlap into the side walls, so they cannot form bumps on the outside.
        lug_posts = [(sx * (hx + wall - BP_LID_FIX_INSET), z) for sx in (-1, 1)
                     for z in (z0 + BP_LID_FIX_INSET, z1 - BP_LID_FIX_INSET)]
        posts = [mk_cyl(v(x, y1 - 0.5, z), v(x, y_lid, z), BP_LID_POST_R) for x, z in lug_posts]
        for x, z in holes:  # the board's two posts, on the partition
            posts.append(mk_cyl(v(x, y1 - 0.5, z), v(x, PB_Y, z), 3.0))
        for sx in (-1, 1):  # stops, 3 mm in from each corner of the board
            for z in (pb_z[0] + PB_STOP_EDGE, pb_z[1] - PB_STOP_EDGE):
                posts.append(mk_cyl(v(sx * (PB_W / 2 - PB_STOP_EDGE), y1 - 0.5, z),
                                    v(sx * (PB_W / 2 - PB_STOP_EDGE), PB_Y - 0.3, z), 1.6))
        add_to(box, *posts)
        for xa, xb, za, zb, what in BP_SLITS:
            tool = self.backpack_cable_slit(xa, xb, za, zb, y0 - BP_SLIT_APPROACH, y1 + 0.5)
            self.bore(box, tool,
                      f"cable: slit through the backpack partition for the {what} harnesses (plugs fitted after threading)")
        floor_slot_end = y0 + (y_lid - y0) * BP_FLOOR_OPEN_FRACTION
        for xa, xb, what in BP_FLOOR_SLITS:
            self.bore(box, mk_box(xa, xb, y0 - 0.5, floor_slot_end,
                                  z0 - 0.5, z0 + wall + BP_FLOOR_SLIT_H),
                      f"cable: open floor slot in the backpack for the {what} harness (lay in before attaching the box)")
        self.finish(box, "Backpack", C_BLACK, "Torso")
        for k, (x, z) in enumerate(holes, 1):
            self.insert("backpack board %d" % k, "Torso", 2.0, v(x, PB_Y, z), Vector(0, -1, 0), box)
            self.screw("backpack board %d" % k, "Torso", 2.0, 6, v(x, PB_Y + PB_T, z), Vector(0, -1, 0), kind="din84")
        lid = self.backpack_outline(hx + wall, z0, z1, BP_R_OUT, y_lid, y_lid + wall, r_bottom=BP_R_OUT)
        for k, (x, z) in enumerate(lug_posts, 1):
            self.clamp_hole(lid, v(x, y_lid + wall, z), Vector(0, -1, 0), wall, 2.0)
        vents = [mk_cyl(v(radius * math.sin(2 * math.pi * k / count), y_lid - 0.5,
                          zc + radius * math.cos(2 * math.pi * k / count)),
                        v(radius * math.sin(2 * math.pi * k / count), y_lid + wall + 0.5,
                          zc + radius * math.cos(2 * math.pi * k / count)), TORSO_VENT_R).shape
                 for radius, count in BP_VENT_RINGS for k in range(count)]
        self.bore(lid, Body(Part.makeCompound(vents)),
                  "backpack ventilation: filled circular panel in the lid for passive airflow over the board")
        self.finish(lid, "Backpack lid", C_BLACK, "Torso")
        for k, (x, z) in enumerate(lug_posts, 1):
            self.insert("backpack lid %d" % k, "Torso", 2.0, v(x, y_lid, z), Vector(0, -1, 0), box)
            self.screw("backpack lid %d" % k, "Torso", 2.0, 6, v(x, y_lid + wall, z), Vector(0, -1, 0), kind="din84")
        # Lower corners attach to the shell, clear of the trimmed frame. Sideways roots join each insert boss
        # to the remaining shell beside its rear window, without entering the battery/cradle space.
        for k, sx in enumerate((-1, 1), 1):
            x, z = sx * BP_BOTTOM_FIX_X, BP_BOTTOM_FIX_Z
            root_x = sorted((x, sx * (hx + wall + 2)))
            root = mk_box(*root_x, y0 - 7, y0, z - 3, z + 3)
            common(root, torso_envelope())
            add_to(shell, root, mk_cyl(v(x, y0, z), v(x, y0 - 7, z), 3.0))
            add_to(box, mk_cyl(v(x, y1 - 0.01, z), v(x, y1 + 0.4, z), 3.0))
            self.clamp_hole(box, v(x, y1 + 0.4, z), Vector(0, -1, 0), BP_PART_T + 0.4, 2.0)
            xs = x - sx * BP_BOTTOM_SLOT  # inward end of the slot; the M2 head (3.8 mm) still bears on both sides
            self.clamp_hole(box, v(xs, y1 + 0.4, z), Vector(0, -1, 0), BP_PART_T + 0.4, 2.0)
            self.bore(box, mk_box(*sorted((x, xs)), y1 - 1.7, y1 + 1.4, z - 1.2, z + 1.2),
                      "fastener: lower backpack screw hole slotted 0.5 mm inward, to take the printed torso's 70-71 mm insert spacing")
            self.insert("backpack bottom %d" % k, "Torso", 2.0, v(x, y0, z), Vector(0, -1, 0), shell)
            self.screw("backpack bottom %d" % k, "Torso", 2.0, 6, v(x, y1 + 0.4, z), Vector(0, -1, 0), kind="din84")
        # Internal top lugs, set in front of the curved shell edge. Screws enter
        # rearward from inside the torso; blind inserts are in the box's forward posts.
        # Each shell root is one block (2026-11-20, the user: the old boss-plus-fin looked untidy): a 10.4 mm-tall
        # rounded profile (R2 corners) from a flat inner face at |x| 27 (clear of the upper slit's approach) out
        # into the side wall, merged with the inner skin and leaving the exterior intact.
        for k, sx in enumerate((-1, 1), 1):
            x, z = sx * BP_TOP_FIX_X, BP_TOP_FIX_Z
            seat_y, insert_y = y0-9.2, y0-6.6
            prof=[v(sx*px,seat_y,pz) for px,pz in self.rounded_rect_points(27,hx+wall+2,z-5.2,z+5.2,2.0,n=48)]
            root=Body(Part.Face(Part.makePolygon(prof+[prof[0]])).extrude(v(0,y0-1.2-seat_y,0)))
            common(root,torso_envelope(-1.2))
            # The box's 6.6 mm-long post passes through the root: its 3.3 mm bore would break through the inner
            # face by 0.3 mm, so the bore opens inward as a clean U slot instead of leaving a sliver.
            cut(root,fuse([mk_cyl(v(x,insert_y,z),v(x,y0+1,z),3.3),
                           mk_box(*sorted((x,sx*20)),insert_y,y0+1,z-3.3,z+3.3)]))
            add_to(shell,root)
            self.clamp_hole(shell,v(x,seat_y,z),v(0,1,0),2.6,2.0,dk=dh.M2["dk"],k=dh.M2["k"])
            add_to(box,mk_cyl(v(x,insert_y,z),v(x,y1+.01,z),BP_TOP_POST_R))
            # Web on the post's inner side (2026-11-25, the user: the trimmed post would snap at its thin neck): it
            # fills the shell root's inward U slot (z +-3.3) with 0.5 mm to spare, from the post to |x| 27.3 (the
            # root's flat face; the upper slit approach stays at |x| <= 26.5), and runs the post's length into the
            # partition, so the base stays thick where the shell skin trims the post's upper outer side.
            add_to(box,mk_box(*sorted((sx*BP_TOP_WEB_X,x)),insert_y,y1+.01,z-BP_TOP_WEB_HZ,z+BP_TOP_WEB_HZ))
            # Foot at the partition: forward of the shell root's face (y0-1.2) the space below and outside the post is
            # free, so the base flares into a 1 mm pad there; the trim below keeps it clear of the shell's skin.
            add_to(box,mk_box(*sorted((sx*BP_TOP_WEB_X,sx*34.5)),y0-1.0,y1+.01,z-4.8,z+1.0))  # top at z+1: no nub past the skin
            self.insert("backpack top %d"%k,"Torso",2.0,v(x,insert_y,z),v(0,1,0),box,depth=5.0)
            self.screw("backpack top %d"%k,"Torso",2.0,6,v(x,seat_y,z),v(0,1,0),kind="din84")
        # Trim the upper posts clear of the shell (2026-11-25, the user: they did not go into the printed shell).
        # Just in front of the partition each post crossed the shell's curved skin by the window (16 mm3 at R3,
        # 8.7 at R2.5). Shell material near the post, shifted BP_POST_CLEAR in 14 directions, stands in for an
        # offset of the shell and is cut from the post only; the shell itself is unchanged.
        c = BP_POST_CLEAR
        dirs = [(s * c, 0, 0) for s in (-1, 1)] + [(0, s * c, 0) for s in (-1, 1)] + [(0, 0, s * c) for s in (-1, 1)]
        dirs += [(a * c / 3 ** .5, b * c / 3 ** .5, d * c / 3 ** .5) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]
        for sx in (-1, 1):
            x, z = sx * BP_TOP_FIX_X, BP_TOP_FIX_Z
            near = Body(shell.shape.copy())
            common(near, mk_box(x - 6, x + 6, y0 - 9, y0 + 1, z - 6, z + 6))
            copies = []
            for d in dirs:
                s = near.shape.copy(); s.translate(v(*d)); copies.append(Body(s))
            tool = fuse(copies)
            common(tool, mk_box(*sorted((sx * (BP_TOP_WEB_X - 0.1), sx * 34.6)), y0 - 7, y0,
                                z - 4.9, z + BP_TOP_WEB_HZ + 0.1))
            cut(box, tool)
        self.bond(lid, box, "lid held by four screws; the box by two upper and two lower corner screws through the "
                            "partition into shell bosses")
        self.backpack_body, self.backpack_lid = box, lid

    def torso_mounts(self):
        """Servo mounts on the torso, once the arm and neck servos exist."""
        chest = self.chest
        # (The hip servos are mounted in leg() / hip_yaw(), after the upper body is lifted.)
        # Shoulder pitch: each case's far end stands in a cup on the pelvis plate, one block with the plate and the
        # chest wall behind it: a 2.5 mm floor (case bottom at z = 165.5) and walls round the case up to z = 171, the
        # two on its faces 2.5 mm, the front one 1.8 mm; four screws through the face walls into the far-end corners.
        for sid in (30, 40):
            cup = self.sbox(sid, -12, 12, -27.5, -19, -28.5, -0.5)
            pocket = self.sbox(sid, -10.2, 10.2, SERVO_FAR_END, 0, -26, -3)  # the case's end, sliding in from above
            bb = pocket.shape.BoundBox
            cut(cup, pocket)
            # The chest wall is the cup's back wall: between the face walls the pocket runs to the wall's front face
            # (y 10.5), not 0.3 mm short of it, which left a ledge along the wall at the cup's top. The face walls
            # keep their full width, so they stay joined to the chest wall.
            cut(cup, mk_box(bb.XMin, bb.XMax, 10.0, CHEST_FRONT_Y, bb.ZMin, 172))
            common(cup, torso_envelope(-3.0))  # 0.5 mm inside the torso shell
            add_to(chest, cup)
            self.case_screws(sid, chest, "F", [(8, -22.5), (-8, -22.5)], 2.5, "Torso", "J%d" % sid)
            self.case_screws(sid, chest, "B", [(8, -22.5), (-8, -22.5)], 2.5, "Torso", "J%d" % sid)
        # Neck pitch: its case's far end stands on the neck mount, a U bracket between the shoulder-pitch servos (a
        # part of its own, not of the body frame). Its arms lie on the shoulder-pitch cases' back faces (their idler
        # horns left off; a relief round each idler hub), starting above the bus sockets so plugs, latches and
        # cable exits can be reached from below. Two screws in each case's near-end
        # corner holes; its base runs across under the neck-pitch case (clear of the chest wall behind), and tabs up
        # both neck case faces take four screws in its far-end corner holes. Screwed before the torso shell goes on.
        z0 = NECK_PITCH_Z + SERVO_FAR_END
        xa = 17 - NECK_MOUNT_T  # arms' inner faces (the shoulder cases' back faces at x +-17)
        zt = NECK_PITCH_Z - NECK_MOUNT_TAB_TOP  # the side tabs' top
        mount = fuse([mk_box(xa, 17, -12, 10, NECK_MOUNT_BOTTOM_Z, z0),
                      mk_box(-17, -xa, -12, 10, NECK_MOUNT_BOTTOM_Z, z0),
                      mk_box(-17, 17, -12, 10, z0 - NECK_MOUNT_T, z0),
                      # Side tabs on the neck case faces (x +-11.5) as thick as the arms reach (out to x +-17), so
                      # each side is one flat face from the arm's foot to the tab's top (2026-11-04).
                      # They run up beside the case to NECK_MOUNT_TAB_TOP under the axis and stop there, flat (the thin
                      # skin that rose above them, between the J51 socket and its horn, was removed 2026-11-04).
                      # Above the chest wall (top z 198) the mount runs back to y 12, so the J51 screws' counterbores
                      # (5.1 mm at y +8) keep a wall behind them.
                      mk_box(11.5, 17, -12, NECK_MOUNT_BACK_Y, z0 - 0.01, zt),
                      mk_box(-17, -11.5, -12, NECK_MOUNT_BACK_Y, z0 - 0.01, zt),
                      mk_box(-17, 17, 10 - 0.01, NECK_MOUNT_BACK_Y, z0 - NECK_MOUNT_T, z0),
                      mk_box(xa, 17, 10 - 0.01, NECK_MOUNT_BACK_Y, NECK_MOUNT_BACK_Z, z0),
                      mk_box(-17, -xa, 10 - 0.01, NECK_MOUNT_BACK_Y, NECK_MOUNT_BACK_Z, z0)])
        for sid in (30, 40):
            self.bore(mount, self.scyl(sid, (0, 0, -25.9), (0, 0, -26 - NECK_MOUNT_T - 0.1), 3.0),
                      "clearance round the J%d idler hub (its idler horn is left off)" % sid)
            self.case_screws(sid, mount, "B", [(8, 7.5), (-8, 7.5)], NECK_MOUNT_T, "Torso", "J%d" % sid)
        for x1, x2 in ((xa, 17), (-17, -xa)):
            self.bore(mount, rounded_box(x1 - .1, x2 + .1, *NECK_MOUNT_SLIT_Y,
                                         NECK_MOUNT_SLIT_Z, NECK_MOUNT_SLIT_Z + NECK_MOUNT_SLIT_H, "x", NECK_MOUNT_SLIT_R),
                      "cable: shoulder-pitch (J30/J40) TTL bus lead through the neck mount arm to the neck pitch J51")
        # The tabs are 5.5 mm thick: case_screws sinks each TP 2x6 head in a counterbore, so the screw stays 6 mm.
        self.case_screws(51, mount, "F", [(8, -22.5), (-8, -22.5)], 17 - 11.5, "Torso", "J51")
        self.case_screws(51, mount, "B", [(8, -22.5), (-8, -22.5)], 17 - 11.5, "Torso", "J51")
        self.finish(mount, "Neck mount (U bracket on the shoulder-pitch servos)", C_BLACK, "Torso")

    def head_holes(self, Hc, target):
        # Clears the complete 8.5 mm autofocus housing; the black nose insert (nose_insert) fills it round the camera.
        dN = normalize(NOSE_DIR)
        self.bore(target, mk_cyl(Hc + dN * 44, Hc + dN * (66 + HEAD_DR), NOSE_HOLE_R), "nose opening: black nose insert round the Camera Module 3 Wide")

    @staticmethod
    def footprint_cone(apex, pts, k0=0.05, k1=1.6):
        """Solid swept from `apex` through a closed loop of points lying on a surface around it: the cut it makes
        on that surface has exactly the loop's outline and walls square to the surface."""
        # Central projection of the loop onto a plane square to its mean direction: the same cone, but with flat
        # end caps (a loft between loops lying on a sphere gives an invalid solid).
        n = normalize(sum((p - apex for p in pts), Vector()))
        d = sum(((p - apex).dot(n) for p in pts)) / len(pts)
        pts = [apex + (p - apex) * (d / (p - apex).dot(n)) for p in pts]
        bs = Part.BSplineCurve()
        bs.interpolate(pts, PeriodicFlag=True)
        w = Part.Wire(bs.toShape())
        near, far = w.copy(), w.copy()
        near.scale(k0, apex)
        far.scale(k1, apex)
        return Body(Part.makeLoft([near, far], True, True))  # ruled: straight lines from the apex

    @staticmethod
    def mirror_x_half(body, unify=True):
        """The body's +x half fused with its mirror image: exactly symmetric about x = 0 (a spline loft alone is a
        hair off, which the symmetry check sees). unify=False keeps the seam at x = 0 between the halves: merging
        two spline faces there loosens the result's edge tolerance (5e-6 -> 5e-4 mm), which makes later booleans
        with it crawl (the neck opening's cut: ~20 s against 0.4 s)."""
        half = common(body, mk_box(0, 400, -400, 400, -400, 800))
        whole = [half, Body(half.shape.mirror(Vector(0, 0, 0), Vector(1, 0, 0)))]
        if unify:
            return fuse(whole)
        s = whole[0].shape.fuse(whole[1].shape)
        return Body(s.Solids[0] if len(s.Solids) == 1 else s)

    @staticmethod
    def rounded_rect_points(x1, x2, y1, y2, r, n=120):
        """n points evenly spaced along a rounded rectangle's outline, starting on its centreline (x = mid) at
        the top and going clockwise: a mirror-symmetric outline gives a mirror-symmetric point list."""
        xm = (x1 + x2) / 2
        segs = [("l", (xm, y2), (x2 - r, y2)), ("a", (x2 - r, y2 - r), 90, 0), ("l", (x2, y2 - r), (x2, y1 + r)),
                ("a", (x2 - r, y1 + r), 0, -90), ("l", (x2 - r, y1), (x1 + r, y1)), ("a", (x1 + r, y1 + r), -90, -180),
                ("l", (x1, y1 + r), (x1, y2 - r)), ("a", (x1 + r, y2 - r), 180, 90), ("l", (x1 + r, y2), (xm, y2))]
        lens = [math.dist(a, b) if k == "l" else r * math.radians(abs(b - a)) for k, *rest in segs for a, b in [rest[-2:]]]
        total, out = sum(lens), []
        for i in range(n):
            t = total * i / n
            for (k, *rest), L in zip(segs, lens):
                if t <= L + 1e-9:
                    f = t / L if L else 0
                    if k == "l":
                        (ax, ay), (bx, by) = rest
                        out.append((ax + (bx - ax) * f, ay + (by - ay) * f))
                    else:
                        (cx, cy), a0, a1 = rest
                        a = math.radians(a0 + (a1 - a0) * f)
                        out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
                    break
                t -= L
        return out

    @staticmethod
    def ell_front(ctr, radii, x, z):
        """Point on the front (-y) of an ellipsoid at world x, z."""
        rx, ry, rz = radii
        q = 1 - ((x - ctr.x) / rx) ** 2 - ((z - ctr.z) / rz) ** 2
        return v(x, ctr.y - ry * math.sqrt(max(q, 0.05)), z)  # outline beyond the silhouette: kept in front

    @staticmethod
    def radial_prism(outline, apex, k0=0.05, k1=1.8):
        """Solid swept from `apex` through a closed outline (scaled copies of it about the apex): its side walls
        are square to a sphere around the apex, so a cut leaves no knife edge on a curved shell."""
        near, far = outline.copy(), outline.copy()
        near.scale(k0, apex)
        far.scale(k1, apex)
        return Body(Part.makeLoft([near, far], True))

    def neck_open_angles(self,Hc):
        """Conservative current-range opening, including simultaneous yaw and roll.

        Bounding-box corners are transformed in arrays; the fixed old profile is
        a lower bound. This accommodates the rear roll bracket without reducing ROM.
        """
        import numpy as np
        signs=np.array(np.meshgrid((0,1),(0,1),(0,1))).reshape(3,-1).T
        def rotation(axis,a):
            u=np.array(axis);sk=np.array(((0,-u[2],u[1]),(u[2],0,-u[0]),(-u[1],u[0],0)))
            return math.cos(a)*np.eye(3)+(1-math.cos(a))*np.outer(u,u)+math.sin(a)*sk
        rr=np.array([rotation((0,-1,0),a) for a in np.linspace(*JOINT_LIMITS["neck_roll"],13)])
        ry=np.array([rotation((0,0,1),-a) for a in np.linspace(*JOINT_LIMITS["neck_yaw"],25)])
        oy,ore=np.array((0,0,NECK_YAW_Z-HEAD_Z)),np.array((5,NECK_ROLL_Y,25))
        batches=[]
        for group in ("Neck 1","Neck 2"):
            boxes=[]
            for p in self.parts:
                if p["group"]!=group:continue
                b=p["body"].shape.BoundBox
                lo=np.array((b.XMin,b.YMin,b.ZMin))-tuple(Hc)
                hi=np.array((b.XMax,b.YMax,b.ZMax))-tuple(Hc)
                boxes.append(lo+signs*(hi-lo))
            points=np.concatenate(boxes)
            if group=="Neck 1":points=np.einsum("yij,vj->yvi",ry,points-oy)+oy
            else:points=points[None,:,:]
            batches.append((np.einsum("rij,yvj->ryvi",rr,points-ore)+ore).reshape(-1,3))
        points=np.concatenate(batches);radius=np.linalg.norm(points,axis=1)
        direction=points[radius>=HEAD_R-HEAD_WALL-.5]/radius[radius>=HEAD_R-HEAD_WALL-.5,None]
        u=np.array((0,math.sin(math.radians(25)),-math.cos(math.radians(25))))
        e2=np.cross(u,(1,0,0));phi=np.arctan2(direction@e2,direction[:,0])
        theta=np.degrees(np.arccos(np.clip(direction@u,-1,1)))
        profile=[]
        for k,minimum in enumerate(NECK_OPEN_PROFILE):
            delta=np.abs(np.angle(np.exp(1j*(phi-math.radians(15*k)))))
            selected=theta[delta<=math.radians(15)]
            profile.append(max(minimum,float(selected.max()+3) if len(selected) else minimum))
        self.neck_open_profile=profile
        return profile

    def neck_and_head(self):
        # Neck pitch at the bottom: upright on the neck mount (torso_mounts), its shaft across the body, so the
        # whole neck and head nod about it. Neck yaw on top of its bracket, neck roll in the head.
        zp, zy = NECK_PITCH_Z, NECK_YAW_Z
        self.servo(v(14.5, 0, zp), v(1, 0, 0), v(0, 0, 1), HD1910, 51, "neck pitch", "Torso", "Neck 1")
        self.servo(v(0, -12, zy), v(0, 0, 1), v(0, -1, 0), HD1910, 50, "neck yaw", "Neck 1", "Neck 2",
                   idler=False)  # idler horn left off: room for the bus cable under the case
        # Neck bracket: a yoke over the neck-pitch case, an arm on each horn (rounded about the shaft) joined by a
        # plate under the neck-yaw case's back face, 17.5 mm over the pitch shaft (clear of the pitch case's top
        # corners, r 13.8, and its screw heads at every angle). The yaw servo is screwed to the plate from below
        # before the bracket goes on the pitch horns.
        arms = [fuse([mk_cyl(v(x1, 0, zp), v(x2, 0, zp), 12), mk_box(x1, x2, -12, 12, zp, zy - 26)])
                for x1, x2 in ((14.5, 14.5 + HORN_PLATE_T), (-14.5 - HORN_PLATE_T, -14.5))]
        yoke = fuse(arms + [self.sbox(50, -12, 12, -24.5, 10.5, -29, -26), mk_box(-14.5 - HORN_PLATE_T, 14.5 + HORN_PLATE_T, -12, 12, zy - 29, zy - 26)])
        self.bore(yoke, self.scyl(50, (0, 0, -31), (0, 0, -24), HORN_CLEAR_R),
                  "clearance round the J50 idler hub (its idler horn is left off) and room for its bus cable")
        self.case_screws(50, yoke, "B", [(8, 7.5), (-8, 7.5), (8, -22.5), (-8, -22.5)], 3.0, "Neck 1", "J50")
        self.horn_screws(51, yoke, HORN_PLATE_T, "drive", "Neck 1", "J51")
        self.horn_screws(51, yoke, HORN_PLATE_T, "idler", "Neck 1", "J51")
        # One slit directly below each J50 bus socket lets the complete plug enter the neck bracket sideways.
        # Keep the mounting plate continuous and the pitch-horn screw seats below the openings intact.
        slit_top = zy - 29 - NECK_YAW_CABLE_SLIT_ROOF
        socket_y = self.sp(50, 10, -8.75, -18.45).y
        for x1, x2 in ((14.5, 14.5 + HORN_PLATE_T), (-14.5 - HORN_PLATE_T, -14.5)):
            self.bore(yoke, rounded_box(x1 - .1, x2 + .1,
                                       socket_y - NECK_YAW_CABLE_SLIT_W / 2,
                                       socket_y + NECK_YAW_CABLE_SLIT_W / 2,
                                       slit_top - NECK_YAW_CABLE_SLIT_H, slit_top,
                                       "x", NECK_YAW_CABLE_SLIT_R),
                      "cable: J50 neck-yaw TTL bus plug through the neck bracket below its socket")
        # A slit through the mounting plate right under J50 on each side, at the sockets' fore/aft position: the
        # bus cable drops from the plug through the plate into the yoke, joining the idler-hub opening.
        sx1, sx2 = NECK_YAW_PLATE_SLIT_X
        for x1, x2 in ((sx1, sx2), (-sx2, -sx1)):
            self.bore(yoke, rounded_box(x1, x2, socket_y - NECK_YAW_PLATE_SLIT_W / 2,
                                        socket_y + NECK_YAW_PLATE_SLIT_W / 2, zy - 29.1, zy - 25.9,
                                        "z", NECK_YAW_PLATE_SLIT_R),
                      "cable: J50 neck-yaw TTL bus through the mounting plate right under the servo")
        # The bridge left between the two plate slits, over the idler-hub opening, is taken out: one slot across.
        self.bore(yoke, mk_box(-sx1 - 1.5, sx1 + 1.5, socket_y - NECK_YAW_PLATE_SLIT_W / 2,
                               socket_y + NECK_YAW_PLATE_SLIT_W / 2, zy - 29.1, zy - 25.9),
                  "cable: J50 neck-yaw TTL bus slits joined over the idler-hub opening")
        self.finish(yoke, "Neck bracket", C_BLACK, "Neck 1")

        # Head yaw bracket on the neck-yaw drive horn: a plate on the horn, a column up to a U under the neck-roll
        # case: a base under the case and an arm up each end face, screwed at the case's bottom corners only (both
        # on the idler face; on the drive face only the far one, as the near one is 11 mm from the roll axis, where
        # its head would meet the turning horn). The top of the case stays open, so its upper bus socket takes the
        # daisy-chain lead from the neck-yaw servo with the head assembled.
        Hc = v(0, -12, HEAD_Z)
        self.servo(Hc + v(5, NECK_ROLL_Y, 25), v(0,1,0), v(1,0,0), HD1910,52,"neck roll","Neck 2","Head")
        yb, yf = Hc.y + 2.9, Hc.y + 26.0  # the roll case's idler and drive end faces
        zb, zt = Hc.z + 11.5, Hc.z + 21.5  # the U's underside and the top of its arms (bottom corner screws at +17)
        T = 2.5  # arm and base thickness (TP 2x6 grip in the case's end walls)
        # The U: one side profile (base and both arms) run across the case's width, its outer corners rounded.
        prof = [(yb - T, zb), (yf + T, zb), (yf + T, zt), (yf, zt), (yf, zb + T), (yb, zb + T), (yb, zt), (yb - T, zt)]
        prof = [v(-22, y, z) for y, z in prof]
        u = Body(Part.Face(Part.makePolygon(prof + [prof[0]])).extrude(v(39, 0, 0)))  # x -22..17: screws 4.5 mm in
        def along_x(y, z):
            return [e for e in u.shape.Edges if isinstance(e.Curve, Part.Line) and abs(e.Curve.Direction.x) > .99
                    and abs(e.CenterOfMass.y - y) < 1e-6 and abs(e.CenterOfMass.z - z) < 1e-6]
        u.shape = u.shape.makeFillet(2.0, along_x(yb - T, zb) + along_x(yf + T, zb))
        u.shape = u.shape.makeFillet(1.0, sum((along_x(y, zt) for y in (yb - T, yb, yf, yf + T)), []))
        u.shape = u.shape.makeFillet(0.8, [e for e in u.shape.Edges  # the U's -x side outline, softened (the +x side
                                           if abs(e.BoundBox.XMax + 22) < 1e-6  # is the face it prints on)
                                           and abs(e.BoundBox.XMin + 22) < 1e-6])
        yc, zp = HEAD_YAW_COLUMN_FRONT, zy + HORN_PLATE_T  # column front, plate top
        xs = HEAD_YAW_SIDE_X
        bracket = fuse([mk_box(-12, xs, -24, 5.5, zy, zp),  # on the neck-yaw horn
                        mk_box(-12, xs, yc, 5.5, zy, zb + 1),  # column, flush with the plate's back edge
                        u])
        def edges_x(y, z):
            return [e for e in bracket.shape.Edges if isinstance(e.Curve, Part.Line) and abs(e.Curve.Direction.x) > .99
                    and abs(e.CenterOfMass.y - y) < 1e-6 and abs(e.CenterOfMass.z - z) < 1e-6]
        bracket.shape = bracket.shape.makeFillet(HEAD_YAW_FOOT_R, edges_x(yc, zp))
        bracket.shape = bracket.shape.makeFillet(HEAD_YAW_TOP_R, edges_x(yc, zb) + edges_x(5.5, zb))
        # A gusset in front of the column on the +x side, outside the J50 horn screws (|x| <= 7.9) and their drivers'
        # path; none on the -x side, where it would stand out from the column with nothing under it as it prints.
        rib = [(yc + 1, zy + 1), (HEAD_YAW_RIB_Y, zy + 1), (HEAD_YAW_RIB_Y, zp), (yc, zp + HEAD_YAW_RIB_H),
               (yc + 1, zp + HEAD_YAW_RIB_H)]
        rib = Body(Part.Face(Part.makePolygon([v(HEAD_YAW_RIB_X, y, z) for y, z in rib + rib[:1]]))
                   .extrude(v(xs - HEAD_YAW_RIB_X, 0, 0)))
        bracket = fuse([bracket, rib])
        # A slit through the column, centred on it, for the J50-J52 bus lead: the nominal 8 x 4.6 mm plug passes
        # end first (1 mm clearance on its 4.6 side, 2 mm on its 8 mm side).
        zc = (zy + HORN_PLATE_T + zb) / 2
        self.bore(bracket, rounded_box(-HEAD_YAW_CABLE_SLIT_W / 2, HEAD_YAW_CABLE_SLIT_W / 2, yc - 0.1, 5.6,
                                       zc - HEAD_YAW_CABLE_SLIT_H / 2, zc + HEAD_YAW_CABLE_SLIT_H / 2,
                                       "y", HEAD_YAW_CABLE_SLIT_R),
                  "cable: J50-J52 neck TTL bus through the head yaw bracket's column")
        mouths = [e for e in bracket.shape.Edges if e.BoundBox.YLength < 1e-6
                  and any(abs(e.BoundBox.YMin - y) < 1e-6 for y in (yc, 5.5))
                  and e.BoundBox.XMin > -HEAD_YAW_CABLE_SLIT_W / 2 - 1e-6 and e.BoundBox.XMax < HEAD_YAW_CABLE_SLIT_W / 2 + 1e-6
                  and e.BoundBox.ZMin > zc - HEAD_YAW_CABLE_SLIT_H / 2 - 1e-6 and e.BoundBox.ZMax < zc + HEAD_YAW_CABLE_SLIT_H / 2 + 1e-6]
        bracket.shape = bracket.shape.makeFillet(HEAD_YAW_CABLE_SLIT_MOUTH_R, mouths)
        self.bore(bracket, self.scyl(52, (0, 0, -31), (0, 0, -24), HORN_CLEAR_R), "clearance for the neck-roll idler horn")
        self.bore(bracket, self.scyl(52, (0, 0, -3.2), (0, 0, 3.5), 11.7),
                  "clearance for the neck-roll drive horn and the head frame's round hub (r 10.5) behind it")
        self.case_screws(52, bracket, "B", [(-8, 7.5), (-8, -22.5)], T, "Neck 2", "J52")
        self.case_screws(52, bracket, "F", [(-8, -22.5)], T, "Neck 2", "J52")
        self.horn_screws(50, bracket, HORN_PLATE_T, "drive", "Neck 2", "J50")
        self.finish(bracket, "Head yaw bracket", C_BLACK, "Neck 2")

        # Neck opening: swept from the head centre through the NECK_OPEN_PROFILE outline round an axis 25 deg
        # behind the bottom pole (edges square to the shell).
        uN = Vector(0, math.sin(math.radians(25)), -math.cos(math.radians(25)))
        e2 = uN.cross(Vector(1, 0, 0))  # forward and down
        rim = []
        for k, deg in enumerate(self.neck_open_angles(Hc)):
            a, t = math.radians(15 * k), math.radians(deg)
            rim.append(Hc + (uN * math.cos(t) + (Vector(1, 0, 0) * math.cos(a) + e2 * math.sin(a)) * math.sin(t)) * HEAD_R)
        # Rim points sit ~30 mm out along the axis once projected flat, so the cone runs to 2.5x that, past the shell.
        neck_open = self.mirror_x_half(self.footprint_cone(Hc, rim, k1=2.5), unify=False)  # (see mirror_x_half)
        common(neck_open, mk_sph(Hc, HEAD_R + 2))  # near the rim the cone runs far out: keep it to the shell
        shell = mk_sph(Hc, HEAD_R)
        cut(shell, mk_sph(Hc, HEAD_R - HEAD_WALL))
        # No face mask: like the Marsupilami, the fur runs right up to the eyes and the nose. The eye grooves go into
        # the plain shell, before its other openings (on the finished shell the same cuts are far slower).
        self.eye_ovals(Hc, shell)
        self.bore(shell, neck_open, "neck opening: the neck enters the head and swings in it")
        self.head_holes(Hc, shell)
        self.finish(shell, "Head shell", C_FUR, "Head")

        # Head frame: a "D" in the plane of the roll horn: the upper half of a ring following the shell's inner wall,
        # closed by a straight bar through the head's centre that joins the two side fixings; a hub on the horn (its
        # four screws) meets the ring at the top and the bar by a short stem. Three M2x6 along the roll axis, from the
        # frame's front face (heads sunk), go into inserts in short bosses on the shell's back wall (all above the
        # neck opening). Behind the roll servo (y > 28.4) nothing on the neck reaches the frame.
        T = HORN_PLATE_T
        rear_y = Hc.y + NECK_ROLL_Y + T  # the D sits one plate behind the hub, clear of the yaw bracket's drive arm

        def slab(points):  # an x-z outline in the frame's plane, HORN_PLATE_T thick
            poly = [v(Hc.x + x, rear_y, Hc.z + z) for x, z in points]
            return Body(Part.Face(Part.makePolygon(poly + [poly[0]])).extrude(v(0, T, 0)))

        def at(deg, r):
            return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))

        r_in, r_out = HF_RING_R
        w = r_out - r_in
        hub_c, hub_r = (5.0, 25.0), 10.5  # the hub on the horn (x, z from the head centre)

        def hub_web(rf):  # hub to ring: a web blended into both by concave arcs of radius rf (2026-11-06, the
            # user: replaces a plain rectangular stem). Each arc's centre is rf off the hub and rf inside the ring.
            cx, cz = hub_c
            d = math.hypot(cx, cz)
            a, b = r_in - rf, hub_r + rf  # arc centre: |P| = a, |P - C| = b
            along = (a * a - b * b + d * d) / (2 * d)
            off = math.sqrt(a * a - along * along)
            ux, uz = cx / d, cz / d
            sides, arcs = [], []
            for s in (-1, 1):  # the arc centre on each side of the hub
                px, pz = ux * along - s * uz * off, uz * along + s * ux * off
                hx, hz = cx + (px - cx) * hub_r / b, cz + (pz - cz) * hub_r / b  # tangent on the hub
                sides.append(((hx, hz), (px, pz), math.atan2(pz, px)))
                arcs.append(mk_cyl(v(Hc.x + px, rear_y - 1, Hc.z + pz), v(Hc.x + px, rear_y + T + 1, Hc.z + pz), rf))
            (h1, p1, t1), (h2, p2, t2) = sorted(sides, key=lambda q: q[2])
            # Hub centre, hub tangent, arc centre, then 1 mm into the ring between the two ring tangents, and back:
            # inside it, all but the two arcs' discs is web.
            rim = [at(math.degrees(t1 + (t2 - t1) * i / 24), r_in + 1) for i in range(25)]
            web = slab([hub_c, h1, p1] + rim + [p2, h2])
            for arc in arcs:
                cut(web, arc)
            return web

        def bar_web(rf):  # hub to bar: a waist blended into the hub and the bar's top (z = w/2) by concave arcs of
            # radius rf, each rf off the hub and rf above the bar. With rf 9 the waist is 10.6 mm (the old stem: 10).
            cx, cz = hub_c
            pz = w / 2 + rf
            dx = math.sqrt((hub_r + rf) ** 2 - (cz - pz) ** 2)
            pts, arcs = [], []
            for s in (-1, 1):
                px = cx + s * dx
                k = hub_r / (hub_r + rf)
                pts.append(((cx + (px - cx) * k, cz + (pz - cz) * k), (px, pz), (px, w / 2 - 1)))
                arcs.append(mk_cyl(v(Hc.x + px, rear_y - 1, Hc.z + pz), v(Hc.x + px, rear_y + T + 1, Hc.z + pz), rf))
            (h1, p1, b1), (h2, p2, b2) = pts
            web = slab([hub_c, h1, p1, b1, b2, p2, h2])
            for arc in arcs:
                cut(web, arc)
            return web

        ring = mk_cyl(v(Hc.x, rear_y, Hc.z), v(Hc.x, rear_y + T, Hc.z), r_out)
        cut(ring, mk_cyl(v(Hc.x, rear_y - 1, Hc.z), v(Hc.x, rear_y + T + 1, Hc.z), r_in))
        cut(ring, mk_box(-r_out - 1, r_out + 1, rear_y - 1, rear_y + T + 1, Hc.z - r_out - 1, Hc.z - w / 2))  # upper half
        hf = fuse([ring,  # the bar through the centre, its ends inside the ring's (one flush underside, no steps):
                   mk_box(-r_in - 1, r_in + 1, rear_y, rear_y + T, Hc.z - w / 2, Hc.z + w / 2),
                   mk_cyl(v(Hc.x + hub_c[0], rear_y - T, Hc.z + hub_c[1]), v(Hc.x + hub_c[0], rear_y + T, Hc.z + hub_c[1]),
                          hub_r),  # hub on the horn: round, so it sweeps nothing as the head rolls
                   hub_web(HF_WEB_R),  # hub to ring
                   bar_web(HF_STEM_R)])  # hub to bar
        self.horn_screws(52, hf, 2 * T, "drive", "Head", "J52")
        wall = mk_sph(Hc, HEAD_R - HEAD_WALL / 2)
        lugs = [v(Hc.x + x, rear_y + T, Hc.z + z) for x, z in (at(d, (r_in + r_out) / 2) for d in HF_LUG_DEG)]
        clamp = 2.2  # frame left under the sunk head: 3.8 mm into the insert
        for k, lug in enumerate(lugs, 1):
            self.clamp_hole(hf, lug - v(0, clamp, 0), v(0, 1, 0), clamp, 2.0, cb=T - clamp, dk=dh.M2["dk"])
        self.shell_posts(shell, wall, lugs, v(0, 1, 0), 3.2, "head frame", clamp, "Head")
        self.finish(hf, "Head frame", C_BLACK, "Head")  # black: less visible through the neck opening

        # (Head cap and the old round eye displays are built and deleted in the FeatureScript; skipped.)
        for s in (1, -1):
            side = "L" if s > 0 else "R"
            ear = mk_ell(v(60 + HEAD_DR, -12, Hc.z + 6), 21, 7.5, 21)  # built on the left and mirrored: both ears identical
            cut(ear, mk_sph(Hc, HEAD_R))
            # Cream inner ear: the ear's front skin inside a 20 mm circle centred on the visible ear (the head hides
            # its inner side; crossing that cut would leave a fur sliver, so the circle stays 1.5 mm clear of it),
            # 2 mm thick at the centre and 1.3 mm at the outer rim, flush with the fur and printed in one piece with
            # the ear in cream filament. Its rim is a cone tilted about as much as the ear's surface normal there
            # (apex 37 mm behind it), so the fur has no knife edge.
            disc = Body(ear.shape.copy())
            common(disc, Body(Part.makeCone(0, 10 * 45 / 37, 45, v(67 + HEAD_DR, 20, Hc.z + 6), Vector(0, -1, 0))))
            common(disc, mk_box(30 + HEAD_DR, 90 + HEAD_DR, -30, -10, Hc.z - 32, Hc.z + 48))
            cut(disc, mk_ell(v(60 + HEAD_DR, -12, Hc.z + 6), 21, 5.5, 21))
            if s < 0:
                ear.shape = ear.shape.mirror(Vector(0, 0, 0), Vector(1, 0, 0))
                disc.shape = disc.shape.mirror(Vector(0, 0, 0), Vector(1, 0, 0))
            self.bore(ear, Body(disc.shape.copy()), "seat of the cream inner ear (printed in one piece with the ear)")
            # Only the left ear carries a microphone (head_electronics).
            self.finish(ear, "Ear L (microphone)" if s > 0 else "Ear R", C_FUR, "Head")
            self.finish(disc, "Ear inner " + side, C_CREAM, "Head",
                        meta={"host": "Ear L (microphone)" if s > 0 else "Ear R"})  # Studio: printed with its ear
            self.bond(disc, ear, "inner ear printed in one piece with the ear (multi-material, cream filament)")
            # No glue (2026-11-03): two DIN 84 M2x6 screws from inside the head, square to the shell, into RX-M2x4
            # inserts in the ear's seat, 10 mm above and below its centre. y = Hc.y - 1.5 keeps the pilots 2.8 mm
            # in front of the left ear's microphone pocket. The heads sit 0.4 mm into the shell's inner face;
            # reach them through the neck opening with a flexible driver.
            for k, dz in enumerate((10, -10), 1):
                d = normalize(v(s * math.sqrt(HEAD_R ** 2 - 1.5 ** 2 - (6 + dz) ** 2), -1.5, 6 + dz))
                label = "ear %s %d" % (side, k)
                self.insert(label, "Head", 2.0, Hc + d * HEAD_R, d, ear)
                seat = Hc + d * (HEAD_R - HEAD_WALL + 0.4)
                self.clamp_hole(shell, seat, d, HEAD_WALL - 0.4, 2.0, cb=0.4, dk=dh.M2["dk"])
                self.screw(label, "Head", 2.0, 6, seat, d, kind="din84")

        dN = normalize(NOSE_DIR)
        # Black nose insert, fitted from inside the head and superglued to the shell's inner face: a collar fills the
        # 12.8 mm opening round the camera (flush with the fur) and a flange seats on the inner face. Its 8.2 mm front
        # hole and 9.5 mm counterbore leave the lens and autofocus housing 0.5 mm of play all round.
        r_in = HEAD_R - HEAD_WALL
        collar = common(mk_cyl(Hc + dN * 44, Hc + dN * 70, NOSE_INSERT_R), mk_sph(Hc, HEAD_R))
        flange = common(mk_cyl(Hc + dN * 44, Hc + dN * 70, NOSE_INSERT_FLANGE_R), mk_sph(Hc, r_in))
        nose = fuse([collar, flange])
        cut(nose, mk_sph(Hc, r_in - NOSE_INSERT_FLANGE_T))
        self.bore(nose, mk_cyl(Hc + dN * 44, Hc + dN * 70, NOSE_LENS_CLEAR_R),
                  "camera lens barrel through the black nose insert, 0.5 mm play")
        self.bore(nose, mk_cyl(Hc + dN * 44, Hc + dN * NOSE_HOUSING_TO, NOSE_HOUSING_CLEAR_R),
                  "camera autofocus housing counterbore in the black nose insert, 0.5 mm play")
        self.finish(nose, "Nose camera insert (black PLA)", C_NOSE_BLACK, "Head")
        self.bond(nose, shell, "black nose insert superglued to the head shell's inner face (cyanoacrylate)")

        for s in (1, -1):
            dC = normalize(Vector(CHEEK_DIR.x * s, CHEEK_DIR.y, CHEEK_DIR.z))
            self.finish(mk_cyl(Hc + dC * (HEAD_R - 0.4), Hc + dC * (HEAD_R + 0.5), 6.5), "Blush cheek " + ("L" if s > 0 else "R"), C_BLUSH, "Head")

    @staticmethod
    def visor_frame(Hc):
        """Visor frame: x right, z up, -y = out of the face."""
        up = normalize(VISOR_DIR).cross(Vector(1, 0, 0))
        return cs_matrix(Hc, Vector(1, 0, 0), up), up

    def visor_window(self, Hc, cx, r, at=HEAD_R + 2, cz=0.0, rz=None):
        """Round outline of radius r (oval if rz is given: r across, rz up) around visor-frame (cx, cz) (as seen
        along the visor axis), on the sphere of radius `at` round the head centre, swept from the centre: cuts and
        trims with it are square to the face."""
        m = self.visor_frame(Hc)[0]
        rz = r if rz is None else rz
        pts = []
        for k in range(OUTLINE_N):
            a = math.pi / 2 + 2 * math.pi * k / OUTLINE_N
            x, z = cx + r * math.cos(a), cz + rz * math.sin(a)
            pts.append(m.multVec(Vector(x, -math.sqrt(at ** 2 - x * x - z * z), z)))
        return self.footprint_cone(Hc, pts, k1=1.2)

    def eye_ovals(self, Hc, shell):
        """Marsupilami eyes, each a separate print (black body and outline, white oval, black pupil, white
        catch-light) standing EYE_PROUD proud of the head and following its curve. Each is screwed on from inside
        the head (2026-11-05): two bosses on its back, parallel to the eye's normal so they go in together, pass
        through sockets in the shell and bear on a pad inside it; each boss holds an RX-M2x4 insert, and a DIN 84
        M2x6 driven from inside through the pad clamps the shell between the eye and its head. Fit the eyes
        before the Pi and the camera, which stand in front of the screws."""
        rx, rz = EYE_OVAL
        R = (rx + EYE_OVAL_LINE, rz + EYE_OVAL_LINE)
        m = self.visor_frame(Hc)[0]
        ins = fl.INSERTS[2.0]
        slack = 1.0
        hole = ins["len"] + slack  # the insert's pilot, from the boss's end out into the eye

        def band(r_out, r_in):
            b = mk_sph(Hc, r_out)
            cut(b, mk_sph(Hc, r_in))
            return b

        def on_sphere(x, z):  # visor-frame (x, z) on the head's outer surface, in front
            return m.multVec(Vector(x, -math.sqrt(HEAD_R ** 2 - x * x - z * z), z))

        for s in (1, -1):
            side = "L" if s > 0 else "R"
            centre = on_sphere(s * EYE_X, EYE_OVAL_Z)
            u = normalize(Hc - centre)  # into the head, along the eye's normal at its centre
            # Each boss: from inside the eye's back to its end; the pilot stops EYE_BOSS_TOP out from the back.
            bosses = []
            for dz in EYE_BOSS_DZ:
                q = on_sphere(s * EYE_X, EYE_OVAL_Z + dz)
                end = q + u * (hole - EYE_BOSS_TOP)
                bosses.append((q, end))
            # The shell: a pad inside round each socket, the socket, and the screw's clearance and counterbore.
            for k, (q, end) in enumerate(bosses, 1):
                label = "eye %s %d" % (side, k)
                pad = mk_cyl(q + u * 1.5, end + u * EYE_PAD_T, EYE_PAD_R)
                common(pad, mk_sph(Hc, HEAD_R - 0.5))
                add_to(shell, pad)
                self.bore(shell, mk_cyl(q - u * 1.0, end, EYE_BOSS_R + EYE_BOSS_FIT),
                          "socket for the eye %s boss %d (its insert takes the eye screw)" % (side, k))
                seat = end + u * (EYE_PAD_T - 0.4)
                self.clamp_hole(shell, seat, -u, EYE_PAD_T - 0.4, 2.0, cb=0.4, dk=dh.M2["dk"])

            # The eye: the outline, from the shell's surface out to EYE_PROUD, its front edge rounded.
            outline = self.visor_window(Hc, s * EYE_X, R[0], at=HEAD_R, cz=EYE_OVAL_Z, rz=R[1])
            eye = common(Body(outline.shape.copy()), band(HEAD_R + EYE_PROUD, HEAD_R))
            common(eye, mk_box(min(s * EYE_SEAM / 2, s * 80), max(s * EYE_SEAM / 2, s * 80), -200, 200, -200, 600))
            try:  # round the front edge
                front = [e for e in eye.shape.Edges if all(abs((p - Hc).Length - HEAD_R - EYE_PROUD) < 0.05
                                                          for p in (e.valueAt(e.FirstParameter), e.valueAt(e.LastParameter)))]
                rounded = eye.shape.makeFillet(EYE_EDGE_R, front)
                if rounded.isValid() and len(rounded.Solids) == 1:
                    eye.shape = rounded
            except Exception:
                pass  # (left square if OCC cannot round it)
            # Keep the oval continuous: the old protruding nose needed a cylindrical relief here, which
            # notched the lower inner rim. The current camera collar is flush with HEAD_R, behind the eye.
            # The bosses (after the rounding: the fillet sees only the front edges). A plain fuse: OpenCascade's
            # face merge (removeSplitter, in fuse/add_to) never finishes on the rounded eye with its bosses (2026-11-05:
            # the fuse takes 0.06 s, the merge was still running after 18 min).
            fused = eye.shape.fuse([mk_cyl(q - u * 0.5, end, EYE_BOSS_R).shape for q, end in bosses])
            eye.shape = fused.Solids[0] if len(fused.Solids) == 1 else fused
            # The colours, in the outer 1.5 mm.
            layer = common(Body(eye.shape.copy()), band(HEAD_R + EYE_PROUD + 1, HEAD_R + EYE_PROUD - EYE_INLAY))
            white = common(layer, self.visor_window(Hc, s * EYE_X, rx, at=HEAD_R, cz=EYE_OVAL_Z, rz=rz))
            px, pz = s * (EYE_X + EYE_PUPIL[0]), EYE_PUPIL[1]
            lx, lz = px + EYE_LIGHT[0], pz + EYE_LIGHT[1]
            pupil = common(Body(white.shape.copy()), self.visor_window(Hc, px, EYE_PUPIL[2], at=HEAD_R, cz=pz, rz=EYE_PUPIL[3]))
            light = common(Body(pupil.shape.copy()), self.visor_window(Hc, lx, EYE_LIGHT[2], at=HEAD_R, cz=lz, rz=EYE_LIGHT[3]))
            cut(eye, Body(white.shape.copy()))
            cut(white, Body(pupil.shape.copy()))
            cut(pupil, Body(light.shape.copy()))
            cut(eye, Body(pupil.shape.copy()))
            cut(eye, Body(light.shape.copy()))
            self.finish(eye, "Eye " + side, C_EYE, "Head", meta={"axis": list(-u)})
            for k, (q, end) in enumerate(bosses, 1):
                label = "eye %s %d" % (side, k)
                self.insert(label, "Head", 2.0, end, -u, eye, slack=slack)
                self.screw(label, "Head", 2.0, 6, end + u * (EYE_PAD_T - 0.4), -u, kind="din84")
            for b, name, col, fil in ((white, "Eye white ", C_WHITE, "white"), (pupil, "Eye pupil ", C_EYE, "black"),
                                      (light, "Eye catch-light ", C_WHITE, "white")):
                # Hosted on the eye: Studio lists the eye as one print, its colour regions under it.
                self.finish(b, name + side, col, "Head", meta={"host": "Eye " + side})
                self.bond(b, eye, name.strip().lower() + " printed in one piece with the eye (" + fil + " filament)")

    # ---- compute and audio ---------------------------------------------------------------------------

    def part_body(self, name):
        return next(p["body"] for p in self.parts if p["name"] == name)

    def shell_posts(self, shell, wall, pts, u, r, label, pcb_t, group, screw_len=6, slack=1.0):
        """Posts from a shell's inside wall to a board: each post ends on the board at a mounting hole (pts, u = unit
        from the board toward the shell), reaches into the wall up to `wall` (a solid to the wall's middle: never
        through it). A DIN 84 M2x6 clamps pcb_t mm of board/carrier into an M2 insert."""
        for k, p in enumerate(pts):
            post = mk_cyl(p, p + u * 30, r)
            common(post, wall)
            add_to(shell, post)
            self.insert("%s %d" % (label, k + 1), group, 2.0, p, u, shell,
                        depth=max(5.0, 6.0 - pcb_t + 0.6) if screw_len == 6 else None, slack=slack)
            self.screw("%s %d" % (label, k + 1), group, 2.0, screw_len, p - u * pcb_t, u, kind="din84")

    def front_pi(self, Hc, shell):
        """The Pi + bonnet on the front wall of the head, mounted as the rear Pi was before 2026-11-04: its two lower
        holes straight onto shell posts, and a small carrier (two 11 mm posts with an insert at each end, short
        opposed M2x6 into each board) whose two side tabs go onto two more shell posts. The parts side faces the
        shell; all four shell screws are driven from behind the board. Assemble both boards to the carrier first.
        Since 2026-11-04 every part of the carrier stands on the face that lies on the Pi (z = PI_T), so it prints flat on
        that face without supports: the two lower tabs lie in that plane too (they were tilted), their screws and
        shell posts along the board's normal like the upper two, and the feet to the Pi's lower holes are solid."""
        cs = front_pi_frame(Hc)
        n = (cs.multiply(v(0, 0, 1)) - cs.multiply(v(0, 0, 0))).normalize()  # the parts' side, toward the face
        pi_shape, bonnet_shape = pi3a_bonnet_shapes()
        pi, bonnet = Body(pi_shape), Body(bonnet_shape)
        transform(pi, cs)
        transform(bonnet, cs)
        self.finish(pi, "Compute board Raspberry Pi 3 Model A+", C_PCB, "Head", multi=True)
        self.finish(bonnet, "Compute bonnet Adafruit Perma-Proto Bonnet Mini (on the Pi's header)", C_PCB, "Head",
                    multi=True)
        self.bond(bonnet, pi, "bonnet's 2x20 socket on the Pi's header (and two of the Pi's screws)")
        wall = mk_sph(Hc, HEAD_R - HEAD_WALL / 2)
        arms = (-3.3, 70.0)  # pass outside the left edge / right USB-A overhang
        carrier_tabs_y = 44.0  # empty strip between the USB-A socket and the GPIO header
        # The bar joining the two halves runs along the board's top edge, past the header (the module at x 6.5..17,
        # y 36..49 stands 2.3 mm over the PCB under the old bar at y 43..46).
        pieces = [mk_box(PI_HOLES[2][0], PI_HOLES[3][0], PI_BAR_Y, PI_BAR_Y + 3.0, PI_T, PI_T + 3.5)]
        # Each end of the bar grows into its post: a web as wide as the post, from its axis out to the bar's far side
        # and the post's full height, and a gusset along the bar from the post's top down to the bar's top over
        # PI_BAR_GUSSET mm (an upward slope: still printed flat without supports).
        for hx, inward in ((PI_HOLES[2][0], 1), (PI_HOLES[3][0], -1)):
            pieces.append(mk_box(hx - 3.2, hx + 3.2, PI_HOLES[2][1], PI_BAR_Y + 3.0, PI_T, BONNET_Z))
            x0 = hx + inward * 3.0
            x1 = x0 + inward * PI_BAR_GUSSET
            wedge = [v(x0, PI_BAR_Y, PI_T + 1.0), v(x1, PI_BAR_Y, PI_T + 1.0), v(x1, PI_BAR_Y, PI_T + 3.5),
                     v(x0, PI_BAR_Y, BONNET_Z)]
            pieces.append(Body(Part.Face(Part.makePolygon(wedge + [wedge[0]])).extrude(v(0, 3.0, 0))))
        for (hx, hy), ax, sx in zip(PI_HOLES[2:], arms, (-1, 1)):
            # The foot to the Pi's lower hole: 4 mm wide, PI_LOW_RING_T thick to the ring, the arm's full 3.5 mm up to
            # PI_LOW_HEAD_R short of the hole (room for the screw head on the ring).
            # (the left foot runs straight out along y 3.5 and its arm down to it: two small parts at x 0.3..1.4,
            # y 6.9..12.5 lie under the diagonal)
            a, b = v(hx, 3.5, PI_T), (v(ax, 3.5, PI_T) if sx < 0 else v(ax, 12, PI_T))
            across = normalize(v(-(b.y - a.y), b.x - a.x, 0)) * 2.0
            polygon = [a + across, b + across, b - across, a - across]
            bridge = Body(Part.Face(Part.makePolygon(polygon + [polygon[0]])).extrude(v(0, 0, PI_LOW_RING_T)))
            a2 = a + normalize(b - a) * PI_LOW_HEAD_R
            polygon = [a2 + across, b + across, b - across, a2 - across]
            bridge = fuse([bridge, Body(Part.Face(Part.makePolygon(polygon + [polygon[0]])).extrude(v(0, 0, 3.5)))])
            # The lower tab, 4 mm out from the arm in the same plane, joined to the arm's foot by a pad as wide as it.
            bx = ax + sx * PI_LOW_TAB_OUT
            pad = mk_box(min(ax - sx * 1.5, bx), max(ax - sx * 1.5, bx), PI_LOW_TAB_Y - 3.4, PI_LOW_TAB_Y + 3.4,
                         PI_T, PI_T + 3.5)
            a, b = v(ax, carrier_tabs_y, PI_T), v(hx, hy, PI_T)
            across = normalize(v(-(b.y - a.y), b.x - a.x, 0)) * 1.5
            polygon = [a + across, b + across, b - across, a - across]
            lower_bridge = Body(Part.Face(Part.makePolygon(polygon + [polygon[0]])).extrude(v(0, 0, 3.5)))
            pieces += [mk_cyl(v(hx, hy, PI_T), v(hx, hy, BONNET_Z), 3.2),
                       mk_box(ax - 1.5, ax + 1.5, (1.5 if sx < 0 else 11), carrier_tabs_y, PI_T, PI_T + 3.5), bridge,
                       lower_bridge,
                       mk_cyl(v(hx, 3.5, PI_T), v(hx, 3.5, PI_T + PI_LOW_RING_T), 2.9),
                       mk_cyl(v(ax, carrier_tabs_y, PI_T), v(ax, carrier_tabs_y, PI_T + 3.5), 3.4),
                       pad, mk_cyl(v(bx, PI_LOW_TAB_Y, PI_T), v(bx, PI_LOW_TAB_Y, PI_T + 3.5), 3.4)]
        carrier = fuse(pieces)
        transform(carrier, cs)
        self.finish(carrier, "Pi and bonnet carrier", C_FRAME, "Head")
        # The Pi's lower holes: an M2x6 from the carrier's ring through the PCB into a nut on its underside (the
        # eyes, separate prints since 2026-11-04, take the shell in front of them).
        for k, (hx, hy) in enumerate(PI_HOLES[:2], 1):
            cut(carrier, mk_cyl(cs.multiply(v(hx, hy, PI_T - 0.1)),
                                cs.multiply(v(hx, hy, PI_T + PI_LOW_RING_T + 0.1)), dh.M2["clear"] / 2))
            self.screw("Pi %d" % k, "Head", 2.0, 6, cs.multiply(v(hx, hy, PI_T + PI_LOW_RING_T)), -n, kind="din84")
            self.nut("Pi %d" % k, "Head", 2.0, cs.multiply(v(hx, hy, 0)), -n)
        # The two lower tabs, beside the arms' feet in the carrier's plane, onto posts along the board's normal to the
        # shell beside the eyes; each stands PI_LOW_TAB_OUT out from its arm, so the driver comes up past the board's
        # edge from behind, as for the upper tabs.
        for ax, sx in zip(arms, (-1, 1)):
            bx = ax + sx * PI_LOW_TAB_OUT
            at = cs.multiply(v(bx, PI_LOW_TAB_Y, PI_T + 3.5))
            post = mk_cyl(at, at + n * 35, 3.0)
            common(post, wall)
            add_to(shell, post)
            label = "Pi carrier low %s" % ("R" if sx < 0 else "L")
            self.insert(label, "Head", 2.0, at, n, shell)
            seat = cs.multiply(v(bx, PI_LOW_TAB_Y, PI_T + 1.0))
            self.clamp_hole(carrier, seat, n, 2.5, 2.0, cb=1.0, dk=dh.M2["dk"])
            self.screw(label, "Head", 2.0, 6, seat, n, kind="din84")
        for k, ((hx, hy), ax) in enumerate(zip(PI_HOLES[2:], arms), 1):
            for label, z, direction, t in (("Pi lower %d" % k, PI_T, n, PI_T),
                                           ("bonnet %d" % k, BONNET_Z, -n, BONNET_T)):
                at = cs.multiply(v(hx, hy, z))
                # One continuous pilot avoids a thin diaphragm between the two inserts.
                self.insert(label, "Head", 2.0, at, direction, carrier, depth=BONNET_Z - PI_T)
                self.screw(label, "Head", 2.0, 6, at - direction * t, direction, kind="din84")
            at = cs.multiply(v(ax, carrier_tabs_y, PI_T + 3.5))
            post = mk_cyl(at, at + n * 35, 3.0)
            common(post, wall)
            add_to(shell, post)
            label = "Pi carrier %d" % k
            self.insert(label, "Head", 2.0, at, n, shell)
            seat = cs.multiply(v(ax, carrier_tabs_y, PI_T + 1.0))
            self.clamp_hole(carrier, seat, n, 2.5, 2.0, cb=1.0, dk=dh.M2["dk"])
            self.screw(label, "Head", 2.0, 6, seat, n, kind="din84")
        self.front_pi_mount = cs

    def nose_camera(self, Hc, shell):
        """The camera straight onto four shell posts round the nose: each post ends on the PCB's front at a mounting
        hole, an M2x6 from the camera's back into the post's insert. The CSI ribbon (plugged into the camera first)
        then goes into the Pi's socket before the Pi goes onto its posts."""
        cam = nose_camera_frame(Hc)
        cn = (cam.multiply(v(0, 0, 1)) - cam.multiply(v(0, 0, 0))).normalize()  # from the lens into the head
        shape, looks = nose_camera_shape()
        camera = Body(shape)
        transform(camera, cam)
        self.finish(camera, CAMERA_NAME, C_PCB, "Head", multi=True, meta={"disc_visuals": looks, "source": CAMERA_STEP})
        wall = mk_sph(Hc, HEAD_R - HEAD_WALL / 2)
        self.shell_posts(shell, wall, [cam.multiply(v(x, y, CAMERA_PCB_FRONT)) for x, y in CAMERA_HOLES],
                         -cn, 2.5, "nose camera", CAMERA_PCB_BACK - CAMERA_PCB_FRONT, "Head",
                         screw_len=4, slack=0.3)  # M2x4: an M2x6 and its pilot reached the outer face (r 60) at the two lower posts
        cable, info = csi_ribbon(Hc)
        self.finish(cable, "Cable CSI ribbon (15-pin, %g mm)" % CSI_LENGTH, (0.88, 0.89, 0.92), "Head", meta=info)
        self.bond(cable, self.part_body("Compute board Raspberry Pi 3 Model A+"),
                  "CSI ribbon held by the Pi's and the camera's FPC socket latches")
        self.camera_mount = cam
        self.csi_route = info

    def head_electronics(self):
        """Raspberry Pi 3 A+ with its Perma-Proto Bonnet Mini inside the head, an ICS-43434 microphone in the left
        ear. The camera and microphone all wire to the Pi without crossing the neck; only 5 V, the servos' TTL bus,
        the IMU's I2C lines run down it."""
        Hc = v(0, -12, HEAD_Z)
        shell = self.part_body("Head shell")

        self.front_pi(Hc, shell)
        self.nose_camera(Hc, shell)

        # Microphone: board in a pocket open at the back of the ear, its bottom sound port facing forward
        # through the ear and the cream inner ear; two DIN 84 M2x6 screws, washers and inserts retain it. The pocket
        # walls flare (MIC_FLARE: run per depth) so the ear has no knife edge at the rim and prints without support.
        for s in (1,):  # one microphone for now, in the left ear (s = -1 mirrors it into the right ear)
            side = "L" if s > 0 else "R"
            ear_name = "Ear %s (microphone)" % side
            ear = self.part_body(ear_name)
            inlay = self.part_body("Ear inner %s" % side)
            yb = -9.0  # PCB front (port side) face
            # STEP x -> +-z, z (parts) -> back (+y), y -> outward (+-x)
            cs = cs_matrix(v((58.5 + HEAD_DR) * s, yb, Hc.z + 6 - 8.255 * s), Vector(0, 0, s), Vector(0, 1, 0))
            mic = Body(step_shape(MIC_STEP).copy())
            transform(mic, cs)
            lo, hi = cs.multiply(Vector(-0.3, -0.3, 0)), cs.multiply(Vector(16.81, 13.0, 0))
            x1, x2, z1, z2 = min(lo.x, hi.x), max(lo.x, hi.x), min(lo.z, hi.z), max(lo.z, hi.z)
            y0, y1 = yb - 0.1, yb + 12
            f = (y1 - y0) * MIC_FLARE
            ei, eo = (0, f) if s > 0 else (f, 0)  # the side toward the head stays straight (2.5 mm wall there)

            def rect(y, k):
                return Part.makePolygon([v(x1 - ei * k, y, z1 - f * k), v(x2 + eo * k, y, z1 - f * k),
                                         v(x2 + eo * k, y, z2 + f * k), v(x1 - ei * k, y, z2 + f * k),
                                         v(x1 - ei * k, y, z1 - f * k)])
            self.bore(ear, Body(Part.makeLoft([rect(y0, 0), rect(y1, 1)], True)),
                      "pocket for the microphone board, open at the back of the ear")
            port = cs.multiply(Vector(MIC_PORT[0], MIC_PORT[1], 0))
            self.bore(ear, mk_cyl(port + Vector(0, 0.01, 0), port + Vector(0, -15, 0), 0.6),
                      "microphone sound port through the ear")
            self.bore(inlay, mk_cyl(port, port + Vector(0, -15, 0), 0.6), "microphone sound port through the inner ear")
            self.finish(mic, "Microphone %s ICS-43434 (Adafruit 6049)" % side, C_PCB, "Head", multi=True,
                        meta={"host": ear_name})  # Studio: listed and exploded with its ear
            for k, (hx, hy) in enumerate(MIC_HOLES):
                seat = cs.multiply(Vector(hx, hy, MIC_T))
                label = "mic %s %d" % (side, k + 1)
                at = seat + v(0, -MIC_T - MIC_BACK, 0)
                add_to(ear, mk_cyl(at, at + v(0, -6, 0), 3.0))
                self.insert(label, "Head", 2.0, at, Vector(0, -1, 0), ear)
                # The vendor PCB has separate copper/mask faces around its holes.
                # A washer spreads the load across them and gives the head a flat seat.
                seat += v(0, SOLE_WASHER_T, 0)
                washer = Body(step_shape(dh.models()["washer"]).copy())
                transform(washer, cs_matrix(seat, v(1, 0, 0), v(0, -1, 0)))
                self.finish(washer, "Washer %s (ISO 7089 M2)" % label, C_STEEL, "Head",
                            meta={"host": "Microphone %s ICS-43434 (Adafruit 6049)" % side,
                                  "source": "bd_warehouse ISO 7089"})
                self.screw(label, "Head", 2.0, 6, seat, Vector(0, -1, 0), kind="din84")

    def run(self, cache=None):
        """Build the robot. The sections are cached on disk (.cache/sections/), each under a key chained from the one
        before it and the source of everything it uses (section_key): after an edit, the build resumes from the last
        section the edit doesn't touch. cache: False builds every section (default: MICO_BUILD_CACHE, on)."""
        # The upper body in its own (pre-hip-yaw) place, then lifted onto the legs.
        sections = [
            ("torso and arms", lambda: (self.torso(), self.arm(1, [30, 31, 32]), self.arm(-1, [40, 41, 42])),
             (MicoRobot.torso, MicoRobot.arm)),
            ("neck and head", self.neck_and_head, (MicoRobot.neck_and_head,)),
            ("mounts", lambda: (self.head_electronics(), self.torso_mounts()),
             (MicoRobot.head_electronics, MicoRobot.torso_mounts)),
            ("legs", lambda: (self.lift(HIP_YAW_LIFT),
                              self.leg(1, [14, 10, 11, 12, 13]),  # bus ids: yaw, roll, pitch, knee, ankle
                              self.leg(-1, [24, 20, 21, 22, 23]), self.body_frame_cable_recesses()),
             (MicoRobot.lift, MicoRobot.leg, MicoRobot.body_frame_cable_recesses)),
        ]
        # Only the two fixed hip-yaw feeds are modelled; the rest of the harness is still absent.
        run_sections(self, sections, cache)  # then finish_parts
        self.split_soles()
        self.split_palm_pads()
        for p in self.parts:  # a part grown after finish() (add_to) can pick up pieces that only touch it
            n = len(p["body"].shape.Solids)
            if not p["multi"] and n != 1 and not p["body"].deleted:
                print("LOOSE %d solids: %s" % (n, p["name"]))
        return self

    def split_soles(self):
        """Split TPU pads from the finished outline and attach them with four recessed M2 screws per foot."""
        from sole_hardware import models

        hardware = models()
        insert_path = os.path.join(HERE, "..", "crab-bot", "vendor", "drawn", "ruthex-rx-m2x4.step")
        for side, sign in (("L", 1), ("R", -1)):
            foot = self.part_body("Foot " + side)
            bb = foot.shape.BoundBox
            lower = mk_box(bb.XMin - 1, bb.XMax + 1, bb.YMin - 1, bb.YMax + 1, bb.ZMin - 1, SOLE_T)
            sole = Body(foot.shape.common(lower.shape))
            cut(foot, lower)
            self.finish(sole, "Sole %s (TPU 95A)" % side, C_FOOT, "Foot " + side,
                        meta={"material": "TPU 95A", "infill": 1.0, "thickness_mm": SOLE_T})
            # Grow the pads into the rigid foot, with rounded top edges and rounded roots at its floor.
            top = SOLE_T + SOLE_BOSS_T
            bosses = []
            for x, y in SOLE_MOUNTS:
                boss = mk_cyl(v(sign * x, y, SOLE_T + 3.4), v(sign * x, y, top), SOLE_BOSS_R)
                boss.shape = boss.shape.makeFillet(0.5, [e for e in boss.shape.Edges
                                                        if e.BoundBox.ZMin > top - 0.01])
                bosses.append(boss)
            add_to(foot, *bosses)
            roots = [e for e in foot.shape.Edges if abs(e.BoundBox.ZMin - (SOLE_T + 3.9)) < 0.01
                     and abs(e.BoundBox.ZMax - (SOLE_T + 3.9)) < 0.01
                     and abs(e.Length - 2 * math.pi * SOLE_BOSS_R) < 0.01]
            foot.shape = foot.shape.makeFillet(0.8, roots)
            for k, (x, y) in enumerate(SOLE_MOUNTS, 1):
                x *= sign
                label, group = "sole %s %d" % (side, k), "Foot " + side
                # Insert opening faces down so it is accessible before fitting the sole.
                cut(foot, mk_cyl(v(x, y, SOLE_T - 0.01), v(x, y, SOLE_T + SOLE_INSERT_DEPTH),
                                 fl.INSERTS[2.0]["hole"] / 2))
                insert = Body(step_shape(insert_path).copy())
                transform(insert, cs_matrix(v(x, y, SOLE_T), v(1, 0, 0), v(0, 0, -1)))
                self.finish(insert, "Insert %s (ruthex RX-M2x4)" % label, C_BRASS, group,
                            meta={"insert_len": 4.0, "source": insert_path, "host": "Foot " + side,
                                  "top_at": [x, y, SOLE_T], "u": [0, 0, 1], "pilot_depth": SOLE_INSERT_DEPTH})
                cut(sole, mk_cyl(v(x, y, -1), v(x, y, SOLE_T + 0.1), 1.2))
                cut(sole, mk_cyl(v(x, y, -1), v(x, y, SOLE_WASHER_SEAT + SOLE_WASHER_T), SOLE_RECESS_R))
                washer = Body(step_shape(hardware["washer"]).copy())
                transform(washer, cs_matrix(v(x, y, SOLE_WASHER_SEAT), v(1, 0, 0), v(0, 0, 1)))
                self.finish(washer, "Washer %s (ISO 7089 M2)" % label, C_STEEL, group,
                            meta={"host": "Sole %s (TPU 95A)" % side, "source": "bd_warehouse ISO 7089"})
                seat = v(x, y, SOLE_WASHER_SEAT)
                screw = Body(step_shape(hardware["screw"]).copy())
                transform(screw, cs_matrix(seat, v(1, 0, 0), v(0, 0, 1)))
                self.finish(screw, "Screw %s (DIN 84 M2x6)" % label, C_STEEL, group,
                            meta={"d": 2.0, "L": SOLE_SCREW_L, "dk": dh.M2["dk"], "k": dh.M2["k"],
                                  "u": [0, 0, 1], "head_at": list(seat), "std": "DIN 84 M2x6",
                                  "host": "Sole %s (TPU 95A)" % side, "source": dh.SOURCE,
                                  "drive": "slot", "servo_mounting": False})

    def split_palm_pads(self):
        """Separate TPU pads; recessed DIN 84 M2x6 heads bear on flat M2 washers."""
        from sole_hardware import models

        hardware = models()
        insert_path = os.path.join(HERE, "..", "crab-bot", "vendor", "drawn", "ruthex-rx-m2x4.step")
        bottom = PALM_BOTTOM - ARM_UPPER_EXT - ARM_FORE_EXT + HIP_YAW_LIFT
        for side, sign in (("L", 1), ("R", -1)):
            forearm = self.part_body("Forearm " + side)
            bb = forearm.shape.BoundBox
            lower = mk_box(bb.XMin - 1, bb.XMax + 1, bb.YMin - 1, bb.YMax + 1,
                           bottom - 1, bottom + PALM_PAD_T)
            pad = Body(forearm.shape.common(lower.shape))
            cut(forearm, lower)
            self.finish(pad, "Palm pad %s (TPU 95A)" % side, C_FOOT, "Forearm " + side,
                        meta={"material": "TPU 95A", "infill": 1.0, "thickness_mm": PALM_PAD_T,
                              "host": "Forearm " + side})
            for k, (x, y) in enumerate(PALM_PAD_MOUNTS, 1):
                x *= sign
                group, label = "Forearm " + side, "palm pad %s %d" % (side, k)
                interface = bottom + PALM_PAD_T
                # A deeper pilot accommodates the under-head length of DIN 84, including tip clearance.
                cut(forearm, mk_cyl(v(x, y, interface - 0.01), v(x, y, interface + PALM_PAD_INSERT_DEPTH),
                                    fl.INSERTS[2.0]["hole"] / 2))
                insert = Body(step_shape(insert_path).copy())
                transform(insert, cs_matrix(v(x, y, interface), v(1, 0, 0), v(0, 0, -1)))
                self.finish(insert, "Insert %s (ruthex RX-M2x4)" % label, C_BRASS, group,
                            meta={"insert_len": 4.0, "source": insert_path, "host": "Forearm " + side,
                                  "top_at": [x, y, interface], "u": [0, 0, 1], "pilot_depth": PALM_PAD_INSERT_DEPTH})
                seat = v(x, y, bottom + PALM_PAD_SCREW_SEAT)
                cut(pad, mk_cyl(v(x, y, bottom - 1), v(x, y, interface + 0.1), 1.2))
                cut(pad, mk_cyl(v(x, y, bottom - 1), seat + v(0, 0, SOLE_WASHER_T), PALM_PAD_RECESS_R))
                washer = Body(step_shape(hardware["washer"]).copy())
                transform(washer, cs_matrix(seat, v(1, 0, 0), v(0, 0, 1)))
                self.finish(washer, "Washer %s (ISO 7089 M2)" % label, C_STEEL, group,
                            meta={"host": "Palm pad %s (TPU 95A)" % side, "source": "bd_warehouse ISO 7089"})
                self.screw(label, group, 2.0, 6, seat, v(0, 0, 1), kind="din84")

    def finish_parts(self):
        """Last step, per printed part and independent of the others: round the right-angle corners of its outline
        (round_corners). Runs in parallel processes
        (MICO_JOBS, default: all cores) and caches each part's result on disk by its input geometry (.cache/parts/):
        a part that didn't change since the last build comes back without being redone."""
        self.left_sharp = {}
        jobs = []
        for i, p in enumerate(self.parts):
            if p["body"].deleted or p["name"].startswith(BOUGHT_PREFIXES + GRAPHIC_PREFIXES):
                continue
            jobs.append((i, p["name"], p["body"].shape))
        for (i, name, _), (shape, failed) in zip(jobs, _finish_parts(jobs)):
            p = self.parts[i]
            p["body"].shape = shape
            if failed:
                self.left_sharp[name] = failed
        print("CORNERS %d left sharp (too close to a hole or step) in %d parts: see MicoRobot.left_sharp" % (
            sum(map(len, self.left_sharp.values())), len(self.left_sharp)))


def _finish_part(job):
    """finish_parts' work on one part: (shape, corners left sharp)."""
    import time

    _, name, shape = job
    t = time.time()
    failed = []
    pieces = [Body(so) for so in shape.Solids]  # (a compound part: each solid on its own)
    for piece in pieces:
        left = round_corners(piece)[1]
        if name.startswith(SOFT_EDGE_PARTS):  # (what this rounds includes the corners round_corners left)
            piece.shape, left = soften_edges(piece.shape, SOFT_EDGE_R)
        failed += left
    body = Body(pieces[0].shape if len(pieces) == 1 else Part.makeCompound([q.shape for q in pieces]))
    if time.time() - t > 2:
        print("PART %-40s corners %5.1fs  (%d faces)" % (name, time.time() - t, len(shape.Faces)), flush=True)
    return body.shape, failed


def _finish_key(job):
    """Cache key of a _finish_part job: its input geometry and every source and constant its result depends on."""
    import hashlib
    import inspect
    import pickle

    _, name, shape = job
    h = hashlib.sha256(pickle.dumps(shape))
    h.update(repr(name).encode())
    for f in (_finish_part, round_corners, corner_edges, corner_cutter, corner_clearance, shape_defects,
              common, cut, normalize, soften_edges, crease_edges, _is_bore, _fillet_isolated):
        h.update(inspect.getsource(f).encode())
    h.update(repr([(k, v) for k, v in sorted(globals().items()) if k.startswith(("CORNER_", "SOFT_EDGE_"))]).encode())
    for mod in ("occ.py", "kernel.py"):
        with open(os.path.join(HERE, mod), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:24]


def _finish_hit(job):
    """(path, cached result or None) of a _finish_part job; path is None when the cache is off."""
    import pickle

    if os.environ.get("MICO_BUILD_CACHE", "1") == "0":
        return None, None
    path = os.path.join(BUILD_CACHE_DIR, "parts", _finish_key(job) + ".pkl")
    try:
        with open(path, "rb") as f:
            return path, pickle.load(f)
    except FileNotFoundError:
        return path, None


def _finish_cached(job):
    import pickle

    path, hit = _finish_hit(job)
    if path is None:
        return pickle.loads(pickle.dumps(_finish_part(job)))
    if hit is not None:
        return hit
    out = _finish_part(job)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".%d.tmp" % os.getpid()
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    os.replace(tmp, path)
    # What the cache hands back is the pickled result, so a fresh result goes through the same round trip.
    return pickle.loads(pickle.dumps(out))


def _finish_parts(jobs):
    """_finish_cached over the jobs: cache hits load here, the misses run in parallel processes, biggest parts first
    so they don't finish last (no pool at all when everything is cached)."""
    import kernel

    n = int(os.environ.get("MICO_JOBS", os.cpu_count() or 1))
    if kernel.NAME != "occ":
        return [_finish_part(j) for j in jobs]
    out = [_finish_hit(j)[1] for j in jobs]
    todo = [k for k in range(len(jobs)) if out[k] is None]
    if n <= 1 or len(todo) < 2:
        for k in todo:
            out[k] = _finish_cached(jobs[k])
        return out
    import concurrent.futures as cf
    import multiprocessing

    order = sorted(todo, key=lambda k: -len(jobs[k][2].Faces))
    # Spawned workers re-import the caller's main script unless it hides: they only need this module, and a script
    # without a __main__ guard would rebuild the robot in every worker.
    main = sys.modules["__main__"]
    hidden = {k: main.__dict__.get(k) for k in ("__file__", "__spec__")}
    main.__dict__.pop("__file__", None)
    main.__spec__ = None
    try:
        with cf.ProcessPoolExecutor(min(n, len(todo)), mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = {ex.submit(_finish_cached, jobs[k]): k for k in order}
            for fu in cf.as_completed(futs):
                out[futs[fu]] = fu.result()
    finally:
        main.__dict__.update({k: x for k, x in hidden.items() if x is not None or k == "__spec__"})
    return out


# ---------------------------------------------------------------------------------------------
# Section cache (MicoRobot.run)
# ---------------------------------------------------------------------------------------------

def _source_closure(funcs):
    """Source of the functions, methods and classes `funcs` use, transitively, plus the values of the module
    constants they name (over-inclusive: any name in their code that is a module global or a MicoRobot attribute)."""
    import inspect
    import types

    g, seen, out, todo = globals(), set(), [], list(funcs)
    while todo:
        f = todo.pop()
        f = getattr(f, "__func__", f)
        if id(f) in seen:
            continue
        seen.add(id(f))
        try:
            out.append(inspect.getsource(f))
        except (OSError, TypeError):
            out.append(repr(f))
        codes = [f.__code__] if isinstance(f, types.FunctionType) else []
        names = set()
        while codes:
            co = codes.pop()
            names.update(co.co_names)
            codes += [c for c in co.co_consts if isinstance(c, types.CodeType)]
        for n in sorted(names):
            if hasattr(MicoRobot, n) and callable(getattr(MicoRobot, n)):
                todo.append(getattr(MicoRobot, n))
            elif n in g:
                x = g[n]
                if isinstance(x, (types.FunctionType, type)) and getattr(x, "__module__", None) == __name__:
                    todo.append(x)
                elif _plain(x):  # (not the module's caches of loaded STEPs: their repr holds an address)
                    out.append("%s = %r" % (n, x))
    return "\n".join(out)


def _plain(x):
    """A constant whose repr is its value: numbers, strings, vectors and containers of them."""
    if x is None or isinstance(x, (bool, int, float, str, Vector)):
        return True
    if isinstance(x, (tuple, list)):
        return all(_plain(y) for y in x)
    if isinstance(x, dict):
        return all(_plain(k) and _plain(y) for k, y in x.items())
    return False


def _inputs_hash():
    """The files every section depends on besides mico_robot.py: the kernel, the fastener catalogue, vendor STEPs."""
    import hashlib

    h = hashlib.sha256()
    names = ["occ.py", "kernel.py", "fasteners.py", "din84_hardware.py",
             "../crab-bot/vendor/drawn/camera-module-3-wide.step"] + sorted(
        f for f in os.listdir(HERE) if f.lower().endswith((".stp", ".step")))
    for name in names:
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(name.encode() + hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def run_sections(robot, sections, cache=None):
    """Run the (name, function, sources) sections in order, then finish_parts. Each section's state is cached under
    a key chained from the previous key and its sources' closure; the build loads the last cached section of the
    unbroken chain and runs the rest. Every section's state goes through the pickle round trip whether it was just
    built or loaded, so a resumed build is identical to a fresh one."""
    import hashlib
    import pickle

    import kernel

    if cache is None:
        cache = os.environ.get("MICO_BUILD_CACHE", "1") != "0"
    cache = cache and kernel.NAME == "occ"
    keys, k = [], _inputs_hash() if cache else ""
    if cache:
        for name, _, srcs in sections:
            k = hashlib.sha256((k + name + _source_closure(srcs)).encode()).hexdigest()[:24]
            keys.append(k)
    path = lambda key: os.path.join(BUILD_CACHE_DIR, "sections", key + ".pkl")  # noqa: E731
    start = 0
    for i in reversed(range(len(keys))):
        if os.path.exists(path(keys[i])):
            with open(path(keys[i]), "rb") as f:
                robot.__dict__.update(pickle.load(f))
            print("SECTIONS %s from cache" % ", ".join(n for n, _, _ in sections[:i + 1]))
            start = i + 1
            break
    import time

    for i in range(start, len(sections)):
        t = time.time()
        sections[i][1]()
        t1 = time.time()
        data = pickle.dumps(robot.__dict__, protocol=pickle.HIGHEST_PROTOCOL)
        if cache:
            os.makedirs(os.path.dirname(path(keys[i])), exist_ok=True)
            tmp = path(keys[i]) + ".%d.tmp" % os.getpid()
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path(keys[i]))
        robot.__dict__.update(pickle.loads(data))  # (cache or not: the same robot either way)
        print("SECTION %s %.1fs (+%.1fs round trip)" % (sections[i][0], t1 - t, time.time() - t1))
    t = time.time()
    robot.finish_parts()
    print("SECTION finish parts %.1fs" % (time.time() - t))


def palm_block(s):
    """Rigid palm block for the forearm's mass, excluding its separate TPU contact layer."""
    dL = ARM_UPPER_EXT + ARM_FORE_EXT
    b = mk_box((53 - HORN_PLATE_T + ARM_OUT) * s, (82 + HORN_PLATE_T + ARM_OUT) * s, -FOREARM_HW, FOREARM_HW,
               PALM_BOTTOM - dL, PALM_TOP - dL)
    top = b.shape.BoundBox.ZMax
    b.shape = b.shape.makeFillet(PALM_R, [e for e in b.shape.Edges
                                          if not (abs(e.BoundBox.ZMin - top) < 1e-6 and abs(e.BoundBox.ZMax - top) < 1e-6)])
    bb = b.shape.BoundBox
    cut(b, mk_box(bb.XMin - 1, bb.XMax + 1, bb.YMin - 1, bb.YMax + 1,
                  PALM_BOTTOM - dL - 1, PALM_BOTTOM - dL + PALM_PAD_T))
    return b


def upper_arm_shape(s):
    """The one-piece upper arm before its holes: in side view (y-z) a U, the collar (y -19.5..16.5, z UA_COLLAR_Z..149.5)
    with the two HORN_PLATE_T plates rising from its ends, joined to its top by LIMB_ROOT_R inside fillets as the forearm's;
    in front view (x-z) the collar's 28 mm (x 53.5..81.5 + ARM_OUT) all the way up, the plates' tops a half circle
    round the shoulder-roll axis (z 190); every crease left FOREARM_EDGE_R."""
    xa, xd = 53.5 + ARM_OUT, 81.5 + ARM_OUT  # (left arm; the right one is its mirror image)
    zc, zt, ztop = UA_COLLAR_Z, 149.5, 190 + (xd - xa) / 2
    ri = LIMB_ROOT_R

    def P(y, z):
        return v(xa, y, z)

    def arc(cy, cz, r, a0, a1):
        return tuple(P(cy + r * math.cos(math.radians(a)), cz + r * math.sin(math.radians(a))) for a in (a0, (a0 + a1) / 2, a1))

    ya, yb = -16 - HORN_PLATE_T, 13 + HORN_PLATE_T  # the plates' outer faces (horn faces at y -16 and 13)
    loop = [P(ya, zc), P(yb, zc), P(yb, ztop + 1), P(13, ztop + 1),
            arc(13 - ri, zt + ri, ri, 0, -90), arc(-16 + ri, zt + ri, ri, 270, 180), P(-16, ztop + 1), P(ya, ztop + 1)]
    edges = []
    for k, a in enumerate(loop):
        if isinstance(a, tuple):
            edges.append(Part.Arc(*a).toShape())
        end, q = (a[2] if isinstance(a, tuple) else a), loop[(k + 1) % len(loop)]
        q = q[0] if isinstance(q, tuple) else q
        if (q - end).Length > 1e-7:
            edges.append(Part.LineSegment(end, q).toShape())
    shape = Part.Face(Part.Wire(Part.__sortEdges__(edges))).extrude(Vector(xd - xa, 0, 0))
    shape = shape.common(rounded_box(xa, xd, -20, 17, zc - 40, ztop, "y", (xd - xa) / 2).shape).removeSplitter()
    shape = soften_edges(shape, FOREARM_EDGE_R)[0]
    return Body(shape if s > 0 else shape.mirror(Vector(0, 0, 0), Vector(1, 0, 0)))


def forearm_shape(s):
    """The one-piece forearm before its holes: in front view (x-z) a U, the palm block with the two plates rising
    from its ends, joined to the palm's top by LIMB_ROOT_R inside fillets and PALM_R round underneath; the
    palm's width (y +-FOREARM_HW, centred on the elbow axis) all the way up, so its front and back are each one flat
    face; the plates' tops a half circle round the elbow axis in side view; every crease left FOREARM_EDGE_R."""
    dU, dL = ARM_UPPER_EXT, ARM_UPPER_EXT + ARM_FORE_EXT
    xa, xb, xc, xd = (a + ARM_OUT for a in (53 - HORN_PLATE_T, 53, 82, 82 + HORN_PLATE_T))  # (left arm; the right one is its mirror image)
    zb, zt, zh = PALM_BOTTOM - dL, PALM_TOP - dL, 140 - dU  # zh: the elbow axis
    ztop = zh + FOREARM_HW
    rb, ri, re = PALM_R, LIMB_ROOT_R, FOREARM_EDGE_R

    def P(x, z):
        return v(x, -FOREARM_HW, z)

    def arc(cx, cz, r, a0, a1):  # (start, middle, end) from angle a0 to a1 (deg) round (cx, cz)
        return tuple(P(cx + r * math.cos(math.radians(a)), cz + r * math.sin(math.radians(a)))
                     for a in (a0, (a0 + a1) / 2, a1))

    loop = [arc(xd - rb, zb + rb, rb, -90, 0), P(xd, ztop), P(xc, ztop),
            arc(xc - ri, zt + ri, ri, 0, -90), arc(xb + ri, zt + ri, ri, 270, 180),
            P(xb, ztop), P(xa, ztop), arc(xa + rb, zb + rb, rb, 180, 270)]
    edges = []
    for k, a in enumerate(loop):  # each arc or corner, then a straight line to the next one
        if isinstance(a, tuple):
            edges.append(Part.Arc(*a).toShape())
        end, q = (a[2] if isinstance(a, tuple) else a), loop[(k + 1) % len(loop)]
        q = q[0] if isinstance(q, tuple) else q
        if (q - end).Length > 1e-7:
            edges.append(Part.LineSegment(end, q).toShape())
    shape = Part.Face(Part.Wire(Part.__sortEdges__(edges))).extrude(Vector(0, 2 * FOREARM_HW, 0))
    shape = shape.common(rounded_box(xa - 1, xd + 1, -FOREARM_HW, FOREARM_HW, zb - 30, ztop, "x", FOREARM_HW).shape
                         ).removeSplitter()
    shape = soften_edges(shape, re)[0]
    return Body(shape if s > 0 else shape.mirror(Vector(0, 0, 0), Vector(1, 0, 0)))


def soften_edges(shape, r):
    """Round every crease of a solid by r but the rims of its holes (a bore's edges, which may stay sharp): all
    at once when OCC can, else in ever smaller batches, an edge OCC can't round on its own left sharp (each try in
    its own process: OCC's fillet can crash or hang).
    Returns (shape, [midpoints of the creases left sharp])."""
    def key(e):
        m = e.valueAt((e.FirstParameter + e.LastParameter) / 2)
        return (round(m.x, 2), round(m.y, 2), round(m.z, 2))

    failed = set()
    while True:
        todo = sorted((e for e, _ in crease_edges(shape, skip_bores=True) if key(e) not in failed),
                      key=lambda e: -e.Length)
        if not todo:
            return shape, sorted(failed)
        batch = todo
        while True:
            out = _fillet_isolated(shape, r, batch)
            if out is not None:
                shape = out
                break
            else:
                if len(batch) == 1:
                    failed.add(key(batch[0]))
                    break
                batch = batch[:len(batch) // 2]


FILLET_TIMEOUT = 5  # s, one fillet try in soften_edges


def _fillet_isolated(shape, r, edges):
    """shape.makeFillet(r, edges) in a forked child: the result if it is valid and has as many solids, else None
    (failed, crashed, or still going after FILLET_TIMEOUT)."""
    import pickle
    import select
    import signal
    import time

    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        code = 1
        try:
            os.close(rfd)
            out = shape.makeFillet(r, edges)
            if out.isValid() and len(out.Solids) == len(shape.Solids):
                data = pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL)
                while data:
                    data = data[os.write(wfd, data):]
                code = 0
        finally:
            os._exit(code)
    os.close(wfd)
    chunks, end = [], time.time() + FILLET_TIMEOUT
    try:
        while True:
            ready, _, _ = select.select([rfd], [], [], max(0.0, end - time.time()))
            if not ready:  # timed out
                os.kill(pid, signal.SIGKILL)
                break
            c = os.read(rfd, 1 << 20)
            if not c:
                break
            chunks.append(c)
    finally:
        os.close(rfd)
        _, status = os.waitpid(pid, 0)
    if status != 0 or not chunks:
        return None
    return pickle.loads(b"".join(chunks))


def _is_bore(f):
    """A cylindrical face with the material outside it (a hole's wall)."""
    s = f.Surface
    if not isinstance(s, Part.Cylinder):
        return False
    u0, u1, v0, v1 = f.ParameterRange
    p, n = f.valueAt((u0 + u1) / 2, (v0 + v1) / 2), f.normalAt((u0 + u1) / 2, (v0 + v1) / 2)
    a = normalize(s.Axis)
    foot = s.Center + a * (p - s.Center).dot(a)
    return (foot - p).dot(n) > 0


def crease_edges(shape, limit_deg=10.0, skip_bores=False):
    """(edge, angle) for every edge whose two faces meet at a crease (normals more than limit_deg apart): the
    edges the design checks call sharp."""
    out = []
    for e in shape.Edges:
        if e.Degenerated or e.Length < 1e-3:
            continue
        faces = shape.ancestorsOfType(e, Part.Face)
        if len(faces) != 2 or (skip_bores and any(map(_is_bore, faces))):
            continue
        m = e.valueAt((e.FirstParameter + e.LastParameter) / 2)
        na, nb = (f.normalAt(*f.Surface.parameter(m)) for f in faces)
        ang = math.degrees(na.getAngle(nb))
        if ang > limit_deg:
            out.append((e, ang))
    return out


def mass_props(name, volume_mm3):
    """Material label, density (g/cm^3) and mass (g), as assignMasses does."""
    vol_cm3 = volume_mm3 / 1000.0
    rho, label = RHO_PLATE, "PLA Basic (thin walls)"
    if name.startswith("Screw "):
        return "Steel (threaded)", RHO_SCREW, RHO_SCREW * vol_cm3
    if name.startswith("Nut "):
        return "Steel", RHO_STEEL, RHO_STEEL * vol_cm3
    if name.startswith("Washer "):
        return "Steel", RHO_STEEL, RHO_STEEL * vol_cm3
    if name.startswith("Insert "):
        return "Brass", RHO_BRASS, RHO_BRASS * vol_cm3
    if name.startswith(("Cable ", "Plug ")):
        return "Cable (copper, PVC)", RHO_CABLE, RHO_CABLE * vol_cm3
    if name.startswith(("Sole ", "Palm pad ")):
        return "TPU 95A (solid)", RHO_TPU, RHO_TPU * vol_cm3
    if name.startswith("Forearm "):  # plates (RHO_PLATE) on a palm block (RHO_BLOCK), printed as one: blend them
        vb = min(palm_block(1).shape.Volume / 1000.0, vol_cm3)
        rho = (RHO_BLOCK * vb + RHO_PLATE * (vol_cm3 - vb)) / vol_cm3
        return "PLA Basic (plates on a block)", rho, rho * vol_cm3
    if name.startswith(("Ear L", "Ear R", "Foot ")):  # (the foot: a block 8 mm thick, under its cheeks)
        rho, label = RHO_BLOCK, "PLA Basic (block)"
    for prefix, grams in FIXED_MASS:
        if name.startswith(prefix):
            rho, label = grams / vol_cm3, "%s (%g g)" % (name, grams)
            break
    return label, rho, rho * vol_cm3


def delete_parts(robot, names):
    """Onshape "Delete part" feature, applied after the MicoRobot feature."""
    for p in robot.parts:
        if p["name"] in names:
            p["body"].deleted = True


# Part Studio 1 feature list: MicoRobot, then "Delete part 1" removing these parts.
PART_STUDIO_DELETED = ["Blush cheek L", "Blush cheek R"]


# ---------------------------------------------------------------------------------------------
# Build cache
# ---------------------------------------------------------------------------------------------

# Everything a build reads: the design code, the geometry kernel and the vendor STEP models.
BUILD_INPUTS = ("mico_robot.py", "fasteners.py", "occ.py", "kernel.py", "sole_hardware.py", "din84_hardware.py",
                "../crab-bot/vendor/drawn/ruthex-rx-m2x4.step",
                "../crab-bot/vendor/drawn/waveshare-bus-servo-adapter-a.step",
                "../crab-bot/vendor/drawn/camera-module-3-wide.step")
BUILD_CACHE_DIR = os.path.join(HERE, ".cache")


def build_key():
    """Hash of every build input (file contents, plus the OCP and Python versions)."""
    import hashlib
    import platform

    import OCP

    h = hashlib.sha256()
    h.update(("%s %s" % (platform.python_version(), getattr(OCP, "__version__", "?"))).encode())
    names = list(BUILD_INPUTS) + sorted(f for f in os.listdir(HERE) if f.lower().endswith((".stp", ".step")))
    for name in names:
        h.update(name.encode())
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()[:20]


def _pickler_class():
    import pickle

    import occ
    from OCP.TopoDS import TopoDS_Shape

    class Pickler(pickle.Pickler):
        """Pickles raw TopoDS shapes (kept outside occ.Shape here and there) as BREP text."""

        def reducer_override(self, obj):
            if isinstance(obj, TopoDS_Shape):
                return occ.topods_from_brep, (occ.topods_to_brep(obj),)
            if type(obj).__module__.startswith("OCP"):
                raise TypeError("build cache: cannot pickle %s" % type(obj).__name__)
            return NotImplemented

    return Pickler


def _round_trip(robot):
    """(bytes, robot) of a freshly built robot through the cache's pickling. Every build goes through it, cached or
    not, so a fresh build and a cached one are the same robot: BREP keeps about 15 digits, so the round trip moves
    some coordinates by ~1e-11 mm, enough to change a mesh triangle or a wall-thickness ray here and there."""
    import io
    import pickle

    buf = io.BytesIO()
    _pickler_class()(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(robot)
    data = buf.getvalue()
    return data, pickle.loads(data)


def build(cache=None):
    """MicoRobot().run(), from the on-disk cache when no build input changed since it was written (.cache/,
    one file per build_key). Concurrent callers (the checks' workers) wait for the one that builds. cache=False, or
    MICO_BUILD_CACHE=0, builds without reading or writing the cache (same robot: see _round_trip); the cache only
    applies to the OpenCascade kernel."""
    import kernel

    if kernel.NAME != "occ":
        return MicoRobot().run()
    if cache is None:
        cache = os.environ.get("MICO_BUILD_CACHE", "1") != "0"
    if not cache:
        return _round_trip(MicoRobot().run(cache=False))[1]  # (nor run's section cache)
    import fcntl
    import pickle

    os.makedirs(BUILD_CACHE_DIR, exist_ok=True)
    key = build_key()
    path = os.path.join(BUILD_CACHE_DIR, "robot-%s.pkl" % key)

    def load():
        # Cache files appear whole (written to a tmp file, then os.replace), so a hit needs no lock; a file removed
        # by another build after the exists() check raises FileNotFoundError and the caller takes the lock.
        with open(path, "rb") as f:
            robot = pickle.load(f)
        print("BUILD from cache %s" % os.path.relpath(path, HERE))
        return robot

    try:
        return load()
    except FileNotFoundError:
        pass
    with open(os.path.join(BUILD_CACHE_DIR, "build.lock"), "a+") as lock:  # (a+: don't wipe the holder's pid)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            print("BUILD waiting for .cache/build.lock (held by %s)" % (lock.read().strip() or "?"), flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        lock.truncate()
        lock.write("pid %d, since %s" % (os.getpid(), __import__("time").strftime("%H:%M:%S")))
        lock.flush()
        try:
            return load()
        except FileNotFoundError:
            pass
        data, robot = _round_trip(MicoRobot().run())
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        for old in os.listdir(BUILD_CACHE_DIR):  # one cached build at a time
            if old.startswith("robot-") and old != os.path.basename(path):
                os.remove(os.path.join(BUILD_CACHE_DIR, old))
        print("BUILD cached in %s" % os.path.relpath(path, HERE))
        return robot
