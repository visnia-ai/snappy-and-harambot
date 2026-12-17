"""What the Mini's parts are meant to measure, and where each number comes from.

The design checks (checks/run.py) measure the built parts against this table. Ordered parts are
held to their makers' figures; printed parts to the design's own parameters (cad/crab_mini.py, P).
"""

SERVO = "Feetech STS3032 drawing (spec sheet A/0, 2024-01-12), as transcribed in crab_mini.P"

# (part, measure, intended, tolerance mm, source). Part names are "<link>/<item>"; measure is
# "box" (three extents of the smallest oriented box), "diameter" (largest round face) or "distance".
ITEMS = [
    ("base_link/servo_LM_J0", "box", (23.0, 19.0, 27.5), 0.1, SERVO + ": case 23 x 12, flanges 19 wide, 27.5 deep"),
    ("LM_hip_link/J1_horn", "diameter", 13.0, 0.05, SERVO + ": horn disc 13 mm"),
    ("LM_hip_link/J1_horn", "box", (13.0, 13.0, 4.2), 0.1, SERVO + ": horn 2.0 thick + 2.2 hub"),
    ("LM_hip_link/J1_idler", "box", (13.0, 13.0, 3.6), 0.1, SERVO + ": idler 1.75 thick + 1.85 hub"),
    ("base_link/cell_0", "box", (18.6, 18.6, 65.0), 0.2, "Molicel P28A datasheet: 18.6 x 65 mm"),
    ("base_link/sbc_pi_zero", "box", (65.0, 30.0, 5.0), 0.2, "Raspberry Pi Zero 2 W: 65 x 30 mm board"),
    ("base_link/camera", "box", (11.4, 23.86, 25.0), 0.3, "Raspberry Pi Camera Module 3 Wide drawing: 25 x 23.86 mm board; 11.4 mm lens tip to connector, from Raspberry Pi's STEP"),
    ("base_link/eye_module", "box", (1.86, 20.11, 51.09), 0.2, "Waveshare 0.71in DualEye LCD drawing: 51 x 20 mm board; 1.86 mm with its parts, from Waveshare's STEP (no screens in it)"),
    ("base_link/bec_6v", "box", (45.0, 20.0, 16.2), 0.2, "Hobbywing BEC 10A V2: 45 x 20 x 16.2 mm"),
    ("base_link/buck_5v", "box", (8.22, 17.78, 17.78), 0.2, "Pololu D24V22F5: 0.7 x 0.7 in board; 8.22 mm with its parts, from Pololu's STEP"),
    ("base_link/imu", "box", (21.0, 14.0, 3.0), 0.2, "DFRobot MPU-6050 module: 21 x 14 mm"),
    ("LM_calf_link/foot", "box", (5.1, 11.2, 11.2), 0.1, "3M Bumpon SJ5303 catalogue: 11.2 mm across, 5.1 mm high"),
    ("LF_palm_link/claw_pad", "box", (2.2, 7.9, 7.9), 0.1, "3M Bumpon SJ5302 catalogue: 7.9 mm across, 2.2 mm high"),
    ("LM: hip-lift to knee", "distance", 36.0, 0.01, "design: THIGH_L"),
    ("LM: knee to foot centre", "distance", 73.0, 0.01, "design: CALF_L"),
    ("LF: elbow to wrist", "distance", 36.0, 0.01, "design: FORE_L"),
]

# Parts that must be mirror images of themselves: part -> (point on the plane, plane normal), in the link frame.
SYMMETRIC = {
    "base_link/plate_bottom": ((0, 0, 0), (0, 1, 0)),
    "base_link/plate_top": ((0, 0, 0), (0, 1, 0)),
    "base_link/shell": ((0, 0, 0), (0, 1, 0)),
    "base_link/face_bracket": ((0, 0, 0), (0, 1, 0)),
}
