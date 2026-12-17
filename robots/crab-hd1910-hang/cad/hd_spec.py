"""What the HD-1910 crab's parts are meant to measure, and where each number comes from (check 1).

Bought parts are held to their makers' figures; printed parts and the limbs' lengths to the design's own parameters
(crab_hd1910.P).
"""

SERVO = "Feetech HD-1910-C001 drawing (datasheet A/0, 2026-09-07)"

# (part, measure, intended, tolerance mm, source). Part names are "<link>/<item>"; measure is "box" (three extents of
# the smallest oriented box, sorted), "diameter" (largest round face) or "distance".
ITEMS = [
    ("LM_hip_link/J0_servo", "box", (20.0, 23.0, 34.0), 0.1, SERVO + ": case 34 x 20 x 23, without the horn and disc (the hanging yaw servo)"),
    ("LM_hip_link/J1_horn", "diameter", 16.0, 0.05, SERVO + ": horn dia 16"),
    ("LM_hip_link/J1_disc", "diameter", 16.0, 0.05, SERVO + ": rear disc dia 16"),
    ("LM_calf_link/foot", "box", (9.8, 11.4, 17.1), 0.15, "the TPU toe: 11.4 x 9.8 at its shoulder, 17.1 long to its tip "
                                                          "(the oriented box of its taper reads up to 0.12 long)"),
    ("LF_finger_link/finger_cap", "box", (13.56, 13.61, 19.15), 0.3,   # (the claw flipped, 2026-10-21)
     "the finger's TPU tip cap, the claw's walking toe: the jaw's tip 1.2 mm proud all round, a 2.4 mm sole under its "
     "back (cad/crab_hd1910.py, claw_jaw; the fixed jaw's cap, 3.6 mm under it until the flip)"),
    ("base_link/battery", "box", (19.0, 37.0, 69.5), 0.2, "Hiwonder 2S 2200 mAh pack listing: 69.5 x 37 x 19 mm"),
    ("base_link/camera", "box", (11.4, 23.86, 25.0), 0.3, "Raspberry Pi Camera Module 3 Wide drawing: 25 x 23.86 mm "
                                                         "board; 11.4 mm lens tip to connector, from Raspberry Pi's STEP"),
    ("LM: hip-lift to knee", "distance", 50.0, 0.01, "design: THIGH_L, axis to axis"),
    ("LM: knee to foot centre", "distance", 92.0, 0.01, "design: CALF_L"),
    ("LF: elbow to wrist", "distance", 50.0, 0.01, "design: FORE_L, axis to axis"),
]

# parts that must be mirror images of themselves: part -> (point on the plane, plane normal), in the link frame
SYMMETRIC = {
    "base_link/shell_dome": ((0, 0, 0), (0, 1, 0)),
}
