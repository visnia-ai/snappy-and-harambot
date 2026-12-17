"""Export the one-piece Harambot v1.1 bench stand in its print orientation.

Run with robots/harambot-v1.1/.venv/bin/python. Outputs are in millimetres.
Set the robot down vertically with its belly over the taller post and its
soles on either side of the base spine. The posts carry the fixed pelvis and
hip-yaw cradle. The rear guides locate the cradle and let it lift straight out.
"""

import sys
from pathlib import Path

from OCP.StlAPI import StlAPI_Writer

ROBOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROBOT_DIR))

from export_print_steps import write_print_step  # noqa: E402
from mico_robot import Body, HIP_ROLL_Z, HIP_YAW_BOSS, HIP_YAW_LIFT, Part, cut, fuse, mk_box, rounded_box, v  # noqa: E402

SOLE_CLEARANCE = 4.0  # Above the bench in the straight-leg CAD pose, in mm.
BASE_HALF_WIDTH = 90.0
BASE_HEIGHT = 8.0
POST_HALF_WIDTH = 20.0
FRONT_SEAT_Z = 160.0 + HIP_YAW_LIFT + SOLE_CLEARANCE
REAR_SEAT_Z = HIP_ROLL_Z + 19.5 + HIP_YAW_BOSS - 6.0 + SOLE_CLEARANCE


def post(profile):
    """Extrude a side profile in (y, z) across the width of the post."""
    points = [v(-POST_HALF_WIDTH, y, z) for y, z in profile]
    face = Part.Face(Part.makePolygon(points + points[:1]))
    return Body(face.extrude(v(2 * POST_HALF_WIDTH, 0, 0)))


def build_stand():
    """Build in the robot's CAD frame, with the stand base at bench level."""
    front_rail = rounded_box(-BASE_HALF_WIDTH, BASE_HALF_WIDTH, -79, -50, 0, BASE_HEIGHT, "z", 6)
    rear_rail = rounded_box(-BASE_HALF_WIDTH, BASE_HALF_WIDTH, 50, 77, 0, BASE_HEIGHT, "z", 6)
    spine = mk_box(-POST_HALF_WIDTH, POST_HALF_WIDTH, -51, 51, 0, BASE_HEIGHT)

    # The long ramps tie the posts to the rails. At the top, the front seat
    # stays ahead of the pelvis screw and inside the bottom edge of the shell.
    root_z = BASE_HEIGHT - 0.2
    front = post([(-64, root_z), (-18, root_z), (-30, BASE_HEIGHT + 17),
                  (-30, FRONT_SEAT_Z), (-40, FRONT_SEAT_Z), (-40, BASE_HEIGHT + 30)])
    rear = post([(15, root_z), (65, root_z), (43, BASE_HEIGHT + 32),
                 (43, REAR_SEAT_Z), (24, REAR_SEAT_Z), (26, REAR_SEAT_Z - 5),
                 (26, BASE_HEIGHT + 16)])

    # Two open recesses clear the inner hip-yaw case screw heads below the
    # cradle. The outer case screws sit outside the stand.
    for center_x in (-9, 9):
        cut(rear, mk_box(center_x - 3.4, center_x + 3.4, 23, 32,
                         REAR_SEAT_Z - 3.2, REAR_SEAT_Z + 0.2))

    # Guide the T-shaped rear of the cradle with a loose fit. Vertical load
    # is carried by the flat seats below the guides.
    guide_bottom = REAR_SEAT_Z - 0.2
    guide_top = REAR_SEAT_Z + 6
    guides = [mk_box(-POST_HALF_WIDTH, POST_HALF_WIDTH, 38, 43, guide_bottom, guide_top),
              mk_box(-POST_HALF_WIDTH, -16.5, 34, 39, guide_bottom, guide_top),
              mk_box(16.5, POST_HALF_WIDTH, 34, 39, guide_bottom, guide_top)]
    return fuse([front_rail, rear_rail, spine, front, rear, *guides]).shape


def main():
    stand = build_stand()
    if not stand.isValid() or len(stand.Solids) != 1:
        raise ValueError("The stand must be one valid solid")
    out = ROBOT_DIR / "out_test_stand"
    out.mkdir(exist_ok=True)
    write_print_step(out / "standing-test-stand.step", stand)
    stand.tessellate(0.05)
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    if not writer.Write(stand.wrapped, str(out / "standing-test-stand.stl")):
        raise RuntimeError("Failed to export the stand STL")


if __name__ == "__main__":
    main()
