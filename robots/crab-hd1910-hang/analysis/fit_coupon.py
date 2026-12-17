"""A test print for the bearing fits on the bottom plate, before the plate itself (2026-10-23: the hip bosses and the
arms' yaw seats are part of the plate now, so a fit that comes out wrong would cost the whole plate). On a 2 mm scrap of
plate, printed as the plate prints (upside down, its top face on the bed): one arm yaw seat (a 6703's outer ring
pressed into it, a lip over the ring) and one hip boss (the inner ring slid on, a snug fit, under its shoulder), drawn
to the CAD's numbers. Press a bearing into the seat and slide one on the boss: the outer ring should need a press and
stay, the inner one go on by hand without play. If not, change BRG_PIN or the seat's bore in cad/crab_hd1910.py.

    .venv/bin/python robots/crab-hd1910-hang/analysis/fit_coupon.py   -> out/print/step/fit_coupon.step, out/print/stl/fit_coupon.stl
"""
from pathlib import Path

from build123d import Box, Cylinder, Pos, export_step, export_stl

HERE = Path(__file__).resolve().parents[1]

# the CAD's numbers (cad/crab_hd1910.py: keep these in step with it)
BRG = (17.0, 23.0, 4.0)            # 6703: bore, outside, width
BRG_PIN = BRG[0] - 0.05            # the bosses' snug fit
BRG_SHOULDER_R = 9.8               # the hip boss's shoulder over the inner ring
ARM_SEAT_R, ARM_LIP_R = 13.0, 10.0  # the arm yaw seat's outside and its lip's hole
SEAT_H, SEAT_LIP = 5.4, 1.4        # the seat ring under the plate, its lip over the bearing (ARM_BZ, Z_BOT)
HIP_BOSS, BRG_TOP = 6.35, 4.2      # the hip boss under the plate; the bearing's top over the horn's face (BRG_Z[1])
PT = 2.0                           # the plate


def coupon():
    """In the plate's own frame: the plate's underside at z 0, the seat and the boss hanging under it (-z)."""
    plate = Pos(0, 0, PT / 2) * Box(56.0, 30.0, PT)
    seat = Pos(-13.5, 0, -SEAT_H / 2) * Cylinder(ARM_SEAT_R, SEAT_H)
    seat -= Pos(-13.5, 0, -SEAT_H + BRG[2] / 2 - 0.5) * Cylinder(BRG[1] / 2, BRG[2] + 1.0)   # the bore, open at its end
    seat -= Pos(-13.5, 0, -SEAT_LIP / 2) * Cylinder(ARM_LIP_R, SEAT_LIP + 0.01)             # the lip's hole
    plate -= Pos(-13.5, 0, PT / 2) * Cylinder(8.6, PT + 1)                                   # the horn's hole
    boss = Pos(14.5, 0, -(HIP_BOSS - BRG_TOP - 0.05) / 2) * Cylinder(BRG_SHOULDER_R, HIP_BOSS - BRG_TOP - 0.05)
    boss += Pos(14.5, 0, -HIP_BOSS / 2) * Cylinder(BRG_PIN / 2, HIP_BOSS)
    part = plate + seat + boss
    return part - Pos(14.5, 0, 0) * Cylinder(2.6, 40)                                        # the driver's hole


if __name__ == "__main__":
    c = coupon()
    out = HERE / "out" / "print"
    (out / "step").mkdir(parents=True, exist_ok=True)
    (out / "stl").mkdir(parents=True, exist_ok=True)
    export_step(c, str(out / "step" / "fit_coupon.step"))
    export_stl(c, str(out / "stl" / "fit_coupon.stl"))   # (print it upside down, as the plate: top face on the bed)
    bb = c.bounding_box()
    print(f"fit coupon: {bb.size.X:.1f} x {bb.size.Y:.1f} x {bb.size.Z:.1f} mm, {c.volume / 1000:.2f} cm3 -> {out}")
