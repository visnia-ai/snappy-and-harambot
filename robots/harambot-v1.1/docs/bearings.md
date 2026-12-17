# Harambot v1.1 bearing BOM

Updated for the 2026-12-04 clip-on skates.
The model's dimensions and placement take precedence when updating this listing.

| Item | Quantity | Bore × outside diameter × width | Location |
|---|---:|---|---|
| 6703 ball bearing | 10 | 17 × 23 × 4 mm | Hip yaw, hip roll, hip pitch, knee and ankle, on both legs |
| 604-Z ball bearing | 6 (optional skates) | 4 × 12 × 4 mm | One per wheel, three wheels on each of the two clip-on skates |

Replaces the previous 16 × 22 × 4 mm bearings on **Harambot v1.1 only**.
Each bearing fits a printed 17 mm boss and a 23 mm seat. The CAD shows separate
inner and outer races; together they represent **one purchased bearing**, so
the Build BOM counts ten complete bearings rather than twenty races.
The [NTN 6703 catalogue](https://bearingfinder.ntnamericas.com/item/deep-groove-ball-bearings/single-row-radial-ball-bearings/6703)
is the dimensional and mass reference (17 × 23 × 4 mm, 4 g each). It specifies an
18.6–18.8 mm shaft shoulder diameter and at most 21.4 mm housing abutment opening:
the printed design uses **18.7 mm** and **20 mm**, respectively. The housing rings
grow from 25 to **26 mm OD**, retaining 1.5 mm radial wall around the bearing.
All 19 HD-1910-C001 servos, their horns, screw patterns, joint axes and axial
mounting distances are retained. The bearings sit beyond the approximately
17.3 mm horn rim on printed bosses; a 17 mm bearing cannot slide over that rim.

The race envelopes are simplified and omit the balls, cage, chamfers and closures.
The maker catalogue offers a 3D CAD link; no vendor file was downloaded.
The NTN reference is open; a purchasing supplier, price and closure variant are
not selected. Catalogue mass is a simulation estimate pending weighing.
Boss and seat diameters are nominal: print a fit coupon before manufacturing
the robot, and calibrate retention for the actual bearing and printer.

Each clip-on skate wheel uses **one 604-Z bearing**. The bearing seats against a
shoulder in its 12 mm hub pocket. A continuous 3.9 mm printed PLA axle passes
through the inner ring and is supported close to the bearing on both sides.
Assembly details are in [the rollerblade guide](rollerblades.md#clip-on-skates-2026-12-04).
[SKF bearing catalogue](https://cdn.skfmediahub.skf.com/api/public/0901d196802809de/pdf_preview_medium/0901d196802809de_pdf_preview_medium.pdf)

## Verification of the 2026-10-23 revision

The CAD and MuJoCo exports were regenerated, including both skate scenes and
the model-specific motion references. All 19 servo frames, joint definitions
and actuator settings are unchanged; 575 servo/horn/fastener visual meshes
match the previous export byte for byte. Estimated bare-robot mass changes
from 1164.74 g to 1175.93 g, including the larger printed mounts and 4 g bearings.

`analysis/verify_bearings.py` measures all ten boss/seat interfaces, mid-width
housing walls and race/mount fit. With the previous CAD as a baseline it also
measured newly added material against adjacent links at 25 positions per joint
(4,942 exact overlap comparisons), without finding interference. These are
targeted measurements, not the full design checklist; that remains opt-in
and normally takes 3–5 minutes. Physical fits still require a printed coupon.

Initial simulation tests, before braking retuning: **102 passed, 6 skipped**. Existing skating policies passed
all five straight/turning/one-leg trials in a one-seed evaluation. In the
separate speed test, forward speed reached 0.345 m/s and both steering cases
passed, but stopping from 0.35 m/s left 0.082 m/s mean residual speed and failed
the 0.03 m/s stopping threshold. High-speed braking needs policy retuning for
the revised model; no policy retraining was performed for this bearing change.
Detailed measurements and evaluation reports are generated in `out_bearings/`.

Subsequent retuning on 2026-10-23 resolved the high-speed stopping failure:
`harambot_v1_1_rollerblade_brake_20261023` passed 16/16 speed/stop trials, with
worst mean residual planar speed below 0.008 m/s. Turns and both one-leg modes
remain available. See `docs/rollerblades.md` for the training and handoff results.
