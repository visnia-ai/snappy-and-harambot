# KiCad library 3D models

From the KiCad project's 3D model library, https://gitlab.com/kicad/libraries/kicad-packages3D (master), downloaded
2026-10-29 with the user's approval. Licence: CC-BY-SA 4.0 with the KiCad libraries exception (models may be used in
designs without the design taking the licence).

| File | Folder in the library | Used for |
|---|---|---|
| `SW_CK_JS202011CQN_DPDT_Straight.step` | Button_Switch_THT.3dshapes | power switch, C&K JS202011CQN (one pole used) |
| `SW_PUSH_6mm_H5mm.step` | Button_Switch_THT.3dshapes | look button: 6 x 6 mm THT tactile switch, 5 mm tall (Omron B3F-1020 class) |
| `LED_D3.0mm.step` | LED_THT.3dshapes | recording LED, 3 mm |
| `R_Axial_DIN0207_L6.3mm_D2.5mm_P10.16mm_Horizontal.step` | Resistor_THT.3dshapes | the three 0207 metal film resistors (LED's 1 kOhm, the divider's two 100 kOhm): its body only; downloaded 2026-11-08 with the user's approval, 24,557 bytes, SHA-256 85bdadc9190739c38429da06b1d9c76ccf33aef9a0794a2e7a9dd5b58d9d05fe |

The C&K and Omron models themselves are offered only through partner sites that need an account (searched
2026-10-29: Octopart, SnapEDA, Omron's CAD library), so the KiCad models stand in as a reliable third party's.

KiCad's `Capacitor_THT.3dshapes/C_Rect_L4.0mm_W2.5mm_P2.50mm.step` was also downloaded on 2026-11-08 (30,162 bytes) and not kept: it is a film capacitor's box 10 mm tall, not the dipped ceramic 100 nF bought.
