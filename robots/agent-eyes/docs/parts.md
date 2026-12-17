# Parts and their models

Prices and shops: `cad/bom.py` (writes `out/bom.json`, `out/bom.csv`; shown in Studio's Build and Electronics
tabs). Where each CAD model comes from: `cad/model_sources.py` (check 10). All files below were downloaded on
29 Oct 2026 with the user's approval; `vendor/*/SOURCE.md` records the source of each.

| Part | Model in the CAD | Source | Status |
|---|---|---|---|
| Seeed XIAO ESP32-S3 Sense | drawn in the frame of Seeed's STEP (both boards, USB-C, connectors as boxes; the stock camera left out) | `vendor/drawn/seeed-xiao-esp32s3-sense.step`, by `tools/drawn_parts.py` (2026-12-16; Seeed's own file carries no licence to pass it on and is not kept) | drawn |
| OV5640 AF camera (Seeed 114993115) | drawn: 8.5 mm square, 5 mm deep, 3 x 1.5 mm barrel | no model or drawing published (Seeed, Digi-Key, Pakronics searched) | **placeholder: measure on arrival** |
| LiPo with protection board: a 502035, listed 350 mAh (amazon.de B0CYT8JSSP; a third, NTC wire is left unconnected), or a 602035, 400 mAh (B0FBCNWH5N) | drawn at the larger listed envelope, 37.5 x 20.5 x 6.0 | listings only; no drawing or STEP | **drawing from a listing: measure on arrival** |
| ECE ESP1010 subminiature slide switch (reichelt SS ESP101) | drawn from ECE's dimensioned drawing: housing 10 x 2.5 x 4.5 mm on 0.5 mm feet, slider 8.4 mm (1.6 mm travel), knob 2.3 mm long and 1.5 mm proud, pins 0.6 x 0.5 mm at 2.54 mm | reichelt's datasheet (a scan, read 6 Nov, not stored); no STEP found | **drawing from the maker's drawing: measure on arrival** |
| Tactile switch 6 x 6 x 5 mm THT, generic (reichelt TASTER 9302; the Omron B3F-1020's size) | KiCad's 6 x 6 x 5 mm THT tactile switch | `vendor/kicad/packages3D/` | third-party model |
| 3 mm LED | KiCad's LED_D3.0mm | `vendor/kicad/packages3D/` | third-party model |
| ruthex RX-M2x4 insert (owned) | drawn in the frame of ruthex's STEP | `vendor/drawn/ruthex-rx-m2x4.step`, by `tools/drawn_parts.py` (2026-12-16) | drawn |
| M2 x 10 slotted cheese head (DIN 84 / ISO 1207), owned | bd_warehouse, from the standard | | standard |
| Silicone nose pads, 5 pairs, 1.8 mm, D-shaped (amazon.de B0H33BXVQP) | drawn on the bridge legs, 6.5 x 1.5 mm in section | the listing only | **placeholder: trim and measure on arrival** |
| Lens: Sutro Lite replacement lens, clear, aftermarket (amazon.de B09MS14T6X) | top edge measured on the FBZ Lite's STLs (R 95.6 mm through the channel, dipping 17 mm toward the tips, tips at 46 deg, nose notch); thickness 1.6 mm (in a 1.74 mm channel) and outline below the top edge estimated | `vendor/makerworld/fbz-lite/` (MakerWorld, no redistribution: SOURCE.md has the link and SHA-256); no model of the lens published | **placeholder: measure a bought lens** |

Since 6 Nov (the user's choice) the parts come from three shops: amazon.de, OpenELAB (the camera, Seeed's own) and
reichelt, which sells the small parts singly: the switch, the button, the LED, the three resistors and the capacitor,
EUR 1.34 in all plus EUR 6.95 shipping. The switch is reichelt's smallest slide switch with a raised knob, ECE's
ESP1010: a thin housing standing on its pins, the knob on its narrow top face. It sits in a window through the left
block's outer wall, its top 0.3 mm under the wall's face, so the knob stands 1.2 mm out; two printed plates either
side end in stops behind its feet. (APEM's NK236, the same size at reichelt, has a flush slider: a wall would cover
it.) The button is a generic 6 x 6 x 5 mm one, the Omron B3F-1020's size, so KiCad's model still fits; keep a 5 mm
one (not 4.3 mm) so that the plunger reaches through the outer wall. Measure both on arrival. OpenELAB also sells
switches (SHOU HAN SK12D07 slide switches, TS665CJ buttons, EUR 0.53-0.68 for 10) but ships them from Shenzhen in 5-10
working days.

When the camera arrives: measure the module (square, depth with the autofocus motor, barrel diameter and length,
where the flex leaves), set `CAM_W`, `CAM_D`, `CAM_LENS_R`, `CAM_LENS_L` in `cad/agent_eyes.py`, and change its record
in `cad/model_sources.py` to `drawing` with what you measured.

The camera arrived (2026-11-14, the user's photo): its flex (marked MJY5OAF-F3M-VF) is much longer than the stock
camera's, roughly 60-70 mm (estimate from the photo, not measured). The CAD assumes a short flex folded 90 degrees in
the 3.7 mm between the camera and the boards' front edge, so the excess has no place yet. Measure its length (module to
the end of the contacts) and width; then the CAD finds room for it (folded in that channel, or along the outer wall)
or moves the camera.

The antenna (Seeed 2.4G A-02, 2026-11-14) looks larger than the 22 x 14 mm drawn (the right temple's two lips are 14 mm
apart; its pocket takes up to about 37 mm). Its coax now runs 45 mm inside the right block (down between the boards
along their D0-D6 edge, out beside the USB-C, along the floor and down the slit): the whole route from the U.FL to the
antenna is about 95 mm (CAD). Measure the flex's length and height and the coax's length; spare coax coils loosely
(10 mm across or more) in the temple's pocket.

When the lens arrives: measure its width across the tips (139 mm listed), its height, its thickness at the top edge,
the tips' height and the outline of its lower edge and nose notch (a photo on graph paper, square to the lens), then
set `R_LENS`, `T_LENS`, `TIP_DEG`, `LENS_Z0`, `TIP_Z0`, the nose notch and `DIP_Y`/`DIP_Z` in `cad/agent_eyes.py`.
The older M Frame Strike lens's reference (`vendor/thingiverse/faux-kley-m-frame/`) is no longer used.
