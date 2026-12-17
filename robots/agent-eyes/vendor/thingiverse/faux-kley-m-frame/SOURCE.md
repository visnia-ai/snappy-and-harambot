# Faux-kley M-Frame: a printable frame for Oakley M Frame lenses (reference, not a part)

- File: `m-frame_02-27-24.stl`, from "Faux-kley M-Frame - Frames to fit Oakley M-Frame lenses" by jmac5,
  https://www.thingiverse.com/thing:4622423 (file download:14151866, updated 2024-02-28), CC BY 4.0. Downloaded
  2026-11-03 with the user's approval.
- How it was fetched: Thingiverse's download and CDN links answer `curl` with a Cloudflare challenge (403), so the
  file was read in the browser and its triangles passed over as an indexed mesh, then written back as a binary STL
  here. The triangles are the original's to the bit: SHA-256 of the 4396 facets' vertex bytes
  6db9c646c9011b6ae91c066df9c46ed6e40cdd0d3b421ebb501436adffc5a360 in both. The facet normals were recomputed, so
  the file's own hash differs: original 6ffd3f46463844b4be81a492da007c94f0ed5cfa1dfeda5ffdc9190700a761f6 (219884
  bytes), this copy cd8d158bfcef22ebd5a73a1ffc56001c213f2969e33a3e94c9533ee42834ff17.
- Not kept: `m-frame_02-27-24.skp` (download:14151883, 318421 bytes, SHA-256
  a8ec03028a45f4d0fa896503eb0cd94877d357b2324136d619dc5642bce84c40), the designer's SketchUp model. Read in the
  browser: SketchUp 2023, millimetres, no named groups or components (no lens in it), the same geometry as the STL.
- What it is: a print plate in mm: the brow bar printed upside down (two halves, z = 0 is the bar's top), two
  temples, two hinge pieces and a nose piece. It is a hobbyist's fit, not Oakley's data. The designer: copy lenses
  differ, an M2 lens needs the print at 103 %, and the lens pitch was corrected by eye (2023-09-14).

## What it says about the lens (measured 2026-11-03)

- Wrap, seen from above: the brow's lens channel follows a circle of R 78.8 mm through its centre line (0.10 mm rms,
  0.30 mm worst; 75 mm over the middle 60 mm, about 88 mm towards the ends).
- The channel ends about 56 deg each side of the centre: the lens's top edge is about 150 mm long round the curve and
  about 130 mm across.
- Thickness: the nose piece's slot for the lens is 2.0 mm; the brow channel is 1.9-2.9 mm wide (median 2.3), 3.0-5.8
  mm deep. So a lens about 2.0 mm thick, held by friction.
- The top edge lies within 2.2 mm of a plane (the channel's floor height varies 2.0-4.2 mm).
- Nose notch, from the nose piece (rough): a V about 27 mm wide and 17 mm tall.
- Not in the model: the lens's lower outline (Strike, Sweep, Hybrid and Heater differ), its height and its curve
  from top to bottom. Measure a bought lens for those.
