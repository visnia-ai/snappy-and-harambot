# Seeed Studio XIAO ESP32-S3 Sense: 3D model

- File: `seeed_xiao_esp32s3_sense.step` (renamed from `Seeed Studio XIAO-ESP32-S3-Sense.step`; 5.7 MB, 103 solids,
  exported 2023-05-27 by Autodesk's translator), and `seeed_render.jpg` (the render in the same zip).
- From: Seeed's wiki resources, https://files.seeedstudio.com/wiki/SeeedStudio-XIAO-ESP32S3/res/seeed-studio-xiao-esp32s3-sense-3d_model.zip
  (8.8 MB zip), downloaded 2026-10-29 with the user's approval.
- What it holds: the XIAO ESP32-S3 board, the Sense expansion board (B2B, microSD, mic, camera FPC connector) and the
  stock camera on its flex. cad/agent_eyes.py leaves out the stock camera and its flex (solids at the camera end, more
  than 6 mm above the XIAO's back): the OV5640 autofocus module takes their place.
- Its frame: boards in x-z, the camera side +y, the USB-C at +x (its face at x 13.81), the XIAO's back at y -0.25.

- 2026-12-16: the STEP file and the render are no longer kept here (no licence to pass them on). The CAD loads
  `vendor/drawn/seeed-xiao-esp32s3-sense.step`, drawn by `tools/drawn_parts.py` in this file's frame.
