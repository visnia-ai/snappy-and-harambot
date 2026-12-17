<!-- JLCPCB's automatic analysis of r3's Gerber zip, read on 2026-12-07 at 15:27 after the user's OK that day.
No sign-in, no cart, nothing ordered. The figures as received are in 2026-12-07-jlcpcb-r3-gerbers.json. -->

## JLCPCB's reading of r3's Gerbers (2026-12-07)

**The file:** `fab/servo-driver-gerbers.zip` as committed in f647320 (211,795 bytes, 14 files, SHA-256 396bca59...100f8376).
It holds no name, path or address (searched before sending).

**How:** posted to the upload request of JLCPCB's quote page (https://cart.jlcpcb.com/quote) in an anonymous
session, as for r2: the app's browser cannot hand a local file to a page. The analysis was read from the page's own
analysis request (ready after about 80 s), and the page was then opened on the upload.

| JLCPCB reports | Its value | The board's own files |
|---|---|---|
| Result | "ok", result code RES_OK; no hole to be shrunk or split by agreement | |
| Files read | 14, recognised as KiCad's | 14 in the zip |
| Layers | 4 | 4 |
| Size | 52.8 x 52.0 mm | 52.8 x 52.0 mm |
| Plated holes | 147, the smallest 0.30 mm | 147 in `servo-driver-PTH.drl` |
| Unplated holes | 3, of 2.70 mm | 3 in `servo-driver-NPTH.drl` |
| Slots | none | none |
| Smallest ring round a hole | 0.149 mm | drawn 0.15 mm |
| Smallest track | 0.25 mm | 0.25 mm |
| Smallest gap | 0.20 mm, between two pads | the design rule's 0.2 mm |
| Surface-mount pads | 143 on top, none underneath | r2: 137 (twelve fuse pads came to the top, the I2C socket's six went) |
| Pads with holes | 35 | |
| A holed pad to a surface-mount pad, at the least ("tht2smd") | 1.05 mm | |
| Points for its flying-probe test | 220 | |

**The quote page on that upload:** "Detected 4 layer board of 52x52.8mm", both sides drawn in its preview, four
layers and 52.8 x 52 mm filled in, no warning about the board (the notes it shows are about options not chosen:
press-fit holes, edge plating).

**What this does not cover:** the parts list and the placement file (uploading them needs an account, so JLCPCB's
placement preview and its check of the parts against the pads are still to be seen at ordering), and its engineers'
own review, which follows an order.

**Left behind:** the zip on JLCPCB's storage as an anonymous upload. No account, no cart, no message.
