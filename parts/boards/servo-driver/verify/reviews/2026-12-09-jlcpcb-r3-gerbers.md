<!-- JLCPCB's automatic analysis of r3's Gerber zip with the three tooling holes, read on 2026-12-09 at 11:03 after
the user's OK that day. No sign-in, no cart, nothing ordered. The figures as received are in
2026-12-09-jlcpcb-r3-gerbers.json; the reading of the files before the tooling holes is 2026-12-07-jlcpcb-r3-gerbers.md. -->

## JLCPCB's reading of r3's Gerbers with the tooling holes (2026-12-09)

**The file:** `fab/servo-driver-gerbers.zip` as committed in fab7d88 (219,129 bytes, 14 files, SHA-256 b978c82a...1f436c2d82).
It holds no name, path or address (searched before sending).

**How:** as on 2026-12-07: posted to the upload request of JLCPCB's quote page (https://cart.jlcpcb.com/quote) in
an anonymous session, the analysis read from the page's own analysis request (ready after about 20 s; asked again
90 s later: the same answer), and the page then opened on the upload.

| JLCPCB reports | Its value | On 2026-12-07 | The board's own files |
|---|---|---|---|
| Result | "ok", result code RES_OK; no hole to be shrunk or split by agreement | the same | |
| Files read | 14, recognised as KiCad's | 14 | 14 in the zip |
| Layers | 4 | 4 | 4 |
| Size | 52.8 x 52.0 mm | the same | 52.8 x 52.0 mm |
| Plated holes | 147, the smallest 0.30 mm | 147 | 147 in `servo-driver-PTH.drl`, the file of 2026-12-07 but for its date lines |
| **Unplated holes** | **6, the smallest 1.152 mm** | 3, of 2.70 mm | 6 in `servo-driver-NPTH.drl`: three of 1.152 mm (TH1-TH3), three of 2.70 mm |
| Slots | none | none | none |
| Smallest ring round a hole | **no figure this time** | 0.149 mm | drawn 0.15 mm |
| Smallest track | 0.25 mm | 0.25 mm | 0.25 mm |
| Smallest gap | 0.20 mm, between two pads | the same | the design rule's 0.2 mm |
| Surface-mount pads | 143 on top, none underneath | the same | |
| Pads with holes | 38 | 35 | three more holes |
| A holed pad to a surface-mount pad, at the least ("tht2smd") | 1.05 mm | 1.05 mm | |
| Points for its flying-probe test | 226 | 220 | |

**The quote page on that upload:** "Detected 4 layer board of 52x52.8mm", both sides drawn in its preview, four
layers and 52.8 x 52 mm filled in, no warning about the board (the notes it shows are about options not chosen:
press-fit holes, edge plating).

**Two things in the answer that are not explained:**

- **No smallest ring.** The field that held 0.149 mm on 2026-12-07 is empty. Why is not known. The plated holes
  and their pads are those of that day (the plated drill file differs in its date lines only; `verify/rev_diff.py`
  found every track and via of all 29 nets where it was), and KiCad's design-rule check and `verify/spacing.py`
  pass on today's files, so the smallest ring is still the 0.15 mm drawn.
- **A figure it calls "pthCircumference" rose from 129.12 to 139.98 mm**, which is the three tooling holes' walls
  (3 x pi x 1.152 = 10.86 mm). The figure never was the plated holes' walls (224.6 mm by the drill file); 129.12 mm is pi x 41.1 mm, which
  is what the 0.3, 0.4 and 1.0 mm plated holes' diameters add up to (69, 46 and 2 holes). The three 2.70 mm unplated holes are not in it, the three
  tooling holes are. What JLCPCB uses it for is not known, and its automatic answer does not tell plated holes
  from unplated ones at all (it reports no unplated hole in its totals, on either day). The drill file declares
  the six holes non-plated, and JLCPCB lists them under `servo-driver-NPTH.drl`. The order's remark now says in
  words that the three 1.152 mm holes are unplated tooling holes (`docs/build.md`, step 3).

**What this does not cover:** the parts list and the placement file (uploading them needs an account: done later
that day in the user's own, `2026-12-09-jlcpcb-account-quote.md`), whether its
assembly line uses these tooling holes or drills its own, and its engineers' own review, which follows an order.

**Left behind:** the zip on JLCPCB's storage as an anonymous upload (the third: r2's, r3's before the tooling
holes, and this one). No account, no cart, no message.
