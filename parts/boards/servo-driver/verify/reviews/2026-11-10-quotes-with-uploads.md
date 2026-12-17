<!-- A second pass on prices by a separate agent on 2026-11-10, after the user allowed the Gerber zip and the BOM and
placement files to be uploaded to JLCPCB and PCBWay for quotes. No sign-in anywhere. Kept as received, shortened. -->

## Quotes with the Gerbers uploaded (2026-11-10, USD as shown)

| Service | 5 bare | 2 assembled, before shipping | 5 assembled | Shipping to Luxembourg | Lead time | Live or estimate |
|---|---|---|---|---|---|---|
| JLCPCB | $13.10 | $73-81 | $91-99 | DHL or DHL DDP $23.52, 2-4 days; UPS $24.89, 5-7; Global Standard Direct Line $11.09-13.93, 12-16 | PCB 3-4 days; assembly 1-3 | Live: board, shipping, part prices and stock. Computed from the fee table: assembly |
| PCBWay | $32.20 | $61.20 + parts | $61.20 + parts | DHL $33.16, 3-5 days; Global Standard $17.52, 8-10; freight promotion -$30 (-$17.52 on Global Standard) | PCB 4-5 days; assembly not quoted | Live calculator. The $29 assembly labour is promotional (list $203.62 / $205.40). Parts and the final price only after their manual review |
| Elecrow | $44.90 | $129.90 + parts | $129.90 + parts | FedEx IP $32.48, 3-5 days; DHL $37.09, 2-5; Economy Express $15.12, 6-11 | PCB 5-8 working days | Live calculator: assembly $73 (the same for 2 or 5) and stencil $12. Parts quoted by a manager within a working day |
| Seeed Fusion | $39.90 | not obtainable | not obtainable | DHL $29.78, 3-5 working days; cheaper posts $15-19, 3-25 | PCB 4-6 working days; assembly 7-15 with their stocked parts | Board and shipping live. Assembly needs a login before the BOM upload |
| NextPCB | $32.99 ($12.99 first order) | not obtainable | not obtainable | DHL $24.87 ($14.87 promotion), 2-5 days; China Post $15.22, 11-33 | PCB 72 h; assembly "7 working days" | Board and shipping live. Assembly only after file uploads |

**JLCPCB, 2 / 5 assembled:** PCB $13.10; set-up $8.18; stencil $1.53; extended parts 11-12 x $3.07 = $33.77-36.84;
joints $0.42-0.61 / $1.05-1.52; parts $16.01-20.68 / $33.68-37.68 (exact quantities, or with their minimum and
attrition quantities). All 26 part types found, in stock and marked "Economic and Standard": none needs Standard
assembly. 14 are basic and 12 extended; C64886 is flagged "preferred" in the library data, so its fee may be
waived. Lowest stock: C173542 912, C136278 973. The fitted parts have 131 pads by the footprints, not the 190
estimated before (under $1 of difference).

**JLCPCB's analysis of the uploaded Gerbers:** all 14 files read, KiCad recognised, 4 layers, 52.8 x 52.0 mm;
minimum track 0.25 mm; 151 plated holes (smallest 0.30 mm), 3 non-plated (2.70 mm); minimum ring 0.149 mm; 137
surface pads on top, none on the bottom; result "ok", no warnings. "Tented" vias cannot be chosen for this board:
the form puts "Plugged" in its place at no charge. PCBWay's parser agrees: 52.8 x 52 mm, 4 layers, 0.3 mm drill,
6 mil spacing.

**Where each stopped for want of an account:** JLCPCB at NEXT after switching on PCB Assembly (before the BOM and
placement upload); PCBWay at Save to Cart (its BOM step comes after); Elecrow at Get A Quotation; Seeed at its login;
NextPCB at its file uploads.

**Left behind:** the Gerber zip on JLCPCB (an anonymous upload, no cart) and on PCBWay's storage (no cart). The BOM
and placement files were uploaded nowhere. No accounts, carts or chat messages.

Sources: https://cart.jlcpcb.com/quote, https://jlcpcb.com/parts, https://jlcpcb.com/help/article/pcb-assembly-price,
https://www.pcbway.com/orderonline.aspx, https://www.pcbway.com/QuickOrderOnline.aspx,
https://www.elecrow.com/pcb-manufacturing.html, https://www.elecrow.com/pcb-assembly.html,
https://www.seeedstudio.com/fusion_pcb.html, https://support.seeed.cc/portal/en/kb/articles/fusion-pcba-specification,
https://www.nextpcb.com/pcb-quote, https://www.nextpcb.com/pcb-assembly-quote
