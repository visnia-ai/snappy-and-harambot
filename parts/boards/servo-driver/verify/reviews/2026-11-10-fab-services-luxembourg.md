<!-- Independent review by a separate reviewer agent on 2026-11-10 (it saw the netlist and footprints, not the
designer's reasoning). Kept as received; what was done about each finding is in ../../VERIFICATION.md. -->

## PCB fabrication and assembly options for Luxembourg (checked 2026-11-10)

For this board, JLCPCB Economic assembly is the best full-assembly route at about EUR 107-135 landed, and it costs about the same as buying bare boards and parts separately. Live calculators gave the bare-board, stencil and shipping prices; assembly totals are computed from published fee tables because no vendor quotes assembly without a Gerber/BOM upload, which I did not do.

Conversions use 1 EUR = 1.12 USD (approximate, from secondary reports of early-November ECB fixings: https://www.tradingnews.com/news/eur-slips-to-112220-as-dollar-rebounds-from-dxy-101-20).

### EU import rules that changed in 2026 (apply to JLCPCB, PCBWay, LCSC, OSH Park)
- **Flat duty:** since 1 July 2026, EUR 3 per HS code on consumer parcels of EUR 150 or less. IOSS covers VAT only, not this duty. https://jlcpcb.com/help/article/eu-customs-reform-faq (updated 28 Oct 2026), https://taxation-customs.ec.europa.eu/customs/eu-customs-reform_en
- **Union handling fee:** since 1 November 2026, EUR 2 per customs declaration line, any value. https://www.lcsc.com/help-center/notice/eu-union-handling-fee, https://paperjam.lu/article/achats-hors-ue-de-nouveaux-frais-des-le-1er-novembre
- **Carrier disbursement fee, Luxembourg:** DHL 3% (min EUR 15), UPS 3% (min EUR 19.10), FedEx 2.5% (min EUR 15). JLCPCB says this fee applies with or without DDP, though it "may be discounted" under DDP. (JLCPCB FAQ above)
- **VAT:** 17% on goods plus shipping plus duty.

### A. Full assembly

**JLCPCB** (fee table https://jlcpcb.com/help/article/pcb-assembly-price, updated 22 Oct 2026; capabilities https://jlcpcb.com/capabilities/pcb-assembly-capabilities)

| Item | Economic | Standard |
|---|---|---|
| Setup | $8.18 | $25.56 per side |
| Stencil | $1.53 | $8.21 per side |
| Feeder loading | $3.07 per extended part type (basic free) | $1.53 per part type |
| SMT joint | $0.0016 | $0.0016 |
| Other | none listed | packing $0.50+, handling fee from $14.93, $0.48 single-board surcharge |
| Board limits | 2/4/6 layers, 0.8-1.6 mm, single side, min 10x10 mm | min 70x70 mm (this board would need rails) |
| Assembly time | 1-3 days | 4 days or more |

- **4-layer boards qualify for Economic**: 1.6 mm green with HASL or ENIG, 2-50 pcs.
- **Minimum assembled quantity is 2**, so 2 or 5 of the 5 boards.
- **Bare 4-layer price, 5 pcs, 52.8 x 52 mm** (live, https://cart.jlcpcb.com/quote): $8.00 leaded HASL, $13.10 lead-free HASL, $24.90 ENIG; 3-4 day build.
- **Shipping to Luxembourg** (live, 0.17-0.40 kg):
  - DHL Express or DHL Express (DDP): $23.52, 2-4 business days
  - UPS Saver: $24.89, 5-7 business days
  - FedEx or FedEx (DDP): $28.21, 5-7 business days
  - EuroPacket: $25.75-28.45, 5-8 business days
  - Global Standard Direct Line: $8.75-13.49, 12-16 business days, limit $150 and 2 kg
- **Tax handling:** DDP pre-collects VAT, duty, handling fee and disbursement fee at checkout. Global Standard Direct Line pre-collects the handling fee. On IOSS/CPT methods the recipient pays the duty and handling fee on import. EuroPacket incurs no handling fee.

Computed job cost, lead-free HASL, 12 extended parts:

| | 5 assembled | 2 assembled |
|---|---|---|
| PCB | $13.10 | $13.10 |
| Setup + stencil | $9.71 | $9.71 |
| Extended parts (12 x $3.07) | $36.84 | $36.84 |
| Joints (est. 190 per board) | $1.52 | $0.61 |
| Components (est.) | $25 | $12 |
| **Subtotal** | **$86 (EUR 77)** | **$72 (EUR 65)** |
| Landed via DHL DDP (est.) | EUR 120-135 | EUR 111-126 |
| Landed via Global Standard Direct Line (est.) | EUR 107 | not computed |

- The DHL range depends on whether the full EUR 15 disbursement fee is charged.
- Assembling only 2 may be declared as two HS codes (assembled plus bare), doubling duty and handling fee; I assumed so.
- Delivery: 6-10 business days by DHL, 16-22 by Global Standard Direct Line.
- Standard PCBA for the same job is roughly $40-55 more (est.).

**PCBWay** (live, https://www.pcbway.com/orderonline.aspx)
- Bare 5 pcs: $32.20 lead-free HASL, $62.04 ENIG; 4-5 days.
- Assembly labour for 5 pcs, 27 unique / 60 SMD parts: $29.00 promotional (list $91.29), parts excluded and subject to review.
- DHL to Luxembourg for the assembled order: $33.16, 3-5 business days, less a $30 order discount.
- Live total excluding parts and tax: $64.36. With parts (est. $50) and taxes, about EUR 125-140 landed (est.).
- DHL(IOSS) and FedEx(IOSS) prepay VAT, for private addresses only; DHL(DTP) prepays duties and taxes.
- Assembly lead time is not quoted online.

**European assemblers**

| Vendor | Assembly price | Lead time | Notes |
|---|---|---|---|
| AISLER Amazing Assembly | Not obtainable without assigning a BOM; est. EUR 250-350 for 1-2 boards, from the 2022 fee model of EUR 7.50 per distinct part | 18 business days total | Min 1 board; EU-made, no customs. https://community.aisler.net/t/service-status/399, https://community.aisler.net/t/amazing-assembly-gets-radical-price-cuts/905 |
| Eurocircuits (Belgium) | Needs BOM upload; not obtained | 6 working days (3 + 3) | 1-5 boards. https://www.eurocircuits.com/services/pcb-proto/ |
| Beta Layout PCB-POOL | Needs file upload; not obtained | 6 working days for boards | Free stencil included. https://eu.beta-layout.com/pcb/configurator/ |
| Multi-CB | n/a | n/a | Sells only to companies and public institutions, so not usable privately. https://portal.multi-circuit-boards.eu/ |
| SAFE-PCB | No data found | | |

### B. Bare 4-layer boards

| Vendor | Qty | Price | Stencil | Build | Shipping to Luxembourg | VAT/customs |
|---|---|---|---|---|---|---|
| JLCPCB | 5 | $13.10 HASL-LF / $24.90 ENIG | $3.10 custom 100x100 mm; $7.22 standard 380x280 mm | 3-4 days | $8.75-23.52 (see A) | Import rules above |
| PCBWay | 5 | $32.20 / $62.04 | $15.00 framed (pushes DHL to $50.22) | 4-5 days | DHL $29.58; Global Standard $7.22, 8-10 business days | Import rules above |
| AISLER | 3 | EUR 24.73 net (EUR 29.43 at 19%) Budget; EUR 50.61 net Blitz | EUR 7.61 net (formula) | 10 business days; Blitz 4 | Free untracked DHL Warenpost, 4-14 business days; UPS priced at checkout | EU seller, VAT at checkout, no customs |
| AISLER | 6 | EUR 35.46 net (EUR 42.20 at 19%) | same | 10 business days | same | same |
| Eurocircuits | 2 / 5 | EUR 118.26 / 133.50 net | EUR 28.99 net | 3 working days | Shown only after login | EU seller; calculator shows 21% Belgian VAT |
| Beta Layout | 5 | EUR 165.67 net | Free | 6 working days | Not shown | EU seller |
| Multi-CB | 5 | EUR 33.05 (9 days) / EUR 87.20 (6 days) net | EUR 9.90 | | | Business customers only |
| OSH Park | 3 | $42.56 computed at $10 per sq in | Not offered in their docs | Ships in 9-14 calendar days | Free untracked post, 2-4 weeks; FedEx about $20-35, about 7 days | No VAT collection mentioned; expect import charges on arrival |

- AISLER 4-layer 35 µm is ENIG only; lead-free HASL is "not orderable via self-checkout".
- Whether AISLER applies 17% to a Luxembourg consumer is not confirmed; its calculator shows 19%.
- Sources: https://aisler.net/en/products/boards, https://community.aisler.net/t/our-simple-pricing/102, https://community.aisler.net/t/shipping-methods/672, https://be.eurocircuits.com/shop/assembly/configurator.aspx, https://docs.oshpark.com/services/four-layer/, https://docs.oshpark.com/submitting-orders/shipping-information/

### C. Parts for self-assembly
- **LCSC** (live cart, https://www.lcsc.com/cart):
  - Global Direct Standard Line $11.76, 7-15 business days.
  - UPS $34.48, FedEx $36.09-36.61, DHL $41.31.
  - $3 handling fee on orders under $15.
  - Terms are FCA: the buyer pays VAT, duty and courier fees. https://www.lcsc.com/help-center/shipping-delivering/customs-duties-taxes
  - Duty is EUR 3 per first-level category. https://www.lcsc.com/help-center/notice/eu-low-value-import-regulations-2026
  - Handling fee: express carriers leave it to you at clearance; on other channels LCSC collects EUR 2 per line.
  - LCSC parts can ship combined with a JLCPCB order.
- **DigiKey Luxembourg:** free delivery from EUR 75, otherwise EUR 25; about 3 days; UPS/FedEx are DDP, DHL is CPT. https://www.digikey.lu/en/help-support/delivery-information
- **Mouser Luxembourg:** free shipping on most orders over EUR 75; Incoterms DDP. The fee below the threshold was not found. https://www.mouser.lu/ProductDetail/571-2922533
- **TE 292253-3** (prices ex VAT):

| Distributor | Stock | Price |
|---|---|---|
| DigiKey | 17,598 | EUR 0.34 at 1; EUR 0.289 at 10 |
| Mouser | 24,223 | EUR 0.318 at 1; EUR 0.275 at 10 |
| Farnell Belgium | 1,172 | EUR 0.317 at 10+, minimum 10 |

  - https://www.digikey.lu/en/products/detail/te-connectivity-amp-connectors/292253-3/1855245
  - https://be.farnell.com/en-BE/search?st=292253-3 (delivery to Luxembourg from this store not verified)

### D. Design-rule minimums for 4-layer boards (mm)

| Rule | JLCPCB | AISLER 4L 35 µm ENIG (updated 07/07/2025) | PCBWay | Eurocircuits PCB proto | OSH Park 4L |
|---|---|---|---|---|---|
| Trace / space | 0.09 / 0.09 | 0.125 / 0.125 | 0.10 / 0.10 (form default 6/6 mil) | 0.15 / 0.15 | 0.127 / 0.127 |
| Via drill | 0.15 (0.2 preferred; 0.3 is the default quote tier) | 0.25-0.45 | 0.15 (default 0.3) | 0.25 finished | 0.254 |
| Via annular ring | pad = hole + 0.1 (0.15 preferred) | 0.10 | 0.15 | pad = hole + 0.35 | 0.10 |
| PTH annular ring | 0.15 min, 0.20 recommended | 0.30 (any drill over 0.45) | 0.25 | pad = hole + 0.35 | 0.10 |
| Hole to copper | via 0.2; PTH 0.28 min, 0.35 rec.; inner PTH 0.3 | NPTH 0.25; PTH not stated | 0.18 inner | not found | 0.254 inner |
| Copper to edge | 0.2 routed, 0.4 V-cut | 0.30 | 0.25 | 0.25 outer, 0.40 inner | 0.381 |
| Drill to drill | via 0.2, pad holes 0.45 | 0.30 | 0.28-0.40 | 0.25 | not stated |
| Silkscreen line / height | 0.15 / 1.0 | 0.15 / 0.8 | 0.15 / 0.8 | 0.10 / 1.0 | not stated |
| Mask dam | 0.10 green | 0.10 | 0.10 green | 0.075 | 0.10 |

- AISLER extras: silkscreen at most 25% coverage per side, 0.125 mm from pads; 0.05 mm mask expansion suggested; NPTH 0.5 mm minimum; "Buried, blind, micro or tented vias are not supported".
- AISLER inner copper thickness is only shown in an image on its stackup page; I could not read it.
- Sources: https://jlcpcb.com/capabilities/pcb-capabilities, https://community.aisler.net/t/4-layer-35-m-enig-design-rules/3733, https://www.pcbway.com/capabilities.html, https://www.eurocircuits.com/technical-guidelines/pcb-design-guidelines/copper-layers/, https://docs.oshpark.com/services/four-layer/

**One rule set that passes both JLCPCB and AISLER** (your 0.2 mm trace/space and 0.3 mm drill already fit):
- Vias: 0.3 mm drill, 0.6 mm pad or larger (0.7 mm also passes Eurocircuits).
- Through-hole pads: hole + 0.6 mm or more. AISLER's 0.30 mm ring is the binding constraint for the TE and JST XH pads.
- Hole to other-net copper: 0.35 mm.
- Copper to board edge: 0.40 mm.
- Drill to drill: 0.5 mm; NPTH 0.5 mm or larger.
- Silkscreen: 0.15 mm line, 1.0 mm height.
- Mask: 0.05 mm expansion, 0.10 mm dam.
- Finish: ENIG if AISLER must stay an option.

### Recommendation

| Route | What | Landed cost (est.) | Delivery | Main risk |
|---|---|---|---|---|
| (a) Full assembly | JLCPCB Economic, 5 PCBs all assembled, lead-free HASL | EUR 120-135 by DHL DDP; about EUR 107 by Global Standard Direct Line | 6-10 business days; 16-22 | A part flagged "Standard only" (check the polymer caps, inductor and JST SH) forces Standard PCBA at roughly +$40-55 and needs rails. Taxes were not seen at checkout. |
| (b) Bare boards, EU | AISLER 3 boards ENIG + stencil | EUR 38 incl. VAT; parts from Mouser/DigiKey add about EUR 65-90 unless the order reaches EUR 75 | 12-24 business days on Budget | Only 3 boards; slow; needs the stricter AISLER rules above; total is no cheaper than (a). |
| (b) Bare boards, cheapest | JLCPCB 5 boards + 100x100 mm stencil | EUR 42 by Global Standard Direct Line; EUR 53-68 by DHL DDP; LCSC parts add about EUR 45-60 | 15-20 business days; 5-8 | Two customs lines (PCB and stencil) plus a separate parts import; per-line fees erode the saving. |

Assembling all 5 at JLCPCB costs only about EUR 9 more than assembling 2.

### Left behind in the Browser pane
- An anonymous LCSC cart holds one test line (100 x C25804, $0.22) that I added to read shipping rates; I did not delete it.
- An anonymous AISLER example project (PCWOWRNE) was created from their own sample.
- The PCBWay chat widget opened by accident; nothing was sent.
- Non-essential cookies were rejected where a banner offered it.
- No accounts, orders, uploads or project files were created.
