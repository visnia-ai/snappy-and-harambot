<!-- r3's Gerber zip, parts list and placement file in JLCPCB's assembly quote, 2026-12-09 12:33-12:36, in the
user's own JLCPCB account (their Chrome session), after their OK that day. Taken as far as the Quote & Order step;
at about 13:10, at the user's word, saved to the cart and the checkout page opened to read the parcel's shipping
prices (below); on 2026-12-11 the address was entered at their word and the user submitted the order for
JLCPCB's review themselves (last section). No remark entered; nothing paid when last read. The figures are in
2026-12-09-jlcpcb-account-quote.json; the two pictures beside this file are JLCPCB's placement preview. -->

## JLCPCB's parts matching, placement preview and quote for r3 (2026-12-09)

**The files:** `fab/servo-driver-gerbers.zip`, `fab/servo-driver-bom-jlcpcb.csv` and `fab/servo-driver-cpl-jlcpcb.csv`
as committed in fab7d88 (the zip is the one JLCPCB read anonymously that morning, `2026-12-09-jlcpcb-r3-gerbers.md`).

**Options set:** FR-4, 4 layers, 52.8 x 52 mm (as it detected), 5 boards, 1.6 mm, green, LeadFree HASL, 1 oz outer
and 0.5 oz inner copper, vias plugged (its default for this board); PCB Assembly: Economic, top side, 2 boards,
tooling holes "Added by Customer", parts chosen by the customer, "Confirm Parts Placement" left at No.

### Parts list

"Total 29 parts detected, 29 parts confirmed": every line of the parts list matched the part of its LCSC number,
none marked short. 15 lines are Basic parts, 14 Extended; the quote charges the Extended fee for ten of them.
Parts for two boards (with JLCPCB's minimum quantities): $20.23.

### Placement preview

All 56 fitted parts are drawn on their pads. Each of the 19 polarised parts was compared with the board's own
silkscreen mark in JLCPCB's preview (the pictures show the board as `docs/board-top.png` does):

| Part | JLCPCB's part shows | The board's silkscreen | |
|---|---|---|---|
| C3, C4, C5 | "+" on the pad toward J3, the can's black stripe on the other | "+" beside that same pad | agree |
| D1 | "-" and the body's band at the end toward the BAT pads | the outline's closed end there | agree |
| D2 | "-" at the end toward R6 | the outline's closed end there | agree |
| D3 | "+" toward J3, "-" away from it | the outline's closed end away from J3 | agree |
| D4 | "+" toward R9, "-" away from it | the outline's closed end away from R9 | agree |
| Q1, Q2, Q3 | pin-1 dot on the body and its pin-1 mark | the triangle at the same lead | agree |
| Q4, Q5, Q6 | pin-1 mark at the base's lead | the triangle at the same lead | agree |
| U1, U2, U4 | pin-1 mark | the triangle at the same lead | agree |
| U3 | pin-1 dot on the body and its pin-1 mark | the triangle at the same lead | agree |
| J2, J3 | the housing on the silkscreen outline on all four sides (a half turn would stand about 1 mm off to one side) | the outline | agree |

This is the step `verify/jlc_footprints.py` could not take: that JLCPCB's page puts its drawings on the board
with the zero and the turning sense the check assumed. It does. The marks in the preview come from the same
drawings the check read, so the two are not independent; the bodies' own marks (the dots on Q1-Q3 and U3, the
capacitors' stripe, D1's band) are.

### Quote (before shipping, duty and VAT)

| | JLCPCB's quote | The estimate in `docs/build.md` |
|---|---|---|
| Five boards (special offer $8.00, LeadFree HASL $5.10) | $13.10 | $13 |
| Assembly set-up $8.24, stencil $1.55 | $9.79 | $10 |
| Extended components fee | $30.90 | $31-40 |
| Components, 29 items | $20.23 | $19 |
| SMT assembly $0.73, nitrogen reflow $0.86 | $1.59 | $1 |
| Hand soldering of the two headers $3.61, manual assembly $0.36 | $3.97 | $4 |
| **Total** | **$79.58** | **$78-87** |

Build time shown: boards 3 days, assembly 3-4 days. Weight 380 g.

**The extended components fee** is, in the page's words, for changing "the feeders on P&P machines", "$3.09 per
Extended Component": a charge per kind of part and per order, whatever the number of boards. $30.90 is ten kinds.
Fourteen lines are Extended; by the arithmetic the four not charged are the two fee-free ones (the B5819WS and the
MMBT3906, `2026-12-04-jlcpcb-library-study.md`) and the two through-hole headers, which no feeder places. The page
does not list them.

**All five boards assembled** (the form offers 2 or 5; read at 12:54 with PCBA Qty 5, then set back to 2):
**$100.49**: boards $13.10, set-up $8.24, stencil $1.55, components $39.88, extended fee $30.90 (the same), SMT
assembly $1.44, hand soldering $3.61, manual assembly $0.86, nitrogen reflow $0.91; 527 g. That is $20.91 more for
three more finished boards: $39.79 a finished board with two, $20.10 with five, before shipping, duty and VAT.

**Shipping to Luxembourg:** the quote form's list at 13:00, priced for the bare boards' 0.17 kg, and the cart's
list at about 13:10, priced for the parcel as it would be sent (five boards, two assembled, 0.38 kg):

| Method | Quote form, 0.17 kg | Cart, 0.38 kg | JLCPCB's delivery time |
|---|---|---|---|
| Global Standard Direct Line (parcels to 2 kg and $150) | $8.75 | $13.06 | 12-16 business days |
| DHL Express, and DHL Express (DDP) | $22.86 | $22.86 | 2-4 business days |
| UPS Worldwide Express Saver | $23.47 | $23.47 | 5-7 business days |
| FedEx Express (DDP) | $26.54 | $26.54 | 5-7 business days |
| FedEx Express | $27.80 | $27.80 | 5-7 business days |
| EuroPacket | $25.75 | $28.45 | 5-8 business days |

(Also offered: the buyer's own UPS or DHL account, $2.00.) On 2026-11-10 the same list ran $8.75-13.49 for the
Direct Line and $33.16 for DHL on an assembled order (`2026-11-10-fab-services-luxembourg.md`).

**The cart, with DHL Express as the page had it selected:** merchandise $79.58, shipping $22.86, coupons -$10.00,
subtotal $92.44; estimated shipping date 2026-12-15; weight 0.38 kg. The coupon line's note: "This is an estimated
discount. Final discount is determined at checkout and may change based on your shipping destination, delivery
method, and order details." Which coupon it is, and whether it holds with the Direct Line, was not read.

**Checkout** opens on step 1, an empty shipping address form (name, country, state, city, street, postal code,
mobile number), then "2. Shipping Method" and "3. Submit Order"; its summary shows merchandise $79.58 and a grand
total of $79.58, with no duty or VAT line before an address is given. Nothing was typed there; the tab went back to
the cart. **So JLCPCB's own figure for duty and VAT is still not known:** it needs the address, which is the
user's to enter.

**Checkout with the address, 2026-12-11** (the checkout page of 2026-12-09 had lapsed; the cart had not). The
user gave their name, mobile number and home address in Luxembourg; entered as "Individual Customer",
"Residential address", and saved to the account at their word. Step 2 then prices every method, with JLCPCB's own
tax lines (five boards, two assembled, merchandise $79.58, 0.38 kg):

| Method | Shipping | VAT | Customs duty | Union handling fee | Disbursement fee | **Grand total** | Days |
|---|---|---|---|---|---|---|---|
| Global Standard Direct Line | $13.96 | $15.91 | $6.51 | $4.34 | - | **$120.30** | 12-16 |
| DHL Express (IOSS) | $23.56 | $17.54 | at the door | at the door | - | $120.68 + | 2-4 |
| UPS Worldwide Express Saver (IOSS) | $24.18 | $17.64 | at the door | at the door | - | $121.40 + | 5-7 |
| FedEx Express (IOSS) | $31.54 | $18.90 | at the door | at the door | - | $130.02 + | 5-7 |
| FedEx Express (DDP) | $27.60 | $20.07 | $6.51 | $4.34 | waived | **$138.10** | 5-7 |
| DHL Express (DDP) | $23.90 | $19.44 | $6.51 | $4.34 | $8.27 | **$142.04** | 2-4 |

The page's note on the three IOSS methods: "Under IOSS, the following EU fees cannot be prepaid and must be paid by
the recipient at destination (plus carrier fees): 1. Customs Duty (Effective 1 July 2026): Applies to B2C shipments
under €150. 2. Union Handling Fee / UHF (Effective 1 November 2026): Applies to ALL B2C shipments, regardless of
value. To prepay all costs and avoid extra arrival fees, please switch to DDP shipping." The Direct Line carries no
such note and lists duty and handling fee in its total. The disbursement fee's note: 2-3 % of duties and taxes,
minimum USD or EUR 10-20, by carrier and country; FedEx (DDP) is offered with it waived. EuroPacket is not in this
list. Also offered: "Use My own Freight Account" (FCA).

**The residential surcharge is not itemised.** With the home address the shipping lines are $0.70 (DHL Express),
$0.71 (UPS), $0.90 (Direct Line), $1.04 (DHL DDP), $1.06 (FedEx DDP) and $3.74 (FedEx Express) above the cart's
estimate, which has no address (DHL's read again on 2026-12-11, the others on 2026-12-09). Whether that difference
is the surcharge alone was not tested: the saved address was not switched to "Business" to compare.

**Coupon:** on saving the address the page offered "You've got a $15 coupon" (closed with its X); the summary says
"Apply coupons in the payment section", so the totals above are before it. The cart's estimate that day: coupons
-$15.00, estimated shipping date 2026-12-17.

Nothing was submitted: step "3. Submit Order" was not opened, "Continue" not clicked, no payment method entered. The
shipping method was put back on the page's own first choice, DHL Express.

**To save to the cart the page asks for a product description:** set to "Reserch\Education\DIY\Entertainment /
DIY Hobby Circuit Board - HS Code 902300" (the list's nearest entry; the others in that group: Development Board
847330, Programmable Controller 853890, Video/TV Game Player 950450, Others). It is the customs description of the
parcel and is the user's to confirm or change before ordering.

"Confirm Parts Placement" set to Yes: the page's note says the production file is sent for confirmation in the
order history and is confirmed by itself after 72 hours; the note names no fee.

**Not done, and left for the order:** the remark (the 22 holes to stay free of solder, the three tooling holes
unplated: `docs/build.md`, step 3; the cart item has no remark), the choice of shipping, payment. "Confirm Parts Placement"
(JLCPCB's engineers send their placement for approval before the run) was left at No.

**Not covered:** JLCPCB's engineers' review, which follows an order, and whether its line uses the board's tooling
holes.

**Left behind in the account:** the project "servo-driver-gerbers" under Projects > Quotes with the three files
and the options above (JLCPCB saves it by itself), and in the cart since about 13:10 one item,
"servo-driver-gerbers_Y2": five boards $13.10 and the assembly of two $66.48; since 2026-12-11 the user's
shipping address.

## The order (the user's own step, 2026-12-11 15:22)

The user submitted the cart for review. As the account's order page showed it a few minutes later:

- five boards $13.10 and the assembly of two $66.48, merchandise $79.58; shipping **DHL Express** (the IOSS method,
  not the DDP one) $23.56; customs duties and taxes $17.54 (the VAT); **order total $120.68**; no discount yet;
  0.38 kg;
- status "File Review" ("completed within 10 minutes to 4 hours during business hours"), then Reviewed, Paid, In
  Production, Shipped; both lines "Awaiting Payment", the assembly line already "Approved"; **not paid**;
- with this method JLCPCB's note leaves the customs duty, the Union handling fee and the carrier's fee to be paid
  at delivery (its own figures for the first two, from the DDP rows above: $6.51 and $4.34);
- **the order carries no remark**: the page lists every option of both lines and no remark among them, so the two
  sentences of `docs/build.md`, step 3 (22 holes to stay free of solder; the three 1.152 mm holes unplated tooling
  holes) did not go with it. JLCPCB's assembly page says unused through-holes are protected from solder by default,
  and the drill files mark the three holes unplated; the remark can still go to JLCPCB as a message on the order;
- "Confirm Production file" No; the customs description as set on 2026-12-09.

**About ten minutes later (15:28)** the order page showed "Reviewed" and "Awaiting Payment", both lines "Approved",
with a "Pay" button: JLCPCB's file review passed without a question. The order page offers "Change" for the
shipping address and none for the shipping method. The "Pay" button is on the Order History list, not on the
order's details page; the user opened it at about 15:35: the payment page lists the shipping methods again (so the
method can still be changed before paying), then "3. Payment Method". The details page keeps the first log line
("Reviewing ... 10-60 mins", 15:22:28) under the newer one ("approved", 15:23:01).

**The remark, sent at the user's word through the order page's chat (PCBA topic) at 15:29**, 17th in the queue,
no answer yet when this was written: "Hello, a production remark for my order [number] (PCB [number] with PCBA,
awaiting payment): 1) The through-holes of J1, J5 and J10-J15 (22 holes) are for parts I will fit later; please keep
them free of solder. 2) The three 1.152 mm holes are unplated (NPTH) tooling holes for your assembly line. Could you
add this to the order? Thank you."

What this finally brings: JLCPCB's engineers' review of the files, the step no check here could take (VERIFICATION.md,
section 6).
