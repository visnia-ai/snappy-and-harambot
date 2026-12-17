# Servo sourcing to Luxembourg: XL330-M288-T and STS3032-C036

Checked 2026-10-15 for delivery to Luxembourg, target 30 servos (preferably 42). Prices to an LU consumer: an EU
shop charges 17 % LU VAT (net × 1.17). Non-EU orders over €150 pay 17 % import VAT on goods + shipping + duty, 2.7 %
EU duty (TARIC 8501 10 99, DC motors ≤ 37.5 W; 0 % for Korean origin under the EU–Korea FTA with an origin statement),
and a carrier clearance fee (DHL: 2 %, minimum about €16.50). Since 1 July 2026, parcels up to €150 pay a flat €3 per
tariff line instead. Shipping to LU was not visible without a cart anywhere: ask for it.
"Verified" means read from the shop's page in this session. Other figures come from research passes that could
not get past bot checks (RobotShop, AliExpress, Alibaba).

## XL330-M288-T (ROBOTIS 902-0163-000; not the M077-T)

| Shop | Seller country | Price shown | €/unit to LU | 42 units | Stock now | Delivery |
|---|---|---|---|---|---|---|
| [robotis.cz / robotis.ch](https://www.robotis.cz/53-xl330-m288-t) (INMENET13 s.r.o., Prague: an EU seller despite ".ch") | CZ | 513.85 CZK / €21.03 net, verified | **€24.61** (€25.45 if CZ VAT is charged) | ≈ €1,034 + PPL shipping | "Na skladě" (in stock), quantity not shown, verified | 1–4 working days in stock; PPL or Packeta across the EU |
| [ROBOTIS global e-shop](https://en.robotis.com/shop_en/item.php?it_id=902-0163-000) | KR | $23.90, verified; no delay flag shown | ≈ €27 landed (estimate: DHL ≈ €50–70, 0 % duty with origin statement, 17 % VAT, DHL fee) | ≈ €1,120 (estimate) | no stock count | ships in about 3 working days if in stock, up to 2 weeks; DHL Express |
| [Generation Robots](https://www.generationrobots.com/en/403817-dynamixel-xl330-m288-t-servo-motor.html) | FR | €33.50 net | €39.20 | ≈ €1,646 + shipping | none shown | "within 8 weeks" |
| [mybotshop.de](https://www.mybotshop.de/DYNAMIXEL-XL330-M288-T_1) | DE | €41.95 incl. 19 % | €41.24 | ≈ €1,732 + shipping | 0; "42 expected on 30.10.2026", verified | then 11–13 working days |
| [Conrad.de](https://www.conrad.de/de/p/robotis-servomotor-mbs-ant-74-3089941.html) | DE | €44.25 net at 25+ | ≈ €52 | — | 5 | next day |

Not useful: Seeed's Reachy Mini servos (limit 2 per account), RoboSavvy (UK, ≈ €33 landed), Amazon/eBay/AliExpress
(2.5–4×). Not stocked: RobotShop (XC330 only), Antratek, Reichelt, TME, Farnell, DigiKey; Mouser lists it obsolete.

## STS3032: only the C036 fits the Mini

Feetech writes the code as ST-3032-Cxxx; it publishes no key, and codes are per family. What matters here:

| Code | Body and output | Connector | Fits the Mini? |
|---|---|---|---|
| **C036** | dual shaft with a rear disc (8 × M2), no mounting ears, M2 tapped faces, aluminium case | 1.25 mm 3-pin | yes: the design |
| **C001**, also sold as plain "STS3032" | single shaft, ears 32 mm wide with 4 × Ø2.5 holes, no rear disc | 5264-3P (2.5 mm) | **no**: different mounting and connector |
| ST-3036-C002 | dual shaft but a plain rear stub, same 23 × 19 mm footprint, Ø1.5 self-tapping holes, plastic case | 5264-3P, pin 1 = signal | no: different screws, rear and connector |

"STS3032" without a suffix, "ST-3032-C001", Amazon.de's Stemedu listing (its details say ST-3032-C001 despite "dual
shaft" in the text) and Feetech's own AliExpress store (SKU "STS3032-4.5kg", eared photo) are all the C001.

| Shop | Variant evidence | Price shown | €/unit to LU | 42 units | Stock now | Delivery |
|---|---|---|---|---|---|---|
| [Eckstein](https://eckstein-shop.de/Feetech-STS3032-C036-6V-45kgcm-magnetically-encoded-360-degree-dual-axis-serial-bus-servo) | "STS3032-C036", dual-axis, datasheet FT01014 | €32.98 net, verified | **€38.59** | ≈ €1,621 + shipping | "6 expected on 18.10.2026", verified; LU is a delivery country | approx. 4–6 days |
| [RobotShop EU](https://eu.robotshop.com/products/feetech-6v-45-kg-360-magnetic-encoders-double-shaft-serial) | "Manufacturer #: STS3032-C036", double shaft | €38.82 incl. tax | ≈ €38.82 | ≈ €1,630 | restock 14.12.2026, quantity unknown | 1–6 days after restock |
| Feetech on Alibaba | one listing titled "STS3032-C036 Double Shaft" (search snippet only) | $23.92 (3–99 pcs) | ≈ €27–33 (estimate) | ≈ €1,150–1,400 | unknown | unknown |
| AliExpress "The DJ Store" | SKU "STS3032-C036", earless photo, rear disc not shown | €38.52 | ≈ €51 (shipping €265 at 24) | — | claims 498; new store, 0 sales | 24.10–1.11 |
| AIFITLAB (US) | "ST-3032-C036 (Dual-Axis)" | $40 | ≈ €42 + shipping | — | backordered | — |

Also not stocked: OpenELAB, Waveshare, Seeed, Botland, Kamami, TinyTronics, Berrybase, Reichelt, DFRobot.

## Where 30–42 can come from

- **XL330-M288-T:** robotis.cz is the only EU shop showing stock now, at ≈ €24.6 each; ask them to confirm 42 and the
  PPL cost to LU. ROBOTIS Korea direct is the fallback at ≈ €27 landed (ask for the origin statement on the invoice).
  mybotshop's 42 on 30.10 may already be promised to backorders.
- **STS3032-C036:** no shop has 30 today. Ask Eckstein for a 42-piece quote and lead time (they order from Feetech),
  and ask Feetech directly (Alibaba, or its AliExpress store 910341271) for "ST-3032-C036" by name, with photos of
  the rear disc and the 1.25 mm connector. Otherwise combine Eckstein's restocks with RobotShop EU's in December.
- The XL330 crab also needs up to 22 bearings of 16 × 22 × 4 mm; the STS3032 Mini needs none (below).

## Bearings for the XL330 crab: 16 × 22 × 4 mm

**Microduck uses the same size.** Pollen's simulation model (`pollen-robotics/microduck_rl`, generated from their
Onshape CAD) has 11 bearings named "Seeed bearing", configuration "22x16x4" (measured: 22 mm OD, 16 mm bore, 4 mm),
each on an XL330's axis at the hips, upper legs and neck. It also has 3 of 10 × 15 × 3 mm at the ankles and jaw. 4 of its
15 servos have no bearing. The files name no maker or part number.

**The size is not an ISO 617/618 size** (bore code 02 is 15 mm, 03 is 17 mm). It is sold as MR1622ZZ, (S)MR2216,
(S)ET2216 or "16224"; NMB makes it as DDA-2216 (stainless, open, quote only). Almost all listings are ZZ-shielded.
Load is no concern: even small bearings of this size are rated hundreds of newtons.

| Source | Part | Price shown | €/pc to LU | 30 pcs | Stock / delivery |
|---|---|---|---|---|---|
| AliExpress, NBZH store ([632532918](https://www.aliexpress.com/item/632532918.html)) | SET2216ZZ, stainless, ABEC-1 | €7.54 per lot "10 units" (research pass; **lot size not verified**: the same brand sells 2 stainless for €7.99) | ≈ €0.85 | ≈ €26 | 1,979 lots; 23–30 Oct |
| AliExpress, NBZH store ([701217105](https://www.aliexpress.com/item/701217105.html)) | ET2216ZZ, chrome steel | €4.84 per 2 | ≈ €2.64 | ≈ €66 (26 pcs) | 2,992 lots; 23–30 Oct |
| eBay.de, dghk_biubiu (CN) | 16 × 22 × 4 ZZ / 2RS | €4.39 / €5.14 each + €5.49 shipping | ≈ €4.7 / €5.5 | — | only 5 listed |
| minibearings.com.au (the repo's old source) | SMR2216-ZZ, 440C | AUD 256.95 per 10 | ≈ €15+ | — | — |

No EU shop was found stocking 16 × 22 × 4 in quantity; kugellager-express.de and kugellager-shop.net block automated
reads and are worth asking. AliExpress orders up to €150 pay 17 % LU VAT at checkout and a flat €3 duty.

**If the joint can change:** a 17 mm bearing could sit wholly on the printed boss, clear of the 16 mm horn. From
top-industrieteile (DE, eBay, EU stock, DHL to LU €13.90, 4–7 days): 6803 ZZ/2RS (17 × 26 × 5) ≈ €2.30 landed at 25,
6802 (15 × 24 × 5) ≈ €2.19, 6703ZZ (17 × 23 × 4, same width) ≈ €4.04.
