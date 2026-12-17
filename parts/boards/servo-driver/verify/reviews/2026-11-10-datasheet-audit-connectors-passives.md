<!-- Independent review by a separate reviewer agent on 2026-11-10 (it saw the netlist and footprints, not the
designer's reasoning). Kept as received; what was done about each finding is in ../../VERIFICATION.md. -->

## Verdict

No blocking error found in the connectors, passives or footprints. Every footprint checked matches its maker's drawing, and the three pin-order questions (servo sockets, XH, Qwiic) come out consistent. There are five things to fix before ordering, mostly sourcing and one current-rating assumption.

Process disclosures:
- No repository file was touched.
- One Browser-pane attempt on an LCSC PDF link showed a save dialog on the user's screen. I did not complete it and did not retry.
- WebFetch kept its own cached copies of the PDFs in the session's tool-results folder; I read those and rendered crops to the review session's scratch folder (`audit/`, not kept).
- The 13 MB cjiang datasheet exceeded WebFetch's limit, so I streamed it through `pdftotext` in memory (nothing written to disk).

## 1. J10-J15, TE 292253-3 with `TE_292253-3_1x03_P2.00mm_Horizontal`

Sources:
- TE customer drawing C-292253 rev A (LCSC's copy for C532003): https://datasheet.lcsc.com/datasheet/pdf/1d9b3690f027f2b327b7b39feff05fca.pdf?productCode=C532003
- TE product spec 108-60016 rev E3 (20 Feb 2024): https://www.te.com/commerce/DocumentDelivery/DDEController?Action=srchrtrv&DocNm=108-60016&DocType=SS&DocLang=EN
- TE product page: https://www.te.com/en/product-292253-3.html
- TE CT series guide (distributor mirror): https://www.100y.com.tw/pdf_file/10-Tyco-MiniCT-2.0mm.pdf
- TE STEP: `robots/crab-hd1910-hang/vendor/te/292253-3/extracted/c-292253-3-b1-3d.stp`
- Feetech spec A/0, page 4: `robots/crab-hd1910-hang/vendor/feetech/hd1910/HD-1910-C001-datasheet-A0-20260907.pdf`

| Check | Maker's data | Board | Verdict |
|---|---|---|---|
| Pitch | 2.0 ±0.1 | 2.00 | OK |
| Hole | Ø0.85 +0.05/-0 drilled (Ø0.8 +0.1/-0 punched); spec says 0.85/0.9 drilled | 0.85 | OK |
| Pad | none recommended | 1.5 mm, 0.325 ring, 0.5 mm gap | OK |
| Post | Ø0.6 round, kinked legs with 0.8 mm envelope, tail 3.2 +0.2/-0.3 | n/a | OK |
| Outline, 3 positions | B = 7.8 wide; end margins 1.6 and 2.2; 8.8 deep; tails 1.7 from rear | fab rect x -2.2..5.6, y -1.7..7.1 | OK, exact |
| Circuit 1 | "CIRCUIT NO.1" is the post at the 2.2 mm margin | pad 1 at the 2.2 mm margin | OK |
| Handedness | Top view, mating face down: circuit 1 on the left | same; the STEP agrees (tails at x = -1.7, 0.3, 2.3 in a ±3.9 body) | OK |
| Mating face | n/a | points outward, 0.9 mm inside the board edge on both rows | OK |

**Servo pin order:** consistent.
- Feetech's table gives 1 Signal, 2 Vcc, 3 GND, cable type "AMP2.0-3P".
- Feetech's connector picture is not dimensioned. Scaled from its 2.0 mm pitch, the end margins measure about 2.3 mm at pin 1 and 1.65 mm at pin 3, the same asymmetry as TE's 2.2/1.6.
- So Feetech pin 1 = TE circuit 1 = board pad 1 = SERVO_DATA, pad 2 = VSW, pad 3 = GND.
- This rests on a small raster picture, so do a continuity check on a real servo and cable before first power. Vcc is the middle pin either way; an error would swap data and ground.

**Current rating:** the 4 A on TE's page and LCSC is the best case, not a per-contact figure for this cable.
- IDC receptacle (108-60016): 3 A at AWG 24, 2 A at AWG 26, 1 A at AWG 28.
- Crimp receptacle (series guide, row 108-60029): 4 / 3 / 2.5 / 1.5 / 1 A at AWG 22 / 24 / 26 / 28 / 30.
- Feetech does not state the cable's gauge. The HD-1910 draws 0.9 A rated and 2.0 A stall at 7.4 V.
- A chain of 3-4 servos therefore puts 2.7-3.6 A rated, 6-8 A stall, through the first contact pair. That is over rating for anything thinner than AWG 22-24.

TE's catalogue lists both 173977 (IDC) and 179228 (crimp, contacts 179227 for AWG 22-26 or 179609 for AWG 26-30) as mates for 292253. The drawing itself names 173977.

## 2. J2 (B2B-XH-A) and J3 (B8B-XH-A)

Source: JST XH datasheet (LCSC's copy): https://datasheet.lcsc.com/datasheet/pdf/51bbcb0476af7caf7f697437212da775.pdf?productCode=C157972

- **Pitch:** 2.5 mm. OK.
- **Holes:** JST gives Ø1.0 for 2 circuits and Ø0.9 +0.1/0 for 3 or more. KiCad has 1.0 (B2B) and 0.95 (B8B). OK.
- **Outline:** 5.75 deep, pin row 2.35 from the slitted wall, 2.45 end margin; B = 7.4 and 22.4. KiCad matches.
- **Pin 1:** JST marks circuit 1 only on the XHP plug. Following its ribs into the header's slits puts circuit 1 on the left with the slit wall at the top, which is KiCad's pad 1. OK, by derivation.
- **Rating:** 3 A per contact at AWG 22, 250 V. J3 carries 1.5 A per contact on 5 V and on ground. OK; use AWG 22-24 for those four wires.
- **B8B-XH-A LCSC number:** **C157972** (B8B-XH-A(LF)(SN)). LCSC stock 10,585, JLCPCB 10,593, extended, about $0.14 at 5 pieces.

## 3. J4 (BM04B-SRSS-TB) as Qwiic / STEMMA QT

Sources:
- JST SH datasheet: https://www.jst-mfg.com/product/pdf/eng/eSH.pdf
- SparkFun: https://www.sparkfun.com/qwiic and https://www.sparkfun.com/qwiic-jst-connector-smd-4-pin-vertical.html
- Adafruit: https://learn.adafruit.com/introducing-adafruit-stemma-qt/technical-specs

- **Pin order:** Adafruit numbers it 1 GND black, 2 V+ red, 3 SDA blue, 4 SCL yellow. SparkFun gives the same order and colours without numbers. The board's 1 GND, 2 +3V3, 3 SDA, 4 SCL matches.
- **Footprint pad 1:** JST's top-entry land pattern has "No. 1 circuit" at the left with signal pads below the mounting pads. KiCad's pad 1 is there. Pad sizes and positions match JST's figures. OK.
- **Side entry vs vertical:** SparkFun specifies the side-entry SM04B-SRSS-TB(LF)(SN) for Qwiic boards, with SHR-04V-S on the cable. It also sells the BM04B as its vertical Qwiic connector, and JST lists both headers for the same housing. A standard cable fits.
- **Rating:** 1.0 A at AWG 28, 50 V. LCSC's attached sheet for C160390 is JST's SR/SZ (IDC) sheet, which says 0.7 A for the same header.

## 4. C3-C5, Panasonic 16SVPF270M in `CP_Elec_8x6.9`

Sources:
- Panasonic SVPF datasheet (LCSC's copy): https://datasheet.lcsc.com/datasheet/pdf/7b694a0c647f65c25ece598a255e6a74.pdf?productCode=C136278
- OS-CON SVP catalogue page with the land table (mirror): https://static.chipdip.ru/lib/853/DOC011853902.pdf

- **Case:** size code E7, Ø8.0 x 6.9 high, base 8.3 x 8.3, 9.0 over terminals.
- **Land pattern:** Panasonic recommends 2.8 gap, 11.1 overall, 1.9 wide for E7. KiCad's pads are exactly that. OK.
- **Polarity:** Panasonic's base has its chamfered corners at +, and the band on the can marks minus. KiCad pad 1 is the chamfered side and carries VSW; pad 2 is GND. OK.
- **Ratings:** 270 µF ±20 %, 16 V, ESR 22 mΩ max, ripple 3.3 A rms at 100 kHz and 105 °C, 5000 h at 105 °C, leakage up to 864 µA each.
- **Voltage margin:** 8.4 V is 53 % of rating. D1 clamps at 15.4 V max, under the 16 V rating and the 18 V surge rating. OK.

## 5. L1, cjiang FXL0650-6R8-M in `L_Changjiang_FXL0650`

Source: cjiang FXL series spec rev 7.0 (2026-09-10): https://datasheet.lcsc.com/datasheet/pdf/40dfb6cb4606b2ccaa4e89438a42f563.pdf?productCode=C475530

- **Land pattern:** datasheet 3.7 gap, 8.4 overall, 3.5 wide. KiCad matches exactly. OK.
- **Body:** 7.0 ±0.3 x 6.6 ±0.2 x 5.0 max. KiCad's fab outline is drawn 6.45 wide (an older revision), but the courtyard still covers the 7.3 mm maximum. Cosmetic only.
- **Electrical:** 6.8 µH ±20 %, DCR 41 mΩ max.
- **Isat and Irms:** the datasheet has two columns each. Isat is 5.04 A ("MAX", 30 % drop) and 6.3 A typical. Irms is 4.0 A for a 20 °C rise and 5.8 A for a 40 °C rise. LCSC advertises the larger pair.
- **In this circuit:** at 3 A out, 400 kHz and 8.4 V in, ripple is about 0.74 A peak to peak, so the peak is about 3.4 A. OK.

## 6. Resistor and capacitor codes

All confirmed from LCSC and JLCPCB data.

| Code | Part | Confirmed as | JLCPCB |
|---|---|---|---|
| C14663 | Yageo CC0603KRX7R9BB104 | 100 nF ±10 % 50 V X7R 0603 | basic |
| C28323 | Samsung CL21B105KBFNNNE | 1 µF ±10 % 50 V X7R 0805 | basic |
| C13585 | Samsung CL31A106KBHNNNE | 10 µF ±10 % 50 V **X5R** 1206 | basic |
| C52306 | Samsung CL32A226KAJNNNE | 22 µF ±10 % 25 V **X5R** 1210 | extended |
| C21189, C23140, C21190, C25804, C4184, C25819, C23254, C25803, C22961 | Uniroyal 0603WAF | 0R, 33R, 1k, 10k, 20k, 47k, 82k, 100k, 220k; 0603, ±1 %, 100 mW, 75 V | all basic |

- C21189 (0R) is not used anywhere in `audit_input.md`.
- Every part sits well inside its voltage rating on its net.
- The two X5R parts are limited to 85 °C.

**DC bias:** I could not get maker curves. Samsung's online library says graphs are not supported for these parts. The figures below are my estimates from comparable parts, not verified:
- 22 µF 25 V 1210 at 5.1 V: roughly 10-20 % down, so about 55 µF total for C17-C19 before tolerance. Check that against TI's minimum output capacitance for the LMR33630.
- 10 µF 50 V 1206 at 8.4 V: roughly 35-50 % down, about 5-6.5 µF each.
- 1 µF 50 V 0805 X7R: roughly 5-15 % down at 3.3-5 V, 15-25 % at 7 V.

## 7. Stock today (2026-11-10)

| Code | Part | LCSC | JLCPCB | Type |
|---|---|---|---|---|
| C532003 | TE 292253-3 | **0** | **0** | extended |
| C52306 | 22 µF 1210 | **456** | 57,840 | extended |
| C173542 | SMBJ9.0A | 910 | 912 | extended |
| C136278 | 16SVPF270M | 975 | 975 | extended |
| C125867 | AO4447A | 4,411 | 4,411 | extended |
| C475530 | FXL0650-6R8-M | 6,280 | 6,282 | extended |
| C157972 | B8B-XH-A (new) | 10,585 | 10,593 | extended |
| C160390 | BM04B-SRSS-TB | 12,195 | 23,022 | extended |
| C841384 | LMR33630ADDAR | 27,235 | 27,235 | extended |
| C13585 | 10 µF 1206 | 53,310 | 3.6 M | basic |
| C7834 | SN74LVC1G126DBVR | 83,190 | 83,193 | extended |
| C14663 | 100 nF 0603 | 118,500 | 36.7 M | basic |
| C21190 | 1k | 143,400 | 25.4 M | basic |
| C5446 | XC6206P332MR-G | 155,405 | 487,159 | basic |
| C23654 | SN74LVC1G125DBVR | 168,255 | 168,258 | extended |
| C364311 | MMBT3906 | 174,250 | 174,250 | extended |
| C12624 | KT-0603G | 315,150 | 315,198 | extended |
| C28323 | 1 µF 0805 | 322,730 | 3.9 M | basic |
| C25819 | 47k | 447,100 | 3.0 M | basic |
| C64886 | B5819WS | 527,500 | 527,538 | extended |
| C158012 | B2B-XH-A | 574,240 | 585,515 | extended |
| C22961 | 220k | 659,600 | 1.0 M | basic |
| C23254 | 82k | 697,700 | 955 k | basic |
| C502527 | SD05 | 854,400 | 854,407 | extended |
| C23140 | 33R | 1.31 M | 3.5 M | basic |
| C4184 | 20k | 1.71 M | 5.3 M | basic |
| C8545 | 2N7002 | 5.3 M | 5.9 M | basic |
| C25804 | 10k | 5.6 M | 45.6 M | basic |
| C25803 | 100k | 6.6 M | 15.6 M | basic |

- **Out of stock:** C532003. Its LCSC alternate, CJT A2007WR-3P (C225350), is at 0 (3 at JLCPCB).
- **Under 500:** C52306 at LCSC only.
- TE lists 292253-3 as Active, and search snippets showed DigiKey (A98575-ND), Farnell and Future with stock. I did not check those live.

## Ranked list

**Blocking errors:** none found.

**Should fix**
1. **C532003 cannot be bought at LCSC or JLCPCB.** Source TE 292253-3 from a distributor and keep it out of the assembly BOM.
2. **Servo chain current exceeds the connector rating with thin wire.** Find the Feetech cable's gauge, then limit servos per port or accept stall peaks as short-duty overload.
3. **J3 has no LCSC number.** Use C157972.
4. **C52306 is at 456 pieces at LCSC.** Fine if JLCPCB's own 57,840 is what the order draws on; confirm at order time.
5. **C173542 (910) and C136278 (975, three per board) are thin.** Order soon or name alternates.

**Notes**
- The 0.85 mm servo-socket drill is TE's nominal. From memory, JLCPCB's plated-hole tolerance is about +0.13/-0.08, which could give 0.77 mm and a stiff fit for the 0.8 mm kinked legs; 0.90 mm is the safer choice for hand soldering.
- The 0.95 mm XH hole has the same tolerance exposure against the 0.64 mm square post. It is KiCad's stock value and inside JST's range.
- Design L1 to 5.04 A saturation and 4.0 A heating current, not LCSC's 6.3 and 5.8 A.
- The Feetech datasheet in the repository is a third-party mirror of Feetech's PDF, per its provenance file.
- Thirteen distinct extended parts will be placed by JLCPCB, each with its own setup fee.

**Could not verify from a primary source**
- DC-bias curves for the three Samsung capacitors.
- The Feetech cable's wire gauge, and whether its plug is TE's 173977 or 179228 family.
- Feetech's pin 1 position beyond the undimensioned picture.
- TE's crimp spec 108-60029 itself; the per-gauge figures come from TE's series guide on a distributor mirror.
- The OS-CON land table for the SVPF series specifically; it comes from the 2012 SVP catalogue page for the same E7 case.
- JLCPCB's hole tolerance (from memory).
- Live distributor stock for 292253-3.
- A cross-check against the XGO-Duck board, which also uses 292253-3; its files are Altium binaries I could not read without downloading.
