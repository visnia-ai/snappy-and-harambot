<!-- A study by a separate agent on 2026-12-04, read from JLCPCB's own parts data and help pages (no sign-in), of
which of the board's parts JLCPCB could fit and which could be swapped for parts it loads without a fee. Kept as
received, shortened; the last section is the designer's reading of it. -->

## JLCPCB's library and this board (2026-12-04)

Classes were read from JLCPCB's own parts-search data (`componentLibraryType` "base"/"expand",
`preferredComponentFlag`, `stockCount`); page labels agreed wherever checked. The fee-free set that day: 351 Basic
and 1,235 "Promotional Extended" parts (called "preferred" elsewhere; their page says they "will not be charged
Feeders Loading fee for Economic PCB assembly").

### A. The twelve part types that are not Basic

| # | Part | Class | Stock | Best fee-free candidate in the same footprint |
|---|---|---|---|---|
| 1 | C52306, 22 µF 25 V 1210 | Extended | 65,064 | None in 1210. In 1206: C12891 CL31A226KAHNNNE, 22 µF 25 V X5R, Basic |
| 2 | C136278, 270 µF 16 V polymer | Extended | 838 | None (no polymer or aluminium capacitor in the set) |
| 3 | C173542, SMBJ9.0A | Extended | 683 | None (SMB unidirectional goes 7.0 V then 12 V) |
| 4 | C239590, ESD5Z5V | Extended | 1,515 | C20617921 hongjiacheng H5VUD5U, Promotional Extended: SOD-523, unidirectional, 5 V, 0.8 pF, but 5 A / 75 W surge against 8 A / 120 W |
| 5 | C64886, B5819WS | Promotional Extended | 428,680 | Already fee-free |
| 6 | C12624, green LED 0603 | Extended | 72,988 | No green 0603. Same footprint: C2286 KT-0603R, red, Basic |
| 7 | C475530, 6.8 µH inductor | Extended | 13,338 | None (no power inductor in the set) |
| 8 | C125867, AO4447A | Extended | 3,053 | None (no SO-8 MOSFET) |
| 9 | C727128, MMBT3906 | Extended | 301,164 | C7420354 hongjiacheng MMBT3906, Promotional Extended, 470,201, the same listed ratings |
| 10 | C7834, SN74LVC1G126 | Extended | 28,707 | None |
| 11 | C23654, SN74LVC1G125 | Extended | 12,903 | None |
| 12 | C841384, LMR33630A | Extended | 19,652 | not looked for |

### B. Through-hole parts
JLCPCB fits through-hole parts in both its Economic and Standard tiers (Economic: one side only). C157972 (JST
B8B-XH-A, stock 42,214), C158012 (B2B-XH-A, 361,705), C428721 (Amass XT30UPB-M, 96,929) and C431092 (XT30PW-M,
123,944) are Extended; each page shows "Assembly Type: Wave Soldering" and "PCBA Type: Economic and Standard". Fees
(https://jlcpcb.com/help/article/pcb-assembly-price, updated 2026-10-22): hand-soldering labour $3.58 an order,
$0.0164 a joint. Not established: whether the $3.07 loading fee also applies to a through-hole part.

### C. The servo socket
TE 292253-3 is in the library as C532003 (Extended, wave soldering, Economic and Standard) with a stock of 1. Its
page offers pre-order: minimum 154, about $0.059 each (about $9); LCSC shows 9-14 business days from other
suppliers. No other maker's header is stated to be compatible (CJT A2007WR-3P, C225350, is only listed as "similar",
stock 0).

### D. A smaller fuse of the same rating (all Extended)
1206: BHFUSE BSMD1206L-300-16V (C53199079: holds 3 A, trips 6 A, 16 V; 12,926) and LUTE 1206L300SL16ARG (C28326707;
8,425). 1210: LUTE 1210L300/16WR (C22379948; 4,142) and 1210L300/24WR (C22379947; 12,303).

### E. Parts JLCPCB does not stock
Global sourcing (https://jlcpcb.com/help/article/how-to-use-jlcpcb-global-sourcing-parts-service) and pre-order
(https://jlcpcb.com/help/article/what-is-jlcpcb-parts-pre-order-service): review 1-3 business days, then "normally
9-20 business days"; connectors bought through global sourcing carry a $20 inspection fee per part type. For a part
already in the library, pre-order is the simpler route.

## What follows for the board (the designer)

Board r2 has the buyer solder 16 parts a board. Only the pack's two leads have to be: the rest was three different
things, one of them a mistake.
- **The two JST XH headers** were marked for hand soldering on the assumption that JLCPCB fits only surface-mount
  parts. It fits through-hole parts too. No design change is needed, only the fab files.
- **The six fuses** are by hand because they are underneath and the Economic tier fits one side. A 1206 fuse of the
  same rating exists; six of those may fit on the top side, which is a layout revision with its checks.
- **The six sockets** are by hand because JLCPCB holds one piece; a pre-order of 154 for about $9 puts them in its
  stock, two to three weeks before an order.
- **Fee-free swaps that keep the footprint:** the MMBT3906 (the same type) and the lamp if red will do; the ESD
  diode with a lower surge rating. The 22 µF capacitor only in a smaller case, which would lose capacitance under
  bias. Nothing for the polymer capacitors, the TVS, the inductor, the three MOSFETs, the two buffers or the
  regulator.
