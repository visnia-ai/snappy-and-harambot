# Servo driver board r3: bill of materials

From `fab/servo-driver-bom-all.csv`; prices are LCSC's for small quantities (USD, before the fab's assembly fees) and stock is LCSC's own, both read on 2026-11-10, except the five lines r3 changed (D4, F1-F6, J2, J3, Q4-Q6), read on 2026-12-07; JLCPCB's assembly line draws on its own stock, which for its basic parts (the resistors and small capacitors) runs to millions.

| Designators | Qty | Value | Part | LCSC | Each | Stock | Fitted by |
|---|---|---|---|---|---|---|---|
| C1 | 1 | 22n | - | [C21122](https://www.lcsc.com/product-detail/C21122.html) | $0.006 | 272350 | fab |
| C10 C11 C15 | 3 | 1u 50V | - | [C28323](https://www.lcsc.com/product-detail/C28323.html) | $0.028 | 322520 | fab |
| C17 C18 C19 C22 | 4 | 22u 25V | - | [C52306](https://www.lcsc.com/product-detail/C52306.html) | $0.236 | 456 | fab |
| C2 C14 | 2 | 220n | - | [C21120](https://www.lcsc.com/product-detail/C21120.html) | $0.009 | 203100 | fab |
| C3 C4 C5 | 3 | 270u 16V | Panasonic 16SVPF270M | [C136278](https://www.lcsc.com/product-detail/C136278.html) | $1.203 | 975 | fab |
| C6 C12 C13 | 3 | 10u 50V | - | [C13585](https://www.lcsc.com/product-detail/C13585.html) | $0.129 | 53260 | fab |
| C7 C9 C16 | 3 | 100n | - | [C14663](https://www.lcsc.com/product-detail/C14663.html) | $0.007 | 0 | fab |
| D1 | 1 | SMBJ9.0A | MDD SMBJ9.0A | [C173542](https://www.lcsc.com/product-detail/C173542.html) | $0.049 | 910 | fab |
| D2 | 1 | ESD5Z5V | WILLSEMI ESD5Z5V-2/TR | [C239590](https://www.lcsc.com/product-detail/C239590.html) | $0.038 | 2540 | fab |
| D3 | 1 | B5819WS | B5819WS | [C64886](https://www.lcsc.com/product-detail/C64886.html) | $0.025 | 527500 | fab |
| D4 | 1 | green, 0805 | KENTO KT-0805G | [C2297](https://www.lcsc.com/product-detail/C2297.html) | $0.017 | 2824600 | fab |
| F1 F2 F3 F4 F5 F6 | 6 | 3 A 16 V resettable fuse, 1206 | BHFUSE BSMD1206L-300-16V | [C53199079](https://www.lcsc.com/product-detail/C53199079.html) | $0.145 | 12720 | fab |
| J1 | 1 | Pack (16 AWG pads) | wire pads: the pack's XT30 pigtail (16 AWG), + to pad 1 (square) | - | - |  | hand |
| J10 | 1 | Servo chain 1 | TE 292253-3 | - | - |  | hand |
| J11 | 1 | Servo chain 2 | TE 292253-3 | - | - |  | hand |
| J12 | 1 | Servo chain 3 | TE 292253-3 | - | - |  | hand |
| J13 | 1 | Servo chain 4 | TE 292253-3 | - | - |  | hand |
| J14 | 1 | Servo chain 5 | TE 292253-3 | - | - |  | hand |
| J15 | 1 | Servo chain 6 | TE 292253-3 | - | - |  | hand |
| J2 | 1 | Power switch (JST XH) | JST B2B-XH-A | [C158012](https://www.lcsc.com/product-detail/C158012.html) | $0.038 | 349640 | fab, by hand (through-hole) |
| J3 | 1 | Pi harness (JST XH) | JST B8B-XH-A | [C157972](https://www.lcsc.com/product-detail/C157972.html) | $0.131 | 40680 | fab, by hand (through-hole) |
| J5 | 1 | Aux out (switched pack, pads) | wire pads: optional switched-pack output (20-22 AWG) | - | - |  | hand |
| L1 | 1 | 6.8u | cjiang FXL0650-6R8-M | [C475530](https://www.lcsc.com/product-detail/C475530.html) | $0.260 | 6280 | fab |
| Q1 Q2 Q3 | 3 | AO4447A | AOS AO4447A | [C125867](https://www.lcsc.com/product-detail/C125867.html) | $0.586 | 4409 | fab |
| Q4 Q5 Q6 | 3 | MMBT3906 | hongjiacheng (LCSC's brand name: R+O) MMBT3906 | [C7420354](https://www.lcsc.com/product-detail/C7420354.html) | $0.012 | 440700 | fab |
| R1 | 1 | 220k | - | [C22961](https://www.lcsc.com/product-detail/C22961.html) | $0.002 | 659500 | fab |
| R11 | 1 | 82k | - | [C23254](https://www.lcsc.com/product-detail/C23254.html) | $0.003 | 697300 | fab |
| R16 | 1 | 1k | - | [C21190](https://www.lcsc.com/product-detail/C21190.html) | $0.002 | 138800 | fab |
| R2 R14 | 2 | 47k | - | [C25819](https://www.lcsc.com/product-detail/C25819.html) | $0.002 | 446500 | fab |
| R3 R4 R6 R7 R13 | 5 | 10k | - | [C25804](https://www.lcsc.com/product-detail/C25804.html) | $0.002 | 5610500 | fab |
| R5 R12 | 2 | 20k | - | [C4184](https://www.lcsc.com/product-detail/C4184.html) | $0.002 | 1705000 | fab |
| R8 | 1 | 10 | - | [C22859](https://www.lcsc.com/product-detail/C22859.html) | $0.002 | 809840 | fab |
| R9 | 1 | 4.7k | - | [C23162](https://www.lcsc.com/product-detail/C23162.html) | $0.003 | 2931100 | fab |
| U1 | 1 | SN74LVC1G126DBV | SN74LVC1G126DBVR | [C7834](https://www.lcsc.com/product-detail/C7834.html) | $0.069 | 83160 | fab |
| U2 | 1 | SN74LVC1G125DBV | SN74LVC1G125DBVR | [C23654](https://www.lcsc.com/product-detail/C23654.html) | $0.067 | 168015 | fab |
| U3 | 1 | LMR33630ADDAR | LMR33630ADDAR | [C841384](https://www.lcsc.com/product-detail/C841384.html) | $0.636 | 27229 | fab |
| U4 | 1 | XC6206P332MR | Torex XC6206P332MR-G | [C5446](https://www.lcsc.com/product-detail/C5446.html) | $0.149 | 155375 | fab |

Parts the fab fits: about $9.4 per board at LCSC's small-quantity prices (r2's 48 parts were $8.5 a board for two boards and $7.4 for five at JLCPCB's own prices on 2026-11-10; r3's six fuses and two headers add about $1.0). JLCPCB loads its "basic" parts for nothing and charges $3.07 an order for each other ("extended") kind. Of r3's 29 kinds, 15 are basic; ten are extended and pay the fee (the 22 µF capacitor, the polymer capacitor, the TVS, the ESD diode, the inductor, the MOSFET, the two buffers, the regulator and the fuse); two were fee-free in JLCPCB's parts data on 2026-12-04 ("Promotional Extended": the Schottky diode and the MMBT3906; the transistor's own page shows only "Extended", so its fee is confirmed only by a quote); and the two JST XH headers are extended through-hole parts, fitted by hand at the fab ($3.58 an order and $0.0164 a joint; whether the $3.07 fee applies to them too is not stated on JLCPCB's fee page). r2 had 26 kinds, eleven of them paying. Nothing with an LCSC number is left to solder by hand. The six TE 292253-3 sockets are not stocked at LCSC (JLCPCB holds one piece): [DigiKey A98575-ND](https://www.digikey.lu/en/products/detail/te-connectivity-amp-connectors/292253-3/1855245) or [Mouser 571-2922533](https://www.mouser.lu/ProductDetail/571-2922533), about EUR 0.30 each (17,598 and 24,223 in stock on 2026-11-10), or the six on Snappy's hub.

Not on the board, for the harness and the mount (see `build.md`): JST XHP-8 and XHP-2 housings with SXH-001T-P0.6 contacts (or ready-made XH leads), a small switch, one M2.5 x 5 + 6 mm male-female hex standoff with an M2.5 nut (the GeeekPi kit's, as the hub's two), 22-24 AWG wire.
