<!-- A third pass on prices by a separate agent on 2026-11-16, after the user allowed the Gerbers, the parts list and
the placement file to be uploaded to AISLER, Eurocircuits and Beta Layout. No sign-in anywhere. Kept as received,
shortened; the last section is the designer's follow-up of one remark. -->

## European quotes with the files uploaded (2026-11-16, net of VAT)

| Maker | Bare, smallest batch | 2 assembled | 5 assembled | Shipping to Luxembourg | Lead time | Live or estimate |
|---|---|---|---|---|---|---|
| AISLER (Dutch company, German production) | 3 pcs ENIG EUR 24.73 | not obtainable | not obtainable | free untracked post, 4-14 days; UPS priced at checkout | boards 10 working days (Blitz 4, EUR 50.61); assembly 18 | live, boards only |
| Eurocircuits (Belgium; plants in Hungary and Germany) | 1 pc EUR 85.72 | EUR 447.06 with 2 boards; EUR 462.26 with 5 | EUR 502.50 | shown after login | 6 working days (bare 3) | live; 7 of 26 part types unpriced, roughly EUR 15-35 more (estimate) |
| Beta Layout (Irish sales company, German plant) | 1 pc EUR 146.09, lead-free HASL | EUR 482.00 with 2 boards; EUR 509.87 with 5; parts extra | EUR 572.69; parts extra | post EUR 14.80, 3-5 days; courier EUR 23.67 | 6 working days, plus 12 after parts arrive | live; parts not quoted |

Fee lines, 2 / 5 assembled. Eurocircuits: boards 118.20 / 133.40, assembly 291.86 / 313.35, components 37.00 / 55.75.
Beta Layout: boards 153.89 / 181.76, assembly 328.11 / 390.94. VAT shown before login: 19 %, 21 %, 23 %; none
confirmed Luxembourg's 17 % (Beta Layout's basket kept 23 % with Luxembourg selected).

**Parsers.** AISLER: 52.8 x 52 mm, 4 layers, smallest drill 0.3 mm, 137 top pads, no remarks; it refuses HASL for this
design (ENIG only). Eurocircuits: 4 layers, 52.80 x 52.00 mm; one conflict shown: "Inner layer annular ring (IAR)
(0.000 mm) does not match any of the available options" (see below); its full design check runs only after the basket
step. Beta Layout: 4 layers, 52.9 x 52.1 mm, no remarks; its check follows the order.

**Parts.** AISLER (catalogue search only: its assembly quote reads parts from a KiCad board or ODB++ file and rejected
the CSV parts list): 23 of 26 found; missing the cjiang inductor (it offers KEMET MPXV1D0650L6R8), the WILLSEMI diode
(Diotec ESD5Z5V0) and the KENTO LED (Wuerth 150060GS75000); the MDD and TWGMC parts come as Littelfuse and Diotec.
Eurocircuits (parts list and placement uploaded): 18 of 26 matched; missing the cjiang inductor and the WILLSEMI
diode (Wuerth 74437346068 and Diotec ESD5Z5V0 assigned as price stand-ins, unchecked against the design) and six
passives given its generic parts. Beta Layout: no online check; it orders by distributor order numbers we supply.

**Where each stopped.** AISLER: https://aisler.net/p/PRNKSHBQ/checkout, "Amazing Assembly": "project currently
contains no components" (it wants the KiCad board file, which was not among the files approved); ordering needs an
account. Eurocircuits: the configurator's Summary tab asks for a project name and acceptance of its Terms of Sales,
then sign-in (https://be.eurocircuits.com/shop/eclogin.aspx); remaining: its full design check, shipping, VAT, seven
part prices. Beta Layout: "Proceed to checkout" (https://eu.beta-layout.com/shopping-basket/).

**Other assemblers with public calculators (assembly labour only).** Svensk Elektronikproduktion, Sweden: EUR 311 for
2, EUR 385 for 5; 5 boards EUR 158; shipping EUR 23
(https://www.svenskelektronikproduktion.se/en/webshop/prototype-assembly.php). Quick-teck, UK (import charges apply):
GBP 257.78 for 2, GBP 286.68 for 5 (https://www.quick-teck.co.uk/onlinequote/assembly_quoteB.php). No public price:
PCB Train (UK), LeitOn (Germany), Proto-Electronics (France).

**Left behind.** AISLER: anonymous project PRNKSHBQ holding the Gerbers, and an empty project UGMVQALY. Eurocircuits:
anonymous project ASMP4M5438257 holding the Gerbers, the parts list (also the JLCPCB-format one) and the placement
file. Beta Layout: the Gerbers in an anonymous session; one board was put in its basket to read shipping, then removed.
No accounts, orders or chat messages.

## Eurocircuits' "inner layer annular ring 0.000 mm" (the designer, 2026-11-16)

Measured on the Gerbers (the rasters of `verify/gerber_netlist.py`, 0.02 mm a pixel): each of the 151 plated holes has
copper all the way round it on all four layers; none stands bare on an inner layer. The smallest ring measured is
0.10-0.12 mm at this resolution; the board is drawn with 0.15 mm (0.6 mm vias on 0.3 mm holes), which JLCPCB's analysis
read as 0.149 mm. So the 0.000 is a field their configurator had not filled before its full check, which runs after
sign-in, not a hole without a pad. Their own check is still to be read when someone signs in.
