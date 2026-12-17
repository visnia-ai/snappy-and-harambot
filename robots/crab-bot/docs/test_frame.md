# Bench test frame: parts and prices

One frame for two jobs: a BAM pendulum fit of one STS3032, and the hanging replay of the whole Mini. The concept
sketch and its pictures came from `analysis/test_frame.py` (removed on 2026-12-16 with the servo model it loaded; git history has it); it is not a checked design.

Prices checked 2026-10-15, EUR incl. 19 % German VAT, by a research pass over the shops' pages; spot-check before
ordering. Everything except the two printed parts is bought.

## Frame (DOLD Mechatronik, one shop so the slot-6 parts match)

| Item | Qty | Article | Unit | Line |
|---|---|---|---|---|
| [Profile 20x20L, B-type slot 6, cut to length](https://www.dold-mechatronik.de/Aluminiumprofil-20x20L-B-Typ-Nut-6-044kg-m-Zuschnitt-50-6000mm) | 2 × 300, 2 × 450, 1 × 400 mm (1.9 m, 5 cuts) | 66574-Z | 5.90 €/m + 0.50 €/cut | 13.71 |
| [Angle bracket 20, B-type slot 6, with M5 set](https://www.dold-mechatronik.de/Winkel-20-B-Typ-Nut-6-inkl-Befestigungssatz-M5) (2 × M5x8 + 2 slide-in threaded plates each) | 10 (6 used; 10 cost less than 8) | F093W203N06S05-BS | 1.24 | 12.40 |
| [T-nut slot 6, M6](https://www.dold-mechatronik.de/Nutenstein,-9,8x4,5mm,-Nut6,-Fuehrungssteg,-M6,-l10mm,-Stahl,-verzinkt) | 1 | F096506 | 0.94 | 0.94 |
| [Ring screw M6x20, zinc-plated](https://www.dold-mechatronik.de/A048-Ringschrauben,-Stahl,-verzinkt-M6X20) | 1 | DIN-A048-6x20 | 1.75 | 1.75 |
| [End cap 20, B-type slot 6](https://www.dold-mechatronik.de/Profilabdeckkappe-20-B-Typ-Nut-6) | 6 | 66000-1 | 0.64 | 3.84 |
| [Bessey LM 15/8 clamp, 150 mm opening, 80 mm throat](https://www.dold-mechatronik.de/Druckguss-Schraubzwinge-LM-150-80) | 2 | BES-LM15/8 | 16.79 | 33.58 |
| Shipping (parcel, pieces up to 1 m) | | | | 6.90 |
| **Dold total** | | | | **73.12** |

The frame alone (no clamps) is 32.64 € + 6.90 € shipping. Clamps from Dold take about 3 weeks. A DIY store's
screw clamps of the same size are faster and probably cheaper.

## Pendulum and hanging

| Item | Qty | Shop | Unit | Line |
|---|---|---|---|---|
| [Lashing straps with cam buckle, 25 mm × 4 m, 2-pack](https://www.hornbach.de/p/2x-profi-spanngurt-gurt-zurrgurt-klemmschloss-auto-1-tlg-4m-250-kg-schwarz/12663271/) (cut to ~1 m, heat-seal the ends) | 1 pack | Hornbach 12663271 | 9.49 (read as the pair; not certain) | 9.49 |
| Test weight 200 g, class M2 (G&G) | 1 | Amazon.de, [via a comparison site](https://www.beste-testsieger.de/produkte/gg-pruefgewichte/) | 6.99 (**not verified**) | 6.99 |
| M6 hex nut and washer, to clamp the ring screw's T-nut | 1 | any | — | — |
| Servo bracket and pendulum arm | 2 | printed in PLA, ~40 g | — | — |

A verified alternative weight is the [RS PRO 200 g M1 stainless steel weight](https://de.rs-online.com/web/p/kalibriergewichte/0180102)
at 51.06 €. Any steel part weighed on a kitchen scale also works: BAM only needs the mass and its radius to be known.

## Bench supply (Reichelt)

| Option | Unit | Shipping |
|---|---|---|
| [KA3005D, 0–30 V, 0–5 A, programmable](https://www.reichelt.de/de/de/shop/produkt/labornetzgeraet_0_-_30_v_0_-_5_a_stabilisiert-135688) | 89.00 | from 6.95 |
| [MCP LBN-305, 0–30 V, 0–5 A](https://www.reichelt.de/de/de/shop/produkt/labornetzgeraet_0_-_30_v_0_-_5_a_risu-konform-324547) (budget) | 79.99 | from 6.95 |

5 A is ample for one servo on the pendulum (the STS3032 stalls at 1.2 A). For the hanging replay, 22 servos can draw
far more than 5 A. That is fine for first tests with the current limit on, but the final replay runs on the robot's
own battery and regulator.

## Totals

- Frame and clamps (Dold, with shipping): 73.12 €
- Plus straps, weight and the KA3005D with shipping: about **186 €**, plus Hornbach's and Amazon's shipping
  (not stated). About 177 € with the budget supply.
- Already in the Mini's BOM, not counted: the STS3032 and the Waveshare bus servo adapter.

## Notes

- The bracket sets use slide-in threaded plates: put them into the profile ends before the frame is closed. Dold's
  drop-in M5 hammer nuts were sold out (back about 2026-10-24).
- DIN 580 lifting eye bolts start at M8, which does not fit a slot-6 T-nut. The M6 ring screw states no standard
  and no rating. It is fine for the Mini's 0.95 kg, not for lifting anything that matters.
- The ring screw's 20 mm thread is longer than the slot is deep (about 6 mm, an estimate): put an M6 nut and washer
  under the eye and tighten it against the profile face, so it clamps the T-nut.
- Motedis is the alternative shop: profile 4.84 €/m incl. VAT. Brackets come in 10-packs (3.57 €) and M5 slot-6
  T-nuts in 100-packs (18.50 €); stock was short and its cutting and shipping costs were not found. MISUMI Europe
  sells to businesses only.
- The servo bracket is printed rather than an aluminium angle with a cutout, because a cutout would be machining.
  Its load is mostly in its own plane, where PLA is stiff. Check it once printed.
