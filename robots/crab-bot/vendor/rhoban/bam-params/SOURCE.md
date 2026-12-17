# Rhoban BAM fitted actuator parameters

Copied unchanged from https://github.com/Rhoban/bam/tree/main/bam/params at commit
e9a619d56da5236206f4de6ceec2c1ee1b497b5c (2026-09-13), fetched 2026-10-15. Apache-2.0,
(c) 2025 Marc Duclusaud and Gregoire Passault. Models m1 (Coulomb-viscous) to m6 (Stribeck,
directional load-dependent and quadratic friction): Duclusaud et al., "Extended Friction Models
for the Physics Simulation of Servo Actuators", ICRA 2025 (arXiv 2410.08650).

The test conditions each fit assumes live in BAM's actuator classes, not in the JSON:

| folder | class | supply in the model | drive |
|---|---|---|---|
| mx64, mx106 | MXActuator | 15 V, max PWM 0.9625 | firmware P (kp 32) to PWM |
| xl320 | XL320Actuator | 7.5 V, max PWM 1.0 | firmware P (kp 32) to PWM |
| xl330 | XL330Actuator | 7.5 V, max PWM 1.0 (PWM limit 885) | firmware P (kp 400) to PWM |
| feetech_sts3215_7_4V | STS3215Actuator | 7.4 V, max PWM 0.97 | P to PWM on a rate-limited target |
| erob80_50, erob80_100 | ErobActuator | 48 V, current up to 12 A | custom PD to current |

erob80_100 has no fitted R: the model keeps its initial 2.0 ohm.
