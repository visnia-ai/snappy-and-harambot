# Crab Bot Mini: spec

- **Purpose**: an open, buildable crab robot at about 60% of the full build's size: walks in every direction,
  turns, uses its two claws as front feet and to grip, looks at people.
- **Joints**: 22: four 3-joint legs, two 5-joint claw arms.
- **Actuators**: 22 x Feetech STS3032-C036 (6 V, 0.147 N m rated, 0.441 N m stall, 11.6 rad/s no load, 20.6 g, double
  output). Standing must keep every servo under its rated torque; walking loads are vetted in the gym.
- **Size and mass**: about 235 x 236 x 140 mm standing; under 1 kg.
- **Body**: rounded shell; the face leans back 20 degrees so that it looks slightly up at a person.
- **Sensing and interaction**: 6-axis IMU; camera (Raspberry Pi Camera Module 3 Wide) in the face; two round LCD eyes;
  two I2S MEMS microphones in the face; a 20 mm speaker behind a grille in the dome.
- **Compute and power**: Raspberry Pi Zero 2 W; Waveshare bus servo adapter; 2S 18650 pack; 6 V servo regulator.
- **Printed parts**: PLA Basic (robot-lab AGENTS.md). Everything else bought in EU shops.
- **Behaviours to train**: stand and take shoves; walk forward, backward and sideways, and turn, at up to 2 standing
  heights per second (gym tasks walk-v3, stand).
- **Open questions**: foot material (PLA grips poorly; a bought rubber pad?); claw pose (upright as designed, or laid
  down: robot gym manifest crab-mini-clawsdown); middle hip-yaw servo overloaded at top walking speed.
