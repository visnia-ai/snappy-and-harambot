# Snappy & Harambot

![Snappy the red crab and Harambot the waving yellow monkey, two robots you can create at home](docs/images/snappy-and-harambot.png)

<p align="center">
  <a href="https://discord.gg/69EqKTVeNf"><img src="https://img.shields.io/badge/Discord-Join%20the%20community-5865F2?style=for-the-badge&logo=discord&logoColor=white" height="40" alt="Join our Discord"></a>
</p>

Small, cute robots you can 3d print & build at home: Snappy, a crab that waves its claws and blinks at you, and Harambot, a
wide-eyed monkey that walks, dances and does somersaults.

<p align="center">
  <a href="https://x.com/pierrebarreau05/status/2133629398301503555"><img src="docs/images/harambot-video.jpg" width="360" alt="Video on X: Harambot, a 3D-printed robot monkey, steps out of a glowing portal under the words “Then I got a real body.”"></a>
  <br>
  <a href="https://x.com/pierrebarreau05/status/2133629398301503555">▶ Watch Harambot in action on X (43 s)</a>
</p>

## Contents

- [The robots](#the-robots)
- [Robot Studio](#robot-studio)
- [iOS apps](#ios-apps)
- [Getting started](#getting-started)
- [License](#license)

## The robots

| | Robot | What it is | Bill of materials |
|---|---|---|---|
| <img src="docs/images/robot-harambot.png" width="200" alt="Harambot v1.1 in MuJoCo"> | [**Harambot v1.1**](robots/harambot-v1.1) | Printed monkey, 1.3 kg, 19 Feetech HD-1910 servos, a Raspberry Pi 3 A+ in the head | [BOM](robots/harambot-v1.1/BOM.md) |
| <img src="docs/images/robot-snappy.png" width="200" alt="Snappy v1 in MuJoCo"> | [**Snappy v1**](robots/crab-hd1910-hang) | Crab on Feetech HD-1910 servos, legs hung under the body | [BOM](robots/crab-hd1910-hang/BOM.md) |
| <img src="docs/images/robot-agent-eyes.png" width="200" alt="Agent Eyes, the CAD model"> | [Agent Eyes](robots/agent-eyes) | Camera glasses that let an AI agent see and hear what you do | [BOM](robots/agent-eyes/BOM.md) |

## Robot Studio

Robot Studio is a local web app that shows every robot in the repository, with a menu to switch between them. Its
tabs follow the work on a robot: the assembly with exploded view and section planes, the bill of materials, the
wiring, the design checks, training runs, and trained policies you can drive in simulation by keyboard. Start it
with `.venv/bin/python -m studio`.

![Snappy v1 waving a claw in Robot Studio’s Assembly tab, with the body tree and joint sliders visible](docs/images/studio-assembly.png)

| | |
|---|---|
| ![Policies tab: Harambot walking, doing a somersault, dancing, waving and rollerblading in the simulator](docs/images/studio-policies.gif) | ![Electronics tab: the boards, connectors and every wire in 3D](docs/images/studio-electronics.png) |
| **Policies**: drive the robot in simulation | **Electronics**: boards, connectors and wires |

## iOS apps

Both robots have a mobile app that can be used to control them remotely.

| Snappy · Web remote | Harambot · Walk | Harambot · Arms | Harambot · Film |
|:---:|:---:|:---:|:---:|
| ![Snappy’s servo status and pose controls](docs/images/snappy-web-remote.png) | ![Harambot’s camera feed and walking joystick](docs/images/harambot-ios-walk.png) | ![Separate joysticks for Harambot’s left and right arms](docs/images/harambot-ios-arms.png) | ![Framing guide for Harambot’s salute and backward roll, with the landing marked in yellow](docs/images/harambot-ios-film.png) |

## Getting started

The quickest way in is to let a coding agent (Claude Code, Codex or similar) give you a tour. Open the repository
in it and paste:

```text
Read CLAUDE.md and the README, then give me a tour of this repository, one step at a time,
waiting for me between steps:

1. Set up the environment and run the initial build of one robot (ask me which). Tell me how
   long it will take before you start it.
2. Show me the Build feature: where the STEP and STL files to print end up, which side each
   part prints on, and the robot's bill of materials.
3. Start Robot Studio, open it on that robot, and walk me through three tabs:
   - Assembly: the assembled robot, exploded view and section planes.
   - Electronics: the boards, connectors and wires, and what I have to solder.
   - Policies: load a trained policy and let me drive the robot in simulation.
```

## License

The repository's own work is licensed under the [MIT License](LICENSE). Files from other repositories /
vendors keep their own terms; the Apache 2.0 ones (Microduck, BAM) are under
[LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).
