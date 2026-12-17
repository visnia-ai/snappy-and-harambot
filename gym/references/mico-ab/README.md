# Mico A/B: robogym against Mico's own Brax trainer (Phase 4's "caught up" test)

Each task trained once (seed 0) for the Brax baseline's budget, 50,790,400 environment steps (robogym: 517 iterations
of 4,096 worlds x 24 steps), and every policy evaluated the same way (2026-10-16):

- **walk**: robogym's commands for the walk-biped tasks, 8 worlds x 10 s each, the first 1.5 s ignored, nominal robot,
  no pushes, no sensor noise (`robogym eval`; Mico's `scripts/vet.py`).
- **getup, posture**: the `[evaluate]` cases of `gym/tasks/getup-biped.toml` / `posture-biped.toml`: the same start
  poses for both trainers (16 fallen poses from robogym's held-out bank, 8 sitting; 8 standing asked to sit, 8 sitting
  asked to stand), 14 s / 8 s, no resets. Success: the state held 0.4 s with Mico's skill-controller thresholds
  (standing: up axis > 0.93, base > 0.165 m, both feet down, still; sitting: base within 3 cm of the sit keyframe's,
  joints near it, still). Falls: getup, coming down again after standing; posture, the head on the floor or tipped
  past 72.5 degrees (Mico's posture termination).
- Each policy runs in its own trainer's simulator (robogym's env, with self-collision; Mico's `MicoWalkEnv`), and both
  reports are written by robogym's `summarize` / `summarize_skill` with `gym/robots/mico.toml`'s ratings.
- **Servo load** is RMS torque against the XL330's 0.13 N m continuous reference (decision 6), a relative figure for
  comparing policies, not a verdict. Mico standing still at `walk_ready` holds its knees at 90%.

## Walk

| run | stand | fwd | fwd half | back | side L/R | turn L/R | falls | CoT fwd | worst servo | training steps/s | GPU min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Brax `mico-walk-base-s0` | 100% | 97% | 105% | 0% | 1% / 1% | 2% / 1% | 0 | 1.1 | 92% (left knee) | ~190k | 12.6 |
| robogym, unfiltered (`mico-walk-uniform-nofilter-rg-s0`, 2026-10-15) | 100% | 78% | 76% | 0% | 1% / 0% | 53% / 87% | 0 | 5.5 | 176% (right knee) | ~74k | 13.3 |
| + reward scaling 0.015 (`mico-walk-rs-rg-s0`) | 100% | 86% | 82% | 0% | 0% / 1% | 1% / 41% | 0 | 3.3 | 173% (left knee) | ~90k | 10.0 |
| + Mico's style reference and per-group action scales (`mico-walk-style-rg-s0`) | 100% | 74% | 51% | 0% | 1% / 0% | 34% / 32% | 0 | 2.7 | 158% (left knee) | ~100k | 9.0 |

**Falls short.** No robogym configuration tracks forward as well (97%), and every one works the knees about 1.7-1.9x
as hard and spends 2.4-5x the energy per metre. Reward scaling helped forward tracking (78 -> 86%) and energy
(CoT 5.5 -> 3.3) but lost most turning; the style reference lowered the knee load (158%) and energy (2.7) but tracked
worse. The study was cut off here (lean: the answer was clear after the second variant).

## Getup

| run | case | success | falls | best height | end height | end up axis | worst servo | training steps/s | GPU min |
|---|---|---|---|---|---|---|---|---|---|
| Brax `mico-getup-base-s0` | from fallen (16) | 0% | 0 | 0.53 h | 0.30 h | 0.07 | 262% (right hip yaw) | ~200k | 11.0 |
| | from sitting (8) | 0% | 0 | 0.63 h | 0.25 h | 0.03 | | | |
| robogym `mico-getup-rg-s0` | from fallen (16) | 0% | 0 | 0.61 h | 0.59 h | 0.39 | 229% (left shoulder roll) | ~78k | 13.1 |
| | from sitting (8) | 0% | 0 | 0.64 h | 0.37 h | 0.01 | | | |

(h: Mico's standing height, 0.189 m.) **As good or better, but neither gets up**: no policy stands at this budget.
robogym's reaches a crouch on all fours (0.70-0.76 h, up axis ~0.55, feet down) from 10 of the 16 fallen poses and
holds it; Brax's ends lying down from every one. On 16 poses from Mico's own fallen bank (the ones Brax trained on)
the picture is the same: 11 of 16 against none. From sitting both topple back. In Mico's own env the Brax policy
strays from the reference and its episode ends after 2-3 s (two episodes inspected); robogym's training episodes
lasted ~11 of 14 s by the end.

## Posture

| run | case | success | falls | best height | end height | end up axis | worst servo | training steps/s | GPU min |
|---|---|---|---|---|---|---|---|---|---|
| Brax `mico-posture-base-s0` | sit down (8) | 0% | 0 | 1.00 h | 0.91 h | 0.90 | 257% (right shoulder pitch) | ~160k | 10.8 |
| | stand up (8) | 0% | 0 | 0.61 h | 0.61 h | 1.00 | | | |
| robogym `mico-posture-rg-s0` | sit down (8) | 0% | 0 | 1.00 h | 0.91 h | 0.89 | 210% (right hip pitch) | ~74k | 11.1 |
| | stand up (8) | 0% | 2 | 0.65 h | 0.38 h | 0.51 | | | |

**Falls short (on falls), and neither does the task**: asked to sit, both settle into the same half crouch
(0.91 h); asked to stand from sitting, Brax's rises into a deep squat without falling, robogym's stays down and
tips over in 2 of 8.

## Provenance

- Brax baselines: `robots/mico/mico-mujoco/runs/mico-{walk,getup,posture}-base-s0`, trained 2026-10-15 on one
  GPU (30% of its memory) by `scripts/train_mjx.py --total-steps 50000000` at commit 44a7749; GPU minutes from
  remote.json's start to the final model (compilation included); steps/s are Brax's own training rate at the end.
  Evaluated here through their ONNX conversions (`scripts/export_onnx.py`, max |ONNX - SB3| 5.4e-7), which reproduce
  the SB3 evaluation exactly (walk: 97% / 105%, 92% of 0.13 N m).
- robogym runs: `gym/runs/mico-*-rg-s0` (not committed), trained 2026-10-16 on one GPU (~5.5 GB of its memory)
  with the device-resident GPU path, `robogym train --robot mico --backend gpu --worlds 4096 --iterations 517
  --no-clips --seed 0` and: getup/posture `--init-std 0.15 --final-std 0.15 --reward-scale 0.015` (Brax's initial noise
  and reward scaling for these tasks); walk `--task walk-biped-uniform` or `walk-biped-style`, `--init-std 0.37`,
  `--reward-scale 0.015`. Code at 75c5153 (getup), 2bc1bbc (posture), c8a5641 (walk). The unfiltered walk is the
  2026-10-15 run (f95cd8c, host-copy GPU path), re-evaluated with today's evaluation (nominal robot).
- Reports: `walk-*.json`, `getup-*.json`, `posture-*.json` here, as written by `robogym eval` and `scripts/vet.py`.
