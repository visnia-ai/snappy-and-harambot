# Provenance

Pollen Robotics' production walking policy for the Microduck, as published:

- `velstand.onnx`: Hugging Face `pollen-robotics/microduck-policies`, tag `v8` (repo last modified 2026-10-12),
  sha256 `2fc7f8ee6acd7d0d3f66a99927b5d5a56589aeed02ec714de329b252d5ccf492`, 793,705 bytes. Apache-2.0.
  Trained from `pollen-robotics/microduck_rl` commit `3750776` (branch `improve_standup_velstand`), wandb run
  `pollen-robotics/mjlab_microduck/0045i2si` @ checkpoint 2749, task `Mjlab-VelStand-Rough-Backlash-MicroDuck`.
  Pollen's `docs/velstand_policy.md`: "validated on the real robot (get-up, turning, walking)".
- `manifest.json`: the same repo and tag, unmodified (what each policy expects: 61 observations, 14 actions, 50 Hz).

Downloaded 2026-10-15. The observation layout, default pose, action scaling and servo settings used to run it are
those of Pollen's own simulator, `scripts/infer_policy.py` in `pollen-robotics/microduck_rl` (read, not copied):
see `vet_velstand.py`.

The robot model the replay uses is Pollen's ground-contact variant, `robot_groundcontact.xml`, fetched from
`pollen-robotics/microduck_rl` at the policy's training commit `3750776` (Apache-2.0, 32,904 bytes). It uses the same
meshes as our vendored `robot_allcollisions.xml`, so it is placed beside it, in `gym/bundles/microduck/mjcf/`
(gitignored), with `gym/bundles/microduck/microduck-bam-pollen-gc.toml` pointing at it. To rebuild that bundle elsewhere:
copy `gym/bundles/microduck/` from robot-lab and add the XML from that commit.
