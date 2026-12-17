# Feetech HD-1910: our bench fit of BAM's servo model

The recordings and the fitted parameters behind `hd1910/m5-bench` in [`gym/robogym/bam.py`](../../robogym/bam.py),
the servo model Snappy v1 trains with. Measured on one HD-1910-C001 on the pendulum bench on 2026-11-19 and fitted
with Feetech's fork of [BAM](https://github.com/Rhoban/bam) (gitee.com/ftservo/ftservo-bam, Apache-2.0); the
procedure is `robots/crab-hd1910-hang/docs/servo_calibration.md`, part B.

| Folder | What it holds |
|---|---|
| `params/hd1910_bench/` | the six fitted models, `m1.json` to `m6.json`, as `bam.fit` wrote them. `m5.json` is the one copied into `bam.py` (its `q_offset` is not used there). |
| `data_processed/` | 180 recordings at 7.4 V, the set the models were fitted on: 4 trajectories (`lift_and_drop`, `sin_sin`, `sin_time_square`, `up_and_down`) x 5 firmware P gains (4, 8, 16, 32, 64) x 9 pendulum loads, resampled to 5 ms by `bam.process`. |
| `data_processed_8v3/` | 20 recordings at 8.3 V (the same 4 trajectories x 5 gains, one load), kept out of the fit and used to check it. |

Each recording is one JSON file: the load (`mass`, `arm-mass` in kg, `length` in m), `kp`, `vin`, `motor`,
`trajectory`, `dt`, and `entries` with the servo's position, speed, load, input voltage, temperature and goal position
per sample.

To refit or re-evaluate, point BAM at these folders (`--logdir data_processed`, `--check data_processed_8v3`). The raw
recordings and the fit's own logs are not kept here.
