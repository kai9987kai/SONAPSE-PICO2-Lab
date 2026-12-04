# Seed-level replication (validation, GRU-64 INT4)

| recipe | seeds | clean | flip05 | selection (mean clean, 5%) | flip05+VoteMap |
|---|---:|---:|---:|---:|---:|
| A_base | 3 | 76.1 ± 4.0 [66.3, 86.0] | 11.5 ± 1.1 [8.7, 14.2] | 43.8 ± 2.5 [37.5, 50.1] | 65.7 ± 4.2 [55.3, 76.2] |
| B_belief | 3 | 72.6 ± 2.1 [67.3, 77.9] | 16.9 ± 2.6 [10.5, 23.3] | 44.8 ± 2.3 [38.9, 50.6] | 64.3 ± 0.4 [63.3, 65.4] |
| C_noise | 3 | 72.4 ± 2.5 [66.2, 78.6] | 32.1 ± 2.0 [27.0, 37.1] | 52.2 ± 2.1 [47.0, 57.5] | 59.3 ± 2.8 [52.3, 66.4] |

mean ± sd over training seeds [95% t-interval]. Paired recipe differences (same seed index):

| contrast | seeds | Δ selection pp (mean [95% t-CI]) | Δ clean pp | Δ flip05 pp | per-seed Δ selection |
|---|---:|---|---|---|---|
| C_noise − A_base | 3 | +8.4 [-2.9, +19.8] | -3.7 [-19.0, +11.5] | +20.6 [+12.8, +28.4] | +13.5, +4.6, +7.2 |
| B_belief − A_base | 3 | +1.0 [-9.6, +11.6] | -3.5 [-17.0, +9.9] | +5.5 [-2.8, +13.7] | +5.6, +0.1, -2.8 |
| B_belief − C_noise | 3 | -7.5 [-14.4, -0.6] | +0.2 [-8.3, +8.7] | -15.1 [-20.4, -9.8] | -7.9, -4.5, -10.0 |
