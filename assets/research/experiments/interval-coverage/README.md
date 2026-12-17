# Coverage and resolution of the ADR-0009 interval

Written by `src/mlpdft/utils/simulate_interval_coverage.py` (`--units 3 6 --out-dir <this folder>`); the same numbers, and the other candidate intervals, are in `interval-coverage.json`.

5,000 draws per row of a paired difference on a grid of data units (replicas) × seed sets: true mean + replica effect + seed effect + cell effect, with the standard deviations in the first column. Lengths are in units of the standard deviation of one cell, √(s_replica² + s_seed² + s_cell²). The Monte Carlo standard error of a coverage near 0.95 is 0.003.

- **Coverage, chosen:** the two-way t interval with variance (MS_D + MS_S)/(a b) and Satterthwaite degrees of freedom, nominal 95 %.
- **Coverage, bootstrap:** the percentile bootstrap over replicas (200 resamples), not used for verdicts.
- **Half-width:** the median over the draws, chosen interval.
- **Detectable at 80 %:** the true mean difference for which the chosen two-sided 95 % interval excludes zero in 80 % of the draws.
- **Same, Holm:** the same at level 0.05/8, the first Holm step of the primary family: what the smallest of its p-values must pass. Rule 7 (same sign in every seed set) is not included.

## 3 data units × 3 seed sets

| Scenario (replica, seed, cell) | Coverage, chosen | Coverage, bootstrap | Half-width | Detectable at 80 % | Same, Holm |
|---|---:|---:|---:|---:|---:|
| Replica-dominated (1, 0.2, 0.3) | 0.948 | 0.663 | 1.80 | 3.01 | 8.05 |
| Seed-dominated (0.2, 1, 0.3) | 0.947 | 0.261 | 1.82 | 2.97 | 7.93 |
| Both (1, 1, 0.3) | 0.969 | 0.641 | 1.66 | 2.45 | 5.30 |
| Cell noise (0.3, 0.3, 1) | 0.988 | 0.723 | 1.41 | 2.04 | 4.49 |
| Both, t3 tails (1, 1, 0.5) | 0.976 | 0.560 | 1.34 | 2.18 | 5.07 |

## 6 data units × 3 seed sets

| Scenario (replica, seed, cell) | Coverage, chosen | Coverage, bootstrap | Half-width | Detectable at 80 % | Same, Holm |
|---|---:|---:|---:|---:|---:|
| Replica-dominated (1, 0.2, 0.3) | 0.954 | 0.833 | 0.95 | 1.40 | 2.20 |
| Seed-dominated (0.2, 1, 0.3) | 0.937 | 0.250 | 1.87 | 3.01 | 8.17 |
| Both (1, 1, 0.3) | 0.953 | 0.649 | 1.19 | 1.97 | 3.90 |
| Cell noise (0.3, 0.3, 1) | 0.979 | 0.783 | 0.86 | 1.31 | 2.39 |
| Both, t3 tails (1, 1, 0.5) | 0.962 | 0.617 | 0.96 | 1.66 | 3.34 |
