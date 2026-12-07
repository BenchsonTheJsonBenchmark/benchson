# R2 (aLoRA) vs R1 (LoRA) vs R0 vs IBM June: exact match on the 450 original Benchson test rows

Differences in percentage points (pp). Primary: hard-9 unweighted mean, R2 minus R1. All other comparisons are secondary and uncorrected for multiplicity.

| metric | June | R0 | R1 | R2 | R2-R1 pp | R2-R0 pp | R2-June pp |
|---|---|---|---|---|---|---|---|
| hard-9 unweighted mean (PRIMARY) | 68.38 | 67.06 | 67.93 | 64.15 | -3.77 | -2.90 | -4.23 |
| all-21 row-weighted (450 rows) | 77.11 | 74.89 | 77.56 | 73.56 | -4.00 | -1.33 | -3.56 |
| all-21 unweighted mean | 81.31 | 79.78 | 80.39 | 77.09 | -3.30 | -2.69 | -4.21 |
| hard-9 row-weighted (260 rows) | 67.69 | 65.00 | 68.46 | 62.31 | -6.15 | -2.69 | -5.38 |
| Create, hard-9 unweighted | 47.39 | 46.42 | 41.84 | 41.92 | +0.08 | -4.50 | -5.47 |
| Fix, hard-9 unweighted | 77.18 | 74.40 | 78.27 | 73.51 | -4.76 | -0.89 | -3.67 |
| Modify, hard-9 unweighted | 80.58 | 80.35 | 83.67 | 77.03 | -6.64 | -3.32 | -3.55 |
| Create, hard-9 row-weighted | 43.62 | 41.49 | 39.36 | 37.23 | -2.13 | -4.26 | -6.38 |
| Fix, hard-9 row-weighted | 76.14 | 71.59 | 79.55 | 72.73 | -6.82 | +1.14 | -3.41 |
| Modify, hard-9 row-weighted | 87.18 | 85.90 | 91.03 | 80.77 | -10.26 | -5.13 | -6.41 |
| Create, all-21 unweighted | 69.70 | 69.91 | 65.16 | 60.56 | -4.61 | -9.35 | -9.15 |
| Fix, all-21 unweighted | 84.75 | 80.06 | 84.20 | 82.60 | -1.59 | +2.55 | -2.14 |
| Modify, all-21 unweighted | 89.47 | 89.37 | 91.81 | 88.12 | -3.69 | -1.25 | -1.35 |
| Create, all-21 row-weighted | 58.67 | 58.00 | 56.00 | 52.00 | -4.00 | -6.00 | -6.67 |
| Fix, all-21 row-weighted | 82.00 | 76.67 | 83.33 | 79.33 | -4.00 | +2.67 | -2.67 |
| Modify, all-21 row-weighted | 90.67 | 90.00 | 93.33 | 89.33 | -4.00 | -0.67 | -1.33 |

## Per task (correct / n)

| task | n | June | R0 | R1 | R2 | R2-R1 pp | R2-R0 pp | R2-June pp |
|---|---|---|---|---|---|---|---|---|
| create_Github_easy | 14 | 13 | 13 | 12 | 11 | -7.14 | -14.29 | -14.29 |
| create_Github_hard * | 33 | 15 | 14 | 12 | 12 | +0.00 | -6.06 | -9.09 |
| create_Github_medium * | 20 | 13 | 14 | 11 | 13 | +10.00 | -5.00 | +0.00 |
| create_Glaiveai2K | 13 | 13 | 13 | 13 | 13 | +0.00 | +0.00 | +0.00 |
| create_Kubernetes | 23 | 16 | 17 | 18 | 16 | -8.70 | -4.35 | +0.00 |
| create_Snowplow | 6 | 5 | 5 | 4 | 3 | -16.67 | -33.33 | -33.33 |
| create_schemas * | 41 | 13 | 11 | 14 | 10 | -9.76 | -2.44 | -7.32 |
| fix_Github_easy | 14 | 13 | 13 | 12 | 13 | +7.14 | +0.00 | +0.00 |
| fix_Github_hard * | 48 | 34 | 30 | 39 | 31 | -16.67 | +2.08 | -6.25 |
| fix_Github_medium * | 28 | 24 | 24 | 22 | 25 | +10.71 | +3.57 | +3.57 |
| fix_Glaiveai2K | 15 | 14 | 14 | 14 | 14 | +0.00 | +0.00 | +0.00 |
| fix_Kubernetes | 25 | 22 | 19 | 22 | 21 | -4.00 | +8.00 | -4.00 |
| fix_Snowplow | 8 | 7 | 6 | 7 | 7 | +0.00 | +12.50 | +0.00 |
| fix_schemas * | 12 | 9 | 9 | 9 | 8 | -8.33 | -8.33 | -8.33 |
| modify_Github_easy | 14 | 13 | 13 | 14 | 14 | +0.00 | +7.14 | +7.14 |
| modify_Github_hard * | 47 | 42 | 40 | 43 | 37 | -12.77 | -6.38 | -10.64 |
| modify_Github_medium * | 28 | 24 | 25 | 26 | 24 | -7.14 | -3.57 | +0.00 |
| modify_Glaiveai2K | 15 | 15 | 15 | 15 | 15 | +0.00 | +0.00 | +0.00 |
| modify_Kubernetes | 36 | 33 | 33 | 33 | 36 | +8.33 | +8.33 | +8.33 |
| modify_Snowplow | 7 | 7 | 7 | 7 | 6 | -14.29 | -14.29 | -14.29 |
| modify_schemas * | 3 | 2 | 2 | 2 | 2 | +0.00 | +0.00 | +0.00 |

* = one of the nine hard tasks (Github_medium, Github_hard, schemas) that define the headline metric.

## Row level, R2 vs R1 (identical documents, prompts and targets verified)

Both correct 313, both wrong 83, only R2 correct 18, only R1 correct 36; exact sign test p = 0.0198.

- Create: only R2 8, only R1 14, sign test p = 0.2863
- Fix: only R2 6, only R1 12, sign test p = 0.2379
- Modify: only R2 4, only R1 10, sign test p = 0.1796

Paired bootstrap of R2 minus R1 (test-set sampling noise only; not run-to-run training variance):

- hard-9 mean: median -3.71 pp, 95% [-7.99, +0.30], P(R2 > R1) = 0.036
- hard-9 create: median +0.00 pp, 95% [-8.51, +8.73], P(R2 > R1) = 0.499
- hard-9 fix: median -4.46 pp, 95% [-12.90, +2.68], P(R2 > R1) = 0.106
- hard-9 modify: median -6.64 pp, 95% [-11.85, -2.13], P(R2 > R1) = 0.001
- all-21 row-weighted: median -4.00 pp, 95% [-7.11, -1.11], P(R2 > R1) = 0.004

## Row level, R2 vs R0 (identical documents, prompts and targets verified)

Both correct 308, both wrong 90, only R2 correct 23, only R0 correct 29; exact sign test p = 0.4885.

- Create: only R2 3, only R0 12, sign test p = 0.0352
- Fix: only R2 10, only R0 6, sign test p = 0.4545
- Modify: only R2 10, only R0 11, sign test p = 1.0000

Paired bootstrap of R2 minus R0 (test-set sampling noise only; not run-to-run training variance):

- hard-9 mean: median -2.82 pp, 95% [-6.91, +0.98], P(R2 > R0) = 0.074
- hard-9 create: median -4.46 pp, 95% [-10.63, +1.01], P(R2 > R0) = 0.051
- hard-9 fix: median -0.69 pp, 95% [-8.83, +6.35], P(R2 > R0) = 0.428
- hard-9 modify: median -3.32 pp, 95% [-9.98, +3.57], P(R2 > R0) = 0.173
- all-21 row-weighted: median -1.33 pp, 95% [-4.22, +1.78], P(R2 > R0) = 0.179
