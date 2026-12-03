# R1 vs R0 vs IBM June: exact match on the 450 original Benchson test rows

Differences in percentage points (pp). hard-9 unweighted is the June README metric.

| metric | June | R0 | R1 | R1-R0 pp | R1-June pp |
|---|---|---|---|---|---|
| hard-9 unweighted mean (headline) | 68.38 | 67.06 | 67.93 | +0.87 | -0.46 |
| all-21 row-weighted (450 rows) | 77.11 | 74.89 | 77.56 | +2.67 | +0.44 |
| all-21 unweighted mean | 81.31 | 79.78 | 80.39 | +0.61 | -0.92 |
| hard-9 row-weighted (260 rows) | 67.69 | 65.00 | 68.46 | +3.46 | +0.77 |
| Create, hard-9 unweighted | 47.39 | 46.42 | 41.84 | -4.58 | -5.55 |
| Fix, hard-9 unweighted | 77.18 | 74.40 | 78.27 | +3.87 | +1.09 |
| Modify, hard-9 unweighted | 80.58 | 80.35 | 83.67 | +3.32 | +3.09 |
| Create, all-21 unweighted | 69.70 | 69.91 | 65.16 | -4.74 | -4.54 |
| Fix, all-21 unweighted | 84.75 | 80.06 | 84.20 | +4.14 | -0.55 |
| Modify, all-21 unweighted | 89.47 | 89.37 | 91.81 | +2.44 | +2.34 |
| Create, all-21 row-weighted | 58.67 | 58.00 | 56.00 | -2.00 | -2.67 |
| Fix, all-21 row-weighted | 82.00 | 76.67 | 83.33 | +6.67 | +1.33 |
| Modify, all-21 row-weighted | 90.67 | 90.00 | 93.33 | +3.33 | +2.67 |

## Per task (correct / n)

| task | n | June | R0 | R1 | R1-R0 pp | R1-June pp |
|---|---|---|---|---|---|---|
| create_Github_easy | 14 | 13 | 13 | 12 | -7.14 | -7.14 |
| create_Github_hard * | 33 | 15 | 14 | 12 | -6.06 | -9.09 |
| create_Github_medium * | 20 | 13 | 14 | 11 | -15.00 | -10.00 |
| create_Glaiveai2K | 13 | 13 | 13 | 13 | +0.00 | +0.00 |
| create_Kubernetes | 23 | 16 | 17 | 18 | +4.35 | +8.70 |
| create_Snowplow | 6 | 5 | 5 | 4 | -16.67 | -16.67 |
| create_schemas * | 41 | 13 | 11 | 14 | +7.32 | +2.44 |
| fix_Github_easy | 14 | 13 | 13 | 12 | -7.14 | -7.14 |
| fix_Github_hard * | 48 | 34 | 30 | 39 | +18.75 | +10.42 |
| fix_Github_medium * | 28 | 24 | 24 | 22 | -7.14 | -7.14 |
| fix_Glaiveai2K | 15 | 14 | 14 | 14 | +0.00 | +0.00 |
| fix_Kubernetes | 25 | 22 | 19 | 22 | +12.00 | +0.00 |
| fix_Snowplow | 8 | 7 | 6 | 7 | +12.50 | +0.00 |
| fix_schemas * | 12 | 9 | 9 | 9 | +0.00 | +0.00 |
| modify_Github_easy | 14 | 13 | 13 | 14 | +7.14 | +7.14 |
| modify_Github_hard * | 47 | 42 | 40 | 43 | +6.38 | +2.13 |
| modify_Github_medium * | 28 | 24 | 25 | 26 | +3.57 | +7.14 |
| modify_Glaiveai2K | 15 | 15 | 15 | 15 | +0.00 | +0.00 |
| modify_Kubernetes | 36 | 33 | 33 | 33 | +0.00 | +0.00 |
| modify_Snowplow | 7 | 7 | 7 | 7 | +0.00 | +0.00 |
| modify_schemas * | 3 | 2 | 2 | 2 | +0.00 | +0.00 |

* = one of the nine hard tasks (Github_medium, Github_hard, schemas) that define the headline metric.

## Row level, R1 vs R0 (identical documents, prompts and targets verified)

Both correct 315, both wrong 79, only R1 correct 34, only R0 correct 22; exact sign test p = 0.1409.

Paired bootstrap of R1-R0 on the nine hard tasks (test-set sampling noise only; not run-to-run variance):

- mean: median +0.90 pp, 95% [-3.71, +5.40], P(R1 > R0) = 0.650
- create: median -4.47 pp, 95% [-12.53, +2.86], P(R1 > R0) = 0.117
- fix: median +3.87 pp, 95% [-6.15, +13.89], P(R1 > R0) = 0.776
- modify: median +3.32 pp, 95% [-1.90, +8.79], P(R1 > R0) = 0.882
