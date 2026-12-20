# Artifact index: Extended Test V2 results

All files are aggregates over the 2,100 frozen examples (dataset revision `472c60324c2b`). Models: Base, R0, R1. In a pair table named `X_minus_Y`, column `A_pct` is model X, `B_pct` is model Y and `diff_pp` is X minus Y in percentage points; `ci_lo_pp` and `ci_hi_pp` are the 95% schema-clustered bootstrap bounds. Checksums: `SHA256SUMS.txt`.

## Top-level files

| file | content |
|---|---|
| `README.md` | summary of objectives, models, results, trade-off, conclusions and limitations |
| `ARTIFACT_INDEX.md` | this index |
| `results.json` | final aggregate results of the three pairs (endpoints, strata, sensitivity, multiplicity across pairs, cache and preemption history) |
| `tradeoff.json` | trade-off diagnostics: decomposition of quality metrics, outcome categories and transitions, invalid-JSON forms, formatting and length diagnostics |
| `integrity_checks.json` | the automated integrity checks that passed before analysis, with local paths replaced by `<run-directory>` |
| `SHA256SUMS.txt` | SHA-256 of every other file in this directory |

## Figures (`figures/`, PNG at 300 dpi and PDF with the same stem)

| figure | content |
|---|---|
| `fig1_overall_performance_three_models` | Overall performance of Base, R0 and R1: Hard-9 unweighted, All-21 unweighted and row-weighted exact match with 95% intervals. |
| `fig2_by_family_three_models` | Exact match by task family (create, fix, modify) for the three models. |
| `fig3_by_length_three_models` | Exact match by frozen prompt-length group (short, medium, long) for the three models. |
| `fig4_by_structural_complexity_three_models` | Exact match by frozen structural-complexity group (low, medium, high) for the three models. |
| `fig5_by_tier_three_models` | Exact match by source tier (Github_easy ... schemas) for the three models. |
| `fig6_paired_improvements_regressions_three_models` | Paired improvements and regressions (examples gained and lost) for the three pairs. |
| `fig7_difference_confidence_intervals_three_models` | Paired differences in percentage points with 95% schema-clustered bootstrap intervals for the three pairs, overall and by stratum. |
| `fig8_error_analysis` | Exclusive outcome categories per model (correct, content mismatch, schema violation, invalid JSON, wrong or partial change). |
| `fig9_quality_tradeoff` | JSON validity, schema compliance, semantic fidelity and exact match side by side: the Base versus adapter trade-off. |

## Tables (`tables/`, aggregate CSV)

One table of each kind exists per pair (prefix `R1_minus_R0_`, `R0_minus_Base_` or `R1_minus_Base_`).

| file suffix | content |
|---|---|
| `<pair>_category_transitions_all.csv` | Paired outcome-category transitions (counts of examples moving between exclusive outcome categories) for the pair. |
| `<pair>_endpoints_and_sensitivity.csv` | The 14 endpoints per pair re-estimated on sensitivity subsets (all rows, original rows only, new rows only, without structure-only flagged rows, without long references, without resumed rows). |
| `<pair>_family_contrast.csv` | Difference-in-differences between task families for the pair (row-weighted exact match). |
| `<pair>_overall_endpoints.csv` | The 14 overall endpoints for the pair: values of both models, difference, 95% interval, relative difference, bootstrap p and Holm p. |
| `<pair>_strata_family.csv` | Exact-match difference by task family (create, fix, modify) with paired counts and p values. |
| `<pair>_strata_length_4level_supplementary.csv` | Supplementary four-level prompt-length strata, not a pre-specified group. |
| `<pair>_strata_length_group.csv` | Exact-match difference by frozen length group (short, medium, long). |
| `<pair>_strata_length_x_structural_exploratory.csv` | Exploratory cross of length group and structural-complexity group; small cells are flagged (small_cell). |
| `<pair>_strata_origin.csv` | Exact-match difference for retained original rows (436) versus new rows (1,664). |
| `<pair>_strata_structural_complexity.csv` | Exact-match difference by frozen structural-complexity group (low, medium, high). |
| `<pair>_strata_task.csv` | Exact-match difference for each of the 21 tasks (family x tier). |
| `<pair>_strata_tier.csv` | Exact-match difference by source tier. |

Trade-off tables (all models):

| file | content |
|---|---|
| `tradeoff_category_transitions.csv` | Per-pair movement between exclusive outcome categories, by family. |
| `tradeoff_decomposition_models.csv` | Per model: JSON validity, schema compliance, semantic fidelity and exact match, unconditional and conditional on valid JSON or compliance, with 95% intervals. |
| `tradeoff_decomposition_pairs.csv` | Paired differences of the decomposition quantities between models, with intervals (conditional quantities are descriptive; models are valid on different subsets). |
| `tradeoff_failure_categories.csv` | Counts of exclusive outcome categories per model and family. |
| `tradeoff_invalid_json_forms.csv` | Counts of invalid-JSON forms (parser message classes) per model and family. |

Aggregate-only check: every table row is a group, endpoint, category or contrast with counts and rates; no table has an example identifier, example name, prompt or prediction column.
