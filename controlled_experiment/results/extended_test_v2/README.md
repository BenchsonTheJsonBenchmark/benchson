# Extended Test V2: results of Base, R0 and R1

Final aggregate results of the evaluation of three models on the frozen Benchson Extended Test Set V2 (2,100 examples, dataset revision `472c60324c2b`).
Every file in this directory is an aggregate; there are no per-example records, raw model predictions, prompts or example identifiers (see section 12).
An index of all files is in [ARTIFACT_INDEX.md](ARTIFACT_INDEX.md). Evidence labels: [V] verified by a check, [S] statistical result, [O] observation, [H] untested hypothesis, [D] design decision, [I] inference.

## 1. Research objectives

1. Does fine-tuning Granite 4.1 3B with LoRA on the Benchson JSON tasks (create, fix, modify) improve exact match over the unadapted model? (R0 versus Base, R1 versus Base.)
2. Does the expanded training set (R1) improve over the original training set (R0)? (R1 versus R0; the single pre-specified primary test.)
3. Do the gains hold across task families, prompt lengths and schema structural complexity, and what is the cost in JSON validity?

## 2. Models

| name | definition |
|---|---|
| Base | `ibm-granite/granite-4.1-3b` (revision `c0650403e44e78ec0262dab1c90914c65b196c4e`), no adapter |
| R0 | Base plus a LoRA adapter trained on the original 3,000-example training set (507 steps) |
| R1 | Base plus a LoRA adapter trained on the expanded 6,945-example training set (1,173 steps; best checkpoint at step 782) |

All three use the same prompts, decoding (greedy, `max_gen_toks = 4096`) and scoring. R0 and R1 differ in more than training volume (number of examples, steps, generator and composition of the added data, checkpoint selection), so R1 versus R0 cannot be attributed to dataset size alone.
The aLoRA arm (R2) is discontinued and outside the scope of this analysis; it is not evaluated here, and its code and historical documentation are preserved unchanged elsewhere in the repository.

## 3. Dataset expansion: 450 to 2,100 examples

The historical test split had 450 examples. Extended Test Set V2 has 2,100: 700 per family (create, fix, modify) over 21 tasks (7 source tiers x 3 families). 436 are retained original rows (14 original rows were excluded for canonical schema overlap with the R0/R1 training data) and 1,664 are newly generated (generator `openai/gpt-oss-120b`, validator `Qwen/Qwen3.5-35B-A3B-FP8`; the original pipeline used a 397B validator, a documented deviation).
Fourteen retained originals share only their structure with training data; they are flagged and kept as a sensitivity group. The dataset is frozen together with its length and structural-complexity groups, which were fixed before any model was evaluated. Hard-9 denotes the nine tasks Github_medium, Github_hard and schemas in each family (1,470 rows).
The dataset is evaluation-only and must not be used for training.

Dataset publication (private; access limited to authorized members of the `benchson-research` organization): Hugging Face dataset repository `benchson-research/benchson-data-experiments`, branch `extended-test-v2`, folder `extended_test_v2/`. Direct link: https://huggingface.co/datasets/benchson-research/benchson-data-experiments/tree/extended-test-v2 ; pinned upload commit `b93fe34a549929a5cca817401183085fa934b051` (https://huggingface.co/datasets/benchson-research/benchson-data-experiments/tree/b93fe34a549929a5cca817401183085fa934b051). Uploaded on 2026-12-20 and verified file by file against the local release (verification passed); `main` (head `7c74b2203a69fdf77614cc66fcbf12751de6b350`) and all other branches were not modified, and the repository remains private.
Loading, in short: `load_dataset("benchson-research/benchson-data-experiments", "create", split="test", revision="extended-test-v2")` (configs `create`, `fix`, `modify`, plus `id_map`, `groups`, `features`, `example_index` and `provenance`; requires a Hugging Face login with access to the private repository). The dataset card on that branch has the full instructions, the group definitions and the provenance. For reproducible work pin `revision="b93fe34a549929a5cca817401183085fa934b051"` instead of the branch name, because the branch head can move. The tree of the branch contains evaluation files only (the original training and historical test files were deleted on the branch; they remain in the repository history and on `main`).

## 4. Statistical methods [D]

Paired schema-clustered cluster bootstrap over 1,031 whole-schema clusters (rows of the three families that share a schema are resampled together), 10,000 replicates, seed 20261220, percentile 95% intervals, identical resamples for all pairs; p values of 0.0002 are at the resolution limit of the 10,000 replicates.
The primary endpoint is Hard-9 unweighted EM (mean exact match over the nine Hard-9 tasks). R1 versus R0 on this endpoint is the single pre-specified test (unadjusted p = 0.034). R0 versus Base and R1 versus Base were added after the R0/R1 analysis and are additional comparisons: Holm over these two (m = 2) gives 0.0004 each, and over all three pairs 0.0006.
Secondary endpoints (14 per pair), strata and sensitivity analyses are adjusted only within their own pair and dimension; nothing is adjusted across pairs. Intervals reflect example and schema sampling only; there is one training run per arm and one greedy generation per example, so seed variability is not included.

## 5. Overall and Hard-9 performance [S]

Percentage points; differences with 95% intervals.

| endpoint (%) | Base | R0 | R1 | R1 - R0 [95% CI] | R0 - Base [95% CI] | R1 - Base [95% CI] |
|---|---|---|---|---|---|---|
| Hard-9 unweighted EM (primary for R1 - R0) | 53.59 | 63.67 | 66.05 | +2.38 [+0.20, +4.59], p = 0.034 | +10.08 [+7.42, +12.70], p < 0.0002 | +12.47 [+9.66, +15.25], p < 0.0002 |
| All-21 unweighted EM | 67.12 | 76.37 | 77.71 | +1.34 [-0.28, +2.90] | +9.25 [+7.08, +11.46] | +10.59 [+8.46, +12.74] |
| row-weighted EM (all rows) | 62.19 | 72.05 | 73.81 | +1.76 [+0.19, +3.29] | +9.86 [+7.84, +11.85] | +11.62 [+9.57, +13.63] |
| Hard-9 row-weighted EM | 56.33 | 66.67 | 68.91 | +2.24 [+0.27, +4.18] | +10.34 [+7.86, +12.81] | +12.59 [+10.03, +15.10] |

![Overall performance](figures/fig1_overall_performance_three_models.png)

Both adapters improve exact match over Base with intervals far from zero. R1 is nominally above R0 on every exact-match endpoint, but the R1 - R0 interval on the primary endpoint has a lower bound close to zero and the All-21 unweighted interval includes zero, so the evidence for R1 over R0 is weak. On the 436 original rows alone, R1 - R0 on row-weighted EM is +2.06 [-1.35, +5.45]. Per-pair tables: [R1 - R0](tables/R1_minus_R0_overall_endpoints.csv), [R0 - Base](tables/R0_minus_Base_overall_endpoints.csv), [R1 - Base](tables/R1_minus_Base_overall_endpoints.csv).

## 6. Results by task family: create, fix, modify [S]

Row-weighted exact match (700 rows per family).

| family | n | Base | R0 | R1 | R1 - R0 [95% CI] | R0 - Base [95% CI] | R1 - Base [95% CI] |
|---|---|---|---|---|---|---|---|
| create | 700 | 42.86 | 54.57 | 54.43 | -0.14 [-2.86, +2.57] | +11.71 [+8.43, +15.00] | +11.57 [+8.29, +14.86] |
| fix | 700 | 71.86 | 76.14 | 77.43 | +1.29 [-1.43, +3.86] | +4.29 [+1.00, +7.43] | +5.57 [+2.29, +8.72] |
| modify | 700 | 71.86 | 85.43 | 89.57 | +4.14 [+1.71, +6.57] | +13.57 [+10.00, +17.14] | +17.71 [+14.00, +21.57] |

![By family](figures/fig2_by_family_three_models.png)

Both adapters beat Base in every family; the gain is largest in modify and smallest in fix. The only family-level R1 - R0 difference that survives Holm adjustment within its dimension is modify. Paired improvements and regressions:

![Paired improvements and regressions](figures/fig6_paired_improvements_regressions_three_models.png)

## 7. Sequence length and structural complexity [S]

Groups are frozen (length = Granite chat-template prompt tokens: short up to 1,024, medium 1,025 to 2,048, long above 2,048; structural complexity = tertiles of a five-feature schema score). Structural complexity describes the schema, not empirically established model difficulty. Row-weighted exact match.

| length group | n | Base | R0 | R1 | R1 - R0 [95% CI] | R0 - Base [95% CI] | R1 - Base [95% CI] |
|---|---|---|---|---|---|---|---|
| short | 957 | 77.43 | 87.67 | 89.55 | +1.88 [+0.21, +3.56] | +10.24 [+7.65, +12.78] | +12.12 [+9.66, +14.62] |
| medium | 558 | 55.38 | 68.10 | 69.18 | +1.08 [-2.37, +4.45] | +12.72 [+8.52, +16.82] | +13.80 [+9.47, +17.91] |
| long | 585 | 43.76 | 50.26 | 52.48 | +2.22 [-1.33, +5.77] | +6.50 [+2.25, +10.60] | +8.72 [+4.48, +12.98] |

![By length](figures/fig3_by_length_three_models.png)

| structural complexity | n | Base | R0 | R1 | R1 - R0 [95% CI] | R0 - Base [95% CI] | R1 - Base [95% CI] |
|---|---|---|---|---|---|---|---|
| low | 700 | 80.00 | 91.00 | 92.43 | +1.43 [-0.29, +3.14] | +11.00 [+8.13, +13.91] | +12.43 [+9.63, +15.24] |
| medium | 700 | 63.43 | 76.29 | 78.29 | +2.00 [-0.86, +4.92] | +12.86 [+9.22, +16.58] | +14.86 [+11.24, +18.65] |
| high | 700 | 43.14 | 48.86 | 50.71 | +1.86 [-1.41, +5.17] | +5.71 [+1.87, +9.44] | +7.57 [+3.57, +11.40] |

![By structural complexity](figures/fig4_by_structural_complexity_three_models.png)

Adapters beat Base in every length and complexity group; the gain is smallest where prompts are long or schemas structurally complex, where all models are also least accurate. Results by source tier: [fig5](figures/fig5_by_tier_three_models.png) and the `strata_tier` tables. The length by complexity cross is exploratory (small cells are flagged).

## 8. Statistical significance and confidence intervals [S]

![Paired differences](figures/fig7_difference_confidence_intervals_three_models.png)

Exact paired counts and p values are in the `*_overall_endpoints.csv` and `*_strata_*.csv` tables (columns `bootstrap_p`, `holm_p`, `holm_p_within_dimension` and the supplementary `mcnemar_p_supplementary`, which ignores clustering). Multiplicity across pairs is in `results.json` under `multiplicity_across_pairs`. Sensitivity analyses (original rows only, new rows only, without structure-only flagged rows, without the 8 references above 2,048 tokens, without rows possibly served from interrupted attempts) are in the `*_endpoints_and_sensitivity.csv` tables.

## 9. JSON validity versus exact match [S, O]

| row-weighted quality (%) | Base | R0 | R1 | R1 - R0 [95% CI] | R0 - Base [95% CI] | R1 - Base [95% CI] |
|---|---|---|---|---|---|---|
| JSON validity | 99.19 | 93.67 | 92.38 | -1.29 [-2.49, -0.10] | -5.52 [-6.87, -4.26] | -6.81 [-8.34, -5.40] |
| schema compliance | 89.43 | 86.05 | 86.57 | +0.52 [-0.90, +1.91] | -3.38 [-4.98, -1.86] | -2.86 [-4.50, -1.23] |
| semantic fidelity | 91.30 | 90.46 | 89.51 | -0.96 [-2.12, +0.19] | -0.83 [-2.19, +0.50] | -1.79 [-3.31, -0.34] |
| change fidelity (fix and modify rows) | 85.27 | 88.14 | 87.63 | -0.51 [-2.16, +1.08] | +2.87 [+0.82, +4.92] | +2.36 [+0.19, +4.57] |

Base produces valid JSON far more often than the adapters but is correct less often. All numbers are computed from the stored metrics and predictions, with no rescoring or post-processing.

![Quality trade-off](figures/fig9_quality_tradeoff.png)

Decomposition over all rows (%):

| all 2,100 rows (%) | Base | R0 | R1 |
|---|---|---|---|
| JSON validity | 99.19 | 93.67 | 92.38 |
| schema compliance | 89.43 | 86.05 | 86.57 |
| semantic fidelity | 91.30 | 90.46 | 89.51 |
| exact match | 62.19 | 72.05 | 73.81 |
| schema compliance given own valid JSON (descriptive) | 90.16 | 91.87 | 93.71 |
| exact match given own valid JSON (descriptive) | 62.70 | 76.92 | 79.90 |

- [V] Invalid JSON out of 2,100: Base 17, R0 133, R1 160. Invalid JSON always scores 0 on schema compliance and semantic fidelity.
- [V] The decrease in schema compliance is entirely due to invalid JSON: compliance failures are Base 222 (17 invalid JSON + 205 valid but non-compliant), R0 293 (133 + 160), R1 282 (160 + 122).
- [V, descriptive] The conditional rows above compare different subsets of examples (Base is valid on 2,083, R0 on 1,967 and R1 on 1,940 examples), so they describe the models but are not paired comparisons; differences there may reflect which examples each model gets valid rather than model quality.
- [V] All Base outputs are multi-line pretty-printed JSON; R0 and R1 emit compact JSON. Scoring parses JSON, so formatting alone does not affect exact match.
- [O, inconclusive] Whether generation was cut by the 4,096-token budget can be neither established nor excluded: finish reasons and token counts were not recorded, and character counts are only a heuristic (11 of 133 R0, 12 of 160 R1 and 2 of 17 Base invalid outputs have at least 4,096 characters; most invalid outputs are short).
- [H, untested] Fine-tuning on compact JSON may weaken bracket balancing for long or deeply nested outputs or cause premature end of generation. The causes of invalid JSON remain hypotheses.

Outcome categories per model:

![Error analysis](figures/fig8_error_analysis.png)

## 10. Main conclusions

1. [S] Both LoRA adapters improve exact match over the unadapted Base model on the 2,100-example Extended Test Set V2, overall and in every family, length group and structural-complexity group (Hard-9 unweighted EM: Base 53.59, R0 63.67, R1 66.05).
2. [S] R1 versus R0 (the pre-specified primary test) is small and borderline: +2.38 [+0.20, +4.59], p = 0.034 on Hard-9 unweighted EM (unadjusted); it is not significant on All-21 unweighted EM, and the clearest family-level difference is in modify.
3. [S, O] The adapters lose about 5 to 7 points of JSON validity relative to Base. Because invalid outputs score zero on every quality metric, a validity repair or constrained-decoding step could recover part of them; this is untested here.
4. [O] Gains are smaller on long prompts and structurally complex schemas.

## 11. Methodological limitations

- R0 and R1 differ in more than training volume (examples, steps, generator, added-data composition, checkpoint selection); the R1 - R0 difference cannot be attributed to dataset size alone.
- One training run per arm and one greedy generation per example: seed variability is not in any interval.
- The Base-versus-adapter comparison measures the effect of the whole fine-tuning recipe, not of any single factor.
- Comparisons involving Base are additional analyses added after the original analysis plan; the R1 - R0 Hard-9 result is the single original primary test and its lower bound is close to zero.
- Finish reasons and token counts of the predictions were not recorded; truncation cannot be conclusively determined.
- The 1,664 new examples were generated by language models and accepted by automatic gates (with a smaller validator than the original pipeline); there is no human validation of them. Licenses of the underlying schema sources are not audited separately.
- V2 uses `max_gen_toks = 4096`, against 2,048 in the historical evaluations; results are not directly comparable with the historical 450-row numbers, which must not be pooled with them.
- Some responses were generated after preemption and resumption of the cluster jobs and can differ in rare tokens from an uninterrupted run [I, not measured]; the resume-excluded sensitivity analysis is included for each pair.

## 12. Privacy and integrity

- Published here: aggregate tables (group-level counts and rates), figures, `results.json`, `tradeoff.json` and a path-scrubbed list of the integrity checks. No example identifiers, prompts, references, model outputs or per-example records are included. `SHA256SUMS.txt` lists every file.
- Integrity [V]: automated checks over the three runs and their archives passed before analysis (identical example ids, prompts, references, groups, base model revision and decoding; no adapter in the Base run; distinct adapters for R0 and R1); nothing was repaired or excluded. See `integrity_checks.json`.
- Local filesystem paths in the original integrity report were replaced by `<run-directory>`; nothing else was changed.

## 13. Further documentation

- Detailed methods, execution history and limits: [docs/test_extension.md](../../../docs/test_extension.md) (sections "V2 results: R0 versus R1" and "Final three-model comparison: Base, R0 and R1").
- Analysis code: `controlled_experiment/scripts/analyze_extv2.py`, `analyze_extv2_tradeoff.py`, `extv2_analysis.py`, `extv2_figures.py`; tests `controlled_experiment/tests/test_extv2_analysis.py` and `test_extv2_three_model.py`.
- Dataset publication: `controlled_experiment/scripts/build_extv2_publication.py` and the dataset card on the Hugging Face branch.
- The historical R0, R1 and June results (other directories under `controlled_experiment/results/`) are unchanged.
