# R1 vs R0 paired error analysis (Benchson, Granite 4.1 3B + LoRA)

Evidence labels: **[V]** verified by a script in this directory from existing files; **[I]** inference from verified data; **[U]** unavailable / unverified. No causal claim here is backed by an experiment; those are listed as hypotheses (H1..H5) in section 6.

Reproduce: `scripts/analyze_r1_errors.py` (pairing, recomputation, error flags -> `summary.json`, `paired_errors.csv`, `discordant_cases.jsonl`, `error_taxonomy.csv`) and `scripts/analyze_r1_data.py` (-> `data_composition.json/.csv`). Tests: `tests/test_r1_error_analysis.py` (12 tests, passing). Nothing under the training data, original evaluation code, predictions, adapters or frozen baselines was modified; no job was submitted; BGU was not accessed.

## 1. Pairing and metric integrity [V]

- Both runs cover the same 450 (task, doc_id); name, doc_hash, prompt_hash, target_hash and target agree between runs; each prediction maps one-to-one to a row of the published test files (doc_id = position among that family's rows of the tier); the stored target equals the benchmark's own `doc_to_target`. Any mismatch aborts (tested).
- Every stored metric was recomputed with the benchmark's own `process_results_*` (`lm_eval_tasks/utils.py`, imported, not re-implemented) and equals the stored value, with one exception class: 2 documents (`create_schemas` #12 `cheatsheets`, #14 `clasp`) have schemas with a **remote `$ref`** (json.schemastore.org) that jsonschema cannot resolve offline. For them the stored value (correct in both runs) is used; they are listed in `summary.json -> remote_ref_schemas`. They are "both correct" in both runs, so they cannot change any discordance count. Their compliance is [U] offline.
- Reported numbers reproduced exactly: both correct 315, R0-only 22, R1-only 34, both wrong 79; R0 337/450, R1 349/450; exact sign test p = 0.1409.

## 2. Paired outcomes [V]

| scope | n | both correct | R0 only | R1 only | both wrong | net (R1-R0) | sign-test p |
|---|---|---|---|---|---|---|---|
| all | 450 | 315 | 22 | 34 | 79 | +12 | 0.141 |
| Create | 150 | 76 | 11 | 8 | 55 | -3 | 0.648 |
| Fix | 150 | 109 | 6 | 16 | 19 | +10 | 0.052 |
| Modify | 150 | 130 | 5 | 10 | 5 | +5 | 0.302 |

Create by tier (R0 correct -> R1 correct; R1-only / R0-only): Github_hard 14->12 (1/3), Github_medium 14->11 (0/3), schemas 11->14 (5/2); easy tiers: Github_easy 13->12, Glaiveai2K 13->13, Kubernetes 17->18, Snowplow 5->4.
Fix: Github_hard 30->39 (10/1) carries most of the gain; Github_medium 24->22. Modify: Github_hard 40->43 (5/2).

Reading: the Create "degradation" is **-3 rows of 150**, no tier or family difference reaches p<0.05, and each arm is one training run. The hard-9 Create drop (46.4 -> 41.8 pp, unweighted over 3 small tasks of 20/33/41 rows) is the sum of a loss in the two hard GitHub tiers (-5 rows net) and a gain in `schemas` (+3 rows net). With one seed per arm, [I] run-to-run noise of a few rows is plausible and cannot be excluded.

## 3. What kind of failures? [V]

Stage = the benchmark's own metric pipeline (not a cause). Independent flags are in `paired_errors.csv` / `error_taxonomy.csv`; flags can overlap, `other` (unexplained failures) = 0 in both runs.

| family | run | failures | invalid JSON | schema-invalid JSON | valid + schema-compliant but wrong |
|---|---|---|---|---|---|
| Create | R0 | 63 | 17 | 18 | 28 |
| Create | R1 | 66 | 14 | 19 | 33 |
| Fix | R0 | 35 | 12 | 9 | 14 |
| Fix | R1 | 25 | 8 | 5 | 12 |
| Modify | R0 | 15 | 3 | 1 | 11 |
| Modify | R1 | 10 | 5 | 0 | 5 |

- **Create:** R1 does not produce more invalid or schema-invalid JSON (17->14 and 18->19); the extra failures are semantically wrong but schema-valid JSON (28->33). The 11 R1 regressions: 7 schema-valid wrong content, 3 schema-invalid, 1 invalid JSON; flags: value mismatch 6, missing fields 4, extra fields 2. The 8 R1 gains: R0's failure was wrong content (6), invalid (1), schema-invalid (1). In the persisting failures (55 both wrong) the stage mostly stays the same (19 wrong-content, 12 schema-invalid, 11 invalid JSON stay).
- **Fix:** fewer failures of every stage; copying the input unchanged 4->2, collateral edits 8->3, but "target change missed" stays 15->15 (R1 fixes mostly by removing syntax/schema breakage, not by catching more target edits).
- **Modify:** 4 of R1's 5 regressions are invalid JSON; invalid JSON rose 3->5 although total failures fell 15->10 (counts are tiny).
- Failed outputs are shorter in R1 for Create (mean 1404 -> 1125 chars). `structurally_incomplete` (unterminated string/unclosed bracket) fell 15->10 for Create, 27->21 overall. Whether a cut was caused by the token limit or a stop sequence is [U] (not recorded).

## 4. Representative cases (full text in `discordant_cases.jsonl`, 56 rows) [V]

Create regressions (R0 correct, R1 wrong):
- `create_Github_easy#11 o7499`: R1 adds `"replaceWith": null` to an entry where the reference omits it; schema type violated (extra field -> schema-invalid).
- `create_Github_hard#23 o60309`: R1 drops the optional flag `database.use-cassandra: false` that R0 reproduced (missing field).
- `create_Github_hard#29 o76669`: R1 changes `rootDir` from "src" to "." and mishandles `httpProxy` paths.
- `create_Github_medium#8 o31835`: R1 emits an enum value (`PRIMARY`) the schema does not allow for `hastatus`.
- `create_Github_medium#12 o60870`: R1 omits `data.file`.
- `create_Kubernetes#17`: R1 omits `clusterScope: false`; `create_Snowplow#5`: paraphrases a `details` string and adds ticket fields.
Pattern [I]: omission of optional/default-valued fields and small value paraphrases, rather than broken syntax.

Create improvements are mostly in `schemas` (5 of 8: #9, #15, #17, #28, #39); Fix improvements are mainly `Github_hard` (10 rows, e.g. #21, #28), where R0 failed with invalid/schema-invalid JSON in several cases (R0 failure stages for the 16 Fix gains: 4 invalid, 4 schema-invalid, 8 wrong content).

## 5. Do the new training rows differ? (`data_composition.json`) [V unless marked]

R1's split was rebuilt locally with `r1_plan.build_split` (same code and seed): 6,250 train (2,700 R0 rows + 3,550 new), 695 val, 1,173 steps. [U] its sha256 was not compared to the BGU data file, and R1's own row manifest / supervised-token totals exist only on BGU.

Task mix is almost unchanged: Create 37.0% -> 36.4% of train rows (1000 -> 2276), Fix 37.0% -> 35.5%, Modify 25.9% -> 28.1% (R0 had only 700 Modify rows).

Create, R0-train / new rows / test(150):
| | R0 train (1000) | new (1276) | test |
|---|---|---|---|
| schema chars mean (median) | 4096 (1995) | 2176 (1372) | 4034 (2237) |
| schema properties mean | 25.3 | 15.9 | 26.0 |
| reference JSON chars mean (median) | 706 (473) | 427 (293) | 697 (512) |
| description chars mean | 1005 | 788 | 1028 |
| hard-tier share | 64.0% | 61.4% | 62.7% |
| schema with $ref / composition | 44% / 31% | 34% / 25% | 43% / 27% |

So the tier mix of the new Create rows resembles the test, but they are **about half the size and simpler** than both R0's Create rows and the test set. Fix new rows are also smaller (schema 4471 -> 2779 chars; test 4185) and Modify slightly (3743 -> 2884; test 3921); new Fix/Modify rows have a higher hard-tier share (Fix 69%, Modify 75% vs test 59% / 52%).

Truncation/supervision (from `token_stats.json`, computed on the earlier 2,684 / 6,267-row arms, close to but **not identical** with R0/R1's files [I]): max length 2048 tokens, prompt-masked loss.
| Create | arm A (~R0) | new 4K | arm B (~R1) |
|---|---|---|---|
| fully masked (no target token survives) | 26.8% | 11.3% | 18.0% |
| supervised tokens retained | 84,969 | 135,440 | 202,778 |
| target tokens lost to truncation | 58.6% | 30.2% | 46.0% |

Across all tasks supervised tokens retained rise 225,006 -> 558,404 (x2.48) versus optimizer steps x2.31 (507 -> 1,173), so R1 gives more supervised signal per step on average. Longer rows are the ones truncated, so the added Create supervision comes disproportionately from short documents. The validation set also differs from R0's (eval_loss not comparable).

## 6. Possible explanations (hypotheses, none tested)

- **H1 (noise):** the Create loss (-3/150; hard GitHub tiers -5, easy tiers -1, schemas +3) is within single-run variance. Evidence: p = 0.65, tiny cells, one seed per arm. This is the leading explanation until a replicate exists.
- **H2 (size/complexity shift):** the added Create rows are short, small-schema documents; fine-tuning on more of them could favor short/simple outputs and not help (or slightly hurt) medium-sized GitHub schemas, while large `schemas` documents (R1-only gains have mean schema 7.5K chars) may benefit from more diverse examples. Supported only by the composition difference and the outcome-by-size table in `summary.json`, n=8/11.
- **H3 (omission/default bias):** Create regressions are dominated by dropped optional fields and value paraphrases; more training on synthetic rows generated with a different generator (settings of the original generation are unrecoverable per the release README) could shift optional-field conventions. Unmeasured.
- **H4 (confound of steps vs data):** R1 differs in both data size (x2.3) and optimizer steps (x2.3, 507 -> 1,173); any effect, positive or negative, cannot be assigned to either.
- **H5 (truncation):** 18-27% of Create examples have no supervised token; the change in this rate (26.8% -> 18.0%) went with no Create improvement, so truncation alone is unlikely to explain Create, but its interaction with long GitHub schemas is untested.

## 7. Proposed R2 experiments (same eval protocol, same 450 rows)

1. **Noise floor (cheapest, most informative):** repeat R0 (same data, 507 steps) with 2 additional seeds (and R1 once more if budget allows); report the spread of Create/Fix/Modify EM. Without it no paired difference of +-3-12 rows can be interpreted.
2. **Step-matched data effect:** R1 data (6,250 rows) trained for 507 optimizer steps (about 1.3 epochs of R1 data) versus R0 (2,700 rows, 507 steps). Same compute, different data.
3. **Data-matched compute effect:** R0 data for 1,173 steps (about 6.9 epochs; expect overfitting risk, report validation loss on the common 300 R0 validation rows only) versus R1.
4. **Create-composition test:** R1-size run (1,173 steps) where the new Create rows are filtered/reweighted to match the R0/test schema-size distribution (e.g. drop new Create rows below the R0 median schema size), everything else fixed. Tests H2/H3 directly.
5. (Optional, changes the protocol, to be kept separate) raise the maximum sequence length to cut fully-masked rows, to test H5.

Evaluate every arm on the identical 450 rows, with paired tables as above, and compare against the noise floor from (1).

## 8. Not computable from existing files [U]
Generation length in tokens and stop reason; per-example loss/logits; run-to-run variance; R1's actual row manifest and supervised-token totals; offline schema validation for the 2 remote-`$ref` documents.
