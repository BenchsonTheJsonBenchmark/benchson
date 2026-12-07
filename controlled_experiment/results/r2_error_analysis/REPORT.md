# R2 (aLoRA) vs R1 (LoRA) vs R0: error analysis of the 450 paired test predictions

Evidence labels: **[V]** verified here by recomputation from the stored artifacts; **[R]** reported by the project owner, not independently reproducible here; **[I]** inference or hypothesis; **[U]** unavailable. All numbers are produced by `scripts/analyze_r2_errors.py` (tables in `summary.json`, validation in `input_validation.json`, cases in `case_selection.json`) and were additionally recomputed from `paired_errors.csv` during the final review.

## 0. Evidence tiers (read this first)

| tier | what | status |
|---|---|---|
| A. Pre-declared primary comparison | hard-9 unweighted exact match, R2 minus R1 = -3.77 pp, paired-bootstrap 95% [-7.99, +0.30] | **not significant** (interval includes zero) |
| B. Secondary comparisons | all-21 row-weighted -4.00 pp, [-7.11, -1.11]; exact sign test p = 0.0198 (36 vs 18 discordant rows); hard-9 Modify -6.64 pp, [-11.85, -2.13]; per-family and per-task counts | nominally significant in places, **no multiplicity correction**; secondary only |
| C. Post-hoc supplementary analysis | the strict exact-match criterion (section 5b): R2 minus R1 = -4.67 pp all-21, paired-bootstrap 95% [-7.78, -1.78]; hard-9 -3.78 pp, [-7.95, +0.27]; sign test p = 0.0046 | defined after seeing the results; descriptive, uncorrected, **not a replacement for the official score**; the hard-9 interval includes zero, like the official one |
| D. Exploratory associations | 40 Spearman tests of size / length features against the paired outcome, focused 36-vs-18 comparison | exploratory, collinear features, uncorrected; hypothesis-generating only |
| E. Observed error patterns | failure stages, flags, edit profile, qualitative cases | descriptions of what the outputs show, not explanations |
| F. Hypotheses | adapter involvement in input processing limited by activation at the assistant boundary; training dynamics, checkpoint selection, seed variance, dataset composition, task sensitivity, numerical path | **not tested** by R2 |

Two sources of uncertainty are different and only one is quantified: the intervals and p-values above reflect **test-set sampling** (450 rows, paired bootstrap seed 0, 10,000 resamples within task). They do **not** include **training-run variability**: there is one training run per arm and the LoRA initialisation was not seeded, so the size of a typical R2-versus-R1 difference between two repeated training runs is unknown. The reports therefore state observed differences on this test set, not that aLoRA is worse.

Provenance caveat for the IBM June aLoRA recipe used as context: `original_training/scripts/train_alora.py` documents itself as a reproduction, with plain PEFT, of an original run that used a different internal trainer; it is not verified to be the code that produced the June adapter. R2 is not a reproduction of that recipe either (section 2 of `R2_RESEARCH_REPORT.md`).

## 1. Input validation and provenance [V]

`input_validation.json`: all checks pass (the script exits 2 on any failed check).
- R0, R1, R2 predictions each contain the 21 tasks and 450 rows; the rows are identical across the three runs in document, rendered prompt and reference; every metric was re-scored with the benchmark's own `lm_eval_tasks/utils.py` and equals the stored per-row metric.
- All 24 confirmed numbers of the closing request are reproduced from the predictions (hard-9 unweighted: R0 67.06, R1 67.93, R2 64.15, R2-R1 -3.77 pp, bootstrap [-7.99, +0.30]; all-21 row-weighted: R0 74.89, R1 77.56, R2 73.56, R2-R1 -4.00 pp, [-7.11, -1.11]; paired 313 / 83 / 36 / 18; sign test p = 0.0198; family differences Create +0.08, Fix -4.76, Modify -6.64) and agree with the stored comparison JSON.
- R2 evaluation status, essential checks and activation audit re-derived (`r2_observer.json`: every prefill call has offset 3 for all rows and all 280 adapted modules; decode calls T = 1; no violating call). R2 adapter provenance rests on the retrospective verification record (job 25128435, PASS), which is aggregate evidence plus hash binding, not a signature.
- Names such as `r0_aggregates.json`, `comparison_vs_june_v2.json`, status mode `r0` and `r0_runner_exit_code` are inherited from the shared R0 runner; the R2 run is identified by its `adapter_dir` and `r2_context` identity.
- The four pinned tokenizer files match the sha256 values in the retrospective record [V] and were used offline (`tokenizers`, `tokenizer.json`). All 450 rendered evaluation prompts, re-tokenised, end with the invocation sequence [100264, 78191, 100265] [V].

## 2. Paired outcomes [V]

| | n | both correct | R2 only | R1 only | both wrong | net R2-R1 | sign test p |
|---|---|---|---|---|---|---|---|
| all | 450 | 313 | 18 | 36 | 83 | -18 | 0.0198 |
| Create | 150 | 70 | 8 | 14 | 58 | -6 | 0.286 |
| Fix | 150 | 113 | 6 | 12 | 19 | -6 | 0.238 |
| Modify | 150 | 130 | 4 | 10 | 6 | -6 | 0.180 |

Per-family tests are secondary and not significant on their own; the three families point the same way. Per-task nets (R2-R1, correct rows), largest negatives: Fix/Github_hard -8 (31 vs 39), Modify/Github_hard -6 (37 vs 43), Create/schemas -4, Create/Kubernetes -2, Modify/Github_medium -2, Create/Github_easy -1, Create/Snowplow -1; R2 ahead: Fix/Github_medium +3, Modify/Kubernetes +3, Create/Github_medium +2, Fix/Github_easy +1. 28 of the 36 R1-only rows and 12 of the 18 R2-only rows are hard-9 rows. R2 vs R0 (secondary): 308 / 90 / R2-only 23 / R0-only 29, p = 0.489; R1 vs R0: R1-only 34, R0-only 22, p = 0.141.

## 3. Failure kinds (automatic categories) [V]

Stage of each wrong row (mutually exclusive: invalid JSON, else schema-invalid, else schema-valid with wrong content; denominators 450 rows per run):

| | R0 | R1 | R2 |
|---|---|---|---|
| correct | 337 | 349 | 331 |
| invalid JSON | 32 | 27 | 19 |
| schema-invalid | 28 | 24 | 26 |
| schema-valid, wrong content | 53 | 50 | 74 |

By family, R2 vs R1: Create invalid 6 vs 14, schema-invalid 18 vs 19, wrong content 48 vs 33; Fix 8 vs 8, 8 vs 5, 15 vs 12; Modify 5 vs 5, 0 vs 0, 11 vs 5.

Non-exclusive flags among the failures (R0 / R1 / R2; denominators 113 / 101 / 119 failed rows): structurally incomplete (brace or bracket imbalance) 27 / 21 / 12; syntax error although balanced 5 / 6 / 7; missing fields 49 / 45 / 61; extra fields 41 / 36 / 52; value mismatch 41 / 42 / 52; type mismatch 13 / 8 / 16; collateral edit (Fix and Modify only) 13 / 7 / 14; target change missed (Fix and Modify only) 24 / 17 / 20; copied input unchanged (Modify and Fix) 6 / 3 / 5.

Descriptively, R2 has fewer outputs that are not valid JSON and more wrong outputs that are valid JSON and schema-compliant: its failures move from "malformed" to "well-formed but wrong". The 36 R1-only rows are lost mostly to schema-valid wrong content (26 of 36; 6 schema-invalid, 4 invalid JSON); the 18 R2-only rows rescue 8 invalid-JSON, 3 schema-invalid and 7 wrong-content outputs of R1 (in those 8 invalid rows R1's output is brace- or bracket-imbalanced in 6 and a syntax error in a balanced text in 2; no R1 output approaches the generation limit, section 5).

JSON validity (decoder message; 32 / 27 / 19 invalid outputs for R0 / R1 / R2): mostly a missing delimiter ("Expecting ',' delimiter": 27 / 15 / 12); the median relative position of the first error in the text is 0.999 / 0.865 / 0.9997. Of the 19 R2 invalid outputs, 15 break in the last 10% of the text (R1: 11 of 27).

Of the 83 rows both runs fail, the stage transitions R1 to R2 are mostly stable (wrong content stays wrong content in 37 rows; invalid JSON stays invalid in 12); R1 invalid JSON becomes well-formed output in 7 rows (3 schema-invalid, 4 wrong content), and 3 rows move from well-formed to invalid.

## 4. Change fidelity and edits (Fix and Modify) [V]

Among rows with parseable output and input, failed rows containing a missed target path (R1 / R2): Fix 15 / 16 of 17 / 23 failed rows; Modify 2 / 4 of 5 / 11. Collateral leaf mismatches (reference leaves outside the requested change that the output no longer reproduces): Fix 3 / 7, Modify 4 / 7. Extra leaves: Fix 8 / 9, Modify 2 / 4. Mean share of targeted paths reproduced: Fix 0.951 / 0.934, Modify 0.966 / 0.957. R2 damages untouched content more often (collateral-edit flag 14 vs 7 failed rows). `change_fidelity` exists only for Fix and Modify; for Create it is not produced and is not treated as zero.

## 5. Document size, token length and truncation

Pinned-tokenizer token counts [V] (rendered prompt with system text, chat template and the three-token invocation): median prompt length Create 1,057, Fix 1,303, Modify 980 tokens (max 7,358); reference output median 161 / 174 / 140 tokens (max 1,068). Prompt plus reference exceeds the 2,048-token training limit for about 160 of the 450 test rows (Create 50, Fix 64, Modify 46) [V as an approximation: prompt and reference tokenised separately].

Output length (re-encoded predictions, an approximation of generated token count; the stop reason is not recorded [U]): maximum 1,030 tokens for R1; two outputs reach the 2,048-token generation limit: R0 Create/Kubernetes #0 (prompt 4,883 tokens) and R2 Fix/Kubernetes #22 (prompt 6,430 tokens; the output ends in a loop repeating the same `{"resourceNames": [], ...}` rule object, invalid JSON, read directly). Generation truncation therefore explains at most one R2 failure and does not explain the R1 or R2 invalid-JSON counts.

Prompt length by outcome (median tokens): both correct 828, R2-only 1,458, R1-only 1,790, both wrong 1,970. R1-only wins are over-represented in the longest third of Fix prompts (9 R1-only vs 1 R2-only; lowest third 0 vs 2).

Exploratory associations (tier D; 40 Spearman tests with 10,000-permutation p, uncorrected; nominal Bonferroni threshold 0.05/40 = 0.00125): all strongest effects are within Fix, where input size, schema size, reference size and prompt length are mutually collinear and show rho -0.21 to -0.27 (R1 better on larger documents). One test, Fix input characters (p = 0.0008), is below the nominal threshold; the next, Fix schema properties (p = 0.0017), is not, and the five Fix size features are not independent tests, so this is a pattern to test in new data, not a demonstrated effect. Overall input characters rho -0.125 (p 0.007); Create and Modify show no consistent pattern except Modify edit size (rho -0.165, p 0.046, uncorrected). The focused 36-vs-18 comparison separates the groups only on input leaf count (median 43.5 vs 18, 22 and 10 Fix/Modify rows, permutation p 0.019, exploratory); schema size, prompt tokens (1,790 vs 1,458), edit size and target size do not.

## 5b. Exact-match leniency and a supplementary stricter analysis [V]

How the official scorer works (`lm_eval_tasks/utils.py`, read and re-executed in the tests): `exact_match` = JSON parses AND `jsonschema.validate` passes AND `semantic_fidelity` = 1, where `semantic_fidelity` enumerates the leaves of the REFERENCE and checks that each is present with an equal value in the output. Output leaves that the reference does not have are never checked, except through the schema; a Modify or Fix output that leaves a to-be-removed field in place is not penalised by `exact_match`; `change_fidelity` is the only metric that checks the changed paths and is reported separately.

Rows counted as correct although the output has leaves outside the reference: R0 7, R1 10, R2 13 (`lenient_official_successes.csv`). Each is schema-compliant by construction, so the schema does **not prohibit** the additions in these rows. The task prompt templates ask to produce, fix or modify JSON that conforms to the schema and to return only JSON ("no other text or explanations", which concerns text outside the JSON, not extra properties); none says that no other properties may appear, and a keyword scan of the 150 per-row Create `instructions` found no prohibition (not a full semantic review of every row [U]). They are therefore not errors of the official benchmark; they are labelled "official success with content or edits the reference does not show". Of these, R1 5 / R2 7 also leave a requested change undone (`change_fidelity` < 1), and in Modify the output equals the input in R1 3 / R2 4 rows (e.g. Kubernetes #31, where R2 did not delete `selfLink`, yet the row is an R2-only success under the official metric). Most of these rows are shared by both runs, so the leniency is mostly not differential.

**Strict criterion (post hoc, supplementary, not the official metric; official scores unchanged):** official exact match AND no output leaf outside the reference AND, for Fix and Modify, `change_fidelity` = 1 (flags `extra_fields` and `target_change_missed` both false).

| | R0 | R1 | R2 |
|---|---|---|---|
| official correct rows / 450 | 337 | 349 | 331 |
| strict correct rows / 450 | 330 | 339 | 318 |
| all-21 row-weighted, official / strict | 74.89 / 73.33 | 77.56 / 75.33 | 73.56 / 70.67 |
| hard-9 unweighted, official / strict | 67.06 / 65.88 | 67.93 / 66.16 | 64.15 / 62.38 |

Strict R2 vs R1: both correct 303, both wrong 96, R2-only 15, R1-only 36 (exact sign test p = 0.0046, post hoc, uncorrected); -4.67 pp all-21 row-weighted, -3.78 pp hard-9 unweighted. Paired bootstrap of the strict difference, computed with exactly the official methodology (`compare_r1.paired_bootstrap` and `compare_r2.bootstrap_all21_rowweighted`: documents resampled with replacement within each task, same indices for both runs, seed 0, 10,000 resamples; the same code path applied to the official flags reproduces the stored official intervals to 1e-9 [V]): hard-9 unweighted median -3.72 pp, 95% [-7.95, +0.27] (includes zero, like the official [-7.99, +0.30]); all-21 row-weighted median -4.67 pp, 95% [-7.78, -1.78]; hard-9 Create [-8.22, +8.53], Fix [-12.00, +3.17], Modify [-12.56, -2.61]. These intervals are secondary and post hoc, reflect test-set sampling only (not training-run variability) and are not corrected for multiplicity. The R2 deficit is therefore not an artefact of the official leniency; the strict criterion removes 3 of the 18 R2-only successes. These strict figures were recomputed independently from `paired_errors.csv` in the final review.

## 6. Qualitative analysis

**Selection method (deterministic, in `case_selection.json`).** Strata per direction: Fix/Github_hard, Modify/Github_hard, Create/schemas, "R2-improved categories" (tasks with a net R2 gain over R1; R2-only direction), and all other rows. In each stratum up to three rows: the smallest, the median-size and the largest by (schema + reference characters), ties by task and doc id. The selection spans the size range, covers the priority strata and deliberately contains cases that challenge the size hypothesis. 22 rows were read (12 R1-only, 10 R2-only), against the full test documents. Descriptions state what the output shows by reading the leaf-level diff against the reference; any "observable reason" is not a diagnosis of the mechanism [I]. For data minimisation, `case_selection.json` keeps leaf diffs, instructions (at most 200 characters) and sizes, with e-mail addresses, long hex strings and URLs replaced by placeholders, and does not republish the Create descriptions (character counts only); every case is identified by task and doc id in the public test set.

**R1 correct, R2 wrong (Fix/Github_hard, 9 R1-only vs 1 R2-only):**
- #28 (schema 1.8k chars, 43 leaves). Request: fix the invalid JSON. R1 exact. R2 output is not valid JSON although it has about the right length (1,592 vs 1,559 characters; syntax error in a balanced text): a local slip in an otherwise faithful copy.
- #13 (schema 4.0k, 70 leaves). R1 exact. R2 well-formed but swaps two values: `/name` became "crvserver1_new" and `/newname` "crvserver1" (expected the reverse): two similar fields exchanged, collateral edit of two leaves.
- #5 (schema 15.6k chars, 99 properties, input 0.9k). R1 exact. R2 replaces an empty `links` object by an object with a `need_ids` list, content that is not in the input and that the schema forbids (`additionalProperties`).

**R1 correct, R2 wrong (Modify/Github_hard):**
- #9 ("remove the first 2 items from the data list"; expected `data: []`). R1 exact. R2 removes only part of the list (37 of 56 targeted paths reproduced, 18 extra leaves): the instruction was executed incompletely.
- #14 ("increase dhcount by 1"). R2 does so but flips an unrelated `/tls1` from DISABLED to ENABLED: one collateral leaf.
- #10 ("set attribute4format to URI"). R2 sets `attribute10format` to "URI" and leaves `attribute4format`: wrong target among near-identical field names.

**R1 correct, R2 wrong (Create/schemas and other strata):** Create/schemas #39 (7 properties) R2 omits the first extension's name; #28 R2 reads a different glob value than the description gives; #17 R2 flips two booleans and drops one value. Others: Create/Github_easy #13 (8 properties, 333 input characters) R2 omits the `comment` the description gives; Modify/Github_hard #33 R2 drops an untouched field (`env_file`) when removing `devices`; Create/Kubernetes #5 R2 adds a full stop to a description string (an official miss caused by one character). Pattern: R2's failures here are details of the description or input that were misread, omitted, swapped or carried to the wrong field, in well-formed, schema-compliant JSON.

**R2 correct, R1 wrong:** Fix/Github_hard #2 (R1 drops four leaves of one user object, collateral); Modify/Github_hard #8, Create/schemas #18, Fix/Github_medium #19, Modify/Kubernetes #31 and Fix/Kubernetes #0: R1's output is not valid JSON or structurally incomplete (in the rows read, the character count is within 1 to 2 of the reference) and R2 reproduces the document; Create/schemas #0 (R1 gives a different programming-language value than the description); Create/Kubernetes #17 (R1 omits `clusterScope`); Fix/Github_medium #23 (R1 loses an accent); Fix/Github_easy #11 (R1 schema-invalid extra field). R2's successes here are mostly faithful copies of large documents where R1 broke the JSON.

**Counterexamples to a "long inputs favour LoRA" reading.** (a) R2 loses small Create rows: Create/Github_easy #13 (333 input characters) and Create/schemas #39 (7 properties). (b) R2 wins on the largest schemas: Fix/Kubernetes #0 (17.8k schema characters) and Modify/Kubernetes #31 (24.6k); the median schema size of the four Modify R2-only rows (10.7k characters) exceeds that of the ten R1-only rows (2.5k); Modify/Kubernetes is R2's best task (+3 rows). (c) Modify/Github_hard #8 is a faithful R2 reproduction of a 2.3k-character document that R1 breaks. Qualitatively, R2 does not fail because it cannot copy long documents; it fails more often in wrong-content details.

## 7. Effective supervision in training (shared by R1 and R2) [V]

From the independent classification of all 6,945 rows in the retrospective record (aggregate by family; no row identifiers). The same dataset, tokenizer, 2,048-token truncation and prompt masking applied to **R1 and R2**; only R2's record exists. Truncation and response masking therefore affected R1 equally and are **not** a demonstrated cause of any R2-versus-R1 difference.

| train (6,250 rows) | rows | supervised | share | invocation cut by truncation | invocation kept, no target |
|---|---|---|---|---|---|
| Create | 2,276 | 1,875 | 82.4% | 401 | 0 |
| Fix | 2,220 | 1,547 | 69.7% | 670 | 3 |
| Modify | 1,754 | 1,328 | 75.7% | 426 | 0 |
| all | 6,250 | 4,750 | 76.0% | 1,497 | 3 |

Validation (695 rows): Create 43 of 58 supervised (74.1%), Fix 42 of 58 (72.4%), Modify 437 of 579 (75.5%); 522 supervised; supervised tokens per epoch 568,037 (train) and 56,928 (validation). Rows without supervision give no gradient in either arm (ZeroSafeTrainer). R2 counters: 15,816 row-passes with supervision (4,750 x 3 + 522 x 3), 5,010 without an activation offset (1,497 x 3 + 173 x 3: rows whose invocation was truncated away), 9 active without target (3 x 3), 0 violating passes. Rows that lost their invocation were inactive and unsupervised, so the aLoRA adapter was never trained to run on them.

## 8. What the analysis does and does not support

Supported: on this test set R2 is 3.77 pp below R1 on the pre-declared primary metric (not significant) and 4.00 pp below on all rows (secondary; sign test p = 0.02, uncorrected); the difference appears in all three families; the failure mix shifts from malformed to well-formed-but-wrong; the difference persists under a post-hoc stricter criterion; generation truncation explains at most one R2 row.

Not supported: any claim about why (size and length associations are exploratory and collinear, counterexamples exist in both directions); any claim that aLoRA is worse in general (one training run per arm, one invocation position, one dataset); any claim about activation placement (not varied in R2).

## 9. Unavailable [U]
Generation stop reason and exact generated-token count; per-example logits and loss; training-seed variance; offline validation of the two documents with a remote `$ref` (stored values used); per-row historical forward-pass evidence for R2 training (aggregate counters only); any external-benchmark (JSONSchemaBench) result; latency, throughput or KV-cache measurements.

## 10. Files
`summary.json` (all tables), `input_validation.json`, `case_selection.json` (22 cases, minimised), `paired_errors.csv`, `error_taxonomy.csv`, `lenient_official_successes.csv` (local only; csv files are git-ignored), `discordant_cases.jsonl` (54 rows with raw predictions; local only, not for commit). Re-run: header of `scripts/analyze_r2_errors.py`.
