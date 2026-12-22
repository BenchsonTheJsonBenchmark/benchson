# JSONSchemaBench external evaluation: final analysis package (Base, R0, R1)

Scope: six completed full runs (Base, R0, R1 x budgets 256 and 4096), 1,531 official `jsonschema_bench_{easy,medium,hard}` examples each (9,186 predictions). Protocol unchanged:
Granite 4.1 3B, R0 = LoRA on 3K, R1 = LoRA on 6,945 examples, 2-shot official few-shot, chat template + multiturn few-shot, greedy, no constrained decoding, BF16, batch 8, lm-eval 0.4.10.
Primary metric Schema Compliance, secondary JSON Validity. Populations: Official 1,531 (577/586/368), Training-Clean 1,000 (495/418/87), Strict Unseen 907 (480/389/38).
Evidence labels: [V] verified, [S] pre-specified statistic, [O] descriptive observation, [E] exploratory, [I] inference, [H] hypothesis, [U] unknown.

## 1. Integrity (61 checks, all pass) [V]
`integrity_checks.json`. Includes: six COMPLETED non-smoke runs; exactly 1,531 unique keys per run; identical keys, content/prompt/doc/target hashes, difficulty labels and population flags across runs;
frozen manifest/populations checksums and counts; base revision and adapter sha256 equal to the frozen identities; greedy generation config and `max_gen_toks` = budget; byte-identical metric implementation
(upstream lm-eval 0.4.10) and identical format-checker inventory (jsonschema 4.26.0, 9 formats); `aggregates.json` equals means recomputed from raw predictions; all 9,186 predictions independently re-scored
with the frozen upstream metric functions against the pinned parquet schemas (0 mismatches); the pre-specified analysis re-run reproduces the stored primary and S1-S5 results exactly; overlap groups are mutually exclusive and match the frozen waterfall.
Downloaded-artifact SHA-256 values are recorded in `integrity_checks.json`. One response (R1, 4096, `Github_medium::o74424`, 4096 tokens) is nested deeper than the Python recursion limit; it is invalid under the official metric in every path.
**RecursionError handling in the independent re-scoring [V].** The upstream `json_validity` function does not guard this case, so calling it directly on that single response raises `RecursionError` (the parser recursion limit depends on the stack depth of the caller, so the original lm-eval run recorded it as not valid, `json_validity` = 0). The diagnostic wrapper `jsb_diagnostics.official_validity/official_compliance` converts that exception to False. This is a fallback of the diagnostic wrapper, not the normal upstream behavior; it affected exactly one prediction, it agrees with the stored score (0), and no stored official score, prediction or aggregate was modified (stored scores are only compared, never overwritten).

## 2. Pre-specified results [S] (`analysis/analysis.json` of the downloaded results; authoritative, reproduced exactly)
| Contrast (paired, schema-cluster bootstrap, B=10,000, seed 20261220) | Diff (pp) | 95% CI | p |
|---|---|---|---|
| PRIMARY R1-R0 Schema Compliance, Strict Unseen, 4096 | +0.99 | [-0.99, +2.87] | 0.3454 (not significant) |
| R1-R0 Official, 4096 (S2) | +4.83 | [+3.07, +6.59] | Holm 0.0004 |
| R1-R0 Training-Clean, 4096 (S2) | +1.30 | [-0.50, +3.20] | Holm 0.1798 |
| R1-Base Strict Unseen, 4096 (S1) | -0.11 | | Holm 0.9515 |
| JSON Validity Strict Unseen 4096 (S4): Base 99.34, R0 98.35, R1 96.69 | R1-R0 -1.65; R0-Base -0.99; R1-Base -2.65 | | Holm 0.034 / 0.034 / 0.0006 |

Strict Unseen R1-R0 by difficulty at 4096 (S5, Holm): Easy -0.21 (n=480), Medium +2.06 (n=389), Hard +5.26 (n=38; interval [-5.26, +15.79]); none significant. Non-significance is not equivalence.

## 3. Descriptive / exploratory findings
**A. Generalization** (`tables/A_*`). Strict Unseen Schema Compliance at 4096: Base 82.36, R0 81.26, R1 82.25. Official 4096: Base 76.75, R0 73.29, R1 78.12. All cells, CIs, discordant counts: `A_performance_*`, `A_contrasts_all.csv`
(p-values only where pre-specified).
**B. Overlap and difficulty** (`tables/B_*`) [O/E]. The 528 training-overlap examples are Hard-heavy (281 Hard, 80 Easy). At 4096 R1-R0 within matched difficulty strata (Schema Compliance, pp): training-overlap group Easy -1.3 (n=80), Medium +6.0 (n=167), Hard +18.5 (n=281); strict group Easy -0.2 (n=480), Medium +2.1 (n=389), Hard +5.3 (n=38). The overlap-group Hard advantage of R1 over R0 is large, the strict-group advantage is small and unresolved. Standardizing the R1-R0 difference to the Strict-Unseen difficulty mix (exploratory) gives Official +1.78 pp [0.16, 3.39], Training-Clean +1.00 [-0.79, 2.84],
Strict Unseen +0.99 [-0.97, 2.91]; the unstandardized Official-minus-Strict gap of 3.84 pp splits into 0.78 pp within-difficulty and 3.06 pp difficulty-composition (a purely descriptive decomposition of the observed gap by difficulty stratum; it does NOT separately quantify a causal effect of training overlap, and 'composition' mixes difficulty with the overlap status that is itself concentrated in Hard schemas).
Not claimed: that all excluded examples are contaminated, that overlap causally explains the Official gain, or that absolute population scores are comparable without difficulty mix.
**C. Budget** (`tables/C_*`) [O]. 4096 vs 256 Strict Unseen Schema Compliance: Base +2.87, R0 +2.21, R1 +2.09 pp; JSON Validity +7.4, +7.5, +6.5 pp. No example worsened with the larger budget in any model (0 regressions).
Inferred length-stop at 256 (Official): Base 22.1%, R0 21.6%, R1 19.3% (Hard: 75.0 / 72.6 / 62.0%); at 4096: 0.13 / 0.59 / 1.18%. Among 256-token inferred length-stops, validity is 1-2%, versus 98-100% otherwise.
Finish reasons are INFERRED, never engine-reported (see Section 5).
**D. Error analysis** (`tables/D_*`, figures 8-9) [O]. Taxonomy and definitions are in `controlled_experiment/scripts/jsb_diagnostics.py`; labels are diagnostic only, predictions are never repaired, official scores are unchanged. Invalid-JSON primary labels are mutually exclusive;
flags and the "any error" schema-violation classes are multilabel. At 4096 (Strict Unseen) invalid outputs: Base 6 (3 extra closing delimiters, 2 malformed, 1 incomplete), R0 15 (6 incomplete, 6 malformed, 2 trailing text, 1 extra closers),
R1 30 (13 incomplete, 7 malformed, 5 trailing text, 4 extra closers, 1 unclassified); 5 of R1's 13 incomplete outputs and 3 of R0's 6 stop before the budget (inferred), i.e. the response ended before the inferred limit [I]. The data do not show whether the model emitted EOS, hit the stop sequence ("\n\n", which can occur inside a pretty-printed value) or stopped for another reason [U]; lm-eval stores only the stop-truncated text. The additional fine-tuned invalid outputs
are therefore a mix of early stops and syntax slips; the data cannot say why (H: formatting drift after LoRA; not tested). Paired disagreements (`D_paired_disagreements.csv`): Strict 4096, R1 compliant/R0 not 44, R0 compliant/R1 not 35; Base valid/R1 invalid 28, Base valid/R0 invalid 13. All 19-26 examples gained by the larger budget per model were `incomplete` at 256.
This parallels the validity trade-off seen on Benchson (exact match up, parse robustness down) but was not tested as the same mechanism [H].
**E. IBM A2 historical** (`tables/E_*`, figure 10) [O]. Official 256, Easy/Medium/Hard: Base 93.8/69.8/19.0, R0 92.4/70.0/17.7, R1 91.7/73.2/27.7, against IBM Base 93.6/70.7/19.6, V1 93.1/68.1/23.6, V2 92.4/71.0/16.9.
The IBM values come from the project brief (no source document in the repository). 256 is the lm-eval default, not a confirmed IBM setting; V1/V2 are not R0/R1; no statistical control.

## 4. Conclusion (what is and is not supported)
Fine-tuning improved exact match on Benchson, but the external evaluation provides no statistically significant evidence that expanding the training data (R1 vs R0) improved Schema Compliance on Strict Unseen (+0.99 pp, CI [-0.99, +2.87], p=0.345).
The Official improvement (+4.83 pp, significant) shrinks considerably on cleaner populations and largely reflects difficulty mix and training-overlap composition [E]. Fine-tuning significantly lowers JSON Validity on Strict Unseen at 4096.

## 5. Finish reasons and the 258-token responses [V]/[H]
lm-eval does not log finish reasons. The runner stores `generated_tokens` = number of tokens of the decoded, stop-truncated response re-encoded without special tokens (verified: re-tokenization with the Granite tokenizer reproduces all stored counts), and infers `length` when
`generated_tokens >= budget - 2`. Decode-then-re-encode is not an exact inverse, so a text cut at 256 generated tokens can re-tokenize to 257-258 (6 rows at 256: Base 3, R0 3, R1 0; all Hard, ASCII, cut mid-JSON). [H] The two-token tolerance covers this; it is a heuristic that can in
principle mislabel a short response of 254-255 tokens as length-stopped, and cannot see a stop-string cut. Inferred length-stops are never called confirmed truncation here.
At 256 (Official): 328/321/292 rows (Base/R0/R1) are exactly 256 tokens; a further 11/10/3 rows are within the tolerance (254-255) or above 256.

## 6. Limitations
R0 and R1 differ in more than dataset size; one training run per condition; Strict Unseen removes identified overlap only, not possible pretraining exposure; Official has substantial detected training-schema overlap; difficulty mixes differ across populations; Strict Unseen Hard has only 38 examples;
the IBM protocol is incompletely documented; optional jsonschema format dependencies are undocumented upstream (recorded identically across the six runs); runs were interrupted and resumed with response caches (1-3 attempts) and resumed batching may cause small numerical differences; finish reasons are inferred; non-significance is not equivalence.
The independent re-scoring environment adds two format libraries (json-pointer, relative-json-pointer) absent from the runs; no mismatch occurred.

## 7. Reproduce
See `REPRODUCE.md`. Raw predictions, schemas and logs are NOT part of this package.
