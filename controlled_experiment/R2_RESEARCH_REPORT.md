# R2 research report: LoRA versus aLoRA on the frozen enlarged Benchson dataset

Closed 2026-12-07. Evidence labels: **[V]** verified here by recomputation or by reading code and artifacts; **[R]** reported by the project owner (BGU job outputs not present locally); **[I]** inference or hypothesis; **[U]** unavailable. Detailed tables and the case study are in [results/r2_error_analysis/REPORT.md](results/r2_error_analysis/REPORT.md); machine-readable outputs are in `results/r2_error_analysis/summary.json`, `results/r2_config_comparison/config_comparison.json` and `results/r2_verification_evidence/`, `results/r2_vs_r1_vs_r0_vs_june/` (publication copy of the comparison: `comparison.md` and a JSON sanitized of private paths, numerically identical to the raw comparison output).

## 1. Research question and motivation

**Question.** On identical data, model, optimisation recipe and evaluation, does replacing a standard LoRA adapter by an activated LoRA (aLoRA) change the exact-match quality of Granite 4.1 3B on the Benchson JSON benchmark (Create, Fix, Modify)? aLoRA keeps the adapter off for every token before an invocation sequence, so the prompt is processed by the base weights only and the adapter acts from the assistant-response boundary onward.

**Motivation.** The June aLoRA run is the project's only prior aLoRA result. It differs from the June LoRA in many factors at once (section 4), so it cannot isolate the activation mechanism. R2 changes only the activation, on the same frozen data as R1. A practical motivation for aLoRA (reusing a prompt cache across adapters) is not tested here: **no claim is made about latency, throughput or KV-cache efficiency.**

**Primary comparison (pre-declared).** Hard-9 unweighted exact match, R2 minus R1. All others are secondary and uncorrected.

## 2. Controlled setup

| factor | R1 (LoRA) | R2 (aLoRA) | status |
|---|---|---|---|
| base model | `ibm-granite/granite-4.1-3b`, revision `c0650403e44e78ec0262dab1c90914c65b196c4e`, bf16 | same | identical [V] |
| data | frozen 6,945-row file, 6,250 train / 695 validation, same sha256 | same | identical [V] |
| recipe | original `train_lora.py` through thin wrappers, `adamw_torch`, lr 2e-4 cosine, warmup 5%, weight decay 0, batch 2 x 8, 3 epochs (1,173 steps), seed 42, max length 2048, loss on the answer only | same | identical [V, documented] |
| adapter | r 16, alpha 32, dropout 0.05, q,k,v,o,gate,up,down, all 40 layers, 280 modules, 31,129,600 trainable parameters | same | identical [V] |
| checkpoint | best by validation loss | best by validation loss | identical |
| **activation** | every token | invocation tokens and answer only | **the manipulated factor** |
| LoRA initialisation | unseeded | unseeded | not controlled (one run per arm) |
| evaluation | lm-eval 0.4.10, chat template, greedy, 0-shot, 2048 new tokens, batch 8, 450 test rows, 21 tasks | same | identical |

Consequences of the factor that are not separately controlled: dropout acts on adapted tokens only; a masked in-place numerical path for aLoRA; the adapter cannot be merged. Provenance: R0 original-data LoRA eval 25042347; R1 enlarged-data LoRA eval 25052023; R2 training 25101417, retrospective verification 25128435 (PASS) and recheck 25128497 (PASS), CPU prep 25128534 (PASS), GPU preflight 25128555 (PASS), full evaluation 25174979 (COMPLETED, exit 0, 52 min 16 s) [R, job states]. The R2 artifacts used here are in `r2_results/`.

## 3. Dataset and effective supervision [V]

Training rows: Create 2,276, Fix 2,220, Modify 1,754; validation 695 rows (83% Modify). With the 2,048-token limit and prompt masking, 4,750 of 6,250 training rows (76.0%) keep supervised answer tokens; 1,497 lose the invocation to truncation and 3 keep the invocation but no target token. By family the supervised share is Create 82.4%, Fix 69.7%, Modify 75.7%; validation 74.1%, 72.4%, 75.5% (522 of 695). Supervised tokens per epoch: 568,037 (train), 56,928 (validation). Zero-supervision rows produce no loss and no gradient in either arm. **Truncation and response masking affected R1 and R2 identically; they are not a demonstrated cause of any R2-versus-R1 difference.** About 36% of the test rows (160 of 450) have prompt plus reference longer than 2,048 tokens (approximate), the regime in which training rows are most often cut. The June README reports the same order of truncation for the 3K data (36%).

## 4. LoRA and aLoRA configurations: IBM June versus our runs

The June hyper-parameters below are read with `ast` from `original_training/scripts/train_lora.py` (sha256 `da2fb654...`) and `train_alora.py` (sha256 `00f07ac7...`), the invocation is re-encoded with the pinned tokenizer, and the parameter counts are derived from the base-model dimensions (hidden 2560, 40 layers, 40 heads, 8 key/value heads, head dim 64, intermediate 8192) as r x (in + out) per module per layer [V: `scripts/r2_config_comparison.py`].

| | IBM June LoRA | IBM June aLoRA | R0 | R1 | R2 |
|---|---|---|---|---|---|
| rank r | 16 | 32 | 16 | 16 | 16 |
| alpha | 32 | 64 | 32 | 32 | 32 |
| alpha / r | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 |
| dropout | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| target modules | q,k,v,o,gate,up,down | q,k,v,o only | q,k,v,o,gate,up,down | same | same |
| layers | all 40 (no layer selection set) | all 40 | all 40 | all 40 | all 40 |
| adapted modules | 280 | 160 | 280 | 280 | 280 |
| trainable parameters (derived) | 31,129,600 | **20,971,520** | 31,129,600 | 31,129,600 | 31,129,600 |
| checkpoint selection | best eval loss | last checkpoint | best eval loss (checkpoint-507) | best eval loss (step 782 [R]) | best eval loss (checkpoint-1173) |
| invocation tokens | none | `[100264, 78191, 100265]` | none | none | `[100264, 78191, 100265]` |
| data / epochs / batch | 3K, 3 epochs, 2x8 | 3K, 2 epochs, 1x8 | 3K (our retrain), 3 epochs | 6,945 rows, 3 epochs | 6,945 rows, 3 epochs |
| weight decay / seed | 0 / 42 | 0.01 / 2 | 0 / 42 | 0 / 42 | 0 / 42 |

**Parameter arithmetic [V].** June's aLoRA has 20,971,520 trainable parameters, 67.4% of the 31,129,600 of the seven-module r=16 LoRA. The four attention projections cost 655,360 parameters per unit rank over 40 layers; the three MLP projections cost 1,290,240 per unit rank, so doubling the rank to 32 on attention only does **not** compensate for dropping the MLP modules; matching 31,129,600 on attention only would need rank about 47.5. The scaling factor alpha/r is the same in all columns.

**Invocation sequence [V].** Both June scripts define the template as the literal string `<|start_of_role|>assistant<|end_of_role|>` and encode it with the model tokenizer without special tokens; re-encoded with the pinned `tokenizer.json` it gives `[100264, 78191, 100265]`, the same ids as R2 (and as the retrospective record). It equals the chat template's assistant generation prompt, and all 450 evaluation prompts end with it.

**Provenance caveat.** The docstring of `train_alora.py` says the original June aLoRA run used a different, internal trainer and that the script reproduces its adapter configuration and Trainer settings with plain PEFT; the README says the script is new. The June aLoRA column is therefore the documented reproduction recipe, not a verified copy of the code that produced the June adapter, and nothing here asserts why IBM chose any of these settings.

**What R2 is.** R2 is a controlled LoRA-versus-aLoRA experiment on the frozen enlarged data. It is **not a reproduction of IBM's original aLoRA recipe**: rank, modules, parameter count, epochs, batch, weight decay, seed, checkpoint selection and data all differ from the June aLoRA.

## 5. Training results and checkpoint selection

R2 trained 1,173 steps (3 epochs); best checkpoint = last, `checkpoint-1173`. Validation loss per epoch 0.006215, 0.006174, 0.006124 [R]. R1: best step 782 (epoch 2), validation loss about 0.0041324 [R]. On the same 695 validation rows and the same answer-only loss, R2's best validation loss is higher by roughly 48% [I: the two loss values are comparable because data, masking and validation rows are identical]. R2's loss was still falling slightly at the end of training while R1 reached its best loss before the end. This is a training-dynamics observation, not an explanation of the benchmark gap: validation loss over answer tokens and exact match on the test set are different quantities.

## 6. Technical issues in the R2 pipeline

- **S02 (smoke verification, jobs 25099974, 25100223, 25100424) [R, with code reading].** The reloaded-versus-in-memory logit comparison failed in the smoke runs. Cause reproduced numerically: Accelerate's bf16-autocast wrapper on the Trainer's model instance versus a plain FP32 LoRA branch in a freshly loaded model; weights were bit-identical across memory, disk and reload. The check was changed to compare both models in the same plain regime (tolerance unchanged); smoke 25100700 then passed 29/29 checks.
- **R2T05 (training job 25101417).** The single failed essential check was an over-strict audit clause ("any row without an activation offset fails") that contradicted the verified per-forward rule: a row whose invocation was truncated away has no supervised token, so aLoRA is correctly inactive. The specification, not the training, was wrong [V: code and exact arithmetic]. Counters reconcile exactly: 20,835 row-passes, 15,816 with supervision, 5,010 inactive (1,497 x 3 train + 173 x 3 validation), 9 active without target, 0 violating passes among 9,375 training and 261 evaluation forwards.
- **R2T00 (retrospective verification job 25127985).** The required-check list contained a nonexistent check `R2T00` (`range(9)` instead of `range(1, 9)`). Corrected in `r2_retro_verify.py` and `eval_r2_plan.py` with a regression test that checks the identifiers against `run_r2.py`; no genuine check was dropped or weakened.
- **SubprocessShim (evaluation job 25129450).** The shim that routes the R2 evaluation through the unchanged R0 runner lacked `subprocess.STDOUT`; fixed with `__getattr__` delegation and real-subprocess integration tests that fail without the fix. The failed run is preserved; the earlier preflight and unit tests had not exercised stdout/stderr redirection.

## 7. Retrospective verification and its limits

`r2_retro_verification.json` (job 25128435, PASS; recheck 25128497 [R], PASS) reconciles the audit counters with an independent row-level classification of all 6,945 frozen rows (pinned tokenizer), binds sha256 of the run artifacts, the adapter and the verifier code, and is accepted by the evaluation gate only for exactly the R2T05 pattern. Published evidence: the original record byte-identical plus a separate derived summary (not a certificate) in [results/r2_verification_evidence/](results/r2_verification_evidence/README.md); the recheck, CPU preparation and GPU preflight jobs have no local artifacts. Limits: aggregate runtime evidence only (no row identifiers; individual historical forward passes are not reconstructed); a hash binding is not a signature; the training run's own `status.json` remains FAILED_VERIFICATION (exit 4).

## 8. Evaluation protocol and activation audit; invocation placement

The R0/R1 evaluation protocol is unchanged (450 rows, 21 tasks, lm-eval 0.4.10, greedy, 2048 new tokens, batch 8). The R0 runner's names (`r0_aggregates.json`, status mode `r0`) are inherited; the R2 run is identified by its adapter directory and `r2_context`. The evaluation activation observer recorded offset 3 for every row of every prefill call and decode calls with T = 1, on all 280 modules, with no violation [V: `r2_observer.json`], consistent with 450/450 prompts ending in the invocation sequence [V].

**Coordinate conventions [V, code reading; I where marked].** PEFT's aLoRA derives, per row, an offset counted from the right end of the sequence: the sequence length minus the start of the last invocation occurrence. At evaluation the prompt ends with the three invocation tokens, so the prefill offset is 3, and each generated token (T = 1 at decode) is adapted. In training the offset is likewise counted from the right end, so the active window is invocation plus answer (plus right padding); the value 3 is the evaluation prefill offset, not an absolute position in the prompt and not a training coordinate. All schema, input document and instruction tokens are read by base weights only in both training and inference.

**Why the assistant boundary is a natural choice [I].** It is the position that makes the mechanism well defined: the invocation equals the assistant generation prompt that the chat template already emits, it occurs at the end of every evaluation prompt, and it separates reading the input from writing the answer. It is one choice among several. **Hypothesis (not a finding):** activating the adapter earlier (for example at the start of the document to be fixed or modified, or at the start of the user turn) may let the adapter influence input processing, which Fix and Modify depend on (locating the field, comparing with the schema). R2 does not test this; every R2 result is conditional on one invocation position.

## 9. Full comparison versus R0, R1 and IBM June [V, `comparison.md`]

| metric (exact match, %) | June | R0 | R1 | R2 | R2-R1 pp | R2-R0 pp |
|---|---|---|---|---|---|---|
| hard-9 unweighted (primary) | 68.38 | 67.06 | 67.93 | **64.15** | -3.77 | -2.90 |
| all-21 row-weighted (450 rows) | 77.11 | 74.89 | 77.56 | 73.56 | -4.00 | -1.33 |
| all-21 unweighted | 81.31 | 79.78 | 80.39 | 77.09 | -3.30 | -2.69 |
| hard-9 row-weighted (260 rows) | 67.69 | 65.00 | 68.46 | 62.31 | -6.15 | -2.69 |
| Create hard-9 unweighted | 47.39 | 46.42 | 41.84 | 41.92 | +0.08 | -4.50 |
| Fix hard-9 unweighted | 77.18 | 74.40 | 78.27 | 73.51 | -4.76 | -0.89 |
| Modify hard-9 unweighted | 80.58 | 80.35 | 83.67 | 77.03 | -6.64 | -3.32 |

Correct rows of 450: R0 337, R1 349, R2 331. R2 is below R1 in all three families on all rows (Create -6, Fix -6, Modify -6 net rows) and below June by 4.23 pp on hard-9. Context from the June files (hard-9 exact match recomputed from `original_training/reference/`): June LoRA 68.38, June aLoRA 63.86, base model 54.50. The June aLoRA-versus-LoRA gap on 3K data (-4.5 pp) has the same sign as R2 minus R1 (-3.77 pp), but the June pair differs in rank, modules, epochs, batch, weight decay, seed, checkpoint selection and data size, so the two comparisons are not pooled and the June pair is not evidence about activation alone.

## 10. Statistical analysis [V]

- Primary: hard-9 unweighted R2 minus R1 = -3.77 pp, paired bootstrap (seed 0, 10,000 resamples within task) 95% interval [-7.99, +0.30]; the interval includes zero, so the primary comparison is **not significant**.
- All-21 row-weighted: -4.00 pp, [-7.11, -1.11]; paired outcomes 313 both correct, 83 both wrong, 36 R1 only, 18 R2 only; exact two-sided sign test p = 0.0198 (secondary, uncorrected).
- Hard-9 families: Create +0.08 [-8.51, +8.73], Fix -4.76 [-12.90, +2.68], Modify -6.64 [-11.85, -2.13] (the Modify interval excludes zero; secondary, uncorrected).
- Supplementary stricter criterion (section 11): R2 minus R1 -4.67 pp all-21, paired bootstrap 95% [-7.78, -1.78]; -3.78 pp hard-9, [-7.95, +0.27] (includes zero, like the official primary interval); sign test p = 0.0046. Same resampling methodology and seed as the official comparison (the code path reproduces the official intervals); post hoc, secondary, uncorrected, test-set sampling only.
- Intervals reflect test-set sampling only; there is one training run per arm and LoRA initialisation was not seeded, so training-seed variability is unknown. All comparisons other than the primary are secondary, and a few p-values below 0.05 among many tests are not evidence of an effect.

## 11. Quantitative and qualitative error analysis (summary of `results/r2_error_analysis/REPORT.md`)

- **Failure mix [V].** Wrong rows by stage (R1 / R2): invalid JSON 27 / 19; schema-invalid 24 / 26; schema-valid wrong content 50 / 74. R2 produces fewer malformed outputs and more well-formed, schema-compliant but wrong outputs (more missing fields 61 vs 45, extra fields 52 vs 36, type mismatches 16 vs 8, collateral edits 14 vs 7).
- **Discordant rows.** 36 R1-only: 26 are schema-valid wrong content for R2, 6 schema-invalid, 4 invalid JSON; 28 are hard-9. 18 R2-only: 8 are R1 invalid JSON (6 brace-imbalanced), 3 schema-invalid, 7 wrong content. Fix/Github_hard (9 R1-only vs 1 R2-only), Modify/Github_hard (7 vs 1), Create/schemas (6 vs 2) carry most of the deficit; Modify/Kubernetes (+3 for R2) and Fix/Github_medium (+3) go the other way.
- **Truncation of generation [V].** At most one R2 row (Fix/Kubernetes #22, a repetition loop at the 2,048-token cap) and one R0 row reach the generation limit; no R1 output does. Generation truncation does not explain the invalid-JSON counts.
- **Size and length [exploratory, uncorrected].** Within Fix, input size, schema size, reference size and prompt length (collinear) are negatively associated with the paired outcome (rho -0.21 to -0.27, one test, Fix input characters, p = 0.0008, is below the nominal Bonferroni threshold 0.00125 for 40 tests, the next, p = 0.0017, is not, and the Fix features are collinear); other families show no consistent pattern; in the 36-versus-18 comparison only input leaf count separates the groups (median 43.5 vs 18, permutation p 0.019, exploratory). Prompt tokens (median 1,790 vs 1,458) do not separate them.
- **Qualitative reading of 22 selected rows [documented selection method].** R2's losses are mostly well-formed outputs with a swapped pair of values, a wrong near-identical field (attribute4format versus attribute10format), an unrequested change to an untouched field, a fabricated object (`need_ids`) or an omitted or misread detail from the description; R1's losses are mostly malformed or incomplete JSON of nearly the right length. Counterexamples to a size explanation exist in both directions (R2 loses small Create rows with 7 to 8 properties; R2 wins Kubernetes documents with 17.8k and 24.6k schema characters).
- **Exact-match leniency [V].** The official `exact_match` checks only the leaves of the reference (and schema compliance); extra output leaves are not penalised, and a Modify output that fails to delete a field can still be counted correct. Official successes with extra leaves: R0 7, R1 10, R2 13; all are schema-compliant, so the schema does not prohibit the additions, and the task prompts do not forbid additional properties. They are not treated as official errors. A supplementary stricter analysis (extra leaves or a missed requested change count as failures) gives 330 / 339 / 318 correct rows and the same R2 deficit; the official scores are unchanged.

## 12. Scientific interpretation, conclusions and limitations

**Evidence tiers and uncertainty.** (1) The pre-declared primary comparison (hard-9 unweighted, R2 minus R1 = -3.77 pp, [-7.99, +0.30]) is **not significant**. (2) The all-21 row-weighted difference (-4.00 pp, [-7.11, -1.11], sign test p = 0.0198) and the hard-9 Modify interval are **secondary** results without multiplicity correction. (3) The strict exact-match analysis (-4.67 pp all-21, bootstrap 95% [-7.78, -1.78]; -3.78 pp hard-9, [-7.95, +0.27]; sign test p = 0.0046) is **post hoc** and supplementary; the official scores are unchanged. (4) Error patterns are **observations** about outputs; the activation-placement account below is a **hypothesis** that R2 did not test (the invocation position was not varied). (5) All intervals and p-values quantify **test-set sampling only**; **training-run variability** is not measured (one run per arm, unseeded LoRA initialisation). (6) The June aLoRA column in section 4 is the **documented reconstruction recipe** (`train_alora.py` says it reproduces, with plain PEFT, a run made with an internal trainer), not verified code of the historical training run.

**Observed on this test set [V].** Under this single-seed, single-checkpoint comparison, R2 (aLoRA activated at the assistant boundary) scores 3.77 pp below R1 on the primary metric (not significant on its own) and 4.00 pp below on all 450 rows (secondary, uncorrected; interval excludes zero; sign test p = 0.0198); the deficit is spread over the three families and concentrated in Fix/Github_hard, Modify/Github_hard and Create/schemas; R2 fails less by malformed JSON and more by well-formed wrong content; the deficit persists under a stricter criterion; generation-limit truncation explains at most one row.

**Hypothesis [I, not tested].** Because aLoRA processes the schema, the input document and the instruction with base weights only, the adapter may have less leverage on how the input is read, which could matter more for Fix and Modify. The failure mix (wrong content in well-formed output, wrong target field, collateral edits) and the Fix size association are compatible with this, and so are other explanations, listed here without ranking:
1. **Training dynamics.** R2's validation loss is higher and was still declining at epoch 3; the schedule (3 epochs, lr 2e-4, tuned for LoRA) may suit aLoRA less well.
2. **Checkpoint selection.** Both arms use best validation loss, but R1's best was an earlier checkpoint; the validation set is 83% Modify and answer-token loss may not track exact match.
3. **Single-seed variance.** One run per arm with unseeded initialisation; the R1-versus-R0 difference (+2.7 pp all-21 rows) is of similar size to R2 versus R1, which shows what the test set cannot distinguish.
4. **Training truncation and effective supervision.** 24% of training rows give no signal in both arms (30% of Fix rows, 24% of Modify, 18% of Create); shared, so not a differential cause, but the interaction with aLoRA is untested.
5. **Dataset composition.** The data is dominated by short answers and Modify rows; aLoRA may be more sensitive to composition.
6. **Task sensitivity to adapter placement.** Fix and Modify depend on the input document; Create depends on a description given as text.
7. **Numerical or implementation path.** The masked in-place aLoRA path and dropout on adapted tokens only differ from standard LoRA (documented, not isolated).

**Not claimed.** That aLoRA is inferior in general; any result on JSONSchemaBench or other external data; any statement on latency, throughput or KV-cache efficiency; any causal attribution of the R2-versus-R1 difference to a single mechanism; the intent behind IBM's configuration.

**Limitations.** One training run per arm; unseeded LoRA initialisation; 450 test rows (small hard-9 tasks of 3 to 48 rows); several statistics are exploratory; the R2 training run's own status remains FAILED_VERIFICATION and is accepted via an aggregate, hash-bound retrospective record; R1's best step and loss are owner-reported [R]; generation stop reasons are not recorded.

## 13. Recommended next experiments (none has been started; no training or evaluation was run for this report)

| # | experiment | what it isolates | notes |
|---|---|---|---|
| 1 | JSONSchemaBench external evaluation of R0/R1/R2 | generalisation beyond this benchmark | external data; no claim exists yet |
| 2 | **IBM-June-shaped aLoRA on the frozen enlarged data: r=32, alpha=64, attention only (q,k,v,o), 20,971,520 trainable parameters** | a **combined** configuration: rank, module selection and parameter count change together with aLoRA relative to R2, so it answers "does the June aLoRA recipe on the enlarged data recover R1's quality" and does **not** isolate any single factor | keep the R1 recipe otherwise, or state every deviation (the June script also changes epochs, batch, weight decay, seed and checkpoint rule) |
| 3 | Isolated factors on the same data: rank 32 alone; attention-only modules alone; layer selection (for example upper layers only) | each factor separately, for LoRA and aLoRA | one change per run |
| 4 | Alternative aLoRA invocation positions (start of the input document, start of the user turn) | directly tests the earlier-activation hypothesis | needs an invocation that exists in training and evaluation prompts; new activation audit |
| 5 | Controlled increases in dataset complexity (long documents, larger schemas) | task sensitivity and the effective-supervision interaction | frozen train/test discipline |
| 6 | Multiple training seeds per arm and compute-matched comparisons (equal steps, tokens or parameters) | run-to-run variance and fairness of the budget | needed before any claim of a stable gap |

## Sources
Repository artifacts: `r2_results/` (local only: evaluation 25174979, retrospective record 25128435, pinned tokenizer files hash-checked against the record), `results/r2_vs_r1_vs_r0_vs_june/`, `results/r2_error_analysis/`, `results/r2_config_comparison/`, `original_training/scripts/*.py` and `original_training/reference/*.json`, `lm_eval_tasks/utils.py`, EXPERIMENTS.md, R2_ALORA_FEASIBILITY.md.
