# Benchson controlled experiments: R0, R1 and the R2 (aLoRA) plan

Fine-tuning `ibm-granite/granite-4.1-3b` with LoRA on the IBM Benchson JSON-generation benchmark, as a controlled reproduction and extension of IBM's June project. Every number below is taken from an artifact in this repository (linked per section). Where a value exists only on the BGU cluster it is marked *not in repo*.

## 1. Objective and overview

The goal is to reproduce IBM's June LoRA result under a frozen protocol, change one factor at a time, and later compare LoRA with Activated LoRA (aLoRA). Success is measured as Exact Match (EM) on the 450 original Benchson test rows (3 families x 150 rows, 21 tasks).

| Experiment | What changes | Status |
|---|---|---|
| **R0** | Baseline: original recipe, original 3K data | Trained, evaluated, frozen |
| **R1** | Scale only: 6,945-row data file (original 3K + new rows), same recipe | Trained, evaluated, paired analysis done |
| **R2** | aLoRA instead of LoRA, on R1 data | Feasibility audit done (CONDITIONAL-GO); CPU check PASSED (25099573); bounded GPU smoke PASSED (25100700, 29/29 checks); CPU gate PASSED (25101388, including re-verification of the smoke run's lm-eval activation probe); **full training job 25101417 submitted, completion not verified**; evaluation pipeline and batch-8 activation probe implemented and tested locally; no R2 evaluation or result exists **[Superseded 2026-12-07: R2 was evaluated (job 25174979) and closed; see section 11 and R2_RESEARCH_REPORT.md.]** |

## 2. Configurations

Both runs execute the unmodified `original_training/scripts/train_lora.py` (sha256 `da2fb654291706e590a86e7074350b412cc19b442dfd13b0e728858a31845154`) through thin wrappers. Only the data file differs.

| Item | R0 | R1 |
|---|---|---|
| Base model | `ibm-granite/granite-4.1-3b`, revision `c0650403e44e78ec0262dab1c90914c65b196c4e`, bf16 | same |
| LoRA | r 16, alpha 32, dropout 0.05, targets q,k,v,o,gate,up,down; 31,129,600 trainable of 3,433,966,080 | same |
| Optimizer / schedule | `adamw_torch`, LR 2e-4 cosine, warmup 5%, weight decay 0, batch 2 x grad-accum 8 = 16, max length 2048, 3 epochs, seed 42 | same |
| Loss | on the assistant answer only (prompt masked) | same |
| Training job | 24563938 | 25046669 |
| Evaluation job | 25042347 | 25052023 |

R1 differs from R0 in data size and, as a direct consequence, in optimizer steps. Evaluation is identical for both: lm-eval 0.4.10, chat template, greedy decoding, 0-shot, max 2048 new tokens, batch size 8, bf16, all 450 test rows. Sources: [R0_BASELINE_REPORT.md](R0_BASELINE_REPORT.md), [R0_FROZEN_BASELINE.md](R0_FROZEN_BASELINE.md), [R1_PLAN.md](R1_PLAN.md).

## 3. Data and training steps

| | R0 | R1 |
|---|---|---|
| Data file rows | 3,000 (original) | 6,945 (2,700 R0 train rows + 3,550 new train rows + 695 validation) |
| Train / validation | 2,700 / 300 | 6,250 / 695 |
| Train by family | create 1000, fix 1000, modify 700 | create 2,276, fix 2,220 (as in `data_composition`), modify 1,754 (see note) |
| Validation | 300 modify rows only | 695 rows, 83% modify (579) plus 58 create and 58 fix |
| Optimizer steps | 507 (169 per epoch) | 1,173 (391 per epoch) |
| Test | 450 rows, identical | 450 rows, identical |

Note on R1 family counts: only the totals (6,250 / 695), the R0 composition (1000/1000/700) and the create share (1,000 to 2,276 rows) are quoted verbatim in the repository reports; for the exact per-family R1 breakdown use [`results/r1_error_analysis/data_composition.json`](results/r1_error_analysis/data_composition.json).

Key data facts ([R1_PLAN.md](R1_PLAN.md), [error analysis section 5](results/r1_error_analysis/REPORT.md)):
- The 7,000-row release was filtered by 55 duplicate rows (excluded, documented).
- R0 validation is modify-only, so **validation loss is not comparable between R0 and R1**; comparability comes from the test evaluation.
- The added rows are smaller and simpler than R0's rows and than the test set (for create: schema 2,176 vs 4,096 characters on average).
- The R1 split was built deterministically (seed 0) with no schema shared between train and validation inside a task.

## 4. Results (Exact Match on 450 test rows)

Two aggregates are reported and must not be confused. The **hard-9 headline** is the unweighted mean of the nine hard tasks (Github_medium, Github_hard, schemas, in each of create/fix/modify); it is the metric used in IBM's June README. **All-21 row-weighted** is plain accuracy over all 450 rows.

| Metric | June | R0 | R1 | R1 - R0 (pp) | R1 - June (pp) |
|---|---|---|---|---|---|
| **Hard-9 unweighted mean (headline)** | 68.38 | 67.06 | 67.93 | +0.87 | -0.46 |
| **All-21 row-weighted (450 rows)** | 77.11 | 74.89 | 77.56 | +2.67 | +0.44 |
| Correct rows out of 450 | 347 | 337 | 349 | +12 | +2 |
| All-21 unweighted mean | 81.31 | 79.78 | 80.39 | +0.61 | -0.92 |
| Hard-9 row-weighted (260 rows) | 67.69 | 65.00 | 68.46 | +3.46 | +0.77 |

By family (hard-9 unweighted / all-21 row-weighted, in %):

| Family | June | R0 | R1 |
|---|---|---|---|
| Create | 47.39 / 58.67 | 46.42 / 58.00 | 41.84 / 56.00 |
| Fix | 77.18 / 82.00 | 74.40 / 76.67 | 78.27 / 83.33 |
| Modify | 80.58 / 90.67 | 80.35 / 90.00 | 83.67 / 93.33 |

R0 is a statistically consistent, not identical, reproduction of June. Per-task counts: [`results/r1_vs_r0_vs_june/comparison.md`](results/r1_vs_r0_vs_june/comparison.md), [`per_task.csv`](results/r1_vs_r0_vs_june/per_task.csv), [`r1_vs_r0_vs_june.json`](results/r1_vs_r0_vs_june/r1_vs_r0_vs_june.json); R0 vs June in [R0_VS_JUNE_COMPARISON.md](R0_VS_JUNE_COMPARISON.md).

## 5. Statistical findings

Row-level pairing of R1 against R0 (identical documents, prompts and targets verified):

| | rows |
|---|---|
| Both correct | 315 |
| Only R1 correct | 34 |
| Only R0 correct | 22 |
| Both wrong | 79 |

- Exact two-sided sign test on the 34 vs 22 discordant rows: **p = 0.1409**. The overall R1 gain is not statistically significant.
- Per family sign tests: create p = 0.648 (net -3), fix p = 0.052 (net +10), modify p = 0.302 (net +5).
- Paired bootstrap of R1 - R0 on the nine hard tasks (test-set sampling noise only, not run-to-run variance):

| Metric | median (pp) | 95% interval (pp) | P(R1 > R0) |
|---|---|---|---|
| Hard-9 mean | +0.90 | [-3.71, +5.40] | 0.650 |
| Create | -4.47 | [-12.53, +2.86] | 0.117 |
| Fix | +3.87 | [-6.15, +13.89] | 0.776 |
| Modify | +3.32 | [-1.90, +8.79] | 0.882 |

All intervals contain zero.

## 6. Create / Fix / Modify findings

From the [paired error analysis](results/r1_error_analysis/REPORT.md) (its claims are labelled verified, inferred or unavailable; the explanations H1-H5 there are untested hypotheses):

- **Create (-3 rows of 150).** R1 does not produce more invalid or schema-invalid JSON; the extra failures are schema-valid but semantically wrong (28 to 33). Regressions are mostly dropped optional fields and small value paraphrases. The drop is a loss in the two hard GitHub tiers (net -5 rows) partly offset by `schemas` (net +3). No tier difference reaches p < 0.05.
- **Fix (+10 rows).** Failures fall at every stage (invalid JSON 12 to 8, schema-invalid 9 to 5). Most of the gain is `Github_hard` (30 to 39 correct). Failures where the required edit is not made stay at 15, so R1 mainly removes syntax and schema breakage.
- **Modify (+5 rows).** The best family; counts are small (5 vs 10 discordant rows). Four of R1's five regressions are invalid JSON.

## 7. Limitations

- **Single run per arm.** No seeds were repeated, so run-to-run variance is unknown; differences of a few rows cannot be separated from noise.
- **Training-step confounding.** R1 has 2.3x the data and 2.3x the optimizer steps (507 to 1,173). Any effect cannot be assigned to data size rather than compute. A step-matched or data-matched control has not been run.
- **Train/evaluation prompt-format mismatch.** Training rows contain system, user and assistant roles; the evaluation prompt folds the system text into a single user message. This is inherited from June, present in R0 and R1, and not introduced by aLoRA. The README claim that training and evaluation prompts match exactly is not literally true at the role level (see [R2 audit, R5](R2_ALORA_FEASIBILITY.md)).
- **Different validation sets.** R0 and R1 validation losses are not comparable.
- **Data composition shift.** New rows are shorter and simpler; new modify rows add tier coverage R0 lacked (`schemas`, Snowplow), mixing scale with coverage.
- **Truncation.** At 2,048 tokens a share of rows (roughly 18-27% of create rows in the token analysis) has no supervised target token.
- **Unverifiable offline.** Two `create_schemas` documents use remote `$ref` schemas; their stored metric values were used.
- **Not in repo.** The R1 training manifest, eval loss history and adapter hashes live on BGU only.

## 8. R2: Activated LoRA status

- **Completed:** the feasibility and design audit, [R2_ALORA_FEASIBILITY.md](R2_ALORA_FEASIBILITY.md), verdict **CONDITIONAL-GO**. It finds no blocking incompatibility in PEFT 0.19.1 (aLoRA keeps the LoRA tensors and adds `alora_invocation_tokens`; the planned invocation sequence is `[100264, 78191, 100265]`, the existing assistant header).
- **Verified on BGU (CPU, read-only):** the check ([script](scripts/r2_alora_cpu_check.py), [sbatch](slurm/r2_alora_cpu_check.sbatch), [tests](tests/test_r2_alora_cpu_check.py); 24 local tests pass with a mock tokenizer) ran as Slurm job 25099573, COMPLETED with exit 0, verdict **PASS**. It confirmed against the real tokenizer and PEFT 0.19.1 that the activation sequence `[100264, 78191, 100265]` is correct, that all 450 evaluation prompts contain exactly one activation sequence at the end, and that all 6,945 R1 examples were checked (4,750 of the 6,250 training rows keep supervised tokens after truncation, 1,500 keep none, matching R1; R1 label masking verified). The job's `summary.json` stays on BGU and is not part of this repository.
- **Limits of that result:** it is a tokenizer/offset/architecture check only. It does not show that aLoRA activates in a real forward pass or in `generate`.
- **Verified (BGU, 2026-12-03):** bounded GPU smoke job 25100700 (54 train / 6 validation rows taken from the frozen R1 inputs, no overrides): COMPLETED, exit 0, no warnings, 29/29 checks, aLoRA offsets verified on every real forward pass, 560 adapter tensors identical across memory, disk and reload, 362 frozen base tensors and 2 buffers identical. Earlier smoke attempts (25099974, 25100223) failed only S02; the cause was Accelerate's bf16-autocast `forward` wrapper on the Trainer's model instance, not a serialization fault, and S02 now compares both models in the same plain regime (tolerance unchanged). Details: [R2_ALORA_FEASIBILITY.md](R2_ALORA_FEASIBILITY.md) section 12.
- **Precision, stated exactly:** base-model parameters are BF16 and adapter weights are FP32. During training Accelerate's autocast changes the numerical execution of the adapter branch; plain inference (lm-eval) has no autocast. Plain inference does not mean the whole model runs in FP32. This train/evaluation difference exists in R0 and R1 as well and is not specific to aLoRA.
- **Prepared, not run:** the full R2 training pipeline ([r2_full.py](scripts/r2_full.py), [r2_trainer.py](scripts/r2_trainer.py), [run_r2.py](scripts/run_r2.py), [r2_train.sbatch](slurm/r2_train.sbatch), [r2_gate_cpu.sbatch](slurm/r2_gate_cpu.sbatch)). It trains on the frozen R1 inputs (6,250 / 695 rows, 1,173 steps) with `alora_invocation_tokens=[100264, 78191, 100265]` as the only intended change, and refuses to start unless a gate passes: CPU check PASS, smoke run COMPLETED with every check passing and unchanged scripts, and the lm-eval activation probe of that same smoke run PASS (re-checked from its raw summary). The CPU gate 25101388 passed and full training job 25101417 was submitted (last reported state PENDING); **its completion has not been verified and nothing has been evaluated.**
- **Evaluation pipeline prepared, not run:** [eval_r2_plan.py](scripts/eval_r2_plan.py), [eval_r2_preflight.py](scripts/eval_r2_preflight.py), [run_eval_r2.py](scripts/run_eval_r2.py), [r2_lm_eval_entry.py](scripts/r2_lm_eval_entry.py), [compare_r2.py](scripts/compare_r2.py), [eval_r2_prepare_cpu.sbatch](slurm/eval_r2_prepare_cpu.sbatch), [eval_r2.sbatch](slurm/eval_r2.sbatch). It applies the unchanged R0/R1 protocol (450 test rows, 21 tasks, lm-eval 0.4.10, zero-shot, greedy, 2048 new tokens, batch 8) to the final adapter of full training job 25101417 and refuses unless that run is a clean COMPLETED run with all checks passing. Results go only to `eval_runs_r2/`. lm-eval runs through an entry point that counts the offsets PEFT passes to the aLoRA variant; the run fails unless every prefill row (450 x 280 modules) and every decode step carried offsets [3]. Because batch size 8 (left padding, partial last batch, possible request handling by lm-eval) was only exercised at batch size 1 in the smoke, the GPU preflight now also runs a bounded batch-8 activation probe ([r2_eval_batch_probe.py](scripts/r2_eval_batch_probe.py): 42 documents, observed run vs plain run vs base-model control, fault injection) and the full evaluation is refused without a PASS probe of the same adapter; an additive strict gate ([r2_gate_strict.py](scripts/r2_gate_strict.py)) requires T07/T08 by identifier. Both are implemented and tested locally only; the probe has not run. `compare_r2.py` reuses `compare_r1.py`'s aggregates, sign test and paired bootstrap for R2 vs R1 (primary, hard-9 unweighted), R2 vs R0 and R2 vs June (aggregates only). No R2 result exists yet.
- **Job 25101417 (2026-12-04):** training finished (1,173 steps, adapter saved) but status is FAILED_VERIFICATION: the single failed essential check R2T05 applied an unconditional "any row without an activation offset fails" clause, which contradicts the verified per-forward rule (rows whose invocation is truncated away have no supervised token). Aggregate counters reconcile exactly with the frozen inputs (R2_ALORA_FEASIBILITY.md 12.5). Historical artifacts are unchanged; a separate CPU retrospective verification ([r2_retro_verify.py](scripts/r2_retro_verify.py)) is prepared, **not yet run**, and the evaluation gate accepts the run only with its record. Aggregate evidence only; no individual historical forward pass is reconstructed. R2 is not evaluated.
- Remaining conditions: runtime verification (training completion, batch-8 probe on the final adapter, the full evaluation and its activation audit; see [BENCHSON_RESEARCH_STATUS_2026-12-03.md](BENCHSON_RESEARCH_STATUS_2026-12-03.md) section 7), a noise-floor plan, and treating the prompt-format mismatch as a stated limitation. The R2-specific evaluation guards are implemented (the R0/R1 guards deliberately reject aLoRA adapters).

## 9. Index of artifacts

| Topic | Files |
|---|---|
| R0 | [R0_BASELINE_REPORT.md](R0_BASELINE_REPORT.md), [R0_FROZEN_BASELINE.md](R0_FROZEN_BASELINE.md), [R0_VS_JUNE_COMPARISON.md](R0_VS_JUNE_COMPARISON.md), [manifests/r0_frozen_baseline.json](manifests/r0_frozen_baseline.json) |
| R1 | [R1_PLAN.md](R1_PLAN.md), [scripts/r1_plan.py](scripts/r1_plan.py), [scripts/run_r1.py](scripts/run_r1.py), [slurm/r1_train.sbatch](slurm/r1_train.sbatch), [slurm/eval_r1.sbatch](slurm/eval_r1.sbatch) |
| Comparison | [scripts/compare_r1.py](scripts/compare_r1.py), [results/r1_vs_r0_vs_june/](results/r1_vs_r0_vs_june/) |
| Error analysis | [results/r1_error_analysis/REPORT.md](results/r1_error_analysis/REPORT.md), [scripts/analyze_r1_errors.py](scripts/analyze_r1_errors.py), [scripts/analyze_r1_data.py](scripts/analyze_r1_data.py) |
| Evaluation artifacts guide (R0/R1 full outputs, paired Human Validation dataset, evaluator limitations; uploaded to the private organization dataset `benchson-research/benchson-data-experiments`; see section 9 of the guide) | [EVALUATION_ARTIFACTS_GUIDE.md](EVALUATION_ARTIFACTS_GUIDE.md), [scripts/build_eval_publication.py](scripts/build_eval_publication.py) |
| R2 | [R2_ALORA_FEASIBILITY.md](R2_ALORA_FEASIBILITY.md), [scripts/r2_alora_cpu_check.py](scripts/r2_alora_cpu_check.py), [scripts/run_r2_smoke.py](scripts/run_r2_smoke.py), [scripts/run_r2.py](scripts/run_r2.py), [scripts/r2_gate_strict.py](scripts/r2_gate_strict.py), [scripts/run_eval_r2.py](scripts/run_eval_r2.py), [scripts/r2_eval_batch_probe.py](scripts/r2_eval_batch_probe.py), [scripts/compare_r2.py](scripts/compare_r2.py), [tests/test_r2_full.py](tests/test_r2_full.py), [tests/test_eval_r2.py](tests/test_eval_r2.py), [tests/test_r2_smoke.py](tests/test_r2_smoke.py); status: [BENCHSON_RESEARCH_STATUS_2026-12-03.md](BENCHSON_RESEARCH_STATUS_2026-12-03.md) |
| Tests | [test_r1_plan](tests/test_r1_plan.py), [test_eval_r1](tests/test_eval_r1.py), [test_r1_smoke](tests/test_r1_smoke.py), [test_r1_error_analysis](tests/test_r1_error_analysis.py), [test_r2_alora_cpu_check](tests/test_r2_alora_cpu_check.py), [test_r0_baseline_artifacts](tests/test_r0_baseline_artifacts.py) |

## 10. Reproduction

Verified software (R0 training log, `r0_results/r0-24563938-r0/`): torch 2.9.1+cu128, transformers 5.9.0, peft 0.19.1, accelerate 1.16.0, Python 3.13.18, NVIDIA RTX PRO 6000 Blackwell Max-Q; tokenizers 0.22.2 recorded in [`results/token_analysis/token_stats.json`](results/token_analysis/token_stats.json); evaluation with lm-eval 0.4.10. Model: `ibm-granite/granite-4.1-3b` at revision `c0650403e44e78ec0262dab1c90914c65b196c4e` (offline from the local Hugging Face cache). R0 training data sha256 `7f1e9a8cfff24ea75b14e42dca668ba35b1c5b66bee12fdd345091287472b945`; R0 adapter `adapter_model.safetensors` sha256 `09c1a1c4df847133178598baddb9436800a45500753be1548be276861ad05c6e`.

Local checks (no GPU, no network; torch-dependent tests skip without torch). Run from `controlled_experiment/`:

```bash
python3 -m unittest tests.test_r1_plan tests.test_eval_r1 tests.test_r1_smoke tests.test_r2_smoke tests.test_r2_full tests.test_eval_r2 \
    tests.test_r1_error_analysis tests.test_r2_alora_cpu_check
python3 scripts/compare_r1.py --help
python3 scripts/analyze_r1_errors.py --help
```

Cluster workflow (BGU, Slurm; see [EVAL_BGU_SETUP_GUIDE.md](EVAL_BGU_SETUP_GUIDE.md) and the header of each sbatch file): CPU preflight, then `slurm/r1_train.sbatch` (GPU) and `slurm/eval_r1.sbatch`. Large artifacts (adapters, full predictions, run logs) are intentionally not in the repository.

## 11. R2 closed: evaluation and error analysis (update 2026-12-07)

R2 (aLoRA, activation at the assistant-response boundary, on the frozen R1 data) was evaluated: job 25174979, COMPLETED, exit 0, 52 min 16 s, after the retrospective verification (25128435 PASS, recheck 25128497 PASS), CPU prep 25128534 and GPU preflight 25128555 (all PASS) [R, job states]. Earlier failed attempts are preserved unchanged (R2T00 required-check list, job 25127985; SubprocessShim `STDOUT`, job 25129450).

| exact match | R0 | R1 | R2 | R2-R1 |
|---|---|---|---|---|
| hard-9 unweighted (primary) | 67.06 | 67.93 | 64.15 | -3.77 pp, 95% [-7.99, +0.30], not significant |
| all-21 row-weighted | 74.89 | 77.56 | 73.56 | -4.00 pp, [-7.11, -1.11], sign test p = 0.0198 |

Paired (R2 vs R1): both correct 313, both wrong 83, R1 only 36, R2 only 18. Hard-9 families: Create +0.08, Fix -4.76, Modify -6.64 pp (secondary, uncorrected). All recomputed from the predictions [V]; intervals reflect test-set sampling, not training-seed variability.

Error analysis (`scripts/analyze_r2_errors.py`, `results/r2_error_analysis/`): R2 has fewer invalid-JSON outputs (19 vs 27) and more schema-valid wrong-content outputs (74 vs 50); the deficit is concentrated in Fix/Github_hard, Modify/Github_hard and Create/schemas; a supplementary stricter criterion (not the official metric) gives the same deficit (-4.67 pp all-21). Official `exact_match` checks only reference leaves; extra output leaves are not penalised (R0 7, R1 10, R2 13 official successes carry them; the schema does not prohibit them). Effective supervision (6,250 train rows: 4,750 supervised; Create 82.4%, Fix 69.7%, Modify 75.7%) is shared by R1 and R2 and is not a demonstrated cause of the difference.

Configuration comparison (`scripts/r2_config_comparison.py`, `results/r2_config_comparison/`): IBM June LoRA r16/alpha32, 7 modules, 31,129,600 parameters, best checkpoint; IBM June aLoRA (documented reproduction script, not verified June code) r32/alpha64, q/k/v/o only, **20,971,520 parameters** (67.4%; doubling the rank does not compensate for dropping the MLP modules), last checkpoint, same invocation ids `[100264, 78191, 100265]` as R2. R2 is a controlled LoRA-versus-aLoRA comparison on the enlarged data, **not a reproduction of the June aLoRA recipe**. June 3K Hard-9: LoRA 68.38, aLoRA 63.86, base 54.50 [V from `original_training/reference`].

Interpretation (hypothesis only): activation at the assistant boundary may limit adapter involvement in input processing; alternatives (training dynamics, checkpoint selection, single-seed variance, shared training truncation, dataset composition, task sensitivity, numerical path) are not excluded. No claim about aLoRA in general, JSONSchemaBench, latency, throughput or KV-cache efficiency.

Open items (none started): JSONSchemaBench external generalisation; IBM-shaped aLoRA (r32, alpha64, attention-only) on the frozen enlarged data as a combined-configuration comparison; isolated module selection, rank and layer selection; alternative aLoRA invocation positions; controlled increases in dataset complexity; multiple training seeds and compute-controlled experiments. Comparison tables (publication copy, private paths removed, numbers identical to the raw output): [results/r2_vs_r1_vs_r0_vs_june/comparison.md](results/r2_vs_r1_vs_r0_vs_june/comparison.md) and the JSON next to it (`scripts/sanitize_comparison_json.py`). Verification evidence: [results/r2_verification_evidence/](results/r2_verification_evidence/README.md) (original record byte-identical, sha256 88b95fd4...; separate derived summary, not a certificate). Strict-criterion bootstrap (post hoc, secondary, same method and seed as the official comparison): all-21 -4.67 pp [-7.78, -1.78], hard-9 -3.78 pp [-7.95, +0.27]. Report: [R2_RESEARCH_REPORT.md](R2_RESEARCH_REPORT.md); tests: [test_r2_error_analysis](tests/test_r2_error_analysis.py).
