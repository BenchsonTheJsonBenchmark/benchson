# R0 baseline report: original recipe on the original 3K data, LoRA on granite-4.1-3b

Evidence labels: **[V]** verified from a file in this repository (named in the line), **[I]** inference, **[U]** not verifiable from the repository.
Every number below is read from the files under `r0_results/` and `controlled_experiment/manifests/r0_frozen_baseline.json`; the aggregates were also recomputed from the per-task k/n counts (section 3). Status: **the R0 baseline is verified and frozen.**

## 1. Summary

- R0 reproduces IBM's June LoRA run: same recipe, split, LoRA shape and evaluation protocol (the June data file is the same per June's README; no June data hash exists [U]). Training job `24563938` (COMPLETED, 18/18 essential checks), evaluation job `25042347` (COMPLETED, 30/30 checks, independent offline re-verification verdict **VERIFIED**).
- Hard unweighted Exact Match (9 hard tasks): **R0 0.6706** vs **June 0.6838** (difference -0.0133). All-21 row-weighted: **R0 0.7489** vs **June 0.7711** (difference -0.0222).
- R0 is slightly below June, but the difference is within test-set sampling noise (95% interval of the hard-mean difference -0.1248 to +0.0987, which contains 0) and one run per side cannot separate training-run variance from it. R0 is therefore a **statistically consistent, not identical, reproduction**. It is the frozen reference for later experiments.

## 2. Training (job 24563938)

| Item | Value |
|---|---|
| Base model | `ibm-granite/granite-4.1-3b` at revision `c0650403e44e78ec0262dab1c90914c65b196c4e` (loaded from the local snapshot of that revision) |
| Data | original 3K render `r0_train_3000.jsonl`, sha256 `7f1e9a8cfff24ea75b14e42dca668ba35b1c5b66bee12fdd345091287472b945` |
| Split (original `train_lora.py`, no shuffle) | first 2700 rows train (create 1000, fix 1000, modify 700), last 300 rows validation (all modify) |
| Steps / epochs | 507 optimizer steps, 3 epochs |
| Batch | 2 x gradient accumulation 8 = 16, max length 2048, bf16 |
| Optimizer / schedule | `adamw_torch` (set explicitly), LR 0.0002 cosine, warmup 0.05, weight decay 0.0, grad clip 1.0, betas 0.9/0.999, seed 42 |
| LoRA | r 16, alpha 32, dropout 0.05, targets down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj; 31,129,600 trainable of 3,433,966,080 parameters; init not seeded |
| Validation loss per epoch | 0.006206, 0.001966, 0.001956; best checkpoint = `checkpoint-507` (epoch 3), metric 0.001956 |
| Runtime / memory | train runtime 2129 s; peak allocated 36.7 GiB; NVIDIA RTX PRO 6000 Blackwell Max-Q |
| Software | torch 2.9.1+cu128, transformers 5.9.0, peft 0.19.1, accelerate 1.16.0, Python 3.13.18 |
| Zero-target loss correction | 0 substitutions, 0 of 114 evaluation batches empty (R0 is numerically the plain Trainer) |
| Original script | `train_lora.py` unmodified, sha256 `da2fb654291706e590a86e7074350b412cc19b442dfd13b0e728858a31845154` |

[V] sources: `r0_results/r0-24563938-r0/` (status, checks, observations, run_metadata, wrapper_report, r0_manifest) and the frozen manifest. Detailed training dynamics and the comparison with June's training log: `R0_VS_JUNE_COMPARISON.md`.

### Provenance of the training input
The manifest lives next to the training input on BGU, not in the run directory: `~/ibm-benchson/r0_smoke/r0_inputs_v2/r0_manifest.json`, sha256 `9adafeb98a4d9da59e9150ad6304cd7284cec66302d71c38061763cf75ff85cc`. `freeze_r0_baseline.py` resolves it from the input path recorded by the job and verifies it against the job's recorded hashes (manifest hash, data hash, data file name, recomputed sha256 of the input file, original script hash, sizes and steps); all 7 checks passed [V].

## 3. Evaluation (job 25042347)

- Protocol (identical to June's v2 evaluation, checked by the verifier): lm-eval 0.4.10, `hf` model, `pretrained=ibm-granite/granite-4.1-3b`, pinned revision, `peft=` the R0 adapter, task group `benchson_tiers`, chat template applied (sha256 equal to June's), greedy decoding, max 2048 new tokens, 0-shot, batch size 8, bf16, `cuda:0`, all 450 Test rows, 21 tasks. [V] `eval_command.json`.
- Adapter evaluated: `adapter_model.safetensors` sha256 `09c1a1c4df847133178598baddb9436800a45500753be1548be276861ad05c6e`; unchanged by the evaluation (hashes before = after) [V].
- Verification: 30 checks, 0 essential failures, 0 warnings; the Test task hashes equal June's for all 21 tasks, i.e. the same test documents, rendered prompts and targets [V] `eval_status.json`, `eval-r0-25042347-r0.reverify.json`. Wall time 1554 s.
- Hashes recorded (not committed, left on BGU): `predictions.jsonl` `faa9f8a512b2791975afb410f579f9c174944ba0f824e962ffd7ae9f5b662c9b`, `lm_eval.log` `6e406e7efb79ef217de0daa15b82a5c123bf67ee35ae73b82f3e4bf8e3d45f7c`, plus one sha256 per lm-eval results/samples file in the manifest (`lm_eval_out_sha256`).

### Results

| Metric | June | R0 | Difference |
|---|---|---|---|
| **Hard unweighted mean (9 hard tasks)** | 0.6838 | 0.6706 | -0.0133 |
| create (unweighted) | 0.4739 | 0.4642 | -0.0097 |
| fix (unweighted) | 0.7718 | 0.7440 | -0.0278 |
| modify (unweighted) | 0.8058 | 0.8035 | -0.0023 |
| Hard row-weighted (260 rows) | 0.6769 | 0.6500 | -0.0269 |
| **All-21 row-weighted (450 rows)** | 0.7711 | 0.7489 | -0.0222 |

Correct answers over all 450 rows: June 347, R0 337. The hard tasks are the 9 tasks the benchmark treats as hard (Github_hard, Github_medium and `schemas` in each family).

### Per task (counts of correct rows; June counts from `results_v2.json`)

| Family | Tier | Hard | n | June k | R0 k | June EM | R0 EM | Diff |
|---|---|---|---|---|---|---|---|---|
| create | Github_easy | no | 14 | 13 | 13 | 0.9286 | 0.9286 | +0.0000 |
| create | Github_hard | yes | 33 | 15 | 14 | 0.4545 | 0.4242 | -0.0303 |
| create | Github_medium | yes | 20 | 13 | 14 | 0.6500 | 0.7000 | +0.0500 |
| create | Glaiveai2K | no | 13 | 13 | 13 | 1.0000 | 1.0000 | +0.0000 |
| create | Kubernetes | no | 23 | 16 | 17 | 0.6957 | 0.7391 | +0.0435 |
| create | Snowplow | no | 6 | 5 | 5 | 0.8333 | 0.8333 | +0.0000 |
| create | schemas | yes | 41 | 13 | 11 | 0.3171 | 0.2683 | -0.0488 |
| fix | Github_easy | no | 14 | 13 | 13 | 0.9286 | 0.9286 | +0.0000 |
| fix | Github_hard | yes | 48 | 34 | 30 | 0.7083 | 0.6250 | -0.0833 |
| fix | Github_medium | yes | 28 | 24 | 24 | 0.8571 | 0.8571 | +0.0000 |
| fix | Glaiveai2K | no | 15 | 14 | 14 | 0.9333 | 0.9333 | +0.0000 |
| fix | Kubernetes | no | 25 | 22 | 19 | 0.8800 | 0.7600 | -0.1200 |
| fix | Snowplow | no | 8 | 7 | 6 | 0.8750 | 0.7500 | -0.1250 |
| fix | schemas | yes | 12 | 9 | 9 | 0.7500 | 0.7500 | +0.0000 |
| modify | Github_easy | no | 14 | 13 | 13 | 0.9286 | 0.9286 | +0.0000 |
| modify | Github_hard | yes | 47 | 42 | 40 | 0.8936 | 0.8511 | -0.0426 |
| modify | Github_medium | yes | 28 | 24 | 25 | 0.8571 | 0.8929 | +0.0357 |
| modify | Glaiveai2K | no | 15 | 15 | 15 | 1.0000 | 1.0000 | +0.0000 |
| modify | Kubernetes | no | 36 | 33 | 33 | 0.9167 | 0.9167 | +0.0000 |
| modify | Snowplow | no | 7 | 7 | 7 | 1.0000 | 1.0000 | +0.0000 |
| modify | schemas | yes | 3 | 2 | 2 | 0.6667 | 0.6667 | +0.0000 |

9 of 21 tasks differ, each by 1 to 4 rows (create_Github_hard: 15 to 14; create_Github_medium: 13 to 14; create_Kubernetes: 16 to 17; create_schemas: 13 to 11; fix_Github_hard: 34 to 30; fix_Kubernetes: 22 to 19; fix_Snowplow: 7 to 6; modify_Github_hard: 42 to 40; modify_Github_medium: 24 to 25); the other 12 are identical. Tasks have 3 to 48 rows, so single-task differences are not interpretable on their own.

### Is the difference noise?
The verifier's bootstrap (test-set sampling noise only: R0 rows resampled, June modelled as Bernoulli(k/n) per row, 10,000 draws, unpaired) gives for the R0 minus June difference: hard mean median -0.0133, 95% interval [-0.1248, +0.0987], P(R0 above June) 0.41; create [-0.1513, +0.1317], fix [-0.1726, +0.1181], modify [-0.2622, +0.2557]. Every interval contains 0. This interval does not include run-to-run (initialisation, hardware, software) variance, so it understates the true uncertainty [V] `eval_comparison_vs_june_v2.json`.

## 4. Comparison with IBM June

- Same: split, recipe, hyperparameters and step count, LoRA shape (parameter counts equal), evaluation protocol and Test documents (task hashes equal) [V].
- Different [V]: software stack (torch 2.9.1 / transformers 5.9.0 / RTX PRO 6000 vs June's A100 80GB / torch 2.6.0); explicit `adamw_torch` in R0 (June's kernel is not recorded); unseeded LoRA initialisation in both; R0 validation loss at epochs 2 and 3 is 8.5% and 6.0% lower than June's; training time 25% shorter (details in `R0_VS_JUNE_COMPARISON.md`).
- Outcome: R0 is a faithful reproduction of the training procedure and a result consistent with June within sampling noise, with a small non-significant shortfall. It is not a bit-for-bit reproduction.

## 5. Reproducibility

- Code: `controlled_experiment/scripts/{run_r0.py, r0_preflight.py, r0_plan.py, r0_trainer.py, run_train_lora.py, zero_safe_*.py}` with `slurm/r0_train.sbatch`; evaluation `scripts/{run_eval_r0.py, eval_r0_plan.py, eval_r0_preflight.py, verify_eval_run.py}` with `slurm/eval_r0.sbatch`; freeze `scripts/freeze_r0_baseline.py`; protocol and setup in `EVAL_R0_PROTOCOL.md`, `EVAL_BGU_SETUP_GUIDE.md`.
- Tests: `controlled_experiment/tests/test_*.py` (R0 plan, evaluation plan, freeze script, zero-safe core, splits, token analysis; the torch tests run on BGU only).
- Frozen record: `controlled_experiment/manifests/r0_frozen_baseline.json` (sha256 of every run file, the adapter, checkpoints, evaluation files, June reference files, TrainingArguments, LoRA and optimizer facts, job ids). Small run artifacts: `r0_results/r0-24563938-r0/` (training) and `r0_results/eval-25042347/` (evaluation).
- Weights, checkpoints, `predictions.jsonl` and lm-eval samples are not in the repository; they remain on BGU under `~/ibm-benchson/r0_runs/r0-24563938-r0/` and `~/ibm-benchson/eval_runs/eval-r0-25042347-r0/`, identified by the hashes above.
- Not bit-reproducible: LoRA initialisation is unseeded and the software stack differs from June. A rerun should be expected to differ by sampling-level amounts.

## 6. Limitations

1. One run per side: training-run variance is unmeasured (needs further R0 seeds).
2. Small tiers: tasks have 3 to 48 rows, so per-task differences of 1 to 4 rows are not meaningful; only the aggregates are used for conclusions.
3. June's per-example results are not available, so the comparison is unpaired and June's variance is modelled.
4. June adapter weights, adapter_config, training command, date and training-time package versions are not available [U]; the optimizer kernel June used is inferred, not recorded.
5. Data properties kept on purpose from the original: 36% of rows exceed 2048 tokens (923 fully masked, 156 partially cut), validation is modify-only (so checkpoint selection and validation loss reflect modify only), and 16 original rows share schema content with the Test set (no Test row itself is used).
6. The frozen manifest generated on BGU has an empty `original_script_sha256` because that BGU tree has no `original_training/scripts`; the script hash is recorded in `training_run.facts.original_train_lora_sha256` and equals the repository's `train_lora.py` (`da2fb654...`) [V].
7. The BGU adapter directory also holds `README.md`, `chat_template.jinja` and `training_args.bin`; their hashes are in `eval_command.json` but the files are not copied.

## 7. Lessons learned

- Verify through the file that exists on the cluster, not an assumed layout: the freeze script first assumed the manifest was in the run directory; it now resolves it from the training input path and checks hashes (regression-tested on the BGU layout).
- Offline runs report no model revision; identity has to be proved from the snapshot (done through the pinned snapshot path and file blobs).
- The evaluation verifier needs an explicit mode (R0 adapter vs base) and must handle limited smoke runs differently from full runs; a smoke run is never comparable to June.
- The CPU preflight predicted the sampler order, supervised token counts and zero-target events before GPU time was spent, and the training run's observed counters equalled those predictions.
- Keep the evidence labels honest: the numbers in this report were recomputed from per-task counts, not copied from summaries.

## 8. Files
`r0_results/eval-25042347/`: `eval_status.json` (30 checks), `eval_command.json` (exact command, environment, adapter hashes before, model provenance), `eval_r0_aggregates.json`, `eval_comparison_vs_june_v2.json`, `eval-r0-25042347-r0.reverify.json`, `r0-eval-25042347.out` (Slurm log), `weights_and_predictions.sha256`.

Note on privacy: the raw run artifacts under `r0_results/` and the frozen manifest keep the original cluster paths and user name unmodified, because rewriting them would break the recorded hashes and their provenance. Human-written documents use `~` instead.
