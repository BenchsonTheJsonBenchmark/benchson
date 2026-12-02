# R0 vs the June IBM LoRA run: detailed comparison

Evidence labels: **[V]** verified directly from a file named in the line, **[I]** inference, **[U]** unverified or unavailable.
All numbers below are produced by `controlled_experiment/scripts/compare_r0_june.py` (stdlib only, reads files, no values typed by hand). Full machine-readable output: `controlled_experiment/results/r0_vs_june/comparison_numbers.json`, `comparison_tables.md`.
Rerun: `python3 -I controlled_experiment/scripts/compare_r0_june.py --june-log original_training/reference/train_log_v2.txt --r0-dir r0_results/r0-24563938-r0 --out-dir controlled_experiment/results/r0_vs_june`

## Sources

| Side | Files |
|---|---|
| June | `original_training/reference/train_log_v2.txt` (25 logged steps, 3 evals, summary line), `results_v2.json` / `results_base.json` / `results_alora.json` (lm-eval environment), `original_training/README.md`, `original_training/scripts/train_lora.py` |
| R0 (job 24563938) | `r0_results/r0-24563938-r0/{observations,checks,status,run_metadata,r0_manifest,wrapper_report,preflight}.json`, `r0-train-24563938.out`, `train_output/checkpoint-{338,507}/trainer_state.json`, `train_output/adapter_config.json` |

Not available locally: June adapter weights, June adapter_config.json, June command line and training date, June training-environment versions, R0 adapter weights (left on BGU; sha256 recorded in `manifests/r0_frozen_baseline.json`). The R0 benchmark evaluation (job 25042347) is now included: `r0_results/eval-25042347/`, summarised in section I and in `R0_BASELINE_REPORT.md`.

## Verdict

R0 is a faithful reproduction of the **training procedure and its dynamics**: identical recipe, split, steps and learning-rate schedule, a final train loss within 0.2%, and no zero-target correction event. The benchmark evaluation of the R0 adapter is complete and verified (section I): hard unweighted Exact Match R0 0.6706 vs June 0.6838 (-0.0133), all-21 row-weighted R0 0.7489 vs June 0.7711 (-0.0222), a difference within test-set sampling noise. R0 is therefore a **statistically consistent but not numerical** reproduction of June's results: 9 of 21 tasks differ by 1 to 4 rows, validation loss at epochs 2 and 3 is 8.5% and 6.0% lower than June's, and one run per side cannot attribute either difference to a cause.

## A. Configuration and summary results

| Item | June | R0 | Match | Evidence |
|---|---|---|---|---|
| Optimizer steps / epochs | 507 / 3 | 507 / 3 | exact | [V] log line `0/507`; `observations.json` global_step |
| Train / validation rows | 2700 / 300 (last 300 = Modify only) | 2700 / 300 (Modify only) | exact | [V] June log "Training on 2700 samples, eval on 300"; R0 `dataset_sizes`, `r0_manifest.json` |
| Batch | 2 x GA 8 = 16, 1 GPU | same | exact | [V] June log "Effective batch size: 16"; R0 `training_args` |
| Learning rate schedule | cosine, peak 2e-4, 26 warmup steps | identical | exact | [V] June's 25 logged lr values match the formula within their 4-digit rounding (max rel. err 3.2e-4); R0 matches it to 5e-20 over all 507 steps |
| Trainable / total params | 31,129,600 / 3,433,966,080 | same | exact | [V] June log; `observations.json` |
| LoRA r / alpha / dropout / targets | 16 / 32 / 0.05 / q,k,v,o,gate,up,down | same | exact to the original script | [V] R0 `lora_config`, `train_output/adapter_config.json`; June from `train_lora.py` and README [U: no June adapter_config] |
| bf16, max_len 2048, grad clip 1.0, betas, eps | as script | same | exact to the script | [V] R0 `training_args` |
| Weight decay | none ("no weight decay") | 0.0 effective for all 31.1M params (constructor default 0.01 shown by `optimizer.defaults` is overridden by every param group) | exact | [V] R0 `optimizer_facts`; June README |
| Optimizer kernel | not logged | non-fused `torch.optim.AdamW` (set explicitly) | unverified | [U] June kernel unknown; library default depends on torch version |
| Seed | 42 (Trainer default) | 42 | exact (script) | [V] R0 `training_args.seed`; June README |
| LoRA initialisation | not seeded | not seeded | same procedure, different draw | [V] `run_metadata.json` `lora_init_seeded=false`; `train_lora.py` has no seed call before `get_peft_model` |
| Base model revision | `c0650403...` (eval env), README says training used `main` | `c0650403...` | exact for eval; training [I] | [V] `results_v2.json` model_sha; R0 snapshot path |
| Hardware | A100-SXM4-80GB (eval env) | RTX PRO 6000 Blackwell Max-Q, 95 GiB | differs | [V] `results_v2.json` pretty_env_info; `run_metadata.json` |
| Software | torch 2.6.0+cu124, Python 3.12.11, transformers 5.9.0 (eval), PEFT 0.19.1 | torch 2.9.1+cu128, Python 3.13.18, transformers 5.9.0, PEFT 0.19.1, accelerate 1.16.0 | differs | [V]; June training-time versions [U] |
| Zero-target correction | none (no NaN in any logged loss, grad norm or eval) | present, **0 substitutions** | no effect | [V] `zero_stats`; June log all finite |
| Final train_loss | 0.01329 | 0.013321 | +0.24% | [V] |
| Train runtime | 2851 s (2.842 samples/s) | 2129 s (3.805 samples/s) | R0 25% faster | [V] |
| Eval runtime per evaluation | ~43 s | ~38.9 s | | [V] |
| Peak GPU memory | not recorded | 36.7 GiB allocated, 58.2 GiB reserved (of 95 GiB) | n/a | [V] R0 only |

## B. Validation loss (Modify only, 300 rows, 38 batches of 8)

| Epoch | June | R0 | R0 / June |
|---|---|---|---|
| 1 | 0.006195 | 0.006206 | 1.002 |
| 2 | 0.002148 | 0.001966 | 0.915 |
| 3 | 0.002080 | 0.001956 | 0.941 |

[V] Both runs have monotonically falling validation loss. From epoch 2 to 3 June improved 3.2%, R0 0.5% (absolute difference 1.0e-5). Best checkpoint: R0 `checkpoint-507` (epoch 3); June's best by logged eval is also epoch 3 [I: the June checkpoint choice is not logged]. Validation batches are read sequentially, so both runs evaluate the same 38 batches; a difference reflects the model, not the sampling.

## C. Step-by-step comparison (every 20 optimizer steps; June values have 4 significant digits)

| step | June loss | R0 loss | R0/June | June grad_norm | R0 grad_norm |
|---|---|---|---|---|---|
| 20 | 0.06372 | 0.06344 | 1.00 | 0.3861 | 0.3909 |
| 40 | 0.02987 | 0.03063 | 1.03 | 0.3756 | 0.2037 |
| 60 | 0.03136 | 0.02953 | 0.94 | 0.1582 | 0.2285 |
| 80 | 0.02029 | 0.01949 | 0.96 | 0.2583 | 0.2729 |
| 100 | 0.02613 | 0.02569 | 0.98 | 0.2042 | 0.1819 |
| 120 | 0.01982 | 0.02145 | 1.08 | 0.4779 | 0.5731 |
| 140 | 0.02164 | 0.02256 | 1.04 | 0.0996 | 0.2058 |
| 160 | 0.02057 | 0.02088 | 1.01 | 0.1079 | 0.2558 |
| 180 | 0.01416 | 0.01244 | 0.88 | 0.3441 | 0.1235 |
| 200 | 0.01048 | 0.01237 | 1.18 | 0.1074 | 0.3185 |
| 220 | 0.00735 | 0.00815 | 1.11 | 0.1290 | 0.1818 |
| 240 | 0.01244 | 0.01301 | 1.05 | 0.3195 | 0.1962 |
| 260 | 0.00706 | 0.00645 | 0.91 | 0.1153 | 0.0605 |
| 280 | 0.00911 | 0.00893 | 0.98 | 0.0442 | 0.0596 |
| 300 | 0.00905 | 0.01150 | 1.27 | 0.0767 | 0.0870 |
| 320 | 0.00764 | 0.00735 | 0.96 | 0.3178 | 0.2169 |
| 340 | 0.00605 | 0.00507 | 0.84 | 0.0323 | 0.0980 |
| 360 | 0.00538 | 0.00426 | 0.79 | 0.0392 | 0.1458 |
| 380 | 0.00211 | 0.00154 | 0.73 | 0.0876 | 0.1643 |
| 400 | 0.00210 | 0.00228 | 1.09 | 0.1131 | 0.0904 |
| 420 | 0.00228 | 0.00241 | 1.05 | 0.0145 | 0.0553 |
| 440 | 0.00255 | 0.00259 | 1.01 | 0.1656 | 0.1652 |
| 460 | 0.00115 | 0.00112 | 0.97 | 0.0813 | 0.1160 |
| 480 | 0.00179 | 0.00169 | 0.94 | 0.0287 | 0.0336 |
| 500 | 0.00210 | 0.00226 | 1.08 | 0.0089 | 0.0296 |

Each logged loss is the mean of the preceding 20 optimizer-step losses (verified for all 25 R0 points against the micro-batch records, 0 mismatches). Logged `grad_norm` is a single step's value, not an average.

| Epoch | June mean logged loss | R0 mean logged loss | June median grad_norm | R0 median grad_norm |
|---|---|---|---|---|
| 1 (8 points) | 0.02918 | 0.02921 | 0.231 | 0.242 |
| 2 (8 points) | 0.00966 | 0.01002 | 0.122 | 0.153 |
| 3 (9 points) | 0.00284 | 0.00258 | 0.039 | 0.098 |

Similarity of the 25 points: correlation of log-loss 0.994 (dominated by the common downward trend); geometric-mean ratio 0.989; mean absolute log-ratio 8.6%, which is 3.5% over the first 8 points and 11.6% over the last 9. The step-20 values differ by 0.4%.

## D. Findings

1. **Exact matches [V].** Steps, epochs, split sizes, batch, parameter counts, LoRA/TrainingArguments settings per the original script, and the learning-rate schedule (a precise check: it also confirms June's `warmup_ratio=0.05` equals R0's `warmup_steps=0.05`, 26 warmup steps; the June log shows the `warmup_ratio` deprecation warning, i.e. the original unedited script ran).
2. **Close agreement early, growing spread later [V, I].** At step 20 the losses agree to 0.4% and the first 8 logged points to 3.5%. The first steps depend mostly on the data (LoRA B starts at zero), so this is consistent with an identical data order **[I]**; the spread grows as the weights diverge **[I]**, which is what different LoRA initialisation, GPU numerics and dropout draws would produce.
3. **Unexpected-but-small divergences [V].** (a) Validation loss 8.5% / 6.0% lower at epochs 2 / 3 (epoch 1 equal to 0.2%). (b) R0's epoch-3 logged grad norms are higher (median 0.098 vs 0.039); this rests on 9 single-step values with heavy tails and is **not explained**. (c) R0 is 25% faster (hardware, software, kernel; not decomposed).
4. **Zero-target examples [V].** R0: 391 of 4050 micro-batches (9.7%) had no supervised token, but **no window** did (smallest window 523 supervised tokens), 0 evaluation batches of 114 were empty, and substitutions = 0; observed counters equal the preflight prediction. The correction therefore never changed a number, and R0 is numerically what the plain Trainer would have computed. 31% of rows are fully masked (923 / 3000; in train 831 / 2700, in validation 92 / 300); this is part of the original recipe and present in both runs. June's log contains no NaN, which is consistent with the same absence of empty windows **[I]** (its transformers version is unrecorded).
5. **Stability [V].** All 4050 micro-batch losses, 507 gradient norms, evaluations and LoRA weights after every step are finite. Gradient clipping engaged on 14 steps, all within the first 107 steps (warmup and early epoch 1). Per-step loss is heavy-tailed: ratio of the 90th percentile to the median is 3.7 / 3.2 / 6.2 in epochs 1 / 2 / 3, and the largest step loss after step 30 is 0.148 (step 30). By a "4x local median" rule there are 48 spikes (8 / 13 / 27 per epoch), but the rule inflates in epoch 3 where the median is 8e-4; absolute spike size falls every epoch, spikes are not concentrated in short windows (21% in the lowest token quartile, chance 25%), and there is no sustained rise. Reading: normal per-window variation, not instability **[I]**.
6. **Overfitting [V for the numbers, I for the reading].** Validation loss never rose; it plateaus at epoch 3 (-0.5%) while training loss still falls (mean of last 50 steps 0.00187 vs 0.00221 for the 50 before). The epoch-3 mean training loss (0.00224, with dropout) is above validation (0.00196). No sign of overfitting **on this metric**, but the metric is Modify-only, 3 points, loss not accuracy, so it says nothing about Create/Fix or exact-match.

## E. Exact, approximate, unverified

- **Exact:** items in section D.1 and the zero-target conclusion.
- **Approximate:** train loss (+0.24%), logged losses (typical 8.6%), epoch-1 validation (0.2%), epoch-2/3 validation (-8.5% / -6.0%), runtime (-25%).
- **Unverified [U]:** June optimizer kernel; June training-time versions (transformers, torch, accelerate, CUDA, Python; only the evaluation environment is recorded); June LoRA init and dropout streams; June data order; whether June clipped steps; that the June data file equals R0's (README states it, no hash available); June adapter configuration (no file); sampler behaviour across library versions; the cause of the validation gap.

## F. Missing evidence and what it would take

1. **R0 benchmark result (done: see section I).** The text below is the plan that was executed. Run the same lm-eval configuration as June (lm-eval 0.4.10, batch 8, same task set, `pretrained` model id plus `peft` adapter path; note `train_output/adapter_config.json` records the local snapshot path as `base_model_name_or_path`) on the R0 adapter, which is on BGU (`train_output/adapter_model.safetensors`, not copied). Compare with June's 0.684 mean (create 0.474, fix 0.772, modify 0.806) using the per-tier stderr in `results_v2.json`.
2. **Run-to-run variance.** At least 2 more R0 runs with different LoRA initialisation (the corrected wrapper supports `--init-seed`) to learn how much of the validation gap is initialisation noise.
3. **June environment record**: training command, date, package freeze, and ideally the `lora-adapter-v2` weights and `adapter_config.json`, to compare weights/outputs and to settle the optimizer kernel.
4. **Higher-resolution June log** (every step) if it exists; the 25 sampled points limit the loss-curve comparison.

## G. Implications for the A/B 3K-vs-7K experiment

- R0 validates the **recipe and the tooling** (same steps, LR schedule, finite training, 0 corrections, wrapper and optimizer verification working end to end). The evaluation in section I now provides the scientific baseline (one run).
- **Validation loss levels are not comparable** across R0/June (Modify-only) and A/B (shared shuffled split); compare the A and B arms only against each other.
- **Checkpoint selection is noisy**: R0's epoch-2 vs epoch-3 validation loss differs by 1e-5. Fix the rule in advance for both arms (for example final epoch) or report both checkpoints.
- **Seed design**: with initialisation unseeded, a single run per arm cannot separate the effect of data from initialisation noise. Use the same explicit init seed and data-order seed in both arms, and at least 2-3 seeds per arm.
- **Keep the optimizer identical in both arms** and equal to R0's explicit `adamw_torch` (the smoke path used the library default); that needs an R0-style trainer class for A/B, a small change not made here.
- **Keep the corrected loss and report its counters**: shuffled data and 7K rows leave empty windows very unlikely at length 2048 (R0 minimum window 523 tokens) but not impossible, and a longer `max_seq_length` changes the masking statistics.
- **Cost estimate [I, unmeasured]**: R0 took 2129 s for 507 steps. The README says 7K takes about 2.3x the steps, so roughly 80 minutes at 2048 tokens on this GPU. At `max_seq_length` 8192 memory and time will be larger; R0 peaked at 36.7 GiB allocated / 58.2 GiB reserved of 95 GiB at 2048 with batch 2, so batch 1 x GA 16 would be the safer starting point. Not tested.
- Data differences R0 keeps on purpose and A/B removes: 16 original rows share schema content with Test, 36% of rows exceed 2048 tokens, validation is Modify-only. Report R0 as "original recipe on original data" and do not mix its numbers with A/B tables.

## H. Recommendation

1. R0 is **training-reproduction complete and evaluated** (section I): consistent with June within sampling noise.
2. Run 2 additional R0 seeds in the same configuration to quantify initialisation variance (F.2); this tells whether the 6-8% validation difference is noise.
3. Then run A/B with: identical recipe and explicit `adamw_torch`, the corrected loss with counters, paired seeds, a pre-declared checkpoint rule, and the same lm-eval protocol on the preserved 450-row Test set.

## I. Benchmark evaluation of the R0 adapter (added after job 25042347)

[V] sources: `r0_results/eval-25042347/{eval_status,eval_command,eval_r0_aggregates,eval_comparison_vs_june_v2}.json`, `eval-r0-25042347-r0.reverify.json`; the aggregates were recomputed from the per-task counts.

| Metric | June | R0 | Difference |
|---|---|---|---|
| Hard unweighted mean (9 hard tasks) | 0.6838 | 0.6706 | -0.0133 |
| Hard row-weighted (260 rows) | 0.6769 | 0.6500 | -0.0269 |
| All-21 row-weighted (450 rows) | 0.7711 | 0.7489 | -0.0222 |

- Protocol identical to June's (lm-eval 0.4.10, chat template sha256 equal, greedy, 2048 new tokens, 0-shot, batch 8, all 450 Test rows; Test task hashes equal for all 21 tasks). 30 checks, 0 essential failures, offline re-verification verdict VERIFIED [V].
- 337 vs June's 347 correct rows of 450; 9 of 21 tasks differ by 1 to 4 rows, 12 are identical [V].
- Bootstrap (test-set sampling noise only, excludes run-to-run variance): hard-mean difference median -0.0133, 95% interval [-0.1248, +0.0987]; all family intervals contain 0 [V].
- Remaining open items: run-to-run variance (F.2) and the June environment record (F.3, F.4). Per-task detail: `R0_BASELINE_REPORT.md`.
