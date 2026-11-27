# Zero-supervised-target loss: cause, fix, and protocols (2026-11-23)

## Verified cause (source of transformers 5.9.0 and peft 0.19.1, read from the PyPI wheels; not installed)
1. `Trainer._get_num_items_in_batch` sums `labels != -100` over the whole gradient-accumulation window (unshifted count) and passes it down because
   `model_accepts_loss_kwargs=True` (peft forwards `**kwargs`; Granite forwards them to `loss_function`).
2. `ForCausalLMLoss` pads/shifts the labels and calls `fixed_cross_entropy`: `cross_entropy(reduction="sum") / num_items_in_batch`.
   Window with zero targets: `0 / 0 = NaN`. Fully masked micro-batch inside a window with targets: `0 / N = 0` (finite, matches the BGU diagnostic).
3. Evaluation: `prediction_step` calls `_get_num_items_in_batch([inputs])` per batch, then `evaluation_loop` takes an unweighted mean over batches
   (`losses.repeat(eval_batch_size)` then `.mean()`); one target-less batch gives NaN and poisons `eval_loss` (and `load_best_model_at_end`).
4. CORRECTION (BGU, torch 2.9.1 / transformers 5.9.0): the earlier claim "the NaN gradient reaches the weights" was inferred from source and is NOT what happens.
   For a zero-target window the plain Trainer produces a NaN loss but a finite, zero gradient (reported grad_norm 0): `cross_entropy` backward writes zeros at ignored
   positions, so the inf upstream gradient from `1/0` does not reach the parameters. Consequences of the NaN loss itself remain: the logged/accumulated training loss
   is NaN, and in the plain Trainer a NaN window can poison `tr_loss`. Weights are not NaN from this window; Adam state still advances with a zero gradient.
   The fix therefore restores a finite loss (0), exact bookkeeping and finite eval; it does not rescue otherwise-NaN weights.
`logging_nan_inf_filter` only affects the logged number, not gradients.

## The fix (`scripts/zero_safe_core.py`, `scripts/zero_safe_trainer.py`)
`ZeroSafeTrainer = ZeroSafeMixin + Trainer`; training_step and the loss function are not overridden.
- `compute_loss`: if the count handed to the loss is 0, pass 1. The numerator is then an empty sum, so loss is exactly 0.0 and the gradient exactly 0.
  Any positive count is passed through untouched (same object), so loss, gradients and accumulation normalization are bit-identical to the unmodified Trainer.
  If the count is 0 while the micro-batch has shifted targets, it raises. Requires `model_accepts_loss_kwargs=True`, otherwise it raises.
- Causal shift: counting for the safety decisions uses `labels[..., 1:]`. The Trainer's own count is unshifted; the two can only differ if position 0 is labeled
  (never in this data, where the prompt is masked). A window with unshifted count > 0 but shifted count 0 gives 0 / N = 0, finite, and needs no change.
- `evaluation_loop`: batches with no shifted targets are excluded from the mean, which is otherwise the Trainer's own mean; the number excluded is reported as
  `<prefix>_batches_without_targets`. If no batch has targets, it raises (no number is invented). With no such batch the metric is untouched (exactly original).
- Counters: `zero_target_stats` (also written by `run_train_lora.py --report-json`). Nothing is skipped, reordered or clipped; no `nan_to_num`.
- The optimizer step on a zero-target window still happens (global step and LR schedule unchanged), with exactly zero gradient. With a fresh optimizer the weights do not
  change; later in training Adam momentum alone moves the weights (this is standard Adam behaviour for a zero gradient, not a skipped or altered step).

## Protocols (`scripts/run_train_lora.py`, runs the UNMODIFIED original_training/scripts/train_lora.py; sha256 recorded in the report)
| | strict | corrected |
|---|---|---|
| Trainer | unmodified | ZeroSafeTrainer |
| windows/eval batches that have targets | original | bit-identical to original (tested) |
| zero-target accumulation window | NaN loss, zero finite gradient (observed), NaN in logged/accumulated loss | loss 0, gradient 0, step taken |
| eval batch without targets | NaN eval_loss | excluded from the mean, counted; error if none left |
| intended use | historical reproduction check only | R0 and A/B (same protocol in both arms) |
Expected effect in practice: with random sampling and 16-example windows a fully masked window is extremely unlikely (31% masked rows in A, 24% in B gives about 0.31^16, negligible),
so counters should read 0 on training; eval batches of 8 in the shared validation (31% masked, grouped by task) can plausibly contain a target-less batch, which is exactly what the
eval fix handles. If the counters are all zero, corrected and strict runs are numerically identical (up to GPU nondeterminism). Report the counters with every result.
Deviation from the original script, unavoidable and recorded: `--init-seed N` (optional) calls `set_seed(N)` just before `get_peft_model`; the original leaves LoRA init unseeded.

## Tests
- Torch-free (run locally, passing): `tests/test_zero_safe_core.py` (stub reproducing the NaN, zero window exactly 0, pass-through of positive counts, eval aggregation, exclusion/count, no-valid-batch error,
  prefix handling, sum-path requirement, shift counting, no `training_step`/loss override, no `nan_to_num`).
- Need the BGU stack (skipped locally with "NOT VERIFIED"): `tests/test_zero_safe_trainer_torch.py` (real Trainer + PEFT, tiny random model): bitwise equality with the plain Trainer on the valid cases
  (losses, counts, final weights), independent cross-entropy and accumulation check, plain Trainer still NaN on the zero window, zero window finite/zero-gradient/unchanged weights/step taken,
  valid-zero-valid sequence (step 1 identical to plain, resumes after the zero window), eval cases 5a/5b/5c and valid-only equality.

## Process-exit segmentation fault (observed on BGU after all tests finished)
All 23 tests had completed before the crash, so it is a native shutdown fault (exit code 139 / SIGSEGV), not a Python-level test result. Not diagnosed yet;
use `scripts/diagnose_exit_segfault.sh` (read-only, CPU, no downloads) to bisect: bare imports, a single test, each test in its own process, thread-count and
allocator variants, with `-X faulthandler`. Do not treat the run as clean until the exit code is 0.
