# R0 GPU engineering smoke test (prepared 2026-11-23; NOT yet run)

Purpose: show that the training stack, the original LoRA configuration, the corrected loss protocol, checkpointing and adapter reload work on one BGU
RTX PRO 6000 with `ibm-granite/granite-4.1-3b`. It is an engineering validation. **Its outputs are never R0 or A/B results and must not be mixed with them.**

## What stays original
`original_training/scripts/train_lora.py` is run unmodified (sha256 `da2fb654...` checked) through `run_train_lora.py --protocol corrected`.
Model revision `c0650403e44e78ec0262dab1c90914c65b196c4e` is pinned by passing the local snapshot directory (whose name is the revision) as `--model_name`;
LoRA r16 / alpha 32 / dropout 0.05 on q,k,v,o,gate,up,down; batch 2 x GA 8; lr 2e-4 cosine, warmup 0.05; bf16; max length 2048; original conversion and
assistant-only masking; `device_map="auto"` on exactly one visible GPU. No quantization, gradient checkpointing, length change or filtering.
Only deviations (smoke only): `--num_train_epochs 1` (bounds the run) and `--init-seed 42` (LoRA init is unseeded in the original; seeded here so the smoke is repeatable).

## Inputs (`build_smoke_inputs.py`, CPU, BGU)
89 raw lines of `prepare_original_3k.jsonl` (sha256 `7f1e9a8c...`), copied byte-for-byte, none edited or filtered. The original 90/10 split of 89 rows gives 80 train / 9 eval.
- Train rows come from the original train part (rows < 2700), eval rows from the original eval part (rows >= 2700); rows chosen deterministically (class, then task round-robin, then source order).
- 80 train rows = 5 accumulation windows (16 rows, 8 micro-batches): 48 complete, 8 partial (truncated, with supervised tokens, length 2048), 24 fully masked.
- The Trainer shuffles the train set (seed 42). The builder reads the REAL sampler order (CPU, dummy model, same TrainingArguments) and places rows so that
  window 2 has zero supervised targets (16 fully masked rows). Window 2, not 0, because with warmup the first optimizer step has lr 0.
  Windows 0,1,3,4 contain one micro-batch of two masked rows inside a valid window (the 0/N case), 2 partial and 12 complete rows.
- Eval: batch 1 = 8 rows with targets, batch 2 = 1 fully masked row, so the corrected eval aggregation is exercised on the real model.
- `smoke_manifest.json`: per row source index, task, class, token counts (`seq_len`, `retained`), raw-line sha256, sampler position and window; the permutation;
  the expected per-micro-batch / per-window supervised counts; the expected counters; smoke-file sha256; tokenizer template hash.
- The existing R0 / A/B datasets and split manifests are not touched.

## Preflight (`smoke_preflight.py`, also run first inside `run_smoke.py`)
Versions (torch 2.9.1+cu128, transformers 5.9.0, peft 0.19.1, accelerate 1.16.0, python 3.13); exactly one CUDA device; name contains "RTX PRO 6000";
capability 12.0; `sm_120` in `torch.cuda.get_arch_list()`; bf16 supported; model snapshot present **and structurally complete** (every shard's safetensors header
matches its file size, index total_size covered; nothing is downloaded, `HF_HUB_OFFLINE=1`); smoke file hash and manifest consistency; original script hash; progress bars off.
If weights are missing the job stops with the exact missing/incomplete files.

## What the run verifies (`smoke_plan.verify_run`, all must pass; NaN/Inf are never filtered)
- observed supervised tokens per micro-batch equal the plan (proves the sampler order really produced the zero window), `num_items_in_batch` per window equals the plan;
- all micro-batch losses finite; zero window: loss exactly 0.0 and gradient finite with norm exactly 0.0; valid windows: positive loss, finite positive gradient norm;
- 5 optimizer steps (callback count = planned = `global_step`); LoRA weights finite after every step; zero-target counters equal the plan (8 substitutions, 12 target-less micro-batches, 1 target-less eval batch);
- `eval_loss` finite and equal to the loss of the only eval batch with targets; `eval_batches_without_targets` = 1;
- single device (`cuda:0`, no CPU/disk offload); peak GPU memory recorded; TrainingArguments and LoRA config equal the original;
- checkpoint directory and final adapter files exist; adapter reloaded with `PeftModel.from_pretrained` on a freshly loaded base model has byte-identical tensors;
  logits on one fixed eval row (last 256 positions) match the in-memory trained model within 1e-3 (reported exactly); the adapter changes the logits relative to the base; LoRA B is non-zero.
Note on the zero window: Adam state from earlier steps can still move weights during that step; the check is finite/zero gradient and finite weights, not "weights unchanged".

## Outputs
`~/ibm-benchson/smoke_runs/smoke-<job>-r<attempt>/` (new per attempt; mkdir fails if it exists): `preflight.json`, `wrapper_report.json`, `observations.json`, `checks.json`, `status.json`, `train_output/`.
Exit codes: 0 passed, 2 preflight, 3 training, 4 verification, 5 reload. `status.json` is always written. Nothing is deleted.

## Local tests (no GPU, no weights): `tests/test_smoke_plan.py`
Input reproducibility and layout, validation of tampering, hard errors for missing categories, snapshot completeness, configuration vs the original source (AST),
wrapper argv, Slurm script constraints, run-directory safety, verification logic including every failure mode, status mapping.
**Needs BGU/GPU and is therefore unverified until run:** `build_smoke_inputs.py` (tokenizer, real sampler order), `smoke_preflight.py` GPU facts, `smoke_trainer.py` observers,
`run_smoke.py` end to end, real loss/gradient values, peak memory, device placement, checkpoint save/load, logits comparison, `--trainer-class` loading inside `run_train_lora.py`.

## Unresolved risks
1. The sampler order is read on CPU and assumed identical on GPU; the post-run check compares observed per-micro-batch counts with the plan and fails loudly if not.
2. `--model_name <snapshot dir>` means train_lora loads by path; the saved adapter's `base_model_name_or_path` is that path (fine for reload here).
3. The original passes `torch_dtype=` to `from_pretrained`; transformers 5.x may warn (renamed `dtype`). Not changed (original file untouched).
4. First-ever execution of `run_train_lora.py` on the real stack (earlier runs used the Trainer tests only); small API fixes may be needed.
5. Cold model load from the cluster file system can be slow; the wall time (1 h) bounds it.
6. Logit comparison tolerance 1e-3 (bf16); the adapter tensors themselves are compared exactly.

## Reload comparison fix (after job 24547907: only the logits check failed, max_abs_diff 4.875)
Cause found in the code (transformers 5.9.0 Trainer + accelerate): with `bf16=True` and a single-device `hf_device_map`, `Trainer` calls `accelerator.prepare(model)`,
which patches `trainer.model.forward` in place to run under bf16 autocast and return fp32 outputs. The first comparison ran that wrapped in-memory model against a plain
freshly loaded `PeftModel` (fp32 LoRA path), i.e. two different numerical paths. Dropout, mode, dtype of the loaded adapter (tensors were byte-identical), device and
adapter activation were not the established cause; they are now recorded and checked instead of assumed.
Fix (verification only, training and loss untouched): `reload_check.py` evaluates every model in the same two explicit modes (`plain`, `autocast_bf16`) through the unwrapped
forward, `torch.inference_mode()`, `use_cache=False`, eval mode; `run_smoke.py` requires both diffs <= 1e-3 (tolerance unchanged) plus a check that both models are in the same inference
state (eval, no active dropout, same dtypes/device/attention implementation/active adapters). The cross-mode difference is recorded as information and can never rescue a failing check.
`verify_reload_only.py` re-checks the already saved adapter without training; it also tests the hypothesis (reloaded autocast vs plain must reproduce 4.875).

## use_cache mismatch (job 24563079: only the inference-state check failed, `use_cache_config: False vs True`)
Cause: transformers 5.9.0 `Trainer.__init__` ends with `model.config.use_cache = args.use_cache` (TrainingArguments default False), so the trained in-memory model has
`config.use_cache=False`; a freshly loaded base model takes Granite's default (`use_cache: True`, configuration_granite.py) from its config.json. Configuration only: no weights or
numerics differ, and every comparison forward already passes `use_cache=False` explicitly. Fix: `reload_check.normalize_inference_config` sets `config.use_cache=False` on every compared
model BEFORE its forward passes and returns the value found, which is recorded as `use_cache_before_normalization` (informational). The inference-state check is stricter, not weaker:
it still requires equal `use_cache_config` and now also requires it to be exactly False on both models.
