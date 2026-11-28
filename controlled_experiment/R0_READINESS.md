# R0 readiness audit

R0 = reproduction baseline of the original IBM LoRA run: original 3,000 Benchson rows, original split (2700 train / last 300 validation, Modify-only), the unmodified `original_training/scripts/train_lora.py`, plus the minimal verified zero-target loss correction. It is not the 3K-vs-7K controlled comparison.

## Verdict: BLOCKED (conditional), pending one BGU CPU step

Everything that can be verified from code, logs and committed analysis is verified (table below). Three tokenization-dependent facts have not been verified, because the tokenizer and the 3000-row render are only available on BGU:

1. Class counts of the 2700/300 split (expected over all 3000: complete 1921, partial 156, fully masked 923).
2. Sampler order for epochs 1-2 and the resulting number of zero-target windows / target-less eval batches.
3. That `r0_preflight.py prepare` and `run_r0.py` run first time on the BGU stack.

`r0_preflight.py prepare` (CPU only, no GPU, no weights downloaded) checks 1 and 2 and aborts on any mismatch. If it succeeds, the verdict becomes READY; no code change is needed. Do not submit before it succeeds.

## Verified configuration (from original code, not assumed)

| Item | Value | Source |
|---|---|---|
| Model / revision | ibm-granite/granite-4.1-3b @ c0650403e44e78ec0262dab1c90914c65b196c4e | script default, snapshot dir name |
| LoRA | r16, alpha 32, dropout 0.05, bias none, q/k/v/o/gate/up/down | AST of the original |
| LR / schedule | 2e-4, cosine, warmup_steps=0.05 (a ratio in transformers 5.9.0) | AST |
| Batch | 2 x GA 8 = 16, no eval batch override (eval batch 8) | AST |
| Epochs / length | 3 / max_len 2048, truncation on | AST |
| Precision | bf16, weights bfloat16, device_map auto | AST |
| Optimizer | AdamW, wd 0, betas (0.9, 0.999), clip 1.0; kernel forced to `adamw_torch` in R0 (original sets none) | AST + R0Trainer |
| Split | first int(0.9*3000)=2700 train, last 300 eval, no shuffle | AST |
| Seeds | Trainer default 42; LoRA init unseeded | AST (no seed calls) |
| Eval/save | per epoch, save_total_limit 2, best by eval_loss | AST |
| Masking | assistant-only, up to last response template; all -100 if template cut | AST |
| Steps | 3 x 169 = 507 (1350 micro-batches/epoch, last window has 6) | arithmetic + June log |
| Parameters | trainable 31,129,600 / all 3,433,966,080 | June log |

The test suite fails if any of these lines changes in the original script, and checks the script sha256.

## Dataset

- Source: `prepare_original_3k.jsonl`, sha256 `7f1e9a8c...b945`, original converter render, order create x1000, fix x1000, modify x1000.
- R0 train: first 2700 (create 1000, fix 1000, modify 700). R0 eval: last 300 (modify only).
- Not used: the 4K additions, the A/B split, any Test row (450 rows, untouched; record-id overlap 0). The manifest records `ab_split_used`, `new_4k_rows_used`, `test_rows_used` = False, and the runner refuses to start otherwise.
- Known property, kept as in the original: 16 original rows (11 train, 5 eval) share schema content with a Test row. Worth reporting in the write-up; not a blocker for a reproduction baseline.

## Deviations (stated, not hidden)

1. Zero-target loss correction (only numerical change). Identical to the plain Trainer whenever targets exist. `prepare` predicts whether it can trigger at all.
2. Software stack differs from June (torch 2.9.1, transformers 5.9.0, A100 -> RTX PRO 6000). Not a byte-for-byte reproduction.
3. Optimizer kernel: the library default is `adamw_torch_fused` on torch >= 2.8 (BGU) and `adamw_torch` on torch 2.6 (June). The June log does not print the optimizer, so "June used adamw_torch" is inferred from that default, not read from the log. R0 now sets `adamw_torch` explicitly via `scripts/r0_trainer.py` (`R0Trainer`, used only by `run_r0.py`; original script untouched) and verifies the instantiated torch optimizer (non-fused AdamW, wd 0, betas 0.9/0.999, eps 1e-8, lr 2e-4). Smoke and A/B protocols keep the library default.
4. LoRA init unseeded (as in the original), so runs are not bit-reproducible.
5. Model loaded from the local snapshot path (revision-pinned) instead of the hub id.

## Weight decay (checked, not assumed)

`train_lora.py` does not set `weight_decay`; `TrainingArguments.weight_decay` is 0.0 in transformers 5.9.0, matching the README ("no weight decay"; the 0.01 belongs to the aLoRA column). `optimizer.defaults["weight_decay"]` reads 0.01 only because the Trainer builds `torch.optim.AdamW(groups, lr, betas, eps)` without passing `weight_decay`, so torch's own constructor default shows in `defaults`. Each param group overrides it: `args.weight_decay` (0.0) for decay parameters, which include the LoRA A/B matrices (no bias/norm pattern in their names), and 0.0 for bias/LayerNorm. The effective decay is therefore 0.0 for every parameter. The verification reads the per-group values and the parameter count per value, and records the constructor default separately.

## Integrity guarantees

- Only `--data_path`, `--output_dir`, `--model_name` are passed to the original script; hyperparameters cannot be changed from the sbatch.
- New unique run directory per attempt (job id + restart count), `mkdir` fails if it exists, `--no-requeue`; no `rm`, resume, adapter loading, or overwriting.
- No filtering of zero-target rows or NaN/Inf; non-finite values fail verification.
- Post-run verification (essential): 507 steps, 3 x 2700 rows, supervised tokens per epoch equal to the independent tokenization, finite losses/gradients/weights, args/LoRA/param counts, 3 finite evals, adapter saved. Non-essential (warnings): sampler order and correction counters equal prediction.

## Resources (estimates, not measurements)

- June: 2851 s training on A100 80GB. No full-length run has been timed on the RTX PRO 6000. I expect roughly 1-2 h of training; the 3 h limit is a cautious bound, not a prediction. Check `train_runtime` in `observations.json` afterwards.
- GPU memory: no peak figure was available to me from the smoke; the 3B model in bf16 (~7 GB) plus LoRA/Adam states and activations at batch 2 x 2048 should fit well within the card's memory, but `peak_allocated_bytes` is recorded and is the real answer.
- Host: 8 CPUs, 64 GB RAM (same as the successful smoke).

## Files

New: `scripts/r0_plan.py`, `scripts/r0_preflight.py`, `scripts/run_r0.py`, `slurm/r0_train.sbatch`, `tests/test_r0_plan.py`, `R0_READINESS.md`.
New since the optimizer fix: `scripts/r0_trainer.py`, `tests/test_r0_trainer_torch.py` (BGU-only). `r0_inputs_v1` was made with the old script hashes; rerun `prepare` into `r0_inputs_v2` (the sbatch now reads v2).
Modified: `scripts/smoke_plan.py` (`args_problems(args, expected=None)`, backward compatible).
Untouched: `original_training/`, datasets, splits, `.idea`, `slurm/smoke_granite.sbatch`, JSB audit files.

## Commands (run only with approval)

From the Mac, in the repo root (transfer only what is needed; the smoke tree already exists on BGU):

```
rsync -av controlled_experiment/scripts/ controlled_experiment/slurm/ \
  elhayanb@<bgu-login>:ibm-benchson/r0_smoke/controlled_experiment/   # scripts/ and slurm/ separately, keeping the subfolders
rsync -av controlled_experiment/results/token_analysis/token_stats.json \
  elhayanb@<bgu-login>:ibm-benchson/r0_smoke/controlled_experiment/results/token_analysis/
```

On BGU (login node is fine; CPU only, a few minutes):

```
cd ~/ibm-benchson/r0_smoke && source ~/.venvs/benchson-train/bin/activate
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python controlled_experiment/scripts/r0_preflight.py prepare \
  --source smoke_src/prepare_original_3k.jsonl \
  --token-stats controlled_experiment/results/token_analysis/token_stats.json \
  --out-dir r0_inputs_v2
python controlled_experiment/scripts/r0_preflight.py check --inputs-dir r0_inputs_v2
```

Optional GPU-side check, trains nothing: `mkdir -p r0_logs && sbatch --time=00:15:00 --export=ALL,R0_PREFLIGHT_ONLY=1 controlled_experiment/slurm/r0_train.sbatch`

Submit R0 (after `prepare` succeeds and you approve): `mkdir -p r0_logs && sbatch controlled_experiment/slurm/r0_train.sbatch`. Outputs go to `~/ibm-benchson/r0_runs/r0-<jobid>-r0/` (`status.json`, `checks.json`, `observations.json`, `train_output/`).
