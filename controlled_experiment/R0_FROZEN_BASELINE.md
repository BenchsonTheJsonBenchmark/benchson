# R0 – Frozen baseline

Status labels: [V] verified from files in the repo, [U] stated by the user / on BGU only, not verified locally.

## Training (job 24563938)
- [V] Run `r0-24563938-r0`, status COMPLETED, 18/18 essential checks passed (`r0_results/r0-24563938-r0/`).
- [V] Base model `ibm-granite/granite-4.1-3b` (pinned revision in `r0_manifest.json`), data = original 3K render, sha256 `7f1e9a8cfff24ea75b14e42dca668ba35b1c5b66bee12fdd345091287472b945`.
- [V] Split by the unmodified `train_lora.py`: first 90 percent train (2700: create 1000, fix 1000, modify 700), remaining 300 validation (all modify, lines 701-1000).
- [V] 3 epochs, LR 2e-4 cosine, warmup 0.05, batch 2 x GA 8 = 16, max_len 2048, bf16, LoRA r16/alpha32/dropout 0.05 on q,k,v,o,gate,up,down, optimizer `adamw_torch` (R0Trainer), seed 42 (LoRA init unseeded).
- [V] 507 optimizer steps (169 per epoch), eval losses 0.006206 / 0.001966 / 0.001956, best checkpoint = step 507, wall 2129-2151 s.
- [V] Machine-readable record: `manifests/r0_frozen_baseline.json` (sha256 of every run file, TrainingArguments, LoRA, optimizer facts, original script hashes, June reference hashes).

## Adapter provenance
- [V] adapter_config.json, tokenizer files hashed in the frozen record.
- [U] Weights on BGU: `~/ibm-benchson/r0_runs/r0-24563938-r0/train_output`. The sha256 of `adapter_model.safetensors` is NOT in the local record; it is captured in `manifests/r0_frozen_baseline.json` (generated on BGU).

## Evaluation protocol (job 25042347)
- [U] 450 test examples, 21 tasks, all essential verification checks passed. Evaluation run files are on BGU; not verified locally.
- Evaluation protocol: same Test files (sha256 pinned), same lm_eval tasks, same verifier (`eval_r0_plan.verify_eval`, `--mode adapter`).

## Results
- [U] Hard unweighted Exact Match: R0 = 0.6705850671, June IBM = 0.6838357068 (difference -0.0132506397).
- [U] All-21 row-weighted Exact Match: R0 = 0.7488888889.
- Local comparison files: `R0_VS_JUNE_COMPARISON.md`, `results/r0_vs_june/`.

## Do not change
Treat the original 3K, Test set, `original_training/`, `r0_results/` and the R0 adapter as read-only reference artifacts.
