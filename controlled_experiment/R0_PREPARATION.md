# R0 preparation: loss diagnostic, BGU check, dependency stack, smoke plan (2026-11-22; nothing executed on BGU, nothing installed)

## Status of the new scripts
- `scripts/diagnose_loss.py` (tiny random Granite-style model + PEFT LoRA + real Trainer, CPU): written, syntax-checked, helper logic unit-tested.
  NOT executed: the VM has no torch/transformers/peft. API assumptions (GraniteConfig/GraniteForCausalLM, `use_cpu`, `on_pre_optimizer_step`,
  `_get_train_sampler`) are unverified until the first run; errors are reported in the JSON, never swallowed.
- `scripts/bgu_env_check.sh`: read-only inspection for a GPU compute node (test asserts no install/delete/write commands).
- `tests/test_diagnose_loss.py`: 7 torch-free tests (collator identical to the original, case windows, expected shifted item counts, verdict logic).

## Dependency stack (metadata-verified from PyPI JSON on 2026-11-22; runtime compatibility NOT verified)
| package | pin | evidence |
|---|---|---|
| transformers | 5.9.0 | requires Python >=3.10, huggingface-hub >=1.5,<2, tokenizers >=0.22,<=0.23.0 |
| peft | 0.19.1 | requires torch>=1.13, transformers (unpinned), accelerate>=0.21, huggingface_hub>=0.25 |
| tokenizers | 0.22.2 | same as the existing tokenizer venv; latest 0.23.3 would VIOLATE transformers 5.9.0 |
| huggingface-hub | >=1.31,<2 | latest 2.4.0 would violate transformers 5.9.0; datasets 5.2.0 needs >=1.31 |
| datasets | 5.2.0 | needed by `Dataset` in train_lora.py; metadata consistent with the set |
| accelerate | 1.16.0 | needs Python >=3.11 (if BGU Python is 3.10, an older accelerate is required: re-check) |
| torch | 2.9.1 | PyPI wheel pins CUDA 12.8 runtime (nvidia-cuda-runtime-cu12==12.8.90), Python >=3.10. torch 2.7.1 on PyPI pins CUDA 12.6: do not use for Blackwell. 2.15.0 needs Python >=3.11 |
All pairwise requirement constraints among these pins were checked programmatically: 0 violations.
Not verified (only a post-install check can): that this torch build contains sm_120 kernels (`torch.cuda.get_arch_list()`), that driver is new enough for CUDA 12.8,
that peft 0.19.1 + transformers 5.9.0 + torch 2.9.1 train correctly (June evidence is for ADAPTER EVALUATION with transformers 5.9.0 / peft 0.19.1;
the transformers version used for the June TRAINING is not recorded). The alternative stack tested on A100 in original_training/README.md
(torch 2.15.0, transformers 5.23.0, peft 0.21.3, datasets 5.2.0, accelerate 1.16.0) needs Python >=3.11.

Install commands for a NEW environment (do not run yet; Python must be >=3.11 if accelerate 1.16.0 is kept):
```
python3 -m venv ~/.venvs/benchson-train && source ~/.venvs/benchson-train/bin/activate
pip install "torch==2.9.1"
pip install "transformers==5.9.0" "peft==0.19.1" "accelerate==1.16.0" "datasets==5.2.0" "tokenizers==0.22.2" "huggingface-hub>=1.31,<2"
pip freeze > ~/ibm-benchson/env_check/benchson-train_versions.txt
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"   # must list sm_120 (on a GPU node)
```

## R0 preservation (no silent changes)
| item | R0 plan |
|---|---|
| data | original 3K render (sha256 7f1e9a8c…, order create->fix->modify), unshuffled file; June train-file hash still unconfirmed |
| split | int(0.9*3000)=2700 / last 300 (modify only), done inside train_lora.py unchanged |
| LoRA, lr, cosine, warmup_steps=0.05, batch 2x8, 3 epochs, 2048, masking, best-checkpoint by eval_loss | train_lora.py unchanged, default CLI |
| model | `--model_name` = local snapshot dir of revision c0650403… (script has no `--revision`; unpinned name would follow `main`) |
| initialization | original: unseeded before get_peft_model. Deviation needed for reproducibility: wrapper patches `peft.get_peft_model` to call `set_seed(S)` first (original script untouched); document S. A/B must use the same S |
| hardware/numerics | A100 80GB/torch 2.6 vs Blackwell/torch>=2.8: unavoidable, not bit-identical; compare statistically |
Record per run: `training_args.to_json_string()`, `pip freeze`, model snapshot hash, first-batch hash.

## Smoke test plan (after diagnostic + env check pass; not launched)
- Data: fixed 96-row subset of the R0 render chosen by deterministic rule, containing complete, partial and fully-masked rows; manifest saved; source files untouched.
- Run: original `train_lora.py` via an observer-only wrapper (runpy) with `--num_train_epochs 1`, output dir under scratch (disposable), local snapshot path as `--model_name`.
- Observers (no change to loss/optimizer): per-micro-batch loss and `num_items_in_batch`, pre-step grad finiteness, post-step parameter finiteness, **raise on any non-finite**, dump actual TrainingArguments and `config._commit_hash`, `torch.cuda.max_memory_allocated/reserved`, plus `nvidia-smi` sampling.
- After training: reload adapter with `PeftModel.from_pretrained` on the base and compare logits/loss on a fixed batch against the in-memory model.
- Differences from R0: 1 epoch, 96 rows, disposable output dir, wrapper observers. Everything else identical.
- Weights download (about 7 GB) needs separate approval.

## Next actions
1. Mac: rsync `scripts/bgu_env_check.sh` and `scripts/diagnose_loss.py` into a NEW dir on BGU (commands in the chat reply).
2. BGU compute node (interactive GPU allocation): `bash bgu_env_check.sh > ~/ibm-benchson/env_check/env_check_<ts>.txt`; paste the output.
3. After approval: create the new env, run `diagnose_loss.py` on CPU, then decide on the loss wrapper (only if non-finite).
