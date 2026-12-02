# R0 benchmark evaluation: protocol, fidelity risks, run instructions

Purpose: decide whether the R0 adapter (job 24563938, `r0-24563938-r0/train_output`) reproduces IBM's published Benchson performance, not merely its training loss.
Status: PREPARED, NOT RUN. Labels: [V] verified from files, [I] inferred, [U] unverified / missing.

## 1. Original protocol

| Item | Value | Source |
|---|---|---|
| Harness | lm-evaluation-harness 0.4.10, `--model hf`, tasks from `lm_eval_tasks/` | [V] June `results_v2.json` |
| Command | `lm_eval --model hf --model_args pretrained=ibm-granite/granite-4.1-3b,peft=<adapter> --tasks benchson_tiers --include_path lm_eval_tasks --apply_chat_template --log_samples --batch_size 8 --device cuda:0` | [V] README + June config (batch 8 is in the June config, absent from the README line) |
| Tasks run | 21 = 3 families (create/fix/modify) x 7 tiers; headline uses 9 of them | [V] |
| Split | `test`, 450 rows (150 per family), no `--limit` | [V] |
| Decoding | `generate_until`, greedy (`do_sample false`, `temperature 0.0`), `max_gen_toks 2048`, stop `"\n\n\n\n"`, 0-shot, `repeats 1` | [V] YAML = June config |
| Prompt | system + user joined with `"\n\n"` into one user turn, then the chat template | [V] `utils.py` |
| Metrics | json_validity, schema_compliance, semantic_fidelity, exact_match (valid AND schema-compliant AND fidelity >= 1.0), change_fidelity (fix/modify); mean over rows | [V] |
| Model | revision c0650403e44e78ec0262dab1c90914c65b196c4e, bf16, seeds 0/1234/1234/1234, bootstrap_iters 100000 | [V] |
| Chat template | sha256 fed2756d...d476, equal to the R0 tokenizer's | [V] |
| June environment | transformers 5.9.0, torch 2.6.0+cu124, Python 3.12.11, A100-SXM4-80GB, 2026-06-29 | [V] |

### The nine configurations
They are Benchson task x tier combinations: {create, fix, modify} x {Github_medium, Github_hard, schemas}. They are NOT JSONSchemaBench tasks.
Github_* rows are Benchson instances whose schemas come from JSONSchemaBench (row `source` = "jsonschemabench"); `schemas` rows come from JSONSchemaStore. JSONSchemaBench's own benchmark is not run. [V] (checked on the test rows).

## 2. Baseline (recomputed from per-tier k/n in the June artifacts)

| | create | fix | modify | mean |
|---|---|---|---|---|
| June v2 LoRA, unweighted mean of 3 tiers (the README headline) | 0.4739 | 0.7718 | 0.8058 | 0.6838 |
| June v2, row-weighted over 260 hard rows | 0.4362 | 0.7614 | 0.8718 | 0.6769 |
| June base model (unweighted) | 0.3272 | 0.6488 | 0.6589 | 0.545 |
| June aLoRA (unweighted) | 0.4009 | 0.7232 | 0.7916 | 0.6386 |

v2 k/n per tier (Github_medium, Github_hard, schemas): create 13/20, 15/33, 13/41; fix 24/28, 34/48, 9/12; modify 24/28, 42/47, 2/3.
The 0.684 headline is an unweighted mean of nine tier values, so the 3-row modify/schemas tier (2/3) carries the weight of a 47-row tier. All 21 tiers, row-weighted over 450 rows: base 0.6378, v2 0.7711, aLoRA 0.7289.

## 3. What the runner does
- `scripts/eval_r0_plan.py` (stdlib): baselines, protocol checks, derived task directory, data/adapter checks, verification of lm-eval output, comparison, bootstrap.
- `scripts/eval_r0_preflight.py`: `prepare` (all static checks, writes a derived copy of `lm_eval_tasks` into a fresh directory) and `check`.
- `scripts/run_eval_r0.py`: preflight, then `python -m lm_eval` with the exact CLI above, then verification, `predictions.jsonl`, `comparison_vs_june_v2.json`, `r0_aggregates.json`, `status.json`. Modes `r0` / `base` (control).
- `slurm/eval_r0.sbatch`: 1 x rtx_pro_6000, 8 CPU, 64G, 3 h, `--no-requeue`, offline HF, new run directory per attempt.

Guarantees: no training code or imports (torch only lazily in a GPU check); adapter hashed before and after (any change fails the run); only `test.jsonl` files whose sha256 equals the published manifest are accepted; the original `lm_eval_tasks/`, datasets and results are never written (the derived copy differs only in the three dataset blocks, hub id -> local test JSON); no downloads (offline env required on BGU).
Exit codes: 0 completed, 2 preflight failed, 3 lm-eval failed, 4 verification failed. `--smoke-limit N` is labelled SMOKE_ONLY and is not comparable.

## 4. Unavoidable or documented deviations
1. torch: June used 2.6.0+cu124; sm_120 (RTX PRO 6000) needs a cu128 build. Greedy bf16 output can differ slightly across GPU/torch. [V] mismatch, effect [U]
2. lm-eval 0.4.10 must be present in the evaluation environment; the training env probably lacks it [U]. Newer versions are a warning, not a silent pass.
3. Dataset loaded from the local published test JSONL instead of the Hub (Hub id is redacted in June's results). Equivalence rests on sha256 = published manifest, row/tier counts = June `n-samples`, and (after the run) `task_hashes` equal to June's [V for files, check on run].
4. `revision`: June used `main` (resolved sha c0650403). Default keeps the June argument; the offline cache must resolve to that snapshot. `--pin-revision` is an option and is recorded as a deviation.
5. Prompting uses one merged user turn while training used separate roles. Same as June, so not a deviation, but a standing risk to the absolute level.
6. jsonschema / deepdiff versions in June are unrecorded [U]; the BGU versions are logged.

## 5. Missing evidence (not reconstructed)
June per-sample outputs (only aggregates exist, so comparison is aggregate-level); June jsonschema/deepdiff versions; the unredacted dataset id; June's training-time package versions; measured evaluation GPU memory and runtime on the RTX PRO 6000.

## 6. Interpreting the result
The comparison with June is against a single June run. The bootstrap in `comparison_vs_june_v2.json` captures test-set sampling noise only (R0 documents resampled, June counts as Bernoulli), not run-to-run variance (initialisation, hardware). With 3 to 48 rows per tier, differences of a few points on a tier are within noise. Also run `--mode base` as a control: it should land near June base (0.545); a large gap there points at the evaluation environment, not the adapter.

## 7. Resource estimate (conservative, unmeasured)
June v2 took 2901 s and base 1621 s on an A100 80GB, batch 8, generation up to 2048 tokens. [V] Request 3 h on one RTX PRO 6000 (95 GiB): weights about 7 GiB in bf16 plus KV cache for batch 8; training reserved 58 GiB, so inference should fit with a wide margin [I]. 64G host RAM, 8 CPUs. Time and memory on this GPU [U] until the smoke run.

## 8. Running on BGU (nothing here has been run)
Transfer root (e.g. `~/ibm-benchson/eval_root/`) must contain `controlled_experiment/`, `lm_eval_tasks/`, `original_training/reference/`, `data_published/7962b0947f7d/` (published_manifest.json and original_files/*/test.jsonl). Do not copy train files.
1. Environment: `$EVAL_VENV` (default `~/.venvs/benchson-eval`) with lm_eval==0.4.10, torch cu128, transformers 5.9.0, peft, jsonschema, deepdiff (separate approved step; do not alter `benchson-train`).
2. Preflight only: `mkdir -p eval_logs && sbatch --time=00:20:00 --export=ALL,EVAL_PREFLIGHT_ONLY=1 controlled_experiment/slurm/eval_r0.sbatch`
3. Smoke (not comparable): `sbatch --export=ALL,EVAL_SMOKE_LIMIT=5 controlled_experiment/slurm/eval_r0.sbatch`
4. Full R0: `sbatch controlled_experiment/slurm/eval_r0.sbatch`; control: `sbatch --export=ALL,EVAL_MODE=base controlled_experiment/slurm/eval_r0.sbatch`
Outputs land in `~/ibm-benchson/eval_runs/<run-id>/`.
