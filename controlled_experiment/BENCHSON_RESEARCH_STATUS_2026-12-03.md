# IBM Benchson — Research status (end of day, 2026-12-03)

Evidence labels: **[V]** verified from a file in this repository; **[R]** reproduced on BGU and reported from a job artifact that stays on the cluster (not in this repository; taken from the job records supplied during the day, not re-read here); **[U]** not yet verified.

**One-line state.** R0 and R1 are complete, evaluated and committed. R2 (aLoRA) is fully prepared and its full training job 25101417 is submitted; **R2 training completion has not been verified and no R2 evaluation or result exists.**

## 1. Research question
Does scaling task-specific JSON training data improve out-of-distribution exact-match performance? Follow-ups: a controlled LoRA vs activated LoRA (aLoRA) comparison, and focused data-complexity experiments.

## 2. Experiment matrix

| Run | Method | Train + validation | Train | Validation | Optimizer steps | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| R0 | LoRA | 3,000 | 2,700 | 300 | 507 | Trained and evaluated; frozen baseline |
| R1 | LoRA, scale only | 6,945 | 6,250 | 695 | 1,173 | Trained and evaluated; paired analysis done; committed (`b941835`) |
| R2 | aLoRA on the R1 data | 6,945 | 6,250 | 695 | 1,173 (planned) | Full training job 25101417 **submitted; completion not verified**; not evaluated |

- Model: IBM Granite 4.1 3B, revision `c0650403e44e78ec0262dab1c90914c65b196c4e`. LoRA: r=16, alpha=32, dropout=0.05, q/k/v/o and gate/up/down over 40 layers (280 adapted modules); 31,129,600 trainable parameters.
- Training correction used in R0/R1/R2: ZeroSafeTrainer handles micro-batches without supervised tokens.
- R1 training job 25046669: 1,173 steps, all essential checks passed; best saved checkpoint step 782 (validation loss about 0.0041324); final adapter sha256 `0d7042036d1be9db47a5e8063beb60f64ea0969f927bf1d5f96fb7bac3b1e594`. R1 test evaluation job 25052023: completed and verified on the original 450 test rows and 21 tasks; task hashes equal the June baseline.

## 3. Completed R0 / R1 results and conclusions

Exact match, percent; hard-9 unweighted is the June README headline metric; differences in percentage points.

| Metric | IBM June | R0 | R1 | R1 - R0 |
| --- | ---: | ---: | ---: | ---: |
| All-21 row-weighted (450 rows) | 77.11 | 74.89 | 77.56 | +2.67 |
| Hard-9 unweighted | 68.38 | 67.06 | 67.93 | +0.87 |
| All-21 unweighted | 81.31 | 79.78 | 80.39 | +0.61 |
| Hard-9 row-weighted (260 rows) | 67.69 | 65.00 | 68.46 | +3.46 |
| Create, hard-9 | 47.39 | 46.42 | 41.84 | -4.58 |
| Fix, hard-9 | 77.18 | 74.40 | 78.27 | +3.87 |
| Modify, hard-9 | 80.58 | 80.35 | 83.67 | +3.32 |

Paired row-level comparison (450 cases): both correct 315; R1 only 34; R0 only 22; both wrong 79. Exact sign test p = 0.1409. Paired bootstrap on hard-9: median +0.90 pp, 95% CI [-3.71, +5.40]. **Conclusion:** the R1 improvement seen in this single run is not statistically significant (the interval includes zero); this does not show the methods are equivalent.

Error analysis (see `results/r1_error_analysis/REPORT.md`): Create regressed by three rows over the 150-row family (hard Github tiers down, partly offset by `schemas`), mostly schema-valid outputs with missing optional fields or wrong values rather than more malformed JSON; Fix gains concentrate in Github_hard; Modify improves modestly. The new Create training rows are shorter (mean schema about 2,176 vs 4,096 characters), which is an association, not causal evidence. Two Create schema cases with remote `$ref` could not be rescored offline; published scores were kept and both models were correct on them.

### Caveats that apply to every comparison
1. R1 has more examples and more optimizer steps than R0 (1,173 vs 507): data volume alone is not isolated. R2 vs R1 does not have this confound (same data, same steps).
2. One run per arm: seed variance unknown.
3. Training prompts keep system, user and assistant roles; evaluation folds the system text into the user message (inherited from June; present in R0, R1 and R2).
4. Train/evaluation numerical regime: base parameters are BF16, adapter weights FP32; training runs the adapter branch under Accelerate's bf16 autocast, plain inference (lm-eval) does not. Plain inference does not mean the entire model runs in FP32. Pre-existing in R0 and R1, not specific to aLoRA.

## 4. R1 commit
`b941835` "Add R1 results and R2 aLoRA feasibility", 2026-12-03 17:12, 32 files, 8,486 insertions **[V]** (`git show --stat`). It holds the R1 plan, scripts, Slurm files, tests, comparison and error-analysis summaries, `EXPERIMENTS.md`, `R2_ALORA_FEASIBILITY.md` (audit sections 0-11) and the CPU check script. Raw R1 predictions (`r1_results/`) and the per-case discordant file were deliberately not committed.

## 5. R2 verification record (BGU)

| Job | What | Result |
| --- | --- | --- |
| 25099573 | Read-only CPU check (real tokenizer, PEFT 0.19.1 offsets) | PASS **[R]**: sequence `[100264, 78191, 100265]`; 450/450 evaluation prompts end with exactly one; 6,945 R1 rows checked |
| 25099974 | First bounded GPU smoke (54 + 6 rows, 12 steps) | FAILED_VERIFICATION, exit 4 **[R]**: only S02 failed (reloaded vs in-memory logits, max abs diff 1.25) |
| 25100181 | Read-only diagnostic of that adapter | **[R]** saved adapter equals best and last checkpoint; two reloads give identical logits |
| 25100223 | Second smoke with the S02 decomposition | FAILED_VERIFICATION **[R]**: S02a PASS (560 adapter tensors identical), S02b PASS, S02c and S02 FAIL with the same 0.890625 (noise floor 0.0) |
| 25100424 | Read-only autocast replica | **[R]** reproduced all recorded numbers exactly (autocast vs plain 0.890625; adapter vs base 38.4375 autocast, 38.75 plain; base-only autocast difference 0.0; zero difference before the invocation in all 40 layers) |
| 25100700 | Bounded GPU smoke with the fixed verifier | COMPLETED, exit 0, **29/29 checks, zero warnings** **[R]**; S02 and S02c 0.0 in the matched regime; 560 adapter tensors exact across memory, disk and reload; 362 frozen base tensors and 2 buffers identical; cross-regime gap 0.875 recorded as informational |
| 25101388 | Full CPU gate | **PASS [R]** (user-reported), including re-verification of the lm-eval activation probe of smoke run 25100700 |
| 25101417 | Full R2 aLoRA training (R1 data, 1,173 steps) | **Submitted; last reported state PENDING (2026-12-03 18:05). Completion NOT verified [U].** |

### S02 investigation (root cause and fix)
- **Symptom:** after training, reloading the saved adapter into a fresh base model gave logits differing from the in-memory trained model, failing check S02.
- **Root cause [V]+[R]:** not a serialization fault. Weights are bit-identical in memory, on disk and after reload. With `bf16=True`, Accelerate's `prepare_model()` (v1.16.0, read in source) stores a bf16-autocast `forward` wrapper in the Trainer model instance, so that instance computes the FP32 LoRA branch under autocast, while a freshly loaded model computes it in plain FP32. The base model is unaffected and the prefix before the invocation is unaffected (aLoRA prefix invariance holds in both regimes). Job 25100424 reproduced every number.
- **Fix [V]:** S02 and S02c compare the trained and the fresh instance in the same plain regime (`type(model).forward(model, ...)`, wrapper bypassed and never removed, check S02h); tolerance unchanged (noise floor + 1e-3). Training, data, tokens, targets and evaluation protocol unchanged. **Verified on GPU by 25100700.**
- **Not directly observed [U]:** the wrapper's presence on the trained instance at runtime was inferred from source and reproduced numerically, and was not recorded before the fix; the later smoke records it (S02g).

## 6. R2 pipeline implemented (local tests pass; nothing here has run on GPU unless listed in section 5)

- **Training:** `r2_full.py` (gate, forward audit), `r2_trainer.py`, `run_r2.py`, `r2_train.sbatch`, `r2_gate_cpu.sbatch`. Gate requires the full R1 manifest, CPU check PASS, a clean smoke run with unchanged scripts, and the verified lm-eval probe of that smoke run. Training adds a per-forward audit (280 modules, offsets equal to the independently computed ones).
- **Strict gate (additive):** `r2_gate_strict.py`, `r2_gate_strict_cpu.sbatch` = the gate plus T01-T12 each present once and passing, with T07 (training forward passes, at least 81) and T08 (evaluation forward passes, at least 1) required by identifier, essential flag and stated pass count. No file used by job 25101417 was changed for it.
- **Evaluation:** `eval_r2_plan.py`, `eval_r2_preflight.py`, `run_eval_r2.py`, `r2_lm_eval_entry.py` (counts the offsets PEFT passes to the aLoRA variant, per batch rows and padded length), `compare_r2.py` (reuses `compare_r1.py` statistics: hard-9 unweighted primary, all-21 row-weighted and unweighted, hard-9 row-weighted, Create/Fix/Modify, sign tests, paired bootstrap), `eval_r2_prepare_cpu.sbatch`, `eval_r2.sbatch`. The unchanged R0/R1 protocol (450 rows, 21 tasks, lm-eval 0.4.10, zero-shot, greedy, 2048 new tokens, batch 8). Results only under `eval_runs_r2/`.
- **Batch-size-8 probe:** `r2_eval_batch_probe.py` runs the production command restricted to 2 documents per task (42 documents) three times: adapter through the observer, adapter plain, base-model control. It verifies offsets per row in every prefill pass and decode step, document and module-call accounting (docs x 280), real padding and a partial batch, prompt endings, identical arguments and responses with and without instrumentation, a failing verdict on the base control, and detection of 11 injected faults. `run_eval_r2.py --preflight-only` runs it; the full evaluation is refused without a PASS probe of the same adapter and the same instrumentation code.
- **Local tests (2026-12-03, all OK):** test_eval_r2 51, test_r2_full 29, test_r2_smoke 55, test_r2_alora_cpu_check 24, test_eval_r1 33, test_r1_plan 38, test_r1_smoke 29, test_r1_error_analysis 12, test_r0_baseline_artifacts 8, test_eval_r0_plan 104. The torch, PEFT and lm-eval code paths are not exercised locally (fakes only).
- **Transfer:** the evaluation infrastructure and the batch probe were reported as transferred to BGU **[user-reported; not verified from here]**. Compare checksums before relying on it (section 9).

## 7. Remaining runtime verification (all **[U]**)
1. Job 25101417 finishes COMPLETED, exit 0, with every training check (R2T01-R2T08, D, G, S including S02, S02a-S02c, S02h), `checksums.json`, 1,173 steps and a clean forward audit.
2. The identity record proves the final adapter belongs to that run (CPU preflight `eval_r2_prepare_cpu.sbatch`).
3. The batch-8 probe PASSes on the final adapter: offsets [3] on every row of every prefill pass and decode step; accounting; whether lm-eval de-duplicates or reorders requests; instrumentation transparency; the base control fails verification. If the 450 x 280 prefill invariant does not hold with lm-eval's real batching, the expectation must be revised before the full run.
4. The full evaluation: 450 rows, 21 tasks, task hashes equal June's, activation audit PASS, then `compare_r2.py`.
5. Optionally re-verify smoke run 25100700 with the strict T07/T08 gate.
6. Verify that the code transferred to BGU is byte-identical to the repository.

## 8. Supervisor requirements and remaining research directions
As recorded in the project files; the original wording could not be re-checked here.
- **Done in preparation, pending results:** an activated LoRA comparison on identical data and splits; examination of invocation tokens (verified: `[100264, 78191, 100265]`, the assistant header) and of the targeted modules (R2 uses R1's 7 target types over 40 layers = 280 modules; June's aLoRA used q/k/v/o with r=32/alpha=64, so June's aLoRA vs v2 LoRA was not technique-isolated).
- **Not started:** increasing complexity one task family at a time (Create first, informed by the paired error taxonomy); the 80/20 standard/complex mix experiment that was to follow the scale-only run.
- **Standing constraints:** keep the 450 test rows unchanged; never modify or push to the original HF dataset `aviv1ron1/Benchson`; research results go to the team's own repository (branches main / scale-only-7k / mixed-80-20 as agreed; branch state not checked here).
- **Other directions:** more seeds to measure noise; a compute-controlled R1 at 507 steps; adapter latency and KV-cache reuse only in a benchmark with real prefix reuse, separate from accuracy; the open strategic question of external evidence that Benchson training transfers (the June adapters did not transfer to JSONSchemaBench).

## 9. Next session (nothing below has been run)

```bash
# 1. Training job state (BGU)
squeue -j 25101417 -o "%i %T %M %R"; sacct -j 25101417 --format=JobID,State,Elapsed,ExitCode,MaxRSS
ls ~/ibm-benchson/r2_runs/; cat ~/ibm-benchson/r2_runs/r2-25101417-r0/status.json

# 2. Transferred code equals the repository (run in both places and compare)
cd <transfer root>/controlled_experiment && sha256sum scripts/*r2*.py scripts/run_eval_r2.py scripts/compare_r2.py slurm/*r2*.sbatch | sort -k2 > /tmp/r2.sha

# 3. Optional, CPU: strict gate on the smoke run
mkdir -p r2_logs && sbatch --partition=<cpu partition> --export=ALL,R2_SMOKE_RUN_DIR=$HOME/ibm-benchson/r2_smoke_runs/r2smoke-25100700-r0 controlled_experiment/slurm/r2_gate_strict_cpu.sbatch

# 4. Only after training is COMPLETED and verified, and with approval:
mkdir -p eval_logs && sbatch --partition=<cpu partition> controlled_experiment/slurm/eval_r2_prepare_cpu.sbatch
sbatch --time=01:30:00 --export=ALL,EVAL_PREFLIGHT_ONLY=1 controlled_experiment/slurm/eval_r2.sbatch          # GPU preflight + batch-8 probe
# read ~/ibm-benchson/eval_runs_r2/eval-r2-<preflight job>-r0/batch_probe/batch_probe.json  (verdict must be PASS)
sbatch --export=ALL,BATCH_PROBE_JSON=$HOME/ibm-benchson/eval_runs_r2/eval-r2-<preflight job>-r0/batch_probe/batch_probe.json controlled_experiment/slurm/eval_r2.sbatch

# 5. Comparison (header of scripts/compare_r2.py lists all arguments)
python controlled_experiment/scripts/compare_r2.py --r2-dir ~/ibm-benchson/eval_runs_r2/eval-r2-<eval job>-r0 --r1-dir controlled_experiment/r1_results/eval-r1-25052023-r0 \
   --r0-dir controlled_experiment/r0_results/eval-25042347 --june-results original_training/reference/results_v2.json --out-dir <new dir>
```

The probe against the smoke adapter (`r2smoke-25100700-r0/train_output`) is possible earlier but is informational only (not bound to the final adapter) and uses a GPU; do not start it while it could disturb the training job.

## 10. GitHub archival state
- Commit: reviewed scripts, Slurm templates, tests, the three documents (this file, `EXPERIMENTS.md`, `R2_ALORA_FEASIBILITY.md`).
- Keep out of Git: `.idea/`, `r1_results/` and any raw predictions, `results/r1_error_analysis/discordant_cases.jsonl`, adapter weights, Hugging Face caches, logs and scratch outputs. Slurm files reference `~/ibm-benchson/...` and the account name used by the already committed R0/R1 files; no tokens or absolute local paths were found in the staged set.
- Record job IDs, hashes and library versions with every result; never overwrite frozen R0/R1 outputs.

## 11. Addendum 2026-12-04: job 25101417 and the retrospective verification
- Job 25101417 finished training (1,173 steps, best checkpoint-1173) with status FAILED_VERIFICATION, exit 4 [R, user-reported]. The only failed essential check is R2T05, a wrongly specified unconditional clause (details and exact reconciliation: R2_ALORA_FEASIBILITY.md 12.5). All per-pass activation criteria passed (0 violating passes).
- Implemented and tested locally, not run on BGU: `scripts/r2_retro_verify.py` + `slurm/r2_retro_verify_cpu.sbatch` (CPU, writes one new record under ~/ibm-benchson/r2_retro/), retro-aware evaluation gate (`--retro-record` / `R2_RETRO_RECORD`), corrected audit for future runs, archive `historical/job25101417/`, tests `tests/test_r2_retro_verify.py`.
- Limits: aggregate evidence only; hash binding, not a signature; run status stays FAILED_VERIFICATION. R2 is not evaluated; evaluation must not start before the retrospective record exists and rechecks.
- Next: (1) run the CPU verification job, (2) `recheck`, (3) only then evaluation preparation with `R2_RETRO_RECORD`, followed by the batch-8 probe and the strict gate as before.

## 12. Addendum 2026-12-07: R2 closed
- R2 evaluation (job 25174979, COMPLETED, exit 0) done after retrospective verification and gates (all PASS) [R]. Primary comparison: hard-9 unweighted exact match R2 64.15 vs R1 67.93, -3.77 pp, 95% [-7.99, +0.30], not significant; all-21 row-weighted 73.56 vs 77.56, -4.00 pp, [-7.11, -1.11], sign test p = 0.0198; paired 313 / 83 / 36 / 18 [V]. Single training run per arm; intervals reflect test-set sampling only.
- Analysis products: `scripts/analyze_r2_errors.py`, `scripts/r2_config_comparison.py`, `results/r2_error_analysis/` (REPORT.md, summary.json, case_selection.json), `results/r2_config_comparison/`, `R2_RESEARCH_REPORT.md`, `results/r2_vs_r1_vs_r0_vs_june/` (sanitized comparison), `tests/test_r2_error_analysis.py` (32 tests).
- Findings (descriptive): fewer invalid-JSON outputs and more well-formed wrong outputs for R2; deficit in Fix/Github_hard, Modify/Github_hard, Create/schemas; supplementary stricter criterion shows the same deficit; official `exact_match` ignores extra output leaves; shared training truncation is not a demonstrated cause. IBM June aLoRA has 20,971,520 trainable parameters (derived); R2 is not a reproduction of it.
- Hypothesis only: activation at the assistant boundary may limit adapter involvement in input processing; alternatives listed in the report. No claim about aLoRA in general, JSONSchemaBench, latency, throughput or KV-cache efficiency.
- Open: JSONSchemaBench; combined IBM-shaped aLoRA (r32, alpha64, attention-only) on the frozen data; isolated rank, module and layer selection; alternative invocation positions; dataset-complexity increases; multiple seeds and compute-matched runs. Nothing below has been started.
