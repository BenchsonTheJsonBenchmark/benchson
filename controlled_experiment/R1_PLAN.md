# R1 – scale-only experiment: original 3K + new 4K

Readiness: **NOT READY to launch.** Code, split and local tests are done and pass; the tokenization-dependent preflight (`prepare` + `check`) has not been run because it needs BGU. Labels: [V] verified locally, [I] inferred, [U] unverified.

## 1. Data audit (7K release)
- [V] 7000 rows = 3000 original + 4000 new (create 1334 / fix 1333 / modify 1333 new). Inputs match pinned sha256 (render 7K `2dde3ce4...`, release train/test files, `row_origin.tsv`).
- [V] 0 new rows share schema content with Test. 16 original rows (11 train, 5 val) do - inherited from R0, unchanged.
- [V] Record ids repeat, so all checks use content hashes.
- [V] 55 new rows repeat an earlier row's (task, schema, input) and are excluded (`r1_excluded_rows.tsv`). This is a documented decision; override by editing the filter in `r1_plan.build_split`.
- [V] New rows reuse schemas from the original train pool (controlled reuse, not new schema diversity). The new data is simpler than the original (quality audit).
- [U] Class counts / supervised tokens for the new rows (3 `fully_masked_no_target_tokens` rows known) are checked by `prepare` on BGU.

## 2. R1 split (built and verified on real data)
- Train 6250 = the 2700 R0 train rows (byte-identical, first) + 3550 new (create 1276, fix 1220, modify 1054 new). Validation 695 = R0's 300 + 279 forced modify rows + 116 extension rows (58 create, 58 fix). File = 6945 rows, parsed by the unmodified `train_lora.py` 90/10 rule (`int(0.9*N)=6250`).
- No schema appears in both splits within the same task. 0 rows trimmed. Deterministic (seed 0).
- Why not keep the R0 validation set alone: the 90/10 rule forces V = ceil(T/9), so 300 rows cannot validate a 6250-row train file.

## 3. Implications of the R0 validation set being modify-only
- R0 validation = 300 modify rows only (tiers schemas 145, Kubernetes 109, Snowplow 46). R0's best-checkpoint selection and eval_loss therefore reflected modify only.
- 806 new rows share a schema with that set (279 same-task modify). Naively adding the new rows to train would leak validation schemas into training; the builder moves those 279 into validation instead.
- R1 validation is 83 percent modify (579/695) and adds create/fix rows, so **eval_loss is not comparable with R0's**. Comparability comes from the Test evaluation, not the validation loss. Post-hoc: score the R0 adapter on the R1 validation set (GPU, later) to get a comparable number.
- Tier-coverage confound: R0 train modify has no `schemas` or Snowplow tier rows; R1 adds 248 modify `schemas` rows. An improvement on modify_schemas tasks mixes scale with new tier coverage. Report it as such.

## 4. Configuration (unchanged from R0 unless listed)
Same model and revision, tokenizer, LoRA, optimizer (`adamw_torch`), LR 2e-4 cosine, warmup 0.05, batch 2 x GA 8, max_len 2048, bf16, seed 42, 3 epochs, same evaluation protocol.
Differences (also in `r1_plan.DIFFERENCES_FROM_R0`): data file (6945 rows), 391 steps per epoch / 1173 total (R0: 169 / 507, x2.31), per-epoch adapter snapshots (copy only), run ids `r1-<job>-r<attempt>`, output under `r1_runs`, inputs under `r1_inputs_v1`.
Time [I, not measured]: about 1.3-1.6 h; sbatch limit 4 h.

## 5. Data size vs compute
R1 has more data and more optimizer steps. To separate them: (a) R0 data trained for 7 epochs (1183 steps, about the same supervised tokens as R1's 1173) - optional control run, not yet run; (b) the per-epoch R1 snapshots (epoch 1 = step 391, which is not LR-schedule matched to R0's step 507, so only indicative). Claim "scale only" only after control (a) or with that caveat stated.

## 6. Files
New: `scripts/r1_plan.py`, `r1_preflight.py`, `run_r1.py`, `r1_trainer.py`, `freeze_r0_baseline.py`, `slurm/r1_train.sbatch`, `tests/test_r1_plan.py`, `manifests/r0_frozen_baseline.json`, this file and `R0_FROZEN_BASELINE.md`. R0 modules, originals and datasets untouched.
Still to do (evaluation side, small): an `EVAL_LABEL` for the run-id prefix in `eval_r0.sbatch`; generalize `compare_r0_june.py` to R1 vs R0 vs June.

## 7. Local tests
`python3 -m unittest controlled_experiment.tests.test_r1_plan` (38 tests incl. real-data split numbers). Other suites also pass; torch tests skip locally (BGU only).

## 8. Transfer (Mac to BGU, no large files created on the Mac)
Copy to `~/ibm-benchson`: the new scripts, `slurm/r1_train.sbatch`, `original_training/scripts/train_lora.py`, `results/token_analysis/token_stats.json`; sources into `~/ibm-benchson/r1_sources`: `prepare_original_3k.jsonl`, `prepare_release_7k.jsonl`, `release_7k/{create,fix,modify}/{train,test}.jsonl`, `release_7k/row_origin.tsv`. (The 7K files are large; transfer from where they already live, or regenerate on BGU.)

## 9. Next safe command (BGU CPU, after you decide to access BGU)
Step 0, capture adapter hash: `python3 controlled_experiment/scripts/freeze_r0_baseline.py --r0-run-dir ~/ibm-benchson/r0_runs/r0-24563938-r0 --eval-run-dir <eval run dir> --out ~/ibm-benchson/r0_frozen_baseline_bgu.json`
Then: `python3 controlled_experiment/scripts/r1_preflight.py prepare --sources-dir ~/ibm-benchson/r1_sources --snapshot-dir <model snapshot> --token-stats controlled_experiment/results/token_analysis/token_stats.json --out-dir ~/ibm-benchson/r1_root/r1_inputs_v1` and then `r1_preflight.py check`. Launch only if both pass.
