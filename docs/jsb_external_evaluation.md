# JSONSchemaBench external generalization evaluation (Base, R0, R1)

Status: all six runs (Base, R0, R1 x budgets 256/4096) completed and analyzed; final results, integrity report, figures and error analysis are in `controlled_experiment/results/jsonschemabench/` (see its README.md and Section 10 below). R2/aLoRA is out of scope.
Evidence labels: [V] verified, [D] design decision, [I] inference, [U] unknown.

## 1. Purpose and scope

Evaluate Base, R0 and R1 (the existing, verified identities) on the three official lm-eval JSONSchemaBench (JSB) tasks `jsonschema_bench_easy/medium/hard`, 2-shot, scored with the
official metrics `json_validity` and `schema_compliance`. Additional JSB categories (Glaiveai2K, Snowplow, Kubernetes, JsonSchemaStore) are a possible later extension and are not part
of this evaluation. Historical IBM A2 values are reference points only; no setting is tuned to reproduce them and IBM v1/v2 are not assumed to equal R0/R1.

## 2. Populations (frozen: `controlled_experiment/jsb_eval/frozen/`)

| Population | Easy | Medium | Hard | Total | Definition |
|---|---|---|---|---|---|
| Official | 577 | 586 | 368 | **1,531** | all official test examples, including the demonstration leak below |
| Training-Clean | 495 | 418 | 87 | **1,000** | Official minus training exposure, demonstration schemas and duplicate schemas |
| Strict Unseen (primary) | 480 | 389 | 38 | **907** | Training-Clean minus every schema already used in earlier Benchson evaluations |

Nested: Strict Unseen is contained in Training-Clean, which is contained in Official. One inference run over the 1,531 official examples serves all three populations (the clean
populations are selected afterwards by the manifest, so no extra generation is needed).

Exclusion criteria, applied per canonical-content group (a canonical duplicate of an excluded schema is excluded too; of the survivors only the first member in the order easy, medium,
hard, then lm-eval `doc_id` is kept):

1. Training exposure (R1 superset = all 7,000 training rows of `release/scale-only-7k`, which contains R0's 3,000 original rows): the JSB id, the canonical content hash
   (`data_generation.published.schema_hash`) or the structure hash (`data_generation.anchor.structure_hash`, annotations stripped) appears there. 528 examples.
2. Demonstration schemas: content equal to one of the two official few-shot demonstrations. 1 example (below).
3. Duplicate content inside the official test split (identical canonical content): 2 further examples removed as the later copies (3 duplicate marks in total, one of them also
   training-exposed).
4. Strict only: id, content or structure also in Benchson Test (450) or Extended Test V2 (2,100): 93 further examples.

Every example carries its flags, canonical content hash, structure hash and exclusion reasons in `manifest.jsonl`; `populations.json` holds the counts, the first-cause waterfall
(528 + 1 + 2 + 93 = 624 excluded from Strict Unseen, 907 kept), the overlapping reason counts, the input hashes and the id lists.

Reconciliation of the earlier 907 / 908 discrepancy: the rough audit script did not remove the demonstration example. Without demonstration exclusion the same procedure gives
Training-Clean 1,001 and Strict 908; with it 1,000 and 907. Both variants are recorded in `populations.json` under `reconciliation`. The frozen figure is 907.

Caveat: these exclusions do not remove possible pretraining contamination of Granite; that is unknown [U].

## 3. Official lm-eval configuration, as verified [V]

Source: lm-eval v0.4.10 (the PyPI wheel and the git tag agree; vendored byte for byte in `controlled_experiment/jsb_eval/upstream_lm_eval_0.4.10/` with pinned sha256).

- Dataset: `epfl-dlab/JSONSchemaBench`, unpinned on the hub; here the pinned revision `5bd0f4640badc6f3f02df796421d21cb0ca0b141` from local parquet (deviation, deliberate).
- Prompt: `description` + `JSON schema: {{json_schema}}\n\nJSON object: ` with 2 demonstrations (`fewshot_config` sampler `first_n`, samples 0 and 1 of 6 inline samples),
  target delimiter " ". Quirks kept unchanged: `doc_to_text` is a single-quoted YAML string, so the prompt contains the literal characters backslash-n, not newlines; the description is
  joined to the first line without a separator.
- Generation: the task sets no `generation_kwargs`, so lm-eval's implicit defaults apply: temperature 0, no sampling, **max_gen_toks 256**, stop sequence **"\n\n"**. These are made
  explicit in the derived tasks (a test proves the explicit 256 configuration equals the implicit defaults).
- Metrics: `json_validity` and `schema_compliance` (mean) from the upstream `metrics.py` (Draft 2020-12 with a FormatChecker plus custom ipv4/ipv6/uuid). `schema_compliance` depends
  on which optional `jsonschema[format]` libraries are installed (e.g. `rfc3339-validator` for date-time); the format inventory is recorded in every run's status and in the cache identity.
- Demonstration leak: demonstration 0 is the content of official test example `jsb::Github_easy::o27037`, so that test example contains its answer in its own prompt. It stays in
  the Official population (full official evaluation preserved) and is excluded, with its canonical duplicates, from both clean populations. Demonstration 1 equals a JSB training example.

## 4. Generation budgets

Two real inference configurations, never one derived from the other:

| | max_gen_toks | stop | role |
|---|---|---|---|
| official-style | 256 | "\n\n" | methodological comparison / sensitivity |
| extended | 4096 | "\n\n" | primary generalization evaluation |

Everything else is identical (greedy, bf16, batch 8, chat template, `--fewshot_as_multiturn`, same prompts, same manifest). `--fewshot_as_multiturn` follows the upstream README's
recommendation [D]; `--no-fewshot-as-multiturn` exists but is a different prompt configuration with a different cache identity. Prompt and generated token counts are recorded per
example (the generated count by re-tokenizing the stored response); `finish_reason_inferred` is `length` when the generated count is within 2 tokens of the budget and
`stop_or_eos` otherwise. It is inferred because lm-eval does not log finish reasons [I]. Three different lengths must not be confused: the PROMPT length (tokens of the 2-shot chat prompt; completed runs: min 643, median 1,047, p90 2,701, p99 6,316, **max 7,591**,
identical in all six runs; per difficulty: Easy max 1,266, Medium max 2,616, Hard max 7,591; 154 of 1,531 prompts exceed 2,700 tokens and 69 exceed 4,096), the GENERATION budget (`max_gen_toks`, 256 or 4096 new tokens, independent of the prompt),
and the MODEL context length (lm-eval reported `max_length` = 131,072 in the completed runs). The largest prompt plus the largest budget (7,591 + 4,096 = 11,687) is far below the reported context length, so no prompt or generation was
truncated by the context window [V from run artifacts]. An earlier estimate in this document (about 2.7K maximum) was wrong: 2.7K is the 90th percentile.

## 5. Statistics (`analyze_jsb.py`, fixed before any result)

Paired schema-clustered bootstrap: cluster = canonical content hash, B = 10,000, seed 20261220, 95% percentile interval, bootstrap p-value 2 x min(tail shares) with +1 smoothing.

- Primary (one test): R1 - R0, `schema_compliance`, Strict Unseen, 4096, three subsets pooled.
- Secondary families, Holm within each family and never pooled: S1 R0-Base and R1-Base (strict, 4096); S2 R1-R0 on Training-Clean and Official (4096); S3 the 256 budget
  (R1-R0, R0-Base, R1-Base, strict); S4 `json_validity` (strict, 4096, three contrasts); S5 easy/medium/hard for R1-R0 (strict, 4096; the 38 hard examples are underpowered, exploratory).
- Everything else (other subset effects, 256-vs-4096 within a model, token and finish statistics, discordant counts) is descriptive: intervals only.

## 6. Components

| File | Role |
|---|---|
| `controlled_experiment/scripts/jsb_manifests.py` | builds and freezes the manifests (refuses to overwrite) |
| `controlled_experiment/jsb_eval/frozen/` | `manifest.jsonl`, `populations.json`, `SHA256SUMS.txt` |
| `controlled_experiment/jsb_eval/upstream_lm_eval_0.4.10/` | byte-identical upstream task files, `metrics.py`, `defaults.py` |
| `controlled_experiment/scripts/jsb_eval.py` | derived tasks, run configuration, cache identity, per-example predictions |
| `controlled_experiment/scripts/run_eval_jsb.py` | runner: `--dry-run`, `--preflight-only`, `--smoke`, full run, requeue-safe cache |
| `controlled_experiment/scripts/analyze_jsb.py` | the pre-specified analysis |
| `controlled_experiment/slurm/eval_jsb.sbatch`, `eval_jsb_prepare_cpu.sbatch` | GPU job and CPU preparation |
| `controlled_experiment/scripts/verify_bgu_jsb_env.sh` | read-only BGU environment inspection |
| `controlled_experiment/deploy/jsb/` | file list, checksums and staging script of the isolated root `~/ibm-benchson/jsb_eval_root` |
| `controlled_experiment/tests/test_jsb_eval.py` | focused regression tests |

The deployed ExtV2 code and its manifest are not modified; `extv2_cache.py`, `extv2_eval.py`, `eval_r0_plan.py` and `run_eval_extv2.py` are imported for their generic helpers only
(a test checks that they still match the ExtV2 deployment manifest). Caches live in `~/ibm-benchson/eval_runs_jsb/response_cache/`, identity format `jsb-response-cache/1`, one
directory per model/adapter, dataset revision plus manifest, prompt configuration, budget, smoke flag, runtime versions and format-checker inventory; a different identity is refused and
a single writer lock prevents concurrent use.

## 7. Procedure on BGU (each step needs explicit approval)

1. Read-only environment check: `source ~/.venvs/benchson-eval/bin/activate && bash verify_bgu_jsb_env.sh` (can be run from a copy of the script).
2. Deploy the isolated root (Mac): `BGU_SSH=<user@host> bash controlled_experiment/deploy/jsb/stage_and_sync_jsb_eval_root.sh`.
3. CPU preparation: `cd ~/ibm-benchson/jsb_eval_root && mkdir -p eval_logs && sbatch controlled_experiment/slurm/eval_jsb_prepare_cpu.sbatch`.
4. GPU smoke (24 examples, both budgets, 32 GB host RAM, one RTX PRO 6000): `KIND=r1 BUDGET=256 SMOKE=1 sbatch --time=00:45:00 controlled_experiment/slurm/eval_jsb.sbatch` and the same with `BUDGET=4096`.
5. Full runs: `KIND=<base|r0|r1> BUDGET=<256|4096> sbatch --time=04:00:00 controlled_experiment/slurm/eval_jsb.sbatch` (six runs).
6. Analysis: `python analyze_jsb.py --pred base:256=... --pred r1:4096=... --out-dir <new dir>` over the six completed runs.

## 8. Runtime estimate [I]

Evidence: Extended Test V2 at batch 8 took 5,095 s for 1,876 generations (R0) and 3,489 s for 1,724 (R1) with a 4096 budget and much longer prompts and outputs than JSB.
JSB: 1,531 generations, 192 batches of 8, prompts 0.6-7.6K tokens (median 1.0K), JSON outputs stopped by "\n\n".

- 256 tokens: about 15-30 minutes per model, hard upper bound about 45 minutes (192 batches x 256 steps).
- 4096 tokens: about 1-1.5 hours per model expected; runaway generations (no "\n\n", no EOS) extend a batch to 4096 steps (about 2 minutes), so the pessimistic case is about 3 hours; the
  cache makes a resubmission after a time limit continue instead of restart.
- Smoke: 5-10 minutes per budget including model load. Total for all six full runs: about 5-6 GPU hours.
Host memory: 32 GB is the starting request; the job samples resident memory every 30 s (`hostmem-<run>.csv`) so the request can be adjusted from the smoke measurement. GPU memory was expected to be below the ExtV2 peak of 34 GiB (the completed runs show prompts up to 7,591 tokens, 90% below 2.7K tokens; the pre-run estimate of a 2.7K maximum was incorrect).

## 9. Limitations and risks

- Possible pretraining contamination of Granite is unknown and is not removed by any exclusion.
- Strict Unseen contains few hard schemas (38); hard-subset conclusions are exploratory.
- `schema_compliance` depends on the installed jsonschema format libraries; if the BGU environment lacks them, format-bearing schemas are checked less strictly than with `jsonschema[format]`.
  The inventory is recorded and must be identical across all six runs (the analysis refuses mixed inventories).
- `--fewshot_as_multiturn` and the unpinned-vs-pinned dataset are deliberate deviations from a bare `lm_eval --tasks jsonschema_bench_*` call; the 256-token run is the closest to it.
- Finish reasons are inferred, not logged; the stop condition "\n\n" truncates any output that contains a blank line.
- After a resumed run, remaining requests are batched differently from an uninterrupted run (recorded in the status).

## 10. Final results (completed runs)

Package: `controlled_experiment/results/jsonschemabench/` (README.md, ARTIFACT_INDEX.md, REPRODUCE.md, integrity_checks.json, results.json, tables/, figures/, SHA256SUMS.txt). All 61 integrity checks pass, including an independent
re-scoring of all 9,186 predictions with the frozen upstream metrics. Pre-specified primary result (R1-R0, Schema Compliance, Strict Unseen, 4096): +0.99 pp, 95% CI [-0.99, +2.87], p = 0.3454, not significant. Official R1-R0 is +4.83 pp (Holm p = 0.0004) but
shrinks to +1.30 pp (Training-Clean, Holm p = 0.18) and +0.99 pp (Strict Unseen); fine-tuning significantly lowers Strict Unseen JSON Validity at 4096 (Base 99.34, R0 98.35, R1 96.69). Additional analyses (overlap groups, difficulty standardization, budget, error taxonomy,
IBM A2 comparison) are descriptive or exploratory and labelled as such. Finish reasons are inferred (generated tokens >= budget - 2 from re-tokenized text), not engine-reported. The historical IBM A2 numbers come from the project brief and are not statistically comparable.

### 10.1 Obtaining and verifying the pinned dataset (raw parquet files are not committed)

The evaluation reads local parquet files of `epfl-dlab/JSONSchemaBench` at revision `5bd0f4640badc6f3f02df796421d21cb0ca0b141` (`jsb_manifests.JSB_REVISION`). Obtain them, then verify every file against the committed checksum list:

    huggingface-cli download epfl-dlab/JSONSchemaBench --repo-type dataset --revision 5bd0f4640badc6f3f02df796421d21cb0ca0b141 --local-dir outputs/jsb_full_5bd0f46
    cp controlled_experiment/jsb_eval/pinned_dataset_SHA256SUMS_jsb_5bd0f46.txt outputs/jsb_full_5bd0f46/SHA256SUMS_jsb_5bd0f46.txt
    (cd outputs/jsb_full_5bd0f46 && sha256sum -c SHA256SUMS_jsb_5bd0f46.txt)

`run_eval_jsb.py` / `jsb_eval.dataset_problems` repeat this check (all nine used files) and compare the test files with the hashes recorded in the frozen `populations.json`. The checksum list was produced from the files actually used in the
experiment; the 21 listed files were re-verified (`sha256sum -c`) before this commit proposal. `outputs/` is not tracked. The paths above are illustrative; adjust `--local-dir` if another location is used and pass it with `--jsb-dir`.
