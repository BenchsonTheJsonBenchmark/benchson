# Benchson V2 extended test set (2,100 rows)

Status (2026-12-19, evening): generation, assembly, validation and backup are COMPLETE (dataset revision `472c60324c2b`, 2,100 rows).
Stratification, the evaluation adaptation and the analysis plan are approved and frozen. The CPU preparation job passed and the full R0 and R1
evaluations are submitted (see "Current status and remaining work" at the end). No V2 result exists yet. Evidence labels used below: [V] verified
by a check performed in the repository, [R] reported from BGU logs or by the maintainer and not re-verified here, [I] inference, [U] unknown,
[D] design decision. Sections "Final dataset" to the end of this file are current; the sections before "Final dataset" (design, watsonx, first
BGU jobs) are historical context.

## Target
2,100 rows = 700 per family (create / fix / modify). Per family: Github_easy 40, Github_medium 210,
Github_hard 200, Glaiveai2K 40, Kubernetes 60, Snowplow 70, schemas 80.
436 original rows are retained byte-for-byte (create 148, fix 146, modify 142); 1,664 rows are new.

## Pipeline
1. `src/build_extension_manifests.py` freezes the candidate and external-pool manifests
   (deterministic; JSB parquet files verified against SHA256SUMS at revision 5bd0f4640badc6f3f02df796421d21cb0ca0b141).
2. `src/run_test_extension.py` (dry run by default; `--execute` makes paid calls). Resumable via `ledger.jsonl`.
3. `src/freeze_test_extension.py assemble` then `validate`.

## Exclusions and fingerprints
* Canonical hash = `published.schema_hash` (sorted keys, compact JSON, sha256).
* Structural fingerprint = `anchor.structure_hash`: annotation keywords (title, description, examples, example,
  $comment, $id, id, $schema, default, deprecated, readOnly, writeOnly) are ignored outside name maps
  (properties, patternProperties, definitions, $defs, dependentSchemas); key order ignored; list order kept.
* Canonical overlap with R0/R1 train+val excludes an original (14). Structure-only overlap (14) is kept and flagged.

## Fallback for `schemas`
Only within the same family, only to Github_hard then Github_medium, at most 40 rows per family and tier,
never based on R0/R1 results. Total stays 2,100 and 700 per family; deviations are written to the run summary.

## Schema length (10 KB restriction resolved)
The 10 KB cap was inherited from the Granite 8,192-token setup and is not binding for GPT-OSS-120B (131,072 window).
* A row is "long" if its compact canonical size is above 10,240 bytes (`LONG_THRESHOLD_BYTES`).
* Generation cap: 25,600 bytes (just above the historical maximum, 24,159). Larger schemas are not dropped; they go to the external pool (`over_cap`).
* Historical rows: 45/450 above 10 KB (Github_hard 9, Kubernetes 29, schemas 7); all 45 are retained.
* Target: 10% long per family (70 of 700). Per-tier long targets scale the historical long rate by one common factor:
  Github_hard 22, Kubernetes 32, schemas 16 per family. Kubernetes becomes 53.7% long (32/60) and Github_hard 11% (22/200),
  against 34.5% and 7% historically. This is a deliberate uniform scaling, not a replication of the historical rates.
* Long slots are filled by long candidates only. If a tier runs out of long candidates, unfilled long slots are released to short
  slots (ledger event `long_release`, replayed on resume, reported in the summary and checked by `validate`).
* The schemas reconciliation (302 + 255 - 65 = 492) now covers all sizes; the earlier 207 was the 10 KB-or-smaller subset.
* Report: `src/analyze_schema_length.py` -> `outputs/extended_test_v2/analysis/schema_length_report.json`.

## Providers, context and safety (historical watsonx design)

This section describes the original watsonx-based design. The watsonx trial expired and is NOT used; see "Local generation on BGU" below.

* Both roles use `WatsonxChatProvider` (same watsonx project). Env names: `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`,
  `EXT_GENERATOR_MODEL_ID` (default `openai/gpt-oss-120b`), `EXT_VALIDATOR_MODEL_ID` (required, no default: no silent substitution).
* The original Qwen3.5-397B validator was not found among watsonx models. Using another validator changes the acceptance filter
  (round-trip threshold 0.9) and is a documented scientific deviation. Candidate: `meta-llama/llama-4-maverick-17b-128e-instruct-fp8`.
* `ChatWatsonx` does not support `max_new_tokens`; the provider rejects unknown parameters. Sampling values are our chosen
  experimental configuration, not recovered IBM parameters.
* Context guards are per role (`context.generator`, `context.validator`): window = prompt tokens (system prompt and templates
  included, conservative estimator) + output budget (reasoning tokens count as output). Overflow, truncation, empty answers and
  parse failures are explicit rejection reasons. The deployed window must be confirmed with `src/check_watsonx_models.py`.
* `--max-llm-calls` is required with `--execute`. `CallBudget` counts logical calls; provider retries (bounded, 429/5xx only,
  no retry on 401/403) happen inside a call, so the HTTP bound is max_calls x max_attempts. Token usage is logged without prompts or keys.
* First Ctrl-C/SIGTERM drains in-flight candidates and stops; a second aborts.

## Limits (no exactly-once claim)
If the process dies after the provider received a request but before the durable ledger record, the answer is lost and may be billed.
By default such an interrupted candidate is not re-sent; `--retry-interrupted` re-sends it and may pay twice. Retries after a
timeout can also be billed twice. Incomplete runs cannot be assembled.

## Licensing
JSONSchemaBench is MIT on its card; licences of the underlying schema sources (GitHub, Kubernetes, SchemaStore, Snowplow, Glaive)
are not stated separately: unresolved caveat, same as the original Benchson. GPT-OSS-120B is Apache 2.0; Llama 4 terms are unchecked.

## Provenance
Each new example records generator and validator model/provider, gates, seed label, attempt, hashes,
JSB revision, config and manifest SHA256, and the builder sidecar.

## Length / structural complexity (superseded)
`features_raw.jsonl` stores raw features only. At generation time no weights or boundaries were fixed and no R0/R1 outcomes were used. The final length and structural-complexity groups are defined in "Length and difficulty stratification" below.

## Local generation on BGU (dual vLLM) - replaces the expired watsonx trial

The extension is generated and validated entirely on the BGU Slurm cluster. The pipeline is unchanged (`src/run_test_extension.py`,
`ExtensionRun`, frozen manifests, every quality gate); only the two providers differ. Config: `configs/test_extension_v2_bgu_vllm.json`
(matched by the repository's config ignore rules, so it and the other V2 configs were added with `git add -f`).

| role | model | GPU | window | max output |
|---|---|---|---|---|
| generator | `openai/gpt-oss-120b` (the original generator) | first GPU Slurm allocates | 65,536 | 8,192 |
| validator | `Qwen/Qwen3.5-35B-A3B-FP8`, thinking OFF | second GPU | 49,152 | 4,096 |

**Methodological deviation.** The original validator was `Qwen/Qwen3.5-397B-A17B-FP8` (about 400 GB, impossible on one 96 GB GPU). The
35B-A3B model is a smaller model of the same family; it is NOT claimed to be equivalent. Round-trip acceptance can differ, so the
test-set report must state this. The gates (round trip on, thresholds 0.9, grounding 0.9, 3 build attempts) are unchanged.

**Context windows.** 32,768 was assessed first and is not enough (`src/analyze_extension_context.py`, output
`outputs/extended_test_v2/analysis/context_requirements.json`): the real prompt templates were run offline over all 1,765 frozen
candidates. By a conservative upper bound (2 ASCII bytes per token, 6,000 tokens allowed for a repair turn) 56 long candidates exceed
32,768 minus the generator's 8,192 output tokens and one still exceeds 49,152, while 65,536 (generator) and 49,152 (validator) leave none
over. KV cache is not the constraint. The smoke job re-checks this with the servers' own tokenizers. Nothing is shortened to fit.

**Reasoning.** gpt-oss spends output tokens on reasoning; the usage log (`usage_generator.jsonl` in the run directory, from
`UsageLoggingOpenAIProvider`) records finish_reason and completion tokens per call, so a `length` stop with empty content is visible.
The validator is sent `chat_template_kwargs.enable_thinking=false`; the smoke test fails if it returns reasoning.

**Preparation (nothing is downloaded by the jobs).**
1. `python src/bgu_models.py check --cache-dir <dir>` - storage, permissions, any existing readable cache (never searches `/storage/cluster/llm`).
2. `python src/bgu_models.py latest` - current revisions on Hugging Face versus the pins (network).
3. `python src/bgu_models.py download --cache-dir <dir> --role all` - pinned revisions; gpt-oss without its `original/` and `metal/` duplicates (about 65 GB + 43 GB).

**Jobs.** `slurm/extension_v2_dual_vllm_smoke.sbatch` first (checks both servers, JSON output, round trip, the longest real prompts, and a few
candidates through the real runner into a separate directory), then `slurm/extension_v2_dual_vllm.sbatch`, submitted repeatedly until the
run reports complete (exit 0; exit 2 means submit another job). All jobs share one run directory (`outputs/extended_test_v2/run1`); logs and
call logs are per attempt (`<job>-r<attempt>`). A stale `run.lock` of a dead owner is moved aside, never deleted. Candidates whose attempt was
interrupted are not retried unless `RETRY_INTERRUPTED=1`. Editing the config file between jobs makes the runner refuse to resume.

Tests: `tests/test_extension_bgu.py` (mock servers, scripts' static properties, no GPU, no network).

## BGU runtime configuration (production)

Facts below come from the configs and scripts in this repository unless marked [R] (reported from BGU job logs, not re-verified here).

| item | value |
|---|---|
| generator | `openai/gpt-oss-120b`, revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, vLLM, `--attention-backend TRITON_ATTN`, temperature 0.7, top_p 0.95, max output 8,192, window 65,536 |
| validator | `Qwen/Qwen3.5-35B-A3B-FP8`, revision `9d1823d2dee688a6b25e77009dc727688c44936e`, vLLM, thinking off, temperature 0.0, max output 4,096, window 49,152 |
| resources | 2 x RTX PRO 6000 (one GPU per model), 8 CPUs, 64 GiB host RAM (`sbatch --mem=64G`; the script default is 40G), 6 h allocation |
| client | concurrency 4; both models served locally, no paid inference API |

The pins were copied from stored Hugging Face pages; `bgu_models.py verify` checks the downloaded files against Hugging Face's size and sha256 metadata at
these revisions [R: 26 and 28 files verified on BGU]. The IBM dataset documents GPT-OSS-120B and Qwen3.5-397B-A17B-FP8 as its generator and
validator. Our validator is smaller; the two validators are not equivalent and the deviation must be disclosed with any result on this test set.
Quality gates, quotas, length coverage, fallback policy and the frozen manifests are unchanged. All model comparisons must use the identical final test rows.

## Infrastructure changes after the first BGU jobs (2026-12-16)

All in `slurm/lib_extension_v2_dual.sh`, the two sbatch files and `tests/test_extension_bgu.py`; no research parameter changed.
* **Generator attention backend.** vLLM auto-selected FlashInfer on the RTX PRO 6000 and the generator failed in CUDA-graph memory profiling
  ("FlashInfer backend is not available", job 25600705). The generator now runs with `--attention-backend TRITON_ATTN`
  (`GEN_ATTENTION_BACKEND`, generator only; the validator is unchanged). `GEN_VLLM_EXTRA_ARGS` may not set a backend (the two vLLM flags are mutually exclusive); preflight fails if it does.
  CPU-only preflight no longer requires `nvidia-smi`; a GPU job still does.
* **Per-server temporary state.** Each server has its own `TMPDIR`, `XDG_CACHE_HOME` and `VLLM_CACHE_ROOT` under the job's private scratch.
* **Timeouts.** `VLLM_ENGINE_READY_TIMEOUT_S` (vLLM engine-core startup wait; default 1800, was vLLM's 600) and `READY_TIMEOUT_SEC`
  (outer readiness loop; default 3600, was 2400; at least engine + 600). Validated in every preflight and logged.
* **Scratch lifecycle.** Existence, owner, inode and filesystem are logged at startup and checked every readiness poll; a vanished scratch
  directory aborts with exit 11 and an explicit message and is never recreated. The memory log gains a scratch-intact column.
* **Safe cleanup.** Only a directory that is this job's own (name pattern, owner, not a symlink, inode unchanged) is removed. An already-missing
  directory is reported, not treated as a cleanup failure; an existing directory that is not ours is left alone and fails the job (exit 3).
* **TERM during startup.** A TERM received before the runner exists now stops startup (exit 143) and the runner is never launched afterwards;
  graceful draining of a running runner is unchanged.
* **Memory reporting.** `memory.max = max` is no longer printed as 0 MiB (the nearest ancestor limit is shown instead); `memory.stat`
  anon/file/shmem/file_mapped are logged to separate process memory from reclaimable page cache. Smoke peak 40,931 MiB of a 40 GiB limit (job 25600705) is not
  split into anon/file, so it is not evidence of a real shortfall.
* **Persistent run and attempt logs.** All jobs share `outputs/extended_test_v2/run1`; the ledger, accepted rows, `run_state.json` and
  checkpoint persist across jobs. Logs and call logs are per attempt (`<job>-r<attempt>`). A different config or frozen manifest is refused on resume.

Regression tests: `tests/test_extension_bgu.py` has 50 tests (9 added for the scratch/TERM/timeout/memory work, 2 for the backend, 1 for the
`nvidia-smi` distinction). 94 tests passed across `test_extension_bgu`, `test_test_extension` and `test_extension_readiness`. The full discovery run
failed on a test-directory import problem, so the full suite was NOT re-run after these changes (729 passed on 2026-12-15, before them).

## Execution history (as of 2026-12-17; [R] = from BGU logs, not re-verified here)

| job | outcome |
|---|---|
| 25600705 (smoke) | failed in generator initialization: FlashInfer unavailable. Weights loaded; this was not an out-of-memory failure (no cgroup OOM kill) [R] |
| 25600881 (smoke) | attempt r0 preempted after 11 checks; r1 passed all 12 (`logs/extv2-smoke-25600881-r1.json`, exit 0): 6 candidates, 14 accepted rows (create 5, fix 4, modify 5), 4 rejected family-level opportunities, 37 generator and 11 validator calls, all 48 runner calls finished with `stop` [R]. Long-fit checks used a 16-token output budget on purpose. Smoke rows live in their own directory and are not part of the benchmark |
| 25601681 (production) | r0 accepted 97 rows from 51 candidates (create 19, fix 35, modify 43; 327 generator calls) before preemption. r1 failed at generator readiness: weights, compilation, CUDA graphs and KV cache completed, then NCCL FileStore reported missing files, the 600 s engine wait expired and cleanup reported a scratch identity failure; no cgroup OOM [R]. That the scratch directory disappeared or was disturbed is a hypothesis, not a confirmed cause |
| 25619533 (production) | submitted 2026-12-17 with `RETRY_INTERRUPTED=1`; COMPLETED (exit 0, 02:54:35) [R]: it resumed from the saved ledger and finished the run (see "Final dataset") |

Before submission, the updated cluster preflight passed, `accepted.jsonl` had 97 rows, and SHA256 checks showed `ledger.jsonl`, `accepted.jsonl`,
`run_state.json` and `checkpoint.json` unchanged by the preflight [R]. (Historical: at that point the saved benchmark had 533 rows; the final run has 2,100.)
`RETRY_INTERRUPTED=1` re-sends a candidate whose attempt was cut off; it cannot create duplicate rows (identity and content keys are checked) but may repeat model calls.

## Final dataset (revision `472c60324c2b`, frozen 2026-12-17)

Evidence labels: [V] verified by a command in this repository session, [R] reported by the project owner or read from BGU logs and not re-verified here, [I] inference, [D] design decision, [A] assumption, [U] unknown.

### Verified facts
- [V] Archive `outputs/extended_test_v2/backup/benchson_extv2_472c60324c2b.tar.gz` (5,107,487 bytes) matches its `.sha256` (`c865bcf97c4af0b9d8355b80778bc04c60ece149ed0788356767f4ac7395db07`).
- [V] The archive holds `dataset/` (manifest, `create|fix|modify/test.jsonl`, `example_index.jsonl`, `features_raw.jsonl`, `provenance.jsonl`, `rejection_stats.json`, `excluded_original_examples.json`, `SHA256SUMS.txt`) and `run1/` (accepted rows, ledger, checkpoint, run state and summary).
- [V] `manifest.json`: dataset revision `472c60324c2b`, `deviations: []`, `fallback_events: []`. All eight files it pins match their SHA256 (the evaluation runner re-checks this before every run).
- [V] 2,100 rows: 700 per family; per family Github_easy 40, Github_medium 210, Github_hard 200, Glaiveai2K 40, Kubernetes 60, Snowplow 70, schemas 80. 436 retained originals (create 148, fix 146, modify 142) and 1,664 new (create 552, fix 554, modify 558). `example_index.jsonl` gives 2,100 unique example ids.
- [V] 1,031 distinct schemas across the 2,100 rows (700 distinct per family). Rows of the three families that share a schema must be treated as one cluster in any resampling.
- [V] `run1/checkpoint.json`: `status: complete`, 1,116 candidates consumed, no interrupted candidates, no fallback moves. The ledger has 1,116 `start` and 1,116 `finish` events, one `stop_requested` event. `llm_calls = 5,178` equals the sum of the per-candidate `llm_calls` of the 1,116 `finish` events. [I] It counts the logical calls of the run wrapper (generator and validator), not every HTTP retry; it is not an independent count of tokens or provider requests.
- [V] Long schemas (compact canonical >10,240 bytes): 70 per family (Github_hard 22, Kubernetes 32, schemas 16).
- [V] 14 structure-only matches with R0/R1 train/val remain in the retained originals (Glaiveai2K 9, Kubernetes 5; create 5, fix 4, modify 5) and are flagged. They are all short and structurally easy and none is in the Hard-9 tasks. Structure-only overlap is NOT zero; canonical-schema overlap is zero [R].
- [R] Production job 25619533 COMPLETED (exit 0, 02:54:35). All 22 final validation checks passed, R1 source consistency verified, no overlap with the external evaluation pool, retained originals byte-identical.

### Models and documented deviation
Generator `openai/gpt-oss-120b` revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` (TRITON_ATTN, temperature 0.7, top_p 0.95, max output 8,192, window 65,536). Validator `Qwen/Qwen3.5-35B-A3B-FP8` revision `9d1823d2dee688a6b25e77009dc727688c44936e` (thinking off, temperature 0.0, max output 4,096, window 49,152). The original IBM pipeline used GPT-OSS-120B with Qwen3.5-397B-A17B-FP8 as validator. The validators are not equivalent: acceptance behaviour of the 35B validator may differ from the 397B one. [U] how much; no comparison was run. JSB revision `5bd0f4640badc6f3f02df796421d21cb0ca0b141`.

### Reproducibility
- Reference copy: the archive above (the dataset is not in git; `outputs/` is ignored). The generation checkout on BGU (`~/ibm-benchson/extv2_root`, with `run1`) is NOT used for evaluation.
- Evaluation copy on BGU: the isolated root `~/ibm-benchson/extv2_eval_root` (see "BGU procedure"); its dataset is extracted from the archive. Historical sources: `~/ibm-benchson/r1_sources`. Last GitHub commit before this work: `691204da2ea3258e6f43718d3d9c22234039677d` [R].
- Verify an extracted copy: `cd dataset && sha256sum -c SHA256SUMS.txt`, and `python controlled_experiment/scripts/run_eval_extv2.py --dry-run` (checks the manifest SHA256 values, the quotas and the example map).

## Length and difficulty stratification (input-only; no model outcomes)

"Difficulty" in this heading and in file names (`struct3`) means structural complexity, an input-only descriptor; it is not empirically established model difficulty.

Script: `controlled_experiment/scripts/extv2_stratification.py` (stdlib + `tokenizers`). Output: `features.jsonl` (per-example features), `groups.jsonl` (group labels joined by `example_id`), `summary.json` (all tables). No outcome of any model was used.

### How tokens are counted
The evaluation prompt is the Granite chat template around `lm_eval_tasks/utils.py::doc_to_text_<family>`: `<|start_of_role|>user<|end_of_role|>{prompt}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>`. [V] This reproduces the stored prompt byte-for-byte for all 450 historical R1 evaluation samples (0 mismatches). Tokens are counted with a `tokenizer.json` whose git blob hash (`d7e1714703eb97dcef3435aa50eb1de1cf241d62`) equals the blob recorded for the base-model snapshot `ibm-granite/granite-4.1-3b@c0650403…` in the stored R2 evaluation command record [V], with truncation off (`truncation` and `padding` are null in the file; counting also disables them) and `add_special_tokens=False` (the evaluation tokenizes the already templated string). The tokenizer saved with the R0 adapter is a different serialisation (sha256 `161380d0…`) but gives identical counts on all 2,100 prompts [V]; adding special tokens changes no count [V]. To be re-confirmed on BGU with transformers' `apply_chat_template` (`extv2_verify_tokens.py`, see the BGU procedure) before any inference.

### Distribution (2,100 rows, prompt tokens)
Minimum 153, quartiles 588 / 1,170 / 2,203, 90th percentile 4,532, 99th 8,773, maximum 13,916. Rows over 1,024 / 2,048 / 4,096 / 8,192 tokens: 1,143 / 585 / 244 / 24. Reference (target) length: median 188 tokens, 30 rows above 1,024 and 8 rows above 2,048 (maximum 2,271). Prompt length by tier is strongly separated (median: Glaiveai2K 352, Github_easy 368, Snowplow 568, Github_medium 802, schemas 2,012, Github_hard 2,194, Kubernetes 3,994). The tier medians show that length is largely a tier property.

### Recommended groups
Length (primary, absolute thresholds on the evaluation prompt tokens): `short` ≤1,024 (957 rows, 45.6%, 471 schemas), `medium` 1,025–2,048 (558, 26.6%, 329 schemas), `long` >2,048 (585, 27.9%, 345 schemas). Per family: short 343/279/335, medium 181/188/189, long 176/233/176 (create/fix/modify). Reasons: thresholds are meaningful and portable (2,048 tokens is the historical generation budget and 1,024 the token scale of the original data), every cell of the three-group split is large, and they do not move if rows are added. The global quartile split (edges 588 / 1,170 / 2,203) gives 525 rows per group but its edges depend on this dataset. A finer four-group version (≤1,024, ≤2,048, ≤4,096, >4,096: 957 / 558 / 341 / 244 rows; 140 schemas in the top group) is reported as a supplementary description only.

Structural complexity (primary; `struct3`; input-only, NOT empirically established model difficulty). Frozen in `groups_manifest.json` (checksummed in `SHA256SUMS.txt`, directory `outputs/extended_test_v2/groups_frozen_472c60324c2b/`).
- Features per row (all schema-level, so identical schemas have identical features): nodes (`schema.nodes`), maximum nesting depth (`schema.max_depth`), constraint keyword count (enum, pattern, format, const, patternProperties), composition keyword count (oneOf, anyOf, allOf, not, if), reference keyword count ($ref, definitions, $defs); counts come from `features_raw.jsonl` (`schema.keyword_counts`).
- Transformations: x1 = ln(1 + nodes), x2 = max depth, x3 = ln(1 + constraints), x4 = ln(1 + composition), x5 = ln(1 + references). z_k = (x_k − mean_k) / sd_k with the population mean and standard deviation over the 2,100 rows: nodes 3.37685 / 0.92405; depth 6.64286 / 2.74800; constraints 1.50636 / 1.37597; composition 0.45522 / 0.91462; references 0.93053 / 1.40757 (full precision in the manifest).
- Weights: equal, 1/5 each: `schema_score` = (z1 + z2 + z3 + z4 + z5) / 5.
- Thresholds: t1 = −0.4507043 and t2 = 0.1968841, the linearly interpolated 1/3 and 2/3 quantiles of the score over the 2,100 rows. `low` if score ≤ t1; `medium` if t1 < score ≤ t2; `high` if score > t2.
- Ties: the group depends on the value only; nothing is moved to balance counts. [V] 887 distinct scores; no score equals an edge; no schema and no equal score is split across groups. The counts are 700 / 700 / 700 as a result of the data, not of forcing (320 / 335 / 376 distinct schemas). If the dataset changes, the group sizes are allowed to differ from 700.
- The seven tiers are NOT a defensible complexity classification: the score rises with tier only weakly (Spearman 0.23), and tiers overlap widely (Github_medium: 249 low / 308 medium / 73 high; Github_hard: 14 / 230 / 356; Kubernetes 40 / 60 / 80). The tiers remain a separate dimension (source and the Hard-9 definition), as does the original 21-task definition.

Task-specific complexity: not usable for grouping. Every fix row has exactly one diff path and every modify row exactly one operation (700/700), so those measures have no variance. For create, the number of reference leaves (median 17, 90th percentile 54) is highly correlated with schema size and is kept as a descriptive covariate only. Modify operation types are unbalanced (delete_field 230, set_string 137, the other 12 types ≤40 each); they should not be used as groups.

### Relationships and analysis recommendation
Prompt length and structural score are strongly collinear (Spearman 0.83; 0.83–0.85 within each family). The cross-table of the primary groups (rows):

| length \ structural complexity | low | medium | high |
|---|---|---|---|
| short | 644 | 280 | 33 |
| medium | 49 | 278 | 231 |
| long | 7 | 142 | 436 |

(Hard-9 only: short 261/237/33, medium 26/223/216, long 7/115/352.) Sparse cells: short×high (33 rows), medium×low (49), long×low (7); the same cells are sparse within each family (long×low has 1, 5 and 1 rows; short×high 17, 5 and 11), so a per-family joint table would be too thin. Original vs new rows are distributed alike (long: 123 of 436 originals ≈ 28% against 462 of 1,664 new ≈ 28%; high: 144 of 436 ≈ 33% against 556 of 1,664 ≈ 33%). Recommendation (approved): analyse length and structural complexity INDEPENDENTLY as the primary subgroup views (each with n and the number of distinct schemas next to every estimate), and treat the joint view as exploratory, restricted to the three well-populated diagonal cells (short×low, medium×medium, long×high) plus a model that includes both covariates (one regression or stratified difference, with schema-clustered intervals). Cells below 30 rows or 20 schemas are listed but not interpreted.

## Evaluation infrastructure for the 2,100-row dataset

Audit [V]: the historical pipeline (`eval_r0_plan.py`, `eval_r0_preflight.py`, `run_eval_r0.py`, and the R1/R2 guards that wrap it) hard-codes the published 450-row test split in many places: `ROWS_PER_FAMILY, TEST_ROWS = 150, 450`, `TEST_FILE_SHA256`, the 260-row Hard-9 count, the June `n-samples` counts used for every task check, `data_published/7962b0947f7d`, and the comparison against June's `results_v2.json`. `compare_r1.py`, `compare_r2.py` and `build_eval_publication.py` also assume 450 rows. These files are unchanged (a regression test, `test_eval_r1.py::test_r0_evaluation_code_is_reused_unchanged`, guards `eval_r0_plan.py`). The historical protocol is `lm_eval --tasks benchson_tiers`, `hf` model, chat template, greedy, 2,048 new tokens, stop `"\n\n\n\n"`, batch 8, bf16, lm-eval 0.4.10, base revision pinned, `max_length` 131,072 in the June result files.

New, separate files (nothing historical is overwritten; results go only to `eval_runs_extv2/extv2-<kind>-<job>-r<n>`):
- `controlled_experiment/scripts/extv2_eval.py`: dataset verification against the V2 manifest; task directory derived from `lm_eval_tasks` with only the three dataset blocks patched to the V2 files (the historical derivation function is reused with its SHA table swapped for the call only and restored); example map (`task`, `doc_id` → `example_id`, family, tier, origin, schema hash); per-example prediction rows; aggregates; paired schema-clustered bootstrap; exact sign test.
- `controlled_experiment/scripts/run_eval_extv2.py`: `--kind base|r0|r1|r2`, with `--dry-run` (CPU, creates nothing, never imports lm_eval), `--preflight-only` and a full run. R0 must be the pinned R0 adapter sha256; R1 and R2 reuse the existing location and identity-record guards; R2 reuses the aLoRA guard and the lm-eval entry shim. Per-example output carries example id, task, doc id, family, tier, origin, dataset revision, prediction, target, document/prompt/target hashes, the five metrics, run metadata and the group labels (`groups.jsonl`, joined by example id).
- V2 differs from the historical protocol only in the dataset files and `max_gen_toks` 4096 (the three family YAMLs are patched; the derived directory is checked strictly against the source, and the logged generation arguments of every sample are checked against the V2 protocol). A full run needs a passing `token_verification.json` from `extv2_verify_tokens.py` and the frozen `groups_manifest.json`; `--probe-longest N` runs the longest rows per family on the GPU to measure memory.
- `controlled_experiment/scripts/extv2_verify_tokens.py`, `controlled_experiment/slurm/eval_extv2.sbatch`, `controlled_experiment/slurm/eval_extv2_prepare_cpu.sbatch`.
- `controlled_experiment/scripts/extv2_stratification.py` (above) and `controlled_experiment/tests/test_extv2_eval.py` (28 tests; the response cache and deployment tooling have 21 more in `test_extv2_cache.py`).

Verification [V] (final run, 2026-12-19, local Linux sandbox with the real lm-eval 0.4.10 source, the extracted frozen dataset and `features.jsonl`): `test_extv2_cache` 21 tests OK; `test_extv2_eval` 28 tests OK (with `EXTV2_GROUPS_DIR` set; without it 27 run and the frozen-group manifest test is skipped); `test_eval_r0_plan` 104 OK; `test_eval_r1` 33 OK; `test_eval_r2` 56 OK; repo-level `test_extension_bgu`, `test_test_extension`, `test_extension_readiness` 94 OK. That is 49 new tests and 287 regression tests, 336 in total, none failing. Tests that need the dataset or lm-eval skip when those are absent, so a bare checkout runs fewer tests than the figures above. `git diff --check` is clean. A simulated lm-eval run (gold answers scored with the repository's scorer) joins all 2,100 rows to their example ids in all 21 tasks, and the dry run derives the task directory and prints the exact command for the full dataset. The tests do not run inference on a GPU; a real preemption/resume on BGU has not been observed yet [U].

Not run (GPU/BGU only): lm-eval task loading with the derived directory, batch-8 memory for prompts up to 13,916 tokens, and a real full evaluation. The R2 batch-8 activation probe must be repeated before an R2 full run (as for the historical R2 evaluation).

### Comparability
- R0, R1: same protocol and adapters as the 450-row evaluation (identical prompts and decoding).
- R2 (aLoRA) [outside the current scope since 2026-12-20; kept as history]: same protocol with the activation audit; the trained model differs in kind, so it is compared with R0 and R1 on identical examples only.
- IBM June: [U] no weights or adapter are in the repository, only `results_v2.json` for the 450 rows, so June cannot be evaluated on V2 here; the June comparison remains restricted to the historical 450 rows.
- Budget: 8 of the 2,100 references need more than 2,048 tokens; V2 therefore uses `max_gen_toks = 4096` (approved deviation; the longest reference is 2,271 tokens).

## Statistical analysis plan (to be fixed before any V2 result is seen)
1. Primary: unweighted mean exact match over the nine Hard tasks (Github_medium, Github_hard, schemas × create, fix, modify). Secondary: unweighted mean over all 21 tasks; row-weighted overall; the existing schema-validity metrics (`json_validity`, `schema_compliance`, `semantic_fidelity`; `change_fidelity` for fix and modify). The V2 task sizes differ from the historical ones (Hard-9 rows 1,470 of 2,100 against 260 of 450), so row-weighted values are not comparable to the 450-row ones and a difference caused by changed task weights is not an improvement.
2. Create / fix / modify: each family's Hard-9 mean and overall mean, with paired differences between models on identical example ids.
3. Subgroups: length (3 groups) and structural complexity (3 groups) as independent primary analyses (the joint view is exploratory); Hard-9 and all-rows versions; n and distinct schemas shown; no multiplicity-free claims for cells under 30 rows or 20 schemas.
4. Historical comparison: the 436 retained clean originals (the 14 removed rows were excluded for canonical overlap), reported separately from the 1,664 new rows and from the historical 450 numbers; no pooling of the two.
5. Uncertainty: paired differences A − B on identical examples with a schema-clustered bootstrap (resampling whole schemas, 2,000 or more resamples, fixed seed); the exact sign test on discordant pairs is descriptive only because it ignores clustering. Intervals are reported for every headline value.
6. Sensitivity: repeat the primary and secondary analyses without the 14 flagged structure-only rows (all outside Hard-9, so the primary is unchanged by construction) and without the 8 rows whose reference exceeds the historical 2,048-token budget.
7. Limitations to state: one training run per arm (differences between adapters are descriptive, as for the 450 rows); one greedy generation per example; different validator for the new rows; subgroup sizes; the strong length/difficulty collinearity; the 35B validator deviation; the tokenizer assumption above.
8. Group definitions, thresholds and this plan are fixed from the inputs only; no result on V2 may change them.

## Decisions approved on 2026-12-19
1. Length groups: ≤1,024 / 1,025–2,048 / >2,048 prompt tokens as primary; quartiles supplementary.
2. Structural-complexity tertiles as defined above (frozen before inference; described as structural complexity, not model difficulty).
3. Length and structural complexity are analysed separately as primary subgroup analyses; the joint view is exploratory (Spearman 0.83, sparse cells).
4. `max_gen_toks = 4096` for ALL V2 evaluations; every other decoding parameter unchanged (greedy, temperature 0, stop `"\n\n\n\n"`, batch 8, bf16). This is a documented deviation from the historical 450-row evaluations (2,048). The sensitivity analysis excludes the 8 references longer than 2,048 tokens (they are reachable under 4,096; the exclusion shows whether the larger budget drives any result). Historical decoding is not re-run; V2 results must not be compared with the 450-row numbers as if the budget were identical (it matters only for outputs longer than 2,048 tokens).
5. Models: base Granite, R0, R1, R2 (priority R0 and R1; no training is reopened). IBM June is historical-only (no weights). [Superseded 2026-12-20: R2 (aLoRA) is discontinued and outside the current research scope; the final comparison is Base, R0 and R1. This item is kept as history.]
6. Before inference: verify token counts on BGU with the real tokenizer and chat template (`extv2_verify_tokens.py`); on any difference, recompute and re-freeze the groups. A full run is refused without a passing verification.
7. Before inference: effective context window and memory with the longest prompts at batch 8 and 4,096 new tokens (verification script, then `--probe-longest`).
8. The temporary SHA-table replacement was reviewed and hardened: the V2 test-file hashes and the manifest hash are pinned inside `extv2_eval.py` (not read from the dataset directory); the replacement is restored in `finally`; tests cover restoration after an exception and a historical call after a V2 call (still rejects the V2 files); the historical module is byte-identical to HEAD.

## BGU procedure

Files: `controlled_experiment/deploy/extv2/` (tracked; see its `README.md`; `FILES.txt`, `SHA256SUMS.txt` with 72 entries for the current state, `stage_and_sync_extv2_eval_root.sh`; scripts need `BGU_SSH=user@host` and take the dataset archive and frozen groups from the ignored `outputs/extended_test_v2/`; the dataset itself is never committed). The deployment root is NEW and isolated: `~/ibm-benchson/extv2_eval_root`. It holds the 23 scripts of the import closure of `run_eval_extv2.py` plus `r2_lm_eval_entry.py`, the two V2 sbatch files, the 30 files of `lm_eval_tasks/`, the frozen dataset (10 files, extracted from the archive) and the frozen groups directory (5 files); 72 files with the checksum list. It contains no adapter, weight, tokenizer file, historical result, private note, credential or training data.

Why not reuse `~/ibm-benchson/eval_root`: it is the R0 evaluation root; its transfer was recorded with an `eval_root.sha256` list and a "target must not exist" rule, so adding files makes its integrity record untrue; it holds the historical `eval_logs`, and [I] the R1/R2 evaluations were launched from other roots or script versions (`r1_root` exists; this was not re-verified). The V2 code would run correctly from it (the V2 files only add new names), but nothing would then prove that a historical file was not overwritten. `~/ibm-benchson/extv2_root` is the generation checkout (contains `run1`, the ledger and the archive source) and must not be used or modified either. The V2 outputs go only to `~/ibm-benchson/eval_runs_extv2/`, a directory that no historical run uses (the historical ones use `eval_runs`, `eval_runs_r1`, `eval_runs_r2`).

Read-only inputs on BGU (not copied; verified in place): base snapshot `~/.cache/huggingface/hub/models--ibm-granite--granite-4.1-3b/snapshots/c0650403e44e78ec0262dab1c90914c65b196c4e` [V from the stored R2 evaluation command record], adapters `~/ibm-benchson/{r0_runs/r0-24563938-r0,r1_runs/r1-25046669-r0,r2_runs/r2-25101417-r0}/train_output`, identity records `~/ibm-benchson/eval_runs_r1/identity-r1-25046669.json` and `~/ibm-benchson/eval_runs_r2/identity-r2-25101417.json` [R: from repository scripts and records; existence on BGU is verified by the discovery step before any submission].

Supplement (2026-12-19, after CPU preparation job 25672486: token verification passed with 0 prompt, 0 token-count and 0 length-group mismatches; base, R0 and R1 dry runs passed; R2 refused): the R2 retrospective-verification gate (`r2_retro_verify.code_identity_problems`) re-hashes every script recorded in the training run's `run_metadata.json` and `gate.json` and the archived `historical/job25101417/r2_full.py`. Ten of them were not in the first deployment (the archived `r2_full.py` and nine training scripts: `r0_trainer.py`, `r2_smoke_trainer.py`, `r2_trainer.py`, `run_r2.py`, `run_r2_smoke.py`, `run_train_lora.py`, `smoke_trainer.py`, `zero_safe_core.py`, `zero_safe_trainer.py`). [V] The 16 recorded hashes in the BGU retro record equal the repository files (no file differs); the gate is not weakened or bypassed. The supplement (`controlled_experiment/deploy/extv2/supplement_r2_historical/`, 14 new files, never overwrites) also adds `original_training/reference/results_{base,v2,alora}.json` and `data_published/7962b0947f7d/published_manifest.json`, which the GPU job's own guard checks for (`eval_extv2.sbatch`); the evaluation itself does not read them.

Patch (2026-12-19, R0 probe job 25672742 failed after 5 s with `UnboundLocalError: probe`): in `run_eval_extv2.py` `main()` the r2 batch-probe JSON was held in a local named `probe`, which shadowed the module-level `probe()` function. Fix: that local is now `batch_probe` (two lines; the r2 gate logic is unchanged). Two regression tests were added (a shadowing guard and the real `main()` r0 probe dispatch with lm-eval, nvidia-smi and sample files mocked); both fail on the old file. Deployment record: `controlled_experiment/deploy/extv2/patches/probe_fix/` (`CHANGES.md`, `SHA256SUMS.txt`, `sync_patch.sh`); on BGU the replaced file is kept as `run_eval_extv2.py.old_<sha>`, the previous list as `SHA256SUMS.extv2_root.before_probe_fix`, and `PATCH_LOG.txt` records the change. The jobs that ran earlier (CPU preparation 25672741) used the old file; their dry runs did not execute the probe path.

Preemption resilience (2026-12-19, jobs 25674449 and 25674450 were preempted: partition gpu has PreemptMode=REQUEUE; they used `--no-requeue`; R0 had reached 9 of 2,100 generate_until requests): lm-eval writes its samples only when the whole evaluation ends, so a preempted run loses all inference. Approved fix for base, r0 and r1: lm-eval's own `--use_cache` (a sqlite file; every response is stored as soon as its batch finishes, rollback journal, commit per response) in an identity-bound directory `eval_runs_extv2/response_cache/<kind>-<identity>/` (`extv2_cache.py`). lm-eval's cache key contains only the rendered prompt and the generation arguments, not the model, so the directory identity covers: base model revision and snapshot files, tokenizer and chat-template files, adapter sha256, dataset revision and frozen file hashes, decoding configuration and model arguments, and runtime versions (lm_eval, transformers, peft, torch, accelerate, tokenizers, sqlitedict). A directory with a different identity record is refused; kinds and adapters never share a cache. One writer: an O_EXCL lock file (job id, host); it is never broken while Slurm still knows its job, a requeued attempt of the same job takes over, a lock of a finished job is renamed (kept) before a new one is taken. The database is opened normally before each attempt (SQLite rolls back an interrupted write) and must pass `integrity_check`. The CPU preparation job runs `extv2_cache.py --dir`: sqlite write/commit/reopen, a SIGKILL during commits followed by an integrity and entry-count check, an exclusive-lock check and the filesystem type. R2 never uses the cache: its activation audit needs a real forward pass for every document, the runner refuses the flag for r2 and the sbatch refuses to run r2 with requeue enabled (submit r2 with `--no-requeue`). The final validation is unchanged: all 2,100 unique example ids, prompt/target hashes, 21 tasks and the decoding arguments are checked on the samples lm-eval writes at the end. `status.json` records, per attempt, request-level counts (requests answered from the cache vs generated now, from lm-eval's log, and the database entry counts before and after) separately from the number of unique example ids validated (2,100), plus the attempt history of the cache directory (`attempts.jsonl`: start and end of every attempt). Numerical caveat [I]: after a resume the remaining requests are batched differently from an uninterrupted run (batch 8, bf16, left padding), so responses generated after a resume can differ in rare tokens from an uninterrupted run; responses taken from the cache are those of the interrupted attempt. Each attempt has its own run directory (`...-r<attempt>`), its own `lm_eval.log` and its own job log (`eval_logs/extv2-eval-<job>-r<attempt>.out`); a SIGTERM (preemption) is forwarded to the runner, which records `INTERRUPTED`, closes the attempt record and releases the lock. The sbatch now uses `--requeue` (policy confirmed by BGU diagnostics; QoS and priority unchanged). Deployment record: `controlled_experiment/deploy/extv2/patches/response_cache_requeue/`.

Deployment bookkeeping incident (2026-12-19): the probe-fix patch installed the corrected runner but stopped at a `sed` command (the path contains "/", the delimiter was "/"), leaving `SHA256SUMS.extv2_root` on the old hash and `PATCH_LOG.txt` unwritten. The next patch refused to start, as designed. Recovery (`patches/probe_fix/recover_bookkeeping.sh`) verified the other deployed files and the runner against the approved hash recorded in the repository before repairing the list (previous lists kept) and writing the log retroactively. Both patch scripts now build the new list first, log BEGIN before and DONE after, and trap errors; two tests guard the pattern. The first recovery script wrongly compared the moving working-tree runner and stopped before any remote step; it now uses the patch's own records and re-derives the BGU runner from the kept old file plus the two documented edits, and recovery and cache patch were tested together on a tree assembled from the current local files. Order for the BGU root: recovery, then `patches/response_cache_requeue/sync_patch.sh`.

Order: (1) read-only discovery of the model, adapter, identity and venv paths; (2) run `stage_and_sync_extv2_eval_root.sh` on the Mac (stages from the archive, verifies the manifest, copies, re-verifies on BGU); (3) CPU preparation `eval_extv2_prepare_cpu.sbatch` (token verification with the real tokenizer and chat template, context window; existence and sha256 of every historical input; dry runs of all four kinds, each re-checking the adapter location, the identity record and, for R2, the training-run records, the retrospective verification record `~/ibm-benchson/r2_retro/retro-25128435/r2_retro_verification.json` and the binding of the batch probe `~/ibm-benchson/eval_runs_r2/eval-r2-25128555-r0/batch_probe/batch_probe.json`; exit 0 only if all pass); (4) GPU longest-example probe (`EVAL_PROBE_LONGEST=8`); (5) R0 and R1 full runs, then base and R2 (R2 needs its batch probe). No step 4 or 5 job is submitted before the user approves it.

## V2 results: R0 versus R1 (analysed 2026-12-20)

Labels: [V] verified by code in this repository, [R] reported by BGU records (checked for internal consistency only), [S] statistical result, [O] descriptive observation, [H] hypothesis (not tested), [U] unknown.

### Inputs and integrity [V]
Archive `outputs/extended_test_v2/results/extv2_r0_r1_results.tar.gz` (sha256 `2c795e1525370dd0f9e5c5984d3eb8b3d8f0b2d12766b1065ee5bf4792980a25`, equals its `.sha256` file; the archive and the extracted raw outputs were not changed). Runs: R0 `extv2-r0-25678023-r3`, R1 `extv2-r1-25678024-r4`, dataset revision `472c60324c2b`. 56 of 56 integrity checks pass; nothing was repaired or excluded: 2,100 unique example ids per model, 700 per family, 21 tasks with the frozen sizes, identical ids, prompts, references, document hashes and dataset revision, identical frozen group labels and schema identity, example_map equal to the map rebuilt from the frozen dataset, metrics defined and valid (EM implies JSON validity and schema compliance), lm-eval samples equal predictions, lm-eval per-task EM equal to the recomputed value, V2 generation arguments on every sample (greedy, temperature 0, `max_gen_toks` 4096, stop four newlines), identical command apart from run paths and the adapter, pinned base revision, different pinned adapter sha256 values, different caches, and the cache arithmetic below. Point estimates equal the run `aggregates.json` values.

Cache and preemption history [R; arithmetic and continuity verified]: R0 job 25678023 had 4 attempts (r0, r1, r2 interrupted; r3 completed); the final attempt reused 224 cached responses and generated 1,876 (10.7 % of the responses come from interrupted attempts). R1 job 25678024 had 5 attempts; the final attempt reused 376 and generated 1,724 (17.9 %). The counts recorded at the start of an attempt differ from the entries really persisted in the database; this is documented, not repaired. Limitation [I]: requests generated after a resume are batched differently from an uninterrupted run (batch 8, bf16, padding) and can differ in rare tokens; cached responses are the interrupted attempt's output; the cached requests are probably the longest prompts (lm-eval order, not re-verified). The effect was not measured; the resume-robustness check below is an approximation.

### Methods
Matching by `example_id`. Uncertainty: paired cluster bootstrap resampling whole schemas (canonical schema identity `schema_hash`, 1,031 clusters), B = 10,000 replicates, fixed seed 20261220 (per-call seeds derived from the seed and the endpoint label), percentile 95 % intervals; macro endpoints (Hard-9 and All-21 unweighted means) are recomputed inside every replicate, and a replicate in which a required task is empty is discarded and counted (`valid_resamples`; this matters only for the originals-only subset: 9,505 and 9,474 of 10,000 valid replicates, so those intervals are conditional). Bootstrap p-values are two-sided sign p-values of the replicate differences. Exact McNemar tests are supplementary: they assume independent pairs and ignore schema clustering, so they can be too optimistic where examples share schemas. Multiplicity: the primary endpoint (Hard-9 unweighted EM) is a single pre-specified test; the 14 secondary overall endpoints are Holm-adjusted together; the six pre-specified length and structural-complexity cells are Holm-adjusted together; family, tier, task, origin and the joint length x structural cells are exploratory and adjusted only within their own dimension. Frozen length and structural-complexity labels are used as stored; thresholds and membership are never recomputed (structural complexity is a structural property of the schema and prompt, not measured model difficulty). Cells with fewer than 30 rows or 20 schemas are flagged `small_cell`. Group tables report row-weighted EM within the group.

### Overall results [S] (R1 minus R0, percentage points)
| endpoint | R0 | R1 | difference [95 % CI] | p | Holm p |
|---|---|---|---|---|---|
| Hard-9 unweighted EM (primary) | 63.67 | 66.05 | +2.38 [+0.20, +4.59] | 0.034 | single test |
| All-21 unweighted EM | 76.37 | 77.71 | +1.34 [-0.28, +2.90] | 0.101 | 0.909 |
| row-weighted EM (all rows) | 72.05 | 73.81 | +1.76 [+0.19, +3.29] | 0.031 | 0.409 |
| Hard-9 row-weighted EM | 66.67 | 68.91 | +2.24 [+0.27, +4.18] | 0.029 | 0.409 |
| JSON validity (row-weighted) | 93.67 | 92.38 | -1.29 [-2.49, -0.10] | | 0.43 |
| schema compliance (row-weighted) | 86.05 | 86.57 | +0.52 [-0.90, +1.91] | | ns |
| semantic fidelity (row-weighted) | 90.46 | 89.51 | -0.96 [-2.12, +0.19] | | ns |
| change fidelity (fix and modify) | 88.14 | 87.63 | -0.51 [-2.16, +1.08] | | ns |

Relative improvement of the primary endpoint: +3.75 % [+0.3, +7.4]. Exact paired EM counts: both correct 1,405; both wrong 442; correct only with R1 145; correct only with R0 108 (exact McNemar p = 0.0234, supplementary). The primary interval excludes zero, but the lower end is close to zero and no secondary endpoint is significant after Holm adjustment. In summary: a small positive exact-match difference in the primary endpoint, with R1 not better on JSON validity.

### Stratified results [S, O]
- Family (exploratory): create -0.14 [-2.86, +2.57] (R1 only 45, R0 only 46); fix +1.29 [-1.43, +3.86] (47 / 38); modify +4.14 [+1.71, +6.57] (53 / 24, Holm p 0.004). Difference-in-differences: modify minus create +4.29 [+0.71, +7.80] (Holm 0.056), fix minus create +1.43 (not significant), modify minus fix +2.86 [-0.45, +6.25]. The modify gain is the only family-level difference that survives adjustment; R1 gains in modify in 6 of 7 tiers.
- Length (pre-specified): short (n = 957) +1.88 [+0.21, +3.56] (Holm 0.094), medium +1.08 [-2.37, +4.45], long +2.22 [-1.33, +5.77]. Structural complexity (pre-specified): low +1.43 [-0.29, +3.14], medium +2.00 [-0.86, +4.92], high +1.86 [-1.41, +5.17]. No cell is significant after Holm; the direction is positive in all six. There is no evidence of a difference between groups.
- Tiers and tasks (exploratory): no tier is significant after adjustment; the largest single-task differences rest on 40 to 80 rows (create/schemas +7.5, create/Github_easy -7.5) and are not interpretable alone. Joint length x structural cells are sparse (e.g. long and low complexity has 7 rows, flagged) and exploratory.
- Origin (exploratory): original rows +2.06 [-1.35, +5.45] (row-weighted).

### Sensitivity analysis (Hard-9 unweighted EM difference) [S]
All rows +2.38 [+0.20, +4.59]. Original 436 rows only: -0.27 [-5.36, +4.57] (R1 only 31, R0 only 22; row-weighted +2.06 [-1.35, +5.50]); new 1,664 rows only: +2.48 [-0.08, +5.13] (row-weighted +1.68 [-0.12, +3.47]). Without the 14 structure-only flagged rows: +2.38 [+0.16, +4.60]; without the 8 references above 2,048 tokens: +2.39 [+0.13, +4.61]; without both: +2.39 [+0.17, +4.63]. Excluding the 376 longest prompts (an approximation of the rows that may have been served from interrupted attempts; n = 1,724): Hard-9 +3.57 [+1.09, +6.12], row-weighted +1.91 [+0.23, +3.54]. The result is therefore not driven by the flagged rows, the long references or (as far as this approximation shows) the resumed requests, but the originals-only subset shows no difference (wide interval, 436 rows, 188 schemas), so a gain on the historical-style rows is not demonstrated. Historical-evaluation caveat: the historical 450-row evaluations used `max_gen_toks` 2,048 and V2 uses 4,096; excluding the 8 long references does not remove the decoding-budget difference, so V2 values must not be compared with the historical scores as model improvement.

### Error analysis [O] (from the existing metrics only; no new judge)
Failure categories (correct, invalid JSON, schema violation, valid content mismatch for create, valid wrong change and valid correct change with other differences for fix and modify): in modify, R0 has 102 failures (valid wrong change 26, other differences 30, schema violation 15, invalid JSON 31) and R1 73 (14, 17, 3, 39). Transitions in modify: wrong change to correct 17, other differences to correct 15, schema violation to correct 8, invalid JSON to correct 13, against correct to invalid JSON 15. Create shows two-way churn (correct to content mismatch 35, content mismatch to correct 30), which is why its net difference is zero. R1 has more invalid JSON than R0 (160 against 133 failures overall); by the form of the JSON parse error: extra closing brackets 18 against 4, other trailing data 32 against 13, unexpected end of text, i.e. a missing delimiter (`delimiter_at_end`), 55 against 69, delimiter inside 34 against 28, property name 15 against 9, other 6 against 10. Trimming extra data would rarely recover the prediction (the trimmed prefix equals the reference in 7 of R1's cases and 3 of R0's). Prediction-length heuristics show few extreme length ratios (ratio above 2: R1 8 failures, R0 17), so truncation by the token budget does not look like the main failure mode; token counts of the predictions were not available. Representative examples (a fixed rule: smallest sha256 of the seed and the example id per direction and family, 3 each) are in the private directory, not in Git.

[H] hypotheses, not tested: R1's extra training data may reduce edit-operation errors in modify, where R0 had more room to improve; the added bracket and trailing-content errors may come from deep nesting or from the generator and format of the added examples (granite-4.0-h-small, against gpt-oss-120b for the first 3,000); a different checkpoint-selection rule could change the result.

### Interpretation and limits
R1 was trained on 6,945 examples (best checkpoint at step 782 of 1,173) against 3,000 for R0 (507 steps) [R, repository status document]; the per-family counts also changed (modify x2.5, create x2.3, fix x2.2). R0 and R1 differ in training data volume, composition, generator, number of steps and checkpoint selection, so none of the observed differences can be attributed to training volume alone. There is one training run per arm and one greedy generation per example, so seed-to-seed variability is not captured by any interval here (the intervals reflect example and schema sampling only). The stratified p-values are exploratory except where stated. The numerical effect of cache resumption is not measured. Nothing here changes the frozen groups, the dataset or the plan.

### Analysis infrastructure and artifacts
Code (new, not part of the BGU deployment manifest): `controlled_experiment/scripts/extv2_analysis.py` (library), `analyze_extv2.py` (command line: integrity first, stops with exit code 2 and writes only the integrity report on any failure), `extv2_figures.py` (reads only the aggregate `results.json`); tests `controlled_experiment/tests/test_extv2_analysis.py` (24 tests; the real-data tests need `EXTV2_RESULTS_DIR`, `EXTV2_GROUPS_DIR` and `EXTV2_DATASET`). Base and R2 are added with `--runs NAME=dir ... --pair R1:Base` and so on; no definition changes; the figure colours for three or more models must be re-validated (the R0 and R1 pair is validated). Re-running with the same inputs reproduces `results.json` exactly (the metadata block differs in time and code hashes). Aggregate outputs: `outputs/extended_test_v2/analysis/r0_r1/public/` (`results.json`, `integrity_report.json`, 12 tables in `tables/`, 7 figures as PNG and PDF in `figures/`); private per-example outputs (predictions, paired table, discordant cases, representative examples) are in `outputs/extended_test_v2/analysis/r0_r1/private/`; `outputs/` is ignored by Git and the private directory must stay outside Git.

## Final three-model comparison: Base, R0 and R1 (2026-12-20)

Scope update (2026-12-20, by the maintainer): the aLoRA arm (R2) is discontinued. R2 is outside the current research scope: it is not evaluated, retrained or deleted, and its code, artifacts and historical documentation (including every R2 statement elsewhere in this document) are preserved unchanged as history. The final comparison covers three models on the same frozen 2,100 examples (dataset revision `472c60324c2b`, frozen length and structural-complexity groups, identical decoding including `max_gen_toks = 4096`): Base (Granite 4.1 3B, no adapter), R0 (LoRA on the original 3,000-example training set) and R1 (LoRA on the expanded 6,945-example training set).

### Inputs and integrity [V]
Base archive `extv2_base_results.tar.gz` (sha256 `d30fe0dd…f7cc`, equal to its `.sha256` file) was extracted separately from the R0/R1 archive (sha256 `2c795e15…0a25`); run `extv2-base-25700163-r2`, kind `base`. `analyze_extv2.py` ran 92 integrity checks over the three runs and both archives, all passing, nothing repaired or excluded: identical 2,100 example ids, prompts, references, tasks and frozen group labels; identical base model revision (`c0650403…`), decoding, dataset revision and bf16/batch settings; no adapter anywhere in the Base run (no `peft` model argument, no adapter directory, no adapter hash in any row); R0 and R1 with distinct adapters; per-run cache identities distinct. Negative controls (tests) show that a `peft` argument, an adapter hash, a changed base revision, a changed prompt hash, a dropped row, a changed metric and a shared cache identity in the Base run are each detected. The three-model run reproduces the earlier R0/R1 analysis exactly: the R1-minus-R0 block of `results.json` is identical to the standalone `analysis/r0_r1` run (the older outputs are untouched).

### Statistical design and multiplicity [D]
Methods are unchanged: paired schema-clustered cluster bootstrap (1,031 whole-schema clusters), 10,000 replicates, seed 20261220, percentile 95 % intervals, identical resamples in all pairs; Hard-9 unweighted EM is the primary endpoint.
- Primary comparison (original, pre-specified, single test): R1 versus R0, Hard-9 unweighted EM. Its p value (0.034) is not adjusted and is not changed by adding Base.
- Additional comparisons (added after the R0/R1 analysis, not pre-specified in the original plan): R0 versus Base and R1 versus Base on Hard-9 unweighted EM; Holm over these two (m = 2). A more conservative Holm over all three pairs is also reported. Both are in `results.json["multiplicity_across_pairs"]`.
- Secondary endpoints (14 per pair), strata and sensitivity analyses are adjusted only within their own pair and dimension, as before; no adjustment is made across pairs. Every analysis other than the R1-versus-R0 primary test is additional and descriptive.
- p values below 0.0002 are at the resolution limit of 10,000 replicates (reported as p < 0.0002).

### Results [S]
| endpoint (percentage points) | Base | R0 | R1 | R1 - R0 [95 % CI] | R0 - Base [95 % CI] | R1 - Base [95 % CI] |
|---|---|---|---|---|---|---|
| Hard-9 unweighted EM (primary for R1 - R0) | 53.59 | 63.67 | 66.05 | +2.38 [+0.20, +4.59], p = 0.034 | +10.08 [+7.42, +12.70], p < 0.0002 | +12.47 [+9.66, +15.25], p < 0.0002 |
| All-21 unweighted EM | 67.12 | 76.37 | 77.71 | +1.34 [-0.28, +2.90] | +9.25 [+7.08, +11.46] | +10.59 [+8.46, +12.74] |
| row-weighted EM (all rows) | 62.19 | 72.05 | 73.81 | +1.76 [+0.19, +3.29] | +9.86 [+7.84, +11.85] | +11.62 [+9.57, +13.63] |
| Hard-9 row-weighted EM | 56.33 | 66.67 | 68.91 | +2.24 | +10.34 [+7.86, +12.81] | +12.59 [+10.03, +15.10] |
| JSON validity (row-weighted) | 99.19 | 93.67 | 92.38 | -1.29 | -5.52 [-6.87, -4.26] | -6.81 |
| schema compliance (row-weighted) | 89.43 | 86.05 | 86.57 | +0.52 | -3.38 [-4.98, -1.86] | -2.86 |
| semantic fidelity (row-weighted) | 91.30 | 90.46 | 89.51 | -0.96 | -0.83 [-2.19, +0.50] | -1.79 |
| change fidelity (fix and modify) | 85.27 | 88.14 | 87.63 | -0.51 | +2.87 [+0.82, +4.92] | +2.36 |

Holm p for the Hard-9 additional comparisons: 0.0004 each (m = 2) and 0.0006 (over all three pairs). Exact paired EM counts: R0 vs Base both correct 1,179, both wrong 460, R0 only 334, Base only 127; R1 vs Base 1,189 / 433 / 361 / 117 (exact McNemar, supplementary and ignoring clustering: p = 1.6e-22 and 5.4e-30). Both adapters beat Base on exact match with intervals far from zero. The Base comparison is not confounded by dataset size, but it does not identify why the adapters gain (see the limits below).

Stratified (all tables in `analysis/three_model/public/tables/`): the adapters beat Base in every family, every pre-specified length group and every structural-complexity group. R0 minus Base, family: create +11.71 [+8.43, +15.00], fix +4.29 [+1.00, +7.43], modify +13.57 [+10.00, +17.14]; R1 minus Base: create +11.57, fix +5.57 [+2.29, +8.72], modify +17.71 [+14.00, +21.57]. Length (R0 / R1 minus Base): short +10.24 / +12.12, medium +12.72 / +13.80, long +6.50 / +8.72 (long is the smallest gain, with the widest intervals). Structural complexity: low +11.00 / +12.43, medium +12.86 / +14.86, high +5.71 / +7.57. The gain is smaller where prompts are long or structurally complex, and Base accuracy there is also lowest (43.8 % on long, 43.1 % on high complexity). Original-436 rows only: R0 minus Base +13.60 [+8.25, +19.29] (Hard-9). All sensitivity analyses (original rows only, new rows only, without flagged rows, without the 8 long references, without the rows possibly served from interrupted attempts) are in `*_endpoints_and_sensitivity.csv`; none reverses a direction.

### The Base trade-off [V, O, H]
Base has much higher JSON validity (99.19 %) than R0 (93.67 %) and R1 (92.38 %), higher schema compliance than both adapters (89.43 vs 86.05 / 86.57) and slightly higher semantic fidelity (91.30 vs 90.46 / 89.51), yet lower exact match. All numbers below are computed from the stored metrics and predictions; nothing was rescored, trimmed or post-processed.
- [V] Invalid JSON: Base 17, R0 133, R1 160 of 2,100. In every model, invalid JSON always has schema compliance 0 and semantic fidelity 0, and no prediction is schema-compliant while invalid.
- [V] The schema-compliance decrease is entirely a consequence of invalid JSON. Compliance failures: Base 222 (17 invalid JSON + 205 valid but non-compliant), R0 293 (133 + 160), R1 282 (160 + 122). Among each model's own valid-JSON predictions (conditional, descriptive; different subsets) the adapters are more compliant than Base: 90.16 % (Base), 91.87 % (R0, +1.71 [+0.39, +3.02]), 93.71 % (R1, +3.55 [+2.22, +4.86]); valid-but-non-compliant outputs fall 205 to 160 to 122.
- [V] Descriptive and conditional, not a paired comparison: each model produces valid JSON on a different subset of the 2,100 examples (Base on 2,083, R0 on 1,967, R1 on 1,940), so every "given valid JSON" figure compares different example sets, and differences between models there may reflect which examples each model gets valid rather than model quality; the intervals are conditional on the resample having a non-empty denominator. The same pattern holds for semantic fidelity (given valid JSON: Base 92.04, R0 96.58, R1 96.89) and exact match (given valid JSON: 62.70, 76.92, 79.90; given schema-compliant: 69.54, 83.73, 85.26).
- [V] Forms of invalid JSON (parser message): R0 69 unexpected end, 28 missing delimiter inside, 13 other trailing data, 4 extra closing brackets, 9 bad property names, 10 other; R1 55, 34, 32, 18, 15, 6; Base 17 in total, mostly trailing data in `modify`. R1 has more trailing content and extra closing brackets than R0. In only 3 R0 and 7 R1 outputs is the first complete JSON value equal to the reference followed by extra content (diagnostic only; these are still scored invalid).
- [V] Outcome categories (exclusive; Base / R0 / R1): exact match 1,306 / 1,513 / 1,550; create content mismatch 296 / 171 / 176; schema violation 205 / 160 / 122; invalid JSON 17 / 133 / 160; fix/modify valid wrong change 171 / 70 / 59; valid correct change with other differences 105 / 53 / 33. Examples exact for an adapter but not for Base: R0 334 (create 115, fix 82, modify 137), R1 361 (113, 86, 162); Base exact but not the adapter: 127 and 117, of which 39 (R0) and 52 (R1) are invalid JSON in the adapter.
- [V] Base valid-JSON-not-exact outputs differ in content more often than in structure: of 757 comparable objects, 531 have the same top-level keys as the reference, 208 miss keys and 58 add keys (R0: 342 of 440 same; R1: 285 of 373).
- [V] Formatting: all Base predictions are multi-line pretty-printed JSON; R0 and R1 emit compact JSON (R0 3 and R1 0 multi-line). All 1,306 Base exact matches are multi-line, so formatting itself does not prevent an exact match (scoring parses JSON).
- [O, inconclusive] Generation length: token counts and finish reasons were not recorded, so budget truncation can neither be established nor excluded from the stored data. Character counts are only a heuristic: a token can decode to fewer than one character (byte pieces of multi-byte characters, special tokens, stripped text), so an output shorter than 4,096 characters is not proven to be below the 4,096-token budget without a verified tokenizer-specific bound on the generated token ids, which is not available. Descriptively: 11 of 133 (R0), 12 of 160 (R1) and 2 of 17 (Base) invalid outputs have at least 4,096 characters, which makes a budget stop plausible for them; 95 of R0's and 88 of R1's invalid outputs end inside open brackets, of which only 3 and 2 have 8,192 or more characters. Most invalid outputs are therefore short, which is consistent with, but does not prove, early end of generation or stray delimiters rather than budget truncation. Recording finish reasons and token counts in a repeated run is the way to settle it.
- [H, untested] Fine-tuning on compact JSON may weaken bracket balancing for long or deeply nested outputs, or cause premature end of generation; Base's pretty-printing and its conservative behaviour may make it robust to these errors; R1's additional trailing-data and extra-bracket errors may come from the added data (generator, formats). Establishing causes needs the finish reasons and token counts of a repeated run, or a constrained-decoding comparison; neither is available.
- [O] Net effect: adapters trade a loss of JSON validity (about 5 to 7 points) for a gain of about 10 to 12 points of exact match. Because invalid outputs score zero on every quality metric, a JSON-validity repair or constrained decoding step would be expected to convert part of the 133 and 160 invalid outputs; that expectation is not tested here and no post-processing was applied.

### Figures and tables
Published aggregate results (README, `results.json`, all nine figures as PNG and PDF, 41 aggregate tables, artifact index and checksums): [controlled_experiment/results/extended_test_v2/](../controlled_experiment/results/extended_test_v2/README.md). The directory is assembled from `analysis/three_model/public/` by `controlled_experiment/scripts/build_extv2_results_dir.py` and contains no per-example records or predictions. The private evaluation dataset was built by `controlled_experiment/scripts/build_extv2_publication.py` and uploaded by the maintainer on 2026-12-20 to the private Hugging Face repository `benchson-research/benchson-data-experiments`, branch `extended-test-v2` (direct link: https://huggingface.co/datasets/benchson-research/benchson-data-experiments/tree/extended-test-v2 ; upload commit `b93fe34a549929a5cca817401183085fa934b051`, 20 files under the branch root and `extended_test_v2/`, dataset revision `472c60324c2b`). Remote verification against the local release passed; `main` (`7c74b2203a69fdf77614cc66fcbf12751de6b350`) and all other branches were unchanged, and the repository remains private. The branch was created from the original baseline commit `1e8aad270c7f0e1f82d139bbe1e32a345188b697`, not from `main`: the six inherited training and historical test files were deleted on the branch only, so its tree is evaluation-only while its history is inherited.

`analysis/three_model/public/figures/` (PNG at 300 dpi and PDF): fig1 overall, fig2 by family, fig3 by length, fig4 by structural complexity, fig5 by tier, fig6 paired improvements and regressions, fig7 paired differences with 95 % intervals, fig8 error analysis, fig9 quality trade-off. Colours (checked with a palette validator for CVD and normal vision on white): Base olive `#7a8f1e`, R0 blue `#2a6fbb`, R1 orange `#d9730d`. Tables: `tables/*.csv` (per pair endpoints, strata, family contrasts, transitions; trade-off decomposition, failure categories, invalid-JSON forms). The R0/R1-only analysis stays separately in `analysis/r0_r1/`. Private per-example material (`private/`, `tradeoff_examples.md`) is outside Git. Code: `analyze_extv2.py` (three pairs, `--workers`, multiplicity block), `analyze_extv2_tradeoff.py` (new), `extv2_figures.py --three`; tests `test_extv2_analysis.py` (24) and `test_extv2_three_model.py` (15).

### Dataset, protocol and execution history relevant to the comparison [R/V as marked]
- Dataset expansion: the historical test split had 450 rows; Extended Test Set V2 has 2,100 rows (436 original-origin rows and 1,664 new rows, 700 per family, 21 tasks), frozen by revision `472c60324c2b` together with the length groups (three prompt-token groups) and structural-complexity tertiles, which no result may change.
- Generation budget: V2 uses `max_gen_toks = 4096` for every model, against 2,048 in the historical evaluations; this is a documented deviation, and the sensitivity analysis excluding the 8 references above 2,048 tokens does not change the conclusions.
- Cache and preemption (BGU partition gpu preempts with requeue): R0 job 25678023 ran 4 attempts (final attempt reused 224 cached responses, generated 1,876); R1 job 25678024 5 attempts (reused 376, generated 1,724); Base job 25700163 3 attempts (final attempt reused 24, generated 2,076). Responses generated after a resume can differ in rare tokens from an uninterrupted run because of different batching [I, not measured]; the resume-excluded sensitivity analysis is included for each pair.
- Remaining before JSONSchemaBench: the external generalisation evaluation is not started and no script exists in the repository.

### Limitations
- R0 and R1 differ in more than training volume: number of examples (3,000 vs 6,945), steps (507 vs 1,173), generator and composition of the added data, and checkpoint selection (R1 best checkpoint at step 782). The R1-versus-R0 differences therefore cannot be attributed solely to dataset size.
- One training run per arm and one greedy generation per example: seed variability is not in any interval (intervals reflect example and schema sampling only).
- The Base-versus-adapter comparison measures the effect of the whole fine-tuning recipe, not of any single factor.
- Comparisons involving Base are additional analyses; the R1-versus-R0 Hard-9 result is the single original primary test, and its lower confidence bound is close to zero.
- Finish reasons and token counts of predictions are not recorded, so truncation cannot be conclusively determined and the causes of invalid JSON remain hypotheses.

## Current status and remaining work

### Execution history of the V2 evaluation (2026-12-19; [R] = reported from BGU, not verified here)
| job | outcome |
|---|---|
| 25672486 | CPU preparation: token verification passed (0 prompt, 0 token-count, 0 length-group mismatches); base/R0/R1 dry runs passed; R2 refused until the retrospective-verification supplement was deployed [R] |
| 25672741 | CPU preparation including R2 passed; used the runner before the probe fix [R] |
| 25672742 | R0 GPU probe failed after 5 s: `UnboundLocalError: probe` (local variable shadowed the module function); fixed by renaming to `batch_probe` [V: reproduced by a regression test] |
| 25673930 | GPU longest-example probe passed: 24 of 24 examples, peak 34,180 MiB, no out-of-memory [R] |
| 25674449 (R0), 25674450 (R1) | full runs preempted (partition gpu: PreemptMode=REQUEUE; both used `--no-requeue`); all inference lost because lm-eval writes samples only at the end; R0 had reached 9 of 2,100 requests [R] |
| 25677899 | CPU preparation after the cache patch: COMPLETED exit 0 (cache filesystem check rc 0, token verification rc 0, no failed dry run) [R] |
| 25678023 (R0), 25678024 (R1) | full evaluations with response cache and requeue: COMPLETED after 4 (R0) and 5 (R1) attempts; archive checked and analysed on 2026-12-20 (see the results section) [R status; V analysis] |
| 25700163 (Base) | full evaluation with response cache and requeue: COMPLETED after 3 attempts (run `extv2-base-25700163-r2`); archive checked and analysed on 2026-12-20 (see the final three-model comparison) [R status; V analysis] |

### Verified, reported and assumed
- [V] The local evaluation code, scripts and sbatch files equal the deployment manifest (`controlled_experiment/deploy/extv2/SHA256SUMS.txt`, 72 entries, 0 mismatches against a tree assembled from the working tree, the archive dataset and the frozen groups; guarded by `test_working_tree_code_equals_the_deployment_manifest`). The recovery and cache patch scripts were run end to end on stand-ins for the BGU files with the real current local files: both pass, tampered files and a non-approved runner are refused without changes.
- [R] The BGU root passed its own check after the recovery and the cache patch (72 manifest entries, 0 checksum mismatches, one requeue directive). The real BGU hashes of the three pre-patch files cannot be reproduced locally.
- [I] After a resume, requests still to be generated are batched differently from an uninterrupted run (batch 8, bf16, padding), so a newly generated response can differ in rare tokens from an uninterrupted run; cached responses equal the interrupted attempt's output. Not measured.
- [D] R2 never uses the response cache (the activation audit needs real forward passes for all 2,100 documents); `eval_extv2.sbatch` refuses R2 unless it is submitted with `--no-requeue`.
- [U] The numerical effect of cache resumption on BGU (not measured).

### Remaining work
1. R2 (aLoRA) is discontinued and outside the current research scope (2026-12-20); it is not evaluated, retrained or deleted, and its code, artifacts and documentation are preserved.
2. The Base evaluation is complete and analysed (see the final three-model comparison).
3. Possible follow-ups, only if approved: a quantitative check of cache-resume effects (re-run a sample of resumed requests uninterrupted), recording finish reasons and token counts to settle the causes of invalid JSON, a second training seed per arm, and an ablation separating dataset volume from the other R0/R1 differences.
4. External JSONSchemaBench generalization evaluation (no scripts exist in the repository yet; not started).
5. Manual steps by the maintainer: push of the commits (the Hugging Face upload of the Extended Test V2 dataset is done, see above). The three-model analysis code and its documentation are committed (26da6c0) and on the remote branch.
