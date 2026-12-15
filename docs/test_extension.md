# Benchson V2 extended test set (2,100 rows)

Status: machinery implemented and unit-tested. No real generation has been run.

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

## Providers, context and safety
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

## Length / difficulty
`features_raw.jsonl` stores raw features only. No weights or boundaries are fixed here, and no R0/R1 outcomes are used.

## Local generation on BGU (dual vLLM) - replaces the expired watsonx trial

The extension is generated and validated entirely on the BGU Slurm cluster. The pipeline is unchanged (`src/run_test_extension.py`,
`ExtensionRun`, frozen manifests, every quality gate); only the two providers differ. Config: `configs/test_extension_v2_bgu_vllm.json`
(gitignored like the other configs; `git add -f` when it is committed).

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
