# R0 and R1 evaluation artifacts: guide

Scope: the two LoRA runs R0 (baseline, 2,700 training rows) and R1 (enlarged data, 6,250 training rows) evaluated on the 450 Benchson test rows (21 lm-eval tasks). Evidence labels: **[V]** verified by a script here, **[R]** reported by the project owner or read from a page that may be stale, **[U]** not verified.

## 1. Where the artifacts are

| artifact | location | notes |
|---|---|---|
| Full lm-eval outputs (prompts, targets, raw responses, metrics), 21 `samples_*.jsonl` + 1 results JSON per run | Hugging Face `benchson-research/benchson-data-experiments` (**private**, authorized organization access required), `evaluation/R0_LoRA_3K/`, `evaluation/R1_LoRA_7K/` | results JSON is a sanitized copy; samples unchanged |
| Per-example predictions (one row per test example) | same folders, `predictions.jsonl` | unchanged copies |
| Paired Human Validation dataset (JSONL, CSV) | `evaluation/human_validation/` | derived, see section 3 |
| Error analysis tables | `evaluation/R0_vs_R1_error_analysis/` and, for the report and summary, `results/r1_error_analysis/` in this repository | CSV and the raw-prediction JSONL stay out of git (`*.csv` is ignored; the JSONL holds raw predictions) |
| Evaluator, scorer, task definitions | `lm_eval_tasks/utils.py`, `lm_eval_tasks/*.yaml` | GitHub |
| Scripts | `scripts/build_eval_publication.py`, `scripts/analyze_r1_errors.py`, `scripts/analyze_r1_data.py` | GitHub |
| Run provenance | R0: training job 24563938 (`r0-24563938-r0`), evaluation job 25042347. R1: training job 25046669 (`r1-25046669-r0`), evaluation job 25052023 | `manifest.json` has hashes |
| Documentation of the folders | `publication_templates/evaluation_README.md`, `publication_templates/human_validation_README.md` (the `README.md` files in the Hugging Face folders were copied from earlier versions of these templates, see section 9) | |

Local copies (not in git): `r1_results/r0_predictions.jsonl`, `r1_results/eval-r1-25052023-r0/predictions.jsonl`, `r1_results/raw_evaluations/{R0,R1}/` (the original BGU outputs; their directory names contain the BGU user's home path, which is why the publication copies are re-organised).

## 2. Which files contain the full prompts and responses

- `lm_eval_samples/samples_benchson_<family>_<tier>_<timestamp>.jsonl`: per row `arguments.gen_args_0.arg_0` is the full rendered prompt (chat template applied; this is what the model saw), `target` is the reference as JSON text, `resps` / `filtered_resps` the raw generation, `doc` the original benchmark row (schema, input, instruction), plus all metrics and `doc_hash`, `prompt_hash`, `target_hash`.
- `predictions.jsonl`: `task, doc_id, name, prediction, target`, metrics and hashes, without the prompt.
- `human_validation/paired_examples.*`: prompt, schema, input, expected response and both responses side by side.

## 3. Using the paired Human Validation dataset

450 rows (150 per family), key `example_id = <task>#<doc_id>`. Column groups: identifiers; task content; the two raw responses; **official evaluator outputs**; **automatically derived** fields (`paired_outcome`, `auto_stage_*`, `auto_failure_flags_*`); **empty human annotation columns** (`human_judgment_r0/r1`, `agreement_with_evaluator_r0/r1`, `human_explanation`, `reviewer_notes`). Nothing is pre-filled. Distribution of `paired_outcome` [V]: both correct 315, both incorrect 79, only R0 correct 22, only R1 correct 34. Full column description: `publication_templates/human_validation_README.md`.

## 4. How the official evaluator works [V, `lm_eval_tasks/utils.py`]

Per generation: `parse_json` strips a leading Markdown fence if present and calls `json.loads` (any failure gives `None`, text before or after the JSON makes parsing fail). `json_validity` = parse succeeded. `schema_compliance` = `jsonschema.validate` passes (any exception other than a validation error, e.g. a malformed schema or an unresolvable `$ref`, also gives 0). `semantic_fidelity` = fraction of the reference's leaf values found at the same path with an equal value (JSON-aware equality: 10 equals 10.0, `true` is not 1, dict key order is irrelevant, list order matters; empty dicts and lists count as leaves). `exact_match` = schema compliant AND fidelity 1.0. `change_fidelity` (fix and modify only) = fraction of the paths that differ between the input and the reference that the output reproduces; it is not part of `exact_match`. Decoding in the stored runs: greedy, 2,048 new tokens, stop sequence `"\n\n\n\n"`, chat template, no few-shot.

**What is recorded about failures: scores only.** There is no failure reason, no exception text, no violated schema keyword and no diff in any stored field. Categories such as "invalid JSON" or "missing fields" are derived afterwards by `analyze_r1_errors.py` from the stored text; they are heuristics, not evaluator output.

## 5. Known limitations of the official Exact Match

1. Only reference leaves are checked: extra fields or extra list items in the output are not penalised unless the schema forbids them. In these runs 7 of R0's 337 and 10 of R1's 349 exact matches carry extra leaf paths [V, derived flag].
2. For fix and modify, `exact_match` does not require the requested change to be made if the reference leaves are otherwise present; `change_fidelity` is reported separately.
3. Schema compliance with a remote `$ref` depends on network access at evaluation time and cannot be told apart from other schema errors. `benchson_create_schemas` #12 and #14 have such schemas; both runs scored them correct. Of the 900 run-rows, 896 were independently reproduced offline; for these 4 run-rows `json_validity` and `semantic_fidelity` were reproduced, but `schema_compliance` and `exact_match` could not be re-derived offline and the stored values are taken from the original evaluation [V].
4. One greedy generation per example; each arm is a single training run, so differences between R0 and R1 (R0 337/450, R1 349/450; exact sign test p = 0.141) are descriptive.
5. A raw, partial-credit `semantic_fidelity` and a saturated `json_validity` make the plain aggregate look high; the benchmark card recommends `exact_match` on the hard tiers.

## 6. Joining records

Join on (`task`, `doc_id`): `doc_id` is the row's position within its task in the lm-eval samples file (0-based, contiguous). `doc_hash`, `prompt_hash` and `target_hash` are identical between R0 and R1 for every row [V], which is how the pairing was verified. `sample_ref_r0/r1` in the paired dataset name the sample file and line.

## 7. Reproduce

```
python controlled_experiment/scripts/analyze_r1_errors.py --r0-predictions controlled_experiment/r1_results/r0_predictions.jsonl \
  --r1-predictions controlled_experiment/r1_results/eval-r1-25052023-r0/predictions.jsonl --test-dir data_published/7962b0947f7d/original_files \
  --utils lm_eval_tasks/utils.py --out-dir <new empty dir>
python controlled_experiment/scripts/build_eval_publication.py --r0-predictions ... --r1-predictions ... --r0-raw controlled_experiment/r1_results/raw_evaluations/R0 \
  --r1-raw controlled_experiment/r1_results/raw_evaluations/R1 --paired-errors controlled_experiment/results/r1_error_analysis/paired_errors.csv \
  --utils lm_eval_tasks/utils.py --analysis-dir controlled_experiment/results/r1_error_analysis --templates-dir controlled_experiment/publication_templates --out-dir <new dir>/evaluation
python -m unittest controlled_experiment.tests.test_build_eval_publication
```
The build script aborts without writing anything if any check fails: 21 tasks and 450 rows per run, identical R0/R1 documents and prompts, prediction rows equal to their samples, per-task means equal to the lm-eval results, and every stored metric re-computed with the benchmark's scorer. The re-computation reproduces all metrics except `schema_compliance` and `exact_match` of the 4 remote-`$ref` run-rows described in section 5, which are reported in the manifest (`not_rederivable_offline_remote_ref`) instead of being treated as errors.

## 8. Licensing, attribution and publication notes

Licenses: the card of the original dataset `aviv1ron1/Benchson` (provenance source of the test split) declares MIT (schemas from JSONSchemaStore and JSONSchemaBench, MIT per the card); `ibm-granite/granite-4.1-3b` declares Apache 2.0 (developer Granite Team, IBM; the card requests no further attribution or NOTICE). Only outputs are published, never model or adapter weights. Upstream licenses of single schema sources were not independently audited. Details: `publication_templates/evaluation_README.md`. The license information was read from stored copies of the pages [R].

Sanitization and scan:

Sanitization (publication copies only): the two results JSON files had 45 strings each with the BGU home path, replaced by `<PRIVATE_ROOT>`; everything else is unchanged; originals and their SHA256 are listed in `manifest.json`. Sample and prediction files are unchanged. A scan found no credentials or private paths; e-mail addresses and the `BEGIN PRIVATE KEY` strings are synthetic benchmark content (truncated placeholders such as `MIIEv...`). The Hugging Face location and its status are in section 9.

## 9. Hugging Face publication

- Destination: `benchson-research/benchson-data-experiments`, branch `main`, **private organization dataset**. Links work only for authorized organization members and must not be shared publicly. Base URL: <https://huggingface.co/datasets/benchson-research/benchson-data-experiments>. Folder of the artifacts: <https://huggingface.co/datasets/benchson-research/benchson-data-experiments/tree/main/evaluation> (and `.../evaluation/R0_LoRA_3K`, `.../evaluation/R1_LoRA_7K`, `.../evaluation/R0_vs_R1_error_analysis`, `.../evaluation/human_validation`).
- Upload: performed manually by the project owner; commit `113fcf79d5e00f3129b63bd245dc040b26611e86`; 55 files under `evaluation/` (the 54 artifacts of the manifest plus `manifest.json`) [R, reported by the owner from the upload log].
- Verification, by kind: **[V] local**: immediately before the upload the 54 prepared artifacts matched `manifest.json` in size and SHA256 (0 mismatches), the manifest SHA256 begins `cc87b63577d7be1b`, and every path under the `evaluation` folder that this guide documents corresponds to a manifest entry (automated test). **[R] upload log**: the owner reports a successful upload of 55 files. **[U] remote**: the remote repository's contents were not verified by Claude, because the repository is private and no authorized access is available here (an unauthenticated fetch failed). To verify remotely, an authorized member can download `evaluation/manifest.json` and compare the SHA256 of each file with it.
- Provenance: the original public dataset `aviv1ron1/Benchson` is the source of the test split and is referenced for attribution only; nothing was uploaded to it.
- Known documentation issue: the uploaded `evaluation/README.md` (sha256 `1e6bb8b8e742f7283d2c9cc2b8a7b59b838a95754219bbbded10c5bc3fef0029`) was written when the destination was thought to be the public dataset. It says "this repository" for the license and for the unchanged dataset configs, and does not state that the repository is private. It therefore needs a **separate, documentation-only correction** in the private repository; the corrected text is in `publication_templates/evaluation_README.md` (and the uploaded `human_validation/README.md`, sha256 `2791dba5477c1c51536d4b9bc8269270f056bfc6cebaa48609e576c905a5edc0`, contains no destination link, but its remote-`$ref` note was already current). `build_eval_publication.py` has no publication destination: it only writes a local directory, so a rebuild with the corrected templates changes the two README hashes and the manifest.
