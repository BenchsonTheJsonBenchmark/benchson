# Human Validation dataset: R0 vs R1, 450 paired examples

One row per original test example (150 create, 150 fix, 150 modify), in `paired_examples.jsonl` (structured values) and `paired_examples.csv` (same rows, lists and objects JSON-encoded in the cell, plus empty annotation columns).

## Keys

`example_id` = `<task>#<doc_id>`; join on (`task`, `doc_id`) with `R*_LoRA_*/predictions.jsonl` and with the lm-eval sample files (`sample_ref_r0`, `sample_ref_r1` give the file name and the `doc_id` = line index).

## Column groups

1. Identifiers: `example_id, task, family, tier, source, doc_id, doc_name, doc_hash, prompt_hash, target_hash`.
2. Task content: `prompt_rendered_chat_template` is exactly the text passed to the model (system and user text folded into one user turn, Granite chat template applied, special tokens shown as text, ending with the assistant generation prompt). `schema`, `input_json` (fix: erroneous JSON; modify: JSON to modify; empty for create), `instruction` (modify), `description` (create/fix grounding text), `expected_response` (the reference JSON as text).
3. Responses: `r0_response`, `r1_response` are the raw model generations (not parsed or cleaned).
4. **Official evaluator outputs** (`lm_eval_tasks/utils.py`): `r{0,1}_json_validity, _schema_compliance, _semantic_fidelity, _exact_match, _change_fidelity` (the last only for fix/modify). The evaluator stores scores only, no reasons.
5. **Automatically derived (not evaluator output)**: `paired_outcome` (`both_correct`, `both_incorrect`, `only_r0_correct`, `only_r1_correct`, from the two exact_match values), `auto_stage_r0/r1` (the first metric stage that failed) and `auto_failure_flags_r0/r1` (heuristic, independent flags from `scripts/analyze_r1_errors.py`, e.g. `invalid_json`, `schema_invalid`, `missing_fields`, `extra_fields`, `value_mismatch`; a flag is a measurable property, not a verified cause).
6. **Human annotation (empty, to be filled by the reviewer)**: `human_judgment_r0, human_judgment_r1, agreement_with_evaluator_r0, agreement_with_evaluator_r1, human_explanation, reviewer_notes`. Nothing is pre-filled; the reviewer defines the label vocabulary.

## Notes for reviewers

- `exact_match` requires valid JSON, schema compliance and every reference leaf reproduced; extra output fields are not penalised unless the schema forbids them. Review such cases against the schema, not only against the expected response.
- Documents `benchson_create_schemas#12` and `#14` depend on remote `$ref` resolution: their stored `schema_compliance` and `exact_match` could not be re-derived offline (the other metrics could); all other rows were independently reproduced.
