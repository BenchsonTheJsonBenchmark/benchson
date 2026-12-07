# R2 (Activated LoRA) feasibility and experimental design audit

Date: 2026-12-03. Status: audit; sections 0-11 are the original audit text, section 12 records what the later BGU runs verified and what is still pending. Original audit statement: audit only. Nothing was trained, installed, submitted, committed or run on BGU; no R0/R1 artifact, data file, prediction or evaluation script was modified.

Evidence labels: **[V]** verified from a file in this repository or from the PEFT 0.19.1 / lm-eval 0.4.10 / Transformers 5.9.0 source (read-only clones in a scratch directory outside the repository); **[I]** inference from verified facts; **[U]** not verifiable locally (a minimal read-only BGU check is given in section 9).

## 0. Verdict

**CONDITIONAL-GO** for implementing R2 (aLoRA on the exact R1 data). No blocking incompatibility was found: PEFT 0.19.1 implements aLoRA for `Linear` layers of any name, supports `generate()` with greedy decoding, the invocation sequence already exists in every training row and (by construction of the chat template) at the end of every evaluation prompt, and the existing training wrapper can enable it without editing the original script. The conditions are (section 10): C1 a CPU-only read-only BGU tokenizer check, C2 a bounded GPU smoke with a built-in activation probe, C3 new R2-specific guards (the existing R0/R1 guards deliberately reject aLoRA adapters), C4 a stated noise-floor plan so that R2 vs R1 can be interpreted.

## A. LoRA architecture of R0 and R1

### A.1 Configuration (identical in R0 and R1) [V]

Source: `original_training/scripts/train_lora.py` (sha256 `da2fb654...31845154`, executed unmodified through `controlled_experiment/scripts/run_train_lora.py`), the saved R0 adapter `r0_results/r0-24563938-r0/train_output/adapter_config.json`, `r0_results/.../r0_manifest.json`, `r0-train-24563938.out`, and `controlled_experiment/scripts/r1_plan.py` (R1 differs from R0 only in data, 6,250 vs 2,700 train rows, 1,173 vs 507 steps; its saved adapter and manifest exist on BGU only [U], but its configuration is the same unmodified script).

| item | value |
|---|---|
| PEFT type | LORA (`peft_type`), `task_type` CAUSAL_LM, PEFT 0.19.1 |
| rank r / alpha / dropout / bias | 16 / 32 (scaling 2.0) / 0.05 / none |
| target_modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| layers_to_transform / layers_pattern | null / null (all layers) |
| modules_to_save, use_dora, use_rslora, rank/alpha patterns | null, false, false, {} |
| alora_invocation_tokens | **null** (plain LoRA) |
| trainable / total parameters | 31,129,600 / 3,433,966,080 (0.9065%), printed in the R0 log |
| training | 3 epochs, per-device batch 2 x accumulation 8 = 16, AdamW (non-fused), lr 2e-4, cosine, warmup 5% of steps, weight decay 0, bf16, max length 2048, loss on the answer only, seed 42 (LoRA init unseeded), best checkpoint by eval loss |
| base model | `ibm-granite/granite-4.1-3b` revision `c0650403e44e78ec0262dab1c90914c65b196c4e`, bf16 |
| stack | BGU: torch 2.9.1+cu128, transformers 5.9.0, peft 0.19.1, accelerate 1.16.0 |

### A.2 Granite 4.1 3B layers and modules [I, strongly supported]

`config.json` of the snapshot is not in the repository and Hugging Face is not reachable from the audit sandbox [U]. The architecture below was derived from the logged parameter counts and is corroborated externally (a third-party model card for the same model states: dense, 40 layers, hidden 2560, GQA 40:8, tied embeddings, ~100k vocabulary). The derivation reproduces **both** logged counts exactly, to the unit:

- hidden 2560, 40 layers, 40 query heads x head_dim 64 (q width 2560), 8 KV heads (k/v width 512), MLP intermediate 8192, vocab 100,352, tied input/output embeddings, no biases.
- base parameters: per layer 2 x 6,553,600 (q, o) + 2 x 1,310,720 (k, v) + 3 x 20,971,520 (gate, up, down) = 78,643,200; x 40 = 3,145,728,000; embeddings 256,901,120; RMSNorm weights 207,360; total **3,402,836,480**. Adding the LoRA 31,129,600 gives **3,433,966,080** = the logged total.

LoRA parameters per layer (r = 16, r x (in + out)):

| module (path under `model.layers.N`) | in -> out | LoRA params |
|---|---|---|
| self_attn.q_proj | 2560 -> 2560 | 81,920 |
| self_attn.k_proj | 2560 -> 512 | 49,152 |
| self_attn.v_proj | 2560 -> 512 | 49,152 |
| self_attn.o_proj | 2560 -> 2560 | 81,920 |
| mlp.gate_proj | 2560 -> 8192 | 172,032 |
| mlp.up_proj | 2560 -> 8192 | 172,032 |
| mlp.down_proj | 8192 -> 2560 | 172,032 |
| **per layer** | | **778,240** |
| **x 40 layers (280 adapted Linear modules)** | | **31,129,600** |

The June aLoRA shape (r = 32, q/k/v/o only) gives 32 x 16,384 x 40 = 20,971,520, which equals the 20,971,520 stated in `original_training/README.md` [V], a second check of the dimensions.

Frozen: every base Linear weight (all 280 adapted modules' base weights and no other Linear exists in the blocks), token embedding (tied to the output head), all RMSNorm weights, all config constants. Trained: only `lora_A` / `lora_B` of the 280 modules; no embedding, norm or head parameter is trained (`modules_to_save` null), so the special tokens' embeddings are not changed by training [V].

## B. aLoRA compatibility

### B.1 What aLoRA is (and is not)

Activated LoRA is **not** AdaLoRA. AdaLoRA (`peft_type ADALORA`, `AdaLoraConfig`, SVD-parameterised, adaptively re-allocates rank across matrices) changes the adapter's structure. aLoRA keeps the plain LoRA parameterisation (`peft_type` stays `LORA`, same tensors and shapes) and adds one field to `LoraConfig`, `alora_invocation_tokens` (list of token ids): the low-rank update is applied only from the **start of the last occurrence** of that token sequence to the end of the sequence, including all generated tokens; earlier tokens see the base model only, so their K/V cache equals the base model's [V: PEFT `docs/source/developer_guides/lora.md`, `tuners/lora/variants.py`]. The test in `controlled_experiment/tests/test_eval_r0_plan.py` that uses `peft_type: "ALORA"` is only a rejection example; PEFT 0.19.1 has no such type [V].

### B.2 Source-level findings (PEFT tag v0.19.1, commit `ba6a190`) [V]

- `LoraConfig.alora_invocation_tokens` exists; setting it makes `Linear.resolve_lora_variant` return `ALoraLinearVariant` (`layer.py` l.806-813). It applies to any `nn.Linear` target, so the MLP modules (gate/up/down) are supported; conv layers raise.
- Training/eval forward: `PeftModelForCausalLM.forward` calls `get_alora_offsets_for_forward` (only if the batch is aLoRA-relevant), which finds the last occurrence of the invocation ids in each row of `input_ids` and stores `offset = seq_len - start`; `_enable_peft_forward_hooks` registers a pre-hook on every LoRA layer to pass the offsets. The variant adds `lora_B(lora_A(dropout(x))) * scaling` only on the last `offset` positions of the tensor; rows with no occurrence get no adapter at all (base model).
- Generation: `PeftModelForCausalLM.generate` computes offsets once from `kwargs["input_ids"]` (or `args[0]`); the same hooks stay active for the whole call, and during cached decoding (T = 1, offset >= 3 clipped to 1) every generated token is adapted. Left padding is correct because the offset is counted from the right end. **Beam search raises** (`num_beams > 1`); Benchson uses greedy (`do_sample: false`) [V: `lm_eval_tasks/benchson_create.yaml`].
- lm-eval 0.4.10 `HFLM` loads the adapter with `PeftModel.from_pretrained` and calls `self.model.generate(input_ids=context, max_length=..., stopping_criteria=..., use_cache=True, ...)` (`models/huggingface.py` l.707, l.1000), i.e. the PEFT `generate` wrapper with `input_ids` as a keyword; offsets are therefore computed and applied. The adapter is not merged (merging aLoRA raises), as for R0/R1 [V].
- Silent-failure modes (all fall back to the base model **without any error**): `alora_offsets` None (`inputs_embeds` only, or the invocation ids absent from a row), or a code path that bypasses `PeftModel.forward/generate` (for example calling the inner `base_model`). Gradient checkpointing is a documented incompatible path (PEFT issue #2826, cited in `original_training/scripts/train_alora.py`); R0/R1 do not enable it [V]. Merge/unmerge/`merge_and_unload` raise.
- Transformers 5.9.0: the only dependency the aLoRA code adds is `transformers.modeling_layers.GradientCheckpointingLayer`, which exists at tag v5.9.0 [V]. The README of the repository states the whole pipeline was exercised with PEFT 0.21.3 / transformers 5.23.0 and the June stack (PEFT 0.19.1 / transformers 5.9.0) and requires PEFT >= 0.17 for aLoRA [V as documentation; whether the exact pinned combination 0.19.1 + 5.9.0 + torch 2.9.1 trains Granite with aLoRA has not been executed by us, [U] until the smoke]. The June aLoRA evaluation itself ran on PEFT 0.19.1 / transformers 5.9.0 / lm-eval 0.4.10 (`results_alora.json`) [V].
- Sandbox limit: no torch/transformers/peft is installed locally, so no PEFT code was executed in this audit [V].

### B.3 Repository scripts: what blocks or needs changing [V]

| component | status for aLoRA | action (new files only; R0/R1 files stay frozen) |
|---|---|---|
| `original_training/scripts/train_lora.py` | builds `LoraConfig` without `alora_invocation_tokens` | do not edit; enable aLoRA from the wrapper by wrapping `peft.get_peft_model` to set `lora_config.alora_invocation_tokens` to the same `response_template_ids` the script computes (pattern already used by `run_train_lora.py`, which replaces `Trainer` before `runpy`) |
| `original_training/scripts/train_alora.py` (IBM) | exists, but its defaults are the **June aLoRA recipe** (r 32, alpha 64, q/k/v/o only, 2 epochs, batch 1x8, weight decay 0.01, seed 2, no best-checkpoint, gradient checkpointing forced off), which is not our control | use only as the reference for the June shape; not as the R2 trainer |
| `run_train_lora.py`, `zero_safe_core.py`, `r1_trainer.py` | `compute_loss` delegates to `Trainer.compute_loss(model, inputs)` -> `PeftModel.forward`, so aLoRA offsets are computed [V]; nothing calls the inner model directly | add a `--alora` option or a sibling wrapper `run_r2.py`; keep protocol `corrected` |
| `eval_r0_plan.py` l.432, `verify_eval_run.py`, `eval_r1_plan.py` | **reject** any adapter with `alora_invocation_tokens` not null (intentional) | write `eval_r2_plan.py` / `run_eval_r2.py` that *require* the tokens `[100264, 78191, 100265]`, `peft_type LORA`, r 16, alpha 32, the 7 target modules, and otherwise reuse the R0 evaluation logic unchanged |
| adapter size check (`lora_numel_from_config`) | valid unchanged: aLoRA adds no parameters, so 31,129,600 [I, from the variant `init` being a no-op] | reuse |
| lm-eval task YAMLs, `utils.py` scoring | independent of the adapter | unchanged |

## C. Activation tokens

### C.1 Tokenizer, template, formats [V unless marked]

- Special tokens (from the tokenizer saved in the R0 training output): `<|start_of_role|>` = 100264, `<|end_of_role|>` = 100265 (both `special: true` added tokens), `assistant` = 78191 (ordinary vocabulary entry), `<|end_of_text|>` = 100257 (eos, also used as pad, padding side right). `response_template_ids` = **[100264, 78191, 100265]** (recorded in `token_stats.json`, and the value the README says appears in the June aLoRA `adapter_config`). Because both ends are special tokens they cannot merge with neighbouring text during tokenisation.
- The chat template (6,099 characters, sha256 `fed2756d...4901d476`, stored verbatim in `results_{base,v2,alora}.json`, identical in all three) was rendered locally with Jinja2 on a real row (a re-implementation of the HF renderer; the actual token ids still need the BGU check):
  - **Training row** (`messages` = system, user, assistant): `<|start_of_role|>system<|end_of_role|>...<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>...<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>{JSON}<|end_of_text|>\n`. Loss starts right after the last `<|end_of_role|>`; the answer, `<|end_of_text|>` and the final newline are supervised.
  - **Evaluation prompt** (lm-eval `--apply_chat_template`, `add_generation_prompt=True`): `utils.doc_to_text_*` returns `system + "\n\n" + user` as **one user message**, so the string is `<|start_of_role|>user<|end_of_role|>system+user<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>`, ending exactly with the invocation sequence. No default system prompt is injected (the template rendered none for a user-only conversation).
- Therefore the training prompt prefix (system role + user role) and the evaluation prompt (user role only, system text folded in) **differ in role structure**. This is inherited from June (the June base, LoRA and aLoRA evaluations share identical task and prompt hashes, `task_hashes` equal in the three result files), it is present in R0 and R1 already, and it is **not introduced by aLoRA** [V]. The README statement that training and evaluation prompts "match exactly" is therefore not literally true at the role level [V]. For aLoRA it is a flagged risk (R5) because the prompt is then read only by the base model in both phases.

### C.2 Candidate invocation sequences

| candidate | decision |
|---|---|
| **start_of_role + assistant + end_of_role = [100264, 78191, 100265]** | **chosen**: already the assistant-turn header in every training row and at the end of every evaluation generation prompt; identical to the June aLoRA invocation; unambiguous (the last occurrence is the assistant header); no prompt or tokenizer change |
| end_of_role alone (1 token, id 100265) | rejected: also closes the system and user headers; works only because PEFT picks the last occurrence, with less margin |
| a new marker inside the user message (e.g. before "Schema:") | rejected: would change training and the 450 evaluation prompts, add tokens or text that are not shown to be necessary, and break comparability |
| a new special token | rejected: would require embedding changes (`modules_to_save`) and a different tokenizer |

No new activation token is needed [I, conditional on C1].

### C.3 Presence, boundaries, truncation, supervised-token relation

- **All training rows**: the 3,000 and the 7,000 rendered rows each have exactly the roles (system, user, assistant), the last message is a non-empty assistant message; so the invocation sequence is present in the untruncated text of every row [V]. 4 of 7,000 prompts contain the literal characters `<|` but only as the JSON text `"|<|>"`, not as a special token [V].
- **All evaluation prompts**: by template construction every one ends with the invocation sequence; none of the 450 prompt texts contains `<|` [V]. Token-level confirmation (exactly one occurrence located at the last 3 positions) is [U] until C1.
- **Truncation (max length 2048, cut from the end)**: the invocation is found iff the response template survives truncation, which is exactly the condition under which the original masking function produces supervised labels. From `controlled_experiment/results/token_analysis/token_stats.json` (arms of 2,684 / 6,267 rows, close to but not identical with R0 / R1) the template is cut in 30.9% (arm A) and 24.0% (arm B, the R1 proxy) of rows; in those rows aLoRA is inactive for the whole row and the loss is zero, exactly as for LoRA. In the remaining ~76% (complete or partial answers) the adapter is active on the invocation tokens and every supervised token. So the aLoRA gradient signal set equals the LoRA one [I]. R1's own row-level numbers exist on BGU only [U].
- **Placement relative to supervised tokens**: the adapter turns on at the first invocation token (3 tokens before the first supervised token); the loss positions are the first answer token onward, so every supervised position is computed with the adapter active [V by the PEFT mask rule]. The prediction of the very first answer token is made from the last invocation position, which is already adapted.
- **Eval truncation**: lm-eval `max_length` 131072 in the June result files, so the 450 prompts (at most ~32k characters) are not truncated and the invocation is never cut [V].

### C.4 Can R2 use the original 450 prompts unchanged?

Yes [I]: no train or evaluation prompt change is required for activation. The prompts stay byte-identical to R0/R1 (same `task_hashes`). The only format caveat is the pre-existing system-role vs folded-user mismatch (R5); changing it would break comparability with R0, R1 and June and would be a separate, later factor.

## D. R2 experimental design

### D.1 Definition

R2 = aLoRA trained on the **exact R1 data file** (6,250 train / 695 validation rows, same sha256 as R1's `data_sha256`) with the R1 recipe unchanged except for `alora_invocation_tokens = [100264, 78191, 100265]`.

| factor | R1 | R2 | status |
|---|---|---|---|
| base model, revision, tokenizer, chat template | as A.1 | same | identical |
| data file, split, validation set, row order, max length 2048, masking function | R1 | same | identical |
| epochs, batch 2x8, steps (1,173), lr 2e-4, cosine, warmup 5%, weight decay 0, seed 42, optimizer kernel, bf16, protocol `corrected` | R1 | same | identical |
| rank 16, alpha 32, dropout 0.05, 7 target modules, all 40 layers, trainable params 31,129,600 | R1 | same | identical |
| best checkpoint by eval loss | yes | yes | identical |
| **adapter active on** | all tokens | invocation tokens + answer only | **the manipulated factor** |
| LoRA init randomness | unseeded | unseeded | not controlled (same as R0 vs R1); noise floor needed |
| dropout applied to | all tokens | adapted tokens only | consequence of the factor |
| numerical path | fused LoRA add | masked in-place add (`res_flat[mask] += ...`) | consequence of the factor, documented |
| mergeable | yes | no | consequence; evaluation unmerged for both (lm-eval does not merge) |
| training throughput and memory | baseline | different (boolean-mask indexing) | measure, not controlled |

Optional later arm (not R2): the June-shaped aLoRA (r 32, q/k/v/o only, 2 epochs, batch 1x8, weight decay 0.01, seed 2) on R1 data, to separate "aLoRA" from "June's other differences". Not part of this audit's GO.

### D.2 Checks that aLoRA really activated

Training side:
1. `adapter_config.json` of the saved R2 adapter: `alora_invocation_tokens == [100264, 78191, 100265]`, `peft_type LORA`, r 16, alpha 32, all 7 modules; parameter count 31,129,600 (CPU/log check, as in R0).
2. Read-only activation probe in the wrapper (registers a forward pre-hook on one LoRA layer, e.g. `layers.0.self_attn.q_proj`, and on one MLP layer): for every microbatch, `alora_offsets` is not None for every row that has supervised labels, and `offset == padded_length - first_template_start` for that row; counts per epoch are written to a report. A row with labels but offset None, or offsets on a label-free row beyond truncation, fails the run.
3. Prefix-invariance test (smoke, after a few steps so `lora_B` is non-zero, and on the final adapter): logits and hidden states at positions before the invocation start equal the base model's (`with model.disable_adapter()`), and differ at and after it.
4. Equality of the supervised-token count with LoRA's for the same rows (expected identical).

Inference side (the lm-eval path must be proven, not assumed):
5. `run_eval_r2.py`: a guard around the unchanged R0 evaluation `main`, adding only a read-only probe (pre-hook on one LoRA layer) that records, per `generate` call, `alora_offsets` (all rows non-None, offsets equal to the distance from the end of the padded prompt to the invocation start) and the number of generate calls; written to `activation_report.json`. The probe does not alter outputs.
6. Post-hoc canary on 8 evaluation prompts outside lm-eval: generate with the R2 adapter via `PeftModel.generate` (a) normally, (b) with the adapter disabled (must differ), and (c) manually in two stages (base-model prefill of the prompt up to the invocation, then adapter continuation) - (a) and (c) must agree token for token under greedy decoding.
7. Static check: of the 450 prompts, token ids at the end equal the invocation, and the last occurrence is the only occurrence in the prompt (C1).

### D.3 Pipeline (separate output directories, nothing shared with R0/R1)

| step | where | content | output |
|---|---|---|---|
| P0 | BGU CPU, read-only | tokenizer/template check (section 9) | `r2_inputs/token_check.json` |
| P1 | local | write `r2_plan.py`, `run_r2.py`, `r2_preflight.py`, `eval_r2_plan.py`, `run_eval_r2.py`, `compare_r2.py`, sbatch files, tests (not part of this task) | repository, uncommitted |
| P2 | BGU CPU | R2 preflight: same checks as R1 (data sha = R1's, split arithmetic, 1,173 steps) plus P0 results | `r2_runs/<job>/` |
| P3 | BGU GPU, bounded | smoke: same 144+16-row / 27-step smoke as R1 with `--alora`; activation probe, prefix-invariance, trainable count, checkpoint save/reload with tokens preserved | `r2_smoke/` |
| P4 | BGU GPU | full training, gated on P3 | `r2_runs/<job>/train_output/` |
| P5 | BGU CPU | identity record for the final adapter (sha256, tokens), R2 guard | `eval_runs_r2/identity-*.json` |
| P6 | BGU GPU | evaluation of the 450 rows / 21 tasks via the unchanged R0 protocol + activation probe | `eval_runs_r2/` |
| P7 | local | comparison, paired analysis, latency report | `results/r2_vs_r1_vs_r0_vs_june/` |

## E. Evaluation plan

- Same 450 original test rows, 21 `benchson_<family>_<tier>` tasks, pinned base revision, greedy decoding, batch size 8, as R0/R1.
- Report: hard-9 unweighted mean (June headline), all-21 row-weighted EM, Create/Fix/Modify (and the 21 tasks), `json_validity`, `schema_compliance`, `semantic_fidelity`, `change_fidelity` for Fix/Modify.
- Paired comparisons on the 450 rows with the machinery already built (`analyze_r1_errors.py`, `compare_r1.py`): R2 vs R1 (primary), R2 vs R0; exact sign test, paired bootstrap, 2x2 tables per family/tier, independent error flags (invalid JSON / schema-invalid / schema-valid but wrong / omissions / type or value mismatches). **R0 and R1 showed that single-run differences of 3-12 rows had p > 0.05**; any R2-vs-R1 gap of that size is not interpretable without the noise floor in D.4.
- IBM June: aggregates only (`results_v2.json` LoRA, `results_alora.json` aLoRA, `results_base.json`; no per-row predictions exist), so June comparisons are unpaired and reported as aggregates; R2 should be compared to **June aLoRA (hard-9 0.639)** as well as June LoRA (0.684), noting June used a different aLoRA recipe (r 32, q/k/v/o, 2 epochs, 3K data).
- Latency and memory: a separate harness, not lm-eval wall time (June total evaluation times were base 1,621 s, LoRA 2,901 s, aLoRA 3,042 s on an undocumented environment, so aLoRA was not faster in that single-turn setting). Same node, back-to-back, greedy, fixed prompt subset (e.g. 40 prompts spanning the length range), batch 1 and 8: prefill time, decode time per generated token, tokens per second, peak CUDA memory; arms: base, R1 LoRA unmerged, R1 LoRA merged (the realistic deployment), R2 aLoRA unmerged.
- **KV-cache claim**: Exact Match cannot show a cache advantage, and plain Benchson evaluation is single-turn, where nothing is reused: each prompt is prefilled once, so aLoRA has no cache benefit there. The benefit exists only in a scenario where a base-model KV cache for a shared prefix already exists (for example a pipeline in which the base model processes a long schema/instruction prefix, then an aLoRA continues from the cached prefix, or Fix/Modify steps that share a Create prompt prefix). Such a scenario must be defined and measured separately (prefill tokens saved, time to first token, memory), with quality parity shown first. Until then the only valid claims are about accuracy.

### D.4 Noise floor (required for interpretation)

Each arm so far is one training run with unseeded LoRA init. Minimum: re-run R0 (cheap, 507 steps) with two further seeds and, if budget allows, one more R1 replicate, to know the spread of hard-9 EM and per-family EM. R2 has the same limitation and should be repeated at least once if its result is close to R1.

## F. Unresolved compatibility risks

| id | risk | severity | mitigation |
|---|---|---|---|
| R1 | silent non-activation (offsets None -> base model) in training or in the lm-eval path | high | activation probes (D.2 items 2, 5), prefix-invariance and canary tests; fail closed |
| R2 | the exact pinned stack (PEFT 0.19.1 + transformers 5.9.0 + torch 2.9.1) has not executed aLoRA training for this model | medium | bounded GPU smoke before any full run |
| R3 | existing R0/R1 guards reject aLoRA configs | certain, easy | new R2 guards (B.3) |
| R4 | token-level coverage of the invocation in the exact R1 rows and 450 prompts is not verified locally | medium | P0 CPU check (section 9) |
| R5 | pre-existing train/eval role-structure mismatch (system role in training, folded into the user turn in evaluation); with aLoRA the prompt is read only by the base model in both phases, so the effect may differ from LoRA | medium (scientific, not technical) | keep the 450 prompts unchanged; treat as an inherited factor; a later aligned-format experiment can isolate it |
| R6 | aLoRA typically needs higher rank than LoRA (PEFT docs, r = 32 suggested); R2 keeps r = 16 for control | scientific | report as limitation; optional later arm |
| R7 | adapter dropout/numerics differ by design (masked in-place add) | low | documented factor |
| R8 | masked indexing may change training time and memory | low | record time and peak memory in the smoke |
| R9 | `load_best_model_at_end` reloads checkpoint tensors; the tokens live in the config, not the weights | low | verify in the smoke that the reloaded adapter keeps the tokens |
| R10 | run-to-run noise comparable to expected effects | high for interpretation | D.4 |
| R11 | beam search and gradient checkpointing are unsupported | none now | not used in R0/R1/R2 |
| R12 | the Granite `config.json` and module names were derived, not read | low | P0 reads the snapshot's `config.json` and safetensors headers |

## 9. Minimal read-only BGU check (CPU, no GPU, no weights loaded)

Run on a CPU node with the pinned environment (transformers 5.9.0, tokenizers), writing one new JSON file; it reads the pinned snapshot's tokenizer files, `config.json`, the safetensors index headers, the R1 data file and the 450 test rows:
1. Render the 450 evaluation prompts exactly as lm-eval does (`tokenizer.apply_chat_template([{"role":"user","content":utils.doc_to_text_<family>(doc)}], tokenize=False, add_generation_prompt=True)`, then tokenize as lm-eval does); assert the last 3 ids are [100264, 78191, 100265], and that this is the only occurrence.
2. For each of the 6,250 + 695 R1 rows, tokenize with `tokenize_and_mask` at 2048; record whether the invocation is found and its start, and assert (found) == (any label != -100) and (offset - 3 == number of tokens before the first supervised label) for all rows; report the counts (this gives R1's exact adapter-active coverage, now only available as a proxy).
3. Dump from the snapshot: `config.json` (confirms 40 layers, 2560, 8 KV heads, 8192, tied embeddings, no bias) and the list of Linear module names/shapes from the safetensors headers.
4. Check `tokenizer.encode("<|start_of_role|>assistant<|end_of_role|>", add_special_tokens=False)` equals the invocation ids.

## 10. GO / NO-GO assessment

**CONDITIONAL-GO.** Reasons for GO: the mechanism is supported by the pinned PEFT for all adapted module types; the invocation sequence is native, present at the end of every evaluation prompt and in every training row, needs no new tokens and no change to the 450 prompts; the training wrapper already delegates loss computation through `PeftModel.forward`; adapter size and the evaluation scoring are unchanged. Conditions before any full-scale spend: **C1** pass the P0 CPU check; **C2** pass the bounded GPU smoke including the activation probe and prefix-invariance test (stop at any failure); **C3** implement R2-specific guards instead of relaxing the R0/R1 guards; **C4** agree the noise-floor plan (D.4) and the rule that R2-vs-R1 differences of a few rows are not conclusive; **C5** treat the train/eval role-format mismatch (R5) and the single-turn nature of Benchson (no cache reuse) as stated limitations. If C1 or C2 fails (invocation not found in a material share of rows, or offsets None during evaluation), the verdict becomes NO-GO until fixed.

## 11. Sources and files read

Repository: `original_training/{README.md,scripts/train_lora.py,scripts/train_alora.py,reference/results_{base,v2,alora}.json}`, `r0_results/r0-24563938-r0/{train_output/adapter_config.json,train_output/tokenizer.json,r0_manifest.json,run_metadata.json,r0-train-24563938.out}`, `controlled_experiment/results/token_analysis/token_stats.json`, `controlled_experiment/scripts/{run_train_lora.py,zero_safe_core.py,r1_plan.py,eval_r0_plan.py,eval_r1_plan.py,r1_trainer.py}`, `controlled_experiment/tests/test_eval_r0_plan.py`, `lm_eval_tasks/{utils.py,benchson_create.yaml}`, `outputs/controlled_inputs_20261120/token_analysis_inputs/prepare_*.jsonl`. External (read-only): PEFT tag v0.19.1 (`variants.py`, `layer.py`, `model.py`, `peft_model.py`, `config.py`, developer guide), lm-evaluation-harness tag v0.4.10 (`models/huggingface.py`), transformers tag v5.9.0 (`modeling_layers.py`), a third-party model card for Granite 4.1 3B (architecture corroboration).

## 12. Verification record after the audit (BGU jobs, 2026-12-03)

Evidence labels as above; **[R]** = reproduced on BGU and recorded in a job artifact that stays on the cluster (not in this repository).

| job | what | result |
|---|---|---|
| 25099573 | read-only CPU check (real tokenizer, PEFT 0.19.1 offsets) | PASS **[R]**: activation sequence `[100264, 78191, 100265]`; 450/450 evaluation prompts have exactly one activation sequence at the end; all 6,945 R1 rows checked; R1 masking verified (4,750 / 6,250 training rows keep supervised tokens after truncation, 1,500 none, as in R1) |
| 25099974 | first bounded GPU smoke (54 + 6 rows, 12 optimizer steps) | FAILED_VERIFICATION (exit 4) **[R]**: T01-T12, D01-D03, G01-G04, S01 and the lm-eval activation probe passed; only S02 failed (reloaded vs in-memory logits, max abs diff 1.25) |
| 25100181 | read-only diagnostic of the 25099974 adapter | **[R]** saved adapter equals both the best and the last checkpoint; two independent reloads give identical logits |
| 25100223 | second bounded GPU smoke with the S02 decomposition | FAILED_VERIFICATION (exit 4) **[R]**: S02a PASS (all 560 adapter tensors identical in memory and on disk, dtype and values), S02b PASS (reloaded tensors identical to the file), S02c FAIL and S02 FAIL with the same 0.890625 (noise floor 0.0). Adapter weights FP32; both models `training=False`; offsets and tokens identical |
| 25100424 | read-only autocast replica and per-layer comparison on the saved adapter | **[R]** one fresh model run both ways on the same row reproduces the recorded numbers exactly: autocast-vs-plain 0.890625 (= recorded S02 gap), adapter-vs-base 38.4375 under autocast (= recorded in-memory value) and 38.75 plain (= recorded reloaded value); repeats 0.0; base-only autocast-vs-plain 0.0; first differing layer 0, exactly zero difference before the invocation in all 40 layers, post-invocation difference growing from 0.0625 (layer 0) to 1.25 (layer 39) |

**Established [V]+[R].** The S02 failure is not a serialization fault. Weights are bit-identical across memory, disk and reload; two reloads agree exactly. The gap is a difference of numerical execution regime: Accelerate's `prepare_model()` (v1.16.0, read in source) stores a bf16-autocast wrapper (plus `convert_outputs_to_fp32`) in the instance attribute `model.forward` of the Trainer's model when `bf16=True`, so the post-training instance computes the FP32 LoRA branch under autocast, while a freshly loaded model, and the real evaluation (lm-eval HFLM, `mixed_precision_dtype=None`; the evaluation `model_args` guard permits only `pretrained`, `peft`, `revision`), compute it in plain FP32. The base model is unaffected (autocast-vs-plain 0.0 with the adapter disabled) and the prefix before the invocation is unaffected (zero difference at every layer), so aLoRA's prefix invariance holds in both regimes.

**Not directly observed [U].** That the trained instance of the smoke carried the wrapper at runtime was inferred from the source and reproduced numerically, but the instance state itself was not recorded in 25100223. The next smoke records it (S02g). The in-memory model of the earlier runs no longer exists, so measurements that need it are unavailable for those runs; the diagnostic report lists them as unavailable, separately from the reproduced cause (the generic `UNEXPLAINED` label of the first diagnosis, printed next to the exact reproduction, only meant "serialization facts not measured in that report").

**Verification fix (implemented; confirmed on GPU by smoke 25100700, section 12.1).** S02 and S02c now compare the trained and the fresh instance under identical conditions: the plain class forward (`type(model).forward(model, ...)`) on both, no autocast context, the trained instance's wrapper bypassed and never removed or replaced (checked: S02h, mandatory). The tolerance is unchanged (noise floor + 1e-3). S02, S02a, S02b, S02c and S02h are mandatory; S02d (wrapped vs fresh-under-autocast), S02e (the cross-regime gap, recorded, not a gate), S02f (frozen base parameters and buffers) and S02g (wrapper state) are informational diagnostics. Training, data, activation tokens, target modules and the evaluation protocol are unchanged.

**Consequence for interpretation [I].** Training (R0, R1, R2) runs the LoRA branch under bf16 autocast; evaluation runs it in FP32. This train/evaluation numerical difference is pre-existing in R0 and R1, is not specific to aLoRA, and is small relative to logit scale (up to 1.25 on logits of magnitude about 38 in the probe row) but non-zero; it should be listed as a limitation when comparing R2 with R1.

**Still pending (as written when section 12 was first recorded; superseded by 12.1 and 12.4, smoke 25100700 passed).** R2 is **not** fully verified. A new GPU smoke must pass every mandatory gate (T01-T12, D01-D03, G01-G02, S01, S02, S02a-S02c, S02h and the lm-eval activation probe) before any full R2 training is scheduled. No full aLoRA training has been run, and none is implied by this record.

### 12.1 Smoke job 25100700 and the full-training pipeline (2026-12-03)

**Smoke 25100700 [R]** (user-reported from status.json and checks.json): COMPLETED, exit 0, no warnings, 29/29 checks pass, S02 and S02c 0.0 in the matched plain regime, 560 adapter tensors exact across memory, disk and reload, 362 frozen base tensors and 2 buffers identical, cross-regime (autocast vs plain) discrepancy 0.875 recorded as informational. The verifier fix of section 12 is therefore confirmed on GPU.

**Precision [V].** Base-model parameters are BF16; adapter (LoRA) weights are FP32. Under training, Accelerate's autocast changes the numerical execution of the adapter branch; plain inference (lm-eval, no autocast) does not. Plain inference therefore does not mean the entire model runs in FP32. The train/evaluation regime difference is pre-existing in R0 and R1 and is not specific to aLoRA.

**Resolved later the same day:** the lm-eval activation probe of run r2smoke-25100700-r0 had not been inspected when the pipeline was written; the full CPU gate 25101388 (user-reported PASS) re-checked it, see 12.4.

**Full pipeline (prepared, not run).** `r2_full.py gate` (also called by `run_r2.py` before anything is created) requires: the full R1 manifest (6,250 / 695 / 1,173 steps), never the 54/6 subset; the CPU check summary PASS made from that manifest; the smoke run COMPLETED with exit 0, no warnings, all recorded checks present once and passing (at least 29), made from this manifest and with the same hashed scripts; and `lmeval_probe/lmeval_probe.json` of that same run with verdict PASS, its raw summary re-checked by `r2_smoke.probe_problems`, and bound to the smoke adapter through the sha256 of its `adapter_config.json` and its model_args. The run reuses the R1 protocol unchanged (original `train_lora.py`, corrected ZeroSafeTrainer protocol, R0 optimizer, epoch snapshots) and adds a light per-forward audit (all 280 modules, offsets equal to the independently computed ones, supervised tokens inside the active window) with counters only. After training the smoke's matched-regime verification (reload into a fresh base model, plain vs plain, S02/S02a-h, D, G) runs unchanged on three frozen R1 training rows, plus `checksums.json`. Output goes only to `~/ibm-benchson/r2_runs/r2-<job>-r<n>/`.

**Status.** Full R2 training has not been run and nothing is evaluated. Resource figures for it are estimates [I], not measurements.

### 12.2 Evaluation pipeline (prepared while training job 25101417 is queued)

R0's evaluation guard `adapter_problems` rejects aLoRA adapters by design and R0's runner starts lm-eval in a subprocess, so R2 adds, without editing R0/R1 files: an aLoRA-aware guard (tokens must equal [100264, 78191, 100265]; installed in memory only, R0's own file is unchanged), an identity record bound to the clean COMPLETED full training run (checks, checksums, best checkpoint), and an observer entry point equivalent to `python -m lm_eval` that counts the offsets passed to PEFT's aLoRA variant. Activation was verified in the smoke probe at batch size 1 on two documents; the full evaluation uses batch size 8 over 450 documents, which has not been exercised yet, so the observer makes it an essential post-run check (offsets [3] on all 450 x 280 prefill pairs and every decode step, never None; exit 4 otherwise). Not yet verified [U]: the observer and runner on a real lm-eval run, the exact prefill-count invariant, and task-hash equality for R2. The batch-size-8 gap is addressed by the probe of 12.3 (not yet run).


### 12.3 Batch-8 activation probe and strict T07/T08 gate (prepared, not run)

- `scripts/r2_eval_batch_probe.py` (GPU, evaluation venv) runs the production lm-eval command unchanged except for a 2-documents-per-task restriction (42 documents: five batches of 8 and one of 2) three times: adapter through the observer, adapter as plain `python -m lm_eval`, base model through the observer (8 documents). The observer now records per pass the batch rows B, the padded length T and the offsets PEFT passed. Verified from the raw record (`eval_r2_plan.batch_probe_problems`): one offset 3 per row in every prefill pass and decode step; prefill covers each document exactly once in each of the 280 modules (docs x 280, which is where the 450 x 280 invariant, including any request de-duplication, is tested); several padded lengths, real padding and a partial batch occurred; every prompt ends with the invocation sequence; observed and plain runs have identical request arguments and responses; the base control shows zero aLoRA calls and a FAILING verdict; 11 injected faults in a copy of the real record are each detected.
- `run_eval_r2.py --preflight-only` now runs the probe (`<run dir>/batch_probe/batch_probe.json`); a full run requires `--batch-probe-json` (PASS, same adapter sha256, same instrumentation code hashes). The 450 x 280 invariant for the real run is unchanged and still audited after it.
- `scripts/r2_gate_strict.py` (+ `slurm/r2_gate_strict_cpu.sbatch`) = `r2_full.gate` plus T01-T12 each present exactly once and passing, with T07 (training forward passes, at least 81) and T08 (evaluation forward passes, at least 1) required by identifier, essential flag and stated pass count. Additive: no file used by training job 25101417 was changed.
- Limitation: none of the GPU code has run; results exist only after a BGU run.

### 12.4 State at the end of 2026-12-03

- CPU gate 25101388: PASS **[R]** (user-reported), including re-verification of the lm-eval activation probe of smoke run 25100700.
- Full R2 training job 25101417 (R1 data, 1,173 steps) was submitted; last reported state PENDING at 18:05. **Completion is not verified; no R2 evaluation or result exists.**
- Implemented and tested locally, transferred to BGU as reported by the user and not verified from here: the evaluation pipeline, the batch-8 activation probe (12.3) and the strict T07/T08 gate. None of the GPU code has run.
- Remaining runtime verification and the exact next commands: [BENCHSON_RESEARCH_STATUS_2026-12-03.md](BENCHSON_RESEARCH_STATUS_2026-12-03.md) sections 7 and 9.

### 12.5 Job 25101417: R2T05 failure, exact reconciliation and retrospective verification (2026-12-04)

**Observed [R, user-reported from BGU artifacts].** Training ran all 1,173 steps and saved the adapter (best checkpoint `checkpoint-1173`; validation losses 0.006215244468516768, 0.0061735691128094825, 0.00612383015441955). `status.json` says FAILED_VERIFICATION (exit 4) because exactly one essential check failed: R2T05, with detail "5010 row(s) had no activation offset". The per-pass criteria of the same audit passed: 0 violating passes.

**Root cause [V, code and exact arithmetic].** `audit_problems` in `r2_full.py` carried an unconditional clause "any row without an activation offset fails". That contradicts the per-forward rule that was verified in the same run (`forward_record_problems`): a row whose invocation sequence was cut away by the 2048-token truncation has no supervised token, so aLoRA is correctly inactive for it. The specification, not the training, was wrong. The smoke run did not expose it because its T07/T08 used only the per-forward rule.

**Exact reconciliation [R inputs, V arithmetic].** Per epoch, train 6250 rows (4750 supervised, 1500 unsupervised = 1497 invocation cut away + 3 invocation kept with no target token) and validation 695 rows (522 supervised, 173 unsupervised, all with the invocation cut away). Times 3 epochs: rows 20,835; supervised 15,816; unsupervised 5,019; inactive 5,010; active but unsupervised 9; train forwards 9,375 (3 x 3,125 at micro batch 2); eval forwards 261 (3 x 87 at batch 8). Every counter equals the audit's. Supervised tokens per epoch 568,037 and 56,928 on validation matched an independent prediction. Zero-supervision rows give no loss and no gradient (ZeroSafeTrainer, as in R1).

**What was done instead of editing the run.** The historical artifacts are untouched. [scripts/r2_retro_verify.py](scripts/r2_retro_verify.py) (CPU; [sbatch](slurm/r2_retro_verify_cpu.sbatch)) writes one new record, `r2_retro_verification.json`, in a new directory outside the run. It verifies: (1) R2T05 is the only failed check, essential, and its detail is exactly the missing-offset message with the audit's own count; (2) all counters above against an independent row-level classification of all 6,945 frozen inputs (pinned tokenizer, own truncation and invocation detection, supervision compared position by position with the original masking function; four classes; zero rows with supervision but no invocation); (3) dataset, manifest, tokenizer files, model revision, pinned training-code hashes, adapter config, best-checkpoint provenance and every entry of `checksums.json`; (4) the record binds sha256 of the run artifacts and adapter and of the verifier code. `recheck` re-derives all of it, and `eval_r2_plan.train_run_problems` re-derives everything that needs no tokenizer on every use. The evaluation gate accepts a non-COMPLETED run only with this record and only for this pattern; any other failed check, status, warning, modified artifact or invalid record stays fatal.

**Code difference, historical vs future runs.** [historical/job25101417/r2_full.py](historical/job25101417/r2_full.py) is a byte-identical archive (sha256 5a669bc8...). The current `r2_full.py` differs only in `ForwardAudit` and `audit_problems` (tested by AST comparison): a new counter `supervised_without_activation_offset`; a row WITH supervised tokens and no offset is a problem; rows without an offset must not exceed rows without supervision. The per-forward activation verification is unchanged. `r2_trainer.py` and `run_r2.py` are untouched.

**Limitations.** Aggregate runtime evidence only: the original auditor kept counters, no row identifiers, so individual historical forward passes are not reconstructed. The binding is a hash binding, not a signature. The run's own status stays FAILED_VERIFICATION. The BGU CPU verification job has not been run yet [U]; R2 is not evaluated.

### 12.6 Outcome (2026-12-07)

The pipeline described in 12.1 to 12.5 ran to completion: retrospective verification 25128435 (PASS; recheck 25128497 PASS), CPU prep 25128534 and GPU preflight 25128555 (PASS), full evaluation 25174979 (COMPLETED, exit 0) [R, job states]. After the R2T00 required-check fix (job 25127985) and the SubprocessShim fix (job 25129450) the historical failed runs remain preserved. Result: R2 hard-9 unweighted exact match 64.15 vs R1 67.93 (-3.77 pp, 95% [-7.99, +0.30]) and all-21 row-weighted 73.56 vs 77.56 (-4.00 pp, [-7.11, -1.11], sign test p = 0.0198) [V, recomputed from predictions]. Full analysis: [R2_RESEARCH_REPORT.md](R2_RESEARCH_REPORT.md) and `results/r2_error_analysis/REPORT.md`. Comparison tables: [results/r2_vs_r1_vs_r0_vs_june/comparison.md](results/r2_vs_r1_vs_r0_vs_june/comparison.md).

Correction to the "optional later arm" paragraph of D.1: the June-shaped aLoRA (r 32, alpha 64, q/k/v/o only) has 20,971,520 trainable parameters (derived, `results/r2_config_comparison/`), 67.4% of the 31,129,600 of the LoRA arms; it changes rank, modules and parameter count together with the activation and therefore answers a combined-configuration question, not an isolated one. The June `train_alora.py` documents itself as a reproduction with plain PEFT of an original run that used an internal trainer.

Open items (not started): JSONSchemaBench external generalisation; the combined IBM-shaped aLoRA on the frozen enlarged data; isolated module selection, rank and layer selection; alternative invocation positions; controlled dataset-complexity increases; multiple seeds and compute-controlled comparisons.
