# JSONSchemaBench overlap audit: Benchson 3K / 7K training data

Date: 2026-11-18. Branch `improve-data-generation`. Investigation only: no training, no inference, no Slurm, no dataset change, no filtering, no upload,
no commit, no push, no package install, no change of evaluation code. The official JSONSchemaBench (JSB) data was retrieved read-only for this analysis
(approved by the user on 2026-11-18); the retrieval route and its deviations from the approval are stated in section 2.

Finding classes: EXACT-EXAMPLE, EXACT-CONTENT, SOURCE-ID, STRUCTURAL (approximate), SHARED-SOURCE (no demonstrated evaluation overlap), UNKNOWN. Status words:
VERIFIED (computed from the data named), INFERRED (follows from metadata or documents), NOT ESTABLISHED (data missing).


## 1. Executive summary

1. **JSB source and revision established.** Official dataset `epfl-dlab/JSONSchemaBench`, immutable revision `5bd0f4640badc6f3f02df796421d21cb0ca0b141`
   (2025-03-31). The six subsets Benchson imported were retrieved in full (8,317 rows, counts equal to the dataset card). VERIFIED.
2. **Benchson imported JSB from the `test` split.** All 1,030 JSB ids used by Benchson (878 in the 3K train, 152 in the Test split, disjoint) are found in the JSB
   `test` split of their subset and in no `train` or `val` split; the schema content matches for all 1,030 (0 mismatches). This settles the earlier UNVERIFIED
   split question. VERIFIED.
3. **Original 3K vs JSB `test`: 878 ids and 850 unique schema contents (2,289 of 3,000 rows)** are inside the JSB `test` split of the six subsets
   (35.3 percent of its 2,485 schemas by id). **7K vs JSB `test`: the same 878 ids and 850 contents (5,141 of 7,000 rows).** VERIFIED.
4. **The 4K added by the expansion add no new JSB schema.** Pooled over tasks: 0 new ids and 0 new contents beyond the 3K (the 4K JSB rows use 726 ids that are
   all in the 3K). The additional overlap is only at example level (2,852 more JSB-derived rows) and, per task, the Create set gains 76 ids (74 contents),
   Fix 6 (6), Modify 1 (1), because a schema of the 3K of another task is now used in this task. VERIFIED.
5. **Inside the JSB corpus the same content also sits in other splits, Kubernetes only.** 98 Benchson contents (256 3K rows, 587 7K rows) also occur in the JSB
   `train` split under other ids, and 20 in `val`. A JSB train or val evaluation is therefore not content-disjoint from Benchson either. VERIFIED.
6. **Benchson train vs Benchson Test (unchanged from the first pass):** no exact example, id or source id overlaps; 8 schema contents (all Kubernetes, different
   ids) occur in both 3K train and Test, 14 of 450 Test examples. The 4K new examples add no overlap with Test. VERIFIED.
7. **Was JSB `test` used for the original model evaluation? Still UNKNOWN.** `BENCHMARK.md` states JSB is "used here only as a schema source"; no JSB
   evaluation protocol exists in the repository and none is defined by the paper text read. Overlap above is a property of the data, not proof of leakage:
   it matters only if JSB `test` is used to evaluate these models.
8. **The previous 1,630 means Create 7K rows with source `jsonschemabench`** (736 contents, 760 ids). Not a leakage count.
9. **For a fair 3K vs 7K comparison use the frozen Benchson Test, stratified; do not use JSB `test` as an unseen-schema benchmark.** Details in sections 9-10.

## 2. JSONSchemaBench source and version

| Item | Finding | Source |
|---|---|---|
| Official source | `epfl-dlab/JSONSchemaBench` on Hugging Face, public, MIT, not gated | HF dataset API and card |
| Immutable revision | head sha `5bd0f4640badc6f3f02df796421d21cb0ca0b141`, lastModified 2025-03-31T12:59:07Z | HF dataset API |
| Configs | Github_trivial, Github_easy, Github_medium, Github_hard, Github_ultra, Glaiveai2K, JsonSchemaStore, Kubernetes, Snowplow, WashingtonPost, default | card |
| Splits | each config has `train`, `val`, `test` as `<config>/<split>-00000-of-00001.parquet`; fields `unique_id`, `json_schema` (string) | card, file listing |
| Retrieved and analysed | Github_easy, Github_medium, Github_hard, Glaiveai2K, Kubernetes, Snowplow, all three splits: 8,317 rows | see below |
| Sizes (train/val/test) | Github_easy 1,170/191/577; Github_medium 1,189/194/586; Github_hard 746/122/368; Glaiveai2K 1,026/168/513; Kubernetes 639/105/320; Snowplow 242/40/121 | counts retrieved equal the card |
| Nature | benchmark of real-world schemas for evaluating structured-output engines (arXiv 2501.10868); the text read defines no held-out model-evaluation protocol | paper, card |
| Official evaluation code | `epfl-dlab/jsonschemabench` on GitHub; not readable from here | |

How the data was obtained, and where it deviates from the approval. Neither shell of the session can reach huggingface.co (proxy 403; not circumvented).
The rows were read through the built-in browser pane from the Hugging Face `datasets-server` rows API, which serves the same dataset (repo head
`5bd0f46...`), not by downloading the parquet files. About 57 MB of JSON text was transferred (7.3 MB gzip) instead of the approximately 12 MB parquet
estimate. Because the browser download did not reach the local disk, the analysis used fingerprints: the Benchson ids and the first 12 hex digits of the
schema content hash (sha256 of canonical JSON) were embedded in the browser page, checked by checksum, and matched against the 8,317 rows; only the compact
match result came back (`outputs/jsb_input_20261118/jsb_5bd0f46_fingerprints.json`, sha256 `8124cf754cb831870acfbad9eae5206a8956bbbacd75b645c122f8053ec9c4d5`).
The full JSB schemas were not stored on the device. Number canonicalisation in the browser emulates Python's float repr; it is validated by the 1,030 id
matches whose contents agree with Benchson's. Not retrieved: JsonSchemaStore (295/49/148; the importer skips it), Github_trivial, Github_ultra,
WashingtonPost (not imported by Benchson).

How Benchson imported schemas: `src/import_jsonschemabench.py` uses `load_dataset("epfl-dlab/JSONSchemaBench", subset, split=...)`, default `split="test"`,
`seed` 0, 10 KB limit, random sampling, no revision pin. The config of the published build is not in the repository; the split is now established from
the data (section 7). Benchson's `schemas` source is a separate corpus (SchemaStore) and is not JSB. The local `data/jsb_schemas/test` (1,308 files) is the
pool of the first build (git `e7f8b22`) and covers the published data only partly (227 of 878 train ids are missing from it, but all are in the real JSB test).

## 3. Training dataset provenance

Computed by `src/audit_jsb_overlap.py` from `data_published/7962b0947f7d` (baseline, HF revision `7962b0947f7d96eb3a0e6b9b928d939c7f3061a6`) and
`release/scale-only-7k` (HF `scale-only-7k` commit `668a6773c6935e445cc04765b58e419ecdeebb0c`, rows labelled with `row_origin.tsv`). Hashes of every input
are in `provenance` output. "Source" is the stored `source` field of each row (metadata), unless stated.

| Task | Set | Examples | Unique ids | Unique contents | JSB rows (unique contents) | `schemas` rows (unique contents) | Unknown provenance |
|---|---|---|---|---|---|---|---|
| Create | 3K | 1,000 | 1,000 | 978 | 684 (662) | 316 (316) | 0 |
| Create | new 4K part | 1,334 | 766 | 766 | 946 (541) | 388 (225) | 0 |
| Create | 7K | 2,334 | 1,112 | 1,088 | 1,630 (736) | 704 (352) | 0 |
| Fix | 3K | 1,000 | 1,000 | 984 | 750 (734) | 250 (250) | 0 |
| Fix | new | 1,333 | 810 | 810 | 965 (594) | 368 (216) | 0 |
| Fix | 7K | 2,333 | 1,053 | 1,037 | 1,715 (740) | 618 (297) | 0 |
| Modify | 3K | 1,000 | 1,000 | 972 | 855 (827) | 145 (145) | 0 |
| Modify | new | 1,333 | 878 | 878 | 941 (623) | 392 (255) | 0 |
| Modify | 7K | 2,333 | 1,161 | 1,133 | 1,796 (828) | 537 (305) | 0 |
| All tasks pooled | 3K | 3,000 | 1,269 | 1,241 | 2,289 (850) | 711 (391) | 0 |
| All tasks pooled | new | 4,000 | 1,017 | 1,017 | 2,852 (726) | 1,148 (291) | 0 |
| All tasks pooled | 7K | 7,000 | 1,269 | 1,241 | 5,141 (850) | 1,859 (391) | 0 |
| All tasks pooled | Test | 450 | 196 | 196 | 394 (152) | 56 (44) | 0 |

Reuse (new examples vs the 3K train): pooled over tasks, 4,000 of 4,000 new examples have a schema content in the 3K train, and 0 contents are new. Within one
task some new schemas are new to that task only (Create 110, Fix 53, Modify 161 contents appear in the 3K train of another task but not of the same task).
Same-task counts of new examples with a content already in the same-task 3K train: Create 1,156 of 1,334, Fix 1,248 of 1,333, Modify 1,084 of 1,333.
Within the 3K train 26 contents occur under more than one id (28 extra ids): content duplicates under different ids already exist in the baseline.

What is proven and what is only metadata:

- The 1,630 = Create 7K rows with `source == jsonschemabench`. The 7K and 3K have the same set of JSB schemas, so "JSB-derived" share is unchanged by expansion
  (3K 2,289 of 3,000 = 76.3 percent of rows; 7K 5,141 of 7,000 = 73.4 percent).
- Traceability to local evidence: of 2,289 JSB-labelled 3K rows, 1,716 have a (subset, unique_id) found in the local pool with **identical content**
  (proof by content); 573 rows (227 of 878 JSB ids) are not in the local pool, so their JSB identity rests on the stored metadata only (INFERRED). 8 rows
  have a content found in the pool under a different id. For the `schemas` source all 711 (3K) and 1,859 (7K) rows have their content in the local
  `data/schemas/test` pool (VERIFIED by content).
- The upstream JSB identity of the JSB-labelled rows is verified in section 7 (all 878 train ids and 152 Test ids are in the JSB `test` split).

## 4. Definition of schema identity

| Criterion | Definition | Notes |
|---|---|---|
| Exact content | sha256 of `json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` (`published.schema_hash`) | key order irrelevant, values and annotations relevant |
| Id | `record_id` = `<source>__<subset>__<name>` | for JSB rows `name` is the JSB `unique_id`; different file names do not imply different content |
| Source identity | `(subset, unique_id)` of rows with `source == jsonschemabench` | equals the JSB identifier, according to the importer |
| Exact example | sha256 of the full decoded record (task input and answer) | |
| Structure (approximate) | `anchor.structure_hash`: canonical schema without descriptive annotations (titles, descriptions, examples, defaults, ids) | similar, **not** identical; never counted as exact overlap |

## 5. Original 3K train vs Test, and 7K train vs Test

Comparison population: train rows against the 450 Test rows (150 per task) of the same dataset; release Test equals baseline Test (VERIFIED). Counts are
unique schemas in train that occur in Test, with the number of train examples they carry in brackets.

| Pair | Exact example | Id | Source id | Exact content | Structure (approx.) |
|---|---|---|---|---|---|
| 3K vs Test, pooled | 0 | 0 | 0 | 8 (16 train rows) | 13 (66 rows) |
| 7K vs Test, pooled | 0 | 0 | 0 | 8 (16 train rows) | 13 (142 rows) |
| new 4K vs Test, pooled | 0 | 0 | 0 | 0 (0) | 5 (76 rows) |
| 3K vs Test, same task | Create 0, Fix 0, Modify 0 | 0 | 0 | Create 2, Fix 4, Modify 8 | Create 7, Fix 8, Modify 13 |

Reverse direction: Test examples whose schema content is in the 3K (and also 7K) train: 14 of 450 (Create 2, Fix 4, Modify 8 of 150 each); by approximate
structure: 28 of 450.

Interpretation:

- The 8 shared contents are exact content matches under different ids and different JSB source ids; all 8 are `Kubernetes` schemas whose ids are adjacent
  (the two ids carry identical content; upstream Kubernetes `test` has 282 unique contents among 320 rows, VERIFIED in section 7, so this is a property of the source corpus and of random sampling, not an error of the Benchson builder).
  EXACT-CONTENT overlap, not SOURCE-ID overlap. It exists in the baseline and was reported before; it is unchanged by the expansion. For evaluating
  generalization it means that on 14 Test examples the model has seen the schema (with another instance), so those are "seen schema" cases.
- The structural matches are higher in 7K by example count (142 vs 66 train rows) only because the 4K new examples repeat schemas already in the 3K; the
  number of distinct matching structures is the same, 13. The share of train rows is similar (2.0 percent of 7K vs 2.2 percent of 3K). STRUCTURAL only.
- The example-weighted exact-content overlap falls from 0.53 percent of train rows (3K) to 0.23 percent (7K) because the new rows add none.

## 6. Distinguishing leakage risks

| Class | Demonstrated here? | What it means for evaluating generalization |
|---|---|---|
| Exact training-example overlap | None found (0 in 3K and 7K) | would be direct memorization; absent |
| Exact schema-content overlap, train vs Test | 8 contents, 14 Test examples, baseline only | "seen schema" evaluation on those; small and equal for both models |
| Source-schema identity overlap, train vs Test | 0 | none |
| Related schema (structure) | 13 structures, 28 Test examples, approximate | possible weak transfer; not leakage in the strict sense |
| Shared source dataset, no demonstrated evaluation overlap | Yes: Benchson train, Benchson Test and a hypothetical JSB evaluation all draw from JSB | not a leak by itself |
| Unknown or unverifiable | overlap with the upstream corpus; the split used; the original sampling config | section 7 |

## 7. Original 3K vs JSONSchemaBench, and expanded 7K vs JSONSchemaBench

Computed at JSB revision `5bd0f46...` by `src/audit_jsb_overlap.py --jsb-fingerprints` (rc 0, no warnings, all six subsets assigned to split `test`).
"Id" = the Benchson (subset, JSB `unique_id`) found in the JSB split; "content" = schema content equal to a JSB row, whatever its id. Examples are
rows; unique counts are schemas.

**Pooled over the three tasks, JSB `test` split (the split Benchson imported from):**

| Population | Rows | JSB-labelled rows (all in JSB test) | Unique JSB ids in test | Unique contents in test | Share of JSB test ids (of 2,485) |
|---|---|---|---|---|---|
| Original 3K train | 3,000 | 2,289 | 878 | 850 | 35.3 percent |
| New 4K part | 4,000 | 2,852 | 726 | 726 | 29.2 percent |
| 7K train | 7,000 | 5,141 | 878 | 850 | 35.3 percent |
| Benchson Test | 450 | 394 | 152 | 152 | 6.1 percent |
| 3K + Test (union of ids) | | | 1,030 | | 41.4 percent |

**Additional overlap introduced by the 4K (7K minus 3K):** unique ids 0, unique contents 0 pooled; JSB-labelled rows +2,852. Per task:

| Task | 3K ids / contents in JSB test | 7K ids / contents | Added ids / contents | JSB-labelled rows 3K -> 7K |
|---|---|---|---|---|
| Create | 684 / 662 | 760 / 736 | +76 / +74 | 684 -> 1,630 |
| Fix | 750 / 734 | 756 / 740 | +6 / +6 | 750 -> 1,715 |
| Modify | 855 / 827 | 856 / 828 | +1 / +1 | 855 -> 1,796 |

The added ids of one task are schemas that were already in the 3K of another task; across the three tasks the schema set is unchanged.

**By subset (7K = 3K, pooled; ids / unique contents in JSB test):** Github_easy 79 / 79; Github_medium 167 / 167; Github_hard 281 / 281; Glaiveai2K 85 / 85;
Kubernetes 220 / 192; Snowplow 46 / 46 (total 878 / 850). Kubernetes loses 28 because the JSB test split holds the same content under several ids.

**Same content in the JSB `train` and `val` splits (content overlap, not id overlap; Kubernetes only):**

| Population | Contents also in JSB train (rows) | Contents also in JSB val (rows) |
|---|---|---|
| 3K | 98 (256) | 20 (66) |
| New 4K | 93 (331) | 17 (64) |
| 7K | 98 (587) | 20 (130) |
| Benchson Test | 16 (36) | 1 (3) |

Inside JSB itself (Kubernetes): the test split has 282 unique contents among 320 rows, 145 train rows and 27 val rows carry a content that is also in test,
and 45 val rows carry a train content. Github_easy has 2 and Github_medium 1 duplicate content in test, Glaiveai2K 2 train rows with a test content. These
are properties of the upstream corpus, not of Benchson.

**Exact-example and id overlap** of any Benchson training example with JSB is not meaningful: JSB has schemas only, so Benchson task instances (descriptions,
broken JSON, instructions) never equal a JSB record. The overlap is at the schema level.

Per-task tables with by-subset and by-split detail are in `overlap_results.json` under `vs_jsb_fingerprints`.

Reading: if JSB `test` were the evaluation corpus, 35.3 percent of its schemas (41.4 percent with the Benchson Test ids) were seen in training or in the Benchson
Test by id, in both the 3K and the 7K model. If JSB `train` or `val` were used, the id overlap is 0 but 98 and 20 Benchson contents recur there (Kubernetes).
The 7K does not widen schema-level overlap; it repeats the same schemas about 2.3 times more often (5,141 vs 2,289 JSB-labelled rows).

## 8. Known, unknown and unverifiable

| Known (VERIFIED here) | Unknown or unverifiable (needs input) |
|---|---|
| JSB official revision `5bd0f46...`, subsets, split sizes | Whether the original researchers evaluated any model on JSB (repository: "only a schema source") |
| Benchson imported from JSB `test` (1,030 of 1,030 ids; 0 content mismatches) | The import config of the published build (seed, counts) beyond what the data shows |
| 3K and 7K: 878 ids and 850 contents inside JSB test; the 4K add none | Overlap of Benchson `schemas` with JSB JsonSchemaStore (not retrieved) |
| Kubernetes content also in JSB train (98) and val (20) | Official JSB held-out model protocol (not defined in sources read) |
| Counts of section 3; 0 unknown provenance rows | The full JSB schemas were not stored locally; matches rest on 12-hex hash prefixes plus id equality (collision risk negligible, 1,030 id matches all agree) |
| Benchson train vs Test: 8 contents, 14 Test examples | Rows came from the datasets-server, not the parquet files |

## 9. Implications for fair evaluation

1. **Improvement on known schemas.** 3K and 7K share the same 1,241 schema contents; the 7K has more instances of them. The Test comparison measures mostly
   "more task instances for the same schemas".
2. **Generalization to unseen schemas.** Only Test examples whose content is absent from train qualify: 436 of 450 (14 seen by content, 28 by approximate
   structure). Both models are equal on this axis; a 7K gain cannot be read as better schema generalization.
3. **JSB `test` as an evaluation set is not an unseen-schema benchmark for either model:** 41.4 percent of its ids were drawn into Benchson train or Test, and the
   draw is from the same split, so a JSB `test` score mixes seen and unseen schemas unless stratified by id. The 7K saw those schemas more often, which would favour
   the 7K on the seen part. That asymmetry is exactly the 4K's contribution at example level.
4. **JSB `train`/`val`** are id-disjoint from Benchson but not content-disjoint on Kubernetes (98 and 20 contents).
5. **A different source distribution** needs schemas Benchson did not draw from: JSB test ids not imported (1,455 of 2,485 in the six subsets), Github_trivial,
   Github_ultra, WashingtonPost, JsonSchemaStore. Not evaluated here.

Options (no split changed, no data filtered):

| Option | What it gives | Cost and risk |
|---|---|---|
| A. Frozen Benchson Test (450), overall and stratified: seen by content (14), structurally similar (28, approximate), unseen (rest) | Same corpus for both models, labels already computable | Small strata; says little about schema generalization |
| B. JSB `test` restricted to ids not in Benchson train or Test (1,455 ids in the six subsets), additionally excluding contents that match Benchson train (850) | External unseen-schema evaluation, same corpus for both models | Needs a separate evaluation implementation and a protocol the repository does not define; Kubernetes duplicates need content-level exclusion, not only ids |
| C. A plus B reported separately, every example labelled seen / unseen | Answers questions 1 and 2 | Highest effort |

Evaluating both models on the same frozen corpus keeps the comparison fair under any option; the overlap categories are then documented properties of that corpus.

## 10. Recommendations before fine-tuning

1. Primary comparison: option A on the frozen Benchson Test, report overall plus the seen / structural / unseen strata for 3K and 7K, and state that the 7K adds
   no new schema.
2. Do not report a JSB `test` number as unseen-schema performance. If JSB is used, use option B (ids and contents not in Benchson train or Test) and keep it
   separate from the Benchson Test results.
3. Keep the 8 baseline content overlaps (14 Test examples) documented in every result table.
4. Ask the mentors whether JSB was ever used for evaluation and for the import config of the published build; the answer changes how the 850 overlapping
   contents are read, not the counts.
5. Optional, if the JSB files are wanted locally: export `<subset>__<split>.jsonl` and re-run with `--jsb-dir` for a full-schema (not fingerprint) check.

## 11. Evidence and reproducibility

Script (read-only, new file): `src/audit_jsb_overlap.py`; tests: `tests/test_audit_jsb_overlap.py` (14 tests; with `tests/test_export_training_readiness.py`
36 tests OK; `git diff --check` clean). From the repository root:

```bash
PYTHONPATH=src python3 src/audit_jsb_overlap.py --out-dir outputs/jsb_overlap_audit_<date> \
  --jsb-fingerprints outputs/jsb_input_20261118/jsb_5bd0f46_fingerprints.json
# full-schema variant (files <subset>__<split>.jsonl, fields unique_id, json_schema):
PYTHONPATH=src python3 src/audit_jsb_overlap.py --out-dir outputs/jsb_overlap_audit_<date> --jsb-dir <dir>
```

Result run: `outputs/jsb_overlap_audit_20261118_with_jsb/` (ignored by git): `overlap_results.json` sha256
`ab3c5a5ba705bc6c88e6e645cd31fcb2ee27f315ccc3c8e767920e8cd378c2b8`; fingerprint file sha256 `8124cf754cb831870acfbad9eae5206a8956bbbacd75b645c122f8053ec9c4d5`.
Earlier runs without upstream data are kept (`..._20261118`, `..._20261118_final`).
Inputs: baseline revision `7962b0947f7d96eb3a0e6b9b928d939c7f3061a6`; Scale Only commit `668a6773c6935e445cc04765b58e419ecdeebb0c`; JSB revision
`5bd0f4640badc6f3f02df796421d21cb0ca0b141`. Documentation sources: JSB dataset card, API and file listing on Hugging Face, arXiv 2501.10868, and the repository
files `BENCHMARK.md`, `src/import_jsonschemabench.py`, `docs/original_generation_settings.md`, `docs/scale_only_experiment.md`.
The `Fingerprint` route is a deviation from a plain download and is flagged in section 2.
