"""Build the Hugging Face release folder for the frozen Extended Test V2 dataset (evaluation only).

Reads only: the approved dataset archive (verified against its .sha256 file), the frozen group files. Writes only a NEW, empty release folder.
Nothing is uploaded and no network is used. Raw model predictions, generation ledgers/call logs (run1/) and private notes are never read or copied.

  python build_extv2_publication.py --archive <tar.gz> --archive-sha256-file <.sha256> --groups-dir <groups_frozen_472c60324c2b> --out-dir release/extended-test-v2
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile

REVISION = "472c60324c2b"
ARCHIVE_SHA256 = "c865bcf97c4af0b9d8355b80778bc04c60ece149ed0788356767f4ac7395db07"
REPO_ID = "benchson-research/benchson-data-experiments"
BRANCH = "extended-test-v2"
BASE_COMMIT = "1e8aad270c7f0e1f82d139bbe1e32a345188b697"          # verified baseline `main` commit (same parent as the scale-only-7k branch)
MAIN_AFTER_EVALUATION = "113fcf79d5e00f3129b63bd245dc040b26611e86"   # [R] later head of main (adds evaluation/); the new branch is created from BASE_COMMIT, not from it
MAIN_REVIEWED_HEAD = "7c74b2203a69fdf77614cc66fcbf12751de6b350"      # [V by read-only inspection 2026-12-20] 113fcf79 -> 7c74b220 modifies only evaluation/README.md and evaluation/manifest.json
# The ONLY main heads the gate accepts: the baseline, the evaluation/ upload, and that one reviewed later head. A new head is never accepted automatically.
ACCEPTED_MAIN_HEADS = (BASE_COMMIT, MAIN_AFTER_EVALUATION, MAIN_REVIEWED_HEAD)
# Files of the baseline commit that the branch inherits and must NOT keep: the original 3,000-example training files and the 450-row historical test files.
INHERITED_DELETE = tuple(f"{t}/{s}.jsonl" for t in ("create", "fix", "modify") for s in ("train", "test"))
# Files of the baseline commit that the branch keeps: README.md is replaced by this release; the rest is attribution/provenance of the original copy.
INHERITED_KEEP = ("ORIGINAL_DATASET_CARD.md", "NOTICE.md", "PROVENANCE.json")
FAMILIES = ("create", "fix", "modify")
DATASET_FILES = ("SHA256SUMS.txt", "create/test.jsonl", "example_index.jsonl", "excluded_original_examples.json", "features_raw.jsonl", "fix/test.jsonl",
                 "manifest.json", "modify/test.jsonl", "provenance.jsonl", "rejection_stats.json")
GROUP_FILES = ("SHA256SUMS.txt", "features.jsonl", "groups.jsonl", "groups_manifest.json", "summary.json")
ROOT = "extended_test_v2"
FORBIDDEN_NAMES = ("ledger", "accepted.jsonl", "checkpoint", "run_state", "run_summary", "predictions", "samples_", "results.json", ".safetensors", ".env")
PRIVATE_MARKERS = ("/Users/", "/home/", "/sessions/", "elhayanb", "PycharmProjects", "ibm-benchson", "hf_", "Bearer ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_sums(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            h, name = line.split(None, 1)
            out[name.strip().lstrip("*")] = h
    return out


def extract_dataset(archive, sha_file, tmp):
    want = open(sha_file).read().split()[0]
    got = sha256_file(archive)
    if not (want == got == ARCHIVE_SHA256):
        raise SystemExit(f"archive sha256 mismatch: file says {want}, computed {got}, approved {ARCHIVE_SHA256}")
    with tarfile.open(archive) as t:
        members = [m for m in t.getmembers() if m.name.startswith("dataset/") and m.isfile()]
        for m in members:
            if ".." in m.name or m.name.startswith("/"):
                raise SystemExit(f"unsafe member {m.name}")
        t.extractall(tmp, members=members)                     # only dataset/; run1/ (ledger, call logs) is not extracted
    d = os.path.join(tmp, "dataset")
    sums = read_sums(os.path.join(d, "SHA256SUMS.txt"))
    names = sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs)
    if names != sorted(DATASET_FILES):
        raise SystemExit(f"unexpected dataset files: {names}")
    for n, h in sums.items():
        if sha256_file(os.path.join(d, n)) != h:
            raise SystemExit(f"{n}: sha256 differs from dataset/SHA256SUMS.txt")
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    for n, h in manifest["file_sha256"].items():
        if sha256_file(os.path.join(d, n)) != h:
            raise SystemExit(f"{n}: sha256 differs from manifest.json")
    if manifest["dataset_revision"] != REVISION:
        raise SystemExit("dataset revision differs")
    return d, manifest


def check_groups(gdir, dataset_dir):
    sums = read_sums(os.path.join(gdir, "SHA256SUMS.txt"))
    for n, h in sums.items():
        if sha256_file(os.path.join(gdir, n)) != h:
            raise SystemExit(f"groups/{n}: sha256 differs from the frozen SHA256SUMS.txt")
    gm = json.load(open(os.path.join(gdir, "groups_manifest.json")))
    if gm["dataset_revision"] != REVISION or gm["n"] != 2100:
        raise SystemExit("groups manifest does not match the dataset revision")
    ids = {r["example_id"] for r in jl(os.path.join(dataset_dir, "example_index.jsonl"))}
    groups = jl(os.path.join(gdir, "groups.jsonl"))
    feats = jl(os.path.join(gdir, "features.jsonl"))
    if {r["example_id"] for r in groups} != ids or {r["example_id"] for r in feats} != ids or len(groups) != 2100 or len(feats) != 2100:
        raise SystemExit("group or feature example ids differ from example_index.jsonl")
    return groups, gm


def id_map(dataset_dir):
    """example_id for every row of every family file: (family, tier, name) is unique within a family (checked), as in extv2_eval.example_map."""
    idx = {}
    for r in jl(os.path.join(dataset_dir, "example_index.jsonl")):
        k = (r["family"], r["tier"], r["name"])
        if k in idx:
            raise SystemExit(f"ambiguous {k}")
        idx[k] = r
    out, used = [], set()
    for fam in FAMILIES:
        pos = collections.Counter()
        for line_no, d in enumerate(jl(os.path.join(dataset_dir, fam, "test.jsonl"))):
            tier = d.get("subset") or d.get("source")
            r = idx.get((fam, tier, d["name"]))
            if r is None:
                raise SystemExit(f"{fam} line {line_no}: not in example_index.jsonl")
            out.append({"example_id": r["example_id"], "family": fam, "family_line": line_no, "tier": tier, "name": d["name"], "origin": r["origin"],
                        "lm_eval_task": f"benchson_{fam}_{tier}", "doc_id": pos[tier]})
            pos[tier] += 1
            used.add(r["example_id"])
    if len(out) != 2100 or len(used) != 2100:
        raise SystemExit("id map does not cover 2,100 unique ids")
    return out


def stats(dataset_dir, groups, manifest):
    idx = {r["example_id"]: r for r in jl(os.path.join(dataset_dir, "example_index.jsonl"))}
    s = {"n": len(idx), "family": collections.Counter(r["family"] for r in idx.values()), "origin": collections.Counter(r["origin"] for r in idx.values()),
         "tier": collections.Counter(r["tier"] for r in idx.values()), "len_abs3": collections.Counter(g["len_abs3"] for g in groups),
         "struct3": collections.Counter(g["struct3"] for g in groups), "hard9": sum(1 for g in groups if g["hard9"]),
         "structure_only_flagged": sum(1 for r in idx.values() if r.get("structure_only_match_with_train_val")),
         "long_schemas": sum(1 for r in idx.values() if r.get("stratum") == "long"), "distinct_schemas": len({r["schema_hash"] for r in idx.values()}),
         "family_origin": collections.Counter(f"{r['family']}|{r['origin']}" for r in idx.values())}
    for k in ("n_original", "n_new", "n_structure_only_flagged"):
        if manifest.get(k) is not None:
            s["manifest_" + k] = manifest[k]
    return s


def card(st, rec):
    fo = st["family_origin"]
    tiers = ["Github_easy", "Github_medium", "Github_hard", "Glaiveai2K", "Kubernetes", "Snowplow", "schemas"]
    cfg = "".join(f"- config_name: {f}\n  data_files:\n  - split: test\n    path: {ROOT}/{f}/test.jsonl\n" for f in FAMILIES)
    cfg += f"- config_name: id_map\n  data_files:\n  - split: test\n    path: {ROOT}/id_map.jsonl\n- config_name: groups\n  data_files:\n  - split: test\n    path: {ROOT}/groups/groups.jsonl\n"
    cfg += f"- config_name: features\n  data_files:\n  - split: test\n    path: {ROOT}/groups/features.jsonl\n- config_name: example_index\n  data_files:\n  - split: test\n    path: {ROOT}/example_index.jsonl\n"
    cfg += f"- config_name: provenance\n  data_files:\n  - split: test\n    path: {ROOT}/provenance.jsonl\n"
    return f"""---
pretty_name: Benchson Extended Test V2 (evaluation only)
license: mit
task_categories:
- text-generation
tags:
- json
- json-schema
- structured-output
- evaluation
- benchmark
configs:
{cfg}---

# Benchson Extended Test V2 (branch `{BRANCH}`) - EVALUATION ONLY

**This is a test set. Do not train, fine-tune, tune prompts or select checkpoints on it.** It is a private research dataset of
`{REPO_ID}`; access is limited to authorized `benchson-research` members. The data is on branch `{BRANCH}` under `{ROOT}/`; the
baseline files and the historical test set elsewhere in this repository (`main`, `scale-only-7k`) are unchanged and are not part of this dataset.

Dataset revision **`{REVISION}`** (frozen 2026-12-17). 2,100 examples, 3 families x 700: `create`, `fix`, `modify`.

| | create | fix | modify | total |
|---|---|---|---|---|
| retained original examples (clean originals of the Benchson test split) | {fo['create|original']} | {fo['fix|original']} | {fo['modify|original']} | {st['origin']['original']} |
| newly generated examples | {fo['create|new']} | {fo['fix|new']} | {fo['modify|new']} | {st['origin']['new']} |
| total | 700 | 700 | 700 | {st['n']} |

Tiers per family (same in every family): {", ".join(f"{t} {st['tier'][t] // 3}" for t in tiers)}. Hard-9 tasks (Github_medium, Github_hard, schemas x 3 families): {st['hard9']} examples.
{st['distinct_schemas']} distinct schemas across the 2,100 examples; the three families share schemas, so for statistics resample whole schemas (`schema_hash` in `example_index`), not rows.
Long schemas (compact canonical form above 10,240 bytes): {st['long_schemas']} examples (70 per family).

## Layout

| path | content |
|---|---|
| `{ROOT}/{{create,fix,modify}}/test.jsonl` | the frozen examples, byte-identical to the approved archive; rows have no `example_id` field |
| `{ROOT}/id_map.jsonl` | derived join table: `example_id`, `family`, `family_line` (0-based row of the family file), `tier`, `name`, `origin`, `lm_eval_task`, `doc_id` |
| `{ROOT}/example_index.jsonl` | frozen index: `example_id`, family, tier, origin, `original_line`, `schema_hash`, `stratum`, `structure_only_match_with_train_val`, ... |
| `{ROOT}/groups/groups.jsonl` | frozen group labels per `example_id`: `len_abs3` (short/medium/long), `struct3` (low/medium/high), `len_quartile`, `len_abs`, `hard9`, `tier`, `origin` |
| `{ROOT}/groups/features.jsonl`, `groups_manifest.json`, `summary.json` | numeric features behind the groups (token counts, schema structure), group definitions and counts |
| `{ROOT}/provenance.jsonl` | per newly generated example: generator and validator model, gates, seed, attempt, hashes, JSONSchemaBench revision, builder sidecar |
| `{ROOT}/manifest.json`, `rejection_stats.json`, `excluded_original_examples.json`, `features_raw.jsonl` | generation manifest, rejection statistics, the 14 excluded originals, raw structural features |
| `{ROOT}/SHA256SUMS.txt`, `{ROOT}/groups/SHA256SUMS.txt`, `{ROOT}/PUBLISH_SHA256SUMS.txt` | checksums (frozen dataset, frozen groups, every published file) |
| `{ROOT}/PROVENANCE.json`, `{ROOT}/NOTICE.md` | publication record and attribution |

Join: `example_id = id_map[family][i]` for row `i` of the family file; groups join on `example_id`. Group definitions (frozen before any model was evaluated; no model outcome was used):
length = prompt tokens of the Granite chat-template prompt: short <= 1,024 ({st['len_abs3']['short']}), medium 1,025-2,048 ({st['len_abs3']['medium']}), long > 2,048 ({st['len_abs3']['long']});
structural complexity = tertiles of the mean of five equal-weight z-scores of the schema (log nodes, depth, log constraints, log composition keywords, log refs): low/medium/high {st['struct3']['low']}/{st['struct3']['medium']}/{st['struct3']['high']}.
Structural complexity describes the schema, not empirically established model difficulty.

## Loading

```python
from datasets import load_dataset
repo, rev = "{REPO_ID}", "{BRANCH}"          # private: requires `huggingface-cli login` or HF_TOKEN of an authorized member
create = load_dataset(repo, "create", split="test", revision=rev)
ids = load_dataset(repo, "id_map", split="test", revision=rev).filter(lambda r: r["family"] == "create").sort("family_line")["example_id"]
groups = {{g["example_id"]: g for g in load_dataset(repo, "groups", split="test", revision=rev)}}
row, gid = create[0], ids[0]; print(groups[gid]["len_abs3"], groups[gid]["struct3"])
```
Pin a commit hash instead of the branch name for reproducible work (the hash of the publication commit is recorded in `{ROOT}/PROVENANCE.json` after upload verification).
Configs `create`, `fix` and `modify` have different columns, so each is its own config; fields are strings (`subset` is null for the 80 `schemas` rows per family). The dataset viewer was not tested for this private repository; if it does not render, the loading procedure above is the supported route. The configs also work offline with `load_dataset("json", data_files=...)`.

## Provenance

- Retained originals ({st['origin']['original']}): the clean rows of the original Benchson test split (`aviv1ron1/Benchson` @ `7962b0947f7d96eb3a0e6b9b928d939c7f3061a6`), byte-identical; 14 of the 450 original test rows were excluded (see below).
- New examples ({st['origin']['new']}): 1,584 schemas from `epfl-dlab/JSONSchemaBench` @ `5bd0f4640badc6f3f02df796421d21cb0ca0b141` (1,373 from its train split and 211 from its val split; `source_kind` = `jsb` in `provenance.jsonl`) and 80 rows with `source_kind` = `local` (no JSONSchemaBench split; the `schemas` tier).
  The official JSONSchemaBench test split is not used by the new examples in this folder's provenance records. Each new example follows the original Benchson tasks (create, fix, modify) with the same prompt fields as the retained originals.
- Generation: `openai/gpt-oss-120b` @ `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` (builder, temperature 0.7, top_p 0.95). Validation (round-trip and grounding gates): `Qwen/Qwen3.5-35B-A3B-FP8` @ `9d1823d2dee688a6b25e77009dc727688c44936e`, thinking off.
  **Documented deviation:** the original Benchson pipeline validated with `Qwen/Qwen3.5-397B-A17B-FP8`; the 35B validator is not equivalent and its acceptance behaviour may differ. Both models are served with vLLM on a university cluster (no commercial API).
- Gates recorded per example in `provenance.jsonl` (`gates`): deterministic gates, grounding threshold 0.9, round-trip threshold 0.9, at most 3 build attempts, 2 naturalization attempts, at least 2 populated fields. Rejection statistics: `rejection_stats.json`. Some checks (for example whether a generated description conveys every value faithfully) are only literal-overlap checks and were not verified by a human (`requires_manual_review` in the builder sidecar).

## Filtering and contamination checks

- Canonical schema overlap (sha256 of the canonical schema) with the R0 and R1 training and validation data excluded 14 original test rows (`excluded_original_examples.json`). 436 originals remain.
- Structure-only overlap (same structure after ignoring annotation keywords) with R0/R1 train/validation: {st['structure_only_flagged']} retained original rows (Glaiveai2K 9, Kubernetes 5) remain and are flagged `structure_only_match_with_train_val` in `example_index.jsonl`; they are short, structurally simple and none is in a Hard-9 task. Structure-only overlap is **not zero**.
- New examples: 0 of the 1,664 are flagged for structure-only overlap in `example_index.jsonl`. No overlap with the reserved external evaluation pool was reported by the final validation (22 checks passed; reported by the generation job, not re-run for this release).

## Inherited files (branch created from the baseline commit)

The branch is created from the verified baseline copy of the original Benchson dataset (commit `{BASE_COMMIT}` of this repository). The upload commit **deletes on this branch only** the six inherited data files `create|fix|modify/train.jsonl` and `create|fix|modify/test.jsonl` (the original 3,000-example training data and the 450-row historical test split), so that the branch holds no training data and no second test set; they remain unchanged on `main`.
The branch keeps `ORIGINAL_DATASET_CARD.md`, `NOTICE.md` and `PROVENANCE.json` at its root (attribution and the record of the baseline copy; they describe the original dataset, not this one) and replaces the root `README.md` by this card. The folder `evaluation/` of later `main` commits is not inherited. The data of this release is only under `{ROOT}/`.
**The current tree of this branch contains evaluation files only, but the branch inherits the repository history.** The commits before the upload commit (the baseline commit `{BASE_COMMIT}` and its ancestors) still contain the original training and historical test files, and they stay reachable through the Git history of this branch and through `main` to everyone with access to the private repository. Deleting them from the tree does not remove them from history. Use only the files under `{ROOT}/` as evaluation data, and never train on anything in this repository that overlaps with this test set.

## Limitations and licensing

- Licensing, by component (nothing here is legal advice; the licenses of the sources have not been audited):
  - The original Benchson dataset (`aviv1ron1/Benchson`) declares MIT on its card. That declaration covers the original dataset as published by its authors; it is the basis for the 436 retained original rows.
  - The MIT license of that card does **not** automatically apply to every artifact from which the data derives. The schemas come from independently sourced collections (GitHub, Kubernetes, SchemaStore, Snowplow and Glaive-derived material, accessed through JSONSchemaBench and JSONSchemaStore). JSONSchemaBench and JSONSchemaStore are declared MIT on the original card, but the licenses of the individual schemas inside them are not stated separately and were not checked; they may differ from MIT, and the same unresolved caveat applies to the original Benchson.
  - The 1,664 new examples are model-generated rewrites and variations built on such schemas; the schema content in them remains subject to its own upstream terms, and the generated text was not checked for license status.
  - `openai/gpt-oss-120b` and `Qwen/Qwen3.5-35B-A3B-FP8` declare Apache 2.0 on their model cards (read from stored copies of the public pages); the cards state no attribution requirement for generated output.
  - Our own additions (the id map, groups, features, derived provenance and this card) are offered under the same MIT terms as the original card, without any claim about upstream material.
  - Use of the dataset beyond private internal evaluation requires a license review of the upstream schema sources first.
- The validator is smaller than the original one (see above). Generated examples were accepted by automatic gates only; there is no human validation of the new rows.
- Examples were produced by language models; do not infer real-world schema prevalence from the tier counts, which are a designed allocation.
- Do not redistribute: the repository is private and the dataset is not published.

Evaluation results on this dataset (Base, R0, R1) are in the GitHub repository `BenchsonTheJsonBenchmark/benchson`, directory `controlled_experiment/results/extended_test_v2/`.
"""


def notice():
    return f"""# Notice and attribution (branch `{BRANCH}`, folder `{ROOT}/`)

Evaluation-only dataset (revision `{REVISION}`), derived from the original Benchson benchmark and JSONSchemaBench. See `README.md` of this branch and the
original dataset card of `aviv1ron1/Benchson`.

- Original dataset: `aviv1ron1/Benchson` @ `7962b0947f7d96eb3a0e6b9b928d939c7f3061a6`, MIT per its card. The 436 retained original examples are unchanged.
- Schemas of the new examples: `epfl-dlab/JSONSchemaBench` @ `5bd0f4640badc6f3f02df796421d21cb0ca0b141` (MIT per its card; arXiv:2501.10868), JSONSchemaStore (MIT per the original card) and the Benchson corpus.
  Licenses of the underlying schema sources were not audited independently and may differ from MIT; the MIT declaration of the original dataset card does not automatically cover every source artifact.
- Generation: `openai/gpt-oss-120b` (Apache 2.0 per its model card). Validation: `Qwen/Qwen3.5-35B-A3B-FP8` (Apache 2.0 per its model card). Model-card licenses were read from stored copies of the public pages.
- This folder contains no model predictions, generation call logs, model weights, credentials or private notes. Nothing in the original dataset repository is modified.
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--archive-sha256-file", required=True)
    ap.add_argument("--groups-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out_dir)
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} exists and is not empty; refusing to overwrite")
    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir, manifest = extract_dataset(a.archive, a.archive_sha256_file, tmp)
        groups, gm = check_groups(a.groups_dir, dataset_dir)
        idm = id_map(dataset_dir)
        st = stats(dataset_dir, groups, manifest)
        if (st["n"], dict(st["family"]), st["origin"]["original"], st["origin"]["new"]) != (2100, {"create": 700, "fix": 700, "modify": 700}, 436, 1664):
            raise SystemExit("dataset statistics differ from the approved numbers")
        os.makedirs(os.path.join(out, ROOT, "groups"), exist_ok=True)
        files = {}
        for n in DATASET_FILES:
            dst = os.path.join(out, ROOT, n)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(dataset_dir, n), dst)
        for n in GROUP_FILES:
            shutil.copyfile(os.path.join(a.groups_dir, n), os.path.join(out, ROOT, "groups", n))
    with open(os.path.join(out, ROOT, "id_map.jsonl"), "x", encoding="utf-8") as f:
        for r in idm:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with open(os.path.join(out, ROOT, "NOTICE.md"), "x", encoding="utf-8") as f:
        f.write(notice())
    with open(os.path.join(out, "README.md"), "x", encoding="utf-8") as f:
        f.write(card(st, None))
    prov_files = {}
    for r, _, fs in os.walk(out):
        for fn in fs:
            p = os.path.join(r, fn)
            rel = os.path.relpath(p, out)
            if rel != f"{ROOT}/PROVENANCE.json":
                prov_files[rel] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    sums = "".join(f"{v['sha256']}  {k[len(ROOT) + 1:]}\n" for k, v in sorted(prov_files.items()) if k.startswith(ROOT + "/") and k != f"{ROOT}/PUBLISH_SHA256SUMS.txt")
    with open(os.path.join(out, ROOT, "PUBLISH_SHA256SUMS.txt"), "x", encoding="utf-8") as f:
        f.write(sums)
    prov = {"format": "benchson-extv2-publication/1", "repo": REPO_ID, "branch": BRANCH, "base_branch": "main", "expected_base_commit": BASE_COMMIT, "dataset_revision": REVISION,
            "archive_sha256": ARCHIVE_SHA256, "n_examples": 2100, "counts": {"create": 700, "fix": 700, "modify": 700, "original": 436, "new": 1664},
            "frozen_group_sums_sha256": sha256_file(os.path.join(out, ROOT, "groups", "SHA256SUMS.txt")), "evaluation_only": True, "visibility_required": "private",
            "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inherited_files_deleted_on_branch": list(INHERITED_DELETE), "inherited_files_kept_on_branch": list(INHERITED_KEEP), "main_head_after_evaluation_upload_reported": MAIN_AFTER_EVALUATION,
            "publication_commit": None, "note": "publication_commit is recorded in the upload receipt after upload and remote verification; it cannot be known before the commit exists",
            "files": {}}
    for k, v in sorted(prov_files.items()):
        prov["files"][k] = v
    prov["files"][f"{ROOT}/PUBLISH_SHA256SUMS.txt"] = {"sha256": sha256_file(os.path.join(out, ROOT, "PUBLISH_SHA256SUMS.txt")), "bytes": os.path.getsize(os.path.join(out, ROOT, "PUBLISH_SHA256SUMS.txt"))}
    with open(os.path.join(out, ROOT, "PROVENANCE.json"), "x", encoding="utf-8") as f:
        json.dump(prov, f, indent=1, sort_keys=True)
    problems = check_release(out)
    if problems:
        raise SystemExit("release check failed: " + "; ".join(problems))
    rep = credential_report(out)
    with open(out.rstrip("/") + ".credential_scan.json", "x", encoding="utf-8") as f:       # outside the release folder: never uploaded
        json.dump(rep, f, indent=1)
    print(f"release folder {out}: {len(prov['files']) + 1} files, structural checks passed; credential scan: {rep['counts']}; "
          f"{len(rep['blocking'])} finding(s) need a human decision before any upload")


def credential_report(out):
    """Credential-like strings per the repository scanner (src/hf_baseline.py). Never contains matched text. Entries classified needs_manual_review BLOCK the upload until a human decides."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
    import hf_baseline
    f = hf_baseline.credential_findings(out)
    by = collections.Counter(x["classification"] for x in f)
    return {"counts": dict(by), "blocking": [x for x in f if x["classification"] not in ("placeholder", "reviewed_exception")], "n_findings": len(f)}


def check_release(out):
    problems = []
    prov = json.load(open(os.path.join(out, ROOT, "PROVENANCE.json")))
    names = sorted(os.path.relpath(os.path.join(r, f), out) for r, _, fs in os.walk(out) for f in fs)
    want = sorted(set(prov["files"]) | {f"{ROOT}/PROVENANCE.json"})
    if names != want:
        problems.append(f"file set differs from PROVENANCE.json: {sorted(set(names) ^ set(want))}")
    for n, v in prov["files"].items():
        p = os.path.join(out, n)
        if not os.path.isfile(p) or sha256_file(p) != v["sha256"]:
            problems.append(f"{n}: missing or sha256 differs")
    frozen = set(DATASET_FILES) | {"groups/" + g for g in GROUP_FILES}
    for n in names:
        if any(x in n for x in FORBIDDEN_NAMES):
            problems.append(f"{n}: forbidden artifact name")
        rel = n[len(ROOT) + 1:] if n.startswith(ROOT + "/") else n
        if rel in frozen or not n.endswith((".json", ".md", ".txt", ".jsonl")):
            continue          # frozen benchmark content legitimately holds synthetic paths/tokens; it is covered by the credential scanner below
        text = open(os.path.join(out, n), encoding="utf-8", errors="replace").read()
        for m in PRIVATE_MARKERS:
            if m in text:
                problems.append(f"{n}: contains {m!r}")
    for fam in FAMILIES:
        if sum(1 for _ in open(os.path.join(out, ROOT, fam, "test.jsonl"), encoding="utf-8")) != 700:
            problems.append(f"{fam}: not 700 rows")
    return problems


if __name__ == "__main__":
    main()
