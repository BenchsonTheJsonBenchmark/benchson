"""Benchson Extended Test Set V2 evaluation: dataset verification, task directory, example-ID mapping, per-example predictions, aggregates and paired comparison.

Stdlib only, pure functions, no model, no GPU, no network, no lm-eval import. The historical 450-row evaluation (eval_r0_plan / run_eval_r0 / R1 / R2 guards) is NOT changed in behaviour:
this module only reuses its protocol constants and `derive_task_dir` (which gained an optional `sha_table` argument whose default is the historical table).

Protocol (R0/R1/R2 unchanged EXCEPT the generation budget): `lm_eval --tasks benchson_tiers`, zero-shot, chat template, greedy, max_gen_toks 4096 (historical: 2048; approved deviation, only for V2), stop "\\n\\n\\n\\n", batch 8, bf16, lm-eval 0.4.10, base revision pinned.
What changes: the three dataset files (published 450-row test split -> frozen V2 `dataset/<family>/test.jsonl`, 700 rows each, sha256 pinned in THIS module, not only in the dataset's own manifest) and `max_gen_toks` 2048 -> 4096.
"""
import hashlib
import json
import math
import os
import random

import eval_r0_plan as E
import smoke_plan as P

DATASET_REVISION = "472c60324c2b"
FAMILIES = E.FAMILIES
TIERS = tuple(sorted(E.ALL_TIERS))
HARD_TIERS = E.HARD_TIERS
TIER_COUNTS = {"Github_easy": 40, "Github_medium": 210, "Github_hard": 200, "Glaiveai2K": 40, "Kubernetes": 60, "Snowplow": 70, "schemas": 80}   # per family
ROWS_PER_FAMILY = sum(TIER_COUNTS.values())            # 700
TOTAL_ROWS = ROWS_PER_FAMILY * len(FAMILIES)           # 2100
METRICS = E.METRICS
GEN_TOKS_HISTORICAL, GEN_TOKS_V2 = 2048, 4096                       # approved deviation (2026-12-19): the longest reference needs 2,271 tokens
V2_GEN_KWARGS = {**E.GEN_KWARGS, "max_gen_toks": GEN_TOKS_V2}
# sha256 of the frozen files, pinned here so that a modified dataset directory AND a modified manifest are both detected (values from the frozen manifest of revision 472c60324c2b)
FROZEN_SHA256 = {"manifest.json": "2d86c9f4d0301e1d5275c7002ca944f3dd895638a3c07bd521f918eb86db1b3c",
                 "create/test.jsonl": "2d5d200397e18978f542757b915e25b3b5dd471bb12ed1e32118a3bc0dd66dd1",
                 "fix/test.jsonl": "a781085864eda842ef88cd6c6e7f74ecf9b50febdb2b00ed6c61b895e1d86d6c",
                 "modify/test.jsonl": "24279bbcf1073ce33ab0c3b90f5ccca132afef131755d9df6ddb980792ca1250",
                 "example_index.jsonl": "5eb0de1fd5f38b1241381886456964c918ee050aa96191ed1535fc2bf73c8048"}
INDEX_KEYS = ("example_id", "family", "tier", "origin", "stratum", "name", "schema_hash")


def _jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def task_name(family, tier):
    return E.task_name(family, tier)


def expected_task_counts():
    return {task_name(f, t): n for f in FAMILIES for t, n in TIER_COUNTS.items()}


# ---------------------------------------------------------------- dataset verification
def dataset_problems(dataset_dir, revision=DATASET_REVISION):
    """Checks the frozen dataset directory against its own manifest (sha256 of every listed file), the revision and the quotas. Returns a list of problems (empty = verified)."""
    probs = []
    try:
        with open(os.path.join(dataset_dir, "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError) as e:
        return [f"manifest.json unreadable: {e!r}"]
    if man.get("dataset_revision") != revision:
        probs.append(f"dataset revision {man.get('dataset_revision')!r}, expected {revision!r}")
    for rel, sha in sorted(FROZEN_SHA256.items()):
        p = os.path.join(dataset_dir, rel)
        if not os.path.isfile(p):
            probs.append(f"missing file {rel}")
        elif P.sha256_file(p) != sha:
            probs.append(f"sha256 differs from the value pinned in extv2_eval.py: {rel}")
    for rel, sha in sorted((man.get("file_sha256") or {}).items()):
        p = os.path.join(dataset_dir, rel)
        if not os.path.isfile(p):
            probs.append(f"missing file {rel}")
        elif P.sha256_file(p) != sha:
            probs.append(f"sha256 mismatch: {rel}")
    for fam in FAMILIES:
        if f"{fam}/test.jsonl" not in (man.get("file_sha256") or {}):
            probs.append(f"{fam}/test.jsonl not pinned by the manifest")
    if not probs:
        idx = _jl(os.path.join(dataset_dir, "example_index.jsonl"))
        if len(idx) != TOTAL_ROWS or len({r["example_id"] for r in idx}) != TOTAL_ROWS:
            probs.append(f"example_index: {len(idx)} rows / {len({r['example_id'] for r in idx})} unique ids, expected {TOTAL_ROWS}")
        for fam in FAMILIES:
            rows = _jl(os.path.join(dataset_dir, fam, "test.jsonl"))
            got = {}
            for r in rows:
                t = r.get("subset") or r.get("source")
                got[t] = got.get(t, 0) + 1
            if got != TIER_COUNTS:
                probs.append(f"{fam}: tier counts {got}, expected {TIER_COUNTS}")
            miss = E.REQUIRED_KEYS[fam] - set(rows[0]) if rows else E.REQUIRED_KEYS[fam]
            if miss:
                probs.append(f"{fam}: missing keys {sorted(miss)}")
    return probs


def example_map(dataset_dir):
    """One record per (lm-eval task, doc_id). lm-eval's doc_id is the 0-based position of the row in its task after the tier filter, in file order; the index links it to the example id.
    Rows of a family file are matched to example_index.jsonl by (tier, name), which is unique within a family (checked)."""
    idx = {}
    for r in _jl(os.path.join(dataset_dir, "example_index.jsonl")):
        k = (r["family"], r["tier"], r["name"])
        if k in idx:
            raise P.SmokeError(f"ambiguous (family, tier, name) {k}")
        idx[k] = r
    out = []
    for fam in FAMILIES:
        pos = {}
        for line_no, d in enumerate(_jl(os.path.join(dataset_dir, fam, "test.jsonl"))):
            tier = d.get("subset") or d.get("source")
            r = idx.get((fam, tier, d["name"]))
            if r is None:
                raise P.SmokeError(f"{fam} row {line_no} ({tier}, {d['name']}) is not in example_index.jsonl")
            doc_id = pos.get(tier, 0)
            pos[tier] = doc_id + 1
            out.append({"task": task_name(fam, tier), "doc_id": doc_id, "family_line": line_no, "dataset_revision": DATASET_REVISION,
                        "doc_sha256": hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest(), **{k: r.get(k) for k in INDEX_KEYS}})
    if len(out) != TOTAL_ROWS:
        raise P.SmokeError(f"{len(out)} mapped rows, expected {TOTAL_ROWS}")
    return out


def test_files(dataset_dir):
    return {fam: os.path.join(os.path.abspath(dataset_dir), fam, "test.jsonl") for fam in FAMILIES}


def derive_task_dir(src_dir, dst_dir, dataset_dir, max_gen_toks=GEN_TOKS_V2, sha_override=None):
    """Same derivation as R0/R1/R2 (the three dataset blocks patched, everything else byte-identical) pointing at the V2 test files, plus the approved generation budget in the three family YAMLs.
    Integrity: the V2 test-file hashes come from FROZEN_SHA256 in this module (not from a file in the dataset directory). eval_r0_plan.derive_task_dir stays UNCHANGED; the module-level table it reads
    (E.TEST_FILE_SHA256) is replaced for the duration of that call only and restored in `finally`, also when the call raises (tests: restoration after an exception, and a historical call after a V2 call
    still rejects the V2 files). The process is single-threaded; nothing else reads the table concurrently."""
    saved = dict(E.TEST_FILE_SHA256)
    try:
        E.TEST_FILE_SHA256.update(sha_override or {fam: FROZEN_SHA256[f"{fam}/test.jsonl"] for fam in FAMILIES})   # sha_override: the longest-example probe subsets only
        table = E.derive_task_dir(src_dir, dst_dir, test_files(dataset_dir))
    finally:
        E.TEST_FILE_SHA256.clear()
        E.TEST_FILE_SHA256.update(saved)
    for fam in FAMILIES:
        rel = f"benchson_{fam}.yaml"
        path = os.path.join(dst_dir, rel)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if text.count(f"max_gen_toks: {GEN_TOKS_HISTORICAL}") != 1:
            raise P.SmokeError(f"{rel}: expected exactly one `max_gen_toks: {GEN_TOKS_HISTORICAL}` line")
        out = text.replace(f"max_gen_toks: {GEN_TOKS_HISTORICAL}", f"max_gen_toks: {max_gen_toks}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(out)
        table[rel] = {**table[rel], "derived_sha256": hashlib.sha256(out.encode()).hexdigest(), "gen_toks_patched": True}
    return table


def probe_dataset(dataset_dir, features_jsonl, out_dir, n_per_family=8):
    """Writes a small dataset directory (new files only) holding the n longest rows per family by frozen prompt_tokens, for the GPU memory probe. Returns (tier tasks present, sha table, row ids).
    The probe rows are copies of frozen rows; the frozen dataset is only read."""
    feats = {r["example_id"]: r for r in _jl(features_jsonl)}
    emap = example_map(dataset_dir)
    os.makedirs(out_dir)
    shas, tasks, ids = {}, set(), []
    for fam in FAMILIES:
        rows = _jl(os.path.join(dataset_dir, fam, "test.jsonl"))
        line_to_id = {m["family_line"]: m["example_id"] for m in emap if m["family"] == fam}
        order = sorted(range(len(rows)), key=lambda i: -feats[line_to_id[i]]["prompt_tokens"])[:n_per_family]
        os.makedirs(os.path.join(out_dir, fam))
        path = os.path.join(out_dir, fam, "test.jsonl")
        with open(path, "x", encoding="utf-8") as f:
            for i in sorted(order):
                f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
                tasks.add(task_name(fam, rows[i].get("subset") or rows[i].get("source")))
                ids.append(line_to_id[i])
        shas[fam] = P.sha256_file(path)
    return sorted(tasks), shas, ids


def task_dir_problems(src_dir, dst_dir, dataset_dir, table, max_gen_toks=GEN_TOKS_V2):
    """Strict check of a derived V2 task directory: every file equals its source byte for byte, except the three family YAMLs, which must equal source with exactly the dataset block replaced
    (pointing at the pinned V2 test file) and exactly the generation budget changed."""
    probs = []
    tf = test_files(dataset_dir)
    for rel, e in table.items():
        s_, d_ = os.path.join(src_dir, rel), os.path.join(dst_dir, rel)
        if not os.path.isfile(d_):
            probs.append(f"missing derived file {rel}")
            continue
        if P.sha256_file(d_) != e["derived_sha256"]:
            probs.append(f"derived file changed since it was written: {rel}")
            continue
        fam = rel[len("benchson_"):-len(".yaml")] if rel in {f"benchson_{f}.yaml" for f in FAMILIES} else None
        if fam:
            want = E.patch_base_yaml(E._read(s_), fam, tf[fam]).replace(f"max_gen_toks: {GEN_TOKS_HISTORICAL}", f"max_gen_toks: {max_gen_toks}")
            if E._read(d_) != want:
                probs.append(f"{rel}: differs from the source by more than the dataset block and max_gen_toks")
        elif e.get("added_from"):
            if P.sha256_file(d_) != P.sha256_file(os.path.join(src_dir, e["added_from"])):
                probs.append(f"{rel}: not a copy of {e['added_from']}")
        elif P.sha256_file(d_) != P.sha256_file(s_):
            probs.append(f"{rel}: differs from lm_eval_tasks")
    probs += E.function_reference_problems(dst_dir)
    return probs


def lm_eval_argv(margs, tasks_dir, output_dir, smoke_limit=None):
    return E.lm_eval_argv(margs, tasks_dir, output_dir, smoke_limit)               # unchanged protocol


# ---------------------------------------------------------------- per-example predictions
def _final_response(s):
    fr = s.get("filtered_resps") or s.get("resps")
    while isinstance(fr, list) and fr:
        fr = fr[0]
    return fr


def predictions_from_samples(samples, emap, dataset_dir, run_meta, groups=None):
    """samples: {task: [lm-eval sample dicts]}. Returns (rows, problems). Every row carries example id, family, tier, dataset revision, the five metrics, the prompt/target hashes and the run metadata;
    `groups` (example_id -> dict from groups.jsonl) is joined when given. problems must be empty for the run to count: same tasks, same doc ids 0..n-1, each sample's document equal to the frozen row."""
    probs, rows = [], []
    by_task = {}
    for m in emap:
        by_task.setdefault(m["task"], {})[m["doc_id"]] = m
    docs = {}
    for fam in FAMILIES:
        for line_no, d in enumerate(_jl(os.path.join(dataset_dir, fam, "test.jsonl"))):
            docs[(fam, line_no)] = d
    want = expected_task_counts()
    if sorted(samples) != sorted(want):
        probs.append(f"tasks in samples {len(samples)}, expected {len(want)}")
    for t, n in want.items():
        ss = samples.get(t, [])
        ids = sorted(s.get("doc_id") for s in ss)
        if ids != list(range(n)):
            probs.append(f"{t}: doc ids are not 0..{n - 1} ({len(ss)} samples)")
            continue
        for s in ss:
            m = by_task[t][s["doc_id"]]
            ref = docs[(m["family"], m["family_line"])]
            if json.dumps(s.get("doc"), sort_keys=True) != json.dumps(ref, sort_keys=True) and \
               hashlib.sha256(json.dumps(s.get("doc"), sort_keys=True).encode()).hexdigest() != m["doc_sha256"]:
                probs.append(f"{t} doc {s['doc_id']}: logged document differs from the frozen row {m['example_id']}")
            ga = ((s.get("arguments") or {}).get("gen_args_0") or {}).get("arg_1")
            if ga != {k: V2_GEN_KWARGS[k] for k in ("until", "max_gen_toks", "do_sample", "temperature")}:
                probs.append(f"{t} doc {s['doc_id']}: logged generation arguments {ga} differ from the V2 protocol {V2_GEN_KWARGS}")
            r = {"example_id": m["example_id"], "task": t, "doc_id": s["doc_id"], "family": m["family"], "tier": m["tier"], "origin": m["origin"], "name": m["name"],
                 "dataset_revision": DATASET_REVISION, "prediction": _final_response(s), "target": s.get("target"),
                 "doc_hash": s.get("doc_hash"), "prompt_hash": s.get("prompt_hash"), "target_hash": s.get("target_hash"),
                 **{k: s[k] for k in METRICS if k in s}, "run": run_meta}
            if groups and m["example_id"] in groups:
                r["groups"] = groups[m["example_id"]]
            rows.append(r)
    rows.sort(key=lambda r: r["example_id"])
    if len(rows) != TOTAL_ROWS:
        probs.append(f"{len(rows)} prediction rows, expected {TOTAL_ROWS}")
    if len({r["example_id"] for r in rows}) != len(rows):
        probs.append("duplicate example ids")
    return rows, probs


# ---------------------------------------------------------------- aggregates
def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def aggregates(rows, metric="exact_match", subset=None):
    """All headline aggregates for one run. Per-task value = mean over its rows; `hard9_unweighted_mean` (PRIMARY) = mean over the 9 Hard tasks of the per-task values
    (June's definition: mean over families of the mean over the 3 hard tiers = the same number because every task has the same weight); `all21_unweighted_mean`; row-weighted overall."""
    rr = [r for r in rows if subset is None or subset(r)]
    per = {}
    for r in rr:
        per.setdefault(r["task"], []).append(r[metric])
    pt = {t: {"n": len(v), "k": sum(v), "p": _mean(v)} for t, v in per.items()}
    hard = [task_name(f, t) for f in FAMILIES for t in HARD_TIERS]
    out = {"metric": metric, "n_rows": len(rr), "per_task": pt}
    if all(t in pt for t in hard):
        out["hard9_unweighted_mean"] = _mean([pt[t]["p"] for t in hard])
        out["hard9_rowweighted"] = sum(pt[t]["k"] for t in hard) / sum(pt[t]["n"] for t in hard)
    if len(pt) == 21:
        out["all21_unweighted_mean"] = _mean([v["p"] for v in pt.values()])
    out["rowweighted_overall"] = _mean([r[metric] for r in rr]) if rr else None
    out["by_family"] = {f: _mean([r[metric] for r in rr if r["family"] == f]) for f in FAMILIES if any(r["family"] == f for r in rr)}
    return out


def group_means(rows, key, metric="exact_match"):
    """Row-weighted mean of `metric` by a group in r['groups'][key] (length / difficulty). Never mixed with the 21-task weights: report n next to every value."""
    acc = {}
    for r in rows:
        g = (r.get("groups") or {}).get(key)
        if g is not None:
            acc.setdefault(g, []).append(r[metric])
    return {g: {"n": len(v), "k": sum(v), "p": _mean(v)} for g, v in sorted(acc.items())}


# ---------------------------------------------------------------- paired comparison with schema-clustered bootstrap
def hard9_statistic(rows_by_id, ids, metric="exact_match"):
    """Unweighted mean over the 9 Hard tasks of the per-task mean, restricted to the example ids `ids` (a resample, with repeats)."""
    per = {}
    for i in ids:
        r = rows_by_id[i]
        if r["tier"] in HARD_TIERS:
            per.setdefault(r["task"], []).append(r[metric])
    ts = [task_name(f, t) for f in FAMILIES for t in HARD_TIERS]
    if any(t not in per for t in ts):
        return float("nan")
    return _mean([_mean(per[t]) for t in ts])


def paired_cluster_bootstrap(rows_a, rows_b, schema_of, statistic=hard9_statistic, metric="exact_match", b=2000, seed=0, subset_ids=None):
    """Paired difference (A - B) on IDENTICAL examples; resamples whole schemas (clusters) with replacement so repeated use of a schema across families is respected.
    schema_of: example_id -> schema_hash. Returns point estimate, percentile 95% interval, and the number of clusters. Deterministic for a seed."""
    A = {r["example_id"]: r for r in rows_a}
    B = {r["example_id"]: r for r in rows_b}
    if set(A) != set(B):
        raise P.SmokeError("the two runs do not cover identical example ids")
    ids = sorted(A) if subset_ids is None else sorted(set(subset_ids) & set(A))
    clusters = {}
    for i in ids:
        clusters.setdefault(schema_of[i], []).append(i)
    keys = sorted(clusters)
    point = statistic(A, ids, metric) - statistic(B, ids, metric)
    rng = random.Random(seed)
    diffs = []
    for _ in range(b):
        samp = [i for k in (rng.choice(keys) for _ in keys) for i in clusters[k]]
        d = statistic(A, samp, metric) - statistic(B, samp, metric)
        if not math.isnan(d):
            diffs.append(d)
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))] if diffs else float("nan")
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))] if diffs else float("nan")
    return {"difference": point, "ci95": [lo, hi], "n_clusters": len(keys), "n_examples": len(ids), "bootstrap": b, "seed": seed, "valid_resamples": len(diffs)}


def mcnemar_exact(rows_a, rows_b, ids=None, metric="exact_match"):
    """Exact two-sided sign test on discordant pairs (ignores clustering: descriptive only; the clustered bootstrap is the primary interval)."""
    A = {r["example_id"]: r[metric] for r in rows_a}
    B = {r["example_id"]: r[metric] for r in rows_b}
    ids = sorted(A) if ids is None else ids
    n01 = sum(1 for i in ids if A[i] and not B[i])
    n10 = sum(1 for i in ids if B[i] and not A[i])
    n = n01 + n10
    if n == 0:
        return {"a_only": n01, "b_only": n10, "p": 1.0}
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)
    return {"a_only": n01, "b_only": n10, "p": p}


def identical_inputs_problems(rows_a, rows_b):
    """Two runs are comparable only on identical example ids, prompts and targets, in the same dataset revision."""
    A = {r["example_id"]: r for r in rows_a}
    B = {r["example_id"]: r for r in rows_b}
    probs = []
    if set(A) != set(B):
        probs.append("example id sets differ")
    for i in sorted(set(A) & set(B)):
        for k in ("prompt_hash", "target_hash", "doc_hash", "dataset_revision"):
            if A[i].get(k) != B[i].get(k):
                probs.append(f"{i}: {k} differs")
                break
        if len(probs) > 5:
            break
    return probs
