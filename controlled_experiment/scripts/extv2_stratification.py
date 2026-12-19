"""Length and difficulty stratification analysis for the frozen Benchson Extended Test Set V2 (CPU only; stdlib + `tokenizers`).

Reads the frozen dataset directory (read-only), renders every prompt exactly as the evaluation does (lm_eval_tasks/utils.py doc_to_text_<family> wrapped in the Granite chat
template, no system message) and counts tokens with the Granite 4.1 tokenizer. It never uses model outcomes: all groupings are defined from the inputs only.

Usage:
  python extv2_stratification.py --dataset DIR --tokenizer tokenizer.json --repo REPO --out OUTDIR [--check-historical R1_SAMPLES_DIR]
Writes (new files only): features.jsonl, groups.jsonl, summary.json
"""
import argparse
import glob
import importlib.util
import json
import math
import os
import sys
from collections import Counter, defaultdict

from tokenizers import Tokenizer

FAMILIES = ("create", "fix", "modify")
TIERS = ("Github_easy", "Github_medium", "Github_hard", "Glaiveai2K", "Kubernetes", "Snowplow", "schemas")
HARD_TIERS = ("Github_medium", "Github_hard", "schemas")
WRAP = "<|start_of_role|>user<|end_of_role|>{}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"   # verified against stored R1 prompts (--check-historical)
ABS_EDGES = (1024, 2048, 4096)                                                                         # candidate absolute thresholds (prompt tokens)
COMPOSITION = ("oneOf", "anyOf", "allOf", "not", "if")
CONSTRAINT = ("enum", "pattern", "format", "const", "patternProperties")
REFS = ("$ref", "definitions", "$defs")


def load_utils(repo):
    spec = importlib.util.spec_from_file_location("benchson_utils", os.path.join(repo, "lm_eval_tasks", "utils.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return None
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(va * vb) if va and vb else float("nan")


def crosstab(rows, rkey, ckey, rorder, corder):
    c = Counter((r[rkey], r[ckey]) for r in rows)
    return {rk: {ck: c.get((rk, ck), 0) for ck in corder} for rk in rorder}


def dist(xs):
    return {"n": len(xs), "min": min(xs), "p25": quantile(xs, .25), "median": quantile(xs, .5), "p75": quantile(xs, .75), "p90": quantile(xs, .9), "p95": quantile(xs, .95),
            "p99": quantile(xs, .99), "max": max(xs), "mean": sum(xs) / len(xs)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True, help="new directory")
    ap.add_argument("--check-historical", help="directory with lm-eval samples_*.jsonl of R0/R1: renders every prompt and compares it with the stored one")
    a = ap.parse_args(argv)
    os.makedirs(a.out)
    U = load_utils(a.repo)
    tok = Tokenizer.from_file(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()      # the saved tokenizer.json carries truncation (max 2048): counts must be untruncated

    def ntok(s, special=False):
        return len(tok.encode(s, add_special_tokens=special).ids)

    raw_tok = open(a.tokenizer, "rb").read()
    tj = json.loads(raw_tok)
    summary = {"tokenizer_sha256": __import__("hashlib").sha256(raw_tok).hexdigest(), "tokenizer_git_blob_sha1": __import__("hashlib").sha1(b"blob %d\0" % len(raw_tok) + raw_tok).hexdigest(),
               "tokenizer_file_truncation_setting": tj.get("truncation"), "tokenizer_file_padding_setting": tj.get("padding"), "truncation_disabled_for_counting": True}
    if a.check_historical:
        bad = tot = 0
        for fn in sorted(glob.glob(os.path.join(a.check_historical, "samples_benchson_*.jsonl"))):
            fam = os.path.basename(fn).split("_")[2]
            for r in jl(fn):
                tot += 1
                stored = r["arguments"]["gen_args_0"]["arg_0"]
                if WRAP.format(getattr(U, f"doc_to_text_{fam}")(r["doc"])) != stored:
                    bad += 1
        summary["historical_prompt_render_check"] = {"rows": tot, "mismatches": bad}

    index = {r["example_id"]: r for r in jl(os.path.join(a.dataset, "example_index.jsonl"))}
    feats = {r["example_id"]: r for r in jl(os.path.join(a.dataset, "features_raw.jsonl"))}
    rows = []
    for fam in FAMILIES:
        docs = jl(os.path.join(a.dataset, fam, "test.jsonl"))
        ids = [r["example_id"] for r in index.values() if r["family"] == fam]
        assert len(ids) == len(docs), (fam, len(ids), len(docs))
        # the index lists examples in the order of the family test file (checked by name below)
        by_name = defaultdict(list)
        for r in index.values():
            if r["family"] == fam:
                by_name[(r["tier"], r["name"])].append(r)
        for pos, d in enumerate(docs):
            ir = by_name[(U.doc_tier(d), d["name"])]
            assert len(ir) == 1, ("ambiguous (tier,name)", fam, U.doc_tier(d), d["name"])
            ir = ir[0]
            f = feats[ir["example_id"]]
            schema = json.loads(d["schema"]) if isinstance(d["schema"], str) else d["schema"]
            prompt = WRAP.format(getattr(U, f"doc_to_text_{fam}")(d))
            target = getattr(U, f"doc_to_target_{fam}")(d)
            inp = {"create": d.get("description"), "fix": d.get("erroneous_json"), "modify": d.get("data")}[fam] or ""
            kc = f["schema"]["keyword_counts"]
            comp = sum(kc.get(k, 0) for k in COMPOSITION)
            cons = sum(kc.get(k, 0) for k in CONSTRAINT)
            refs = sum(kc.get(k, 0) for k in REFS)
            row = {"example_id": ir["example_id"], "family": fam, "doc_id_in_family_file": pos, "tier": ir["tier"], "origin": ir["origin"], "stratum": ir["stratum"],
                   "hard9": ir["tier"] in HARD_TIERS, "name": d["name"],
                   "prompt_tokens": ntok(prompt), "prompt_tokens_with_special": ntok(prompt, True), "schema_tokens": ntok(json.dumps(schema, separators=(",", ":"))), "input_tokens": ntok(inp if isinstance(inp, str) else json.dumps(inp)),
                   "reference_tokens": ntok(target), "schema_chars_compact": f["schema_chars_compact"],
                   "schema_nodes": f["schema"]["nodes"], "schema_max_depth": f["schema"]["max_depth"], "n_properties_kw": kc.get("properties", 0), "n_required_kw": kc.get("required", 0),
                   "n_composition": comp, "n_constraint": cons, "n_ref": refs, "n_oneof_anyof": kc.get("oneOf", 0) + kc.get("anyOf", 0),
                   "ref_leaf_count": f["reference_metrics"]["leaf_count"], "ref_depth": f["reference_metrics"]["depth"], "ref_constrained_leaves": f["reference_metrics"]["constrained_leaves"],
                   "task_diff_paths": (f.get("fix") or f.get("modify") or {}).get("diff_paths"), "n_operations": (f.get("modify") or {}).get("n_operations"),
                   "structure_only_flag": ir.get("structure_only_match_with_train_val", False), "schema_hash": ir["schema_hash"]}
            rows.append(row)
    assert len(rows) == 2100
    # sanity: the tier labels used by lm-eval filtering equal the index tiers
    for fam in FAMILIES:
        docs = jl(os.path.join(a.dataset, fam, "test.jsonl"))
        assert all(U.doc_tier(d) == r["tier"] for d, r in zip(docs, [x for x in rows if x["family"] == fam]))

    # ---------------- length groups (input only)
    pt = [r["prompt_tokens"] for r in rows]
    q1, q2, q3 = (quantile(pt, q) for q in (.25, .5, .75))
    for r in rows:
        x = r["prompt_tokens"]
        r["len_quartile"] = "Q1" if x <= q1 else "Q2" if x <= q2 else "Q3" if x <= q3 else "Q4"
        r["len_abs"] = "L1" if x <= ABS_EDGES[0] else "L2" if x <= ABS_EDGES[1] else "L3" if x <= ABS_EDGES[2] else "L4"
        r["len_abs3"] = "short" if x <= 1024 else "medium" if x <= 2048 else "long"

    # ---------------- structural difficulty score (input only, reproducible, no outcomes)
    # log-compress counts; z-score each component over the 2,100 rows; average with equal weights. Boundaries are tertiles of the score over the 2,100 rows.
    comps = {"nodes": lambda r: math.log1p(r["schema_nodes"]), "depth": lambda r: r["schema_max_depth"], "constraints": lambda r: math.log1p(r["n_constraint"]),
             "composition": lambda r: math.log1p(r["n_composition"]), "refs": lambda r: math.log1p(r["n_ref"])}
    mu_sd = {}
    for k, fn in comps.items():
        v = [fn(r) for r in rows]
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) or 1.0
        mu_sd[k] = (m, sd)
    for r in rows:
        r["schema_score"] = sum((fn(r) - mu_sd[k][0]) / mu_sd[k][1] for k, fn in comps.items()) / len(comps)
    sc = [r["schema_score"] for r in rows]
    t1, t2 = quantile(sc, 1 / 3), quantile(sc, 2 / 3)
    for r in rows:
        r["struct3"] = "low" if r["schema_score"] <= t1 else "medium" if r["schema_score"] <= t2 else "high"   # ties: equal scores always share a group (<= edges)
    with open(os.path.join(a.out, "features.jsonl"), "x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    with open(os.path.join(a.out, "groups.jsonl"), "x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("example_id", "family", "tier", "origin", "hard9", "len_quartile", "len_abs", "len_abs3", "struct3")}, sort_keys=True) + "\n")

    # ---------------- summaries
    S = summary
    S["n"] = len(rows)
    S["quartile_edges_prompt_tokens"] = [q1, q2, q3]
    S["schema_score_tertile_edges"] = [t1, t2]
    S["schema_score_standardisation"] = {k: {"mean": m, "sd": s} for k, (m, s) in mu_sd.items()}
    S["token_distributions"] = {k: dist([r[k] for r in rows]) for k in ("prompt_tokens", "schema_tokens", "input_tokens", "reference_tokens", "schema_nodes", "schema_max_depth", "n_properties_kw", "n_required_kw", "n_constraint", "n_composition", "n_ref")}
    S["token_distributions_by_family"] = {fam: {k: dist([r[k] for r in rows if r["family"] == fam]) for k in ("prompt_tokens", "schema_tokens", "input_tokens", "reference_tokens")} for fam in FAMILIES}
    S["token_distributions_by_tier"] = {t: dist([r["prompt_tokens"] for r in rows if r["tier"] == t]) for t in TIERS}
    S["token_distributions_by_origin"] = {o: dist([r["prompt_tokens"] for r in rows if r["origin"] == o]) for o in ("original", "new")}
    S["prompt_tokens_over"] = {str(th): sum(r["prompt_tokens"] > th for r in rows) for th in (1024, 2048, 4096, 8192, 16384, 32768)}
    S["max_prompt_plus_2048"] = max(r["prompt_tokens"] for r in rows) + 2048
    S["reference_tokens_over_2048"] = sum(r["reference_tokens"] > 2048 for r in rows)
    S["reference_tokens_over_1024"] = sum(r["reference_tokens"] > 1024 for r in rows)
    corrs = {}
    for x, y in (("prompt_tokens", "schema_score"), ("prompt_tokens", "schema_nodes"), ("prompt_tokens", "schema_tokens"), ("prompt_tokens", "reference_tokens"), ("schema_score", "reference_tokens")):
        corrs[f"{x}~{y}"] = {"all": spearman([r[x] for r in rows], [r[y] for r in rows]),
                             **{fam: spearman([r[x] for r in rows if r["family"] == fam], [r[y] for r in rows if r["family"] == fam]) for fam in FAMILIES}}
    tier_rank = {t: i for i, t in enumerate(TIERS)}
    S["spearman"] = corrs
    S["spearman_tier_vs_score"] = spearman([tier_rank[r["tier"]] for r in rows], [r["schema_score"] for r in rows])
    S["spearman_tier_vs_prompt_tokens"] = spearman([tier_rank[r["tier"]] for r in rows], [r["prompt_tokens"] for r in rows])
    S["tier_schema_score_median"] = {t: quantile([r["schema_score"] for r in rows if r["tier"] == t], .5) for t in TIERS}
    S["tier_schema_score_p10_p90"] = {t: [quantile([r["schema_score"] for r in rows if r["tier"] == t], .1), quantile([r["schema_score"] for r in rows if r["tier"] == t], .9)] for t in TIERS}

    def ct(rk, ck, ro, co, sub=None):
        rr = rows if sub is None else [r for r in rows if sub(r)]
        return crosstab(rr, rk, ck, ro, co)
    Q = ("Q1", "Q2", "Q3", "Q4")
    L = ("L1", "L2", "L3", "L4")
    L3 = ("short", "medium", "long")
    D = ("low", "medium", "high")
    S["counts"] = {
        "len_quartile": Counter(r["len_quartile"] for r in rows), "len_abs": Counter(r["len_abs"] for r in rows), "len_abs3": Counter(r["len_abs3"] for r in rows),
        "struct3": Counter(r["struct3"] for r in rows), }
    S["crosstab_tier_x_len_quartile"] = ct("tier", "len_quartile", TIERS, Q)
    S["crosstab_tier_x_len_abs"] = ct("tier", "len_abs", TIERS, L)
    S["crosstab_tier_x_struct3"] = ct("tier", "struct3", TIERS, D)
    S["crosstab_family_x_len_quartile"] = ct("family", "len_quartile", FAMILIES, Q)
    S["crosstab_family_x_len_abs"] = ct("family", "len_abs", FAMILIES, L)
    S["crosstab_family_x_len_abs3"] = ct("family", "len_abs3", FAMILIES, L3)
    S["crosstab_origin_x_len_quartile"] = ct("origin", "len_quartile", ("original", "new"), Q)
    S["crosstab_origin_x_len_abs"] = ct("origin", "len_abs", ("original", "new"), L)
    S["crosstab_origin_x_struct3"] = ct("origin", "struct3", ("original", "new"), D)
    S["crosstab_origin_x_tier"] = ct("origin", "tier", ("original", "new"), TIERS)
    S["crosstab_len_quartile_x_struct3"] = ct("len_quartile", "struct3", Q, D)
    S["crosstab_len_abs_x_struct3"] = ct("len_abs", "struct3", L, D)
    S["crosstab_len_abs3_x_struct3"] = ct("len_abs3", "struct3", L3, D)
    S["crosstab_by_family"] = {}
    for fam in FAMILIES:
        S["crosstab_by_family"][fam] = {
            "len_quartile_x_struct3": ct("len_quartile", "struct3", Q, D, lambda r, fam=fam: r["family"] == fam),
            "len_abs_x_struct3": ct("len_abs", "struct3", L, D, lambda r, fam=fam: r["family"] == fam),
            "len_abs3_x_struct3": ct("len_abs3", "struct3", L3, D, lambda r, fam=fam: r["family"] == fam),
            "tier_x_len_abs3": ct("tier", "len_abs3", TIERS, L3, lambda r, fam=fam: r["family"] == fam),
        }
    S["crosstab_len_abs3_x_struct3_by_origin"] = {o: ct("len_abs3", "struct3", L3, D, lambda r, o=o: r["origin"] == o) for o in ("original", "new")}
    S["crosstab_len_abs3_x_struct3_hard9"] = ct("len_abs3", "struct3", L3, D, lambda r: r["hard9"])
    S["distinct_schemas"] = {"all": len({r["schema_hash"] for r in rows}), **{fam: len({r["schema_hash"] for r in rows if r["family"] == fam}) for fam in FAMILIES}}
    S["distinct_schemas_per_group"] = {g: {k: len({r["schema_hash"] for r in rows if r[g] == k}) for k in sorted({r[g] for r in rows})} for g in ("len_quartile", "len_abs", "len_abs3", "struct3")}
    S["structure_only_flagged_rows"] = sum(bool(r["structure_only_flag"]) for r in rows)
    S["structure_only_flagged_by_group"] = {g: dict(Counter(r[g] for r in rows if r["structure_only_flag"])) for g in ("len_abs3", "struct3", "tier", "family")}
    # ---- tie handling: groups are functions of the VALUE only (<= edge goes to the lower group); nothing is moved to balance the counts
    by_hash, by_score = defaultdict(set), defaultdict(set)
    for r in rows:
        by_hash[r["schema_hash"]].add(r["struct3"])
        by_score[round(r["schema_score"], 12)].add(r["struct3"])
    S["ties"] = {"schemas_split_across_struct_groups": sum(len(v) > 1 for v in by_hash.values()), "equal_scores_split_across_groups": sum(len(v) > 1 for v in by_score.values()),
                 "rows_with_score_equal_to_an_edge": sum(r["schema_score"] in (t1, t2) for r in rows),
                 "struct3_counts": dict(Counter(r["struct3"] for r in rows)), "distinct_scores": len(by_score),
                 "length_groups_split_within_family_for_same_schema_hash_are_expected": "length depends on the family prompt, so one schema can appear in different length groups; only complexity is schema-level"}
    S["special_token_effect"] = {"rows_where_prompt_tokens_differ_with_special_tokens": sum(r["prompt_tokens"] != r["prompt_tokens_with_special"] for r in rows),
                                 "max_difference": max(r["prompt_tokens_with_special"] - r["prompt_tokens"] for r in rows)}
    S["longest_prompts"] = sorted(((r["prompt_tokens"], r["example_id"]) for r in rows), reverse=True)[:12]
    man = {"format": "benchson-extv2-groups/1", "dataset_revision": json.load(open(os.path.join(a.dataset, "manifest.json")))["dataset_revision"],
           "tokenizer_sha256": S["tokenizer_sha256"], "tokenizer_git_blob_sha1": S["tokenizer_git_blob_sha1"], "token_counting": "Granite chat template wrapper (no system message) around lm_eval_tasks/utils.py doc_to_text_<family>; add_special_tokens=False; truncation off",
           "length_groups": {"short": "prompt_tokens <= 1024", "medium": "1024 < prompt_tokens <= 2048", "long": "prompt_tokens > 2048", "supplementary_quartile_edges": [q1, q2, q3], "supplementary_abs4_edges": list(ABS_EDGES)},
           "structural_complexity": {"name": "struct3", "meaning": "structural complexity of the schema (input-only); NOT empirically established model difficulty",
                                     "score": "mean of 5 z-scores with equal weight 1/5: log1p(schema_nodes), schema_max_depth, log1p(n_constraint), log1p(n_composition), log1p(n_ref)",
                                     "keywords": {"constraint": list(CONSTRAINT), "composition": list(COMPOSITION), "ref": list(REFS)},
                                     "z_score": "(x - mean) / sd, population sd over the 2,100 rows", "standardisation": {k: {"mean": m, "sd": sd} for k, (m, sd) in mu_sd.items()},
                                     "thresholds": {"t1": t1, "t2": t2, "definition": "linear-interpolated 1/3 and 2/3 quantiles of the score over the 2,100 rows"},
                                     "assignment": "low if score <= t1; medium if t1 < score <= t2; high if score > t2",
                                     "tie_policy": "decided by the value only; equal scores (and therefore identical schemas, whose features are identical) always share a group; group sizes are not forced to 700"},
           "counts": {k: dict(Counter(r[k] for r in rows)) for k in ("len_abs3", "struct3", "len_quartile")}, "ties": S["ties"], "n": len(rows)}
    with open(os.path.join(a.out, "groups_manifest.json"), "x", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(a.out, "summary.json"), "x", encoding="utf-8") as f:
        json.dump(S, f, indent=1, sort_keys=True, default=dict)
        f.write("\n")
    with open(os.path.join(a.out, "SHA256SUMS.txt"), "x") as f:
        for fn in ("features.jsonl", "groups.jsonl", "groups_manifest.json", "summary.json"):
            f.write(__import__("hashlib").sha256(open(os.path.join(a.out, fn), "rb").read()).hexdigest() + "  " + fn + "\n")
    print(json.dumps({k: S[k] for k in ("n", "quartile_edges_prompt_tokens", "schema_score_tertile_edges", "tokenizer_sha256") if k in S}))
    if "historical_prompt_render_check" in S:
        print(S["historical_prompt_render_check"])


if __name__ == "__main__":
    sys.exit(main())
