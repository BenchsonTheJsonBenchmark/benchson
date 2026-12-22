"""Library for the final JSONSchemaBench analysis (Base, R0, R1; budgets 256 and 4096; populations Official / Training-Clean / Strict Unseen).

Reads the six downloaded runs and the frozen manifests, verifies integrity, and computes the descriptive and exploratory tables. The PRE-SPECIFIED statistics (primary test and families S1-S5)
come from `analyze_jsb.py`, unchanged: this module only recomputes them for a cross-check and reports the stored values as authoritative. Everything else is labelled descriptive or exploratory.
No function here changes a prediction or an official score; diagnostic classification lives in `jsb_diagnostics.py`.
"""
import glob
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_jsb as AJ  # noqa: E402

KINDS = ("base", "r0", "r1")
BUDGETS = (256, 4096)
POPS = ("official", "training_clean", "strict_unseen")
SUBSETS = ("Github_easy", "Github_medium", "Github_hard")
SUB_ALL = ("all",) + SUBSETS
METRICS = ("schema_compliance", "json_validity")
LABEL = {"base": "Base", "r0": "R0", "r1": "R1"}
POP_LABEL = {"official": "Official", "training_clean": "Training-Clean", "strict_unseen": "Strict Unseen"}
RUN_DIRS = {("base", 256): "jsb-base-b256-25724179-r1", ("base", 4096): "jsb-base-b4096-25724180-r3", ("r0", 256): "jsb-r0-b256-25724181-r0",
            ("r0", 4096): "jsb-r0-b4096-25724182-r3", ("r1", 256): "jsb-r1-b256-25724183-r2", ("r1", 4096): "jsb-r1-b4096-25724184-r1"}
BASE_REVISION = "c0650403e44e78ec0262dab1c90914c65b196c4e"
ADAPTER_SHA = {"base": None, "r0": "09c1a1c4df847133178598baddb9436800a45500753be1548be276861ad05c6e", "r1": "0d7042036d1be9db47a5e8063beb60f64ea0969f927bf1d5f96fb7bac3b1e594"}
ADAPTER_RUN = {"r0": "r0-24563938-r0", "r1": "r1-25046669-r0"}
MANIFEST_SHA = "ebe781baed83e697f8df071890e4dfde1a7aa2a8d258caa32b3f6497b56c5bc3"
POPULATIONS_SHA = "9022f7e5407dba7135b420d95a42a5bffbbab9fbd68ef848a1c3f12fa2234f4e"
FROZEN_COUNTS = {"official": 1531, "training_clean": 1000, "strict_unseen": 907}
SUBSET_COUNTS = {"official": (577, 586, 368), "training_clean": (495, 418, 87), "strict_unseen": (480, 389, 38)}
EXPECTED_KWARGS = {"temperature": 0.0, "do_sample": False, "until": ["\n\n"]}
# Historical IBM A2 schema compliance (percent), as given in the project brief; the source document is not in the repository [U].
IBM_A2 = {"Base": (93.6, 70.7, 19.6), "V1": (93.1, 68.1, 23.6), "V2": (92.4, 71.0, 16.9)}
SEED, B = AJ.SEED, AJ.B


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(x, nd=2):
    return None if x is None else round(100.0 * x, nd)


# ------------------------------------------------------------------ loading
def load_runs(results_dir):
    runs = {}
    for (kind, budget), d in RUN_DIRS.items():
        p = os.path.join(results_dir, d)
        runs[(kind, budget)] = {"dir": d, "rows": read_jsonl(os.path.join(p, "predictions.jsonl")), "status": json.load(open(os.path.join(p, "status.json"))),
                                "command": json.load(open(os.path.join(p, "command.json"))), "aggregates": json.load(open(os.path.join(p, "aggregates.json"))), "path": p}
    return runs


def table_from_runs(runs):
    return {kb: {r["example_key"]: r for r in v["rows"]} for kb, v in runs.items()}


def load_manifest(manifest_dir):
    rows = read_jsonl(os.path.join(manifest_dir, "manifest.jsonl"))
    return {r["example_key"]: r for r in rows}, json.load(open(os.path.join(manifest_dir, "populations.json")))


def load_schemas(jsb_dir, keys):
    """{example_key: schema text} from the pinned parquet files (read only)."""
    import pyarrow.parquet as pq
    out, need = {}, defaultdict(set)
    for k in keys:
        _, sub, uid = k.split("::")
        need[sub].add(uid)
    for sub, uids in need.items():
        t = pq.read_table(os.path.join(jsb_dir, sub, "test-00000-of-00001.parquet"), columns=["json_schema", "unique_id"]).to_pylist()
        for r in t:
            if r["unique_id"] in uids:
                out[f"jsb::{sub}::{r['unique_id']}"] = r["json_schema"]
    return out


# ------------------------------------------------------------------ integrity
def _chk(name, ok, detail=""):
    return {"name": name, "ok": bool(ok), "detail": detail}


def integrity_checks(runs, manifest, pops_json, manifest_dir, repo_root, stored_analysis=None):
    c = []
    kb = sorted(runs)
    c.append(_chk("six runs present (3 models x 2 budgets)", len(runs) == 6, str(kb)))
    for k in kb:
        r, s, cmd = runs[k], runs[k]["status"], runs[k]["command"]
        tag = f"[{LABEL[k[0]]}/{k[1]}]"
        c.append(_chk(f"{tag} full run: status COMPLETED, smoke false, no sample limit, all recorded checks ok",
                      s.get("status") == "COMPLETED" and s.get("smoke") is False and all(x["ok"] for x in s["checks"]) and "--limit" not in cmd["cmd"] and "--samples" not in cmd["cmd"],
                      f"status={s.get('status')} smoke={s.get('smoke')} checks={len(s['checks'])}"))
        keys = [x["example_key"] for x in r["rows"]]
        c.append(_chk(f"{tag} exactly 1,531 rows with 1,531 unique example keys", len(keys) == 1531 == len(set(keys)), f"{len(keys)} rows, {len(set(keys))} unique"))
        c.append(_chk(f"{tag} all rows smoke=False, correct run id, kind and budget",
                      all(x["smoke"] in (False, "False") and x["kind"] == k[0] and int(x["budget"]) == k[1] and x["run_id"] == r["dir"] for x in r["rows"])))
    base_rows = {x["example_key"]: x for x in runs[kb[0]]["rows"]}
    for k in kb:
        rows = {x["example_key"]: x for x in runs[k]["rows"]}
        same = set(rows) == set(base_rows)
        fields = ("content_hash", "prompt_hash", "doc_hash", "target_hash", "subset", "doc_id", "populations", "manifest_sha256")
        diffs = Counter(f for ek, x in rows.items() if ek in base_rows for f in fields if x[f] != base_rows[ek][f])
        c.append(_chk(f"[{LABEL[k[0]]}/{k[1]}] example keys, content/prompt/doc/target hashes, difficulty, populations and manifest sha equal those of {LABEL[kb[0][0]]}/{kb[0][1]}", same and not diffs,
                      f"key sets equal={same}; differing fields={dict(diffs)}"))
    pm = {}
    for k in kb:
        for x in runs[k]["rows"]:
            pm.setdefault(x["example_key"], set()).add(x["prompt_hash"])
    c.append(_chk("prompt hash of every example is identical across all six runs", all(len(v) == 1 for v in pm.values()), f"{sum(len(v) > 1 for v in pm.values())} examples differ"))
    # manifest and populations
    mp = os.path.join(manifest_dir, "manifest.jsonl")
    c.append(_chk("frozen manifest.jsonl sha256 equals the pinned value", sha256_file(mp) == MANIFEST_SHA, sha256_file(mp)[:16]))
    c.append(_chk("frozen populations.json sha256 equals the pinned value", sha256_file(os.path.join(manifest_dir, "populations.json")) == POPULATIONS_SHA))
    sums = dict(line.split()[::-1] for line in open(os.path.join(manifest_dir, "SHA256SUMS.txt")) if line.strip())
    c.append(_chk("manifest directory files match its SHA256SUMS.txt", all(sha256_file(os.path.join(manifest_dir, n)) == h for n, h in sums.items()), str(sorted(sums))))
    c.append(_chk("every row of every run carries the frozen manifest sha256", all(x["manifest_sha256"] == MANIFEST_SHA for k in kb for x in runs[k]["rows"])))
    cnt = {p: sum(1 for m in manifest.values() if m["populations"][p]) for p in POPS}
    c.append(_chk("frozen population counts: Official 1531, Training-Clean 1000, Strict Unseen 907", cnt == FROZEN_COUNTS, str(cnt)))
    sub = {p: tuple(sum(1 for m in manifest.values() if m["populations"][p] and m["subset"] == s) for s in SUBSETS) for p in POPS}
    c.append(_chk("difficulty distributions: Official 577/586/368, Training-Clean 495/418/87, Strict 480/389/38", sub == SUBSET_COUNTS, str(sub)))
    c.append(_chk("nesting: Strict Unseen within Training-Clean within Official",
                  all(m["populations"]["official"] and (m["populations"]["training_clean"] or not m["populations"]["strict_unseen"]) for m in manifest.values())))
    c.append(_chk("run population flags equal the manifest for every row of every run",
                  all(x["populations"] == manifest[x["example_key"]]["populations"] for k in kb for x in runs[k]["rows"])))
    c.append(_chk("populations.json counts, waterfall and ids agree with manifest.jsonl",
                  pops_json["counts"] == FROZEN_COUNTS and pops_json["waterfall_first_cause"] == {"demonstration": 1, "duplicate_content": 2, "prior_evaluation_reuse": 93, "strict_unseen_kept": 907, "train_exposure": 528}
                  and all(sorted(pops_json["population_ids"][p]) == sorted(k for k, m in manifest.items() if m["populations"][p]) for p in ("strict_unseen", "training_clean"))))
    # model and adapter identity
    for k in kb:
        s, cmd, rows = runs[k]["status"], runs[k]["command"], runs[k]["rows"]
        tag = f"[{LABEL[k[0]]}/{k[1]}]"
        ma = cmd["cmd"][cmd["cmd"].index("--model_args") + 1]
        ok = f"pretrained=ibm-granite/granite-4.1-3b,revision={BASE_REVISION}" in ma
        if k[0] == "base":
            ok = ok and "peft=" not in ma and s.get("adapter_dir") is None and all(x["adapter_sha256"] in (None, "None") for x in rows)
            c.append(_chk(f"{tag} base model identity (Granite 4.1 3B @ pinned revision) and no adapter anywhere", ok))
        else:
            sha = cmd["adapter_sha256_before"].get("adapter_model.safetensors")
            ok = ok and ma.endswith(f"/{ADAPTER_RUN[k[0]]}/train_output") and sha == ADAPTER_SHA[k[0]] and all(x["adapter_sha256"] == ADAPTER_SHA[k[0]] for x in rows)
            c.append(_chk(f"{tag} base revision, adapter path and adapter_model.safetensors sha256 equal the frozen {LABEL[k[0]]} identity", ok, f"adapter sha {str(sha)[:12]}"))
    # generation configuration
    for k in kb:
        cmd = runs[k]["command"]
        gk = cmd["generation_kwargs"]
        c.append(_chk(f"[{LABEL[k[0]]}/{k[1]}] generation: greedy, temperature 0, max_gen_toks = budget, stop string \\n\\n, batch size 8, chat template, few-shot multiturn, bf16-capable GPU, lm-eval 0.4.10",
                      gk == {**EXPECTED_KWARGS, "max_gen_toks": k[1]} and cmd["fewshot_as_multiturn"] in (True, "True") and "--apply_chat_template" in cmd["cmd"] and "--fewshot_as_multiturn" in cmd["cmd"]
                      and cmd["cmd"][cmd["cmd"].index("--batch_size") + 1] == "8" and any("lm_eval == 0.4.10" in x["name"] for x in runs[k]["status"]["checks"]), str(gk)))
    for b in BUDGETS:
        shas = {json.dumps(runs[(k, b)]["command"]["derived_tasks_sha256"], sort_keys=True) for k in KINDS}
        c.append(_chk(f"derived lm-eval task definitions are identical across the three models at budget {b}", len(shas) == 1))
    up = os.path.join(repo_root, "controlled_experiment", "jsb_eval", "upstream_lm_eval_0.4.10", "metrics.py")
    msha = {sha256_file(os.path.join(runs[k]["path"], "tasks", "metrics.py")) for k in kb}
    c.append(_chk("metric implementation: tasks/metrics.py of all six runs is byte-identical to the frozen upstream lm-eval 0.4.10 metrics.py", msha == {sha256_file(up)}, sha256_file(up)[:16]))
    inv = {json.dumps(runs[k]["status"]["format_inventory"], sort_keys=True) for k in kb}
    fi = runs[kb[0]]["status"]["format_inventory"]
    c.append(_chk("jsonschema FormatChecker inventory is identical in all six runs", len(inv) == 1, f"jsonschema {fi['jsonschema']}, formats {fi['formats_checked']}"))
    c.append(_chk("populations recorded in status.json equal the frozen counts", all(runs[k]["status"]["populations"] == FROZEN_COUNTS for k in kb)))
    # aggregates recomputation from raw rows
    bad = []
    for k in kb:
        rows = runs[k]["rows"]
        for p in POPS:
            for s in SUB_ALL:
                sel = [x for x in rows if x["populations"][p] and (s == "all" or x["subset"] == s)]
                st = runs[k]["aggregates"][p][s]
                for m in METRICS:
                    v = sum(x[m] for x in sel) / len(sel)
                    if st["n"] != len(sel) or abs(v - st[m]) > 1e-12:
                        bad.append((k, p, s, m))
    c.append(_chk("aggregates.json of every run equals the means recomputed from the raw predictions (3 populations x 4 subset levels x 2 metrics x 6 runs)", not bad, f"{len(bad)} differences"))
    if stored_analysis is not None:
        res = AJ.analyze(table_from_runs(runs))
        prim = res["primary"] if isinstance(res, dict) else None
        sp = stored_analysis["primary"]
        c.append(_chk("pre-specified analysis re-run reproduces the stored primary result (difference, CI, p) exactly",
                      prim is not None and abs(prim["difference"] - sp["difference"]) < 1e-12 and np.allclose(prim["ci95"], sp["ci95"]) and abs(prim["p_bootstrap"] - sp["p_bootstrap"]) < 1e-12,
                      f"diff {prim['difference']:.6f} p {prim['p_bootstrap']:.4f}"))
        ok = True
        for fam, lst in stored_analysis["families"].items():
            for a, b in zip(res["families"][fam], lst):
                ok &= abs(a["difference"] - b["difference"]) < 1e-12 and abs(a["p_holm"] - b["p_holm"]) < 1e-12 and np.allclose(a["ci95"], b["ci95"])
        c.append(_chk("all secondary families S1-S5 re-run reproduce the stored differences, intervals and Holm-adjusted p-values", ok))
    return c


# ------------------------------------------------------------------ aggregation
def sel_rows(rows, pop, subset="all"):
    return [r for r in rows if r["populations"][pop] and (subset == "all" or r["subset"] == subset)]


def mean_ci(rows, metric, b=B, seed=SEED):
    """Mean and 95% schema-cluster bootstrap interval (cluster = canonical content hash). Descriptive."""
    v = np.array([r[metric] for r in rows], dtype=float)
    est, lo, hi, _ = AJ.cluster_bootstrap(v, [r["content_hash"] for r in rows], b, seed)
    return est, lo, hi


def performance_table(table, b=B):
    out = []
    for (kind, budget), d in sorted(table.items()):
        rows = list(d.values())
        for p in POPS:
            for s in SUB_ALL:
                sel = sel_rows(rows, p, s)
                rec = {"model": LABEL[kind], "budget": budget, "population": p, "subset": s, "n": len(sel)}
                for m in METRICS:
                    est, lo, hi = mean_ci(sel, m, b)
                    rec[m] = pct(est)
                    rec[m + "_ci95_low"], rec[m + "_ci95_high"] = pct(lo), pct(hi)
                out.append(rec)
    return out


def contrast_table(table, prespecified, b=B):
    """All paired contrasts (3) x budgets x populations x subsets x metrics. p-values ONLY where the contrast is pre-specified (primary, S1-S5; Holm values from the stored analysis)."""
    pre = {}
    stored = [prespecified["primary"]] + [x for f in prespecified["families"].values() for x in f]
    for x in stored:
        pre[(x["contrast"], x["metric"], x["population"], x["budget"], x["subset"])] = x
    out = []
    for budget in BUDGETS:
        for p in POPS:
            for s in SUB_ALL:
                for m in METRICS:
                    for cname in AJ.CONTRASTS:
                        spec = dict(contrast=cname, metric=m, population=p, budget=budget, subset=s)
                        r = AJ.run_test(table, spec, b)
                        key = (cname, m, p, budget, s)
                        st = pre.get(key)
                        rec = {"contrast": cname, "metric": m, "population": p, "budget": budget, "subset": s, "n": r["n_examples"], "n_clusters": r["n_clusters"],
                               "first_pct": pct(r["mean_first"]), "second_pct": pct(r["mean_second"]), "difference_pp": pct(r["difference"]), "ci95_low_pp": pct(r["ci95"][0]), "ci95_high_pp": pct(r["ci95"][1]),
                               "first_only": r["first_only"], "second_only": r["second_only"], "both": r["both"], "neither": r["neither"], "status": "descriptive"}
                        if st is not None:
                            rec.update({"status": "pre-specified " + ("primary" if st.get("id") == "P" else "secondary"), "p_unadjusted": round(st["p_bootstrap"], 4),
                                        "p_holm": None if st.get("id") == "P" else round(st["p_holm"], 4)})
                        out.append(rec)
    return out


# ------------------------------------------------------------------ overlap groups and standardization
def exclusive_groups(manifest):
    """Mutually exclusive groups of the 1,531 Official examples (hierarchical, first matching): train_overlap (any train id/content/structure flag), prior_evaluation_only,
    demonstration, duplicate_of_clean (an identical later copy of a clean schema), strict_unseen."""
    g = {}
    for k, m in manifest.items():
        f = m["flags"]
        if any(v for n, v in f.items() if n.startswith("train_")):
            g[k] = "train_overlap"
        elif any(v for n, v in f.items() if n.startswith("prior_eval")):
            g[k] = "prior_evaluation_only"
        elif f.get("demonstration_content"):
            g[k] = "demonstration"
        elif m["dup_of"]:
            g[k] = "duplicate_of_clean"
        else:
            g[k] = "strict_unseen"
    return g


def group_checks(manifest, groups):
    cnt = Counter(groups.values())
    strict = {k for k, g in groups.items() if g == "strict_unseen"}
    return [_chk("overlap groups are mutually exclusive and cover all 1,531 Official examples", sum(cnt.values()) == 1531 and len(groups) == 1531, str(dict(cnt))),
            _chk("group strict_unseen equals the frozen Strict Unseen population", strict == {k for k, m in manifest.items() if m["populations"]["strict_unseen"]}),
            _chk("train_overlap + duplicate_of_clean + demonstration + strict_unseen equals the complement of ... Training-Clean partly: Training-Clean = strict_unseen + prior_evaluation_only",
                 {k for k, g in groups.items() if g in ("strict_unseen", "prior_evaluation_only")} == {k for k, m in manifest.items() if m["populations"]["training_clean"]}),
            _chk("first-cause waterfall counts reproduced: 528 training overlap, 93 prior evaluation, 1 demonstration, 2 duplicates, 907 kept",
                 (cnt["train_overlap"], cnt["prior_evaluation_only"], cnt["demonstration"], cnt["duplicate_of_clean"], cnt["strict_unseen"]) == (528, 93, 1, 2, 907), str(dict(cnt)))]


def diff_ci_for(rows_a, rows_b, metric, b=B, seed=SEED):
    keys = sorted(rows_a)
    d = np.array([rows_a[k][metric] - rows_b[k][metric] for k in keys], dtype=float)
    est, lo, hi, _ = AJ.cluster_bootstrap(d, [rows_a[k]["content_hash"] for k in keys], b, seed)
    return est, lo, hi, d


def standardized_difference(rows_a, rows_b, metric, weights, b=B, seed=SEED):
    """Direct standardization of the paired difference (a - b) to fixed difficulty weights (dict subset -> weight, sum 1). Cluster bootstrap recomputes the per-subset
    differences in every replicate. Exploratory/descriptive. Returns (estimate, lo, hi, per-subset differences)."""
    keys = sorted(rows_a)
    d = np.array([rows_a[k][metric] - rows_b[k][metric] for k in keys], dtype=float)
    sub = np.array([SUBSETS.index(rows_a[k]["subset"]) for k in keys])
    cl = [rows_a[k]["content_hash"] for k in keys]
    uniq = {}
    for i, c in enumerate(cl):
        uniq.setdefault(c, []).append(i)
    idx = list(uniq.values())
    S = np.array([[d[i][sub[i] == s].sum() for s in range(3)] for i in idx])
    N = np.array([[float((sub[i] == s).sum()) for s in range(3)] for i in idx])
    w = np.array([weights[s] for s in SUBSETS])
    point = (S.sum(0) / N.sum(0))
    est = float((point * w).sum())
    rng = np.random.default_rng(seed)
    k = len(idx)
    reps = np.empty(b)
    for lo in range(0, b, 1000):
        hi = min(b, lo + 1000)
        pick = rng.integers(0, k, size=(hi - lo, k))
        num = S[pick].sum(1)
        den = N[pick].sum(1)
        reps[lo:hi] = (num / den * w).sum(1)
    return est, float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), {s: float(point[i]) for i, s in enumerate(SUBSETS)}


def composition_decomposition(rows_a, rows_b, rows_a2, rows_b2, metric):
    """Descriptive decomposition of (pooled diff in population 1) - (pooled diff in population 2) into a within-difficulty part and a difficulty-composition part."""
    def per(ra, rb):
        out = {}
        for s in SUBSETS:
            ks = [k for k in ra if ra[k]["subset"] == s]
            out[s] = (len(ks), float(np.mean([ra[k][metric] - rb[k][metric] for k in ks])))
        n = sum(v[0] for v in out.values())
        return out, n
    p1, n1 = per(rows_a, rows_b)
    p2, n2 = per(rows_a2, rows_b2)
    within = sum((p2[s][0] / n2) * (p1[s][1] - p2[s][1]) for s in SUBSETS)
    comp = sum((p1[s][0] / n1 - p2[s][0] / n2) * p1[s][1] for s in SUBSETS)
    tot = sum((p1[s][0] / n1) * p1[s][1] for s in SUBSETS) - sum((p2[s][0] / n2) * p2[s][1] for s in SUBSETS)
    return {"total_pp": pct(tot), "within_difficulty_pp": pct(within), "composition_pp": pct(comp), "check_sum_pp": pct(within + comp)}


# ------------------------------------------------------------------ budget / tokens
def quantiles(v, qs=(0.5, 0.9, 0.99)):
    v = np.array(v, dtype=float)
    return {f"p{int(q * 100)}": float(np.quantile(v, q)) for q in qs} | {"max": float(v.max()), "mean": float(v.mean())}


def length_stop_counts(rows, budget):
    """Inferred length-stop under three thresholds: as used by the runner (>= budget - 2), strict (>= budget), and exact (== budget). Never an engine-reported finish reason."""
    g = [r["generated_tokens"] for r in rows]
    return {"runner_rule_ge_budget_minus_2": sum(x >= budget - 2 for x in g), "ge_budget": sum(x >= budget for x in g), "eq_budget": sum(x == budget for x in g), "gt_budget": sum(x > budget for x in g), "n": len(g)}


def transition_counts(a, b, metric):
    """a = 256 row dict, b = 4096 row dict (same keys): both / gained (0->1) / lost (1->0) / neither."""
    c = Counter()
    for k in a:
        c[(int(a[k][metric]), int(b[k][metric]))] += 1
    return {"both": c[(1, 1)], "gained_with_larger_budget": c[(0, 1)], "lost_with_larger_budget": c[(1, 0)], "neither": c[(0, 0)]}
