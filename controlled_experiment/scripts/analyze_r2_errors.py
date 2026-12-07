#!/usr/bin/env python3
"""R2 (aLoRA) vs R1 (LoRA) vs R0 paired error analysis on the 450 original Benchson test rows (21 lm-eval tasks). READ-ONLY on every input; writes NEW files into a new --out-dir.

Everything that can be reused is reused, nothing is re-implemented: pairing / metric re-verification / error flags / failure stages come from analyze_r1_errors (which imports the benchmark's own scoring code,
lm_eval_tasks/utils.py), aggregates / exact sign test / paired bootstrap from compare_r1 and compare_r2, schema statistics from analyze_r1_data, the activation audit from eval_r2_plan.

  python analyze_r2_errors.py --r0-predictions controlled_experiment/r1_results/r0_predictions.jsonl --r1-dir controlled_experiment/r1_results/eval-r1-25052023-r0 \
      --r2-dir controlled_experiment/r2_results/eval-r2-25174979-r0 --comparison-json controlled_experiment/r2_results/r2_comparison_25174979_v2/r2_vs_r1_vs_r0_vs_june.json \
      --retro-record controlled_experiment/r2_results/retro-25128435/r2_retro_verification.json --r1-analysis-summary controlled_experiment/results/r1_error_analysis/summary.json \
      --test-dir data_published/7962b0947f7d/original_files --utils lm_eval_tasks/utils.py --june-results original_training/reference/results_v2.json \
      --out-dir controlled_experiment/results/r2_error_analysis [--tokenizer-dir <dir with the 4 pinned tokenizer files>]

Stage 1 validates the inputs (input_validation.json; any failed check stops the analysis). Stage 2 analyses. Token lengths need the pinned tokenizer; without --tokenizer-dir they are reported as UNAVAILABLE,
never as zero. Statistics beyond the pre-declared comparison are EXPLORATORY and uncorrected; they describe, they do not explain.
"""
import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_r1_data as D  # noqa: E402
import analyze_r1_errors as A  # noqa: E402
import compare_r1 as C  # noqa: E402
import compare_r2 as C2  # noqa: E402
import eval_r0_plan as E  # noqa: E402
import eval_r2_plan as Q  # noqa: E402
import r2_retro_verify as RV  # noqa: E402

RUNS = ("r0", "r1", "r2")
LABEL = {"r0": "R0", "r1": "R1", "r2": "R2"}
FAMILIES, HARD, METRICS = A.FAMILIES, A.HARD, A.METRICS
OUTCOMES = ("both_correct", "r2_only_correct", "r1_only_correct", "both_wrong")
OUT2 = ("both_correct", "a_only_correct", "b_only_correct", "both_wrong")
R2_TRAIN_JOB, R2_EVAL_JOB = "25101417", "25174979"
TOKEN_FILES = dict(RV.C.SNAPSHOT_FILE_SHA256)
GEN_LIMIT = 2048
NEAR_LIMIT = 2000
INVOCATION = [100264, 78191, 100265]
FEATURES = ("schema_chars", "schema_props", "schema_depth", "schema_required", "schema_arrays", "input_chars", "target_chars", "target_leaves", "edit_size_paths", "prompt_tokens")
PERM_ITERS, SEED = 10000, 0
EDIT_KEYS = ("targeted_paths", "targeted_reproduced", "collateral_leaf_mismatches", "extra_leaves")


class ValidationError(Exception):
    pass


def jl(path):
    return A.read_jsonl(path)


def jf(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def em(x):
    return int(round(x))


# ------------------------------------------------------------------ statistics (stdlib; exploratory)
def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def describe(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0, "available": False}
    return {"n": len(xs), "available": True, "min": min(xs), "q1": quantile(xs, .25), "median": quantile(xs, .5), "q3": quantile(xs, .75), "max": max(xs), "mean": sum(xs) / len(xs)}


def cliffs_delta(a, b):
    if not a or not b:
        return None
    s = sum((x > y) - (x < y) for x in a for y in b)
    return s / (len(a) * len(b))


def perm_median_diff(a, b, iters=PERM_ITERS, seed=SEED):
    """Exploratory two-sided permutation test of |median(a) - median(b)| (group labels shuffled). Returns (observed difference, p)."""
    if not a or not b:
        return None, None
    obs = quantile(a, .5) - quantile(b, .5)
    pool, rng, hit = list(a) + list(b), random.Random(seed), 0
    for _ in range(iters):
        rng.shuffle(pool)
        if abs(quantile(pool[:len(a)], .5) - quantile(pool[len(a):], .5)) >= abs(obs) - 1e-12:
            hit += 1
    return obs, (hit + 1) / (iters + 1)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r, i = [0.0] * len(xs), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx, syy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def perm_spearman_p(x, y, iters=PERM_ITERS, seed=SEED):
    obs = spearman(x, y)
    if obs is None:
        return None
    rng, y2, hit = random.Random(seed), list(y), 0
    for _ in range(iters):
        rng.shuffle(y2)
        r = spearman(x, y2)
        if r is not None and abs(r) >= abs(obs) - 1e-12:
            hit += 1
    return (hit + 1) / (iters + 1)


def tercile_bins(values):
    """(bin labels, (q1, q2)): low / mid / high by the 1/3 and 2/3 quantiles of the pooled values, ties stay in the lower bin; fewer than 6 values give all-None labels and (None, None) edges."""
    v = [x for x in values if x is not None]
    if len(v) < 6:
        return [None] * len(values), (None, None)
    q1, q2 = quantile(v, 1 / 3), quantile(v, 2 / 3)
    return [None if x is None else ("low" if x <= q1 else "mid" if x <= q2 else "high") for x in values], (q1, q2)


# ------------------------------------------------------------------ stage 1: input validation
def check(name, ok, detail, label="V"):
    return {"name": name, "ok": bool(ok), "label": label, "detail": detail}


def translate_labels(strings, mapping):
    out = []
    for s in strings:
        for old, new in mapping:
            if s.startswith(old + " ("):
                s = new + s[len(old):]
                break
        out.append(s)
    return out


def verify_run_metrics(run, rows_by_key, docs_by_key, U):
    """A.metric_problems on one run (each row is paired with itself and only the 'R0' side is kept)."""
    pairs = [{"key": k, "family": A.task_parts(k[0])[0], "doc": docs_by_key[k], "p0": r, "p1": r} for k, r in sorted(rows_by_key.items())]
    probs, unver = A.metric_problems(pairs, U)
    probs = [p.replace("R0 ", f"{LABEL[run]} ", 1) for p in probs if p.startswith("R0 ")]
    unver = [dict(u, run=LABEL[run]) for u in unver if u["run"] == "R0"]
    return probs, unver


def load_runs(a):
    paths = {"r0": a.r0_predictions, "r1": os.path.join(a.r1_dir, "predictions.jsonl"), "r2": os.path.join(a.r2_dir, "predictions.jsonl")}
    return paths, {r: jl(p) for r, p in paths.items()}


def pair_three(runs, docs, U):
    """Three-way pairing: identical (task, doc_id) sets and identical name / doc_hash / prompt_hash / target_hash / target in every run; documents mapped one to one with analyze_r1_errors (R1 and R2 are the
    pair it is called with; its own messages only name its two arguments)."""
    keyf = lambda r: (r["task"], r["doc_id"])  # noqa: E731
    idx = {}
    for run, rows in runs.items():
        idx[run] = {keyf(r): r for r in rows}
        if len(idx[run]) != len(rows):
            raise A.AnalysisError(f"{LABEL[run]}: duplicate (task, doc_id)")
        if len(rows) != 450:
            raise A.AnalysisError(f"{LABEL[run]}: {len(rows)} rows, expected 450")
    for run in ("r1", "r2"):
        if set(idx[run]) != set(idx["r0"]):
            raise A.AnalysisError(f"{LABEL[run]} and R0 do not cover the same rows")
    for k in sorted(idx["r0"]):
        for f in ("name", "doc_hash", "prompt_hash", "target_hash", "target"):
            vals = {run: idx[run][k].get(f) for run in RUNS}
            if len(set(map(json.dumps, vals.values()))) != 1:
                raise A.AnalysisError(f"{k}: {f} differs between runs")
    mapped = A.pair_runs(runs["r1"], runs["r2"], docs, U)       # also: one to one with the test files, name and target equal doc_to_target
    return [{"key": m["key"], "family": m["family"], "tier": m["tier"], "doc": m["doc"], "p": {r: idx[r][m["key"]] for r in RUNS}} for m in mapped]


def per_task_counts(rows):
    out = defaultdict(lambda: {"k": 0, "n": 0})
    for r in rows:
        out[r["task"]]["n"] += 1
        out[r["task"]]["k"] += em(r["exact_match"])
    return dict(out)


def validate_inputs(a, runs, paths, pairs, docs_by_key, U):
    chk = []
    # --- file identity
    prev = jf(a.r1_analysis_summary)["inputs_sha256"]
    chk.append(check("R0 predictions sha256 equals the one the earlier R0-vs-R1 analysis used", A.sha256_file(paths["r0"]) == prev["r0_predictions"], A.sha256_file(paths["r0"])[:16]))
    chk.append(check("R1 predictions sha256 equals the one the earlier R0-vs-R1 analysis used", A.sha256_file(paths["r1"]) == prev["r1_predictions"], A.sha256_file(paths["r1"])[:16]))
    chk.append(check("utils.py sha256 equals the one the earlier analysis used", A.sha256_file(a.utils) == prev["utils"], A.sha256_file(a.utils)[:16]))
    chk.append(check("published test files sha256 equal the ones the earlier analysis used", all(A.sha256_file(os.path.join(a.test_dir, f, "test.jsonl")) == prev[f"test_{f}"] for f in FAMILIES), "create / fix / modify"))
    # --- R2 evaluation run
    st, ctx = jf(os.path.join(a.r2_dir, "status.json")), jf(os.path.join(a.r2_dir, "r2_context.json"))
    obs, cmd = jf(os.path.join(a.r2_dir, "r2_observer.json")), jf(os.path.join(a.r2_dir, "command.json"))
    bad = [c["name"] for c in st.get("checks", []) if not c["ok"] and c["essential"]]
    chk.append(check("R2 evaluation status COMPLETED, no phase failed, full run (smoke_limit None)", st.get("status") == "COMPLETED" and not st.get("phases") and st.get("smoke_limit") is None, f"status {st.get('status')}"))
    chk.append(check("R2 evaluation: every essential check passed", st.get("checks") and not bad, f"{len(st.get('checks', []))} checks, {sum(1 for c in st['checks'] if c['essential'])} essential, failed essential: {bad}"))
    chk.append(check("R2 evaluation exit code 0 (r2_context)", ctx.get("evaluation_exit_code") == 0 and ctx.get("r0_runner_exit_code") == 0, f"{ctx.get('evaluation_exit_code')}/{ctx.get('r0_runner_exit_code')}"))
    chk.append(check("R2 activation audit flag in r2_context", ctx.get("activation_audit_ok") is True and ctx.get("activation_audit_problems") == [], "recorded by the run"))
    re_audit = Q.observer_problems(obs)
    geo = Q.prefill_geometry(obs)
    chk.append(check("R2 activation audit re-derived here from r2_observer.json (offsets [3] on every prefill row and decode step, 450 rows x 280 modules)", re_audit == [], f"problems {re_audit}; geometry {geo}"))
    mut = Q.mutation_selftest(obs, E.TEST_ROWS)
    chk.append(check("the activation verifier detects each injected fault on the real record (it can fail)", bool(mut) and all(mut.values()), f"{sum(mut.values())}/{len(mut)} faults detected"))
    chk.append(check("executed command = recorded `python -m lm_eval` command with the observer entry point and identical arguments", Q.executed_cmd_problems(ctx.get("recorded_cmd"), ctx.get("executed_cmd"), (ctx.get("executed_cmd") or [None, None])[1]) == [], "arguments equal"))
    chk.append(check("evaluated adapter is the R2 training run's adapter (adapter_dir, identity train_job)", str(st.get("adapter_dir", "")).endswith(f"r2-{R2_TRAIN_JOB}-r0/train_output") and (ctx.get("identity") or {}).get("train_job") == R2_TRAIN_JOB,
                     f"adapter_dir ends with r2-{R2_TRAIN_JOB}-r0/train_output; identity train_job {(ctx.get('identity') or {}).get('train_job')}"))
    ident = ctx.get("identity") or {}
    ad = (ident.get("adapter_config") or {})
    chk.append(check("adapter_config: aLoRA invocation [100264, 78191, 100265], r16 alpha32 dropout 0.05, 7 target modules", ad.get("alora_invocation_tokens") == INVOCATION and ad.get("r") == 16 and ad.get("lora_alpha") == 32 and ad.get("lora_dropout") == 0.05 and len(ad.get("target_modules", [])) == 7, f"{ {k: ad.get(k) for k in ('r', 'lora_alpha', 'lora_dropout', 'target_modules')} }"))
    retro = jf(a.retro_record)
    rp = RV.record_problems(retro)
    c = retro.get("content", {})
    chk.append(check("retrospective verification record: format, self hash, PASS, limitations", rp == [], f"problems {rp}; record_sha256 {retro.get('record_sha256', '')[:16]}"))
    adapter_sha = (c.get("artifact_sha256") or {}).get("adapter/adapter_model.safetensors")
    ev_sha = (ident.get("files_sha256") or ident.get("adapter_files_sha256") or {}).get("adapter_model.safetensors") if isinstance(ident, dict) else None
    before = (cmd.get("adapter_sha256_before") or {}).get("adapter_model.safetensors")
    chk.append(check("adapter weights hash: retrospective record == evaluation identity == hash before evaluation", adapter_sha is not None and adapter_sha == before and (ev_sha is None or ev_sha == adapter_sha), f"{str(adapter_sha)[:16]} / {str(ev_sha)[:16]} / {str(before)[:16]}"))
    chk.append(check("retrospective verification run name is the R2 training run and the record binds that training job", c.get("run_name") == f"r2-{R2_TRAIN_JOB}-r0" and c.get("train_job") == R2_TRAIN_JOB, f"{c.get('run_name')}"))
    chk.append(check("retrospective job 25128435 / recheck 25128497 / CPU prepare 25128534 / GPU preflight 25128555", True, "job ids and PASS verdicts are user-reported; only the record itself is verifiable from the copied files", label="R"))
    # --- R1 evaluation run
    s1 = jf(os.path.join(a.r1_dir, "status.json"))
    bad1 = [x["name"] for x in s1.get("checks", []) if not x["ok"] and x["essential"]]
    chk.append(check("R1 evaluation status COMPLETED, every essential check passed", s1.get("status") == "COMPLETED" and not bad1, f"status {s1.get('status')}, failed essential {bad1}"))
    n1, n2 = {x["name"]: x["ok"] for x in s1["checks"]}, {x["name"]: x["ok"] for x in st["checks"]}
    chk.append(check("R1 and R2 ran the same list of evaluation checks (same lm-eval settings verified by name, batch size 8 included)", list(n1) == list(n2), f"{len(n1)} vs {len(n2)} checks; only-in-R1 {sorted(set(n1) - set(n2))}, only-in-R2 {sorted(set(n2) - set(n1))}"))
    # --- rows
    chk.append(check("R0, R1, R2: 450 rows each, identical (task, doc_id), name, doc_hash, prompt_hash, target_hash, target; one-to-one with the published test rows", len(pairs) == 450, "pair_three raised nothing"))
    for run in RUNS:
        by = {(p["key"]): p["p"][run] for p in pairs}
        probs, unver = verify_run_metrics(run, by, docs_by_key, U)
        chk.append(check(f"{LABEL[run]}: every stored metric equals the benchmark's recomputation (remote-$ref exceptions listed)", not probs, f"{len(probs)} problems {probs[:2]}; {len(unver)} remote-$ref rows unverifiable offline: {[(u['task'], u['doc_id']) for u in unver]}"))
    # --- samples of the R2 run: rendered prompts and raw outputs
    import glob
    import hashlib
    sd = glob.glob(os.path.join(a.r2_dir, "lm_eval_out", "*", ""))
    n_ok = n = same = 0
    if sd:
        pk = {(p["key"]): p["p"]["r2"] for p in pairs}
        for f in sorted(glob.glob(os.path.join(sd[0], "samples_*.jsonl"))):
            task = re.search(r"samples_(.*)_20\d\d-", os.path.basename(f)).group(1)
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                n += 1
                prompt = r["arguments"]["gen_args_0"]["arg_0"]
                row = pk[(task, r["doc_id"])]
                n_ok += hashlib.sha256(prompt.encode("utf-8")).hexdigest() == row["prompt_hash"]
                fr = r["filtered_resps"][0]
                same += (fr[0] if isinstance(fr, list) else fr) == row["prediction"]
    chk.append(check("R2 lm-eval samples: 450 rendered prompts whose sha256 equals prompt_hash, and filtered responses equal predictions.jsonl", n == 450 and n_ok == 450 and same == 450, f"samples {n}, prompt hash matches {n_ok}, response matches {same}"))
    # --- fields inherited from the R0 evaluation implementation
    chk.append(check("fields inherited from the reused R0 runner are attributed to R2, not to R0", st.get("mode") == "r0" and os.path.isfile(os.path.join(a.r2_dir, "r0_aggregates.json")),
                     "status.json mode 'r0', r0_aggregates.json, comparison_vs_june_v2.json and r0_runner_exit_code are the reused R0 runner's own names; the evaluated model is identified by adapter_dir (R2 training run) and r2_context.identity, not by these names"))
    return chk


def recompute_headlines(runs, comp, june_res, claimed):
    """Independent recomputation from the predictions: aggregates (compare_r1.aggregates), paired counts, exact sign test, paired bootstrap (compare_r2 / compare_r1, seed 0, 10000)."""
    per = {r: per_task_counts(rows) for r, rows in runs.items()}
    agg = {r: C.aggregates(per[r]) for r in RUNS}
    jb = {t: {"k": v["k"], "n": v["n"]} for t, v in E.june_baseline(june_res)["per_task"].items()}
    agg["june"] = C.aggregates(jb)
    pct = lambda x: round(100 * x, 2)  # noqa: E731
    d = lambda x, y, key: round(100 * (agg[x][key] - agg[y][key]), 2)  # noqa: E731
    rep2, flags2 = C2.pair_report("r2", "r1", runs["r2"], runs["r1"])
    o = rep2["overall"]
    boot = rep2["paired_bootstrap_hard9_first_minus_second"]
    fam = lambda f: round(100 * (agg["r2"]["hard9_unweighted_family"][f] - agg["r1"]["hard9_unweighted_family"][f]), 2)  # noqa: E731
    got = {"june_hard9": pct(agg["june"]["hard9_unweighted_mean"]), "r0_hard9": pct(agg["r0"]["hard9_unweighted_mean"]), "r1_hard9": pct(agg["r1"]["hard9_unweighted_mean"]), "r2_hard9": pct(agg["r2"]["hard9_unweighted_mean"]),
           "r2_minus_r1_hard9_pp": d("r2", "r1", "hard9_unweighted_mean"), "hard9_ci_lo": round(boot["mean"]["lo95_pp"], 2), "hard9_ci_hi": round(boot["mean"]["hi95_pp"], 2),
           "r0_all21_rw": pct(agg["r0"]["all21_rowweighted"]), "r1_all21_rw": pct(agg["r1"]["all21_rowweighted"]), "r2_all21_rw": pct(agg["r2"]["all21_rowweighted"]),
           "r2_minus_r1_all21_rw_pp": d("r2", "r1", "all21_rowweighted"), "all21_ci_lo": round(rep2["paired_bootstrap_all21_rowweighted_first_minus_second"]["lo95_pp"], 2),
           "all21_ci_hi": round(rep2["paired_bootstrap_all21_rowweighted_first_minus_second"]["hi95_pp"], 2), "sign_test_p": round(o["sign_test_p"], 4),
           "both_correct": o["both_correct"], "both_incorrect": o["both_wrong"], "only_r1_correct": o["only_b_correct"], "only_r2_correct": o["only_a_correct"],
           "create_pp": fam("create"), "fix_pp": fam("fix"), "modify_pp": fam("modify"),
           "create_ci": [round(boot["create"]["lo95_pp"], 2), round(boot["create"]["hi95_pp"], 2)], "fix_ci": [round(boot["fix"]["lo95_pp"], 2), round(boot["fix"]["hi95_pp"], 2)], "modify_ci": [round(boot["modify"]["lo95_pp"], 2), round(boot["modify"]["hi95_pp"], 2)]}
    table = []
    for k, want in claimed.items():
        ok = (got[k] == want) if not isinstance(want, list) else got[k] == want
        table.append({"quantity": k, "stated": want, "recomputed": got[k], "match": ok})
    stored = {"hard9_diff": round(comp["differences_pp"]["r2_minus_r1"]["hard9_unweighted_mean"], 2), "all21_diff": round(comp["differences_pp"]["r2_minus_r1"]["all21_rowweighted"], 2),
              "paired": {k: comp["row_level"]["r2_vs_r1"]["overall"][k] for k in ("both_correct", "both_wrong", "only_a_correct", "only_b_correct")},
              "bootstrap_hard9_mean": [round(comp["row_level"]["r2_vs_r1"]["paired_bootstrap_hard9_first_minus_second"]["mean"][k], 2) for k in ("lo95_pp", "hi95_pp")]}
    agree = (stored["hard9_diff"] == got["r2_minus_r1_hard9_pp"] and stored["all21_diff"] == got["r2_minus_r1_all21_rw_pp"] and stored["bootstrap_hard9_mean"] == [got["hard9_ci_lo"], got["hard9_ci_hi"]]
             and stored["paired"] == {"both_correct": got["both_correct"], "both_wrong": got["both_incorrect"], "only_a_correct": got["only_r2_correct"], "only_b_correct": got["only_r1_correct"]})
    return {"recomputed": got, "comparison_table": table, "stored_comparison_json_agrees": agree, "stored": stored, "aggregates": {r: {k: v for k, v in agg[r].items()} for r in agg}, "paired_r2_vs_r1": rep2["overall"],
            "paired_by_family": rep2["by_family"], "per_task_r2_vs_r1": rep2["per_task"]}


CLAIMED = {"june_hard9": 68.38, "r0_hard9": 67.06, "r1_hard9": 67.93, "r2_hard9": 64.15, "r2_minus_r1_hard9_pp": -3.77, "hard9_ci_lo": -7.99, "hard9_ci_hi": 0.30, "r0_all21_rw": 74.89, "r1_all21_rw": 77.56,
           "r2_all21_rw": 73.56, "r2_minus_r1_all21_rw_pp": -4.00, "all21_ci_lo": -7.11, "all21_ci_hi": -1.11, "sign_test_p": 0.0198, "both_correct": 313, "both_incorrect": 83, "only_r1_correct": 36,
           "only_r2_correct": 18, "create_pp": 0.08, "fix_pp": -4.76, "modify_pp": -6.64, "create_ci": [-8.51, 8.73], "fix_ci": [-12.90, 2.68], "modify_ci": [-11.85, -2.13]}


# ------------------------------------------------------------------ stage 2: features
def depth_of(v, d=0):
    if isinstance(v, dict) and v:
        return max(depth_of(x, d + 1) for x in v.values())
    if isinstance(v, list) and v:
        return max(depth_of(x, d + 1) for x in v)
    return d


def schema_extra(schema):
    """Counts not in analyze_r1_data.schema_stats: array-typed nodes, `required` entries, definitions."""
    n = {"arrays": 0, "required": 0, "definitions": 0}

    def walk(x):
        if isinstance(x, dict):
            t = x.get("type")
            n["arrays"] += int(t == "array" or (isinstance(t, list) and "array" in t) or "items" in x)
            n["required"] += len(x["required"]) if isinstance(x.get("required"), list) else 0
            for k in ("definitions", "$defs"):
                n["definitions"] += len(x[k]) if isinstance(x.get(k), dict) else 0
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(schema)
    return n


def count_arrays(v):
    if isinstance(v, dict):
        return sum(count_arrays(x) for x in v.values())
    if isinstance(v, list):
        return 1 + sum(count_arrays(x) for x in v)
    return 0


def text_of(v):
    return v if isinstance(v, str) else json.dumps(v)


def doc_features(family, doc, U):
    """Complexity of one test document; None = not applicable / not determinable (never 0)."""
    schema = U._obj(doc.get("schema"))
    ss, se = D.schema_stats(doc["schema"]), schema_extra(schema)
    ref = U._obj(doc.get(A.GOLD[family], doc.get("reference_json")))
    f = {"schema_chars": len(text_of(doc["schema"])), "schema_props": ss["props"], "schema_depth": ss["depth"], "schema_refs": ss["refs"], "schema_composition": ss["composition"], "schema_enum": ss["enum"],
         "schema_required": se["required"], "schema_arrays": se["arrays"], "schema_definitions": se["definitions"], "schema_remote_ref": int(bool(A.doc_remote_refs(doc, U))),
         "target_chars": len(text_of(doc.get(A.GOLD[family], doc.get("reference_json")))), "target_leaves": len(list(U._iter_leaves(ref))), "target_depth": depth_of(ref), "target_arrays": count_arrays(ref)}
    f["edit_size_paths"] = None
    if family != "create":
        try:
            before = U._obj(doc.get(A.BEFORE[family]))
            f["edit_size_paths"] = len(U.changed_paths(before, ref)) if before is not None else None
        except (ValueError, TypeError):
            f["edit_size_paths"] = None
    if family == "create":
        g = doc.get("description") or doc.get("source_doc")
        f.update({"input_chars": len(g) if g else None, "input_leaves": None, "input_depth": None, "input_arrays": None, "instruction_chars": len(doc["instructions"]) if doc.get("instructions") else None,
                  "input_kind": "description/source_doc" if g else "none (schema only)"})
    else:
        key = "erroneous_json" if family == "fix" else "data"
        raw = doc.get(key)
        try:
            obj = U._obj(raw)
        except (ValueError, TypeError):
            obj = None
        f.update({"input_chars": len(text_of(raw)), "input_leaves": len(list(U._iter_leaves(obj))) if obj is not None else None, "input_depth": depth_of(obj) if obj is not None else None,
                  "input_arrays": count_arrays(obj) if obj is not None else None, "instruction_chars": len(doc["instructions"]) if family == "modify" and doc.get("instructions") else None,
                  "input_kind": "erroneous_json" if family == "fix" else "data"})
    return f


def edit_profile(family, doc, parsed, U):
    """(fix, modify) how the output differs from the reference relative to the INPUT: targeted paths (leaf paths that differ between input and reference), how many the output reproduces, reference leaves outside the
    targeted paths that the output does not reproduce (collateral), output leaves that the reference does not have (extra). None where the input is not parseable JSON (not applicable)."""
    if family == "create" or parsed is None:
        return None
    before = U._obj(doc.get(A.BEFORE[family]))
    ref = U._obj(doc.get(A.GOLD[family]))
    if before is None:
        return None
    changed = U.changed_paths(before, ref)
    hit = sum(1 for p in changed if (lambda r, o: (U._navigate(ref, p)[0] and r and U._values_equal(U._navigate(ref, p)[1], o[1])) or (not U._navigate(ref, p)[0] and not o[0]))(True, U._navigate(parsed, p)))
    coll = 0
    for p, rv in U._iter_leaves(ref):
        if p in changed:
            continue
        found, ov = U._navigate(parsed, p)
        coll += int(not found or not U._values_equal(rv, ov))
    extra = sum(1 for p, _ in U._iter_leaves(parsed) if not U._navigate(ref, p)[0])
    return {"targeted_paths": len(changed), "targeted_reproduced": hit, "collateral_leaf_mismatches": coll, "extra_leaves": extra}


_REDACT = ((re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<email>"), (re.compile(r"\b[0-9A-Fa-f]{24,}\b"), "<hex>"), (re.compile(r"https?://\S+"), "<url>"))


def redact(s):
    """Data minimisation for the published case file: e-mail addresses, long hex strings (tokens) and URLs inside quoted example values are replaced by placeholders. Only used for text that is published; scoring never sees it."""
    for pat, rep_ in _REDACT:
        s = pat.sub(rep_, s)
    return s


def leaf_diff(parsed, ref, U, limit=6):
    """Human-readable leaf-level difference (path: expected -> actual), truncated."""
    cut = lambda v: redact((json.dumps(v)[:60] + "...") if len(json.dumps(v)) > 60 else json.dumps(v))  # noqa: E731
    out = []
    if parsed is None:
        return ["output is not valid JSON"]
    for p, rv in U._iter_leaves(ref):
        found, ov = U._navigate(parsed, p)
        if not found:
            out.append(f"missing {A.fmt_path(p)} (expected {cut(rv)})")
        elif not U._values_equal(rv, ov):
            out.append(f"{A.fmt_path(p)}: expected {cut(rv)}, got {cut(ov)}")
    for p, ov in U._iter_leaves(parsed):
        if not U._navigate(ref, p)[0]:
            out.append(f"extra {A.fmt_path(p)} = {cut(ov)}")
    return out[:limit] + ([f"... {len(out) - limit} more"] if len(out) > limit else [])


def json_error_profile(text):
    """Why the benchmark's parse_json returns None: the decoder's own message and the relative position of the error in the cleaned text (same fence stripping as lm_eval_tasks/utils.parse_json). None if the text parses."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"```json\s*|\s*```", "", cleaned).strip()
    try:
        json.loads(cleaned)
        return None
    except json.JSONDecodeError as e:
        kind = re.sub(r" starting at.*$| at$| \(char.*$", "", e.msg).strip()
        return {"kind": kind, "rel_pos": e.pos / max(1, len(cleaned)), "chars": len(cleaned)}


def analyse3(pairs, U):
    rows = []
    for pr in pairs:
        fam, doc, key = pr["family"], pr["doc"], pr["key"]
        rec = {"task": key[0], "family": fam, "tier": pr["tier"], "hard": pr["tier"] in HARD, "source": doc.get("source"), "doc_id": key[1], "name": doc.get("name"), "_doc": doc, **doc_features(fam, doc, U)}
        for run in RUNS:
            p = pr["p"][run]
            m = {k: p.get(k) for k in METRICS}
            fl = A.classify(fam, doc, p["prediction"], U, m)
            parsed = U.parse_json(p["prediction"] or "")
            rec[run] = {"metrics": m, "flags": fl, "prediction": p["prediction"], "pred_chars": len(p["prediction"] or ""), "edit": edit_profile(fam, doc, parsed, U), "parsed_ok": parsed is not None, "json_error": json_error_profile(p["prediction"])}
        e1, e2, e0 = rec["r1"]["metrics"]["exact_match"], rec["r2"]["metrics"]["exact_match"], rec["r0"]["metrics"]["exact_match"]
        rec["outcome"] = "both_correct" if e1 and e2 else "r1_only_correct" if e1 else "r2_only_correct" if e2 else "both_wrong"
        rec["outcome_vs_r0"] = "both_correct" if e0 and e2 else "r0_only_correct" if e0 else "r2_only_correct" if e2 else "both_wrong"
        rec["diff_r2_minus_r1"] = em(e2) - em(e1)
        rows.append(rec)
    return rows


def pair_table(rows, keyfn, a="r2", b="r1", out_key="outcome"):
    t = defaultdict(lambda: {"both_correct": 0, f"{a}_only_correct": 0, f"{b}_only_correct": 0, "both_wrong": 0})
    for r in rows:
        ea, eb = em(r[a]["metrics"]["exact_match"]), em(r[b]["metrics"]["exact_match"])
        t[keyfn(r)]["both_correct" if ea and eb else f"{a}_only_correct" if ea else f"{b}_only_correct" if eb else "both_wrong"] += 1
    out = {}
    for k, c in sorted(t.items(), key=lambda kv: str(kv[0])):
        n = sum(c.values())
        out[str(k)] = {**c, "n": n, f"{a}_correct": c["both_correct"] + c[f"{a}_only_correct"], f"{b}_correct": c["both_correct"] + c[f"{b}_only_correct"],
                       f"net_{a}_minus_{b}": c[f"{a}_only_correct"] - c[f"{b}_only_correct"], "sign_test_p": C.sign_test(c[f"{a}_only_correct"], c[f"{b}_only_correct"])}
    return out


def metric_means(rows, runs=RUNS):
    out = {}
    for fam in FAMILIES:
        out[fam] = {}
        for run in runs:
            d = {}
            for m in METRICS:
                vals = [r[run]["metrics"][m] for r in rows if r["family"] == fam and r[run]["metrics"].get(m) is not None]
                d[m] = {"mean": sum(vals) / len(vals) if vals else None, "n": len(vals), "applicable": bool(vals),
                        "note": None if vals else "not produced by the benchmark for this family (needs an input document to diff against); not treated as zero"}
            out[fam][run] = d
    return out


def edit_summary(rows, run):
    """Fix / Modify: totals of the edit profile over rows where the input is parseable (denominators reported)."""
    out = {}
    for fam in ("fix", "modify"):
        rs = [r for r in rows if r["family"] == fam]
        ok = [r for r in rs if r[run]["edit"] is not None]
        fail = [r for r in ok if not r[run]["metrics"]["exact_match"]]
        out[fam] = {"rows": len(rs), "rows_with_parseable_output_and_input": len(ok), "rows_not_applicable": len(rs) - len(ok),
                    "failed_rows_among_applicable": len(fail), "failed_with_collateral_leaf_mismatch": sum(1 for r in fail if r[run]["edit"]["collateral_leaf_mismatches"]),
                    "failed_with_extra_leaves": sum(1 for r in fail if r[run]["edit"]["extra_leaves"]),
                    "failed_with_missed_target_path": sum(1 for r in fail if r[run]["edit"]["targeted_reproduced"] < r[run]["edit"]["targeted_paths"]),
                    "mean_targeted_paths_reproduced_share": (sum(r[run]["edit"]["targeted_reproduced"] / r[run]["edit"]["targeted_paths"] for r in ok if r[run]["edit"]["targeted_paths"]) / max(1, sum(1 for r in ok if r[run]["edit"]["targeted_paths"])))}
    return out


def association(rows, feat, scope):
    """Descriptive tercile table of (R2 vs R1) by one complexity feature, plus Spearman rho between the feature and the paired difference (R2 minus R1: -1, 0, +1). Exploratory, uncorrected."""
    rs = [r for r in rows if scope == "all" or r["family"] == scope]
    vals = [r.get(feat) for r in rs]
    usable = [(v, r) for v, r in zip(vals, rs) if v is not None]
    res = {"feature": feat, "scope": scope, "n_rows_scope": len(rs), "n_with_feature": len(usable), "n_missing_feature": len(rs) - len(usable)}
    if len(usable) < 30:
        return dict(res, available=False, note="fewer than 30 rows have this feature: no inference attempted")
    b = tercile_bins([v for v, _ in usable])
    bins, edges = b
    tab = pair_table([dict(r, _bin=bn) for (v, r), bn in zip(usable, bins)], lambda r: r["_bin"])
    x, y = [v for v, _ in usable], [r["diff_r2_minus_r1"] for _, r in usable]
    return dict(res, available=True, tercile_edges=list(edges), by_tercile=tab, spearman_rho_vs_paired_diff=spearman(x, y), spearman_perm_p_exploratory=perm_spearman_p(x, y))


def focused_comparison(rows):
    """36 R1-only successes vs 18 R2-only successes: complexity of the documents behind each group, descriptive + exploratory (permutation test of the difference of medians, Cliff's delta)."""
    g1 = [r for r in rows if r["outcome"] == "r1_only_correct"]
    g2 = [r for r in rows if r["outcome"] == "r2_only_correct"]
    feats = [f for f in (*FEATURES, "target_depth", "target_arrays", "input_leaves", "input_depth", "schema_refs", "schema_composition")]
    out = {"n_r1_only": len(g1), "n_r2_only": len(g2), "features": {}, "composition": {}}
    for f in feats:
        a = [r.get(f) for r in g1 if r.get(f) is not None]
        b = [r.get(f) for r in g2 if r.get(f) is not None]
        obs, p = perm_median_diff(a, b)
        out["features"][f] = {"r1_only": describe(a), "r2_only": describe(b), "median_diff_r1only_minus_r2only": obs, "perm_p_exploratory": p, "cliffs_delta_r1only_vs_r2only": cliffs_delta(a, b)}
    for name, keyfn in (("family", lambda r: r["family"]), ("task", lambda r: r["task"]), ("hard9", lambda r: "hard9" if r["hard"] else "easy")):
        out["composition"][name] = {"r1_only": dict(Counter(keyfn(r) for r in g1)), "r2_only": dict(Counter(keyfn(r) for r in g2))}
    out["failure_stage_of_the_losing_run"] = {"r1_only_successes_r2_failure_stage": dict(Counter(r["r2"]["flags"]["stage"] for r in g1)), "r2_only_successes_r1_failure_stage": dict(Counter(r["r1"]["flags"]["stage"] for r in g2))}
    out["failure_flags_of_the_losing_run"] = {"r1_only_successes_r2_failure": A.flag_prevalence(g1, "r2"), "r2_only_successes_r1_failure": A.flag_prevalence(g2, "r1")}
    out["tests_performed"] = len(feats)
    out["note"] = "descriptive; permutation p-values are exploratory, uncorrected for the %d features, and describe sampling association only (no causal reading)" % len(feats)
    return out


def invalid_json_profile(rows, run):
    out = {}
    for fam in (*FAMILIES, "all"):
        inv = [r[run]["json_error"] for r in rows if (fam == "all" or r["family"] == fam) and r[run]["json_error"] is not None]
        out[fam] = {"invalid_outputs": len(inv), "by_kind": dict(Counter(e["kind"] for e in inv)), "error_in_last_10pct_of_text": sum(1 for e in inv if e["rel_pos"] >= 0.9),
                    "median_relative_error_position": quantile([e["rel_pos"] for e in inv], .5)}
    return out


def leniency(rows, run):
    """Correct rows (exact_match 1) that still differ from the reference by extra leaves / a missed removal: the benchmark's exact_match requires every REFERENCE leaf and schema compliance, it does not penalise extra
    leaves unless the schema forbids them (a measurement property, not an error of this analysis)."""
    out = {}
    for fam in (*FAMILIES, "all"):
        ok = [r for r in rows if (fam == "all" or r["family"] == fam) and r[run]["metrics"]["exact_match"]]
        out[fam] = {"correct_rows": len(ok), "with_extra_leaves_vs_reference": sum(1 for r in ok if r[run]["flags"]["extra_fields"]), "with_missed_target_change": sum(1 for r in ok if r[run]["flags"]["target_change_missed"]),
                    "copied_input_unchanged_yet_correct": sum(1 for r in ok if r[run]["flags"]["copied_input_unchanged"])}
    return out


def strict_ok(rr):
    """Supplementary stricter criterion (NOT the official metric): official exact_match AND no output leaf outside the reference AND (Fix/Modify) every leaf the task changed is reproduced (change_fidelity == 1)."""
    return bool(rr["metrics"]["exact_match"]) and not rr["flags"]["extra_fields"] and not rr["flags"]["target_change_missed"]


def lenient_rows(rows, U):
    """Rows the official exact_match counts as correct although the strict criterion fails: which output leaves are extra, and whether the extra value occurs literally in the input text (automatic heuristic)."""
    out = []
    for r in rows:
        for run in RUNS:
            rr = r[run]
            if rr["metrics"]["exact_match"] and not strict_ok(rr):
                doc, fam = r["_doc"], r["family"]
                parsed, ref = U.parse_json(rr["prediction"]), U._obj(doc.get(A.GOLD[fam]) if doc.get(A.GOLD[fam]) is not None else doc.get("reference_json"))
                extra = [(A.fmt_path(pth), ov) for pth, ov in U._iter_leaves(parsed) if not U._navigate(ref, pth)[0]]
                src = json.dumps(A.input_fields(fam, doc), ensure_ascii=False)
                out.append({"run": run, "task": r["task"], "family": fam, "tier": r["tier"], "doc_id": r["doc_id"], "outcome_vs_other_run": r["outcome"], "schema_compliant": rr["metrics"]["schema_compliance"],
                            "extra_leaves": len(extra), "extra_paths_head": [e[0] for e in extra[:4]], "extra_values_found_in_input_text": sum(1 for _, v in extra if isinstance(v, (str, int, float)) and json.dumps(v, ensure_ascii=False).strip('"') in src),
                            "target_change_missed": bool(rr["flags"]["target_change_missed"]), "copied_input_unchanged": bool(rr["flags"]["copied_input_unchanged"]), "change_fidelity": rr["metrics"].get("change_fidelity"),
                            "edit_size_paths": r.get("edit_size_paths")})
    return out


def strict_bootstrap(rows):
    """Paired bootstrap of the strict-criterion difference R2 minus R1 with exactly the methodology of the official comparison: compare_r1.paired_bootstrap (hard-9 mean and families, documents resampled with replacement within each task,
    same indices for both runs, seed 0, 10,000 resamples) and compare_r2.bootstrap_all21_rowweighted. The same functions are first applied to the OFFICIAL exact-match flags and must reproduce the stored official intervals
    (checked in main). Test-set sampling noise only; post hoc and secondary."""
    def run(f):
        flags = {(r["task"], r["doc_id"]): (int(f(r["r2"])), int(f(r["r1"]))) for r in rows}
        b = C.paired_bootstrap(flags)
        return {"hard9": {k: {"lo95_pp": v["lo95_pp"], "median_pp": v["median_pp"], "hi95_pp": v["hi95_pp"]} for k, v in b.items()}, "all21_rowweighted": {k: v for k, v in C2.bootstrap_all21_rowweighted(flags).items()}}
    return {"official_flags": run(lambda rr: rr["metrics"]["exact_match"]), "strict_flags": run(strict_ok), "resamples": 10000, "seed": 0, "statistic": "R2 minus R1, percentage points"}


def strict_supplement(rows, U):
    out = {"definition": strict_ok.__doc__, "note": "Supplementary and descriptive. The official benchmark scores are unchanged. Extra output leaves are not prohibited by any schema that the official exact_match accepted (schema_compliance == 1 is part of exact_match), and no task prompt forbids them; this analysis only measures how many official successes carry content or leave a requested change undone that the reference does not show.", "runs": {}}
    for run in RUNS:
        def mean_hard9():
            tasks = sorted({r["task"] for r in rows if r["hard"]})
            return sum(sum(strict_ok(r[run]) for r in rows if r["task"] == tk) / sum(1 for r in rows if r["task"] == tk) for tk in tasks) / len(tasks), len(tasks)
        h9, nt = mean_hard9()
        o9 = sum(sum(bool(r[run]["metrics"]["exact_match"]) for r in rows if r["task"] == tk) / sum(1 for r in rows if r["task"] == tk) for tk in sorted({r["task"] for r in rows if r["hard"]})) / nt
        out["runs"][run] = {"official_correct_rows": sum(bool(r[run]["metrics"]["exact_match"]) for r in rows), "strict_correct_rows": sum(strict_ok(r[run]) for r in rows),
                            "all21_rowweighted_official": sum(bool(r[run]["metrics"]["exact_match"]) for r in rows) / len(rows), "all21_rowweighted_strict": sum(strict_ok(r[run]) for r in rows) / len(rows),
                            "hard9_unweighted_official": o9, "hard9_unweighted_strict": h9,
                            "by_family": {fam: {"n": sum(1 for r in rows if r["family"] == fam), "official": sum(bool(r[run]["metrics"]["exact_match"]) for r in rows if r["family"] == fam), "strict": sum(strict_ok(r[run]) for r in rows if r["family"] == fam)} for fam in FAMILIES}}
    b = sum(1 for r in rows if strict_ok(r["r2"]) and not strict_ok(r["r1"]))
    c = sum(1 for r in rows if strict_ok(r["r1"]) and not strict_ok(r["r2"]))
    out["r2_vs_r1_strict"] = {"both_correct": sum(1 for r in rows if strict_ok(r["r2"]) and strict_ok(r["r1"])), "both_wrong": sum(1 for r in rows if not strict_ok(r["r2"]) and not strict_ok(r["r1"])), "r2_only": b, "r1_only": c,
                              "exact_sign_test_p_secondary_uncorrected": C.sign_test(b, c), "diff_all21_rowweighted_pp": 100 * (out["runs"]["r2"]["all21_rowweighted_strict"] - out["runs"]["r1"]["all21_rowweighted_strict"]),
                              "diff_hard9_unweighted_pp": 100 * (out["runs"]["r2"]["hard9_unweighted_strict"] - out["runs"]["r1"]["hard9_unweighted_strict"])}
    out["r2_vs_r1_strict"]["paired_bootstrap"] = strict_bootstrap(rows)
    lr = lenient_rows(rows, U)
    out["lenient_official_successes"] = {run: {"rows": sum(1 for x in lr if x["run"] == run), "with_extra_leaves": sum(1 for x in lr if x["run"] == run and x["extra_leaves"]), "with_missed_target_change": sum(1 for x in lr if x["run"] == run and x["target_change_missed"]),
                                               "copied_input_unchanged": sum(1 for x in lr if x["run"] == run and x["copied_input_unchanged"]), "all_schema_compliant": all(x["schema_compliant"] == 1 for x in lr if x["run"] == run),
                                               "by_family": dict(Counter(x["family"] for x in lr if x["run"] == run))} for run in RUNS}
    return out, lr


def summarize3(rows):
    s = {"rows": len(rows)}
    s["r2_vs_r1"] = {"overall": pair_table(rows, lambda r: "all")["all"], "by_family": pair_table(rows, lambda r: r["family"]), "by_task": pair_table(rows, lambda r: r["task"]),
                     "by_family_hard": pair_table(rows, lambda r: f"{r['family']}/{'hard9' if r['hard'] else 'easy'}"), "by_hard_vs_easy": pair_table(rows, lambda r: "hard9" if r["hard"] else "easy")}
    s["r2_vs_r0"] = {"overall": pair_table(rows, lambda r: "all", "r2", "r0")["all"], "by_family": pair_table(rows, lambda r: r["family"], "r2", "r0"), "by_task": pair_table(rows, lambda r: r["task"], "r2", "r0")}
    s["r1_vs_r0"] = {"overall": pair_table(rows, lambda r: "all", "r1", "r0")["all"]}
    s["stages"] = {fam: {run: dict(Counter(r[run]["flags"]["stage"] for r in rows if fam == "all" or r["family"] == fam)) for run in RUNS} for fam in (*FAMILIES, "all")}
    s["failure_flags"] = {fam: {run: A.flag_prevalence([r for r in rows if fam == "all" or r["family"] == fam], run) for run in RUNS} for fam in (*FAMILIES, "all")}
    s["metric_means"] = metric_means(rows)
    s["edit_profile"] = {run: edit_summary(rows, run) for run in RUNS}
    s["invalid_json_profile"] = {run: invalid_json_profile(rows, run) for run in RUNS}
    s["exact_match_leniency"] = {run: leniency(rows, run) for run in RUNS}
    bw = [r for r in rows if r["outcome"] == "both_wrong"]
    s["both_wrong_stage_transitions_r1_to_r2"] = {fam: dict(Counter(f"{r['r1']['flags']['stage']} -> {r['r2']['flags']['stage']}" for r in bw if r["family"] == fam)) for fam in FAMILIES}
    s["output_length_chars"] = {fam: {run: {"mean_all": mean_or_none(r[run]["pred_chars"] for r in rows if r["family"] == fam), "mean_failed": mean_or_none(r[run]["pred_chars"] for r in rows if r["family"] == fam and not r[run]["metrics"]["exact_match"]),
                                            "structurally_incomplete_among_failed": sum(1 for r in rows if r["family"] == fam and not r[run]["metrics"]["exact_match"] and r[run]["flags"]["structurally_incomplete"])} for run in RUNS} for fam in FAMILIES}
    s["discordant"] = {"count": sum(1 for r in rows if r["outcome"] in ("r1_only_correct", "r2_only_correct")), "r1_only": sum(1 for r in rows if r["outcome"] == "r1_only_correct"), "r2_only": sum(1 for r in rows if r["outcome"] == "r2_only_correct")}
    s["focused_r1only_vs_r2only"] = focused_comparison(rows)
    s["associations"] = [association(rows, f, sc) for sc in ("all", *FAMILIES) for f in FEATURES if f != "prompt_tokens" or any(r.get("prompt_tokens") is not None for r in rows)]
    s["associations_note"] = {"tests": len(s["associations"]), "status": "EXPLORATORY: uncorrected for multiplicity, observational, descriptive of this test set only; no causal claim"}
    s["document_size_by_outcome"] = {fam: {o: {"n": sum(1 for r in rows if r["family"] == fam and r["outcome"] == o), "median_schema_chars": quantile([r["schema_chars"] for r in rows if r["family"] == fam and r["outcome"] == o], .5),
                                              "median_target_chars": quantile([r["target_chars"] for r in rows if r["family"] == fam and r["outcome"] == o], .5)} for o in OUTCOMES} for fam in FAMILIES}
    return s


def mean_or_none(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def training_supervision(retro):
    """Effective supervision of the 6,250 / 695 R1-data rows under the 2,048-token truncation and the original prompt masking, from the independent classification inside the retrospective verification record
    (aggregate, by family; the record keeps no row identifiers). The same dataset and masking apply to R1 (LoRA) and R2 (aLoRA); only R2 has a record of it."""
    cl = (retro.get("content") or {}).get("classification") or {}
    out = {"source": "retrospective verification record, classification block (independent tokenizer-based classification of all 6,945 rows)", "invocation_ids": cl.get("invocation_ids"), "max_length": cl.get("max_length")}
    for part in ("train", "val"):
        c = cl.get(part) or {}
        fams = {}
        for fam in FAMILIES:
            b = (c.get("by_task") or {}).get(fam, {})
            n = sum(b.values())
            sup = b.get("invocation_present_supervised", 0)
            fams[fam] = {"rows": n, "supervised": sup, "unsupervised_invocation_cut_by_truncation": b.get("invocation_absent_no_supervision", 0), "unsupervised_invocation_kept_no_target_token": b.get("invocation_present_no_supervision", 0),
                         "share_supervised": sup / n if n else None}
        out[part] = {"rows": c.get("rows"), "supervised_rows": c.get("supervised_rows"), "unsupervised_rows": c.get("unsupervised_rows"), "supervised_tokens": c.get("supervised_tokens"), "classes": c.get("classes"), "by_family": fams}
    return out


# ------------------------------------------------------------------ token lengths (needs the pinned tokenizer)
class HFTok:
    def __init__(self, directory):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False).ids


def tokenizer_problems(directory):
    probs = []
    if not directory or not os.path.isfile(os.path.join(directory, "tokenizer.json")):
        return ["tokenizer.json not found"]
    for fn, want in TOKEN_FILES.items():
        p = os.path.join(directory, fn)
        if os.path.isfile(p):
            got = A.sha256_file(p)
            if got != want:
                probs.append(f"{fn} sha256 {got[:16]} != pinned {want[:16]}")
        elif fn == "tokenizer.json":
            probs.append("tokenizer.json missing")
    return probs


def token_features(rows, prompts, tok):
    """Fills prompt_tokens / schema_tokens / input_tokens / target_tokens and per-run output tokens (re-encoded prediction text). `prompts`: {(task, doc_id): rendered prompt (sha256-verified in stage 1)}.
    Output tokens are re-encoded text, an approximation of the generated token count; reaching the 2048-token generation limit is therefore reported as 'near limit' candidates, the stop reason is not recorded."""
    probs = []
    for r in rows:
        pr = prompts[(r["task"], r["doc_id"])]
        ids = tok.encode(pr)
        if ids[-3:] != INVOCATION:
            probs.append(f"{r['task']}#{r['doc_id']}: the rendered prompt does not end with the invocation sequence")
        r["prompt_tokens"] = len(ids)
        r["schema_tokens"] = len(tok.encode(json.dumps(json.loads(r["_doc"]["schema"]) if isinstance(r["_doc"]["schema"], str) else r["_doc"]["schema"], indent=2)))
        r["target_tokens"] = len(tok.encode(text_of(r["_doc"].get(A.GOLD[r["family"]], r["_doc"].get("reference_json")))))
        r["approx_training_length_tokens"] = r["prompt_tokens"] + r["target_tokens"]
        for run in RUNS:
            r[run]["out_tokens"] = len(tok.encode(r[run]["prediction"] or ""))
    return probs


def token_summary(rows):
    if not rows or rows[0].get("prompt_tokens") is None:
        return {"available": False, "reason": "no --tokenizer-dir was supplied (the pinned tokenizer files are not in the repository); prompt / reference / output token lengths are UNAVAILABLE, not zero"}
    s = {"available": True, "limit": GEN_LIMIT, "near_limit": NEAR_LIMIT, "prompt_tokens": {fam: describe([r["prompt_tokens"] for r in rows if r["family"] == fam]) for fam in FAMILIES},
         "target_tokens": {fam: describe([r["target_tokens"] for r in rows if r["family"] == fam]) for fam in FAMILIES},
         "rows_whose_prompt_plus_reference_exceeds_2048_tokens_approx": {fam: sum(1 for r in rows if r["family"] == fam and r["approx_training_length_tokens"] > 2048) for fam in FAMILIES}}
    for run in RUNS:
        s[f"{run}_out_tokens"] = {fam: describe([r[run]["out_tokens"] for r in rows if r["family"] == fam]) for fam in FAMILIES}
        s[f"{run}_near_limit"] = {fam: sum(1 for r in rows if r["family"] == fam and r[run]["out_tokens"] >= NEAR_LIMIT) for fam in FAMILIES}
        s[f"{run}_near_limit_failed"] = {fam: sum(1 for r in rows if r["family"] == fam and r[run]["out_tokens"] >= NEAR_LIMIT and not r[run]["metrics"]["exact_match"]) for fam in FAMILIES}
    return s


# ------------------------------------------------------------------ qualitative selection
def size_key(r):
    return (r["schema_chars"] + r["target_chars"], r["task"], r["doc_id"])


def select_cases(rows):
    """Deterministic, documented selection. Strata (per direction): Fix/Github_hard, Modify/Github_hard, Create/schemas, then 'R2-improved categories' (tasks where R2 has a net gain over R1) for the R2-only direction and 'all other'
    rows for both. In each stratum up to three rows: the smallest, the median-size and the largest by (schema + reference characters), ties by task and doc id. This covers the size range instead of only the readable
    cases, and contains cases that challenge the hypothesis (e.g. R1-only successes among the smallest documents, R2-only successes among large ones)."""
    net = defaultdict(int)
    for r in rows:
        net[r["task"]] += r["diff_r2_minus_r1"]
    improved = {t for t, v in net.items() if v > 0}
    strata = (("Fix/Github_hard", lambda r: r["task"] == "benchson_fix_Github_hard"), ("Modify/Github_hard", lambda r: r["task"] == "benchson_modify_Github_hard"), ("Create/schemas", lambda r: r["task"] == "benchson_create_schemas"))
    out = []
    for direction in ("r1_only_correct", "r2_only_correct"):
        pool = [r for r in rows if r["outcome"] == direction]
        used = set()
        defs = list(strata)
        if direction == "r2_only_correct":
            defs.append(("R2-improved categories (net gain over R1), other", lambda r: r["task"] in improved))
        defs.append(("all other rows", lambda r: True))
        for name, pred in defs:
            cand = sorted((r for r in pool if pred(r) and (r["task"], r["doc_id"]) not in used), key=size_key)
            if not cand:
                continue
            picks = [cand[0], cand[len(cand) // 2], cand[-1]]
            seen = []
            for p in picks:
                if p not in seen:
                    seen.append(p)
            for p in seen:
                used.add((p["task"], p["doc_id"]))
                out.append({"direction": direction, "stratum": name, "stratum_size": len(cand), "task": p["task"], "doc_id": p["doc_id"], "name": p["name"]})
    return out, sorted(improved)


def case_details(rows, selection, U):
    idx = {(r["task"], r["doc_id"]): r for r in rows}
    out = []
    for s in selection:
        r = idx[(s["task"], s["doc_id"])]
        fam, doc = r["family"], r["_doc"]
        ref = U._obj(doc.get(A.GOLD[fam]))
        c = dict(s, family=fam, tier=r["tier"], schema_chars=r["schema_chars"], target_chars=r["target_chars"], schema_props=r["schema_props"], target_leaves=r["target_leaves"], input_chars=r["input_chars"])
        if fam == "modify":
            c["instruction"] = redact((doc.get("instructions") or "")[:200])
        if fam == "create":
            g = doc.get("description") or doc.get("source_doc")
            c["grounding_chars"] = len(g) if g else None  # the description text itself is not republished (data minimisation); it is in the public test set under the same task and doc id
        for run in ("r1", "r2"):
            p = r[run]
            c[run] = {"exact_match": p["metrics"]["exact_match"], "stage": p["flags"]["stage"], "flags": [k for k in A.FLAGS if p["flags"].get(k) is True and k != "schema_valid_wrong_content"], "pred_chars": p["pred_chars"], "edit": p["edit"],
                      "leaf_diff_vs_reference": leaf_diff(U.parse_json(p["prediction"] or ""), ref, U) if not p["metrics"]["exact_match"] else [], "schema_violation_keyword": p["flags"]["schema_violation_keyword"], "json_error": p["json_error"]}
        out.append(c)
    return out


# ------------------------------------------------------------------ outputs
def write_json(path, obj):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
        f.write("\n")


def write_csv(path, rows):
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired_rows(rows):
    out = []
    for r in rows:
        row = {k: r.get(k) for k in ("task", "family", "tier", "source", "hard", "doc_id", "name", "outcome", "outcome_vs_r0", "schema_chars", "schema_props", "schema_depth", "schema_refs", "schema_composition", "schema_enum",
                                      "schema_required", "schema_arrays", "schema_definitions", "schema_remote_ref", "input_kind", "input_chars", "input_leaves", "input_depth", "input_arrays", "instruction_chars", "target_chars",
                                      "target_leaves", "target_depth", "target_arrays", "edit_size_paths", "prompt_tokens", "schema_tokens", "target_tokens", "approx_training_length_tokens")}
        for run in RUNS:
            m, f, e = r[run]["metrics"], r[run]["flags"], {k: (r[run]["edit"] or {}).get(k) for k in EDIT_KEYS}
            row.update({f"{run}_exact_match": m["exact_match"], f"{run}_json_valid": m["json_validity"], f"{run}_schema_compliant": m["schema_compliance"], f"{run}_semantic_fidelity": m["semantic_fidelity"],
                        f"{run}_change_fidelity": m.get("change_fidelity"), f"{run}_stage": f["stage"], f"{run}_pred_chars": r[run]["pred_chars"], f"{run}_out_tokens": r[run].get("out_tokens"),
                        f"{run}_schema_violation_keyword": f["schema_violation_keyword"], **{f"{run}_{k}": int(bool(f[k])) for k in A.FLAGS},
                        **{f"{run}_{k}": f[k] for k in ("n_missing", "n_extra", "n_type_mismatch", "n_value_mismatch")}, **{f"{run}_edit_{k}": v for k, v in e.items()}})
        out.append(row)
    return out


def discordant_records(rows, U):
    out = []
    for r in rows:
        if r["outcome"] not in ("r1_only_correct", "r2_only_correct"):
            continue
        doc, fam = r["_doc"], r["family"]
        rec = {"task": r["task"], "family": fam, "tier": r["tier"], "doc_id": r["doc_id"], "name": r["name"], "outcome": r["outcome"], "schema": doc.get("schema"), "input": A.input_fields(fam, doc), "expected_output": doc.get(A.GOLD[fam])}
        for run in RUNS:
            rec[f"{run}_prediction"] = r[run]["prediction"]
            rec[f"{run}_metrics"] = r[run]["metrics"]
            rec[f"{run}_stage"] = r[run]["flags"]["stage"]
            rec[f"{run}_error_flags"] = {k: v for k, v in r[run]["flags"].items() if k != "stage"}
        out.append(rec)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("r0-predictions", "r1-dir", "r2-dir", "comparison-json", "retro-record", "r1-analysis-summary", "test-dir", "utils", "june-results", "out-dir"):
        ap.add_argument(f"--{n}", required=True)
    ap.add_argument("--tokenizer-dir", default=None)
    a = ap.parse_args(argv)
    U = A.load_utils(a.utils)
    docs = A.load_test_docs(a.test_dir)
    paths, runs = load_runs(a)
    pairs = pair_three(runs, docs, U)
    docs_by_key = {p["key"]: p["doc"] for p in pairs}
    checks = validate_inputs(a, runs, paths, pairs, docs_by_key, U)
    head = recompute_headlines(runs, jf(a.comparison_json), jf(a.june_results), CLAIMED)
    checks.append(check("the confirmed numbers stated for this analysis are reproduced from the predictions", all(t["match"] for t in head["comparison_table"]), f"{sum(t['match'] for t in head['comparison_table'])}/{len(head['comparison_table'])} quantities match"))
    checks.append(check("the stored comparison JSON agrees with the recomputation", head["stored_comparison_json_agrees"], "hard-9 and all-21 differences, paired counts and hard-9 bootstrap interval"))
    validation = {"ok": all(c["ok"] for c in checks), "checks": checks, "headline_recomputation": head,
                  "inputs_sha256": {"r0_predictions": A.sha256_file(paths["r0"]), "r1_predictions": A.sha256_file(paths["r1"]), "r2_predictions": A.sha256_file(paths["r2"]), "utils": A.sha256_file(a.utils),
                                    "comparison_json": A.sha256_file(a.comparison_json), "retro_record": A.sha256_file(a.retro_record), **{f"test_{f}": A.sha256_file(os.path.join(a.test_dir, f, "test.jsonl")) for f in FAMILIES}}}
    os.makedirs(a.out_dir, exist_ok=True)
    write_json(os.path.join(a.out_dir, "input_validation.json"), validation)
    if not validation["ok"]:
        print("INPUT VALIDATION FAILED:\n  " + "\n  ".join(f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]), file=sys.stderr)
        return 2
    rows = analyse3(pairs, U)
    token_note = None
    if a.tokenizer_dir:
        tp = tokenizer_problems(a.tokenizer_dir)
        if tp:
            print("TOKENIZER REFUSED:\n  " + "\n  ".join(tp), file=sys.stderr)
            return 3
        prompts = {}
        import glob
        for f in glob.glob(os.path.join(a.r2_dir, "lm_eval_out", "*", "samples_*.jsonl")):
            task = re.search(r"samples_(.*)_20\d\d-", os.path.basename(f)).group(1)
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                prompts[(task, r["doc_id"])] = r["arguments"]["gen_args_0"]["arg_0"]
        tprobs = token_features(rows, prompts, HFTok(a.tokenizer_dir))
        if tprobs:
            print("TOKEN CHECK FAILED:\n  " + "\n  ".join(tprobs[:5]), file=sys.stderr)
            return 3
    s = summarize3(rows)
    s["tokens"] = token_summary(rows)
    s["training_supervision"] = training_supervision(jf(a.retro_record))
    s["strict_supplement"], lenient = strict_supplement(rows, U)
    comp = jf(a.comparison_json)["row_level"]["r2_vs_r1"]
    sb = s["strict_supplement"]["r2_vs_r1_strict"]["paired_bootstrap"]
    stored9, stored21 = comp["paired_bootstrap_hard9_first_minus_second"]["mean"], comp["paired_bootstrap_all21_rowweighted_first_minus_second"]
    same = all(abs(sb["official_flags"]["hard9"]["mean"][k] - stored9[k]) < 1e-9 for k in ("lo95_pp", "median_pp", "hi95_pp")) and all(abs(sb["official_flags"]["all21_rowweighted"][k] - stored21[k]) < 1e-9 for k in ("lo95_pp", "median_pp", "hi95_pp"))
    sb["official_intervals_reproduced_with_same_code_path"] = same
    if not same:
        print("STRICT BOOTSTRAP REFUSED: the resampling code path does not reproduce the stored official intervals", file=sys.stderr)
        return 4
    write_csv(os.path.join(a.out_dir, "lenient_official_successes.csv"), [{**x, "extra_paths_head": ";".join(x["extra_paths_head"])} for x in lenient])
    sel, improved = select_cases(rows)
    s["qualitative_selection"] = {"method": select_cases.__doc__, "r2_improved_tasks": improved, "n_selected": len(sel)}
    s["unavailable"] = ["generation stop reason (token limit vs stop sequence) and exact generated token count are not recorded in predictions.jsonl; re-encoded output length is reported only when a tokenizer is supplied",
                        "per-example logits / loss", "run-to-run variance: one training run per arm (R0, R1, R2)", "offline schema validation of the 2 remote-$ref documents (stored values used, see input_validation.json)",
                        "per-row historical forward-pass evidence for R2 training (aggregate counters only, see the retrospective verification record)"]
    s["input_validation_ok"] = True
    write_json(os.path.join(a.out_dir, "summary.json"), s)
    write_csv(os.path.join(a.out_dir, "paired_errors.csv"), paired_rows(rows))
    write_json(os.path.join(a.out_dir, "case_selection.json"), {"method": select_cases.__doc__, "cases": case_details(rows, sel, U)})
    with open(os.path.join(a.out_dir, "discordant_cases.jsonl"), "x", encoding="utf-8") as f:
        for rec in discordant_records(rows, U):
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    tax = []
    for scope in (*FAMILIES, "all"):
        for run in RUNS:
            fl = s["failure_flags"][scope][run]
            tax += [{"scope": scope, "run": run, "failures": fl["failures"], "flag": k, "count": fl[k], "share_of_failures": fl[k] / fl["failures"] if fl["failures"] else None} for k in A.FLAGS]
            tax += [{"scope": scope, "run": run, "failures": fl["failures"], "flag": f"stage:{st}", "count": n, "share_of_failures": None if st == "correct" else (n / fl["failures"] if fl["failures"] else None)} for st, n in sorted(s["stages"][scope][run].items())]
    write_csv(os.path.join(a.out_dir, "error_taxonomy.csv"), tax)
    print(json.dumps({"input_validation_ok": True, "r2_vs_r1": s["r2_vs_r1"]["overall"], "discordant": s["discordant"], "tokens_available": s["tokens"]["available"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
