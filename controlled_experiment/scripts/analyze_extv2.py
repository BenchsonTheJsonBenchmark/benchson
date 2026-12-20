"""Extended Test V2: paired analysis of finished evaluation runs (R0, R1 now; Base and R2 later without changing any definition).

  python3 analyze_extv2.py --archive <tar.gz> --archive-sha256-file <file> --runs R0=<run dir> R1=<run dir> --pair R1:R0 \
      --frozen-groups <groups dir> --dataset-dir <extracted dataset> --public-out <dir> --private-out <dir>

Order: integrity checks first; if any fails the report is written and the program stops (nothing is repaired, excluded or analysed).
Public output (aggregates only, safe to track after review): results.json, tables/*.csv, integrity_report.json, analysis_manifest.json.
Private output (per-example, contains predictions; keep OUTSIDE Git): per_example_paired.jsonl, discordant_examples.jsonl, representative_examples.md.
"""
import argparse
import concurrent.futures
import multiprocessing
import csv
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extv2_analysis as A  # noqa: E402
import extv2_eval as X  # noqa: E402

SEED, BOOT = 20261220, 10000
STRATA_METRICS = {"em": "exact_match", "json_validity": "json_validity", "schema_compliance": "schema_compliance", "semantic_fidelity": "semantic_fidelity"}
CELL_MIN_ROWS, CELL_MIN_SCHEMAS = 30, 20


def strata_endpoints():
    return {k: (m, A.rowmean(A.ALL_MASK), True) for k, m in STRATA_METRICS.items()}


def run_group(rows_a, rows_b, ids, schema_of, label, b):
    return A.paired_bootstrap(rows_a, rows_b, ids, schema_of, strata_endpoints(), b=b, seed=SEED, label=label)


def stratum_table(rows_a, rows_b, schema_of, ids_by_group, dim, b):
    out = {}
    for g, ids in sorted(ids_by_group.items()):
        ids = sorted(ids)
        res = run_group(rows_a, rows_b, ids, schema_of, f"{dim}:{g}", b)
        em = res["em"]
        cnt = A.paired_counts(rows_a, rows_b, ids)
        mc = X.mcnemar_exact(rows_a, rows_b, ids)
        n_schemas = len({schema_of[i] for i in ids})
        out[g] = {"n": len(ids), "n_schemas": n_schemas, "em": em, "json_validity": res["json_validity"], "schema_compliance": res["schema_compliance"], "semantic_fidelity": res["semantic_fidelity"],
                  "paired": cnt, "mcnemar_p": mc["p"], "small_cell": len(ids) < CELL_MIN_ROWS or n_schemas < CELL_MIN_SCHEMAS}
    adj = A.holm({g: v["em"]["p"] for g, v in out.items()})
    for g in out:
        out[g]["holm_p_em"] = adj[g]
    return out


def csv_write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def pct(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.2f}"


def ci_cols(r):
    return [pct(r["a"]), pct(r["b"]), pct(r["diff"]), pct(r["ci95"][0]), pct(r["ci95"][1]), "" if "rel" not in r else pct(r["rel"]),
            "" if "rel_ci95" not in r else pct(r["rel_ci95"][0]), "" if "rel_ci95" not in r else pct(r["rel_ci95"][1]), f"{r['p']:.4g}"]


CI_HEAD = ["A_pct", "B_pct", "diff_pp", "ci_lo_pp", "ci_hi_pp", "relative_pct", "rel_ci_lo_pct", "rel_ci_hi_pct", "bootstrap_p"]


def analyse_pair(name_a, name_b, runs, frozen, b):
    ra, rb = runs[name_a]["rows"], runs[name_b]["rows"]
    feats, schema_of = frozen["features"], frozen["schema_of"]
    allids = sorted(feats)
    res = {"pair": f"{name_a}_minus_{name_b}", "a": name_a, "b": name_b}
    eps = A.overall_endpoints()
    tier_of = {n: t for n, (_m, _f, _r, t) in eps.items()}
    plain = {n: (m, f, r) for n, (m, f, r, _t) in eps.items()}
    # --- overall and sensitivity
    sets = {"all": "all", "original_436": "original", "new_1664": "new", "excl_flagged_14": "excl_flagged", "excl_long_refs_8": "excl_long_refs", "excl_both": "excl_both"}
    res["sensitivity"] = {}
    for label, kind in sets.items():
        ids = sorted(A.subset_ids(feats, kind))
        r = A.paired_bootstrap(ra, rb, ids, schema_of, plain, b=b, seed=SEED, label=f"overall:{label}")
        for n in r:
            r[n]["tier"] = tier_of[n]
        res["sensitivity"][label] = {"n": len(ids), "n_schemas": len({schema_of[i] for i in ids}), "endpoints": r,
                                     "paired": {m: A.paired_counts(ra, rb, ids, m) for m in A.BINARY},
                                     "mcnemar_em": X.mcnemar_exact(ra, rb, ids)}
    # approximate cache-resume robustness: drop the longest prompts (lm-eval processes the longest first, so those are the cached ones) [I]
    hist = {n: runs[n]["status"]["cache"]["attempt_history"][-1]["requests_from_cache"] for n in (name_a, name_b)}
    top = max(hist.values())
    longest = sorted(allids, key=lambda i: (-feats[i]["prompt_tokens"], i))[:top]
    ids = sorted(set(allids) - set(longest))
    r = A.paired_bootstrap(ra, rb, ids, schema_of, {k: v for k, v in plain.items() if k in ("hard9_unweighted_em", "all21_unweighted_em", "rowweighted_em", "hard9_rowweighted_em")},
                           b=b, seed=SEED, label="overall:excl_longest")
    res["resume_sensitivity"] = {"excluded_longest_prompts": top, "requests_from_cache_final_attempt": hist, "n": len(ids), "endpoints": r, "label": "[I] approximate: assumes lm-eval processes the longest prompts first"}
    # --- multiplicity (Holm) on the full-set overall endpoints
    full = res["sensitivity"]["all"]["endpoints"]
    sec = {n: v["p"] for n, v in full.items() if v["tier"] == "secondary"}
    adj = A.holm(sec)
    for n in full:
        full[n]["holm_p"] = adj.get(n)
        full[n]["analysis_class"] = "primary (single pre-specified test, no adjustment)" if full[n]["tier"] == "primary" else f"secondary (Holm over {len(sec)} endpoints)"
    # --- strata
    G = {i: frozen["groups"][i] for i in allids}
    def by(key_fn):
        d = defaultdict(list)
        for i in allids:
            d[key_fn(i)].append(i)
        return d
    res["strata"] = {
        "family": stratum_table(ra, rb, schema_of, by(lambda i: G[i]["family"]), "family", b),
        "tier": stratum_table(ra, rb, schema_of, by(lambda i: G[i]["tier"]), "tier", b),
        "length_group": stratum_table(ra, rb, schema_of, by(lambda i: G[i]["len_abs3"]), "length", b),
        "structural_complexity": stratum_table(ra, rb, schema_of, by(lambda i: G[i]["struct3"]), "struct", b),
        "origin": stratum_table(ra, rb, schema_of, by(lambda i: G[i]["origin"]), "origin", b),
        "length_4level_supplementary": stratum_table(ra, rb, schema_of, by(lambda i: G[i]["len_abs"]), "len4", b),
        "task": stratum_table(ra, rb, schema_of, by(lambda i: next(r["task"] for r in [runs[name_a]["by_id"][i]])), "task", b),
        "length_x_structural_exploratory": stratum_table(ra, rb, schema_of, by(lambda i: f"{G[i]['len_abs3']}|{G[i]['struct3']}"), "joint", b),
    }
    pre = {f"length:{g}": v["em"]["p"] for g, v in res["strata"]["length_group"].items()}
    pre.update({f"struct:{g}": v["em"]["p"] for g, v in res["strata"]["structural_complexity"].items()})
    adj6 = A.holm(pre)
    for g, v in res["strata"]["length_group"].items():
        v["holm_p_em_prespecified6"] = adj6[f"length:{g}"]
    for g, v in res["strata"]["structural_complexity"].items():
        v["holm_p_em_prespecified6"] = adj6[f"struct:{g}"]
    res["strata_classes"] = {"length_group": "pre-specified primary subgroup analysis (Holm over the 6 length and structural cells)", "structural_complexity": "pre-specified primary subgroup analysis (Holm over the 6 length and structural cells)",
                             "family": "exploratory (Holm within the dimension)", "tier": "exploratory (Holm within the dimension)", "task": "exploratory (Holm over 21 tasks)", "origin": "exploratory (Holm within the dimension)",
                             "length_4level_supplementary": "supplementary", "length_x_structural_exploratory": "exploratory only: strongly correlated groups (Spearman about 0.83), sparse cells"}
    # --- family contrast (difference in differences), Hard-9 and all rows
    con = {"modify_minus_create_rowweighted_em": ("exact_match", A.contrast(A.FAM_MASK["modify"], A.FAM_MASK["create"]), False),
           "fix_minus_create_rowweighted_em": ("exact_match", A.contrast(A.FAM_MASK["fix"], A.FAM_MASK["create"]), False),
           "modify_minus_fix_rowweighted_em": ("exact_match", A.contrast(A.FAM_MASK["modify"], A.FAM_MASK["fix"]), False)}
    res["family_contrast"] = A.paired_bootstrap(ra, rb, allids, schema_of, con, b=b, seed=SEED, label="family_contrast")
    adjc = A.holm({k: v["p"] for k, v in res["family_contrast"].items()})
    for k in res["family_contrast"]:
        res["family_contrast"][k]["holm_p"] = adjc[k]
    # --- discordance, categories, transitions
    A_, B_ = {r["example_id"]: r for r in ra}, {r["example_id"]: r for r in rb}
    cats = {i: (A.categorise(A_[i]), A.categorise(B_[i])) for i in allids}
    res["categories"] = {n: {f: dict(Counter(A.categorise(r) for r in runs[n]["rows"] if r["family"] == f)) for f in A.FAMILIES} for n in (name_a, name_b)}
    res["transitions"] = {f: dict(Counter(f"{cats[i][1]} -> {cats[i][0]}" for i in allids if A_[i]["family"] == f)) for f in A.FAMILIES}
    res["transitions"]["all"] = dict(Counter(f"{b_} -> {a_}" for a_, b_ in cats.values()))
    res["transitions_note"] = f"keys read '<{name_b} category> -> <{name_a} category>'"
    res["discordant_by_group"] = {}
    for dim, key in (("family", "family"), ("length_group", "len_abs3"), ("structural_complexity", "struct3"), ("tier", "tier")):
        cell = defaultdict(lambda: [0, 0])
        for i in allids:
            if A_[i]["exact_match"] == 1 and B_[i]["exact_match"] == 0:
                cell[G[i][key]][0] += 1
            if A_[i]["exact_match"] == 0 and B_[i]["exact_match"] == 1:
                cell[G[i][key]][1] += 1
        res["discordant_by_group"][dim] = {g: {f"{name_a}_only": v[0], f"{name_b}_only": v[1]} for g, v in sorted(cell.items())}
    def text_summary(n):
        out = {}
        for f in A.FAMILIES:
            fails = [r for r in runs[n]["rows"] if r["family"] == f and r["exact_match"] == 0]
            tf = [A.text_features(r) for r in fails]
            ratios = [t["len_ratio"] for t in tf if t["len_ratio"] is not None]
            out[f] = {"failures": len(fails), "empty": sum(t["empty"] for t in tf), "code_fence": sum(t["code_fence"] for t in tf),
                      "len_ratio_gt2": sum(1 for x in ratios if x > 2), "len_ratio_lt_half": sum(1 for x in ratios if x < 0.5),
                      "mean_semantic_fidelity_of_failures": float(np.mean([r["semantic_fidelity"] for r in fails])) if fails else None}
        return out
    res["failure_text_features"] = {n: text_summary(n) for n in (name_a, name_b)}
    res["invalid_json_forms"] = {n: A.invalid_json_forms(runs[n]["rows"]) for n in (name_a, name_b)}
    # --- private artifacts
    priv = []
    for i in allids:
        a_, b_ = A_[i], B_[i]
        priv.append({"example_id": i, "family": a_["family"], "tier": a_["tier"], "task": a_["task"], "origin": a_["origin"], "schema_hash": schema_of[i], "groups": G[i],
                     "prompt_tokens": feats[i]["prompt_tokens"], "reference_tokens": feats[i]["reference_tokens"],
                     name_a: {m: a_.get(m) for m in A.METRICS} | {"category": cats[i][0]}, name_b: {m: b_.get(m) for m in A.METRICS} | {"category": cats[i][1]}})
    return res, priv, cats


def write_tables(res, out):
    t = os.path.join(out, "tables")
    pair = res["pair"]
    rows = []
    for label, s in res["sensitivity"].items():
        for n, v in s["endpoints"].items():
            rows.append([label, s["n"], n, v["tier"], *ci_cols(v), f"{v['p']:.4g}" if False else "", v["valid_resamples"]])
    csv_write(os.path.join(t, f"{pair}_endpoints_and_sensitivity.csv"), ["subset", "n", "endpoint", "class", *CI_HEAD, "", "valid_resamples"], rows)
    full = res["sensitivity"]["all"]["endpoints"]
    csv_write(os.path.join(t, f"{pair}_overall_endpoints.csv"), ["endpoint", "analysis_class", *CI_HEAD, "holm_p", "n_clusters"],
              [[n, v["analysis_class"], *ci_cols(v), "" if v.get("holm_p") is None else f"{v['holm_p']:.4g}", v["n_clusters"]] for n, v in full.items()])
    for dim, tbl in res["strata"].items():
        rows = []
        for g, v in tbl.items():
            e = v["em"]
            p = v["paired"]
            rows.append([g, v["n"], v["n_schemas"], int(v["small_cell"]), p["both_correct"], p["both_incorrect"], p["a_only"], p["b_only"], *ci_cols(e), f"{v['holm_p_em']:.4g}",
                         f"{v['mcnemar_p']:.4g}", pct(v["json_validity"]["diff"]), pct(v["schema_compliance"]["diff"]), pct(v["semantic_fidelity"]["diff"])])
        csv_write(os.path.join(t, f"{pair}_strata_{dim}.csv"), ["group", "n", "n_schemas", "small_cell", "both_correct", "both_incorrect", f"{res['a']}_only", f"{res['b']}_only", *CI_HEAD,
                                                                  "holm_p_within_dimension", "mcnemar_p_supplementary", "json_validity_diff_pp", "schema_compliance_diff_pp", "semantic_fidelity_diff_pp"], rows)
    csv_write(os.path.join(t, f"{pair}_family_contrast.csv"), ["contrast", "diff_in_diff_pp", "ci_lo_pp", "ci_hi_pp", "bootstrap_p", "holm_p"],
              [[k, pct(v["diff"]), pct(v["ci95"][0]), pct(v["ci95"][1]), f"{v['p']:.4g}", f"{v['holm_p']:.4g}"] for k, v in res["family_contrast"].items()])
    rows = [[k, v] for k, v in sorted(res["transitions"]["all"].items())]
    csv_write(os.path.join(t, f"{pair}_category_transitions_all.csv"), ["category_transition", "count"], rows)


def write_private(priv, rows_a, rows_b, cats, res, runs, frozen, out):
    os.makedirs(out, exist_ok=True)
    a, b = res["a"], res["b"]
    with open(os.path.join(out, f"{res['pair']}_per_example_paired.jsonl"), "w", encoding="utf-8") as fh:
        for r in priv:
            fh.write(json.dumps(r) + "\n")
    A_, B_ = {r["example_id"]: r for r in rows_a}, {r["example_id"]: r for r in rows_b}
    disc = [i for i in A_ if A_[i]["exact_match"] != B_[i]["exact_match"]]
    with open(os.path.join(out, f"{res['pair']}_discordant_examples.jsonl"), "w", encoding="utf-8") as fh:
        for i in sorted(disc):
            fh.write(json.dumps({"example_id": i, "family": A_[i]["family"], "tier": A_[i]["tier"], "target": A_[i]["target"], a: A_[i]["prediction"], b: B_[i]["prediction"],
                                 "categories": {a: cats[i][0], b: cats[i][1]}}) + "\n")
    lines = [f"# Representative discordant examples ({a} vs {b})", "",
             "Selection rule fixed before looking at the examples: inside each (direction, family) cell the 3 examples with the smallest sha256(seed:example_id), seed " + str(SEED) + ". No manual choice. PRIVATE (contains predictions).", ""]
    ids = sorted(A_)
    for direction, title in (("a_only", f"Solved by {a} only"), ("b_only", f"Solved by {b} only")):
        for fam in A.FAMILIES:
            lines += [f"## {title} - {fam}", ""]
            for i in A.representative(rows_a, rows_b, ids, direction, fam, 3, SEED):
                lines += [f"### {i}", f"- tier {A_[i]['tier']}, groups {frozen['groups'][i]['len_abs3']}/{frozen['groups'][i]['struct3']}, categories {a}: {cats[i][0]}, {b}: {cats[i][1]}",
                          f"- metrics {a}: " + ", ".join(f"{m}={A_[i].get(m)}" for m in A.METRICS) + f" | {b}: " + ", ".join(f"{m}={B_[i].get(m)}" for m in A.METRICS),
                          "", "target (first 1200 chars):", "```", (A_[i]["target"] or "")[:1200], "```", f"{a} prediction (first 1200 chars):", "```", (A_[i]["prediction"] or "")[:1200], "```",
                          f"{b} prediction (first 1200 chars):", "```", (B_[i]["prediction"] or "")[:1200], "```", ""]
    open(os.path.join(out, f"{res['pair']}_representative_examples.md"), "w", encoding="utf-8").write("\n".join(lines))


def cross_pair_multiplicity(pairs):
    """Hard-9 unweighted EM across the compared pairs. R1 vs R0 is the original pre-specified primary test (single test, unadjusted).
    Every other pair is an additional comparison: Holm-adjusted over the additional pairs (m = their number), and, as a more conservative view, over all pairs.
    Secondary endpoints, strata and sensitivity analyses are adjusted only within their own pair and dimension (see analyse_pair); they are not adjusted across pairs."""
    ps = {n: v["sensitivity"]["all"]["endpoints"]["hard9_unweighted_em"] for n, v in pairs.items()}
    primary = "R1_minus_R0"
    extra = {n: e["p"] for n, e in ps.items() if n != primary}
    adj_extra = A.holm(extra) if extra else {}
    adj_all = A.holm({n: e["p"] for n, e in ps.items()})
    return {"definition": "primary = R1_minus_R0 Hard-9 unweighted EM (original pre-specified test, unadjusted); additional = every other pair, Holm over the additional pairs; "
                          "conservative view = Holm over all pairs; other endpoints are adjusted only inside their own pair and dimension",
            "primary_pair": primary if primary in ps else None,
            "hard9_unweighted_em": {n: {"diff": e["diff"], "ci95": e["ci95"], "p": e["p"], "class": "primary (pre-specified)" if n == primary else "additional comparison",
                                        "holm_p_additional_pairs": adj_extra.get(n), "holm_p_all_pairs": adj_all[n]} for n, e in ps.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", nargs="+", help="one or more results archives (verified before anything is analysed)")
    ap.add_argument("--archive-sha256-file", nargs="+", help="checksum files, same order as --archive")
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=run_dir")
    ap.add_argument("--pair", nargs="+", required=True, help="A:B means A minus B")
    ap.add_argument("--frozen-groups", required=True)
    ap.add_argument("--dataset-dir")
    ap.add_argument("--public-out", required=True)
    ap.add_argument("--private-out", required=True)
    ap.add_argument("--bootstrap", type=int, default=BOOT)
    ap.add_argument("--workers", type=int, default=0, help="processes for independent pairs (0 = one per pair, 1 = sequential); results do not depend on it")
    a = ap.parse_args(argv)
    runs = {}
    for spec in a.runs:
        n, _, d = spec.partition("=")
        runs[n] = A.load_run(d)
    frozen = A.load_frozen(a.frozen_groups)
    archive = None
    if a.archive:
        sums = a.archive_sha256_file or [None] * len(a.archive)
        if len(sums) != len(a.archive):
            ap.error("--archive-sha256-file must be given once per --archive")
        archive = [{"path": f, "actual": A.sha256_file(f), "expected": open(c).read().split()[0] if c else None} for f, c in zip(a.archive, sums)]
    checks = A.integrity_checks(runs, frozen, a.dataset_dir, archive)
    os.makedirs(a.public_out, exist_ok=True)
    json.dump({"checks": checks, "failed": [c for c in checks if not c["ok"]]}, open(os.path.join(a.public_out, "integrity_report.json"), "w"), indent=1)
    bad = [c for c in checks if not c["ok"]]
    print(f"integrity: {len(checks) - len(bad)}/{len(checks)} checks passed")
    if bad:
        for c in bad:
            print("FAILED:", c["name"], "|", c["detail"])
        print("Stopping: nothing was repaired, excluded or analysed.")
        return 2
    results = {"meta": {"seed": SEED, "bootstrap_replicates": a.bootstrap, "cluster": "schema_hash (canonical schema identity, frozen features)", "dataset_revision": X.DATASET_REVISION,
                        "numpy": np.__version__, "python": platform.python_version(), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "runs": {n: r["name"] for n, r in runs.items()}, "archive_sha256": {os.path.basename(x["path"]): x["actual"] for x in archive} if archive else None,
                        "code_sha256": {f: A.sha256_file(os.path.join(HERE, f)) for f in ("extv2_analysis.py", "analyze_extv2.py", "extv2_eval.py")},
                        "frozen_groups_files": {f: A.sha256_file(os.path.join(frozen["dir"], f)) for f in frozen["sha_files"]}}, "pairs": {}}
    specs = [tuple(spec.partition(":")[::2]) for spec in a.pair]
    # pairs are independent and every bootstrap call derives its own seed from (seed, label), so running them in parallel processes gives the same numbers as running them one after another
    if len(specs) > 1 and a.workers != 1 and "fork" in multiprocessing.get_all_start_methods():
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(len(specs), a.workers or len(specs)), mp_context=multiprocessing.get_context("fork")) as ex:
            futures = [ex.submit(analyse_pair, na, nb, runs, frozen, a.bootstrap) for na, nb in specs]
            outcomes = [f.result() for f in futures]
    else:
        outcomes = [analyse_pair(na, nb, runs, frozen, a.bootstrap) for na, nb in specs]
    for (na, nb), (res, priv, cats) in zip(specs, outcomes):
        results["pairs"][res["pair"]] = res
        write_tables(res, a.public_out)
        write_private(priv, runs[na]["rows"], runs[nb]["rows"], cats, res, runs, frozen, a.private_out)
    results["multiplicity_across_pairs"] = cross_pair_multiplicity(results["pairs"])
    results["cache_history"] = {n: {"attempts": len(r["status"]["cache"]["attempt_history"]) // 2, "requests_from_cache_final_attempt": r["status"]["cache"]["requests_from_cache"],
                                    "requests_generated_final_attempt": r["status"]["cache"]["requests_generated_now"], "job_id": r["status"]["cache"]["attempt_history"][0]["job_id"],
                                    "attempts_detail": [{"run_id": h["run_id"], "outcome": h["outcome"], "db_entries_before": h["db_entries_before"], "db_entries_after": h["db_entries_after"],
                                                         "requests_from_cache": h["requests_from_cache"]} for h in r["status"]["cache"]["attempt_history"] if h["event"] == "end"]} for n, r in runs.items()}
    json.dump(results, open(os.path.join(a.public_out, "results.json"), "w"), indent=1)
    print("wrote", os.path.join(a.public_out, "results.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
