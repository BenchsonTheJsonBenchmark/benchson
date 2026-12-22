"""Final JSONSchemaBench analysis and package builder (read-only on the downloaded results; does not modify analyze_jsb.py, populations, seed or protocol).

Usage:
  python analyze_jsb_final.py --results <downloaded-results-dir> --out controlled_experiment/results/jsonschemabench [--b 10000]

Writes integrity_checks.json, results.json and tables/*.csv. Pre-specified inferential results are taken from the stored analysis/analysis.json (authoritative) and re-run as a
cross-check; every other quantity is DESCRIPTIVE or EXPLORATORY and is labelled so. Figures: make_jsb_final_figures.py. No raw prediction text, schema or log is written.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jsb_diagnostics as D  # noqa: E402
import jsb_final_lib as L  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
FROZEN = os.path.join(REPO, "controlled_experiment", "jsb_eval", "frozen")
JSB_DIR = os.path.join(REPO, "outputs", "jsb_full_5bd0f46")


def write_csv(path, rows):
    if not rows:
        return
    cols = list(rows[0])
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def artifact_checksums(results_dir):
    out = {}
    for d in L.RUN_DIRS.values():
        for name in ("predictions.jsonl", "aggregates.json", "status.json", "command.json", "lm_eval.log"):
            out[f"{d}/{name}"] = L.sha256_file(os.path.join(results_dir, d, name))
        out[f"{d}/tasks/metrics.py"] = L.sha256_file(os.path.join(results_dir, d, "tasks", "metrics.py"))
    for n in ("analysis.json", "analysis.md"):
        out[f"analysis/{n}"] = L.sha256_file(os.path.join(results_dir, "analysis", n))
    return out


def rescore(runs, schemas, U):
    """Independent re-scoring of every prediction with the frozen upstream metric functions. Differences are reported, never repaired."""
    rep = {"n": 0, "validity_mismatch": [], "compliance_mismatch": [], "no_schema": 0}
    for k, run in sorted(runs.items()):
        for r in run["rows"]:
            sch = schemas.get(r["example_key"])
            rep["n"] += 1
            if sch is None:
                rep["no_schema"] += 1
                continue
            v = D.official_validity(U, r["prediction"])
            c = D.official_compliance(U, sch, r["prediction"])
            if v != bool(r["json_validity"]):
                rep["validity_mismatch"].append((L.LABEL[k[0]], k[1], r["example_key"]))
            if c != bool(r["schema_compliance"]):
                rep["compliance_mismatch"].append((L.LABEL[k[0]], k[1], r["example_key"]))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b", type=int, default=L.B)
    ap.add_argument("--skip-rescore", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    runs = L.load_runs(a.results)
    table = L.table_from_runs(runs)
    manifest, pops_json = L.load_manifest(FROZEN)
    stored = json.load(open(os.path.join(a.results, "analysis", "analysis.json")))
    checks = L.integrity_checks(runs, manifest, pops_json, FROZEN, REPO, stored if a.b == L.B else None)
    groups = L.exclusive_groups(manifest)
    checks += L.group_checks(manifest, groups)
    U = D.load_upstream()
    schemas = L.load_schemas(JSB_DIR, manifest)
    checks.append(L._chk("every Official example has its schema in the pinned parquet files", len(schemas) == 1531, str(len(schemas))))
    rs = None
    if not a.skip_rescore:
        rs = rescore(runs, schemas, U)
        checks.append(L._chk("independent re-scoring of all 9,186 predictions with the frozen upstream metric functions reproduces stored json_validity and schema_compliance",
                             not rs["validity_mismatch"] and not rs["compliance_mismatch"] and rs["no_schema"] == 0,
                             f"{rs['n']} predictions; validity mismatches {len(rs['validity_mismatch'])}; compliance mismatches {len(rs['compliance_mismatch'])}"))
    integrity = {"all_ok": all(c["ok"] for c in checks), "checks": checks, "rescore_mismatches": None if rs is None else {k: v for k, v in rs.items() if k.endswith("mismatch")},
                 "downloaded_artifact_sha256": artifact_checksums(a.results)}
    json.dump(integrity, open(os.path.join(a.out, "integrity_checks.json"), "w"), indent=1, sort_keys=True)
    print(f"integrity: {sum(c['ok'] for c in checks)}/{len(checks)} ok")
    for c in checks:
        if not c["ok"]:
            print("FAIL:", c["name"], c["detail"])
    if not integrity["all_ok"]:
        print("STOPPING: an integrity check failed; analyses not run (see integrity_checks.json)")
        return 2

    T = os.path.join(a.out, "tables")
    res = {"status": "descriptive/exploratory unless marked pre-specified", "bootstrap": {"B": a.b, "seed": L.SEED, "cluster": "canonical schema content hash", "interval": "95% percentile"},
           "prespecified_source": "analysis/analysis.json of the downloaded results (analyze_jsb.py), re-run as a cross-check in integrity_checks.json"}
    # A. generalization
    perf = L.performance_table(table, a.b)
    write_csv(os.path.join(T, "A_performance_by_model_budget_population_subset.csv"), perf)
    con = L.contrast_table(table, stored, a.b)
    write_csv(os.path.join(T, "A_contrasts_all.csv"), con)
    res["primary"] = stored["primary"]
    res["families"] = stored["families"]
    # B. overlap groups and difficulty
    gtab, gcon = [], []
    for (kind, budget), d in sorted(table.items()):
        for g in ("train_overlap", "prior_evaluation_only", "demonstration", "duplicate_of_clean", "strict_unseen"):
            for s in L.SUB_ALL:
                sel = [r for k, r in d.items() if groups[k] == g and (s == "all" or r["subset"] == s)]
                if not sel:
                    continue
                rec = {"model": L.LABEL[kind], "budget": budget, "group": g, "subset": s, "n": len(sel)}
                for m in L.METRICS:
                    e, lo, hi = L.mean_ci(sel, m, a.b)
                    rec[m], rec[m + "_ci95_low"], rec[m + "_ci95_high"] = L.pct(e), L.pct(lo), L.pct(hi)
                gtab.append(rec)
    write_csv(os.path.join(T, "B_performance_by_overlap_group.csv"), gtab)
    gcnt = Counter(groups.values())
    gsub = defaultdict(Counter)
    for k, g in groups.items():
        gsub[g][manifest[k]["subset"]] += 1
    res["overlap_groups"] = {"counts": dict(gcnt), "by_subset": {g: dict(c) for g, c in gsub.items()}, "definition": "hierarchical first match: train_overlap (any train id/content/structure flag) > prior_evaluation_only > demonstration > duplicate_of_clean > strict_unseen; mutually exclusive, verified in integrity_checks.json"}
    std = []
    w_strict = {s: SUBN / 907 for s, SUBN in zip(L.SUBSETS, L.SUBSET_COUNTS["strict_unseen"])}
    w_off = {s: n / 1531 for s, n in zip(L.SUBSETS, L.SUBSET_COUNTS["official"])}
    decomp = []
    for budget in L.BUDGETS:
        for m in L.METRICS:
            for cname, (ka, kb_) in L.AJ.CONTRASTS.items():
                A, Bd = table[(ka, budget)], table[(kb_, budget)]
                per_pop = {}
                for p in L.POPS:
                    ra = {k: r for k, r in A.items() if r["populations"][p]}
                    rb = {k: Bd[k] for k in ra}
                    per_pop[p] = (ra, rb)
                    for wname, w in (("strict_unseen_mix", w_strict), ("official_mix", w_off)):
                        e, lo, hi, per = L.standardized_difference(ra, rb, m, w, a.b)
                        std.append({"contrast": cname, "metric": m, "budget": budget, "population": p, "weights": wname, "std_difference_pp": L.pct(e), "ci95_low_pp": L.pct(lo), "ci95_high_pp": L.pct(hi),
                                    "within_difficulty_pp_easy": L.pct(per["Github_easy"]), "medium": L.pct(per["Github_medium"]), "hard": L.pct(per["Github_hard"]), "status": "exploratory"})
                d = L.composition_decomposition(*per_pop["official"], *per_pop["strict_unseen"], m)
                decomp.append({"contrast": cname, "metric": m, "budget": budget, "official_minus_strict": "pooled difference gap", **d, "status": "descriptive"})
    write_csv(os.path.join(T, "B_difficulty_standardized_contrasts.csv"), std)
    write_csv(os.path.join(T, "B_official_vs_strict_decomposition.csv"), decomp)
    # C. budget
    bud, tok, ls, trans = [], [], [], []
    for kind in L.KINDS:
        s256, s4096 = table[(kind, 256)], table[(kind, 4096)]
        for p in L.POPS:
            for s in L.SUB_ALL:
                ks = sorted(k for k, r in s256.items() if r["populations"][p] and (s == "all" or r["subset"] == s))
                for m in L.METRICS:
                    est, lo, hi, dvec = L.diff_ci_for({k: s4096[k] for k in ks}, {k: s256[k] for k in ks}, m, a.b)
                    t = L.transition_counts({k: s256[k] for k in ks}, {k: s4096[k] for k in ks}, m)
                    bud.append({"model": L.LABEL[kind], "population": p, "subset": s, "metric": m, "n": len(ks), "score_256_pct": L.pct(np.mean([s256[k][m] for k in ks])),
                                "score_4096_pct": L.pct(np.mean([s4096[k][m] for k in ks])), "diff_4096_minus_256_pp": L.pct(est), "ci95_low_pp": L.pct(lo), "ci95_high_pp": L.pct(hi), **t, "status": "descriptive"})
        for b_ in L.BUDGETS:
            d = table[(kind, b_)]
            for p in ("official", "strict_unseen"):
                for s in L.SUB_ALL:
                    sel = [r for r in d.values() if r["populations"][p] and (s == "all" or r["subset"] == s)]
                    q = L.quantiles([r["generated_tokens"] for r in sel])
                    tok.append({"model": L.LABEL[kind], "budget": b_, "population": p, "subset": s, "n": len(sel), **{f"tokens_{k}": round(v, 1) for k, v in q.items()}})
                    c = L.length_stop_counts(sel, b_)
                    inf = sum(r["finish_reason_inferred"] == "length" for r in sel)
                    ls.append({"model": L.LABEL[kind], "budget": b_, "population": p, "subset": s, "n": len(sel), "inferred_length_stop_runner": inf, "inferred_length_stop_pct": L.pct(inf / len(sel)),
                               "ge_budget": c["ge_budget"], "eq_budget": c["eq_budget"], "gt_budget": c["gt_budget"], "status": "inferred, not engine-reported"})
    write_csv(os.path.join(T, "C_budget_effects.csv"), bud)
    write_csv(os.path.join(T, "C_generated_token_distributions.csv"), tok)
    write_csv(os.path.join(T, "C_inferred_length_stop.csv"), ls)
    # length-stop vs outcome at 256
    lo_rows = []
    for kind in L.KINDS:
        d = table[(kind, 256)]
        for flag in ("length", "stop_or_eos"):
            sel = [r for r in d.values() if r["populations"]["official"] and r["finish_reason_inferred"] == flag]
            if sel:
                lo_rows.append({"model": L.LABEL[kind], "population": "official", "inferred_finish": flag, "n": len(sel), "json_validity_pct": L.pct(np.mean([r["json_validity"] for r in sel])),
                                "schema_compliance_pct": L.pct(np.mean([r["schema_compliance"] for r in sel]))})
    write_csv(os.path.join(T, "C_outcome_by_inferred_finish_256.csv"), lo_rows)
    # D. error analysis
    err, viol, pair, cls_rows = [], [], [], {}
    for k_, run in sorted(runs.items()):
        for r in run["rows"]:
            ek = r["example_key"]
            row = {"valid": bool(r["json_validity"]), "compliant": bool(r["schema_compliance"]), "pops": r["populations"], "subset": r["subset"]}
            if not r["json_validity"]:
                c = D.classify_invalid_json(r["prediction"], r["finish_reason_inferred"])
                row["invalid"] = c
            elif not r["schema_compliance"]:
                row["violation"] = D.classify_schema_violation(U, schemas[ek], r["prediction"])
            cls_rows[(k_, ek)] = row
    for (kind, budget), run in sorted(runs.items()):
        for p in ("official", "strict_unseen"):
            rows = [(ek, v) for (kk, ek), v in cls_rows.items() if kk == (kind, budget) and v["pops"][p]]
            n = len(rows)
            ci = Counter(v["invalid"]["primary"] for _, v in rows if "invalid" in v)
            cf = Counter(f for _, v in rows if "invalid" in v for f in v["invalid"]["flags"])
            for lab in D.INVALID_PRIMARY:
                err.append({"model": L.LABEL[kind], "budget": budget, "population": p, "category_kind": "invalid_json_primary", "category": lab, "count": ci.get(lab, 0), "pct_of_population": L.pct(ci.get(lab, 0) / n), "n": n})
            for lab, cnt in sorted(cf.items()):
                err.append({"model": L.LABEL[kind], "budget": budget, "population": p, "category_kind": "invalid_json_flag_multilabel", "category": lab, "count": cnt, "pct_of_population": L.pct(cnt / n), "n": n})
            vp = Counter(v["violation"]["primary"] for _, v in rows if "violation" in v)
            vm = Counter(c for _, v in rows if "violation" in v for c in v["violation"]["classes"])
            for lab in D.VIOLATION_CLASSES + D.SPECIAL:
                err.append({"model": L.LABEL[kind], "budget": budget, "population": p, "category_kind": "schema_violation_primary", "category": lab, "count": vp.get(lab, 0), "pct_of_population": L.pct(vp.get(lab, 0) / n), "n": n})
                if lab in vm:
                    err.append({"model": L.LABEL[kind], "budget": budget, "population": p, "category_kind": "schema_violation_any_error_multilabel", "category": lab, "count": vm[lab], "pct_of_population": L.pct(vm[lab] / n), "n": n})
            nv = sum(1 for _, v in rows if v["valid"] and v["compliant"])
            err.append({"model": L.LABEL[kind], "budget": budget, "population": p, "category_kind": "outcome", "category": "compliant", "count": nv, "pct_of_population": L.pct(nv / n), "n": n})
    write_csv(os.path.join(T, "D_error_taxonomy.csv"), err)
    # invalid cross length-stop
    cross = []
    for (kind, budget), run in sorted(runs.items()):
        for p in ("official", "strict_unseen"):
            cnt = Counter()
            for r in run["rows"]:
                if r["populations"][p] and not r["json_validity"]:
                    cnt[(cls_rows[((kind, budget), r["example_key"])]["invalid"]["primary"], r["finish_reason_inferred"])] += 1
            for (lab, fin), c in sorted(cnt.items()):
                cross.append({"model": L.LABEL[kind], "budget": budget, "population": p, "invalid_primary": lab, "inferred_finish": fin, "count": c})
    write_csv(os.path.join(T, "D_invalid_by_inferred_finish.csv"), cross)
    # paired disagreements (strict unseen and official), with taxonomy of the failing side
    def disagree(name, ka, kb_, ok_first, p, metric):
        out = Counter()
        for ek in manifest:
            if not manifest[ek]["populations"][p]:
                continue
            ra, rb = table[ka][ek], table[kb_][ek]
            if bool(ra[metric]) == ok_first and bool(rb[metric]) != ok_first:
                fail_row = cls_rows[(kb_, ek)]
                lab = fail_row["invalid"]["primary"] if "invalid" in fail_row else ("violation:" + fail_row["violation"]["primary"] if "violation" in fail_row else "other")
                out[lab] += 1
        return {"disagreement": name, "population": p, "metric": metric, "n": sum(out.values()), "failing_side_categories": dict(out)}
    for p in ("official", "strict_unseen"):
        for b_ in L.BUDGETS:
            pair.append(disagree(f"R1 compliant, R0 not (budget {b_})", ("r1", b_), ("r0", b_), True, p, "schema_compliance"))
            pair.append(disagree(f"R0 compliant, R1 not (budget {b_})", ("r0", b_), ("r1", b_), True, p, "schema_compliance"))
            pair.append(disagree(f"Base valid JSON, R1 invalid (budget {b_})", ("base", b_), ("r1", b_), True, p, "json_validity"))
            pair.append(disagree(f"Base valid JSON, R0 invalid (budget {b_})", ("base", b_), ("r0", b_), True, p, "json_validity"))
        for kind in L.KINDS:
            pair.append(disagree(f"{L.LABEL[kind]} compliant at 4096, not at 256", (kind, 4096), (kind, 256), True, p, "schema_compliance"))
            pair.append(disagree(f"{L.LABEL[kind]} compliant at 256, not at 4096", (kind, 256), (kind, 4096), True, p, "schema_compliance"))
    flat = [{"disagreement": x["disagreement"], "population": x["population"], "metric": x["metric"], "n": x["n"], **{f"cat:{k}": v for k, v in x["failing_side_categories"].items()}} for x in pair]
    write_csv(os.path.join(T, "D_paired_disagreements.csv"), flat)
    # E. IBM
    ibm = []
    for kind in L.KINDS:
        sel = {s: [r for r in table[(kind, 256)].values() if r["populations"]["official"] and r["subset"] == s] for s in L.SUBSETS}
        ibm.append({"source": f"this work: {L.LABEL[kind]} (Official, 256)", **{lab: L.pct(np.mean([r["schema_compliance"] for r in sel[s]]), 1) for lab, s in zip(("easy", "medium", "hard"), L.SUBSETS)},
                    "n": "/".join(str(len(sel[s])) for s in L.SUBSETS)})
    for k, v in L.IBM_A2.items():
        ibm.append({"source": f"IBM A2 historical: {k} (values from the project brief)", "easy": v[0], "medium": v[1], "hard": v[2], "n": "not available"})
    write_csv(os.path.join(T, "E_ibm_historical_comparison.csv"), ibm)
    res["ibm_comparison_note"] = "descriptive only; protocol of the IBM numbers incompletely documented (256 is the lm-eval default, not a confirmed IBM setting); V1/V2 are not R0/R1; no statistical control"
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1, sort_keys=True)
    # ground-truth reproducibility for tests/figures
    print("done; tables:", sorted(os.listdir(T)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
