#!/usr/bin/env python3
"""R2 (aLoRA) vs R1 (LoRA) vs R0 (baseline LoRA) vs IBM June, exact match on the 450 original Benchson test rows (21 lm-eval tasks). Stdlib only; reads files, writes NEW files into a new --out-dir,
never modifies an input. Every number is computed with compare_r1's functions (aggregates, row pairing, exact sign test, paired bootstrap), so R2 is analysed exactly as R1 was; nothing new is invented.

  python compare_r2.py --r2-dir ~/ibm-benchson/eval_runs_r2/eval-r2-<job>-r0 --r1-dir controlled_experiment/r1_results/eval-r1-25052023-r0 --r0-dir controlled_experiment/r0_results/eval-25042347 \\
        --june-results original_training/reference/results_v2.json --out-dir <new dir> \\
        [--r2-predictions <p.jsonl> --r1-predictions <p.jsonl> --r0-predictions <p.jsonl>]

Headline (primary): hard-9 unweighted (the June README metric); also all-21 row-weighted, all-21 unweighted, hard-9 row-weighted, and Create / Fix / Modify on each base.
With the three predictions files: row-level pairing R2-vs-R1 (primary comparison) and R2-vs-R0 (secondary): identical documents / prompts / targets, flips in each direction, exact sign test overall,
per family and per task, paired bootstrap on the hard-9 metrics (compare_r1's, seed 0, 10000 resamples; documents resampled within each task) and the same resampling for all-21 row-weighted.
June has no per-example predictions: it enters through aggregate counts only. No multiplicity correction is applied: R2-vs-R1 on hard-9 unweighted is the single pre-declared primary comparison; all others are secondary.
The R2 run is reported only if its evaluation finished COMPLETED / COMPLETED_WITH_WARNINGS, every essential check including `task_hashes equal June's` passed, AND its aLoRA activation audit
(r2_context.json: offsets [3] on every prefill row and decode step) passed. Differences are in percentage points (first run minus second).
"""
import argparse
import csv
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_r1 as C  # noqa: E402
import eval_r0_plan as E  # noqa: E402

RUNS = ("june", "r0", "r1", "r2")
LABEL = {"june": "June", "r0": "R0", "r1": "R1", "r2": "R2"}
PAIRS = (("r2", "r1"), ("r2", "r0"))               # primary, secondary
DIFFS = (("r2", "r1"), ("r2", "r0"), ("r2", "june"), ("r1", "r0"))


def r2_gate(status, context):
    probs = C.run_gate(status)
    ctx = context or {}
    if ctx.get("activation_audit_ok") is not True or ctx.get("activation_audit_problems"):
        probs.append("the R2 activation audit (r2_context.json) is missing or failed: aLoRA activation through lm-eval is not proven for this run")
    if ctx.get("evaluation_exit_code") != 0:
        probs.append(f"r2_context.json evaluation_exit_code is {ctx.get('evaluation_exit_code')!r}")
    return probs


def bootstrap_all21_rowweighted(flags, b=10000, seed=0):
    """Same resampling as compare_r1.paired_bootstrap (documents drawn with replacement within each task, same indices for both runs), statistic = all-21 row-weighted difference."""
    rng = random.Random(seed)
    tasks = E.all_tasks()
    per_task = {t: [flags[k] for k in sorted(flags) if k[0] == t] for t in tasks}
    total = sum(len(v) for v in per_task.values())
    out = []
    for _ in range(b):
        d = 0
        for fl in per_task.values():
            n = len(fl)
            d += sum(x[0] - x[1] for x in (fl[rng.randrange(n)] for _ in range(n)))
        out.append(d / total)
    out.sort()
    return {"lo95_pp": out[int(0.025 * b)] * 100, "median_pp": out[b // 2] * 100, "hi95_pp": out[int(0.975 * b) - 1] * 100, "p_first_greater": sum(1 for x in out if x > 0) / b}


def pair_report(a_name, b_name, rows_a, rows_b):
    facts, probs, flags = C.paired(rows_a, rows_b)
    if probs:
        raise SystemExit(f"COMPARISON STOPPED: {a_name} and {b_name} predictions are not row-for-row comparable:\n  " + "\n  ".join(probs))

    def rename(d):
        return {("only_a_correct" if k == "only_r1_correct" else "only_b_correct" if k == "only_r0_correct" else k): v for k, v in d.items()}
    per_task = {}
    for t in E.all_tasks():
        sel = [k for k in flags if k[0] == t]
        oa = sum(1 for k in sel if flags[k] == (1, 0))
        ob = sum(1 for k in sel if flags[k] == (0, 1))
        per_task[t] = {"rows": len(sel), "only_a_correct": oa, "only_b_correct": ob, "sign_test_p": C.sign_test(oa, ob)}
    boot = C.paired_bootstrap(flags)
    boot = {k: {("p_first_greater" if kk == "p_r1_greater" else kk): vv for kk, vv in v.items()} for k, v in boot.items()}
    return {"a": a_name, "b": b_name, "overall": rename(facts["overall"]), "by_family": {f: rename(v) for f, v in facts["by_family"].items()}, "per_task": per_task,
            "identical_documents_prompts_targets": facts["identical_documents_prompts_targets"], "hash_fields_compared": facts["hash_fields_compared"],
            "paired_bootstrap_hard9_first_minus_second": boot, "paired_bootstrap_all21_rowweighted_first_minus_second": bootstrap_all21_rowweighted(flags)}, flags


def discordant_rows(a_name, b_name, rows_a, rows_b):
    idx = lambda rows: {(r["task"], r["doc_id"]): r for r in rows}  # noqa: E731
    a, b = idx(rows_a), idx(rows_b)
    out = []
    for k in sorted(set(a) & set(b)):
        fa, fb = int(round(a[k]["exact_match"])), int(round(b[k]["exact_match"]))
        if fa != fb:
            out.append({"pair": f"{a_name}_vs_{b_name}", "task": k[0], "doc_id": k[1], f"{a_name}_correct": fa, f"{b_name}_correct": fb, "winner": a_name if fa else b_name})
    return out


def build_report(june_res, aggs, preds=None):
    """aggs: {run: aggregate file contents ({per_task: {task: {k, n}}})}; preds: {run: rows} for r2, r1, r0 (all or none)."""
    per = {"june": {t: {"k": v["k"], "n": v["n"]} for t, v in E.june_baseline(june_res)["per_task"].items()}}
    for r in ("r0", "r1", "r2"):
        per[r] = {t: {"k": v["k"], "n": v["n"]} for t, v in aggs[r]["per_task"].items()}
    probs = []
    tasks = E.all_tasks()
    for r, d in per.items():
        if sorted(d) != sorted(tasks):
            probs.append(f"{r}: not the 21 benchson tasks")
    if not probs:
        for t in tasks:
            if len({per[r][t]["n"] for r in per}) != 1:
                probs.append(f"{t}: different row counts across runs {[per[r][t]['n'] for r in per]}")
        if any(sum(v["n"] for v in per[r].values()) != E.TEST_ROWS for r in per):
            probs.append(f"row totals are not {E.TEST_ROWS}")
    if probs:
        raise SystemExit("COMPARISON STOPPED: runs are not comparable:\n  " + "\n  ".join(probs))
    agg = {r: C.aggregates(per[r]) for r in RUNS}
    rep = {"format": "r2-vs-r1-vs-r0-vs-june/1", "unit_of_differences": "percentage points", "primary_metric": "hard9_unweighted_mean", "primary_comparison": "r2 minus r1", "aggregates": agg,
           "differences_pp": {f"{a}_minus_{b}": C._diff(C.core(agg[a]), C.core(agg[b])) for a, b in DIFFS},
           "per_task": [{"task": t, "family": C.family_of(t), "tier": C.tier_of(t), "hard": t in E.hard_tasks(), "n": per["r2"][t]["n"], **{f"{r}_correct": per[r][t]["k"] for r in RUNS},
                         **{f"{r}_em": per[r][t]["k"] / per[r][t]["n"] for r in RUNS}, "r2_minus_r1_pp": 100 * (per["r2"][t]["k"] - per["r1"][t]["k"]) / per["r2"][t]["n"],
                         "r2_minus_r0_pp": 100 * (per["r2"][t]["k"] - per["r0"][t]["k"]) / per["r2"][t]["n"], "r2_minus_june_pp": 100 * (per["r2"][t]["k"] - per["june"][t]["k"]) / per["r2"][t]["n"]} for t in tasks]}
    disc = []
    if preds is not None:
        rep["row_level"] = {}
        for r in ("r2", "r1", "r0"):
            k = sum(int(round(x["exact_match"])) for x in preds[r])
            if k != agg[r]["correct"]:
                raise SystemExit(f"COMPARISON STOPPED: {r} predictions.jsonl has {k} correct rows, the aggregate file {agg[r]['correct']}")
        for a, b in PAIRS:
            rep["row_level"][f"{a}_vs_{b}"], _ = pair_report(a, b, preds[a], preds[b])
            disc += discordant_rows(a, b, preds[a], preds[b])
    return rep, disc


def markdown(rep):
    a = rep["aggregates"]
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    pp = lambda x: f"{x:+.2f}"        # noqa: E731
    d = rep["differences_pp"]
    L = ["# R2 (aLoRA) vs R1 (LoRA) vs R0 vs IBM June: exact match on the 450 original Benchson test rows\n",
         "Differences in percentage points (pp). Primary: hard-9 unweighted mean, R2 minus R1. All other comparisons are secondary and uncorrected for multiplicity.\n",
         "| metric | June | R0 | R1 | R2 | R2-R1 pp | R2-R0 pp | R2-June pp |", "|---|---|---|---|---|---|---|---|"]
    rows = [("hard-9 unweighted mean (PRIMARY)", "hard9_unweighted_mean"), ("all-21 row-weighted (450 rows)", "all21_rowweighted"), ("all-21 unweighted mean", "all21_unweighted_mean"), ("hard-9 row-weighted (260 rows)", "hard9_rowweighted_overall")]
    for name, key in rows:
        L.append(f"| {name} | " + " | ".join(pct(a[r][key]) for r in RUNS) + f" | {pp(d['r2_minus_r1'][key])} | {pp(d['r2_minus_r0'][key])} | {pp(d['r2_minus_june'][key])} |")
    for title, key in (("hard-9 unweighted", "hard9_unweighted_family"), ("hard-9 row-weighted", "hard9_rowweighted_family"), ("all-21 unweighted", "all21_unweighted_family"), ("all-21 row-weighted", "all21_rowweighted_family")):
        for f in C.FAMILIES:
            L.append(f"| {f.capitalize()}, {title} | " + " | ".join(pct(a[r][key][f]) for r in RUNS) + f" | {pp(d['r2_minus_r1'][key][f])} | {pp(d['r2_minus_r0'][key][f])} | {pp(d['r2_minus_june'][key][f])} |")
    L += ["", "## Per task (correct / n)\n", "| task | n | June | R0 | R1 | R2 | R2-R1 pp | R2-R0 pp | R2-June pp |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["per_task"]:
        L.append(f"| {r['task'].replace('benchson_', '')}{' *' if r['hard'] else ''} | {r['n']} | " + " | ".join(str(r[f"{x}_correct"]) for x in RUNS) + f" | {pp(r['r2_minus_r1_pp'])} | {pp(r['r2_minus_r0_pp'])} | {pp(r['r2_minus_june_pp'])} |")
    L.append("\n* = one of the nine hard tasks (Github_medium, Github_hard, schemas) that define the headline metric.")
    for key, v in (rep.get("row_level") or {}).items():
        o = v["overall"]
        a_, b_ = [LABEL[x] for x in key.split("_vs_")]
        L += ["", f"## Row level, {a_} vs {b_} (identical documents, prompts and targets verified)\n",
              f"Both correct {o['both_correct']}, both wrong {o['both_wrong']}, only {a_} correct {o['only_a_correct']}, only {b_} correct {o['only_b_correct']}; exact sign test p = {o['sign_test_p']:.4f}.", ""]
        for f in C.FAMILIES:
            x = v["by_family"][f]
            L.append(f"- {f.capitalize()}: only {a_} {x['only_a_correct']}, only {b_} {x['only_b_correct']}, sign test p = {x['sign_test_p']:.4f}")
        L += ["", f"Paired bootstrap of {a_} minus {b_} (test-set sampling noise only; not run-to-run training variance):", ""]
        for k, bb in v["paired_bootstrap_hard9_first_minus_second"].items():
            L.append(f"- hard-9 {k}: median {bb['median_pp']:+.2f} pp, 95% [{bb['lo95_pp']:+.2f}, {bb['hi95_pp']:+.2f}], P({a_} > {b_}) = {bb['p_first_greater']:.3f}")
        bb = v["paired_bootstrap_all21_rowweighted_first_minus_second"]
        L.append(f"- all-21 row-weighted: median {bb['median_pp']:+.2f} pp, 95% [{bb['lo95_pp']:+.2f}, {bb['hi95_pp']:+.2f}], P({a_} > {b_}) = {bb['p_first_greater']:.3f}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("r2", "r1", "r0"):
        ap.add_argument(f"--{n}-dir", required=True)
        ap.add_argument(f"--{n}-predictions")
    ap.add_argument("--june-results", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    r2_status = C._load(C._find(a.r2_dir, "status.json"))
    ctx_path = os.path.join(a.r2_dir, "r2_context.json")
    gate = r2_gate(r2_status, C._load(ctx_path) if os.path.isfile(ctx_path) else None)
    if gate:
        raise SystemExit("NO REPORT: the R2 evaluation run is not verified:\n  " + "\n  ".join(gate))
    for n in ("r1", "r0"):
        st = C._load(C._find(getattr(a, f"{n}_dir"), "status.json"))
        if st.get("status") not in ("COMPLETED", "COMPLETED_WITH_WARNINGS"):
            raise SystemExit(f"NO REPORT: {n.upper()} evaluation status {st.get('status')!r}")
    given = [bool(getattr(a, f"{n}_predictions")) for n in ("r2", "r1", "r0")]
    if any(given) and not all(given):
        raise SystemExit("give all three --r2/--r1/--r0-predictions, or none")
    preds = {n: C.read_jsonl(getattr(a, f"{n}_predictions")) for n in ("r2", "r1", "r0")} if all(given) else None
    aggs = {n: C._load(C._find(getattr(a, f"{n}_dir"), "r0_aggregates.json")) for n in ("r2", "r1", "r0")}
    rep, disc = build_report(C._load(a.june_results), aggs, preds)
    rep["sources"] = {f"{n}_dir": os.path.abspath(getattr(a, f"{n}_dir")) for n in ("r2", "r1", "r0")}
    rep["sources"]["june_results"] = os.path.abspath(a.june_results)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "r2_vs_r1_vs_r0_vs_june.json"), "x") as f:
        json.dump(rep, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(a.out_dir, "per_task.csv"), "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rep["per_task"][0]))
        w.writeheader()
        w.writerows(rep["per_task"])
    if disc:
        with open(os.path.join(a.out_dir, "discordant_rows.csv"), "x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in disc for k in r}))
            w.writeheader()
            w.writerows(disc)
    with open(os.path.join(a.out_dir, "comparison.md"), "x") as f:
        f.write(markdown(rep))
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
