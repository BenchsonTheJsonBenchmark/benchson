#!/usr/bin/env python3
"""R1 vs R0 vs IBM June, exact match on the 450 original Benchson test rows (21 lm-eval tasks). Stdlib only; reads files, writes NEW files into a new --out-dir, never modifies an input.

  python compare_r1.py --r1-dir ~/ibm-benchson/eval_runs_r1/eval-r1-<job>-r0 --r0-dir r0_results/eval-25042347 --june-results original_training/reference/results_v2.json --out-dir <new dir> \\
        [--r1-predictions <predictions.jsonl> --r0-predictions <predictions.jsonl>]

--r1-dir / --r0-dir hold the evaluation run's status.json, r0_aggregates.json (the runner's name for the aggregate record; the frozen R0 copy is prefixed eval_) and, optionally, predictions.jsonl.
The R1 run must have finished COMPLETED / COMPLETED_WITH_WARNINGS with every essential check (including `task_hashes equal June's`) passed, otherwise no report is produced.

Outputs: r1_vs_r0_vs_june.json (all numbers), per_task.csv (21 rows), comparison.md (compact tables). Differences are in percentage points (R1 minus the other run).
Headlines: `hard-9 unweighted` is the June README metric (mean over the 3 families of the mean of the 3 hard tiers: 0.684 for June); `all-21 row-weighted` is correct / 450.
Also reported for completeness: all-21 unweighted (mean of the 21 task scores) and per-family values on both bases.
With both predictions files, the two runs are also compared row by row: identical documents / prompts / targets, flips in each direction, an exact sign test, and a paired bootstrap on the hard-9 metrics.
"""
import argparse
import csv
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import eval_r1_plan as Q  # noqa: E402

FAMILIES, HARD_TIERS, ALL_TIERS = E.FAMILIES, E.HARD_TIERS, sorted(E.ALL_TIERS)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _find(d, base):
    for n in (base, "eval_" + base):
        p = os.path.join(d, n)
        if os.path.isfile(p):
            return p
    raise SystemExit(f"{base} (or eval_{base}) not found in {d}")


def run_gate(status):
    """R1 report only from a verified, completed evaluation; the task-hash check is essential here."""
    probs = []
    if status.get("status") not in ("COMPLETED", "COMPLETED_WITH_WARNINGS") or status.get("smoke_limit") is not None:
        probs.append(f"evaluation status {status.get('status')!r}, smoke_limit {status.get('smoke_limit')!r}")
    if any((status.get("phases") or {}).values()):
        probs.append(f"failed phases {status.get('phases')}")
    checks = Q.promote_task_hash_check(status.get("checks") or [])
    bad = [c["name"] for c in checks if not c.get("ok") and c.get("essential", True)]
    if bad:
        probs.append(f"essential checks failed: {bad}")
    if not any(c["name"].startswith("task_hashes equal June's (same test docs") and c.get("ok") for c in checks):
        probs.append("the check `task_hashes equal June's` is missing or failed: the same 450 documents, prompts and targets are not proven")
    return probs


def family_of(task):
    return task.split("_")[1]


def tier_of(task):
    return task.split("_", 2)[2]


def aggregates(per):
    """per: {task: {k, n}} -> the metrics, computed here from counts (so every run is treated identically)."""
    p = {t: v["k"] / v["n"] for t, v in per.items()}
    hard = E.hard_tasks()
    fam_hard = {f: sum(p[E.task_name(f, t)] for t in HARD_TIERS) / 3 for f in FAMILIES}
    fam_hard_w = {f: sum(per[E.task_name(f, t)]["k"] for t in HARD_TIERS) / sum(per[E.task_name(f, t)]["n"] for t in HARD_TIERS) for f in FAMILIES}
    fam_all = {f: sum(p[E.task_name(f, t)] for t in ALL_TIERS) / len(ALL_TIERS) for f in FAMILIES}
    fam_all_w = {f: sum(per[E.task_name(f, t)]["k"] for t in ALL_TIERS) / sum(per[E.task_name(f, t)]["n"] for t in ALL_TIERS) for f in FAMILIES}
    tot_k, tot_n = sum(v["k"] for v in per.values()), sum(v["n"] for v in per.values())
    return {"hard9_unweighted_mean": sum(fam_hard.values()) / 3, "hard9_unweighted_family": fam_hard, "hard9_rowweighted_overall": sum(per[t]["k"] for t in hard) / sum(per[t]["n"] for t in hard),
            "hard9_rowweighted_family": fam_hard_w, "all21_unweighted_mean": sum(p.values()) / len(p), "all21_unweighted_family": fam_all, "all21_rowweighted": tot_k / tot_n,
            "all21_rowweighted_family": fam_all_w, "rows": tot_n, "correct": tot_k}


def _diff(a, b):
    if isinstance(a, dict):
        return {k: _diff(a[k], b[k]) for k in a}
    return (a - b) * 100.0


def metric_table(agg_by_run):
    """{metric: {run: value}} for the scalar and per-family metrics, flattened."""
    rows = []
    for m in ("hard9_unweighted_mean", "all21_rowweighted", "all21_unweighted_mean", "hard9_rowweighted_overall"):
        rows.append((m, {r: a[m] for r, a in agg_by_run.items()}))
    for m in ("hard9_unweighted_family", "all21_unweighted_family", "all21_rowweighted_family"):
        for f in FAMILIES:
            rows.append((f"{m}.{f}", {r: a[m][f] for r, a in agg_by_run.items()}))
    return rows


def sign_test(b, c):
    """Exact two-sided sign test on discordant pairs (b: only run A right, c: only run B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(r1_rows, r0_rows):
    """Row-level comparison of two predictions files. Returns (facts, problems)."""
    idx = lambda rows: {(r["task"], r["doc_id"]): r for r in rows}  # noqa: E731
    a, b = idx(r1_rows), idx(r0_rows)
    probs = []
    if set(a) != set(b):
        probs.append(f"the two runs do not cover the same (task, doc_id) rows: {len(set(a) ^ set(b))} differ")
    for key in ("doc_hash", "prompt_hash", "target_hash"):
        both = [k for k in a if k in b and a[k].get(key) is not None and b[k].get(key) is not None]
        miss = [k for k in both if a[k][key] != b[k][key]]
        if miss:
            probs.append(f"{key} differs for {len(miss)} rows (first {miss[0]})")
    keys = sorted(k for k in a if k in b)
    flags = {k: (int(round(a[k]["exact_match"])), int(round(b[k]["exact_match"]))) for k in keys}

    def cnt(sel):
        both_right = sum(1 for k in sel if flags[k] == (1, 1))
        both_wrong = sum(1 for k in sel if flags[k] == (0, 0))
        only_r1 = sum(1 for k in sel if flags[k] == (1, 0))
        only_r0 = sum(1 for k in sel if flags[k] == (0, 1))
        return {"both_correct": both_right, "both_wrong": both_wrong, "only_r1_correct": only_r1, "only_r0_correct": only_r0, "sign_test_p": sign_test(only_r1, only_r0), "rows": len(sel)}
    facts = {"overall": cnt(keys), "by_family": {f: cnt([k for k in keys if family_of(k[0]) == f]) for f in FAMILIES},
             "identical_documents_prompts_targets": not probs, "hash_fields_compared": [x for x in ("doc_hash", "prompt_hash", "target_hash") if any(a[k].get(x) is not None for k in keys)]}
    return facts, probs, flags


def paired_bootstrap(flags, b=10000, seed=0):
    """Paired bootstrap of R1 - R0 on the nine hard tasks: documents are resampled within each task (the same indices for both runs). Test-set sampling noise only."""
    rng = random.Random(seed)
    per_task = {t: [flags[k] for k in sorted(flags) if k[0] == t] for t in E.hard_tasks()}
    stats = {"mean": [], **{f: [] for f in FAMILIES}}
    for _ in range(b):
        fam = {f: [] for f in FAMILIES}
        for t, fl in per_task.items():
            n = len(fl)
            s = [fl[rng.randrange(n)] for _ in range(n)]
            fam[family_of(t)].append(sum(x[0] - x[1] for x in s) / n)
        fm = {f: sum(v) / 3 for f, v in fam.items()}
        for f in FAMILIES:
            stats[f].append(fm[f])
        stats["mean"].append(sum(fm.values()) / 3)
    out = {}
    for k, v in stats.items():
        v.sort()
        out[k] = {"lo95_pp": v[int(0.025 * b)] * 100, "median_pp": v[b // 2] * 100, "hi95_pp": v[int(0.975 * b) - 1] * 100, "p_r1_greater": sum(1 for x in v if x > 0) / b}
    return out


def core(a):
    return {k: v for k, v in a.items() if k not in ("rows", "correct")}


def build_report(june_res, r0_agg, r1_agg, r0_preds=None, r1_preds=None):
    per = {"june": {t: {"k": v["k"], "n": v["n"]} for t, v in E.june_baseline(june_res)["per_task"].items()},
           "r0": {t: {"k": v["k"], "n": v["n"]} for t, v in r0_agg["per_task"].items()},
           "r1": {t: {"k": v["k"], "n": v["n"]} for t, v in r1_agg["per_task"].items()}}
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
    agg = {r: aggregates(per[r]) for r in per}
    rep = {"format": "r1-vs-r0-vs-june/1", "unit_of_differences": "percentage points", "aggregates": agg,
           "diff_r1_minus_r0_pp": _diff(core(agg["r1"]), core(agg["r0"])), "diff_r1_minus_june_pp": _diff(core(agg["r1"]), core(agg["june"])), "diff_r0_minus_june_pp": _diff(core(agg["r0"]), core(agg["june"])),
           "per_task": [{"task": t, "family": family_of(t), "tier": tier_of(t), "hard": t in E.hard_tasks(), "n": per["r1"][t]["n"], **{f"{r}_correct": per[r][t]["k"] for r in ("june", "r0", "r1")},
                         **{f"{r}_em": per[r][t]["k"] / per[r][t]["n"] for r in ("june", "r0", "r1")},
                         "r1_minus_r0_pp": 100 * (per["r1"][t]["k"] - per["r0"][t]["k"]) / per["r1"][t]["n"], "r1_minus_june_pp": 100 * (per["r1"][t]["k"] - per["june"][t]["k"]) / per["r1"][t]["n"]}
                        for t in tasks]}
    if r0_preds is not None and r1_preds is not None:
        facts, pp, flags = paired(r1_preds, r0_preds)
        rep["row_level_r1_vs_r0"] = {**facts, "problems": pp}
        if pp:
            raise SystemExit("COMPARISON STOPPED: the two predictions files are not row-for-row comparable:\n  " + "\n  ".join(pp))
        rep["paired_bootstrap_hard9_r1_minus_r0"] = paired_bootstrap(flags)
        for r, a in (("r1", r1_preds), ("r0", r0_preds)):
            k = sum(int(round(x["exact_match"])) for x in a)
            if k != agg[r]["correct"]:
                raise SystemExit(f"COMPARISON STOPPED: {r} predictions.jsonl has {k} correct rows, the aggregate file {agg[r]['correct']}")
    return rep


def markdown(rep):
    a = rep["aggregates"]
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    pp = lambda x: f"{x:+.2f}"        # noqa: E731
    L = ["# R1 vs R0 vs IBM June: exact match on the 450 original Benchson test rows\n", "Differences in percentage points (pp). hard-9 unweighted is the June README metric.\n",
         "| metric | June | R0 | R1 | R1-R0 pp | R1-June pp |", "|---|---|---|---|---|---|"]
    for name, key in (("hard-9 unweighted mean (headline)", "hard9_unweighted_mean"), ("all-21 row-weighted (450 rows)", "all21_rowweighted"), ("all-21 unweighted mean", "all21_unweighted_mean"),
                      ("hard-9 row-weighted (260 rows)", "hard9_rowweighted_overall")):
        L.append(f"| {name} | {pct(a['june'][key])} | {pct(a['r0'][key])} | {pct(a['r1'][key])} | {pp(rep['diff_r1_minus_r0_pp'][key])} | {pp(rep['diff_r1_minus_june_pp'][key])} |")
    for title, key in (("hard-9 unweighted", "hard9_unweighted_family"), ("all-21 unweighted", "all21_unweighted_family"), ("all-21 row-weighted", "all21_rowweighted_family")):
        for f in FAMILIES:
            L.append(f"| {f.capitalize()}, {title} | {pct(a['june'][key][f])} | {pct(a['r0'][key][f])} | {pct(a['r1'][key][f])} | {pp(rep['diff_r1_minus_r0_pp'][key][f])} | {pp(rep['diff_r1_minus_june_pp'][key][f])} |")
    L += ["", "## Per task (correct / n)\n", "| task | n | June | R0 | R1 | R1-R0 pp | R1-June pp |", "|---|---|---|---|---|---|---|"]
    for r in rep["per_task"]:
        L.append(f"| {r['task'].replace('benchson_', '')}{' *' if r['hard'] else ''} | {r['n']} | {r['june_correct']} | {r['r0_correct']} | {r['r1_correct']} | {pp(r['r1_minus_r0_pp'])} | {pp(r['r1_minus_june_pp'])} |")
    L.append("\n* = one of the nine hard tasks (Github_medium, Github_hard, schemas) that define the headline metric.")
    if "row_level_r1_vs_r0" in rep:
        o = rep["row_level_r1_vs_r0"]["overall"]
        L += ["", "## Row level, R1 vs R0 (identical documents, prompts and targets verified)\n", f"Both correct {o['both_correct']}, both wrong {o['both_wrong']}, only R1 correct {o['only_r1_correct']}, only R0 correct {o['only_r0_correct']}; "
              f"exact sign test p = {o['sign_test_p']:.4f}.", "", "Paired bootstrap of R1-R0 on the nine hard tasks (test-set sampling noise only; not run-to-run variance):", ""]
        for k, v in rep["paired_bootstrap_hard9_r1_minus_r0"].items():
            L.append(f"- {k}: median {v['median_pp']:+.2f} pp, 95% [{v['lo95_pp']:+.2f}, {v['hi95_pp']:+.2f}], P(R1 > R0) = {v['p_r1_greater']:.3f}")
    return "\n".join(L) + "\n"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r1-dir", required=True)
    ap.add_argument("--r0-dir", required=True)
    ap.add_argument("--june-results", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--r1-predictions")
    ap.add_argument("--r0-predictions")
    a = ap.parse_args(argv)
    r1_status = _load(_find(a.r1_dir, "status.json"))
    gate = run_gate(r1_status)
    if gate:
        raise SystemExit("NO REPORT: the R1 evaluation run is not verified:\n  " + "\n  ".join(gate))
    r0_status = _load(_find(a.r0_dir, "status.json"))
    if r0_status.get("status") not in ("COMPLETED", "COMPLETED_WITH_WARNINGS"):
        raise SystemExit(f"NO REPORT: R0 evaluation status {r0_status.get('status')!r}")
    if bool(a.r1_predictions) != bool(a.r0_predictions):
        raise SystemExit("give both --r1-predictions and --r0-predictions, or neither")
    rep = build_report(_load(a.june_results), _load(_find(a.r0_dir, "r0_aggregates.json")), _load(_find(a.r1_dir, "r0_aggregates.json")),
                       read_jsonl(a.r0_predictions) if a.r0_predictions else None, read_jsonl(a.r1_predictions) if a.r1_predictions else None)
    rep["sources"] = {"r1_dir": os.path.abspath(a.r1_dir), "r0_dir": os.path.abspath(a.r0_dir), "june_results": os.path.abspath(a.june_results)}
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "r1_vs_r0_vs_june.json"), "x") as f:
        json.dump(rep, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(a.out_dir, "per_task.csv"), "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rep["per_task"][0]))
        w.writeheader()
        w.writerows(rep["per_task"])
    with open(os.path.join(a.out_dir, "comparison.md"), "x") as f:
        f.write(markdown(rep))
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
