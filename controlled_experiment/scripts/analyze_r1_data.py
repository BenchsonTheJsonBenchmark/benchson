#!/usr/bin/env python3
"""Composition of R0's training rows vs the NEW rows R1 added (and the 450 test rows), from the release files. READ-ONLY on inputs; writes data_composition.json / .csv (new files).
Rebuilds R1's split with r1_plan.build_split (the same code and seed as the BGU run). The BGU manifest / supervised-token totals of R1 itself are NOT used (not available locally);
token numbers come from results/token_analysis/token_stats.json, computed on the earlier 2,684 / 6,267-row arms (close to, NOT identical with, R0's 2,700 / R1's 6,250 rows).
  python analyze_r1_data.py --inputs outputs/controlled_inputs_20261120/token_analysis_inputs --release release/scale-only-7k --token-stats controlled_experiment/results/token_analysis/token_stats.json --out-dir <dir>"""
import argparse, csv, json, os, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r1_plan as P  # noqa: E402

GOLD = P.GOLD
HARD = ("Github_medium", "Github_hard", "schemas")


def paths(inputs, release):
    j = os.path.join
    return {"render3": j(inputs, "prepare_original_3k.jsonl"), "render7": j(inputs, "prepare_release_7k.jsonl"), "origin": j(release, "row_origin.tsv"),
            "train": {t: j(release, t, "train.jsonl") for t in P.TASKS}, "test": {t: j(release, t, "test.jsonl") for t in P.TASKS}}


def clen(v):
    return len(v) if isinstance(v, str) else len(json.dumps(v))


def schema_stats(schema):
    s = json.loads(schema) if isinstance(schema, str) else schema
    n = {"props": 0, "depth": 0, "refs": 0, "composition": 0, "enum": 0}
    def walk(x, d):
        n["depth"] = max(n["depth"], d)
        if isinstance(x, dict):
            n["props"] += len(x.get("properties", {})) if isinstance(x.get("properties"), dict) else 0
            n["refs"] += "$ref" in x
            n["composition"] += sum(k in x for k in ("oneOf", "anyOf", "allOf"))
            n["enum"] += "enum" in x
            for v in x.values():
                walk(v, d + 1)
        elif isinstance(x, list):
            for v in x:
                walk(v, d + 1)
    walk(s, 0)
    return n


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 2) if xs else None


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def group_stats(rows, task):
    """rows: decoded release rows of one task."""
    ss = [schema_stats(r["schema"]) for r in rows]
    out = {"n": len(rows), "schema_chars_mean": mean(clen(r["schema"]) for r in rows), "schema_chars_median": median(clen(r["schema"]) for r in rows),
           "target_chars_mean": mean(clen(r.get(GOLD[task])) for r in rows), "target_chars_median": median(clen(r.get(GOLD[task])) for r in rows),
           "schema_properties_mean": mean(s["props"] for s in ss), "schema_depth_mean": mean(s["depth"] for s in ss), "schema_with_ref_pct": round(100 * sum(1 for s in ss if s["refs"]) / max(1, len(ss)), 1),
           "schema_with_composition_pct": round(100 * sum(1 for s in ss if s["composition"]) / max(1, len(ss)), 1), "tier_counts": dict(sorted(Counter(P.tier(r) for r in rows).items())),
           "hard_tier_share_pct": round(100 * sum(1 for r in rows if P.tier(r) in HARD) / max(1, len(rows)), 1)}
    if task == "create":
        out["description_chars_mean"] = mean(clen(r.get("description") or "") for r in rows)
        out["with_description_pct"] = round(100 * sum(1 for r in rows if r.get("description")) / max(1, len(rows)), 1)
        out["with_source_doc_pct"] = round(100 * sum(1 for r in rows if r.get("source_doc")) / max(1, len(rows)), 1)
    if task == "fix":
        out["input_chars_mean"] = mean(clen(r.get("erroneous_json")) for r in rows)
    if task == "modify":
        out["input_chars_mean"] = mean(clen(r.get("data")) for r in rows)
        out["instruction_chars_mean"] = mean(clen(r.get("instructions")) for r in rows)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--token-stats", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    rows7, render3, test_hashes = P.load_sources(paths(a.inputs, a.release))
    res = P.build_split(rows7, render3, test_hashes)
    summ = P.split_summary(res, rows7)
    groups = {"r0_train": res["r0_train"], "new_train": res["new_train"], "r1_train": res["train_idx"]}
    out = {"split_summary": summ, "groups": {}, "notes": ["rebuilt locally with r1_plan.build_split; the sha256 of the resulting data file was not compared with the BGU file [U]"]}
    for g, idx in groups.items():
        out["groups"][g] = {t: group_stats([rows7[i]["row"] for i in idx if rows7[i]["task"] == t], t) for t in P.TASKS}
    test = {}
    for t in P.TASKS:
        with open(paths(a.inputs, a.release)["test"][t], encoding="utf-8") as f:
            test[t] = [json.loads(l) for l in f if l.strip()]
    out["groups"]["release_test"] = {t: group_stats(test[t], t) for t in P.TASKS}
    ts = json.load(open(a.token_stats))["results"]
    out["token_analysis_arms_not_identical_to_r0_r1"] = {g: {t: {k: ts[g][t][k] for k in ("n", "complete_pct", "fully_masked_pct", "partial_pct", "supervised_tokens_retained", "supervised_tokens_full_target", "supervised_tokens_lost_to_truncation")} | {"retained_per_example_mean": ts[g][t]["retained_per_example"]["mean"], "prompt_len_median": ts[g][t]["prompt_len_untruncated"]["median"], "target_len_mean": ts[g][t]["target_len_untruncated"]["mean"]} for t in ("create", "fix", "modify", "all")} for g in ("arm_A", "new_4k", "arm_B", "validation")}
    out["unavailable"] = ["R1's own row manifest and supervised-token totals (on BGU only: ~/ibm-benchson/r1_inputs_v1)", "token statistics of the exact 2,700 / 6,250-row files"]
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "data_composition.json"), "x") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    flat = []
    for g, ts_ in out["groups"].items():
        for t, st in ts_.items():
            flat.append({"group": g, "task": t, **{k: v for k, v in st.items() if k != "tier_counts"}, "tier_counts": json.dumps(st["tier_counts"])})
    keys = sorted({k for r in flat for k in r}, key=lambda k: (k not in ("group", "task", "n"), k))
    with open(os.path.join(a.out_dir, "data_composition.csv"), "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    print(json.dumps({"summary": {k: summ[k] for k in ("n_train", "n_val", "r0_train_rows", "new_in_train", "steps")} if "steps" in summ else summ}, indent=1)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
