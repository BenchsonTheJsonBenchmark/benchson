"""Paired schema-clustered bootstrap analysis of the JSONSchemaBench external evaluation (Base vs R0 vs R1, two token budgets, three populations).

Pre-specified BEFORE any result exists (this file is frozen with the manifests; a change after results are seen must be reported as a deviation):

  Unit: the example. Cluster: the canonical schema content hash (global), so identical schemas resample together. Estimator of a difference: the paired difference
  of mean metric over the examples of a population, bootstrap by resampling clusters with replacement (ratio estimator: sum of differences / number of examples).
  B = 10,000 replicates, seed 20261220, 95% percentile interval. p-value: 2 * min(share of replicates <= 0, share >= 0), with +1 smoothing ((count + 1) / (B + 1)), capped at 1.

  PRIMARY (one test, no multiplicity adjustment): R1 - R0, schema_compliance, strict_unseen, budget 4096, the three subsets pooled.
  SECONDARY families (Holm adjustment within each family; families are never pooled):
    S1 model contrasts (strict_unseen, 4096, schema_compliance, pooled):   R0-Base, R1-Base
    S2 populations (R1-R0, 4096, schema_compliance, pooled):               training_clean, official
    S3 official-style budget (strict_unseen, 256, schema_compliance, pooled): R1-R0, R0-Base, R1-Base
    S4 JSON validity (strict_unseen, 4096, json_validity, pooled):         R1-R0, R0-Base, R1-Base
    S5 subsets (R1-R0, strict_unseen, 4096, schema_compliance):            easy, medium, hard   (hard is small and underpowered: exploratory)
  Everything else (per-subset effects of other contrasts, the 256-vs-4096 change within a model, finish-reason and token statistics, discordant counts) is DESCRIPTIVE:
  intervals are reported, no p-values, no claims.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

B = 10000
SEED = 20261220
SUBSETS = ("Github_easy", "Github_medium", "Github_hard")
POPS = ("official", "training_clean", "strict_unseen")
KINDS = ("base", "r0", "r1")
CONTRASTS = {"R1-R0": ("r1", "r0"), "R0-Base": ("r0", "base"), "R1-Base": ("r1", "base")}

PRIMARY = {"id": "P", "contrast": "R1-R0", "metric": "schema_compliance", "population": "strict_unseen", "budget": 4096, "subset": "all"}
FAMILIES = {
    "S1": [dict(contrast=c, metric="schema_compliance", population="strict_unseen", budget=4096, subset="all") for c in ("R0-Base", "R1-Base")],
    "S2": [dict(contrast="R1-R0", metric="schema_compliance", population=p, budget=4096, subset="all") for p in ("training_clean", "official")],
    "S3": [dict(contrast=c, metric="schema_compliance", population="strict_unseen", budget=256, subset="all") for c in ("R1-R0", "R0-Base", "R1-Base")],
    "S4": [dict(contrast=c, metric="json_validity", population="strict_unseen", budget=4096, subset="all") for c in ("R1-R0", "R0-Base", "R1-Base")],
    "S5": [dict(contrast="R1-R0", metric="schema_compliance", population="strict_unseen", budget=4096, subset=s) for s in SUBSETS],
}


def load_predictions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def assemble(preds, manifest_sha=None):
    """preds: {(kind, budget): rows}. Returns (table, problems): table[(kind, budget)][example_key] = row. All runs must cover the same examples and one manifest."""
    probs, table = [], {}
    keysets, all_shas = {}, set()
    for kb, rows in preds.items():
        d = {r["example_key"]: r for r in rows}
        if len(d) != len(rows):
            probs.append(f"{kb}: duplicate example keys")
        table[kb] = d
        keysets[kb] = set(d)
        all_shas.update(r.get("manifest_sha256") for r in rows)
    if len(all_shas) != 1 or (manifest_sha and all_shas != {manifest_sha}):
        probs.append(f"manifest sha256 values across runs: {sorted(map(str, all_shas))}")
    ref = next(iter(keysets.values())) if keysets else set()
    for kb, ks in keysets.items():
        if ks != ref:
            probs.append(f"{kb}: covers {len(ks)} examples, others {len(ref)} (paired analysis needs identical coverage)")
    return table, probs


def select(table, kind, budget, population, subset):
    rows = table[(kind, budget)]
    return {k: r for k, r in rows.items() if r["populations"][population] and (subset == "all" or r["subset"] == subset)}


def paired_vectors(table, spec):
    a, b = CONTRASTS[spec["contrast"]]
    ra = select(table, a, spec["budget"], spec["population"], spec["subset"])
    rb = select(table, b, spec["budget"], spec["population"], spec["subset"])
    keys = sorted(ra)
    if keys != sorted(rb):
        raise ValueError("unpaired selection")
    m = spec["metric"]
    d = np.array([ra[k][m] - rb[k][m] for k in keys], dtype=float)
    cl = [ra[k]["content_hash"] for k in keys]
    return keys, d, cl


def cluster_bootstrap(d, clusters, b=B, seed=SEED):
    """Returns (estimate, lo, hi, replicate differences). Clusters (identical schemas) are resampled as units."""
    uniq = {}
    for i, c in enumerate(clusters):
        uniq.setdefault(c, []).append(i)
    idx = list(uniq.values())
    s = np.array([d[i].sum() for i in idx])
    n = np.array([len(i) for i in idx], dtype=float)
    k = len(idx)
    rng = np.random.default_rng(seed)
    reps = np.empty(b)
    chunk = 1000
    for lo in range(0, b, chunk):
        hi = min(b, lo + chunk)
        pick = rng.integers(0, k, size=(hi - lo, k))
        reps[lo:hi] = s[pick].sum(1) / n[pick].sum(1)
    est = float(d.mean())
    return est, float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), reps


def p_value(reps):
    b = len(reps)
    le = (np.sum(reps <= 0) + 1) / (b + 1)
    ge = (np.sum(reps >= 0) + 1) / (b + 1)
    return float(min(1.0, 2 * min(le, ge)))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def run_test(table, spec, b=B, seed=SEED):
    keys, d, cl = paired_vectors(table, spec)
    est, lo, hi, reps = cluster_bootstrap(d, cl, b, seed)
    a, c = CONTRASTS[spec["contrast"]]
    pa = np.array([select(table, a, spec["budget"], spec["population"], spec["subset"])[k][spec["metric"]] for k in keys])
    pc = np.array([select(table, c, spec["budget"], spec["population"], spec["subset"])[k][spec["metric"]] for k in keys])
    return {**spec, "n_examples": len(keys), "n_clusters": len(set(cl)), "mean_first": float(pa.mean()), "mean_second": float(pc.mean()), "difference": est, "ci95": [lo, hi],
            "p_bootstrap": p_value(reps), "first_only": int(((pa == 1) & (pc == 0)).sum()), "second_only": int(((pa == 0) & (pc == 1)).sum()),
            "both": int(((pa == 1) & (pc == 1)).sum()), "neither": int(((pa == 0) & (pc == 0)).sum())}


def analyze(table, b=B, seed=SEED):
    out = {"bootstrap": {"replicates": b, "seed": seed, "interval": "95% percentile", "cluster": "canonical schema content hash"}, "primary": None, "families": {}, "descriptive": []}
    out["primary"] = run_test(table, PRIMARY, b, seed)
    for fam, specs in FAMILIES.items():
        res = [run_test(table, s, b, seed) for s in specs]
        adj = holm([r["p_bootstrap"] for r in res])
        for r, p in zip(res, adj):
            r["p_holm"] = p
        out["families"][fam] = res
    done = {json.dumps(PRIMARY_KEY(s), sort_keys=True) for s in [PRIMARY] + [x for v in FAMILIES.values() for x in v]}
    for contrast in CONTRASTS:
        for metric in ("schema_compliance", "json_validity"):
            for pop in POPS:
                for budget in (256, 4096):
                    for sub in ("all",) + SUBSETS:
                        spec = dict(contrast=contrast, metric=metric, population=pop, budget=budget, subset=sub)
                        if json.dumps(PRIMARY_KEY(spec), sort_keys=True) in done:
                            continue
                        try:
                            r = run_test(table, spec, b, seed)
                        except (KeyError, ValueError):
                            continue
                        r.pop("p_bootstrap")
                        out["descriptive"].append(r)
    out["budget_effect_within_model"] = _budget_effect(table, b, seed)
    return out


def PRIMARY_KEY(s):
    return {k: s[k] for k in ("contrast", "metric", "population", "budget", "subset")}


def _budget_effect(table, b, seed):
    res = []
    for kind in KINDS:
        if (kind, 256) not in table or (kind, 4096) not in table:
            continue
        for pop in POPS:
            keys = sorted(select(table, kind, 4096, pop, "all"))
            d = np.array([table[(kind, 4096)][k]["schema_compliance"] - table[(kind, 256)][k]["schema_compliance"] for k in keys])
            cl = [table[(kind, 4096)][k]["content_hash"] for k in keys]
            est, lo, hi, _ = cluster_bootstrap(d, cl, b, seed)
            res.append({"kind": kind, "population": pop, "metric": "schema_compliance", "mean_4096_minus_256": est, "ci95": [lo, hi], "n_examples": len(keys)})
    return res


def token_summary(table):
    out = {}
    for (kind, budget), rows in table.items():
        sel = list(rows.values())
        gt = [r["generated_tokens"] for r in sel if r.get("generated_tokens") is not None]
        out[f"{kind}/{budget}"] = {"n": len(sel), "finish_length_fraction": (sum(r.get("finish_reason_inferred") == "length" for r in sel) / len(sel)) if sel else None,
                                    "generated_tokens_median": float(np.median(gt)) if gt else None, "generated_tokens_max": max(gt) if gt else None}
    return out


def markdown(res, tok):
    L = ["# JSONSchemaBench external evaluation - analysis", "",
         f"Paired schema-clustered bootstrap, B={res['bootstrap']['replicates']}, seed {res['bootstrap']['seed']}, 95% percentile interval. Differences are in schema_compliance/json_validity units (0-1).", "",
         "## Primary (pre-specified, one test)", "", _row(res["primary"], adj=False), "", "## Secondary families (Holm within family)", ""]
    for fam, rs in res["families"].items():
        L += [f"### {fam}", ""] + [_row(r, adj=True) for r in rs] + [""]
    L += ["## Token and finish statistics (descriptive; finish reason is inferred from the generated token count)", "", "| run | n | inferred length-stop share | median generated | max generated |", "|---|---|---|---|---|"]
    for k, v in sorted(tok.items()):
        L.append(f"| {k} | {v['n']} | {v['finish_length_fraction']:.3f} | {v['generated_tokens_median']} | {v['generated_tokens_max']} |")
    return "\n".join(L) + "\n"


def _row(r, adj):
    s = (f"- {r['contrast']} {r['metric']} on {r['population']}/{r['subset']} at {r['budget']} tokens: {r['difference']:+.4f} "
         f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (n={r['n_examples']}, clusters={r['n_clusters']}; first-only {r['first_only']}, second-only {r['second_only']}); p={r['p_bootstrap']:.4f}")
    return s + (f", Holm-adjusted p={r['p_holm']:.4f}" if adj else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred", action="append", required=True, metavar="KIND:BUDGET=PATH", help="predictions.jsonl of a COMPLETED full run (repeat for base/r0/r1 x 256/4096)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--replicates", type=int, default=B)
    a = ap.parse_args(argv)
    preds, status_fmt = {}, set()
    for spec in a.pred:
        kb, path = spec.split("=", 1)
        kind, budget = kb.split(":")
        preds[(kind, int(budget))] = load_predictions(path)
        st = os.path.join(os.path.dirname(path), "status.json")
        if os.path.isfile(st):
            with open(st, encoding="utf-8") as f:
                s = json.load(f)
            if s.get("status") != "COMPLETED" or s.get("smoke"):
                raise SystemExit(f"{path}: not a COMPLETED full run")
            status_fmt.add((s.get("format_inventory") or {}).get("sha256"))
    if len(status_fmt) > 1:
        raise SystemExit(f"runs used different jsonschema format-checker inventories: {sorted(map(str, status_fmt))}")
    table, probs = assemble(preds)
    if probs:
        raise SystemExit("inputs refused: " + "; ".join(probs))
    res = analyze(table, a.replicates)
    tok = token_summary(table)
    os.makedirs(a.out_dir, exist_ok=False)
    json.dump({**res, "tokens": tok}, open(os.path.join(a.out_dir, "analysis.json"), "w"), indent=1, sort_keys=True)
    open(os.path.join(a.out_dir, "analysis.md"), "w").write(markdown(res, tok))
    print(markdown(res, tok))


if __name__ == "__main__":
    main()
