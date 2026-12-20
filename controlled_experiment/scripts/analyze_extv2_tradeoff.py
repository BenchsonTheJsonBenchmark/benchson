"""Extended Test V2: quality trade-off analysis (Base versus the LoRA adapters) from the existing per-example metrics and predictions.

Nothing is rescored, trimmed or post-processed: every number comes from the stored metric values or from a read-only look at the stored prediction text.
Diagnostics that parse the text again (invalid-JSON forms, bracket depth, key sets) are descriptive and never change a score.

  python3 analyze_extv2_tradeoff.py --runs R0=<dir> R1=<dir> Base=<dir> --frozen-groups <dir> --dataset-dir <dir> --public-out <dir> --private-out <dir>

Integrity checks run first (same checks as analyze_extv2.py); on any failure the program stops. Public output: tradeoff.json and tables/*.csv (aggregates only).
Private output (contains predictions; keep outside Git): tradeoff_examples.md.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extv2_analysis as A  # noqa: E402

SEED = 20261220
BOOT = 10000
FAMILIES = A.FAMILIES
# Token counts and finish reasons of the predictions are NOT recorded, so budget truncation cannot be established or excluded from the stored data.
# The character thresholds below are heuristics only: a token can decode to fewer than one character (byte-fallback pieces of multi-byte characters, special tokens, stripped text),
# so a prediction shorter than 4,096 characters is not proven to be below the 4,096-token budget without a verified tokenizer-specific bound on the generated token ids.
# 4,096 characters equals the token budget numerically; 8,192 and 12,288 characters correspond to about 2 and 3 characters per token.
LEN_BUDGET_EQUIV, LEN_PROXY_LOWER, LEN_PROXY_UPPER = 4096, 8192, 12288


def reference_value(row):
    """The stored target is a JSON string (sometimes JSON-encoded twice); returns the reference object or None."""
    t = row.get("target")
    for _ in range(3):
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except ValueError:
                return None
        else:
            break
    return t


def bracket_depth_at_end(text):
    """Number of structural brackets still open at the end of the text (string contents ignored); a descriptive proxy, not a validator."""
    depth, in_str, esc = 0, False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return depth


def multiline(text):
    """True when the prediction text spans several lines (pretty-printed JSON)."""
    return "\n" in (text or "").strip()


def quantiles(values):
    v = sorted(values)
    if not v:
        return {}
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return {"n": len(v), "median": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": v[-1]}


# ------------------------------------------------------------------ cluster bootstrap of ratio-of-sums quantities
RATIOS = {   # name -> (numerator column, denominator column)
    "json_validity": ("jv", "n"),
    "invalid_json_rate": ("invalid", "n"),
    "schema_compliance": ("sc", "n"),
    "schema_compliance_given_valid_json": ("sc", "jv"),
    "exact_match": ("em", "n"),
    "exact_match_given_valid_json": ("em", "jv"),
    "exact_match_given_schema_compliant": ("em", "sc"),
    "semantic_fidelity": ("sf", "n"),
    "semantic_fidelity_given_valid_json": ("sf", "jv"),
}
COLS = ("n", "jv", "invalid", "sc", "em", "sf")


def _cluster_sums(rows, ids, schema_of):
    clusters = sorted({schema_of[i] for i in ids})
    pos = {c: k for k, c in enumerate(clusters)}
    by_id = {r["example_id"]: r for r in rows}
    M = np.zeros((len(clusters), len(COLS)))
    for i in ids:
        r = by_id[i]
        M[pos[schema_of[i]]] += (1, r["json_validity"], 1 - r["json_validity"], r["schema_compliance"], r["exact_match"], r["semantic_fidelity"])
    return M


def ratio_bootstrap(rows_by_model, ids, schema_of, pairs, b, seed, label):
    """Schema-clustered bootstrap of ratio-of-sums quantities for each model and of paired differences (same resampled clusters for all models).
    Intervals for conditional quantities (for example schema compliance among valid-JSON rows) are conditional on the resample having a non-empty denominator."""
    mats = {m: _cluster_sums(rows, ids, schema_of) for m, rows in rows_by_model.items()}
    C = next(iter(mats.values())).shape[0]
    h = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
    W = np.zeros((b, C))
    idx = rng.integers(0, C, size=(b, C))
    for k in range(b):
        W[k] = np.bincount(idx[k], minlength=C)
    ci = {c: k for k, c in enumerate(COLS)}

    def values(M, den_cols_sum=None):
        point = M.sum(axis=0)
        rep = W @ M
        out = {}
        for name, (num, den) in RATIOS.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                p = point[ci[num]] / point[ci[den]] if point[ci[den]] else float("nan")
                r = np.where(rep[:, ci[den]] > 0, rep[:, ci[num]] / rep[:, ci[den]], np.nan)
            out[name] = (p, r)
        return out

    vals = {m: values(M) for m, M in mats.items()}
    res = {"n": int(next(iter(mats.values()))[:, 0].sum()), "n_schemas": C, "models": {}, "pairs": {}}
    for m, v in vals.items():
        res["models"][m] = {k: {"value": p, "ci95": [float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))]} for k, (p, r) in v.items()}
    for a_, b_ in pairs:
        out = {}
        for k in RATIOS:
            pa, ra = vals[a_][k]
            pb, rb = vals[b_][k]
            d = ra - rb
            d = d[~np.isnan(d)]
            n = len(d)
            pval = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (n + 1)) if n else float("nan")
            out[k] = {"diff": pa - pb, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": float(pval), "valid_resamples": int(n)}
        res["pairs"][f"{a_}_minus_{b_}"] = out
    return res


# ------------------------------------------------------------------ descriptive analyses
def failure_composition(rows):
    """Where the schema-compliance failures come from: invalid JSON (counts as non-compliant) versus valid JSON that violates the schema."""
    n = len(rows)
    invalid = sum(1 for r in rows if r["json_validity"] == 0)
    valid_noncompliant = sum(1 for r in rows if r["json_validity"] == 1 and r["schema_compliance"] == 0)
    sc_bad_without_invalid = sum(1 for r in rows if r["json_validity"] == 0 and r["schema_compliance"] == 1)
    return {"n": n, "schema_compliance_failures": invalid + valid_noncompliant - sc_bad_without_invalid, "invalid_json": invalid, "valid_json_but_noncompliant": valid_noncompliant,
            "schema_compliant_although_json_invalid": sc_bad_without_invalid}


def trailing_diagnostics(rows):
    """For invalid-JSON predictions whose parser error is 'Extra data': is the complete first JSON value equal to the reference? Diagnostic only; no score is changed."""
    out = Counter()
    for r in rows:
        if r["json_validity"] == 1:
            continue
        form = A.invalid_json_form(r)
        if form not in ("extra_closing_brackets", "extra_data_other"):
            continue
        out[form] += 1
        p = (r.get("prediction") or "").lstrip()
        try:
            obj, end = json.JSONDecoder().raw_decode(p)
        except ValueError:
            continue
        ref = reference_value(r)
        if ref is not None and obj == ref:
            out[form + "__first_value_equals_reference"] += 1
    return dict(out)


def format_and_length(rows):
    preds = [r.get("prediction") or "" for r in rows]
    em_rows = [r for r in rows if r["exact_match"] == 1]
    invalid = [r for r in rows if r["json_validity"] == 0]
    ratio = [len(r["prediction"] or "") / len(r["target"]) for r in rows if r.get("target")]
    unterminated = [r for r in invalid if bracket_depth_at_end(r.get("prediction") or "") > 0]
    return {
        "multiline_predictions": sum(1 for p in preds if multiline(p)),
        "multiline_among_exact_matches": sum(1 for r in em_rows if multiline(r.get("prediction"))),
        "exact_matches": len(em_rows),
        "prediction_chars": quantiles([len(p) for p in preds]),
        "prediction_to_reference_char_ratio": quantiles([round(x, 4) for x in ratio]),
        "chars_ge_4096": sum(1 for p in preds if len(p) >= LEN_BUDGET_EQUIV),
        "chars_ge_8192": sum(1 for p in preds if len(p) >= LEN_PROXY_LOWER),
        "chars_ge_12288": sum(1 for p in preds if len(p) >= LEN_PROXY_UPPER),
        "invalid_json": len(invalid),
        "invalid_json_with_open_brackets_at_end": len(unterminated),
        "invalid_json_chars_ge_4096": sum(1 for r in invalid if len(r.get("prediction") or "") >= LEN_BUDGET_EQUIV),
        "invalid_json_open_brackets_and_chars_ge_4096": sum(1 for r in unterminated if len(r.get("prediction") or "") >= LEN_BUDGET_EQUIV),
        "invalid_json_chars_ge_8192": sum(1 for r in invalid if len(r.get("prediction") or "") >= LEN_PROXY_LOWER),
        "invalid_json_chars_ge_12288": sum(1 for r in invalid if len(r.get("prediction") or "") >= LEN_PROXY_UPPER),
        "invalid_json_open_brackets_and_chars_ge_8192": sum(1 for r in unterminated if len(r.get("prediction") or "") >= LEN_PROXY_LOWER),
    }


def valid_json_wrong_content(rows):
    """For valid-JSON predictions that are not exact matches: top-level key set against the reference (objects only); descriptive."""
    c = Counter()
    for r in rows:
        if r["json_validity"] != 1 or r["exact_match"] == 1:
            continue
        try:
            pred = json.loads(r["prediction"])
        except ValueError:
            continue
        ref = reference_value(r)
        if isinstance(pred, dict) and isinstance(ref, dict):
            extra, missing = set(pred) - set(ref), set(ref) - set(pred)
            c["objects_compared"] += 1
            c["extra_top_level_keys"] += bool(extra)
            c["missing_top_level_keys"] += bool(missing)
            c["same_top_level_keys"] += not extra and not missing
        else:
            c["not_both_objects"] += 1
    return dict(c)


def transitions(rows_a, rows_b, cat):
    A_, B_ = {r["example_id"]: r for r in rows_a}, {r["example_id"]: r for r in rows_b}
    out = {"all": Counter()}
    for f in FAMILIES:
        out[f] = Counter()
    for i, ra in A_.items():
        key = f"{cat(ra)}>{cat(B_[i])}"
        out["all"][key] += 1
        out[ra["family"]][key] += 1
    return {k: dict(v) for k, v in out.items()}


def pick(rows_x, rows_y, cond, family, k, seed):
    X_, Y_ = {r["example_id"]: r for r in rows_x}, {r["example_id"]: r for r in rows_y}
    cell = [i for i in X_ if X_[i]["family"] == family and cond(X_[i], Y_[i])]
    return sorted(cell, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())[:k]


def clip(text, n=500):
    text = text or ""
    return text if len(text) <= n else text[:n] + f" ... [{len(text) - n} more characters]"


def csv_write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--frozen-groups", required=True)
    ap.add_argument("--dataset-dir")
    ap.add_argument("--public-out", required=True)
    ap.add_argument("--private-out", required=True)
    ap.add_argument("--bootstrap", type=int, default=BOOT)
    a = ap.parse_args(argv)
    runs = {}
    for spec in a.runs:
        n, _, d = spec.partition("=")
        runs[n] = A.load_run(d)
    for need in ("Base", "R0", "R1"):
        if need not in runs:
            ap.error("--runs must name Base, R0 and R1")
    frozen = A.load_frozen(a.frozen_groups)
    checks = A.integrity_checks(runs, frozen, a.dataset_dir)
    bad = [c for c in checks if not c["ok"]]
    print(f"integrity: {len(checks) - len(bad)}/{len(checks)} checks passed")
    if bad:
        for c in bad:
            print("FAILED:", c["name"], "|", c["detail"])
        print("Stopping: nothing was analysed.")
        return 2
    schema_of = frozen["schema_of"]
    allids = sorted(frozen["features"])
    rows = {m: r["rows"] for m, r in runs.items()}
    pairs = [("R1", "R0"), ("R0", "Base"), ("R1", "Base")]
    out = {"meta": {"seed": SEED, "bootstrap_replicates": a.bootstrap, "models": {m: r["name"] for m, r in runs.items()},
                    "length_thresholds_characters": {"budget_equivalent_heuristic": LEN_BUDGET_EQUIV, "heuristic_lower": LEN_PROXY_LOWER, "heuristic_upper": LEN_PROXY_UPPER},
                    "note": "descriptive diagnostics from stored metrics and predictions; no score, trimming or post-processing was changed; token counts and finish reasons of the predictions are not recorded"},
           "integrity_checks_passed": len(checks)}
    subsets = {"all": allids}
    for f in FAMILIES:
        subsets[f] = [i for i in allids if frozen["groups"][i]["family"] == f]
    out["decomposition"] = {k: ratio_bootstrap(rows, ids, schema_of, pairs, a.bootstrap, SEED, f"tradeoff:{k}") for k, ids in subsets.items()}
    out["schema_compliance_failure_composition"] = {m: {"all": failure_composition(rs), **{f: failure_composition([r for r in rs if r["family"] == f]) for f in FAMILIES}} for m, rs in rows.items()}
    out["categories"] = {m: {"all": dict(Counter(A.categorise(r) for r in rs)), **{f: dict(Counter(A.categorise(r) for r in rs if r["family"] == f)) for f in FAMILIES}} for m, rs in rows.items()}
    out["category_transitions"] = {f"{x}>{y}": transitions(rows[x], rows[y], A.categorise) for x, y in (("Base", "R0"), ("Base", "R1"), ("R0", "R1"))}
    out["invalid_json_forms"] = {m: A.invalid_json_forms(rs) for m, rs in rows.items()}
    out["trailing_content_diagnostics"] = {m: trailing_diagnostics(rs) for m, rs in rows.items()}
    out["format_and_length"] = {m: format_and_length(rs) for m, rs in rows.items()}
    out["valid_json_not_exact_match_key_sets"] = {m: valid_json_wrong_content(rs) for m, rs in rows.items()}
    # Base valid JSON but not exact, and adapters exact where Base is not
    B_ = {r["example_id"]: r for r in rows["Base"]}
    cross = {}
    for m in ("R0", "R1"):
        cross[m] = {"adapter_exact_base_not": Counter(), "adapter_exact_base_not__base_category": Counter(), "base_exact_adapter_not": Counter(), "base_exact_adapter_not__adapter_category": Counter()}
        for r in rows[m]:
            b = B_[r["example_id"]]
            if r["exact_match"] == 1 and b["exact_match"] == 0:
                cross[m]["adapter_exact_base_not"][r["family"]] += 1
                cross[m]["adapter_exact_base_not__base_category"][A.categorise(b)] += 1
            if b["exact_match"] == 1 and r["exact_match"] == 0:
                cross[m]["base_exact_adapter_not"][r["family"]] += 1
                cross[m]["base_exact_adapter_not__adapter_category"][A.categorise(r)] += 1
        cross[m] = {k: dict(v) for k, v in cross[m].items()}
    out["base_versus_adapter_discordant"] = cross
    os.makedirs(a.public_out, exist_ok=True)
    json.dump(out, open(os.path.join(a.public_out, "tradeoff.json"), "w"), indent=1)
    t = os.path.join(a.public_out, "tables")
    rows_csv = []
    for k, v in out["decomposition"].items():
        for m, q in v["models"].items():
            for name, e in q.items():
                rows_csv.append([k, m, name, f"{e['value'] * 100:.2f}", f"{e['ci95'][0] * 100:.2f}", f"{e['ci95'][1] * 100:.2f}"])
    csv_write(os.path.join(t, "tradeoff_decomposition_models.csv"), ["subset", "model", "quantity", "value_pct", "ci_lo_pct", "ci_hi_pct"], rows_csv)
    rows_csv = []
    for k, v in out["decomposition"].items():
        for pr, q in v["pairs"].items():
            for name, e in q.items():
                rows_csv.append([k, pr, name, f"{e['diff'] * 100:+.2f}", f"{e['ci95'][0] * 100:+.2f}", f"{e['ci95'][1] * 100:+.2f}", f"{e['p']:.4g}"])
    csv_write(os.path.join(t, "tradeoff_decomposition_pairs.csv"), ["subset", "pair", "quantity", "diff_pp", "ci_lo_pp", "ci_hi_pp", "bootstrap_p_unadjusted"], rows_csv)
    rows_csv = [[m, f, form, n] for m, d in out["invalid_json_forms"].items() for f, c in d.items() for form, n in c.items()]
    csv_write(os.path.join(t, "tradeoff_invalid_json_forms.csv"), ["model", "family", "form", "count"], rows_csv)
    rows_csv = [[m, f, c, n] for m, d in out["categories"].items() for f, cs in d.items() for c, n in cs.items()]
    csv_write(os.path.join(t, "tradeoff_failure_categories.csv"), ["model", "family", "category", "count"], rows_csv)
    rows_csv = [[pr, f, tr, n] for pr, d in out["category_transitions"].items() for f, cs in d.items() for tr, n in cs.items()]
    csv_write(os.path.join(t, "tradeoff_category_transitions.csv"), ["pair_from_to", "family", "category_from>to", "count"], rows_csv)
    # private examples (fixed, judgement-free selection)
    os.makedirs(a.private_out, exist_ok=True)
    lines = ["# Trade-off examples (private; contains model outputs; selection = smallest sha256(seed:example_id) per cell, k=3, no judgement)", ""]
    cells = [("Base valid JSON but not exact, R1 exact", "Base", "R1", lambda x, y: x["json_validity"] == 1 and x["exact_match"] == 0 and y["exact_match"] == 1),
             ("R1 invalid JSON, Base valid JSON", "R1", "Base", lambda x, y: x["json_validity"] == 0 and y["json_validity"] == 1),
             ("R1 exact, Base invalid JSON or not exact (other than the first cell)", "R1", "Base", lambda x, y: x["exact_match"] == 1 and y["json_validity"] == 0)]
    for title, x, y, cond in cells:
        for f in FAMILIES:
            ids = pick(rows[x], rows[y], cond, f, 3, SEED)
            lines += [f"## {title} - {f} ({len(ids)} shown)", ""]
            X_, Y_ = {r["example_id"]: r for r in rows[x]}, {r["example_id"]: r for r in rows[y]}
            for i in ids:
                lines += [f"### {i}", f"- {x}: category {A.categorise(X_[i])}; {y}: category {A.categorise(Y_[i])}", f"- reference: `{clip(X_[i].get('target'), 300)}`",
                          f"- {x} output: `{clip(X_[i].get('prediction'))}`", f"- {y} output: `{clip(Y_[i].get('prediction'))}`", ""]
    open(os.path.join(a.private_out, "tradeoff_examples.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("wrote", os.path.join(a.public_out, "tradeoff.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
