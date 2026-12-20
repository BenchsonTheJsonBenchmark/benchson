"""Assemble controlled_experiment/results/extended_test_v2/ from the public part of the final three-model analysis.

Reads only <analysis>/public/ (aggregate tables, figures, results.json, tradeoff.json, integrity_report.json). It never reads the private/ directory,
raw predictions or the dataset. Every number in the generated README tables is read from the published CSV files, not typed.

  python build_extv2_results_dir.py --public <analysis>/three_model/public --out controlled_experiment/results/extended_test_v2
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys

FIGURES = [
    ("fig1_overall_performance_three_models", "Overall performance of Base, R0 and R1: Hard-9 unweighted, All-21 unweighted and row-weighted exact match with 95% intervals."),
    ("fig2_by_family_three_models", "Exact match by task family (create, fix, modify) for the three models."),
    ("fig3_by_length_three_models", "Exact match by frozen prompt-length group (short, medium, long) for the three models."),
    ("fig4_by_structural_complexity_three_models", "Exact match by frozen structural-complexity group (low, medium, high) for the three models."),
    ("fig5_by_tier_three_models", "Exact match by source tier (Github_easy ... schemas) for the three models."),
    ("fig6_paired_improvements_regressions_three_models", "Paired improvements and regressions (examples gained and lost) for the three pairs."),
    ("fig7_difference_confidence_intervals_three_models", "Paired differences in percentage points with 95% schema-clustered bootstrap intervals for the three pairs, overall and by stratum."),
    ("fig8_error_analysis", "Exclusive outcome categories per model (correct, content mismatch, schema violation, invalid JSON, wrong or partial change)."),
    ("fig9_quality_tradeoff", "JSON validity, schema compliance, semantic fidelity and exact match side by side: the Base versus adapter trade-off."),
]
MODELS = ("Base", "R0", "R1")
PAIRS = ("R1_minus_R0", "R0_minus_Base", "R1_minus_Base")
TABLE_KINDS = {
    "category_transitions_all": "Paired outcome-category transitions (counts of examples moving between exclusive outcome categories) for the pair.",
    "endpoints_and_sensitivity": "The 14 endpoints per pair re-estimated on sensitivity subsets (all rows, original rows only, new rows only, without structure-only flagged rows, without long references, without resumed rows).",
    "family_contrast": "Difference-in-differences between task families for the pair (row-weighted exact match).",
    "overall_endpoints": "The 14 overall endpoints for the pair: values of both models, difference, 95% interval, relative difference, bootstrap p and Holm p.",
    "strata_family": "Exact-match difference by task family (create, fix, modify) with paired counts and p values.",
    "strata_length_4level_supplementary": "Supplementary four-level prompt-length strata, not a pre-specified group.",
    "strata_length_group": "Exact-match difference by frozen length group (short, medium, long).",
    "strata_length_x_structural_exploratory": "Exploratory cross of length group and structural-complexity group; small cells are flagged (small_cell).",
    "strata_origin": "Exact-match difference for retained original rows (436) versus new rows (1,664).",
    "strata_structural_complexity": "Exact-match difference by frozen structural-complexity group (low, medium, high).",
    "strata_task": "Exact-match difference for each of the 21 tasks (family x tier).",
    "strata_tier": "Exact-match difference by source tier.",
}
TRADEOFF_TABLES = {
    "tradeoff_category_transitions": "Per-pair movement between exclusive outcome categories, by family.",
    "tradeoff_decomposition_models": "Per model: JSON validity, schema compliance, semantic fidelity and exact match, unconditional and conditional on valid JSON or compliance, with 95% intervals.",
    "tradeoff_decomposition_pairs": "Paired differences of the decomposition quantities between models, with intervals (conditional quantities are descriptive; models are valid on different subsets).",
    "tradeoff_failure_categories": "Counts of exclusive outcome categories per model and family.",
    "tradeoff_invalid_json_forms": "Counts of invalid-JSON forms (parser message classes) per model and family.",
}
FORBIDDEN = re.compile(r"bx2__|example_id|/home/|/Users/|/sessions/|elhayanb|PycharmProjects|ibm-benchson|hf_[A-Za-z0-9]{12}|Bearer ")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scrub(obj):
    """Replace personal filesystem paths by a placeholder; everything else is unchanged."""
    if isinstance(obj, str):
        return re.sub(r"/(?:home|Users|sessions)/[^\s'\",)}]+", "<run-directory>", obj)
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {scrub(k) if isinstance(k, str) else k: scrub(v) for k, v in obj.items()}
    return obj


class T:
    """Lookup over the published CSV tables."""

    def __init__(self, tdir):
        self.d = tdir

    def t(self, name):
        return rows(os.path.join(self.d, name + ".csv"))

    def overall(self, pair, endpoint):
        for r in self.t(pair + "_overall_endpoints"):
            if r["endpoint"] == endpoint:
                return r
        raise KeyError((pair, endpoint))

    def level(self, model, endpoint):
        for pair in PAIRS:
            a, b = pair.split("_minus_")
            if model in (a, b):
                r = self.overall(pair, endpoint)
                return r["A_pct"] if model == a else r["B_pct"]

    def strata(self, kind, group, model):
        for pair in PAIRS:
            a, b = pair.split("_minus_")
            if model in (a, b):
                for r in self.t(f"{pair}_strata_{kind}"):
                    if r["group"] == group:
                        return r["A_pct"] if model == a else r["B_pct"]


def fmt_diff(r, p=False):
    s = f"{float(r['diff_pp']):+.2f} [{float(r['ci_lo_pp']):+.2f}, {float(r['ci_hi_pp']):+.2f}]"
    if p:
        pv = float(r["bootstrap_p"])
        s += ", p < 0.0002" if pv <= 0.0002 else f", p = {pv:.3g}"
    return s


def main_table(T_):
    eps = [("hard9_unweighted_em", "Hard-9 unweighted EM (primary for R1 - R0)", True), ("all21_unweighted_em", "All-21 unweighted EM", False),
           ("rowweighted_em", "row-weighted EM (all rows)", False), ("hard9_rowweighted_em", "Hard-9 row-weighted EM", False)]
    out = ["| endpoint (%) | Base | R0 | R1 | R1 - R0 [95% CI] | R0 - Base [95% CI] | R1 - Base [95% CI] |", "|---|---|---|---|---|---|---|"]
    for e, label, p in eps:
        out.append(f"| {label} | " + " | ".join(T_.level(m, e) for m in MODELS) + " | " + " | ".join(fmt_diff(T_.overall(pr, e), p) for pr in PAIRS) + " |")
    return "\n".join(out)


def quality_table(T_):
    eps = [("rowweighted_json_validity", "JSON validity"), ("rowweighted_schema_compliance", "schema compliance"), ("rowweighted_semantic_fidelity", "semantic fidelity"),
           ("rowweighted_change_fidelity_fix_modify", "change fidelity (fix and modify rows)")]
    out = ["| row-weighted quality (%) | Base | R0 | R1 | R1 - R0 [95% CI] | R0 - Base [95% CI] | R1 - Base [95% CI] |", "|---|---|---|---|---|---|---|"]
    for e, label in eps:
        out.append(f"| {label} | " + " | ".join(T_.level(m, e) for m in MODELS) + " | " + " | ".join(fmt_diff(T_.overall(pr, e)) for pr in PAIRS) + " |")
    return "\n".join(out)


def strata_table(T_, kind, groups, title):
    out = [f"| {title} | n | Base | R0 | R1 | R1 - R0 [95% CI] | R0 - Base [95% CI] | R1 - Base [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        rr = {pr: [r for r in T_.t(f"{pr}_strata_{kind}") if r["group"] == g][0] for pr in PAIRS}
        out.append(f"| {g} | {rr[PAIRS[0]]['n']} | " + " | ".join(T_.strata(kind, g, m) for m in MODELS) + " | " + " | ".join(fmt_diff(rr[pr]) for pr in PAIRS) + " |")
    return "\n".join(out)


def tradeoff_table(T_):
    dm = T_.t("tradeoff_decomposition_models")

    def v(model, q):
        for r in dm:
            if r["subset"] == "all" and r["model"] == model and r["quantity"] == q:
                return f"{float(r['value_pct']):.2f}"
    qs = [("json_validity", "JSON validity"), ("schema_compliance", "schema compliance"), ("semantic_fidelity", "semantic fidelity"), ("exact_match", "exact match"),
          ("schema_compliance_given_valid_json", "schema compliance given own valid JSON (descriptive)"), ("exact_match_given_valid_json", "exact match given own valid JSON (descriptive)")]
    out = ["| all 2,100 rows (%) | Base | R0 | R1 |", "|---|---|---|---|"]
    for q, label in qs:
        out.append(f"| {label} | " + " | ".join(v(m, q) for m in MODELS) + " |")
    fc = T_.t("tradeoff_failure_categories")
    inv = {m: sum(int(r["count"]) for r in fc if r["model"] == m and r["family"] == "all" and r["category"] == "invalid_json") for m in MODELS}
    return "\n".join(out), inv


README = """# Extended Test V2: results of Base, R0 and R1

Final aggregate results of the evaluation of three models on the frozen Benchson Extended Test Set V2 (2,100 examples, dataset revision `472c60324c2b`).
Every file in this directory is an aggregate; there are no per-example records, raw model predictions, prompts or example identifiers (see section 12).
An index of all files is in [ARTIFACT_INDEX.md](ARTIFACT_INDEX.md). Evidence labels: [V] verified by a check, [S] statistical result, [O] observation, [H] untested hypothesis, [D] design decision, [I] inference.

## 1. Research objectives

1. Does fine-tuning Granite 4.1 3B with LoRA on the Benchson JSON tasks (create, fix, modify) improve exact match over the unadapted model? (R0 versus Base, R1 versus Base.)
2. Does the expanded training set (R1) improve over the original training set (R0)? (R1 versus R0; the single pre-specified primary test.)
3. Do the gains hold across task families, prompt lengths and schema structural complexity, and what is the cost in JSON validity?

## 2. Models

| name | definition |
|---|---|
| Base | `ibm-granite/granite-4.1-3b` (revision `c0650403e44e78ec0262dab1c90914c65b196c4e`), no adapter |
| R0 | Base plus a LoRA adapter trained on the original 3,000-example training set (507 steps) |
| R1 | Base plus a LoRA adapter trained on the expanded 6,945-example training set (1,173 steps; best checkpoint at step 782) |

All three use the same prompts, decoding (greedy, `max_gen_toks = 4096`) and scoring. R0 and R1 differ in more than training volume (number of examples, steps, generator and composition of the added data, checkpoint selection), so R1 versus R0 cannot be attributed to dataset size alone.
The aLoRA arm (R2) is discontinued and outside the scope of this analysis; it is not evaluated here, and its code and historical documentation are preserved unchanged elsewhere in the repository.

## 3. Dataset expansion: 450 to 2,100 examples

The historical test split had 450 examples. Extended Test Set V2 has 2,100: 700 per family (create, fix, modify) over 21 tasks (7 source tiers x 3 families). 436 are retained original rows (14 original rows were excluded for canonical schema overlap with the R0/R1 training data) and 1,664 are newly generated (generator `openai/gpt-oss-120b`, validator `Qwen/Qwen3.5-35B-A3B-FP8`; the original pipeline used a 397B validator, a documented deviation).
Fourteen retained originals share only their structure with training data; they are flagged and kept as a sensitivity group. The dataset is frozen together with its length and structural-complexity groups, which were fixed before any model was evaluated. Hard-9 denotes the nine tasks Github_medium, Github_hard and schemas in each family (1,470 rows).
The dataset is evaluation-only and must not be used for training.

Dataset publication (private; access limited to authorized members of the `benchson-research` organization): Hugging Face dataset repository `benchson-research/benchson-data-experiments`, branch `extended-test-v2`, folder `extended_test_v2/`. Direct link: https://huggingface.co/datasets/benchson-research/benchson-data-experiments/tree/extended-test-v2 ; pinned upload commit `b93fe34a549929a5cca817401183085fa934b051` (https://huggingface.co/datasets/benchson-research/benchson-data-experiments/tree/b93fe34a549929a5cca817401183085fa934b051). Uploaded on 2026-12-20 and verified file by file against the local release (verification passed); `main` (head `7c74b2203a69fdf77614cc66fcbf12751de6b350`) and all other branches were not modified, and the repository remains private.
Loading, in short: `load_dataset("benchson-research/benchson-data-experiments", "create", split="test", revision="extended-test-v2")` (configs `create`, `fix`, `modify`, plus `id_map`, `groups`, `features`, `example_index` and `provenance`; requires a Hugging Face login with access to the private repository). The dataset card on that branch has the full instructions, the group definitions and the provenance. For reproducible work pin `revision="b93fe34a549929a5cca817401183085fa934b051"` instead of the branch name, because the branch head can move. The tree of the branch contains evaluation files only (the original training and historical test files were deleted on the branch; they remain in the repository history and on `main`).

## 4. Statistical methods [D]

Paired schema-clustered cluster bootstrap over 1,031 whole-schema clusters (rows of the three families that share a schema are resampled together), 10,000 replicates, seed 20261220, percentile 95% intervals, identical resamples for all pairs; p values of 0.0002 are at the resolution limit of the 10,000 replicates.
The primary endpoint is Hard-9 unweighted EM (mean exact match over the nine Hard-9 tasks). R1 versus R0 on this endpoint is the single pre-specified test (unadjusted p = 0.034). R0 versus Base and R1 versus Base were added after the R0/R1 analysis and are additional comparisons: Holm over these two (m = 2) gives 0.0004 each, and over all three pairs 0.0006.
Secondary endpoints (14 per pair), strata and sensitivity analyses are adjusted only within their own pair and dimension; nothing is adjusted across pairs. Intervals reflect example and schema sampling only; there is one training run per arm and one greedy generation per example, so seed variability is not included.

## 5. Overall and Hard-9 performance [S]

Percentage points; differences with 95% intervals.

{main_table}

![Overall performance](figures/fig1_overall_performance_three_models.png)

Both adapters improve exact match over Base with intervals far from zero. R1 is nominally above R0 on every exact-match endpoint, but the R1 - R0 interval on the primary endpoint has a lower bound close to zero and the All-21 unweighted interval includes zero, so the evidence for R1 over R0 is weak. On the 436 original rows alone, R1 - R0 on row-weighted EM is {orig_r1_r0}. Per-pair tables: [R1 - R0](tables/R1_minus_R0_overall_endpoints.csv), [R0 - Base](tables/R0_minus_Base_overall_endpoints.csv), [R1 - Base](tables/R1_minus_Base_overall_endpoints.csv).

## 6. Results by task family: create, fix, modify [S]

Row-weighted exact match (700 rows per family).

{family_table}

![By family](figures/fig2_by_family_three_models.png)

Both adapters beat Base in every family; the gain is largest in modify and smallest in fix. The only family-level R1 - R0 difference that survives Holm adjustment within its dimension is modify. Paired improvements and regressions:

![Paired improvements and regressions](figures/fig6_paired_improvements_regressions_three_models.png)

## 7. Sequence length and structural complexity [S]

Groups are frozen (length = Granite chat-template prompt tokens: short up to 1,024, medium 1,025 to 2,048, long above 2,048; structural complexity = tertiles of a five-feature schema score). Structural complexity describes the schema, not empirically established model difficulty. Row-weighted exact match.

{length_table}

![By length](figures/fig3_by_length_three_models.png)

{complexity_table}

![By structural complexity](figures/fig4_by_structural_complexity_three_models.png)

Adapters beat Base in every length and complexity group; the gain is smallest where prompts are long or schemas structurally complex, where all models are also least accurate. Results by source tier: [fig5](figures/fig5_by_tier_three_models.png) and the `strata_tier` tables. The length by complexity cross is exploratory (small cells are flagged).

## 8. Statistical significance and confidence intervals [S]

![Paired differences](figures/fig7_difference_confidence_intervals_three_models.png)

Exact paired counts and p values are in the `*_overall_endpoints.csv` and `*_strata_*.csv` tables (columns `bootstrap_p`, `holm_p`, `holm_p_within_dimension` and the supplementary `mcnemar_p_supplementary`, which ignores clustering). Multiplicity across pairs is in `results.json` under `multiplicity_across_pairs`. Sensitivity analyses (original rows only, new rows only, without structure-only flagged rows, without the 8 references above 2,048 tokens, without rows possibly served from interrupted attempts) are in the `*_endpoints_and_sensitivity.csv` tables.

## 9. JSON validity versus exact match [S, O]

{quality_table}

Base produces valid JSON far more often than the adapters but is correct less often. All numbers are computed from the stored metrics and predictions, with no rescoring or post-processing.

![Quality trade-off](figures/fig9_quality_tradeoff.png)

{tradeoff_table}

- [V] Invalid JSON out of 2,100: Base {inv_base}, R0 {inv_r0}, R1 {inv_r1}. Invalid JSON always scores 0 on schema compliance and semantic fidelity.
- [V] The decrease in schema compliance is entirely due to invalid JSON: compliance failures are Base 222 (17 invalid JSON + 205 valid but non-compliant), R0 293 (133 + 160), R1 282 (160 + 122).
- [V, descriptive] The conditional rows above compare different subsets of examples (Base is valid on 2,083, R0 on 1,967 and R1 on 1,940 examples), so they describe the models but are not paired comparisons; differences there may reflect which examples each model gets valid rather than model quality.
- [V] All Base outputs are multi-line pretty-printed JSON; R0 and R1 emit compact JSON. Scoring parses JSON, so formatting alone does not affect exact match.
- [O, inconclusive] Whether generation was cut by the 4,096-token budget can be neither established nor excluded: finish reasons and token counts were not recorded, and character counts are only a heuristic (11 of 133 R0, 12 of 160 R1 and 2 of 17 Base invalid outputs have at least 4,096 characters; most invalid outputs are short).
- [H, untested] Fine-tuning on compact JSON may weaken bracket balancing for long or deeply nested outputs or cause premature end of generation. The causes of invalid JSON remain hypotheses.

Outcome categories per model:

![Error analysis](figures/fig8_error_analysis.png)

## 10. Main conclusions

1. [S] Both LoRA adapters improve exact match over the unadapted Base model on the 2,100-example Extended Test Set V2, overall and in every family, length group and structural-complexity group (Hard-9 unweighted EM: Base {b_h9}, R0 {r0_h9}, R1 {r1_h9}).
2. [S] R1 versus R0 (the pre-specified primary test) is small and borderline: {primary_r1_r0} on Hard-9 unweighted EM (unadjusted); it is not significant on All-21 unweighted EM, and the clearest family-level difference is in modify.
3. [S, O] The adapters lose about 5 to 7 points of JSON validity relative to Base. Because invalid outputs score zero on every quality metric, a validity repair or constrained-decoding step could recover part of them; this is untested here.
4. [O] Gains are smaller on long prompts and structurally complex schemas.

## 11. Methodological limitations

- R0 and R1 differ in more than training volume (examples, steps, generator, added-data composition, checkpoint selection); the R1 - R0 difference cannot be attributed to dataset size alone.
- One training run per arm and one greedy generation per example: seed variability is not in any interval.
- The Base-versus-adapter comparison measures the effect of the whole fine-tuning recipe, not of any single factor.
- Comparisons involving Base are additional analyses added after the original analysis plan; the R1 - R0 Hard-9 result is the single original primary test and its lower bound is close to zero.
- Finish reasons and token counts of the predictions were not recorded; truncation cannot be conclusively determined.
- The 1,664 new examples were generated by language models and accepted by automatic gates (with a smaller validator than the original pipeline); there is no human validation of them. Licenses of the underlying schema sources are not audited separately.
- V2 uses `max_gen_toks = 4096`, against 2,048 in the historical evaluations; results are not directly comparable with the historical 450-row numbers, which must not be pooled with them.
- Some responses were generated after preemption and resumption of the cluster jobs and can differ in rare tokens from an uninterrupted run [I, not measured]; the resume-excluded sensitivity analysis is included for each pair.

## 12. Privacy and integrity

- Published here: aggregate tables (group-level counts and rates), figures, `results.json`, `tradeoff.json` and a path-scrubbed list of the integrity checks. No example identifiers, prompts, references, model outputs or per-example records are included. `SHA256SUMS.txt` lists every file.
- Integrity [V]: automated checks over the three runs and their archives passed before analysis (identical example ids, prompts, references, groups, base model revision and decoding; no adapter in the Base run; distinct adapters for R0 and R1); nothing was repaired or excluded. See `integrity_checks.json`.
- Local filesystem paths in the original integrity report were replaced by `<run-directory>`; nothing else was changed.

## 13. Further documentation

- Detailed methods, execution history and limits: [docs/test_extension.md](../../../docs/test_extension.md) (sections "V2 results: R0 versus R1" and "Final three-model comparison: Base, R0 and R1").
- Analysis code: `controlled_experiment/scripts/analyze_extv2.py`, `analyze_extv2_tradeoff.py`, `extv2_analysis.py`, `extv2_figures.py`; tests `controlled_experiment/tests/test_extv2_analysis.py` and `test_extv2_three_model.py`.
- Dataset publication: `controlled_experiment/scripts/build_extv2_publication.py` and the dataset card on the Hugging Face branch.
- The historical R0, R1 and June results (other directories under `controlled_experiment/results/`) are unchanged.
"""

INDEX_HEAD = """# Artifact index: Extended Test V2 results

All files are aggregates over the 2,100 frozen examples (dataset revision `472c60324c2b`). Models: Base, R0, R1. In a pair table named `X_minus_Y`, column `A_pct` is model X, `B_pct` is model Y and `diff_pp` is X minus Y in percentage points; `ci_lo_pp` and `ci_hi_pp` are the 95% schema-clustered bootstrap bounds. Checksums: `SHA256SUMS.txt`.

## Top-level files

| file | content |
|---|---|
| `README.md` | summary of objectives, models, results, trade-off, conclusions and limitations |
| `ARTIFACT_INDEX.md` | this index |
| `results.json` | final aggregate results of the three pairs (endpoints, strata, sensitivity, multiplicity across pairs, cache and preemption history) |
| `tradeoff.json` | trade-off diagnostics: decomposition of quality metrics, outcome categories and transitions, invalid-JSON forms, formatting and length diagnostics |
| `integrity_checks.json` | the automated integrity checks that passed before analysis, with local paths replaced by `<run-directory>` |
| `SHA256SUMS.txt` | SHA-256 of every other file in this directory |

## Figures (`figures/`, PNG at 300 dpi and PDF with the same stem)

| figure | content |
|---|---|
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pub, out = os.path.abspath(a.public), os.path.abspath(a.out)
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite")
    tdir = os.path.join(pub, "tables")
    tables = sorted(f[:-4] for f in os.listdir(tdir) if f.endswith(".csv"))
    want = {f"{p}_{k}" for p in PAIRS for k in TABLE_KINDS} | set(TRADEOFF_TABLES)
    if set(tables) != want:
        sys.exit(f"unexpected table set: {sorted(set(tables) ^ want)}")
    for f in FIGURES:
        for ext in ("png", "pdf"):
            if not os.path.isfile(os.path.join(pub, "figures", f"{f[0]}.{ext}")):
                sys.exit(f"missing figure {f[0]}.{ext}")
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    for f in FIGURES:
        for ext in ("png", "pdf"):
            shutil.copyfile(os.path.join(pub, "figures", f"{f[0]}.{ext}"), os.path.join(out, "figures", f"{f[0]}.{ext}"))
    for t in tables:
        shutil.copyfile(os.path.join(tdir, t + ".csv"), os.path.join(out, "tables", t + ".csv"))
    for name in ("results.json", "tradeoff.json"):
        shutil.copyfile(os.path.join(pub, name), os.path.join(out, name))
    rep = json.load(open(os.path.join(pub, "integrity_report.json"), encoding="utf-8"))
    with open(os.path.join(out, "integrity_checks.json"), "w", encoding="utf-8") as f:
        json.dump(scrub(rep), f, indent=1, ensure_ascii=False)
        f.write("\n")
    T_ = T(tdir)
    tt, inv = tradeoff_table(T_)
    orig = [r for r in T_.t("R1_minus_R0_strata_origin") if r["group"] == "original"][0]
    text = README.format(
        main_table=main_table(T_), quality_table=quality_table(T_), family_table=strata_table(T_, "family", ["create", "fix", "modify"], "family"),
        length_table=strata_table(T_, "length_group", ["short", "medium", "long"], "length group"),
        complexity_table=strata_table(T_, "structural_complexity", ["low", "medium", "high"], "structural complexity"),
        tradeoff_table="Decomposition over all rows (%):\n\n" + tt, orig_r1_r0=fmt_diff(orig), inv_base=inv["Base"], inv_r0=inv["R0"], inv_r1=inv["R1"],
        b_h9=T_.level("Base", "hard9_unweighted_em"), r0_h9=T_.level("R0", "hard9_unweighted_em"), r1_h9=T_.level("R1", "hard9_unweighted_em"),
        primary_r1_r0=fmt_diff(T_.overall("R1_minus_R0", "hard9_unweighted_em"), True))
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)
    idx = INDEX_HEAD + "".join(f"| `{n}` | {d} |\n" for n, d in FIGURES)
    idx += "\n## Tables (`tables/`, aggregate CSV)\n\nOne table of each kind exists per pair (prefix `R1_minus_R0_`, `R0_minus_Base_` or `R1_minus_Base_`).\n\n| file suffix | content |\n|---|---|\n"
    idx += "".join(f"| `<pair>_{k}.csv` | {d} |\n" for k, d in TABLE_KINDS.items())
    idx += "\nTrade-off tables (all models):\n\n| file | content |\n|---|---|\n" + "".join(f"| `{k}.csv` | {d} |\n" for k, d in TRADEOFF_TABLES.items())
    idx += "\nAggregate-only check: every table row is a group, endpoint, category or contrast with counts and rates; no table has an example identifier, example name, prompt or prediction column.\n"
    with open(os.path.join(out, "ARTIFACT_INDEX.md"), "w", encoding="utf-8") as f:
        f.write(idx)
    sums = []
    for r, _, fs in os.walk(out):
        for fn in fs:
            p = os.path.join(r, fn)
            rel = os.path.relpath(p, out)
            if rel != "SHA256SUMS.txt":
                sums.append(f"{sha256_file(p)}  {rel}\n")
    with open(os.path.join(out, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        f.writelines(sorted(sums, key=lambda s: s.split("  ", 1)[1]))
    bad = []
    for r, _, fs in os.walk(out):
        for fn in fs:
            if fn.endswith((".md", ".json", ".csv", ".txt")):
                m = FORBIDDEN.search(open(os.path.join(r, fn), encoding="utf-8").read())
                if m:
                    bad.append((os.path.relpath(os.path.join(r, fn), out), m.group()))
    if bad:
        sys.exit(f"forbidden content in {bad}")
    print(f"wrote {out}: {len(sums) + 1} files")


if __name__ == "__main__":
    main()
