"""Publication figures for the Extended Test V2 paired analysis (reads the aggregate results.json written by analyze_extv2.py; never reads predictions).

  python3 extv2_figures.py --results <public>/results.json --pair R1_minus_R0 --out <public>/figures

Light background, English labels, PNG (300 dpi) and PDF, group sample sizes in every group label. Colours are fixed per model so that adding a model never repaints
the others. The set Base (olive), R0 (blue), R1 (orange) passes the project's palette validator on a white surface (lightness band, chroma floor, colour-vision
separation, normal-vision floor, contrast); a grey Base failed the chroma and normal-vision checks and was replaced. R2 is outside the current research scope.
Three-model figures: python3 extv2_figures.py --results <results.json> --tradeoff <tradeoff.json> --three --out <dir>
Bars show the observed score; the 95% intervals are for the paired DIFFERENCE (schema-clustered bootstrap) and appear in the forest and strata panels.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"R0": "#2a6fbb", "R1": "#d9730d", "Base": "#7a8f1e", "R2": "#8a4fb0"}   # R2: outside the current scope, not validated with the others
INK, MUTED, GRID = "#1f2933", "#5f6b76", "#e3e7ea"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
NICE = {"hard9_unweighted_em": "Hard-9\nunweighted EM\n(primary)", "all21_unweighted_em": "All-21\nunweighted EM", "rowweighted_em": "Row-weighted\nEM (all rows)", "hard9_rowweighted_em": "Hard-9\nrow-weighted EM"}


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def grouped_bars(ax, labels, a_vals, b_vals, a_name, b_name, ylabel="Exact match (%)", ymax=None):
    x = np.arange(len(labels))
    w = 0.38
    ba = ax.bar(x - w / 2, b_vals, w - 0.03, color=COLORS.get(b_name, "#999"), label=b_name)
    bb = ax.bar(x + w / 2, a_vals, w - 0.03, color=COLORS.get(a_name, "#777"), label=a_name)
    for bars in (ba, bb):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax or min(100, max(max(a_vals), max(b_vals)) * 1.15 + 3))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", ncol=2)


def strata_fig(R, key, title, name, out, order=None, label_fn=None):
    tbl = R["strata"][key]
    keys = order or list(tbl)
    a, b = R["a"], R["b"]
    labels = [f"{(label_fn or (lambda g: g))(g)}\nn={tbl[g]['n']}" for g in keys]
    fig, ax = plt.subplots(figsize=(max(5.5, 1.5 * len(keys) + 2.5), 4.2))
    grouped_bars(ax, labels, [100 * tbl[g]["em"]["a"] for g in keys], [100 * tbl[g]["em"]["b"] for g in keys], a, b)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.text(0.01, -0.12, "Exact match per group (row-weighted). Groups are the frozen groups; n = examples.", fontsize=8, color=MUTED)
    save(fig, out, name)


def make(results_path, pair, out):
    res = json.load(open(results_path))
    R = res["pairs"][pair]
    a, b = R["a"], R["b"]
    full = R["sensitivity"]["all"]["endpoints"]
    # 1 overall
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.22})
    keys = list(NICE)
    grouped_bars(ax1, [NICE[k] for k in keys], [100 * full[k]["a"] for k in keys], [100 * full[k]["b"] for k in keys], a, b, ymax=92)
    ax1.set_title(f"Exact match, all {R['sensitivity']['all']['n']} examples", loc="left", fontsize=11)
    m2 = [("rowweighted_json_validity", "JSON validity"), ("rowweighted_schema_compliance", "Schema\ncompliance"), ("rowweighted_semantic_fidelity", "Semantic\nfidelity"),
          ("rowweighted_change_fidelity_fix_modify", "Change fidelity\n(fix + modify)")]
    grouped_bars(ax2, [l for _, l in m2], [100 * full[k]["a"] for k, _ in m2], [100 * full[k]["b"] for k, _ in m2], a, b, ylabel="Score (%)", ymax=118)
    ax2.set_title("Other metrics (row-weighted)", loc="left", fontsize=11)
    fig.text(0.01, -0.10, f"Differences and 95% intervals: see the forest plot. Change fidelity is defined for fix and modify rows only (n=1,400).", fontsize=8, color=MUTED)
    save(fig, out, "fig1_overall_performance")
    # 2-5 strata
    strata_fig(R, "family", "Exact match by task family", "fig2_by_family", out, order=["create", "fix", "modify"], label_fn=str.capitalize)
    strata_fig(R, "length_group", "Exact match by prompt length (frozen groups)", "fig3_by_length", out, order=["short", "medium", "long"],
               label_fn=lambda g: {"short": "Short\n(<=1,024 tokens)", "medium": "Medium\n(1,025-2,048)", "long": "Long\n(>2,048)"}[g])
    strata_fig(R, "structural_complexity", "Exact match by structural complexity (frozen groups)", "fig4_by_structural_complexity", out, order=["low", "medium", "high"], label_fn=str.capitalize)
    strata_fig(R, "tier", "Exact match by dataset tier", "fig5_by_tier", out, order=["Github_easy", "Github_medium", "Github_hard", "Glaiveai2K", "Kubernetes", "Snowplow", "schemas"],
               label_fn=lambda g: g.replace("_", "\n"))
    # 6 paired counts
    groups = [("All examples", None, None)] + [(f"Family: {g.capitalize()}", "family", g) for g in ("create", "fix", "modify")] + \
             [(f"Length: {g}", "length_group", g) for g in ("short", "medium", "long")] + [(f"Complexity: {g}", "structural_complexity", g) for g in ("low", "medium", "high")]
    rows = []
    for label, dim, g in groups:
        p = R["sensitivity"]["all"]["paired"]["exact_match"] if dim is None else R["strata"][dim][g]["paired"]
        n = p["n"]
        rows.append((f"{label} (n={n})", p["a_only"], p["b_only"]))
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [-r[2] for r in rows], color=COLORS.get(b), label=f"Correct only with {b} (regressions)", height=0.62)
    ax.barh(y, [r[1] for r in rows], color=COLORS.get(a), label=f"Correct only with {a} (improvements)", height=0.62)
    for yy, r in zip(y, rows):
        ax.text(-r[2] - 1, yy, str(r[2]), ha="right", va="center", fontsize=8)
        ax.text(r[1] + 1, yy, str(r[1]), ha="left", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.axvline(0, color=INK, lw=0.8)
    lim = max(max(r[1], r[2]) for r in rows) + 18
    ax.set_xlim(-lim, lim)
    ax.set_xticks(ax.get_xticks())
    ax.set_xticklabels([str(abs(int(t))) for t in ax.get_xticks()])
    ax.set_xlabel("Number of examples (exact match discordant pairs)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    ax.set_title("Paired improvements and regressions", loc="left", fontsize=11)
    save(fig, out, "fig6_paired_improvements_regressions")
    # 7 forest
    items = [("OVERALL ENDPOINTS", None)] + [(NICE[k].replace("\n", " "), full[k]) for k in NICE] + [("TASK FAMILY (exploratory)", None)]
    items += [(f"{g.capitalize()} (n={R['strata']['family'][g]['n']})", R["strata"]["family"][g]["em"]) for g in ("create", "fix", "modify")]
    items += [("LENGTH (pre-specified)", None)] + [(f"{g.capitalize()} (n={R['strata']['length_group'][g]['n']})", R["strata"]["length_group"][g]["em"]) for g in ("short", "medium", "long")]
    items += [("STRUCTURAL COMPLEXITY (pre-specified)", None)] + [(f"{g.capitalize()} (n={R['strata']['structural_complexity'][g]['n']})", R["strata"]["structural_complexity"][g]["em"]) for g in ("low", "medium", "high")]
    items += [("ORIGIN (exploratory)", None)] + [(f"{g.capitalize()} (n={R['strata']['origin'][g]['n']})", R["strata"]["origin"][g]["em"]) for g in ("original", "new")]
    items += [("SENSITIVITY: Hard-9 unweighted EM", None)] + [(f"{lab} (n={R['sensitivity'][k]['n']})", R["sensitivity"][k]["endpoints"]["hard9_unweighted_em"])
                                                            for k, lab in (("original_436", "Original examples only"), ("new_1664", "New examples only"), ("excl_flagged_14", "Without 14 flagged"),
                                                                           ("excl_long_refs_8", "Without 8 long references"), ("excl_both", "Without both sets"))]
    fig, ax = plt.subplots(figsize=(8.8, 0.3 * len(items) + 1.4))
    y = np.arange(len(items))[::-1]
    for yy, (lab, v) in zip(y, items):
        if v is None:
            ax.text(-9.4, yy, lab, fontsize=8, color=MUTED, fontweight="bold", va="center", ha="left")
            continue
        d, lo, hi = 100 * v["diff"], 100 * v["ci95"][0], 100 * v["ci95"][1]
        ax.plot([lo, hi], [yy, yy], color=COLORS.get(a), lw=2)
        ax.plot([d], [yy], "o", color=COLORS.get(a), ms=6, mec="white", mew=1)
        ax.text(1.02, yy, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", fontsize=8, va="center", ha="left", transform=ax.get_yaxis_transform())
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([("" if v is None else lab) for lab, v in items], fontsize=9)
    ax.set_xlim(-10, 10)
    ax.set_xlabel(f"Exact-match difference, {a} minus {b} (percentage points)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Paired differences ({a} - {b})", loc="left", fontsize=11)
    fig.text(0.01, -0.01, "Point and 95% schema-clustered bootstrap interval (right column). Intervals are not adjusted for multiplicity; see the tables for Holm-adjusted p values. Pre-specified: length and structural complexity.", fontsize=8, color=MUTED)
    save(fig, out, "fig7_difference_confidence_intervals")
    return sorted(os.listdir(out))


# ------------------------------------------------------------------ three-model figures (Base, R0, R1)
MODELS = ("Base", "R0", "R1")


def model_scores(res, dim, g, metric="em"):
    """Score of each model in one stratum, taken from the pair tables (R0 and Base from R0_minus_Base, R1 from R1_minus_Base)."""
    P = res["pairs"]
    return {"Base": P["R0_minus_Base"]["strata"][dim][g][metric]["b"], "R0": P["R0_minus_Base"]["strata"][dim][g][metric]["a"], "R1": P["R1_minus_Base"]["strata"][dim][g][metric]["a"]}


def model_overall(res, key):
    P = res["pairs"]
    e0, e1 = P["R0_minus_Base"]["sensitivity"]["all"]["endpoints"][key], P["R1_minus_Base"]["sensitivity"]["all"]["endpoints"][key]
    return {"Base": e0["b"], "R0": e0["a"], "R1": e1["a"]}


def multi_bars(ax, labels, series, ylabel="Exact match (%)", ymax=None, legend=True):
    """series: {model: [values in percent]}; one bar per model in each group, value labels on top."""
    x = np.arange(len(labels))
    k = len(series)
    w = 0.8 / k
    for j, (m, vals) in enumerate(series.items()):
        bars = ax.bar(x + (j - (k - 1) / 2) * w, vals, w - 0.03, color=COLORS[m], label=m)
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7 if k > 2 else 8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax or min(105, max(max(v) for v in series.values()) * 1.12 + 3))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if legend:
        ax.legend(frameon=False, loc="upper right", ncol=k)


def strata_fig3(res, dim, title, name, out, order, label_fn=None):
    tbl = res["pairs"]["R1_minus_R0"]["strata"][dim]
    labels = [f"{(label_fn or (lambda g: g))(g)}\nn={tbl[g]['n']}" for g in order]
    series = {m: [100 * model_scores(res, dim, g)[m] for g in order] for m in MODELS}
    fig, ax = plt.subplots(figsize=(max(6.5, 1.7 * len(order) + 2.8), 4.4))
    multi_bars(ax, labels, series)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.text(0.01, -0.12, "Exact match per group (row-weighted). Groups are the frozen groups; n = examples. Differences with 95% intervals: see the forest plot and the tables.", fontsize=8, color=MUTED)
    save(fig, out, name)


def make_three(results_path, tradeoff_path, out):
    res = json.load(open(results_path))
    td = json.load(open(tradeoff_path)) if tradeoff_path else None
    P = res["pairs"]
    # 1 overall
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.9), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.2})
    keys = list(NICE)
    multi_bars(ax1, [NICE[k] for k in keys], {m: [100 * model_overall(res, k)[m] for k in keys] for m in MODELS}, ymax=92)
    ax1.set_title("Exact match, all 2,100 examples", loc="left", fontsize=11)
    m2 = [("rowweighted_json_validity", "JSON validity"), ("rowweighted_schema_compliance", "Schema\ncompliance"), ("rowweighted_semantic_fidelity", "Semantic\nfidelity"),
          ("rowweighted_change_fidelity_fix_modify", "Change fidelity\n(fix + modify)")]
    multi_bars(ax2, [l for _, l in m2], {m: [100 * model_overall(res, k)[m] for k, _ in m2] for m in MODELS}, ylabel="Score (%)", ymax=118)
    ax2.set_title("Other metrics (row-weighted)", loc="left", fontsize=11)
    fig.text(0.01, -0.06, "Fine-tuning raises exact match but lowers JSON validity; see the error-analysis and trade-off figures. Change fidelity is defined for fix and modify rows only (n=1,400). Differences and 95% intervals: forest plot.", fontsize=8, color=MUTED)
    save(fig, out, "fig1_overall_performance_three_models")
    strata_fig3(res, "family", "Exact match by task family", "fig2_by_family_three_models", out, ["create", "fix", "modify"], str.capitalize)
    strata_fig3(res, "length_group", "Exact match by prompt length (frozen groups)", "fig3_by_length_three_models", out, ["short", "medium", "long"],
                lambda g: {"short": "Short\n(<=1,024 tokens)", "medium": "Medium\n(1,025-2,048)", "long": "Long\n(>2,048)"}[g])
    strata_fig3(res, "structural_complexity", "Exact match by structural complexity (frozen groups)", "fig4_by_structural_complexity_three_models", out, ["low", "medium", "high"], str.capitalize)
    strata_fig3(res, "tier", "Exact match by dataset tier", "fig5_by_tier_three_models", out, ["Github_easy", "Github_medium", "Github_hard", "Glaiveai2K", "Kubernetes", "Snowplow", "schemas"], lambda g: g.replace("_", "\n"))
    # 6 paired counts for the three comparisons
    pairs = [("R1_minus_R0", "R1 vs R0"), ("R0_minus_Base", "R0 vs Base"), ("R1_minus_Base", "R1 vs Base")]
    groups = [("All examples", None, None)] + [(f"Family: {g.capitalize()}", "family", g) for g in ("create", "fix", "modify")] + \
             [(f"Length: {g}", "length_group", g) for g in ("short", "medium", "long")] + [(f"Complexity: {g}", "structural_complexity", g) for g in ("low", "medium", "high")]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(groups))[::-1]
    for ax, (pk, plabel) in zip(axes, pairs):
        R = P[pk]
        a, b = R["a"], R["b"]
        cnt = [(R["sensitivity"]["all"]["paired"]["exact_match"] if dim is None else R["strata"][dim][g]["paired"]) for _l, dim, g in groups]
        ax.barh(y, [-c["b_only"] for c in cnt], color=COLORS[b], height=0.62, label=f"Correct only with {b}")
        ax.barh(y, [c["a_only"] for c in cnt], color=COLORS[a], height=0.62, label=f"Correct only with {a}")
        for yy, c in zip(y, cnt):
            ax.text(-c["b_only"] - 4, yy, str(c["b_only"]), ha="right", va="center", fontsize=7)
            ax.text(c["a_only"] + 4, yy, str(c["a_only"]), ha="left", va="center", fontsize=7)
        ax.axvline(0, color=INK, lw=0.8)
        lim_ = 190 if pk == "R1_minus_R0" else 380
        tick_max = int(lim_ // 100 * 100)
        ax.set_xticks(np.arange(-tick_max, tick_max + 1, 100))
        ax.set_xlim(-lim_, lim_)
        ax.set_title(plabel, loc="left", fontsize=10)
        ax.set_xlabel("Examples (exact-match discordant pairs)")
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xticklabels([str(abs(int(t))) for t in ax.get_xticks()], fontsize=8)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{l} (n={cnt['n']})" for (l, _d, _g), cnt in zip(groups, [(P['R1_minus_R0']['sensitivity']['all']['paired']['exact_match'] if d is None else P['R1_minus_R0']['strata'][d][g]['paired']) for _l, d, g in groups])])
    fig.suptitle("Paired improvements and regressions (exact match)", x=0.01, ha="left", fontsize=11, y=0.99)
    save(fig, out, "fig6_paired_improvements_regressions_three_models")
    # 7 forest: three comparisons per estimand (colour = first model of the pair, marker = pair)
    est = [("OVERALL ENDPOINTS", None)] + [(NICE[k].replace("\n", " "), ("e", k)) for k in NICE]
    est += [("TASK FAMILY (exploratory)", None)] + [(g.capitalize(), ("s", "family", g)) for g in ("create", "fix", "modify")]
    est += [("LENGTH (pre-specified)", None)] + [(g.capitalize(), ("s", "length_group", g)) for g in ("short", "medium", "long")]
    est += [("STRUCTURAL COMPLEXITY (pre-specified)", None)] + [(g.capitalize(), ("s", "structural_complexity", g)) for g in ("low", "medium", "high")]
    est += [("ORIGIN (exploratory)", None)] + [(g.capitalize(), ("s", "origin", g)) for g in ("original", "new")]
    markers = {"R1_minus_R0": ("o", -0.22), "R0_minus_Base": ("s", 0.0), "R1_minus_Base": ("D", 0.22)}
    fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(est) + 1.6))
    y = np.arange(len(est))[::-1]
    for yy, (lab, spec) in zip(y, est):
        if spec is None:
            ax.text(-5.8, yy, lab, fontsize=8, color=MUTED, fontweight="bold", va="center", ha="left", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=5)
            continue
        for pk, (mk, off) in markers.items():
            R = P[pk]
            v = R["sensitivity"]["all"]["endpoints"][spec[1]] if spec[0] == "e" else R["strata"][spec[1]][spec[2]]["em"]
            d, lo, hi = 100 * v["diff"], 100 * v["ci95"][0], 100 * v["ci95"][1]
            ax.plot([lo, hi], [yy + off * 0.8, yy + off * 0.8], color=COLORS[R["a"]], lw=1.8)
            ax.plot([d], [yy + off * 0.8], mk, color=COLORS[R["a"]], ms=5, mec="white", mew=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([("" if s is None else l) for l, s in est], fontsize=9)
    ax.set_xlim(-6, 24)
    ax.set_xlabel("Exact-match difference (percentage points)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker=markers[pk][0], color=COLORS[P[pk]["a"]], lw=1.8, ms=6, mec="white", label=lab) for pk, lab in pairs], frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8)
    ax.set_title("Paired differences with 95% intervals (first model minus second)", loc="left", fontsize=11)
    fig.text(0.01, -0.01, "Schema-clustered paired bootstrap (B=10,000). Intervals are not adjusted for multiplicity; the R1 vs R0 Hard-9 comparison is the original primary test, the Base comparisons are additional (Holm-adjusted p values in the tables).", fontsize=8, color=MUTED)
    save(fig, out, "fig7_difference_confidence_intervals_three_models")
    if td:
        tradeoff_figures(td, out)
    return sorted(os.listdir(out))


FORM_LABELS = {"delimiter_at_end": "Unexpected end (missing delimiter at end)", "delimiter_inside": "Missing delimiter inside", "extra_closing_brackets": "Extra closing brackets",
               "extra_data_other": "Other trailing content", "property_name": "Bad property name", "other": "Other"}
FORM_COLORS = ["#4c78a8", "#9ecae1", "#e45756", "#f2a6a4", "#b8a18a", "#c9ced3"]


def tradeoff_figures(td, out):
    dec = td["decomposition"]["all"]
    # 8 error analysis: (a) schema-compliance failure composition, (b) invalid-JSON forms, (c) failure categories
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"wspace": 0.38, "width_ratios": [1, 1.15, 1.3]})
    ax = axes[0]
    comp = td["schema_compliance_failure_composition"]
    inv = [comp[m]["all"]["invalid_json"] for m in MODELS]
    val = [comp[m]["all"]["valid_json_but_noncompliant"] for m in MODELS]
    x = np.arange(3)
    ax.bar(x, inv, 0.6, color="#e45756", label="Invalid JSON (counted as non-compliant)")
    ax.bar(x, val, 0.6, bottom=inv, color="#4c78a8", label="Valid JSON, violates the schema")
    for xi, i_, v_ in zip(x, inv, val):
        ax.text(xi, i_ / 2, str(i_), ha="center", va="center", color="white", fontsize=8)
        ax.text(xi, i_ + v_ / 2, str(v_), ha="center", va="center", color="white", fontsize=8)
        ax.text(xi, i_ + v_ + 6, str(i_ + v_), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Examples (of 2,100)")
    ax.set_title("(a) Schema-compliance failures", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 330)
    ax = axes[1]
    forms = list(FORM_LABELS)
    bottoms = np.zeros(3)
    for k, f in enumerate(forms):
        vals = np.array([sum(td["invalid_json_forms"][m][fam].get(f, 0) for fam in td["invalid_json_forms"][m]) for m in MODELS])
        ax.bar(x, vals, 0.6, bottom=bottoms, color=FORM_COLORS[k], label=FORM_LABELS[f])
        for xi, v_, b_ in zip(x, vals, bottoms):
            if v_ >= 9:
                ax.text(xi, b_ + v_ / 2, str(v_), ha="center", va="center", fontsize=7, color=INK)
        bottoms += vals
    for xi, t in zip(x, bottoms):
        ax.text(xi, t + 3, str(int(t)), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Invalid-JSON predictions")
    ax.set_title("(b) Form of the invalid JSON (parser message)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 190)
    ax = axes[2]
    cats = ["correct", "valid_content_mismatch", "valid_correct_change_other_differences", "valid_wrong_change", "schema_violation", "invalid_json"]
    clabel = {"correct": "Exact match", "valid_content_mismatch": "Valid, content differs (create)", "valid_correct_change_other_differences": "Valid, change right, other differences (fix/modify)",
              "valid_wrong_change": "Valid, wrong change (fix/modify)", "schema_violation": "Valid JSON, schema violation", "invalid_json": "Invalid JSON"}
    ccol = ["#54a24b", "#b0b8c0", "#9d9da1", "#7d8a96", "#4c78a8", "#e45756"]
    left = np.zeros(3)
    y = np.arange(3)[::-1]
    for c, col in zip(cats, ccol):
        vals = np.array([td["categories"][m]["all"].get(c, 0) for m in MODELS]) / 21.0
        ax.barh(y, vals, 0.6, left=left, color=col, label=clabel[c])
        for yy, v_, l_ in zip(y, vals, left):
            if v_ >= 4:
                ax.text(l_ + v_ / 2, yy, f"{v_:.0f}", ha="center", va="center", fontsize=7, color="white" if c in ("correct", "invalid_json", "schema_violation") else INK)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(MODELS)
    ax.set_xlabel("Share of the 2,100 examples (%)")
    ax.set_xlim(0, 100)
    ax.set_title("(c) Outcome categories (exclusive)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, -0.22, "Counts from the stored metrics and prediction texts; nothing was rescored or trimmed. Invalid JSON always has schema compliance 0 and semantic fidelity 0.", fontsize=8, color=MUTED)
    save(fig, out, "fig8_error_analysis")
    # 9 quality trade-off: unconditional metrics versus metrics among valid-JSON predictions, with 95% intervals
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"wspace": 0.2})
    for ax, title, qs in ((axes[0], "(a) All 2,100 examples", [("json_validity", "JSON\nvalidity"), ("schema_compliance", "Schema\ncompliance"), ("semantic_fidelity", "Semantic\nfidelity"), ("exact_match", "Exact\nmatch")]),
                          (axes[1], "(b) Among predictions with valid JSON", [("schema_compliance_given_valid_json", "Schema\ncompliance"), ("semantic_fidelity_given_valid_json", "Semantic\nfidelity"),
                                                                              ("exact_match_given_valid_json", "Exact\nmatch")])):
        k = len(MODELS)
        w = 0.8 / k
        xs = np.arange(len(qs))
        for j, m in enumerate(MODELS):
            vals = [100 * dec["models"][m][q]["value"] for q, _ in qs]
            err = np.array([[100 * (dec["models"][m][q]["value"] - dec["models"][m][q]["ci95"][0]), 100 * (dec["models"][m][q]["ci95"][1] - dec["models"][m][q]["value"])] for q, _ in qs]).T
            pos = xs + (j - (k - 1) / 2) * w
            ax.bar(pos, vals, w - 0.03, color=COLORS[m], label=m, yerr=err, error_kw={"lw": 1, "capsize": 2, "ecolor": INK})
            for xp, v_ in zip(pos, vals):
                ax.text(xp, v_ + 3.2, f"{v_:.1f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels([l for _, l in qs])
        ax.set_ylim(0, 122)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("Score (%)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=8)
    fig.text(0.01, -0.07, "Bars: observed score; whiskers: 95% schema-clustered bootstrap interval of each model's own score. Panel (b) is a conditional, descriptive view: each model's valid-JSON predictions come from a different subset of examples,\nso (b) is not a paired comparison. In (a), invalid JSON counts as non-compliant with zero semantic fidelity. Conditional intervals assume a non-empty denominator.", fontsize=8, color=MUTED)
    save(fig, out, "fig9_quality_tradeoff")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--pair")
    ap.add_argument("--tradeoff")
    ap.add_argument("--three", action="store_true", help="three-model figures (Base, R0, R1); needs a results.json with the pairs R1_minus_R0, R0_minus_Base and R1_minus_Base")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.three:
        print(make_three(a.results, a.tradeoff, a.out))
    else:
        if not a.pair:
            ap.error("--pair is required without --three")
        print(make(a.results, a.pair, a.out))
