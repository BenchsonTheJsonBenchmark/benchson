"""Publication figures for the Extended Test V2 paired analysis (reads the aggregate results.json written by analyze_extv2.py; never reads predictions).

  python3 extv2_figures.py --results <public>/results.json --pair R1_minus_R0 --out <public>/figures

Light background, English labels, PNG (300 dpi) and PDF, group sample sizes in every group label. Colours are fixed per model so that adding Base or R2 later
does not repaint R0 and R1. R0 and R1 (blue/orange) were checked with the project's palette validator (colour-vision separation and contrast pass on white);
a figure with three or more models must be re-validated before publication.
Bars show the observed score; the 95% intervals are for the paired DIFFERENCE (schema-clustered bootstrap) and appear in the forest and strata panels.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"R0": "#2a6fbb", "R1": "#d9730d", "Base": "#5b6670", "R2": "#8a4fb0"}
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(make(a.results, a.pair, a.out))
