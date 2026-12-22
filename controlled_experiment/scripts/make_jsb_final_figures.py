"""Figures for the JSONSchemaBench final analysis. Reads ONLY the CSV tables of the results package (so every plotted number is traceable to a table); writes PNG (300 dpi) and PDF.
Usage: python make_jsb_final_figures.py --package controlled_experiment/results/jsonschemabench
Colors: the validated model palette of extv2_figures.py (R0 blue, R1 orange, Base olive). Error bars are 95% schema-cluster bootstrap intervals (descriptive unless stated)."""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"R0": "#2a6fbb", "R1": "#d9730d", "Base": "#7a8f1e"}
INK, MUTED, GRID = "#1f2933", "#5f6b76", "#e3e7ea"
MODELS = ("Base", "R0", "R1")
POPS = ("official", "training_clean", "strict_unseen")
POP_L = {"official": "Official", "training_clean": "Training-Clean", "strict_unseen": "Strict Unseen"}
SUBS = ("Github_easy", "Github_medium", "Github_hard")
SUB_L = {"Github_easy": "Easy", "Github_medium": "Medium", "Github_hard": "Hard", "all": "All"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "figure.facecolor": "white"})


def rd(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def f(x):
    return float(x)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def perf_lookup(P, **kw):
    for r in P:
        if all(r[k] == str(v) for k, v in kw.items()):
            return r
    raise KeyError(kw)


def fig1(P, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, b in zip(axs, (256, 4096)):
        for i, m in enumerate(MODELS):
            for j, p in enumerate(POPS):
                r = perf_lookup(P, model=m, budget=b, population=p, subset="all")
                x = j + (i - 1) * 0.25
                ax.bar(x, f(r["schema_compliance"]), 0.23, color=COLORS[m], label=m if j == 0 else None)
                ax.errorbar(x, f(r["schema_compliance"]), yerr=[[f(r["schema_compliance"]) - f(r["schema_compliance_ci95_low"])], [f(r["schema_compliance_ci95_high"]) - f(r["schema_compliance"])]], color=INK, capsize=2, lw=1)
        ax.set_xticks(range(3), [f"{POP_L[p]}\nn={perf_lookup(P, model='Base', budget=b, population=p, subset='all')['n']}" for p in POPS])
        ax.set_title(f"Budget {b} tokens")
        ax.set_ylim(50, 90)
    axs[0].set_ylabel("Schema Compliance (%)")
    axs[0].legend(frameon=False, ncol=3, loc="upper left")
    fig.suptitle("Schema Compliance by model and population (95% cluster-bootstrap CI; descriptive; y-axis starts at 50)", y=1.02)
    save(fig, out, "fig1_schema_compliance_by_population")


def fig2(P, out):
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharey="row")
    for r_i, metric in enumerate(("schema_compliance", "json_validity")):
        for c_i, p in enumerate(POPS):
            ax = axs[r_i, c_i]
            for i, m in enumerate(MODELS):
                for s_i, s in enumerate(SUBS):
                    for b, hatch, alpha in ((256, "//", 0.55), (4096, None, 1.0)):
                        r = perf_lookup(P, model=m, budget=b, population=p, subset=s)
                        x = s_i + (i - 1) * 0.28 + (-0.06 if b == 256 else 0.06) * 0.0 + (0.0 if b == 4096 else 0.0)
                        off = (i - 1) * 0.28 + (-0.065 if b == 256 else 0.065)
                        ax.bar(s_i + off, f(r[metric]), 0.12, color=COLORS[m], alpha=alpha, hatch=hatch, edgecolor="white" if hatch else COLORS[m], lw=0.3)
            ax.set_xticks(range(3), [f"{SUB_L[s]}\nn={perf_lookup(P, model='Base', budget=4096, population=p, subset=s)['n']}" for s in SUBS])
            ax.set_title(POP_L[p], fontsize=9)
            if c_i == 0:
                ax.set_ylabel("Schema Compliance (%)" if metric == "schema_compliance" else "JSON Validity (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in MODELS] + [plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.55, hatch="//"), plt.Rectangle((0, 0), 1, 1, color=MUTED)]
    fig.legend(handles, list(MODELS) + ["256 tokens (hatched)", "4096 tokens (solid)"], frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Difficulty x budget x population (point estimates; strict-unseen Hard n=38)", y=1.0)
    fig.tight_layout()
    save(fig, out, "fig2_by_difficulty_and_budget")


def fig3(C, out):
    rows = [("R1-R0", "schema_compliance", "strict_unseen", 4096, "PRIMARY: R1-R0 Schema Compliance, Strict Unseen, 4096"),
            ("R1-R0", "schema_compliance", "strict_unseen", 256, "R1-R0 Schema Compliance, Strict Unseen, 256"),
            ("R0-Base", "schema_compliance", "strict_unseen", 4096, "R0-Base Schema Compliance, Strict Unseen, 4096"),
            ("R1-Base", "schema_compliance", "strict_unseen", 4096, "R1-Base Schema Compliance, Strict Unseen, 4096"),
            ("R1-R0", "schema_compliance", "training_clean", 4096, "R1-R0 Schema Compliance, Training-Clean, 4096"),
            ("R1-R0", "schema_compliance", "official", 4096, "R1-R0 Schema Compliance, Official, 4096"),
            ("R1-R0", "json_validity", "strict_unseen", 4096, "R1-R0 JSON Validity, Strict Unseen, 4096"),
            ("R0-Base", "json_validity", "strict_unseen", 4096, "R0-Base JSON Validity, Strict Unseen, 4096"),
            ("R1-Base", "json_validity", "strict_unseen", 4096, "R1-Base JSON Validity, Strict Unseen, 4096")]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (c, m, p, b, lab) in enumerate(rows):
        r = [x for x in C if x["contrast"] == c and x["metric"] == m and x["population"] == p and x["budget"] == str(b) and x["subset"] == "all"][0]
        col = COLORS["R1"] if m == "schema_compliance" else COLORS["R0"]
        ax.errorbar(f(r["difference_pp"]), -i, xerr=[[f(r["difference_pp"]) - f(r["ci95_low_pp"])], [f(r["ci95_high_pp"]) - f(r["difference_pp"])]], fmt="o", color=col, capsize=3)
        p_txt = ""
        if r.get("p_holm"):
            p_txt = f"Holm p={float(r['p_holm']):.3g}"
        elif r["status"].endswith("primary"):
            p_txt = f"p={float(r['p_unadjusted']):.3g} (primary)"
        ax.text(ax.get_xlim()[1] if False else 8.2, -i, f"{f(r['difference_pp']):+.2f} pp  {p_txt}", va="center", fontsize=8, color=MUTED)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks([-i for i in range(len(rows))], [x[4] for x in rows], fontsize=8)
    ax.set_xlim(-6, 14)
    ax.set_xlabel("Paired difference (percentage points), 95% cluster-bootstrap CI")
    ax.set_title("Pre-specified contrasts (Strict Unseen n=907, Training-Clean n=1000, Official n=1531)\nOrange: Schema Compliance, blue: JSON Validity; non-significance is not equivalence", fontsize=9)
    save(fig, out, "fig3_prespecified_contrasts")


def fig4(C, std, out):
    fig, ax = plt.subplots(figsize=(7.6, 4))
    for j, (b, mk) in enumerate(((256, "s"), (4096, "o"))):
        for i, p in enumerate(POPS):
            r = [x for x in C if x["contrast"] == "R1-R0" and x["metric"] == "schema_compliance" and x["population"] == p and x["budget"] == str(b) and x["subset"] == "all"][0]
            x = i + (j - 0.5) * 0.18
            ax.errorbar(x, f(r["difference_pp"]), yerr=[[f(r["difference_pp"]) - f(r["ci95_low_pp"])], [f(r["ci95_high_pp"]) - f(r["difference_pp"])]], fmt=mk, color=COLORS["R1"], capsize=3, label=f"{b} tokens (unstandardized)" if i == 0 else None)
    for i, p in enumerate(POPS):
        r = [x for x in std if x["contrast"] == "R1-R0" and x["metric"] == "schema_compliance" and x["population"] == p and x["budget"] == "4096" and x["weights"] == "strict_unseen_mix"][0]
        ax.errorbar(i + 0.3, f(r["std_difference_pp"]), yerr=[[f(r["std_difference_pp"]) - f(r["ci95_low_pp"])], [f(r["ci95_high_pp"]) - f(r["std_difference_pp"])]], fmt="D", color=MUTED, capsize=3,
                    label="4096, standardized to Strict-Unseen difficulty mix (exploratory)" if i == 0 else None)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(3), [f"{POP_L[p]}\nn={n}" for p, n in zip(POPS, (1531, 1000, 907))])
    ax.set_ylabel("R1 - R0 Schema Compliance (pp)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("R1 - R0 shrinks on cleaner populations; much of the Official gap is difficulty mix", fontsize=9)
    save(fig, out, "fig4_r1_minus_r0_across_populations")


def fig5(P, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, b in zip(axs, (256, 4096)):
        for m in MODELS:
            r = perf_lookup(P, model=m, budget=b, population="strict_unseen", subset="all")
            ax.errorbar(f(r["json_validity"]), f(r["schema_compliance"]), xerr=[[f(r["json_validity"]) - f(r["json_validity_ci95_low"])], [f(r["json_validity_ci95_high"]) - f(r["json_validity"])]],
                        yerr=[[f(r["schema_compliance"]) - f(r["schema_compliance_ci95_low"])], [f(r["schema_compliance_ci95_high"]) - f(r["schema_compliance"])]], fmt="o", color=COLORS[m], capsize=2, label=m, ms=7)
        ax.set_xlabel("JSON Validity (%)")
        ax.set_title(f"Strict Unseen (n=907), {b} tokens")
    axs[0].set_ylabel("Schema Compliance (%)")
    axs[0].legend(frameon=False)
    fig.suptitle("Validity / compliance, Strict Unseen: compliance differences are not significant (primary p=0.345);\nJSON Validity at 4096 is significantly lower for R0 and R1 than Base (axes truncated)", y=1.02, fontsize=9)
    save(fig, out, "fig5_validity_tradeoff")


def fig6(B_, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, metric in zip(axs, ("schema_compliance", "json_validity")):
        for i, m in enumerate(MODELS):
            for j, p in enumerate(("official", "strict_unseen")):
                r = [x for x in B_ if x["model"] == m and x["population"] == p and x["metric"] == metric and x["subset"] == "all"][0]
                x = j + (i - 1) * 0.25
                ax.bar(x, f(r["diff_4096_minus_256_pp"]), 0.23, color=COLORS[m], label=m if j == 0 else None)
                ax.errorbar(x, f(r["diff_4096_minus_256_pp"]), yerr=[[f(r["diff_4096_minus_256_pp"]) - f(r["ci95_low_pp"])], [f(r["ci95_high_pp"]) - f(r["diff_4096_minus_256_pp"])]], color=INK, capsize=2, lw=1)
        ax.set_xticks(range(2), ["Official\nn=1531", "Strict Unseen\nn=907"])
        ax.set_title("Schema Compliance" if metric == "schema_compliance" else "JSON Validity")
        ax.set_ylabel("4096 - 256 tokens (pp)")
    axs[0].legend(frameon=False, ncol=3)
    fig.suptitle("Generation-budget effect within model (descriptive, paired; no example got worse with the larger budget)", y=1.02, fontsize=9)
    save(fig, out, "fig6_budget_effects")


def fig7(LS, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, b in zip(axs, (256, 4096)):
        for i, m in enumerate(MODELS):
            for s_i, s in enumerate(SUBS):
                r = [x for x in LS if x["model"] == m and x["budget"] == str(b) and x["population"] == "official" and x["subset"] == s][0]
                ax.bar(s_i + (i - 1) * 0.25, f(r["inferred_length_stop_pct"]), 0.23, color=COLORS[m], label=m if s_i == 0 else None)
        ax.set_xticks(range(3), [f"{SUB_L[s]}\nn={[x for x in LS if x['budget']==str(b) and x['population']=='official' and x['subset']==s][0]['n']}" for s in SUBS])
        ax.set_title(f"Budget {b} (Official)")
    axs[0].set_ylabel("Inferred length-stop (% of examples)")
    axs[0].legend(frameon=False, ncol=3)
    fig.suptitle("Inferred length-stop (generated tokens >= budget - 2, from re-tokenized text; NOT an engine-reported finish reason)", y=1.02, fontsize=9)
    save(fig, out, "fig7_inferred_length_stop")


def fig8(E, out):
    labels = [("incomplete", "incomplete"), ("malformed_syntax", "malformed"), ("extra_closing_delimiters", "extra closers"), ("trailing_text", "trailing text"), ("unclassified", "unclassified")]
    cols = ["#4c78a8", "#e45756", "#f2b134", "#54a24b", "#9e9e9e"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, p in zip(axs, ("official", "strict_unseen")):
        pos, ticks = 0, []
        for m in MODELS:
            for b in (256, 4096):
                bottom = 0
                for (cat, lab), col in zip(labels, cols):
                    r = [x for x in E if x["model"] == m and x["budget"] == str(b) and x["population"] == p and x["category_kind"] == "invalid_json_primary" and x["category"] == cat][0]
                    v = f(r["pct_of_population"])
                    ax.bar(pos, v, 0.7, bottom=bottom, color=col, label=lab if (m, b) == ("Base", 256) else None, edgecolor="white", lw=0.5)
                    bottom += v
                ticks.append((pos, f"{m}\n{b}"))
                pos += 1
            pos += 0.5
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8)
        n = [x for x in E if x["population"] == p][0]["n"]
        ax.set_title(f"{POP_L[p]} (n={n})")
    axs[0].set_ylabel("Invalid JSON, % of population (primary label)")
    axs[0].set_ylim(0, 25)
    axs[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Invalid-JSON taxonomy (diagnostic labels; official scores unchanged)", y=1.02, fontsize=9)
    save(fig, out, "fig8_invalid_json_categories")
    labels2 = ["string_constraints", "wrong_type", "missing_required", "enum_or_const", "composition", "additional_properties", "other_classes"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    pal = ["#4c78a8", "#e45756", "#f2b134", "#54a24b", "#b279a2", "#72b7b2", "#9e9e9e"]
    for ax, p in zip(axs, ("official", "strict_unseen")):
        pos, ticks = 0, []
        for m in MODELS:
            for b in (256, 4096):
                rows = [x for x in E if x["model"] == m and x["budget"] == str(b) and x["population"] == p and x["category_kind"] == "schema_violation_primary"]
                d = {x["category"]: f(x["pct_of_population"]) for x in rows}
                vals = [d.get(c, 0) for c in labels2[:-1]]
                vals.append(sum(v for c, v in d.items() if c not in labels2[:-1]))
                bottom = 0
                for lab, v, col in zip(labels2, vals, pal):
                    ax.bar(pos, v, 0.7, bottom=bottom, color=col, label=lab if (m, b) == ("Base", 256) else None, edgecolor="white", lw=0.5)
                    bottom += v
                ticks.append((pos, f"{m}\n{b}"))
                pos += 1
            pos += 0.5
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8)
        ax.set_title(f"{POP_L[p]} (n={1531 if p == 'official' else 907})")
    axs[0].set_ylabel("Valid JSON violating schema, % of pop. (primary label)")
    axs[0].set_ylim(0, 31)
    axs[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle("Schema-violation taxonomy among valid JSON (best-match error class; other_classes includes array/numeric/object/format/exception)", y=1.02, fontsize=9)
    save(fig, out, "fig9_schema_violation_categories")


def fig10(I, out):
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    names = [r["source"] for r in I]
    w = 0.12
    cols = [COLORS["Base"], COLORS["R0"], COLORS["R1"], "#b8c46a", "#9ab6dc", "#f0b37a"]
    for i, r in enumerate(I):
        vals = [f(r["easy"]), f(r["medium"]), f(r["hard"])]
        ax.bar(np.arange(3) + (i - 2.5) * w, vals, w, color=cols[i], hatch="//" if "IBM" in r["source"] else None, edgecolor="white", label=r["source"].replace(" (values from the project brief)", "").replace(" (Official, 256)", " 256"))
    ax.set_xticks(range(3), ["Easy\nn=577", "Medium\nn=586", "Hard\nn=368"])
    ax.set_ylabel("Schema Compliance (%)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    ax.set_title("Historical IBM A2 (hatched; values from the project brief) vs this work, Official 256 tokens\nNot statistically controlled; V1/V2 are not R0/R1; IBM protocol incompletely documented", fontsize=8.5)
    save(fig, out, "fig10_ibm_historical_vs_official_256")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    a = ap.parse_args(argv)
    T, out = os.path.join(a.package, "tables"), os.path.join(a.package, "figures")
    os.makedirs(out, exist_ok=True)
    P = rd(os.path.join(T, "A_performance_by_model_budget_population_subset.csv"))
    C = rd(os.path.join(T, "A_contrasts_all.csv"))
    fig1(P, out), fig2(P, out), fig3(C, out)
    fig4(C, rd(os.path.join(T, "B_difficulty_standardized_contrasts.csv")), out)
    fig5(P, out)
    fig6(rd(os.path.join(T, "C_budget_effects.csv")), out)
    fig7(rd(os.path.join(T, "C_inferred_length_stop.csv")), out)
    fig8(rd(os.path.join(T, "D_error_taxonomy.csv")), out)
    fig10(rd(os.path.join(T, "E_ibm_historical_comparison.csv")), out)
    print(sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
