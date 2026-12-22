# Artifact index (controlled_experiment/results/jsonschemabench)
| File | Content |
|---|---|
| README.md | findings, evidence labels, limitations |
| REPRODUCE.md | commands |
| integrity_checks.json | 61 integrity checks + SHA-256 of the downloaded run artifacts (not included here) |
| results.json | run configuration, pre-specified primary and S1-S5 results (copied from analysis.json), overlap-group counts, notes |
| tables/A_performance_by_model_budget_population_subset.csv | every cell: n, Schema Compliance and JSON Validity with 95% cluster-bootstrap CI |
| tables/A_contrasts_all.csv | all paired contrasts x budgets x populations x subsets x metrics; p only for pre-specified ones |
| tables/B_performance_by_overlap_group.csv | mutually exclusive overlap groups x model x budget x subset |
| tables/B_difficulty_standardized_contrasts.csv, B_official_vs_strict_decomposition.csv | exploratory difficulty standardization and descriptive decomposition |
| tables/C_budget_effects.csv, C_generated_token_distributions.csv, C_inferred_length_stop.csv, C_outcome_by_inferred_finish_256.csv | budget analysis (finish reasons inferred) |
| tables/D_error_taxonomy.csv, D_invalid_by_inferred_finish.csv, D_paired_disagreements.csv | diagnostic error taxonomy (counts only; no prediction text) |
| tables/E_ibm_historical_comparison.csv | IBM A2 historical vs this work, Official 256 |
| figures/fig1..fig10 (.png 300 dpi, .pdf) | schema compliance by population; difficulty x budget; pre-specified contrasts; R1-R0 across populations; validity trade-off; budget effects; inferred length-stop; invalid-JSON and schema-violation categories; IBM comparison |
| SHA256SUMS.txt | checksums of every file above |
Code: controlled_experiment/scripts/{analyze_jsb_final.py, jsb_final_lib.py, jsb_diagnostics.py, make_jsb_final_figures.py, make_jsb_final_checksums.py}; tests: controlled_experiment/tests/test_jsb_final_analysis.py.
