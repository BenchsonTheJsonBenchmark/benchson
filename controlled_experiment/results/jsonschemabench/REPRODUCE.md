# Reproduction commands (run from the repository root; Python environment with numpy, matplotlib, pyarrow, jsonschema 4.26.0)

    # 1. integrity + all tables (reads the downloaded results read-only; ~3 minutes; needs outputs/jsb_full_5bd0f46 parquet files for the independent re-scoring)
    python controlled_experiment/scripts/analyze_jsb_final.py --results <downloaded-results-dir> --out controlled_experiment/results/jsonschemabench
    # 2. figures (reads only the CSV tables of this package)
    python controlled_experiment/scripts/make_jsb_final_figures.py --package controlled_experiment/results/jsonschemabench
    # 3. checksums
    python controlled_experiment/scripts/make_jsb_final_checksums.py --package controlled_experiment/results/jsonschemabench
    # 4. tests
    python -m unittest controlled_experiment.tests.test_jsb_final_analysis controlled_experiment.tests.test_jsb_eval

The pre-specified analysis (`analyze_jsb.py`) is unchanged and its stored output is authoritative. Bootstrap: B=10,000, seed 20261220, cluster = canonical schema content hash.
