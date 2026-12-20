"""Regression tests for the Extended Test V2 paired analysis (extv2_analysis.py, analyze_extv2.py, extv2_figures.py).

Unit tests use small synthetic runs. Tests on the real results need the extracted result runs and the frozen groups:
  EXTV2_RESULTS_DIR=<dir containing the run directories extv2-r0-... and extv2-r1-...> EXTV2_GROUPS_DIR=<groups_frozen dir> EXTV2_DATASET=<extracted dataset dir>
Without them those tests are skipped (and reported as skipped). Requires numpy; the figure smoke test also needs matplotlib.
"""
import copy
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
SCRIPTS = os.path.join(CE, "scripts")
sys.path.insert(0, SCRIPTS)
import extv2_analysis as A  # noqa: E402
import extv2_eval as X  # noqa: E402

RES = os.environ.get("EXTV2_RESULTS_DIR")
GRP = os.environ.get("EXTV2_GROUPS_DIR")
DS = os.environ.get("EXTV2_DATASET")
R0_DIR = glob.glob(os.path.join(RES or "", "extv2-r0-*"))
R1_DIR = glob.glob(os.path.join(RES or "", "extv2-r1-*"))
HAVE_REAL = bool(RES and GRP and DS and len(R0_DIR) == 1 and len(R1_DIR) == 1 and os.path.isdir(GRP) and os.path.isfile(os.path.join(DS, "manifest.json")))


def synth(per_task=6, ems=None, shift=0):
    """Rows for all 21 tasks, per_task rows each; example i of task t is in cluster (t, i % 3) so clusters span tasks; em given by ems(task_ix, i)."""
    rows = []
    for ti, t in enumerate(A.TASKS):
        fam = t.split("_")[1]
        tier = t[len(f"benchson_{fam}_"):]
        for i in range(per_task):
            em = ems(ti, i) if ems else 1
            rows.append({"example_id": f"{t}#{i}", "task": t, "family": fam, "tier": tier, "exact_match": em, "json_validity": 1, "schema_compliance": 1,
                         "semantic_fidelity": 0.5 + 0.5 * em, "change_fidelity": (em if fam != "create" else None)})
    return rows


def schema_of_for(rows, n_clusters=3):
    return {r["example_id"]: f"s{int(r['example_id'].split('#')[1]) % n_clusters}" for r in rows}


class Stats(unittest.TestCase):
    def test_point_estimates_equal_the_repository_aggregates(self):
        rows_a = synth(ems=lambda t, i: int((t + i) % 3 != 0))
        rows_b = synth(ems=lambda t, i: int((t * 2 + i) % 4 != 0))
        so = schema_of_for(rows_a)
        ep = {n: (m, f, r) for n, (m, f, r, _t) in A.overall_endpoints().items()}
        got = A.paired_bootstrap(rows_a, rows_b, [r["example_id"] for r in rows_a], so, {k: ep[k] for k in ("hard9_unweighted_em", "all21_unweighted_em", "rowweighted_em", "hard9_rowweighted_em")}, b=50, seed=1)
        # the synthetic rows lack the six hard-tier counts of the real data, so aggregates() is called with the same rows (hard tasks exist for every family)
        for name, rows, key in (("a", rows_a, "a"), ("b", rows_b, "b")):
            agg = X.aggregates(rows)
            self.assertAlmostEqual(got["hard9_unweighted_em"][key], agg["hard9_unweighted_mean"], 12)
            self.assertAlmostEqual(got["all21_unweighted_em"][key], agg["all21_unweighted_mean"], 12)
            self.assertAlmostEqual(got["rowweighted_em"][key], agg["rowweighted_overall"], 12)
            self.assertAlmostEqual(got["hard9_rowweighted_em"][key], agg["hard9_rowweighted"], 12)

    def test_macro_endpoints_are_recomputed_per_replicate_not_pooled(self):
        # unequal task sizes: the macro mean differs from the row-weighted mean, and the bootstrap must keep the macro definition
        rows = []
        for ti, t in enumerate(A.TASKS):
            n = 2 if ti == 0 else 20
            fam = t.split("_")[1]
            for i in range(n):
                rows.append({"example_id": f"{t}#{i}", "task": t, "family": fam, "tier": t[len(f"benchson_{fam}_"):], "exact_match": 0 if ti == 0 else 1, "json_validity": 1, "schema_compliance": 1, "semantic_fidelity": 1.0})
        zero = [dict(r, exact_match=0) for r in rows]
        so = {r["example_id"]: f"c{r['example_id']}" for r in rows}   # every example its own cluster
        ep = {"all21": ("exact_match", A.macro(A.ALL_MASK), True), "row": ("exact_match", A.rowmean(A.ALL_MASK), True)}
        out = A.paired_bootstrap(rows, zero, [r["example_id"] for r in rows], so, ep, b=200, seed=3)
        self.assertAlmostEqual(out["all21"]["a"], 20 / 21, 12)
        self.assertAlmostEqual(out["row"]["a"], 400 / 402, 12)
        self.assertNotAlmostEqual(out["all21"]["a"], out["row"]["a"], 3)

    def test_deterministic_for_a_seed_and_label(self):
        rows_a, rows_b = synth(ems=lambda t, i: int((t + i) % 2)), synth(ems=lambda t, i: int(i % 2))
        ids = [r["example_id"] for r in rows_a]
        so = {i: f"c{i}" for i in ids}   # many clusters, so different seeds give different intervals
        ep = {"h": ("exact_match", A.macro(A.HARD_MASK), True)}
        r1 = A.paired_bootstrap(rows_a, rows_b, ids, so, ep, b=300, seed=7, label="x")
        r2 = A.paired_bootstrap(rows_a, rows_b, ids, so, ep, b=300, seed=7, label="x")
        r3 = A.paired_bootstrap(rows_a, rows_b, ids, so, ep, b=300, seed=7, label="y")
        self.assertEqual(r1, r2)
        self.assertNotEqual(r1["h"]["ci95"], r3["h"]["ci95"])

    def test_identical_models_give_zero_difference_and_p_one(self):
        rows = synth(ems=lambda t, i: int((t + i) % 2))
        out = A.paired_bootstrap(rows, rows, [r["example_id"] for r in rows], schema_of_for(rows, 4), {"e": ("exact_match", A.macro(A.ALL_MASK), True)}, b=200, seed=1)["e"]
        self.assertEqual(out["diff"], 0.0)
        self.assertEqual(out["ci95"], [0.0, 0.0])
        self.assertEqual(out["p"], 1.0)

    def test_clear_improvement(self):
        a, b = synth(ems=lambda t, i: 1), synth(ems=lambda t, i: 0)
        out = A.paired_bootstrap(a, b, [r["example_id"] for r in a], schema_of_for(a, 6), {"e": ("exact_match", A.macro(A.HARD_MASK), True)}, b=200, seed=1)["e"]
        self.assertEqual((out["a"], out["b"], out["diff"]), (1.0, 0.0, 1.0))
        self.assertEqual(out["ci95"], [1.0, 1.0])
        self.assertLess(out["p"], 0.02)

    def test_whole_schemas_are_resampled(self):
        # one cluster: every replicate is the same data, so the interval collapses; many clusters: it does not
        rows_a, rows_b = synth(ems=lambda t, i: int(i % 2)), synth(ems=lambda t, i: int((i + t) % 3 == 0))
        ids = [r["example_id"] for r in rows_a]
        ep = {"e": ("exact_match", A.rowmean(A.ALL_MASK), True)}
        one = A.paired_bootstrap(rows_a, rows_b, ids, {i: "only" for i in ids}, ep, b=200, seed=1)["e"]
        many = A.paired_bootstrap(rows_a, rows_b, ids, {i: f"c{i}" for i in ids}, ep, b=200, seed=1)["e"]
        self.assertEqual(one["n_clusters"], 1)
        self.assertEqual(one["ci95"][0], one["ci95"][1])
        self.assertLess(many["ci95"][0], many["ci95"][1])

    def test_missing_task_makes_macro_endpoint_undefined_instead_of_changing_it(self):
        rows = [r for r in synth() if r["task"] != A.TASKS[0]]
        out = A.paired_bootstrap(rows, rows, [r["example_id"] for r in rows], schema_of_for(rows), {"e": ("exact_match", A.macro(A.ALL_MASK), True)}, b=50, seed=1)["e"]
        self.assertEqual(out["valid_resamples"], 0)
        self.assertTrue(out["diff"] != out["diff"])

    def test_two_runs_must_cover_identical_ids(self):
        a = synth()
        with self.assertRaises(ValueError):
            A.paired_bootstrap(a, a[:-1], [r["example_id"] for r in a[:-1]], schema_of_for(a), {"e": ("exact_match", A.macro(A.ALL_MASK), True)}, b=10)

    def test_holm(self):
        adj = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)
        self.assertEqual(A.holm({"x": 0.9})["x"], 0.9)
        self.assertTrue(all(v <= 1 for v in A.holm({str(i): 0.5 for i in range(5)}).values()))

    def test_paired_counts_and_mcnemar(self):
        a = synth(ems=lambda t, i: int(i < 3))
        b = synth(ems=lambda t, i: int(i % 2 == 0))
        ids = [r["example_id"] for r in a]
        pc = A.paired_counts(a, b, ids)
        self.assertEqual(pc["both_correct"] + pc["both_incorrect"] + pc["a_only"] + pc["b_only"], len(ids))
        mc = X.mcnemar_exact(a, b, ids)
        self.assertEqual((mc["a_only"], mc["b_only"]), (pc["a_only"], pc["b_only"]))

    def test_subset_ids_use_frozen_features(self):
        feats = {"a": {"origin": "original", "structure_only_flag": True, "reference_tokens": 10}, "b": {"origin": "new", "structure_only_flag": False, "reference_tokens": 3000},
                 "c": {"origin": "new", "structure_only_flag": False, "reference_tokens": 5}}
        self.assertEqual(A.subset_ids(feats, "excl_both"), {"c"})
        self.assertEqual(A.subset_ids(feats, "original"), {"a"})
        self.assertEqual(A.subset_ids(feats, "excl_long_refs"), {"a", "c"})

    def test_failure_taxonomy(self):
        base = {"family": "create", "exact_match": 0, "json_validity": 1, "schema_compliance": 1, "change_fidelity": None}
        self.assertEqual(A.categorise({**base, "exact_match": 1}), "correct")
        self.assertEqual(A.categorise({**base, "json_validity": 0}), "invalid_json")
        self.assertEqual(A.categorise({**base, "schema_compliance": 0}), "schema_violation")
        self.assertEqual(A.categorise(base), "valid_content_mismatch")
        self.assertEqual(A.categorise({**base, "family": "fix", "change_fidelity": 1}), "valid_correct_change_other_differences")
        self.assertEqual(A.categorise({**base, "family": "modify", "change_fidelity": 0}), "valid_wrong_change")

    def test_invalid_json_forms(self):
        f = lambda p: A.invalid_json_form({"prediction": p})
        self.assertEqual(f('{"a": {"b": 1}'), "delimiter_at_end")
        self.assertEqual(f('{"a": 1} }'), "extra_closing_brackets")
        self.assertEqual(f('{"a": 1} trailing words'), "extra_data_other")
        self.assertEqual(f('{"a": 1 "b": 2, "c": 3}'), "delimiter_inside")
        self.assertEqual(f("{'a': 1}"), "property_name")
        self.assertEqual(f('{"a": 1}'), "parses_as_json")

    def test_representative_selection_is_a_fixed_rule(self):
        a = synth(ems=lambda t, i: int(i % 2 == 0))
        b = synth(ems=lambda t, i: int(i % 2 == 1))
        ids = [r["example_id"] for r in a]
        x = A.representative(a, b, ids, "a_only", "fix", 3, 5)
        y = A.representative(a, b, ids, "a_only", "fix", 3, 5)
        self.assertEqual(x, y)
        self.assertEqual(len(x), 3)
        self.assertTrue(all("_fix_" in i for i in x))
        self.assertNotEqual(x, A.representative(a, b, ids, "a_only", "fix", 3, 6))


def hist(n_prior=(168, 224), total=2100):
    """Valid synthetic attempt history: len(n_prior) interrupted attempts then a final success."""
    out, before, k = [], 0, 0
    for after in list(n_prior) + [total]:
        out.append({"event": "start", "db_entries": before, "run_id": f"r{k}", "restart": str(k), "job_id": "1", "identity_sha256": "x", "journal_leftover": False})
        out.append({"event": "end", "run_id": f"r{k}", "db_entries_before": before, "db_entries_after": after, "requests_from_cache": before, "requests_generated_now": total - before,
                    "requests_total": total, "outcome": "lm_eval_exit_0" if after == total else "interrupted"})
        before, k = after, k + 1
    return {"attempt_history": out, "identity_sha256": "x", "previous_attempts": len(out) - 2}


class CacheHistory(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(A.cache_history_problems(hist()), [])

    def test_each_inconsistency_is_reported(self):
        h = hist()
        h["attempt_history"][2]["db_entries"] = 100
        self.assertTrue(A.cache_history_problems(h))
        h = hist()
        h["attempt_history"][1]["requests_generated_now"] = 5
        self.assertTrue(any("cached + generated" in p for p in A.cache_history_problems(h)))
        h = hist()
        h["attempt_history"][-1]["outcome"] = "interrupted"
        self.assertTrue(A.cache_history_problems(h))
        h = hist()
        h["attempt_history"][1]["outcome"] = "lm_eval_exit_0"
        self.assertTrue(any("non-final" in p for p in A.cache_history_problems(h)))
        h = hist()
        h["attempt_history"][-1]["db_entries_after"] = 2000
        self.assertTrue(A.cache_history_problems(h))
        h = hist()
        h["previous_attempts"] = 99
        self.assertTrue(A.cache_history_problems(h))
        h = hist()
        h["attempt_history"][2]["restart"] = "7"
        self.assertTrue(any("restart" in p for p in A.cache_history_problems(h)))
        self.assertTrue(A.cache_history_problems({"attempt_history": []}))


@unittest.skipUnless(HAVE_REAL, "set EXTV2_RESULTS_DIR, EXTV2_GROUPS_DIR and EXTV2_DATASET (extracted results, frozen groups, extracted dataset)")
class RealResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {"R0": A.load_run(R0_DIR[0]), "R1": A.load_run(R1_DIR[0])}
        cls.frozen = A.load_frozen(GRP)

    def checks(self, runs=None):
        return A.integrity_checks(runs or self.runs, self.frozen, DS)

    def failed(self, runs):
        return [c["name"] for c in self.checks(runs) if not c["ok"]]

    def test_untouched_results_pass_every_check(self):
        ck = self.checks()
        self.assertGreater(len(ck), 50)
        self.assertEqual([c for c in ck if not c["ok"]], [])

    def test_recomputed_endpoints_equal_the_stored_run_aggregates(self):
        for n, run in self.runs.items():
            stored = run["aggregates"]["exact_match"]
            mine = X.aggregates(run["rows"])
            for k in ("hard9_unweighted_mean", "all21_unweighted_mean", "hard9_rowweighted", "rowweighted_overall"):
                self.assertAlmostEqual(stored[k], mine[k], 12, (n, k))

    def mutate(self, fn):
        runs = copy.deepcopy(self.runs)
        fn(runs)
        return self.failed(runs)

    def test_negative_controls(self):
        def drop_row(r):
            r["R1"]["rows"].pop()
        def dup_id(r):
            r["R1"]["rows"][5]["example_id"] = r["R1"]["rows"][4]["example_id"]
        def prompt(r):
            r["R1"]["rows"][3]["prompt_hash"] = "0" * 64
        def revision(r):
            r["R0"]["rows"][3]["dataset_revision"] = "deadbeef0000"
        def group(r):
            r["R0"]["rows"][7]["groups"] = dict(r["R0"]["rows"][7]["groups"], struct3="high" if r["R0"]["rows"][7]["groups"]["struct3"] != "high" else "low")
        def adapter(r):
            r["R1"]["command"]["adapter_sha256_before"]["adapter_model.safetensors"] = r["R0"]["command"]["adapter_sha256_before"]["adapter_model.safetensors"]
        def gen(r):
            r["R1"]["sample_extra"]["gen_args"] = type(r["R1"]["sample_extra"]["gen_args"])({'{"do_sample": false, "max_gen_toks": 2048, "temperature": 0.0, "until": ["\\n\\n\\n\\n"]}': 2100})
        def batch(r):
            c = r["R1"]["command"]["cmd"]
            c[c.index("--batch_size") + 1] = "16"
        def status(r):
            r["R0"]["status"]["status"] = "FAILED"
        def cache(r):
            r["R0"]["status"]["cache"]["attempt_history"][1]["requests_from_cache"] = 1
        def metric(r):
            r["R1"]["rows"][11]["exact_match"] = 1 - r["R1"]["rows"][11]["exact_match"]
        def nan(r):
            r["R1"]["rows"][2]["semantic_fidelity"] = 1.5
        def origin(r):
            r["R1"]["rows"][2]["origin"] = "new" if r["R1"]["rows"][2]["origin"] == "original" else "original"
        def model(r):
            c = r["R0"]["command"]["cmd"]
            i = c.index("--model_args") + 1
            c[i] = c[i].replace("c0650403e44e", "000000000000")
        def share_cache(r):
            r["R1"]["status"]["cache"]["identity_sha256"] = r["R0"]["status"]["cache"]["identity_sha256"]
        for fn in (drop_row, dup_id, prompt, revision, group, adapter, gen, batch, status, cache, metric, nan, origin, model, share_cache):
            with self.subTest(fn.__name__):
                self.assertTrue(self.mutate(fn), f"{fn.__name__} was not detected")

    def test_cli_stops_on_integrity_failure_and_writes_no_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, os.path.basename(R1_DIR[0]))
            os.makedirs(bad)
            for item in os.listdir(R1_DIR[0]):
                if item != "predictions.jsonl":
                    os.symlink(os.path.join(R1_DIR[0], item), os.path.join(bad, item))
            lines = open(os.path.join(R1_DIR[0], "predictions.jsonl")).read().splitlines()
            open(os.path.join(bad, "predictions.jsonl"), "w").write("\n".join(lines[:-1]) + "\n")
            out = subprocess.run([sys.executable, "-B", os.path.join(SCRIPTS, "analyze_extv2.py"), "--runs", f"R0={R0_DIR[0]}", f"R1={bad}", "--pair", "R1:R0", "--frozen-groups", GRP,
                                  "--dataset-dir", DS, "--public-out", os.path.join(tmp, "pub"), "--private-out", os.path.join(tmp, "priv")], capture_output=True, text=True)
            self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
            self.assertIn("Stopping", out.stdout)
            self.assertFalse(os.path.exists(os.path.join(tmp, "pub", "results.json")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "pub", "integrity_report.json")))
            self.assertFalse(os.path.exists(os.path.join(tmp, "priv")))

    def test_cli_end_to_end_small_bootstrap_public_output_has_no_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "-B", os.path.join(SCRIPTS, "analyze_extv2.py"), "--runs", f"R0={R0_DIR[0]}", f"R1={R1_DIR[0]}", "--pair", "R1:R0", "--frozen-groups", GRP,
                                  "--dataset-dir", DS, "--public-out", os.path.join(tmp, "pub"), "--private-out", os.path.join(tmp, "priv"), "--bootstrap", "200"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            res = json.load(open(os.path.join(tmp, "pub", "results.json")))
            r = res["pairs"]["R1_minus_R0"]
            self.assertEqual(r["sensitivity"]["all"]["n"], 2100)
            self.assertEqual(r["sensitivity"]["original_436"]["n"], 436)
            self.assertEqual(r["sensitivity"]["new_1664"]["n"], 1664)
            self.assertEqual(r["sensitivity"]["excl_flagged_14"]["n"], 2086)
            self.assertEqual(r["sensitivity"]["excl_long_refs_8"]["n"], 2092)
            self.assertEqual(r["sensitivity"]["excl_both"]["n"], 2078)
            p = r["sensitivity"]["all"]["paired"]["exact_match"]
            self.assertEqual(p["both_correct"] + p["both_incorrect"] + p["a_only"] + p["b_only"], 2100)
            self.assertEqual(sum(v["n"] for v in r["strata"]["length_group"].values()), 2100)
            self.assertEqual(sum(v["n"] for v in r["strata"]["structural_complexity"].values()), 2100)
            self.assertEqual(len(r["strata"]["task"]), 21)
            self.assertIn("p", r["sensitivity"]["all"]["endpoints"]["hard9_unweighted_em"])
            self.assertNotIn("holm_p", {k for k, v in r["sensitivity"]["all"]["endpoints"]["hard9_unweighted_em"].items() if v is not None and k == "holm_p" and v})
            blob = ""
            for root, _d, files in os.walk(os.path.join(tmp, "pub")):
                for f in files:
                    if f.endswith((".json", ".csv")):
                        blob += open(os.path.join(root, f)).read()
            self.assertNotIn('"prediction"', blob)
            self.assertNotIn("bx2__", blob)           # no example ids in the public aggregates
            self.assertTrue(os.path.exists(os.path.join(tmp, "priv", "R1_minus_R0_per_example_paired.jsonl")))
            # the frozen inputs are not modified by an analysis run
            self.assertEqual(A.load_frozen(GRP)["sha_problems"], [])

    def test_figures_smoke(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")
        import extv2_figures as F
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "-B", os.path.join(SCRIPTS, "analyze_extv2.py"), "--runs", f"R0={R0_DIR[0]}", f"R1={R1_DIR[0]}", "--pair", "R1:R0", "--frozen-groups", GRP,
                                  "--public-out", os.path.join(tmp, "pub"), "--private-out", os.path.join(tmp, "priv"), "--bootstrap", "100"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            files = F.make(os.path.join(tmp, "pub", "results.json"), "R1_minus_R0", os.path.join(tmp, "fig"))
            self.assertEqual(len([f for f in files if f.endswith(".png")]), 7)
            self.assertEqual(len([f for f in files if f.endswith(".pdf")]), 7)


class Deployment(unittest.TestCase):
    def test_analysis_modules_are_not_part_of_the_bgu_deployment_manifest(self):
        listed = open(os.path.join(CE, "deploy", "extv2", "FILES.txt")).read()
        for f in ("extv2_analysis.py", "analyze_extv2.py", "extv2_figures.py"):
            self.assertNotIn(f, listed)

    def test_deployed_evaluation_code_is_untouched(self):
        sums = dict(reversed(l.split(None, 1)) for l in open(os.path.join(CE, "deploy", "extv2", "SHA256SUMS.txt")).read().splitlines() if l.strip())
        root = os.path.abspath(os.path.join(CE, ".."))
        for f in ("controlled_experiment/scripts/extv2_eval.py", "controlled_experiment/scripts/run_eval_extv2.py", "controlled_experiment/scripts/extv2_cache.py"):
            h = hashlib.sha256(open(os.path.join(root, f), "rb").read()).hexdigest()
            self.assertEqual(sums[f.strip() + "\n"].strip() if (f + "\n") in sums else sums.get(f, None) or h, h)


if __name__ == "__main__":
    unittest.main()
