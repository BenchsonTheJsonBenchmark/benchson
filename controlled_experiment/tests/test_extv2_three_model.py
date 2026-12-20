"""Regression tests for the three-model (Base, R0, R1) analysis: Base without adapter in the integrity checks, multiplicity across pairs, the trade-off diagnostics,
parallel versus sequential pairs, stability of the R1-vs-R0 result when Base is added, and the three-model figures.

Unit tests use synthetic rows. Tests on the real results need the extracted runs (EXTV2_RESULTS_DIR with extv2-r0-*, extv2-r1-*, extv2-base-*), EXTV2_GROUPS_DIR and EXTV2_DATASET
(see test_extv2_analysis.py); without them they are skipped and reported as skipped.
"""
import copy
import glob
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, SCRIPTS)
import analyze_extv2 as CLI  # noqa: E402
import analyze_extv2_tradeoff as T  # noqa: E402
import extv2_analysis as A  # noqa: E402

RES, GRP, DS = os.environ.get("EXTV2_RESULTS_DIR"), os.environ.get("EXTV2_GROUPS_DIR"), os.environ.get("EXTV2_DATASET")
DIRS = {k: glob.glob(os.path.join(RES or "", f"extv2-{k}-*")) for k in ("r0", "r1", "base")}
HAVE_REAL = bool(RES and GRP and DS and all(len(v) == 1 for v in DIRS.values()) and os.path.isfile(os.path.join(DS or "", "manifest.json")))


def row(fam="create", em=0, jv=1, sc=1, sf=0.5, pred="{}", target='"{}"', cf=None, eid="x"):
    return {"example_id": eid, "family": fam, "exact_match": em, "json_validity": jv, "schema_compliance": sc, "semantic_fidelity": sf, "prediction": pred, "target": target, "change_fidelity": cf}


class Multiplicity(unittest.TestCase):
    def pairs(self, p_primary, p_a, p_b):
        mk = lambda p: {"sensitivity": {"all": {"endpoints": {"hard9_unweighted_em": {"diff": 0.1, "ci95": [0.0, 0.2], "p": p}}}}}
        return {"R1_minus_R0": mk(p_primary), "R0_minus_Base": mk(p_a), "R1_minus_Base": mk(p_b)}

    def test_primary_is_not_adjusted_and_additional_pairs_use_holm_over_two(self):
        out = CLI.cross_pair_multiplicity(self.pairs(0.034, 0.01, 0.03))["hard9_unweighted_em"]
        self.assertEqual(out["R1_minus_R0"]["class"], "primary (pre-specified)")
        self.assertIsNone(out["R1_minus_R0"]["holm_p_additional_pairs"])
        self.assertAlmostEqual(out["R0_minus_Base"]["holm_p_additional_pairs"], 0.02)
        self.assertAlmostEqual(out["R1_minus_Base"]["holm_p_additional_pairs"], 0.03)
        self.assertAlmostEqual(out["R0_minus_Base"]["holm_p_all_pairs"], 0.03)
        self.assertEqual(out["R0_minus_Base"]["class"], "additional comparison")

    def test_the_primary_p_value_is_never_changed_by_added_pairs(self):
        a = CLI.cross_pair_multiplicity(self.pairs(0.034, 0.0002, 0.0002))["hard9_unweighted_em"]["R1_minus_R0"]["p"]
        b = CLI.cross_pair_multiplicity({"R1_minus_R0": self.pairs(0.034, 0, 0)["R1_minus_R0"]})["hard9_unweighted_em"]["R1_minus_R0"]["p"]
        self.assertEqual(a, b)


class Diagnostics(unittest.TestCase):
    def test_reference_value_handles_double_encoding(self):
        self.assertEqual(T.reference_value({"target": json.dumps(json.dumps({"a": 1}))}), {"a": 1})
        self.assertEqual(T.reference_value({"target": json.dumps({"a": 1})}), {"a": 1})
        self.assertIsNone(T.reference_value({"target": "not json"}))

    def test_bracket_depth_ignores_strings(self):
        self.assertEqual(T.bracket_depth_at_end('{"a": [1, 2'), 2)
        self.assertEqual(T.bracket_depth_at_end('{"a": "}]"}'), 0)
        self.assertEqual(T.bracket_depth_at_end('{"a": "x\\"{"}'), 0)
        self.assertEqual(T.bracket_depth_at_end('{"a": 1}}'), -1)

    def test_multiline(self):
        self.assertTrue(T.multiline('{\n  "a": 1\n}'))
        self.assertFalse(T.multiline('{"a": 1}\n'))

    def test_failure_composition_separates_invalid_json_from_schema_violations(self):
        rows = [row(jv=0, sc=0), row(jv=1, sc=0), row(jv=1, sc=0), row(jv=1, sc=1), row(em=1)]
        c = T.failure_composition(rows)
        self.assertEqual((c["invalid_json"], c["valid_json_but_noncompliant"], c["schema_compliance_failures"], c["schema_compliant_although_json_invalid"]), (1, 2, 3, 0))

    def test_trailing_diagnostics_only_reports_and_never_scores(self):
        r1 = row(jv=0, sc=0, pred='{"a": 1} }', target=json.dumps(json.dumps({"a": 1})))
        r2 = row(jv=0, sc=0, pred='{"a": 1} then words', target=json.dumps(json.dumps({"a": 2})))
        out = T.trailing_diagnostics([r1, r2, row()])
        self.assertEqual(out["extra_closing_brackets"], 1)
        self.assertEqual(out["extra_closing_brackets__first_value_equals_reference"], 1)
        self.assertEqual(out["extra_data_other"], 1)
        self.assertNotIn("extra_data_other__first_value_equals_reference", out)
        self.assertEqual(r1["json_validity"], 0)    # input rows are untouched

    def test_transitions_count_every_example_once(self):
        a = [row(eid="1", em=1), row(eid="2", jv=0, sc=0), row(eid="3")]
        b = [row(eid="1"), row(eid="2", em=1), row(eid="3")]
        t = T.transitions(a, b, A.categorise)
        self.assertEqual(sum(t["all"].values()), 3)
        self.assertEqual(t["all"]["correct>valid_content_mismatch"], 1)
        self.assertEqual(t["all"]["invalid_json>correct"], 1)

    def test_format_and_length_character_thresholds_are_heuristics(self):
        rows = [row(pred="x" * 5000, jv=0, sc=0), row(pred='{"a": 1}', em=1), row(pred='{\n "a": 1\n}', em=1)]
        f = T.format_and_length(rows)
        self.assertEqual(f["chars_ge_4096"], 1)
        self.assertEqual(f["invalid_json_chars_ge_4096"], 1)
        self.assertEqual(f["multiline_predictions"], 1)
        self.assertEqual(f["multiline_among_exact_matches"], 1)

    def test_ratio_bootstrap_point_values_conditional_ratios_and_determinism(self):
        ids = [f"e{i}" for i in range(40)]
        schema_of = {i: f"s{k % 8}" for k, i in enumerate(ids)}

        def mk(valid_every):
            out = []
            for k, i in enumerate(ids):
                jv = int(k % valid_every != 0)
                out.append(row(eid=i, jv=jv, sc=jv * int(k % 3 != 0), em=jv * int(k % 6 == 1), sf=0.9 * jv))
            return out
        rows = {"X": mk(5), "Y": mk(10)}
        r1 = T.ratio_bootstrap(rows, ids, schema_of, [("X", "Y")], 300, 1, "t")
        r2 = T.ratio_bootstrap(rows, ids, schema_of, [("X", "Y")], 300, 1, "t")
        self.assertEqual(r1, r2)
        x = r1["models"]["X"]
        n_valid = sum(r["json_validity"] for r in rows["X"])
        self.assertAlmostEqual(x["json_validity"]["value"], n_valid / 40)
        self.assertAlmostEqual(x["schema_compliance_given_valid_json"]["value"], sum(r["schema_compliance"] for r in rows["X"]) / n_valid)
        self.assertAlmostEqual(x["semantic_fidelity_given_valid_json"]["value"], 0.9)
        d = r1["pairs"]["X_minus_Y"]["json_validity"]
        self.assertAlmostEqual(d["diff"], x["json_validity"]["value"] - r1["models"]["Y"]["json_validity"]["value"])
        self.assertLessEqual(d["ci95"][0], d["diff"] + 0.2)
        self.assertEqual(r1["n"], 40)


@unittest.skipUnless(HAVE_REAL, "set EXTV2_RESULTS_DIR (with the r0, r1 and base run directories), EXTV2_GROUPS_DIR and EXTV2_DATASET")
class RealThreeModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {"R0": A.load_run(DIRS["r0"][0]), "R1": A.load_run(DIRS["r1"][0]), "Base": A.load_run(DIRS["base"][0])}
        cls.frozen = A.load_frozen(GRP)

    def failed(self, runs):
        return [c["name"] for c in A.integrity_checks(runs, self.frozen, DS) if not c["ok"]]

    def test_all_checks_pass_for_three_models(self):
        ck = A.integrity_checks(self.runs, self.frozen, DS)
        self.assertGreater(len(ck), 85)
        self.assertEqual([c for c in ck if not c["ok"]], [])
        self.assertTrue(any("base run: no adapter" in c["name"] for c in ck))

    def test_base_negative_controls(self):
        def adapter(r):
            r["Base"]["command"]["cmd"][r["Base"]["command"]["cmd"].index("--model_args") + 1] += ",peft=/x/adapter"
        def adapter_hash(r):
            r["Base"]["command"]["adapter_sha256_before"] = r["R0"]["command"]["adapter_sha256_before"]
        def max_tokens(r):
            c = r["Base"]["command"]["cmd"]
            c.append("--gen_kwargs")
        def base_revision(r):
            c = r["Base"]["command"]["cmd"]
            i = c.index("--model_args") + 1
            c[i] = c[i].replace("c0650403e44e", "111111111111")
        def row_changed(r):
            r["Base"]["rows"][5]["prompt_hash"] = "0" * 64
        def dropped(r):
            r["Base"]["rows"].pop()
        def metric(r):
            r["Base"]["rows"][9]["exact_match"] = 1 - r["Base"]["rows"][9]["exact_match"]
        def shared_cache(r):
            r["Base"]["status"]["cache"]["identity_sha256"] = r["R0"]["status"]["cache"]["identity_sha256"]
        for fn in (adapter, adapter_hash, max_tokens, base_revision, row_changed, dropped, metric, shared_cache):
            with self.subTest(fn.__name__):
                runs = copy.deepcopy(self.runs)
                fn(runs)
                self.assertTrue(self.failed(runs), f"{fn.__name__} was not detected")

    def cli(self, tmp, extra, runs=("R0", "R1", "Base"), pairs=("R1:R0", "R0:Base", "R1:Base")):
        d = {"R0": DIRS["r0"][0], "R1": DIRS["r1"][0], "Base": DIRS["base"][0]}
        return subprocess.run([sys.executable, "-B", os.path.join(SCRIPTS, "analyze_extv2.py"), "--runs", *[f"{n}={d[n]}" for n in runs], "--pair", *pairs, "--frozen-groups", GRP,
                               "--dataset-dir", DS, "--public-out", os.path.join(tmp, "pub"), "--private-out", os.path.join(tmp, "priv"), "--bootstrap", "200", *extra], capture_output=True, text=True)

    def test_adding_base_does_not_change_r1_vs_r0_and_parallel_equals_sequential(self):
        with tempfile.TemporaryDirectory() as t2, tempfile.TemporaryDirectory() as t3, tempfile.TemporaryDirectory() as t3s:
            for tmp, extra, runs, pairs in ((t2, [], ("R0", "R1"), ("R1:R0",)), (t3, [], ("R0", "R1", "Base"), ("R1:R0", "R0:Base", "R1:Base")),
                                            (t3s, ["--workers", "1"], ("R0", "R1", "Base"), ("R1:R0", "R0:Base", "R1:Base"))):
                out = self.cli(tmp, extra, runs, pairs)
                self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            r2, r3, r3s = (json.load(open(os.path.join(t, "pub", "results.json"))) for t in (t2, t3, t3s))
            self.assertEqual(r2["pairs"]["R1_minus_R0"], r3["pairs"]["R1_minus_R0"])
            for r in (r2, r3, r3s):
                r.pop("meta")
            self.assertEqual(r3, r3s)
            self.assertEqual(set(r3["pairs"]), {"R1_minus_R0", "R0_minus_Base", "R1_minus_Base"})
            m = r3["multiplicity_across_pairs"]["hard9_unweighted_em"]
            self.assertEqual(m["R1_minus_R0"]["class"], "primary (pre-specified)")
            self.assertIsNone(m["R1_minus_R0"]["holm_p_additional_pairs"])
            self.assertEqual(r3["pairs"]["R0_minus_Base"]["sensitivity"]["all"]["n"], 2100)

    def test_tradeoff_cli_stops_on_integrity_failure_and_public_output_has_no_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = [sys.executable, "-B", os.path.join(SCRIPTS, "analyze_extv2_tradeoff.py"), "--frozen-groups", GRP, "--dataset-dir", DS, "--public-out", os.path.join(tmp, "pub"),
                    "--private-out", os.path.join(tmp, "priv"), "--bootstrap", "100"]
            bad = os.path.join(tmp, os.path.basename(DIRS["base"][0]))
            os.makedirs(bad)
            for item in os.listdir(DIRS["base"][0]):
                if item != "predictions.jsonl":
                    os.symlink(os.path.join(DIRS["base"][0], item), os.path.join(bad, item))
            lines = open(os.path.join(DIRS["base"][0], "predictions.jsonl")).read().splitlines()
            open(os.path.join(bad, "predictions.jsonl"), "w").write("\n".join(lines[:-1]) + "\n")
            out = subprocess.run(args + ["--runs", f"R0={DIRS['r0'][0]}", f"R1={DIRS['r1'][0]}", f"Base={bad}"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
            self.assertFalse(os.path.exists(os.path.join(tmp, "pub", "tradeoff.json")))
            ok = subprocess.run(args + ["--runs", f"R0={DIRS['r0'][0]}", f"R1={DIRS['r1'][0]}", f"Base={DIRS['base'][0]}"], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            td = json.load(open(os.path.join(tmp, "pub", "tradeoff.json")))
            blob = open(os.path.join(tmp, "pub", "tradeoff.json")).read() + "".join(open(f).read() for f in glob.glob(os.path.join(tmp, "pub", "tables", "*.csv")))
            self.assertNotIn('"prediction"', blob)
            self.assertNotIn("bx2__", blob)
            comp = td["schema_compliance_failure_composition"]
            for m in ("Base", "R0", "R1"):
                c = comp[m]["all"]
                self.assertEqual(c["schema_compliance_failures"], c["invalid_json"] + c["valid_json_but_noncompliant"])
                self.assertEqual(c["schema_compliant_although_json_invalid"], 0)
                self.assertEqual(sum(td["categories"][m]["all"].values()), 2100)
            self.assertEqual(td["format_and_length"]["Base"]["multiline_predictions"], 2100)
            self.assertTrue(os.path.exists(os.path.join(tmp, "priv", "tradeoff_examples.md")))

    def test_three_model_figures_smoke(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")
        import extv2_figures as F
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.cli(tmp, []).returncode, 0)
            args = [sys.executable, "-B", os.path.join(SCRIPTS, "analyze_extv2_tradeoff.py"), "--runs", f"R0={DIRS['r0'][0]}", f"R1={DIRS['r1'][0]}", f"Base={DIRS['base'][0]}", "--frozen-groups", GRP,
                    "--public-out", os.path.join(tmp, "pub"), "--private-out", os.path.join(tmp, "priv"), "--bootstrap", "100"]
            self.assertEqual(subprocess.run(args, capture_output=True, text=True).returncode, 0)
            files = F.make_three(os.path.join(tmp, "pub", "results.json"), os.path.join(tmp, "pub", "tradeoff.json"), os.path.join(tmp, "fig"))
            self.assertEqual(len([f for f in files if f.endswith(".png")]), 9)
            self.assertEqual(len([f for f in files if f.endswith(".pdf")]), 9)
            self.assertEqual(F.COLORS["R0"], "#2a6fbb")      # the R0/R1 colours did not change when Base was added
            self.assertEqual(F.COLORS["R1"], "#d9730d")


if __name__ == "__main__":
    unittest.main()
