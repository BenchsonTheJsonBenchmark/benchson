import csv, json, os, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "controlled_experiment", "scripts"))
import analyze_r2_errors as R  # noqa: E402
import r2_config_comparison as CFG  # noqa: E402
import sanitize_comparison_json as SAN  # noqa: E402

CE = os.path.join(ROOT, "controlled_experiment")
UTILS = os.path.join(ROOT, "lm_eval_tasks/utils.py")
TEST = os.path.join(ROOT, "data_published/7962b0947f7d/original_files")
OUT = os.path.join(CE, "results/r2_error_analysis")
CFGDIR = os.path.join(CE, "results/r2_config_comparison")
TOK = os.path.join(CE, "r2_results/tokenizer")
RETRO = os.path.join(CE, "r2_results/retro-25128435/r2_retro_verification.json")
ORIG = os.path.join(ROOT, "original_training/scripts")
HAVE_OUT = os.path.exists(os.path.join(OUT, "summary.json")) and os.path.exists(os.path.join(OUT, "paired_errors.csv"))
HAVE_UTILS = os.path.exists(UTILS)


def rr(em, **flags):
    f = {"extra_fields": False, "target_change_missed": False, "copied_input_unchanged": False}
    f.update(flags)
    return {"metrics": {"exact_match": em, "schema_compliance": 1, "change_fidelity": 1.0}, "flags": f, "prediction": "{}"}


class Stats(unittest.TestCase):
    def test_quantile_and_describe(self):
        self.assertEqual(R.quantile([1, 2, 3, 4], .5), 2.5)
        self.assertIsNone(R.quantile([], .5))
        d = R.describe([1, None, 3])
        self.assertEqual((d["n"], d["median"], d["max"]), (2, 2.0, 3))
        self.assertFalse(R.describe([None])["available"])  # unavailable is not zero

    def test_cliffs_delta(self):
        self.assertEqual(R.cliffs_delta([3, 4], [1, 2]), 1.0)
        self.assertEqual(R.cliffs_delta([1, 2], [3, 4]), -1.0)
        self.assertEqual(R.cliffs_delta([1, 2], [1, 2]), 0.0)
        self.assertIsNone(R.cliffs_delta([], [1]))

    def test_perm_median_is_deterministic(self):
        a, b = [1, 2, 3, 4, 5], [10, 11, 12, 13, 14]
        o1, p1 = R.perm_median_diff(a, b, iters=500)
        o2, p2 = R.perm_median_diff(a, b, iters=500)
        self.assertEqual((o1, p1), (o2, p2))
        self.assertEqual(o1, -9)
        self.assertLess(p1, 0.05)
        self.assertEqual(R.perm_median_diff([], [1]), (None, None))

    def test_spearman_known_values(self):
        self.assertAlmostEqual(R.spearman([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
        self.assertAlmostEqual(R.spearman([1, 2, 3, 4], [8, 6, 4, 2]), -1.0)
        self.assertAlmostEqual(R.spearman([1, 2, 3, 4, 5], [1, 1, 1, 1, 1]) or 0.0, 0.0)  # constant series: no association, no crash

    def test_tercile_bins(self):
        bins, edges = R.tercile_bins(list(range(1, 10)))
        self.assertEqual(bins.count("low"), 3)
        self.assertEqual(bins.count("high"), 3)
        small = R.tercile_bins([1, 2, 3])
        self.assertEqual(small, ([None, None, None], (None, None)))
        with_none = R.tercile_bins([1, None, 2, 3, 4, 5, 6])[0]
        self.assertIsNone(with_none[1])

    def test_pair_table_counts_and_sign_test(self):
        rows = [{"g": "x", "r1": {"metrics": {"exact_match": a}}, "r2": {"metrics": {"exact_match": b}}} for a, b in ((1, 1), (1, 0), (1, 0), (0, 1), (0, 0))]
        t = R.pair_table(rows, lambda r: r["g"])["x"]
        self.assertEqual((t["both_correct"], t["r1_only_correct"], t["r2_only_correct"], t["both_wrong"]), (1, 2, 1, 1))
        self.assertEqual(t["net_r2_minus_r1"], -1)
        self.assertEqual(t["n"], 5)


class JsonProfile(unittest.TestCase):
    def test_valid_and_fenced(self):
        self.assertIsNone(R.json_error_profile('{"a": 1}'))
        self.assertIsNone(R.json_error_profile('```json\n{"a": 1}\n```'))  # same fence stripping as the benchmark parser

    def test_error_position_and_kind(self):
        e = R.json_error_profile('{"a": 1, "b": [1, 2}')
        self.assertIsNotNone(e)
        self.assertGreater(e["rel_pos"], 0.5)
        self.assertEqual(R.json_error_profile("")["kind"], "Expecting value")
        e2 = R.json_error_profile('{"a": 1 "b": 2}')
        self.assertIn("delimiter", e2["kind"])


class Strict(unittest.TestCase):
    def test_strict_ok(self):
        self.assertTrue(R.strict_ok(rr(1)))
        self.assertFalse(R.strict_ok(rr(1, extra_fields=True)))
        self.assertFalse(R.strict_ok(rr(1, target_change_missed=True)))
        self.assertFalse(R.strict_ok(rr(0)))  # strict can only remove official successes, never add them

    def test_leniency_counts(self):
        rows = [{"family": "modify", "r0": rr(1), "r1": rr(1, extra_fields=True, target_change_missed=True, copied_input_unchanged=True), "r2": rr(0)}]
        L = R.leniency(rows, "r1")
        self.assertEqual(L["all"]["correct_rows"], 1)
        self.assertEqual(L["all"]["with_extra_leaves_vs_reference"], 1)
        self.assertEqual(L["modify"]["copied_input_unchanged_yet_correct"], 1)
        self.assertEqual(R.leniency(rows, "r2")["all"]["correct_rows"], 0)
        self.assertEqual(R.leniency(rows, "r0")["all"]["with_extra_leaves_vs_reference"], 0)


@unittest.skipUnless(HAVE_UTILS, "lm_eval_tasks/utils.py not present")
class OfficialScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.U = R.A.load_utils(UTILS)

    def test_official_exact_match_ignores_extra_leaves(self):
        """The leniency the report describes: extra output leaves are not penalised unless the schema forbids them."""
        schema = {"type": "object"}
        ref = {"a": 1}
        out = self.U._score(json.dumps({"a": 1, "extra": [1, 2]}), schema, ref)
        self.assertEqual(out["exact_match"], 1)
        strict_schema = {"type": "object", "additionalProperties": False, "properties": {"a": {}}}
        self.assertEqual(self.U._score(json.dumps({"a": 1, "extra": 1}), strict_schema, ref)["exact_match"], 0)

    def test_removal_not_checked_by_exact_match_only_by_change_fidelity(self):
        before, ref = {"a": 1, "b": 2}, {"a": 1}
        out = self.U._score(json.dumps(before), {"type": "object"}, ref, before=before)
        self.assertEqual(out["exact_match"], 1)
        self.assertEqual(out["change_fidelity"], 0.0)

    def test_edit_profile(self):
        doc = {"data": {"a": 1, "b": 2, "c": 3}, "ground_truth": {"a": 1, "b": 5, "c": 3}}
        good = R.edit_profile("modify", doc, {"a": 1, "b": 5, "c": 3}, self.U)
        self.assertEqual((good["targeted_paths"], good["targeted_reproduced"], good["collateral_leaf_mismatches"], good["extra_leaves"]), (1, 1, 0, 0))
        bad = R.edit_profile("modify", doc, {"a": 9, "b": 2, "c": 3, "z": 1}, self.U)
        self.assertEqual((bad["targeted_reproduced"], bad["collateral_leaf_mismatches"], bad["extra_leaves"]), (0, 1, 1))
        self.assertIsNone(R.edit_profile("create", doc, {}, self.U))  # not applicable, not zero
        self.assertIsNone(R.edit_profile("modify", doc, None, self.U))

    def test_leaf_diff(self):
        d = R.leaf_diff({"a": 2, "x": 1}, {"a": 1, "b": 3}, self.U)
        self.assertTrue(any(s.startswith("missing") for s in d))
        self.assertTrue(any("expected" in s and "got" in s for s in d))
        self.assertTrue(any(s.startswith("extra") for s in d))
        self.assertEqual(R.leaf_diff(None, {"a": 1}, self.U), ["output is not valid JSON"])


class Supervision(unittest.TestCase):
    def test_training_supervision_shares(self):
        retro = {"content": {"classification": {"invocation_ids": [1, 2, 3], "max_length": 2048, "train": {"rows": 10, "supervised_rows": 7, "unsupervised_rows": 3, "supervised_tokens": 5, "classes": {},
                 "by_task": {"create": {"invocation_present_supervised": 3, "invocation_absent_no_supervision": 1}, "fix": {"invocation_present_supervised": 2, "invocation_absent_no_supervision": 1, "invocation_present_no_supervision": 1},
                             "modify": {"invocation_present_supervised": 2, "invocation_absent_no_supervision": 0}}}, "val": {}}}}
        s = R.training_supervision(retro)
        self.assertEqual(s["train"]["by_family"]["create"]["share_supervised"], 0.75)
        self.assertEqual(s["train"]["by_family"]["fix"]["unsupervised_invocation_kept_no_target_token"], 1)
        self.assertEqual(sum(f["rows"] for f in s["train"]["by_family"].values()), 10)
        self.assertEqual(s["train"]["by_family"]["modify"]["rows"], 2)
        self.assertIsNone(s["val"]["by_family"]["create"]["share_supervised"])  # empty split: unavailable, not zero


class FakeTok:
    def encode(self, text):
        base = text.split()
        return [len(w) for w in base] + ([] if text.endswith("END") else [])


class Tokens(unittest.TestCase):
    def test_tokenizer_problems_missing_and_wrong_hash(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(R.tokenizer_problems(d))
            self.assertTrue(R.tokenizer_problems(None))
            open(os.path.join(d, "tokenizer.json"), "w").write("{}")
            self.assertTrue(any("sha256" in p for p in R.tokenizer_problems(d)))

    def test_token_summary_unavailable_is_not_zero(self):
        s = R.token_summary([{"prompt_tokens": None}])
        self.assertFalse(s["available"])
        self.assertIn("UNAVAILABLE", s["reason"])
        self.assertFalse(R.token_summary([])["available"])


class SelectionDeterminism(unittest.TestCase):
    def rows(self):
        out = []
        for i in range(12):
            for outcome, d in (("r1_only_correct", -1), ("r2_only_correct", 1), ("both_correct", 0)):
                out.append({"task": "benchson_fix_Github_hard" if i % 2 else "benchson_modify_Kubernetes", "doc_id": i * 3 + len(out) % 3, "name": f"n{i}", "outcome": outcome, "diff_r2_minus_r1": d,
                            "schema_chars": 100 * (i + 1), "target_chars": 10 * (i + 1)})
        return out

    def test_deterministic_and_no_duplicates(self):
        a, impr = R.select_cases(self.rows())
        b, impr2 = R.select_cases(list(reversed(self.rows())))
        self.assertEqual(a, b)
        keys = [(c["direction"], c["task"], c["doc_id"]) for c in a]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(c["direction"] in ("r1_only_correct", "r2_only_correct") for c in a))  # never selects concordant rows


class ConfigComparison(unittest.TestCase):
    def test_original_scripts_read_by_ast(self):
        if not os.path.isdir(ORIG):
            self.skipTest("original_training not present")
        jl, ja = CFG.read_script(os.path.join(ORIG, "train_lora.py")), CFG.read_script(os.path.join(ORIG, "train_alora.py"))
        self.assertEqual((jl["lora_config"]["r"], jl["lora_config"]["lora_alpha"]), (16, 32))
        self.assertEqual((ja["lora_config"]["r"], ja["lora_config"]["lora_alpha"]), (32, 64))
        self.assertEqual(ja["lora_config"]["target_modules"], CFG.ATTN4)
        self.assertEqual(jl["lora_config"]["target_modules"], CFG.ALL7)
        self.assertTrue(jl["training_arguments"]["load_best_model_at_end"])
        self.assertFalse(ja["training_arguments"]["load_best_model_at_end"])
        self.assertEqual(jl["response_template_literal"], ja["response_template_literal"])

    def test_parameter_counts(self):
        n = lambda r, m: CFG.E.lora_numel_from_config(CFG.ARCH, r, m)  # noqa: E731
        self.assertEqual(n(16, CFG.ALL7), 31129600)
        self.assertEqual(n(32, CFG.ATTN4), 20971520)
        self.assertLess(n(32, CFG.ATTN4), n(16, CFG.ALL7))  # doubling the rank does not compensate for dropping the MLP modules
        self.assertEqual(n(16, CFG.ALL7) / n(32, CFG.ATTN4) > 1.4, True)

    @unittest.skipUnless(os.path.exists(os.path.join(CFGDIR, "config_comparison.json")), "config comparison output not present")
    def test_output_file(self):
        c = json.load(open(os.path.join(CFGDIR, "config_comparison.json")))
        self.assertEqual(c["problems"], [])
        self.assertEqual(c["invocation_ids_reencoded"], [100264, 78191, 100265])
        self.assertTrue(c["invocation_same_string_in_both_june_scripts_and_in_r2"])
        self.assertEqual(c["columns"]["ibm_june_alora"]["trainable_parameters_derived"], 20971520)
        self.assertEqual(c["columns"]["r2"]["trainable_parameters_derived"], 31129600)
        self.assertEqual({v["alpha_over_r"] for v in c["columns"].values()}, {2.0})
        self.assertIn("not a verified copy", c["provenance_caveat"])


@unittest.skipUnless(HAVE_OUT, "analysis outputs not present (run scripts/analyze_r2_errors.py)")
class ReconcileOutputs(unittest.TestCase):
    """Counts reconciled against the original predictions through the stored outputs."""
    @classmethod
    def setUpClass(cls):
        cls.S = json.load(open(os.path.join(OUT, "summary.json")))
        cls.V = json.load(open(os.path.join(OUT, "input_validation.json")))
        cls.rows = list(csv.DictReader(open(os.path.join(OUT, "paired_errors.csv"), encoding="utf-8")))

    def test_validation_passed(self):
        self.assertTrue(self.V["ok"])
        self.assertTrue(all(c["ok"] for c in self.V["checks"]))
        self.assertTrue(self.S["input_validation_ok"])

    def test_450_rows_unique_and_21_tasks(self):
        self.assertEqual(len(self.rows), 450)
        self.assertEqual(len({(r["task"], r["doc_id"]) for r in self.rows}), 450)
        self.assertEqual(len({r["task"] for r in self.rows}), 21)

    def test_paired_counts(self):
        o = self.S["r2_vs_r1"]["overall"]
        self.assertEqual((o["both_correct"], o["both_wrong"], o["r1_only_correct"], o["r2_only_correct"]), (313, 83, 36, 18))
        self.assertEqual((o["r1_correct"], o["r2_correct"]), (349, 331))
        self.assertAlmostEqual(o["sign_test_p"], 0.0198, places=3)
        self.assertEqual(self.S["discordant"], {"count": 54, "r1_only": 36, "r2_only": 18})

    def test_csv_agrees_with_summary(self):
        em = lambda run: sum(int(r[f"{run}_exact_match"]) for r in self.rows)  # noqa: E731
        self.assertEqual((em("r0"), em("r1"), em("r2")), (337, 349, 331))
        from collections import Counter
        c = Counter(r["outcome"] for r in self.rows)
        self.assertEqual((c["both_correct"], c["r1_only_correct"], c["r2_only_correct"], c["both_wrong"]), (313, 36, 18, 83))

    def test_stage_counts_sum_to_450(self):
        for run in ("r0", "r1", "r2"):
            self.assertEqual(sum(self.S["stages"]["all"][run].values()), 450)
        self.assertEqual(self.S["stages"]["all"]["r2"]["invalid_json"], 19)
        self.assertEqual(self.S["stages"]["all"]["r1"]["schema_valid_wrong_content"], 50)

    def test_headline_recomputation(self):
        t = self.V["headline_recomputation"]["comparison_table"]
        self.assertTrue(all(x["match"] for x in t))
        self.assertEqual(len(t), 24)

    def test_supervision_totals(self):
        t = self.S["training_supervision"]
        self.assertEqual((t["train"]["rows"], t["train"]["supervised_rows"], t["train"]["supervised_tokens"]), (6250, 4750, 568037))
        self.assertEqual((t["val"]["rows"], t["val"]["supervised_rows"], t["val"]["supervised_tokens"]), (695, 522, 56928))
        self.assertEqual(sum(f["supervised"] for f in t["train"]["by_family"].values()), 4750)

    def test_strict_never_exceeds_official(self):
        s = self.S["strict_supplement"]
        for run in ("r0", "r1", "r2"):
            self.assertLessEqual(s["runs"][run]["strict_correct_rows"], s["runs"][run]["official_correct_rows"])
            L = s["lenient_official_successes"][run]
            self.assertEqual(s["runs"][run]["official_correct_rows"] - s["runs"][run]["strict_correct_rows"], L["rows"])
            self.assertTrue(L["all_schema_compliant"])
        self.assertEqual([s["lenient_official_successes"][r]["rows"] for r in ("r0", "r1", "r2")], [7, 10, 13])

    def test_tokens_available_and_invocation_check_passed(self):
        self.assertTrue(self.S["tokens"]["available"])
        self.assertTrue(all(r["prompt_tokens"] for r in self.rows))

    def test_case_selection_covers_both_directions(self):
        c = json.load(open(os.path.join(OUT, "case_selection.json")))["cases"]
        self.assertEqual({x["direction"] for x in c}, {"r1_only_correct", "r2_only_correct"})
        self.assertEqual(len(c), 22)
        for x in c:
            self.assertNotEqual(x["r1"]["exact_match"], x["r2"]["exact_match"])


@unittest.skipUnless(os.path.isdir(TOK) and os.path.exists(RETRO), "pinned tokenizer files not present")
class TokenizerPinned(unittest.TestCase):
    def test_hashes_match_record_and_invocation_encoding(self):
        self.assertEqual(R.tokenizer_problems(TOK), [])
        rec = json.load(open(RETRO))["content"]["inputs"]["snapshot_files_sha256"]
        for fn, h in rec.items():
            self.assertEqual(R.A.sha256_file(os.path.join(TOK, fn)), h)
        self.assertEqual(R.HFTok(TOK).encode("<|start_of_role|>assistant<|end_of_role|>"), R.INVOCATION)


class Sanitize(unittest.TestCase):
    def test_sanitize_unit(self):
        doc = {"a": {"x": [1, 2.5]}, "sources": {"r2_dir": "/home/someone/eval_runs_r2/eval-r2-1-r0", "june_results": "/home/someone/ref/results_v2.json", "other": "kept"}}
        out, probs = SAN.sanitize(doc, {"r2_dir": "ab", "june_results": "cd"})
        self.assertEqual(probs, [])
        self.assertEqual(out["a"], doc["a"])
        self.assertEqual(out["sources"]["r2_dir"], {"run": "eval-r2-1-r0", "predictions_sha256": "ab"})
        self.assertEqual(out["sources"]["june_results"]["path"], SAN.REL_JUNE)
        self.assertNotIn("/home/", json.dumps(out))

    def test_private_path_elsewhere_is_refused(self):
        _, probs = SAN.sanitize({"a": "/home/x/y", "sources": {}}, {})
        self.assertTrue(probs)

    RAW = os.path.join(CE, "r2_results/r2_comparison_25174979_v2/r2_vs_r1_vs_r0_vs_june.json")
    PUB = os.path.join(CE, "results/r2_vs_r1_vs_r0_vs_june/r2_vs_r1_vs_r0_vs_june.json")

    @unittest.skipUnless(os.path.exists(PUB), "published comparison not present")
    def test_published_copy_has_no_private_paths_and_same_numbers(self):
        pub = json.load(open(self.PUB))
        s = json.dumps(pub)
        self.assertNotIn("/home/", s)
        self.assertNotIn("/Users/", s)
        d = pub["differences_pp"]["r2_minus_r1"]
        self.assertAlmostEqual(d["all21_rowweighted"], -4.0, places=6)
        self.assertEqual(pub["primary_comparison"], "r2 minus r1")
        if os.path.exists(self.RAW):
            raw = json.load(open(self.RAW))
            a, b = dict(raw), dict(pub)
            a.pop("sources"), b.pop("sources"), b.pop("sanitization")
            self.assertEqual(a, b)  # every number outside `sources` is identical
        for k in ("r0_dir", "r1_dir", "r2_dir"):
            self.assertEqual(len(pub["sources"][k]["predictions_sha256"]), 64)


class StrictBootstrapOutputs(unittest.TestCase):
    def test_strict_bootstrap_stored_and_reproduces_official(self):
        s = json.load(open(os.path.join(ROOT, "controlled_experiment", "results", "r2_error_analysis", "summary.json")))
        b = s["strict_supplement"]["r2_vs_r1_strict"]["paired_bootstrap"]
        self.assertTrue(b["official_intervals_reproduced_with_same_code_path"])
        self.assertEqual((b["seed"], b["resamples"]), (0, 10000))
        o9, o21 = b["official_flags"]["hard9"]["mean"], b["official_flags"]["all21_rowweighted"]
        self.assertEqual((round(o9["lo95_pp"], 2), round(o9["hi95_pp"], 2)), (-7.99, 0.30))
        self.assertEqual((round(o21["lo95_pp"], 2), round(o21["hi95_pp"], 2)), (-7.11, -1.11))
        s9, s21 = b["strict_flags"]["hard9"]["mean"], b["strict_flags"]["all21_rowweighted"]
        self.assertEqual((round(s9["lo95_pp"], 2), round(s9["hi95_pp"], 2)), (-7.95, 0.27))
        self.assertEqual((round(s21["lo95_pp"], 2), round(s21["hi95_pp"], 2)), (-7.78, -1.78))


if __name__ == "__main__":
    unittest.main()
