import csv, json, os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "controlled_experiment", "scripts"))
import analyze_r1_errors as A  # noqa: E402

R0 = os.path.join(ROOT, "controlled_experiment/r1_results/r0_predictions.jsonl")
R1 = os.path.join(ROOT, "controlled_experiment/r1_results/eval-r1-25052023-r0/predictions.jsonl")
TEST = os.path.join(ROOT, "data_published/7962b0947f7d/original_files")
UTILS = os.path.join(ROOT, "lm_eval_tasks/utils.py")
OUT = os.path.join(ROOT, "controlled_experiment/results/r1_error_analysis")
HAVE = all(os.path.exists(p) for p in (R0, R1, UTILS)) and os.path.isdir(TEST)


class Unit(unittest.TestCase):
    def test_outcome(self):
        self.assertEqual(A.outcome(1, 1), "both_correct")
        self.assertEqual(A.outcome(1, 0), "r0_only_correct")
        self.assertEqual(A.outcome(0, 1), "r1_only_correct")
        self.assertEqual(A.outcome(0, 0), "both_wrong")

    def test_incomplete_scan(self):
        self.assertTrue(A.scan_incomplete('{"a": [1, 2'))
        self.assertTrue(A.scan_incomplete('{"a": "unterminated'))
        self.assertFalse(A.scan_incomplete('{"a": "x}"}'))
        self.assertFalse(A.scan_incomplete('{"a": 1,}'))

    def test_task_parts(self):
        self.assertEqual(A.task_parts("benchson_create_Github_hard"), ("create", "Github_hard"))
        self.assertEqual(A.task_parts("benchson_fix_schemas"), ("fix", "schemas"))

    def test_sign_test(self):
        self.assertAlmostEqual(A.C.sign_test(34, 22), 0.1409, places=3)


@unittest.skipUnless(HAVE, "predictions / test files not present")
class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.U = A.load_utils(UTILS)
        cls.docs = A.load_test_docs(TEST)
        cls.r0, cls.r1 = A.read_jsonl(R0), A.read_jsonl(R1)
        cls.pairs = A.pair_runs(cls.r0, cls.r1, cls.docs, cls.U)
        cls.rows = A.analyse(cls.pairs, cls.U)
        cls.summary = A.summarize(cls.rows)

    def test_pairing_and_count(self):
        self.assertEqual(len(self.pairs), 450)
        self.assertEqual(len({p["key"] for p in self.pairs}), 450)

    def test_pairing_aborts_on_mismatch(self):
        bad = [dict(r) for r in self.r1]
        bad[0]["prompt_hash"] = "x"
        with self.assertRaises(A.AnalysisError):
            A.pair_runs(self.r0, bad, self.docs, self.U)
        with self.assertRaises(A.AnalysisError):
            A.pair_runs(self.r0, self.r1[:-1], self.docs, self.U)
        bad = [dict(r) for r in self.r1]
        bad[3]["target"] = "{}"
        bad_r0 = [dict(r) for r in self.r0]
        bad_r0[3]["target"] = "{}"
        with self.assertRaises(A.AnalysisError):
            A.pair_runs(bad_r0, bad, self.docs, self.U)

    def test_reported_counts(self):
        o = self.summary["overall"]
        self.assertEqual((o["both_correct"], o["r0_only_correct"], o["r1_only_correct"], o["both_wrong"]), (315, 22, 34, 79))
        self.assertAlmostEqual(o["sign_test_p"], 0.1409, places=3)
        self.assertEqual(self.summary["discordant"]["count"], 56)
        self.assertTrue(all(self.summary["reproduces_reported_numbers"].values()))

    def test_family_tables_sum(self):
        for fam, t in self.summary["by_family"].items():
            self.assertEqual(t["n"], 150)
            self.assertEqual(t["both_correct"] + t["r0_only_correct"] + t["r1_only_correct"] + t["both_wrong"], 150)
        self.assertEqual(sum(t["r1_only_correct"] for t in self.summary["by_family"].values()), 34)

    def test_metric_consistency(self):
        probs, unver = A.metric_problems(self.pairs, self.U)
        self.assertEqual(probs, [])
        for u in unver:                                  # only remote-$ref schemas may be unverifiable offline
            self.assertTrue(u["remote_refs"])

    def test_stage_matches_exact_match(self):
        for r in self.rows:
            for run in ("r0", "r1"):
                em = r[run]["metrics"]["exact_match"]
                self.assertEqual(r[run]["flags"]["stage"] == "correct", bool(em))
                f = r[run]["flags"]
                self.assertFalse(f["other"], (r["task"], r["doc_id"], run))
                if f["invalid_json"]:
                    self.assertEqual(r[run]["metrics"]["json_validity"], 0)
                    self.assertTrue(f["structurally_incomplete"] != f["syntax_error_complete"] or f["empty_output"])

    def test_reproducible_and_no_mutation(self):
        again = A.summarize(A.analyse(A.pair_runs(A.read_jsonl(R0), A.read_jsonl(R1), self.docs, self.U), self.U))
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.summary, sort_keys=True))


@unittest.skipUnless(os.path.exists(os.path.join(OUT, "summary.json")), "outputs not generated")
class Outputs(unittest.TestCase):
    def test_files(self):
        with open(os.path.join(OUT, "paired_errors.csv"), encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 450)
        with open(os.path.join(OUT, "discordant_cases.jsonl"), encoding="utf-8") as f:
            recs = [json.loads(l) for l in f]
        self.assertEqual(len(recs), 56)
        self.assertEqual({r["outcome"] for r in recs}, {"r0_only_correct", "r1_only_correct"})
        for k in ("task", "source", "tier", "doc_id", "schema", "input", "expected_output", "r0_prediction", "r1_prediction", "r0_exact_match", "r1_exact_match", "r0_error_flags", "r1_error_flags"):
            self.assertIn(k, recs[0])


if __name__ == "__main__":
    unittest.main()
