"""Consistency tests for the committed, frozen R0 baseline (stdlib only, read-only): the frozen manifest, the small evaluation artifacts from job 25042347, the training-run
artifacts and the numbers quoted in R0_BASELINE_REPORT.md must agree with each other. Skipped (reported, not silently passed) when the artifacts are absent."""
import hashlib
import json
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
EV = os.path.join(REPO, "r0_results", "eval-25042347")
TR = os.path.join(REPO, "r0_results", "r0-24563938-r0")
FZ = os.path.join(CE, "manifests", "r0_frozen_baseline.json")
REPORT = os.path.join(CE, "R0_BASELINE_REPORT.md")
LOCAL = {"status.json": "eval_status.json", "command.json": "eval_command.json", "comparison_vs_june_v2.json": "eval_comparison_vs_june_v2.json", "r0_aggregates.json": "eval_r0_aggregates.json"}
ADAPTER_SHA = "09c1a1c4df847133178598baddb9436800a45500753be1548be276861ad05c6e"
PRED_SHA = "faa9f8a512b2791975afb410f579f9c174944ba0f824e962ffd7ae9f5b662c9b"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class FrozenBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (os.path.isfile(FZ) and os.path.isdir(EV) and os.path.isdir(TR)):
            raise unittest.SkipTest("NOT VERIFIED: frozen manifest or r0_results artifacts not present")
        cls.fz = load(FZ)
        cls.ag, cls.cm = load(os.path.join(EV, "eval_r0_aggregates.json")), load(os.path.join(EV, "eval_comparison_vs_june_v2.json"))

    def test_complete_and_job_ids(self):
        self.assertEqual(self.fz["not_provided"], [])
        self.assertEqual(self.fz["slurm_job_ids"], {"training": "24563938", "evaluation": "25042347"})
        self.assertEqual(self.fz["training_run"]["facts"]["status"], "COMPLETED")
        self.assertEqual(self.fz["evaluation_run"]["status"]["status"], "COMPLETED")
        self.assertEqual(self.fz["evaluation_run"]["reverify"]["verdict"], "VERIFIED")
        self.assertEqual(self.fz["evaluation_run"]["reverify"]["essential_failures"], [])

    def test_adapter_and_prediction_hashes(self):
        self.assertTrue(self.fz["adapter"]["weights_present"])
        self.assertEqual(self.fz["adapter"]["file_sha256"]["adapter_model.safetensors"], ADAPTER_SHA)
        self.assertEqual(self.fz["evaluation_run"]["file_sha256"]["predictions.jsonl"], PRED_SHA)
        lines = open(os.path.join(EV, "weights_and_predictions.sha256")).read().split("\n")
        self.assertTrue(any(l.startswith(PRED_SHA) for l in lines) and any(l.startswith(ADAPTER_SHA) for l in lines))
        rv = self.fz["evaluation_run"]["reverify"]
        self.assertEqual(rv["adapter_sha256_before"]["adapter_model.safetensors"], ADAPTER_SHA)
        self.assertEqual(rv["adapter_sha256_now"], rv["adapter_sha256_before"])

    def test_committed_evaluation_files_match_the_manifest_hashes(self):
        ev = self.fz["evaluation_run"]["file_sha256"]
        for k, v in LOCAL.items():
            self.assertEqual(sha(os.path.join(EV, v)), ev[k], k)
        self.assertEqual(sha(os.path.join(EV, "eval-r0-25042347-r0.reverify.json")), self.fz["evaluation_run"]["reverify_sha256"])

    def test_training_provenance_and_run_files(self):
        t = self.fz["training_run"]
        self.assertEqual(t["manifest_provenance"]["manifest_sha256"], "9adafeb98a4d9da59e9150ad6304cd7284cec66302d71c38061763cf75ff85cc")
        self.assertTrue(all(c["ok"] for c in t["manifest_provenance"]["checks"]))
        self.assertEqual(t["facts"]["data_sha256"], "7f1e9a8cfff24ea75b14e42dca668ba35b1c5b66bee12fdd345091287472b945")
        self.assertEqual((t["facts"]["dataset_sizes"], t["facts"]["global_step"]), ({"train": 2700, "eval": 300}, 507))
        for n in ("status.json", "checks.json", "observations.json", "run_metadata.json", "wrapper_report.json", "r0_manifest.json"):
            if n in t["file_sha256"]:
                self.assertEqual(sha(os.path.join(TR, n)), t["file_sha256"][n], n)

    def test_aggregates_are_recomputable_and_equal_the_issued_numbers(self):
        rows = self.cm["rows"]
        hard = [r for r in rows if r["hard"]]
        self.assertEqual((len(rows), len(hard), sum(r["n"] for r in rows), sum(r["n"] for r in hard)), (21, 9, 450, 260))
        self.assertAlmostEqual(sum(r["r0_k"] / r["n"] for r in hard) / 9, self.ag["hard_unweighted_mean"], places=12)
        self.assertAlmostEqual(sum(r["june_k"] / r["n"] for r in hard) / 9, self.cm["hard_unweighted_mean"]["june"], places=12)
        self.assertAlmostEqual(sum(r["r0_k"] for r in rows) / 450, self.ag["all21_rowweighted"], places=12)
        self.assertAlmostEqual(sum(r["june_k"] for r in rows) / 450, self.cm["all21_rowweighted"]["june"], places=12)
        self.assertEqual(round(self.ag["hard_unweighted_mean"], 10), 0.6705850671)
        self.assertEqual(round(self.cm["hard_unweighted_mean"]["june"], 10), 0.6838357068)
        self.assertEqual(round(self.ag["all21_rowweighted"], 10), 0.7488888889)
        self.assertEqual(round(self.cm["all21_rowweighted"]["june"], 10), 0.7711111111)

    def test_report_quotes_the_verified_numbers(self):
        if not os.path.isfile(REPORT):
            self.skipTest("report absent")
        txt = open(REPORT, encoding="utf-8").read()
        for needle in ("0.6706", "0.6838", "0.7489", "0.7711", "24563938", "25042347", ADAPTER_SHA, PRED_SHA, "VERIFIED"):
            self.assertIn(needle, txt)

    def test_no_secrets_or_credentials_in_committed_r0_artifacts(self):
        pat = re.compile(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH|PRIVATE)|AKIA[0-9A-Z]{16}|password\s*[:=]")
        for d in (EV, TR, os.path.join(CE, "manifests")):
            for root, _, names in os.walk(d):
                for n in names:
                    with open(os.path.join(root, n), encoding="utf-8", errors="replace") as f:
                        self.assertIsNone(pat.search(f.read()), os.path.join(root, n))

    def test_no_weights_or_checkpoint_binaries_in_the_committed_directories(self):
        banned = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
        for d in (EV, TR):
            for root, _, names in os.walk(d):
                self.assertFalse([n for n in names if n.endswith(banned)], root)
                for n in names:
                    if n == "tokenizer.json":      # a copy of the model's tokenizer; excluded by .gitignore
                        continue
                    self.assertLess(os.path.getsize(os.path.join(root, n)), 2_000_000, os.path.join(root, n))


if __name__ == "__main__":
    unittest.main()
