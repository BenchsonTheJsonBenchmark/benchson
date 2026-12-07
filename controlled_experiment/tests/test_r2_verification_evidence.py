import hashlib, json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import r2_retro_verify as RV  # noqa: E402

D = os.path.join(ROOT, "results", "r2_verification_evidence")
REC = os.path.join(D, "r2_retro_verification.json")
FILE_SHA = "88b95fd4e2d9dad81a75468e21b217bdc5f62d9759fe403e66c7e188f64a633d"


class T(unittest.TestCase):
    def test_record_byte_identical_and_valid(self):
        self.assertEqual(hashlib.sha256(open(REC, "rb").read()).hexdigest(), FILE_SHA)
        self.assertEqual(RV.record_problems(json.load(open(REC))), [])

    def test_summary_provenance_and_disclaimer(self):
        s = json.load(open(os.path.join(D, "verification_evidence_summary.json")))
        p = s["provenance"]
        self.assertEqual(p["original_record_file_sha256"], FILE_SHA)
        self.assertTrue(p["original_record_unmodified"])
        self.assertEqual(p["original_record_internal_record_sha256"], json.load(open(REC))["record_sha256"])
        self.assertIn("NOT_A_CERTIFICATE", s)
        self.assertTrue(all(v is True or v == 0 for v in s["arithmetic_cross_checks"].values()))
        self.assertEqual(s["revalidation_with_record_problems"], [])
        self.assertEqual(s["evaluation_activation_audit"]["observer"]["offsets_seen"], [3])
        self.assertEqual(s["evaluation_activation_audit"]["observer"]["total_n"], 6627880)
        self.assertIn("25128497", json.dumps(s["claims_not_evidenced_locally"]))

    def test_no_private_paths(self):
        for n in os.listdir(D):
            t = open(os.path.join(D, n)).read()
            self.assertNotIn("/home/", t); self.assertNotIn("elhayanb", t); self.assertNotIn("/Users/", t)


if __name__ == "__main__":
    unittest.main()
