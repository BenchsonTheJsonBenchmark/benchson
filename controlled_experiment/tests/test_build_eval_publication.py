import csv, hashlib, json, os, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CE, "scripts"))
import build_eval_publication as B  # noqa: E402

STAGE = os.path.join(CE, "publication_staging", "evaluation")


class Units(unittest.TestCase):
    def test_outcome(self):
        self.assertEqual([B.outcome(1, 1), B.outcome(0, 0), B.outcome(1, 0), B.outcome(0, 1)], ["both_correct", "both_incorrect", "only_r0_correct", "only_r1_correct"])

    def test_sanitize_replaces_only_private_root(self):
        o = {"a": "/home/someone/ibm-benchson/r0_runs/x", "b": ["__home__someone__ibm-benchson__r0_runs__x", "/home/user/projects/p"], "n": 3, "/home/u/ibm-benchson": 1}
        s, n = B.sanitize_json(o)
        self.assertEqual(s["a"], "<PRIVATE_ROOT>/r0_runs/x")
        self.assertEqual(s["b"], ["__PRIVATE_ROOT___r0_runs__x", "/home/user/projects/p"])
        self.assertEqual((s["n"], n), (3, 2))
        self.assertIn("<PRIVATE_ROOT>", s)

    def test_decode_target(self):
        self.assertEqual(B.decode_target(json.dumps('{"a": 1}')), '{"a": 1}')
        self.assertEqual(B.decode_target(json.dumps({"a": 1})), '{"a": 1}')

    def test_remote_refs_ignores_metaschema(self):
        sch = {"$schema": "http://json-schema.org/draft-07/schema#", "properties": {"x": {"$ref": "https://json.schemastore.org/base.json#/definitions/path"}, "y": {"$ref": "http://json-schema.org/draft-04/schema#"}}}
        self.assertEqual(B.remote_refs(sch), ["https://json.schemastore.org/base.json#/definitions/path"])

    def test_annotation_columns_empty(self):
        rows = [{"example_id": "t#0", "x": [1], "y": None}]
        cols, out = B.csv_rows(rows)
        self.assertTrue(all(out[0][c] == "" for c in B.ANNOTATION_COLUMNS))
        self.assertEqual(out[0]["x"], "[1]")

    def test_validate_detects_mismatch(self):
        U = type("U", (), {})()
        def mk(em):
            s = {"doc_id": 0, "doc": {"name": "n", "schema": "{}"}, "arguments": {}, "target": '"{}"', "doc_hash": "a", "prompt_hash": "b", "target_hash": "c", "resps": [["{}"]], "filtered_resps": ["{}"], "exact_match": em}
            return s
        U.process_results_create = lambda doc, res: {"exact_match": 1}
        samples = {"R0": {"benchson_create_x": ("f", [mk(1)])}, "R1": {"benchson_create_x": ("f", [mk(0)])}}
        preds = {r: [{"task": "benchson_create_x", "doc_id": 0, "prediction": "{}", "target": '"{}"', "name": "n", "doc_hash": "a", "prompt_hash": "b", "target_hash": "c", "exact_match": samples[r]["benchson_create_x"][1][0]["exact_match"]}] for r in samples}
        res = {r: {"results": {"benchson_create_x": {}}, "n-samples": {"benchson_create_x": {"original": 1, "effective": 1}}} for r in samples}
        probs, _ = B.validate(preds, samples, res, U, [])
        self.assertTrue(any("re-computed" in p for p in probs))
        self.assertTrue(any("expected 21" in p for p in probs))


@unittest.skipUnless(os.path.isdir(STAGE), "publication_staging not built")
class Output(unittest.TestCase):
    def setUp(self):
        self.man = json.load(open(os.path.join(STAGE, "manifest.json")))

    def test_manifest_hashes_and_sizes(self):
        self.assertEqual(len(self.man["artifacts"]), 54)
        for a in self.man["artifacts"]:
            data = open(os.path.join(STAGE, a["path"]), "rb").read()
            self.assertEqual((len(data), hashlib.sha256(data).hexdigest()), (a["bytes"], a["sha256"]), a["path"])

    def test_unchanged_copies(self):
        for a in self.man["artifacts"]:
            if "source_sha256" in a and not a["path"].endswith("results.json") and not a["path"].endswith("README.md"):
                self.assertEqual(a["sha256"], a["source_sha256"], a["path"])

    def test_paired_dataset(self):
        rows = [json.loads(l) for l in open(os.path.join(STAGE, "human_validation", "paired_examples.jsonl"), encoding="utf-8")]
        self.assertEqual(len(rows), 450)
        self.assertEqual(len({r["example_id"] for r in rows}), 450)
        c = {}
        for r in rows:
            c[r["paired_outcome"]] = c.get(r["paired_outcome"], 0) + 1
        self.assertEqual(c, {"both_correct": 315, "both_incorrect": 79, "only_r0_correct": 22, "only_r1_correct": 34})
        self.assertEqual((sum(r["r0_exact_match"] for r in rows), sum(r["r1_exact_match"] for r in rows)), (337, 349))
        cs = list(csv.DictReader(open(os.path.join(STAGE, "human_validation", "paired_examples.csv"), encoding="utf-8", newline="")))
        self.assertEqual(len(cs), 450)
        self.assertTrue(all(r[c] == "" for r in cs for c in B.ANNOTATION_COLUMNS))
        self.assertEqual([r["example_id"] for r in cs], [r["example_id"] for r in rows])

    def test_no_private_paths_or_weights(self):
        for root, _, files in os.walk(STAGE):
            for n in files:
                self.assertFalse(n.endswith((".safetensors", ".bin", ".pt", ".DS_Store")), n)
                self.assertNotIn("elhayanb", open(os.path.join(root, n), encoding="utf-8", errors="replace").read(), n)
        for run in ("R0_LoRA_3K", "R1_LoRA_7K"):
            t = open(os.path.join(STAGE, run, "results.json")).read()
            self.assertNotIn("/home/elhayanb", t); self.assertIn("<PRIVATE_ROOT>", t)


@unittest.skipUnless(os.path.isdir(STAGE), "publication_staging not built")
class GuideAgainstManifest(unittest.TestCase):
    def setUp(self):
        self.guide = open(os.path.join(CE, "EVALUATION_ARTIFACTS_GUIDE.md"), encoding="utf-8").read()
        self.paths = [a["path"] for a in json.load(open(os.path.join(STAGE, "manifest.json")))["artifacts"]] + ["manifest.json"]

    def test_documented_evaluation_paths_exist_in_manifest(self):
        import re
        for m in re.findall(r"`evaluation/([A-Za-z0-9_./]+)`", self.guide):
            p = m.rstrip("/")
            self.assertTrue(any(x == p or x.startswith(p + "/") for x in self.paths), p)

    def test_destination_is_private_org_repo(self):
        self.assertIn("benchson-research/benchson-data-experiments", self.guide)
        self.assertIn("private", self.guide)
        for n in ("evaluation_README.md", "human_validation_README.md"):
            t = open(os.path.join(CE, "publication_templates", n), encoding="utf-8").read()
            self.assertNotIn("this repository", t.replace("this private repository", ""))
        self.assertNotIn("aviv1ron1/Benchson/tree", self.guide)

    def test_script_has_no_publication_destination(self):
        s = open(os.path.join(CE, "scripts", "build_eval_publication.py"), encoding="utf-8").read()
        self.assertNotIn("huggingface", s.lower())


if __name__ == "__main__":
    unittest.main()
