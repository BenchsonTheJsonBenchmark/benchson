"""Offline tests for src/audit_jsb_overlap.py (schema identity and overlap counting). Synthetic data only."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import audit_jsb_overlap as A                                  # noqa: E402
from data_generation.published import encode_record, schema_hash   # noqa: E402

S1 = {"type": "object", "properties": {"a": {"type": "string"}}, "title": "one"}
S1_REORDERED = {"title": "one", "properties": {"a": {"type": "string"}}, "type": "object"}
S1_RETITLED = {"type": "object", "properties": {"a": {"type": "string"}}, "title": "other"}
S2 = {"type": "array", "items": {"type": "integer"}}
S3 = {"type": "object", "properties": {"z": {"type": "boolean"}}}


def rec(task, source, subset, name, schema):
    base = {"name": name, "source": source, "subset": subset, "schema": schema}
    extra = {"create": {"description": "d", "reference_json": {}}, "fix": {"erroneous_json": {}, "valid_json": {}},
             "modify": {"data": {}, "instructions": "i", "ground_truth": {}, "modification": {}}}[task]
    return encode_record({**base, **extra})


class IdentityAndCounting(unittest.TestCase):
    def test_content_hash_ignores_key_order_but_not_values(self):
        self.assertEqual(schema_hash(S1), schema_hash(S1_REORDERED))
        self.assertNotEqual(schema_hash(S1), schema_hash(S1_RETITLED))

    def test_structure_hash_is_an_approximation_that_ignores_annotations(self):
        self.assertEqual(A.structure_hash(S1), A.structure_hash(S1_RETITLED))
        self.assertNotEqual(A.structure_hash(S1), A.structure_hash(S2))

    def pop(self, items, task="create"):
        return A.population(task, [rec(task, *i) for i in items])

    def test_same_content_under_different_ids_is_content_overlap_only(self):
        tr = self.pop([("jsonschemabench", "K", "a", S1)])
        te = self.pop([("jsonschemabench", "K", "b", S1_REORDERED)])
        self.assertEqual(A.overlap(tr, te, "content")["unique_in_y"], 1)
        self.assertEqual(A.overlap(tr, te, "id")["unique_in_y"], 0)
        self.assertEqual(A.overlap(tr, te, "source")["unique_in_y"], 0)
        self.assertEqual(A.overlap(tr, te, "example")["unique_in_y"], 0)

    def test_example_weighted_vs_unique_counts(self):
        tr = self.pop([("schemas", None, "x", S1), ("schemas", None, "y", S1), ("schemas", None, "z", S2)])
        te = self.pop([("schemas", None, "t", S1)])
        o = A.overlap(tr, te, "content")
        self.assertEqual((o["x_examples"], o["x_unique"], o["unique_in_y"], o["examples_in_y"]), (3, 2, 1, 2))

    def test_source_identity_only_considers_jsb_rows(self):
        tr = self.pop([("schemas", None, "n1", S1), ("jsonschemabench", "Snowplow", "n1", S2)])
        self.assertEqual(A.keys(tr, "source"), [("Snowplow", "n1")])

    def test_unknown_provenance_is_counted_not_assumed(self):
        p = A.provenance(self.pop([("jsonschemabench", "K", "a", S1), ("schemas", None, "b", S2), (None, None, "c", S3), ("other", None, "d", S3)]))
        self.assertEqual((p["examples_jsb"], p["examples_schemas"], p["examples_unknown_provenance"]), (1, 1, 2))

    def test_same_name_in_different_subsets_is_a_different_id(self):
        a = self.pop([("jsonschemabench", "Github_easy", "o1", S1)])
        b = self.pop([("jsonschemabench", "Github_hard", "o1", S1)])
        self.assertEqual(A.overlap(a, b, "id")["unique_in_y"], 0)
        self.assertEqual(A.overlap(a, b, "source")["unique_in_y"], 0)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        r = self.tmp.name
        self.base, self.rel = os.path.join(r, "base"), os.path.join(r, "rel")
        train = {"create": [("jsonschemabench", "K", "a", S1), ("schemas", None, "s", S2)],
                 "fix": [("jsonschemabench", "K", "a", S1), ("schemas", None, "s", S2)],
                 "modify": [("jsonschemabench", "K", "a", S1), ("schemas", None, "s", S2)]}
        test = {t: [("jsonschemabench", "K", "b", S1)] for t in train}          # same content as train 'a', different id
        origin_rows = []
        for t in train:
            for d, name in ((self.base, None), (self.rel, None)):
                os.makedirs(os.path.join(d, "original_files", t) if d == self.base else os.path.join(d, t), exist_ok=True)
            trn = [rec(t, *i) for i in train[t]]
            new = [rec(t, "schemas", None, "s2", S2)]                              # a new example that reuses a 3K schema
            tst = [rec(t, *i) for i in test[t]]
            for path, data in ((os.path.join(self.base, "original_files", t, "train.jsonl"), trn),
                               (os.path.join(self.base, "original_files", t, "test.jsonl"), tst),
                               (os.path.join(self.rel, t, "train.jsonl"), trn + new),
                               (os.path.join(self.rel, t, "test.jsonl"), tst)):
                with open(path, "w") as f:
                    f.write("".join(json.dumps(x) + "\n" for x in data))
            origin_rows += [(t, "train", i + 1, "original" if i < 2 else "new") for i in range(3)]
        with open(os.path.join(self.rel, "row_origin.tsv"), "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["task", "split", "line", "origin", "line_sha256"])
            for t, s, i, o in origin_rows:
                w.writerow([t, s, i, o, "x"])
        self.out = os.path.join(r, "out")

    def run_audit(self, *extra):
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
        return subprocess.run([sys.executable, os.path.join(ROOT, "src", "audit_jsb_overlap.py"), "--baseline", self.base, "--release", self.rel,
                               "--local-pool", "/nonexistent", "--schemas-pool", "/nonexistent", "--out-dir", self.out, *extra],
                              capture_output=True, text=True, env=env)

    def test_counts_and_not_established_without_jsb_corpus(self):
        p = self.run_audit()
        self.assertEqual(p.returncode, 0, p.stderr)
        R = json.load(open(os.path.join(self.out, "overlap_results.json")))
        self.assertEqual(R["provenance"]["all"]["train3k"]["examples"], 6)
        self.assertEqual(R["provenance"]["all"]["new4k"]["examples"], 3)
        self.assertEqual(R["reuse"]["all"]["new_examples_with_content_in_3k_train"], 3)
        self.assertEqual(R["reuse"]["all"]["new_unique_content_not_in_3k_train"], 0)
        v = R["vs_test"]["all"]["7k_vs_test"]
        self.assertEqual((v["content"]["unique_in_y"], v["id"]["unique_in_y"], v["example"]["unique_in_y"]), (1, 0, 0))
        self.assertEqual(v["content"]["examples_in_y"], 3)                         # example-weighted: 3 train examples carry that content
        self.assertTrue(R["vs_upstream_jsb"]["all"].startswith("NOT ESTABLISHED"))   # never a false zero
        self.assertIsNone(R["inputs"]["jsb_dir"])

    def test_upstream_corpus_overlap_when_supplied(self):
        jd = os.path.join(self.tmp.name, "jsb")
        os.makedirs(jd)
        with open(os.path.join(jd, "K__test.jsonl"), "w") as f:
            f.write(json.dumps({"unique_id": "a", "json_schema": json.dumps(S1)}) + "\n")
        self.assertEqual(self.run_audit("--jsb-dir", jd).returncode, 0)
        R = json.load(open(os.path.join(self.out, "overlap_results.json")))
        u = R["vs_upstream_jsb"]["all"]["train3k"]["K__test"]
        self.assertEqual((u["id_match_examples"], u["id_match_unique"], u["content_match_unique"]), (3, 1, 1))

    def test_refuses_existing_output_directory_and_does_not_touch_inputs(self):
        os.makedirs(self.out)
        before = open(os.path.join(self.rel, "create", "train.jsonl")).read()
        self.assertNotEqual(self.run_audit().returncode, 0)
        self.assertEqual(open(os.path.join(self.rel, "create", "train.jsonl")).read(), before)


class FingerprintOverlap(unittest.TestCase):
    """fingerprint_overlap: split assignment, id and content overlap, and the never-a-false-zero rule for ambiguity."""

    def P(self):
        mk = lambda items: A.population("create", [rec("create", *i) for i in items])
        tr3 = mk([("jsonschemabench", "K", "a", S1), ("jsonschemabench", "K", "b", S2), ("schemas", None, "s", S3)])
        new = mk([("jsonschemabench", "K", "a", S1)])
        te = mk([("jsonschemabench", "K", "c", {"type": "string"})])
        return {"create": {"train3k": tr3, "new4k": new, "train7k": tr3 + new, "test": te}, "fix": {k: [] for k in ("train3k", "new4k", "train7k", "test")},
                "modify": {k: [] for k in ("train3k", "new4k", "train7k", "test")}, "all": {k: [] for k in ("train3k", "new4k", "train7k", "test")}}

    def fp(self, found, rows=()):
        return {"corpus": {"K__test": 5}, "benchson_ids_found": {"K": found}, "content_matches": list(rows), "source": {}, "jsb_internal": {}}

    def test_ids_assigned_to_the_split_where_all_were_found_and_weighted_by_example(self):
        P = self.P()
        res, warn = A.fingerprint_overlap(P, self.fp({"test": 3, "train": 0, "val": 0}))
        self.assertEqual(warn, [])
        self.assertEqual(res["assigned_split_per_subset"], {"K": "test"})
        d = res["overlap"]["create"]["train7k"]["test"]
        self.assertEqual((d["id_examples"], d["id_unique"]), (3, 2))        # a twice (3K and new), b once
        self.assertEqual(res["overlap"]["create"]["new4k"]["test"]["id_examples"], 1)
        self.assertNotIn("train", res["overlap"]["create"]["train3k"])      # no content match and no id found there: split not listed, never a counted zero

    def test_ambiguous_assignment_is_reported_not_counted_as_zero(self):
        _, warn = A.fingerprint_overlap(self.P(), self.fp({"test": 1, "train": 1, "val": 0}))
        self.assertTrue(any("ambiguous" in w for w in warn))

    def test_content_matches_in_other_splits_count_by_hash_only(self):
        P = self.P()
        h12 = P["create"]["train3k"][1]["content"][:12]               # S2 content
        res, warn = A.fingerprint_overlap(P, self.fp({"test": 3, "train": 0, "val": 0}, [["K", "train", "kb_x", h12]]))
        self.assertEqual(warn, [])
        tr = res["overlap"]["create"]["train3k"]["train"]
        self.assertEqual((tr["content_unique"], tr["id_examples"]), (1, 0))   # content overlap, not id overlap
        self.assertEqual(res["overlap"]["create"]["train7k"]["train"]["content_unique"], 1)

    def test_unknown_hash_in_fingerprint_is_flagged(self):
        _, warn = A.fingerprint_overlap(self.P(), self.fp({"test": 3}, [["K", "val", "x", "000000000000"]]))
        self.assertTrue(any("not in the Benchson set" in w for w in warn))


if __name__ == "__main__":
    unittest.main()
